//! **GDN 递推核几何重扫台（T≤8 decode/verify 档）** —— 2026-12-10 夜。
//!
//! 判据来源：42:00 单请求 ncu 判据 —— `owl_gdn_recurrence_varlen_gqa_f16`
//! **810 µs/步（57 发 × 14.2 µs）**，但 DRAM 23.8% / SM 12.3% / L2 44.6% /
//! achieved occupancy 35.5% / waves 0.76 ⇒ **延迟/占用率绑，不是带宽墙**。
//! 生产几何：nv=32 / nk=16 / kd=128 / vd=128 / batch=1 ⇒ grid=(8,32)、
//! block=(32,8) = **256 CTA = 2048 warp**（C=2 ⇒ 4096 列 ÷ 2 warp），
//! 每 SM 只落到 ~24 warp（≈38%）⇒ 机器大半空转（64 reg ⇒ 上限 4 CTA/SM）。
//!
//! 本台子把 `.cu` 源码**文本替换**三处 `#define`（WARPS_PER_BLOCK /
//! COLS_PER_WARP / PREFETCH）后用 nvrtc 现场编译，按同一取代关系算 grid，
//! 对同一组输入 **逐字节比对 out + state_out**，再量同形发射的 µs/发。
//! 好处：不动生产 fatbin（build.rs 目录扫描会把改动编进生产资产），
//! 一轮 A/B 只要几秒。
//!
//! 跑法：
//! ```bash
//! CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=2 cargo test --release \
//!   -p owl-kernels --test gdn_rec_geom_probe -- --nocapture
//! ```

use std::sync::Arc;

use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg,
};
use half::f16;

const SRC: &str = include_str!("../cu/gdn/gdn_recurrence.cu");

// 生产几何（Qwen4 text_config：linear_num_value_heads=32 / num_key_heads=16 /
// key_head_dim=value_head_dim=128）
const NV: usize = 32;
const NK: usize = 16;
const KD: usize = 128;
const VD: usize = 128;

#[derive(Clone, Copy, Debug)]
struct Geom {
    warps: usize,
    cols: usize,
    prefetch: usize,
}

impl Geom {
    fn grid(&self) -> u32 {
        (VD / (self.warps * self.cols)) as u32
    }
    fn tag(&self) -> String {
        format!("{}×{}×{}", self.warps, self.cols, self.prefetch)
    }
}

const BASE: Geom = Geom {
    warps: 8,
    cols: 2,
    prefetch: 2,
};

fn patched_src(g: Geom) -> String {
    // 按**宏名**改值（生产默认值会漂，硬编码匹配文本会假红）
    let pairs = [
        ("OWL_GDN16_FAST_WARPS", g.warps),
        ("OWL_GDN16_COLS_PER_WARP", g.cols),
        ("OWL_GDN16_PREFETCH", g.prefetch),
    ];
    let mut out = String::new();
    let mut hits = [false; 3];
    for line in SRC.lines() {
        let name = line
            .strip_prefix("#define ")
            .and_then(|rest| rest.split_whitespace().next())
            .unwrap_or("");
        let hit = pairs.iter().position(|(want, _)| name == *want);
        match hit {
            Some(i) => {
                out.push_str(&format!("#define {} {}\n", pairs[i].0, pairs[i].1));
                hits[i] = true;
            }
            None => {
                out.push_str(line);
                out.push('\n');
            }
        }
    }
    for (i, h) in hits.iter().enumerate() {
        assert!(*h, "宏漂移：找不到 {}", pairs[i].0);
    }
    out
}

fn compile(ctx: &Arc<CudaContext>, src: &str) -> CudaFunction {
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        src,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            use_fast_math: Some(true),
            ..Default::default()
        },
    )
    .expect("nvrtc");
    ctx.load_module(ptx)
        .expect("mod")
        .load_function("owl_gdn_recurrence_varlen_gqa_f16")
        .expect("fn")
}

fn f16s(len: usize, seed: u64) -> Vec<u16> {
    let mut x = seed | 1;
    (0..len)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let v = ((x % 2001) as f32 - 1000.0) / 1400.0 + (i % 5) as f32 * 0.01;
            f16::from_f32(v).to_bits()
        })
        .collect()
}

fn f32s(len: usize, seed: u64) -> Vec<f32> {
    let mut x = seed | 1;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ((x % 4096) as f32 - 2048.0) / 1.0e5
        })
        .collect()
}

struct Case {
    t: usize,
    q: CudaSlice<u16>,
    k: CudaSlice<u16>,
    v: CudaSlice<u16>,
    g: CudaSlice<u16>,
    beta: CudaSlice<u16>,
    state: CudaSlice<f32>,
    state_out: CudaSlice<f32>,
    slots: CudaSlice<f32>,
    cu: CudaSlice<f32>,
    out: CudaSlice<u16>,
}

fn up16(stream: &Arc<CudaStream>, d: &[u16]) -> CudaSlice<u16> {
    let mut s = unsafe { stream.alloc::<u16>(d.len()) }.unwrap();
    stream.memcpy_htod(d, &mut s).unwrap();
    s
}
fn up32(stream: &Arc<CudaStream>, d: &[f32]) -> CudaSlice<f32> {
    let mut s = unsafe { stream.alloc::<f32>(d.len()) }.unwrap();
    stream.memcpy_htod(d, &mut s).unwrap();
    s
}

impl Case {
    fn new(stream: &Arc<CudaStream>, t: usize) -> Self {
        let state0 = f32s(NV * KD * VD, 0x56);
        Self {
            t,
            q: up16(stream, &f16s(t * NK * KD, 0x51)),
            k: up16(stream, &f16s(t * NK * KD, 0x52)),
            v: up16(stream, &f16s(t * NV * VD, 0x53)),
            g: up16(stream, &f16s(t * NV, 0x54)),
            beta: up16(stream, &f16s(t * NV, 0x55)),
            state: up32(stream, &state0),
            state_out: up32(stream, &state0),
            slots: up32(stream, &[0.0]),
            cu: up32(stream, &[0.0, t as f32]),
            out: unsafe { stream.alloc::<u16>(t * NV * VD) }.unwrap(),
        }
    }

    /// 按 `g` 发射一次；`kill` = 用负 slot 让核整体早退（纯启动开销判据）
    fn fire(&self, stream: &Arc<CudaStream>, f: &CudaFunction, g: Geom, kill: bool) {
        let _ = kill;
        // ⚠️ 核形参是 size_t（8 字节）：传 i32 会让参数表错位 ⇒ ILLEGAL_ADDRESS
        let (batch, nv, nk, kd, vd) = (1u64, NV as u64, NK as u64, KD as u64, VD as u64);
        let qy = 1.0f32 / (KD as f32).sqrt();
        let cfg = LaunchConfig {
            grid_dim: (g.grid(), NV as u32, 1),
            block_dim: (32, g.warps as u32, 1),
            shared_mem_bytes: 0,
        };
        let (qp, kp, vp, gp, bp) = (
            self.q.device_ptr(stream).0,
            self.k.device_ptr(stream).0,
            self.v.device_ptr(stream).0,
            self.g.device_ptr(stream).0,
            self.beta.device_ptr(stream).0,
        );
        let (sp, sop) = (
            self.state.device_ptr(stream).0,
            self.state_out.device_ptr(stream).0,
        );
        let (slp, cup, op) = (
            self.slots.device_ptr(stream).0,
            self.cu.device_ptr(stream).0,
            self.out.device_ptr(stream).0,
        );
        unsafe {
            stream
                .launch_builder(f)
                .arg(&qp)
                .arg(&kp)
                .arg(&vp)
                .arg(&gp)
                .arg(&bp)
                .arg(&sp)
                .arg(&sop)
                .arg(&slp)
                .arg(&cup)
                .arg(&batch)
                .arg(&nv)
                .arg(&nk)
                .arg(&kd)
                .arg(&vd)
                .arg(&qy)
                .arg(&op)
                .launch(cfg)
                .expect("launch");
        }
    }

    fn read_back(&self, stream: &Arc<CudaStream>) -> (Vec<u8>, Vec<u8>) {
        let mut o = vec![0u16; self.t * NV * VD];
        let mut s = vec![0f32; NV * KD * VD];
        stream.memcpy_dtoh(&self.out, &mut o).unwrap();
        stream.memcpy_dtoh(&self.state_out, &mut s).unwrap();
        (
            o.iter().flat_map(|x| x.to_le_bytes()).collect(),
            s.iter().flat_map(|x| x.to_le_bytes()).collect(),
        )
    }
}

fn time_us_host(
    stream: &Arc<CudaStream>,
    case: &Case,
    f: &CudaFunction,
    g: Geom,
    m: usize,
    reps: usize,
) -> f64 {
    for _ in 0..8 {
        case.fire(stream, f, g, false);
    }
    stream.synchronize().unwrap();
    let mut best = f64::MAX;
    for _ in 0..reps {
        let t0 = std::time::Instant::now();
        for _ in 0..m {
            case.fire(stream, f, g, false); // 背靠背异步发射（同流串行）
        }
        stream.synchronize().unwrap();
        best = best.min(t0.elapsed().as_secs_f64() * 1e6 / m as f64);
    }
    best
}

#[test]
fn gdn_rec_geometry_sweep() {
    let Some(ord) = owl_shared::env_reader::parse::<usize>("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    eprintln!(
        "[gdn-rec-sweep] device = {}",
        ctx.name().unwrap_or_default()
    );

    let geoms = [
        BASE, // 8×2×2（改前现役）
        Geom {
            warps: 4,
            cols: 4,
            prefetch: 2,
        },
        Geom {
            warps: 4,
            cols: 4,
            prefetch: 1,
        },
        Geom {
            warps: 4,
            cols: 4,
            prefetch: 3,
        },
        Geom {
            warps: 8,
            cols: 4,
            prefetch: 2,
        },
        Geom {
            warps: 2,
            cols: 4,
            prefetch: 2,
        },
        Geom {
            warps: 4,
            cols: 2,
            prefetch: 2,
        },
        Geom {
            warps: 8,
            cols: 2,
            prefetch: 1,
        },
    ];
    let tlist = [1usize, 2, 5, 8];

    let f_base = compile(&ctx, &patched_src(BASE));
    let cases: Vec<Case> = tlist.iter().map(|t| Case::new(&stream, *t)).collect();

    let dump = std::env::var("OWL_GDN_REF_DUMP").is_ok();
    println!(
        "\n═══ 参考（{}）",
        if dump {
            "落盘模式"
        } else {
            "现役 8×2×2"
        }
    );
    let mut refs: Vec<(usize, Vec<u8>, Vec<u8>)> = Vec::new();
    for case in cases.iter() {
        case.fire(&stream, &f_base, BASE, false);
        stream.synchronize().unwrap();
        let (o, s) = case.read_back(&stream);
        let sum: f64 = o
            .chunks_exact(2)
            .map(|c| f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32() as f64)
            .sum();
        let path = format!("/tmp/gdn-rec-geom-ref-T{}.bin", case.t);
        if dump {
            let mut blob = o.clone();
            blob.extend_from_slice(&s);
            std::fs::write(&path, &blob).expect("dump ref");
            println!(
                "  T={}: 落盘 {path}（{} B）sum={sum:.6e}",
                case.t,
                blob.len()
            );
        } else if let Ok(want) = std::fs::read(&path) {
            let mut blob = o.clone();
            blob.extend_from_slice(&s);
            let same = want == blob;
            let at = if same {
                0
            } else {
                (0..want.len().min(blob.len()))
                    .find(|i| want[*i] != blob[*i])
                    .unwrap_or(0)
            };
            println!(
                "  T={}: vs {path} ⇒ {}（sum={sum:.6e}）",
                case.t,
                if same {
                    "✓ 逐字节相同".to_string()
                } else {
                    format!("✗ 首个不同字节 @{at}")
                }
            );
        } else {
            println!("  T={}: 无参考文件（sum={sum:.6e}）", case.t);
        }
        refs.push((case.t, o, s));
    }

    println!("\n═══ µs/发（host 墙钟，M=256 背靠背，3 次取最好）");
    println!(
        "{:<12} {:>6} {:>9} {:>9} {:>9} {:>9} {:>8}",
        "geom(w×c×pf)", "grid", "T=1", "T=2", "T=5", "T=8", "逐位"
    );
    for g in geoms {
        if !VD.is_multiple_of(g.warps * g.cols) {
            println!("{:<12} 跳过（列不整除）", g.tag());
            continue;
        }
        let f = compile(&ctx, &patched_src(g));
        let mut same = true;
        for case in cases.iter() {
            case.fire(&stream, &f, g, false);
            stream.synchronize().unwrap();
            let (o, s) = case.read_back(&stream);
            let (_, ro, rs) = refs.iter().find(|(rt, _, _)| *rt == case.t).unwrap();
            if &o != ro || &s != rs {
                same = false;
                let n = o.iter().zip(ro.iter()).position(|(a, b)| a != b);
                eprintln!("  ✗ {} T={} 差异 out@{n:?}", g.tag(), case.t);
            }
        }
        let us: Vec<f64> = cases
            .iter()
            .map(|c| time_us_host(&stream, c, &f, g, 256, 3))
            .collect();
        println!(
            "{:<12} {:>6} {:>9.2} {:>9.2} {:>9.2} {:>9.2} {:>8}",
            g.tag(),
            g.grid(),
            us[0],
            us[1],
            us[2],
            us[3],
            if same { "✓ 全等" } else { "✗ 不同" }
        );
    }

    // 链路参照：state 整块 2 MB d2d 拷贝
    let t0 = std::time::Instant::now();
    let mut tmp = unsafe { stream.alloc::<f32>(NV * KD * VD) }.unwrap();
    for _ in 0..64 {
        stream.memcpy_dtod(&cases[0].state, &mut tmp).unwrap();
    }
    stream.synchronize().unwrap();
    println!(
        "\n[参照] 2 MB d2d = {:.2} µs/次（state 读+写 4 MB 的链路地板）",
        t0.elapsed().as_secs_f64() * 1e6 / 64.0
    );
}

// ============================================================================
// §2 微核：把 12.6 µs 的固定成本拆成「发射/装载/写回/形状」四段
// ============================================================================

const MICRO: &str = r#"
extern "C" __global__ void probe_empty(const float *__restrict__ st, float *__restrict__ sto) {
    if (blockIdx.x == 0xffffu) sto[0] = st[0];
}
// 现役装载形：每 warp 2 列、lane = k 行，float2 @ vd 行跨距
extern "C" __global__ void probe_ld(const float *__restrict__ st, float *__restrict__ sto,
                                    size_t kd, size_t vd) {
    const int lane = threadIdx.x, warp = threadIdx.y;
    const size_t vcol0 = (size_t)(blockIdx.x * 8 + warp) * 2;
    const float *base = st + (size_t)blockIdx.y * kd * vd + vcol0;
    float2 s[4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
        s[r] = *reinterpret_cast<const float2 *>(base + (size_t)(r * 32 + lane) * vd);
    float acc = 0.f;
#pragma unroll
    for (int r = 0; r < 4; ++r) acc += s[r].x + s[r].y;
    if (acc == 1234.5678f) sto[0] = acc;   // 反 DCE（运行期永不成立）
}
extern "C" __global__ void probe_ldst(const float *__restrict__ st, float *__restrict__ sto,
                                      size_t kd, size_t vd) {
    const int lane = threadIdx.x, warp = threadIdx.y;
    const size_t vcol0 = (size_t)(blockIdx.x * 8 + warp) * 2;
    const size_t off = (size_t)blockIdx.y * kd * vd + vcol0;
    const float *base = st + off;
    float *dst = sto + off;
    float2 s[4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
        s[r] = *reinterpret_cast<const float2 *>(base + (size_t)(r * 32 + lane) * vd);
#pragma unroll
    for (int r = 0; r < 4; ++r)
        *reinterpret_cast<float2 *>(dst + (size_t)(r * 32 + lane) * vd) = s[r];
}
// 同体积的全合并形（float4，逐线连续）—— 内核版拷贝地板
extern "C" __global__ void probe_copy(const float *__restrict__ st, float *__restrict__ sto,
                                      size_t n) {
    const size_t t = (size_t)blockIdx.y * gridDim.x * 256 + (size_t)blockIdx.x * 256
                     + threadIdx.y * 32 + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * gridDim.y * 256;
    for (size_t i = t; i * 4 + 3 < n; i += stride) {
        const float4 v = *reinterpret_cast<const float4 *>(st + i * 4);
        *reinterpret_cast<float4 *>(sto + i * 4) = v;
    }
}
"#;

#[test]
fn gdn_rec_micro_split() {
    let Some(ord) = owl_shared::env_reader::parse::<usize>("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        MICRO,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            use_fast_math: Some(true),
            ..Default::default()
        },
    )
    .expect("nvrtc micro");
    let m = ctx.load_module(ptx).expect("mod");

    let n = NV * KD * VD;
    let st = up32(&stream, &f32s(n, 0x77));
    let sto = up32(&stream, &f32s(n, 0x78));
    let (sp, sop) = (st.device_ptr(&stream).0, sto.device_ptr(&stream).0);
    let (kd, vd) = (KD as u64, VD as u64);
    let nf = n as u64;
    let two: u32 = 2;

    let run = |name: &str,
                   fname: &str,
                   grid: (u32, u32, u32),
                   block: (u32, u32, u32),
                   f: &dyn Fn(&cudarc::driver::CudaFunction)| {
        let fun = m.load_function(fname).expect("fn");
        let cfg = LaunchConfig {
            grid_dim: grid,
            block_dim: block,
            shared_mem_bytes: 0,
        };
        let _ = two;
        for _ in 0..8 {
            f(&fun);
        }
        stream.synchronize().unwrap();
        let mut best = f64::MAX;
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            for _ in 0..256 {
                f(&fun);
            }
            stream.synchronize().unwrap();
            best = best.min(t0.elapsed().as_secs_f64() * 1e6 / 256.0);
        }
        println!(
            "  {name:<22} grid={:?} block={:?}  {best:>8.2} µs",
            (grid.0, grid.1),
            (block.0, block.1)
        );
        let _ = cfg;
    };

    println!("\n═══ 微核拆账（state 2 MB，几何同生产 grid=(8,32) block=(32,8)）");
    run(
        "empty",
        "probe_empty",
        (8, 32, 1),
        (32, 8, 1),
        &|f| unsafe {
            stream
                .launch_builder(f)
                .arg(&sp)
                .arg(&sop)
                .launch(LaunchConfig {
                    grid_dim: (8, 32, 1),
                    block_dim: (32, 8, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();
        },
    );
    for (name, fname, need_st) in [
        ("ld(8B/线)", "probe_ld", true),
        ("ldst(8B/线)", "probe_ldst", false),
    ] {
        let _ = need_st;
        let fun = m.load_function(fname).expect("fn");
        let cfg = LaunchConfig {
            grid_dim: (8, 32, 1),
            block_dim: (32, 8, 1),
            shared_mem_bytes: 0,
        };
        for _ in 0..8 {
            unsafe {
                stream
                    .launch_builder(&fun)
                    .arg(&sp)
                    .arg(&sop)
                    .arg(&kd)
                    .arg(&vd)
                    .launch(cfg)
                    .unwrap();
            }
        }
        stream.synchronize().unwrap();
        let mut best = f64::MAX;
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            for _ in 0..256 {
                unsafe {
                    stream
                        .launch_builder(&fun)
                        .arg(&sp)
                        .arg(&sop)
                        .arg(&kd)
                        .arg(&vd)
                        .launch(cfg)
                        .unwrap();
                }
            }
            stream.synchronize().unwrap();
            best = best.min(t0.elapsed().as_secs_f64() * 1e6 / 256.0);
        }
        println!("  {name:<22} grid=(8,32) block=(32,8)  {best:>8.2} µs");
    }
    // 合并拷贝（grid.y=1、grid.x 扫几档）
    for gx in [256u32, 512, 1024] {
        let fun = m.load_function("probe_copy").expect("fn");
        let cfg = LaunchConfig {
            grid_dim: (gx, 1, 1),
            block_dim: (32, 8, 1),
            shared_mem_bytes: 0,
        };
        for _ in 0..8 {
            unsafe {
                stream
                    .launch_builder(&fun)
                    .arg(&sp)
                    .arg(&sop)
                    .arg(&nf)
                    .launch(cfg)
                    .unwrap();
            }
        }
        stream.synchronize().unwrap();
        let mut best = f64::MAX;
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            for _ in 0..256 {
                unsafe {
                    stream
                        .launch_builder(&fun)
                        .arg(&sp)
                        .arg(&sop)
                        .arg(&nf)
                        .launch(cfg)
                        .unwrap();
                }
            }
            stream.synchronize().unwrap();
            best = best.min(t0.elapsed().as_secs_f64() * 1e6 / 256.0);
        }
        println!("  coalesced copy         grid=({gx},1) block=(32,8)  {best:>8.2} µs");
    }
}

// ============================================================================
// §3 写回形状扫（只测 store 与 ldst 的存取形，不改算术）
// ============================================================================

const PATTERNS: &str = r#"
// 现役形：每 lane 8B @ 512B 行跨距（32 个不同 sector/指令）
extern "C" __global__ void p_st_8b_stride(const float *__restrict__ st, float *__restrict__ sto,
                                          size_t kd, size_t vd) {
    const int lane = threadIdx.x, warp = threadIdx.y;
    const size_t vcol0 = (size_t)(blockIdx.x * 8 + warp) * 2;
    const size_t off = (size_t)blockIdx.y * kd * vd + vcol0;
    const float *src = st + off;
    float *dst = sto + off;
    float2 s[4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
        s[r] = *reinterpret_cast<const float2 *>(src + (size_t)(r * 32 + lane) * vd);
#pragma unroll
    for (int r = 0; r < 4; ++r)
        *reinterpret_cast<float2 *>(dst + (size_t)(r * 32 + lane) * vd) = s[r];
}
// 16B @ 512B 行跨距（C=4 形；32 个**整 sector**/指令）
extern "C" __global__ void p_st_16b_stride(const float *__restrict__ st, float *__restrict__ sto,
                                           size_t kd, size_t vd) {
    const int lane = threadIdx.x, warp = threadIdx.y;
    const size_t vcol0 = (size_t)(blockIdx.x * 4 + warp) * 4;
    const size_t off = (size_t)blockIdx.y * kd * vd + vcol0;
    const float *src = st + off;
    float *dst = sto + off;
    float4 s[4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
        s[r] = *reinterpret_cast<const float4 *>(src + (size_t)(r * 32 + lane) * vd);
#pragma unroll
    for (int r = 0; r < 4; ++r)
        *reinterpret_cast<float4 *>(dst + (size_t)(r * 32 + lane) * vd) = s[r];
}
// 4B/lane 连续（**转置布局**的存取形；warp 一条指令 = 128B 全合并）
extern "C" __global__ void p_st_4b_coalesced(const float *__restrict__ st, float *__restrict__ sto,
                                             size_t kd, size_t vd) {
    const int lane = threadIdx.x, warp = threadIdx.y;
    // 一 warp 128B 行：warp 序号 → 行号；lane → 行内偏移
    const size_t row = (size_t)blockIdx.y * kd + (size_t)(blockIdx.x * 8 + warp) * 4;
    const size_t base = row * vd + lane;
    float s[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) s[r] = st[base + (size_t)r * vd];
#pragma unroll
    for (int r = 0; r < 4; ++r) sto[base + (size_t)r * vd] = s[r];
}
// 16B 合并（staged/理想拷贝形）
extern "C" __global__ void p_st_16b_coalesced(const float *__restrict__ st, float *__restrict__ sto,
                                              size_t kd, size_t vd) {
    const size_t t = ((size_t)blockIdx.y * gridDim.x + blockIdx.x) * 256
                     + threadIdx.y * 32 + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * gridDim.y * 256;
    const size_t n4 = (size_t)32 * kd * vd / 4;
    for (size_t i = t; i < n4; i += stride) {
        const float4 v = *reinterpret_cast<const float4 *>(st + i * 4);
        *reinterpret_cast<float4 *>(sto + i * 4) = v;
    }
}
// 4 threads/行 × float4（smem 暂存后的目标形：64B/行 分 4 段，整 sector）
extern "C" __global__ void p_st_rowseg(const float *__restrict__ st, float *__restrict__ sto,
                                       size_t kd, size_t vd) {
    const int t = (threadIdx.y * 32 + threadIdx.x);
    const size_t vcol0 = (size_t)blockIdx.x * 16;   // CTA 管 16 列
    // 256 线程 = 2 线程/行 × 128 行（每线程写 8 个 float = 32B）
    const size_t row = (size_t)(t / 2);
    const size_t half = (size_t)(t % 2);
    const size_t base = ((size_t)blockIdx.y * kd + row) * vd + vcol0 + half * 8;
    const float4 a = *reinterpret_cast<const float4 *>(st + base);
    const float4 b = *reinterpret_cast<const float4 *>(st + base + 4);
    *reinterpret_cast<float4 *>(sto + base) = a;
    *reinterpret_cast<float4 *>(sto + base + 4) = b;
}
"#;

#[test]
fn gdn_rec_store_shapes() {
    let Some(ord) = owl_shared::env_reader::parse::<usize>("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        PATTERNS,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            use_fast_math: Some(true),
            ..Default::default()
        },
    )
    .expect("nvrtc patterns");
    let m = ctx.load_module(ptx).expect("mod");
    let n = NV * KD * VD;
    let st = up32(&stream, &f32s(n, 0x77));
    let sto = up32(&stream, &f32s(n, 0x78));
    let (sp, sop) = (st.device_ptr(&stream).0, sto.device_ptr(&stream).0);
    let (kd, vd) = (KD as u64, VD as u64);

    println!("\n═══ 存取形扫（同 2 MB；8B/16B/4B × 跨距/连续）");
    for (name, fname, grid) in [
        ("8B @ stride512（现役）", "p_st_8b_stride", (8u32, 32u32)),
        ("16B @ stride512（C=4）", "p_st_16b_stride", (4, 32)),
        ("4B 合并（转置布局形）", "p_st_4b_coalesced", (8, 32)),
        ("16B 合并（拷贝形）", "p_st_16b_coalesced", (8, 32)),
        ("16B 行段（smem 目标形）", "p_st_rowseg", (8, 32)),
    ] {
        let f = m.load_function(fname).expect("fn");
        let cfg = LaunchConfig {
            grid_dim: (grid.0, grid.1, 1),
            block_dim: (32, 8, 1),
            shared_mem_bytes: 0,
        };
        for _ in 0..8 {
            unsafe {
                stream
                    .launch_builder(&f)
                    .arg(&sp)
                    .arg(&sop)
                    .arg(&kd)
                    .arg(&vd)
                    .launch(cfg)
                    .unwrap();
            }
        }
        stream.synchronize().unwrap();
        let mut best = f64::MAX;
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            for _ in 0..256 {
                unsafe {
                    stream
                        .launch_builder(&f)
                        .arg(&sp)
                        .arg(&sop)
                        .arg(&kd)
                        .arg(&vd)
                        .launch(cfg)
                        .unwrap();
                }
            }
            stream.synchronize().unwrap();
            best = best.min(t0.elapsed().as_secs_f64() * 1e6 / 256.0);
        }
        println!("  {name:<26} grid=({},{})  {best:>8.2} µs", grid.0, grid.1);
    }
}

// ============================================================================
// §4 装载形 + 转置形全量存取（正确覆盖 2 MB）
// ============================================================================

const PATTERNS2: &str = r#"
// 只装载：现役形（8B @ stride512）
extern "C" __global__ void q_ld_8b_stride(const float *__restrict__ st, float *__restrict__ sto,
                                          size_t kd, size_t vd) {
    const int lane = threadIdx.x, warp = threadIdx.y;
    const size_t vcol0 = (size_t)(blockIdx.x * 8 + warp) * 2;
    const float *src = st + (size_t)blockIdx.y * kd * vd + vcol0;
    float2 s[4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
        s[r] = *reinterpret_cast<const float2 *>(src + (size_t)(r * 32 + lane) * vd);
    float acc = 0.f;
#pragma unroll
    for (int r = 0; r < 4; ++r) acc += s[r].x + s[r].y;
    if (acc == 1234.5678f) sto[0] = acc;
}
// 只装载：32B/线 行段形
extern "C" __global__ void q_ld_rowseg(const float *__restrict__ st, float *__restrict__ sto,
                                       size_t kd, size_t vd) {
    const int t = (threadIdx.y * 32 + threadIdx.x);
    const size_t vcol0 = (size_t)blockIdx.x * 16;
    const size_t row = (size_t)(t / 2);
    const size_t half = (size_t)(t % 2);
    const size_t base = ((size_t)blockIdx.y * kd + row) * vd + vcol0 + half * 8;
    const float4 a = *reinterpret_cast<const float4 *>(st + base);
    const float4 b = *reinterpret_cast<const float4 *>(st + base + 4);
    const float acc = a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w;
    if (acc == 1234.5678f) sto[0] = acc;
}
// **转置布局**全量存取：warp 管 2 列；每列 128 个 k 值连续 ⇒ 4B/lane 合并
// 共 2 列 × 4 段 = 8 条指令 / warp，覆盖 2 MB 读 + 2 MB 写
extern "C" __global__ void q_ldst_transposed(const float *__restrict__ st, float *__restrict__ sto,
                                             size_t kd, size_t vd) {
    const int lane = threadIdx.x, warp = threadIdx.y;
    const size_t vcol0 = (size_t)(blockIdx.x * 8 + warp) * 2;
    // 转置形 [slot][head][vd][kd]
    const float *src = st + (size_t)blockIdx.y * vd * kd + vcol0 * kd;
    float *dst = sto + (size_t)blockIdx.y * vd * kd + vcol0 * kd;
    float s[2][4];
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int r = 0; r < 4; ++r) s[c][r] = src[(size_t)c * kd + r * 32 + lane];
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int r = 0; r < 4; ++r) dst[(size_t)c * kd + r * 32 + lane] = s[c][r];
}
"#;

#[test]
fn gdn_rec_load_shapes() {
    let Some(ord) = owl_shared::env_reader::parse::<usize>("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        PATTERNS2,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            use_fast_math: Some(true),
            ..Default::default()
        },
    )
    .expect("nvrtc p2");
    let m = ctx.load_module(ptx).expect("mod");
    let n = NV * KD * VD;
    let st = up32(&stream, &f32s(n, 0x77));
    let sto = up32(&stream, &f32s(n, 0x78));
    let (sp, sop) = (st.device_ptr(&stream).0, sto.device_ptr(&stream).0);
    let (kd, vd) = (KD as u64, VD as u64);

    println!("\n═══ 装载/转置形（全量 2 MB 读 + 2 MB 写）");
    for (name, fname, grid) in [
        ("ld 8B @ stride512（现役）", "q_ld_8b_stride", (8u32, 32u32)),
        ("ld 32B 行段", "q_ld_rowseg", (8, 32)),
        ("ldst 转置 [v][k] 4B 合并", "q_ldst_transposed", (8, 32)),
    ] {
        let f = m.load_function(fname).expect("fn");
        let cfg = LaunchConfig {
            grid_dim: (grid.0, grid.1, 1),
            block_dim: (32, 8, 1),
            shared_mem_bytes: 0,
        };
        for _ in 0..8 {
            unsafe {
                stream
                    .launch_builder(&f)
                    .arg(&sp)
                    .arg(&sop)
                    .arg(&kd)
                    .arg(&vd)
                    .launch(cfg)
                    .unwrap();
            }
        }
        stream.synchronize().unwrap();
        let mut best = f64::MAX;
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            for _ in 0..256 {
                unsafe {
                    stream
                        .launch_builder(&f)
                        .arg(&sp)
                        .arg(&sop)
                        .arg(&kd)
                        .arg(&vd)
                        .launch(cfg)
                        .unwrap();
                }
            }
            stream.synchronize().unwrap();
            best = best.min(t0.elapsed().as_secs_f64() * 1e6 / 256.0);
        }
        println!("  {name:<26} grid=({},{})  {best:>8.2} µs", grid.0, grid.1);
    }
}
