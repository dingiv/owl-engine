//! **GU2 行块/线程扫**（2026-12-11，§8.7 改道第一件）：`moe_expert_gate_up_silu_w4a16_v2_gsrc_f16`
//! 的 `GU2_BN`（每 CTA 输出行数 = 4 warp × 8 行）与 `GU2_THREADS`。
//!
//! 判据：BN 32→64→128（线程 128/256/512 同比），每 warp 仍管 8 行 ⇒ 只改"每 CTA
//! 摊多少行"；输出必须与 BN=32 档**逐字节相同**（同 tile body、同算术序）。
//! 收益来源：A staging 与流水 prologue 按 BN 摊薄，CTA 数 ÷(BN/32)。
//!
//! 跑法：`CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=2 cargo test --release \
//!   -p owl-kernels --test moe_gu2_tile_probe -- --nocapture`

use std::sync::Arc;

use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg,
};

const SRC: &str = include_str!("../cu/elems/moe_expert_gate_up_w4a16_v2.cu");
const H: usize = 2048;
const I: usize = 512;
const E: usize = 64;
const K: usize = 8;

fn compile(ctx: &Arc<CudaContext>, b: usize, th: usize) -> CudaFunction {
    let src = SRC
        .replace("#define GU2_BN 32", &format!("#define GU2_BN {b}"))
        .replace(
            "#define GU2_THREADS 128",
            &format!("#define GU2_THREADS {th}"),
        );
    assert!(src.contains(&format!("#define GU2_BN {b}")));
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
        .load_function("owl_moe_expert_gate_up_silu_w4a16_v2_gsrc_f16")
        .expect("fn")
}

fn nibbles(len: usize, seed: u64) -> Vec<u8> {
    let mut x = seed | 1;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x & 0xFF) as u8
        })
        .collect()
}

fn up<T: Copy + cudarc::driver::DeviceRepr>(s: &Arc<CudaStream>, d: &[T]) -> CudaSlice<T> {
    let mut v = unsafe { s.alloc::<T>(d.len().max(1)) }.unwrap();
    s.memcpy_htod(d, &mut v).unwrap();
    v
}

#[test]
fn gu2_tile_sweep() {
    let Some(ord) = owl_shared::env_reader::parse::<usize>("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let groups = H / 32;
    println!("[gu2] device = {}", ctx.name().unwrap_or_default());

    // t=5 ⇒ entries = 40；每专家 t 个（与生产 verify 一致：同 token 落同专家）
    let t = 5usize;
    let n = t * K;
    let mut off = vec![0f32; E + 1];
    let mut src_row = vec![0f32; n];
    let mut cnt = [0usize; E];
    for pos in 0..n {
        cnt[pos / t] += 1;
        src_row[pos] = (pos % t) as f32;
    }
    let mut acc = 0usize;
    for e in 0..E {
        off[e] = acc as f32;
        acc += cnt[e];
    }
    off[E] = acc as f32;

    let wg = up(&stream, &nibbles(E * I * H / 2, 0x1111));
    let wu = up(&stream, &nibbles(E * I * H / 2, 0x2222));
    let sg = up(&stream, &vec![0x3A00u16; E * I * groups]);
    let su = up(&stream, &vec![0x3B00u16; E * I * groups]);
    let zg = up(
        &stream,
        &nibbles(E * I.div_ceil(8) * groups, 0x4444)
            .iter()
            .map(|&b| b as u32)
            .collect::<Vec<u32>>(),
    );
    let zu = up(
        &stream,
        &nibbles(E * I.div_ceil(8) * groups, 0x5555)
            .iter()
            .map(|&b| b as u32)
            .collect::<Vec<u32>>(),
    );
    let xe = up(&stream, &vec![0x3C00u16; t * H]);
    let dof = up(&stream, &off);
    let dsr = up(&stream, &src_row);
    let mut dact = up(&stream, &vec![0u16; n * I]);

    let (pe, pof, psr) = (
        xe.device_ptr(&stream).0,
        dof.device_ptr(&stream).0,
        dsr.device_ptr(&stream).0,
    );
    let (pwg, psg, pzg) = (
        wg.device_ptr(&stream).0,
        sg.device_ptr(&stream).0,
        zg.device_ptr(&stream).0,
    );
    let (pwu, psu, pzu) = (
        wu.device_ptr(&stream).0,
        su.device_ptr(&stream).0,
        zu.device_ptr(&stream).0,
    );
    let (nn, rows, cols, gg, ee) = (n as i32, I as i32, H as i32, groups as i32, E as i32);

    let mut base: Option<Vec<u8>> = None;
    println!("\n═══ gate|up|silu t={t} entries={n}（E={E} I={I} H={H}）");
    for (b, th) in [(32usize, 128usize), (64, 256), (128, 512)] {
        let f = compile(&ctx, b, th);
        let cfg = LaunchConfig {
            grid_dim: ((I / b) as u32, E as u32, 1),
            block_dim: (th as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let pact = dact.device_ptr(&stream).0;
        let mut fire = || unsafe {
            stream
                .launch_builder(&f)
                .arg(&pe)
                .arg(&pof)
                .arg(&psr)
                .arg(&pwg)
                .arg(&psg)
                .arg(&pzg)
                .arg(&pwu)
                .arg(&psu)
                .arg(&pzu)
                .arg(&nn)
                .arg(&rows)
                .arg(&cols)
                .arg(&gg)
                .arg(&ee)
                .arg(&pact)
                .launch(cfg)
                .expect("gu2");
        };
        fire();
        stream.synchronize().unwrap();
        let mut v = vec![0u16; n * I];
        stream.memcpy_dtoh(&dact, &mut v).unwrap();
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        let same = match &base {
            None => {
                base = Some(bytes);
                "基线".to_string()
            }
            Some(r) => {
                if r == &bytes {
                    "✓ 逐字节同".to_string()
                } else {
                    let at = r.iter().zip(bytes.iter()).position(|(a, b)| a != b);
                    format!("✗ 不同@{at:?}")
                }
            }
        };
        for _ in 0..10 {
            fire();
        }
        stream.synchronize().unwrap();
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t0 = std::time::Instant::now();
            for _ in 0..100 {
                fire();
            }
            stream.synchronize().unwrap();
            best = best.min(t0.elapsed().as_secs_f64());
        }
        println!(
            "  BN={b:<4} threads={th:<4} grid=({:<3},{E})  {:>7.2} µs/发  {same}",
            I / b,
            best * 1e6 / 100.0
        );
    }
}
