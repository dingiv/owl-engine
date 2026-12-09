//! **专家权重流的带宽地板探针**（2026-12-08）。
//!
//! 问题：verify 的 gate/up 核每发 90 µs 搬 35.6 MB 权重（D=34 个 distinct 专家）。
//! 到底是“这个访问形状拿不到带宽”还是“核里的算/流水漏掉时间”？三个参照：
//!   1. `stream_ref`  —— float4 grid-stride 读同一批字节（纯 DRAM 上限，校准 936 GB/s）；
//!   2. `stream_tile` —— 与生产核**同一套 tile 寻址**（BK=128、每行 64 B、2 级、4 warps、BN=32、
//!      cp.async + wait + sync），只把算（展开/mma/LDS）全部拿掉；
//!   3. `stream_tile_wide` —— 同上但 BK=256（每行 128 B = 整 cache line）。
//!
//! 跑法：`CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=1 cargo test --release -p owl-kernels \
//!        --test moe_expert_gu_bandwidth -- --nocapture`

use cudarc::driver::{CudaContext, DevicePtr, LaunchConfig, PushKernelArg};

const SRC: &str = r#"
typedef unsigned int uint32_t;

// ① 纯流读：float4 grid-stride，XOR 汇总（防止 DCE）
extern "C" __global__ void stream_ref(const uint4* __restrict__ p, long n4, uint32_t* out) {
    uint32_t acc = 0;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (long)gridDim.x * blockDim.x) {
        uint4 v = p[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xdeadbeefu) out[0] = acc;
}

// ②/③ 生产同形 tile 流：每 CTA（BN=32 行）× 16 级（BK）+ 2 级流水 + 每级 1 次 sync。
//     地址与生产核一致：B 行 stride = cols/2，每级每行 BK/2 字节。
// 运行期 bn/bk 版（供 down 形状：rows=2048, cols=512；bn=128/bk=64 生产，bn=32/bk=512 候选）
extern "C" __global__ void stream_tile_dyn(
    const unsigned char* __restrict__ w0,
    const unsigned char* __restrict__ w1,
    int rows, int cols, int bn, int bk, uint32_t* out) {
    extern __shared__ unsigned char sm[];
    const int tid = (int)threadIdx.x;
    const int bstride = bk / 2 + 16;
    unsigned char* s0 = sm;
    unsigned char* s1 = sm + bn * bstride;
    const int block_n = (int)blockIdx.x * bn;
    const size_t base = (size_t)blockIdx.y * (size_t)rows * (size_t)(cols / 2) +
                        (size_t)block_n * (cols / 2);
    uint32_t acc = 0;
    for (int k0 = 0; k0 < cols; k0 += bk) {
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        for (int idx = tid; idx < bn * (bk / 32); idx += (int)blockDim.x) {
            const int r = idx / (bk / 32);
            const int j = idx % (bk / 32);
            const unsigned char* g0 = w0 + base + (size_t)r * (cols / 2) + k0 / 2 + j * 16;
            const unsigned char* g1 = w1 + base + (size_t)r * (cols / 2) + k0 / 2 + j * 16;
            const uint32_t d0 = (uint32_t)__cvta_generic_to_shared(&s0[r * bstride + j * 16]);
            const uint32_t d1 = (uint32_t)__cvta_generic_to_shared(&s1[r * bstride + j * 16]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d0), "l"(g0));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d1), "l"(g1));
        }
        asm volatile("cp.async.commit_group;\n");
        __syncthreads();
        acc ^= (uint32_t)s0[tid % (bn * bstride)] ^ (uint32_t)s1[tid % (bn * bstride)];
    }
    asm volatile("cp.async.wait_group 0;\n");
    if (acc == 0xdeadbeefu) out[0] = acc;
}

extern "C" __global__ void stream_tile(
    const unsigned char* __restrict__ w0,
    const unsigned char* __restrict__ w1,
    int rows, int cols, int bk, uint32_t* out) {
    extern __shared__ unsigned char sm[];
    const int tid = (int)threadIdx.x;
    const int bstride = bk / 2 + 16;
    unsigned char* s0 = sm;
    unsigned char* s1 = sm + 2 * 32 * bstride;
    const int block_n = (int)blockIdx.x * 32;
    // **专家偏移**（2026-12-08 修：首版漏了 ⇒ 34 个 CTA 组全读同一块 1 MB，测的是 L2）
    const size_t ebase = (size_t)blockIdx.y * (size_t)rows * (size_t)(cols / 2);
    const size_t base = ebase + (size_t)block_n * (cols / 2);
    uint32_t acc = 0;
    for (int k0 = 0; k0 < cols; k0 += bk) {
        const int stage = (k0 / bk) & 1;
        // 2 级：先等前一组，再发本组（与生产核同序）
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        for (int idx = tid; idx < 32 * (bk / 32); idx += (int)blockDim.x) {
            const int r = idx / (bk / 32);
            const int j = idx % (bk / 32);
            const unsigned char* g0 = w0 + base + (size_t)r * (cols / 2) + k0 / 2 + j * 16;
            const unsigned char* g1 = w1 + base + (size_t)r * (cols / 2) + k0 / 2 + j * 16;
            const uint32_t d0 = (uint32_t)__cvta_generic_to_shared(&s0[(stage * 32 + r) * bstride + j * 16]);
            const uint32_t d1 = (uint32_t)__cvta_generic_to_shared(&s1[(stage * 32 + r) * bstride + j * 16]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d0), "l"(g0));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d1), "l"(g1));
        }
        asm volatile("cp.async.commit_group;\n");
        __syncthreads();
        acc ^= (uint32_t)s0[stage * 32 * bstride + tid] ^ (uint32_t)s1[stage * 32 * bstride + tid];
    }
    asm volatile("cp.async.wait_group 0;\n");
    if (acc == 0xdeadbeefu) out[0] = acc;
}
"#;

#[test]
fn moe_expert_gu_bandwidth() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    eprintln!("[gu-bw] device = {}", ctx.name().unwrap_or_default());

    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        SRC,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .expect("nvrtc");
    let module = ctx.load_module(ptx).expect("mod");
    let f_ref = module.load_function("stream_ref").expect("ref");
    let f_tile = module.load_function("stream_tile").expect("tile");
    let f_dyn = module.load_function("stream_tile_dyn").expect("tile_dyn");

    const H: usize = 2048;
    const I: usize = 512;
    const E: usize = 256;
    const D: usize = 34;
    let bytes = 2.0 * D as f64 * (I * H / 2) as f64; // gate+up 两个 bank 的 D 个专家

    // 权重 bank：E 个专家 × I 行 × H/2 字节（与生产同布局）
    let mut w0 = unsafe { stream.alloc::<u8>(E * I * (H / 2)) }.unwrap();
    let mut w1 = unsafe { stream.alloc::<u8>(E * I * (H / 2)) }.unwrap();
    let mut out = unsafe { stream.alloc::<u32>(8) }.unwrap();
    let pat: Vec<u8> = (0..E * I * (H / 2)).map(|i| (i as u8) ^ 0x5A).collect();
    stream.memcpy_htod(&pat, &mut w0).unwrap();
    stream.memcpy_htod(&pat, &mut w1).unwrap();
    let (w0p, _) = w0.device_ptr(&stream);
    let (w1p, _) = w1.device_ptr(&stream);
    let (outp, _) = out.device_ptr(&stream);

    let time = |f: &mut dyn FnMut(), iters: usize| -> f64 {
        for _ in 0..5 {
            f();
        }
        stream.synchronize().unwrap();
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                f();
            }
            stream.synchronize().unwrap();
            best = best.min(t0.elapsed().as_secs_f64());
        }
        best * 1e6 / iters as f64
    };
    let report = |label: &str, us: f64| {
        eprintln!(
            "[gu-bw] {label:28} {us:7.2} µs ⇒ {:6.1} GB/s ({:4.1}% of 936)",
            bytes / (us * 1e-6) / 1e9,
            bytes / (us * 1e-6) / 936e9 * 100.0
        );
    };

    // ① 纯流读（34 个专家的两个 bank = 35.6 MB，但不按专家分段 → 连续）
    {
        let n4 = (D * I * (H / 2) / 16) as i64;
        let (gx, bd) = (1024u32, 128u32);
        let mut l = || unsafe {
            stream
                .launch_builder(&f_ref)
                .arg(&w0p)
                .arg(&n4)
                .arg(&outp)
                .launch(LaunchConfig {
                    grid_dim: (gx, 1, 1),
                    block_dim: (bd, 1, 1),
                    shared_mem_bytes: 0,
                })
                .expect("launch");
            stream
                .launch_builder(&f_ref)
                .arg(&w1p)
                .arg(&n4)
                .arg(&outp)
                .launch(LaunchConfig {
                    grid_dim: (gx, 1, 1),
                    block_dim: (bd, 1, 1),
                    shared_mem_bytes: 0,
                })
                .expect("launch");
        };
        let us = time(&mut l, 100);
        report("① float4 流读（2 核 = 同字节）", us);
    }

    // ② / ③ tile 流（生产同形：grid=(512/32, D)）
    for bk in [128usize, 256] {
        let bstride = bk / 2 + 16;
        let smem = 4 * 32 * bstride; // 2 banks × 2 stages
        let mut l = || unsafe {
            stream
                .launch_builder(&f_tile)
                .arg(&w0p)
                .arg(&w1p)
                .arg(&(I as i32))
                .arg(&(H as i32))
                .arg(&(bk as i32))
                .arg(&outp)
                .launch(LaunchConfig {
                    grid_dim: ((I / 32) as u32, D as u32, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: smem as u32,
                })
                .expect("launch");
        };
        let us = time(&mut l, 100);
        report(&format!("② tile 流 BK={bk}（{smem} B smem）"), us);
    }

    // ③ down 投影形状（rows=2048 out, cols=512 k）：生产档 vs 候选档
    {
        const DR: usize = 2048; // down 的输出行（H）
        const DC: usize = 512; // down 的 K（intermediate）
        let db = 2.0 * D as f64 * (DR * DC / 2) as f64; // 两个 bank？down 只有一个矩阵
        let db1 = D as f64 * (DR * DC / 2) as f64;
        let _ = db;
        for (bn, bk, threads) in [(128usize, 64usize, 256u32), (32, 512, 128), (64, 512, 128)] {
            let bstride = bk / 2 + 16;
            let smem = 2 * bn * bstride;
            let mut l = || unsafe {
                stream
                    .launch_builder(&f_dyn)
                    .arg(&w0p)
                    .arg(&w1p)
                    .arg(&(DR as i32))
                    .arg(&(DC as i32))
                    .arg(&(bn as i32))
                    .arg(&(bk as i32))
                    .arg(&outp)
                    .launch(LaunchConfig {
                        grid_dim: ((DR / bn) as u32, D as u32, 1),
                        block_dim: (threads, 1, 1),
                        shared_mem_bytes: smem as u32,
                    })
                    .expect("launch");
            };
            let us = time(&mut l, 100);
            eprintln!(
                "[gu-bw] ③ down 形状 bn={bn:3} bk={bk:3} ({:3} B 行) th={threads}: {us:7.2} µs ⇒ {:6.1} GB/s ({:4.1}%) [单 bank]",
                bk / 2,
                db1 / (us * 1e-6) / 1e9,
                db1 / (us * 1e-6) / 936e9 * 100.0
            );
        }
    }
}
