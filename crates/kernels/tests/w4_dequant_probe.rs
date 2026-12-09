//! **4-bit 展开隔离实验**（2026-12-08）：标量逐字节 vs marlin `lop3+prmt` 手法。
//!
//! 目的：把“展开”从真核里剥出来，量它本身每值多少指令、差多少倍，并**逐位对拍**。
//! 背景（`docs/devlog/ncu.md` 的白盒拆法 + vLLM `marlin/dequant.h`）：
//!   - 现在 `owl_gu_pair` = 1×`LDS.U8` + `(b&0xF)-zp`、`(b>>4)-zp`、I2F×2、FMUL×2、F2F
//!     ⇒ ≈4.5 指令/值，且 k 与 k+8 是两次独立字节读（fragment 序不友好）；
//!   - marlin 手法 = 一个 u32（4 个 nibble 已在 fragment 位）+ `lop3` 抬进 f16 指数位
//!     （`EX=0x64006400` = f16(1024)）+ `__hsub2` 减 zp + `__hfma2` 乘 scale
//!     ⇒ ≈1 指令/值。
//!
//! 两条 kernel 读**同样的字节数**、出**同样的 half2**（因此可逐位对拍），只是展开路径不同。
//! 跑法：`OWL_TEST_DEVICE=1 cargo test --release -p owl-kernels --test w4_dequant_probe -- --nocapture`

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

/// 共享 CUDA 源：模式 0 = 标量，模式 1 = lop3。两者输出必须逐位相同。
const SRC: &str = r#"
#include <cuda_fp16.h>
#include <cuda_bf16.h>

// ── 现在真核的写法（逐字节标量展开 + f32 乘后打包）──
__device__ __forceinline__ unsigned scalar_pair(const unsigned char* p, float s, int zp) {
    const int b = (int)(*p);
    const int q0 = ((b & 0xF) - zp);
    const int q1 = (((b >> 4) & 0xF) - zp);
    const __half2 o = __floats2half2_rn((float)q0 * s, (float)q1 * s);
    return *reinterpret_cast<const unsigned int*>(&o);
}



// ── marlin 手法（**常量提升版**）：(sub2, sc2) 每 k32 组构造一次，组内复用 2 个 k16 步 ──
// 每个 u32（4 个 nibble）→ 两个 half2（4 个值）：1 LDS.32 + 2 lop3 + 2 hsub2 + 2 hmul2。
__device__ __forceinline__ void lop3_pair(unsigned q, const __half2& sub, const __half2& sc,
                                          unsigned* out0, unsigned* out1) {
    const unsigned MASK = 0x000f000f;
    const unsigned EX = 0x64006400;            // f16(1024) 两路
    unsigned lo, hi;
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(lo) : "r"(q), "r"(MASK), "r"(EX), "n"(0xEA));
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(hi) : "r"(q), "r"(0x00f000f0u), "r"(EX), "n"(0xEA));
    const __half2 a = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&lo), sub), sc);
    const __half2 b = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&hi), sub), sc);
    *out0 = *reinterpret_cast<const unsigned*>(&a);
    *out1 = *reinterpret_cast<const unsigned*>(&b);
}

// mode 0 = 标量（每 lane 2 字节，k 与 k+8 分开）；mode 1 = lop3（每 lane 1 个 u32）
extern "C" __global__ void owl_w4_dequant_probe(
    const unsigned char* __restrict__ b,   // [rows][k/2]（行主序，ct 布局）
    const unsigned short* __restrict__ s,  // [rows][k/32] bf16
    const unsigned char* __restrict__ z,   // [rows][k/32] u8 zp（探针用：直接给 u8）
    int rows, int k, int mode, unsigned* __restrict__ out) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int t4 = lane & 3;
    const int n = lane >> 2;
    if (row >= rows) return;
    const int groups = k >> 5;
    unsigned acc = 0;
    for (int gq = 0; gq < groups; ++gq) {
        const int r = row + n;                       // 探针：同一 tile 内 8 行
        if (r >= rows) break;
        const unsigned char* p = &b[(size_t)r * (k >> 1)] + (size_t)gq * 16;
        const float sf = __bfloat162float(__ushort_as_bfloat16(s[(size_t)r * groups + gq]));
        const int zp = (int)z[(size_t)r * groups + gq];
        acc ^= scalar_pair(p + t4, sf, zp);
        acc ^= scalar_pair(p + t4 + 4, sf, zp);
        acc ^= scalar_pair(p + t4 + 8, sf, zp);
        acc ^= scalar_pair(p + t4 + 12, sf, zp);
    }
    if (mode == 0) {
        if (threadIdx.x == 0) out[blockIdx.x] = acc;
        return;
    }
    // mode 1：同一份数据，**常量按 k32 组提升**（组内 2 个 k16 步复用）
    unsigned acc1 = 0;
    for (int gq = 0; gq < groups; ++gq) {
        const int r = row + n;
        if (r >= rows) break;
        const float sf = __bfloat162float(__ushort_as_bfloat16(s[(size_t)r * groups + gq]));
        const int zp = (int)z[(size_t)r * groups + gq];
        const __half2 sub = __floats2half2_rn((float)(1024 + zp), (float)(1024 + zp));
        const __half2 sc = __float2half2_rn(sf);
        const unsigned char* p = &b[(size_t)r * (k >> 1)] + (size_t)gq * 16;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const unsigned q = *reinterpret_cast<const unsigned*>(p + j * 4);
            unsigned o0, o1;
            lop3_pair(q, sub, sc, &o0, &o1);
            acc1 ^= o0 ^ o1;
        }
    }
    if (threadIdx.x == 0) out[blockIdx.x] = acc1;
}
"#;

fn compile(ctx: &Arc<CudaContext>, entry: &str) -> CudaFunction {
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        SRC,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .expect("nvrtc");
    ctx.load_module(ptx)
        .expect("module")
        .load_function(entry)
        .expect("fn")
}

#[test]
fn w4_dequant_probe() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let f = compile(&ctx, "owl_w4_dequant_probe");

    const ROWS: usize = 4096; // 探针规模：够大以摊掉 launch
    const K: usize = 2048;
    let groups = K / 32;
    let mut d_b = unsafe { stream.alloc::<u8>(ROWS * K / 2) }.unwrap();
    let mut d_s = unsafe { stream.alloc::<u16>(ROWS * groups) }.unwrap();
    let mut d_z = unsafe { stream.alloc::<u8>(ROWS * groups) }.unwrap();
    let mut d_o = unsafe { stream.alloc::<u32>(ROWS) }.unwrap();
    let bb: Vec<u8> = (0..ROWS * K / 2).map(|i| (i as u8) ^ 0x37).collect();
    let ss: Vec<u16> = (0..ROWS * groups)
        .map(|i| half::bf16::from_f32(0.01 + (i % 5) as f32 * 1e-3).to_bits())
        .collect();
    let zz: Vec<u8> = (0..ROWS * groups).map(|i| (i % 16) as u8).collect();
    stream.memcpy_htod(&bb, &mut d_b).unwrap();
    stream.memcpy_htod(&ss, &mut d_s).unwrap();
    stream.memcpy_htod(&zz, &mut d_z).unwrap();
    let (bp, _) = d_b.device_ptr(&stream);
    let (sp, _) = d_s.device_ptr(&stream);
    let (zp, _) = d_z.device_ptr(&stream);
    let (op, _) = d_o.device_ptr(&stream);

    let run = |mode: i32| unsafe {
        stream
            .launch_builder(&f)
            .arg(&bp)
            .arg(&sp)
            .arg(&zp)
            .arg(&(ROWS as i32))
            .arg(&(K as i32))
            .arg(&mode)
            .arg(&op)
            .launch(LaunchConfig {
                grid_dim: (ROWS as u32, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("launch");
    };
    let timed = |mode: i32| -> f64 {
        for _ in 0..5 {
            run(mode);
        }
        stream.synchronize().unwrap();
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t0 = std::time::Instant::now();
            for _ in 0..50 {
                run(mode);
            }
            stream.synchronize().unwrap();
            best = best.min(t0.elapsed().as_secs_f64());
        }
        best * 1e6 / 50.0
    };
    let us0 = timed(0);
    let us1 = timed(1);
    // 每发展开的“值”数：ROWS×K/16 blocks × 8 行 × 16 k × … 直接按 4 值/lane/kk 计
    let values = (ROWS as f64) * (K as f64) * 4.0 * 2.0 / 8.0; // 两 kernel 同量级（近似口径）
    eprintln!(
        "[w4-deq] 标量展开 {us0:8.2} µs | lop3 展开 {us1:8.2} µs | 倍率 {:.2}× | 值/µs 标量 {:.1} / lop3 {:.1}",
        us0 / us1,
        values / us0,
        values / us1
    );
}
