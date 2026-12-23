//! **router + rank 铺平单发 与「router + rank_plan 两发」的逐 bit 对拍**
//! （2026-12-14 刀 MoE 控制面）。
//!
//! 被测：`owl_moe_router_rank_f32`（`cu/elems/moe_router.cu`）
//! 参照：`owl_moe_router_f32`（`use_scratch=1`，写 weights/ids/off）+ `owl_moe_rank_plan_f32`
//!       （`cu/elems/moe_dispatch.cu`，写 disp/inv/off）
//!
//! 判据：**weights / ids / disp / inv / off 五件逐 bit 相同**（off 取 rank_plan 的那份，
//! 因为单发核的 off 与它同算法、同整数）。T ∈ {1,3,8}，E=256，K=8（生产几何）。
//!
//! 跑法：
//! ```bash
//! CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=1 cargo test --release \
//!   -p owl-kernels --test moe_router_rank_parity -- --nocapture
//! ```

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

/// nvrtc 的默认 include 里没有 C++ 标准库 ⇒ 这里把只给 nvcc 用的
/// `#include <cstdint>` 去掉（该文件一个 stdint 类型都没用到，语义不变）。
fn compile(ctx: &Arc<CudaContext>, src: &str, entry: &str) -> CudaFunction {
    // nvrtc 的裸环境里没有 `<cstdint>`/`<math.h>`；本文件两个都用不到：
    //   · stdint 一型未用；`INFINITY` 只当「−∞ 初值」，用 FLT_MAX 宏等价
    //     （任何 logit 都比它大 ⇒ 归约结果逐位同）。
    let src = format!(
        "#define INFINITY 3.402823466e+38f\n{}",
        src.replace("#include <cstdint>", "")
    );
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        &src,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .unwrap_or_else(|e| panic!("nvrtc {entry}: {e}"));
    ctx.load_module(ptx)
        .expect("module")
        .load_function(entry)
        .expect("fn")
}

fn cfg(grid: (u32, u32, u32), block: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: grid,
        block_dim: (block, 1, 1),
        shared_mem_bytes: 0,
    }
}

#[test]
fn router_rank_matches_two_launches() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let f_router = compile(
        &ctx,
        include_str!("../cu/elems/moe_router.cu"),
        "owl_moe_router_f32",
    );
    let f_rank = compile(
        &ctx,
        include_str!("../cu/elems/moe_router.cu"),
        "owl_moe_router_rank_f32",
    );
    let f_rk = compile(
        &ctx,
        include_str!("../cu/elems/moe_dispatch.cu"),
        "owl_moe_rank_plan_f32",
    );

    const E: usize = 256;
    const K: usize = 8;
    for &t in &[1usize, 3, 8] {
        let slots = t * K;
        let logits: Vec<f32> = (0..t * E)
            .map(|i| (((i * 37) % 211) as f32 - 105.0) * 0.013)
            .collect();

        let mut dlogits = unsafe { stream.alloc::<f32>(t * E) }.unwrap();
        stream.memcpy_htod(&logits, &mut dlogits).unwrap();

        // ---- 参照：router(use_scratch=1) + rank_plan ----
        let mut dscratch_a = unsafe { stream.alloc::<i32>(E + 1) }.unwrap();
        stream.memset_zeros(&mut dscratch_a).unwrap();
        let dout_a = unsafe { stream.alloc::<f32>(2 * slots + E + 1) }.unwrap();
        let ddisp_a = unsafe { stream.alloc::<f32>(3 * slots) }.unwrap();
        let dinv_a = unsafe { stream.alloc::<u32>(slots) }.unwrap();
        let droute_a = unsafe { stream.alloc::<f32>(slots) }.unwrap();
        let doff_a = unsafe { stream.alloc::<f32>(E + 1) }.unwrap();

        // ---- 被测：单发 ----
        let mut dscratch_b = unsafe { stream.alloc::<i32>(E + 1) }.unwrap();
        stream.memset_zeros(&mut dscratch_b).unwrap();
        let dw_b = unsafe { stream.alloc::<f32>(slots) }.unwrap();
        let di_b = unsafe { stream.alloc::<f32>(slots) }.unwrap();
        let ddisp_b = unsafe { stream.alloc::<f32>(3 * slots) }.unwrap();
        let dinv_b = unsafe { stream.alloc::<u32>(slots) }.unwrap();
        let droute_b = unsafe { stream.alloc::<f32>(slots) }.unwrap();
        let doff_b = unsafe { stream.alloc::<f32>(E + 1) }.unwrap();

        let (lp, _) = dlogits.device_ptr(&stream);
        let (sa, _) = dscratch_a.device_ptr(&stream);
        let (oa, _) = dout_a.device_ptr(&stream);
        let (da, _) = ddisp_a.device_ptr(&stream);
        let (ia, _) = dinv_a.device_ptr(&stream);
        let (ra, _) = droute_a.device_ptr(&stream);
        let (fa, _) = doff_a.device_ptr(&stream);
        let (sb, _) = dscratch_b.device_ptr(&stream);
        let (wb, _) = dw_b.device_ptr(&stream);
        let (ib, _) = di_b.device_ptr(&stream);
        let (db, _) = ddisp_b.device_ptr(&stream);
        let (ivb, _) = dinv_b.device_ptr(&stream);
        let (rtb, _) = droute_b.device_ptr(&stream);
        let (fb, _) = doff_b.device_ptr(&stream);

        let (ti, ei, ki) = (t as i32, E as i32, K as i32);
        let (norm, use_scr) = (1i32, 1i32);
        unsafe {
            stream
                .launch_builder(&f_router)
                .arg(&lp)
                .arg(&sa)
                .arg(&oa)
                .arg(&ti)
                .arg(&ei)
                .arg(&ei) // lstride = E
                .arg(&ki)
                .arg(&norm)
                .arg(&use_scr)
                .launch(cfg((t as u32, 1, 1), 256))
                .expect("router");
            // ids 段 = out[t*k .. 2*t*k]，weights 段 = out[0 .. t*k]
            let ids_ptr = oa + (slots * 4) as u64;
            stream
                .launch_builder(&f_rk)
                .arg(&ids_ptr)
                .arg(&oa)
                .arg(&da)
                .arg(&ia)
                .arg(&ra)
                .arg(&fa)
                .arg(&(slots as i32))
                .arg(&ei)
                .arg(&ki)
                .launch(cfg((1, 1, 1), 256))
                .expect("rank_plan");
            stream
                .launch_builder(&f_rank)
                .arg(&lp)
                .arg(&sb)
                .arg(&wb)
                .arg(&ib)
                .arg(&db)
                .arg(&ivb)
                .arg(&rtb)
                .arg(&fb)
                .arg(&ti)
                .arg(&ei)
                .arg(&ei)
                .arg(&ki)
                .arg(&norm)
                .launch(cfg((t as u32, 1, 1), 256))
                .expect("router_rank");
        }
        stream.synchronize().unwrap();

        let mut out_a = vec![0f32; 2 * slots + E + 1];
        let mut w_b = vec![0f32; slots];
        let mut i_b = vec![0f32; slots];
        let mut disp_a = vec![0f32; 3 * slots];
        let mut disp_b = vec![0f32; 3 * slots];
        let mut inv_a = vec![0u32; slots];
        let mut inv_b = vec![0u32; slots];
        let mut off_a = vec![0f32; E + 1];
        let mut off_b = vec![0f32; E + 1];
        let mut route_a = vec![0f32; slots];
        let mut route_b = vec![0f32; slots];
        stream.memcpy_dtoh(&dout_a, &mut out_a).unwrap();
        stream.memcpy_dtoh(&dw_b, &mut w_b).unwrap();
        stream.memcpy_dtoh(&di_b, &mut i_b).unwrap();
        stream.memcpy_dtoh(&ddisp_a, &mut disp_a).unwrap();
        stream.memcpy_dtoh(&ddisp_b, &mut disp_b).unwrap();
        stream.memcpy_dtoh(&dinv_a, &mut inv_a).unwrap();
        stream.memcpy_dtoh(&dinv_b, &mut inv_b).unwrap();
        stream.memcpy_dtoh(&doff_a, &mut off_a).unwrap();
        stream.memcpy_dtoh(&doff_b, &mut off_b).unwrap();
        stream.memcpy_dtoh(&droute_a, &mut route_a).unwrap();
        stream.memcpy_dtoh(&droute_b, &mut route_b).unwrap();

        let bits = |x: f32| x.to_bits();
        let n_w = out_a[..slots]
            .iter()
            .zip(&w_b)
            .filter(|(a, b)| bits(**a) != bits(**b))
            .count();
        let n_i = out_a[slots..2 * slots]
            .iter()
            .zip(&i_b)
            .filter(|(a, b)| bits(**a) != bits(**b))
            .count();
        let n_d = disp_a
            .iter()
            .zip(&disp_b)
            .filter(|(a, b)| bits(**a) != bits(**b))
            .count();
        let n_v = inv_a.iter().zip(&inv_b).filter(|(a, b)| a != b).count();
        let n_o = off_a
            .iter()
            .zip(&off_b)
            .filter(|(a, b)| bits(**a) != bits(**b))
            .count();
        let n_r = route_a
            .iter()
            .zip(&route_b)
            .filter(|(a, b)| bits(**a) != bits(**b))
            .count();
        eprintln!(
            "[moe-router-rank] T={t} slots={slots} → 差异 w={n_w} ids={n_i} disp={n_d} inv={n_v} route={n_r} off={n_o}（off[E]={}/{}）",
            off_a[E], off_b[E]
        );
        assert_eq!(off_a[E] as usize, slots, "参照 off[E] 应为 slots");
        assert_eq!(
            n_w + n_i + n_d + n_v + n_r + n_o,
            0,
            "T={t}: 单发与两发不是逐 bit 相同"
        );
    }
}
