//! **split indexer 的可复现性门（A6 定位，2026-12-15）**
//!
//! 线索：A6（跨进程 turn1 不确定）的 prefill 切分是 **704 + 2**，而
//! `qsa_gpu::indexer_select_paged` 在 `t <= 8 && gmax ∈ 1024..=4096` 时走
//! `owl_qsa_indexer_select_paged_split_{f16,f32}` —— 该核用
//! **每 token 的 `ctr[t]` 原子计数器当跨 CTA 软件栅栏**（score 段 / rank 段 / 展开段
//! 三段 + 自旋 `__nanosleep`）。这类"自旋栅栏"对常驻性与访存可见性极敏感 ⇒
//! 先验它就是非确定的那一个。
//!
//! 本门：同一份输入**连发 N 次**（同进程内），每次都与第 1 次逐位比
//! `selection` / `valid`。**任何一次不同 ⇒ 该核非确定**（与"跨进程/跨轮"无关，
//! 是本核自己的问题）。
//!
//! 跑法：
//! `CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=0 cargo test --release -p owl-kernels \
//!    --features device,arch-sm86 --test qsa_indexer_split_repeat -- --nocapture`

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

// 生产档几何（Qwen4：compress 4 / budget 512 / idx dim 256 / ctx 8192 ⇒ gmax 2048）
const HQ: usize = 16;
const D: usize = 256;
const COMPRESS: usize = 4;
const BUDGET: usize = 512;
const GB: usize = BUDGET / COMPRESS; // 128
const W: usize = BUDGET + COMPRESS - 1;
const BLOCKS: usize = 64;
const STATES: usize = 8; // page 32 / compress 4
const GMAX: usize = BLOCKS * STATES; // 512 → 不在 split 档

fn compile(ctx: &Arc<CudaContext>) -> (CudaFunction, CudaFunction) {
    let src = include_str!("../cu/attn/qsa_indexer.cu");
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        src,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .expect("nvrtc(qsa_indexer)");
    let module = ctx.load_module(ptx).expect("module");
    (
        module
            .load_function("owl_qsa_indexer_select_paged_split_f16")
            .expect("split"),
        module
            .load_function("owl_qsa_indexer_select_paged_f16")
            .expect("small"),
    )
}

#[test]
fn qsa_indexer_split_is_repeatable() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let (f_split, f_small) = compile(&ctx);

    // T=2（= A6 实测的尾块）+ T=5（既有门档）两档；gmax 取 2048（split 档内）。
    for &(t, gmax, blocks) in &[(2usize, 2048usize, 256usize), (5, 2048, 256)] {
        let w = W;
        let qh: Vec<u16> = (0..t * HQ * D)
            .map(|i| half::f16::from_f32(((i % 97) as f32 / 97.0 - 0.5) * 0.2).to_bits())
            .collect();
        let kh: Vec<u16> = (0..gmax * D)
            .map(|i| half::f16::from_f32(((i % 89) as f32 / 89.0 - 0.5) * 0.3).to_bits())
            .collect();
        let bt: Vec<i32> = (0..blocks as i32).collect();
        let t2r = vec![0i32; t];
        let vis_node = (gmax * COMPRESS).min(4096);
        let vis = vec![(vis_node / COMPRESS) as i32; t];
        let pos = vec![(vis_node - 1) as i32; t];

        let mut dq = unsafe { stream.alloc::<u16>(t * HQ * D) }.unwrap();
        let mut dk = unsafe { stream.alloc::<u16>(gmax * D) }.unwrap();
        let mut dbt = unsafe { stream.alloc::<i32>(blocks) }.unwrap();
        let mut dt2r = unsafe { stream.alloc::<i32>(t) }.unwrap();
        let mut dvis = unsafe { stream.alloc::<i32>(t) }.unwrap();
        let mut dpos = unsafe { stream.alloc::<i32>(t) }.unwrap();
        stream.memcpy_htod(&qh, &mut dq).unwrap();
        stream.memcpy_htod(&kh, &mut dk).unwrap();
        stream.memcpy_htod(&bt, &mut dbt).unwrap();
        stream.memcpy_htod(&t2r, &mut dt2r).unwrap();
        stream.memcpy_htod(&vis, &mut dvis).unwrap();
        stream.memcpy_htod(&pos, &mut dpos).unwrap();
        let mut scores = unsafe { stream.alloc::<f32>(t * gmax) }.unwrap();
        let mut sel = unsafe { stream.alloc::<i32>(t * GB) }.unwrap();
        let mut ctr = unsafe { stream.alloc::<u32>(t) }.unwrap();
        let mut dsel = unsafe { stream.alloc::<i32>(t * w) }.unwrap();
        let mut dval = unsafe { stream.alloc::<i32>(t) }.unwrap();

        let splits = 8u32;
        let smem = (gmax * 4 + HQ * D * 4) as u32;
        let mut base: Option<(Vec<i32>, Vec<i32>)> = None;
        let mut bad = 0usize;
        for it in 0..64 {
            stream.memset_zeros(&mut ctr).unwrap();
            let (qp, _) = dq.device_ptr(&stream);
            let (kp, _) = dk.device_ptr(&stream);
            let (btp, _) = dbt.device_ptr(&stream);
            let (t2rp, _) = dt2r.device_ptr(&stream);
            let (visp, _) = dvis.device_ptr(&stream);
            let (posp, _) = dpos.device_ptr(&stream);
            let (sp, _) = scores.device_ptr(&stream);
            let (selp, _) = sel.device_ptr(&stream);
            let (ctrp, _) = ctr.device_ptr(&stream);
            let (op, _) = dsel.device_ptr(&stream);
            let (vp, _) = dval.device_ptr(&stream);
            unsafe {
                stream
                    .launch_builder(&f_split)
                    .arg(&qp)
                    .arg(&kp)
                    .arg(&btp)
                    .arg(&t2rp)
                    .arg(&visp)
                    .arg(&posp)
                    .arg(&(t as i32))
                    .arg(&(gmax as i32))
                    .arg(&(HQ as i32))
                    .arg(&(D as i32))
                    .arg(&(BUDGET as i32))
                    .arg(&(COMPRESS as i32))
                    .arg(&(w as i32))
                    .arg(&(STATES as i32))
                    .arg(&(blocks as i32))
                    .arg(&sp)
                    .arg(&selp)
                    .arg(&ctrp)
                    .arg(&op)
                    .arg(&vp)
                    .launch(LaunchConfig {
                        grid_dim: (t as u32, splits, 1),
                        block_dim: (1024, 1, 1),
                        shared_mem_bytes: smem,
                    })
                    .expect("launch split");
            }
            stream.synchronize().unwrap();
            let mut s = vec![0i32; t * w];
            let mut v = vec![0i32; t];
            stream.memcpy_dtoh(&dsel, &mut s).unwrap();
            stream.memcpy_dtoh(&dval, &mut v).unwrap();
            match &base {
                None => base = Some((s, v)),
                Some((bs, bv)) => {
                    if &s != bs || &v != bv {
                        bad += 1;
                        if bad <= 3 {
                            let diffs: Vec<usize> = s
                                .iter()
                                .zip(bs)
                                .enumerate()
                                .filter(|(_, (a, b))| a != b)
                                .map(|(i, _)| i)
                                .take(6)
                                .collect();
                            eprintln!(
                                "[split-repeat] T={t} gmax={gmax} 第 {it} 次与第 1 次不同：\
                                 selection 差异槽 {diffs:?}（valid {:?} vs {:?}）",
                                v, bv
                            );
                        }
                    }
                }
            }
        }
        // 与小核逐位对拍（同输入 ⇒ 语义必须一致）
        stream.memset_zeros(&mut ctr).unwrap();
        let (qp, _) = dq.device_ptr(&stream);
        let (kp, _) = dk.device_ptr(&stream);
        let (btp, _) = dbt.device_ptr(&stream);
        let (t2rp, _) = dt2r.device_ptr(&stream);
        let (visp, _) = dvis.device_ptr(&stream);
        let (posp, _) = dpos.device_ptr(&stream);
        let (op, _) = dsel.device_ptr(&stream);
        let (vp, _) = dval.device_ptr(&stream);
        unsafe {
            stream
                .launch_builder(&f_small)
                .arg(&qp)
                .arg(&kp)
                .arg(&btp)
                .arg(&t2rp)
                .arg(&visp)
                .arg(&posp)
                .arg(&(t as i32))
                .arg(&(gmax as i32))
                .arg(&(HQ as i32))
                .arg(&(D as i32))
                .arg(&(BUDGET as i32))
                .arg(&(COMPRESS as i32))
                .arg(&(w as i32))
                .arg(&(STATES as i32))
                .arg(&(blocks as i32))
                .arg(&op)
                .arg(&vp)
                .launch(LaunchConfig {
                    grid_dim: (t as u32, 1, 1),
                    block_dim: (1024, 1, 1),
                    shared_mem_bytes: (4 * (2 * gmax + D + GB)) as u32,
                })
                .expect("launch small");
        }
        stream.synchronize().unwrap();
        let mut s_small = vec![0i32; t * w];
        let mut v_small = vec![0i32; t];
        stream.memcpy_dtoh(&dsel, &mut s_small).unwrap();
        stream.memcpy_dtoh(&dval, &mut v_small).unwrap();
        let (bs, bv) = base.clone().expect("base");
        // 布局不同（tail 位置随实现）⇒ 比非负下标集合 + valid
        for row in 0..t {
            let mut a: Vec<i32> = bs[row * w..(row + 1) * w]
                .iter()
                .copied()
                .filter(|&x| x >= 0)
                .collect();
            let mut b: Vec<i32> = s_small[row * w..(row + 1) * w]
                .iter()
                .copied()
                .filter(|&x| x >= 0)
                .collect();
            a.sort_unstable();
            b.sort_unstable();
            assert_eq!(a, b, "T={t} row={row}: split 与 small 的下标集合不同");
        }
        assert_eq!(bv, v_small, "T={t}: split 与 small 的 valid 不同");
        eprintln!("[split-repeat] T={t} gmax={gmax} 64 次里与第 1 次不同 = {bad} 次");
        assert_eq!(
            bad, 0,
            "T={t}: split 核**不可复现**（{bad}/64 次不同）⇒ A6 根因"
        );
    }
}
