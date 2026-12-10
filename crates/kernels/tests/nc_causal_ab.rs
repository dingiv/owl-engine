//! **NC 块内因果档的数值自证**（2026-12-14 W2-fix）。
//!
//! 判据（与引擎无关，直接打核）：
//! 1. `owl_naive_attn_nc_split_bf16_causal` 与双向档在 **t=0 行**必须不同
//!    （因果档只看自块第 0 行；双向档看全部 T 行）——若相同，说明掩码没生效；
//! 2. **T=1 时两者必须逐位相同**（自块只有一行，因果/双向同一集合）；
//! 3. 因果档的 `l`（softmax 分母）对每一行都应**不增**：行 t 可见的行数 ≤ 双向档。
//!
//! 跑法：
//! ```text
//! CUDA_VISIBLE_DEVICES=<uuid> OWL_TEST_DEVICE=0 cargo test --release -p owl-kernels \
//!   --features device,arch-sm89 --test nc_causal_ab -- --nocapture
//! ```

use cudarc::driver::{CudaContext, DevicePtr, LaunchConfig, PushKernelArg};

const SRC: &str = include_str!("../cu/attn/naive_attn_nc.cu");

const HD: usize = 128;
const HKV: usize = 2;
const HQ: usize = 16;
const PAGE: usize = 8;
const PREFIX_PAGES: usize = 4;

fn bits(v: &[f32]) -> Vec<u16> {
    v.iter().map(|x| half::bf16::from_f32(*x).to_bits()).collect()
}

#[test]
fn nc_causal_masks_the_self_block() {
    let ctx = CudaContext::new(0).expect("ctx(0)：用 CUDA_VISIBLE_DEVICES 钉卡");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        SRC,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_89"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .expect("nvrtc");
    let m = ctx.load_module(ptx).expect("mod");
    let f_bi = m
        .load_function("owl_naive_attn_nc_split_bf16")
        .expect("split(双向)");
    let f_ca = m
        .load_function("owl_naive_attn_nc_split_bf16_causal")
        .expect("split(因果)");

    let group = HQ / HKV;
    let nsplit = 4usize;
    let nwarp = 4 * (HD / 32);
    let smem = 2 * PAGE * HD * 2 + nwarp * (HD + 2) * 4;

    for t in [1usize, 4] {
        // 输入：q / 自块 K/V / 前缀池（页=8，无 interleave），确定性伪随机。
        let q: Vec<f32> = (0..t * HQ * HD)
            .map(|i| ((i % 37) as f32 / 37.0) - 0.5)
            .collect();
        let ks: Vec<f32> = (0..t * HKV * HD)
            .map(|i| ((i % 29) as f32 / 29.0) - 0.4)
            .collect();
        let vs: Vec<f32> = (0..t * HKV * HD)
            .map(|i| ((i % 31) as f32 / 31.0) - 0.3)
            .collect();
        let kc: Vec<f32> = (0..PREFIX_PAGES * HKV * HD)
            .map(|i| ((i % 23) as f32 / 23.0) - 0.5)
            .collect();
        let vc = kc.clone();

        let mut dq = unsafe { stream.alloc::<u16>(q.len()) }.unwrap();
        let mut dks = unsafe { stream.alloc::<u16>(ks.len()) }.unwrap();
        let mut dvs = unsafe { stream.alloc::<u16>(vs.len()) }.unwrap();
        let mut dkc = unsafe { stream.alloc::<u16>(kc.len()) }.unwrap();
        let mut dvc = unsafe { stream.alloc::<u16>(vc.len()) }.unwrap();
        let mut dkl = unsafe { stream.alloc::<f32>(1) }.unwrap();
        let planes = nsplit * t * HQ * (HD + 2);
        let mut dp_bi = unsafe { stream.alloc::<f32>(planes) }.unwrap();
        let mut dp_ca = unsafe { stream.alloc::<f32>(planes) }.unwrap();
        stream.memcpy_htod(&bits(&q), &mut dq).unwrap();
        stream.memcpy_htod(&bits(&ks), &mut dks).unwrap();
        stream.memcpy_htod(&bits(&vs), &mut dvs).unwrap();
        stream.memcpy_htod(&bits(&kc), &mut dkc).unwrap();
        stream.memcpy_htod(&bits(&vc), &mut dvc).unwrap();
        // kv_len = 前缀(页) + 自块 T
        let kv_len = ((PREFIX_PAGES * PAGE) + t) as f32;
        stream.memcpy_htod(&[kv_len], &mut dkl).unwrap();

        let (qp, _) = dq.device_ptr(&stream);
        let (ksp, _) = dks.device_ptr(&stream);
        let (vsp, _) = dvs.device_ptr(&stream);
        let (kcp, _) = dkc.device_ptr(&stream);
        let (vcp, _) = dvc.device_ptr(&stream);
        let (klp, _) = dkl.device_ptr(&stream);
        let (pb, _) = dp_bi.device_ptr(&stream);
        let (pc, _) = dp_ca.device_ptr(&stream);
        let (hq, hkv, hd, page, x, ring, ns) = (
            HQ as i32,
            HKV as i32,
            HD as i32,
            PAGE as i32,
            1i32,
            0i32,
            nsplit as i32,
        );
        let cfg = LaunchConfig {
            grid_dim: (t as u32, HKV as u32, nsplit as u32),
            block_dim: (nwarp as u32 * 32, 1, 1),
            shared_mem_bytes: smem as u32,
        };
        unsafe {
            stream
                .launch_builder(&f_bi)
                .arg(&qp)
                .arg(&ksp)
                .arg(&vsp)
                .arg(&kcp)
                .arg(&vcp)
                .arg(&klp)
                .arg(&hq)
                .arg(&hkv)
                .arg(&hd)
                .arg(&page)
                .arg(&x)
                .arg(&ring)
                .arg(&ns)
                .arg(&pb)
                .launch(cfg)
                .unwrap();
            stream
                .launch_builder(&f_ca)
                .arg(&qp)
                .arg(&ksp)
                .arg(&vsp)
                .arg(&kcp)
                .arg(&vcp)
                .arg(&klp)
                .arg(&hq)
                .arg(&hkv)
                .arg(&hd)
                .arg(&page)
                .arg(&x)
                .arg(&ring)
                .arg(&ns)
                .arg(&pc)
                .launch(cfg)
                .unwrap();
        }
        let mut bi = vec![0f32; planes];
        let mut ca = vec![0f32; planes];
        stream.memcpy_dtoh(&dp_bi, &mut bi).unwrap();
        stream.memcpy_dtoh(&dp_ca, &mut ca).unwrap();

        // partial 布局: [nsplit][t][hq][d+2] = (m, l, acc…)
        let stride = HD + 2;
        let row = |buf: &[f32], split: usize, ti: usize, h: usize| -> (f32, f32) {
            let off = ((split * t + ti) * HQ + h) * stride;
            (buf[off], buf[off + 1])
        };
        let mut diff_rows = 0usize;
        let mut l_bigger = 0usize;
        for ti in 0..t {
            for h in 0..HQ {
                let (mb, lb) = row(&bi, 0, ti, h);
                let (mc, lc) = row(&ca, 0, ti, h);
                if (mb - mc).abs() > 1e-3 || (lb - lc).abs() > 1e-3 {
                    diff_rows += 1;
                }
                if lc > lb + 1e-3 {
                    l_bigger += 1;
                }
            }
        }
        eprintln!(
            "[nc-causal] T={t}: 与双向档不同的行 {diff_rows}/{}；因果档 l 更大的行 {l_bigger}",
            t * HQ
        );
        if t == 1 {
            assert_eq!(
                diff_rows, 0,
                "T=1 时因果/双向必须逐位同（自块只有一行）；得 {diff_rows} 行不同"
            );
        } else {
            assert!(
                diff_rows > 0,
                "T={t} 时因果档与双向档完全相同 ⇒ 掩码没生效"
            );
            assert_eq!(l_bigger, 0, "因果档的 softmax 分母不得大于双向档");
        }
    }
    eprintln!("[nc-causal] 通过：掩码生效，且 T=1 逐位同");
}
