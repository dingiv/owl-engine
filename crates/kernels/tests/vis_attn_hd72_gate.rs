//! 视觉塔 hd72 注意力门（padded 80 通用路径）。
//!
//! 走生产路由 `flash_attn_varlen_f16` → `owl_fa2_varlen_fwd_f16`（hd72 臂），
//! 覆盖单图 + 多图、非 tile 整数倍序列长度，与 CPU f32 参考对拍。
//! 形状全部由运行时 rows/heads/head_dim/cu_seqlens 推导，不写死分辨率。
#![cfg(feature = "device")]

mod fi_support;
use fi_support::{f16_to_f32, TestRes};
use owl_macros::owl_test;

fn lcg_f16(n: usize, seed: u32) -> Vec<u16> {
    (0..n)
        .map(|i| {
            let x = seed
                .wrapping_mul(0x9E37_79B9)
                .wrapping_add((i as u32).wrapping_mul(0x85EB_CA6B));
            half::f16::from_f32(((x & 0xFFFF) as f32 / 65535.0 - 0.5) * 2.0).to_bits()
        })
        .collect()
}
fn f16s(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn cpu_ref(q: &[u16], k: &[u16], v: &[u16], lens: &[usize], heads: usize, hd: usize, scale: f32) -> Vec<f32> {
    let total: usize = lens.iter().sum();
    let mut out = vec![0f32; total * heads * hd];
    let mut base = 0usize;
    for &len in lens {
        for h in 0..heads {
            for i in 0..len {
                let qi = ((base + i) * heads + h) * hd;
                let mut score = vec![0f32; len];
                let mut mx = f32::NEG_INFINITY;
                for j in 0..len {
                    let kj = ((base + j) * heads + h) * hd;
                    let mut dot = 0f32;
                    for d in 0..hd {
                        dot += f16_to_f32(q[qi + d]) * f16_to_f32(k[kj + d]);
                    }
                    score[j] = dot * scale;
                    mx = mx.max(score[j]);
                }
                let mut sum = 0f32;
                for sj in score.iter_mut() {
                    *sj = (*sj - mx).exp();
                    sum += *sj;
                }
                for j in 0..len {
                    let vj = ((base + j) * heads + h) * hd;
                    let w = score[j] / sum;
                    for d in 0..hd {
                        out[qi + d] += w * f16_to_f32(v[vj + d]);
                    }
                }
            }
        }
        base += len;
    }
    out
}

#[owl_test(gpu)]
fn vis_attn_hd72_padded80_generic_shapes_match_cpu() {
    let mut res = TestRes::new(owl_cuda::test_device_ordinal());
    let heads = 2usize;
    let hd = 72usize;
    let scale = 1.0f32 / (hd as f32).sqrt();
    for lens in [vec![64usize], vec![129usize], vec![64usize, 129usize, 257usize]] {
        let total: usize = lens.iter().sum();
        let n = total * heads * hd;
        let q = lcg_f16(n, 11);
        let k = lcg_f16(n, 22);
        let v = lcg_f16(n, 33);
        let qb = res.upload(&f16s(&q));
        let kb = res.upload(&f16s(&k));
        let vb = res.upload(&f16s(&v));
        let ob = res.zeros(n * 2);
        let lse = res.zeros(heads * total * 4);
        let mut cu_host = vec![0i32];
        for &l in &lens {
            cu_host.push(cu_host.last().unwrap() + l as i32);
        }
        let cu_bytes: Vec<u8> = cu_host.iter().flat_map(|x| x.to_le_bytes()).collect();
        let cub = res.upload(&cu_bytes);
        let (qp, kp, vp, op, lp, cup) = (
            res.ptr(qb.id),
            res.ptr(kb.id),
            res.ptr(vb.id),
            res.ptr(ob.id),
            res.ptr(lse.id),
            res.ptr(cub.id),
        );
        let max_len = *lens.iter().max().unwrap() as i32;
        let rc = unsafe {
            owl_kernels::family::flashinfer::owl_fa2_varlen_fwd_f16(
                qp as *const _,
                kp as *const _,
                vp as *const _,
                op as *mut _,
                lp as *mut f32,
                cup as *mut i32,
                lens.len() as i32,
                total as i32,
                max_len,
                heads as i32,
                hd as i32,
                scale,
                res.stream.cu_stream() as *mut std::ffi::c_void,
            )
        };
        assert_eq!(rc, 0, "FA2 hd72 launch rc={rc}");
        res.stream.synchronize().expect("sync");
        let got_u16 = res.take_u16(ob.id);
        let got: Vec<f32> = got_u16.iter().map(|&x| f16_to_f32(x)).collect();
        let want = cpu_ref(&q, &k, &v, &lens, heads, hd, scale);
        let mut max_abs = 0f32;
        let mut max_ref = 0f32;
        for (g, w) in got.iter().zip(want.iter()) {
            assert!(g.is_finite(), "非有限输出");
            max_abs = max_abs.max((g - w).abs());
            max_ref = max_ref.max(w.abs());
        }
        let rel = max_abs / max_ref.max(1e-6);
        assert!(rel < 3e-3, "lens={lens:?} max_abs={max_abs:.3e} max_ref={max_ref:.3e} rel={rel:.3e}");
    }
}
