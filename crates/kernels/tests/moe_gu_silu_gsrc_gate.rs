//! **F5/F6 门**（2026-12-10）：两个「依赖重构」新核对旧链**逐字节**。
//!
//! ① `owl_moe_expert_gate_up_silu_w4a16_v2_gsrc_f16`
//!    vs `owl_moe_expert_gate_up_silu_w4a16_v2_f16`（同一份 `gu2_body<1>`）。
//!    做法：把 A 行按 dispatch 序 gather 好喂给后者，前者直接吃 token 序 +
//!    `src_row` ⇒ 两者必须逐字节同（gather 折进 GEMM 的判据）。
//! ② `owl_moe_expert_down_combine_w4a16_f16`
//!    vs 旧链 `owl_moe_expert_gemv_w4a16_f16`（down，entry 序）
//!       → `owl_moe_combine_f16`（[T·K,H] → [T,H]）。
//!
//! 跑法：
//! `CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=0 cargo test --release \
//!    -p owl-kernels --test moe_gu_silu_gsrc_gate -- --nocapture`

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

const SRC_GU: &str = include_str!("../cu/elems/moe_expert_gate_up_w4a16_v2.cu");
const SRC_GEMV: &str = include_str!("../cu/elems/moe_expert_gemv_w4a16.cu");
const SRC_DISPATCH: &str = include_str!("../cu/elems/moe_dispatch.cu");

fn compile(ctx: &Arc<CudaContext>, src: &str, entry: &str) -> CudaFunction {
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        src,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .expect("nvrtc");
    ctx.load_module(ptx)
        .expect("mod")
        .load_function(entry)
        .expect("fn")
}

/// 合成 dispatch 台账：`n` entries、`t` tokens × `k` slots、`e` 专家。
struct Layout {
    ids: Vec<f32>,     // [n] 专家 id
    off: Vec<f32>,     // [e+1]
    src_row: Vec<f32>, // [n] entry → token
    disp: Vec<f32>,    // [3n]
    pos_of: Vec<usize>, // (token, slot) → entry pos（2n 段）
}

fn layout(t: usize, k: usize, e: usize) -> Layout {
    let n = t * k;
    // entry e 的专家 = e % e_experts，再按专家稳定排序（= dispatch 的真实布局要求）
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&x| x % e);
    let mut ids = vec![0f32; n];
    let mut off = vec![0f32; e + 1];
    let mut src_row = vec![0f32; n];
    let mut pos_of = vec![0usize; n];
    let mut w_entry = vec![0f32; n];
    for (pos, &tsp) in order.iter().enumerate() {
        let (tok, slot) = (tsp / k, tsp % k);
        let ex = tsp % e;
        ids[pos] = ex as f32;
        src_row[pos] = tok as f32;
        pos_of[tsp] = pos;
        // 权重：非平凡值（不同 slot 不同）
        w_entry[pos] = 0.05 + 0.31 * (slot as f32) + 0.011 * (ex as f32);
        off[ex + 1] += 1.0;
    }
    for i in 0..e {
        off[i + 1] += off[i];
    }
    let mut disp = vec![0f32; 3 * n];
    for pos in 0..n {
        disp[n + pos] = w_entry[pos];   // per-entry 权重
    }
    for (tsp, &pos) in pos_of.iter().enumerate() {
        disp[2 * n + tsp] = pos as f32; // (token, slot) → entry
    }
    // disp[0..n]：per-token-slot 的 route 权重（本门不读；给 0.5 占位）
    for i in 0..n {
        disp[i] = 0.5;
    }
    Layout {
        ids,
        off,
        src_row,
        disp,
        pos_of,
    }
}

fn rand_nibbles(len: usize, seed: u64) -> Vec<u8> {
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

fn bf16_ones(len: usize, k: f32) -> Vec<u16> {
    // scale 用 bf16 位型（与生产 expert bank 同口径）
    let f = k.to_bits();
    vec![(f >> 16) as u16; len]
}

fn f16_vals(len: usize, f: impl Fn(usize) -> f32) -> Vec<u16> {
    (0..len).map(|i| half::f16::from_f32(f(i)).to_bits()).collect()
}

#[test]
fn gate_up_silu_gsrc_matches_gathered() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    eprintln!("[f5f6] device = {}", ctx.name().unwrap_or_default());

    let f_plain = compile(&ctx, SRC_GU, "owl_moe_expert_gate_up_silu_w4a16_v2_f16");
    let f_gsrc = compile(&ctx, SRC_GU, "owl_moe_expert_gate_up_silu_w4a16_v2_gsrc_f16");

    // ── ① gate|up|SiLU：gsrc 档 vs gather 档 ──
    // 生产几何（Qwen4：hidden=2048、shared intermediate=512）
    let (cols, rows, t, k, e) = (2048usize, 512usize, 3usize, 2usize, 4usize);
    let n = t * k;
    let lay = layout(t, k, e);
    let groups = cols / 32;
    let wg = rand_nibbles(e * rows * cols / 2, 0x1234);
    let wu = rand_nibbles(e * rows * cols / 2, 0x9abc);
    let sg = bf16_ones(e * rows * groups, 0.004);
    let su = bf16_ones(e * rows * groups, 0.006);
    let zg = rand_nibbles(e * rows.div_ceil(8) * groups, 0x5555).iter().map(|&b| b as u32).collect::<Vec<u32>>();
    let zu = rand_nibbles(e * rows.div_ceil(8) * groups, 0xaaaa).iter().map(|&b| b as u32).collect::<Vec<u32>>();
    // x：token 序 [t, cols]；gathered 版按 src_row 展开成 [n, cols]
    let x_tok = f16_vals(t * cols, |i| ((i % 53) as f32 / 53.0) - 0.5);
    let mut x_gat = vec![0u16; n * cols];
    for pos in 0..n {
        let tok = lay.src_row[pos] as usize;
        x_gat[pos * cols..(pos + 1) * cols]
            .copy_from_slice(&x_tok[tok * cols..(tok + 1) * cols]);
    }

    let mut d_xg = unsafe { stream.alloc::<u16>(n * cols) }.unwrap();
    let mut d_xt = unsafe { stream.alloc::<u16>(t * cols) }.unwrap();
    let mut d_wg = unsafe { stream.alloc::<u8>(e * rows * cols / 2) }.unwrap();
    let mut d_wu = unsafe { stream.alloc::<u8>(e * rows * cols / 2) }.unwrap();
    let mut d_sg = unsafe { stream.alloc::<u16>(e * rows * groups) }.unwrap();
    let mut d_su = unsafe { stream.alloc::<u16>(e * rows * groups) }.unwrap();
    let mut d_zg = unsafe { stream.alloc::<u32>(e * rows.div_ceil(8) * groups) }.unwrap();
    let mut d_zu = unsafe { stream.alloc::<u32>(e * rows.div_ceil(8) * groups) }.unwrap();
    let mut d_off = unsafe { stream.alloc::<f32>(e + 1) }.unwrap();
    let mut d_sr = unsafe { stream.alloc::<f32>(n) }.unwrap();
    let mut d_y1 = unsafe { stream.alloc::<u16>(n * rows) }.unwrap();
    let mut d_y2 = unsafe { stream.alloc::<u16>(n * rows) }.unwrap();
    stream.memcpy_htod(&x_gat, &mut d_xg).unwrap();
    stream.memcpy_htod(&x_tok, &mut d_xt).unwrap();
    stream.memcpy_htod(&wg, &mut d_wg).unwrap();
    stream.memcpy_htod(&wu, &mut d_wu).unwrap();
    stream.memcpy_htod(&sg, &mut d_sg).unwrap();
    stream.memcpy_htod(&su, &mut d_su).unwrap();
    stream.memcpy_htod(&zg, &mut d_zg).unwrap();
    stream.memcpy_htod(&zu, &mut d_zu).unwrap();
    stream.memcpy_htod(&lay.off, &mut d_off).unwrap();
    stream.memcpy_htod(&lay.src_row, &mut d_sr).unwrap();

    let (xg, _) = d_xg.device_ptr(&stream);
    let (xt, _) = d_xt.device_ptr(&stream);
    let (wgp, _) = d_wg.device_ptr(&stream);
    let (wup, _) = d_wu.device_ptr(&stream);
    let (sgp, _) = d_sg.device_ptr(&stream);
    let (sup, _) = d_su.device_ptr(&stream);
    let (zgp, _) = d_zg.device_ptr(&stream);
    let (zup, _) = d_zu.device_ptr(&stream);
    let (ofp, _) = d_off.device_ptr(&stream);
    let (srp, _) = d_sr.device_ptr(&stream);
    let (y1p, _) = d_y1.device_ptr(&stream);
    let (y2p, _) = d_y2.device_ptr(&stream);
    let (ni, ri, ci, gi, ei) = (n as i32, rows as i32, cols as i32, groups as i32, e as i32);
    let cfg = LaunchConfig {
        grid_dim: ((rows / 32) as u32, e as u32, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        stream
            .launch_builder(&f_plain)
            .arg(&xg).arg(&ofp)
            .arg(&wgp).arg(&sgp).arg(&zgp)
            .arg(&wup).arg(&sup).arg(&zup)
            .arg(&ni).arg(&ri).arg(&ci).arg(&gi).arg(&ei)
            .arg(&y1p)
            .launch(cfg)
            .expect("plain gu");
        stream
            .launch_builder(&f_gsrc)
            .arg(&xt).arg(&ofp).arg(&srp)
            .arg(&wgp).arg(&sgp).arg(&zgp)
            .arg(&wup).arg(&sup).arg(&zup)
            .arg(&ni).arg(&ri).arg(&ci).arg(&gi).arg(&ei)
            .arg(&y2p)
            .launch(cfg)
            .expect("gsrc gu");
    }
    stream.synchronize().unwrap();
    let mut v1 = vec![0u16; n * rows];
    let mut v2 = vec![0u16; n * rows];
    stream.memcpy_dtoh(&d_y1, &mut v1).unwrap();
    stream.memcpy_dtoh(&d_y2, &mut v2).unwrap();
    stream.synchronize().unwrap();
    let bad = v1.iter().zip(v2.iter()).filter(|(a, b)| a != b).count();
    let maxd = v1
        .iter()
        .zip(v2.iter())
        .map(|(a, b)| {
            (half::f16::from_bits(*a).to_f32() - half::f16::from_bits(*b).to_f32()).abs()
        })
        .fold(0f32, f32::max);
    eprintln!("[f5f6] gate_up+silu gsrc: 不同 {bad}/{} max|Δ|={maxd:.3e}", n * rows);
    assert_eq!(bad, 0, "gate_up_silu 的 gsrc 档与 gather 档不逐字节同");

    // ── ② down+combine：单核 vs gemv(down) + combine ──
    let f_down = compile(&ctx, SRC_GEMV, "owl_moe_expert_gemv_w4a16_f16");
    let f_comb = compile(&ctx, SRC_DISPATCH, "owl_moe_combine_f16");
    let f_dc = compile(&ctx, SRC_GEMV, "owl_moe_expert_down_combine_w4a16_f16");

    // down：rows = hidden(cols of gemv) = 2048? 取小一点：H = 512，I = 256
    let (h, i_dim) = (2048usize, 512usize);
    let downg = i_dim / 32;
    let wd = rand_nibbles(e * h * i_dim / 2, 0x2468);
    let sd = bf16_ones(e * h * downg, 0.003);
    let zd = rand_nibbles(e * h.div_ceil(8) * downg, 0x7777)
        .iter()
        .map(|&b| b as u32)
        .collect::<Vec<u32>>();
    // act：entry 序 [n, i_dim]
    let act = f16_vals(n * i_dim, |x| ((x % 41) as f32 / 41.0) - 0.5);

    let mut d_act = unsafe { stream.alloc::<u16>(n * i_dim) }.unwrap();
    let mut d_wd = unsafe { stream.alloc::<u8>(e * h * i_dim / 2) }.unwrap();
    let mut d_sd = unsafe { stream.alloc::<u16>(e * h * downg) }.unwrap();
    let mut d_zd = unsafe { stream.alloc::<u32>(e * h.div_ceil(8) * downg) }.unwrap();
    let mut d_disp = unsafe { stream.alloc::<f32>(3 * n) }.unwrap();
    let mut d_ye = unsafe { stream.alloc::<u16>(n * h) }.unwrap();
    let mut d_yref = unsafe { stream.alloc::<u16>(t * h) }.unwrap();
    let mut d_ynew = unsafe { stream.alloc::<u16>(t * h) }.unwrap();
    stream.memcpy_htod(&act, &mut d_act).unwrap();
    stream.memcpy_htod(&wd, &mut d_wd).unwrap();
    stream.memcpy_htod(&sd, &mut d_sd).unwrap();
    stream.memcpy_htod(&zd, &mut d_zd).unwrap();
    stream.memcpy_htod(&lay.disp, &mut d_disp).unwrap();

    let (actp, _) = d_act.device_ptr(&stream);
    let (wdp, _) = d_wd.device_ptr(&stream);
    let (sdp, _) = d_sd.device_ptr(&stream);
    let (zdp, _) = d_zd.device_ptr(&stream);
    let (dsp, _) = d_disp.device_ptr(&stream);
    let (yep, _) = d_ye.device_ptr(&stream);
    let (yrp, _) = d_yref.device_ptr(&stream);
    let (ynp, _) = d_ynew.device_ptr(&stream);

    let spouse = owl_kernels::driver::elems::gemv_w4a16_rpw(i_dim) as i32;
    let rows_per_cta = 4 * 4 * spouse as usize;   // (4/qsplit) × blockDim.y × rpw
    let gx = h.div_ceil(rows_per_cta) as u32;
    let cfg_down = LaunchConfig {
        grid_dim: (gx, n as u32, 1),
        block_dim: (128, 4, 1),
        shared_mem_bytes: ((i_dim + 2 * (i_dim / 32) + 2) * 2) as u32,
    };
    let ti = t as i32;
    let ki = k as i32;
    let (hi, ii, di) = (h as i32, i_dim as i32, downg as i32);
    let cfg_comb = LaunchConfig {
        grid_dim: (t as u32, (h as f32 / (256.0 * 8.0)).ceil() as u32, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let cfg_dc = LaunchConfig {
        grid_dim: (gx, t as u32, 1),
        block_dim: (128, 4, 1),
        shared_mem_bytes: cfg_down.shared_mem_bytes,
    };
    unsafe {
        // 旧链 ①：down（entry 序）
        stream
            .launch_builder(&f_down)
            .arg(&actp).arg(&ofp)
            .arg(&wdp).arg(&sdp).arg(&zdp)
            .arg(&ni).arg(&hi).arg(&ii).arg(&di).arg(&ei)
            .arg(&1i32).arg(&spouse)
            .arg(&yep)
            .launch(cfg_down)
            .expect("down");
        // 旧链 ②：combine
        stream
            .launch_builder(&f_comb)
            .arg(&yep).arg(&dsp).arg(&yrp)
            .arg(&ti).arg(&ki).arg(&hi)
            .launch(cfg_comb)
            .expect("combine");
        // 新：down+combine 单核
        stream
            .launch_builder(&f_dc)
            .arg(&actp).arg(&ofp).arg(&dsp)
            .arg(&wdp).arg(&sdp).arg(&zdp)
            .arg(&ni).arg(&ti).arg(&ki)
            .arg(&hi).arg(&ii).arg(&di).arg(&ei).arg(&spouse)
            .arg(&ynp)
            .launch(cfg_dc)
            .expect("down+combine");
    }
    stream.synchronize().unwrap();
    let mut r = vec![0u16; t * h];
    let mut q = vec![0u16; t * h];
    stream.memcpy_dtoh(&d_yref, &mut r).unwrap();
    stream.memcpy_dtoh(&d_ynew, &mut q).unwrap();
    stream.synchronize().unwrap();
    let bad2 = r.iter().zip(q.iter()).filter(|(a, b)| a != b).count();
    let maxd2 = r
        .iter()
        .zip(q.iter())
        .map(|(a, b)| {
            (half::f16::from_bits(*a).to_f32() - half::f16::from_bits(*b).to_f32()).abs()
        })
        .fold(0f32, f32::max);
    eprintln!("[f5f6] down+combine: 不同 {bad2}/{} max|Δ|={maxd2:.3e}", t * h);
    assert_eq!(bad2, 0, "down+combine 与 gemv(down)+combine 不逐字节同");
}

