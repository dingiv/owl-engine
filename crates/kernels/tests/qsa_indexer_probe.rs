//! Qwen4 QSA GPU indexer 验收（2026-12-04）。
//!
//! fixture = `crates/models/src/layers/qwen4_qsa/kernel_case.json`（HF 5.26 真几何：
//! T=32, hidden 2048, indexer 4×128, compress 4, budget 16, width 19）。
//! indexer 输入是 f32（HF 的 linear/norm 输出），不是 f16。
//! 覆盖两个核：
//!   owl_qsa_compress_groups_f32  → group_keys
//!   owl_qsa_indexer_select_f32   → selection / valid
//!
//! 运行：
//! `OWL_TEST_DEVICE=1 cargo test -p owl-kernels --test qsa_indexer_probe -- --nocapture`

use cudarc::driver::{CudaContext, DevicePtr, LaunchConfig, PushKernelArg};
use serde_json::Value;

fn compile(
    ctx: &std::sync::Arc<CudaContext>,
) -> (
    cudarc::driver::CudaFunction,
    cudarc::driver::CudaFunction,
    cudarc::driver::CudaFunction,
) {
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
    let module = ctx.load_module(ptx).expect("module(qsa_indexer)");
    (
        module
            .load_function("owl_qsa_compress_groups_f32")
            .expect("fn(compress)"),
        module
            .load_function("owl_qsa_indexer_select_f32")
            .expect("fn(select)"),
        module
            .load_function("owl_qsa_indexer_select_paged_f32")
            .expect("fn(select_paged)"),
    )
}

fn f32s(v: &Value) -> Vec<f32> {
    let mut out = Vec::new();
    fn walk(v: &Value, out: &mut Vec<f32>) {
        match v {
            Value::Array(a) => {
                for x in a {
                    walk(x, out);
                }
            }
            other => out.push(other.as_f64().expect("number") as f32),
        }
    }
    walk(v, &mut out);
    out
}

fn cos_rows(v: &Value) -> usize {
    v["cos"]
        .as_array()
        .and_then(|a| a.first())
        .and_then(|r| r.as_array())
        .map(|r| r.len())
        .unwrap_or(0)
}

fn flatten_i32(v: &Value) -> Vec<i32> {
    let mut out = Vec::new();
    fn walk(v: &Value, out: &mut Vec<i32>) {
        match v {
            Value::Array(a) => {
                for x in a {
                    walk(x, out);
                }
            }
            other => out.push(other.as_i64().expect("i32") as i32),
        }
    }
    walk(v, &mut out);
    out
}

#[test]
fn qsa_indexer_matches_hf_fixture() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设（需一张空闲卡）");
        return;
    };
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../crates/models/src/layers/qwen4_qsa/kernel_case.json");
    let root: Value = serde_json::from_str(&std::fs::read_to_string(&path).expect("fixture read"))
        .expect("fixture json");

    let cfg = &root["cfg"];
    let t = root["n_tokens"].as_u64().expect("T") as usize;
    let d = cfg["idx_dim"].as_u64().expect("idx_dim") as usize;
    let r = cfg["rotary_dim"].as_u64().expect("rotary") as usize;
    let hq = cfg["idx_heads"].as_u64().expect("idx_heads") as usize;
    let compress = cfg["compress"].as_u64().expect("compress") as usize;
    let budget = cfg["budget"].as_u64().expect("budget") as usize;
    let g = t / compress;
    let w = budget + compress - 1;
    let gb = budget / compress;
    assert_eq!(root["selection"].as_array().expect("selection").len(), t);

    let k = f32s(&root["k_idx"]);
    let wgt = f32s(&root["k_norm_weight"]);
    let cos = f32s(&root["cos"]);
    let sin = f32s(&root["sin"]);
    let q = f32s(&root["q_idx"]);
    let want_gk = f32s(&root["group_keys"]);
    let want_sel = flatten_i32(&root["selection"]);
    at_least(k.len(), t * d, "k");
    at_least(wgt.len(), d, "w");
    at_least(cos.len(), t * r, "cos");
    at_least(sin.len(), t * r, "sin");
    at_least(q.len(), t * hq * d, "q");
    at_least(want_gk.len(), g * d, "group_keys");
    assert_eq!(want_sel.len(), t * w);

    let ctx = CudaContext::new(ord).expect("建上下文");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let (f_compress, f_select, _f_select_paged) = compile(&ctx);

    let mut dk = unsafe { stream.alloc::<f32>(k.len()) }.expect("alloc k");
    let mut dw = unsafe { stream.alloc::<f32>(wgt.len()) }.expect("alloc w");
    let mut dcos = unsafe { stream.alloc::<f32>(cos.len()) }.expect("alloc cos");
    let mut dsin = unsafe { stream.alloc::<f32>(sin.len()) }.expect("alloc sin");
    let mut dq = unsafe { stream.alloc::<f32>(q.len()) }.expect("alloc q");
    let mut dgk = unsafe { stream.alloc::<f32>(g * d) }.expect("alloc gk");
    let mut dsel = unsafe { stream.alloc::<i32>(t * w) }.expect("alloc sel");
    let mut dvalid = unsafe { stream.alloc::<i32>(t) }.expect("alloc valid");
    stream.memcpy_htod(&k, &mut dk).expect("htod k");
    stream.memcpy_htod(&wgt, &mut dw).expect("htod w");
    stream.memcpy_htod(&cos, &mut dcos).expect("htod cos");
    stream.memcpy_htod(&sin, &mut dsin).expect("htod sin");
    stream.memcpy_htod(&q, &mut dq).expect("htod q");
    stream.memset_zeros(&mut dgk).expect("zero gk");
    stream.memset_zeros(&mut dsel).expect("zero sel");
    stream.memset_zeros(&mut dvalid).expect("zero valid");

    let (kp, _) = dk.device_ptr(&stream);
    let (wp, _) = dw.device_ptr(&stream);
    let (cosp, _) = dcos.device_ptr(&stream);
    let (sinp, _) = dsin.device_ptr(&stream);
    let (qp, _) = dq.device_ptr(&stream);
    let (gkp, _) = dgk.device_ptr(&stream);
    let (selp, _) = dsel.device_ptr(&stream);
    let (vp, _) = dvalid.device_ptr(&stream);
    let (ti, di, ri, gi) = (t as i32, d as i32, r as i32, g as i32);
    let cos_stride = cos_rows(&root) as i32;
    let eps = 1e-6f32;
    unsafe {
        stream
            .launch_builder(&f_compress)
            .arg(&kp)
            .arg(&wp)
            .arg(&cosp)
            .arg(&sinp)
            .arg(&ti)
            .arg(&di)
            .arg(&ri)
            .arg(&cos_stride)
            .arg(&gi)
            .arg(&eps)
            .arg(&gkp)
            .launch(LaunchConfig {
                grid_dim: (g as u32, 1, 1),
                block_dim: (d as u32, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("launch compress");
    }

    let mut got_gk = vec![0.0f32; g * d];
    stream.memcpy_dtoh(&dgk, &mut got_gk).expect("dtoh gk");
    let mut max_gk = 0.0f32;
    for (a, b) in got_gk.iter().zip(&want_gk) {
        max_gk = max_gk.max((a - b).abs());
    }
    assert!(max_gk < 1e-4, "group_keys 超差: max_abs={max_gk:.3e}");

    let (hqi, budgeti, compressi, wi, zero) =
        (hq as i32, budget as i32, compress as i32, w as i32, 0i32);
    let shared_bytes = 4 * (g + g + d + gb);
    unsafe {
        stream
            .launch_builder(&f_select)
            .arg(&qp)
            .arg(&gkp)
            .arg(&ti)
            .arg(&gi)
            .arg(&hqi)
            .arg(&di)
            .arg(&budgeti)
            .arg(&compressi)
            .arg(&wi)
            .arg(&zero)
            .arg(&selp)
            .arg(&vp)
            .launch(LaunchConfig {
                grid_dim: (t as u32, 1, 1),
                block_dim: (d as u32, 1, 1),
                shared_mem_bytes: shared_bytes as u32,
            })
            .expect("launch select");
    }

    let mut got_sel = vec![0i32; t * w];
    let mut got_valid = vec![0i32; t];
    stream.memcpy_dtoh(&dsel, &mut got_sel).expect("dtoh sel");
    stream
        .memcpy_dtoh(&dvalid, &mut got_valid)
        .expect("dtoh valid");

    let mut bad = 0usize;
    let mut first = None;
    for (i, (a, b)) in got_sel.iter().zip(&want_sel).enumerate() {
        if a != b {
            bad += 1;
            if first.is_none() {
                first = Some((i, *a, *b));
            }
        }
    }
    let want_valid: Vec<i32> = (0..t)
        .map(|i| {
            want_sel[i * w..(i + 1) * w]
                .iter()
                .filter(|&&x| x >= 0)
                .count() as i32
        })
        .collect();
    let bad_valid = got_valid
        .iter()
        .zip(&want_valid)
        .filter(|(a, b)| a != b)
        .count();
    if bad > 0 || bad_valid > 0 {
        panic!(
            "QSA indexer 超差: selection_mismatch={bad} first={first:?} valid_mismatch={bad_valid}\n\
             got_valid={:?}\nwant_valid= {:?}",
            got_valid, want_valid
        );
    }
    eprintln!(
        "[qsa_indexer] T={t} G={g} D={d} W={w} gb={gb} group_keys_max={max_gk:.3e} selection exact OK"
    );
}

#[test]
fn qsa_indexer_paged_matches_hf_fixture() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设（需一张空闲卡）");
        return;
    };
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../crates/models/src/layers/qwen4_qsa/kernel_case.json");
    let root: Value = serde_json::from_str(&std::fs::read_to_string(&path).expect("fixture read"))
        .expect("fixture json");
    let cfg = &root["cfg"];
    let t = root["n_tokens"].as_u64().expect("T") as usize;
    let d = cfg["idx_dim"].as_u64().expect("idx_dim") as usize;
    let hq = cfg["idx_heads"].as_u64().expect("idx_heads") as usize;
    let compress = cfg["compress"].as_u64().expect("compress") as usize;
    let budget = cfg["budget"].as_u64().expect("budget") as usize;
    let g = t / compress;
    let w = budget + compress - 1;
    let gb = budget / compress;
    let states = 4usize; // page_tokens = 16，两块覆盖 8 个 group
    let max_pages = 2usize;
    let blocks = 16usize;

    let q = f32s(&root["q_idx"]);
    let gk = f32s(&root["group_keys"]);
    let want_sel = flatten_i32(&root["selection"]);
    let want_valid: Vec<i32> = (0..t)
        .map(|i| {
            want_sel[i * w..(i + 1) * w]
                .iter()
                .filter(|&&x| x >= 0)
                .count() as i32
        })
        .collect();
    let visible: Vec<i32> = (0..t).map(|i| ((i + 1) / compress) as i32).collect();
    let logical_pos: Vec<i32> = (0..t).map(|i| i as i32).collect();
    let token_to_req = vec![0i32; t];

    let ctx = CudaContext::new(ord).expect("建上下文");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let (_fc, _fs, f_paged) = compile(&ctx);

    let mut dq = unsafe { stream.alloc::<f32>(q.len()) }.expect("alloc q");
    let mut dkc = unsafe { stream.alloc::<f32>(blocks * states * d) }.expect("alloc kc");
    let mut dsel = unsafe { stream.alloc::<i32>(t * w) }.expect("alloc sel");
    let mut dvalid = unsafe { stream.alloc::<i32>(t) }.expect("alloc valid");
    let mut dvis = unsafe { stream.alloc::<i32>(visible.len()) }.expect("alloc vis");
    let mut dpos = unsafe { stream.alloc::<i32>(logical_pos.len()) }.expect("alloc pos");
    let mut dreq = unsafe { stream.alloc::<i32>(token_to_req.len()) }.expect("alloc req");
    stream.memcpy_htod(&q, &mut dq).expect("htod q");
    stream.memcpy_htod(&visible, &mut dvis).expect("htod vis");
    stream
        .memcpy_htod(&logical_pos, &mut dpos)
        .expect("htod pos");
    stream
        .memcpy_htod(&token_to_req, &mut dreq)
        .expect("htod req");

    let shared_bytes = 4 * (g + g + d + gb);

    // 非连续物理块：先 [5,9]，再交换成 [9,5]；结果必须一致。
    for block_table in [[5i32, 9i32], [9, 5]] {
        let mut k_cache = vec![0.0f32; blocks * states * d];
        for gg in 0..g {
            let page = gg / states;
            let row = gg % states;
            let phys = block_table[page] as usize;
            let base = (phys * states + row) * d;
            k_cache[base..base + d].copy_from_slice(&gk[gg * d..(gg + 1) * d]);
        }
        let mut dbt = unsafe { stream.alloc::<i32>(block_table.len()) }.expect("alloc bt");
        stream.memcpy_htod(&block_table, &mut dbt).expect("htod bt");
        stream.memcpy_htod(&k_cache, &mut dkc).expect("htod kc");
        stream.memset_zeros(&mut dsel).expect("zero sel");
        stream.memset_zeros(&mut dvalid).expect("zero valid");

        let (qp, _) = dq.device_ptr(&stream);
        let (kcp, _) = dkc.device_ptr(&stream);
        let (btp, _) = dbt.device_ptr(&stream);
        let (rqp, _) = dreq.device_ptr(&stream);
        let (vsp, _) = dvis.device_ptr(&stream);
        let (psp, _) = dpos.device_ptr(&stream);
        let (selp, _) = dsel.device_ptr(&stream);
        let (vp, _) = dvalid.device_ptr(&stream);
        let (ti, gmax, hqi, di) = (t as i32, g as i32, hq as i32, d as i32);
        let (budgeti, compressi, wi) = (budget as i32, compress as i32, w as i32);
        let (statesi, pagesi) = (states as i32, max_pages as i32);
        let t_bench = std::time::Instant::now();
        for _ in 0..50 {
            unsafe {
                stream
                    .launch_builder(&f_paged)
                    .arg(&qp)
                    .arg(&kcp)
                    .arg(&btp)
                    .arg(&rqp)
                    .arg(&vsp)
                    .arg(&psp)
                    .arg(&ti)
                    .arg(&gmax)
                    .arg(&hqi)
                    .arg(&di)
                    .arg(&budgeti)
                    .arg(&compressi)
                    .arg(&wi)
                    .arg(&statesi)
                    .arg(&pagesi)
                    .arg(&selp)
                    .arg(&vp)
                    .launch(LaunchConfig {
                        grid_dim: (t as u32, 1, 1),
                        block_dim: (1024, 1, 1),
                        shared_mem_bytes: shared_bytes as u32,
                    })
                    .expect("launch paged");
            }
        }
        stream.synchronize().expect("bench sync");
        println!(
            "[qsa_indexer_paged] block=1024 {:.3} ms/launch",
            t_bench.elapsed().as_secs_f64() * 1e3 / 50.0
        );
        let mut got_sel = vec![0i32; t * w];
        let mut got_valid = vec![0i32; t];
        stream.memcpy_dtoh(&dsel, &mut got_sel).expect("dtoh sel");
        stream
            .memcpy_dtoh(&dvalid, &mut got_valid)
            .expect("dtoh valid");
        assert_eq!(got_sel, want_sel, "paged selection（块表 {block_table:?}）");
        assert_eq!(got_valid, want_valid, "paged valid（块表 {block_table:?}）");
    }
    eprintln!(
        "[qsa_indexer_paged] T={t} G={g} D={d} states={states} W={w} 两种物理块序均 exact OK"
    );
}

fn at_least(actual: usize, need: usize, what: &str) {
    assert!(actual >= need, "{what}: len {actual} < {need}");
}
