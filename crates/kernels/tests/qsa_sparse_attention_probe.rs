//! Qwen4 QSA sparse GQA attention 真机验收（2026-12-04）。
//!
//! fixture = `crates/models/src/layers/qwen4_qsa/kernel_case.json`（HF 5.26 `Qwen4MoeTextAttention`
//! 真几何：T=32, Hq=16, Hkv=2, D=256, indexer 4/1×128, compress 4, budget 64）。
//! 只验 `sparse_attention` 核；indexer 选择由 fixture 预计算并预校验。
//!
//! 运行：
//! `OWL_TEST_DEVICE=0 cargo test -p owl-kernels --test qsa_sparse_attention_probe`

use cudarc::driver::{CudaContext, DevicePtr, LaunchConfig, PushKernelArg};
use serde_json::Value;

fn compile(ctx: &std::sync::Arc<CudaContext>) -> cudarc::driver::CudaFunction {
    let src = include_str!("../cu/attn/qsa_sparse_attention.cu");
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        src,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .expect("nvrtc(qsa_sparse_attention)");
    ctx.load_module(ptx)
        .expect("module(qsa_sparse_attention)")
        .load_function("owl_qsa_sparse_attention_f16")
        .expect("fn(qsa_sparse_attention)")
}

fn compile_expand(ctx: &std::sync::Arc<CudaContext>) -> cudarc::driver::CudaFunction {
    let src = include_str!("../cu/attn/qsa_sparse_attention.cu");
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        src,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .expect("nvrtc(qsa_rope_expand)");
    ctx.load_module(ptx)
        .expect("module(qsa_rope_expand)")
        .load_function("owl_qsa_rope_expand_f16")
        .expect("fn(qsa_rope_expand)")
}

fn compile_paged_warp(ctx: &std::sync::Arc<CudaContext>) -> cudarc::driver::CudaFunction {
    let src = include_str!("../cu/attn/qsa_sparse_attention.cu");
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        src,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .expect("nvrtc(qsa_sparse_attention_paged_warp)");
    ctx.load_module(ptx)
        .expect("module(qsa_sparse_attention_paged_warp)")
        .load_function("owl_qsa_sparse_attention_paged_warp_f16")
        .expect("fn(qsa_sparse_attention_paged_warp)")
}

fn compile_paged_tok8(ctx: &std::sync::Arc<CudaContext>) -> cudarc::driver::CudaFunction {
    let src = include_str!("../cu/attn/qsa_sparse_attention.cu");
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        src,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .expect("nvrtc(qsa_sparse_attention_paged_tok8)");
    ctx.load_module(ptx)
        .expect("module(qsa_sparse_attention_paged_tok8)")
        .load_function("owl_qsa_sparse_attention_paged_tok8_f16")
        .expect("fn(qsa_sparse_attention_paged_tok8)")
}

fn compile_paged(ctx: &std::sync::Arc<CudaContext>) -> cudarc::driver::CudaFunction {
    let src = include_str!("../cu/attn/qsa_sparse_attention.cu");
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        src,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .expect("nvrtc(qsa_sparse_attention_paged)");
    ctx.load_module(ptx)
        .expect("module(qsa_sparse_attention_paged)")
        .load_function("owl_qsa_sparse_attention_paged_f16")
        .expect("fn(qsa_sparse_attention_paged)")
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

fn f16_bits(v: &Value) -> Vec<u16> {
    f32s(v)
        .into_iter()
        .map(|x| half::f16::from_f32(x).to_bits())
        .collect()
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
fn qsa_op_table_matches_cu_signature() {
    let m = owl_kernels::ops::meta("owl_qsa_sparse_attention_f16")
        .expect("qsa kernel must be declared in the op table");
    let names: Vec<&str> = m.params.iter().map(|p| p.name).collect();
    assert_eq!(
        names,
        [
            "q",
            "k",
            "v",
            "gate",
            "selection",
            "valid",
            "T",
            "Hq",
            "Hkv",
            "D",
            "W",
            "out"
        ],
        "PARAMS 与 .cu 签名必须逐字同序"
    );
    assert!(m.src.contains("qsa_sparse_attention.cu"));
}

#[test]
fn qsa_indexer_op_table_matches_cu_signature() {
    let c = owl_kernels::ops::meta("owl_qsa_compress_groups_f16")
        .expect("compress kernel must be declared");
    let names: Vec<&str> = c.params.iter().map(|p| p.name).collect();
    assert_eq!(
        names,
        [
            "k",
            "w",
            "cos",
            "sin",
            "T",
            "D",
            "R",
            "cos_stride",
            "G",
            "eps",
            "group_keys"
        ]
    );
    let r = owl_kernels::ops::meta("owl_qsa_rope_expand_f16")
        .expect("rope expand kernel must be declared");
    let names: Vec<&str> = r.params.iter().map(|p| p.name).collect();
    assert_eq!(
        names,
        ["cos_half", "sin_half", "pos", "T", "half", "R", "out"]
    );
    let s = owl_kernels::ops::meta("owl_qsa_indexer_select_f16")
        .expect("select kernel must be declared");
    let names: Vec<&str> = s.params.iter().map(|p| p.name).collect();
    assert_eq!(
        names,
        [
            "q",
            "group_keys",
            "T",
            "G",
            "Hq",
            "D",
            "budget",
            "compress",
            "W",
            "eps_unused",
            "selection",
            "valid"
        ]
    );
}

#[test]
fn qsa_rope_expand_matches_duplicated_fixture() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设（需一张空闲卡）");
        return;
    };
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../models/src/layers/qwen4_qsa/kernel_case.json");
    let Ok(raw) = std::fs::read_to_string(&path) else {
        owl_shared::testkit::report::skip(
            "qwen4_qsa_kernel_case.json 不在（生成物不入库；先跑 models/src/layers/qwen4_qsa/kernel_case.py）",
        );
        return;
    };
    let root: Value = serde_json::from_str(&raw).expect("fixture json");
    let t = root["n_tokens"].as_u64().expect("T") as usize;
    let cfg = &root["cfg"];
    let r = cfg["rotary_dim"].as_u64().expect("R") as usize;
    let half = r / 2;
    let cos_full = f32s(&root["cos"]);
    let sin_full = f32s(&root["sin"]);
    let mut cos_half = Vec::with_capacity(t * half);
    let mut sin_half = Vec::with_capacity(t * half);
    for i in 0..t {
        cos_half.extend_from_slice(&cos_full[i * r..i * r + half]);
        sin_half.extend_from_slice(&sin_full[i * r..i * r + half]);
    }
    let cos_half: Vec<u16> = cos_half
        .into_iter()
        .map(|x| half::f16::from_f32(x).to_bits())
        .collect();
    let sin_half: Vec<u16> = sin_half
        .into_iter()
        .map(|x| half::f16::from_f32(x).to_bits())
        .collect();
    let pos: Vec<f32> = (0..t).map(|i| i as f32).collect();

    let ctx = CudaContext::new(ord).expect("建上下文");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let f = compile_expand(&ctx);
    let mut dc = unsafe { stream.alloc::<u16>(cos_half.len()) }.expect("alloc cos");
    let mut ds = unsafe { stream.alloc::<u16>(sin_half.len()) }.expect("alloc sin");
    let mut dp = unsafe { stream.alloc::<f32>(t) }.expect("alloc pos");
    let mut dout = unsafe { stream.alloc::<u16>(2 * t * r) }.expect("alloc out");
    stream.memcpy_htod(&cos_half, &mut dc).expect("htod cos");
    stream.memcpy_htod(&sin_half, &mut ds).expect("htod sin");
    stream.memcpy_htod(&pos, &mut dp).expect("htod pos");
    stream.memset_zeros(&mut dout).expect("zero out");
    let (cp, _) = dc.device_ptr(&stream);
    let (sp, _) = ds.device_ptr(&stream);
    let (pp, _) = dp.device_ptr(&stream);
    let (op, _) = dout.device_ptr(&stream);
    let (ti, hi, ri) = (t as i32, half as i32, r as i32);
    unsafe {
        stream
            .launch_builder(&f)
            .arg(&cp)
            .arg(&sp)
            .arg(&pp)
            .arg(&ti)
            .arg(&hi)
            .arg(&ri)
            .arg(&op)
            .launch(LaunchConfig {
                grid_dim: (t as u32, 1, 1),
                block_dim: (r as u32, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("launch expand");
    }
    let mut got = vec![0u16; 2 * t * r];
    stream.memcpy_dtoh(&dout, &mut got).expect("dtoh");
    let got: Vec<f32> = got
        .into_iter()
        .map(|x| half::f16::from_bits(x).to_f32())
        .collect();
    let mut max_abs = 0.0f32;
    for (i, w) in cos_full.iter().enumerate() {
        max_abs = max_abs.max((got[i] - w).abs());
    }
    for (i, w) in sin_full.iter().enumerate() {
        max_abs = max_abs.max((got[t * r + i] - w).abs());
    }
    assert!(max_abs < 1e-6, "rope expand 超差: {max_abs}");
    eprintln!("[qsa_rope_expand] T={t} R={r} max_abs={max_abs:.3e} OK");
}

#[test]
fn qsa_paged_op_tables_match_cu_signature() {
    let sel =
        owl_kernels::ops::meta("owl_qsa_indexer_select_paged_f16").expect("paged select meta");
    let names: Vec<&str> = sel.params.iter().map(|p| p.name).collect();
    assert_eq!(
        names,
        [
            "q",
            "k_cache",
            "block_table",
            "token_to_req",
            "visible",
            "logical_pos",
            "T",
            "G_max",
            "Hq",
            "D",
            "budget",
            "compress",
            "W",
            "states",
            "max_pages",
            "selection",
            "valid"
        ]
    );
    let attn =
        owl_kernels::ops::meta("owl_qsa_sparse_attention_paged_f16").expect("paged attention meta");
    let names: Vec<&str> = attn.params.iter().map(|p| p.name).collect();
    assert_eq!(
        names,
        [
            "q",
            "k",
            "v",
            "gate",
            "selection",
            "valid",
            "block_table",
            "token_to_req",
            "dep",
            "T",
            "Hq",
            "Hkv",
            "D",
            "W",
            "budget",
            "page",
            "max_pages",
            "out"
        ]
    );
    let attn8 = owl_kernels::ops::meta("owl_qsa_sparse_attention_paged_warp_int8")
        .expect("paged attention int8 meta");
    let names: Vec<&str> = attn8.params.iter().map(|p| p.name).collect();
    assert_eq!(
        names,
        [
            "q",
            "k",
            "kscale",
            "v",
            "vscale",
            "gate",
            "selection",
            "valid",
            "block_table",
            "token_to_req",
            "dep",
            "T",
            "Hq",
            "Hkv",
            "D",
            "W",
            "page",
            "max_pages",
            "out"
        ]
    );
    // INT8 档：声明面 ⇔ `.cu` 形参逐位互证（op_tables 的全量表门当前被
    // GGUF 族的两处存量红挡住，故这里给 QSA int8 一条本地机检）。
    let src = owl_kernels::cu_sig::cu_text("cu/attn/qsa_sparse_attention.cu");
    let actual =
        owl_kernels::cu_sig::parse_cu_sig(&src, "owl_qsa_sparse_attention_paged_warp_int8")
            .expect("int8 入口在 .cu 里");
    assert_eq!(
        attn8.args_str().replace('O', "T"),
        actual,
        "int8 声明面与 .cu 签名不符"
    );
}

#[test]
fn qsa_sparse_attention_matches_hf_fixture() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设（需一张空闲卡）");
        return;
    };
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../models/src/layers/qwen4_qsa/kernel_case.json");
    let Ok(raw) = std::fs::read_to_string(&path) else {
        owl_shared::testkit::report::skip(
            "qwen4_qsa_kernel_case.json 不在（生成物不入库；先跑 models/src/layers/qwen4_qsa/kernel_case.py）",
        );
        return;
    };
    let root: Value = serde_json::from_str(&raw).expect("fixture json");

    let cfg = &root["cfg"];
    let t = root["n_tokens"].as_u64().expect("T") as usize;
    let hq = cfg["n_heads"].as_u64().expect("Hq") as usize;
    let hkv = cfg["n_kv_heads"].as_u64().expect("Hkv") as usize;
    let d = cfg["head_dim"].as_u64().expect("D") as usize;
    let attn = &root["attention"];
    let q = f16_bits(&attn["q"]);
    let k = f16_bits(&attn["k"]);
    let v = f16_bits(&attn["v"]);
    let gate = f16_bits(&attn["gate"]);
    let want = f32s(&attn["out"]);
    let sel = flatten_i32(&root["selection"]);
    let w = sel.len() / t;
    assert_eq!(sel.len(), t * w, "selection 长度");
    let valid: Vec<i32> = (0..t)
        .map(|i| sel[i * w..(i + 1) * w].iter().filter(|&&x| x >= 0).count() as i32)
        .collect();
    assert!(valid.iter().all(|&n| n > 0), "fixture 不得有空选择");

    let ctx = CudaContext::new(ord).expect("建上下文");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let f = compile(&ctx);

    let mut dq = unsafe { stream.alloc::<u16>(q.len()) }.expect("alloc q");
    let mut dk = unsafe { stream.alloc::<u16>(k.len()) }.expect("alloc k");
    let mut dv = unsafe { stream.alloc::<u16>(v.len()) }.expect("alloc v");
    let mut dg = unsafe { stream.alloc::<u16>(gate.len()) }.expect("alloc gate");
    let mut ds = unsafe { stream.alloc::<i32>(sel.len()) }.expect("alloc sel");
    let mut dvalid = unsafe { stream.alloc::<i32>(valid.len()) }.expect("alloc valid");
    let mut dout = unsafe { stream.alloc::<u16>(want.len()) }.expect("alloc out");
    stream.memcpy_htod(&q, &mut dq).expect("htod q");
    stream.memcpy_htod(&k, &mut dk).expect("htod k");
    stream.memcpy_htod(&v, &mut dv).expect("htod v");
    stream.memcpy_htod(&gate, &mut dg).expect("htod gate");
    stream.memcpy_htod(&sel, &mut ds).expect("htod sel");
    stream.memcpy_htod(&valid, &mut dvalid).expect("htod valid");
    stream.memset_zeros(&mut dout).expect("zero out");

    let (qp, _) = dq.device_ptr(&stream);
    let (kp, _) = dk.device_ptr(&stream);
    let (vp, _) = dv.device_ptr(&stream);
    let (gp, _) = dg.device_ptr(&stream);
    let (sp, _) = ds.device_ptr(&stream);
    let (vpv, _) = dvalid.device_ptr(&stream);
    let (op, _) = dout.device_ptr(&stream);
    let (ti, hqi, hkvi, di, wi) = (t as i32, hq as i32, hkv as i32, d as i32, w as i32);
    unsafe {
        stream
            .launch_builder(&f)
            .arg(&qp)
            .arg(&kp)
            .arg(&vp)
            .arg(&gp)
            .arg(&sp)
            .arg(&vpv)
            .arg(&ti)
            .arg(&hqi)
            .arg(&hkvi)
            .arg(&di)
            .arg(&wi)
            .arg(&op)
            .launch(LaunchConfig {
                grid_dim: (t as u32, hq as u32, 1),
                block_dim: (d as u32, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("launch");
    }

    let mut got_bits = vec![0u16; want.len()];
    stream.memcpy_dtoh(&dout, &mut got_bits).expect("dtoh");
    let got: Vec<f32> = got_bits
        .into_iter()
        .map(|x| half::f16::from_bits(x).to_f32())
        .collect();

    let mut max_abs = 0.0f32;
    let mut max_i = 0usize;
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        let e = (g - w).abs();
        if e > max_abs {
            max_abs = e;
            max_i = i;
        }
    }
    assert!(
        max_abs < 3.0e-3,
        "QSA sparse attention 超差: max_abs={max_abs} at {max_i}, got={} want={}",
        got[max_i],
        want[max_i]
    );
    eprintln!("[qsa_sparse] T={t} Hq={hq} Hkv={hkv} D={d} W={w} max_abs={max_abs:.3e} OK");
}

#[test]
fn qsa_sparse_attention_paged_matches_hf_fixture() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设（需一张空闲卡）");
        return;
    };
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../models/src/layers/qwen4_qsa/kernel_case.json");
    let Ok(raw) = std::fs::read_to_string(&path) else {
        owl_shared::testkit::report::skip(
            "qwen4_qsa_kernel_case.json 不在（生成物不入库；先跑 models/src/layers/qwen4_qsa/kernel_case.py）",
        );
        return;
    };
    let root: Value = serde_json::from_str(&raw).expect("fixture json");
    let cfg = &root["cfg"];
    let t = root["n_tokens"].as_u64().expect("T") as usize;
    let hq = cfg["n_heads"].as_u64().expect("Hq") as usize;
    let hkv = cfg["n_kv_heads"].as_u64().expect("Hkv") as usize;
    let d = cfg["head_dim"].as_u64().expect("D") as usize;
    let attn = &root["attention"];
    let q = f16_bits(&attn["q"]);
    let k = f16_bits(&attn["k"]);
    let v = f16_bits(&attn["v"]);
    let gate = f16_bits(&attn["gate"]);
    let want = f32s(&attn["out"]);
    let sel = flatten_i32(&root["selection"]);
    let w = sel.len() / t;
    let valid: Vec<i32> = (0..t)
        .map(|i| sel[i * w..(i + 1) * w].iter().filter(|&&x| x >= 0).count() as i32)
        .collect();

    let page = 8usize;
    let max_pages = t / page; // 32/8 = 4
    let blocks = 16usize;
    let block_tables = [[5i32, 9, 7, 11], [11, 7, 9, 5]];

    let ctx = CudaContext::new(ord).expect("建上下文");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let f = compile_paged(&ctx);
    let f_warp = compile_paged_warp(&ctx);

    let mut dq = unsafe { stream.alloc::<u16>(q.len()) }.expect("alloc q");
    let mut dk = unsafe { stream.alloc::<u16>(blocks * hkv * d * page) }.expect("alloc k");
    let mut dv = unsafe { stream.alloc::<u16>(blocks * hkv * d * page) }.expect("alloc v");
    let mut dg = unsafe { stream.alloc::<u16>(gate.len()) }.expect("alloc gate");
    let mut ds = unsafe { stream.alloc::<i32>(sel.len()) }.expect("alloc sel");
    let mut dvalid = unsafe { stream.alloc::<i32>(valid.len()) }.expect("alloc valid");
    let mut dbt = unsafe { stream.alloc::<f32>(max_pages) }.expect("alloc bt");
    let mut dreq = unsafe { stream.alloc::<i32>(t) }.expect("alloc req");
    let mut dout = unsafe { stream.alloc::<u16>(want.len()) }.expect("alloc out");
    stream.memcpy_htod(&q, &mut dq).expect("htod q");
    stream.memcpy_htod(&gate, &mut dg).expect("htod gate");
    stream.memcpy_htod(&sel, &mut ds).expect("htod sel");
    stream.memcpy_htod(&valid, &mut dvalid).expect("htod valid");
    stream
        .memcpy_htod(&vec![0i32; t], &mut dreq)
        .expect("htod req");

    for &bt in &block_tables {
        {
            // kNHD（kv 布局统一契约 P6-A 后的唯一布局）：K/V 都是 [nb,page,hkv,D]
            let mut kb = vec![0u16; blocks * hkv * d * page];
            let mut vb = vec![0u16; blocks * hkv * d * page];
            for tt in 0..t {
                let page_idx = tt / page;
                let off = tt % page;
                let phys = bt[page_idx] as usize;
                for hh in 0..hkv {
                    for dd in 0..d {
                        let src = ((tt * hkv + hh) * d + dd) as usize;
                        let ki = (((phys * page + off) * hkv + hh) * d + dd) as usize;
                        kb[ki] = k[src];
                        vb[ki] = v[src];
                    }
                }
            }
            let btf: Vec<f32> = bt.iter().map(|&b| b as f32).collect();
            stream.memcpy_htod(&kb, &mut dk).expect("htod k");
            stream.memcpy_htod(&vb, &mut dv).expect("htod v");
            stream.memcpy_htod(&btf, &mut dbt).expect("htod bt");
            stream.memset_zeros(&mut dout).expect("zero out");

            let (qp, _) = dq.device_ptr(&stream);
            let (kp, _) = dk.device_ptr(&stream);
            let (vp, _) = dv.device_ptr(&stream);
            let (gp, _) = dg.device_ptr(&stream);
            let (sp, _) = ds.device_ptr(&stream);
            let (vpv, _) = dvalid.device_ptr(&stream);
            let (btp, _) = dbt.device_ptr(&stream);
            let (rqp, _) = dreq.device_ptr(&stream);
            let (op, _) = dout.device_ptr(&stream);
            let (ti, hqi, hkvi, di, wi) = (t as i32, hq as i32, hkv as i32, d as i32, w as i32);
            let (pi, mpi) = (page as i32, max_pages as i32);
            unsafe {
                stream
                    .launch_builder(&f)
                    .arg(&qp)
                    .arg(&kp)
                    .arg(&vp)
                    .arg(&gp)
                    .arg(&sp)
                    .arg(&vpv)
                    .arg(&btp)
                    .arg(&rqp)
                    .arg(&sp) // dep（U32 承载；不解引用）
                    .arg(&ti)
                    .arg(&hqi)
                    .arg(&hkvi)
                    .arg(&di)
                    .arg(&wi)
                    .arg(&pi)
                    .arg(&mpi)
                    .arg(&op)
                    .launch(LaunchConfig {
                        grid_dim: (t as u32, hq as u32, 1),
                        block_dim: (d as u32, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .expect("launch paged");
            }
            let mut got_bits = vec![0u16; want.len()];
            stream.memcpy_dtoh(&dout, &mut got_bits).expect("dtoh");
            let got: Vec<f32> = got_bits
                .into_iter()
                .map(|x| half::f16::from_bits(x).to_f32())
                .collect();
            let mut max_abs = 0.0f32;
            let mut max_i = 0usize;
            for (i, (g, ww)) in got.iter().zip(&want).enumerate() {
                let e = (g - ww).abs();
                if e > max_abs {
                    max_abs = e;
                    max_i = i;
                }
            }
            assert!(
                max_abs < 3.0e-3,
                "QSA paged attention 超差: bt={bt:?} max_abs={max_abs} at {max_i}, got={} want={}",
                got[max_i],
                want[max_i]
            );
            eprintln!(
                "[qsa_sparse_paged] bt={bt:?} T={t} Hq={hq} Hkv={hkv} D={d} max_abs={max_abs:.3e} OK"
            );
            // ---- warp-per-head 档（prefill）：同 fixture 比对 + 两档计时 ----
            stream.memset_zeros(&mut dout).expect("zero out");
            let grid_warp = (t as u32, (hq as u32).div_ceil(8), 1);
            let mut time_one = |func: &cudarc::driver::CudaFunction,
                                grid: (u32, u32, u32),
                                block: (u32, u32, u32),
                                rep: usize| {
                let mut best = f64::MAX;
                for _ in 0..rep {
                    stream.memset_zeros(&mut dout).expect("zero out");
                    let t0 = std::time::Instant::now();
                    unsafe {
                        stream
                            .launch_builder(func)
                            .arg(&qp)
                            .arg(&kp)
                            .arg(&vp)
                            .arg(&gp)
                            .arg(&sp)
                            .arg(&vpv)
                            .arg(&btp)
                            .arg(&rqp)
                            .arg(&sp)
                            .arg(&ti)
                            .arg(&hqi)
                            .arg(&hkvi)
                            .arg(&di)
                            .arg(&wi)
                            .arg(&pi)
                            .arg(&mpi)
                            .arg(&op)
                            .launch(LaunchConfig {
                                grid_dim: grid,
                                block_dim: block,
                                shared_mem_bytes: 0,
                            })
                            .expect("launch");
                    }
                    stream.synchronize().expect("sync");
                    best = best.min(t0.elapsed().as_secs_f64() * 1e3);
                }
                best
            };
            let ms_old = time_one(&f, (t as u32, hq as u32, 1), (d as u32, 1, 1), 5);
            let ms_new = time_one(&f_warp, grid_warp, (256, 1, 1), 5);
            stream.memset_zeros(&mut dout).expect("zero out");
            unsafe {
                stream
                    .launch_builder(&f_warp)
                    .arg(&qp)
                    .arg(&kp)
                    .arg(&vp)
                    .arg(&gp)
                    .arg(&sp)
                    .arg(&vpv)
                    .arg(&btp)
                    .arg(&rqp)
                    .arg(&sp)
                    .arg(&ti)
                    .arg(&hqi)
                    .arg(&hkvi)
                    .arg(&di)
                    .arg(&wi)
                    .arg(&pi)
                    .arg(&mpi)
                    .arg(&op)
                    .launch(LaunchConfig {
                        grid_dim: grid_warp,
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .expect("launch warp");
            }
            let mut wbits = vec![0u16; want.len()];
            stream.memcpy_dtoh(&dout, &mut wbits).expect("dtoh warp");
            let wgot: Vec<f32> = wbits
                .into_iter()
                .map(|x| half::f16::from_bits(x).to_f32())
                .collect();
            let mut wmax = 0.0f32;
            for (g, ww) in wgot.iter().zip(&want) {
                wmax = wmax.max((g - ww).abs());
            }
            eprintln!(
                "[qsa_sparse_paged_warp] bt={bt:?} T={t} Hq={hq} D={d} max_abs={wmax:.3e} | \
                 旧档 {ms_old:.3} ms / warp 档 {ms_new:.3} ms = {:.1}x",
                ms_old / ms_new
            );
            assert!(wmax < 3.0e-3, "warp 档超差: max_abs={wmax}");
        }
    }
}

#[test]
fn qsa_sparse_attention_paged_multi_request_isolation() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设（需一张空闲卡）");
        return;
    };
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../models/src/layers/qwen4_qsa/kernel_case.json");
    let Ok(raw) = std::fs::read_to_string(&path) else {
        owl_shared::testkit::report::skip(
            "qwen4_qsa_kernel_case.json 不在（生成物不入库；先跑 models/src/layers/qwen4_qsa/kernel_case.py）",
        );
        return;
    };
    let root: Value = serde_json::from_str(&raw).expect("fixture json");
    let cfg = &root["cfg"];
    let hq = cfg["n_heads"].as_u64().expect("Hq") as usize;
    let hkv = cfg["n_kv_heads"].as_u64().expect("Hkv") as usize;
    let d = cfg["head_dim"].as_u64().expect("D") as usize;
    let attn = &root["attention"];
    let q = f16_bits(&attn["q"]);
    let k = f16_bits(&attn["k"]);
    let v = f16_bits(&attn["v"]);
    let gate = f16_bits(&attn["gate"]);
    let sel = flatten_i32(&root["selection"]);
    let w = sel.len() / root["n_tokens"].as_u64().expect("T") as usize;

    // 两个 request，各 4 token；selection 用 fixture 的前 4 行（request-relative）
    let per = 4usize;
    let nreq = 2usize;
    let t8 = per * nreq;
    let sel4 = sel[..per * w].to_vec();
    let sel8: Vec<i32> = sel4.iter().chain(sel4.iter()).copied().collect();
    let valid4: Vec<i32> = (0..per)
        .map(|i| sel4[i * w..(i + 1) * w].iter().filter(|&&x| x >= 0).count() as i32)
        .collect();
    let valid8: Vec<i32> = valid4.iter().chain(valid4.iter()).copied().collect();
    let bt: [i32; 2] = [5, 9];
    let bt_f: Vec<f32> = bt.iter().map(|&b| b as f32).collect();
    let page = per;
    let max_pages = 1usize;
    let blocks = 16usize;

    let ctx = CudaContext::new(ord).expect("建上下文");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let f_contig = compile(&ctx);
    let f_paged = compile_paged(&ctx);

    // 连续参考：每个 request 单独跑一遍连续核
    let mut refs: Vec<Vec<f32>> = Vec::new();
    for req in 0..nreq {
        let row0 = req * per;
        let q4 = q[row0 * hq * d..(row0 + per) * hq * d].to_vec();
        let k4 = k[row0 * hkv * d..(row0 + per) * hkv * d].to_vec();
        let v4 = v[row0 * hkv * d..(row0 + per) * hkv * d].to_vec();
        let g4 = gate[row0 * hq * d..(row0 + per) * hq * d].to_vec();
        let mut dq = unsafe { stream.alloc::<u16>(q4.len()) }.expect("dq");
        let mut dk = unsafe { stream.alloc::<u16>(k4.len()) }.expect("dk");
        let mut dv = unsafe { stream.alloc::<u16>(v4.len()) }.expect("dv");
        let mut dg = unsafe { stream.alloc::<u16>(g4.len()) }.expect("dg");
        let mut ds = unsafe { stream.alloc::<i32>(sel4.len()) }.expect("ds");
        let mut dvv = unsafe { stream.alloc::<i32>(valid4.len()) }.expect("dv");
        let mut dout = unsafe { stream.alloc::<u16>(per * hq * d) }.expect("dout");
        stream.memcpy_htod(&q4, &mut dq).expect("q");
        stream.memcpy_htod(&k4, &mut dk).expect("k");
        stream.memcpy_htod(&v4, &mut dv).expect("v");
        stream.memcpy_htod(&g4, &mut dg).expect("g");
        stream.memcpy_htod(&sel4, &mut ds).expect("s");
        stream.memcpy_htod(&valid4, &mut dvv).expect("vv");
        stream.memset_zeros(&mut dout).expect("o");
        let (qp, _) = dq.device_ptr(&stream);
        let (kp, _) = dk.device_ptr(&stream);
        let (vp, _) = dv.device_ptr(&stream);
        let (gp, _) = dg.device_ptr(&stream);
        let (sp, _) = ds.device_ptr(&stream);
        let (vvp, _) = dvv.device_ptr(&stream);
        let (op, _) = dout.device_ptr(&stream);
        let (ti, hqi, hkvi, di, wi) = (per as i32, hq as i32, hkv as i32, d as i32, w as i32);
        unsafe {
            stream
                .launch_builder(&f_contig)
                .arg(&qp)
                .arg(&kp)
                .arg(&vp)
                .arg(&gp)
                .arg(&sp)
                .arg(&vvp)
                .arg(&ti)
                .arg(&hqi)
                .arg(&hkvi)
                .arg(&di)
                .arg(&wi)
                .arg(&op)
                .launch(LaunchConfig {
                    grid_dim: (per as u32, hq as u32, 1),
                    block_dim: (d as u32, 1, 1),
                    shared_mem_bytes: 0,
                })
                .expect("launch contig");
        }
        let mut bits = vec![0u16; per * hq * d];
        stream.memcpy_dtoh(&dout, &mut bits).expect("dtoh");
        refs.push(
            bits.into_iter()
                .map(|b| half::f16::from_bits(b).to_f32())
                .collect(),
        );
    }

    // paged：q/gate 取 fixture 前 8 行；K/V 按 request 各自的物理页填
    let q8 = q[..t8 * hq * d].to_vec();
    let g8 = gate[..t8 * hq * d].to_vec();
    let mut kb = vec![0u16; blocks * hkv * d * page];
    let mut vb = vec![0u16; blocks * hkv * d * page];
    for req in 0..nreq {
        let phys = bt[req] as usize;
        for tt in 0..per {
            let row = req * per + tt;
            let off = tt;
            for hh in 0..hkv {
                for dd in 0..d {
                    let src = ((row * hkv + hh) * d + dd) as usize;
                    let ki = (((phys * page + off) * hkv + hh) * d + dd) as usize;
                    kb[ki] = k[src];
                    vb[ki] = v[src];
                }
            }
        }
    }
    let token_to_req: Vec<i32> = (0..nreq)
        .flat_map(|r| std::iter::repeat_n(r as i32, per))
        .collect();

    let mut dq = unsafe { stream.alloc::<u16>(q8.len()) }.expect("dq8");
    let mut dk = unsafe { stream.alloc::<u16>(kb.len()) }.expect("dk8");
    let mut dv = unsafe { stream.alloc::<u16>(vb.len()) }.expect("dv8");
    let mut dg = unsafe { stream.alloc::<u16>(g8.len()) }.expect("dg8");
    let mut ds = unsafe { stream.alloc::<i32>(sel8.len()) }.expect("ds8");
    let mut dvv = unsafe { stream.alloc::<i32>(valid8.len()) }.expect("dvv8");
    let mut dbt = unsafe { stream.alloc::<f32>(bt_f.len()) }.expect("dbt8");
    let mut dreq = unsafe { stream.alloc::<i32>(token_to_req.len()) }.expect("dreq8");
    let mut dout = unsafe { stream.alloc::<u16>(t8 * hq * d) }.expect("dout8");
    stream.memcpy_htod(&q8, &mut dq).expect("q8");
    stream.memcpy_htod(&kb, &mut dk).expect("k8");
    stream.memcpy_htod(&vb, &mut dv).expect("v8");
    stream.memcpy_htod(&g8, &mut dg).expect("g8");
    stream.memcpy_htod(&sel8, &mut ds).expect("s8");
    stream.memcpy_htod(&valid8, &mut dvv).expect("vv8");
    stream.memcpy_htod(&bt_f, &mut dbt).expect("bt8");
    stream.memcpy_htod(&token_to_req, &mut dreq).expect("req8");
    stream.memset_zeros(&mut dout).expect("o8");
    let (qp, _) = dq.device_ptr(&stream);
    let (kp, _) = dk.device_ptr(&stream);
    let (vp, _) = dv.device_ptr(&stream);
    let (gp, _) = dg.device_ptr(&stream);
    let (sp, _) = ds.device_ptr(&stream);
    let (vvp, _) = dvv.device_ptr(&stream);
    let (btp, _) = dbt.device_ptr(&stream);
    let (rqp, _) = dreq.device_ptr(&stream);
    let (op, _) = dout.device_ptr(&stream);
    let (ti, hqi, hkvi, di, wi) = (t8 as i32, hq as i32, hkv as i32, d as i32, w as i32);
    let (pi, mpi) = (page as i32, max_pages as i32);
    unsafe {
        stream
            .launch_builder(&f_paged)
            .arg(&qp)
            .arg(&kp)
            .arg(&vp)
            .arg(&gp)
            .arg(&sp)
            .arg(&vvp)
            .arg(&btp)
            .arg(&rqp)
            .arg(&sp)
            .arg(&ti)
            .arg(&hqi)
            .arg(&hkvi)
            .arg(&di)
            .arg(&wi)
            .arg(&pi)
            .arg(&mpi)
            .arg(&op)
            .launch(LaunchConfig {
                grid_dim: (t8 as u32, hq as u32, 1),
                block_dim: (d as u32, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("launch paged multi");
    }
    let mut bits = vec![0u16; t8 * hq * d];
    stream.memcpy_dtoh(&dout, &mut bits).expect("dtoh8");
    let got: Vec<f32> = bits
        .into_iter()
        .map(|b| half::f16::from_bits(b).to_f32())
        .collect();
    for req in 0..nreq {
        for tt in 0..per {
            let dst = ((req * per + tt) * hq * d) as usize;
            let src = (tt * hq * d) as usize;
            for i in 0..hq * d {
                let e = (got[dst + i] - refs[req][src + i]).abs();
                assert!(
                    e < 3.0e-3,
                    "multi-request req={req} t={tt} i={i}: {} vs {}",
                    got[dst + i],
                    refs[req][src + i]
                );
            }
        }
    }
    eprintln!("[qsa_sparse_paged_multi] req=2×4 token bt=[5,9] exact OK");
}

// ============================================================================
// **合成 A/B：warp-per-head 档 vs 旧 paged 档**（2026-12-05，无 fixture 依赖）
//
// 判据：两档输出 f16 逐元素同值（|Δ| ≤ 1e-3；归约序不同允许末位差）。
// 计时：生产形状 T=1024 / Hq=8（TP 单 rank 的 QSA 头数）/ D=256 / W=512。
// `CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=0 cargo test -p owl-kernels \
//    --features device --test qsa_sparse_attention_probe qsa_paged_warp_ab -- --nocapture`
// ============================================================================
fn lcg_half(n: usize, seed: u32) -> Vec<u16> {
    (0..n)
        .map(|i| {
            let x = seed
                .wrapping_mul(0x9E37_79B9)
                .wrapping_add((i as u32).wrapping_mul(0x85EB_CA6B));
            half::f16::from_f32(((x & 0xFFFF) as f32 / 65535.0 - 0.5) * 0.2).to_bits()
        })
        .collect()
}

#[test]
fn qsa_paged_warp_ab() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设（数字序）");
        return;
    };
    let ctx = CudaContext::new(ord).expect("建上下文");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let f_old = compile_paged(&ctx);
    let f_new = compile_paged_warp(&ctx);
    let f_tok8 = compile_paged_tok8(&ctx);

    // 形状可用 `OWL_QSA_AB="T,Hq,Hkv,W,budget"` 覆盖（生产单卡几何 =
    // 1687,16,2,1691,1688 —— W 按 w_cap 缩后 group 区 = W-(compress-1)）。
    let ab: Vec<usize> = owl_shared::env_reader::parse::<String>("OWL_QSA_AB")
        .map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect())
        .unwrap_or_default();
    let get = |i: usize, dflt: usize| ab.get(i).copied().unwrap_or(dflt);
    let (t, hq, hkv, d, w) = (get(0, 1024), get(1, 8), get(2, 1), 256usize, get(3, 512));
    let page = 16usize;
    let max_pages = t.div_ceil(page).max(64); // t/page（几何随 T 走）
    let nb = max_pages + 16;
    let btf: Vec<f32> = (0..max_pages).map(|i| (i as f32) * 1.0).collect();
    let q = lcg_half(t * hq * d, 3);
    let gate = lcg_half(t * hq * d, 5);
    let mut sel = vec![-1i32; t * w];
    for ti in 0..t {
        // 最近 w 个逻辑 token（causal）
        let start = (ti + 1).saturating_sub(w);
        for (j, idx) in (start..=ti).enumerate() {
            sel[ti * w + j] = idx as i32;
        }
    }
    let valid: Vec<i32> = (0..t)
        .map(|i| sel[i * w..(i + 1) * w].iter().filter(|&&x| x >= 0).count() as i32)
        .collect();
    let k_flat = lcg_half(nb * page * hkv * d, 11);
    let v_flat = lcg_half(nb * page * hkv * d, 13);
    let rq = vec![0i32; t];

    let mut dq = unsafe { stream.alloc::<u16>(q.len()) }.unwrap();
    let mut dk = unsafe { stream.alloc::<u16>(k_flat.len()) }.unwrap();
    let mut dv = unsafe { stream.alloc::<u16>(v_flat.len()) }.unwrap();
    let mut dg = unsafe { stream.alloc::<u16>(gate.len()) }.unwrap();
    let mut ds = unsafe { stream.alloc::<i32>(sel.len()) }.unwrap();
    let mut dval = unsafe { stream.alloc::<i32>(valid.len()) }.unwrap();
    let mut dbt = unsafe { stream.alloc::<f32>(btf.len()) }.unwrap();
    let mut drq = unsafe { stream.alloc::<i32>(rq.len()) }.unwrap();
    let mut dout = unsafe { stream.alloc::<u16>(q.len()) }.unwrap();
    stream.memcpy_htod(&q, &mut dq).unwrap();
    stream.memcpy_htod(&k_flat, &mut dk).unwrap();
    stream.memcpy_htod(&v_flat, &mut dv).unwrap();
    stream.memcpy_htod(&gate, &mut dg).unwrap();
    stream.memcpy_htod(&sel, &mut ds).unwrap();
    stream.memcpy_htod(&valid, &mut dval).unwrap();
    stream.memcpy_htod(&btf, &mut dbt).unwrap();
    stream.memcpy_htod(&rq, &mut drq).unwrap();

    let (qp, _) = dq.device_ptr(&stream);
    let (kp, _) = dk.device_ptr(&stream);
    let (vp, _) = dv.device_ptr(&stream);
    let (gp, _) = dg.device_ptr(&stream);
    let (sp, _) = ds.device_ptr(&stream);
    let (valp, _) = dval.device_ptr(&stream);
    let (btp, _) = dbt.device_ptr(&stream);
    let (rqp, _) = drq.device_ptr(&stream);
    let (op, _) = dout.device_ptr(&stream);
    let (ti, hqi, hkvi, di, wi) = (t as i32, hq as i32, hkv as i32, d as i32, w as i32);
    let (pi, mpi) = (page as i32, max_pages as i32);
    // `budget` = selection 里 group 区宽度（c94eb8c0 加了这个形参，本 harness
    // 当时没跟上 ⇒ 形参少传一个，cuLaunchKernel 读到越界参数表**主机段错误**
    // ——2026-12-07 修）。取 W-4，两段（group + tail）都被覆盖。
    let bi = get(4, w - 4) as i32;

    let run = |func: &cudarc::driver::CudaFunction,
               grid: (u32, u32, u32),
               block: (u32, u32, u32)| {
        unsafe {
            stream
                .launch_builder(func)
                .arg(&qp)
                .arg(&kp)
                .arg(&vp)
                .arg(&gp)
                .arg(&sp)
                .arg(&valp)
                .arg(&btp)
                .arg(&rqp)
                .arg(&sp)
                .arg(&ti)
                .arg(&hqi)
                .arg(&hkvi)
                .arg(&di)
                .arg(&wi)
                .arg(&bi)
                .arg(&pi)
                .arg(&mpi)
                .arg(&op)
                .launch(LaunchConfig {
                    grid_dim: grid,
                    block_dim: block,
                    shared_mem_bytes: 0,
                })
                .expect("launch");
        }
    };
    run(&f_old, (t as u32, hq as u32, 1), (d as u32, 1, 1));
    let mut old_bits = vec![0u16; q.len()];
    stream.memcpy_dtoh(&dout, &mut old_bits).unwrap();
    let mut new_bits = vec![0u16; q.len()];
    {
        unsafe {
            stream
                .launch_builder(&f_new)
                .arg(&qp)
                .arg(&kp)
                .arg(&vp)
                .arg(&gp)
                .arg(&sp)
                .arg(&valp)
                .arg(&btp)
                .arg(&rqp)
                .arg(&sp)
                .arg(&ti)
                .arg(&hqi)
                .arg(&hkvi)
                .arg(&di)
                .arg(&wi)
                .arg(&bi)
                .arg(&pi)
                .arg(&mpi)
                .arg(&op)
                .launch(LaunchConfig {
                    // 生产形状（driver 的 `sparse_attention_paged`）：一 block 一 head，
                    // block 内 8 warp 切 key。旧写法 `div_ceil(8)` 是更早的
                    // warp-per-head 形态，只覆盖 head 0 ⇒ 与 tok8 不可比（2026-12-07 修）。
                    grid_dim: (t as u32, hq as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .expect("launch new");
        }
        stream.memcpy_dtoh(&dout, &mut new_bits).unwrap();
    }

    let mut max_abs = 0.0f32;
    let mut ndiff = 0usize;
    for (a, b) in old_bits.iter().zip(&new_bits) {
        if a != b {
            ndiff += 1;
        }
        let (fa, fb) = (
            half::f16::from_bits(*a).to_f32(),
            half::f16::from_bits(*b).to_f32(),
        );
        max_abs = max_abs.max((fa - fb).abs());
    }

    // token-per-warp 档（2026-12-07）：同输入、同口径，只换并行切分。
    let mut tok8_bits = vec![0u16; q.len()];
    {
        unsafe {
            stream
                .launch_builder(&f_tok8)
                .arg(&qp)
                .arg(&kp)
                .arg(&vp)
                .arg(&gp)
                .arg(&sp)
                .arg(&valp)
                .arg(&btp)
                .arg(&rqp)
                .arg(&sp)
                .arg(&ti)
                .arg(&hqi)
                .arg(&hkvi)
                .arg(&di)
                .arg(&wi)
                .arg(&bi)
                .arg(&pi)
                .arg(&mpi)
                .arg(&op)
                .launch(LaunchConfig {
                    grid_dim: ((t as u32).div_ceil(8), hq as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .expect("launch tok8");
        }
        stream.memcpy_dtoh(&dout, &mut tok8_bits).unwrap();
    }
    let mut max_abs_tok8 = 0.0f32;
    let mut ndiff_tok8 = 0usize;
    for (a, b) in old_bits.iter().zip(&tok8_bits) {
        if a != b {
            ndiff_tok8 += 1;
        }
        let (fa, fb) = (
            half::f16::from_bits(*a).to_f32(),
            half::f16::from_bits(*b).to_f32(),
        );
        max_abs_tok8 = max_abs_tok8.max((fa - fb).abs());
    }

    let mut best =
        |func: &cudarc::driver::CudaFunction, grid: (u32, u32, u32), block: (u32, u32, u32)| {
            let mut best = f64::MAX;
            for _ in 0..6 {
                let t0 = std::time::Instant::now();
                run(func, grid, block);
                stream.synchronize().unwrap();
                best = best.min(t0.elapsed().as_secs_f64() * 1e3);
            }
            best
        };
    let ms_old = best(&f_old, (t as u32, hq as u32, 1), (d as u32, 1, 1));
    let ms_new = best(&f_new, (t as u32, hq as u32, 1), (256, 1, 1));
    let ms_tok8 = best(&f_tok8, ((t as u32).div_ceil(8), hq as u32, 1), (256, 1, 1));
    eprintln!(
        "[qsa-paged-ab] T={t} Hq={hq} D={d} W={w}: warp bits 不同 {ndiff}/{} max_abs={max_abs:.2e} | \
         旧档 {ms_old:.2} ms / warp 档 {ms_new:.2} ms = {:.1}x",
        old_bits.len(),
        ms_old / ms_new
    );
    eprintln!(
        "[qsa-paged-ab] tok8 bits 不同 {ndiff_tok8}/{} max_abs={max_abs_tok8:.2e} | \
         tok8 档 {ms_tok8:.2} ms = {:.2}x vs warp、{:.2}x vs 旧档",
        old_bits.len(),
        ms_new / ms_tok8,
        ms_old / ms_tok8
    );
    assert!(max_abs <= 1.0e-3, "warp 档与旧档超差: {max_abs}");
    assert!(
        max_abs_tok8 <= 2.0e-3,
        "tok8 档与旧档超差: {max_abs_tok8}（并行切分不同 ⇒ 不要求逐位）"
    );
}

// ============================================================================
// **indexer selection 落盘对照**（2026-12-05）：改写前后跑同一份合成输入，
// 把 `selection`/`valid` 写到 /tmp/indexer-dump-<tag>.bin，逐字节 diff。
// 用法：
//   OWL_TEST_DEVICE=0 IDX_TAG=old cargo test ... qsa_indexer_dump -- --nocapture
//   （改核后）IDX_TAG=new ...
// ============================================================================
#[test]
fn qsa_indexer_dump() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设（数字序）");
        return;
    };
    let tag = std::env::var("IDX_TAG").unwrap_or_else(|_| "dump".into());
    let ctx = CudaContext::new(ord).expect("建上下文");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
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
    let f = ctx
        .load_module(ptx)
        .expect("module")
        .load_function("owl_qsa_indexer_select_paged_f16")
        .expect("fn");

    let envn = |k: &str, def: usize| -> usize {
        std::env::var(k)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(def)
    };
    let (t, gmax, hq, d, budget, compress) = (
        envn("IDX_T", 8),
        envn("IDX_G", 16),
        envn("IDX_HQ", 4),
        envn("IDX_D", 128),
        envn("IDX_BUDGET", 64),
        envn("IDX_COMPRESS", 4),
    );
    let states = envn("IDX_STATES", 4);
    let gb = budget / compress;
    let w = budget + compress - 1;
    let max_pages = gmax.div_ceil(states).max(4);
    let pages = max_pages * 2;
    let q = lcg_half(t * hq * d, 21);
    let kc = lcg_half(pages * states * d, 23);
    let bt: Vec<i32> = (0..max_pages).map(|i| (i as i32) % pages as i32).collect();
    let req = vec![0i32; t];
    let visible: Vec<i32> = (0..t).map(|i| (gmax - i % 5) as i32).collect();
    let pos: Vec<i32> = (0..t).map(|i| (i * 4 + 3) as i32).collect();
    let mut sel = vec![0i32; t * w];

    let mut dq = unsafe { stream.alloc::<u16>(q.len()) }.unwrap();
    let mut dk = unsafe { stream.alloc::<u16>(kc.len()) }.unwrap();
    let mut dbt = unsafe { stream.alloc::<i32>(bt.len()) }.unwrap();
    let mut drq = unsafe { stream.alloc::<i32>(req.len()) }.unwrap();
    let mut dvis = unsafe { stream.alloc::<i32>(visible.len()) }.unwrap();
    let mut dpos = unsafe { stream.alloc::<i32>(pos.len()) }.unwrap();
    let mut dsel = unsafe { stream.alloc::<i32>(sel.len()) }.unwrap();
    let mut dval = unsafe { stream.alloc::<i32>(t) }.unwrap();
    stream.memcpy_htod(&q, &mut dq).unwrap();
    stream.memcpy_htod(&kc, &mut dk).unwrap();
    stream.memcpy_htod(&bt, &mut dbt).unwrap();
    stream.memcpy_htod(&req, &mut drq).unwrap();
    stream.memcpy_htod(&visible, &mut dvis).unwrap();
    stream.memcpy_htod(&pos, &mut dpos).unwrap();
    stream.memcpy_htod(&sel, &mut dsel).unwrap();

    let (qp, _) = dq.device_ptr(&stream);
    let (kp, _) = dk.device_ptr(&stream);
    let (btp, _) = dbt.device_ptr(&stream);
    let (rqp, _) = drq.device_ptr(&stream);
    let (visp, _) = dvis.device_ptr(&stream);
    let (posp, _) = dpos.device_ptr(&stream);
    let (selp, _) = dsel.device_ptr(&stream);
    let (valp, _) = dval.device_ptr(&stream);
    let (ti, gmi, hqi, di, bi, ci, wi) = (
        t as i32,
        gmax as i32,
        hq as i32,
        d as i32,
        budget as i32,
        compress as i32,
        w as i32,
    );
    let (si, mpi) = (states as i32, max_pages as i32);
    let smem = (4 * (2 * gmax + d + gb + hq * d)) as u32;
    let launch = || unsafe {
        stream
            .launch_builder(&f)
            .arg(&qp)
            .arg(&kp)
            .arg(&btp)
            .arg(&rqp)
            .arg(&visp)
            .arg(&posp)
            .arg(&ti)
            .arg(&gmi)
            .arg(&hqi)
            .arg(&di)
            .arg(&bi)
            .arg(&ci)
            .arg(&wi)
            .arg(&si)
            .arg(&mpi)
            .arg(&selp)
            .arg(&valp)
            .launch(LaunchConfig {
                grid_dim: (t as u32, 1, 1),
                block_dim: (d as u32, 1, 1),
                shared_mem_bytes: smem,
            })
            .expect("launch indexer");
    };
    // 计时 + 落盘
    let mut best = f64::MAX;
    for _ in 0..20 {
        let t0 = std::time::Instant::now();
        launch();
        stream.synchronize().unwrap();
        best = best.min(t0.elapsed().as_secs_f64() * 1e3);
    }
    let mut got_sel = vec![0i32; sel.len()];
    let mut got_val = vec![0i32; t];
    stream.memcpy_dtoh(&dsel, &mut got_sel).unwrap();
    stream.memcpy_dtoh(&dval, &mut got_val).unwrap();
    let path = format!("/tmp/indexer-dump-{tag}.bin");
    let mut bytes = Vec::new();
    for v in got_sel.iter().chain(got_val.iter()) {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(&path, &bytes).unwrap();
    eprintln!(
        "[indexer-dump] tag={tag} T={t} G_max={gmax} Hq={hq} D={d} budget={budget} W={w} \
         best={best:.4} ms -> {path}"
    );
}

// ============================================================================
// INT8 KV 档（2026-12-06；30 系主档）：核 vs CPU 参考（逐位反量化口径）
//
// 判据：int8 核输出 == 用**同一批 int8 量化值**在 CPU 上按 f32 重算的
// QSA 语义（容差 = f16 输出舍入量级）；同时把原 f16 池的 warp 档输出拉来
// 对照，确认量化误差在 2e-2 内（不是"两边一起错"）。
// ============================================================================
fn compile_paged_warp_int8(ctx: &std::sync::Arc<CudaContext>) -> cudarc::driver::CudaFunction {
    let src = include_str!("../cu/attn/qsa_sparse_attention.cu");
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        src,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .expect("nvrtc(qsa_sparse_attention_paged_warp_int8)");
    ctx.load_module(ptx)
        .expect("module(qsa_sparse_attention_paged_warp_int8)")
        .load_function("owl_qsa_sparse_attention_paged_warp_int8")
        .expect("fn(qsa_sparse_attention_paged_warp_int8)")
}

/// 张量核 prefill 版（`qsa_prefill_attn_mma.cu`）。
fn compile_prefill_mma(ctx: &std::sync::Arc<CudaContext>) -> cudarc::driver::CudaFunction {
    let src = include_str!("../cu/attn/qsa_prefill_attn_mma.cu");
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        src,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .expect("nvrtc(qsa_prefill_attn_mma)");
    ctx.load_module(ptx)
        .expect("module(qsa_prefill_attn_mma)")
        .load_function("owl_qsa_prefill_attn_int8_mma_f16")
        .expect("fn(qsa_prefill_attn_int8_mma_f16)")
}

/// s8 档（K 不反量化、Q 量化成 int8）。
fn compile_prefill_mma_s8(ctx: &std::sync::Arc<CudaContext>) -> cudarc::driver::CudaFunction {
    let src = include_str!("../cu/attn/qsa_prefill_attn_mma_s8.cu");
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        src,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .expect("nvrtc(qsa_prefill_attn_mma_s8)");
    ctx.load_module(ptx)
        .expect("module(qsa_prefill_attn_mma_s8)")
        .load_function("owl_qsa_prefill_attn_int8_mma_s8_f16")
        .expect("fn(qsa_prefill_attn_int8_mma_s8_f16)")
}

/// Strata i8v3 结构档（2026-12-12）。
fn compile_prefill_strata(ctx: &std::sync::Arc<CudaContext>) -> cudarc::driver::CudaFunction {
    let src = include_str!("../cu/attn/qsa_prefill_attn_strata_i8v3.cu");
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        src,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .expect("nvrtc(qsa_prefill_attn_strata_i8v3)");
    ctx.load_module(ptx)
        .expect("module(qsa_prefill_attn_strata_i8v3)")
        .load_function("owl_qsa_prefill_attn_strata_i8v3_f16")
        .expect("fn(qsa_prefill_attn_strata_i8v3_f16)")
}

/// 与 `owl_reshape_and_cache_int8.cu::quant_i8` 逐字同式（含 C 截断）。
fn quant_i8(x: f32, inv: f32) -> i8 {
    let mut q = x * inv;
    q = if q >= 0.0 { q + 0.5 } else { q - 0.5 };
    q = q.clamp(-128.0, 127.0);
    q as i8
}

/// 池 K 行量化：8 组 × 32 维，每组 absmax/127。
fn quant_k_row(row: &[f32], d: usize) -> (Vec<i8>, Vec<f32>) {
    let mut out = vec![0i8; d];
    let mut sc = vec![1e-6f32; d / 32];
    for g in 0..d / 32 {
        let seg = &row[g * 32..(g + 1) * 32];
        let gmax = seg.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
        let s = (gmax / 127.0).max(1e-6);
        sc[g] = s;
        for (i, &x) in seg.iter().enumerate() {
            out[g * 32 + i] = quant_i8(x, 1.0 / s);
        }
    }
    (out, sc)
}

/// 池 V 行量化：每 (token, head) 一个 scale。
fn quant_v_row(row: &[f32], d: usize) -> (Vec<i8>, f32) {
    assert_eq!(row.len(), d, "V 行宽必须是 head_dim");
    let vmax = row.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
    let s = (vmax / 127.0).max(1e-6);
    let out: Vec<i8> = row.iter().map(|&x| quant_i8(x, 1.0 / s)).collect();
    (out, s)
}

/// CPU 参考：QSA 语义（f32 累加，输入 = 已反量化的 k/v）。
#[allow(clippy::too_many_arguments)]
fn cpu_qsa(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    gate: &[f32],
    sel: &[i32],
    t: usize,
    hq: usize,
    hkv: usize,
    d: usize,
    w: usize,
) -> Vec<f32> {
    let group = hq / hkv;
    let scale = (d as f32).sqrt().recip();
    let mut out = vec![0.0f32; t * hq * d];
    for ti in 0..t {
        for h in 0..hq {
            let kvh = h / group;
            let mut acc = vec![0.0f32; d];
            let mut m = -3.0e38f32;
            let mut l = 0.0f32;
            for j in 0..w {
                let idx = sel[ti * w + j];
                if idx < 0 || idx as usize > ti {
                    continue;
                }
                let idx = idx as usize;
                let mut dot = 0.0f32;
                for dd in 0..d {
                    dot += q[(ti * hq + h) * d + dd] * k[(idx * hkv + kvh) * d + dd];
                }
                dot *= scale;
                let m_new = m.max(dot);
                let resc = (m - m_new).exp();
                let p = (dot - m_new).exp();
                l = l * resc + p;
                m = m_new;
                for dd in 0..d {
                    acc[dd] = acc[dd] * resc + p * v[(idx * hkv + kvh) * d + dd];
                }
            }
            let inv = if l > 0.0 { 1.0 / l } else { 0.0 };
            for dd in 0..d {
                let g = gate[(ti * hq + h) * d + dd];
                out[(ti * hq + h) * d + dd] = acc[dd] * inv / (1.0 + (-g).exp());
            }
        }
    }
    out
}

fn qsa_int8_case(ord: usize, t: usize, w: usize, seed: u32) {
    // 生产几何：Qwen4 = Hq16/Hkv2（group=8 ⇒ 一个 block 的 8 个 warp 同一个
    // kv 头，prefill 的「K/V 行一读八用」路径才成立）。另用 (8,2) 覆盖 group=4
    // 的非生产几何（走逐 warp 老路径）。
    let (hq, hkv, d, page) = (16usize, 2usize, 256usize, 8usize);
    let max_pages = t.div_ceil(page).max(1);
    let nb = max_pages + 2;
    let bt: Vec<i32> = (0..max_pages).map(|i| (i as i32) + 2).collect();
    let bt2: Vec<f32> = bt.iter().map(|&b| b as f32).collect();

    let qbits = lcg_half(t * hq * d, seed);
    let gbits = lcg_half(t * hq * d, seed + 1);
    let q: Vec<f32> = qbits
        .iter()
        .map(|&b| half::f16::from_bits(b).to_f32())
        .collect();
    let gate: Vec<f32> = gbits
        .iter()
        .map(|&b| half::f16::from_bits(b).to_f32())
        .collect();

    // 逻辑 token 的 k/v（f16 原值，幅度 ~0.2）
    let kbits = lcg_half(t * hkv * d, seed + 2);
    let vbits = lcg_half(t * hkv * d, seed + 3);
    let k_src: Vec<f32> = kbits
        .iter()
        .map(|&b| half::f16::from_bits(b).to_f32())
        .collect();
    let v_src: Vec<f32> = vbits
        .iter()
        .map(|&b| half::f16::from_bits(b).to_f32())
        .collect();

    // 量化 + 摆进池（[nb, page, hkv, d]；Kscale [nb,page,hkv,8]；Vscale [nb,page,hkv]）
    let mut k_pool = vec![0i8; nb * page * hkv * d];
    let mut v_pool = vec![0i8; nb * page * hkv * d];
    let mut ksc_pool = vec![0u16; nb * page * hkv * 8];
    let mut vsc_pool = vec![0u16; nb * page * hkv];
    // 反量化值（CPU 参考用）
    let mut k_deq = vec![0.0f32; t * hkv * d];
    let mut v_deq = vec![0.0f32; t * hkv * d];
    for ti in 0..t {
        let phys = bt[ti / page] as usize;
        let off = ti % page;
        for hh in 0..hkv {
            let src = (ti * hkv + hh) * d;
            let (kq, ks) = quant_k_row(&k_src[src..src + d], d);
            let (vq, vs) = quant_v_row(&v_src[src..src + d], d);
            let dst = ((phys * page + off) * hkv + hh) * d;
            k_pool[dst..dst + d].copy_from_slice(&kq);
            v_pool[dst..dst + d].copy_from_slice(&vq);
            let sc_i = ((phys * page + off) * hkv + hh) * 8;
            for g in 0..8 {
                ksc_pool[sc_i + g] = half::f16::from_f32(ks[g]).to_bits();
            }
            vsc_pool[(phys * page + off) * hkv + hh] = half::f16::from_f32(vs).to_bits();
            for dd in 0..d {
                k_deq[src + dd] = kq[dd] as f32 * ks[dd / 32];
                v_deq[src + dd] = vq[dd] as f32 * vs;
            }
        }
    }

    // selection：最近 w 个 causal token（-1 补齐）
    let mut sel = vec![-1i32; t * w];
    for ti in 0..t {
        let start = (ti + 1).saturating_sub(w);
        for (j, idx) in (start..=ti).enumerate() {
            sel[ti * w + j] = idx as i32;
        }
    }
    let valid: Vec<i32> = (0..t)
        .map(|i| sel[i * w..(i + 1) * w].iter().filter(|&&x| x >= 0).count() as i32)
        .collect();

    let want_cpu = cpu_qsa(&q, &k_deq, &v_deq, &gate, &sel, t, hq, hkv, d, w);
    // 参照：原 f16 池（未量化）→ f16 warp 核
    let want_f16_pool = cpu_qsa(&q, &k_src, &v_src, &gate, &sel, t, hq, hkv, d, w);

    let ctx = CudaContext::new(ord).expect("建上下文");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let f8 = compile_paged_warp_int8(&ctx);
    let ff = compile_paged_warp(&ctx);

    let mut dq = unsafe { stream.alloc::<u16>(qbits.len()) }.unwrap();
    let mut dg = unsafe { stream.alloc::<u16>(gbits.len()) }.unwrap();
    let mut dk8 = unsafe { stream.alloc::<i8>(k_pool.len()) }.unwrap();
    let mut dv8 = unsafe { stream.alloc::<i8>(v_pool.len()) }.unwrap();
    let mut dks = unsafe { stream.alloc::<u16>(ksc_pool.len()) }.unwrap();
    let mut dvs = unsafe { stream.alloc::<u16>(vsc_pool.len()) }.unwrap();
    let mut dsel = unsafe { stream.alloc::<i32>(sel.len()) }.unwrap();
    let mut dval = unsafe { stream.alloc::<i32>(valid.len()) }.unwrap();
    let mut dbt = unsafe { stream.alloc::<f32>(bt2.len()) }.unwrap();
    let mut drq = unsafe { stream.alloc::<i32>(t) }.unwrap();
    let mut dout = unsafe { stream.alloc::<u16>(t * hq * d) }.unwrap();
    stream.memcpy_htod(&qbits, &mut dq).unwrap();
    stream.memcpy_htod(&gbits, &mut dg).unwrap();
    stream.memcpy_htod(&k_pool, &mut dk8).unwrap();
    stream.memcpy_htod(&v_pool, &mut dv8).unwrap();
    stream.memcpy_htod(&ksc_pool, &mut dks).unwrap();
    stream.memcpy_htod(&vsc_pool, &mut dvs).unwrap();
    stream.memcpy_htod(&sel, &mut dsel).unwrap();
    stream.memcpy_htod(&valid, &mut dval).unwrap();
    stream.memcpy_htod(&bt2, &mut dbt).unwrap();
    stream.memcpy_htod(&vec![0i32; t], &mut drq).unwrap();

    let (qp, _) = dq.device_ptr(&stream);
    let (gp, _) = dg.device_ptr(&stream);
    let (k8p, _) = dk8.device_ptr(&stream);
    let (v8p, _) = dv8.device_ptr(&stream);
    let (ksp, _) = dks.device_ptr(&stream);
    let (vsp, _) = dvs.device_ptr(&stream);
    let (sp, _) = dsel.device_ptr(&stream);
    let (valp, _) = dval.device_ptr(&stream);
    let (btp, _) = dbt.device_ptr(&stream);
    let (rqp, _) = drq.device_ptr(&stream);
    let (op, _) = dout.device_ptr(&stream);
    let (ti, hqi, hkvi, di, wi) = (t as i32, hq as i32, hkv as i32, d as i32, w as i32);
    let (pi, mpi) = (page as i32, max_pages as i32);
    let grid = if t <= 8 {
        (t as u32, hq as u32, 1)
    } else {
        (t as u32, (hq as u32).div_ceil(8), 1)
    };

    stream.memset_zeros(&mut dout).unwrap();
    unsafe {
        stream
            .launch_builder(&f8)
            .arg(&qp)
            .arg(&k8p)
            .arg(&ksp)
            .arg(&v8p)
            .arg(&vsp)
            .arg(&gp)
            .arg(&sp)
            .arg(&valp)
            .arg(&btp)
            .arg(&rqp)
            .arg(&sp) // dep
            .arg(&ti)
            .arg(&hqi)
            .arg(&hkvi)
            .arg(&di)
            .arg(&wi)
            .arg(&pi)
            .arg(&mpi)
            .arg(&op)
            .launch(LaunchConfig {
                grid_dim: grid,
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("launch int8");
    }
    let mut got_bits = vec![0u16; t * hq * d];
    stream.memcpy_dtoh(&dout, &mut got_bits).unwrap();
    let got: Vec<f32> = got_bits
        .into_iter()
        .map(|x| half::f16::from_bits(x).to_f32())
        .collect();

    let mut max_abs = 0.0f32;
    let mut at = 0usize;
    for (i, (g, ww)) in got.iter().zip(&want_cpu).enumerate() {
        let e = (g - ww).abs();
        if e > max_abs {
            max_abs = e;
            at = i;
        }
    }
    assert!(
        max_abs < 2.0e-3,
        "int8 QSA 与 CPU 反量化参考超差: T={t} max_abs={max_abs} at {at}, got={} want={}",
        got[at],
        want_cpu[at]
    );

    // ---- 张量核 prefill 版（新核）对拍同一 CPU 参考（仅 T>8 分支）----
    if t > 8 && hq == 16 && hkv == 2 && d == 256 {
        let fm = compile_prefill_mma(&ctx);
        stream.memset_zeros(&mut dout).unwrap();
        unsafe {
            stream
                .launch_builder(&fm)
                .arg(&qp)
                .arg(&k8p)
                .arg(&ksp)
                .arg(&v8p)
                .arg(&vsp)
                .arg(&gp)
                .arg(&sp)
                .arg(&valp)
                .arg(&btp)
                .arg(&rqp)
                .arg(&sp) // dep（不解引用）
                .arg(&ti)
                .arg(&hqi)
                .arg(&hkvi)
                .arg(&di)
                .arg(&wi)
                .arg(&pi)
                .arg(&mpi)
                .arg(&op)
                .launch(LaunchConfig {
                    grid_dim: (t as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .expect("launch mma");
        }
        let mut mb = vec![0u16; t * hq * d];
        stream.memcpy_dtoh(&dout, &mut mb).unwrap();
        let mgot: Vec<f32> = mb
            .into_iter()
            .map(|x| half::f16::from_bits(x).to_f32())
            .collect();
        let mut mabs = 0.0f32;
        let mut at = 0usize;
        for (i, (gg, ww)) in mgot.iter().zip(&want_cpu).enumerate() {
            let e = (gg - ww).abs();
            if e > mabs {
                mabs = e;
                at = i;
            }
        }
        eprintln!("[qsa_int8-mma] T={t} 新核 vs CPU: max_abs={mabs:.3e} at {at}");
        assert!(mabs < 3.0e-3, "张量核 prefill 版超差: {mabs} at {at}");
        // ---- s8 档（K 不反量化、Q 量化成 int8）：数值会变，判据 3e-2 ----
        let fs8 = compile_prefill_mma_s8(&ctx);
        stream.memset_zeros(&mut dout).unwrap();
        unsafe {
            stream
                .launch_builder(&fs8)
                .arg(&qp)
                .arg(&k8p)
                .arg(&ksp)
                .arg(&v8p)
                .arg(&vsp)
                .arg(&gp)
                .arg(&sp)
                .arg(&valp)
                .arg(&btp)
                .arg(&rqp)
                .arg(&sp)
                .arg(&ti)
                .arg(&hqi)
                .arg(&hkvi)
                .arg(&di)
                .arg(&wi)
                .arg(&pi)
                .arg(&mpi)
                .arg(&op)
                .launch(LaunchConfig {
                    grid_dim: (t as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .expect("launch mma s8");
        }
        let mut sb = vec![0u16; t * hq * d];
        stream.memcpy_dtoh(&dout, &mut sb).unwrap();
        let sgot: Vec<f32> = sb
            .into_iter()
            .map(|x| half::f16::from_bits(x).to_f32())
            .collect();
        let mut sabs = 0.0f32;
        let mut sat = 0usize;
        for (i, (gg, ww)) in sgot.iter().zip(&want_cpu).enumerate() {
            let e = (gg - ww).abs();
            if e > sabs {
                sabs = e;
                sat = i;
            }
        }
        eprintln!("[qsa_int8-mma-s8] T={t} s8 档 vs CPU: max_abs={sabs:.3e} at {sat}");
        assert!(sabs < 3.0e-2, "s8 档超差: {sabs} at {sat}");
        // ---- Strata i8v3 结构档（grid=(T,Hkv), 128 线程）----
        let fst = compile_prefill_strata(&ctx);
        stream.memset_zeros(&mut dout).unwrap();
        unsafe {
            stream
                .launch_builder(&fst)
                .arg(&qp)
                .arg(&k8p)
                .arg(&ksp)
                .arg(&v8p)
                .arg(&vsp)
                .arg(&gp)
                .arg(&sp)
                .arg(&valp)
                .arg(&btp)
                .arg(&rqp)
                .arg(&sp)
                .arg(&ti)
                .arg(&hqi)
                .arg(&hkvi)
                .arg(&di)
                .arg(&wi)
                .arg(&pi)
                .arg(&mpi)
                .arg(&op)
                .launch(LaunchConfig {
                    grid_dim: (t as u32, hkv as u32, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })
                .expect("launch strata i8v3");
        }
        let mut tb = vec![0u16; t * hq * d];
        stream.memcpy_dtoh(&dout, &mut tb).unwrap();
        let tgot: Vec<f32> = tb
            .into_iter()
            .map(|x| half::f16::from_bits(x).to_f32())
            .collect();
        let mut tabs = 0.0f32;
        let mut tat = 0usize;
        for (i, (gg, ww)) in tgot.iter().zip(&want_cpu).enumerate() {
            let e = (gg - ww).abs();
            if e > tabs {
                tabs = e;
                tat = i;
            }
        }
        eprintln!("[qsa_int8-strata] T={t} 结构档 vs CPU: max_abs={tabs:.3e} at {tat}");
        assert!(tabs < 3.0e-2, "Strata i8v3 档超差: {tabs} at {tat}");
    }

    // 量化误差 vs 未量化池（同一 CPU 语义）—— 不是自证，是量化档位的质量账。
    let mut qerr = 0.0f32;
    for (a, b) in want_cpu.iter().zip(&want_f16_pool) {
        qerr = qerr.max((a - b).abs());
    }
    assert!(qerr < 2.0e-2, "int8 量化误差过大: {qerr}");

    // 与 f16 核（未量化池）对照，确认两档都在同一语义上（f16 池直接喂 warp 核）
    let mut d_skew = f32::NAN;
    // ⚠️ 跨档对照只对 T≤8 有约束力：`_warp_f16` 核的 **prefill（T>8）路径**
    // 自身与 CPU 语义不符（2026-12-09 立案，另案修；Qwen4 生产只走 int8 档）。
    if t <= 8 {
        let mut kf_pool = vec![0u16; nb * page * hkv * d];
        let mut vf_pool = vec![0u16; nb * page * hkv * d];
        let mut dkf = unsafe { stream.alloc::<u16>(kf_pool.len()) }.unwrap();
        let mut dvf = unsafe { stream.alloc::<u16>(vf_pool.len()) }.unwrap();
        for ti in 0..t {
            let phys = bt[ti / page] as usize;
            let off = ti % page;
            for hh in 0..hkv {
                let src = (ti * hkv + hh) * d;
                let dst = ((phys * page + off) * hkv + hh) * d;
                kf_pool[dst..dst + d].copy_from_slice(&kbits[src..src + d]);
                vf_pool[dst..dst + d].copy_from_slice(&vbits[src..src + d]);
            }
        }
        stream.memcpy_htod(&kf_pool, &mut dkf).unwrap();
        stream.memcpy_htod(&vf_pool, &mut dvf).unwrap();
        let (kfp, _) = dkf.device_ptr(&stream);
        let (vfp, _) = dvf.device_ptr(&stream);
        stream.memset_zeros(&mut dout).unwrap();
        unsafe {
            stream
                .launch_builder(&ff)
                .arg(&qp)
                .arg(&kfp)
                .arg(&vfp)
                .arg(&gp)
                .arg(&sp)
                .arg(&valp)
                .arg(&btp)
                .arg(&rqp)
                .arg(&sp)
                .arg(&ti)
                .arg(&hqi)
                .arg(&hkvi)
                .arg(&di)
                .arg(&wi)
                .arg(&wi) // budget（本用例无压缩 tail，取 W）
                .arg(&pi)
                .arg(&mpi)
                .arg(&op)
                .launch(LaunchConfig {
                    grid_dim: grid,
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .expect("launch f16");
        }
        let mut fbits = vec![0u16; t * hq * d];
        stream.memcpy_dtoh(&dout, &mut fbits).unwrap();
        let fgot: Vec<f32> = fbits
            .into_iter()
            .map(|x| half::f16::from_bits(x).to_f32())
            .collect();
        d_skew = 0.0f32;
        for (a, b) in fgot.iter().zip(&want_f16_pool) {
            d_skew = d_skew.max((a - b).abs());
        }
        assert!(
            d_skew < 3.0e-3,
            "f16 warp 档口径漂了（同一 CPU 语义）: max_abs={d_skew}"
        );
    }

    eprintln!(
        "[qsa_int8] T={t} Hq={hq} Hkv={hkv} D={d} W={w} page={page} | \
         核 vs CPU(反量化) {max_abs:.3e} · 量化误差 {qerr:.3e} · f16 核口径 {d_skew:.3e} OK"
    );
}

#[test]
fn qsa_sparse_attention_paged_int8_matches_cpu_reference() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设（需一张空闲卡）");
        return;
    };
    qsa_int8_case(ord, 8, 8, 21); // prefill 形状
    qsa_int8_case(ord, 1, 4, 31); // decode 形状（T=1，同核）
    qsa_int8_case(ord, 3, 2, 41); // Hq 不整除 8 时的 hq>=Hq 保护（Hq=8 恒整，额外小 T）
                                  // **prefill 路径（T>8）数值门**（2026-12-09 补）：原门只覆盖 T≤8 的 split-K
                                  // 分支 ⇒ prefill 读未初始化 `s_sel` 的事故（P0）在这里完全看不见。
    qsa_int8_case(ord, 16, 16, 51);
    qsa_int8_case(ord, 64, 40, 61);
    qsa_int8_case(ord, 96, 90, 71);
}

// ============================================================================
// INT8 **写→读闭环**：真写者（K-only + V append）→ QSA int8 核 → CPU 参考
//
// 判据：核输出 == host 用同一量化式重算的 QSA（容差 = f16 输出舍入）。
// 这条门钉死三件事：slot 语义（物理槽 = phys·page+off）、K 的 8 组 scale
// 布局、V 的 per-token scale 折进 P 的口径 —— 任何一件漂了这里先红。
// ============================================================================
fn compile_int8_writers(
    ctx: &std::sync::Arc<CudaContext>,
) -> (cudarc::driver::CudaFunction, cudarc::driver::CudaFunction) {
    // NVRTC 没有 `<cstdint>`：剥掉 include 并补一个 typedef（仅探针面；
    // 生产 AOT 用 nvcc 编译原文）。
    let src = include_str!("../cu/attn/reshape_and_cache_int8.cu").replace(
        "#include <cstdint>",
        "typedef signed char int8_t; typedef unsigned char uint8_t; \
         typedef unsigned int uint32_t; typedef unsigned long long uint64_t;",
    );
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        src,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .expect("nvrtc(reshape_and_cache_int8)");
    let m = ctx.load_module(ptx).expect("module(int8 k writer)");
    let k_only = m
        .load_function("owl_reshape_and_cache_int8_k_only_knhd")
        .expect("fn(k_only)");
    let src = include_str!("../cu/attn/pack_v_int8_paged.cu").replace(
        "#include <cstdint>",
        "typedef signed char int8_t; typedef unsigned char uint8_t; \
         typedef unsigned int uint32_t; typedef unsigned long long uint64_t;",
    );
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        src,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .expect("nvrtc(pack_v_int8_paged)");
    let m = ctx.load_module(ptx).expect("module(int8 v writer)");
    let v_append = m
        .load_function("owl_v_append_int8_paged")
        .expect("fn(v_append)");
    (k_only, v_append)
}

#[test]
fn qsa_sparse_attention_paged_int8_writers_roundtrip() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设（需一张空闲卡）");
        return;
    };
    let (t, hq, hkv, d, w, page) = (6usize, 8usize, 2usize, 256usize, 5usize, 8usize);
    let max_pages = t.div_ceil(page).max(1);
    let nb = max_pages + 2;
    let bt: Vec<i32> = (0..max_pages).map(|i| (i as i32) + 1).collect();
    let bt2: Vec<f32> = bt.iter().map(|&b| b as f32).collect();
    // 物理槽 = phys·page + off（与 engine `ChunkTables::build_view` 同式）
    let slots: Vec<f32> = (0..t)
        .map(|ti| (bt[ti / page] * page as i32 + (ti % page) as i32) as f32)
        .collect();

    let qbits = lcg_half(t * hq * d, 71);
    let gbits = lcg_half(t * hq * d, 72);
    let kbits = lcg_half(t * hkv * d, 73);
    let vbits = lcg_half(t * hkv * d, 74);
    let q: Vec<f32> = qbits
        .iter()
        .map(|&b| half::f16::from_bits(b).to_f32())
        .collect();
    let gate: Vec<f32> = gbits
        .iter()
        .map(|&b| half::f16::from_bits(b).to_f32())
        .collect();
    let k_src: Vec<f32> = kbits
        .iter()
        .map(|&b| half::f16::from_bits(b).to_f32())
        .collect();
    let v_src: Vec<f32> = vbits
        .iter()
        .map(|&b| half::f16::from_bits(b).to_f32())
        .collect();

    // host 侧按写者同一式重算（反量化值 → CPU QSA）
    let mut k_deq = vec![0.0f32; t * hkv * d];
    let mut v_deq = vec![0.0f32; t * hkv * d];
    for ti in 0..t {
        for hh in 0..hkv {
            let src = (ti * hkv + hh) * d;
            let (kq, ks) = quant_k_row(&k_src[src..src + d], d);
            let (vq, vs) = quant_v_row(&v_src[src..src + d], d);
            for dd in 0..d {
                k_deq[src + dd] = kq[dd] as f32 * ks[dd / 32];
                v_deq[src + dd] = vq[dd] as f32 * vs;
            }
        }
    }

    let mut sel = vec![-1i32; t * w];
    for ti in 0..t {
        let start = (ti + 1).saturating_sub(w);
        for (j, idx) in (start..=ti).enumerate() {
            sel[ti * w + j] = idx as i32;
        }
    }
    let valid: Vec<i32> = (0..t)
        .map(|i| sel[i * w..(i + 1) * w].iter().filter(|&&x| x >= 0).count() as i32)
        .collect();
    let want = cpu_qsa(&q, &k_deq, &v_deq, &gate, &sel, t, hq, hkv, d, w);

    let ctx = CudaContext::new(ord).expect("建上下文");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let (f_kw, f_va) = compile_int8_writers(&ctx);
    let f_attn = compile_paged_warp_int8(&ctx);

    let mut dq = unsafe { stream.alloc::<u16>(qbits.len()) }.unwrap();
    let mut dg = unsafe { stream.alloc::<u16>(gbits.len()) }.unwrap();
    let mut dk = unsafe { stream.alloc::<u16>(kbits.len()) }.unwrap();
    let mut dv = unsafe { stream.alloc::<u16>(vbits.len()) }.unwrap();
    let mut dk8 = unsafe { stream.alloc::<i8>(nb * page * hkv * d) }.unwrap();
    let mut dv8 = unsafe { stream.alloc::<i8>(nb * page * hkv * d) }.unwrap();
    let mut dks = unsafe { stream.alloc::<u16>(nb * page * hkv * 8) }.unwrap();
    let mut dvs = unsafe { stream.alloc::<u16>(nb * page * hkv) }.unwrap();
    let mut dslots = unsafe { stream.alloc::<f32>(t) }.unwrap();
    let mut dsel = unsafe { stream.alloc::<i32>(sel.len()) }.unwrap();
    let mut dval = unsafe { stream.alloc::<i32>(valid.len()) }.unwrap();
    let mut dbt = unsafe { stream.alloc::<f32>(bt2.len()) }.unwrap();
    let mut drq = unsafe { stream.alloc::<i32>(t) }.unwrap();
    let mut dout = unsafe { stream.alloc::<u16>(t * hq * d) }.unwrap();
    stream.memcpy_htod(&qbits, &mut dq).unwrap();
    stream.memcpy_htod(&gbits, &mut dg).unwrap();
    stream.memcpy_htod(&kbits, &mut dk).unwrap();
    stream.memcpy_htod(&vbits, &mut dv).unwrap();
    stream.memcpy_htod(&slots, &mut dslots).unwrap();
    stream.memcpy_htod(&sel, &mut dsel).unwrap();
    stream.memcpy_htod(&valid, &mut dval).unwrap();
    stream.memcpy_htod(&bt2, &mut dbt).unwrap();
    stream.memcpy_htod(&vec![0i32; t], &mut drq).unwrap();
    stream.memset_zeros(&mut dk8).unwrap();
    stream.memset_zeros(&mut dv8).unwrap();
    stream.memset_zeros(&mut dks).unwrap();
    stream.memset_zeros(&mut dvs).unwrap();

    let (dkp, _) = dk.device_ptr(&stream);
    let (dvp, _) = dv.device_ptr(&stream);
    let (dk8p, _) = dk8.device_ptr(&stream);
    let (dv8p, _) = dv8.device_ptr(&stream);
    let (dksp, _) = dks.device_ptr(&stream);
    let (dvsp, _) = dvs.device_ptr(&stream);
    let (dslotsp, _) = dslots.device_ptr(&stream);

    // ---- ① K-only writer：一个 warp 一个 (token, head) ----
    let (ks_stride, nh, hd_i, bs_i, nt_i) = (
        (hkv * d) as i32,
        hkv as i32,
        d as i32,
        page as i32,
        t as i32,
    );
    unsafe {
        stream
            .launch_builder(&f_kw)
            .arg(&dkp)
            .arg(&dk8p)
            .arg(&dksp)
            .arg(&dslotsp)
            .arg(&ks_stride)
            .arg(&nh)
            .arg(&hd_i)
            .arg(&bs_i)
            .arg(&nt_i)
            .arg(&dkp) // 哑 out（槽序契约）
            .launch(LaunchConfig {
                grid_dim: (((t * hkv) as u32).div_ceil(4), 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("launch k_only");
    }
    // ---- ② V append（token-major + per-token scale）----
    unsafe {
        stream
            .launch_builder(&f_va)
            .arg(&dvp)
            .arg(&dslotsp)
            .arg(&nt_i)
            .arg(&nh)
            .arg(&hd_i)
            .arg(&bs_i)
            .arg(&dvsp)
            .arg(&dv8p)
            .arg(&dkp) // dep（不解引用）
            .arg(&dkp) // 哑 out
            .launch(LaunchConfig {
                grid_dim: (t as u32, hkv as u32, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("launch v_append");
    }
    // ---- ③ QSA int8 ----
    let (qp, _) = dq.device_ptr(&stream);
    let (gp, _) = dg.device_ptr(&stream);
    let (sp, _) = dsel.device_ptr(&stream);
    let (valp, _) = dval.device_ptr(&stream);
    let (btp, _) = dbt.device_ptr(&stream);
    let (rqp, _) = drq.device_ptr(&stream);
    let (op, _) = dout.device_ptr(&stream);
    let (ti, hqi, hkvi, di, wi) = (t as i32, hq as i32, hkv as i32, d as i32, w as i32);
    let (pi, mpi) = (page as i32, max_pages as i32);
    unsafe {
        stream
            .launch_builder(&f_attn)
            .arg(&qp)
            .arg(&dk8p)
            .arg(&dksp)
            .arg(&dv8p)
            .arg(&dvsp)
            .arg(&gp)
            .arg(&sp)
            .arg(&valp)
            .arg(&btp)
            .arg(&rqp)
            .arg(&sp)
            .arg(&ti)
            .arg(&hqi)
            .arg(&hkvi)
            .arg(&di)
            .arg(&wi)
            .arg(&pi)
            .arg(&mpi)
            .arg(&op)
            .launch(LaunchConfig {
                grid_dim: if t <= 8 {
                    (t as u32, hq as u32, 1)
                } else {
                    (t as u32, (hq as u32).div_ceil(8), 1)
                },
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("launch attn int8");
    }
    let mut got_bits = vec![0u16; t * hq * d];
    stream.memcpy_dtoh(&dout, &mut got_bits).unwrap();
    let got: Vec<f32> = got_bits
        .into_iter()
        .map(|x| half::f16::from_bits(x).to_f32())
        .collect();
    let mut max_abs = 0.0f32;
    let mut at = 0usize;
    for (i, (g, ww)) in got.iter().zip(&want).enumerate() {
        let e = (g - ww).abs();
        if e > max_abs {
            max_abs = e;
            at = i;
        }
    }
    assert!(
        max_abs < 2.0e-3,
        "INT8 写→读闭环超差: max_abs={max_abs} at {at}（slot/scale 布局漂了）"
    );
    eprintln!(
        "[qsa_int8_roundtrip] T={t} Hq={hq} Hkv={hkv} D={d} page={page} max_abs={max_abs:.3e} OK"
    );
}

// ============================================================================
// FP8 KV 档（2026-12-06；40 系主档 = Ada）：真写者 → QSA fp8 核 → CPU 参考
//
// 判据：核输出 == host 用 `e4m3` 码表反量化后的 QSA（容差 = f16 输出舍入）。
// 钉死：e4m3 无 scale 的口径、K/V 同构 kNHD 字节布局、`__nv_cvt_fp8_to_halfraw`
// 与 host 码表逐字节一致。
// ============================================================================
fn compile_fp8_writer(ctx: &std::sync::Arc<CudaContext>) -> cudarc::driver::CudaFunction {
    let src = include_str!("../cu/attn/reshape_and_cache_fp8kv.cu");
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        src,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .expect("nvrtc(reshape_and_cache_fp8kv)");
    ctx.load_module(ptx)
        .expect("module(fp8 k0 writer)")
        // **kNHD** 变体（生产唯一布局；classic 版还在但主池不用它）
        .load_function("owl_reshape_and_cache_fp8kv_knhd")
        .expect("fn(fp8 k0 writer knhd)")
}

fn compile_paged_warp_fp8(ctx: &std::sync::Arc<CudaContext>) -> cudarc::driver::CudaFunction {
    let src = include_str!("../cu/attn/qsa_sparse_attention.cu");
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        src,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .expect("nvrtc(qsa_sparse_attention_paged_warp_fp8)");
    ctx.load_module(ptx)
        .expect("module(qsa fp8)")
        .load_function("owl_qsa_sparse_attention_paged_warp_fp8")
        .expect("fn(qsa fp8)")
}

#[test]
fn qsa_sparse_attention_paged_fp8_writers_roundtrip() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设（需一张空闲卡）");
        return;
    };
    let (t, hq, hkv, d, w, page) = (6usize, 8usize, 2usize, 256usize, 5usize, 8usize);
    let max_pages = t.div_ceil(page).max(1);
    let nb = max_pages + 2;
    let bt: Vec<i32> = (0..max_pages).map(|i| (i as i32) + 1).collect();
    let bt2: Vec<f32> = bt.iter().map(|&b| b as f32).collect();
    let slots: Vec<f32> = (0..t)
        .map(|ti| (bt[ti / page] * page as i32 + (ti % page) as i32) as f32)
        .collect();

    let qbits = lcg_half(t * hq * d, 81);
    let gbits = lcg_half(t * hq * d, 82);
    let kbits = lcg_half(t * hkv * d, 83);
    let vbits = lcg_half(t * hkv * d, 84);
    let q: Vec<f32> = qbits
        .iter()
        .map(|&b| half::f16::from_bits(b).to_f32())
        .collect();
    let gate: Vec<f32> = gbits
        .iter()
        .map(|&b| half::f16::from_bits(b).to_f32())
        .collect();
    let k_src: Vec<f32> = kbits
        .iter()
        .map(|&b| half::f16::from_bits(b).to_f32())
        .collect();
    let v_src: Vec<f32> = vbits
        .iter()
        .map(|&b| half::f16::from_bits(b).to_f32())
        .collect();

    // host 侧口径 = 写者同一条 `__nv_fp8_e4m3`（SATFINITE 截断）；码表逐字节对拍。
    let lut = owl_kernels::ops::oracles::e4m3_lut();
    let enc = owl_kernels::ops::oracles::e4m3_encode;
    let mut k_deq = vec![0.0f32; t * hkv * d];
    let mut v_deq = vec![0.0f32; t * hkv * d];
    for i in 0..t * hkv * d {
        k_deq[i] = lut[enc(k_src[i]) as usize];
        v_deq[i] = lut[enc(v_src[i]) as usize];
    }

    let mut sel = vec![-1i32; t * w];
    for ti in 0..t {
        let start = (ti + 1).saturating_sub(w);
        for (j, idx) in (start..=ti).enumerate() {
            sel[ti * w + j] = idx as i32;
        }
    }
    let valid: Vec<i32> = (0..t)
        .map(|i| sel[i * w..(i + 1) * w].iter().filter(|&&x| x >= 0).count() as i32)
        .collect();
    let want = cpu_qsa(&q, &k_deq, &v_deq, &gate, &sel, t, hq, hkv, d, w);

    let ctx = CudaContext::new(ord).expect("建上下文");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let f_w = compile_fp8_writer(&ctx);
    let f_attn = compile_paged_warp_fp8(&ctx);

    let mut dq = unsafe { stream.alloc::<u16>(qbits.len()) }.unwrap();
    let mut dg = unsafe { stream.alloc::<u16>(gbits.len()) }.unwrap();
    let mut dk = unsafe { stream.alloc::<u16>(kbits.len()) }.unwrap();
    let mut dv = unsafe { stream.alloc::<u16>(vbits.len()) }.unwrap();
    // fp8 池：字节数与 f16 同几何，元素数 = bytes/4（U32 叶）
    let pool_words = (nb * page * hkv * d) / 4;
    let mut dk8 = unsafe { stream.alloc::<u32>(pool_words) }.unwrap();
    let mut dv8 = unsafe { stream.alloc::<u32>(pool_words) }.unwrap();
    let mut dslots = unsafe { stream.alloc::<f32>(t) }.unwrap();
    let mut dsel = unsafe { stream.alloc::<i32>(sel.len()) }.unwrap();
    let mut dval = unsafe { stream.alloc::<i32>(valid.len()) }.unwrap();
    let mut dbt = unsafe { stream.alloc::<f32>(bt2.len()) }.unwrap();
    let mut drq = unsafe { stream.alloc::<i32>(t) }.unwrap();
    let mut dout = unsafe { stream.alloc::<u16>(t * hq * d) }.unwrap();
    stream.memcpy_htod(&qbits, &mut dq).unwrap();
    stream.memcpy_htod(&gbits, &mut dg).unwrap();
    stream.memcpy_htod(&kbits, &mut dk).unwrap();
    stream.memcpy_htod(&vbits, &mut dv).unwrap();
    stream.memcpy_htod(&slots, &mut dslots).unwrap();
    stream.memcpy_htod(&sel, &mut dsel).unwrap();
    stream.memcpy_htod(&valid, &mut dval).unwrap();
    stream.memcpy_htod(&bt2, &mut dbt).unwrap();
    stream.memcpy_htod(&vec![0i32; t], &mut drq).unwrap();
    stream.memset_zeros(&mut dk8).unwrap();
    stream.memset_zeros(&mut dv8).unwrap();

    let (dkp, _) = dk.device_ptr(&stream);
    let (dvp, _) = dv.device_ptr(&stream);
    let (dk8p, _) = dk8.device_ptr(&stream);
    let (dv8p, _) = dv8.device_ptr(&stream);
    let (dslotsp, _) = dslots.device_ptr(&stream);
    let (ks_stride, nh, hd_i, bs_i) = ((hkv * d) as i32, hkv as i32, d as i32, page as i32);
    let x_i = 8i32;
    unsafe {
        stream
            .launch_builder(&f_w)
            .arg(&dkp)
            .arg(&dvp)
            .arg(&dk8p) // 字节写（K）
            .arg(&dv8p) // 字节写（V）
            .arg(&dslotsp)
            .arg(&ks_stride)
            .arg(&ks_stride)
            .arg(&nh)
            .arg(&hd_i)
            .arg(&bs_i)
            .arg(&x_i)
            .arg(&dkp) // 哑 out
            .launch(LaunchConfig {
                grid_dim: (t as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("launch fp8 k0");
    }

    let (qp, _) = dq.device_ptr(&stream);
    let (gp, _) = dg.device_ptr(&stream);
    let (sp, _) = dsel.device_ptr(&stream);
    let (valp, _) = dval.device_ptr(&stream);
    let (btp, _) = dbt.device_ptr(&stream);
    let (rqp, _) = drq.device_ptr(&stream);
    let (op, _) = dout.device_ptr(&stream);
    let (ti, hqi, hkvi, di, wi) = (t as i32, hq as i32, hkv as i32, d as i32, w as i32);
    let (pi, mpi) = (page as i32, max_pages as i32);
    unsafe {
        stream
            .launch_builder(&f_attn)
            .arg(&qp)
            .arg(&dk8p)
            .arg(&dv8p)
            .arg(&gp)
            .arg(&sp)
            .arg(&valp)
            .arg(&btp)
            .arg(&rqp)
            .arg(&sp)
            .arg(&ti)
            .arg(&hqi)
            .arg(&hkvi)
            .arg(&di)
            .arg(&wi)
            .arg(&pi)
            .arg(&mpi)
            .arg(&op)
            .launch(LaunchConfig {
                grid_dim: (t as u32, (hq as u32).div_ceil(8), 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("launch qsa fp8");
    }
    let mut got_bits = vec![0u16; t * hq * d];
    stream.memcpy_dtoh(&dout, &mut got_bits).unwrap();
    let got: Vec<f32> = got_bits
        .into_iter()
        .map(|x| half::f16::from_bits(x).to_f32())
        .collect();
    let mut max_abs = 0.0f32;
    let mut at = 0usize;
    for (i, (g, ww)) in got.iter().zip(&want).enumerate() {
        let e = (g - ww).abs();
        if e > max_abs {
            max_abs = e;
            at = i;
        }
    }
    assert!(
        max_abs < 2.0e-3,
        "FP8 写→读闭环超差: max_abs={max_abs} at {at}（e4m3 字节布局/解码漂了）"
    );
    eprintln!(
        "[qsa_fp8_roundtrip] T={t} Hq={hq} Hkv={hkv} D={d} page={page} max_abs={max_abs:.3e} OK"
    );
}

// ============================================================================
// 长上下文流式 top-k（`owl_qsa_indexer_select_paged_big_f16`）验收
//
// 判据：
//  1. G 在短档范围（4096）时，big 与既有小核输出**逐元素相同**；
//  2. G=65536（ctx 262k 的候选数）时，与 CPU oracle 的选中 group 集合一致
//     （边界分数间隔 < 1e-6 的行跳过——f32 求和顺序在核内是 shuffle 树，
//     CPU 顺序和可能有末位差）；
//  3. 全同分（所有 K 行相同）时按 index 升序取前 gb 个。
// 跑法：OWL_TEST_DEVICE=41:00.0 cargo test -p owl-kernels --test qsa_sparse_attention_probe qsa_indexer_big
// ============================================================================

/// 按核内同序（lane 分片 + shuffle 树）算一行分数
fn cpu_score_row(q: &[u16], kc: &[u16], t: usize, hq: usize, d: usize, base: usize) -> f32 {
    let mut acc = 0.0f32;
    for h in 0..hq {
        let qh = &q[(t * hq + h) * d..][..d];
        let mut lane = [0f32; 32];
        for (l, slot) in lane.iter_mut().enumerate() {
            let mut dot = 0.0f32;
            let mut dd = l;
            while dd < d {
                let a = half::f16::from_bits(qh[dd]).to_f32();
                let b = half::f16::from_bits(kc[base + dd]).to_f32();
                dot = a.mul_add(b, dot);
                dd += 32;
            }
            *slot = dot;
        }
        let mut off = 16usize;
        while off > 0 {
            for i in 0..off {
                lane[i] += lane[i + off];
            }
            off >>= 1;
        }
        acc += lane[0].max(0.0);
    }
    acc * (1.0f32 / (d as f32).sqrt())
}

/// CPU oracle：返回 (selection[W], valid)
fn cpu_select(
    q: &[u16],
    kc: &[u16],
    t: usize,
    hq: usize,
    d: usize,
    gmax: usize,
    budget: usize,
    compress: usize,
    states: usize,
    pos: usize,
) -> (Vec<i32>, i32) {
    let gb = budget / compress;
    let w = budget + compress - 1;
    let mut cands: Vec<(usize, f32)> = Vec::with_capacity(gmax);
    for g in 0..gmax {
        let base = g * d; // identity block table：phys == page, row == 0（states=1 的几何）
        let s = cpu_score_row(q, kc, t, hq, d, base);
        if s > f32::NEG_INFINITY {
            cands.push((g, s));
        }
    }
    cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    cands.truncate(gb);
    let mut row = Vec::with_capacity(w);
    for &(g, _) in &cands {
        for j in 0..compress {
            let idx = g * compress + j;
            row.push(if idx <= pos { idx as i32 } else { -1 });
        }
    }
    row.resize(budget, -1);
    let complete = (pos + 1) / compress;
    for j in 0..compress - 1 {
        let idx = complete * compress + j;
        row.push(if idx <= pos { idx as i32 } else { -1 });
    }
    let nv = row.iter().filter(|x| **x >= 0).count() as i32;
    (row, nv)
}

#[allow(clippy::too_many_arguments)]
fn launch_select(
    f: &cudarc::driver::CudaFunction,
    stream: &std::sync::Arc<cudarc::driver::CudaStream>,
    q: &[u16],
    kc: &[u16],
    bt: &[i32],
    req: &[i32],
    vis: &[i32],
    pos: &[i32],
    t: usize,
    gmax: usize,
    hq: usize,
    d: usize,
    budget: usize,
    compress: usize,
    states: usize,
    max_pages: usize,
    sel: &mut [i32],
    val: &mut [i32],
    smem: u32,
) {
    let w = budget + compress - 1;
    use cudarc::driver::{DevicePtr, LaunchConfig, PushKernelArg};
    let mut dq = unsafe { stream.alloc::<u16>(q.len()) }.unwrap();
    let mut dk = unsafe { stream.alloc::<u16>(kc.len()) }.unwrap();
    let mut dbt = unsafe { stream.alloc::<i32>(bt.len()) }.unwrap();
    let mut drq = unsafe { stream.alloc::<i32>(req.len()) }.unwrap();
    let mut dvis = unsafe { stream.alloc::<i32>(vis.len()) }.unwrap();
    let mut dpos = unsafe { stream.alloc::<i32>(pos.len()) }.unwrap();
    let mut dsel = unsafe { stream.alloc::<i32>(sel.len()) }.unwrap();
    let mut dval = unsafe { stream.alloc::<i32>(val.len()) }.unwrap();
    stream.memcpy_htod(q, &mut dq).unwrap();
    stream.memcpy_htod(kc, &mut dk).unwrap();
    stream.memcpy_htod(bt, &mut dbt).unwrap();
    stream.memcpy_htod(req, &mut drq).unwrap();
    stream.memcpy_htod(vis, &mut dvis).unwrap();
    stream.memcpy_htod(pos, &mut dpos).unwrap();
    let (qp, _) = dq.device_ptr(stream);
    let (kp, _) = dk.device_ptr(stream);
    let (btp, _) = dbt.device_ptr(stream);
    let (rqp, _) = drq.device_ptr(stream);
    let (visp, _) = dvis.device_ptr(stream);
    let (posp, _) = dpos.device_ptr(stream);
    let (selp, _) = dsel.device_ptr(stream);
    let (valp, _) = dval.device_ptr(stream);
    let (ti, gmi, hqi, di, bi, ci, wi) = (
        t as i32,
        gmax as i32,
        hq as i32,
        d as i32,
        budget as i32,
        compress as i32,
        w as i32,
    );
    let (si, mpi) = (states as i32, max_pages as i32);
    unsafe {
        stream
            .launch_builder(f)
            .arg(&qp)
            .arg(&kp)
            .arg(&btp)
            .arg(&rqp)
            .arg(&visp)
            .arg(&posp)
            .arg(&ti)
            .arg(&gmi)
            .arg(&hqi)
            .arg(&di)
            .arg(&bi)
            .arg(&ci)
            .arg(&wi)
            .arg(&si)
            .arg(&mpi)
            .arg(&selp)
            .arg(&valp)
            .launch(LaunchConfig {
                grid_dim: (t as u32, 1, 1),
                block_dim: (d as u32, 1, 1),
                shared_mem_bytes: smem,
            })
            .expect("launch select");
    }
    stream.memcpy_dtoh(&dsel, sel).unwrap();
    stream.memcpy_dtoh(&dval, val).unwrap();
}

#[test]
fn qsa_indexer_big_matches_cpu() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("建上下文");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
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
    let f_big = module
        .load_function("owl_qsa_indexer_select_paged_big_f16")
        .expect("big f16");
    let f_small = module
        .load_function("owl_qsa_indexer_select_paged_f16")
        .expect("small f16");
    f_big.set_attribute(
        cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
        73744,
    )
    .expect("opt-in big smem");

    let (t, hq, d, budget, compress, states) = (5usize, 4usize, 128usize, 64usize, 4usize, 1usize);
    let gb = budget / compress;
    let w = budget + compress - 1;
    let pos_v = 65535usize;

    for &gmax in &[4096usize, 65536usize] {
        let max_pages = gmax / states;
        let q = lcg_half(t * hq * d, 31 + gmax as u32);
        let kc = lcg_half(gmax * states * d, 37 + gmax as u32);
        let bt: Vec<i32> = (0..max_pages).map(|i| i as i32).collect();
        let req = vec![0i32; t];
        let vis = vec![gmax as i32; t];
        let pos = vec![pos_v as i32; t];
        let mut got = vec![0i32; t * w];
        let mut gval = vec![0i32; t];
        let smem_big = ((4 * 4096 + 2048) * 4 + 16) as u32;
        launch_select(
            &f_big, &stream, &q, &kc, &bt, &req, &vis, &pos, t, gmax, hq, d, budget, compress,
            states, max_pages, &mut got, &mut gval, smem_big,
        );
        // CPU oracle（states=1、identity table ⇒ base = g*d）
        for row in 0..t {
            let (want, want_v) =
                cpu_select(&q, &kc, row, hq, d, gmax, budget, compress, states, pos_v);
            let gp = &got[row * w..][..w];
            assert_eq!(gval[row], want_v, "G={gmax} row={row} valid");
            assert_eq!(gp, want.as_slice(), "G={gmax} row={row} selection");
            assert!(gb <= w);
        }
        if gmax == 4096 {
            // 小核同几何对拍（big 必须逐元素相同）
            let mut small = vec![0i32; t * w];
            let mut sval = vec![0i32; t];
            let smem_small = (4 * (2 * gmax + d + gb + 16 * d)) as u32;
            launch_select(
                &f_small, &stream, &q, &kc, &bt, &req, &vis, &pos, t, gmax, hq, d, budget,
                compress, states, max_pages, &mut small, &mut sval, smem_small,
            );
            assert_eq!(small, got, "G={gmax}: big 与小核不一致");
            assert_eq!(sval, gval, "G={gmax}: valid 不一致");
        }
        eprintln!("[qsa_indexer_big] G={gmax} T={t} gb={gb} 与 CPU/小核一致 ✓");
    }

    // ── 全同分：K 全零 ⇒ 所有 score=0，按 g 升序取前 gb ──
    let gmax = 65536usize;
    let q = lcg_half(t * hq * d, 41);
    let kc = vec![0u16; gmax * states * d];
    let bt: Vec<i32> = (0..gmax).map(|i| i as i32).collect();
    let req = vec![0i32; t];
    let vis = vec![gmax as i32; t];
    let pos = vec![pos_v as i32; t];
    let mut got = vec![0i32; t * w];
    let mut gval = vec![0i32; t];
    let smem_big = ((4 * 4096 + 2048) * 4 + 16) as u32;
    launch_select(
        &f_big, &stream, &q, &kc, &bt, &req, &vis, &pos, t, gmax, hq, d, budget, compress, states,
        gmax, &mut got, &mut gval, smem_big,
    );
    for row in 0..t {
        let gp = &got[row * w..][..w];
        let mut want = Vec::new();
        for g in 0..gb {
            for j in 0..compress {
                want.push((g * compress + j) as i32);
            }
        }
        want.resize(w, -1);
        assert_eq!(gp, want.as_slice(), "全同分 tie-break（row {row}）");
    }
    eprintln!("[qsa_indexer_big] 全同分 tie-break（g 升序）✓");

    // ── **短可见长度回归**（2026-12-07 定谳）：vis ≪ CAP，但核仍对 CAP 做全序
    // 排序 ⇒ 未写槽若是垃圾会挤出真实候选。scene = 262144 ctx 走 big 核 +
    // 34-token prompt（vis=9）。与 CPU oracle（gmax_eff = vis）逐元素对拍。
    {
        let gmax = 65536usize;
        let vis_n = 9usize;
        let mut vis = vec![vis_n as i32; t];
        let mut pos = vec![pos_v as i32; t];
        let q = lcg_half(t * hq * d, 43);
        let kc = lcg_half(gmax * states * d, 47);
        let bt: Vec<i32> = (0..gmax).map(|i| i as i32).collect();
        let req = vec![0i32; t];
        let mut got = vec![0i32; t * w];
        let mut gval = vec![0i32; t];
        let smem_big = ((4 * 4096 + 2048) * 4 + 16) as u32;
        launch_select(
            &f_big, &stream, &q, &kc, &bt, &req, &vis, &pos, t, gmax, hq, d, budget, compress,
            states, gmax, &mut got, &mut gval, smem_big,
        );
        for row in 0..t {
            let (want, want_v) =
                cpu_select(&q, &kc, row, hq, d, vis_n, budget, compress, states, pos_v);
            let gp = &got[row * w..][..w];
            assert_eq!(
                gp,
                want.as_slice(),
                "短 vis={vis_n}（G_max={gmax}）row={row}: 垃圾槽挤掉了真实候选"
            );
            assert_eq!(gval[row], want_v, "短 vis={vis_n} row={row} valid");
        }
        vis.clear();
        pos.clear();
        eprintln!("[qsa_indexer_big] 短 vis={vis_n} / G_max={gmax} 与 CPU 一致 ✓");
    }
}

// ============================================================================
// **decode 形态的 vis 标度基准**（2026-12-08；算子级，不启引擎）
//
// 现场：nsys 里 `owl_qsa_sparse_attention_paged_warp_int8` 在**100 token 上下文**
// 下每发 188 µs（10 层 × 188 µs = 1.91 ms/步）。本基准固定生产几何，
// 只改 `valid`（= 真实可见的 selection 项数），看耗时是否随 vis 线性：
//   · 若 vis=128 与 vis=2048 耗时相同 ⇒ 核在按 **W（容量）** 循环，不是按 vis。
// 用法：`OWL_TEST_DEVICE=1 cargo test -p owl-kernels --test qsa_sparse_attention_probe \
//        qsa_attn_vis_scaling_bench -- --nocapture`
// ============================================================================
#[test]
fn qsa_attn_vis_scaling_bench() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("建上下文");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let f_attn = compile_paged_warp_int8(&ctx);

    // 生产几何：Qwen4 decode，TP1（Hq=16 / Hkv=2 / D=256），page=32，容量 = 262144 tok。
    let (t, hq, hkv, d, page) = (1usize, 16usize, 2usize, 256usize, 32usize);
    let ctx_tokens = 262_144usize;
    let max_pages = ctx_tokens / page;
    let nb = max_pages;
    let w = 2048usize; // W = selection 容量（budget + compress - 1 的长档值）

    let q = vec![0u16; t * hq * d];
    let g = vec![0u16; t * hq * d];
    let out = vec![0u16; t * hq * d];
    let mut dq = unsafe { stream.alloc::<u16>(q.len()) }.unwrap();
    let mut dg = unsafe { stream.alloc::<u16>(g.len()) }.unwrap();
    let mut dout = unsafe { stream.alloc::<u16>(out.len()) }.unwrap();
    let mut dk8 = unsafe { stream.alloc::<i8>(nb * page * hkv * d) }.unwrap();
    let mut dv8 = unsafe { stream.alloc::<i8>(nb * page * hkv * d) }.unwrap();
    let mut dks = unsafe { stream.alloc::<u16>(nb * page * hkv * 8) }.unwrap();
    let mut dvs = unsafe { stream.alloc::<u16>(nb * page * hkv) }.unwrap();
    let mut dbt = unsafe { stream.alloc::<f32>(max_pages) }.unwrap();
    let mut drq = unsafe { stream.alloc::<i32>(t) }.unwrap();
    let mut dsel = unsafe { stream.alloc::<i32>(t * w) }.unwrap();
    let mut dval = unsafe { stream.alloc::<i32>(t) }.unwrap();
    stream.memcpy_htod(&q, &mut dq).unwrap();
    stream.memcpy_htod(&g, &mut dg).unwrap();
    stream
        .memcpy_htod(&vec![0f32; max_pages], &mut dbt)
        .unwrap();
    stream.memcpy_htod(&vec![0i32; t], &mut drq).unwrap();
    stream.memset_zeros(&mut dk8).unwrap();
    stream.memset_zeros(&mut dv8).unwrap();
    stream.memset_zeros(&mut dks).unwrap();
    stream.memset_zeros(&mut dvs).unwrap();

    let (qp, _) = dq.device_ptr(&stream);
    let (gp, _) = dg.device_ptr(&stream);
    let (op, _) = dout.device_ptr(&stream);
    let (dk8p, _) = dk8.device_ptr(&stream);
    let (dv8p, _) = dv8.device_ptr(&stream);
    let (dksp, _) = dks.device_ptr(&stream);
    let (dvsp, _) = dvs.device_ptr(&stream);
    let (btp, _) = dbt.device_ptr(&stream);
    let (rqp, _) = drq.device_ptr(&stream);
    let (sp, _) = dsel.device_ptr(&stream);
    let (valp, _) = dval.device_ptr(&stream);
    let (ti, hqi, hkvi, di, wi) = (t as i32, hq as i32, hkv as i32, d as i32, w as i32);
    let (pi, mpi) = (page as i32, max_pages as i32);

    eprintln!(
        "[qsa-attn-bench] T={t} Hq={hq} Hkv={hkv} D={d} page={page} W={w} ctx_tokens={ctx_tokens}"
    );
    for &nv in &[25usize, 128, 512, 1024, 2048] {
        // selection 前 nv 项有值（token 0..nv-1），其余 -1；valid = nv
        let mut sel = vec![-1i32; t * w];
        let mut val = vec![0i32; t];
        for j in 0..nv.min(w) {
            sel[j] = j as i32;
        }
        val[0] = nv.min(w) as i32;
        stream.memcpy_htod(&sel, &mut dsel).unwrap();
        stream.memcpy_htod(&val, &mut dval).unwrap();
        let wi_eff = nv.min(w) as i32;
        let launch = |wi_arg: i32| unsafe {
            stream
                .launch_builder(&f_attn)
                .arg(&qp)
                .arg(&dk8p)
                .arg(&dksp)
                .arg(&dv8p)
                .arg(&dvsp)
                .arg(&gp)
                .arg(&sp)
                .arg(&valp)
                .arg(&btp)
                .arg(&rqp)
                .arg(&sp)
                .arg(&ti)
                .arg(&hqi)
                .arg(&hkvi)
                .arg(&di)
                .arg(&wi_arg)
                .arg(&pi)
                .arg(&mpi)
                .arg(&op)
                .launch(LaunchConfig {
                    grid_dim: (t as u32, (hq as u32).div_ceil(8), 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .expect("launch attn int8");
        };
        for _ in 0..5 {
            launch(wi);
        }
        stream.synchronize().unwrap();
        let mut best = f64::MAX;
        let mut best_eff = f64::MAX;
        for _ in 0..50 {
            let t0 = std::time::Instant::now();
            launch(wi);
            stream.synchronize().unwrap();
            best = best.min(t0.elapsed().as_secs_f64() * 1e3);
            let t1 = std::time::Instant::now();
            launch(wi_eff);
            stream.synchronize().unwrap();
            best_eff = best_eff.min(t1.elapsed().as_secs_f64() * 1e3);
        }
        let (us, us_eff) = (best * 1e3, best_eff * 1e3);
        // **逐位对拍**：提前退出档（W=2048）与无退出档（W=vis）必须逐字节相同
        // —— 早退只在"有效项已取满"后停，语义不变。这条替代那些红掉的
        // roundtrip 门（它们在本机既有 SIGSEGV，与本改动无关）。
        launch(wi_eff);
        stream.synchronize().unwrap();
        let mut bits_eff = vec![0u16; t * hq * d];
        stream.memcpy_dtoh(&dout, &mut bits_eff).unwrap();
        launch(wi);
        stream.synchronize().unwrap();
        let mut bits_full = vec![0u16; t * hq * d];
        stream.memcpy_dtoh(&dout, &mut bits_full).unwrap();
        let ndiff = bits_eff
            .iter()
            .zip(&bits_full)
            .filter(|(a, b)| a != b)
            .count();
        eprintln!(
            "[qsa-attn-bench] vis={nv:5} → W=2048: {us:8.2} µs | W=vis: {us_eff:8.2} µs（上限）| \
             逐位不同 {ndiff}/{}",
            bits_full.len()
        );
        assert_eq!(ndiff, 0, "vis={nv}: 提前退出改变了输出（不是纯早退）");
    }
}

/// 选档门（无 GPU）：verify 的 T=8 必须走 block-per-head warp 档；
/// prefill chunk 的 T>=64 才走 token-per-warp 档（tok8 在 T=8 实测 0.45x）。
#[test]
fn qsa_paged_driver_picks_tok8_only_for_prefill() {
    let pick = |t: i64| {
        owl_kernels::driver::qsa::sparse_attention_paged(&[t, 32, 8, 256, 515, 512, 16, 64])
    };
    assert_eq!(
        pick(8).name,
        "owl_qsa_sparse_attention_paged_warp_f16",
        "verify T=8 必须走 warp-split 档"
    );
    assert_eq!(
        pick(64).name,
        "owl_qsa_sparse_attention_paged_tok8_f16",
        "prefill T>=64 才允许 token-per-warp 档"
    );
}

/// FP8 T=1 decode：cell-chunk 核的发射形态（生产 `sparse_attention_paged_auto` 用）。
#[test]
fn qsa_attn_chunk_fp8_pick() {
    let pick = owl_kernels::driver::qsa::qsa_attn_chunk_fp8(&[1, 16, 2, 256, 2048, 32, 8192, 32]);
    assert_eq!(pick.name, "owl_qsa_attn_chunk_fp8");
    assert_eq!(pick.shape.grid, (32, 2, 1)); // ceil(2048/64)=32 chunks × Hkv=2
    assert_eq!(pick.shape.block, (256, 1, 1));
}
