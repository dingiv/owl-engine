//! **QSA paged 前向 GPU 门**（2026-12-05，D6 收口第一门）。
//!
//! 目的：证明「历史全部走分页 cache」这条链在**同一层**上自洽 ——
//! 同一 prompt 用三种执行形态跑同一份权重，输出必须一致：
//!
//! ```text
//! A) 单段 prefill      T=72
//! B) 两段 prefill      T=48 + 24（跨 chunk：carry + 已压缩 group）
//! C) 逐 token decode   72 步（kind=Decode，每步 T=1）
//! ```
//!
//! A vs B 抓「跨 chunk 压缩/carry/slot 表」；A vs C 抓「decode 路径、open group
//! tail、group 边界压缩、页表换算」。物理块表**故意非连续**（3,1,6），
//! 任何「逻辑块=物理块」的假设都会立刻炸。
//!
//! 语义正确性（vs CPU 参考 / HF fixture）已由核级 D3/D4 探针覆盖
//! （`qsa_indexer_probe` / `qsa_sparse_attention_probe`）；本门只验**接线**。
//!
//! 运行：
//! `OWL_TEST_DEVICE=1 cargo test -p owl-models --lib qsa_paged -- --nocapture`

use super::*;
use crate::contract::DeviceClient;
use crate::interpreters::{eval_load, eval_ops};
use crate::layers::rope::Rope;
use crate::module::{ForwardCtx, KvBuffers, LoaderCtx, QuantPlan, StepKind};
use crate::testkit::f32b;

const PAGE: usize = 32;
const NBLOCKS: usize = 8;
const HQ: usize = 2;
const HKV: usize = 1;
const HD: usize = 256;
const HIDDEN: usize = 32;
const COMPRESS: usize = 4;
const BUDGET: usize = 8;
const IDX_HEADS: usize = 2;
// indexer 打分是「一 warp 一组」⇒ D 必须 ≥ 32（D<32 会让 nwarp=0 死循环；
// driver 已有亮门。合成几何因此取 32，不再用 16。
const IDX_DIM: usize = 32;
const ROT: usize = 4;
const EPS: f32 = 1e-6;
const TOTAL: usize = 72;
/// 逻辑页数 = ceil(72/32) = 3；物理块号故意非连续。
const MAX_PAGES: usize = 3;
/// 池视图的向量宽（KvEnv::f16_paged 的 x；只进声明面，不进寻址）
const XV: usize = 8;
/// 单请求可见 group 上界（≥ 72/4 = 18，且 ≤ 池行数 NBLOCKS×8）。
/// 非 2 的幂（24）刻意保留：并行名次 top-k 不要求 2 的幂（2026-12-07 更正）。
const GMAX: usize = 24;

fn idx_cfg() -> Qwen4QsaIndexerCfg {
    Qwen4QsaIndexerCfg {
        heads: IDX_HEADS,
        kv_heads: 1,
        dim: IDX_DIM,
        compress: COMPRESS,
        budget: BUDGET,
        rotary_dim: ROT,
    }
}

fn h16(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|x| half::f16::from_f32(*x).to_le_bytes())
        .collect()
}

fn u32b(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn gen(n: usize, seed: f32, amp: f32) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f32 + seed) * 0.11).sin() * amp)
        .collect()
}

struct Fixture {
    layer: Qwen4Qsa,
    rope: Rope,
    /// 主 KV（kNHD）：`[NBLOCKS, PAGE, HKV, HD]`
    k_cache: TensorOps,
    v_cache: TensorOps,
    /// compressed group keys：`[NBLOCKS, PAGE/COMPRESS, 1, IDX_DIM]`
    compressed: TensorOps,
    carry: TensorOps,
    carry_len: TensorOps,
}

/// 分配零块并转成 `of_block` 叶子（持久块：跨步复用同一块 id）。
async fn zero_block(gpu: &mut owl_cuda::GpuClient, shape: Vec<usize>, dt: Dtype) -> TensorOps {
    let t = TensorOps::zeros(dt, shape.clone());
    let b = eval_ops(t.step(), gpu).await.expect("zero block");
    TensorOps::of_block(b.id, dt, shape)
}

impl Fixture {
    async fn new(gpu: &mut owl_cuda::GpuClient) -> Self {
        let lctx = LoaderCtx {
            mtp: false,
            dtype: Dtype::F16,
            ..Default::default()
        };
        let mut src = std::collections::HashMap::new();
        src.insert("q_proj".to_string(), gen(HQ * HD * 2 * HIDDEN, 3.0, 0.02));
        src.insert("k_proj".to_string(), gen(HKV * HD * HIDDEN, 4.0, 0.02));
        src.insert("v_proj".to_string(), gen(HKV * HD * HIDDEN, 5.0, 0.02));
        src.insert("o_proj".to_string(), gen(HIDDEN * HQ * HD, 6.0, 0.02));
        src.insert("q_norm".to_string(), gen(HD, 7.0, 0.02));
        src.insert("k_norm".to_string(), gen(HD, 8.0, 0.02));
        let qk_rows = IDX_HEADS * IDX_DIM + IDX_DIM;
        src.insert(
            "indexer.index_qk_proj".to_string(),
            gen(qk_rows * HIDDEN, 9.0, 0.05),
        );
        src.insert("indexer.q_layernorm".to_string(), gen(IDX_DIM, 10.0, 0.02));
        src.insert("indexer.k_layernorm".to_string(), gen(IDX_DIM, 11.0, 0.02));

        let layer =
            Qwen4Qsa::new_with_indexer(HQ, HKV, HD, HIDDEN, EPS, QuantPlan::F16, Some(idx_cfg()))
                .expect("Qwen4Qsa::new_with_indexer");
        eval_load(&layer, gpu, &src, &lctx)
            .await
            .expect("装载 QSA 层");

        let rope = Rope::new(TOTAL * 2, HD, ROT, 10_000.0).expect("rope");
        eval_load(&rope, gpu, &rope.tables(), &lctx)
            .await
            .expect("绳表");

        let k_cache = zero_block(gpu, vec![NBLOCKS, HKV, HD / XV, PAGE, XV], Dtype::F16).await;
        let v_cache = zero_block(gpu, vec![NBLOCKS, HKV, HD, PAGE], Dtype::F16).await;
        let compressed =
            zero_block(gpu, vec![NBLOCKS, PAGE / COMPRESS, 1, IDX_DIM], Dtype::F16).await;
        let carry = zero_block(gpu, vec![1, 3, IDX_DIM], Dtype::F16).await;
        let carry_len = zero_block(gpu, vec![1], Dtype::U32).await;

        Self {
            layer,
            rope,
            k_cache,
            v_cache,
            compressed,
            carry,
            carry_len,
        }
    }
}

/// 物理块表（非连续）：逻辑 0/1/2 → 物理 3/1/6。
fn phys_blocks() -> [u32; MAX_PAGES] {
    [3, 1, 6]
}

fn slot_of(pos: usize, bt: &[u32]) -> u32 {
    bt[pos / PAGE] * PAGE as u32 + (pos % PAGE) as u32
}

/// 执行一步（prefill chunk 或 decode），返回本步 token 的 hidden。
async fn step(
    fx: &Fixture,
    gpu: &mut owl_cuda::GpuClient,
    xs: &[f32],
    pos0: usize,
    tokens: usize,
    kind: StepKind,
) -> Vec<f32> {
    let bt = phys_blocks();
    let seq_len = pos0 + tokens;
    let bt_f: Vec<f32> = bt.iter().map(|&b| b as f32).collect();
    // 元数据（语义真源 = `paged::build_metadata`）
    let meta = super::paged::build_metadata(
        super::paged::QsaPagedCfg {
            tokens_per_block: PAGE,
            compress: COMPRESS,
            ring_size: 8,
        },
        &[seq_len],
        &[0, tokens],
        &bt_f,
        MAX_PAGES,
    )
    .expect("build_metadata");

    let t2r = TensorOps::from_host(Dtype::U32, vec![tokens], &u32b(&meta.token_to_req));
    let lpos = TensorOps::from_host(Dtype::U32, vec![tokens], &u32b(&meta.logical_positions));
    let vis = TensorOps::from_host(Dtype::U32, vec![tokens], &u32b(&meta.visible_groups));
    let w = meta.k_work.len();
    let wseq: Vec<u32> = meta.k_work.iter().map(|k| k.seq).collect();
    let wgroup: Vec<u32> = meta.k_work.iter().map(|k| k.group).collect();
    let wslot: Vec<u32> = meta.k_work.iter().map(|k| k.slot).collect();
    let wpos: Vec<f32> = meta
        .k_work
        .iter()
        .map(|k| (k.group * COMPRESS as u32) as f32)
        .collect();
    let t_wseq = TensorOps::from_host(Dtype::U32, vec![w], &u32b(&wseq));
    let t_wgroup = TensorOps::from_host(Dtype::U32, vec![w], &u32b(&wgroup));
    let t_wslot = TensorOps::from_host(Dtype::U32, vec![w], &u32b(&wslot));
    let t_wpos = TensorOps::from_host(Dtype::F32, vec![w], &f32b(&wpos));
    let t_base = TensorOps::from_host(Dtype::U32, vec![1], &u32b(&meta.seq_base));
    let t_qstart = TensorOps::from_host(Dtype::U32, vec![2], &u32b(&meta.query_start));
    let t_bt_u32 = TensorOps::from_host(Dtype::U32, vec![1, MAX_PAGES], &u32b(&bt));
    let t_bt_f32 = TensorOps::from_host(Dtype::F32, vec![1, MAX_PAGES], &f32b(&bt_f));
    let tables = QsaStepTables {
        w_cap: None, // 对拍口径：不缩 W（与旧行为一致）
        token_to_req: &t2r,
        logical_pos: &lpos,
        visible: &vis,
        work_seq: &t_wseq,
        work_group: &t_wgroup,
        work_slot: &t_wslot,
        work_pos: &t_wpos,
        seq_base: &t_base,
        query_start: &t_qstart,
        block_table_u32: &t_bt_u32,
        block_table_f32: &t_bt_f32,
        gmax: GMAX,
    };

    let slots: Vec<f32> = (pos0..pos0 + tokens)
        .map(|p| slot_of(p, &bt) as f32)
        .collect();
    let slots_t = TensorOps::from_host(Dtype::F32, vec![tokens], &f32b(&slots));
    let lens: Vec<f32> = (0..tokens).map(|i| (pos0 + i + 1) as f32).collect();
    let lens_t = TensorOps::from_host(Dtype::F32, vec![tokens], &f32b(&lens));
    let posv: Vec<f32> = (pos0..pos0 + tokens).map(|p| p as f32).collect();
    let pos_t = TensorOps::from_host(Dtype::F32, vec![tokens], &f32b(&posv));
    let xs_t = TensorOps::from_host(Dtype::F16, vec![tokens, HIDDEN], &h16(xs));

    let kv = KvBuffers {
        k_cache: fx.k_cache.clone(),
        v_cache: fx.v_cache.clone(),
        slots: slots_t.clone(),
        kv_lens: lens_t.clone(),
        block_tables: t_bt_f32.clone(),
        int8: None,
    };
    let cache = QsaLayerCache {
        compressed: fx.compressed.clone(),
        carry: fx.carry.clone(),
        carry_len: fx.carry_len.clone(),
        spec_carry_cand: TensorOps::zeros(
            Dtype::F16,
            vec![QSA_SPEC_CARRY_ROWS, 1, 3, IDX_DIM],
        ),
        spec_carry_len_cand: TensorOps::zeros(
            Dtype::U32,
            vec![QSA_SPEC_CARRY_ROWS, 1],
        ),
    };

    let mut ctx = ForwardCtx::minimal(tokens);
    ctx.kind = kind;
    ctx.pos = Some(&pos_t);
    ctx.rope = Some(&fx.rope);
    ctx.kv = Some(&kv);
    ctx.kv_slots = Some(&slots_t);
    ctx.kv_lens = Some(&lens_t);
    ctx.qsa_tables = Some(&tables);
    ctx.qsa_cache = Some(&cache);
    ctx.env.kv = crate::env::KvEnv::f16_paged();

    let out = fx.layer.forward(&xs_t, &ctx);
    if out.is_poisoned() {
        panic!(
            "QSA paged 前向毒化: {}",
            out.err
                .as_ref()
                .map(|e| e.detail.clone())
                .unwrap_or_default()
        );
    }
    let block = eval_ops(out.step(), gpu).await.expect("eval qsa step");
    let mut buf = vec![0u8; tokens * HIDDEN * Dtype::F16.size_bytes()];
    gpu.dtoh(&block, &mut buf).await.expect("dtoh qsa out");
    let got = crate::interpreters::eval::decode_host(Dtype::F16, &buf);
    assert_eq!(got.len(), tokens * HIDDEN);
    got
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[tokio::test]
async fn qsa_paged_chunk_and_decode_equivalent() {
    if !crate::testkit::gpu_enabled() {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    }
    let mut gpu = crate::testkit::gpu_client().await;

    // 输入 token 向量（72 × HIDDEN）
    let xs_all: Vec<f32> = (0..TOTAL * HIDDEN)
        .map(|i| ((i as f32 + 1.0) * 0.07).sin() * 0.6)
        .collect();

    // ---- A：单段 prefill ----
    let t0 = std::time::Instant::now();
    let fx_a = Fixture::new(&mut gpu).await;
    eprintln!("[qsa-e2e] fixture {:.2}s", t0.elapsed().as_secs_f32());
    let out_a = step(&fx_a, &mut gpu, &xs_all, 0, TOTAL, StepKind::Prefill).await;
    eprintln!("[qsa-e2e] A 单段 {:.2}s", t0.elapsed().as_secs_f32());

    // ---- B：两段 prefill（48 + 24，跨 chunk/跨页；独立 cache 块）----
    let fx_b = Fixture::new(&mut gpu).await;
    let mut out_b = Vec::with_capacity(TOTAL * HIDDEN);
    for (pos0, tokens) in [(0usize, 48usize), (48, 24)] {
        let xs = &xs_all[pos0 * HIDDEN..(pos0 + tokens) * HIDDEN];
        out_b.extend(step(&fx_b, &mut gpu, xs, pos0, tokens, StepKind::Prefill).await);
        eprintln!(
            "[qsa-e2e] B 段 {pos0}+{tokens} {:.2}s",
            t0.elapsed().as_secs_f32()
        );
    }

    // ---- C：逐 token decode ----
    let fx_c = Fixture::new(&mut gpu).await;
    let mut out_c = Vec::with_capacity(TOTAL * HIDDEN);
    for p in 0..TOTAL {
        let xs = &xs_all[p * HIDDEN..(p + 1) * HIDDEN];
        out_c.extend(step(&fx_c, &mut gpu, xs, p, 1, StepKind::Decode).await);
        if p % 8 == 0 {
            eprintln!(
                "[qsa-e2e] C decode {p}/{TOTAL} {:.2}s",
                t0.elapsed().as_secs_f32()
            );
        }
    }

    let ab = max_abs(&out_a, &out_b);
    let ac = max_abs(&out_a, &out_c);
    eprintln!("[qsa_paged] 1段 vs 2段 max_abs={ab:.3e} / 1段 vs 逐token max_abs={ac:.3e}");
    assert!(ab < 3e-3, "分块等价超差: {ab:.3e}");
    assert!(ac < 3e-3, "decode 等价超差: {ac:.3e}");

    // 非平凡性门：输出不能是常数（否则上面的等价是空证明）
    let mean = out_a.iter().sum::<f32>() / out_a.len() as f32;
    let var = out_a.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / out_a.len() as f32;
    assert!(var > 1e-8, "输出方差 {var:.3e} 太小 —— 等价门没有区分力");
}
