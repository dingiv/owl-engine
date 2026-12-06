//! Qwen4 QSA 层（2026-12-04）。
//!
//! 本层负责 **indexer 选择 + q/k/v/o 投影 + qk-norm + RoPE + sparse
//! attention**：
//!
//! ```text
//! xs [T,H]
//!   ├ index_qk_proj → indexer q（4×128）/ raw k（1×128）
//!   │   ├ index q：q_layernorm + indexer RoPE
//!   │   └ raw k：group mean + k_layernorm + group 首 token RoPE
//!   ├ top-k → selection [T,W] + valid [T]
//!   ├ q_proj → q_raw [T, 2·Hq·D]（per-head [value|gate] 交错）
//!   ├ k_proj / v_proj
//!   ├ q_norm / k_norm（zero-centered ×(1+w)）
//!   ├ 主 RoPE（partial 64/256）
//!   ├ qsa_gpu::sparse_attention(q,k,v,gate,selection,valid)
//!   └ o_proj → [T,H]
//! ```
//!
//! **paged 路径（2026-12-05，生产唯一路径）**：K/V 落主 KV 池（kNHD），
//! indexer 的 raw K 写 compressed cache（`prepare_compress`）并原地维护
//! 跨 chunk 的 carry；selection 走 `indexer_select_paged`，attention 走
//! `sparse_attention_paged`。prefill chunk 与 decode 同一条路径 ——
//! 分块等价/decode 等价由「所有历史都从分页 cache 读」结构性保证。
//!
//! 没有 cache/表时**响亮毒化**（不静默退回 chunk 内稠密 attention）。
//! [`Qwen4Qsa::forward_with_selection`] 只保留给 fixture / CPU 对照臂
//! （外部注入 selection，chunk 内自洽）——生产不走它。
//!
//! indexer 的 top-k 首版是单线程 O(k·G)，`gmax` 受 48KB smem 约束
//! （≤ ~5500 group ≈ 22k token）；更长上下文需 radix/bitonic。

pub mod gpu;
pub mod paged;
pub mod reference;

#[cfg(test)]
mod paged_e2e;

use crate::contract::{Dtype, ModelError};
use crate::env::KvQuant;
use crate::layers::linear::Linear;
use crate::layers::narrow_strided;
use crate::layers::qwen4_qsa::gpu as qsa_gpu;
use crate::layers::rmsnorm::RmsNorm;
use crate::module::{ForwardCtx, Loadable, LoaderCtx, LoaderOps, Module, PlanSource, StepKind};
use crate::ops::SemanticKernel;
use crate::TensorOps;

/// Qwen4 indexer 几何（官方 4/1×128, compress 4, budget 2048, rotary 64）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4QsaIndexerCfg {
    pub heads: usize,
    pub kv_heads: usize,
    pub dim: usize,
    pub compress: usize,
    pub budget: usize,
    pub rotary_dim: usize,
}

impl Qwen4QsaIndexerCfg {
    pub fn qwen4_35b_a3b() -> Self {
        Self {
            heads: 4,
            kv_heads: 1,
            dim: 128,
            compress: 4,
            budget: 2048,
            rotary_dim: 64,
        }
    }

    pub fn width(&self) -> usize {
        self.budget + self.compress - 1
    }

    fn validate(&self) -> Result<(), String> {
        if self.heads == 0 || self.dim == 0 || self.compress == 0 || self.budget == 0 {
            return Err("Qwen4QsaIndexerCfg: heads/dim/compress/budget 必须 > 0".into());
        }
        if self.kv_heads != 1 {
            return Err(format!(
                "Qwen4QsaIndexerCfg: 当前 GPU compress 只支持 1 个 indexer KV head，得到 {}",
                self.kv_heads
            ));
        }
        // GPU compress 核当前写死 4-token group。
        if self.compress != 4 {
            return Err(format!(
                "Qwen4QsaIndexerCfg: 当前 GPU compress 固定 4，得到 {}",
                self.compress
            ));
        }
        if !self.budget.is_multiple_of(self.compress) {
            return Err(format!(
                "Qwen4QsaIndexerCfg: budget {} 不能被 compress {} 整除",
                self.budget, self.compress
            ));
        }
        if self.rotary_dim == 0 || self.rotary_dim % 2 != 0 || self.rotary_dim > self.dim {
            return Err(format!(
                "Qwen4QsaIndexerCfg: rotary_dim {} 必须为正偶数且 <= dim {}",
                self.rotary_dim, self.dim
            ));
        }
        Ok(())
    }
}

/// D3 paged indexer 的外部视图：compressed cache 与 D1 metadata 由调用方
/// （D2 prepare / engine）准备；本视图只做 indexer q 投影 + paged top-k。
pub struct Qwen4QsaPagedView<'a> {
    /// compressed cache `[blocks, states, 1, idx_dim]` F16。
    pub compressed: &'a TensorOps,
    /// paged select 的 block table（U32；不是主 KV 的 f32 表）。
    pub block_table_u32: &'a TensorOps,
    /// `[T]` request 下标。
    pub token_to_req: &'a TensorOps,
    /// `[T]` 可见完整 group 数。
    pub visible: &'a TensorOps,
    /// `[T]` 原始逻辑位置。
    pub logical_pos: &'a TensorOps,
    /// **单请求可见 group 上界**（top-k 的 smem 预算；取 ceil(max_ctx/compress)）。
    /// 必须是"够用且不超池行数"的上界：太小会截断可见范围。
    pub gmax: usize,
    /// 本步可见 token 上界（同 [`QsaStepTables::w_cap`]；None = 不缩）
    pub w_cap: Option<usize>,
}

/// **QSA 每层持久 cache**（engine 从 `StatePool` 的 `QsaBank` 取叶子）。
///
/// 三件都随序列存活、跨 chunk / 跨步累积；`compressed` 是主 KV 池的
/// 额外 piece（prefix 快照/换出随块走），`carry` / `carry_len` 是固定小账。
///
/// **没有 ring**：vLLM 用 raw ring 保存 open group 的尾部，owl 用
/// `carry`（右对齐 3 行）+ 主池（本 chunk 的 token 已写进池）覆盖同一
/// 语义 ⇒ 不再需要按请求的 ring 槽表。`QsaBank` 里那块 ring 暂留未用
/// （见交接文档 D7，待清理或改作 spec 回滚缓冲）。
pub struct QsaLayerCache {
    /// compressed group keys `[nb, states, 1, idx_dim]` F16。
    pub compressed: TensorOps,
    /// 跨 chunk raw K tail `[S, 3, idx_dim]` F16（右对齐；每步原地更新）。
    pub carry: TensorOps,
    /// carry 有效行数 `[S]` U32。
    pub carry_len: TensorOps,
}

/// **QSA 每 chunk / 每 decode 步的 metadata**（engine 生成，纯设备小表）。
///
/// 语义真源 = [`paged::build_metadata`]：`token_to_req` / `logical_pos` /
/// `visible` / `work_*` / `seq_base` / `query_start` 全部由它一次算出，
/// 引擎只负责打包上传（与 GDN 表同律：每步一张小表，零 D2H）。
pub struct QsaStepTables<'a> {
    /// `[T]` U32：每 token 属于哪个请求。
    pub token_to_req: &'a TensorOps,
    /// `[T]` U32：原始未压缩序列位置（含 prefix）。
    pub logical_pos: &'a TensorOps,
    /// `[T]` U32：每个 query 可见的完整 group 数。
    pub visible: &'a TensorOps,
    /// `[W]` U32：本 chunk 完成的 group 工作项（请求号）。
    pub work_seq: &'a TensorOps,
    /// `[W]` U32：group 号（`pos / compress`）。
    pub work_group: &'a TensorOps,
    /// `[W]` U32：compressed cache 的物理行。
    pub work_slot: &'a TensorOps,
    /// `[W]` F32：group **首 token** 的逻辑位置（组 RoPE 的行号）。
    pub work_pos: &'a TensorOps,
    /// `[S]` U32：本 chunk 每请求的逻辑起点（`seq_len - q_len`）。
    pub seq_base: &'a TensorOps,
    /// `[S+1]` U32：packed token 段起点。
    pub query_start: &'a TensorOps,
    /// `[S, max_pages]` U32：compressed 平面的物理页表（select 用）。
    pub block_table_u32: &'a TensorOps,
    /// `[S, max_pages]` F32：主 KV 的物理页表（attention 用；与上表同值）。
    pub block_table_f32: &'a TensorOps,
    /// 单请求可见 group 数上界（top-k smem 预算；engine 取
    /// `ceil(max_ctx / compress)`，并保证 ≤ 池压缩行数）。
    pub gmax: usize,
    /// **本步可见 token 上界**（`max(visible_groups) * compress`；结构性提速）。
    ///
    /// `Some(cap)` ⇒ selection 宽度 W 按 `min(budget, cap) + compress - 1` 缩
    /// （attention 核按 W 逐条循环；T=907 时旧口径白跑 9 倍）。
    /// `None` = 冻结成 `budget + compress - 1`（decode 图档必须，W 烘进图）。
    pub w_cap: Option<usize>,
}

pub struct Qwen4Qsa {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    indexer: Option<Qwen4QsaIndexerCfg>,
    index_qk: Option<Linear>,
    idx_q_norm: Option<RmsNorm>,
    idx_k_norm: Option<RmsNorm>,
    hq: usize,
    hkv: usize,
    hd: usize,
    hidden: usize,
    eps: f32,
}

impl Qwen4Qsa {
    pub fn new<'a>(
        hq: usize,
        hkv: usize,
        hd: usize,
        hidden: usize,
        eps: f32,
        plan: impl Into<PlanSource<'a>>,
    ) -> Self {
        Self::new_with_indexer(hq, hkv, hd, hidden, eps, plan, None)
            .expect("Qwen4Qsa::new(indexer=None) 结构上不可失败")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_indexer<'a>(
        hq: usize,
        hkv: usize,
        hd: usize,
        hidden: usize,
        eps: f32,
        plan: impl Into<PlanSource<'a>>,
        indexer: Option<Qwen4QsaIndexerCfg>,
    ) -> Result<Self, ModelError> {
        if let Some(ix) = &indexer {
            ix.validate()
                .map_err(|e| ModelError::Msg(format!("Qwen4Qsa: {e}")))?;
        }
        let p = plan.into();
        let facts = p.facts();
        let (index_qk, idx_q_norm, idx_k_norm) = match indexer {
            Some(ix) => {
                let qk_rows = (ix.heads + ix.kv_heads) * ix.dim;
                (
                    Some(Linear::new(
                        "indexer.index_qk_proj",
                        qk_rows,
                        hidden,
                        p.of("indexer.index_qk_proj", qk_rows, hidden),
                    )),
                    Some(RmsNorm::new_by_facts(
                        "indexer.q_layernorm",
                        ix.dim,
                        eps,
                        facts,
                    )),
                    Some(RmsNorm::new_by_facts(
                        "indexer.k_layernorm",
                        ix.dim,
                        eps,
                        facts,
                    )),
                )
            }
            None => (None, None, None),
        };
        Ok(Self {
            q_proj: Linear::new(
                "q_proj",
                hq * hd * 2,
                hidden,
                p.of("q_proj", hq * hd * 2, hidden),
            ),
            k_proj: Linear::new("k_proj", hkv * hd, hidden, p.of("k_proj", hkv * hd, hidden)),
            v_proj: Linear::new("v_proj", hkv * hd, hidden, p.of("v_proj", hkv * hd, hidden)),
            o_proj: Linear::new("o_proj", hidden, hq * hd, p.of("o_proj", hidden, hq * hd)),
            q_norm: RmsNorm::new_by_facts("q_norm", hd, eps, facts),
            k_norm: RmsNorm::new_by_facts("k_norm", hd, eps, facts),
            indexer,
            index_qk,
            idx_q_norm,
            idx_k_norm,
            hq,
            hkv,
            hd,
            hidden,
            eps,
        })
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    /// indexer 几何（无 indexer = None）；状态面/诊断用。
    pub fn indexer_cfg(&self) -> Option<Qwen4QsaIndexerCfg> {
        self.indexer
    }

    pub fn heads(&self) -> (usize, usize, usize) {
        (self.hq, self.hkv, self.hd)
    }

    fn shape(&self, tokens: usize) -> Vec<usize> {
        vec![tokens, self.hidden]
    }

    fn poison(&self, tokens: usize, dtype: Dtype, detail: String) -> TensorOps {
        TensorOps::poisoned(dtype, self.shape(tokens), detail)
    }

    /// 主投影 + sparse attention（selection 已就绪）。
    fn forward_projected(
        &self,
        xs: &TensorOps,
        ctx: &ForwardCtx,
        pos: &TensorOps,
        rope: &crate::layers::rope::Rope,
        selection: &TensorOps,
        valid: &TensorOps,
    ) -> TensorOps {
        let tokens = ctx.tokens;
        if xs.shape() != [tokens, self.hidden] {
            return self.poison(
                tokens,
                xs.dtype,
                format!("Qwen4Qsa: xs {:?} ≠ [{tokens},{}]", xs.shape(), self.hidden),
            );
        }

        let q_raw = self.q_proj.forward(xs, ctx);
        let q = narrow_strided(
            &q_raw,
            tokens * self.hq,
            self.hd * 2,
            0,
            self.hd,
            vec![tokens, self.hq * self.hd],
        );
        let gate = narrow_strided(
            &q_raw,
            tokens * self.hq,
            self.hd * 2,
            self.hd,
            self.hd,
            vec![tokens, self.hq * self.hd],
        );
        let k = self.k_proj.forward(xs, ctx);
        let v = self.v_proj.forward(xs, ctx);

        let q = self.q_norm.forward(&q, ctx);
        let k = self.k_norm.forward(&k, ctx);
        let q = rope.forward_q(ctx, &q, pos, tokens, self.hq);
        let k = rope.forward_k(ctx, &k, pos, tokens, self.hkv);

        let q3 = q.reshape(vec![tokens, self.hq, self.hd]);
        let k3 = k.reshape(vec![tokens, self.hkv, self.hd]);
        let v3 = v.reshape(vec![tokens, self.hkv, self.hd]);
        let g3 = gate.reshape(vec![tokens, self.hq, self.hd]);
        let y3 = qsa_gpu::sparse_attention(&q3, &k3, &v3, &g3, selection, valid);
        let y = y3.reshape(vec![tokens, self.hq * self.hd]);
        self.o_proj.forward(&y, ctx)
    }

    /// 用外部 selection 的前向；`selection [T,W] U32`、`valid [T] U32`。
    pub fn forward_with_selection(
        &self,
        xs: &TensorOps,
        ctx: &ForwardCtx,
        selection: &TensorOps,
        valid: &TensorOps,
    ) -> TensorOps {
        let (pos, rope) = match (ctx.pos, ctx.rope) {
            (Some(p), Some(r)) => (p, r),
            _ => {
                return self.poison(
                    ctx.tokens,
                    xs.dtype,
                    "Qwen4Qsa: 缺 ctx.pos / ctx.rope（不能做 QSA RoPE）".into(),
                )
            }
        };
        self.forward_projected(xs, ctx, pos, rope, selection, valid)
    }

    /// D3：只跑 indexer q + paged top-k/expand。
    ///
    /// `view.compressed` 必须已由 D2 prepare 写好；本方法不写 cache。
    /// 返回 `(selection [T,W] U32, valid [T] U32)`。
    pub fn select_paged(
        &self,
        xs: &TensorOps,
        ctx: &ForwardCtx,
        view: &Qwen4QsaPagedView<'_>,
    ) -> (TensorOps, TensorOps) {
        let Some(ix) = self.indexer else {
            return self.paged_poison(
                ctx.tokens,
                ix_width_or_zero(self.indexer),
                "Qwen4Qsa::select_paged: 未配置 indexer".into(),
            );
        };
        let (pos, rope) = match (ctx.pos, ctx.rope) {
            (Some(p), Some(r)) => (p, r),
            _ => {
                return self.paged_poison(
                    ctx.tokens,
                    ix.width(),
                    "Qwen4Qsa::select_paged: 缺 ctx.pos / ctx.rope".into(),
                )
            }
        };
        let tokens = ctx.tokens;
        let Some(index_qk) = self.index_qk.as_ref() else {
            return self.paged_poison(tokens, ix.width(), "Qwen4Qsa: 缺 index_qk".into());
        };
        let Some(idx_q_norm) = self.idx_q_norm.as_ref() else {
            return self.paged_poison(tokens, ix.width(), "Qwen4Qsa: 缺 q_layernorm".into());
        };
        let q_rows = ix.heads * ix.dim;
        let total = q_rows + ix.kv_heads * ix.dim;
        let qk = index_qk.forward(xs, ctx);
        let q_raw = narrow_strided(&qk, tokens, total, 0, q_rows, vec![tokens, q_rows]);
        let q_flat = q_raw.reshape(vec![tokens * ix.heads, ix.dim]);
        let q_normed = idx_q_norm.forward(&q_flat, ctx);
        let q_normed = q_normed.reshape(vec![tokens, q_rows]);
        let q_rot = rope.forward_q_dim(ctx, &q_normed, pos, tokens, ix.heads, ix.dim);
        let q3 = q_rot.reshape(vec![tokens, ix.heads, ix.dim]);
        qsa_gpu::indexer_select_paged(
            &q3,
            view.compressed,
            view.block_table_u32,
            view.token_to_req,
            view.visible,
            view.logical_pos,
            tokens,
            view.gmax,
            ix.heads,
            ix.dim,
            ix.budget,
            ix.compress,
            view.w_cap,
        )
    }

    fn paged_poison(&self, tokens: usize, w: usize, detail: String) -> (TensorOps, TensorOps) {
        (
            TensorOps::poisoned(Dtype::U32, vec![tokens, w], detail.clone()),
            TensorOps::poisoned(Dtype::U32, vec![tokens], detail),
        )
    }

    /// **paged 前向**（prefill chunk / decode 同路径）。
    ///
    /// ```text
    /// xs → q/k/v 投影 + norm + RoPE ──① K0 写主池(K/V)
    ///      index_qk ──② prepare_compress(compressed cache) → ③ carry 原地更新
    ///      index q ──④ indexer_select_paged(selection/valid)
    ///      → ⑤ sparse_attention_paged(读主池) → gate → o_proj
    /// ```
    ///
    /// **树序依赖边**（解释器从根反推执行，没有副作用队列）：
    /// `K0 写` → dep → `prepare_compress` → compressed → dep → `carry_update`
    /// → dep → `sparse_attention`。缺任一件 ⇒ 响亮毒化（不静默退稠密）。
    fn forward_paged(&self, xs: &TensorOps, ctx: &ForwardCtx) -> TensorOps {
        let tokens = ctx.tokens;
        let fail = |d: String| self.poison(tokens, xs.dtype, d);
        let Some(ix) = self.indexer else {
            return fail("Qwen4Qsa::forward_paged: 未配置 indexer（paged 路径必需）".into());
        };
        let (pos, rope) = match (ctx.pos, ctx.rope) {
            (Some(p), Some(r)) => (p, r),
            _ => return fail("Qwen4Qsa::forward_paged: 缺 ctx.pos / ctx.rope".into()),
        };
        let (kv, cache, tb) =
            match (ctx.kv, ctx.qsa_cache, ctx.qsa_tables) {
                (Some(k), Some(c), Some(t)) => (k, c, t),
                _ => return fail(
                    "Qwen4Qsa::forward_paged: 缺 ctx.kv / qsa_cache / qsa_tables（engine 未接线）"
                        .into(),
                ),
            };
        let (Some(index_qk), Some(idx_q_norm), Some(idx_k_norm)) = (
            self.index_qk.as_ref(),
            self.idx_q_norm.as_ref(),
            self.idx_k_norm.as_ref(),
        ) else {
            return fail(
                "Qwen4Qsa::forward_paged: 缺 indexer 权重（index_qk / q_layernorm / k_layernorm）"
                    .into(),
            );
        };
        let env = ctx.env.kv;
        if !env.paged || env.page == 0 {
            return fail("Qwen4Qsa::forward_paged: 主 KV 不是 paged 档（QSA 只接 paged）".into());
        }
        let (hq, hkv, hd) = (self.hq, self.hkv, self.hd);
        let page = env.page;
        // 池形态按**档位**分家 —— 叶 dtype 不能反推档位（f16 叶 = F16，
        // int8 叶 = 扁平 I8，fp8 叶 = U32 字节账；`StatePool::kv_caches`）：
        // - f16：声明视图 = classic 形（K `[nb,hkv,hd/x,page,x]` /
        //   V `[nb,hkv,hd,page]`；C1：shape 只做标注，数据是 kNHD 扁平）；
        // - int8：扁平 I8 叶 + 两张 scale 平面。
        match env.quant {
            KvQuant::None => {
                let ks = kv.k_cache.shape();
                let vs = kv.v_cache.shape();
                if kv.k_cache.dtype != Dtype::F16 || kv.v_cache.dtype != Dtype::F16 {
                    return fail(format!(
                        "Qwen4Qsa::forward_paged: f16 档池叶必须是 F16，得到 {:?}/{:?}",
                        kv.k_cache.dtype, kv.v_cache.dtype
                    ));
                }
                if ks.len() != 5
                    || vs.len() != 4
                    || ks[1] != hkv
                    || ks[3] != page
                    || ks[2] * ks[4] != hd
                    || vs[2] != hd
                    || vs[3] != page
                {
                    return fail(format!(
                        "Qwen4Qsa::forward_paged: 主 KV 声明形状 {ks:?}/{vs:?} 与 hkv={hkv},hd={hd},page={page} 不符"
                    ));
                }
            }
            KvQuant::Int8 => {
                let row = hkv * hd * page;
                for (name, x) in [("k", &kv.k_cache), ("v", &kv.v_cache)] {
                    if x.dtype != Dtype::I8 || x.shape().len() != 1 {
                        return fail(format!(
                            "Qwen4Qsa::forward_paged: int8 档 {name} 池叶必须是扁平 I8，得到 {:?} {:?}",
                            x.dtype,
                            x.shape()
                        ));
                    }
                    let n = x.shape().iter().product::<usize>();
                    if n == 0 || n % row != 0 {
                        return fail(format!(
                            "Qwen4Qsa::forward_paged: int8 档 {name} 元素数 {} 不是页几何 {row} 的整数倍",
                            n
                        ));
                    }
                }
                if kv.int8.is_none() {
                    return fail(
                        "Qwen4Qsa::forward_paged: int8 档主 KV 缺 scale 平面（池未按 int8 建）"
                            .into(),
                    );
                }
            }
            KvQuant::Fp8E4M3 => {
                // fp8 叶 = U32 扁平字节账（1 B/elem）；核只按字节读。
                let page_bytes = hkv * hd * page;
                for (name, x) in [("k", &kv.k_cache), ("v", &kv.v_cache)] {
                    if x.dtype != Dtype::U32 || x.shape().len() != 1 {
                        return fail(format!(
                            "Qwen4Qsa::forward_paged: fp8 档 {name} 池叶必须是扁平 U32 字节叶，得到 {:?} {:?}",
                            x.dtype,
                            x.shape()
                        ));
                    }
                    let bytes = x.shape().iter().product::<usize>() * 4;
                    if bytes == 0 || bytes % page_bytes != 0 {
                        return fail(format!(
                            "Qwen4Qsa::forward_paged: fp8 档 {name} 字节数 {bytes} 不是页几何 {page_bytes} 的整数倍"
                        ));
                    }
                }
            }
            other => {
                return fail(format!(
                    "Qwen4Qsa::forward_paged: 主 KV 档 {other:?} 未接入 QSA"
                ));
            }
        }
        let slots: &TensorOps = match ctx.kind {
            StepKind::Decode => &kv.slots,
            StepKind::Prefill => match ctx.kv_slots {
                Some(s) => s,
                None => return fail("Qwen4Qsa::forward_paged: prefill 缺 ctx.kv_slots".into()),
            },
        };
        // 槽表：eager 路 [T]；图/批路是 [1,T]（同值，核按 rank-0 契约扁平读）。
        if slots.shape().iter().product::<usize>() != tokens {
            return fail(format!(
                "Qwen4Qsa::forward_paged: 槽表 {:?} 元素数 ≠ {tokens}",
                slots.shape()
            ));
        }

        // ---- 主投影（q_raw = per-head [value|gate] 交错）----
        let q_raw = self.q_proj.forward(xs, ctx);
        let q = narrow_strided(&q_raw, tokens * hq, hd * 2, 0, hd, vec![tokens, hq * hd]);
        let gate = narrow_strided(&q_raw, tokens * hq, hd * 2, hd, hd, vec![tokens, hq * hd]);
        let k = self.k_proj.forward(xs, ctx);
        let v = self.v_proj.forward(xs, ctx);
        let q = self.q_norm.forward(&q, ctx);
        let k = self.k_norm.forward(&k, ctx);
        let q = rope.forward_q(ctx, &q, pos, tokens, hq);
        let k = rope.forward_k(ctx, &k, pos, tokens, hkv);
        let q3 = q.reshape(vec![tokens, hq, hd]);
        let k3 = k.reshape(vec![tokens, hkv, hd]);
        let v3 = v.reshape(vec![tokens, hkv, hd]);
        let g3 = gate.reshape(vec![tokens, hq, hd]);

        // ---- ① K/V 落主池（写者按档位分家；输出 = 树序依赖边）----
        // f16 = 一个 K0 写核写 K+V；int8 = K-only 写（带 8 组 scale）+ V
        // token-major 写（带 per-token scale），V 以 K 的写为依赖边。
        let wr = match env.quant {
            // f16 与 fp8 的 K0 写者同 ABI（`K0WriteKnhd` / `K0WriteFp8Knhd`：
            // key/value/双 cache/slots/stride×2/heads/head_size/page/x + 哑 out），
            // 由 `env.k0_write_op()` 单源选臂。
            KvQuant::None | KvQuant::Fp8E4M3 => TensorOps::call(env.k0_write_op())
                .aux(&[tokens])
                .arg(&k3)
                .arg(&v3)
                .arg(&kv.k_cache)
                .arg(&kv.v_cache)
                .arg(slots)
                .arg_i32((hkv * hd) as i32)
                .arg_i32((hkv * hd) as i32)
                .arg_i32(hkv as i32)
                .arg_i32(hd as i32)
                .arg_i32(page as i32)
                .arg_i32(env.x as i32)
                .with_shape(Dtype::F16, vec![1]),
            KvQuant::Int8 => {
                let planes = match kv.int8.as_ref() {
                    Some(p) => p,
                    None => {
                        return fail("Qwen4Qsa::forward_paged: int8 档主 KV 缺 scale 平面".into())
                    }
                };
                let kw = TensorOps::call(SemanticKernel::K0WriteInt8KOnlyKnhd)
                    .aux(&[tokens, hkv])
                    .arg(&k3)
                    .arg(&kv.k_cache)
                    .arg(&planes.k_scale)
                    .arg(slots)
                    .arg_i32((hkv * hd) as i32)
                    .arg_i32(hkv as i32)
                    .arg_i32(hd as i32)
                    .arg_i32(page as i32)
                    .arg_i32(tokens as i32)
                    .with_shape(Dtype::F16, vec![1]);
                TensorOps::call(SemanticKernel::VAppendInt8Paged)
                    .aux(&[tokens, hkv])
                    .arg(&v3)
                    .arg(slots)
                    .arg_i32(tokens as i32)
                    .arg_i32(hkv as i32)
                    .arg_i32(hd as i32)
                    .arg_i32(page as i32)
                    .arg(&planes.v_scale)
                    .arg(&kv.v_cache)
                    .arg(&kw)
                    .with_shape(Dtype::F16, vec![1])
            }
            other => {
                return fail(format!(
                    "Qwen4Qsa::forward_paged: 主 KV 档 {other:?} 未接入 QSA 写路径"
                ))
            }
        };

        // ---- indexer q / raw k ----
        let q_rows = ix.heads * ix.dim;
        let k_rows = ix.kv_heads * ix.dim;
        let total = q_rows + k_rows;
        let qk = index_qk.forward(xs, ctx);
        let q_idx = narrow_strided(&qk, tokens, total, 0, q_rows, vec![tokens, q_rows]);
        let k_idx = narrow_strided(&qk, tokens, total, q_rows, k_rows, vec![tokens, k_rows]);
        let q_flat = q_idx.reshape(vec![tokens * ix.heads, ix.dim]);
        let q_normed = idx_q_norm.forward(&q_flat, ctx);
        let q_normed = q_normed.reshape(vec![tokens, q_rows]);
        let q_rot = rope.forward_q_dim(ctx, &q_normed, pos, tokens, ix.heads, ix.dim);
        let q3i = q_rot.reshape(vec![tokens, ix.heads, ix.dim]);

        // ---- ② group 压缩（只在完成 group 的边界写 cache）----
        let w = tb.work_seq.shape().first().copied().unwrap_or(0);
        // compressed 是 `[nb, states, 1, dim]` 的池 piece；prepare_compress 的
        // 行槽是**扁平** `[nb*states, dim]`（核内 `slot*D + d`）⇒ 传 reshape 视图
        // （零拷贝，写目标仍是同一块）。
        let cshape = cache.compressed.shape().to_vec();
        let comp_flat = cache
            .compressed
            .reshape(vec![cshape[0] * cshape[1], cshape[3]]);
        let dep = if w == 0 {
            wr
        } else {
            // 表源同主 RoPE：VLM prefill 注入 m-RoPE 行表时压缩键也用同一份
            // （纯文本两者逐元素同）。
            let (cos_half, sin_half) = rope.cos_sin_of(ctx);
            let (gcos, gsin) =
                qsa_gpu::rope_tables(&cos_half, &sin_half, tb.work_pos, w, ix.rotary_dim);
            let node = qsa_gpu::prepare_compress(
                &k_idx,
                &cache.carry,
                &cache.carry_len,
                &idx_k_norm.alpha_decl(),
                &gcos,
                &gsin,
                tb.work_seq,
                tb.work_group,
                tb.work_slot,
                tb.seq_base,
                tb.query_start,
                &wr,
                &comp_flat,
                tokens,
                ix.dim,
                ix.rotary_dim,
                w,
                self.eps,
            );
            if node.is_poisoned() {
                return fail("Qwen4Qsa::forward_paged: prepare_compress 声明毒化".into());
            }
            node
        };

        // ---- ③ carry 原地更新（必须在压缩之后：压缩读旧 tail）----
        let carry_dep = qsa_gpu::carry_update_inplace(
            &k_idx,
            tb.query_start,
            tb.seq_base,
            &cache.carry,
            &cache.carry_len,
            &dep,
            tokens,
            ix.dim,
        );
        if carry_dep.is_poisoned() {
            return fail("Qwen4Qsa::forward_paged: carry_update 声明毒化".into());
        }

        // ---- ④ paged top-k ----
        let (selection, valid) = qsa_gpu::indexer_select_paged(
            &q3i,
            &cache.compressed,
            tb.block_table_u32,
            tb.token_to_req,
            tb.visible,
            tb.logical_pos,
            tokens,
            tb.gmax,
            ix.heads,
            ix.dim,
            ix.budget,
            ix.compress,
            tb.w_cap,
        );
        if selection.is_poisoned() || valid.is_poisoned() {
            return fail("Qwen4Qsa::forward_paged: indexer_select_paged 声明毒化".into());
        }

        // ---- ⑤ paged sparse attention ----
        let y3 = qsa_gpu::sparse_attention_paged_auto(
            env.quant,
            kv.int8.as_ref(),
            &q3,
            &kv.k_cache,
            &kv.v_cache,
            &g3,
            &selection,
            &valid,
            tb.block_table_f32,
            tb.token_to_req,
            &carry_dep,
            tokens,
            hq,
            hkv,
            hd,
            qsa_gpu::w_for(ix.budget, ix.compress, tb.w_cap),
            // `budget` = 逻辑 group 上界，**不是**行宽；warp 档按 valid[]/W
            // 收束，w_cap 缩行宽时不能把它缩到 budget（会把可见 group 截断，
            // 投机接受率 3.5→2.1）。2026-12-07 回退。
            ix.budget,
            page,
        );
        if y3.is_poisoned() {
            return fail("Qwen4Qsa::forward_paged: sparse_attention_paged 声明毒化".into());
        }
        let y = y3.reshape(vec![tokens, hq * hd]);
        self.o_proj.forward(&y, ctx)
    }
}

/// indexer 行宽（`budget + compress - 1`）；无 indexer = 0（只用于毒值形状）。
fn ix_width_or_zero(ix: Option<Qwen4QsaIndexerCfg>) -> usize {
    ix.map_or(0, |c| c.width())
}

impl Module for Qwen4Qsa {
    /// 生产路径 = paged（prefill chunk / decode 同一实现）。
    fn forward(&self, xs: &TensorOps, ctx: &ForwardCtx) -> TensorOps {
        self.forward_paged(xs, ctx)
    }
}

impl Loadable for Qwen4Qsa {
    fn layout(&self, ctx: &LoaderCtx) -> LoaderOps {
        let mut ops = self
            .q_proj
            .layout(ctx)
            .chain(self.k_proj.layout(ctx))
            .chain(self.v_proj.layout(ctx))
            .chain(self.o_proj.layout(ctx))
            .chain(self.q_norm.layout(ctx))
            .chain(self.k_norm.layout(ctx));
        if let Some(qk) = &self.index_qk {
            ops = ops.chain(qk.layout(ctx));
        }
        if let Some(n) = &self.idx_q_norm {
            ops = ops.chain(n.layout(ctx));
        }
        if let Some(n) = &self.idx_k_norm {
            ops = ops.chain(n.layout(ctx));
        }
        ops
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::module::QuantPlan;

    fn tiny_indexer() -> Qwen4QsaIndexerCfg {
        Qwen4QsaIndexerCfg {
            heads: 2,
            kv_heads: 1,
            dim: 4,
            compress: 4,
            budget: 4,
            rotary_dim: 2,
        }
    }

    #[test]
    fn layout_declares_qsa_projection_keys() {
        let l = Qwen4Qsa::new(2, 1, 4, 8, 1e-6, QuantPlan::F16);
        let ops = l.layout(&LoaderCtx::default());
        let keys: Vec<&str> = ops.wants().iter().map(|w| w.key.as_str()).collect();
        for k in ["q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"] {
            assert!(keys.contains(&k), "缺 {k}: {keys:?}");
        }
        assert_eq!(l.heads(), (2, 1, 4));
    }

    #[test]
    fn indexer_layout_declares_extra_weights() {
        let l = Qwen4Qsa::new_with_indexer(2, 1, 4, 8, 1e-6, QuantPlan::F16, Some(tiny_indexer()))
            .expect("indexer layer");
        let ops = l.layout(&LoaderCtx::default());
        let keys: Vec<&str> = ops.wants().iter().map(|w| w.key.as_str()).collect();
        for k in [
            "indexer.index_qk_proj",
            "indexer.q_layernorm",
            "indexer.k_layernorm",
        ] {
            assert!(keys.contains(&k), "缺 {k}: {keys:?}");
        }
    }

    #[test]
    fn no_selection_is_explicitly_poisoned() {
        let l = Qwen4Qsa::new(2, 1, 4, 8, 1e-6, QuantPlan::F16);
        let xs = TensorOps::zeros(Dtype::F16, vec![2, 8]);
        let out = Module::forward(&l, &xs, &ForwardCtx::minimal(2));
        assert_eq!(out.shape(), [2, 8]);
        assert!(out.is_poisoned());
    }

    #[tokio::test]
    async fn indexer_forward_declares_shape() {
        use crate::layers::rope::Rope;
        use crate::module::LoaderCtx;
        use crate::testkit::f32b;

        let mut face = owl_cpu::CpuFace::new();
        let rope = Rope::new(32, 4, 2, 10_000.0).expect("rope");
        crate::interpreters::eval_load(
            &rope,
            &mut face,
            &rope.tables(),
            &LoaderCtx {
                dtype: Dtype::F16,
                ..Default::default()
            },
        )
        .await
        .expect("eval_load rope");
        let pos = TensorOps::from_host(
            Dtype::F32,
            vec![8],
            &f32b(&(0..8).map(|i| i as f32).collect::<Vec<_>>()),
        );
        let l = Qwen4Qsa::new_with_indexer(2, 1, 4, 8, 1e-6, QuantPlan::F16, Some(tiny_indexer()))
            .expect("layer");
        // 只定 dtype，不装数据；本测试只验证 indexer 声明链能建树。
        let _ = l.layout(&LoaderCtx {
            dtype: Dtype::F16,
            ..Default::default()
        });
        let xs = TensorOps::zeros(Dtype::F16, vec![8, 8]);
        let mut ctx = ForwardCtx::minimal(8);
        ctx.pos = Some(&pos);
        ctx.rope = Some(&rope);
        let out = Module::forward(&l, &xs, &ctx);
        assert_eq!(out.shape(), [8, 8]);
    }

    #[tokio::test]
    async fn paged_select_declares_outputs() {
        use crate::layers::rope::Rope;
        use crate::module::LoaderCtx;
        use crate::testkit::f32b;

        let mut face = owl_cpu::CpuFace::new();
        let rope = Rope::new(32, 4, 2, 10_000.0).expect("rope");
        crate::interpreters::eval_load(
            &rope,
            &mut face,
            &rope.tables(),
            &LoaderCtx {
                dtype: Dtype::F16,
                ..Default::default()
            },
        )
        .await
        .expect("load rope");
        let pos = TensorOps::from_host(
            Dtype::F32,
            vec![8],
            &f32b(&(0..8).map(|i| i as f32).collect::<Vec<_>>()),
        );
        let l = Qwen4Qsa::new_with_indexer(2, 1, 4, 8, 1e-6, QuantPlan::F16, Some(tiny_indexer()))
            .expect("layer");
        let _ = l.layout(&LoaderCtx {
            dtype: Dtype::F16,
            ..Default::default()
        });
        let xs = TensorOps::zeros(Dtype::F16, vec![8, 8]);
        let compressed = TensorOps::zeros(Dtype::F16, vec![4, 2, 1, 4]);
        let block_table = TensorOps::zeros(Dtype::U32, vec![1, 4]);
        let t2r = TensorOps::zeros(Dtype::U32, vec![8]);
        let visible = TensorOps::zeros(Dtype::U32, vec![8]);
        let logical = TensorOps::zeros(Dtype::U32, vec![8]);
        let view = Qwen4QsaPagedView {
            w_cap: None,
            compressed: &compressed,
            block_table_u32: &block_table,
            token_to_req: &t2r,
            visible: &visible,
            logical_pos: &logical,
            gmax: 4,
        };
        let mut ctx = ForwardCtx::minimal(8);
        ctx.pos = Some(&pos);
        ctx.rope = Some(&rope);
        let (sel, valid) = l.select_paged(&xs, &ctx, &view);
        assert_eq!(sel.shape(), [8, 7]);
        assert_eq!(valid.shape(), [8]);
        assert!(!sel.is_poisoned());
        assert!(!valid.is_poisoned());
    }

    #[test]
    fn selection_path_is_declared() {
        let l = Qwen4Qsa::new(2, 1, 4, 8, 1e-6, QuantPlan::F16);
        let xs = TensorOps::zeros(Dtype::F16, vec![2, 8]);
        let sel = TensorOps::zeros(Dtype::U32, vec![2, 7]);
        let valid = TensorOps::zeros(Dtype::U32, vec![2]);
        // 缺 rope/pos ⇒ 显式毒化，但形状仍是 [T,H]。
        let out = l.forward_with_selection(&xs, &ForwardCtx::minimal(2), &sel, &valid);
        assert_eq!(out.shape(), [2, 8]);
        assert!(out.is_poisoned());
    }
}
