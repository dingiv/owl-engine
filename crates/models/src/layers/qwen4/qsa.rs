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

/// 投机 verify carry 候选槽行数（= `SPEC_VERIFY_ROWS_MAX`；depth≤15 ⇒ rows≤16）。
pub const QSA_SPEC_CARRY_ROWS: usize = 16;

pub mod gpu;
pub mod paged;
pub mod reference;
pub mod step;

pub use step::QsaStepOwned;

#[cfg(test)]
mod paged_e2e;

use crate::contract::{Dtype, ModelError};
use crate::env::KvQuant;
use crate::layers::linear::Linear;
use crate::layers::narrow_strided;
use crate::layers::qwen4::qsa::gpu as qsa_gpu;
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
        if self.rotary_dim == 0 || !self.rotary_dim.is_multiple_of(2) || self.rotary_dim > self.dim {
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
#[derive(Clone)]
pub struct QsaLayerCache {
    /// compressed group keys `[nb, states, 1, idx_dim]` F16。
    pub compressed: TensorOps,
    /// 跨 chunk raw K tail `[S, 3, idx_dim]` F16（右对齐；每步原地更新）。
    pub carry: TensorOps,
    /// carry 有效行数 `[S]` U32。
    pub carry_len: TensorOps,
    /// **投机 verify carry 候选** `[QSA_SPEC_CARRY_ROWS, S, 3, idx_dim]` F16：
    /// verify 图一次写入「接受前 n 行」的全部候选；主 carry 在 verify 中不动，
    /// 收 m 后由引擎 copy_batch 把第 n-1 份拷回 carry。
    pub spec_carry_cand: TensorOps,
    /// `[QSA_SPEC_CARRY_ROWS, S]` U32。
    pub spec_carry_len_cand: TensorOps,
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
    /// **q|k|v 合并臂**（单卡 decode 档，2026-12-10）：装载期按 **n 维**拼一条
    /// `[q ⊕ k ⊕ v, hidden]` bank（`qkv_proj`，与 MLP `gate_up_proj` 同法），
    /// 前向 **1 发 marlin** + 3 段 `narrow_strided` 切出 q/k/v。
    ///
    /// 臂存在性 = 构造期定形（Uniform `W4A16Awq` 且几何 marlin-eligible）；
    /// **实际生效**另看 `qkv_live`（装载期按 `ctx.shard == 1` 钉 —— TP 档的
    /// 段切另有语义，仍走三条拆键臂）。
    qkv: Option<Linear>,
    /// `qkv` 本次装载实际生效（layout 期钉；forward 读，热路径不查配置）
    qkv_live: std::sync::atomic::AtomicBool,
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
            // **合并臂**：只对 Uniform `W4A16Awq`（生产 Qwen4 稠密档）建 ——
            // 源的 N 段合并器当前只覆盖 AWQ 键族（`packed_raw/scales/zeros/
            // qweight`）；别的计划（F16 / W4A16 对称 / a8）**响亮不建**，
            // 前向自然走拆键三发（零行为变化）。
            qkv: matches!(p.uniform_plan(), Some(crate::module::QuantPlan::W4A16Awq)).then(|| {
                let out = hq * hd * 2 + 2 * hkv * hd;
                Linear::new("qkv_proj", out, hidden, p.of("qkv_proj", out, hidden))
            }),
            qkv_live: std::sync::atomic::AtomicBool::new(false),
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

    /// **q/k/v 主投影的唯一收口**（合并臂 / 拆键臂）。
    ///
    /// 合并臂（单卡 AWQ 档，见 `qkv_live`）：装载期按 n 维拼成一条
    /// `[q ⊕ k ⊕ v, hidden]` bank ⇒ **1 发** marlin；三段按行切：
    /// `narrow_strided(outer=tokens, src_dim=qkv_out)` —— T=1 时 `outer==1`
    /// 走零内核 SliceView，prefill 行宽不等 ⇒ Narrow 物化一次（万发级里的 3 发）。
    /// 段界与源侧行堆叠序一致：`[q(hq·hd·2，逐头 q|gate 交错) ⊕ k ⊕ v]`。
    ///
    /// 拆键臂：q/k/v 三发（TP 档与非 W4A16Awq 档的唯一路径）。
    /// 投影输出的 (q 段, k 来源, v 段)。
    ///
    /// **k 不再物化**（2026-12-14 刀 narrow③）：合并 qkv 档直接给出 `raw` 与
    /// 两级几何，由 [`Self::k_normed`] 用 `owl_rmsnorm_strided_f16`（`grp = hkv`）
    /// 按 `t·n + h·hd + qw` 直读 ⇒ 每层省一发 `owl_narrow_strided_f16`。
    /// 拆三发档 `k_proj` 的输出本来就是紧排 `[tokens, kv·hd]`（等价于
    /// `grp=hkv, tok_stride=kv·hd, off=0`），同一条路，不物化。
    fn project_qkv(&self, xs: &TensorOps, ctx: &ForwardCtx) -> (QSource, KSource, VSource) {
        let kw = self.hkv * self.hd;
        if !self.qkv_live.load(std::sync::atomic::Ordering::Relaxed) {
            return (
                QSource {
                    src: self.q_proj.forward(xs, ctx),
                    tok_stride: self.hq * self.hd * 2,
                    width: self.hq * self.hd * 2,
                },
                KSource {
                    src: self.k_proj.forward(xs, ctx),
                    tok_stride: kw,
                    off: 0,
                },
                VSource {
                    src: self.v_proj.forward(xs, ctx),
                    tok_stride: kw,
                    off: 0,
                },
            );
        }
        let _tokens = ctx.tokens;
        let merged = self
            .qkv
            .as_ref()
            .expect("qkv_live=true 但合并 Linear 不在（构造/装载面失守）");
        let n = merged.out_dim();
        let qw = self.hq * self.hd * 2;
        debug_assert_eq!(n, qw + 2 * kw);
        let raw = merged.forward(xs, ctx);
        (
            QSource {
                src: raw.clone(),
                tok_stride: n,
                width: n,
            },
            KSource {
                src: raw.clone(),
                tok_stride: n,
                off: qw,
            },
            // **v 不物化**（2026-12-14 刀 narrow⑥）：写核按「token 跨距 + 列偏移」直读，
            // 偏移由 `slice_view` 烘进指针（`Arg::BlockSlice`），跨距由新形参给。
            VSource {
                src: raw,
                tok_stride: n,
                off: qw + kw,
            },
        )
    }

    /// k 归一（直读两级几何；`[tokens·hkv, hd]` → `[tokens, hkv·hd]`）。
    fn k_normed(&self, k: &KSource, _ctx: &ForwardCtx, tokens: usize) -> TensorOps {
        let rows = tokens * self.hkv;
        self.k_norm
            .forward_tiled(&k.src, rows, self.hkv, k.tok_stride, self.hd, k.off)
            .reshape(vec![tokens, self.hkv * self.hd])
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

        let (q_src, k_src, v) = self.project_qkv(xs, ctx);
        let q = narrow_strided(
            &q_src.src,
            tokens * self.hq,
            q_src.tok_stride,
            0,
            self.hd,
            vec![tokens, self.hq * self.hd],
        );
        let gate = narrow_strided(
            &q_src.src,
            tokens * self.hq,
            q_src.tok_stride,
            self.hd,
            self.hd,
            vec![tokens, self.hq * self.hd],
        );

        let q = self.q_norm.forward(&q, ctx);
        let k = self.k_normed(&k_src, ctx, tokens);
        let q = rope.forward_q(ctx, &q, pos, tokens, self.hq);
        let k = rope.forward_k(ctx, &k, pos, tokens, self.hkv);

        let q3 = q.reshape(vec![tokens, self.hq, self.hd]);
        let k3 = k.reshape(vec![tokens, self.hkv, self.hd]);
        // 非 paged 档的 V 走稠密注意力（按紧排 `[tokens, hkv, hd]` 读，不吃跨距）
        // ⇒ 这里必须物化成紧排视图：`off` 为 0 时就是纯 reshape。
        let v3 = if v.off == 0 && v.tok_stride == self.hkv * self.hd {
            v.src.reshape(vec![tokens, self.hkv, self.hd])
        } else {
            narrow_strided(
                &v.src,
                tokens,
                v.tok_stride,
                v.off,
                self.hkv * self.hd,
                vec![tokens, self.hkv * self.hd],
            )
            .reshape(vec![tokens, self.hkv, self.hd])
        };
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
        self.forward_paged_impl(xs, ctx, false)
    }

    /// **只要 KV**（MTP catch-up 用，2026-12-15）：跑到 ③ `carry_update` 就返回
    /// —— 即 `K0 写` + `prepare_compress` + `carry_update` 三件副作用。
    ///
    /// 为什么可以停在 ③：草稿链的注意力**只读**池（写者 = ①的 `K0` 写核，在注意力
    /// **之前**发射），而 catch-up 的 `out.h`（含注意力产物）由调用方立即丢弃
    /// ⇒ ④选择 / ⑤注意力 / o_proj 全部与"链 KV"无关。
    pub fn write_kv_only(&self, xs: &TensorOps, ctx: &ForwardCtx) -> TensorOps {
        self.forward_paged_impl(xs, ctx, true)
    }

    /// `kv_only = true` ⇒ 到 ③ 就返回（④⑤/o_proj 不建节点）。
    fn forward_paged_impl(&self, xs: &TensorOps, ctx: &ForwardCtx, kv_only: bool) -> TensorOps {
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

        // ---- 主投影（合并档 = 一份 `[tokens, 9216]`，q/k/v 全部直读）----
        let (q_src, k_src, v) = self.project_qkv(xs, ctx);
        // **k 直读合并投影输出**（2026-12-14 刀 narrow③）：两级寻址
        // `t·n + h·hd + qw` 交给 strided norm ⇒ 每层省一发 narrow。
        // A/B 开关（默认真）：`false` = 旧路（先 narrow 成紧排再 norm）。
        const K_TILED: bool = true;
        let k = if K_TILED {
            self.k_normed(&k_src, ctx, tokens)
        } else {
            let kw = hkv * hd;
            let k_tight = narrow_strided(
                &k_src.src,
                tokens,
                k_src.tok_stride,
                k_src.off,
                kw,
                vec![tokens, kw],
            );
            self.k_norm.forward(&k_tight, ctx)
        };
        // **q 直读打包 q_raw 的前半段**（2026-12-14 刀 narrow②）：`q_raw` 的行 = `[q | gate]`，
        // q 只需 `[0, hd)`。旧路 = 一发 `narrow_strided` 物化拷贝后再 norm；
        // 新路 = `owl_rmsnorm_strided_f16` 按 `(src_stride=2·hd, src_off=0)` 直读
        // —— 同一归约路/同一 blockDim ⇒ 与旧路**逐位一致**
        // （门：`crates/kernels/tests/rmsnorm_strided_parity.rs`，VEC/标量两路全 0 差异）。
        //
        // **A/B 开关**（2026-12-14）：`false` = 走旧 narrow + 紧排 norm。
        // 实测定谳：开/关在**同一 build** 上给出完全相同的随机池 `tok/轮 2.625 / rounds 144 /
        // widen 12`（4 次、两次 boot）⇒ 这一刀**不改**数值；而跨 build 的
        // `tok/轮 2.746↔2.625`、`widen 2↔12` 与开关无关（草稿侧的时序敏感，
        // 见总账 §4.2.8 的待查项），不能拿它当判据。
        // 真判据：①`rmsnorm_strided_parity`（核级 VEC/标量全 0 差异）
        //        ②rep-prompt 逐字节门 `851afb49d0d2209f`（含本核的 e2e 路径）。
        // **q 直读**（2026-12-14 刀 narrow⑦）：行 = `(token, head)`、每行 2·hd 宽
        // （前 hd 是 q）⇒ 两级寻址 `t·tok_stride + h·2·hd` 交给 tiled norm，
        // **打包 q_raw 也不再物化**（gate 由 merge 核三级寻址直读）。
        const Q_STRIDED: bool = true;
        let q = if Q_STRIDED {
            self.q_norm
                .forward_tiled(&q_src.src, tokens * hq, hq, q_src.tok_stride, hd * 2, 0)
                .reshape(vec![tokens, hq * hd])
        } else {
            let q_tight = narrow_strided(
                &q_src.src,
                tokens * hq,
                q_src.tok_stride,
                0,
                hd,
                vec![tokens, hq * hd],
            );
            self.q_norm.forward(&q_tight, ctx)
        };
        // **gate 直读打包 q_raw**（2026-12-14 刀3）：q_raw 是 per-head [q|gate] 交错，
        // chunk int8 档的 merge 核已带 (gstride, gof) ⇒ 不必窄切（省 1 发/层）。
        //
        // 判据**必须**用 `chunk_eligible`（与派发器同一函数）：
        // ① 目标侧 int8 chunk 档 = 唯一支持打包 gate 的臂；
        // ② **草稿侧 MTP 走 fp8 池** ⇒ 同一 `forward_paged` 也会被调到，
        //    若这里无条件 Some，派发器会响亮毒化（`gate_packed 只接 chunk int8 档`）
        //    ⇒ 该轮图捕获失效、退回慢路径（历史症状：round 10.46→11.9ms、
        //    逐字节门 851afb49…→b1b8f699…）。
        //
        // 取址口径已由台子钉死（`crates/kernels/tests/qsa_chunk_attn_bench.rs::
        // qsa_merge_gate_layout_parity`，2026-12-14）：紧排 (d,0) 与打包 (2d,d)
        // 的 merge 输出**逐 bit 相同**，而错位摆法 100% 不同（门有灵敏度）。
        // **注意 `Q_STRIDED=false` 时 gate 仍走打包路径**：两条路都只需 q_raw 的来源
        // 几何（不再物化 q_raw ⇒ 旧 q 路自己 narrow 出紧排 q，与 gate 无关）。
        let gate_packed: Option<(usize, usize, usize)> = qsa_gpu::chunk_eligible(
            env.quant, tokens, hq, hkv, hd,
        )
        .then_some((q_src.tok_stride, 2 * hd, hd));
        let gate = if gate_packed.is_some() {
            q_src.src.clone()
        } else {
            narrow_strided(
                &q_src.src,
                tokens * hq,
                2 * hd,
                hd,
                hd,
                vec![tokens, hq * hd],
            )
        };
        let q = rope.forward_q(ctx, &q, pos, tokens, hq);
        let k = rope.forward_k(ctx, &k, pos, tokens, hkv);
        let q3 = q.reshape(vec![tokens, hq, hd]);
        let k3 = k.reshape(vec![tokens, hkv, hd]);
        // **v 直读**（2026-12-14 刀 narrow⑥）：列偏移烘进视图指针（零拷贝零节点），
        // 行距由写核的新形参 `v_stride` 走。`V_DIRECT=false` = 旧路（物化紧排）。
        const V_DIRECT: bool = true;
        let (v3, v_stride) = if V_DIRECT {
            (v.src.slice_view(v.off, vec![tokens, hkv, hd]), v.tok_stride)
        } else {
            // Narrow 核的 dst 声明必须是 rank 2（线格式事实），形状再 reshape。
            let tight = narrow_strided(
                &v.src,
                tokens,
                v.tok_stride,
                v.off,
                hkv * hd,
                vec![tokens, hkv * hd],
            )
            .reshape(vec![tokens, hkv, hd]);
            (tight, hkv * hd)
        };
        // 打包档：g3 保持 [tokens, hq, 2·hd]（核内按 gstride/gof 取 gate 列）；
        // 紧排档：旧的 [tokens, hq, hd]。
        // 直读档 gate 就是**整份投影输出**（宽度 = `q_src.width`），rank-3 声明按
        // `[tokens, 1, width]`（spec 的 `gate` 是 3 阶；总元素数必须对上）。
        let g3 = if gate_packed.is_some() {
            gate.reshape(vec![tokens, 1, q_src.width])
        } else {
            gate.reshape(vec![tokens, hq, hd])
        };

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
                // value 的 token 跨距（合并档 = 合并全宽；拆档 = kv·hd）
                .arg_i32(v_stride as i32)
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
                    // v 的 token 跨距（合并档 = 合并全宽；拆档 = kv·hd）
                    .arg_i32(v_stride as i32)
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
        // **indexer q 段直读**（2026-12-14 刀 narrow④）：`qk = [tokens, q_rows+k_rows]`，
        // q 的每行 = `(t, head)`，基址 `t·total + h·dim`（两级）⇒ 交给 strided norm，
        // 省一发 narrow。k 段仍物化（`prepare_compress`/`carry_update` 的契约是
        // 紧排 `[tokens, k_rows]`）。
        let k_idx = narrow_strided(&qk, tokens, total, q_rows, k_rows, vec![tokens, k_rows]);
        // A/B 开关（默认真）：`false` = 旧路（先 narrow q 段再 norm）。
        const IDX_Q_TILED: bool = true;
        let q_normed = if IDX_Q_TILED {
            idx_q_norm
                .forward_tiled(&qk, tokens * ix.heads, ix.heads, total, ix.dim, 0)
                .reshape(vec![tokens, q_rows])
        } else {
            let q_idx = narrow_strided(&qk, tokens, total, 0, q_rows, vec![tokens, q_rows]);
            let q_flat = q_idx.reshape(vec![tokens * ix.heads, ix.dim]);
            idx_q_norm
                .forward(&q_flat, ctx)
                .reshape(vec![tokens, q_rows])
        };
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
        // 投机 verify：不原地推进主 carry（只接受 m 行，但图跑了 T 行）；
        // 把「接受前 n 行」的全部候选写进 scratch，收 m 后由引擎精确选回。
        let carry_dep = if ctx.qsa_spec_cand {
            qsa_gpu::spec_carry_candidates(
                &k_idx,
                &cache.carry,
                &cache.carry_len,
                tb.seq_base,
                &dep,
                &cache.spec_carry_cand,
                &cache.spec_carry_len_cand,
                tokens,
                ix.dim,
            )
        } else {
            qsa_gpu::carry_update_inplace(
                &k_idx,
                tb.query_start,
                tb.seq_base,
                &cache.carry,
                &cache.carry_len,
                &dep,
                tokens,
                ix.dim,
            )
        };
        if carry_dep.is_poisoned() {
            return fail("Qwen4Qsa::forward_paged: carry_update 声明毒化".into());
        }

        if kv_only {
            // 三件副作用已全部入树（wr → compress → carry，后者是自身的依赖边）。
            // 后面的 indexer-select / 注意力 / o_proj 与本函数无关，直接收摊。
            return carry_dep;
        }

        // ---- ④ paged top-k ----
        // **压缩键的消费者必须依赖它的生产者**（A1 定谳，2026-12-15）。
        //
        // 解释器按"从根反推的依赖树"发射（无副作用队列）：只写缓存的核必须挂在
        // 下游的祖先链上，否则**顺序不保证**。`prepare_compress` 的 `compressed`
        // 输出原来只经由 `carry_update` 的 `dep` 连到 **attention**，而 indexer 读
        // 的是**池叶** `cache.compressed` —— 叶与写者之间没有边 ⇒ 树序把 indexer
        // 排在 compress 之前（attention 的入参里 `selection` 在 `dep` 之前），
        // indexer 于是给**本轮还没写**的压缩行打分：
        //   · 池没绕回时那些行里是"旧一轮写过的同样的值" ⇒ 看不出问题；
        //   · 池绕回后行内容变了 ⇒ 同一 prompt 第 3 轮起静默漂（A1 的全部现象）；
        //   · 把压缩池整块清零（A1 的归零实验）⇒ 又变确定。
        //
        // 修法 = 把**写者节点**（同一 buffer 的视图）当键入参传进去：数据流即依赖边，
        // 不新增 ABI、不靠时序补丁。`dep` 是 compress 的输出（`comp_flat`，2-D）⇒
        // reshape 回 4-D 池几何（reshape 是视图节点，边随之带上）。
        // `w == 0` 的步（decode / 无完成 group）本就**不写**压缩池，仍用池叶。
        let keys_with_edge = dep.reshape(cshape.clone());
        let ix_keys = if w == 0 {
            &cache.compressed
        } else {
            &keys_with_edge
        };
        let (selection, valid) = qsa_gpu::indexer_select_paged(
            &q3i,
            ix_keys,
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
            gate_packed,
        );
        if y3.is_poisoned() {
            return fail("Qwen4Qsa::forward_paged: sparse_attention_paged 声明毒化".into());
        }
        let y = y3.reshape(vec![tokens, hq * hd]);
        self.o_proj.forward(&y, ctx)
    }
}

/// **q 的直读来源**（2026-12-14 刀 narrow⑦）：行 = `(token, head)`，每行 `2·hd`
/// 宽（前 `hd` 是 q、后 `hd` 是 gate），源行基址 = `t·tok_stride + h·2·hd`。
///
/// 合并 qkv 档：`tok_stride` = 合并全宽（q 段在列 `[0, qw)`）；
/// 拆三发档：`tok_stride` = `2·qk 宽`（`q_proj` 输出本身就是紧排打包）。
/// 两档都**不物化** q_raw：q 走 tiled norm、gate 走 merge 核的三级寻址。
pub(crate) struct QSource {
    pub src: TensorOps,
    /// 每 token 的源行跨距（合并档 = 合并全宽 `n`；拆三发档 = `2·hq·hd`）
    pub tok_stride: usize,
    /// 源每 token 的元素数（= 节点声明宽度；gate 的 rank-3 声明要用它）
    pub width: usize,
}

/// **k 的直读来源**（2026-12-14 刀 narrow③）：行 = `(token, head)`，
/// 源行基址 = `t·tok_stride + h·hd + off`（`grp` 恒为 `hkv`）。
///
/// 合并 qkv 档：`src` = 合并输出 `[tokens, 9216]`、`tok_stride = 9216`、`off = qw`；
/// 拆三发档：`src` = `k_proj` 输出 `[tokens, kv·hd]`、`tok_stride = kv·hd`、`off = 0`。
/// 两档都**不物化** k（旧路 = 一发 `owl_narrow_strided_f16`/层）。
pub(crate) struct KSource {
    pub src: TensorOps,
    pub tok_stride: usize,
    pub off: usize,
}

/// **v 的直读来源**（2026-12-14 刀 narrow⑥）：写核按 `t·tok_stride + h·hd` 寻址，
/// 列偏移 `off` 由 `slice_view` 烘进指针 ⇒ 每层省一发 narrow。
///
/// 合并 qkv 档：`tok_stride = 合并全宽`、`off = qw + kw`；
/// 拆三发档：`tok_stride = kw`、`off = 0`（等价于紧排）。
pub(crate) struct VSource {
    pub src: TensorOps,
    pub tok_stride: usize,
    pub off: usize,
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
        // **合并臂生效判据**（装载期定形，forward 重读）：
        // ① 构造期建了合并 Linear（Uniform W4A16Awq）；
        // ② 本档真的走 marlin 量化臂（几何不 eligible ⇒ Linear 静默退 f16 拆键）；
        // ③ **单卡**（`shard == 1`）：TP 档的 q|k|v 段切各属不同头区间，
        //    合并键的 `Dim0Seg` 虽能表达，但源侧 N 段合并目前只按全量行交付，
        //    TP 档留待专用施工（此处响亮走拆键三发，零风险）。
        let merged = self
            .qkv
            .as_ref()
            .filter(|l| l.is_quantized() && ctx.shard == 1);
        self.qkv_live
            .store(merged.is_some(), std::sync::atomic::Ordering::Relaxed);
        let mut ops = match merged {
            Some(l) => {
                let qw = self.hq * self.hd * 2;
                let kw = self.hkv * self.hd;
                l.layout(ctx)
                    // 段长事实（本 rank 口径；与源侧行堆叠序一致）
                    .with_segments_for("qkv_proj", vec![qw, kw, kw])
            }
            None => self
                .q_proj
                .layout(ctx)
                .chain(self.k_proj.layout(ctx))
                .chain(self.v_proj.layout(ctx)),
        };
        ops = ops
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

    /// **q|k|v 合并臂的声明面**（2026-12-10）：单卡 AWQ 档只声明一条
    /// `qkv_proj`（拆键三条不许同时在册，否则权重双份装载）；TP/非量化档
    /// 一律回落拆键三发且 `qkv_live = false`。
    #[test]
    fn awq_layout_merges_qkv_only_on_single_card() {
        let ctx1 = LoaderCtx {
            mtp: false,
            device_repack: true,
            ..Default::default()
        };
        let l = Qwen4Qsa::new(16, 2, 256, 2048, 1e-6, QuantPlan::W4A16Awq);
        let keys: Vec<String> = l
            .layout(&ctx1)
            .wants()
            .iter()
            .map(|w| w.key.clone())
            .collect();
        assert!(
            keys.iter().any(|k| k == "qkv_proj.packed_raw"),
            "合并臂缺 qkv_proj.packed_raw: {keys:?}"
        );
        for k in ["q_proj", "k_proj", "v_proj"] {
            assert!(
                !keys
                    .iter()
                    .any(|w| w.starts_with(&format!("{k}.")) || w == k),
                "合并臂不得再声明 {k}: {keys:?}"
            );
        }
        assert!(
            l.qkv_live.load(std::sync::atomic::Ordering::Relaxed),
            "单卡 AWQ 档合并臂必须生效"
        );

        // TP 档（shard = 2）：回落三条拆键，合并臂不生效
        let ctx2 = LoaderCtx {
            mtp: false,
            shard: 2,
            device_repack: true,
            ..Default::default()
        };
        let l2 = Qwen4Qsa::new(8, 1, 256, 2048, 1e-6, QuantPlan::W4A16Awq);
        let keys2: Vec<String> = l2
            .layout(&ctx2)
            .wants()
            .iter()
            .map(|w| w.key.clone())
            .collect();
        assert!(
            !keys2.iter().any(|k| k.starts_with("qkv_proj")),
            "TP 档不得声明合并键: {keys2:?}"
        );
        for k in ["q_proj", "k_proj", "v_proj"] {
            assert!(
                keys2.iter().any(|w| w.starts_with(&format!("{k}."))),
                "TP 档缺 {k}: {keys2:?}"
            );
        }
        assert!(!l2.qkv_live.load(std::sync::atomic::Ordering::Relaxed));

        // F16 档：合并 Linear 构造期就不建（源侧不供给虚拟键）
        let l3 = Qwen4Qsa::new(16, 2, 256, 2048, 1e-6, QuantPlan::F16);
        let _ = l3.layout(&ctx1);
        assert!(!l3.qkv_live.load(std::sync::atomic::Ordering::Relaxed));
        assert!(l3.qkv.is_none(), "F16 档不应建合并 Linear");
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
                mtp: false,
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
            mtp: false,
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
                mtp: false,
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
            mtp: false,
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

    /// **合并 q|k|v 对拍门**（2026-12-10，GPU + 真检查点）：
    /// A = 一条 `qkv_proj` bank（装载期按 n 维拼接 → 单发 marlin）
    /// B = q_proj/k_proj/v_proj 三条拆键。
    ///
    /// 判据 = **噪声/信号 RMS < 1e-3**：n 变 ⇒ marlin 的 `determine_exec_config`
    /// 选不同 tile / k-slice 数 ⇒ 累加次序变，末位 f16 舍入差 1 ULP（实测量级
    /// 10⁻⁴）；段界/拼接顺序错是 ≥10⁻¹ 量级，阈值留了 6× 余量又不漏抓。
    ///
    /// 跑法：`OWL_TEST_DEVICE=41:00.0 OWL_QWEN4_AWQ=<Qwen4-35B-A3B-AWQ-INT4> \
    ///        cargo test -p owl-models --lib gpu_merged_qkv_matches_split -- --nocapture`
    #[tokio::test]
    async fn gpu_merged_qkv_matches_split() {
        use crate::testkit::gpu_client;
        if !crate::testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        let Some(dir) = std::env::var_os("OWL_QWEN4_AWQ") else {
            owl_shared::testkit::report::skip("OWL_QWEN4_AWQ 未设（AWQ-INT4 目录）");
            return;
        };
        let dir = dir.to_string_lossy().to_string();
        // 与 Qwen4-35B-A3B 同尺（hq=16, hkv=2, hd=256, hidden=2048）
        let (hq, hkv, hd, hidden) = (16usize, 2usize, 256usize, 2048usize);
        let (qw, kw) = (hq * hd * 2, hkv * hd);
        // 第 3 层是 full-attention（`full_attention_interval = 4`）；该检查点里
        // q/k/v/o 是**裸 bf16**（未 pack）⇒ 走 F16 RTN 合并臂（生产同路）。
        let prefix = "model.language_model.layers.3.self_attn.";

        /// 两条臂共用同一个 key 前缀包装（键 = 层内局部键）。
        enum Arm<'a> {
            Merged(&'a Linear),
            Split(&'a Linear, &'a Linear, &'a Linear),
        }
        struct Prefixed<'a> {
            arm: Arm<'a>,
            prefix: &'a str,
        }
        impl crate::module::Loadable for Prefixed<'_> {
            fn layout(&self, ctx: &LoaderCtx) -> crate::module::LoaderOps {
                let ops = match &self.arm {
                    Arm::Merged(l) => l.layout(ctx),
                    Arm::Split(a, b, c) => a.layout(ctx).chain(b.layout(ctx)).chain(c.layout(ctx)),
                };
                let p = self.prefix.to_string();
                ops.map_keys(move |k| format!("{p}{k}"))
            }
        }

        let q = Linear::new("q_proj", qw, hidden, QuantPlan::W4A16Awq);
        let k = Linear::new("k_proj", kw, hidden, QuantPlan::W4A16Awq);
        let v = Linear::new("v_proj", kw, hidden, QuantPlan::W4A16Awq);
        let qkv = Linear::new("qkv_proj", qw + 2 * kw, hidden, QuantPlan::W4A16Awq);
        let _ctx_load = LoaderCtx {
            mtp: false,
            device_repack: true,
            ..Default::default()
        };

        let ms = [1usize, 5];
        let mut got: Vec<Vec<Vec<f32>>> = vec![Vec::new(), Vec::new()];
        for (pi, got_slot) in got.iter_mut().enumerate() {
            let mut gpu = gpu_client().await;
            let opts = crate::formats::load::LoadOpts::new(&gpu, Dtype::F16);
            let arm = if pi == 0 {
                Arm::Merged(&qkv)
            } else {
                Arm::Split(&q, &k, &v)
            };
            let comp = Prefixed { arm, prefix };
            let manifest = crate::formats::load::load_from_dir(
                std::path::Path::new(&dir),
                &mut gpu,
                &comp,
                opts,
            )
            .await
            .unwrap_or_else(|e| panic!("臂 {pi} 装载失败: {e}"));
            let keys: Vec<String> = manifest.entries().iter().map(|e| e.key.clone()).collect();
            eprintln!("[qkv-ab] 臂{pi} 装载 {} 键", keys.len());
            if pi == 0 {
                assert!(
                    keys.iter().any(|k| k.contains("self_attn.qkv_proj")),
                    "合并臂必须声明 qkv_proj 虚拟键；实得 {keys:?}"
                );
            } else {
                assert!(
                    !keys.iter().any(|k| k.contains("qkv_proj")),
                    "拆键臂不得出现合并键；实得 {keys:?}"
                );
            }
            for &m in &ms {
                let xb: Vec<u8> = (0..m * hidden)
                    .flat_map(|i| {
                        let val = ((i as f32) * 0.011).sin() * 0.6;
                        half::f16::from_f32(val).to_le_bytes()
                    })
                    .collect();
                let x = TensorOps::from_host(Dtype::F16, vec![m, hidden], &xb);
                let fctx = ForwardCtx::minimal(m);
                // 两臂都收成 [m, qw + 2·kw] 的参考排布（合并臂中间段未物化时
                // 按段收取再拼；这里直接在**合并臂**上收全宽，拆键臂按段收）。
                // 两臂都收成 [m, qw + 2·kw] 的行主序（拆键臂按 row 交错拼，
                // 与合并臂的平铺序一致 —— m=1 时两者退化成块拼接）。
                let flat: Vec<f32> = if pi == 0 {
                    let raw = qkv.forward(&x, &fctx);
                    crate::testkit::harvest_f16(&mut gpu, &raw).await
                } else {
                    let a = q.forward(&x, &fctx);
                    let a = crate::testkit::harvest_f16(&mut gpu, &a).await;
                    let b = k.forward(&x, &fctx);
                    let b = crate::testkit::harvest_f16(&mut gpu, &b).await;
                    let c = v.forward(&x, &fctx);
                    let c = crate::testkit::harvest_f16(&mut gpu, &c).await;
                    let mut out = Vec::with_capacity(m * (qw + 2 * kw));
                    for r in 0..m {
                        out.extend_from_slice(&a[r * qw..(r + 1) * qw]);
                        out.extend_from_slice(&b[r * kw..(r + 1) * kw]);
                        out.extend_from_slice(&c[r * kw..(r + 1) * kw]);
                    }
                    out
                };
                got_slot.push(flat);
            }
            gpu.close().await.expect("关机");
        }
        for (mi, &m) in ms.iter().enumerate() {
            let (a, b) = (&got[0][mi], &got[1][mi]);
            assert_eq!(a.len(), m * (qw + 2 * kw), "合并臂输出宽度不符（m={m}）");
            assert_eq!(a.len(), b.len(), "元素数不等（m={m}）");
            let n = a.len();
            let rms = (a.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / n as f64).sqrt();
            let maxd = a
                .iter()
                .zip(b)
                .map(|(x, y)| ((x - y) as f64).abs())
                .fold(0.0f64, f64::max);
            let d: f64 = a
                .iter()
                .zip(b)
                .map(|(x, y)| ((x - y) as f64).abs())
                .sum::<f64>()
                / n as f64;
            let noise = d / rms.max(1e-9);
            let nan = a.iter().filter(|v| !v.is_finite()).count();
            eprintln!(
                "[qkv-ab] m={m}: 噪声/信号 RMS = {noise:.6} | max|Δ| = {maxd:.3e} | 信号 RMS = {rms:.4} | 非有限 {nan}"
            );
            assert_eq!(nan, 0, "合并臂输出含非有限值");
            assert!(
                noise < 1e-3,
                "合并 q|k|v 与拆键偏差过大（m={m}, {noise:.6}）—— 段界/拼接错量级 ≫ 10⁻¹"
            );
        }
    }
}
