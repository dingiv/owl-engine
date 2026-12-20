//! **PLE 层容器**(Qwen4 系 n-gram embedding 侧通道;P3,2026-11-15)。
//!
//! 结构(与 vLLM `Qwen4ExpPLELayer` 同序):
//!
//! ```text
//! emb [T,E] ──key_proj─── key [T,C] ──┐
//!            └─value_proj─ value[T,H] ─┤
//! hidden [T,C](残差流) ─────────────────────────┤→ gate → gated / conv_in
//!                                                            │
//!                                       conv_out [T,C] ◄── short conv(K,D)
//!                                                            │
//! out = hidden + gated + conv_out ───────────────────────────┘
//! ```
//!
//! - `C = hc·H`(hc = hyper-connection 流数;无 HC 的主干用 1);
//! - `emb` 由 P2 的 host 表查表核产出(`engine::mem::ple_host` 拥有表);
//! - **conv 状态**是跨 step 的 f32 块 `[slots, C, (K-1)·D]`,**归调用方**
//!   (引擎 StatePool;本层零所有权 —— 与 GDN 同律)。
//!
//! # 为什么本层不实现 `Module`
//!
//! `Module::forward(&self, xs, ctx)` 只收残差;PLE 还需要 `emb`(查表产物)
//! 与 state/slot(常驻块)。硬塞进 `ForwardCtx` = 提前决定引擎接线形态
//! (P4 的活,要连带 StatePool / 快照 / spec 回滚一起裁决)。本层因此暴露
//! **显式入参**的 [`PleLayer::forward`];`Module` 接线在 P4 一次性收口。
//!
//! # 权重精度
//!
//! 官方检查点是 BF16;本层声明 **F16 定 dtype**(`Weight::new_typed_f16`):
//! P3 的核只有 f16 变体,而 PLE 权重总量小(两条投影 ≈ 42M 参数),装载期
//! bf16→f16 转换的精度损失可忽略。将来要 bf16 直读 = 加 bf16 核变体,
//! 不动本容器的接口。

/// PLE 注入面（4 条 HC 残差流 ↔ PLE 层）：`PleRun` 与 `inject`/`forward_step`。
pub mod seam;

pub use seam::PleRun;

/// 投机 verify 状态候选行数上限（= `SPEC_VERIFY_ROWS_MAX`）。
pub const PLE_SPEC_STATE_ROWS: usize = 16;

use crate::contract::ModelError;
use crate::module::{Loadable, LoaderCtx, LoaderOps, Weight};
use crate::ops::SemanticKernel;
use crate::tensor::Dtype;
use crate::TensorOps;

/// PLE 层的形状与权重(装载后常驻;零设备分配)。
pub struct PleLayer {
    /// key 投影 `[C, E]`（checkpoint 原生 `ple.key_proj`）
    key_proj: Weight,
    /// value 投影 `[H, E]`（checkpoint 原生 `ple.value_proj`）
    value_proj: Weight,
    /// key 侧零中心 RMSNorm 权重 `[C]`
    norm_key: Weight,
    /// 残差(hidden)侧零中心 RMSNorm 权重 `[C]`
    norm_query: Weight,
    /// conv 输入侧零中心 RMSNorm 权重 `[C]`
    norm_conv: Weight,
    /// depthwise short conv 权重 `[C, K]`
    conv1d: Weight,
    /// 隐藏维(H)
    hidden: usize,
    /// hyper-connection 流数(无 HC 主干 = 1)
    hc: usize,
    /// 查表行宽(E;`concatenated embedding` 的维度)
    embed_dim: usize,
    /// conv kernel 长(K)
    kernel: usize,
    /// conv 膨胀(D;= ngram_size)
    dilation: usize,
    /// 两个 RMSNorm 共用的 eps
    eps: f32,
    /// 权重/激活 dtype。**生产 = F16**(P3 核只有 f16 变体);F32 只给
    /// CPU 参考解释器用(它与 `Value{f32}` 同域,便于整层对拍)。
    dtype: Dtype,
}

impl PleLayer {
    /// 构造(纯形状校验;零数据零副作用)。
    ///
    /// `eps` 来自模型 config(vLLM 用 `rms_norm_eps`);`kernel = ple_conv_kernel_size`,
    /// `dilation = ngram_size`。
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        embed_dim: usize,
        hidden: usize,
        hc: usize,
        kernel: usize,
        dilation: usize,
        eps: f32,
        dtype: Dtype,
    ) -> Result<Self, ModelError> {
        if embed_dim == 0 || hidden == 0 || hc == 0 || kernel == 0 || dilation == 0 {
            return Err(ModelError::Msg(format!(
                "PleLayer: 形状参数必须 > 0(embed={embed_dim} hidden={hidden} hc={hc} K={kernel} D={dilation})"
            )));
        }
        if !eps.is_finite() || eps <= 0.0 {
            return Err(ModelError::Msg(format!(
                "PleLayer: eps 必须是有限正数,得到 {eps}"
            )));
        }
        if !matches!(dtype, Dtype::F16 | Dtype::F32) {
            return Err(ModelError::Msg(format!(
                "PleLayer: dtype 只接受 F16(生产)或 F32(CPU 参考对拍),得到 {dtype:?}"
            )));
        }
        let c = hidden
            .checked_mul(hc)
            .ok_or_else(|| ModelError::Msg("PleLayer: hc × hidden 溢出".into()))?;
        Ok(Self {
            key_proj: Weight::new_typed("ple.key_proj", vec![c, embed_dim], dtype),
            value_proj: Weight::new_typed("ple.value_proj", vec![hidden, embed_dim], dtype),
            norm_key: Weight::new_typed("ple.norm_key", vec![c], dtype),
            norm_query: Weight::new_typed("ple.norm_query", vec![c], dtype),
            norm_conv: Weight::new_typed("ple.norm_conv", vec![c], dtype),
            conv1d: Weight::new_typed("ple.conv1d", vec![c, kernel], dtype),
            hidden,
            hc,
            embed_dim,
            kernel,
            dilation,
            eps,
            dtype,
        })
    }

    /// 查表行宽 `E`(PLE embedding 维度;`emb [T,E]` 的末维)
    pub fn embed_dim(&self) -> usize {
        self.embed_dim
    }

    /// 通道数 `C = hc·H`(conv 的 channels;gate 的 key 宽度)
    pub fn channels(&self) -> usize {
        // 构造期已校验 hc × hidden 不溢出
        self.hc * self.hidden
    }

    /// conv 状态每槽元素数 = `C · (K-1)·D`(f32;引擎据此分配 state 块)
    pub fn state_elems(&self) -> Result<usize, ModelError> {
        let state_len = (self.kernel - 1)
            .checked_mul(self.dilation)
            .ok_or_else(|| ModelError::Msg("PleLayer: (K-1)·D 溢出".into()))?;
        self.channels()
            .checked_mul(state_len)
            .ok_or_else(|| ModelError::Msg("PleLayer: C × state_len 溢出".into()))
    }

    /// conv 的 `(K, D, state_len)` 三元(引擎发射标量)
    pub fn conv_geom(&self) -> (usize, usize, usize) {
        let state_len = (self.kernel - 1) * self.dilation;
        (self.kernel, self.dilation, state_len)
    }

    /// 装载完备性(五个权重槽都回填)
    pub fn is_loaded(&self) -> bool {
        self.key_proj.is_loaded()
            && self.value_proj.is_loaded()
            && self.norm_key.is_loaded()
            && self.norm_query.is_loaded()
            && self.norm_conv.is_loaded()
            && self.conv1d.is_loaded()
    }

    /// **前向声明**(显式入参;prefill 形态 —— 单序列 chunk)。
    ///
    /// - `emb` `[T, E]`:查表产物(P2 核的输出);
    /// - `hidden` `[T, C]`:本层残差流;
    /// - `slots` `[1]` f32:conv 状态槽号(设备真值;负 = padding);
    /// - `tokens` = T。
    ///
    /// decode 单步请用 [`Self::forward_step`](本方法只发 prefill 核)。
    pub fn forward(
        &self,
        emb: &TensorOps,
        hidden: &TensorOps,
        state: &TensorOps,
        slots: &TensorOps,
        tokens: usize,
    ) -> TensorOps {
        let c = self.channels();
        if let Some(e) = self.shape_guard(emb, hidden, tokens) {
            return TensorOps::poisoned(self.dtype, vec![tokens, c], e);
        }
        let (k, d, state_len) = self.conv_geom();
        let (_key, _value, gated, conv_in) = self.gate_stage(emb, hidden, tokens);
        let conv = TensorOps::call(SemanticKernel::PleConvPrefill)
            .arg(&conv_in)
            .arg(&self.conv1d.decl())
            .arg(state)
            .arg(slots)
            .arg_usize(tokens)
            .arg_usize(c)
            .arg_usize(k)
            .arg_usize(d)
            .arg_usize(state_len)
            .aux(&[c])
            .with_shape(self.dtype, vec![tokens, c]);
        hidden.add(&gated).add(&conv)
    }

    /// **投机 verify 专用**：同 [`Self::forward`]，但主 `state` 只读，把
    /// 接受前 n 行（n=1..T）的 conv 状态候选写入 `state_cand [T,C,S]`。
    pub fn forward_spec(
        &self,
        emb: &TensorOps,
        hidden: &TensorOps,
        state: &TensorOps,
        slots: &TensorOps,
        state_cand: &TensorOps,
        tokens: usize,
    ) -> TensorOps {
        let c = self.channels();
        if let Some(e) = self.shape_guard(emb, hidden, tokens) {
            return TensorOps::poisoned(self.dtype, vec![tokens, c], e);
        }
        let (k, d, state_len) = self.conv_geom();
        let (_key, _value, gated, conv_in) = self.gate_stage(emb, hidden, tokens);
        let conv = TensorOps::call(SemanticKernel::PleConvPrefillSpec)
            .arg(&conv_in)
            .arg(&self.conv1d.decl())
            .arg(state)
            .arg(slots)
            .arg_usize(tokens)
            .arg_usize(c)
            .arg_usize(k)
            .arg_usize(d)
            .arg_usize(state_len)
            .arg(state_cand)
            .aux(&[c])
            .with_shape(self.dtype, vec![tokens, c]);
        hidden.add(&gated).add(&conv)
    }

    /// **decode 单步**:`emb [B,E]` / `hidden [B,C]` / `slots [B]`。
    pub fn forward_step(
        &self,
        emb: &TensorOps,
        hidden: &TensorOps,
        state: &TensorOps,
        slots: &TensorOps,
        batch: usize,
    ) -> TensorOps {
        let c = self.channels();
        if let Some(e) = self.shape_guard(emb, hidden, batch) {
            return TensorOps::poisoned(self.dtype, vec![batch, c], e);
        }
        let (k, d, state_len) = self.conv_geom();
        let (_key, _value, gated, conv_in) = self.gate_stage(emb, hidden, batch);
        let conv = TensorOps::call(SemanticKernel::PleConvStep)
            .arg(&conv_in)
            .arg(&self.conv1d.decl())
            .arg(state)
            .arg(slots)
            .arg_usize(batch)
            .arg_usize(c)
            .arg_usize(k)
            .arg_usize(d)
            .arg_usize(state_len)
            .aux(&[c, batch])
            .with_shape(self.dtype, vec![batch, c]);
        hidden.add(&gated).add(&conv)
    }

    /// 形状/精度守卫(违约 → 毒值;描述期零 panic)
    fn shape_guard(&self, emb: &TensorOps, hidden: &TensorOps, tokens: usize) -> Option<String> {
        let want_emb = vec![tokens, self.embed_dim];
        let want_h = vec![tokens, self.channels()];
        if emb.shape() != want_emb.as_slice() {
            return Some(format!(
                "PleLayer: emb 形状 {:?} ≠ {:?}",
                emb.shape(),
                want_emb
            ));
        }
        if hidden.shape() != want_h.as_slice() {
            return Some(format!(
                "PleLayer: hidden 形状 {:?} ≠ {:?}",
                hidden.shape(),
                want_h
            ));
        }
        if emb.dtype() != self.dtype || hidden.dtype() != self.dtype {
            return Some(format!(
                "PleLayer: 激活 dtype 必须 = {:?}(emb {:?} / hidden {:?})",
                self.dtype,
                emb.dtype(),
                hidden.dtype()
            ));
        }
        None
    }

    /// 公共前半段:`key/value 两条投影 → gate → gated/conv_in 切分`
    ///
    /// **为什么是两条权重**：官方 checkpoint 就是 `ple.key_proj [C,E]` +
    /// `ple.value_proj [H,E]` 两个张量；P3 曾用虚拟融合键 `ple.kv_proj`
    /// 省一次发射，但那要求装载面额外拼键。P4 直接吃原生两键（零装载魔法），
    /// FLOPs 相同，只多一次 matmul 发射。
    fn gate_stage(
        &self,
        emb: &TensorOps,
        hidden: &TensorOps,
        tokens: usize,
    ) -> (TensorOps, TensorOps, TensorOps, TensorOps) {
        let h = self.hidden;
        let c = h * self.hc;
        // F16 小 m 张量核快路（2026-12-20）：`ple.key_proj [C,E]` 是每轮一次的
        // 大 F16 投影（8192×2048，verify/decode m≤8）；与 GDN `in_proj_qkv` 同一
        // 小 m F16 GEMM 核（cuBLAS 通用 GEMM 在该形状只有 ~711GB/s）。
        let sh = emb.shape();
        let key = if emb.dtype() == Dtype::F16
            && sh.len() == 2
            && (1..=8).contains(&sh[0])
            && c >= 4096
            && self.embed_dim % 256 == 0
        {
            let m = sh[0];
            TensorOps::call(SemanticKernel::GemmF16SmallmF16)
                .arg(emb)
                .arg(&self.key_proj.decl())
                .arg_i32(m as i32)
                .arg_i32(self.embed_dim as i32)
                .arg_i32(c as i32)
                .aux(&[m, c, self.embed_dim])
                .with_shape(Dtype::F16, vec![m, c])
        } else {
            emb.matmul_nt(&self.key_proj.decl()) // [T, C]
        };
        let value = emb.matmul_nt(&self.value_proj.decl()); // [T, H]
        let gate = TensorOps::call(SemanticKernel::PleGate)
            .arg(&key)
            .arg(&value)
            .arg(hidden)
            .arg(&self.norm_key.decl())
            .arg(&self.norm_query.decl())
            .arg(&self.norm_conv.decl())
            .arg_usize(tokens)
            .arg_usize(h)
            .arg_usize(self.hc)
            .arg_f32(self.eps)
            .aux(&[tokens, self.hc])
            .with_shape(self.dtype, vec![tokens, 2 * c]);
        let gated = gate.slice_view(0, vec![tokens, c]);
        let conv_in = gate.slice_view(tokens * c, vec![tokens, c]);
        (key, value, gated, conv_in)
    }
}

impl Loadable for PleLayer {
    fn layout(&self, ctx: &LoaderCtx) -> LoaderOps {
        // 🔴 **本层全部张量 = Replicate（2026-12-06 L4 定谳，必须显式声明）**。
        //
        // 键名规则表按**尾段**推切分：`tail(k, "conv1d") ⇒ SegmentedCol(ConvQKV)`，
        // 那是 GDN 的 `linear_attn.conv1d.weight`（通道 = q⊕k⊕v，随 TP 切）；
        // 但 `ple.conv1d.weight` 是 `[hc·H, K]`（**通道维不随 TP 切**），
        // 却被同一条规则命中 ⇒ 装载面 `inflate()` 把行数乘 world、
        // `plan_span` 再取本 rank 窗口 ⇒ rank1 读到 **[rows, 2·rows)** ——
        // **整个张量之外**。叠加下面那处 `Ok(None)` 被吞，装载"成功"返回，
        // 权重块停在未初始化显存（实测 31621/32768 非有限）⇒ PLE conv
        // 全 NaN ⇒ 整模型 logits 248320/248320 NaN（约 1/6 进程）。
        // 层是规则的声明者：显式 `Replicate` 把这条错误规则挡在源头。
        use crate::plan::rules::WeightRule;
        self.key_proj
            .layout(ctx)
            .with_rule(WeightRule::Replicate)
            .chain(self.value_proj.layout(ctx).with_rule(WeightRule::Replicate))
            .chain(self.norm_key.layout(ctx).with_rule(WeightRule::Replicate))
            .chain(self.norm_query.layout(ctx).with_rule(WeightRule::Replicate))
            .chain(self.norm_conv.layout(ctx).with_rule(WeightRule::Replicate))
            .chain(self.conv1d.layout(ctx).with_rule(WeightRule::Replicate))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::{reduce, CpuInterpreter};

    /// **布局门(2026-12-06 L4 定谳)**：本层六个张量必须**显式声明**
    /// `WeightRule::Replicate`。
    ///
    /// 为什么锁在层这一侧：键名规则表 `tail(k, "conv1d") ⇒
    /// SegmentedCol(ConvQKV)` 是给 GDN 的（通道随 TP 切）写的，
    /// 但它同样命中 `ple.conv1d.weight`；本层的 `[hc·H, K]` 不随 TP 切
    /// ⇒ 若回落键表，`inflate()/plan_span()` 会给 rank1 一个**越过张量尾**
    /// 的源窗口（症状：权重块停在未初始化显存 ⇒ 全模型 logits NaN）。
    /// 层是规则的声明者 —— 这条门保证"声明"不会再丢。
    #[test]
    fn layout_declares_replicate_for_every_weight() {
        use crate::plan::rules::WeightRule;
        let layer = PleLayer::new(16, 8, 4, 4, 3, 1e-6, Dtype::F16).expect("ple layer");
        let ctx = LoaderCtx::default();
        let ops = <PleLayer as Loadable>::layout(&layer, &ctx);
        let wants = ops.wants();
        assert_eq!(wants.len(), 6, "六个权重槽");
        for w in wants {
            assert_eq!(
                w.rule,
                Some(WeightRule::Replicate),
                "{}: 必须由层声明 Replicate（不许回落键名表 —— ple.conv1d 会撞 GDN 的 conv1d 规则）",
                w.key
            );
        }
    }

    fn f16b(v: &[f32]) -> Vec<u8> {
        v.iter()
            .flat_map(|x| half::f16::from_f32(*x).to_bits().to_le_bytes())
            .collect()
    }

    fn host(v: &[f32], shape: Vec<usize>) -> TensorOps {
        TensorOps::from_host(Dtype::F16, shape, &f16b(v))
    }

    /// 构造期守卫:零形状 / 非正 eps = 结构化拒(不 panic)
    #[test]
    fn constructor_rejects_bad_shapes() {
        assert!(PleLayer::new(0, 8, 1, 4, 3, 1e-6, Dtype::F16).is_err());
        assert!(PleLayer::new(8, 0, 1, 4, 3, 1e-6, Dtype::F16).is_err());
        assert!(PleLayer::new(8, 8, 0, 4, 3, 1e-6, Dtype::F16).is_err());
        assert!(PleLayer::new(8, 8, 1, 4, 0, 1e-6, Dtype::F16).is_err());
        assert!(PleLayer::new(8, 8, 1, 4, 3, 0.0, Dtype::F16).is_err());
        let l = PleLayer::new(8, 4, 2, 4, 3, 1e-6, Dtype::F16).expect("合法");
        assert_eq!(l.channels(), 8);
        assert_eq!(l.state_elems().unwrap(), 8 * 9);
        assert_eq!(l.conv_geom(), (4, 3, 9));
    }

    /// 图里 `Op::Block` 叶子收集(装载产物 → 参考解释器登记)
    fn collect_blocks(t: &TensorOps, out: &mut Vec<(u64, Dtype, Vec<usize>)>) {
        if let crate::ops::Op::Block { id } = &t.op {
            out.push((*id, t.dtype, t.shape.clone()));
        }
        for p in &t.parents {
            collect_blocks(p, out);
        }
    }

    /// **整层 e2e(CPU 参考解释器)**:`emb → kv_proj → key/value 切分 →
    /// gate → conv → 残差` 与 `ple::math` 手算链逐元素一致。
    ///
    /// 这是层**声明**的端到端门:测的是组合 (权重键/形状/标量槽序/切片布局/
    /// 残差顺序),不是单个核;单核的 GPU 对拍在
    /// `crates/engine/tests/ple_lookup_gate.rs` 的 P3 段。
    #[tokio::test]
    async fn layer_matches_reference_chain() {
        use crate::module::LoaderCtx;
        use crate::reference::{reduce, CpuInterpreter};
        use crate::testkit::{f32b, Src};
        use owl_iface::contract::DeviceClient as _;

        let (e, h, hc, k, d, t_n) = (8usize, 4usize, 1usize, 4usize, 3usize, 5usize);
        let c = h * hc;
        let state_len = (k - 1) * d;
        let eps = 1e-6f32;
        let layer = PleLayer::new(e, h, hc, k, d, eps, Dtype::F32).expect("层");

        // 确定性非零合成权重(乱序感,避免全零掩 bug)
        let mut seed = 0x1234_5678u64;
        let mut gen = |n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let u = (seed >> 40) as f32 / (1u64 << 24) as f32;
                    (u * 2.0 - 1.0) * scale
                })
                .collect()
        };
        let key_w = gen(c * e, 0.5);
        let value_w = gen(h * e, 0.5);
        let nk = gen(c, 0.5);
        let nq = gen(c, 0.5);
        let ncw = gen(c, 0.5);
        let conv_w = gen(c * k, 0.5);
        let emb_v = gen(t_n * e, 1.0);
        let hid_v = gen(t_n * c, 1.0);

        let mut src = Src::new();
        src.insert("ple.key_proj".into(), key_w.clone());
        src.insert("ple.value_proj".into(), value_w.clone());
        src.insert("ple.norm_key".into(), nk.clone());
        src.insert("ple.norm_query".into(), nq.clone());
        src.insert("ple.norm_conv".into(), ncw.clone());
        src.insert("ple.conv1d".into(), conv_w.clone());
        let mut face = owl_cpu::CpuFace::new();
        crate::interpreters::eval_load(&layer, &mut face, &src, &LoaderCtx::default())
            .await
            .expect("eval_load");
        assert!(layer.is_loaded(), "五槽都回填");

        let emb = TensorOps::from_host(Dtype::F32, vec![t_n, e], &f32b(&emb_v));
        let hidden = TensorOps::from_host(Dtype::F32, vec![t_n, c], &f32b(&hid_v));
        let state = TensorOps::from_host(
            Dtype::F32,
            vec![1, c, state_len],
            &f32b(&vec![0.0f32; c * state_len]),
        );
        let slots = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[0.0]));
        let out = layer.forward(&emb, &hidden, &state, &slots, t_n);

        // 装载产物在 CpuFace 的块账里;`reduce` 用 CpuInterpreter(纯 host),
        // 把图里引用的块按 id 取回并登记(Value = f32 真值)。
        let mut itp = CpuInterpreter::new();
        let mut blocks: Vec<(u64, Dtype, Vec<usize>)> = Vec::new();
        collect_blocks(&out, &mut blocks);
        for (id, dt, shape) in blocks {
            let n: usize = shape.iter().product();
            let mut buf = vec![0u8; n * dt.size_bytes()];
            let b = crate::contract::Bytes::new(id, n, dt, shape.len() as u8);
            face.dtoh(&b, &mut buf).await.expect("dtoh 权重块");
            let vals: Vec<f32> = buf
                .chunks_exact(4)
                .map(|w| f32::from_le_bytes([w[0], w[1], w[2], w[3]]))
                .collect();
            assert_eq!(dt, Dtype::F32, "本门的层用 F32 权重");
            itp.bind(id, crate::reference::Value::new(vals, shape));
        }
        let got = reduce(out.step(), &mut itp).expect("reduce");
        assert_eq!(got.shape, vec![t_n, c]);

        // ── host 手算链(与层声明同序)────────────────────────────────
        // key = emb × key_projᵀ；value = emb × value_projᵀ（各自行主序 nt）
        let mut key = vec![0.0f32; t_n * c];
        let mut value = vec![0.0f32; t_n * h];
        for i in 0..t_n {
            for j in 0..c {
                key[i * c + j] = (0..e).map(|p| emb_v[i * e + p] * key_w[j * e + p]).sum();
            }
            for j in 0..h {
                value[i * h + j] = (0..e).map(|p| emb_v[i * e + p] * value_w[j * e + p]).sum();
            }
        }
        let g = crate::ple::math::ple_gate(&key, &value, &hid_v, &nk, &nq, &ncw, hc, h, eps)
            .expect("参考 gate");
        let mut conv = crate::ple::DilatedConvState::new(c, k, d).expect("conv 状态");
        let conv_out = conv
            .prefill(&g.conv_input, t_n, &conv_w)
            .expect("参考 conv");
        let want: Vec<f32> = (0..t_n * c)
            .map(|i| hid_v[i] + g.gated[i] + conv_out[i])
            .collect();

        for (i, (a, b)) in got.f32.iter().zip(&want).enumerate() {
            assert!(
                (a - b).abs() <= 1e-5 * (1.0 + b.abs()),
                "i={i}: got {a} want {b}"
            );
        }
        eprintln!("[ple-layer] {t_n}×{c} 整层 CPU 参考链一致 ✓");
    }

    /// 形状守卫:错形状 = 毒值(破坏性输入不 panic)
    #[test]
    fn bad_shapes_poison() {
        let l = PleLayer::new(8, 4, 1, 4, 3, 1e-6, Dtype::F16).expect("层");
        let emb = host(&[0.0; 3 * 7], vec![3, 7]); // 错 E
        let hidden = host(&[0.0; 3 * 4], vec![3, 4]);
        let state = host(&[0.0; 4 * 9], vec![1, 4, 9]);
        let slots = host(&[0.0], vec![1]);
        let out = l.forward(&emb, &hidden, &state, &slots, 3);
        assert!(out.is_poisoned(), "错 emb 形状必须毒");
        let e = reduce(out.step(), &mut CpuInterpreter::new()).unwrap_err();
        assert!(format!("{e}").contains("PleLayer"), "{e}");
    }
}
