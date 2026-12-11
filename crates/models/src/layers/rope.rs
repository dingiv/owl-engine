//! Rope:旋转位置编码(rotate-half + partial;Kernel 注册表)。
//!
//! Qwen3.5-0.8B 实测配置:head_dim 256,partial_rotary_factor 0.25 →
//! rotary_dim 64(half 32)。**配对 = rotate-half (i, i+half)** ——
//! 2026-09-26 HF 探针翻案:config `mrope_interleaved` 指三网格(T/H/W)
//! 在频率维交错,非 GPT-J 相邻对;文本路径三网格同 pos 退化后就是普通
//! rotate-half(maxdiff 6e-8 vs 相邻对 2.5)。
//! 文本路径三 section 的 pos 相同(mrope 退化为一维 rope,t [11,11,10]
//! 分段仅在视觉多模态路径有意义 —— 本层只吃一份 pos)。
//!
//! cos/sin 表:new 期纯计算存于层内,经 `tables()` 容器内表源供执行器
//! 取数(不经外部数据源);forward 常驻块引用。
//! kernel 源 = 注册表 `owl_rope_half_partial_f32`(owl-kernels cu/owl)。

use crate::contract::ModelError;
use crate::module::{Loadable, LoaderCtx, LoaderOps, Weight};
use crate::ops::SemanticKernel;
use crate::TensorOps;

#[derive(Clone)]
pub struct Rope {
    /// cos 表(new 期纯计算;经 tables() 源供给执行器)
    ///
    /// **`Arc<[f32]>` 而不是 `Vec<f32>`**（2026-12-15 定谳）：本结构在**每轮 decode**
    /// 里被 clone（`draft/*/propose.rs` 为了绕开 `&mut self` 的借用冲突而按值取一份），
    /// 而表长 = `max_context_length × rotary_dim/2` —— 110k ctx 下两表合计 **56 MB**，
    /// 一次 clone = 一次全量 memcpy，实测 **1.4 ms/轮**（`spec.propose.pre` 0.42→1.89）。
    /// 克隆改为**共享同一份只读表**（Arc），语义零变化。
    /// 实测（41:00，d2，ctx 110592，12×512/128）：`spec.propose.pre` **1.886 → 0.003 ms**、
    /// `spec.propose` 3.45 → **1.58**、`round` 12.56 → **10.65**、折算 **159 → 188.6 t/s**；
    /// tok·轮 2.009（与改前 1.997/2.019 同档，语义不变）。
    cos_data: std::sync::Arc<[f32]>,
    /// sin 表（同上，共享）
    sin_data: std::sync::Arc<[f32]>,
    /// cos 表槽 [max_pos, half](常驻块)
    cos: Weight,
    /// sin 表槽 [max_pos, half]
    sin: Weight,
    head_dim: usize,
    rotary_dim: usize,
    /// 表槽名（主 rope = cos_table/sin_table；alt = cos_table_alt/...）
    cos_key: &'static str,
    sin_key: &'static str,
}

/// **YaRN 静态外推参数**(vLLM `YaRNScalingRotaryEmbedding` 同式;2026-10-20)。
///
/// `original_max` = `original_max_position_embeddings`(262144),`factor` = 2.0
/// (524k)/ 4.0(1M),`beta_fast/slow` 取 vLLM 缺省(32/1),`attention_factor`
/// 乘在 `mscale` 上(1.0 = vLLM 缺省)。
#[derive(Clone, Copy, Debug)]
pub struct YarnCfg {
    pub factor: f32,
    pub original_max: usize,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub attention_factor: f32,
}

/// **YaRN 逆频率表**(vLLM `_compute_inv_freq` 同式;唯一实现 —— 构造与门共用)。
///
/// 返回 `(inv_freq[half], mscale)`。`yarn=None` 或 `factor<=1` ⇒ 原频率、mscale=1。
fn yarn_inv_freq(rotary_dim: usize, theta: f32, yarn: Option<YarnCfg>) -> (Vec<f32>, f32) {
    let half = rotary_dim / 2;
    let Some(y) = yarn.filter(|y| y.factor > 1.0) else {
        return (
            (0..half)
                .map(|i| theta.powf(-(2.0 * i as f32) / rotary_dim as f32))
                .collect(),
            1.0,
        );
    };
    let (low, high) =
        yarn_correction_range(y.beta_fast, y.beta_slow, rotary_dim, theta, y.original_max);
    let inv_freq = (0..half)
        .map(|i| {
            let base_i = theta.powf(-(2.0 * i as f32) / rotary_dim as f32);
            let ramp = if high > low {
                (((i as f32) - low) / (high - low)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mask = 1.0 - ramp;
            base_i / y.factor * (1.0 - mask) + base_i * mask
        })
        .collect();
    let mscale = (0.1 * y.factor.ln() + 1.0) * y.attention_factor;
    (inv_freq, mscale)
}

/// vLLM `yarn_find_correction_dim`。
fn yarn_correction_dim(num_rot: f32, dim: usize, base: f32, max_pos: usize) -> f32 {
    (dim as f32 * (max_pos as f32 / (num_rot * 2.0 * std::f32::consts::PI)).ln())
        / (2.0 * base.ln())
}

/// vLLM `yarn_find_correction_range`(truncate = true)。
fn yarn_correction_range(
    beta_fast: f32,
    beta_slow: f32,
    dim: usize,
    base: f32,
    max_pos: usize,
) -> (f32, f32) {
    let low = yarn_correction_dim(beta_fast, dim, base, max_pos)
        .floor()
        .max(0.0);
    let high = yarn_correction_dim(beta_slow, dim, base, max_pos)
        .ceil()
        .min(dim as f32 - 1.0);
    (low, high)
}

impl Rope {
    /// `theta`(rope_theta = 1e7)、`rotary_dim` = head_dim × partial(0.25 → 64)。
    /// 配置校验是 new 唯一可败点(结构参数非法 = 容器语义不成立,非数据错)。
    pub fn new(
        max_pos: usize,
        head_dim: usize,
        rotary_dim: usize,
        theta: f32,
    ) -> Result<Rope, ModelError> {
        Self::new_with(max_pos, head_dim, rotary_dim, theta, None)
    }

    /// **带 YaRN 的构造**(`yml = None` 与 [`Rope::new`] 逐位相同)。
    ///
    /// 频率混合(vLLM `_compute_inv_freq` 同式):
    /// `inv = interp*(1-mask) + extrap*mask`,
    /// `mask = (1 - ramp(low, high, i))`,
    /// `interp = 1/(factor·base^i')`,`extrap = 1/base^i'`;
    /// `cos/sin *= 0.1·ln(factor)+1`(`attention_factor` 可再乘)。
    pub fn new_with(
        max_pos: usize,
        head_dim: usize,
        rotary_dim: usize,
        theta: f32,
        yarn: Option<YarnCfg>,
    ) -> Result<Rope, ModelError> {
        Self::new_with_keys(
            max_pos,
            head_dim,
            rotary_dim,
            theta,
            yarn,
            "cos_table",
            "sin_table",
        )
    }

    /// **命名表变体**（Model 自持 alt rope 用：同一进程两份表必须不同键）。
    ///
    /// `cos_key`/`sin_key` 是 `Weight` 的槽名，也是 `Loadable::layout` 交给
    /// 装载源的键；主 rope 仍用 `cos_table`/`sin_table`（逐字旧行为）。
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_keys(
        max_pos: usize,
        head_dim: usize,
        rotary_dim: usize,
        theta: f32,
        yarn: Option<YarnCfg>,
        cos_key: &'static str,
        sin_key: &'static str,
    ) -> Result<Rope, ModelError> {
        if !rotary_dim.is_multiple_of(2) || rotary_dim > head_dim {
            return Err(ModelError::Msg(format!(
                "Rope::new: rotary_dim {rotary_dim} 非法(须偶数且 ≤ head_dim {head_dim})"
            )));
        }
        let half = rotary_dim / 2;
        // inv_freq[i] = theta^(-2i / rotary_dim);rotate-half:对 (i, i+half) 用同一频率
        // (与 HF compute_default_rope_parameters 同式:arange(0,dim,2)/dim)
        let (inv_freq, mscale) = yarn_inv_freq(rotary_dim, theta, yarn);
        let cos_t: Vec<f32> = (0..max_pos)
            .flat_map(|p| {
                let pf = p as f32;
                inv_freq.iter().map(move |f| (pf * f).cos() * mscale)
            })
            .collect();
        let sin_t: Vec<f32> = (0..max_pos)
            .flat_map(|p| {
                let pf = p as f32;
                inv_freq.iter().map(move |f| (pf * f).sin() * mscale)
            })
            .collect();
        Ok(Rope {
            cos_data: std::sync::Arc::from(cos_t),
            sin_data: std::sync::Arc::from(sin_t),
            cos: Weight::new(cos_key, vec![max_pos, half]),
            sin: Weight::new(sin_key, vec![max_pos, half]),
            head_dim,
            rotary_dim,
            cos_key,
            sin_key,
        })
    }

    /// 容器内表源(执行器取数用;借用层内表,生命周期随层)
    /// **host 侧 cos/sin 取用**(B 轴索引采集用;与设备表**同源** `cos_data`/`sin_data`,
    /// 不重算、不回读)。返回该位置的 `(cos, sin)`,长 = `rotary_dim/2`。
    pub fn cos_sin_at(&self, pos: usize) -> Option<(&[f32], &[f32])> {
        let half = self.rotary_dim / 2;
        let lo = pos.checked_mul(half)?;
        let hi = lo + half;
        if hi > self.cos_data.len() || hi > self.sin_data.len() {
            return None;
        }
        Some((&self.cos_data[lo..hi], &self.sin_data[lo..hi]))
    }

    /// 旋转维数(`rotary_dim ≤ head_dim`;超出部分**直通**,核内同律)。
    pub fn rotary_dim(&self) -> usize {
        self.rotary_dim
    }

    /// 表长(位置上限;含 YaRN 外推后的长度)。
    pub fn max_pos(&self) -> usize {
        let half = self.rotary_dim / 2;
        self.cos_data.len().checked_div(half).unwrap_or(0)
    }

    pub fn tables(&self) -> crate::module::TableSource<'_> {
        crate::module::TableSource::new(vec![
            (self.cos_key, &self.cos_data[..]),
            (self.sin_key, &self.sin_data[..]),
        ])
    }

    /// cos/sin 表槽声明(融合核接线;norm_rope 读表)
    pub(crate) fn cos_sin_decl(&self) -> (TensorOps, TensorOps) {
        (self.cos.decl(), self.sin.decl())
    }

    /// 表源(注意力接线唯一入口):**ctx 注入优先**(VLM m-RoPE 行表),
    /// 否则用层内静态 1D 表([max_pos, half],pos 选行)。
    ///
    /// 纯文本序列下两者逐元素同(见 `layers::mrope` 的 `text_only_table_
    /// equals_1d_rope`)⇒ 注入不改文本语义;注入表的行号契约 = pos[t] = t。
    pub(crate) fn cos_sin_of(&self, ctx: &crate::module::ForwardCtx<'_>) -> (TensorOps, TensorOps) {
        match ctx.vlm_rope {
            Some(t) => (t.cos.clone(), t.sin.clone()),
            None => self.cos_sin_decl(),
        }
    }

    /// rotary half(= rotary_dim / 2;配对 (i, i+half))
    pub(crate) fn rotary_half(&self) -> usize {
        self.rotary_dim / 2
    }

    /// q 旋转：[T, Hq*HD] → [T, Hq*HD]（前 rotary_dim 维转，余直通）
    ///
    /// **表源 = `ctx`**（[`Self::cos_sin_of`]）：VLM prefill 注入 m-RoPE 行表时
    /// 用它，纯文本时退回层内静态 1D 表（两者逐元素同）。
    pub fn forward_q(
        &self,
        ctx: &crate::module::ForwardCtx<'_>,
        q: &TensorOps,
        pos: &TensorOps,
        tokens: usize,
        q_heads: usize,
    ) -> TensorOps {
        self.forward_q_dim(ctx, q, pos, tokens, q_heads, self.head_dim)
    }

    /// 同 [`Self::forward_q`]，但显式给 per-head 宽（Qwen4 indexer：
    /// 主 rope 的 cos/sin 表 + indexer head_dim=128）。
    pub fn forward_q_dim(
        &self,
        ctx: &crate::module::ForwardCtx<'_>,
        q: &TensorOps,
        pos: &TensorOps,
        tokens: usize,
        q_heads: usize,
        head_dim: usize,
    ) -> TensorOps {
        let (cos, sin) = self.cos_sin_of(ctx);
        self.rope_apply(&cos, &sin, q, pos, tokens, q_heads, head_dim)
    }

    /// k 旋转：[T, Hkv*HD] → [T, Hkv*HD]
    pub fn forward_k(
        &self,
        ctx: &crate::module::ForwardCtx<'_>,
        k: &TensorOps,
        pos: &TensorOps,
        tokens: usize,
        kv_heads: usize,
    ) -> TensorOps {
        self.forward_k_dim(ctx, k, pos, tokens, kv_heads, self.head_dim)
    }

    /// 同 [`Self::forward_k`]，显式 per-head 宽。
    pub fn forward_k_dim(
        &self,
        ctx: &crate::module::ForwardCtx<'_>,
        k: &TensorOps,
        pos: &TensorOps,
        tokens: usize,
        kv_heads: usize,
        head_dim: usize,
    ) -> TensorOps {
        let (cos, sin) = self.cos_sin_of(ctx);
        self.rope_apply(&cos, &sin, k, pos, tokens, kv_heads, head_dim)
    }

    /// 旋转发射（q/k 共用；表与 pos 由调用方选定 —— 唯一发射点）。
    ///
    /// `#[track_caller]`：越界案只能靠「哪一处调用给了短表/错位置」定位 ——
    /// 普查行里带**调用点文件:行**（施工单 §7.9 的 rope 越界）。
    #[track_caller]
    fn rope_apply(
        &self,
        cos: &TensorOps,
        sin: &TensorOps,
        x: &TensorOps,
        pos: &TensorOps,
        tokens: usize,
        heads: usize,
        head_dim: usize,
    ) -> TensorOps {
        // dtype 跟随 x 声明(F5;表 Weight 经 LoaderCtx 同 dtype)
        let dt = x.dtype;
        // rope 核声明 pos rank=2（[1,T]）；engine 的 decode pos 可能是 [1]，
        // prefill 是 [T] —— 统一只改元数据，不搬数据。
        let pos_n: usize = pos.shape().iter().product();
        // **行数门（2026-12-15）**：核按 `tokens` 行启动、每行读 `pos[t]` 再以它
        // 索引 `cos/sin` 的 `p*half` 行。若 `pos` 比 `tokens` 短，`pos[t]` 读到
        // 越界垃圾（大 p）⇒ `cos/sin` 越界读（实测：视频 784 token 时
        // `owl_rope_half_partial_f16` Invalid read，23 B 越过 38,464 B 的表尾）。
        // 这条门是 O(1) 的（只比声明的行数），把"静默越界"变成响亮的模型错误。
        if pos_n != tokens {
            return TensorOps::poisoned(
                dt,
                vec![tokens, heads * head_dim],
                &format!(
                    "Rope: pos 行数 {pos_n} ≠ 启动行数 {tokens}（cos/sin 表 {} 行，half {}）—— \
                     行数不齐会让核读到越界位置",
                    cos.shape().first().copied().unwrap_or(0),
                    self.rotary_dim / 2
                ),
            );
        }
        // **表宽门（2026-12-15）**：核按 `self.rotary_dim / 2` 当行走 `cos_t + p*half`。
        // 若表的列数不是这个 `half`（比如 VLM 的 m-rope 表按另一个 rotary_dim 建），
        // 读行号 p 就会以**错的步长**前进 ⇒ 长序列下必然越表尾（实测：784 token
        // 的单段视频触发 `owl_rope_half_partial_f16` 越界读）。这里响亮拒。
        let table_half = cos.shape().get(1).copied().unwrap_or(0);
        if table_half != self.rotary_dim / 2 {
            return TensorOps::poisoned(
                dt,
                vec![tokens, heads * head_dim],
                &format!(
                    "Rope: cos 表宽 {table_half} ≠ rotary_dim/2 = {}（表 {:?}，tokens {tokens}，\
                     heads {heads}，head_dim {head_dim}）—— 步长不一致会越表尾",
                    self.rotary_dim / 2,
                    cos.shape()
                ),
            );
        }
        // **位置越表门（2026-12-16）**：核按 `pos[t]` 选行（`cos_t + p*half`）。
        // 行数门只看 `pos` 的**行数**、表宽门只看**步长**，两道都不覆盖
        // 「位置值本身超出表行数」—— 那条路在设备上就是越界读（实测
        // `owl_rope_half_partial_f16` 读到表区之外 104B，compute-sanitizer 抓到；
        // 只在视频/图像 turn 触发）。`pos` 是 host 表（`Op::Htod`）时这里能
        // O(tokens) 判掉；设备块档（`Op::Block`）读不到值 ⇒ 跳过（留给普查/仪器）。
        let cos_rows = cos.shape().first().copied().unwrap_or(0);
        if cos_rows != 0 {
            if let crate::ops::Op::Htod { bytes } = &pos.op {
                if pos.dtype == crate::Dtype::F32 && bytes.len() == pos_n * 4 {
                    let mut mx = f32::NEG_INFINITY;
                    let mut mn = f32::INFINITY;
                    for c in bytes.chunks_exact(4) {
                        let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                        mx = mx.max(v);
                        mn = mn.min(v);
                    }
                    if mx >= cos_rows as f32 || mn < 0.0 {
                        return TensorOps::poisoned(
                            dt,
                            vec![tokens, heads * head_dim],
                            &format!(
                                "Rope: 位置域 [{mn}, {mx}] 越出 cos/sin 表 {cos_rows} 行\
                                 （tokens {tokens}，half {}，表宽 {table_half}）——\
                                 核会按 p*half 越界读",
                                self.rotary_dim / 2
                            ),
                        );
                    }
                }
            }
        }
        // **几何普查（诊断；按 (tokens,half,rows) 去重打一次）**：越界读只能靠
        // "表行数 vs 可能的最大位置"判 —— 打出全部出现过的 rope 几何即可二分。
        {
            use std::sync::{Mutex, OnceLock};
            static SEEN: OnceLock<Mutex<std::collections::HashSet<((usize, usize, usize), String)>>> =
                OnceLock::new();
            let key = (
                tokens,
                self.rotary_dim / 2,
                cos.shape().first().copied().unwrap_or(0),
            );
            let loc = std::panic::Location::caller();
            let site = format!("{}:{}", loc.file(), loc.line());
            let set = SEEN.get_or_init(|| Mutex::new(Default::default()));
            let first = set
                .lock()
                .map(|mut g| g.insert((key, site.clone())))
                .unwrap_or(false);
            if first {
                // 位置域（只有 host 表读得到值；设备块档写 `dev`）—— 越界读的
                // 判据就是「max(pos) ≥ 表行数」，这一行让人一眼看穿。
                let (lo, hi) = match (&pos.op, pos.dtype) {
                    (crate::ops::Op::Htod { bytes }, crate::Dtype::F32)
                        if bytes.len() == pos_n * 4 =>
                    {
                        let mut lo = f32::INFINITY;
                        let mut hi = f32::NEG_INFINITY;
                        for c in bytes.chunks_exact(4) {
                            let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                            lo = lo.min(v);
                            hi = hi.max(v);
                        }
                        (format!("{lo}"), format!("{hi}"))
                    }
                    _ => ("dev".to_string(), "dev".to_string()),
                };
                owl_shared::log_info!(
                    "rope-census",
                    "tokens={} half={} 表行={} pos=[{lo}..{hi}] heads={heads} head_dim={head_dim} \
                     cos={:?} 调用点={site}",
                    key.0,
                    key.1,
                    key.2,
                    cos.shape()
                );
            }
        }
        let pos2 = pos.reshape(vec![1, pos_n]);
        // f32 语义锚链同通道(名字/网格 = driver 按 dt 单源)
        TensorOps::call(SemanticKernel::Rope)
            .aux(&[tokens])
            .arg(x)
            .arg(cos)
            .arg(sin)
            .arg(&pos2)
            .arg_usize(heads)
            .arg_usize(head_dim)
            .arg_usize(self.rotary_dim / 2)
            .with_shape(dt, vec![tokens, heads * head_dim])
    }
}

impl Loadable for Rope {
    fn layout(&self, ctx: &LoaderCtx) -> LoaderOps {
        self.cos.layout(ctx).chain(self.sin.layout(ctx))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::Dtype;
    use crate::testkit::f32b;

    /// **YaRN 频率混合门**(vLLM 同式;2026-10-20 长上下文冲击):
    /// factor=1 ⇒ 与旧表逐位相同;factor=2 ⇒ 高频端(i=0, ramp=0)原频、
    /// 低频端(i=half-1, ramp=1)减半,mscale = 0.1·ln2+1。
    #[test]
    // 结构性豁免(2026-11-02 clippy 清理):循环变量是**维度序**(多数组同索引 / 手工归约要显式序);zip 会藏住对应关系
    #[allow(clippy::needless_range_loop)]
    /// **`Rope::clone` 必须共享 host 表**（2026-12-11）：草稿步每轮
    /// `boot.rope.clone()` 绕借用冲突；表长 = `max_pos × rotary_dim/2`
    /// （262k 档每张 67 MB）⇒ 深拷贝 = 每轮 134 MB memcpy。
    /// 这条把"哪天有人把它改回 `Vec`"钉成红灯。
    #[test]
    fn clone_shares_host_tables() {
        let a = Rope::new(4096, 128, 64, 1e7).expect("rope");
        let b = a.clone();
        assert!(
            std::sync::Arc::ptr_eq(&a.cos_data, &b.cos_data),
            "Rope::clone 深拷贝了 cos 表（每轮 max_pos×rotary_dim/2×4B）"
        );
        assert!(
            std::sync::Arc::ptr_eq(&a.sin_data, &b.sin_data),
            "Rope::clone 深拷贝了 sin 表"
        );
        // 共享 ≠ 悬挂：取值面两边一致。
        let (c0, s0) = a.cos_sin_at(7).expect("cos_sin_at");
        let (c1, s1) = b.cos_sin_at(7).expect("cos_sin_at");
        assert_eq!(c0, c1);
        assert_eq!(s0, s1);
    }

    fn yarn_inv_freq_blends_extrapolation_and_interpolation() {
        let (rotary_dim, half, theta) = (64usize, 32usize, 1e7f32);
        let (base, ms) = yarn_inv_freq(rotary_dim, theta, None);
        assert_eq!(ms, 1.0, "无 YaRN:mscale=1");
        for i in 0..half {
            let want = theta.powf(-(2.0 * i as f32) / rotary_dim as f32);
            assert_eq!(base[i], want, "无 YaRN:原频率(i={i})");
        }
        let yarn = YarnCfg {
            factor: 2.0,
            original_max: 262144,
            beta_fast: 32.0,
            beta_slow: 1.0,
            attention_factor: 1.0,
        };
        let (f, ms) = yarn_inv_freq(rotary_dim, theta, Some(yarn));
        assert!((ms - (0.1 * 2f32.ln() + 1.0)).abs() < 1e-7, "mscale={ms}");
        // 高频端(ramp=0 ⇒ mask=1 ⇒ 外推):原频
        assert!((f[0] - base[0]).abs() <= base[0] * 1e-6, "i=0 应外推");
        // 低频端(ramp=1 ⇒ 插值):减半
        assert!(
            (f[half - 1] - base[half - 1] / 2.0).abs() <= base[half - 1] * 1e-6,
            "i={} 应插值(÷factor)",
            half - 1
        );
        // 表长/前向不变性:factor=1 的 Some 与 None 逐位相同
        let a = Rope::new(64, 256, rotary_dim, theta).unwrap();
        let b = Rope::new_with(
            64,
            256,
            rotary_dim,
            theta,
            Some(YarnCfg {
                factor: 1.0,
                ..yarn
            }),
        )
        .unwrap();
        assert_eq!(a.cos_data, b.cos_data, "factor=1 的 cos 表必须逐位相同");
        assert_eq!(a.sin_data, b.sin_data, "factor=1 的 sin 表必须逐位相同");
    }

    #[tokio::test]
    async fn declaration_is_wellformed() {
        let (head_dim, rotary_dim, heads) = (8usize, 4usize, 2usize);
        let mut face = owl_cpu::CpuFace::new();
        let rp = Rope::new(64, head_dim, rotary_dim, 10_000.0).expect("new");
        crate::interpreters::eval_load(&rp, &mut face, &rp.tables(), &Default::default())
            .await
            .expect("表物化");

        let pos = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[5.0]));
        let q = TensorOps::from_host(
            Dtype::F32,
            vec![1, heads * head_dim],
            &f32b(&vec![0.3; heads * head_dim]),
        );

        let out = rp.forward_q(&crate::module::ForwardCtx::minimal(1), &q, &pos, 1, heads);
        assert!(!out.is_poisoned(), "rope 声明不应有毒");
        assert_eq!(out.shape(), &[1, heads * head_dim]);

        assert!(
            Rope::new(64, head_dim, 7, 10_000.0).is_err(),
            "非偶 rotary_dim 应拒"
        );
        assert!(
            Rope::new(64, head_dim, head_dim * 2, 10_000.0).is_err(),
            "超 head_dim 应拒"
        );
    }

    /// Rope = 位置上下文机制(双输入 + pos),不进 Module(C4 后仍成立;
    /// attention 经 ForwardCtx 持 &Rope 调用其固有 forward_q/k)
    #[test]
    fn stays_outside_module_interface() {
        fn assert_impl<M: crate::module::Module>(_: &M) {}
        assert_impl(&crate::layers::mlp::Mlp::new(
            2,
            4,
            crate::module::QuantPlan::F16,
        )); // Mlp 在 Module 内
            // Rope 无 forward(&TensorOps, &ForwardCtx) 签名 —— 编译期即证不在 trait 内
        let rp = Rope::new(64, 8, 4, 10_000.0).expect("new");
        let pos = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[5.0]));
        let _ = rp.forward_q(
            &crate::module::ForwardCtx::minimal(1),
            &TensorOps::from_host(Dtype::F32, vec![1, 16], &f32b(&[0.3; 16])),
            &pos,
            1,
            2,
        );
    }

    /// HF parity(rotate-half partial 金标准 = HF 类直跑;GPU vs HF。
    /// rope kernel 是 Kernel 节点 = GPU-only(CPU face 不注册,
    /// 同 owl_narrow_strided 先例);双门控 OWL_HF_PARITY=1 + OWL_TEST_DEVICE)
    #[tokio::test]
    async fn parity_matches_hf() {
        use crate::testkit::{
            assert_close, harvest, hf_python, parity_enabled, skip_note, st_read, st_write,
            tmp_path,
        };
        if !parity_enabled() {
            skip_note();
            return;
        }
        let (tokens, heads, head_dim, rotary_dim) = (3usize, 2usize, 8usize, 4usize);
        let theta = 10_000.0f32;
        let x: Vec<f32> = (0..tokens * heads * head_dim)
            .map(|i| ((i as f32 * 0.37) - 1.1).cos())
            .collect();
        let pos: Vec<f32> = vec![2.0, 7.0, 13.0];

        let inp = tmp_path("rope_in");
        let outp = tmp_path("rope_out");
        st_write(
            &inp,
            &[
                ("x", &x, vec![tokens, heads * head_dim]),
                ("pos", &pos, vec![tokens]),
            ],
        );
        let contract = format!(
            r#"{{"heads": {heads}, "head_dim": {head_dim}, "rotary_dim": {rotary_dim}, "theta": {theta}}}"#
        );
        let manifest = hf_python(
            "rope.py",
            &[inp.to_str().unwrap(), outp.to_str().unwrap(), &contract],
        );
        eprintln!("[hf manifest] rope: {manifest}");
        let want = st_read(&outp, "y");

        let x_t = TensorOps::from_host(Dtype::F32, vec![tokens, heads * head_dim], &f32b(&x));
        let pos_t = TensorOps::from_host(Dtype::F32, vec![tokens], &f32b(&pos));

        // GPU 臂 vs HF(kernel = owl_rope_half_partial_f32;CPU face 不执行 Kernel 节点)
        if crate::testkit::gpu_enabled() {
            let mut gpu = crate::testkit::gpu_client().await;
            let rp2 = Rope::new(256, head_dim, rotary_dim, theta).expect("rope new");
            crate::interpreters::eval_load(&rp2, &mut gpu, &rp2.tables(), &Default::default())
                .await
                .expect("eval_load(gpu)");
            let gpu_out = harvest(
                &mut gpu,
                &rp2.forward_q(
                    &crate::module::ForwardCtx::minimal(tokens),
                    &x_t,
                    &pos_t,
                    tokens,
                    heads,
                ),
            )
            .await;
            assert_close(&gpu_out, &want, 1e-5, "rope-gpu");
            gpu.close().await.expect("server 关机");
        }

        owl_shared::file_loader::remove_file(&inp).ok();
        owl_shared::file_loader::remove_file(&outp).ok();
    }
}
#[cfg(test)]
mod f16_tests {
    use super::*;
    use crate::contract::DeviceClient as _;
    use crate::tensor::Dtype;
    use crate::testkit::{gpu_client, gpu_enabled};

    fn half_le(f: f32) -> [u8; 2] {
        half::f16::from_f32(f).to_le_bytes()
    }

    /// GPU:f16 rope(rotate-half partial)vs host f32(F3;OWL_TEST_DEVICE 门控)
    #[tokio::test]
    async fn gpu_rope_f16_matches_host() {
        if !gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        let (max_pos, hd, half, heads, tokens) = (64usize, 8usize, 4usize, 2usize, 3usize);
        // 表(host f32 生成 → f16 上载;与 Rope::new 同式)
        let cos: Vec<f32> = (0..max_pos)
            .flat_map(|p| {
                (0..half)
                    .map(move |i| (p as f32 * (10000f32).powf(-(2.0 * i as f32) / hd as f32)).cos())
            })
            .collect();
        let sin: Vec<f32> = (0..max_pos)
            .flat_map(|p| {
                (0..half)
                    .map(move |i| (p as f32 * (10000f32).powf(-(2.0 * i as f32) / hd as f32)).sin())
            })
            .collect();
        let x: Vec<f32> = (0..tokens * heads * hd)
            .map(|i| ((i as f32 * 0.29) - 2.0).sin())
            .collect();
        let pos = [1.0f32, 4.0f32, 9.0f32];

        let mut gpu = gpu_client().await;
        let sh = crate::contract::Shape::from;
        let dx = owl_iface::htod!(
            gpu,
            Dtype::F16,
            &sh(vec![tokens, heads, hd]),
            &x.iter().flat_map(|f| half_le(*f)).collect::<Vec<u8>>()
        )
        .await
        .expect("x");
        let dc = owl_iface::htod!(
            gpu,
            Dtype::F16,
            &sh(vec![max_pos, half]),
            &cos.iter().flat_map(|f| half_le(*f)).collect::<Vec<u8>>()
        )
        .await
        .expect("cos");
        let ds = owl_iface::htod!(
            gpu,
            Dtype::F16,
            &sh(vec![max_pos, half]),
            &sin.iter().flat_map(|f| half_le(*f)).collect::<Vec<u8>>()
        )
        .await
        .expect("sin");
        let dp = owl_iface::htod!(
            gpu,
            Dtype::F32,
            &sh(vec![1, tokens]),
            &crate::testkit::f32b(&pos)
        )
        .await
        .expect("pos");
        let (x_d, c_d, s_d, p_d) = (
            TensorOps::of_block(dx.id, Dtype::F16, vec![tokens, heads * hd]), // 契约 x r2(行视图)
            TensorOps::of_block(dc.id, Dtype::F16, vec![max_pos, half]),
            TensorOps::of_block(ds.id, Dtype::F16, vec![max_pos, half]),
            TensorOps::of_block(dp.id, Dtype::F32, vec![1, tokens]), // 契约 pos r2(生产槽 [1,T])
        );
        let decl = TensorOps::call(SemanticKernel::Rope)
            .aux(&[tokens])
            .arg(&x_d)
            .arg(&c_d)
            .arg(&s_d)
            .arg(&p_d)
            .arg_usize(heads)
            .arg_usize(hd)
            .arg_usize(half)
            .with_shape(Dtype::F16, vec![tokens, heads * hd]); // 契约 out r2
        let out = crate::interpreters::eval_ops(decl.step(), &mut gpu)
            .await
            .expect("eval");
        let mut buf = vec![0u8; tokens * heads * hd * 2];
        gpu.dtoh(&out, &mut buf).await.expect("dtoh");

        let mut max_diff = 0f32;
        for t in 0..tokens {
            let p = pos[t] as usize;
            for h in 0..heads {
                for i in 0..half {
                    let a = x[(t * heads + h) * hd + i];
                    let b = x[(t * heads + h) * hd + i + half];
                    let cf = cos[p * half + i];
                    let sf = sin[p * half + i];
                    let want0 = a * cf - b * sf;
                    let want1 = b * cf + a * sf;
                    let g0 = half::f16::from_le_bytes([
                        buf[((t * heads + h) * hd + i) * 2],
                        buf[((t * heads + h) * hd + i) * 2 + 1],
                    ])
                    .to_f32();
                    let g1 = half::f16::from_le_bytes([
                        buf[((t * heads + h) * hd + i + half) * 2],
                        buf[((t * heads + h) * hd + i + half) * 2 + 1],
                    ])
                    .to_f32();
                    max_diff = max_diff.max((g0 - want0).abs()).max((g1 - want1).abs());
                }
                // partial 直通维逐位
                for d in 2 * half..hd {
                    let g = half::f16::from_le_bytes([
                        buf[((t * heads + h) * hd + d) * 2],
                        buf[((t * heads + h) * hd + d) * 2 + 1],
                    ])
                    .to_f32();
                    assert_eq!(g, x[(t * heads + h) * hd + d], "直通维 [{t},{h},{d}]");
                }
            }
        }
        eprintln!("[rope f16] max_diff = {max_diff:.5}");
        assert!(max_diff < 2e-2, "旋转维容差 2e-2(f16 表量化),得 {max_diff}");
        gpu.close().await.expect("关机");
    }
}
