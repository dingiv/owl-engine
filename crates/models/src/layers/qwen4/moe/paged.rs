//! **Paged Experts 模型面**（2026-12-05）：
//! host store（pinned, UVA）→ K 槽表 → 设备端 LRU 落户 + 波次 → grouped FP8
//! GEMM → entry 原序 top-k 求和。
//!
//! 设计正本：`docs/arch/qwen4-paged-experts-设计.md`。
//!
//! # 形状与不变量
//!
//! - `experts` E ≤ 1024、`slots` K ∈ [top_k, 1024]；
//! - 单波（decode）要求 `tokens × top_k ≤ K`（调用方保证；本模块只做毒化门）；
//! - 多波（prefill）固定 `waves = ceil(E/K)`，空波 = 零搬页/零 GEMM；
//! - `merged [T·K, H]` 的每个 entry **恰好**被一个波写一次，最后按 entry
//!   原序（j = 0..K-1）一次求和 —— 加法序与全驻留 `combine_f16` 相同。
//!
//! # 依赖边（为什么有 `dep` 入参）
//!
//! 解释器按声明树拓扑执行；`CallDst` 只给"写同一块"的节点建立别名，**不**
//! 建立 WAR 边。这里的执行图有三条必须显式串起来的边：
//!
//! ```text
//! plan ──► copy ──► slot_ids ──► offsets/dispatch/gather ──► GEMM
//!   │        ^                                    │
//!   └────────┴──────── (plan_count)               ▼
//!        上一波 unpermute ───────────────► 下一波 copy（dep = merged，WAR）
//! ```
//!
//! 两个核各带一个**不解引用**的 `dep` 入参承担这些边（与 QSA 的 dep 同律）。

use crate::contract::Dtype;
use crate::layers::qwen4::moe::expert_gemm::{
    moe_expert_gemm, moe_expert_gemm_w4a16_map, moe_expert_gemm_w4a16_map_dst, moe_expert_gemv, no_row_map, no_src_row, F8_SCALE_BLOCK,
};
use crate::layers::qwen4::moe::{
    combine, dispatch, offsets, offsets_skip, silu_mul, ExpertBankTensors, MoeSpec,
};
use crate::ops::SemanticKernel;
use crate::TensorOps;

/// **prefill CPU share 的小 t 斜坡**（2026-12-26 调参，内部常量不暴露配置）：
/// chunk `t < 本值` 时，走 GPU staging ring 的冷专家名额按
/// `ceil(G_cap * t / 本值)` 缩放（至少 1），其余交 CPU 池；`t ≥ 本值` 保持
/// 配置最优的 `G_cap`（share=0.82 档 = 11，t=1312 图像主 chunk 实测最优）。
/// 调参依据：copy 成本 ∝ G、CPU 成本 ∝ t，按 t=1312 最优点线性斜坡取 1024；
/// 图像请求图前 t=64 hard_snap 小 chunk 的固定 copy 税（58ms）由此消除。
const PREFILL_CPU_SHARE_RAMP_TOKENS: usize = 1024;

/// prefill CPU share 单层实际留给 GPU ring 的冷专家名额。
fn prefill_ring_gpu_experts(t: usize, g_cap: usize) -> usize {
    if g_cap <= 1 || t == 0 {
        return g_cap;
    }
    (g_cap * t)
        .div_ceil(PREFILL_CPU_SHARE_RAMP_TOKENS)
        .clamp(1, g_cap)
}

/// Paged 档的几何事实（引擎配置面派生；不做默认猜测）。
#[derive(Clone, Debug, PartialEq)]
pub struct PagedSpec {
    /// routed experts（bank 的 E）
    pub experts: usize,
    /// 设备 bank 槽容量（每层；变槽档 > active_slots）
    pub slots: usize,
    /// 每层活跃槽预算（默认 = slots；变槽档总预算 = layers×active_slots）
    pub active_slots: usize,
    /// 权重格式（与检查点/槽 bank 一一对应）
    pub quant: PagedQuant,
    /// 槽驱逐策略（`[store.moe] evict`）。
    pub evict: EvictPolicy,
    /// **CPU+GPU 协同**（P2）：true ⇒ K=E 也不能把 host bank 别名到设备槽，
    /// CPU 腿必须持有独立 pinned host 权重。
    pub cpu_share: bool,
    /// 第二刀：prefill ring 槽数（0 = 关）。
    pub ring_slots: usize,
    /// turn 边界 decayed-LFU 重平衡（P1；默认关）。
    pub adaptive: AdaptiveCfg,
    /// **PCIe 车道份额**（0..256；`[store.moe] pcie_frac × 256`）。
    ///
    /// 有 CPU 桥时，每层 distinct miss 的**最后**这么多个交给 GPU 直接读 pinned
    /// host（零拷贝、不占槽），其余给 CPU 池 —— 两条车道并行（对标 Strata
    /// `--pcie-frac` / `pcie_num_of`）。0 = 全给 CPU（旧行为），256 = 全给 GPU。
    pub pcie_num: u32,
    /// **prefill CPU share**（2026-12-20；对标 Strata prefill CPU share）：
    /// ring.host_experts 的**尾部**这一比例的专家交 CPU 池（host bank 直读零
    /// PCIe），其余走 GPU ring 拷贝。0 = 关。
    pub prefill_share: f32,
    /// prefill CPU share 的 chunk 上限（token 数；超过走纯 ring 流式）。
    pub prefill_max_t: usize,
}

/// **turn 边界热集重平衡配置**（P1）。
///
/// `enabled = false` 时 turn 末不读 `res_expert`、不搬页；热度账仍由 plan
/// 核维护（host-mapped，零 D2H），只给运行时诊断探针使用。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdaptiveCfg {
    pub enabled: bool,
    /// 每层每 turn 最多换入几个 expert（P1 先按层限，避免一次搬太多）。
    /// `swaps_total > 0` 时退化成**每层次级上限**。
    pub swaps: usize,
    /// 每 turn 一次的热度衰减系数。
    pub decay: f32,
    /// hot > cold × (1 + min_gain) 才换。
    pub min_gain: f32,
    /// **自适应节奏（轮）**：>0 = 每 `every` 个 decode/verify 轮重排一次
    /// （对标 Strata `--adapt-every 2..4`，它的官方注释是 +8% 命中）；
    /// 0 = 旧行为（只在 turn 末）。
    ///
    /// 2026-12-19 实测背景：静态档在同一份热度表下逐次跑出来的覆盖率是
    /// 72~82%（K=64），而同一工况的理想 top-K 是 88% —— 路由随文本逐次漂移，
    /// 冻结档贴不住。turn 末一次（128 轮才一拍）等于没学。
    pub every: u32,
    /// **全局换入预算**（0 = 沿用每层 `swaps`）：一次重排总共最多换几个
    /// expert，按 heat 增益全局取前 N（Strata 默认 96；我们一次 swap =
    /// 1.5 MiB H2D ≈ 100 µs，所以要按收益排队而不是每层都搬）。
    pub swaps_total: usize,
}

impl Default for AdaptiveCfg {
    fn default() -> Self {
        Self {
            enabled: false,
            swaps: 4,
            decay: 0.7,
            min_gain: 1.5,
            every: 0,
            swaps_total: 0,
        }
    }
}

/// **MoE 分派臂**：由构造期的 `MoeSpec`/`PagedSpec`/`PagedQuant` 决定，
/// 不再在 forward 里用 `t`/`src_row.is_none()` 临时猜。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateUpArm {
    /// t=1：expert GEMV（AWQ 用 gsrc 版，省 gather）
    Gemv,
    /// t∈[2,16]：fused gate/up+SiLU（AWQ，A 行连续）
    Fused,
    /// t∈[2,16]：fused gate/up+SiLU + `src_row` gather（生产 AWQ g32 路径）
    FusedGsrc,
    /// 其它：gate GEMM + up GEMM + silu
    Separate,
}

/// **down 分派臂**。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DownArm {
    /// t=1：expert GEMV
    Gemv,
    /// t∈[2,16]：grouped W4A16 GEMM
    Gemm,
    /// t>16 且 A8 档：W4A8 grouped
    W4a8,
    /// 其它：原 grouped GEMM
    Grouped,
}

/// **构造期 MoE 分派表**（Qwen4 单卡档的真实形态由 `MoeSpec/PagedSpec` 唯一决定）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeDispatch {
    pub use_src_row: bool,
    pub gate_up_small: GateUpArm,
    pub gate_up_mid: GateUpArm,
    pub gate_up_large: GateUpArm,
    pub down_small: DownArm,
    pub down_mid: DownArm,
    pub down_large: DownArm,
}

impl MoeDispatch {
    /// 由构造期几何/量化自动生成；不做运行时试探。
    pub fn for_model(spec: &MoeSpec, paged: &PagedSpec) -> Self {
        // GGUF 档：一条 entry 一发 MMVQ（`expert_gguf_gemm`），不参与
        // AWQ/FP8 的融合/gather 分派 —— 表只用于日志与断言。
        if matches!(paged.quant, PagedQuant::Gguf(_)) {
            return Self {
                use_src_row: false,
                gate_up_small: GateUpArm::Separate,
                gate_up_mid: GateUpArm::Separate,
                gate_up_large: GateUpArm::Separate,
                down_small: DownArm::Grouped,
                down_mid: DownArm::Grouped,
                down_large: DownArm::Grouped,
            };
        }
        let awq = matches!(paged.quant, PagedQuant::AwqG32 | PagedQuant::AwqG32A8);
        let a8 = matches!(paged.quant, PagedQuant::AwqG32A8);
        let cols = spec.hidden;
        let rows = spec.intermediate;
        let groups = cols / 32;
        let fused_geom =
            cols.is_multiple_of(256) && groups.is_multiple_of(8) && rows.is_multiple_of(32) && cols > 0 && groups > 0;
        // W4A16 fused 核只吃 AWQ/BF16 scale；FP8 走分开的 FP8 GEMM。
        let gate_up_mid = if awq && fused_geom {
            GateUpArm::FusedGsrc
        } else {
            GateUpArm::Separate
        };
        Self {
            use_src_row: awq,
            gate_up_small: GateUpArm::Gemv,
            gate_up_mid,
            gate_up_large: GateUpArm::Separate,
            down_small: DownArm::Gemv,
            down_mid: DownArm::Gemm,
            down_large: if a8 { DownArm::W4a8 } else { DownArm::Grouped },
        }
    }

    pub fn gate_up(&self, t: usize) -> GateUpArm {
        if t <= 1 {
            self.gate_up_small
        } else if t <= 16 {
            self.gate_up_mid
        } else {
            self.gate_up_large
        }
    }

    pub fn down(&self, t: usize) -> DownArm {
        if t <= 1 {
            self.down_small
        } else if t <= 16 {
            self.down_mid
        } else {
            self.down_large
        }
    }
}

impl std::fmt::Display for MoeDispatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "src_row={} | gate/up: m1={:?} m2..16={:?} m>16={:?} | down: m1={:?} m2..16={:?} m>16={:?}",
            self.use_src_row,
            self.gate_up_small,
            self.gate_up_mid,
            self.gate_up_large,
            self.down_small,
            self.down_mid,
            self.down_large
        )
    }
}

/// 槽驱逐策略（与 `[store.moe] evict` 一一对应）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvictPolicy {
    /// 纯 LRU（lastuse 最小者先走）。
    Lru,
    /// 频率优先：受害者 = `(hits 最小, lastuse 最小)`；hits 每 1024 步减半。
    Lfu,
    /// 静态 decode 热集：miss 不驱逐/不搬页，交 CPU。
    Static,
    /// **host-direct**：miss 不驱逐/不搬页，GPU 直接读 E 行 host bank。
    Host,
}

/// Paged 权重格式。
///
/// - `Fp8`：官方 Qwen4 block-FP8 expert（128×128 scale）；
/// - `AwqG32`：AWQ-INT4 / compressed-tensors pack-quantized（g32 非对称，
///   int4 nibble + BF16 scale + int4-packed zero point）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PagedQuant {
    Fp8,
    /// AWQ-INT4 g32 × **f16 激活**（W4A16；旧档，逐位基线）
    AwqG32,
    /// AWQ-INT4 g32 × **per-token int8 激活**（W4A8；prefill 走 int8 张量核，
    /// decode 仍回 W4A16 GEMV —— 权重带宽形态上 int8 激活无收益）
    AwqG32A8,
    /// **GGUF 块字节**（2026-12-13，Qwen4 GGUF 点火）：权重 = 槽内整块
    /// GGUF 块字节（零解量化驻留），GEMM = `gguf.expert_gemm`（槽间接 MMVQ）。
    /// 三投影各自带型（Qwen4 实测 gate/up = IQ4_XS、down = Q4_K）。
    Gguf(GgufExpertTys),
}

/// GGUF 专家三投影的块型（逐投影可异型；同槽序与 `PagedSlot::Gguf` 一致）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GgufExpertTys {
    pub gate: crate::formats::gguf::GgmlTy,
    pub up: crate::formats::gguf::GgmlTy,
    pub down: crate::formats::gguf::GgmlTy,
}

impl GgufExpertTys {
    /// 单型档（三投影同型；RTN/AWQ 式档位的缺省）
    pub fn uniform(ty: crate::formats::gguf::GgmlTy) -> Self {
        Self {
            gate: ty,
            up: ty,
            down: ty,
        }
    }
    /// 单投影的整槽字节数（`rows` = 该投影的输出行数，`k` = 内维）
    pub fn slot_bytes(&self, which: usize, rows: usize, k: usize) -> usize {
        let ty = match which {
            0 => self.gate,
            1 => self.up,
            _ => self.down,
        };
        let (be, bb) = ty.block();
        assert!(k.is_multiple_of(be), "GGUF 专家: k {k} 非块宽 {be} 整倍");
        rows * (k / be * bb)
    }
}

impl PagedQuant {
    pub fn label(self) -> &'static str {
        match self {
            Self::Fp8 => "fp8-block128",
            Self::AwqG32 => "awq-g32-asym",
            Self::AwqG32A8 => "awq-g32-asym-a8",
            Self::Gguf(t) => match (t.gate == t.up, t.gate == t.down) {
                (true, true) => "gguf-block",
                (true, false) => "gguf-block(g/u=同型,d=异型)",
                (false, _) => "gguf-block(三投影各异型)",
            },
        }
    }
}

impl PagedSpec {
    pub fn new(experts: usize, slots: usize) -> Result<Self, String> {
        Self::new_with_quant(experts, slots, PagedQuant::Fp8)
    }

    /// **CPU+GPU 协同**（P2；必须配 eager/graph=false 与更少 GPU 槽）。
    #[must_use]
    pub fn with_cpu_share(mut self, on: bool) -> Self {
        self.cpu_share = on;
        self
    }

    /// 第二刀：prefill ring 槽数（0 = 关）。
    #[must_use]
    pub fn with_ring_slots(mut self, slots: usize) -> Self {
        self.ring_slots = slots.min(self.slots);
        self
    }

    /// `[store.moe] pcie_frac × 256`（0..256）：miss 的 PCIe 车道份额。
    #[must_use]
    pub fn with_pcie_num(mut self, n: u32) -> Self {
        self.pcie_num = n.min(256);
        self
    }

    /// **turn 边界 decayed-LFU 重平衡**（P1）。
    #[must_use]
    pub fn with_adaptive(mut self, cfg: AdaptiveCfg) -> Self {
        self.adaptive = cfg;
        self
    }

    /// **prefill CPU share**：`share` = ring.host_experts 尾部交 CPU 的比例
    /// （0 = 关），`max_t` = 生效的 chunk 上限（token）。
    #[must_use]
    pub fn with_prefill_share(mut self, share: f32, max_t: usize) -> Self {
        self.prefill_share = if share.is_finite() {
            share.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.prefill_max_t = max_t;
        self
    }

    /// **AWQ-INT4 档**（g32 非对称；槽 bank 是 nibble + scale + zp 三件套）。
    pub fn new_awq(experts: usize, slots: usize) -> Result<Self, String> {
        Self::new_with_quant(experts, slots, PagedQuant::AwqG32)
    }

    pub fn new_with_quant(experts: usize, slots: usize, quant: PagedQuant) -> Result<Self, String> {
        if experts == 0 || experts > 1024 {
            return Err(format!("PagedSpec: experts {experts} 必须在 [1,1024]"));
        }
        if slots == 0 || slots > 1024 {
            return Err(format!("PagedSpec: slots {slots} 必须在 [1,1024]"));
        }
        if slots > experts {
            return Err(format!(
                "PagedSpec: slots {slots} > experts {experts}（槽多于 expert 没有意义）"
            ));
        }
        if matches!(quant, PagedQuant::Gguf(_)) && slots != experts {
            return Err(format!(
                "PagedSpec: GGUF 档目前只接 **K=E 全驻留**（得 slots {slots} < experts {experts}）\
                 —— 搬页核（MoePagedCopyGguf）尚未移植,请先把 slots 设为 {experts}"
            ));
        }
        Ok(Self {
            experts,
            slots,
            active_slots: slots,
            quant,
            evict: EvictPolicy::Lru,
            cpu_share: false,
            ring_slots: 0,
            adaptive: AdaptiveCfg::default(),
            pcie_num: 0,
            prefill_share: 0.0,
            prefill_max_t: 0,
        })
    }

    /// prefill 的固定波数（静态形状；与路由数据无关）。
    pub fn waves(&self) -> usize {
        self.experts.div_ceil(self.slots)
    }

    /// 设置驱逐策略（默认 LRU）。
    pub fn with_evict(mut self, evict: EvictPolicy) -> Self {
        self.evict = evict;
        self
    }

    /// **设置可变活跃预算的 bank 容量**（总活跃槽仍按 `active_slots` 计）。
    pub fn with_capacity(mut self, cap: usize) -> Result<Self, String> {
        if cap < self.active_slots || cap > self.experts {
            return Err(format!(
                "PagedSpec::with_capacity: cap {cap} 必须在 [active_slots {}, experts {}]",
                self.active_slots, self.experts
            ));
        }
        if matches!(self.quant, PagedQuant::Gguf(_)) && cap != self.active_slots {
            return Err("PagedSpec::with_capacity: GGUF 档不支持变槽".into());
        }
        self.slots = cap;
        Ok(self)
    }

    /// 是否启用全局可变槽预算（容量大于每层活跃预算）。
    pub fn variable_slots(&self) -> bool {
        self.slots > self.active_slots
    }

    /// **全驻留**：活跃槽数 = expert 数 ⇒ 不搬页、不需要 plan/copy。
    pub fn all_resident(&self) -> bool {
        self.active_slots == self.experts
    }
}

/// host store 的六段（FP8；pinned host-mapped 块，UVA 设备别名直读）。
#[derive(Clone)]
pub struct PagedHostBank {
    pub gate: TensorOps,
    pub up: TensorOps,
    pub down: TensorOps,
    pub gate_scale: TensorOps,
    pub up_scale: TensorOps,
    pub down_scale: TensorOps,
}

/// host store 的九段（AWQ-INT4）；尺寸见 `engine::mem::expert_pool`。
#[derive(Clone)]
pub struct AwqHostBank {
    /// `[E·rows, cols/2]` U8 nibble
    pub gate: TensorOps,
    pub up: TensorOps,
    pub down: TensorOps,
    /// `[E·rows, cols/32]` BF16
    pub gate_scale: TensorOps,
    pub up_scale: TensorOps,
    pub down_scale: TensorOps,
    /// `[E·ceil(rows/8), cols/32]` U32（沿 out 压 8 个 int4）
    pub gate_zp: TensorOps,
    pub up_zp: TensorOps,
    pub down_zp: TensorOps,
    /// **CPU 可读视图**（P0；`None` = 该档不提供 CPU 腿，例如 K=E 全驻留
    /// 把 host bank 别名到了设备槽）。构造点 = `build_awq`。
    pub cpu: Option<crate::layers::qwen4::moe::paged_cpu::AwqHostPtrs>,
}

impl AwqHostBank {
    /// **E 槽 host bank 视图**：host 九段本身就是 `[E·rows,...]`，直接当
    /// `slots=E` 的 bank 用；行号 = expert id。host-direct decode 读它。
    pub fn as_bank(&self) -> AwqBankTensors {
        AwqBankTensors {
            gate: self.gate.clone(),
            up: self.up.clone(),
            down: self.down.clone(),
            gate_scale: self.gate_scale.clone(),
            up_scale: self.up_scale.clone(),
            down_scale: self.down_scale.clone(),
            gate_zp: self.gate_zp.clone(),
            up_zp: self.up_zp.clone(),
            down_zp: self.down_zp.clone(),
        }
    }
}

/// host store 的两种格式。
#[derive(Clone)]
#[allow(clippy::large_enum_variant)]
pub enum PagedHost {
    Fp8(PagedHostBank),
    Awq(AwqHostBank),
    Gguf(GgufHostBank),
}

impl PagedHost {
    pub fn quant(&self) -> PagedQuant {
        match self {
            Self::Fp8(_) => PagedQuant::Fp8,
            Self::Awq(_) => PagedQuant::AwqG32,
            // ⚠️ 型在 `PagedSpec.quant` 里（host 不需要再带一份）。这里返回的
            // Q4_K 只是**占位**：唯一消费者是 host/slot 格式不配对的报错串；
            // 别拿它做选核/分派（真型见 `PagedSpec.quant`，Qwen4 是 IQ4_XS/Q4_K、
            // MTP 块是 Q5_K）。
            Self::Gguf(_) => {
                PagedQuant::Gguf(GgufExpertTys::uniform(crate::formats::gguf::GgmlTy::Q4K))
            }
        }
    }
}

/// **一步一层的诊断统计**（host-mapped：GPU 直接写、host 直接读，**不 dtoh 不同步**）。
///
/// `words` = `[n_miss, rows_miss, (n,rows)×{≤8,≤16,≤26,≤64}]`（16 个字）
/// → `[16, 16+E)` = 专家路由行数累积 → 换页事件环（见 [`PagedStat::host_words`]）。
/// 用途只有一件：量「miss 专家的行数分布」—— CPU 腿（P1）的盈亏平衡是 26 行，
/// 而 miss 集是最冷的那几个专家，分布不能拿全体均值代替。
#[derive(Clone)]
pub struct PagedStat {
    /// U32 [host_words(E)]（host-mapped 块）：前 16 字 = miss 分布快照，
    /// 之后 E 字 = **专家路由行数累积**（热度直方图），尾部 = 换页事件环。
    /// 生产档 plan 核写的是 `dev`（设备显存），此处保留作 host 镜像/测试夹具。
    pub tensor: TensorOps,
    /// **设备侧同布局块**（生产档 Some）：plan 核写它（避免每层 48 次
    /// host-mapped 写穿 PCIe，~8µs/层）；adaptive 轮边界 D2H 后再灌回 `host`
    /// 镜像（`rebalance_expert_cache`）。测试夹具 None ⇒ plan 写 host tensor。
    pub dev: Option<TensorOps>,
    /// 该块的锁页 host 地址（同 `host_words(E)` 个字；0 = 无 host 块，测试夹具）
    pub host: usize,
    /// 本层专家数（`E`；直方图长度）
    pub experts: usize,
}

/// 换页事件环的记录步长（u32 字）。
///
/// **布局单一产地**：host 把这个步长与容量写进 `stat` 块头部（[`PagedStat::init_ring`]），
/// 内核按 host 声明的布局写（`cu/elems/moe_paged.cu::owl_paged_evict_write`）
/// —— 两侧不各写一份常量，避免"内核改 5 字、host 按 4 字读"这类静默错位。
/// 内核固定写 5 个字 ⇒ 步长必须 ≥ 5（下面的编译期断言把它定死）。
pub const MOE_EVICT_STRIDE: usize = 5;
/// 换页事件环容量（条/层）：40 层 × 64 × 5 字 ≈ 51 KB（host-mapped，零 D2H）。
/// 满则覆盖最老 —— 记账由审计账（`owl_store::moe_audit`）按累计条数做，缺口显式计数。
pub const MOE_EVICT_CAP: usize = 64;
const _: () = assert!(
    MOE_EVICT_STRIDE >= 5,
    "内核写 5 字（step/in/out/out_lastuse/kind）"
);

/// 换页事件种类（内核写入的 `kind` 字）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeEvictKind {
    /// 空闲槽改嫁：旧主本步未被路由（不是"顶掉热的"）。
    FreeSlot,
    /// 单波 LRU 选的受害槽。
    Lru,
    /// 多波覆盖的受害槽（按 `(hits, lastuse)` 从冷到热选）。
    Wave,
    /// 内核写了 host 不认识的 `kind` 字（两侧布局脱钩）：**保留原值**，不静默归并。
    Unknown(u32),
}

impl MoeEvictKind {
    /// 内核 `kind` 字 → 枚举（未知字**保留**，由审计账计成异常）。
    pub fn from_word(w: u32) -> Self {
        match w {
            0 => Self::FreeSlot,
            1 => Self::Lru,
            2 => Self::Wave,
            other => Self::Unknown(other),
        }
    }
}

/// 环里的一条换页事件（**已解出的布局**；内核原文是 5 个 u32）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeEvictRecord {
    /// 层内步号（内核 `ns`；prefill 每 chunk 一步）。
    pub step: u32,
    /// 换进来的专家。
    pub in_expert: u32,
    /// 被顶出去的专家。
    pub out_expert: u32,
    /// 被顶者最后一次被用到的步号（LRU 判据的现场值）。
    pub out_lastuse: u32,
    pub kind: MoeEvictKind,
}

impl PagedStat {
    /// host 块总字数：16 字 P0 + E 字热度 + 3 字环头 + `CAP × STRIDE` 条记录。
    pub fn host_words(experts: usize) -> usize {
        16 + experts + 3 + MOE_EVICT_CAP * MOE_EVICT_STRIDE
    }

    /// host 块字节数（`host_alloc` 用）。
    pub fn host_bytes(experts: usize) -> usize {
        Self::host_words(experts) * 4
    }

    /// **分配后必须调一次**：把环头（容量 + 步长）写进去，游标清零。
    ///
    /// 为什么必须显式写：`host_alloc` 不保证清零，而内核对 `cap`/`stride`
    /// **不做校验**（它只认 host 声明的布局）⇒ 忘了这一步 = 内核拿垃圾当容量。
    pub fn init_ring(host: usize, experts: usize) {
        if host == 0 {
            // 测试夹具（无 host 块）或非 UVA 后端：环不启用（内核见 cap=0 整段跳过）。
            return;
        }
        // 结构上不可失败：`host` 来自 `host_alloc(Self::host_bytes(experts))` 的锁页别名，
        // 字数 = `16 + experts + 3 + …` ⇒ 下面三个字必在块内。
        let p = host as *mut u32;
        unsafe {
            let base = p.add(16 + experts);
            base.add(0).write_volatile(0); // 累计事件条数（环游标）
            base.add(1).write_volatile(MOE_EVICT_CAP as u32); // 容量
            base.add(2).write_volatile(MOE_EVICT_STRIDE as u32); // 记录步长
        }
    }

    /// 本块的全部字（**内容随 GPU 写入而变，只读快照**）。
    ///
    /// 无 host 块（`host == 0`，测试夹具）⇒ 空片；调用方必须容忍这一点。
    fn words(&self) -> &[u32] {
        if self.host == 0 {
            return &[];
        }
        // 结构上不可失败：`host` 由 `host_alloc(Self::host_bytes(experts))` 分配，
        // 长度与 `host_words(experts)` 一致（这两个数在分配点同源）。
        unsafe {
            std::slice::from_raw_parts(self.host as *const u32, Self::host_words(self.experts))
        }
    }

    /// 本步 miss 分布快照（前 16 字；内核 `owl_paged_stat_write` 写）。
    pub fn miss_words(&self) -> &[u32] {
        let w = self.words();
        &w[..w.len().min(16)]
    }

    /// 专家路由行数累积（热度直方图，长度 E）。
    ///
    /// **K=E 全驻留档恒 0**：只有 plan 核（`owl_moe_paged_plan_f32`）累加它，
    /// 而全驻留档不下发 plan（`attach_paged` 已在 boot 期出声）。
    pub fn hotspots(&self) -> &[u32] {
        let w = self.words();
        if w.len() < 16 + self.experts {
            return &[];
        }
        &w[16..16 + self.experts]
    }

    /// 环头：`(累计事件条数, 容量)`（无 host 块 ⇒ `(0, 0)`）。
    pub fn evict_head(&self) -> (u32, u32) {
        let w = self.words();
        if w.len() < 16 + self.experts + 3 {
            return (0, 0);
        }
        let base = 16 + self.experts;
        (w[base], w[base + 1])
    }

    /// 累计换页事件条数（单调；0 = 一事件都没发生过或环未启用）。
    pub fn evict_total(&self) -> u32 {
        self.evict_head().0
    }

    /// 环内记录（**最老 → 最新**；无 host 块 / 未启用 ⇒ 空）。
    ///
    /// 未知 `kind` 字**不丢、不静默归并**：解成 [`MoeEvictKind::Unknown`]。
    pub fn evict_records(&self) -> Vec<MoeEvictRecord> {
        let w = self.words();
        let base = 16 + self.experts;
        if w.len() < base + 3 {
            return Vec::new();
        }
        let total = w[base];
        let cap = w[base + 1] as usize;
        let stride = w[base + 2] as usize;
        if cap == 0 || stride < MOE_EVICT_STRIDE || w.len() < base + 3 + cap * stride {
            return Vec::new();
        }
        let n = (total as usize).min(cap);
        let mut out = Vec::with_capacity(n);
        // 游标 = total % cap ⇒ 最老的有效条 = (total − n) % cap。
        for j in 0..n {
            let i = (total as usize - n + j) % cap;
            let r = &w[base + 3 + i * stride..][..MOE_EVICT_STRIDE];
            out.push(MoeEvictRecord {
                step: r[0],
                in_expert: r[1],
                out_expert: r[2],
                out_lastuse: r[3],
                kind: MoeEvictKind::from_word(r[4]),
            });
        }
        out
    }
}
/// 每层的槽表与驻留状态（设备；engine 分配并初始化）。
#[derive(Clone)]
pub struct PagedState {
    /// `[E]` U32：resident 槽号或 `0xFFFF_FFFF`
    pub res_slot: TensorOps,
    /// `[K]` U32：槽 → expert（驱逐反查）
    pub res_expert: TensorOps,
    /// `[K]` U32：LRU 时间戳
    pub lastuse: TensorOps,
    /// `[1]` U32：层内步号
    pub step: TensorOps,
    /// `[E]` U32：本步波号（未路由 = 0xFFFF_FFFF）
    pub waves: TensorOps,
    /// `[E]` U32：本步 expert → 槽
    pub step_slot: TensorOps,
    /// `[2K]` U32：单波 miss 表（expert, slot）
    pub plan: TensorOps,
    /// `[1]` U32：miss 数
    pub plan_count: TensorOps,
    /// `[E]` U32：路由命中计数（LFU 用；每 1024 步减半）
    pub hits: TensorOps,
    /// `[E]` U32：**本步需搬页**（1）/ 驻留命中（0）。
    ///
    /// 刀 B 第二步（2026-12-06）的唯一新增状态：多波档的 `copy` 按它跳过命中
    /// 专家 ⇒ 每层每 chunk 只搬 `E−K` 个，而不是 `E` 个。
    pub page: TensorOps,
    /// P0 诊断统计（host-mapped；每层一份）
    pub stat: PagedStat,
}

/// 整模的 Paged Experts 运行时（装载器构建，模型 attach）。
#[derive(Clone)]
pub struct PagedRuntime {
    pub spec: PagedSpec,
    /// 每层一份（与 decoder 层同序）。
    pub layers: Vec<PagedExpertLayer>,
    /// **实测**显存字节（= Σ 每层每投影槽 bank 的字节；构建期累加，非估算）。
    pub device_bytes: usize,
    /// **实测** host 字节（K=E 档 = 0：host 字段只是设备槽的别名，没有第二份副本）。
    pub host_bytes: usize,
    /// 每层**槽 → 专家**的初始放置（`admit` 用；K=E 档 = `0..K`）。
    pub placement: Vec<Vec<u32>>,
    /// **graph 内 CPU-miss 协同**（None = 纯 GPU；每层桥从 `layers[i].cpu_bridge` 取）。
    pub cpu_bridge: Option<std::sync::Arc<crate::layers::qwen4::moe::cpu_bridge::CpuBridgeRuntime>>,
}

/// 层间分布统计：(n_miss, rows_miss, [(th, n_le, rows_le); 4])。
type PagedStatTotals = (usize, usize, [(usize, usize, usize); 4]);

impl PagedRuntime {
    /// **读一步的分布统计**（P0 诊断；纯 host 读，不 dtoh、不同步）。
    ///
    /// 每层的 `stat.host` 是锁页 host 别名，GPU 直接写（`plan` 内），
    /// 这里读到的可能是**上一步**的值（异步写）—— 作为分布统计足够，
    /// 且代价为零。
    ///
    /// 返回 `(n_miss, rows_miss, [(th, n_le, rows_le); 4])` 的层间合计。
    pub fn read_stat(&self) -> Option<PagedStatTotals> {
        if self.layers.is_empty() {
            return None;
        }
        const TH: [usize; 4] = [8, 16, 26, 64];
        let mut n_miss = 0usize;
        let mut rows_miss = 0usize;
        let mut per = [(0usize, 0usize, 0usize); 4];
        for (i, l) in self.layers.iter().enumerate() {
            let st = &l.state.stat;
            // 结构上不可失败：`host` 是 `host_alloc(64)` 的锁页别名，
            // 16 个 u32 在该段内（构造点 `expert_pool::build_paged_state`）。
            let words: [u32; 16] = unsafe {
                let p = st.host as *const u32;
                std::ptr::read_volatile(&*(p as *const [u32; 16]))
            };
            // 未写过 = 全 0（host 段初值），跳过
            if words.iter().all(|w| *w == 0) {
                continue;
            }
            n_miss += words[0] as usize;
            rows_miss += words[1] as usize;
            for (k, th) in TH.iter().enumerate() {
                let _ = th;
                per[k].0 += words[2 + 2 * k] as usize;
                per[k].1 += words[3 + 2 * k] as usize;
            }
            let _ = i;
        }
        if n_miss == 0 && rows_miss == 0 {
            return None;
        }
        let per = [
            (TH[0], per[0].0, per[0].1),
            (TH[1], per[1].0, per[1].1),
            (TH[2], per[2].0, per[2].1),
            (TH[3], per[3].0, per[3].1),
        ];
        Some((n_miss, rows_miss, per))
    }

    /// **每层每专家的路由行数累积**（热度直方图；纯 host 读，零 dtoh）。
    ///
    /// 数据源 = `plan` 核在 `stat[16 + x]` 上的累加（跨步只增不清）。
    /// 只供运行时诊断与自适应换槽，不做任何文件落盘。
    /// 单层命中账（`(hits, misses)`）。
    pub fn read_hit_counts_layer(&self, l: usize) -> Option<(u64, u64)> {
        let lay = self.layers.get(l)?;
        // SAFETY: `stat` 是 host_alloc((16+E)*4) 的锁页别名；前 16 字常驻。
        let w: &[u32] =
            unsafe { std::slice::from_raw_parts(lay.state.stat.host as *const u32, 16) };
        (w[14] as u64 + w[15] as u64 > 0).then_some((w[14] as u64, w[15] as u64))
    }

    /// **命中账**（`stat[14]` = resident 命中、`stat[15]` = miss，累计；零 D2H）。
    /// 返回 `(hits, misses)`，两者都为 0 时 `None`。
    pub fn read_hit_counts(&self) -> Option<(u64, u64)> {
        let mut hit = 0u64;
        let mut miss = 0u64;
        for l in &self.layers {
            // SAFETY: `stat` 是 host_alloc((16+E)*4) 的锁页别名（构造点
            // `expert_pool::build_paged_state`），前 16 字常驻。
            let w: &[u32] =
                unsafe { std::slice::from_raw_parts(l.state.stat.host as *const u32, 16) };
            hit += w[14] as u64;
            miss += w[15] as u64;
        }
        (hit + miss > 0).then_some((hit, miss))
    }

    pub fn read_hist(&self) -> Option<Vec<Vec<u32>>> {
        if self.layers.is_empty() {
            return None;
        }
        let mut out: Vec<Vec<u32>> = Vec::with_capacity(self.layers.len());
        let mut any = false;
        for l in &self.layers {
            let st = &l.state.stat;
            let e = st.experts;
            // 结构上不可失败：`host` 是 `host_alloc((16+E)*4)` 的锁页别名，
            // 本层恰好写满 `16 + E` 个字（构造点 `expert_pool::build_paged_state`）。
            let words: Vec<u32> = unsafe {
                let p = st.host as *const u32;
                std::slice::from_raw_parts(p, 16 + e).to_vec()
            };
            let hist = words[16..16 + e].to_vec();
            any |= hist.iter().any(|&x| x != 0);
            out.push(hist);
        }
        any.then_some(out)
    }
}

/// **一次 host 侧的 expert 换入决策**（P1；纯函数，零 I/O）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertSwap {
    /// 换入的 expert（当前不在 resident）。
    pub hot: u32,
    /// 换出的 resident 槽号。
    pub slot: u32,
    /// 被换出的 expert（诊断用）。
    pub cold: u32,
}

/// **按 decayed heat 选 hot-missing / cold-resident 配对**（P1）。
///
/// 纪律：
/// - 目标驻留集 = 长期热度 top-K；只有不在目标集里的 resident 才可被驱逐，
///   只有目标集里的 missing 才值得换入；两者一旦相同就 0 swap（稳态不再换）。
/// - 只换 `heat[hot] > heat[cold] × (1 + min_gain)` 且超过小绝对收益地板的对；
/// - 新换入的 hot 在 protect_rounds 内不被换出；换出的 cold 在 cooldown_rounds
///   内不立刻回换（抑制边界/噪声抖动）；
/// - `swaps` 是每层上限；按 heat 降序贪心，victim 按 `(heat, lastuse, slot)`
///   升序；同值用 id/槽号定序，保证可复现；
/// - 不修改入参；调用方负责搬页与更新 `res_slot/res_expert`。
#[allow(clippy::too_many_arguments)]
pub fn select_swaps(
    heat: &[f32],
    res_expert: &[u32],
    lastuse: &[u32],
    last_move: &[u32],
    round: u32,
    protect_rounds: u32,
    cooldown_rounds: u32,
    swaps: usize,
    min_gain: f32,
) -> Vec<ExpertSwap> {
    if swaps == 0 || heat.is_empty() || res_expert.is_empty() {
        return Vec::new();
    }
    let e = heat.len();
    let k = res_expert.len();
    let mut resident = vec![false; e];
    for &x in res_expert {
        if (x as usize) < e {
            resident[x as usize] = true;
        }
    }
    // 目标驻留集 = 长期热度 top-K；只有不在目标集里的 resident 才可被驱逐，
    // 只有目标集里的 missing 才值得换入；一旦相同就 0 swap。
    let mut order: Vec<u32> = (0..e as u32)
        .filter(|&x| heat[x as usize].is_finite())
        .collect();
    order.sort_by(|&a, &b| {
        heat[b as usize]
            .partial_cmp(&heat[a as usize])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    let target_n = k.min(order.len());
    let mut in_target = vec![false; e];
    for &x in &order[..target_n] {
        in_target[x as usize] = true;
    }
    let recent = |x: u32, win: u32| -> bool {
        let lm = last_move.get(x as usize).copied().unwrap_or(0);
        lm != 0 && win > 0 && round.saturating_sub(lm) < win
    };
    let missing: Vec<u32> = order
        .iter()
        .copied()
        .filter(|&x| {
            !resident[x as usize]
                && in_target[x as usize]
                && heat[x as usize] > 0.0
                && !recent(x, cooldown_rounds)
        })
        .collect();
    // victim 只从「目标集之外 + 已过保护期」的 resident 里选；新换入的 hot
    // expert 在 protect_rounds 内钉住，不会被热度噪声立刻换出。
    let mut victims: Vec<u32> = (0..k as u32)
        .filter(|&s| {
            let x = res_expert[s as usize];
            (x as usize) < e && !in_target[x as usize] && !recent(x, protect_rounds)
        })
        .collect();
    victims.sort_by(|&a, &b| {
        let ha = heat[res_expert[a as usize] as usize];
        let hb = heat[res_expert[b as usize] as usize];
        ha.partial_cmp(&hb)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(lastuse[a as usize].cmp(&lastuse[b as usize]))
            .then(a.cmp(&b))
    });
    let mut out = Vec::with_capacity(swaps.min(missing.len()).min(victims.len()));
    let gain_req = min_gain.max(0.0);
    let mean_heat = if e > 0 {
        heat.iter().filter(|x| x.is_finite()).copied().sum::<f32>() / e as f32
    } else {
        0.0
    };
    let min_abs = 0.25 * gain_req * mean_heat;
    for (hot, &slot) in missing.iter().zip(victims.iter()) {
        if out.len() >= swaps {
            break;
        }
        let h = heat[*hot as usize];
        let cold = res_expert[slot as usize];
        let c = heat[cold as usize];
        if h > 0.0 && h > c * (1.0 + gain_req) && (h - c) > min_abs {
            out.push(ExpertSwap {
                hot: *hot,
                slot,
                cold,
            });
        }
    }
    out
}

/// **graph 内等待 host-mapped U32 flag**（CPU 协同地基）。
/// `flag` 必须是 host_alloc 的 U32[1]；CPU 写 >= target 后图内自旋解开。
pub fn wait_flag(flag: &TensorOps, target: u32, max_spins: usize) -> TensorOps {
    TensorOps::call(SemanticKernel::MoeWaitFlagU32)
        .arg(flag)
        .arg_i32(target as i32)
        .arg_i32(max_spins as i32)
        .with_shape(Dtype::U32, vec![1])
}

/// **graph 内发布 CPU-miss 请求**：masked route（设备） + host 数组 + req++。
///
/// `bridge` 的 host 段必须已由 loader `host_alloc` 并清零。输出
/// `[2·entries]` F32 =（masked weights ‖ masked ids）；CPU entry 的权重/id
/// 均置 0，GPU 只跑 resident hit。
#[allow(clippy::too_many_arguments)]
pub fn cpu_publish(
    bridge: &crate::layers::qwen4::moe::cpu_bridge::CpuBridgeLayer,
    weights: &TensorOps,
    ids: &TensorOps,
    page: &TensorOps,
    res_slot: &TensorOps,
    res_expert: &TensorOps,
    slots: usize,
    dep: &TensorOps,
    x16: &TensorOps,
    t: usize,
    k: usize,
    h: usize,
    entries: usize,
    static_mask: bool,
) -> TensorOps {
    let masked = TensorOps::uninit(Dtype::F32, vec![2 * entries]);
    TensorOps::call_dst(&masked, SemanticKernel::MoeCpuPublish)
        .arg(ids)
        .arg(weights)
        .arg(page)
        .arg(res_slot)
        .arg(res_expert)
        .arg_i32(slots as i32)
        .arg(dep)
        .arg(x16)
        .arg(&bridge.expert)
        .arg(&bridge.row)
        .arg(&bridge.weight)
        .arg(&bridge.x)
        .arg(&bridge.n)
        .arg(&bridge.req)
        .arg_i32(entries as i32)
        .arg_i32(k as i32)
        .arg_i32(t as i32)
        .arg_i32(h as i32)
        .arg_i32(bridge.gpu_experts as i32)
        .arg_i32(bridge.ptrs.experts as i32)
        .arg_i32(bridge.max_cpu as i32)
        .arg_i32(if static_mask { 1 } else { 0 })
        .arg(&bridge.row_dev)
        .arg(&bridge.weight_dev)
        .with_shape(Dtype::F32, vec![2 * entries])
}

/// **静态桥单波三合一前端**（2026-12-22）：plan + cpu_publish + slot_ids。
///
/// 条件由调用方保证：`evict=static`、`pcie_num==0`、`entries≤slots`、
/// `entries≤256`、`max_cpu==0`、quant ∈ {AwqG32, AwqG32A8}（`entries ≤` 桥容量
/// 由 bridge filter 保证）。返回 primary 输出 `out_ids`（[entries] F32）；
/// `masked` / `out_w` / `off` 是预分配 inout 块，由本核写入。
#[allow(clippy::too_many_arguments)]
pub fn paged_bridge_front(
    bridge: &crate::layers::qwen4::moe::cpu_bridge::CpuBridgeLayer,
    layer: &PagedExpertLayer,
    paged: &PagedSpec,
    ids: &TensorOps,
    weights: &TensorOps,
    x16: &TensorOps,
    masked: &TensorOps,
    out_w: &TensorOps,
    off: &TensorOps,
    t: usize,
    entries: usize,
    topk: usize,
    h: usize,
) -> TensorOps {
    let st = &layer.state;
    TensorOps::call(SemanticKernel::MoePagedBridgeFrontF32)
        .arg(ids)
        .arg(weights)
        .arg(&st.res_slot)
        .arg(&st.res_expert)
        .arg(&st.lastuse)
        .arg(&st.step)
        .arg(&st.waves)
        .arg(&st.step_slot)
        .arg(&st.plan_count)
        .arg(&st.page)
        .arg(st.stat.dev.as_ref().unwrap_or(&st.stat.tensor))
        .arg(x16)
        .arg(masked)
        .arg(out_w)
        .arg(off)
        .arg(&bridge.expert)
        .arg(&bridge.row)
        .arg(&bridge.weight)
        .arg(&bridge.x)
        .arg(&bridge.n)
        .arg(&bridge.req)
        .arg(&bridge.row_dev)
        .arg(&bridge.weight_dev)
        .arg_i32(entries as i32)
        .arg_i32(paged.experts as i32)
        .arg_i32(paged.slots as i32)
        .arg_i32(topk as i32)
        .arg_i32(t as i32)
        .arg_i32(h as i32)
        .with_shape(Dtype::F32, vec![entries])
}

/// **graph 内等 CPU 完成**；`dep` = 已算完的 GPU hit 输出（只建边，不读）。
/// 返回 `ok` host 块；后续 combine 以它为 `dep` ⇒ 顺序固定。
pub fn cpu_wait(
    bridge: &crate::layers::qwen4::moe::cpu_bridge::CpuBridgeLayer,
    dep: &TensorOps,
    max_spins: usize,
) -> TensorOps {
    TensorOps::call_dst(&bridge.ok, SemanticKernel::MoeCpuWaitU32)
        .arg(dep)
        .arg(&bridge.done)
        .arg(&bridge.req)
        .arg_i32(max_spins as i32)
        .with_shape(Dtype::U32, vec![1])
}

/// **prefill CPU share：x16 → host-mapped QuantAct 三件**（per-32 组）。
///
/// 每个 block 处理一个 token 行：先用 `ids`+`cpu_flag` 判该行是否存在 CPU
/// entry（无 ⇒ 整行跳过，host 不写）；有 ⇒ 逐组按 [`paged_cpu::QuantAct`] 的
/// AVX2 逐位算式求 amax/scale/sum，并在 shared 聚合后按行连续写 host-mapped
/// `xq_x/xq_scale/xq_sum`。`dep` 只作执行序边（select 先完成，cpu_flag 已写定）。
/// 返回 `[1]` U32 设备张量（只作依赖锚：publish 必须排在本核之后）。
#[allow(clippy::too_many_arguments)]
pub fn quant_act_host(
    x16: &TensorOps,
    ids: &TensorOps,
    cpu_flag: &TensorOps,
    xq_x: &TensorOps,
    xq_scale: &TensorOps,
    xq_sum: &TensorOps,
    dep: &TensorOps,
    t: usize,
    hidden: usize,
    k: usize,
    e: usize,
) -> TensorOps {
    let bad = |detail: String| TensorOps::poisoned(Dtype::U32, vec![1], detail);
    if x16.dtype != Dtype::F16 || x16.shape() != [t, hidden] {
        return bad(format!(
            "quant_act_host: x16 {:?}/{:?} ≠ F16 [{t},{hidden}]",
            x16.dtype,
            x16.shape()
        ));
    }
    if !hidden.is_multiple_of(32) || t == 0 || k == 0 || e == 0 || e > 256 {
        return bad(format!(
            "quant_act_host: hidden%32 / t/k/e 必须合法（h={hidden} t={t} k={k} e={e}）"
        ));
    }
    if ids.shape() != [t * k] || ids.dtype != Dtype::F32 {
        return bad(format!(
            "quant_act_host: ids {:?}/{:?} 必须是 [{}] F32",
            ids.shape(),
            ids.dtype,
            t * k
        ));
    }
    if cpu_flag.shape() != [e] || cpu_flag.dtype != Dtype::U32 {
        return bad(format!(
            "quant_act_host: cpu_flag {:?}/{:?} 必须是 [{e}] U32",
            cpu_flag.shape(),
            cpu_flag.dtype
        ));
    }
    if dep.dtype != Dtype::U32 {
        return bad(format!(
            "quant_act_host: dep 必须 U32（得 {:?}）",
            dep.dtype
        ));
    }
    let groups = hidden / 32;
    // 共享缓冲按 max_t 容量分配（rank2 [cap, ·]），本 chunk 只写前 t 行。
    let ok_x = xq_x.dtype == Dtype::I8
        && xq_x.shape().len() == 2
        && xq_x.shape()[0] >= t
        && xq_x.shape()[1] == hidden;
    let ok_s = xq_scale.dtype == Dtype::F32
        && xq_scale.shape().len() == 2
        && xq_scale.shape()[0] >= t
        && xq_scale.shape()[1] == groups;
    let ok_u = xq_sum.dtype == Dtype::U32
        && xq_sum.shape().len() == 2
        && xq_sum.shape()[0] >= t
        && xq_sum.shape()[1] == groups;
    if !ok_x || !ok_s || !ok_u {
        return bad(format!(
            "quant_act_host: 共享缓冲形状/dtype 不符（x={:?}/{:?} scale={:?}/{:?} sum={:?}/{:?}；要求容量首维 ≥{t}、列 [{hidden}]/[{groups}]）",
            xq_x.shape(),
            xq_x.dtype,
            xq_scale.shape(),
            xq_scale.dtype,
            xq_sum.shape(),
            xq_sum.dtype
        ));
    }
    TensorOps::call(SemanticKernel::MoeQuantActI8RowHostF16)
        .arg(x16)
        .arg(ids)
        .arg(cpu_flag)
        .arg(xq_x)
        .arg(xq_scale)
        .arg(xq_sum)
        .arg(dep)
        .arg_i32(t as i32)
        .arg_i32(hidden as i32)
        .arg_i32(k as i32)
        .arg_i32(e as i32)
        .aux(&[t, hidden])
        .with_shape(Dtype::U32, vec![1])
}

/// **prefill CPU share：动态挑选**（每层一次，单 CTA 256 线程 bitonic）。
///
/// 输入 `off` 是**未 mask** 的路由行数前缀和（`offsets(ids)`）；输出覆写
/// `cpu_flag[E]`，并把「最重的 `g_gpu` 个非驻留路由专家」写进
/// `stream_list[0..g_gpu]`（尾部不足补哨兵 `0xFFFFFFFF`）。`stream_list`
/// 可按配置容量 `G_cap` 分配、运行时取 `g_gpu ≤ G_cap`（小 t 斜坡）。
/// 返回 = `stream_list[0..g_gpu]` 的别名节点（供 copy/map 当 experts 用）。
#[allow(clippy::too_many_arguments)]
pub fn select_cpu(
    off: &TensorOps,
    res_slot: &TensorOps,
    res_expert: &TensorOps,
    cpu_flag: &TensorOps,
    stream_list: &TensorOps,
    e: usize,
    k: usize,
    g_gpu: usize,
) -> TensorOps {
    let bad = |detail: String| TensorOps::poisoned(Dtype::U32, vec![g_gpu.max(1)], detail);
    if e == 0 || e > 256 {
        return bad(format!(
            "select_cpu: E={e} 必须在 [1,256]（256 项 bitonic 上限）"
        ));
    }
    if k == 0 || g_gpu == 0 {
        return bad(format!("select_cpu: k={k} / g_gpu={g_gpu} 必须 > 0"));
    }
    if off.shape() != [e + 1] || off.dtype != Dtype::F32 {
        return bad(format!(
            "select_cpu: off {:?}/{:?} 必须是 [{},] F32",
            off.shape(),
            off.dtype,
            e + 1
        ));
    }
    if res_slot.shape() != [e] || res_expert.shape() != [k] {
        return bad(format!(
            "select_cpu: res_slot {:?}/res_expert {:?} 形状不符（E={e} K={k}）",
            res_slot.shape(),
            res_expert.shape()
        ));
    }
    if cpu_flag.shape() != [e] || cpu_flag.dtype != Dtype::U32 {
        return bad(format!(
            "select_cpu: cpu_flag {:?}/{:?} 必须是 [{e}] U32",
            cpu_flag.shape(),
            cpu_flag.dtype
        ));
    }
    let cap = stream_list.shape();
    if cap.len() != 1 || cap[0] < g_gpu || stream_list.dtype != Dtype::U32 {
        return bad(format!(
            "select_cpu: stream_list {:?}/{:?} 必须是一维 U32 且长度 ≥ {g_gpu}",
            stream_list.shape(),
            stream_list.dtype
        ));
    }
    let node = TensorOps::call_dst(stream_list, SemanticKernel::MoePagedSelectCpuF32)
        .arg(off)
        .arg(res_slot)
        .arg(res_expert)
        .arg(cpu_flag)
        .arg_i32(e as i32)
        .arg_i32(k as i32)
        .arg_i32(g_gpu as i32)
        .aux(&[e])
        .with_shape(Dtype::U32, cap.to_vec());
    if cap[0] == g_gpu {
        node
    } else {
        node.slice_view(0, vec![g_gpu])
    }
}

/// **prefill CPU share：masked route + 共享 host 账 + 每层 n/req++**（单 CTA）。
///
/// 输出 `[2n]` F32（masked weights ‖ masked ids：CPU entry → (0, -1)）；
/// 同时写共享 host 数组 `h_weight[n]`（CPU entry 真权重 / 其余 0）、
/// `h_expert[n]`（CPU entry 专家号 / 其余 0）与每层 `h_n`，最后 `h_req++`。
#[allow(clippy::too_many_arguments)]
pub fn prefill_publish(
    ids: &TensorOps,
    weights: &TensorOps,
    cpu_flag: &TensorOps,
    dep: &TensorOps,
    h_weight: &TensorOps,
    h_expert: &TensorOps,
    h_n: &TensorOps,
    h_req: &TensorOps,
    entries: usize,
    k: usize,
    e: usize,
) -> TensorOps {
    let bad = |detail: String| TensorOps::poisoned(Dtype::F32, vec![2 * entries], detail);
    if ids.shape() != [entries] || weights.shape() != [entries] || entries == 0 || k == 0 {
        return bad(format!(
            "prefill_publish: ids {:?}/weights {:?} 必须是 [{entries}]（k={k}）",
            ids.shape(),
            weights.shape()
        ));
    }
    if ids.dtype != Dtype::F32 || weights.dtype != Dtype::F32 {
        return bad("prefill_publish: ids/weights 必须 F32".into());
    }
    if cpu_flag.shape() != [e] || cpu_flag.dtype != Dtype::U32 || e == 0 {
        return bad(format!(
            "prefill_publish: cpu_flag {:?}/{:?} 必须是 [{e}] U32",
            cpu_flag.shape(),
            cpu_flag.dtype
        ));
    }
    TensorOps::call(SemanticKernel::MoePagedPrefillPublish)
        .arg(ids)
        .arg(weights)
        .arg(cpu_flag)
        .arg(dep)
        .arg(h_weight)
        .arg(h_expert)
        .arg(h_n)
        .arg(h_req)
        .arg_i32(entries as i32)
        .arg_i32(k as i32)
        .arg_i32(e as i32)
        .aux(&[entries])
        .with_shape(Dtype::F32, vec![2 * entries])
}

/// **prefill CPU share 收割**：`out = routed + Σ_{j: cpu(ids[row·k+j])}
/// weight[entry] · parts[entry]`（`parts` 是 host-mapped `[n, H]` F32，只读
/// CPU entry 的行）。每 token row 一个 block。
#[allow(clippy::too_many_arguments)]
pub fn combine_cpu_prefill(
    routed: &TensorOps,
    ids: &TensorOps,
    weights: &TensorOps,
    cpu_flag: &TensorOps,
    parts: &TensorOps,
    dep: &TensorOps,
    t: usize,
    k: usize,
    hidden: usize,
    e: usize,
) -> TensorOps {
    let entries = t * k;
    let bad = |detail: String| TensorOps::poisoned(Dtype::F16, vec![t, hidden], detail);
    if routed.shape() != [t, hidden] || routed.dtype != Dtype::F16 {
        return bad(format!(
            "combine_cpu_prefill: routed {:?}/{:?} ≠ F16 [{t},{hidden}]",
            routed.dtype,
            routed.shape()
        ));
    }
    if ids.shape() != [entries] || weights.shape() != [entries] {
        return bad(format!(
            "combine_cpu_prefill: ids {:?}/weights {:?} 必须是 [{entries}]",
            ids.shape(),
            weights.shape()
        ));
    }
    if cpu_flag.shape() != [e] || cpu_flag.dtype != Dtype::U32 {
        return bad(format!(
            "combine_cpu_prefill: cpu_flag {:?}/{:?} 必须是 [{e}] U32",
            cpu_flag.shape(),
            cpu_flag.dtype
        ));
    }
    if parts.shape() != [entries, hidden] || parts.dtype != Dtype::F32 {
        return bad(format!(
            "combine_cpu_prefill: parts {:?}/{:?} ≠ F32 [{entries},{hidden}]",
            parts.dtype,
            parts.shape()
        ));
    }
    if k > 32 {
        return bad(format!("combine_cpu_prefill: top_k={k} > 32（共享表上限）"));
    }
    TensorOps::call(SemanticKernel::MoeCombineCpuPrefillF32)
        .arg(routed)
        .arg(ids)
        .arg(weights)
        .arg(cpu_flag)
        .arg(parts)
        .arg(dep)
        .arg_i32(t as i32)
        .arg_i32(k as i32)
        .arg_i32(hidden as i32)
        .arg_i32(e as i32)
        .aux(&[t, k, hidden])
        .with_shape(Dtype::F16, vec![t, hidden])
}

/// 槽 bank：与 host 同格式的 K 行设备块。
#[derive(Clone)]
#[allow(clippy::large_enum_variant)]
pub enum PagedSlot {
    Fp8(crate::layers::qwen4::moe::ExpertBankTensors),
    Awq(AwqBankTensors),
    /// **GGUF 块字节槽 bank**（三件；`[slots·rows, row_bytes]` U8 逐槽整块）
    Gguf(GgufBankTensors),
}

/// GGUF 槽 bank（K 行；每件 = `[slots·rows, row_bytes]` U8，逐槽整块）。
#[derive(Clone)]
pub struct GgufBankTensors {
    pub gate: TensorOps,
    pub up: TensorOps,
    pub down: TensorOps,
}

/// GGUF host store（三件；布局与槽 bank 同形，K=E 档可别名到设备槽）。
#[derive(Clone)]
pub struct GgufHostBank {
    pub gate: TensorOps,
    pub up: TensorOps,
    pub down: TensorOps,
}

/// AWQ 槽 bank（K 行；布局与 host store 同形）。
#[derive(Clone)]
pub struct AwqBankTensors {
    pub gate: TensorOps,
    pub up: TensorOps,
    pub down: TensorOps,
    pub gate_scale: TensorOps,
    pub up_scale: TensorOps,
    pub down_scale: TensorOps,
    pub gate_zp: TensorOps,
    pub up_zp: TensorOps,
    pub down_zp: TensorOps,
}

/// 第二刀：prefill staging 的**每层视图**。
///
/// `awq` 是**全模型共用的一份 bank**（loader 只分配一次，各层 clone 同一组
/// block）；`host_experts` 才是本层的非驻留 id 列表。每层 prefill 前把本层
/// host expert 覆盖进这份 bank，算完复用给下一层。
#[derive(Clone)]
pub struct PagedRing {
    pub awq: AwqBankTensors,
    /// `[E-K]` 非驻留 expert 的 id（rank 顺序的后半段）。
    pub host_experts: TensorOps,
    pub slots: usize,
    /// **prefill CPU share**：尾部这么多个 host expert 交 CPU 池（0 = 关）。
    pub cpu_experts: usize,
    /// U32[E]：1 = 交 CPU。动态档由 `select_cpu` 每层重写；静态档装载期定死。
    pub cpu_flag: Option<TensorOps>,
    /// **动态挑选**（2026-12-20）：U32[G]（G = host_n − cpu_experts）。有值时
    /// 每层 `select_cpu` 把「最重的 G 个非驻留路由专家」写进来当 GPU ring 的
    /// 专家列表（尾部哨兵 0xFFFFFFFF），其余进 cpu_flag 交 CPU；None = 静态
    /// 切分（用 host_experts 前缀）。
    pub stream_list: Option<TensorOps>,
}

/// 一层的 paged 视图（host + 槽 bank + 状态）。
#[derive(Clone)]
pub struct PagedExpertLayer {
    pub host: PagedHost,
    pub slot: PagedSlot,
    pub state: PagedState,
    /// 第二刀：prefill staging（None = 关；bank 全局共享，见 `PagedRing`）。
    pub ring: Option<PagedRing>,
    /// **CPU share 绑定**（P2；None = 纯 GPU）。有值时 `routed_forward_paged`
    /// 插入 `CpuShareSubmit`/`CpuShareFinish` host-op；图捕获档必须关。
    pub cpu_share: Option<crate::layers::qwen4::moe::cpu_pool::CpuShareLayer>,
    /// **graph 内 CPU-miss 桥**（2026-12-13；None = 纯 GPU）。
    pub cpu_bridge: Option<std::sync::Arc<crate::layers::qwen4::moe::cpu_bridge::CpuBridgeLayer>>,
}

/// plan：设备端落户（写槽表/波表/plan）。返回 `plan_count` 的别名节点。
pub fn plan(p: &PagedSpec, ids: &TensorOps, layer: &PagedExpertLayer, entries: usize) -> TensorOps {
    let st = &layer.state;
    TensorOps::call_dst(&st.plan_count, SemanticKernel::MoePagedPlanF32)
        .arg(ids)
        .arg(&st.res_slot)
        .arg(&st.res_expert)
        .arg(&st.lastuse)
        .arg(&st.step)
        .arg(&st.waves)
        .arg(&st.step_slot)
        .arg(&st.plan)
        .arg(&st.hits)
        .arg(&st.page)
        .arg(st.stat.dev.as_ref().unwrap_or(&st.stat.tensor))
        .arg_i32(entries as i32)
        .arg_i32(p.experts as i32)
        .arg_i32(p.slots as i32)
        .arg_i32(match p.evict {
            EvictPolicy::Lru => 0,
            EvictPolicy::Lfu => 1,
            EvictPolicy::Static => 2,
            EvictPolicy::Host => 3,
        })
        // **有 CPU 桥时告诉 plan 核**：桥能装下本轮 entries ⇒ 静态档不搬页
        // （miss 由 CPU 算）。无桥/prefill（entries 超容量）⇒ 0，照旧搬。
        .arg_i32(
            layer
                .cpu_bridge
                .as_ref()
                .map(|b| b.max_entries as i32)
                .unwrap_or(0),
        )
        .arg_i32(p.pcie_num.min(256) as i32)
        .arg_i32(
            layer
                .cpu_bridge
                .as_ref()
                .map(|b| b.top_k as i32)
                .unwrap_or(0),
        )
        .aux(&[entries, p.experts, p.slots])
        .with_shape(Dtype::U32, vec![1])
}

/// decode hit/miss 分流：输出 `[4·entries]` F32。
fn split_page(
    ids: &TensorOps,
    weights: &TensorOps,
    page: &TensorOps,
    entries: usize,
    experts: usize,
) -> TensorOps {
    TensorOps::call(SemanticKernel::MoePagedSplitPageF32)
        .arg(ids)
        .arg(weights)
        .arg(page)
        .arg_i32(entries as i32)
        .arg_i32(experts as i32)
        .aux(&[entries])
        // 三分类：hit / pcie / cpu，各 (id, w) ⇒ 6n（2026-12-18，pcie_frac 双车道）
        .with_shape(Dtype::F32, vec![6 * entries])
}

/// copy：host → 槽（按格式分派）。`dep` 只建立执行边，不解引用。
///
/// `single = true` ⇒ 按 plan 的 miss 表搬；`false` ⇒ 搬本波全部 expert。
#[allow(clippy::too_many_arguments)] // 显式参数按契约展开
pub fn copy(
    p: &PagedSpec,
    spec: &MoeSpec,
    layer: &PagedExpertLayer,
    plan_count: &TensorOps,
    dep: &TensorOps,
    wave: usize,
    single: bool,
    max_miss: usize,
) -> TensorOps {
    match (&layer.host, &layer.slot) {
        (PagedHost::Fp8(h), PagedSlot::Fp8(s)) => copy_fp8(
            p, spec, layer, h, s, plan_count, dep, wave, single, max_miss,
        ),
        (PagedHost::Awq(h), PagedSlot::Awq(s)) => copy_awq(
            p,
            spec,
            layer,
            h,
            s,
            &layer.state.plan,
            plan_count,
            dep,
            wave,
            single,
            max_miss,
        ),
        (host, slot) => TensorOps::poisoned(
            Dtype::F8E4M3,
            vec![0],
            format!(
                "SparseMoe(paged): host/slot 格式不一致（{:?} vs {:?}）",
                host.quant(),
                match slot {
                    PagedSlot::Fp8(_) => PagedQuant::Fp8,
                    PagedSlot::Awq(_) => PagedQuant::AwqG32,
                    PagedSlot::Gguf(_) =>
                        PagedQuant::Gguf(GgufExpertTys::uniform(crate::formats::gguf::GgmlTy::Q4K,)),
                }
            ),
        ),
    }
}

/// **turn 边界重平衡专用**：按调用方给的 plan 直接搬 AWQ 九段，
/// 不读设备端 `state.plan/plan_count`。`plan = [(expert, slot)]` 的 U32 平铺。
pub fn copy_awq_from_plan(
    p: &PagedSpec,
    spec: &MoeSpec,
    layer: &PagedExpertLayer,
    plan: &TensorOps,
    plan_count: &TensorOps,
    dep: &TensorOps,
    max_miss: usize,
) -> TensorOps {
    match (&layer.host, &layer.slot) {
        (PagedHost::Awq(h), PagedSlot::Awq(s)) => copy_awq(
            p, spec, layer, h, s, plan, plan_count, dep, 0, true, max_miss,
        ),
        _ => TensorOps::poisoned(
            Dtype::U8,
            vec![0],
            "copy_awq_from_plan: 只支持 AWQ host/slot".to_string(),
        ),
    }
}

/// FP8 六段搬页。
#[allow(clippy::too_many_arguments)]
fn copy_fp8(
    p: &PagedSpec,
    spec: &MoeSpec,
    layer: &PagedExpertLayer,
    host: &PagedHostBank,
    slot: &ExpertBankTensors,
    plan_count: &TensorOps,
    dep: &TensorOps,
    wave: usize,
    single: bool,
    max_miss: usize,
) -> TensorOps {
    let st = &layer.state;
    let (h, i) = (spec.hidden, spec.intermediate);
    let bg = (i * h) as u64;
    let bd = (h * i) as u64;
    let bgs = ((i / F8_SCALE_BLOCK) * (h / F8_SCALE_BLOCK) * 4) as u64;
    let bds = ((h / F8_SCALE_BLOCK) * (i / F8_SCALE_BLOCK) * 4) as u64;
    TensorOps::call_dst(&slot.gate, SemanticKernel::MoePagedCopy)
        .arg(&st.plan)
        .arg(plan_count)
        .arg(&st.waves)
        .arg(&st.step_slot)
        .arg(&st.page)
        .arg(dep)
        .arg(&host.gate)
        .arg(&host.up)
        .arg(&host.down)
        .arg(&host.gate_scale)
        .arg(&host.up_scale)
        .arg(&host.down_scale)
        // O = slot.gate（不重复传）
        .arg(&slot.up)
        .arg(&slot.down)
        .arg(&slot.gate_scale)
        .arg(&slot.up_scale)
        .arg(&slot.down_scale)
        .arg_usize(bg as usize)
        .arg_usize(bg as usize) // up 与 gate 同形
        .arg_usize(bd as usize)
        .arg_usize(bgs as usize)
        .arg_usize(bgs as usize) // up scale 同 gate scale
        .arg_usize(bds as usize)
        .arg_i32(p.experts as i32)
        .arg_i32(p.slots as i32)
        .arg_i32(wave as i32)
        .arg_i32(if single { 0 } else { 1 })
        .aux(&[p.experts, max_miss.max(1)])
        .with_shape(Dtype::F8E4M3, slot.gate.shape().to_vec())
}

/// AWQ 九段搬页（权 nibble / BF16 scale / U32 zp × 三投影）。
#[allow(clippy::too_many_arguments)]
fn copy_awq(
    p: &PagedSpec,
    spec: &MoeSpec,
    layer: &PagedExpertLayer,
    host: &AwqHostBank,
    slot: &AwqBankTensors,
    plan: &TensorOps,
    plan_count: &TensorOps,
    dep: &TensorOps,
    wave: usize,
    single: bool,
    max_miss: usize,
) -> TensorOps {
    let st = &layer.state;
    let (h, i) = (spec.hidden, spec.intermediate);
    let bw = (i * h / 2) as u64;
    let bd = (h * i / 2) as u64;
    let bs = (i * (h / 32) * 2) as u64;
    let bds = (h * (i / 32) * 2) as u64;
    let bz = (i / 8 * (h / 32) * 4) as u64;
    let bdz = (h / 8 * (i / 32) * 4) as u64;
    let call = TensorOps::call_dst(&slot.gate, SemanticKernel::MoePagedCopyAwq)
        .arg(plan)
        .arg(plan_count)
        .arg(&st.waves)
        .arg(&st.step_slot)
        .arg(&st.page)
        .arg(dep)
        .arg(&host.gate)
        .arg(&host.up)
        .arg(&host.down)
        .arg(&host.gate_scale)
        .arg(&host.up_scale)
        .arg(&host.down_scale)
        .arg(&host.gate_zp)
        .arg(&host.up_zp)
        .arg(&host.down_zp)
        .arg(&slot.up)
        .arg(&slot.down)
        .arg(&slot.gate_scale)
        .arg(&slot.up_scale)
        .arg(&slot.down_scale)
        .arg(&slot.gate_zp)
        .arg(&slot.up_zp)
        .arg(&slot.down_zp)
        .arg_usize(bw as usize)
        .arg_usize(bw as usize)
        .arg_usize(bd as usize)
        .arg_usize(bs as usize)
        .arg_usize(bs as usize)
        .arg_usize(bds as usize)
        .arg_usize(bz as usize)
        .arg_usize(bz as usize)
        .arg_usize(bdz as usize)
        .arg_i32(p.experts as i32)
        .arg_i32(p.slots as i32)
        .arg_i32(wave as i32)
        .arg_i32(if single { 0 } else { 1 });
    call.aux(&[p.experts, max_miss.max(1)])
        .with_shape(Dtype::U8, slot.gate.shape().to_vec())
}

/// **第二刀：把一批 host expert 复制到 ring**（不碰 plan/state）。
///
/// `batch` 是 host_experts 的批号；`count` 是本批条数（末批可小于 R）。
/// 输出节点 = ring.gate（其余 8 段是同一次发射的 inout）。
#[allow(clippy::too_many_arguments)] // 显式参数按契约展开
pub fn copy_ring_awq(
    spec: &MoeSpec,
    paged: &PagedSpec,
    layer: &PagedExpertLayer,
    experts: &TensorOps,
    batch: usize,
    count: usize,
    ring_off: usize,
    dep: &TensorOps,
) -> TensorOps {
    let (PagedHost::Awq(h), Some(ring)) = (&layer.host, layer.ring.as_ref()) else {
        return TensorOps::poisoned(
            Dtype::U8,
            vec![0],
            "copy_ring_awq: 缺 AWQ host / ring".to_string(),
        );
    };
    // `batch` = host_experts 的**起始下标**（2026-12-20 改为显式偏移；旧形
    // batch*count 在末批 count < batch_slots 时会错位/越读）。
    if experts.shape().len() != 1 || experts.dtype != Dtype::U32 {
        return TensorOps::poisoned(
            Dtype::U8,
            vec![0],
            format!(
                "copy_ring_awq: experts 必须是 U32 秩 1（得 {:?} {:?}）",
                experts.dtype,
                experts.shape()
            ),
        );
    }
    if count == 0 || ring_off + count > ring.slots || batch + count > experts.shape()[0] {
        return TensorOps::poisoned(
            Dtype::U8,
            vec![0],
            format!(
                "copy_ring_awq: start={batch} count={count} R={} 非法",
                ring.slots
            ),
        );
    }
    let (hid, inter) = (spec.hidden, spec.intermediate);
    let gw = inter * hid / 2;
    let dw = hid * inter / 2;
    let gs = inter * (hid / 32) * 2;
    let ds = hid * (inter / 32) * 2;
    let gz = (inter / 8) * (hid / 32) * 4;
    let dz = (hid / 8) * (inter / 32) * 4;
    let r = &ring.awq;
    TensorOps::call_dst(&r.gate, SemanticKernel::MoePagedCopyAwqRing)
        .arg(experts)
        .arg(dep)
        .arg(&h.gate)
        .arg(&h.up)
        .arg(&h.down)
        .arg(&h.gate_scale)
        .arg(&h.up_scale)
        .arg(&h.down_scale)
        .arg(&h.gate_zp)
        .arg(&h.up_zp)
        .arg(&h.down_zp)
        .arg(&r.up)
        .arg(&r.down)
        .arg(&r.gate_scale)
        .arg(&r.up_scale)
        .arg(&r.down_scale)
        .arg(&r.gate_zp)
        .arg(&r.up_zp)
        .arg(&r.down_zp)
        .arg_usize(gw)
        .arg_usize(gw)
        .arg_usize(dw)
        .arg_usize(gs)
        .arg_usize(gs)
        .arg_usize(ds)
        .arg_usize(gz)
        .arg_usize(gz)
        .arg_usize(dz)
        .arg_i32(paged.experts as i32)
        .arg_i32(batch as i32)
        .arg_i32(count as i32)
        .arg_i32(count as i32)
        .arg_i32(ring_off as i32)
        .aux(&[ring.slots, count])
        .with_shape(Dtype::U8, r.gate.shape().to_vec())
}

/// **第二刀：resident / host batch 的 bounds + slot_map 生成**。
#[allow(clippy::too_many_arguments)]
pub fn map_from_list(
    experts: &TensorOps,
    res_slot: &TensorOps,
    off: &TensorOps,
    bounds: &TensorOps,
    slots: &TensorOps,
    n: usize,
    s: usize,
    batch: usize,
    count: usize,
    ring_off: usize,
    resident: bool,
) -> TensorOps {
    if experts.dtype != Dtype::U32
        || res_slot.dtype != Dtype::U32
        || off.dtype != Dtype::F32
        || bounds.shape() != [2 * s]
        || slots.shape() != [s]
    {
        return TensorOps::poisoned(
            Dtype::F32,
            vec![2 * s],
            "map_from_list: 形状/dtype 不符".to_string(),
        );
    }
    TensorOps::call_dst(bounds, SemanticKernel::MoePagedMapFromList)
        .arg(experts)
        .arg(res_slot)
        .arg(off)
        .arg(slots)
        .arg_i32(n as i32)
        .arg_i32(s as i32)
        .arg_i32(batch as i32)
        .arg_i32(count as i32)
        .arg_i32(ring_off as i32)
        .arg_i32(i32::from(!resident))
        .aux(&[s])
        .with_shape(Dtype::F32, vec![2 * s])
}

/// **bounds 感知 silu·mul**（ring）：只写本批 `bounds` 覆盖的行。
#[allow(clippy::too_many_arguments)]
pub fn silu_mul_map(
    gate: &TensorOps,
    up: &TensorOps,
    bounds: &TensorOps,
    slot_map: &TensorOps,
    n: usize,
    rows: usize,
    slots: usize,
) -> TensorOps {
    if gate.shape() != [n, rows] || up.shape() != [n, rows] {
        return TensorOps::poisoned(
            Dtype::F16,
            vec![n, rows],
            "silu_mul_map: gate/up 形状不符".to_string(),
        );
    }
    TensorOps::call(SemanticKernel::MoePagedSiluMulMapF16)
        .arg(gate)
        .arg(up)
        .arg(bounds)
        .arg(slot_map)
        .arg_i32(n as i32)
        .arg_i32(rows as i32)
        .arg_i32(slots as i32)
        .aux(&[rows, slots])
        .with_shape(Dtype::F16, vec![n, rows])
}

/// **CPU 专家行归约**（P1 双轨制）：`out[t,h] = routed[t,h] + Σ row[i]==t
/// weight[i]·cpu[i,h]`。`cpu` 是 CPU 腿的 dispatch 序行；`row/weight` 与
/// routed 的 entry 同源。
#[allow(clippy::too_many_arguments)]
pub fn combine_cpu_rows(
    routed: &TensorOps,
    cpu: &TensorOps,
    row: &TensorOps,
    weight: &TensorOps,
    dep: &TensorOps,
    n: usize,
    t: usize,
    hidden: usize,
) -> TensorOps {
    let bad = |detail: String| TensorOps::poisoned(Dtype::F16, vec![t, hidden], detail);
    if routed.shape() != [t, hidden] || cpu.shape() != [n, hidden] {
        return bad(format!(
            "combine_cpu_rows: routed {:?} / cpu {:?} 与 t={t}, n={n}, hidden={hidden} 不符",
            routed.shape(),
            cpu.shape()
        ));
    }
    if row.shape() != [n] || weight.shape() != [n] {
        return bad(format!(
            "combine_cpu_rows: row {:?} / weight {:?} 必须是 [{n}]",
            row.shape(),
            weight.shape()
        ));
    }
    TensorOps::call(SemanticKernel::MoeCombineCpuF16)
        .arg(routed)
        .arg(cpu)
        .arg(row)
        .arg(weight)
        .arg(dep)
        .arg_i32(n as i32)
        .arg_i32(t as i32)
        .arg_i32(hidden as i32)
        .aux(&[n, hidden, t])
        .with_shape(Dtype::F16, vec![t, hidden])
}

/// **CPU 专家行归约 f32 版**：`cpu` 是 `[n, H]` F32，省掉 CPU 侧 f16 转换。
#[allow(clippy::too_many_arguments)]
pub fn combine_cpu_rows_f32(
    routed: &TensorOps,
    dep: &TensorOps,
    cpu: &TensorOps,
    row: &TensorOps,
    weight: &TensorOps,
    done: &TensorOps,
    req: &TensorOps,
    n: usize,
    t: usize,
    hidden: usize,
) -> TensorOps {
    let bad = |detail: String| TensorOps::poisoned(Dtype::F16, vec![t, hidden], detail);
    if routed.shape() != [t, hidden] || cpu.shape() != [n, hidden] {
        return bad(format!(
            "combine_cpu_rows_f32: routed {:?} / cpu {:?} 与 t={t}, n={n}, hidden={hidden} 不符",
            routed.shape(),
            cpu.shape()
        ));
    }
    if cpu.dtype() != Dtype::F32 {
        return bad(format!(
            "combine_cpu_rows_f32: cpu dtype {:?} 必须是 F32",
            cpu.dtype()
        ));
    }
    if row.shape() != [n] || weight.shape() != [n] {
        return bad(format!(
            "combine_cpu_rows_f32: row {:?} / weight {:?} 必须是 [{n}]",
            row.shape(),
            weight.shape()
        ));
    }
    TensorOps::call(SemanticKernel::MoeCombineCpuF32)
        .arg(routed)
        .arg(dep)
        .arg(cpu)
        .arg(row)
        .arg(weight)
        .arg(done)
        .arg(req)
        .arg_i32(n as i32)
        .arg_i32(t as i32)
        .arg_i32(hidden as i32)
        .aux(&[n, hidden, t])
        .with_shape(Dtype::F16, vec![t, hidden])
}

/// **CPU/GUP 拆分**（`[store.moe] cpu_rows_max`）：miss 专家按行数上限划给 CPU。
///
/// `off` 必须是**按专家**（域 = E）的 dispatch 行前缀和；`stat` = `[n_miss,
/// rows_miss, n_cpu, rows_cpu]`。本函数只产生划分与计数（P0：只统计，不改路径）。
pub fn cpu_split(
    p: &PagedSpec,
    st: &PagedState,
    off: &TensorOps,
    stat: &TensorOps,
    rows_max: usize,
) -> TensorOps {
    TensorOps::call_dst(stat, SemanticKernel::MoePagedCpuSplit)
        .arg(&st.page)
        .arg(off)
        .arg_i32(p.experts as i32)
        .arg_i32(rows_max as i32)
        .aux(&[p.experts])
        .with_shape(Dtype::U32, vec![4])
}

/// slot_ids：每波把 entry 的 expert 映成槽号（非本波 = K）。
///
/// `dep` = 本波 copy 的输出（建立 copy → slot_ids 的 RAW 边）。
#[allow(clippy::too_many_arguments)]
pub fn slot_ids(
    p: &PagedSpec,
    st: &PagedState,
    plan_count: &TensorOps,
    ids: &TensorOps,
    weights: &TensorOps,
    dep: &TensorOps,
    out_weights: &TensorOps,
    off: &TensorOps,
    entries: usize,
    wave: usize,
    single: bool,
) -> TensorOps {
    let kern = match p.quant {
        PagedQuant::Fp8 => SemanticKernel::MoePagedSlotIdsF32,
        PagedQuant::AwqG32 | PagedQuant::AwqG32A8 => SemanticKernel::MoePagedSlotIdsF32Awq,
        // large-but-unreachable：GGUF 只接 K=E（`all_resident` 分支不过这里）
        PagedQuant::Gguf(_) => {
            return TensorOps::poisoned(
                Dtype::F32,
                vec![entries],
                "SparseMoe(paged/gguf): 本档不搬页（只接 K=E），slot_ids 不应被调用".to_string(),
            )
        }
    };
    TensorOps::call(kern)
        .arg(ids)
        .arg(weights)
        .arg(&st.waves)
        .arg(&st.step_slot)
        .arg(plan_count)
        .arg(dep)
        .arg(out_weights)
        .arg(off)
        .arg_i32(entries as i32)
        .arg_i32(p.experts as i32)
        .arg_i32(p.slots as i32)
        .arg_i32(wave as i32)
        .arg_i32(if single { 1 } else { 0 })
        .aux(&[entries, if single { 1 } else { 0 }])
        .with_shape(Dtype::F32, vec![entries])
}

/// `merged` 缓冲布局：`[T·K, H]` entry 原序。
pub fn merged(slots: usize, hidden: usize) -> TensorOps {
    TensorOps::zeros(Dtype::F16, vec![slots, hidden])
}

/// unpermute：本波 dispatch 序输出 → entry 原序（只写本波命中）。
pub fn unpermute(
    ye: &TensorOps,
    disp: &TensorOps,
    ids_r: &TensorOps,
    merged: &TensorOps,
    entries: usize,
    hidden: usize,
    slots: usize,
) -> TensorOps {
    TensorOps::call_dst(merged, SemanticKernel::MoePagedUnpermuteF16)
        .arg(ye)
        .arg(disp)
        .arg(ids_r)
        .arg_i32(entries as i32)
        .arg_i32(hidden as i32)
        .arg_i32(slots as i32)
        .aux(&[entries, hidden])
        .with_shape(Dtype::F16, merged.shape().to_vec())
}

/// **单波 paged + CPU bridge / EP 窗口档的掩码 combine**：先看 `route_w`，0 跳过，
/// 不读越窗/CPU entry 未初始化的 dispatch pos。加法序与 `combine` 相同。
///
/// 校验与 [`crate::layers::qwen4::moe::combine`] 同律（2026-12-17 复核）：本核是窗口档
/// **唯一**的 combine 入口，无校验的误用会变成设备侧越界读（读 `disp` 垃圾 pos）。
pub fn combine_masked(
    ye: &TensorOps,
    disp: &TensorOps,
    route_w: &TensorOps,
    tokens: usize,
    top_k: usize,
    hidden: usize,
) -> TensorOps {
    let bad = |detail: String| TensorOps::poisoned(Dtype::F16, vec![tokens, hidden], detail);
    if tokens == 0 || top_k == 0 || hidden == 0 {
        return bad("SparseMoe(paged/combine_masked): tokens/top_k/hidden 必须 > 0".into());
    }
    let slots = tokens * top_k;
    if ye.shape() != [slots, hidden] {
        return bad(format!(
            "SparseMoe(paged/combine_masked): ye {:?} ≠ [{slots},{hidden}]",
            ye.shape()
        ));
    }
    if ye.dtype != Dtype::F16 {
        return bad(format!(
            "SparseMoe(paged/combine_masked): ye 只接 F16（masked 核是 f16 专用），得 {:?}",
            ye.dtype
        ));
    }
    if disp.shape() != [3 * slots] || disp.dtype != Dtype::F32 {
        return bad(format!(
            "SparseMoe(paged/combine_masked): disp {:?}/{:?} 必须是 [{}] F32（token|weight|pos）",
            disp.shape(),
            disp.dtype,
            3 * slots
        ));
    }
    if route_w.shape() != [slots] || route_w.dtype != Dtype::F32 {
        return bad(format!(
            "SparseMoe(paged/combine_masked): route_w {:?}/{:?} 必须是 [{slots}] F32",
            route_w.shape(),
            route_w.dtype
        ));
    }
    TensorOps::call(SemanticKernel::MoePagedCombineMaskedF16)
        .arg(ye)
        .arg(disp)
        .arg(route_w)
        .arg_i32(tokens as i32)
        .arg_i32(top_k as i32)
        .arg_i32(hidden as i32)
        .aux(&[tokens, hidden])
        .with_shape(Dtype::F16, vec![tokens, hidden])
}

/// **host-direct decode（t=1）**：hit 走 K 槽；miss 不 copy/不 evict，
/// 直接把 host 全 E 九段当 `slots=E` 的 bank，GPU 原地读 pinned host。
#[allow(clippy::too_many_arguments)]
fn routed_single_host_direct(
    spec: &MoeSpec,
    layer: &PagedExpertLayer,
    paged: &PagedSpec,
    x16: &TensorOps,
    weights: &TensorOps,
    ids: &TensorOps,
    t: usize,
    entries: usize,
    k: usize,
    fused: bool,
) -> TensorOps {
    // 这一档**没有 CPU 桥**：miss 必须由 PCIe 车道算。`pcie_num == 0` 会把
    // kind 全写成 2（CPU 车道）而这里没人接 ⇒ 专家会被**静默丢掉**，
    // 所以显式拒绝（2026-12-19）。
    if paged.pcie_num == 0 {
        return TensorOps::poisoned(
            Dtype::F16,
            vec![t, spec.hidden],
            "host-direct（无 CPU 桥）必须 pcie_num > 0：否则 miss 专家无人计算".to_string(),
        );
    }
    let plan_count = plan(paged, ids, layer, entries);
    two_lane_host_direct(
        spec,
        layer,
        paged,
        x16,
        weights,
        ids,
        Some(&plan_count),
        None,
        t,
        entries,
        k,
        fused,
        false,
    )
}

/// **双车道本体**（2026-12-18，对标 Strata `kind[] = {-1 CPU, 0 VRAM, 1 PCIe}`）：
///
/// - lane 0（槽）：`page==0` 的 resident entry，走 `slot_ids` + 槽 bank GEMM；
/// - lane 1（host）：`page==1` 的 miss，**不 copy、不 evict**，直接把 host 全 E
///   九段当 `slots=E` 的 bank 让 GPU 原地读 pinned host（PCIe 车道）；
/// - CPU 那部分（`page>=2`）不在这里：`cpu_publish` 已把它们从本 route 屏蔽，
///   由 `combine_cpu` 在函数尾加回。
///
/// `plan_count` 由调用方给（static 档必须**先 plan 再 publish**；host-direct 档
/// 自己在上面发）。两条车道的输出按 entry 原序相加（`add`），加法序与全驻留一致。
///
/// `cpu_lane && pcie_num == 0`（有桥且 PCIe 份额为零）时**只发 hit 车道**：
/// miss 全交主机，PCIe 车道输入全 -1、输出恒 0，但那串节点仍要
/// `offsets + dispatch + 两发空 GEMM + 空 combine + add` ≈ 27 µs/层
/// （nsys 2026-12-19：空 gate_up 25.5 µs、空 down 20.1 µs）。
#[allow(clippy::too_many_arguments)]
fn two_lane_host_direct(
    spec: &MoeSpec,
    layer: &PagedExpertLayer,
    paged: &PagedSpec,
    x16: &TensorOps,
    weights: &TensorOps,
    ids: &TensorOps,
    plan_count: Option<&TensorOps>,
    // 三合一前端（`paged_bridge_front`）已产出 (ids_r, out_w, off) ⇒ 跳过 slot_ids。
    front_slot: Option<(TensorOps, TensorOps, TensorOps)>,
    t: usize,
    entries: usize,
    k: usize,
    fused: bool,
    // 有 CPU 桥（`page == 2` 的 entry 由主机算 ⇒ miss 车道可以被摘掉）。
    cpu_lane: bool,
) -> TensorOps {
    // **CPU 桥 + pcie_num==0 的快路**：publish 已经把 CPU entry 屏蔽成
    // `id=-1 / weight=0`，且本档只有 resident hit ⇒ masked route 本身就是
    // hit 车道输入（逐位相同）。省掉每层一发 `split_page`（40×~2µs 含节点）。
    let bypass_split = cpu_lane && paged.pcie_num == 0;
    let split = if bypass_split {
        None
    } else {
        Some(split_page(ids, weights, &layer.state.page, entries, paged.experts))
    };
    let (hit_ids, hit_w) = match &split {
        Some(sp) => (
            sp.slice_view(0, vec![entries]),
            sp.slice_view(entries, vec![entries]),
        ),
        None => (ids.clone(), weights.clone()),
    };
    let bank = slot_bank_gate(layer);

    // hit：resident 槽，照原单波走；plan_count=0 ⇒ 无 copy。
    let (ids_r_hit, out_w_hit, off_hit) = match front_slot {
        Some((ir, ow, off)) => (ir, ow, off),
        None => {
            let pc = match plan_count {
                Some(pc) => pc,
                None => {
                    return TensorOps::poisoned(
                        Dtype::F16,
                        vec![t, spec.hidden],
                        "two_lane_host_direct: slot_ids 缺 plan_count 依赖".to_string(),
                    )
                }
            };
            let out_w = TensorOps::uninit(Dtype::F32, vec![entries]);
            let off = TensorOps::uninit(Dtype::F32, vec![paged.slots + 1]);
            let ids_r = slot_ids(
                paged,
                &layer.state,
                pc,
                &hit_ids,
                &hit_w,
                &bank,
                &out_w,
                &off,
                entries,
                0,
                true,
            );
            (ids_r, out_w, off)
        }
    };
    let inv_hit = TensorOps::uninit(Dtype::U32, vec![entries]);
    let disp_hit = dispatch(
        &ids_r_hit,
        &out_w_hit,
        &off_hit,
        &inv_hit,
        paged.slots,
        entries,
        k,
    );
    let src_hit = disp_hit.slice_view(0, vec![entries]);
    let ye_hit = expert_waves(
        spec,
        layer,
        paged,
        x16,
        &off_hit,
        None,
        &bank,
        t,
        entries,
        None,
        None,
        Some(&src_hit),
        fused,
        None,
    );
    let routed_hit = combine_masked(&ye_hit, &disp_hit, &out_w_hit, t, k, spec.hidden);

    // **pcie_num == 0（全给 CPU）时不发 miss 车道**（2026-12-19）。
    // `split_page` 把 page>=2 的 entry 写成 -1 ⇒ miss 段全空，但它仍然发
    // `offsets` + `dispatch` + 两发空 `expert_waves` + 一发空 `combine_masked`
    // + 一发 `add`，nsys 实测 **~27 µs/层**（其中空 gate_up 25.5 µs、空 down 20.1）：
    // K=192 档 40 层 ⇒ **1.1 ms/轮**，就是斜率残差的全部。
    // 跳过是**逐位安全**的：空车道输出恒 0，`add(0)` 精确不变。
    if bypass_split {
        return routed_hit;
    }
    let split = split.expect("bypass_split=false 时 split_page 必已发射");
    // 新布局：0..n hit、2n..3n pcie（旧「miss」）、4n..5n cpu。
    // 这一档没有桥 ⇒ page ∈ {0,1} ⇒ pcie 段 = 全部 miss。
    let miss_ids = split.slice_view(2 * entries, vec![entries]);
    let miss_w = split.slice_view(3 * entries, vec![entries]);

    // miss：host bank（E 行 = expert id），off 也建 E+1；不经过 slot_ids/copy。
    let PagedHost::Awq(host) = &layer.host else {
        return TensorOps::poisoned(
            Dtype::F16,
            vec![t, spec.hidden],
            "host-direct 只支持 AWQ host bank".to_string(),
        );
    };
    let host_bank = host.as_bank();
    let mut host_spec = paged.clone();
    host_spec.slots = paged.experts;
    let host_layer = PagedExpertLayer {
        host: layer.host.clone(),
        slot: PagedSlot::Awq(host_bank.clone()),
        state: layer.state.clone(),
        ring: None,
        cpu_share: None,
        cpu_bridge: None,
    };
    // host bank 也是**本 rank 的窗口**（EP）⇒ bin 数用本地专家数。
    let off_miss = offsets(&miss_ids, spec.local_experts(), entries);
    let inv_miss = TensorOps::uninit(Dtype::U32, vec![entries]);
    let disp_miss = dispatch(
        &miss_ids,
        &miss_w,
        &off_miss,
        &inv_miss,
        spec.local_experts(),
        entries,
        k,
    );
    let src_miss = disp_miss.slice_view(0, vec![entries]);
    let ye_miss = expert_waves(
        spec,
        &host_layer,
        &host_spec,
        x16,
        &off_miss,
        None,
        &host_bank.gate,
        t,
        entries,
        None,
        None,
        Some(&src_miss),
        fused,
        None,
    );
    let routed_miss = combine_masked(&ye_miss, &disp_miss, &miss_w, t, k, spec.hidden);
    routed_hit.add(&routed_miss)
}

/// combine：entry 原序一次 top-k 求和（与全驻留 `combine_f16` 同加法序）。
pub fn combine_entries(
    merged: &TensorOps,
    weights: &TensorOps,
    tokens: usize,
    top_k: usize,
    hidden: usize,
) -> TensorOps {
    TensorOps::call(SemanticKernel::MoePagedCombineF16)
        .arg(merged)
        .arg(weights)
        .arg_i32(tokens as i32)
        .arg_i32(top_k as i32)
        .arg_i32(hidden as i32)
        .aux(&[tokens, top_k, hidden])
        .with_shape(Dtype::F16, vec![tokens, hidden])
}

/// gather：按 dispatch 的命中位置（`off[K]`）把 token 行搬成 `xe`。
pub fn gather(
    x16: &TensorOps,
    disp: &TensorOps,
    off: &TensorOps,
    entries: usize,
    hidden: usize,
    slots: usize,
) -> TensorOps {
    let token_ids = disp.slice_view(0, vec![entries]);
    TensorOps::call(SemanticKernel::MoePagedGatherF16)
        .arg(x16)
        .arg(&token_ids)
        .arg(off)
        .arg_i32(entries as i32)
        .arg_i32(hidden as i32)
        .arg_i32(slots as i32)
        .aux(&[entries, hidden])
        .with_shape(Dtype::F16, vec![entries, hidden])
}

/// **Paged MoE 前向核心**：与 `routed_forward` 同语义，expert bank 换成
/// host store + K 槽，每步设备端落户/搬页；按 entry 原序一次 combine。
///
/// 波数由**形状**决定（与路由数据无关）：
/// - `T·K ≤ slots` ⇒ 1 波（distinct ≤ entries ≤ slots，必装得下）；
/// - 否则固定 `ceil(E/slots)` 波（多波；每波搬本波全部 expert）。
#[allow(clippy::too_many_arguments)]
pub fn routed_forward_paged(
    spec: MoeSpec,
    xs: &TensorOps,
    router: &TensorOps,
    layer: &PagedExpertLayer,
    paged: &PagedSpec,
) -> TensorOps {
    let xsh = xs.shape().to_vec();
    let t: usize = if xsh.is_empty() {
        0
    } else {
        xsh[..xsh.len() - 1].iter().product()
    };
    let bad = |detail: String| TensorOps::poisoned(Dtype::F16, vec![t, spec.hidden], detail);
    if xsh.is_empty() || xsh[xsh.len() - 1] != spec.hidden {
        return bad(format!(
            "SparseMoe(paged): xs {xsh:?} 末维必须是 hidden={}",
            spec.hidden
        ));
    }
    let x2 = xs.reshape(vec![t, spec.hidden]);
    let x16 = if x2.dtype == Dtype::BF16 {
        crate::layers::cast_16(&x2, Dtype::F16)
    } else if x2.dtype == Dtype::F16 {
        x2.clone()
    } else {
        return bad(format!(
            "SparseMoe(paged): 激活只接 F16/BF16，得到 {:?}",
            x2.dtype
        ));
    };
    routed_forward_paged_impl(
        spec,
        &xsh,
        &x16,
        None,
        RouteInput::Router(router),
        layer,
        paged,
        false,
        None,
        None,
        &mut None,
    )
}

/// **预化输入版**（2026-12-09）：`x16/x32` 由 `SparseMoe::forward` 一次算好，
/// router 与 shared gate 共用（旧版每层化两遍 f32）。
pub fn routed_forward_paged_pre(
    spec: MoeSpec,
    x16: &TensorOps,
    x32: &TensorOps,
    router: &TensorOps,
    layer: &PagedExpertLayer,
    paged: &PagedSpec,
    fused: bool,
    pre_xq: Option<&TensorOps>,
) -> TensorOps {
    routed_forward_paged_impl(
        spec,
        x16.shape(),
        x16,
        Some(x32),
        RouteInput::Router(router),
        layer,
        paged,
        fused,
        pre_xq,
        None,
        &mut None,
    )
}

/// **带预化 logits 的 paged 前向**（2026-12-10，router + shared-gate 合流）：
/// `logits` 是 `[T, lstride]` F32，前 `E` 列是 router logits（末列可以是 sg
/// logit，路由不读）。合流档的调用方在 `SparseMoe::forward` 里一次算好。
#[allow(clippy::too_many_arguments)]
pub fn routed_forward_paged_pre_logits(
    spec: MoeSpec,
    x16: &TensorOps,
    logits: &TensorOps,
    lstride: usize,
    layer: &PagedExpertLayer,
    paged: &PagedSpec,
    fused: bool,
    pre_xq: Option<&TensorOps>,
    pre_wait_hook: Option<&mut dyn FnMut() -> TensorOps>,
    pre_wait_out: &mut Option<TensorOps>,
) -> TensorOps {
    routed_forward_paged_impl(
        spec,
        x16.shape(),
        x16,
        None,
        RouteInput::Logits {
            logits,
            stride: lstride,
        },
        layer,
        paged,
        fused,
        pre_xq,
        pre_wait_hook,
        pre_wait_out,
    )
}

/// **带预计算路由的 paged 前向**（P1 CPU share 用）。
///
/// `weights` / `ids` 都是 `[T·K]` F32，布局与 `route` 的输出平面相同；
/// 调用方负责 ids 的语义（CPU share 时把 CPU expert 的 id 置 `-1`，GPU
/// 的 offsets/dispatch 会跳过，不会改派到 0 号专家）。
#[allow(clippy::too_many_arguments)]
pub fn routed_forward_paged_prepared(
    spec: MoeSpec,
    xs: &TensorOps,
    weights: &TensorOps,
    ids: &TensorOps,
    layer: &PagedExpertLayer,
    paged: &PagedSpec,
) -> TensorOps {
    let xsh = xs.shape().to_vec();
    let t: usize = if xsh.is_empty() {
        0
    } else {
        xsh[..xsh.len() - 1].iter().product()
    };
    let bad = |detail: String| TensorOps::poisoned(Dtype::F16, vec![t, spec.hidden], detail);
    if xsh.is_empty() || xsh[xsh.len() - 1] != spec.hidden {
        return bad(format!(
            "SparseMoe(paged): xs {xsh:?} 末维必须是 hidden={}",
            spec.hidden
        ));
    }
    let x2 = xs.reshape(vec![t, spec.hidden]);
    let x16 = if x2.dtype == Dtype::BF16 {
        crate::layers::cast_16(&x2, Dtype::F16)
    } else if x2.dtype == Dtype::F16 {
        x2.clone()
    } else {
        return bad(format!(
            "SparseMoe(paged): 激活只接 F16/BF16，得到 {:?}",
            x2.dtype
        ));
    };
    routed_forward_paged_impl(
        spec,
        &xsh,
        &x16,
        None,
        RouteInput::Prepared { weights, ids },
        layer,
        paged,
        false,
        None,
        None,
        &mut None,
    )
}

enum RouteInput<'a> {
    Router(&'a TensorOps),
    /// **预计算 logits**（2026-12-10 router + shared-gate 合流）：`[T, stride]`
    /// F32，前 `E` 列有效。调用方已算好（合流核一发写出 `[T, E+1]`）。
    Logits {
        logits: &'a TensorOps,
        stride: usize,
    },
    Prepared {
        weights: &'a TensorOps,
        ids: &'a TensorOps,
    },
}

#[allow(clippy::too_many_arguments)]
/// **窗口档只接 K=E 全驻留**（2026-12-17 复核）——消费者级不变量。
///
/// EP 的 `id=−1` 只被「rank_plan/dispatch 跳负号 + masked combine」这一条链
/// 处理；单/多波分支（K<E）走的是 `combine`（非 masked，会读 `-1` 条目的
/// 未初始化 `disp` pos），`slot_ids` 的 GGUF 臂也直接毒化。今天靠 PagedSpec
/// 构造期那三道门（GGUF 只接 K=E / `copy()` 无 GGUF 臂 / 目录档 EP 拒）挡着；
/// 这里把它升级成消费者自己的门，将来补 GGUF 搬页核或接 EP K<E 时不会静默走错。
fn check_windowed_all_resident(spec: &MoeSpec, paged: &PagedSpec) -> Result<(), String> {
    if spec.windowed() && !paged.all_resident() {
        return Err(format!(
            "SparseMoe(paged): 专家窗口 [{}, +{}) 只接 K=E 全驻留（得 K={} / 本地 E={}）——\
             单/多波分支对 id=−1 的跳过尚未接线",
            spec.expert_base,
            spec.local_experts(),
            paged.slots,
            paged.experts
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)] // 显式参数按契约展开
fn routed_forward_paged_impl(
    spec: MoeSpec,
    xsh: &[usize],
    x16: &TensorOps,
    x32: Option<&TensorOps>,
    route: RouteInput<'_>,
    layer: &PagedExpertLayer,
    paged: &PagedSpec,
    fused: bool,
    pre_xq: Option<&TensorOps>,
    pre_wait_hook: Option<&mut dyn FnMut() -> TensorOps>,
    pre_wait_out: &mut Option<TensorOps>,
) -> TensorOps {
    let t: usize = if xsh.is_empty() {
        0
    } else {
        xsh[..xsh.len() - 1].iter().product()
    };
    let bad = |detail: String| TensorOps::poisoned(Dtype::F16, vec![t, spec.hidden], detail);
    if xsh.is_empty() || xsh[xsh.len() - 1] != spec.hidden {
        return bad(format!(
            "SparseMoe(paged): xs {xsh:?} 末维必须是 hidden={}",
            spec.hidden
        ));
    }
    if t == 0 {
        return bad("SparseMoe(paged): tokens 必须 >= 1".into());
    }
    // **EP 专家窗口**（2026-12-17）：bank / off 的 bin 数是**本地**专家数；
    // `spec.num_experts` 仍是全局路由域（router 行数）。
    if paged.experts != spec.local_experts() {
        return bad(format!(
            "SparseMoe(paged): PagedSpec.experts {} ≠ MoeSpec 本地窗口 {}（全局 E={}）",
            paged.experts,
            spec.local_experts(),
            spec.num_experts
        ));
    }
    if paged.slots < spec.top_k {
        return bad(format!(
            "SparseMoe(paged): slots {} < top_k {}（单步至少装得下一个 token 的路由）",
            paged.slots, spec.top_k
        ));
    }
    if let Err(detail) = check_windowed_all_resident(&spec, paged) {
        return bad(detail);
    }
    // **专家窗口 × CPU 腿 = 互斥**（2026-12-17 复核）：两条腿都用 `id=−1`
    // 表达「本条不由 GPU 算」，但含义不同（越窗 = 对端负责；CPU = host 负责），
    // 且窗口档的 combine 只认 masked 档（不读 CPU 回填的 parts）。
    // 目前窗口档只能走 GGUF K=E（all_resident ⇒ bridge/cpu_share 均为 None），
    // 这里把它从「构造上的巧合」改成显式不变量。
    if spec.windowed() && (layer.cpu_bridge.is_some() || layer.cpu_share.is_some()) {
        return bad(format!(
            "SparseMoe(paged): 专家窗口 [{}, +{}) 与 CPU 腿互斥（bridge={} / cpu_share={}）",
            spec.expert_base,
            spec.local_experts(),
            layer.cpu_bridge.is_some(),
            layer.cpu_share.is_some()
        ));
    }
    match paged.quant {
        PagedQuant::Fp8 => {
            if !spec.supports_fp8_bank() {
                return bad(format!(
                    "SparseMoe(paged): FP8 槽 bank 要求 hidden/inter 都是 128 的整倍，得 {}/{}",
                    spec.hidden, spec.intermediate
                ));
            }
        }
        PagedQuant::AwqG32 | PagedQuant::AwqG32A8 => {
            if !spec.hidden.is_multiple_of(64) || !spec.intermediate.is_multiple_of(64) {
                return bad(format!(
                    "SparseMoe(paged/awq): hidden/inter 必须是 64 的整倍，得 {}/{}（nibble 列对 + g32）",
                    spec.hidden, spec.intermediate
                ));
            }
        }
        PagedQuant::Gguf(tys) => {
            // 卡宽 ≡ 块宽（`vec_dot` 逐块读 ⇒ 内维必须是块宽整倍）
            for (name, ty, k) in [
                ("gate", tys.gate, spec.hidden),
                ("up", tys.up, spec.hidden),
                ("down", tys.down, spec.intermediate),
            ] {
                let (be, _) = ty.block();
                if !k.is_multiple_of(be) {
                    return bad(format!(
                        "SparseMoe(paged/gguf): {name} 内维 {k} 不是 {} 块宽 {be} 的整倍",
                        ty.name()
                    ));
                }
            }
            if paged.slots != spec.local_experts() {
                return bad(format!(
                    "SparseMoe(paged/gguf): 只接 K=E 全驻留（slots {} ≠ 本地专家 {}）",
                    paged.slots,
                    spec.local_experts()
                ));
            }
        }
    }

    let k = spec.top_k;
    let entries = t * k;
    let waves = if entries <= paged.slots {
        1
    } else {
        paged.waves()
    };
    let single = waves == 1;

    // **route 顺手写的 off 不能用**（施工清单 §12.2）：`owl_moe_router_f32` 是
    // grid=(T,1) 一 token 一 CTA，它写的 off 只是**本 CTA** 的直方图
    // （T>1 时是"最后一个 CTA 的计数"）。decode（t==1）改由下面的
    // `owl_moe_front_f32` 单 CTA 直接产出 off/disp；其余档走 `offsets` 一发。

    // **MoE 前奏三合一**（2026-12-13 W16）：decode（t == 1）+ 全驻留 + 无 CPU
    // share + Fused 档 ⇒ `route + offsets + dispatch` 一发（核内单 CTA）。
    // 老路（t > 1 / 非全驻留 / Off 档）逐字不变。
    // `norm_topk == 0` 的 f32 求和树不可复现（见核头注）⇒ 该档回落三发链。
    //
    // ⚠️ **t > 1 不要扩到本档**（2026-12-13 W23 台子实测，`moe_front_bench`
    // 多 token 档）：single-CTA 串行做 t 个 token 的 E×E 名次扫，每多一个 token
    // 线性 +5.5 µs/层，而三发链的 route 是 grid=(t,1) **并行**多 CTA、
    // 三发总价对 t=1..4 恒定 8.8 µs ⇒ t=2 反而 **+3.1 µs/层（+0.12 ms/轮）**。
    // 施工单 §40.3-C 的"verify 白付两发"前提不成立，已回滚。
    // **EP 窗口档禁用 `front`**（2026-12-17）：`owl_moe_front_f32` 的 off/disp
    // 是按**全局** E 建的直方图（单 CTA 一发做完 route+off+disp），
    // 而窗口档的 off/disp 必须是**本地** E（bank 的 bin 数）。窗口档走
    // `route → localize → rank_plan/offsets` 的老链（多两发，语义明确）。
    let windowed = spec.windowed();
    let use_front = fused
        && t == 1
        && !windowed
        && paged.all_resident()
        && layer.cpu_share.is_none()
        && spec.norm_topk_prob;

    // router（F32 权重 + F32 激活）→ 平面 [2, T·K]（权重 ‖ id）
    let mut front: Option<(TensorOps, TensorOps, TensorOps, TensorOps)> = None;
    let (weights, ids) = match route {
        RouteInput::Router(router) => {
            let x32 = match x32 {
                Some(v) => v.clone(),
                None => crate::layers::qwen4::moe::cast_f16_f32(x16),
            };
            let logits = crate::layers::qwen4::moe::router_logits(&x32, router);
            let routed = crate::layers::qwen4::moe::route(
                &logits,
                t,
                spec.num_experts,
                k,
                spec.norm_topk_prob,
            );
            (
                routed.slice_view(0, vec![entries]),
                routed.slice_view(entries, vec![entries]),
            )
        }
        RouteInput::Logits { logits, stride } => {
            if use_front {
                let (w, i, off, disp) = crate::layers::qwen4::moe::front_route_dispatch(
                    logits,
                    stride,
                    spec.num_experts,
                    k,
                    spec.norm_topk_prob,
                );
                if w.is_poisoned() {
                    return bad(format!("SparseMoe(paged/front): {:?}", w.err));
                }
                front = Some((w.clone(), i.clone(), off, disp));
                (w, i)
            } else {
                let (routed, _off_unused) = crate::layers::qwen4::moe::route_strided_off(
                    logits,
                    t,
                    spec.num_experts,
                    stride,
                    k,
                    spec.norm_topk_prob,
                );
                (
                    routed.slice_view(0, vec![entries]),
                    routed.slice_view(entries, vec![entries]),
                )
            }
        }
        RouteInput::Prepared { weights, ids } => {
            if weights.shape() != [entries] || ids.shape() != [entries] {
                return bad(format!(
                    "SparseMoe(paged/prepared): weights {:?} / ids {:?} 必须是 [{}]",
                    weights.shape(),
                    ids.shape(),
                    entries
                ));
            }
            if weights.dtype() != Dtype::F32 || ids.dtype() != Dtype::F32 {
                return bad(format!(
                    "SparseMoe(paged/prepared): weights/ids 必须是 F32，得 {:?}/{:?}",
                    weights.dtype(),
                    ids.dtype()
                ));
            }
            if weights.is_poisoned() || ids.is_poisoned() {
                return bad("SparseMoe(paged/prepared): weights/ids 已毒化".into());
            }
            (weights.clone(), ids.clone())
        }
    };

    // **EP 专家窗口本地化**（2026-12-17）：router 的 id 是**全局**专家号（0..E）；
    // bank 只驻留 `[base, base+本地 E)`。这里一次把 route 平面换成**本地**事实
    // （窗内 = (w, id−base)；越窗 = (w=0, **id=−1**)），之后 off/disp/gather
    // 都在本地域（bin 数 = 本地 E），且下游专家 GEMM **跳过负号条目**
    // —— 本 rank 只算自己那一半 entry（不为对端白算）。
    //
    // 为什么在 `bridge` / `cpu_share` 之前：那两条支路的 masked 平面也必须是
    // 本地 id（它们下游同样按本地 E 建 off），否则越窗 id 会被静默丢弃。
    let (weights, ids) = if windowed {
        let loc = crate::layers::qwen4::moe::localize(
            &weights,
            &ids,
            entries,
            spec.expert_base,
            spec.local_experts(),
        );
        if loc.is_poisoned() {
            return bad(format!("SparseMoe(paged/localize): {:?}", loc.err));
        }
        (
            loc.slice_view(0, vec![entries]),
            loc.slice_view(entries, vec![entries]),
        )
    } else {
        (weights, ids)
    };

    // **graph 内 CPU-miss 桥**（2026-12-13）：publish 一条 CTA 把 route/x
    // 写到 host-mapped 账，同时产出 masked route（CPU entry 权重/id = 0）。
    // GPU 只算 resident hit；CPU pool 在 host 上算 miss，等 hit GEMM 之后再
    // wait+combine（见函数尾）。只在 t ≤ max_t、entries ≤ max_entries 时启用；
    // 其余形状原样走纯 GPU 路径。
    // **2026-12-18 修**：static 档原来只放 t==1，verify（t=6, entries=48）因此
    // **根本没接 CPU 桥** ⇒ miss 全走 PCIe 搬页：nsys 实测 K=64 投机档
    // `owl_moe_paged_copy_awq` 占 77%、1.89 ms/层 = 75 ms/轮，而 CPU 腿只有 92 µs/层。
    // static 的 mask 读本轮 `page`（plan 写）⇒ 只要 plan 在本轮 publish 之前发射
    // （见下面 `static_plan_count`），任意 t 都能接。
    // **桥只接单波档**（2026-12-18）：`entries > slots` 时要多波（每波一套
    // plan/copy/slot_ids），而桥的契约是"本轮一次 publish/wait"（单波）。
    // 接上去会得到 944 ms/轮这种病态（K=32 实测）。超容量档退回纯 GPU 搬页。
    let bridge = layer.cpu_bridge.clone().filter(|b| {
        !paged.all_resident() && t <= b.max_t && entries <= b.max_entries && entries <= paged.slots
    });
    let mut bridge_used = bridge.clone();

    // **CPU share**（P2）：SGLang KT 的 submit 点。host-op 产出 masked
    // weights/ids（CPU entry 用 dummy 0 + weight 0），GPU 继续跑子 bank；
    // 真正的 CPU 结果在 finish 节点收割。rank1 / 最后一层 max_deferred=0
    // 不插 host-op，GPU 自己 copy host expert。
    let mut cpu_finish = None;
    // static 的 CPU mask 读本轮 page，而 page 由 plan 写 ⇒ 必须先 plan 再 publish。
    let mut static_plan_count: Option<TensorOps> = None;
    // **三合一前端**（2026-12-22）：static + 桥 + pcie_num==0 + 单波 + n≤256 +
    // max_cpu==0 的 decode/verify 快路 ⇒ 一发 `owl_moe_paged_bridge_front_f32`
    // 取代 plan + cpu_publish + slot_ids（省 2 发及其节点间隙）。
    let fused_front_ok = bridge.is_some()
        && paged.evict == EvictPolicy::Static
        && paged.pcie_num == 0
        && entries <= 256
        && entries <= paged.slots
        && matches!(paged.quant, PagedQuant::AwqG32 | PagedQuant::AwqG32A8)
        && bridge.as_ref().is_some_and(|b| b.max_cpu == 0);
    let mut front_slot: Option<(TensorOps, TensorOps, TensorOps)> = None;
    // static 的 CPU mask 读本轮 page（plan 写）⇒ 必须先 plan 再 publish；任意 t 同理。
    if bridge.is_some() && paged.evict == EvictPolicy::Static && !fused_front_ok {
        static_plan_count = Some(plan(paged, &ids, layer, entries));
    }
    let (weights, ids) = if let Some(b) = bridge.as_ref() {
        if fused_front_ok {
            let masked = TensorOps::uninit(Dtype::F32, vec![2 * entries]);
            let out_w = TensorOps::uninit(Dtype::F32, vec![entries]);
            let off = TensorOps::uninit(Dtype::F32, vec![paged.slots + 1]);
            let out_ids = paged_bridge_front(
                b,
                layer,
                paged,
                &ids,
                &weights,
                x16,
                &masked,
                &out_w,
                &off,
                t,
                entries,
                k,
                spec.hidden,
            );
            if out_ids.is_poisoned() {
                return bad(format!(
                    "SparseMoe(paged/bridge-front): 毒化 {:?}",
                    out_ids.err
                ));
            }
            front_slot = Some((out_ids, out_w, off));
            (
                masked.slice_view(0, vec![entries]),
                masked.slice_view(entries, vec![entries]),
            )
        } else {
        // **顺序锚（2026-12-21 质量事故修）**：static 档的 `cpu_publish` 读本轮
        // `page[ex]`（由 `plan` 写），必须让 kernel 的 `dep` 父亲指向 **plan 节点**
        // 本身（`&layer.state.plan_count` 只是块叶，不是 plan 的生产节点，图求值器
        // 看不到这条边）。旧码在实测中 publish 抢在 plan 前跑：首次 `page=0` 全判
        // resident ⇒ `s_used=0` 跳过 CPU，随后 plan 把 miss 标成 CPU 又被 hit 车道
        // 丢弃 ⇒ spec verify/桥档质量退化 `!`；后续轮次读的是上轮旧 page，结果
        // 依 prompt/轮次漂移。把 plan 节点挂成 `dep` 后同流 FIFO 保证“plan→publish”。
        let plan_dep = if paged.evict == EvictPolicy::Static {
            static_plan_count
                .as_ref()
                .unwrap_or(&layer.state.plan_count)
        } else {
            &layer.state.plan_count
        };
        let masked = cpu_publish(
            b,
            &weights,
            &ids,
            &layer.state.page,
            &layer.state.res_slot,
            &layer.state.res_expert,
            paged.slots,
            plan_dep,
            x16,
            t,
            k,
            spec.hidden,
            entries,
            paged.evict == EvictPolicy::Static,
        );
        if masked.is_poisoned() {
            return bad(format!(
                "SparseMoe(paged/cpu-bridge): publish 毒化 {:?}",
                masked.err
            ));
        }
        (
            masked.slice_view(0, vec![entries]),
            masked.slice_view(entries, vec![entries]),
        )
        }
    } else if let Some(share) = layer.cpu_share.clone() {
        if share.max_deferred > 0 && share.tp_rank == 0 {
            let share = std::sync::Arc::new(share);
            let submit = TensorOps::cpu_share_submit(
                std::sync::Arc::clone(&share),
                x16,
                &weights,
                &ids,
                t,
                k,
                spec.hidden,
            );
            if submit.is_poisoned() {
                return bad(format!(
                    "SparseMoe(paged/cpu-share): submit 毒化 {:?}",
                    submit.err
                ));
            }
            cpu_finish = Some((share, submit.clone()));
            (
                submit.slice_view(0, vec![entries]),
                submit.slice_view(entries, vec![entries]),
            )
        } else {
            (weights, ids)
        }
    } else {
        (weights, ids)
    };

    // **第二刀：ring prefill**（copy(b+1) 与 GEMM(b) 双流重叠）。
    if !paged.all_resident()
        && layer.ring.is_some()
        && matches!(paged.quant, PagedQuant::AwqG32 | PagedQuant::AwqG32A8)
        && t > 16
        && cpu_finish.is_none()
    {
        return routed_forward_ring_awq(&spec, paged, layer, x16, &weights, &ids, entries, t, k)
            .with_tp_role(crate::plan::rules::WeightRule::UniformRow);
    }

    // 落户 + 搬页 + 每波 dispatch/GEMM。
    //
    // - single（decode 常见）：1 波；`slot_ids` 同一次发射写 `off[K+1]`，
    //   省掉 offsets 节点；输出按 **entry 原序** 一次 combine（与全驻留同序），
    //   不需要 merged/unpermute —— 少 2 个节点 + 一个 [T·K,H] 缓冲。
    // - multi（prefill）：W 波；每波 unpermute 进 merged，最后按 entry 原序
    //   一次 combine（跨波部分和不重排，仍与全驻留逐位一致）。
    // **host-direct decode**：miss 原地读 host，不 copy/不 evict。
    if paged.evict == EvictPolicy::Host
        && t == 1
        && !paged.all_resident()
        && bridge.is_none()
        && cpu_finish.is_none()
        && matches!(paged.quant, PagedQuant::AwqG32 | PagedQuant::AwqG32A8)
    {
        return routed_single_host_direct(
            &spec, layer, paged, x16, &weights, &ids, t, entries, k, false,
        )
        .with_tp_role(crate::plan::rules::WeightRule::UniformRow);
    }

    let off_t = TensorOps::uninit(Dtype::F32, vec![paged.slots + 1]);
    let routed = if bridge.is_some()
        && paged.evict == EvictPolicy::Static
        && (static_plan_count.is_some() || front_slot.is_some())
        && entries <= paged.slots
        && matches!(paged.quant, PagedQuant::AwqG32 | PagedQuant::AwqG32A8)
    {
        // **pcie_frac 双车道**（2026-12-18）：plan 已把 kind 写进 `page`
        // （0 槽 / 1 PCIe / 2 CPU）。resident 走槽；miss 的 PCIe share 由 GPU
        // 零拷贝读 pinned host（不 copy、不 evict）；其余 miss 由 CPU 桥算，
        // 两条车道**并行**，`combine_cpu` 在尾上补 CPU 那部分。
        let pc = static_plan_count.take();
        let fs = front_slot.take();
        if pc.is_none() && fs.is_none() {
            return bad("SparseMoe(paged/bridge): 前端节点缺位".into());
        }
        two_lane_host_direct(
            &spec,
            layer,
            paged,
            x16,
            &weights,
            &ids,
            pc.as_ref(),
            fs,
            t,
            entries,
            k,
            fused,
            true,
        )
    } else if paged.all_resident() {
        // K = E：槽表即全量 bank ⇒ 不落户/不搬页（plan/copy 全省）。
        // dispatch/GEMM/combine 与 `routed_forward` 同一组节点 ⇒ FP8 档与
        // 全驻留 **逐位一致**（门在 gpu_tests::paged_all_resident_matches_full）。
        // **前奏三合一档**（2026-12-13 W16）：off/disp 由 `owl_moe_front_f32`
        // 同一发写出（单 CTA ⇒ 直方图全局；与三发链逐位同值）。
        // 老路（Off 档 / t > 1 / 有 cpu_share）仍走 offsets + dispatch。
        // **rank 档**（C 线 2026-12-13）：`entries ≤ 64`（verify 的 t≥2 档）走
        // `owl_moe_rank_plan_f32` —— 单发、**全并行**（每线程扫 n），避开 offsets
        // 的单 CTA 串行前缀；off 同样是节点真输出。与三发链逐字节相同。
        // ⚠️ 单 CTA 融合 dispatch+off 是**负结果**（measure: verify.step 9.500 →
        // 9.694）：offsets 本身串行、dispatch 靠 256 CTA 并行，合成一个 CTA 反而
        // 丢并行 ⇒ 只保留 rank 档与 front 档，不做「合并成单 CTA」。
        // **越窗条目（EP）**：id=−1 ⇒ 不铺平。`disp` 的 token 段对它们是
        // 未初始化 ⇒ 窗口档必须给**清零**缓冲（gather 读 token 0 = 合法行；
        // 值被 combine_masked 丢掉）。核内写 0 会与别的条目的 pos 写竞态。
        let disp_zero = windowed;
        let mut pre_route: Option<TensorOps> = None;
        let (off, disp) = match (&front, &cpu_finish) {
            (Some((_, _, o, d)), None) => (o.clone(), d.clone()),
            // **rank 核的 off[e] 只有 blockDim=256 个线程写**（见
            // `owl_moe_rank_plan_f32` / driver 的 `e<=256` 断言）⇒ 本地 E>256
            // 必须回落 `offsets+dispatch`（那条链支持 E≤1024）。
            _ if entries <= 64 && spec.local_experts() <= 256 && cpu_finish.is_none() => {
                // off 的 bin 数 = **本地**专家数（EP 窗口档；非窗口 = 全局 E）。
                let (disp, off, route) = if disp_zero {
                    crate::layers::qwen4::moe::rank_plan_zeroed(
                        &ids,
                        &weights,
                        spec.local_experts(),
                        entries,
                        k,
                    )
                } else {
                    crate::layers::qwen4::moe::rank_plan(
                        &ids,
                        &weights,
                        spec.local_experts(),
                        entries,
                        k,
                    )
                };
                // route 与 off/disp 同一核写出；必须显式挂在 off 之后（否则它只是
                // 该 CallDst 的 inout 参数，树里没有 rank_plan → route 的边，
                // route 可能先读未写垃圾 ⇒ gu_entry 槽号越界）。
                pre_route = Some(route.join_after(&off));
                (off, disp)
            }
            _ => {
                let off = offsets(&ids, spec.local_experts(), entries);
                let inv = TensorOps::uninit(Dtype::U32, vec![entries]);
                let disp = if disp_zero {
                    crate::layers::qwen4::moe::dispatch_zeroed(
                        &ids,
                        &weights,
                        &off,
                        &inv,
                        spec.local_experts(),
                        entries,
                        k,
                    )
                } else {
                    dispatch(&ids, &weights, &off, &inv, spec.local_experts(), entries, k)
                };
                (off, disp)
            }
        };
        // **K=E 档也折 gather**（2026-12-09）：AWQ 的 A 行按 `disp` 的 token
        // 段取；FP8 档没有 gsrc 核，仍走 gather。
        // **GGUF per-entry 档也折 gather**（2026-12-13 W16）：MMVQ 的 A 行 =
        // `src_row[entry]` ⇒ 只量化 `t` 行（decode t=1 时 1 行），gather 那发
        // 与 `[entries,H]` 打包缓冲统统省掉（逐位不变：同一行的 q8_1 相同）。
        let gguf_disp = matches!(paged.quant, PagedQuant::Gguf(_)) && entries <= paged.slots;
        let src_row = (matches!(paged.quant, PagedQuant::AwqG32 | PagedQuant::AwqG32A8)
            || gguf_disp)
            .then(|| disp.slice_view(0, vec![entries]));
        let xe = match &src_row {
            Some(_) => x16.clone(),
            None => gather(
                x16,
                &disp,
                &off,
                entries,
                spec.hidden,
                spec.local_experts(),
            ),
        };
        let slot_gate = match &layer.slot {
            PagedSlot::Fp8(s) => &s.gate,
            PagedSlot::Awq(s) => &s.gate,
            PagedSlot::Gguf(s) => &s.gate,
        };
        let ye = expert_waves(
            &spec,
            layer,
            paged,
            &xe,
            &off,
            pre_route.as_ref(),
            slot_gate,
            t,
            entries,
            Some(&ids),
            None,
            src_row.as_ref(),
            fused,
            pre_xq,
        );
        // **窗口档**：越窗条目 w=0 且 pos 未写 ⇒ 必须走 masked 档（跳过 w==0，
        // 不读未初始化 pos），否则读到垃圾 pos ⇒ 越界/NaN。
        if windowed {
            combine_masked(&ye, &disp, &weights, t, k, spec.hidden)
        } else {
            combine(&ye, &disp, t, k, spec.hidden)
        }
    } else if single {
        // ★ **两波档（刀 B；2026-12-06）**：AWQ + prefill 形态下,本波必然
        // "一部分槽命中(权重已在 VRAM)、一部分缺失(要从 host 搬)"。
        // 旧形态 = copy 覆盖全部 miss 槽 → 一条 GEMM 等**全部** copy 完才开算;
        // 本档把 GEMM 拆成 命中波/缺失波 两次发射,中间夹一条 `LaunchJoin`:
        //
        // ```text
        // plan ─► launch_route(AUX) ─► copy(miss) ─────────────┐ (支流)
        //          launch_route(COMPUTE) ─► slot_ids/dispatch/gather ─► wave_split
        //                                  ─► GEMM(hit) ─► launch_join ─► GEMM(miss)
        // ```
        //
        // 逐位判据:两波同一 tile body/同一算术,且覆盖的 dispatch 行互不相交、
        // 并集 = 全槽 ⇒ 与单波 GEMM 逐位一致（门 `awq_two_wave_matches_single_wave`）。
        // 2026-12-13：two_wave 只给 **prefill**（t>16）。decode/verify 的 T=2..16
        // 走单波 `expert_waves`（FusedGsrc/grouped），不再为每层付
        // `expert_waves_map` 的 bounds/slot_map 税；两波本是为大 chunk 的
        // copy/GEMM 重叠，decode 的 copy 量撑不起这笔固定开销。
        let plan_count = match static_plan_count.take() {
            Some(pc) => pc,
            None => plan(paged, &ids, layer, entries),
        };
        // copy 的 dep 是不解引用的执行边：用 x16（同 dtype/rank，零分配）。
        let slot_gate = copy(paged, &spec, layer, &plan_count, x16, 0, true, entries);
        let dep = slot_gate.clone();
        let out_w = TensorOps::uninit(Dtype::F32, vec![entries]);
        let ids_r = slot_ids(
            paged,
            &layer.state,
            &plan_count,
            &ids,
            &weights,
            &dep,
            &out_w,
            &off_t,
            entries,
            0,
            true,
        );
        let inv = TensorOps::uninit(Dtype::U32, vec![entries]);
        let disp = dispatch(&ids_r, &out_w, &off_t, &inv, paged.slots, entries, k);
        // decode（单波）+ AWQ：A 行由 dispatch 的 token 段给出 ⇒ 删 gather
        let src_row = matches!(paged.quant, PagedQuant::AwqG32 | PagedQuant::AwqG32A8)
            .then(|| disp.slice_view(0, vec![entries]));
        let xe = match &src_row {
            Some(_) => x16.clone(), // 基址；实际行由 src_row 取
            None => gather(x16, &disp, &off_t, entries, spec.hidden, paged.slots),
        };
        let ye = expert_waves(
            &spec,
            layer,
            paged,
            &xe,
            &off_t,
            Some(&ids),
            &slot_gate,
            t,
            entries,
            None,
            None,
            src_row.as_ref(),
            fused,
            None,
        );
        if bridge.is_some() {
            combine_masked(&ye, &disp, &weights, t, k, spec.hidden)
        } else {
            combine(&ye, &disp, t, k, spec.hidden)
        }
    } else {
        let plan_count = plan(paged, &ids, layer, entries);
        let mut merged_t = merged(entries, spec.hidden);
        let mut dep = merged_t.clone();
        // 注：2026-12-06 试过"wave 0 拆受害/安全两段 + 支流预搬 wave 1"（重叠档）——
        // 逐位正确但**实测中性**（每层 copy 7 ms vs 安全段 GEMM 3 ms，窗口装不下），
        // 刀 A 的 `src_row` 化之后与它互斥（A 行不再打包），故按纪律删掉，不留死码。
        for w in 0..waves {
            let slot_gate = copy(
                paged,
                &spec,
                layer,
                &plan_count,
                &dep,
                w,
                false,
                paged.experts,
            );
            let out_w = TensorOps::uninit(Dtype::F32, vec![entries]);
            let ids_r = slot_ids(
                paged,
                &layer.state,
                &plan_count,
                &ids,
                &weights,
                &slot_gate,
                &out_w,
                &off_t,
                entries,
                w,
                false,
            );
            // 哨兵 = `slots`（`slot_ids` 多波档的「非本波」）⇒ 显式声明：
            // 否则 `off[slots] != entries` 会被核内当成"铺平表有洞"告警
            // （内核 printf，prefill 会每波每层刷屏）。
            let off = offsets_skip(&ids_r, paged.slots, entries, paged.slots as i32);
            let inv = TensorOps::uninit(Dtype::U32, vec![entries]);
            let disp = dispatch(&ids_r, &out_w, &off, &inv, paged.slots, entries, k);
            // ★ **刀 A**（2026-12-06）：AWQ 档
            // ① A 行由 `src_row`（= `disp` 的 token 段）给出 ⇒ **删掉 gather**
            //    （一发核 + 一个 [n,H] 打包缓冲 ≈ 30 MB）；
            // ② down-GEMM 收尾**直接散射**进 merged（行映射 = `inv`）⇒ 删掉
            //    每波一发 `unpermute`。
            // FP8 档没有这两支核，仍走 gather + unpermute。
            let scatter =
                matches!(paged.quant, PagedQuant::AwqG32 | PagedQuant::AwqG32A8) && t >= 2;
            let src_row = scatter.then(|| disp.slice_view(0, vec![entries]));
            let xe = match &src_row {
                Some(_) => x16.clone(),
                None => gather(x16, &disp, &off, entries, spec.hidden, paged.slots),
            };
            // **收尾散射档**（刀 A；2026-12-06 写、2026-12-17 重开）：
            // down-GEMM 直接按 `inv` 写进 `merged`（entry 序），省掉每波一发
            // `unpermute`。旧结论「K=E vs 多波不逐位一致（未定位）」的对照组
            // 里带着 2026-12-17 修掉的 **ids 作业表覆盖 bug**（大 T 时 K=E 侧
            // 半输出为零），不可信；重开后由 `awq_ids_worktable_*`、
            // `awq_prod_geom_*`、`paged_moe_bit_identical_*` 三条门盯。
            // 收尾散射只接 **A16**：A8 的 down 走 `moe_expert_gemm_w4a8`（没有
            // scatter 变体），其 prefill 早退分支也不看 merge；FP8 更没有
            // scatter 核。⇒ 只在 AwqG32 且 t≥2 时开。
            let merge: Option<(&TensorOps, &TensorOps)> =
                (matches!(paged.quant, PagedQuant::AwqG32) && t >= 2).then_some((&merged_t, &inv));
            let ye = expert_waves(
                &spec,
                layer,
                paged,
                &xe,
                &off,
                Some(&ids_r),
                &slot_gate,
                t,
                entries,
                None,
                merge,
                src_row.as_ref(),
                false, // 多波档 = prefill（t 大）⇒ 不走 F6 快路
                None,
            );
            merged_t = if merge.is_some() {
                // 散射档：`expert_waves` 的输出**就是** merged 块（entry 序）。
                ye
            } else {
                unpermute(
                    &ye,
                    &disp,
                    &ids_r,
                    &merged_t,
                    entries,
                    spec.hidden,
                    paged.slots,
                )
            };
            dep = merged_t.clone();
        }
        combine_entries(&merged_t, &weights, t, k, spec.hidden)
    };
    // **CPU-miss 桥收割**：hit GEMM 已算完后再等 CPU；combine 核把
    // `weight·parts` 加进 routed。wait 的 target 从 host req 动态读，图可回放。
    let routed = if let Some(b) = bridge_used.take() {
        let parts = b.parts.slice_view(0, vec![entries, spec.hidden]);
        let row = b.row_dev.slice_view(0, vec![entries]);
        let weight = b.weight_dev.slice_view(0, vec![entries]);
        // **K64 重叠**：在 hit 算完、combine_cpu 自旋等待之前插入 shared gate_up
        // （hook 产出 h，作为 combine_cpu 的第二个父输入 ⇒ eval 按父序先
        // routed hit 再 h，随后才发射 combine_cpu 自旋 wait）。外层改用
        // routed-first 的 add_shared（避免顶层先求值 h），无需 Join 命令。
        let pre_dep: Option<TensorOps> = if let Some(hook) = pre_wait_hook {
            let h = hook();
            *pre_wait_out = Some(h.clone());
            Some(h)
        } else {
            None
        };
        // wait 已折进 combine 核（block thread0 自旋 done>=req）⇒ 省一发 `cpu_wait`
        // 及其节点间隙；routed 仍由 combine_masked 产 F16 ⇒ 数值/加法序不变。
        combine_cpu_rows_f32(
            &routed,
            pre_dep.as_ref().unwrap_or(&routed),
            &parts,
            &row,
            &weight,
            &b.done,
            &b.req,
            entries,
            t,
            spec.hidden,
        )
    } else if let Some((share, submit)) = cpu_finish {
        // **CPU share 收割**：等 CPU pool、GPU out + Σ weight·cpu → F16。
        TensorOps::cpu_share_finish(share, &routed, &submit, t, k, spec.hidden)
    } else {
        routed
    };
    if routed.is_poisoned() {
        return routed;
    }
    // **TP allreduce 的唯一注入点**（2026-12-07）：combine 对 rank 线性 ⇒
    // 在此求和与在每波 ye 上求和同值，但载荷只有 T·H·2B（原 T·K·H·2B 的 1/8）。
    routed.with_tp_role(crate::plan::rules::WeightRule::UniformRow)
}

/// **COMPUTE_AUX 流号**（与 `owl_cuda::state::STREAM_COMPUTE_AUX` 同源;
/// 线上只有 u8 —— 防枚举漂移,见 `cuda/src/command.rs` 的 `CaptureRoute`)。
pub(crate) const SID_COMPUTE_AUX: u8 = 3;
/// COMPUTE 流号（切回主链；同源 `STREAM_COMPUTE`）
pub(crate) const SID_COMPUTE: u8 = 1;
/// 槽 bank 的 gate 块（`copy` 的写入目标；也是 `slot_ids` 的执行边）。
///
/// 用来在"本波不搬页"时给 `slot_ids` 一个同块别名（值面等价、零新节点）。
fn slot_bank_gate(layer: &PagedExpertLayer) -> TensorOps {
    match &layer.slot {
        PagedSlot::Fp8(s) => s.gate.clone(),
        PagedSlot::Awq(s) => s.gate.clone(),
        PagedSlot::Gguf(s) => s.gate.clone(),
    }
}

/// gate/up → silu·mul → down 的**波表寻址**版（刀 B；AWQ 两波专用）。
///
/// 与 [`expert_waves`] 同结构/同算术，只是每个 GEMM 用 `bounds(2n)+slot_map(n)`
/// 寻址——`ye` 由调用方给出（两波共用一张）。
#[allow(clippy::too_many_arguments)] // 显式参数按契约展开
fn expert_waves_map(
    spec: &MoeSpec,
    layer: &PagedExpertLayer,
    paged: &PagedSpec,
    xe: &TensorOps,
    bounds: &TensorOps,
    slot_map: &TensorOps,
    ye: &TensorOps,
    row_map: &TensorOps,
    scatter: bool,
    entries: usize,
    // **已量化好的 gate/up 输入**（ring/prefill 把量化提到批外，只做一次）。
    // None ⇒ 本函数自己量化（单批调用方）。
    pre_q: Option<(&TensorOps, &TensorOps)>,
    // **顺序锚**：GEMM 的 A 侧用 `aq.route_after(anchor, COMPUTE)` ⇒ 既保留
    // 旧形「经 xb/xr 依赖 join/切流」的边，又不重复量化。
    anchor: Option<&TensorOps>,
) -> TensorOps {
    let PagedSlot::Awq(slot) = &layer.slot else {
        return TensorOps::poisoned(
            Dtype::F16,
            vec![entries, spec.hidden],
            "两波 GEMM: 槽 bank 必须是 AWQ（FP8 档走单波）".to_string(),
        );
    };
    // **W4A8 档**：激活先 per-token int8 量化，再走 int8 张量核（组 epilogue）。
    // 与 W4A16 **同一 bank**（w/s/zp 全不动）；差别只在 A 侧与算术。
    let a8 = matches!(paged.quant, PagedQuant::AwqG32A8);
    // **nsys（2026-12-20）**：ring prefill 每批都调本函数 ⇒ 旧形把 `entries`
    // （1024×8）行量化 64 遍/层（`owl_moe_quant_i8_row_f16` 3717 ms，占 compute
    // 流 78%）。调用方能预量化时给 `pre_q`（只量化一次）；单批调用方才就地量化。
    let aq_owned = if pre_q.is_none() && a8 {
        Some(crate::layers::qwen4::moe::expert_gemm::moe_quant_i8_row(
            xe,
            entries,
            spec.hidden,
        ))
    } else {
        None
    };
    let (aq, aqs): (Option<&TensorOps>, Option<&TensorOps>) = match pre_q {
        Some((q, sc)) => (Some(q), Some(sc)),
        None => match aq_owned.as_ref() {
            Some((q, sc)) => (Some(q), Some(sc)),
            None => (None, None),
        },
    };
    let gemm = |x: &TensorOps,
                xs: Option<&TensorOps>,
                w: &TensorOps,
                s: &TensorOps,
                z: &TensorOps,
                rows: usize,
                cols: usize| {
        if let Some(xs) = xs {
            crate::layers::qwen4::moe::expert_gemm::moe_expert_gemm_w4a8_map(
                None,
                x,
                xs,
                bounds,
                w,
                s,
                z,
                slot_map,
                &no_row_map(),
                &no_src_row(),
                false,
                false,
                entries,
                rows,
                cols,
                paged.slots,
            )
        } else {
            moe_expert_gemm_w4a16_map(
                x,
                bounds,
                w,
                s,
                z,
                slot_map,
                entries,
                rows,
                cols,
                paged.slots,
            )
        }
    };
    let a_in_owned = match (aq, anchor) {
        (Some(q), Some(d)) => Some(q.route_after(d, SID_COMPUTE)),
        (None, Some(d)) => Some(xe.route_after(d, SID_COMPUTE)),
        _ => None,
    };
    let a_in = a_in_owned.as_ref().or(aq).unwrap_or(xe);
    let gate = gemm(
        a_in,
        aqs,
        &slot.gate,
        &slot.gate_scale,
        &slot.gate_zp,
        spec.intermediate,
        spec.hidden,
    );
    let up = gemm(
        a_in,
        aqs,
        &slot.up,
        &slot.up_scale,
        &slot.up_zp,
        spec.intermediate,
        spec.hidden,
    );
    let act = silu_mul_map(
        &gate,
        &up,
        bounds,
        slot_map,
        entries,
        spec.intermediate,
        paged.slots,
    );
    // **down 一律走 f16 map GEMM**（2026-12-20，nsys 定谳）：A8 档原先把 `act`
    // （`entries` 行，只有本批专家的行有效）整段量化一遍 —— 每层 64 批 ⇒ 64 次
    // 全量 `owl_moe_quant_i8_row_f16`（743 ms/请求）。改成 f16 输入后 ① 省掉
    // 全部 down 量化；② A 侧不再需要 int8 缓冲。GEMM 本身是 3.8% 的小项
    // （429 ms 全程），f16 与 int8 张量核的差远小于省下的量化。
    let out_gemm = if a8 {
        // **只量化 bounds 行**（2026-12-20）：旧形每批量化整张 [entries, inter]，
        // 3 波/层 = 12.6M 元素；map 版按 mask 早退，有效行逐位同式。
        let (dq, dqs) = crate::layers::qwen4::moe::expert_gemm::moe_quant_i8_row_map(
            &act,
            bounds,
            slot_map,
            entries,
            spec.intermediate,
            paged.slots,
        );
        crate::layers::qwen4::moe::expert_gemm::moe_expert_gemm_w4a8_map(
            Some(ye),
            &dq,
            &dqs,
            bounds,
            &slot.down,
            &slot.down_scale,
            &slot.down_zp,
            slot_map,
            row_map,
            &no_src_row(),
            scatter,
            false,
            entries,
            spec.hidden,
            spec.intermediate,
            paged.slots,
        )
    } else {
        moe_expert_gemm_w4a16_map_dst(
            ye,
            &act,
            bounds,
            &slot.down,
            &slot.down_scale,
            &slot.down_zp,
            slot_map,
            row_map,
            &no_src_row(),
            scatter,
            false,
            entries,
            spec.hidden,
            spec.intermediate,
            paged.slots,
        )
    };

    // **不在此标 TP allreduce**（2026-12-07 结构修复）：本输出是
    // `[entries=T·K, hidden]` 的每波部分和，标在这里 ⇒ 每次 AR 搬 T·K·H·2B
    // （T=1024 时 33.5 MB，顶死 32 MiB 单槽 ⇒ TP2 chunk 被卡在 1024）。
    // AR 统一标在 `routed_forward*` 的 **combine 之后**（T·H·2B，少 8 倍）。
    out_gemm
}

/// **第二刀：ring prefill 前向**（2026-12-12）。
///
/// resident K 槽照旧；host expert 按 `batch_slots = ring.slots/2` 分批进
/// 两个 ring 半区。copy(b+1) 在 AUX，GEMM(b) 在 COMPUTE：
///
/// ```text
/// copy0(AUX) → join0 → resident GEMM(COMPUTE)
///            → copy1(AUX) 与 resident GEMM 并行
/// batch b:  join(b) → bounds/slot_map → GEMM(b) [COMPUTE]
///           copy(b+1) 的 dep = GEMM(b-1)（半区已空）[AUX]
/// ```
///
/// 所有段写同一张 dispatch 序 `ye`，最后 `combine` 一次；不需要
/// unpermute / merged / combine_entries。
#[allow(clippy::too_many_arguments)] // 显式参数按契约展开
fn routed_forward_ring_awq(
    spec: &MoeSpec,
    paged: &PagedSpec,
    layer: &PagedExpertLayer,
    x16: &TensorOps,
    weights: &TensorOps,
    ids: &TensorOps,
    entries: usize,
    t: usize,
    k: usize,
) -> TensorOps {
    let ring = layer.ring.as_ref().expect("ring path 需要 ring");
    if spec.windowed() {
        // ring 路径的 off/disp/映射按 `spec.num_experts`（全局）建；EP 窗口档
        // 尚未接（AWQ 的 EP 也不是当前里程碑）⇒ 响亮拒，不静默走错域。
        return TensorOps::poisoned(
            Dtype::F16,
            vec![t, spec.hidden],
            format!(
                "ring prefill: 专家窗口 [{}, +{}) 未接线（本路径按全局 E={} 建 off）",
                spec.expert_base,
                spec.local_experts(),
                spec.num_experts
            ),
        );
    }
    if ring.slots < 2 || !ring.slots.is_multiple_of(2) {
        return TensorOps::poisoned(
            Dtype::F16,
            vec![t, spec.hidden],
            format!("ring prefill: R={} 必须是 >=2 的偶数", ring.slots),
        );
    }
    let e = spec.num_experts;
    // ── **prefill CPU share**（2026-12-20）：ring.host_experts 尾部 cpu_experts
    // 个专家由 CPU 池算（host bank 直读、零 PCIe），前段 gpu_host_n 个仍走
    // GPU ring 拷贝。条件：配了 cpu_bridge + prefill 缓冲，且 t ≤ max_t。
    let host_n = ring.host_experts.shape()[0];
    // **CPU share 静态切分**：GPU ring 只搬固定 G 个 host expert（动态档 =
    // 本轮最重的 G 个非驻留路由专家；静态档 = host_experts 前缀），
    // 尾部 cpu_experts 个交 CPU 池。
    let share_host_n = host_n.saturating_sub(ring.cpu_experts);
    let share_on = ring.cpu_experts > 0
        && ring.cpu_flag.is_some()
        && share_host_n > 0
        && matches!(paged.quant, PagedQuant::AwqG32A8)
        && layer
            .cpu_bridge
            .as_ref()
            .and_then(|b| b.prefill.as_ref())
            .is_some_and(|pf| t > 0 && t <= pf.max_t);
    // `share_on=false`（t > max_t）时不能沿用「尾部交 CPU」的 G=host_n−cpu_experts：
    // CPU 腿没启用，尾部那 cpu_experts 个 host expert 必须全部由 GPU ring 搬/算。
    // 旧码把 gpu_host_n 固定成 host_n−cpu_experts，t>max_t 时静默漏掉尾部专家。
    // **小 t 斜坡**：share_on 时 GPU ring 只搬 `g_dyn` 个专家（≤ G_cap），
    // 小 chunk 按 `ceil(G_cap * t / ramp)` 缩小（ramp=0 = 恒 G_cap），避免
    // t=64 这类小 chunk 仍付满额 1.46ms/层 ring copy 税；`share_on=false`
    // 时必须搬全部 host_n（旧 bug 已修：尾部 cpu_experts 也不能漏）。
    let g_cap = if share_on { share_host_n } else { host_n };
    let gpu_host_n = if share_on {
        prefill_ring_gpu_experts(t, g_cap)
    } else {
        host_n
    };
    let mut wait_ctx: Option<(
        std::sync::Arc<crate::layers::qwen4::moe::cpu_bridge::CpuBridgeLayer>,
        std::sync::Arc<crate::layers::qwen4::moe::cpu_bridge::PrefillShare>,
        TensorOps,
    )> = None;
    let weights_gpu;
    let ids_gpu;
    let masked_owned: Option<TensorOps>;
    let experts_src: TensorOps;
    let off;
    let disp;
    let xe;
    if share_on {
        let b = layer.cpu_bridge.as_ref().expect("share_on 需要 cpu_bridge");
        let pf = b.prefill.as_ref().expect("share_on 需要 prefill 缓冲");
        let flag = ring
            .cpu_flag
            .as_ref()
            .expect("share_on 需要 cpu_flag")
            .clone();
        // 1) 路由选择（dynamic）：按本轮路由行数挑 g_dyn 个最重非驻留专家留
        //    GPU、其余进 cpu_flag；select 不依赖 x，先算好给量化核做行过滤。
        //    2) x16 → host-mapped QuantAct：只量化「有 CPU entry」的行（无则跳过）。
        //    3) publish 以 qdep 为 dep，保证 host xq 落完才 req++ 唤醒 CPU。
        let dep_for_publish;
        if let Some(sl) = ring.stream_list.as_ref() {
            if sl.shape() != [g_cap] || sl.dtype != Dtype::U32 {
                return TensorOps::poisoned(
                    Dtype::F16,
                    vec![t, spec.hidden],
                    format!(
                        "ring prefill(dynamic): stream_list {:?}/{:?} 必须是 [{g_cap}] U32",
                        sl.shape(),
                        sl.dtype
                    ),
                );
            }
            let off0 = offsets(ids, e, entries);
            // 注意第 8 参是**槽数**（res_expert 长度 / res_slot 的合法域），
            // 不是 top_k（投机 T>1 时两者不同）。
            let sl_alias = select_cpu(
                &off0,
                &layer.state.res_slot,
                &layer.state.res_expert,
                &flag,
                sl,
                e,
                paged.slots,
                gpu_host_n,
            );
            if sl_alias.is_poisoned() {
                return TensorOps::poisoned(
                    Dtype::F16,
                    vec![t, spec.hidden],
                    format!("ring prefill(select_cpu): {:?}", sl_alias.err),
                );
            }
            let qdep = quant_act_host(
                x16,
                ids,
                &flag,
                &pf.xq_x,
                &pf.xq_scale,
                &pf.xq_sum,
                &sl_alias,
                t,
                spec.hidden,
                k,
                e,
            );
            if qdep.is_poisoned() {
                return TensorOps::poisoned(
                    Dtype::F16,
                    vec![t, spec.hidden],
                    format!("ring prefill(quant_act_host): {:?}", qdep.err),
                );
            }
            experts_src = sl_alias;
            dep_for_publish = qdep;
        } else {
            let qdep = quant_act_host(
                x16,
                ids,
                &flag,
                &pf.xq_x,
                &pf.xq_scale,
                &pf.xq_sum,
                &ring.host_experts,
                t,
                spec.hidden,
                k,
                e,
            );
            if qdep.is_poisoned() {
                return TensorOps::poisoned(
                    Dtype::F16,
                    vec![t, spec.hidden],
                    format!("ring prefill(quant_act_host): {:?}", qdep.err),
                );
            }
            experts_src = ring.host_experts.clone();
            dep_for_publish = qdep;
        }
        // 4) masked route + 共享 host 账 + 每层 n/req++（排在 quant 之后）
        let masked = prefill_publish(
            ids,
            weights,
            &flag,
            &dep_for_publish,
            &pf.weight,
            &pf.expert,
            &b.n,
            &b.req,
            entries,
            k,
            e,
        );
        if masked.is_poisoned() {
            return TensorOps::poisoned(
                Dtype::F16,
                vec![t, spec.hidden],
                format!("ring prefill(cpu-share): publish 毒化 {:?}", masked.err),
            );
        }
        weights_gpu = masked.slice_view(0, vec![entries]);
        ids_gpu = masked.slice_view(entries, vec![entries]);
        masked_owned = Some(masked);
        wait_ctx = Some((std::sync::Arc::clone(b), std::sync::Arc::clone(pf), flag));
        off = offsets(&ids_gpu, e, entries);
        let inv = TensorOps::uninit(Dtype::U32, vec![entries]);
        disp = dispatch(&ids_gpu, &weights_gpu, &off, &inv, e, entries, k);
        xe = gather(x16, &disp, &off, entries, spec.hidden, e);
    } else {
        weights_gpu = weights.clone();
        ids_gpu = ids.clone();
        masked_owned = None;
        experts_src = ring.host_experts.clone();
        off = offsets(ids, e, entries);
        let inv = TensorOps::uninit(Dtype::U32, vec![entries]);
        disp = dispatch(ids, weights, &off, &inv, e, entries, k);
        xe = gather(x16, &disp, &off, entries, spec.hidden, e);
    }
    let _ = (&masked_owned, &ids_gpu);
    // map GEMM 的 A 必须是 **dispatch 序打包** 的 `xe [entries,H]`（它用
    // bounds 的 m 同时索引 A 行与输出行）。ring 路径原先直接传 x16 [T,H]
    // ⇒ m ≥ T 时越界读垃圾（实测 row52 = NaN）。
    // `ye` 必须清零：resident / host 各只写自己命中的 dispatch 行，
    // map GEMM 对空槽早退（不写零）⇒ uninit 会把 slab 垃圾/NaN 带进 combine。
    let ye = TensorOps::zeros(Dtype::F16, vec![entries, spec.hidden]);

    // resident：现有 K 槽，map 从 res_slot/res_expert 生成。
    let rb = TensorOps::uninit(Dtype::F32, vec![2 * paged.slots]);
    let rs = TensorOps::uninit(Dtype::U32, vec![paged.slots]);
    let _rmap = map_from_list(
        &layer.state.res_expert,
        &layer.state.res_slot,
        &off,
        &rb,
        &rs,
        paged.slots,
        paged.slots,
        0,
        paged.slots,
        0,
        true,
    );
    // map 是**副作用核**：它写 `rb/rs`，但 GEMM 只把 `rb/rs` 当值父。
    // 必须把 map 节点显式拴进 GEMM 的求值链，否则 map 永远不发射
    // （`rb/rs` 只是未初始化 scratch ⇒ 全零/垃圾）。
    //
    // ⚠️ 流归属：copy0 已切到 AUX；map/resident 必须在**同一个 AUX 支流**
    // 上、由后面的 `launch_join` 一并等掉。若这里 `route(COMPUTE)`，map 会
    // 留在 AUX 而 resident GEMM 在 COMPUTE 读它 —— 切回 COMPUTE 是纯切换，
    // 不建等待边 ⇒ 读到未写值（实测 NaN/0）。
    // resident 的 map/GEMM 走 COMPUTE，与 copy0（AUX）并行；map 先于 copy
    // 发射，故 `dep0` 以它为顺序锚（见下）。
    let xr = xe.route_after(&_rmap, SID_COMPUTE);
    // **gate/up 输入量化提到批外**（2026-12-20）：所有批 + resident 用同一份
    // `xe`，量化一次就够（旧形每批一次 ⇒ 每层 64 遍，nsys 3717 ms）。
    let pre_q = if matches!(paged.quant, PagedQuant::AwqG32A8) {
        Some(crate::layers::qwen4::moe::expert_gemm::moe_quant_i8_row(
            &xe,
            entries,
            spec.hidden,
        ))
    } else {
        None
    };
    let pre_q_ref = pre_q.as_ref().map(|(q, sc)| (q, sc));
    let _resident = expert_waves_map(
        spec,
        layer,
        paged,
        &xr,
        &rb,
        &rs,
        &ye,
        &no_row_map(),
        false,
        entries,
        pre_q_ref,
        Some(&xr),
    );

    // host：临时 ring layer + ring spec；只换 slot bank / slots。
    let ring_layer = PagedExpertLayer {
        host: layer.host.clone(),
        slot: PagedSlot::Awq(ring.awq.clone()),
        state: layer.state.clone(),
        ring: None,
        cpu_share: None,
        cpu_bridge: None,
    };
    let mut ring_spec = paged.clone();
    ring_spec.slots = ring.slots;
    // R/2 双半区 ping-pong（copy(b+1) 与 comp(b) 重叠）；host 少于半区时一批。
    let batch_slots = gpu_host_n.min(ring.slots / 2).max(1);
    let n_batch = gpu_host_n.div_ceil(batch_slots);

    // copy0：AUX；resident 与它并行（gpu_host_n == 0 时没有 copy）。
    // 先把 resident 的 map 在 COMPUTE 上发掉，再切 AUX 发 copy0：
    // resident GEMM（COMPUTE）与 copy0（AUX）真正并行，join 再收口。
    let mut copies: Vec<TensorOps> = Vec::with_capacity(n_batch);
    if n_batch > 0 {
        // **次序锚（2026-12-21 质量事故修）**：`xe`（dispatch/gather 链）第一次被求值
        // 若是在 `copy0` 之后，会落在 AUX（`route_after` 的父先求值、后换流）而
        // `pre_q`/resident GEMM 在 COMPUTE 读它 —— 跨流无等待 ⇒ 读到零/旧值（实测
        // R>=24 大几何全部输出零/NaN）。这里用**独立**的 `ready` 节点在 fork 前
        // 把 `_rmap + xe` 全求值在 COMPUTE；`xr` 仍单独保留，供 resident 求值时
        // 从 AUX 切回 COMPUTE（若复用同一 Route 节点，CSE 命中后不会再发换流）。
        let ready = xe.route_after(&_rmap, SID_COMPUTE);
        let dep0 = x16.route_after(&ready, SID_COMPUTE_AUX);
        copies.push(copy_ring_awq(
            spec,
            paged,
            layer,
            &experts_src,
            0,
            batch_slots.min(gpu_host_n),
            0,
            &dep0,
        ));
    }
    let mut done = _resident.clone();
    // copy(b+1) 的「切回 COMPUTE」锚：必须作为下一轮 join 的 keep 先求值，
    // 否则 comp(b) 会在 AUX 上发射（copy 刚切走），失去与 copy(b+1) 的重叠。
    let mut route_back: Option<TensorOps> = None;
    for b in 0..n_batch {
        let start_idx = b * batch_slots;
        let count = batch_slots.min(gpu_host_n - start_idx);
        let hb = TensorOps::uninit(Dtype::F32, vec![2 * ring.slots]);
        let hs = TensorOps::uninit(Dtype::U32, vec![ring.slots]);
        let _hmap = map_from_list(
            &experts_src,
            &layer.state.res_slot,
            &off,
            &hb,
            &hs,
            gpu_host_n,
            ring.slots,
            start_idx,
            count,
            (b % 2) * batch_slots,
            false,
        );
        // **合口在 GEMM 之前**：等待当前 AUX 支流（copy b）并切回 COMPUTE。
        // `keep` 顺序 = [route_back(b-1), done(b-1), resident, map(b)]：
        //  - route_back 把上一轮 copy(b) 之后的发射路由切回 COMPUTE；
        //  - done 是 comp(b-1)，必须在 COMPUTE 上发射；
        //  - resident/map 是写 `ye/hb/hs` 的副作用树。
        // `done` 也保证前面批次不会变成死节点。
        let mut keep: Vec<&TensorOps> = Vec::with_capacity(4);
        if let Some(rb) = &route_back {
            keep.push(rb);
        }
        keep.push(&done);
        keep.push(&_resident);
        keep.push(&_hmap);
        let joined = x16.join_after_keep(&copies[b], &keep);
        let xb = xe.route_after(&joined, SID_COMPUTE);
        let comp = expert_waves_map(
            spec,
            &ring_layer,
            &ring_spec,
            &xb,
            &hb,
            &hs,
            &ye,
            &no_row_map(),
            false,
            entries,
            pre_q_ref,
            Some(&xb),
        );
        done = comp.clone();
        // 下一批发到 AUX：dep = join(b)，保证 copy(b+1) 在 join(b) 之后
        // 才启动（否则 join(b) 会把它一起等掉）。route_back 随后切回
        // COMPUTE，comp(b) 与 copy(b+1) 在两条流上重叠；copy(b+1) 写
        // 的半区由 join(b) 在 COMPUTE 上的事件保证晚于 comp(b-1)。
        if b + 1 < n_batch {
            let h = (b + 1) % 2;
            let dep = x16.route_after(&joined, SID_COMPUTE_AUX);
            let copy = copy_ring_awq(
                spec,
                paged,
                layer,
                &experts_src,
                (b + 1) * batch_slots,
                batch_slots.min(gpu_host_n - (b + 1) * batch_slots),
                h * batch_slots,
                &dep,
            );
            route_back = Some(x16.route_after(&copy, SID_COMPUTE));
            copies.push(copy);
        }
    }
    // 所有段都写同一张 dispatch 序 `ye`；`done` 已是最后一次 down GEMM
    // 的别名（COMPUTE），直接 combine。旧 `ye.join_after(&done)` 在 COMPUTE
    // 上再 join 一次，必然撞「没有待合口的支流」。
    if let Some((b, pf, flag)) = wait_ctx {
        // GPU 路：CPU entry 的 route_w=0 ⇒ combine_masked 跳过（不读未初始化 pos）
        let pre = combine_masked(&done, &disp, &weights_gpu, t, k, spec.hidden);
        if pre.is_poisoned() {
            return pre;
        }
        let waited = cpu_wait(&b, &pre, 0);
        let parts = pf.parts.slice_view(0, vec![entries, spec.hidden]);
        // 注意：ids/weights 必须是**原始**路由平面（CPU entry 的 masked 版是
        // (w=0, id=-1)，拿它进来 CPU 行永远加不上）。
        combine_cpu_prefill(
            &pre,
            ids,
            weights,
            &flag,
            &parts,
            &waited,
            t,
            k,
            spec.hidden,
            e,
        )
    } else {
        combine(&done, &disp, t, k, spec.hidden)
    }
}

/// gate/up → silu·mul → down（每波一次；down 的行并行部分和**不**标 AR）。
#[allow(clippy::too_many_arguments)]
fn expert_waves(
    spec: &MoeSpec,
    layer: &PagedExpertLayer,
    paged: &PagedSpec,
    xe: &TensorOps,
    off: &TensorOps,
    // 每 entry 的专家号（F32；全驻留档 slot == expert）。GGUF 的 per-entry 档
    // 用它直接定位槽；其它档不用。
    route: Option<&TensorOps>,
    slot_gate: &TensorOps,
    t: usize,
    entries: usize,
    ids: Option<&TensorOps>,
    merge: Option<(&TensorOps, &TensorOps)>, // (merged, inv) ⇒ down GEMM 收尾散射
    src_row: Option<&TensorOps>,             // Some ⇒ A 行由 src_row 给出（免 gather）
    _fused: bool,                             // MoeFusion::Fused（F6 快路）
    pre_xq: Option<&TensorOps>,              // Some ⇒ 专家输入 q8_1 已由 HC 融合核产出
) -> TensorOps {
    match &layer.slot {
        // **GGUF 块字节档**（2026-12-13）：一 entry 一发 MMVQ，三发成一条链：
        //   xq = q8_1(xe) → gate/up（同 xq）→ silu_mul → q8_1(act) → down
        // 权重零解量化驻留；`off[]` 是分组派发区间（一槽一支流）。
        PagedSlot::Gguf(slot) => {
            use crate::layers::qwen4::moe::expert_gemm::{
                expert_gguf_gemm, expert_gguf_gemm_disp, gguf_quant_act_f16,
            };
            let PagedQuant::Gguf(tys) = paged.quant else {
                return TensorOps::poisoned(
                    Dtype::F16,
                    vec![entries, spec.hidden],
                    "GGUF 槽 bank 与 PagedSpec.quant 不一致（构造期失守）".to_string(),
                );
            };
            let sr = src_row;
            // **dispatch 序 per-entry 档**（2026-12-13 W1；生产档）：`grid.y = entries`，
            // 槽号由核内 `upper_bound(off, entry)` 得出 —— 与 grouped 档同参数表、
            // 同输出序（dispatch 序），只是把「256 列空 CTA」换成「一条 entry 一列」。
            //
            // 台子定谳（`crates/kernels/tests/gguf_expert_bench.rs`，生产形状 entries=8）：
            // gate/up 28.4→7.7 µs、down 99.7→10.4 µs；grouped 档在 decode 下
            // 96.9% 的 CTA 属于空槽（一步只有 8 条 entry）。
            //
            // 判据：**entries ≤ 槽数** 才走本档 —— prefill（entries = T·K，可上万）
            // 仍用 grouped：一列 CTA 顺序吃自己的 entry，权重行在 L1/L2 里复用。
            // ⚠️ 判据里的 `paged.slots` 是**本地**专家数：EP（E=128）把
            // per-entry↔mma 的切换点从 T=33 挪到 **T=17**（top_k=8）⇒ 同一条
            // 中短 prompt 在 TP2 与单卡上会走不同算术核（mmvq vs mmq）。
            // 数值上没问题（两条臂各有门），但跨配置对比要记住这个分叉。
            let disp = paged.all_resident() && entries <= paged.slots;
            // **prefill 走 MMA 档**（2026-12-13 W3）：`entries > slots` 时 grouped
            // 标量档每发只有 4.1 TFLOPS（每条 entry 重读整行权重），而
            // `mul_mat_q` 的 MoE 分支按专家 tile 吃权重（dense prefill 同族档）。
            // 判据 = 型已实例化 + 几何整除；缺一回落 grouped（**不静默改语义**）。
            let mma = !disp
                && owl_kernels::family::gguf::expert_mmq_ok(
                    tys.gate,
                    spec.intermediate,
                    spec.hidden,
                )
                && owl_kernels::family::gguf::expert_mmq_ok(
                    tys.down,
                    spec.hidden,
                    spec.intermediate,
                );
            let route_pre = route;
            if mma {
                use crate::layers::qwen4::moe::expert_gemm::{
                    expert_gguf_bounds, expert_gguf_ids, expert_gguf_mmq_jt, expert_gguf_mmq_jtb,
                    gguf_quant_act_mmq,
                };
                // **多 J 分档档（P8，2026-12-13 W14）**：核内按本专家行数选列窗
                // （72/136/208），热专家的权重块只读一遍。P7 的单 J 档在
                // `col_diff > J` 时会把该专家的权重 tile 整块重读 —— 台子 + nsys
                // 定谳生产总流量是下限的 1.78×（每发双峰 305…856 µs）。
                // `m_pad` 必须按**最大档**留足（尾窗整窗读 J 行 A/ids）。
                let m_pad = owl_kernels::family::gguf::expert_mmq_m_pad(
                    entries,
                    owl_kernels::family::gguf::EXPERT_MMQ_JTB_J_MAX,
                );
                let bounds = expert_gguf_bounds(off, paged.slots);
                let ids = expert_gguf_ids(m_pad);
                // **激活只量化一次**（2026-12-13 W8）：gate 与 up 共享同一个 `xe`、
                // 同一型（IQ4_XS）⇒ 一次 q8_1_mmq 够用。
                let xq_gate = gguf_quant_act_mmq(xe, entries, m_pad, spec.hidden, tys.gate);
                // **按型选档**（2026-12-13 W14 实测）：IQ4_XS 的 compute 权较轻
                // （台子标定 0.706×）⇒ 多 J 分档是净赚（gate/up 设备账 86.5→75.0 ms）；
                // Q4_K（down）compute 权更重 ⇒ 分档反而亏（35.4→42.2 ms）⇒ 保持 J=72。
                // 两条档位用**同一个 m_pad**（按最大档留足）：jt 档多拿的余量无害。
                let run = |w: &TensorOps, ty, rows: usize, cols: usize| {
                    if ty == crate::formats::gguf::GgmlTy::Iq4Xs {
                        expert_gguf_mmq_jtb(
                            w,
                            ty,
                            &xq_gate,
                            &bounds,
                            &ids,
                            entries,
                            m_pad,
                            rows,
                            cols,
                            paged.slots,
                        )
                    } else {
                        expert_gguf_mmq_jt(
                            w,
                            ty,
                            &xq_gate,
                            &bounds,
                            &ids,
                            entries,
                            m_pad,
                            rows,
                            cols,
                            paged.slots,
                            owl_kernels::family::gguf::EXPERT_MMQ_J_MID,
                        )
                    }
                };
                let gate = run(&slot.gate, tys.gate, spec.intermediate, spec.hidden);
                let up = run(&slot.up, tys.up, spec.intermediate, spec.hidden);
                let act = silu_mul(&gate, &up);
                // down 的 A 是中间结果（dispatch 序）⇒ 重新量化一次
                let xq_down = gguf_quant_act_mmq(&act, entries, m_pad, spec.intermediate, tys.down);
                // down 按型选档（同 `run` 的律）：IQ4_XS 走多档，其余保持 J=72。
                return if tys.down == crate::formats::gguf::GgmlTy::Iq4Xs {
                    expert_gguf_mmq_jtb(
                        &slot.down,
                        tys.down,
                        &xq_down,
                        &bounds,
                        &ids,
                        entries,
                        m_pad,
                        spec.hidden,
                        spec.intermediate,
                        paged.slots,
                    )
                } else {
                    expert_gguf_mmq_jt(
                        &slot.down,
                        tys.down,
                        &xq_down,
                        &bounds,
                        &ids,
                        entries,
                        m_pad,
                        spec.hidden,
                        spec.intermediate,
                        paged.slots,
                        owl_kernels::family::gguf::EXPERT_MMQ_J_MID,
                    )
                };
            }
            // **A 行由 `src_row` 给出时只量化 `t` 行**（2026-12-13 W16）：decode
            // t=1 ⇒ 1 行（8 条 entry 共用同一个 token 行），prefill 不带
            // src_row ⇒ 仍 `entries` 行。gate/up 共享同一份 q8_1。
            let (a_src, a_rows) = match sr {
                Some(_) => (xe, t),
                None => (xe, entries),
            };
            let gemm = |xq: &TensorOps,
                        w: &TensorOps,
                        ty: crate::formats::gguf::GgmlTy,
                        rows: usize,
                        cols: usize,
                        sr: Option<&TensorOps>,
                        xq_rows: usize| {
                if disp {
                    expert_gguf_gemm_disp(
                        w,
                        ty,
                        off,
                        sr,
                        xq,
                        entries,
                        xq_rows,
                        rows,
                        cols,
                        cols,
                        paged.slots,
                        0,
                        rows,
                    )
                } else {
                    expert_gguf_gemm(
                        w,
                        ty,
                        off,
                        sr,
                        xq,
                        entries,
                        rows,
                        cols,
                        cols,
                        paged.slots,
                        0,
                        rows,
                    )
                }
            };
            let xq = match pre_xq {
                Some(q)
                    if q.dtype() == Dtype::U8
                        && q.shape() == [a_rows, spec.hidden / 32 * 36] =>
                {
                    q.clone()
                }
                _ => gguf_quant_act_f16(a_src, a_rows, spec.hidden),
            };
            // **gate|up 一发（silu + 量化烘在内）**（2026-12-13 W23 = §40.3-B）：
            // 旧路四发（gate MMVQ / up MMVQ / silu_mul / quant_act）里的后三发
            // 只搬 8 KB、成本全是每发的斜坡+排空 ⇒ 合成一发（省 3 发/层/步，
            // 两条权重流在同一 k 循环里交织）。
            // 只在 **disp 档**（槽号由 `off[]` 二分，`entries ≤ slots`）且
            // 型相等/已实例化/rows 整块时启用；否则回旧四发路（不静默改语义）。
            // **route 表**（M5-g/i）：`off[]` 反查一次，gate|up 与 down 复用。
            // 两条路都靠它去掉"每 CTA 一次二分"（台子：40.6→28.5 / 56→36.9 µs）。
            let route = (disp && ROUTE_DOWN).then(|| {
                match route_pre {
                    Some(r) if r.dtype() == Dtype::F32 && r.shape() == [entries] => {
                        r.clone()
                    }
                    _ => crate::layers::qwen4::moe::expert_gemm::moe_route_from_off(
                        off,
                        entries,
                        paged.slots,
                    ),
                }
            });
            let fused_gu = disp
                && crate::layers::qwen4::moe::expert_gemm::gu_disp_supported(
                    tys.gate,
                    tys.up,
                    spec.intermediate,
                );
            let xq2 = if let (true, Some(route_ref)) = (fused_gu, route.as_ref()) {
                crate::layers::qwen4::moe::expert_gemm::expert_gguf_gemm_gu_entry(
                    &slot.gate,
                    &slot.up,
                    tys.gate,
                    route_ref,
                    sr,
                    &xq,
                    entries,
                    a_rows,
                    spec.intermediate,
                    spec.hidden,
                    spec.hidden,
                    paged.slots,
                )
            } else if fused_gu {
                crate::layers::qwen4::moe::expert_gemm::expert_gguf_gemm_gu_disp(
                    &slot.gate,
                    &slot.up,
                    tys.gate,
                    off,
                    sr,
                    &xq,
                    entries,
                    a_rows,
                    spec.intermediate,
                    spec.hidden,
                    spec.hidden,
                    paged.slots,
                )
            } else {
                let gate = gemm(
                    &xq,
                    &slot.gate,
                    tys.gate,
                    spec.intermediate,
                    spec.hidden,
                    sr,
                    a_rows,
                );
                let up = gemm(
                    &xq,
                    &slot.up,
                    tys.up,
                    spec.intermediate,
                    spec.hidden,
                    sr,
                    a_rows,
                );
                let act = silu_mul(&gate, &up);
                // down 的 A 是中间结果（dispatch 序）⇒ 重新量化；不再套 src_row
                gguf_quant_act_f16(&act, entries, spec.intermediate)
            };
            // **A/B 开关**（M5-g）：`true` = 走 route+entry；`false` = 老 disp（二分）。
            const ROUTE_DOWN: bool = true;
            // **down 档改走 `entry` 档 + `route` 表**（2026-12-16 M5-g）：
            // 旧路 `disp` 的槽号是**每个 CTA 自己**用 `off[]` 二分（n=256 ⇒ 8 次依赖
            // L2 读），而 down 的 grid = (rows/4, entries) 最大（生产 T=4 时 16384 CTA）
            // ⇒ 台子实测 engine 56 µs vs 冷 `entry` 36 µs。这里先用一发 1 CTA 的
            // `moe_route_from_off` 把 `off[]` 反查成 `route[entries]`，GEMM 只读一次。
            // （只切 down：gate|up 走的是门控融合核 `gu_disp`，改它要再写一版融合核。）
            if let Some(route) = route.as_ref() {
                // **短行 → 两行/流水档**（M5-k）：down 的 row_bytes = 288（k=512）⇒ 一 warp
                // 吃两行能读 576 B 连续；gate/up 是 1088 B 行，两行档反而 +3% ⇒ 不走。
                let (be, bb) = tys.down.block();
                let short_row = spec.intermediate / be * bb
                    <= owl_kernels::family::gguf::EXPERT_ENTRY2_MAX_ROW_BYTES;
                if short_row {
                    return crate::layers::qwen4::moe::expert_gemm::expert_gguf_gemm_entry2(
                        &slot.down,
                        tys.down,
                        route,
                        None,
                        &xq2,
                        entries,
                        spec.hidden,
                        spec.intermediate,
                        spec.intermediate,
                        0,
                        spec.hidden,
                    );
                }
                crate::layers::qwen4::moe::expert_gemm::expert_gguf_gemm_entry(
                    &slot.down,
                    tys.down,
                    route,
                    None,
                    &xq2,
                    entries,
                    spec.hidden,
                    spec.intermediate,
                    spec.intermediate,
                    0,
                    spec.hidden,
                )
            } else {
                gemm(
                    &xq2,
                    &slot.down,
                    tys.down,
                    spec.hidden,
                    spec.intermediate,
                    None,
                    entries,
                )
            }
        }
        PagedSlot::Fp8(slot) => {
            let decode = t == 1;
            let gemm = |x: &TensorOps, wt: &TensorOps, s: &TensorOps, rows: usize, cols: usize| {
                if decode {
                    moe_expert_gemv(x, off, wt, s, entries, rows, cols, paged.slots)
                } else {
                    moe_expert_gemm(x, off, wt, s, entries, rows, cols, paged.slots)
                }
            };
            let gate = gemm(
                xe,
                slot_gate,
                &slot.gate_scale,
                spec.intermediate,
                spec.hidden,
            );
            let up = gemm(xe, &slot.up, &slot.up_scale, spec.intermediate, spec.hidden);
            let act = silu_mul(&gate, &up);
            // **down 的混合臂**（与 `routed_forward_pre_logits` 同律，2026-12-17）：
            // t ≤ 8 只把 down 换成零补零的 GEMV（gate/up 不动）。paged 与
            // full-bank 两条路径必须选**同一个核** —— 否则 t=3 的
            // `paged_all_resident_matches_full_bank` 会差 1 ULP（6f0d5896 引入
            // 混合臂时只改了 full 路径）。
            // AR 标在 combine 之后（`routed_forward_paged` 尾部）—— 见同函数
            // 上方注释：本输出是 [entries, hidden] 的每波部分和，标在这里
            // 会白搬 8 倍字节。
            if t <= 8 {
                crate::layers::qwen4::moe::expert_gemm::moe_expert_gemv(
                    &act,
                    off,
                    &slot.down,
                    &slot.down_scale,
                    entries,
                    spec.hidden,
                    spec.intermediate,
                    paged.slots,
                )
            } else {
                gemm(
                    &act,
                    &slot.down,
                    &slot.down_scale,
                    spec.hidden,
                    spec.intermediate,
                )
            }
        }
        PagedSlot::Awq(slot) => {
            // **W4A8（全驻留 K=E 的 prefill 档；2026-12-07 补）**：
            // 此前只有 `expert_waves_map`（paged 两波）带 A8 臂，`all_resident`
            // 分支无条件走 W4A16 ⇒ `quant = w4a8` 在 K=E 配置下**空转**
            // （nsys 实账：prefill 最大单项 = `owl_moe_expert_gemm_w4a16_f16`
            //  24.4%，A8 核一次没发）。
            // 门：只接 `t > 16`（纯 prefill）。T=1 decode 是带宽受限的 GEMV，
            // T≤16 的 verify 是补零受限 —— 两者 int8 无收益（与 map 臂同判据）。
            if matches!(paged.quant, PagedQuant::AwqG32A8) && t > 16 {
                use crate::layers::qwen4::moe::expert_gemm::{
                    moe_expert_gemm_w4a8, moe_quant_i8_row,
                };
                // **A 的行数按 xe 的真实源形态定**（2026-12-07 单卡分页档实案）：
                // 多波档带 `src_row`（刀 A）时 xe 是 `[T, hidden]`（token 序），
                // 不是 `[T·K, hidden]`；量化按 token 做、缩放按 `src_row` 取
                // （核内 `xs[src_row[...]]`）。写成 entries 会在第一次发射就
                // 报 “x 必须是 F16 [4096, 2048]，得到 [512, 2048]”。
                let a_rows = if src_row.is_some() {
                    xe.shape().first().copied().unwrap_or(entries)
                } else {
                    entries
                };
                let (aq, aqs) = moe_quant_i8_row(xe, a_rows, spec.hidden);
                let ph = no_src_row();
                let src_map = src_row.unwrap_or(&ph);
                let gsrc = src_row.is_some();
                let g = |x: &TensorOps,
                         xs: &TensorOps,
                         w: &TensorOps,
                         s: &TensorOps,
                         z: &TensorOps,
                         rows: usize,
                         cols: usize,
                         gsrc: bool| {
                    moe_expert_gemm_w4a8(
                        x,
                        xs,
                        off,
                        w,
                        s,
                        z,
                        src_map,
                        gsrc,
                        entries,
                        rows,
                        cols,
                        paged.slots,
                    )
                };
                let gate = g(
                    &aq,
                    &aqs,
                    slot_gate,
                    &slot.gate_scale,
                    &slot.gate_zp,
                    spec.intermediate,
                    spec.hidden,
                    gsrc,
                );
                let up = g(
                    &aq,
                    &aqs,
                    &slot.up,
                    &slot.up_scale,
                    &slot.up_zp,
                    spec.intermediate,
                    spec.hidden,
                    gsrc,
                );
                let act = silu_mul(&gate, &up);
                // down 的 A 是**中间结果**（dispatch 序）⇒ 重新量化一次；
                // 不能再套 `src_row`（那是给从 x16 取 A 行的 gate/up 用的）。
                let (dq, dqs) = moe_quant_i8_row(&act, entries, spec.intermediate);
                return g(
                    &dq,
                    &dqs,
                    &slot.down,
                    &slot.down_scale,
                    &slot.down_zp,
                    spec.hidden,
                    spec.intermediate,
                    false,
                );
            }
            // decode（T=1）走 W4A16 GEMV：grouped GEMM 的 BM=64 对单 token
            // 补零 63 行，是 decode 的主要浪费；GEMV 与 GEMM 同 bank/同语义
            // （门见 `awq_gemv_matches_grouped_gemm`）。
            // 首版 decode 也走 grouped GEMM（BM=64 有补零浪费；先正确后优化）。
            let decode = t == 1;
            // **decode A 行映射**（2026-12-09）：src_row 非空时 GEMV 直接按
            // `src_row[r]` 取 token 行 ⇒ 删掉 gather（一发 + 一个 [n,H] 缓冲）。
            // 只作用于 gate/up（它们的 A 是 x16）；down 的 A 是 act，另路。
            let gemm = |x: &TensorOps,
                        w: &TensorOps,
                        s: &TensorOps,
                        z: &TensorOps,
                        rows: usize,
                        cols: usize| {
                if decode {
                    match src_row {
                        Some(sr) => {
                            crate::layers::qwen4::moe::expert_gemm::moe_expert_gemv_w4a16_gsrc(
                                x,
                                off,
                                sr,
                                w,
                                s,
                                z,
                                entries,
                                rows,
                                cols,
                                paged.slots,
                            )
                        }
                        None => crate::layers::qwen4::moe::expert_gemm::moe_expert_gemv_w4a16(
                            x,
                            off,
                            w,
                            s,
                            z,
                            entries,
                            rows,
                            cols,
                            paged.slots,
                        ),
                    }
                } else if let Some(src) = src_row {
                    // **刀 A**：A 行由 `src_row` 给出（gather 折进 GEMM）
                    crate::layers::qwen4::moe::expert_gemm::moe_expert_gemm_w4a16_gsrc(
                        x,
                        off,
                        w,
                        s,
                        z,
                        src,
                        entries,
                        rows,
                        cols,
                        paged.slots,
                    )
                } else {
                    crate::layers::qwen4::moe::expert_gemm::moe_expert_gemm_w4a16(
                        x,
                        off,
                        w,
                        s,
                        z,
                        entries,
                        rows,
                        cols,
                        paged.slots,
                    )
                }
            };
            // **构造期分派表**（MoeSpec/PagedSpec/Quant 自动生成）：
            // T=1 → GEMV+silu；T=2..16 AWQ → fused-v2 + src_row；>16 → grouped。
            // 不再用 `src_row.is_none()` 把中等档静默踢回两发。
            let dispatch = MoeDispatch::for_model(spec, paged);
            let gate_up_arm = dispatch.gate_up(t);
            let fused_gsrc = matches!(gate_up_arm, GateUpArm::FusedGsrc);
            let fused = matches!(gate_up_arm, GateUpArm::Fused | GateUpArm::FusedGsrc);
            if fused_gsrc && src_row.is_none() {
                return TensorOps::poisoned(
                    Dtype::F16,
                    vec![entries, spec.hidden],
                    "SparseMoe(paged): dispatch=FusedGsrc 但 src_row 缺失（构造期 plan 失守）",
                );
            }
            let act = if fused {
                crate::layers::qwen4::moe::expert_gemm::moe_expert_gate_up_silu_w4a16(
                    xe,
                    off,
                    slot_gate,
                    &slot.gate_scale,
                    &slot.gate_zp,
                    &slot.up,
                    &slot.up_scale,
                    &slot.up_zp,
                    entries,
                    spec.intermediate,
                    spec.hidden,
                    paged.slots,
                    if fused_gsrc { src_row } else { None },
                )
            } else if matches!(gate_up_arm, GateUpArm::Gemv) {
                // **decode T=1：gate|up|SiLU 单发 GEMV**（三发合一；与 gsrc×2+
                // silu_mul 逐位同）。src_row 缺失 = 构造期失守，响亮毒化。
                match src_row {
                    Some(sr) => {
                        crate::layers::qwen4::moe::expert_gemm::moe_expert_gemv_w4a16_gsrc_gu_silu(
                            xe,
                            off,
                            sr,
                            slot_gate,
                            &slot.gate_scale,
                            &slot.gate_zp,
                            &slot.up,
                            &slot.up_scale,
                            &slot.up_zp,
                            entries,
                            spec.intermediate,
                            spec.hidden,
                            paged.slots,
                        )
                    }
                    None => TensorOps::poisoned(
                        Dtype::F16,
                        vec![entries, spec.intermediate],
                        "SparseMoe(paged): decode gate_up=Gemv 但 src_row 缺失（构造期 plan 失守）"
                            .to_string(),
                    ),
                }
            } else {
                let gate = gemm(
                    xe,
                    slot_gate,
                    &slot.gate_scale,
                    &slot.gate_zp,
                    spec.intermediate,
                    spec.hidden,
                );
                let up = gemm(
                    xe,
                    &slot.up,
                    &slot.up_scale,
                    &slot.up_zp,
                    spec.intermediate,
                    spec.hidden,
                );
                silu_mul(&gate, &up)
            };
            // A 行映射块（`gsrc` 关时给占位块；核内不读）
            let placeholder = no_src_row();
            let out = match merge {
                // **散射档**（刀 A）：down 直接写 entry 序的 `merged`（行映射 = `inv`），
                // 下游 `combine_entries` 不必再等一发 `unpermute`。
                Some((merged_t, inv)) => {
                    // ⚠️ down 的 A 是 `act`（**dispatch 序**）⇒ 这里**不能**传
                    // `src_row`/`gsrc`（那是 token 映射，只服务从 x16 取 A 行的
                    // gate/up）。2026-12-06 的「散射档不逐位」就是这条：把
                    // token id 当 A 行索引套在 act 上 ⇒ 取错行。现在传占位块 +
                    // gsrc=false，与 `None` 档同一 A 语义。
                    crate::layers::qwen4::moe::expert_gemm::moe_expert_gemm_w4a16_scatter(
                        merged_t,
                        &act,
                        off,
                        &slot.down,
                        &slot.down_scale,
                        &slot.down_zp,
                        inv,
                        &placeholder,
                        false,
                        entries,
                        spec.hidden,
                        spec.intermediate,
                        paged.slots,
                    )
                }
                // ⚠️ down 的 A 是**中间结果 `act`（dispatch 序）**，不能再套
                // `src_row`（token 映射）—— 那是给"从 x16 取 A 行"的 gate/up 用的。
                None => {
                    // **decode T=1 的 down 也必须走 GEMV**（2026-12-05）：
                    // 旧代码这里无条件用 BM=64 grouped GEMM ⇒ 单 token 补零
                    // 63 行，单层 0.92 ms/token（nsys 5080 发 / 127 token）。
                    if decode {
                        crate::layers::qwen4::moe::expert_gemm::moe_expert_gemv_w4a16(
                            &act,
                            off,
                            &slot.down,
                            &slot.down_scale,
                            &slot.down_zp,
                            entries,
                            spec.hidden,
                            spec.intermediate,
                            paged.slots,
                        )
                    } else if let Some(ids_t) = ids.filter(|_| entries < paged.slots) {
                        // **ids 作业表**（decode/verify 的 down；grid.y=entries）。
                        // **只在 `entries < slots` 时用**（2026-12-17 复核）：
                        // 核内 `gy = if use_ids && n < e { n } else { e }`，而
                        // `ex = ids[blockIdx.y]` —— n ≥ e 时只扫 `ids[0..e]`
                        // （**entry 序**），没被扫到的专家的整组行不会被写
                        // （实测 E=8/n=16：一半输出恒零）。n ≥ e 一律走
                        // grouped（grid.y=全部槽，覆盖与 ids 无关）。
                        crate::layers::qwen4::moe::expert_gemm::moe_expert_gemm_w4a16_ids(
                            &act,
                            off,
                            &slot.down,
                            &slot.down_scale,
                            &slot.down_zp,
                            ids_t,
                            entries,
                            spec.hidden,
                            spec.intermediate,
                            paged.slots,
                        )
                    } else {
                        crate::layers::qwen4::moe::expert_gemm::moe_expert_gemm_w4a16(
                            &act,
                            off,
                            &slot.down,
                            &slot.down_scale,
                            &slot.down_zp,
                            entries,
                            spec.hidden,
                            spec.intermediate,
                            paged.slots,
                        )
                    }
                }
            };
            // 同上：AR 标在 combine 之后（`routed_forward_paged` 尾部）
            out
        }
    }
}

#[cfg(test)]
mod gpu_tests {
    //! **Paged MoE 逐位门**（GPU）：同一份权重/激活/路由，
    //! 全驻留 `routed_forward` vs paged `routed_forward_paged` 必须**逐位一致**。
    //!
    //! 三种形状各跑一遍：
    //! - `T=1`（entries = K ⇒ 单波，命中保留）；
    //! - `T=3`（entries > K ⇒ 多波 `ceil(E/K)`）；
    //! - 同状态连跑两次（第二次单波应 **0 搬页**，验证 LRU 命中）。
    //!
    //! 跑法：`OWL_TEST_DEVICE=<空闲卡序号> cargo test -p owl-models --lib \
    //!        moe::paged --features owl-kernels/device,... -- --nocapture`

    use super::*;
    use crate::contract::{Bytes, DeviceClient, Dtype};
    use crate::interpreters::{eval_ops, eval_ops_multi};
    use crate::layers::qwen4::moe::cpu_pool::{CpuJob, CpuPool, CpuShareLayer};
    use crate::layers::qwen4::moe::paged_cpu::{AwqHostPtrs, HostRegion};
    use crate::layers::qwen4::moe::{routed_forward, ExpertBankTensors, MoeSpec};
    use crate::testkit;

    /// 两级张量的差值账（f16 输出；诊断/门共用）。
    async fn stage_diff(gpu: &mut owl_cuda::GpuClient, name: &str, a: &TensorOps, b: &TensorOps) {
        use crate::interpreters::eval_ops;
        let ba = eval_ops(a.step(), gpu).await.expect("eval a");
        let bb = eval_ops(b.step(), gpu).await.expect("eval b");
        let el: usize = a.shape().iter().product();
        let mut va = vec![0u8; el * 2];
        let mut vb = vec![0u8; el * 2];
        gpu.dtoh(&ba, &mut va).await.unwrap();
        gpu.dtoh(&bb, &mut vb).await.unwrap();
        let f = |p: &[u8]| half::f16::from_le_bytes([p[0], p[1]]).to_f32();
        let (mut w, mut mx) = (0.0f32, 0.0f32);
        for (p, q) in va.chunks_exact(2).zip(vb.chunks_exact(2)) {
            let (x, y) = (f(p), f(q));
            w = w.max((x - y).abs());
            mx = mx.max(x.abs());
        }
        eprintln!("[w4a8-stage] {name}: max|Δ|={w:.4e} max|ref|={mx:.4e}");
    }

    const H: usize = 256;
    const I: usize = 128;
    const E: usize = 8;
    const K: usize = 2;
    const TOPK: usize = 2;
    const SHARED_I: usize = 128;

    fn h16(v: &[f32]) -> Vec<u8> {
        v.iter()
            .flat_map(|x| half::f16::from_f32(*x).to_le_bytes())
            .collect()
    }

    fn f32b(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn u32b(v: &[u32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    /// **窗口档 combine 的唯一入口必须有门**（2026-12-17 复核）：
    /// `combine_masked` 以前无任何校验，`disp`/`route_w` 形状错会变成
    /// 设备侧越界读（它按 `disp[2n+ent]` 取 pos，再读 `ye[pos]`）。
    #[test]
    fn combine_masked_rejects_bad_declarations() {
        let (t, k, h) = (2usize, 2usize, 4usize);
        let slots = t * k;
        let ye = TensorOps::from_host(Dtype::F16, vec![slots, h], &vec![0u8; slots * h * 2]);
        let disp = TensorOps::from_host(Dtype::F32, vec![3 * slots], &f32b(&vec![0.0; 3 * slots]));
        let w = TensorOps::from_host(Dtype::F32, vec![slots], &f32b(&vec![1.0; slots]));
        assert!(!combine_masked(&ye, &disp, &w, t, k, h).is_poisoned());
        // hidden 不符 ⇒ ye 形状错
        let bad = combine_masked(&ye, &disp, &w, t, k, h + 1);
        assert!(
            bad.is_poisoned() && bad.err.as_ref().is_some_and(|e| e.detail.contains("ye")),
            "{:?}",
            bad.err
        );
        // top_k 不符 ⇒ ye/route_w 形状错
        let bad = combine_masked(&ye, &disp, &w, t, k + 1, h);
        assert!(bad.is_poisoned(), "{:?}", bad.err);
        // disp dtype 错
        let disp16 = TensorOps::from_host(Dtype::F16, vec![3 * slots], &vec![0u8; 6 * slots]);
        let bad = combine_masked(&ye, &disp16, &w, t, k, h);
        assert!(
            bad.is_poisoned() && bad.err.as_ref().is_some_and(|e| e.detail.contains("disp")),
            "{:?}",
            bad.err
        );
    }

    /// 合法 e4m3 字节（|v| ∈ [1, 1.375)，**全正**）：避免 NaN/Inf；
    /// 也避免整行全负 → `silu` 饱和到 0（f32 下溢）让对拍变成 0==0。
    fn f8_bytes(n: usize, seed: usize) -> Vec<u8> {
        (0..n).map(|i| 0x38u8 | ((i + seed) % 4) as u8).collect()
    }

    fn scales(n: usize, seed: usize) -> Vec<f32> {
        (0..n)
            .map(|i| 0.002 + ((i + seed) % 5) as f32 * 0.001)
            .collect()
    }

    struct Fixture {
        layer: PagedExpertLayer,
        bank: ExpertBankTensors,
        plan_count: Bytes,
        /// `waves` 块（带 64 元素金丝雀尾部；OOB 写的回归门）
        waves: Bytes,
        experts: usize,
    }

    async fn fixture(gpu: &mut owl_cuda::GpuClient, e: usize, k: usize) -> Fixture {
        fixture_window(gpu, e, k, 0).await
    }

    /// **带专家偏移的 fixture**（EP 门用）：`e_off` = 本 fixture 的 0 号槽对应
    /// **全局**专家 `e_off`（权重按全局专家号生成 ⇒ 与全量 fixture 的对应
    /// 专家**逐字节相同**）。
    async fn fixture_window(
        gpu: &mut owl_cuda::GpuClient,
        e: usize,
        k: usize,
        e_off: usize,
    ) -> Fixture {
        let e_full = e + e_off;
        let g_all = f8_bytes(e_full * I * H, 1);
        let u_all = f8_bytes(e_full * I * H, 2);
        let d_all = f8_bytes(e_full * H * I, 3);
        let gs_all = scales(e_full * (I / 128) * (H / 128), 4);
        let us_all = scales(e_full * (I / 128) * (H / 128), 5);
        let ds_all = scales(e_full * (H / 128) * (I / 128), 6);
        let g = g_all[e_off * I * H..].to_vec();
        let u = u_all[e_off * I * H..].to_vec();
        let d = d_all[e_off * H * I..].to_vec();
        let gs = gs_all[e_off * (I / 128) * (H / 128)..].to_vec();
        let us = us_all[e_off * (I / 128) * (H / 128)..].to_vec();
        let ds = ds_all[e_off * (H / 128) * (I / 128)..].to_vec();

        // 全驻留 bank（设备）
        let bg = TensorOps::from_host(Dtype::F8E4M3, vec![e * I, H], &g);
        let bu = TensorOps::from_host(Dtype::F8E4M3, vec![e * I, H], &u);
        let bd = TensorOps::from_host(Dtype::F8E4M3, vec![e * H, I], &d);
        let bgs = TensorOps::from_host(Dtype::F32, vec![e * (I / 128), H / 128], &f32b(&gs));
        let bus = TensorOps::from_host(Dtype::F32, vec![e * (I / 128), H / 128], &f32b(&us));
        let bds = TensorOps::from_host(Dtype::F32, vec![e * (H / 128), I / 128], &f32b(&ds));

        // host store（同一份字节）
        let mut host = Vec::new();
        for (data, name) in [
            (&g, "g"),
            (&u, "u"),
            (&d, "d"),
            (&f32b(&gs), "gs"),
            (&f32b(&us), "us"),
            (&f32b(&ds), "ds"),
        ] {
            let (block, addr) = gpu
                .host_alloc(data.len(), format!("test.paged.host.{name}"))
                .await
                .unwrap();
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), addr as *mut u8, data.len());
            }
            host.push(block);
        }

        // 槽 bank（k） + seed 前 k 个 expert
        let sg = gpu
            .alloc_uninit(Dtype::F8E4M3, k * I * H, "test.slot.g")
            .await
            .unwrap();
        let su = gpu
            .alloc_uninit(Dtype::F8E4M3, k * I * H, "test.slot.u")
            .await
            .unwrap();
        let sd = gpu
            .alloc_uninit(Dtype::F8E4M3, k * H * I, "test.slot.d")
            .await
            .unwrap();
        let sgs = gpu
            .alloc_uninit(Dtype::F32, k * (I / 128) * (H / 128), "test.slot.gs")
            .await
            .unwrap();
        let sus = gpu
            .alloc_uninit(Dtype::F32, k * (I / 128) * (H / 128), "test.slot.us")
            .await
            .unwrap();
        let sds = gpu
            .alloc_uninit(Dtype::F32, k * (H / 128) * (I / 128), "test.slot.ds")
            .await
            .unwrap();
        let tb = |v: &[f32]| -> Vec<u8> { f32b(v) };
        let gs_host = tb(&gs);
        let us_host = tb(&us);
        let ds_host = tb(&ds);
        gpu.htod_batch(&[
            (&sg, 0, &g[..k * I * H]),
            (&su, 0, &u[..k * I * H]),
            (&sd, 0, &d[..k * H * I]),
            (&sgs, 0, &gs_host[..k * (I / 128) * (H / 128) * 4]),
            (&sus, 0, &us_host[..k * (I / 128) * (H / 128) * 4]),
            (&sds, 0, &ds_host[..k * (H / 128) * (I / 128) * 4]),
        ])
        .await
        .unwrap();

        // 状态
        let res_slot = gpu.alloc(Dtype::U32, e, "test.res_slot").await.unwrap();
        let mut ident: Vec<u32> = (0..e as u32).collect();
        for v in ident.iter_mut().skip(k) {
            *v = u32::MAX;
        }
        gpu.htod_batch(&[(&res_slot, 0, &u32b(&ident))])
            .await
            .unwrap();
        let res_expert = gpu.alloc(Dtype::U32, k, "test.res_expert").await.unwrap();
        gpu.htod_batch(&[(&res_expert, 0, &u32b(&(0..k as u32).collect::<Vec<_>>()))])
            .await
            .unwrap();
        let lastuse = gpu.alloc(Dtype::U32, k, "test.lastuse").await.unwrap();
        let step = gpu.alloc(Dtype::U32, 1, "test.step").await.unwrap();
        // `waves` 块 = [E] + 64 金丝雀（0xA5A5A5A5）。plan 核只许写 [0,E)；
        // 早期版本按 MAX_E 清 waves ⇒ 越界写穿相邻块（2026-12-05 实测 K=64
        // 整模 logits 全 NaN）。金丝雀把这条回归钉在层门里。
        const CANARY: usize = 64;
        let waves = gpu
            .alloc(Dtype::U32, e + CANARY, "test.waves")
            .await
            .unwrap();
        let mut wv = vec![0xA5A5_A5A5u32; e + CANARY];
        for v in wv.iter_mut().take(e) {
            *v = 0;
        }
        gpu.htod_batch(&[(&waves, 0, &u32b(&wv))]).await.unwrap();
        let step_slot = gpu.alloc(Dtype::U32, e, "test.step_slot").await.unwrap();
        let plan = gpu.alloc(Dtype::U32, 2 * k, "test.plan").await.unwrap();
        let plan_count = gpu.alloc(Dtype::U32, 1, "test.plan_count").await.unwrap();
        let hits = gpu.alloc(Dtype::U32, e, "test.hits").await.unwrap();
        let page = gpu.alloc(Dtype::U32, e, "test.page").await.unwrap();

        let layer = PagedExpertLayer {
            host: PagedHost::Fp8(PagedHostBank {
                gate: TensorOps::of_block(host[0].id, Dtype::F8E4M3, vec![e * I, H]),
                up: TensorOps::of_block(host[1].id, Dtype::F8E4M3, vec![e * I, H]),
                down: TensorOps::of_block(host[2].id, Dtype::F8E4M3, vec![e * H, I]),
                gate_scale: TensorOps::of_block(
                    host[3].id,
                    Dtype::F32,
                    vec![e * (I / 128), H / 128],
                ),
                up_scale: TensorOps::of_block(host[4].id, Dtype::F32, vec![e * (I / 128), H / 128]),
                down_scale: TensorOps::of_block(
                    host[5].id,
                    Dtype::F32,
                    vec![e * (H / 128), I / 128],
                ),
            }),
            slot: PagedSlot::Fp8(ExpertBankTensors {
                gate: TensorOps::of_block(sg.id, Dtype::F8E4M3, vec![k * I, H]),
                up: TensorOps::of_block(su.id, Dtype::F8E4M3, vec![k * I, H]),
                down: TensorOps::of_block(sd.id, Dtype::F8E4M3, vec![k * H, I]),
                gate_scale: TensorOps::of_block(sgs.id, Dtype::F32, vec![k * (I / 128), H / 128]),
                up_scale: TensorOps::of_block(sus.id, Dtype::F32, vec![k * (I / 128), H / 128]),
                down_scale: TensorOps::of_block(sds.id, Dtype::F32, vec![k * (H / 128), I / 128]),
            }),
            state: PagedState {
                res_slot: TensorOps::of_block(res_slot.id, Dtype::U32, vec![e]),
                res_expert: TensorOps::of_block(res_expert.id, Dtype::U32, vec![k]),
                lastuse: TensorOps::of_block(lastuse.id, Dtype::U32, vec![k]),
                step: TensorOps::of_block(step.id, Dtype::U32, vec![1]),
                waves: TensorOps::of_block(waves.id, Dtype::U32, vec![e]),
                step_slot: TensorOps::of_block(step_slot.id, Dtype::U32, vec![e]),
                plan: TensorOps::of_block(plan.id, Dtype::U32, vec![2 * k]),
                plan_count: TensorOps::of_block(plan_count.id, Dtype::U32, vec![1]),
                hits: TensorOps::of_block(hits.id, Dtype::U32, vec![e]),
                page: TensorOps::of_block(page.id, Dtype::U32, vec![e]),
                stat: PagedStat {
                    tensor: TensorOps::zeros(Dtype::U32, vec![PagedStat::host_words(e)]),
                    dev: None,
                    host: 0,
                    experts: e,
                },
            },
            ring: None,
            cpu_share: None,
            cpu_bridge: None,
        };
        Fixture {
            layer,
            bank: ExpertBankTensors {
                gate: bg,
                up: bu,
                down: bd,
                gate_scale: bgs,
                up_scale: bus,
                down_scale: bds,
            },
            plan_count,
            waves,
            experts: e,
        }
    }

    async fn run(
        fx: &Fixture,
        gpu: &mut owl_cuda::GpuClient,
        t: usize,
        seed: f32,
        e: usize,
        k: usize,
        topk: usize,
    ) -> (Vec<u8>, Vec<u8>) {
        let spec = MoeSpec::new(H, e, topk, I, SHARED_I, true).unwrap();
        let router: Vec<f32> = (0..e * H)
            .map(|i| ((i as f32 + seed) * 0.013).sin() * 0.05)
            .collect();
        let x: Vec<f32> = (0..t * H)
            .map(|i| ((i as f32 + seed * 3.0) * 0.017).cos() * 0.5)
            .collect();
        let router_t = TensorOps::from_host(Dtype::F32, vec![e, H], &f32b(&router));
        let x16 = TensorOps::from_host(Dtype::F16, vec![t, H], &h16(&x));

        let full = routed_forward(spec, &x16, &router_t, &fx.bank);
        assert!(!full.is_poisoned(), "全驻留毒化: {:?}", full.err);
        let full_b = eval_ops(full.step(), gpu).await.expect("eval full");
        let mut want = vec![0u8; t * H * 2];
        gpu.dtoh(&full_b, &mut want).await.unwrap();

        let pspec = PagedSpec::new(e, k).unwrap();
        let paged = routed_forward_paged(spec, &x16, &router_t, &fx.layer, &pspec);
        assert!(!paged.is_poisoned(), "paged 毒化: {:?}", paged.err);
        let paged_b = eval_ops(paged.step(), gpu).await.expect("eval paged");
        let mut got = vec![0u8; t * H * 2];
        gpu.dtoh(&paged_b, &mut got).await.unwrap();
        // 金丝雀：plan 核越界写的回归门（只查 tail，不动语义）
        let mut canary = vec![0u8; 64 * 4];
        gpu.dtoh_at(&fx.waves, fx.experts * 4, &mut canary)
            .await
            .unwrap();
        assert!(
            canary
                .chunks_exact(4)
                .all(|c| c == [0xA5, 0xA5, 0xA5, 0xA5]),
            "plan 核写穿 waves 块尾部（E={}, t={}）",
            fx.experts,
            t
        );
        (want, got)
    }

    /// **EP 专家窗口门**（2026-12-17）：本 rank 只驻留 `[base, base+count)` 时，
    /// 路由平面经 `moe::localize` 换成**本地**事实，且
    /// - 全在窗内的路由 ⇒ 与全量 bank **逐位一致**（含 `base≠0` 的 id−base 映射）；
    /// - 全在窗外的路由 ⇒ 输出**恰好零**（rank 间求和靠 AR ⇒ 这条是 EP 的语义根）。
    ///
    /// 权重按**全局专家号**生成（`fixture_window`）⇒ 窗口 fixture 的槽 `s`
    /// 与全量 fixture 的专家 `base+s` 逐字节相同 —— 判据才有金标。
    #[tokio::test]
    async fn paged_expert_window_matches_full_and_zeroes_off_window() {
        if !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        let mut gpu = testkit::gpu_client().await;
        let full = fixture(&mut gpu, E, E).await;
        let half0 = fixture_window(&mut gpu, E / 2, E / 2, 0).await;
        let half1 = fixture_window(&mut gpu, E / 2, E / 2, E / 2).await;

        let t = 1usize;
        let mut x = vec![0f32; t * H];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i as f32 + 5.0) * 0.019).cos() * 0.4;
        }
        let x16 = TensorOps::from_host(Dtype::F16, vec![t, H], &h16(&x));

        let spec_full = MoeSpec::new(H, E, TOPK, I, SHARED_I, true).unwrap();
        let spec_h0 = MoeSpec::new(H, E, TOPK, I, SHARED_I, true)
            .unwrap()
            .with_expert_window(0, E / 2)
            .unwrap();
        let spec_h1 = MoeSpec::new(H, E, TOPK, I, SHARED_I, true)
            .unwrap()
            .with_expert_window(E / 2, E / 2)
            .unwrap();
        let ps_full = PagedSpec::new(E, E).unwrap();
        let ps_half = PagedSpec::new(E / 2, E / 2).unwrap();

        let run = |spec: MoeSpec, layer: &PagedExpertLayer, ps: &PagedSpec, ids: &[f32]| {
            let w = TensorOps::from_host(
                Dtype::F32,
                vec![ids.len()],
                &f32b(&ids.iter().map(|&i| 0.5 + 0.1 * i).collect::<Vec<_>>()),
            );
            let i = TensorOps::from_host(Dtype::F32, vec![ids.len()], &f32b(ids));
            routed_forward_paged_prepared(spec, &x16, &w, &i, layer, ps)
        };
        let eval = async |gpu: &mut owl_cuda::GpuClient, op: TensorOps| -> Vec<u8> {
            assert!(!op.is_poisoned(), "EP 窗口前向毒化: {:?}", op.err);
            let b = eval_ops(op.step(), gpu).await.expect("eval");
            let mut got = vec![0u8; t * H * 2];
            gpu.dtoh(&b, &mut got).await.unwrap();
            got
        };

        // ① 窗内路由（全量 id [1,2]）：全量 bank vs 窗口窗口 [0,4) ⇒ 逐位一致。
        let want = eval(&mut gpu, run(spec_full, &full.layer, &ps_full, &[1.0, 2.0])).await;
        assert!(want.iter().any(|b| *b != 0), "参考输出全零 —— 门没有区分力");
        let got0 = eval(&mut gpu, run(spec_h0, &half0.layer, &ps_half, &[1.0, 2.0])).await;
        assert_eq!(want, got0, "窗口 [0,4) 与全量 bank 不逐位一致");

        // ② `base ≠ 0` 的映射：全量 id [5,6] vs 窗口 [4,8) ⇒ 逐位一致（5→1, 6→2）。
        let want1 = eval(&mut gpu, run(spec_full, &full.layer, &ps_full, &[5.0, 6.0])).await;
        assert!(want1.iter().any(|b| *b != 0), "base≠0 参考输出全零");
        let got1 = eval(&mut gpu, run(spec_h1, &half1.layer, &ps_half, &[5.0, 6.0])).await;
        assert_eq!(want1, got1, "窗口 [4,8) 的 id−base 映射与全量不一致");

        // ③ 窗内路由落在**窗外的那个 rank** ⇒ 贡献恰好零（rank 间求和是 AR 的事）。
        let off0 = eval(&mut gpu, run(spec_h0, &half0.layer, &ps_half, &[5.0, 6.0])).await;
        assert!(
            off0.iter().all(|b| *b == 0),
            "越窗条目没有清零（窗口 [0,4) 收到全量 id [5,6]）"
        );
        let off1 = eval(&mut gpu, run(spec_h1, &half1.layer, &ps_half, &[1.0, 2.0])).await;
        assert!(
            off1.iter().all(|b| *b == 0),
            "越窗条目没有清零（窗口 [4,8) 收到全量 id [1,2]）"
        );
    }

    // ── GGUF 窗口档的 **prefill（mma）** 门（2026-12-17 复核）──
    //
    // 为什么单独有这条：EP 让 `entries <= slots` 的切换点从 T=33 挪到 T=17
    // （top_k=8 时），生产 prefill（chunk 2048）走的正是 `entries > slots`
    // 的 **mma** 分支；而既有 EP 门只跑 t=1（per-entry 档）。这里用确定性
    // Q4_K 字节（d=0.01、dmin=0，值有限且非零）把 mma 档的
    // 「窗内 == 全量逐位 / 越窗 == 精确零 / base≠0 的 id−base」钉住。
    const GQK: usize = 256; // Q4_K 块宽（元素）
    const GQB: usize = 144; // Q4_K 块字节
    const GH: usize = 256; // hidden（k 必须是块宽整倍）
    const GI: usize = 256; // intermediate（rows 必须是 MMA tile=128 整倍）
    /// 全量 fixture 的专家数（`EFULL`；窗口 fixture 只是它的切片）。
    const GE: usize = 8;

    /// 确定性 Q4_K 字节：`d=0.01`、`dmin=0`，`scales/qs` 走 LCG。
    ///
    /// 判据用不到"真值"：门只比较「同一份字节在两个 bank 几何下是否逐位同」，
    /// 所以只要能保证块结构合法、输出有限且非零即可。
    fn q4k_bytes(nblocks: usize, seed: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity(nblocks * GQB);
        let d = half::f16::from_f32(0.01).to_le_bytes();
        let mut st = seed | 1;
        let mut next = move || {
            st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (st >> 24) as u8
        };
        for _ in 0..nblocks {
            out.extend_from_slice(&d); // d
            out.extend_from_slice(&[0, 0]); // dmin = 0（min 项恒 0）
            for _ in 0..12 {
                out.push(next());
            }
            for _ in 0..128 {
                out.push(next());
            }
        }
        out
    }

    /// 一块 **GGUF 全驻留 bank**：只装 `[e_off, e_off+e)` 窗口（字节取自
    /// 全局专家号生成的全量字节 ⇒ 与全量 fixture 的对应专家逐字节相同）。
    async fn gguf_window_layer(
        gpu: &mut owl_cuda::GpuClient,
        e: usize,
        e_off: usize,
    ) -> PagedExpertLayer {
        let row_gate = GH / GQK * GQB; // gate/up 每行字节
        let row_down = GI / GQK * GQB; // down 每行字节
        let per_gate = GI * row_gate; // 每专家字节
        let per_down = GH * row_down;
        let g_all = q4k_bytes(GE * GI * GH / GQK, 0x1111);
        let u_all = q4k_bytes(GE * GI * GH / GQK, 0x2222);
        let d_all = q4k_bytes(GE * GH * GI / GQK, 0x3333);
        let (lo, hi) = (e_off, e_off + e);
        let g = &g_all[lo * per_gate..hi * per_gate];
        let u = &u_all[lo * per_gate..hi * per_gate];
        let d = &d_all[lo * per_down..hi * per_down];
        let tg = TensorOps::from_host(Dtype::U8, vec![e * GI, row_gate], g);
        let tu = TensorOps::from_host(Dtype::U8, vec![e * GI, row_gate], u);
        let td = TensorOps::from_host(Dtype::U8, vec![e * GH, row_down], d);

        // 驻留状态（all_resident 档 plan/copy 不发射，形状在场即可）。
        let res_slot = gpu
            .alloc(Dtype::U32, e, "test.gguf.res_slot")
            .await
            .unwrap();
        let ident: Vec<u32> = (0..e as u32).collect();
        let res_expert = gpu
            .alloc(Dtype::U32, e, "test.gguf.res_expert")
            .await
            .unwrap();
        gpu.htod_batch(&[
            (&res_slot, 0, &u32b(&ident)),
            (&res_expert, 0, &u32b(&ident)),
        ])
        .await
        .unwrap();
        let lastuse = gpu.alloc(Dtype::U32, e, "test.gguf.lastuse").await.unwrap();
        let step = gpu.alloc(Dtype::U32, 1, "test.gguf.step").await.unwrap();
        let waves = gpu.alloc(Dtype::U32, e, "test.gguf.waves").await.unwrap();
        let step_slot = gpu
            .alloc(Dtype::U32, e, "test.gguf.step_slot")
            .await
            .unwrap();
        let plan = gpu
            .alloc(Dtype::U32, 2 * e, "test.gguf.plan")
            .await
            .unwrap();
        let plan_count = gpu
            .alloc(Dtype::U32, 1, "test.gguf.plan_count")
            .await
            .unwrap();
        let hits = gpu.alloc(Dtype::U32, e, "test.gguf.hits").await.unwrap();
        let page = gpu.alloc(Dtype::U32, e, "test.gguf.page").await.unwrap();
        PagedExpertLayer {
            // K=E：host 字段与槽 bank 同源（与 engine 的 GGUF 构建同形态）
            host: PagedHost::Gguf(GgufHostBank {
                gate: tg.clone(),
                up: tu.clone(),
                down: td.clone(),
            }),
            slot: PagedSlot::Gguf(GgufBankTensors {
                gate: tg,
                up: tu,
                down: td,
            }),
            state: PagedState {
                res_slot: TensorOps::of_block(res_slot.id, Dtype::U32, vec![e]),
                res_expert: TensorOps::of_block(res_expert.id, Dtype::U32, vec![e]),
                lastuse: TensorOps::of_block(lastuse.id, Dtype::U32, vec![e]),
                step: TensorOps::of_block(step.id, Dtype::U32, vec![1]),
                waves: TensorOps::of_block(waves.id, Dtype::U32, vec![e]),
                step_slot: TensorOps::of_block(step_slot.id, Dtype::U32, vec![e]),
                plan: TensorOps::of_block(plan.id, Dtype::U32, vec![2 * e]),
                plan_count: TensorOps::of_block(plan_count.id, Dtype::U32, vec![1]),
                hits: TensorOps::of_block(hits.id, Dtype::U32, vec![e]),
                page: TensorOps::of_block(page.id, Dtype::U32, vec![e]),
                stat: PagedStat {
                    tensor: TensorOps::zeros(Dtype::U32, vec![PagedStat::host_words(e)]),
                    dev: None,
                    host: 0,
                    experts: e,
                },
            },
            ring: None,
            cpu_share: None,
            cpu_bridge: None,
        }
    }

    /// **GGUF 窗口 × prefill（mma，entries > slots）门**：
    /// - 窗内路由 ⇒ 与全量 bank **逐位一致**（含 base≠0 的 id−base）；
    /// - 越窗路由 ⇒ 输出**恰好零**（rank 间求和交给 AR）。
    #[tokio::test]
    async fn paged_gguf_window_prefill_mma_matches_full_and_zeroes() {
        if !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        let mut gpu = testkit::gpu_client().await;
        let (topk, t) = (2usize, 20usize); // entries=40 > 窗口 4 ⇒ mma 档
        let full = gguf_window_layer(&mut gpu, GE, 0).await;
        let w0 = gguf_window_layer(&mut gpu, 4, 0).await;
        let w1 = gguf_window_layer(&mut gpu, 4, 4).await;
        let tys = GgufExpertTys::uniform(crate::formats::gguf::GgmlTy::Q4K);
        let ps = |count: usize| {
            PagedSpec::new_with_quant(count, count, PagedQuant::Gguf(tys)).expect("PagedSpec")
        };
        let spec = |base: usize, count: usize| {
            MoeSpec::new(GH, GE, topk, GI, GI, true)
                .expect("MoeSpec")
                .with_expert_window(base, count)
                .expect("窗口")
        };
        let x: Vec<f32> = (0..t * GH)
            .map(|i| ((i as f32 + 3.0) * 0.017).cos() * 0.3)
            .collect();
        let x16 = TensorOps::from_host(Dtype::F16, vec![t, GH], &h16(&x));
        // 固定权重（0.6/0.4）：越窗档由 localize 置 0，窗内档与全量档同一组。
        let wv: Vec<f32> = (0..t * topk)
            .map(|i| if i % 2 == 0 { 0.6 } else { 0.4 })
            .collect();
        let wt = TensorOps::from_host(Dtype::F32, vec![t * topk], &f32b(&wv));
        let run = |spec: MoeSpec, layer: &PagedExpertLayer, ps: &PagedSpec, ids: &[f32]| {
            let it = TensorOps::from_host(Dtype::F32, vec![t * topk], &f32b(ids));
            routed_forward_paged_prepared(spec, &x16, &wt, &it, layer, ps)
        };
        let eval = async |gpu: &mut owl_cuda::GpuClient, op: TensorOps| -> Vec<u8> {
            assert!(!op.is_poisoned(), "GGUF 窗口 prefill 毒化: {:?}", op.err);
            let b = eval_ops(op.step(), gpu).await.expect("eval");
            let mut got = vec![0u8; t * GH * 2];
            gpu.dtoh(&b, &mut got).await.unwrap();
            got
        };
        let in0: Vec<f32> = (0..t * topk)
            .map(|i| if i % 2 == 0 { 0.0 } else { 1.0 })
            .collect();
        let want = eval(&mut gpu, run(spec(0, GE), &full, &ps(GE), &in0)).await;
        assert!(want.iter().any(|b| *b != 0), "参考输出全零 —— 门没有区分力");
        let got = eval(&mut gpu, run(spec(0, 4), &w0, &ps(4), &in0)).await;
        assert_eq!(
            want, got,
            "窗口 [0,4) 的 prefill(mma) 与全量 bank 不逐位一致"
        );

        // base≠0：全量 id [4,5] vs 窗口 [4,8)（4→0, 5→1）。
        let in4: Vec<f32> = (0..t * topk)
            .map(|i| if i % 2 == 0 { 4.0 } else { 5.0 })
            .collect();
        let want4 = eval(&mut gpu, run(spec(0, GE), &full, &ps(GE), &in4)).await;
        assert!(want4.iter().any(|b| *b != 0), "base≠0 参考输出全零");
        let got4 = eval(&mut gpu, run(spec(4, 4), &w1, &ps(4), &in4)).await;
        assert_eq!(
            want4, got4,
            "窗口 [4,8) 的 prefill(mma) id−base 与全量不一致"
        );

        // 越窗：窗口 [0,4) 收到 id [4,5] ⇒ 恰好零。
        let off0 = eval(&mut gpu, run(spec(0, 4), &w0, &ps(4), &in4)).await;
        assert!(
            off0.iter().all(|b| *b == 0),
            "prefill(mma) 越窗条目没有清零（[0,4) 收到 id [4,5]）"
        );
    }

    /// **K = E 常驻门**（FP8）：不落户/不搬页的 resident 分支必须与全驻留
    /// 逐位一致（dispatch/GEMM/combine 同一组节点）。
    #[tokio::test]
    async fn paged_all_resident_matches_full_bank() {
        if !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        let mut gpu = testkit::gpu_client().await;
        let fx = fixture(&mut gpu, E, E).await;
        let (want, got) = run(&fx, &mut gpu, 3, 2.0, E, E, TOPK).await;
        assert_eq!(want, got, "K=E 常驻分支与全驻留不逐位一致");
        let mut cnt = [0u8; 4];
        gpu.dtoh(&fx.plan_count, &mut cnt).await.unwrap();
        assert_eq!(
            u32::from_le_bytes(cnt),
            0,
            "resident 分支必须 0 落户/0 搬页"
        );
    }

    #[tokio::test]
    async fn paged_moe_bit_identical_to_full_bank() {
        if !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        let mut gpu = testkit::gpu_client().await;
        let fx = fixture(&mut gpu, E, K).await;

        // T=1：entries = 2 = K ⇒ 单波。
        let (want, got) = run(&fx, &mut gpu, 1, 1.0, E, K, TOPK).await;
        assert_eq!(want, got, "T=1 单波逐位不一致");

        // 同状态再跑：应 0 搬页（LRU 命中）。
        let (want2, got2) = run(&fx, &mut gpu, 1, 1.0, E, K, TOPK).await;
        assert_eq!(want2, got2, "T=1 第二次逐位不一致");
        let mut cnt = [0u8; 4];
        gpu.dtoh(&fx.plan_count, &mut cnt).await.unwrap();
        assert_eq!(u32::from_le_bytes(cnt), 0, "第二次单波仍有搬页（命中失效）");

        // T=3：entries = 6 > K ⇒ 多波（ceil(8/2) = 4）。
        let (want3, got3) = run(&fx, &mut gpu, 3, 2.0, E, K, TOPK).await;
        assert_eq!(want3, got3, "T=3 多波逐位不一致");

        // 非平凡性：输出不能全零。
        assert!(want.iter().any(|b| *b != 0), "参考输出全零 —— 门没有区分力");

        // 真实几何（E=256 / K=8 / top_k=8 / T=8 ⇒ 32 波）：多波的规模门。
        // 单独一套 host/槽/状态（与上面的 fixture 互不影响）。
        const FE: usize = 256;
        const FK: usize = 8;
        const FTOPK: usize = 8;
        let big = fixture(&mut gpu, FE, FK).await;
        let (want_big, got_big) = run(&big, &mut gpu, 8, 3.0, FE, FK, FTOPK).await;
        assert_eq!(want_big, got_big, "E=256/K=8 32 波逐位不一致");

        // 真实几何的反面：E=256 / K=64 / top_k=8 / T=8 ⇒ entries == K ⇒ **单波**，
        // 但 need 可达 64 ⇒ 大量 miss/驱逐（这是 LRU 单波最容易错的形状）。
        const SE: usize = 256;
        const SK: usize = 64;
        let wide = fixture(&mut gpu, SE, SK).await;
        for seed in [5.0f32, 6.0, 7.0, 8.0] {
            let (w, g) = run(&wide, &mut gpu, 8, seed, SE, SK, FTOPK).await;
            assert_eq!(w, g, "E=256/K=64 单波多 miss 逐位不一致 seed={seed}");
        }
        // K=64 的多波（4 波；T=12 ⇒ entries=96 ⇒ 2 波实际用满，DAG 仍 4 波）
        for t in [12usize, 16] {
            let (w, g) = run(&wide, &mut gpu, t, 9.0, SE, SK, FTOPK).await;
            assert_eq!(w, g, "E=256/K=64 多波逐位不一致 t={t}");
        }
    }

    /// **真权重单层门**：从官方 checkpoint 读 layer 0 的 6 段，host store 与
    /// 全驻留 bank 用**同一份源字节**；paged（K 由 `OWL_QWEN4_PAGED` 给，默认 8）
    /// 与全驻留必须逐位一致。
    ///
    /// 这条门补的是合成数据门补不了的：TP 分片窗口（gate/up 切行、down 切列、
    /// scale 按 128 块）在真权重上的字节事实。
    #[tokio::test]
    async fn real_layer_paged_matches_full_bank() {
        if !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        let Some(dir) = std::env::var_os("OWL_QWEN4_FP8").map(std::path::PathBuf::from) else {
            owl_shared::testkit::report::skip("OWL_QWEN4_FP8 未设");
            return;
        };
        let layer_idx: usize = std::env::var("OWL_PAGED_LAYER")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let slice: usize = std::env::var("OWL_PAGED_SLICE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let k: usize = std::env::var("OWL_QWEN4_PAGED")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(8);
        const RH: usize = 2048;
        const RI: usize = 256;
        const RE: usize = 256;
        const RTOPK: usize = 8;
        const RT: usize = 8;

        let cfg =
            crate::formats::qwen4::Qwen4Cfg::from_path(&dir.join("config.json")).expect("config");
        let src = crate::formats::qwen4::load::open_qwen4_source_sharded(&dir, &cfg, slice, 2)
            .expect("bank source");
        let (sr, sc) = (RI / 128, RH / 128);
        let read = |proj: &str, scale: bool, elems: usize| -> Vec<u8> {
            let key = format!(
                "model.language_model.layers.{layer_idx}.mlp.experts.{proj}.{}",
                if scale { "weight_scale_inv" } else { "weight" }
            );
            let dt = if scale { Dtype::F32 } else { Dtype::F8E4M3 };
            let mut buf = vec![0u8; elems * dt.size_bytes()];
            crate::module::WeightSource::copy_native_into(&src, &key, 0, elems, &mut buf)
                .expect("copy_native_into")
                .expect("源不支持原始通道");
            buf
        };
        let g = read("gate_proj", false, RE * RI * RH);
        let u = read("up_proj", false, RE * RI * RH);
        let d = read("down_proj", false, RE * RH * RI);
        let gs = read("gate_proj", true, RE * sr * sc);
        let us = read("up_proj", true, RE * sr * sc);
        let ds = read("down_proj", true, RE * RH / 128 * RI / 128);

        let mut gpu = testkit::gpu_client().await;
        // 全驻留（同一份字节直接上卡）
        let full = ExpertBankTensors {
            gate: TensorOps::from_host(Dtype::F8E4M3, vec![RE * RI, RH], &g),
            up: TensorOps::from_host(Dtype::F8E4M3, vec![RE * RI, RH], &u),
            down: TensorOps::from_host(Dtype::F8E4M3, vec![RE * RH, RI], &d),
            gate_scale: TensorOps::from_host(Dtype::F32, vec![RE * sr, sc], &gs),
            up_scale: TensorOps::from_host(Dtype::F32, vec![RE * sr, sc], &us),
            down_scale: TensorOps::from_host(Dtype::F32, vec![RE * RH / 128, RI / 128], &ds),
        };
        // host store（同一份字节）
        let mut host = Vec::new();
        for (data, name) in [
            (&g, "g"),
            (&u, "u"),
            (&d, "d"),
            (&gs, "gs"),
            (&us, "us"),
            (&ds, "ds"),
        ] {
            let (block, addr) = gpu
                .host_alloc(data.len(), format!("real.paged.host.{name}"))
                .await
                .unwrap();
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), addr as *mut u8, data.len());
            }
            host.push(block);
        }
        // 槽 bank + seed（前 K 个 expert 的字节前缀）
        async fn seed_seg(
            gpu: &mut owl_cuda::GpuClient,
            dtype: Dtype,
            elems: usize,
            data: &[u8],
            name: &str,
        ) -> Bytes {
            let bytes = elems * dtype.size_bytes();
            let b = gpu.alloc_uninit(dtype, elems, name).await.unwrap();
            gpu.htod_batch(&[(&b, 0, &data[..bytes])]).await.unwrap();
            b
        }
        let sg = seed_seg(&mut gpu, Dtype::F8E4M3, k * RI * RH, &g, "real.slot.g").await;
        let su = seed_seg(&mut gpu, Dtype::F8E4M3, k * RI * RH, &u, "real.slot.u").await;
        let sd = seed_seg(&mut gpu, Dtype::F8E4M3, k * RH * RI, &d, "real.slot.d").await;
        let sgs = seed_seg(&mut gpu, Dtype::F32, k * sr * sc, &gs, "real.slot.gs").await;
        let sus = seed_seg(&mut gpu, Dtype::F32, k * sr * sc, &us, "real.slot.us").await;
        let sds = seed_seg(
            &mut gpu,
            Dtype::F32,
            k * RH / 128 * RI / 128,
            &ds,
            "real.slot.ds",
        )
        .await;

        let res_slot = gpu.alloc(Dtype::U32, RE, "real.res_slot").await.unwrap();
        let mut ident: Vec<u32> = (0..RE as u32).collect();
        for v in ident.iter_mut().skip(k) {
            *v = u32::MAX;
        }
        gpu.htod_batch(&[(&res_slot, 0, &u32b(&ident))])
            .await
            .unwrap();
        let res_expert = gpu.alloc(Dtype::U32, k, "real.res_expert").await.unwrap();
        gpu.htod_batch(&[(&res_expert, 0, &u32b(&(0..k as u32).collect::<Vec<_>>()))])
            .await
            .unwrap();
        let lastuse = gpu.alloc(Dtype::U32, k, "real.lastuse").await.unwrap();
        let step = gpu.alloc(Dtype::U32, 1, "real.step").await.unwrap();
        let waves = gpu.alloc(Dtype::U32, RE, "real.waves").await.unwrap();
        let step_slot = gpu.alloc(Dtype::U32, RE, "real.step_slot").await.unwrap();
        let plan = gpu.alloc(Dtype::U32, 2 * k, "real.plan").await.unwrap();
        let plan_count = gpu.alloc(Dtype::U32, 1, "real.plan_count").await.unwrap();
        let hits = gpu.alloc(Dtype::U32, RE, "real.hits").await.unwrap();
        let page = gpu.alloc(Dtype::U32, RE, "real.page").await.unwrap();

        let layer = PagedExpertLayer {
            host: PagedHost::Fp8(PagedHostBank {
                gate: TensorOps::of_block(host[0].id, Dtype::F8E4M3, vec![RE * RI, RH]),
                up: TensorOps::of_block(host[1].id, Dtype::F8E4M3, vec![RE * RI, RH]),
                down: TensorOps::of_block(host[2].id, Dtype::F8E4M3, vec![RE * RH, RI]),
                gate_scale: TensorOps::of_block(host[3].id, Dtype::F32, vec![RE * sr, sc]),
                up_scale: TensorOps::of_block(host[4].id, Dtype::F32, vec![RE * sr, sc]),
                down_scale: TensorOps::of_block(
                    host[5].id,
                    Dtype::F32,
                    vec![RE * RH / 128, RI / 128],
                ),
            }),
            slot: PagedSlot::Fp8(ExpertBankTensors {
                gate: TensorOps::of_block(sg.id, Dtype::F8E4M3, vec![k * RI, RH]),
                up: TensorOps::of_block(su.id, Dtype::F8E4M3, vec![k * RI, RH]),
                down: TensorOps::of_block(sd.id, Dtype::F8E4M3, vec![k * RH, RI]),
                gate_scale: TensorOps::of_block(sgs.id, Dtype::F32, vec![k * sr, sc]),
                up_scale: TensorOps::of_block(sus.id, Dtype::F32, vec![k * sr, sc]),
                down_scale: TensorOps::of_block(sds.id, Dtype::F32, vec![k * RH / 128, RI / 128]),
            }),
            state: PagedState {
                res_slot: TensorOps::of_block(res_slot.id, Dtype::U32, vec![RE]),
                res_expert: TensorOps::of_block(res_expert.id, Dtype::U32, vec![k]),
                lastuse: TensorOps::of_block(lastuse.id, Dtype::U32, vec![k]),
                step: TensorOps::of_block(step.id, Dtype::U32, vec![1]),
                waves: TensorOps::of_block(waves.id, Dtype::U32, vec![RE]),
                step_slot: TensorOps::of_block(step_slot.id, Dtype::U32, vec![RE]),
                plan: TensorOps::of_block(plan.id, Dtype::U32, vec![2 * k]),
                plan_count: TensorOps::of_block(plan_count.id, Dtype::U32, vec![1]),
                hits: TensorOps::of_block(hits.id, Dtype::U32, vec![RE]),
                page: TensorOps::of_block(page.id, Dtype::U32, vec![RE]),
                stat: PagedStat {
                    tensor: TensorOps::zeros(Dtype::U32, vec![PagedStat::host_words(E)]),
                    dev: None,
                    host: 0,
                    experts: E,
                },
            },
            ring: None,
            cpu_share: None,
            cpu_bridge: None,
        };

        // **原始 checkpoint oracle**（非循环）：槽里 expert 7 的 vendored 窗口
        // 必须等于 safetensors 里该 expert 的原始字节（TP 窗口：gate 切行 /
        // down 切列）。前面「host store ↔ 全驻留」用的是同一条 copy 通道，
        // 抓不到源窗口本身的错；这里直接读 inner 源。
        if k > 7 {
            let inner = src.inner();
            let mut want = vec![0u8; RI * RH];
            crate::module::WeightSource::copy_native_into(
                inner,
                &format!("model.language_model.layers.{layer_idx}.mlp.experts.7.gate_proj.weight"),
                slice * RI * RH,
                RI * RH,
                &mut want,
            )
            .expect("inner copy_native_into")
            .expect("inner 原始通道");
            let mut got = vec![0u8; RI * RH];
            let off_bytes = 7 * RI * RH;
            gpu.dtoh_at(&sg, off_bytes, &mut got)
                .await
                .expect("dtoh slot gate");
            assert_eq!(
                got, want,
                "槽 expert7 gate 与 checkpoint 原始字节不一致（slice={slice}）"
            );
            // down 的 TP 列窗口：抽两行
            for row in [0usize, 1000] {
                let mut w = vec![0u8; RI];
                crate::module::WeightSource::copy_native_into(
                    inner,
                    &format!(
                        "model.language_model.layers.{layer_idx}.mlp.experts.7.down_proj.weight"
                    ),
                    row * 512 + slice * RI,
                    RI,
                    &mut w,
                )
                .expect("inner down")
                .expect("inner down 原始通道");
                let mut g = vec![0u8; RI];
                let base = 7 * RH * RI + row * RI;
                gpu.dtoh_at(&sd, base, &mut g)
                    .await
                    .expect("dtoh slot down");
                assert_eq!(
                    g, w,
                    "槽 expert7 down row{row} 与 checkpoint 不一致（slice={slice}）"
                );
            }
            eprintln!("[paged-real] expert7 原始 checkpoint oracle 通过（slice={slice}）");
        }

        let spec = MoeSpec::new(RH, RE, RTOPK, RI, RI, true).unwrap();
        for seed in [1.0f32, 2.0] {
            let router: Vec<f32> = (0..RE * RH)
                .map(|i| ((i as f32 + seed) * 0.003).sin() * 0.05)
                .collect();
            let x: Vec<f32> = (0..RT * RH)
                .map(|i| ((i as f32 + seed) * 0.007).cos() * 0.2)
                .collect();
            let rt = TensorOps::from_host(Dtype::F32, vec![RE, RH], &f32b(&router));
            let xt = TensorOps::from_host(Dtype::F16, vec![RT, RH], &h16(&x));
            let want = eval_ops(routed_forward(spec, &xt, &rt, &full).step(), &mut gpu)
                .await
                .expect("full");
            let mut wb = vec![0u8; RT * RH * 2];
            gpu.dtoh(&want, &mut wb).await.unwrap();
            let ps = PagedSpec::new(RE, k).unwrap();
            let got = eval_ops(
                routed_forward_paged(spec, &xt, &rt, &layer, &ps).step(),
                &mut gpu,
            )
            .await
            .expect("paged");
            let mut gb = vec![0u8; RT * RH * 2];
            gpu.dtoh(&got, &mut gb).await.unwrap();
            assert_eq!(wb, gb, "真权重单层逐位不一致（K={k}, seed={seed}）");
            assert!(wb.iter().any(|b| *b != 0), "参考输出全零");
        }
        eprintln!("[paged-real] layer{layer_idx} slice{slice} K={k} 逐位一致（2 seeds × T={RT}）");

        // 可选微基准：`OWL_PAGED_BENCH=<iters>` 时对 full / paged 各跑 N 次
        // （T=1 单波 decode 形态；每轮一次 dtoh 2B 作为同步点）。
        if let Ok(n) = std::env::var("OWL_PAGED_BENCH") {
            let iters: usize = n.parse().unwrap_or(20);
            let bt: usize = std::env::var("OWL_PAGED_BENCH_T")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(1);
            let cold = std::env::var("OWL_PAGED_BENCH_MISS").ok().as_deref() == Some("1");
            let mk = |seed: f32| {
                let router: Vec<f32> = (0..RE * RH)
                    .map(|i| ((i as f32 + seed) * 0.003).sin() * 0.05)
                    .collect();
                let x: Vec<f32> = (0..bt * RH)
                    .map(|i| ((i as f32 + seed) * 0.007).cos() * 0.2)
                    .collect();
                (
                    TensorOps::from_host(Dtype::F32, vec![RE, RH], &f32b(&router)),
                    TensorOps::from_host(Dtype::F16, vec![bt, RH], &h16(&x)),
                )
            };
            let (rt, xt) = mk(0.0);
            let ps = PagedSpec::new(RE, k).unwrap();
            // 全驻留对照必须是**已物化块**（`from_host` 每次 eval 会重新上传 400MB）。
            let mut mats = Vec::new();
            for t in [
                &full.gate,
                &full.up,
                &full.down,
                &full.gate_scale,
                &full.up_scale,
                &full.down_scale,
            ] {
                let b = eval_ops(t.step(), &mut gpu).await.unwrap();
                mats.push(TensorOps::of_block(b.id, t.dtype(), t.shape().to_vec()));
            }
            let full_m = ExpertBankTensors {
                gate: mats[0].clone(),
                up: mats[1].clone(),
                down: mats[2].clone(),
                gate_scale: mats[3].clone(),
                up_scale: mats[4].clone(),
                down_scale: mats[5].clone(),
            };
            for _ in 0..3 {
                let _ = eval_ops(routed_forward(spec, &xt, &rt, &full_m).step(), &mut gpu).await;
                let _ = eval_ops(
                    routed_forward_paged(spec, &xt, &rt, &layer, &ps).step(),
                    &mut gpu,
                )
                .await;
            }
            // 冷路由：每轮换 seed ⇒ 路由几乎全新，触发搬页（测 copy 成本）。
            let cold_inputs: Vec<(TensorOps, TensorOps)> =
                (0..iters).map(|i| mk(1.0 + i as f32 * 0.37)).collect();
            // 不逐轮 dtoh（那是一次 ~1.5ms 的同步往返）；整段入队后一次栅栏。
            let t = std::time::Instant::now();
            for _ in 0..iters {
                let _ = eval_ops(routed_forward(spec, &xt, &rt, &full_m).step(), &mut gpu).await;
            }
            gpu.sync().await.unwrap();
            let full_us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let t = std::time::Instant::now();
            let mut cold_iter = cold_inputs.iter();
            for _ in 0..iters {
                let (r, x) = if cold {
                    let (r_in, x_in) = cold_iter.next().expect("cold_inputs 长度 = iters");
                    (r_in, x_in)
                } else {
                    (&rt, &xt)
                };
                let _ = eval_ops(
                    routed_forward_paged(spec, x, r, &layer, &ps).step(),
                    &mut gpu,
                )
                .await;
            }
            gpu.sync().await.unwrap();
            let paged_us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
            eprintln!(
                "[paged-bench] layer{layer_idx} T={bt} K={k} cold={cold}: full {full_us:.1}us / paged {paged_us:.1}us (+{:.1}us)",
                paged_us - full_us
            );
            // 机器基线：拷贝引擎 H2D（htod_batch）带宽；对照 SM 读 UVA 的 copy 核。
            if std::env::var("OWL_PAGED_BENCH_H2D").is_ok() {
                const MB: usize = 64;
                let bytes = MB << 20;
                let (hb, _) = gpu.host_alloc(bytes, "bench.h2d").await.unwrap();
                let db = gpu
                    .alloc_uninit(Dtype::U8, bytes, "bench.h2d.d")
                    .await
                    .unwrap();
                let h = vec![0xA5u8; bytes];
                let t = std::time::Instant::now();
                let reps = 5;
                for _ in 0..reps {
                    gpu.htod_batch(&[(&db, 0, &h)]).await.unwrap();
                }
                gpu.sync().await.unwrap();
                let s = t.elapsed().as_secs_f64();
                eprintln!(
                    "[paged-bench] H2D copy-engine: {:.2} GB/s（{} MiB × {}）",
                    (bytes * reps) as f64 / s / 1e9,
                    MB,
                    reps
                );
                gpu.free(&[db.id]).await.unwrap();
                gpu.host_release(vec![hb.id]).await.unwrap();
            }
        }
    }

    // ── AWQ-INT4（g32）门 ────────────────────────────────────────────────

    fn bf16b(v: &[f32]) -> Vec<u8> {
        v.iter()
            .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    }

    /// 合成 nibble（文件语义 = q-8 的 int4 补码；核内 `^8` 还原）。
    fn nibq(n: usize, seed: usize) -> Vec<u8> {
        (0..n)
            .map(|i| {
                let lo = ((i * 7 + seed * 13) % 16) as u8;
                let hi = ((i * 5 + seed * 3 + 1) % 16) as u8;
                lo | (hi << 4)
            })
            .collect()
    }

    /// 合成 zp：每 word 沿 out 压 8 个 int4（LSB 先）。
    fn zpw(rows: usize, groups: usize, seed: usize) -> Vec<u32> {
        let mut out = vec![0u32; (rows / 8) * groups];
        for (w, slot) in out.iter_mut().enumerate() {
            let mut v = 0u32;
            for j in 0..8 {
                let z = ((w * 3 + j * 5 + seed) % 16) as u32;
                v |= z << (4 * j);
            }
            *slot = v;
        }
        out
    }

    /// CPU 真值：按文件语义反量化（q/z 都 `^8`），f32 累加。
    #[allow(clippy::too_many_arguments)]
    fn awq_matmul(
        x: &[f32],
        n: usize,
        w: &[u8],
        s: &[f32],
        zp: &[u32],
        off: &[f32],
        rows: usize,
        cols: usize,
    ) -> Vec<f32> {
        let groups = cols / 32;
        let mut y = vec![0.0f32; n * rows];
        for t in 0..n {
            // dispatch 序：第 t 行属于 off[e]..off[e+1] 的 expert
            let ex = off
                .windows(2)
                .position(|w| (w[0] as usize) <= t && t < (w[1] as usize))
                .expect("off 覆盖每个 dispatch 行");
            for r in 0..rows {
                let gr = ex * rows + r; // bank 全局行
                let mut acc = 0.0f32;
                for c in 0..cols {
                    let byte = w[gr * (cols / 2) + c / 2];
                    let nib = if c % 2 == 0 { byte & 0xF } else { byte >> 4 };
                    let q = nib as i32;
                    let word = zp[(gr / 8) * groups + c / 32];
                    let z = ((word >> (4 * (gr % 8))) & 0xF) as i32;
                    acc += (q - z) as f32 * s[gr * groups + c / 32] * x[t * cols + c];
                }
                y[t * rows + r] = acc;
            }
        }
        y
    }

    async fn awq_fixture(
        gpu: &mut owl_cuda::GpuClient,
        e: usize,
        k: usize,
        i: usize,
        h: usize,
    ) -> ([Vec<u8>; 9], PagedExpertLayer) {
        let gw = nibq(e * i * (h / 2), 1);
        let uw = nibq(e * i * (h / 2), 2);
        let dw = nibq(e * h * (i / 2), 3);
        let gsv: Vec<f32> = (0..e * i * (h / 32))
            .map(|x| 0.002 + (x % 7) as f32 * 0.001)
            .collect();
        let usv: Vec<f32> = (0..e * i * (h / 32))
            .map(|x| 0.002 + (x % 5) as f32 * 0.001)
            .collect();
        let dsv: Vec<f32> = (0..e * h * (i / 32))
            .map(|x| 0.002 + (x % 3) as f32 * 0.001)
            .collect();
        let gz = zpw(e * i, h / 32, 4);
        let uz = zpw(e * i, h / 32, 5);
        let dz = zpw(e * h, i / 32, 6);

        let gs = bf16b(&gsv);
        let us = bf16b(&usv);
        let ds = bf16b(&dsv);
        let gzb = u32b(&gz);
        let uzb = u32b(&uz);
        let dzb = u32b(&dz);

        let parts: [Vec<u8>; 9] = [
            gw.clone(),
            uw.clone(),
            dw.clone(),
            gs.clone(),
            us.clone(),
            ds.clone(),
            gzb.clone(),
            uzb.clone(),
            dzb.clone(),
        ];
        let table: [Vec<u8>; 9] = parts.clone();
        let host = AwqHostBank {
            gate: TensorOps::from_host(Dtype::U8, vec![e * i, h / 2], &gw),
            up: TensorOps::from_host(Dtype::U8, vec![e * i, h / 2], &uw),
            down: TensorOps::from_host(Dtype::U8, vec![e * h, i / 2], &dw),
            gate_scale: TensorOps::from_host(Dtype::BF16, vec![e * i, h / 32], &gs),
            up_scale: TensorOps::from_host(Dtype::BF16, vec![e * i, h / 32], &us),
            down_scale: TensorOps::from_host(Dtype::BF16, vec![e * h, i / 32], &ds),
            gate_zp: TensorOps::from_host(Dtype::U32, vec![e * (i / 8), h / 32], &gzb),
            up_zp: TensorOps::from_host(Dtype::U32, vec![e * (i / 8), h / 32], &uzb),
            down_zp: TensorOps::from_host(Dtype::U32, vec![e * (h / 8), i / 32], &dzb),
            cpu: None,
        };
        // 槽（K 行）：seed = host 前缀的 k 个 expert。
        //
        // ⚠️ **必须是真块（alloc + htod），不能用 `from_host`**:`from_host` 是
        // 值语义节点,每次 eval 都会**重新上传**——而 `plan`/`copy` 的语义是
        // "槽 bank 是跨步常驻状态"(命中就不搬)。用 from_host 时第二轮会把
        // 上一轮搬进来的 expert 抹回初始 seed,`res_slot` 却说它还在 ⇒ 第二轮
        // 起算错（2026-12-06 实测:单波两轮门第一轮过、第二轮 token 1 全错）。
        async fn seed(
            gpu: &mut owl_cuda::GpuClient,
            dtype: Dtype,
            shape: [usize; 2],
            data: Vec<u8>,
            name: &str,
        ) -> TensorOps {
            let elems = shape[0] * shape[1];
            let blk = gpu.alloc_uninit(dtype, elems, name).await.unwrap();
            gpu.htod_batch(&[(&blk, 0, &data)]).await.unwrap();
            TensorOps::of_block(blk.id, dtype, shape.to_vec())
        }
        let slot = AwqBankTensors {
            gate: seed(
                gpu,
                Dtype::U8,
                [k * i, h / 2],
                gw[..k * i * (h / 2)].to_vec(),
                "awq.slot.gate",
            )
            .await,
            up: seed(
                gpu,
                Dtype::U8,
                [k * i, h / 2],
                uw[..k * i * (h / 2)].to_vec(),
                "awq.slot.up",
            )
            .await,
            down: seed(
                gpu,
                Dtype::U8,
                [k * h, i / 2],
                dw[..k * h * (i / 2)].to_vec(),
                "awq.slot.down",
            )
            .await,
            gate_scale: seed(
                gpu,
                Dtype::BF16,
                [k * i, h / 32],
                gs[..k * i * (h / 32) * 2].to_vec(),
                "awq.slot.gs",
            )
            .await,
            up_scale: seed(
                gpu,
                Dtype::BF16,
                [k * i, h / 32],
                us[..k * i * (h / 32) * 2].to_vec(),
                "awq.slot.us",
            )
            .await,
            down_scale: seed(
                gpu,
                Dtype::BF16,
                [k * h, i / 32],
                ds[..k * h * (i / 32) * 2].to_vec(),
                "awq.slot.ds",
            )
            .await,
            gate_zp: seed(
                gpu,
                Dtype::U32,
                [k * (i / 8), h / 32],
                gzb[..k * (i / 8) * (h / 32) * 4].to_vec(),
                "awq.slot.gz",
            )
            .await,
            up_zp: seed(
                gpu,
                Dtype::U32,
                [k * (i / 8), h / 32],
                uzb[..k * (i / 8) * (h / 32) * 4].to_vec(),
                "awq.slot.uz",
            )
            .await,
            down_zp: seed(
                gpu,
                Dtype::U32,
                [k * (h / 8), i / 32],
                dzb[..k * (h / 8) * (i / 32) * 4].to_vec(),
                "awq.slot.dz",
            )
            .await,
        };
        let (state, _pc) = awq_state(gpu, e, k).await;
        let layer = PagedExpertLayer {
            host: PagedHost::Awq(host),
            slot: PagedSlot::Awq(slot),
            state,
            ring: None,
            cpu_share: None,
            cpu_bridge: None,
        };
        (table, layer)
    }

    async fn awq_state(gpu: &mut owl_cuda::GpuClient, e: usize, k: usize) -> (PagedState, Bytes) {
        let res_slot = gpu.alloc(Dtype::U32, e, "awq.res_slot").await.unwrap();
        let mut ident: Vec<u32> = (0..e as u32).collect();
        for v in ident.iter_mut().skip(k) {
            *v = u32::MAX;
        }
        gpu.htod_batch(&[(&res_slot, 0, &u32b(&ident))])
            .await
            .unwrap();
        let res_expert = gpu.alloc(Dtype::U32, k, "awq.res_expert").await.unwrap();
        gpu.htod_batch(&[(&res_expert, 0, &u32b(&(0..k as u32).collect::<Vec<_>>()))])
            .await
            .unwrap();
        let lastuse = gpu.alloc(Dtype::U32, k, "awq.lastuse").await.unwrap();
        let step = gpu.alloc(Dtype::U32, 1, "awq.step").await.unwrap();
        let waves = gpu.alloc(Dtype::U32, e, "awq.waves").await.unwrap();
        let step_slot = gpu.alloc(Dtype::U32, e, "awq.step_slot").await.unwrap();
        let plan = gpu.alloc(Dtype::U32, 2 * k, "awq.plan").await.unwrap();
        let plan_count = gpu.alloc(Dtype::U32, 1, "awq.plan_count").await.unwrap();
        let hits = gpu.alloc(Dtype::U32, e, "awq.hits").await.unwrap();
        let page = gpu.alloc(Dtype::U32, e, "awq.page").await.unwrap();
        let state = PagedState {
            res_slot: TensorOps::of_block(res_slot.id, Dtype::U32, vec![e]),
            res_expert: TensorOps::of_block(res_expert.id, Dtype::U32, vec![k]),
            lastuse: TensorOps::of_block(lastuse.id, Dtype::U32, vec![k]),
            step: TensorOps::of_block(step.id, Dtype::U32, vec![1]),
            waves: TensorOps::of_block(waves.id, Dtype::U32, vec![e]),
            step_slot: TensorOps::of_block(step_slot.id, Dtype::U32, vec![e]),
            plan: TensorOps::of_block(plan.id, Dtype::U32, vec![2 * k]),
            plan_count: TensorOps::of_block(plan_count.id, Dtype::U32, vec![1]),
            hits: TensorOps::of_block(hits.id, Dtype::U32, vec![e]),
            page: TensorOps::of_block(page.id, Dtype::U32, vec![e]),
            stat: PagedStat {
                tensor: TensorOps::zeros(Dtype::U32, vec![PagedStat::host_words(e)]),
                dev: None,
                host: 0,
                experts: e,
            },
        };
        (state, plan_count)
    }

    /// 合成 AWQ 单层：`e = k`（常驻）→ 与 CPU 反量化真值对拍。
    #[tokio::test]
    async fn awq_gu_fused_matches_separate_large() {
        if !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        const H: usize = 2048;
        const I: usize = 512;
        const E: usize = 4;
        let mut gpu = testkit::gpu_client().await;
        let (_parts, layer) = awq_fixture(&mut gpu, E, E, I, H).await;
        let bank = match &layer.slot {
            PagedSlot::Awq(b) => b,
            _ => unreachable!("awq fixture"),
        };
        let n = 8usize;
        let off: Vec<f32> = vec![0.0, 2.0, 4.0, 6.0, 8.0];
        let x: Vec<f32> = (0..n * H)
            .map(|i| ((i as f32 + 1.0) * 0.013).sin() * 0.5)
            .collect();
        let x16 = TensorOps::from_host(Dtype::F16, vec![n, H], &h16(&x));
        let off_t = TensorOps::from_host(Dtype::F32, vec![E + 1], &f32b(&off));
        let gate = crate::layers::qwen4::moe::expert_gemm::moe_expert_gemm_w4a16(
            &x16,
            &off_t,
            &bank.gate,
            &bank.gate_scale,
            &bank.gate_zp,
            n,
            I,
            H,
            E,
        );
        let up = crate::layers::qwen4::moe::expert_gemm::moe_expert_gemm_w4a16(
            &x16,
            &off_t,
            &bank.up,
            &bank.up_scale,
            &bank.up_zp,
            n,
            I,
            H,
            E,
        );
        let sep = silu_mul(&gate, &up);
        let fused = crate::layers::qwen4::moe::expert_gemm::moe_expert_gate_up_silu_w4a16(
            &x16,
            &off_t,
            &bank.gate,
            &bank.gate_scale,
            &bank.gate_zp,
            &bank.up,
            &bank.up_scale,
            &bank.up_zp,
            n,
            I,
            H,
            E,
            None,
        );
        let sep_b = eval_ops(sep.step(), &mut gpu).await.expect("sep");
        let fus_b = eval_ops(fused.step(), &mut gpu).await.expect("fused");
        let mut a = vec![0u8; n * I * 2];
        let mut b = vec![0u8; n * I * 2];
        gpu.dtoh(&sep_b, &mut a).await.unwrap();
        gpu.dtoh(&fus_b, &mut b).await.unwrap();
        if a != b {
            let at = a
                .chunks_exact(2)
                .zip(b.chunks_exact(2))
                .position(|(x, y)| x != y)
                .unwrap_or(0);
            let r = at / I;
            let c = at % I;
            eprintln!(
                "[gu-large] first diff row={r} col={c}: sep={:02x?} fused={:02x?}",
                &a[at * 2..at * 2 + 2],
                &b[at * 2..at * 2 + 2]
            );
        }
        assert_eq!(a, b, "gate/up/silu 融合核与分开臂不一致");
    }

    #[tokio::test]
    async fn awq_kernel_matches_cpu_reference() {
        if !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        const H: usize = 256;
        const I: usize = 128;
        const E: usize = 8;
        let mut gpu = testkit::gpu_client().await;
        let (parts, layer) = awq_fixture(&mut gpu, E, E, I, H).await;
        let bank = match &layer.slot {
            PagedSlot::Awq(b) => b,
            _ => unreachable!("awq fixture"),
        };
        // entries: 每 expert 3 个 token（32 行，最后 expert 少一个）
        let n = 23usize;
        let mut off = vec![0f32; E + 1];
        for e in 0..E {
            off[e + 1] = ((e + 1) * n / E) as f32;
        }
        let x: Vec<f32> = (0..n * H)
            .map(|i| ((i as f32 + 1.0) * 0.013).sin() * 0.5)
            .collect();
        let x16 = TensorOps::from_host(Dtype::F16, vec![n, H], &h16(&x));
        let off_t = TensorOps::from_host(Dtype::F32, vec![E + 1], &f32b(&off));

        let gate = crate::layers::qwen4::moe::expert_gemm::moe_expert_gemm_w4a16(
            &x16,
            &off_t,
            &bank.gate,
            &bank.gate_scale,
            &bank.gate_zp,
            n,
            I,
            H,
            E,
        );
        let up = crate::layers::qwen4::moe::expert_gemm::moe_expert_gemm_w4a16(
            &x16,
            &off_t,
            &bank.up,
            &bank.up_scale,
            &bank.up_zp,
            n,
            I,
            H,
            E,
        );
        let act = silu_mul(&gate, &up);
        // 融合核与分开两核 + silu_mul 逐位对拍（临时门；通过后保留为回归）。
        let act_fused = crate::layers::qwen4::moe::expert_gemm::moe_expert_gate_up_silu_w4a16(
            &x16,
            &off_t,
            &bank.gate,
            &bank.gate_scale,
            &bank.gate_zp,
            &bank.up,
            &bank.up_scale,
            &bank.up_zp,
            n,
            I,
            H,
            E,
            None,
        );
        let sep_b = eval_ops(act.step(), &mut gpu).await.expect("eval act sep");
        let fus_b = eval_ops(act_fused.step(), &mut gpu)
            .await
            .expect("eval act fused");
        let mut sep_raw = vec![0u8; n * I * 2];
        let mut fus_raw = vec![0u8; n * I * 2];
        gpu.dtoh(&sep_b, &mut sep_raw).await.unwrap();
        gpu.dtoh(&fus_b, &mut fus_raw).await.unwrap();
        if sep_raw != fus_raw {
            let at = sep_raw
                .chunks_exact(2)
                .zip(fus_raw.chunks_exact(2))
                .position(|(a, b)| a != b)
                .unwrap_or(0);
            eprintln!(
                "[awq-gu] 融合核与分开臂不一致 at elem {at}: sep={:02x?} fused={:02x?}",
                &sep_raw[at * 2..at * 2 + 2],
                &fus_raw[at * 2..at * 2 + 2]
            );
            panic!("gate/up/silu 融合核输出不一致");
        }
        let ye = crate::layers::qwen4::moe::expert_gemm::moe_expert_gemm_w4a16(
            &act,
            &off_t,
            &bank.down,
            &bank.down_scale,
            &bank.down_zp,
            n,
            H,
            I,
            E,
        );
        // 中间门：先单看 gate（排除 silu/down 的误差放大）
        let gate_b = eval_ops(gate.step(), &mut gpu).await.expect("eval gate");
        let mut graw = vec![0u8; n * I * 2];
        gpu.dtoh(&gate_b, &mut graw).await.unwrap();
        let ggot: Vec<f32> = graw
            .chunks_exact(2)
            .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect();
        let gwant = awq_matmul(
            &x,
            n,
            &parts[0],
            &bf16_to_f32(&parts[3]),
            &u32s(&parts[6]),
            &off,
            I,
            H,
        );
        let gworst = ggot
            .iter()
            .zip(gwant.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "[awq-gate] gate-only max|diff|={gworst:.5} got0={} want0={} got1={} want1={}",
            ggot[0], gwant[0], ggot[1], gwant[1]
        );
        let got = eval_ops(ye.step(), &mut gpu).await.expect("eval awq");
        let mut raw = vec![0u8; n * H * 2];
        gpu.dtoh(&got, &mut raw).await.unwrap();
        let got_f: Vec<f32> = raw
            .chunks_exact(2)
            .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect();

        // CPU 真值（逐 expert 段）
        let want_gate = awq_matmul(
            &x,
            n,
            &parts[0],
            &bf16_to_f32(&parts[3]),
            &u32s(&parts[6]),
            &off,
            I,
            H,
        );
        let want_up = awq_matmul(
            &x,
            n,
            &parts[1],
            &bf16_to_f32(&parts[4]),
            &u32s(&parts[7]),
            &off,
            I,
            H,
        );
        let mut act_ref = vec![0.0f32; n * I];
        for i in 0..n * I {
            // GPU 的 gate/up 输出已是 f16；CPU 先铸 f16 再 silu，同域对比。
            let g = half::f16::from_f32(want_gate[i]).to_f32();
            let u = half::f16::from_f32(want_up[i]).to_f32();
            let s = 1.0 / (1.0 + (-g).exp());
            act_ref[i] = g * s * u;
        }
        // silu·mul 的输出被 cast f16 后喂 down（与 GPU 同一输入域）
        let act16: Vec<f32> = act_ref
            .iter()
            .map(|v| half::f16::from_f32(*v).to_f32())
            .collect();
        let want = awq_matmul(
            &act16,
            n,
            &parts[2],
            &bf16_to_f32(&parts[5]),
            &u32s(&parts[8]),
            &off,
            H,
            I,
        );
        let mut worst = 0.0f32;
        for (a, b) in got_f.iter().zip(want.iter()) {
            worst = worst.max((a - b).abs());
        }
        eprintln!("[awq-gate] n={n} max|diff|={worst:.5}");
        assert!(worst <= 5e-3, "AWQ 合成门最大绝对误差 {worst} 超线");
    }

    /// **GEMV vs GEMM 门**（AWQ decode）：同一 bank/输入，两条形态按 f16 容差对拍。
    #[tokio::test]
    async fn awq_gemv_matches_gemm() {
        if !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        const H: usize = 256;
        const I: usize = 128;
        const E: usize = 8;
        const N: usize = 8; // 每 expert 1 个 dispatch 行
        let mut gpu = testkit::gpu_client().await;
        let (_, layer) = awq_fixture(&mut gpu, E, E, I, H).await;
        let bank = match &layer.slot {
            PagedSlot::Awq(b) => b,
            _ => unreachable!(),
        };
        let offv: Vec<f32> = (0..=E).map(|e| e as f32).collect();
        let off = TensorOps::from_host(Dtype::F32, vec![E + 1], &f32b(&offv));
        let x: Vec<f32> = (0..N * H)
            .map(|i| ((i as f32 + 3.0) * 0.013).sin() * 0.5)
            .collect();
        let xe = TensorOps::from_host(Dtype::F16, vec![N, H], &h16(&x));
        let g1 = crate::layers::qwen4::moe::expert_gemm::moe_expert_gemm_w4a16(
            &xe,
            &off,
            &bank.gate,
            &bank.gate_scale,
            &bank.gate_zp,
            N,
            I,
            H,
            E,
        );
        let g2 = crate::layers::qwen4::moe::expert_gemm::moe_expert_gemv_w4a16(
            &xe,
            &off,
            &bank.gate,
            &bank.gate_scale,
            &bank.gate_zp,
            N,
            I,
            H,
            E,
        );
        let b1 = eval_ops(g1.step(), &mut gpu).await.expect("gemm");
        let b2 = eval_ops(g2.step(), &mut gpu).await.expect("gemv");
        let mut v1 = vec![0u8; N * I * 2];
        let mut v2 = vec![0u8; N * I * 2];
        gpu.dtoh(&b1, &mut v1).await.unwrap();
        gpu.dtoh(&b2, &mut v2).await.unwrap();
        let mut worst = 0.0f32;
        for (a, b) in v1.chunks_exact(2).zip(v2.chunks_exact(2)) {
            let a = half::f16::from_le_bytes([a[0], a[1]]).to_f32();
            let b = half::f16::from_le_bytes([b[0], b[1]]).to_f32();
            worst = worst.max((a - b).abs());
        }
        eprintln!("[awq-gemv] GEMV vs GEMM max|diff| = {worst:.5}");
        assert!(worst <= 5e-2, "GEMV vs GEMM 差 {worst} 超线");
    }

    /// **gather 折进 GEMV 门**：`gather + gemv` 与 `gemv_gsrc` **逐位一致**
    #[tokio::test]
    async fn awq_gemv_gsrc_matches_gather() {
        if !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        const H: usize = 256;
        const I: usize = 128;
        const E: usize = 8;
        const N: usize = 8;
        use crate::testkit::{f32b, gpu_client};
        let mut gpu = gpu_client().await;
        let (_, layer) = awq_fixture(&mut gpu, E, E, I, H).await;
        let bank = match &layer.slot {
            PagedSlot::Awq(b) => b,
            _ => unreachable!(),
        };
        let offv: Vec<f32> = (0..=E).map(|e| e as f32).collect();
        let off = TensorOps::from_host(Dtype::F32, vec![E + 1], &f32b(&offv));
        // 两条 token 行 + 交替 src（覆盖 0/1 两种行）
        let x: Vec<f32> = (0..2 * H)
            .map(|i| ((i as f32 + 3.0) * 0.013).sin() * 0.5)
            .collect();
        let x2 = TensorOps::from_host(Dtype::F16, vec![2, H], &h16(&x));
        let srcv: Vec<f32> = (0..N).map(|i| (i % 2) as f32).collect();
        let src = TensorOps::from_host(Dtype::F32, vec![N], &f32b(&srcv));
        let mut dispv = vec![0.0f32; 2 * N];
        dispv[..N].copy_from_slice(&srcv);
        dispv[N..].fill(1.0);
        let disp = TensorOps::from_host(Dtype::F32, vec![2 * N], &f32b(&dispv));
        let xe = gather(&x2, &disp, &off, N, H, E);
        let g1 = crate::layers::qwen4::moe::expert_gemm::moe_expert_gemv_w4a16(
            &xe,
            &off,
            &bank.gate,
            &bank.gate_scale,
            &bank.gate_zp,
            N,
            I,
            H,
            E,
        );
        let g2 = crate::layers::qwen4::moe::expert_gemm::moe_expert_gemv_w4a16_gsrc(
            &x2,
            &off,
            &src,
            &bank.gate,
            &bank.gate_scale,
            &bank.gate_zp,
            N,
            I,
            H,
            E,
        );
        let b1 = eval_ops(g1.step(), &mut gpu).await.expect("gather+gemv");
        let b2 = eval_ops(g2.step(), &mut gpu).await.expect("gemv_gsrc");
        let mut v1 = vec![0u8; N * I * 2];
        let mut v2 = vec![0u8; N * I * 2];
        gpu.dtoh(&b1, &mut v1).await.unwrap();
        gpu.dtoh(&b2, &mut v2).await.unwrap();
        assert_eq!(v1, v2, "gather+gemv 与 gemv_gsrc 不逐位一致");
    }

    /// **decode T=1 gate|up|SiLU 单发 GEMV 门**：与 `gsrc×2 + silu_mul`
    /// 在生产几何（H=2048/I=512/n=8）上**逐位一致**；三发并一发。
    #[tokio::test]
    async fn awq_gemv_gsrc_gu_silu_matches_three_launch() {
        if !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        const H: usize = 2048;
        const I: usize = 512;
        const E: usize = 8;
        const N: usize = 8;
        use crate::testkit::{f32b, gpu_client};
        let mut gpu = gpu_client().await;
        let (_, layer) = awq_fixture(&mut gpu, E, E, I, H).await;
        let bank = match &layer.slot {
            PagedSlot::Awq(b) => b,
            _ => unreachable!(),
        };
        let offv: Vec<f32> = (0..=E).map(|e| e as f32).collect();
        let off = TensorOps::from_host(Dtype::F32, vec![E + 1], &f32b(&offv));
        // decode T=1：一个 token 行，8 个 entry 均 src_row=0
        let x: Vec<f32> = (0..H)
            .map(|i| ((i as f32 + 3.0) * 0.013).sin() * 0.5)
            .collect();
        let xe = TensorOps::from_host(Dtype::F16, vec![1, H], &h16(&x));
        let src = TensorOps::from_host(Dtype::F32, vec![N], &f32b(&vec![0.0f32; N]));
        use crate::layers::qwen4::moe::expert_gemm::{
            moe_expert_gemv_w4a16_gsrc, moe_expert_gemv_w4a16_gsrc_gu_silu,
        };
        let gate = moe_expert_gemv_w4a16_gsrc(
            &xe,
            &off,
            &src,
            &bank.gate,
            &bank.gate_scale,
            &bank.gate_zp,
            N,
            I,
            H,
            E,
        );
        let up = moe_expert_gemv_w4a16_gsrc(
            &xe,
            &off,
            &src,
            &bank.up,
            &bank.up_scale,
            &bank.up_zp,
            N,
            I,
            H,
            E,
        );
        let sep = silu_mul(&gate, &up);
        let fused = moe_expert_gemv_w4a16_gsrc_gu_silu(
            &xe,
            &off,
            &src,
            &bank.gate,
            &bank.gate_scale,
            &bank.gate_zp,
            &bank.up,
            &bank.up_scale,
            &bank.up_zp,
            N,
            I,
            H,
            E,
        );
        assert!(!sep.is_poisoned(), "sep 毒化: {:?}", sep.err);
        assert!(!fused.is_poisoned(), "fused 毒化: {:?}", fused.err);
        let bs = eval_ops(sep.step(), &mut gpu).await.expect("sep");
        let bf = eval_ops(fused.step(), &mut gpu).await.expect("fused");
        let mut vs = vec![0u8; N * I * 2];
        let mut vf = vec![0u8; N * I * 2];
        gpu.dtoh(&bs, &mut vs).await.unwrap();
        gpu.dtoh(&bf, &mut vf).await.unwrap();
        assert_eq!(vs, vf, "gate|up|SiLU 单发 GEMV 与 gsrc×2+silu_mul 不逐位一致");
    }

    /// **AWQ A16 down 的 ids 作业表门**（2026-12-17 复核）。
    ///
    /// 两个事故面（都在 2026-12-17 定谳并修掉）：
    /// 1. `moe_expert_gemm_w4a16_ids` 的三态 scatter 只在 **v2** 核里实现；
    ///    v1 把最后一参当**布尔** scatter（`scatter ? row_map : nullptr`）⇒
    ///    传 2 会拿占位 `no_row_map()` 当输出行映射写坏输出（实测 I=128 的
    ///    小几何 verify：down 输出只剩一行）。现在 v2 不合格 ⇒ 退回 grouped。
    /// 2. 核内 `ex = ids[blockIdx.y]`、`gy = if use_ids && n<e {n} else {e}`；
    ///    **n ≥ e** 时只扫 `ids[0..e]`（entry 序）⇒ 没被扫到的专家整组行不写
    ///    （实测 E=8/n=16：一半输出恒零）。现在 `entries >= slots` 一律 grouped。
    ///
    /// 判据：与「K<E 搬页档（grouped down）」逐位一致，两种 T 各一次：
    /// - T=2（entries=4 < slots=7）⇒ 走 **v2 ids 作业表**；
    /// - T=8（entries=16 ≥ slots=7）⇒ 必须退回 **grouped**。
    #[tokio::test]
    async fn awq_ids_worktable_matches_waves_across_t() {
        if !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        const H: usize = 256;
        const I: usize = 512; // 512 % 256 == 0 ⇒ down 走 v2（ids 档存在）
        const E: usize = 8;
        const TOPK: usize = 2;
        let mut gpu = testkit::gpu_client().await;
        let (_, all) = awq_fixture(&mut gpu, E, E, I, H).await;
        let (_, waves) = awq_fixture(&mut gpu, E, E - 1, I, H).await;
        let spec = MoeSpec::new(H, E, TOPK, I, 128, true).unwrap();
        let ps_all = PagedSpec::new_awq(E, E).unwrap();
        let ps_k = PagedSpec::new_awq(E, E - 1).unwrap();
        for t in [2usize, 8usize] {
            let x: Vec<f32> = (0..t * H)
                .map(|i| ((i as f32 + 7.0) * 0.017).cos() * 0.5)
                .collect();
            let xt = TensorOps::from_host(Dtype::F16, vec![t, H], &h16(&x));
            // 前半 entry 只打专家 0..3，后半只打 4..7 —— 覆盖缺口最容易现形。
            let half = t * TOPK / 2;
            let ids: Vec<f32> = (0..t * TOPK)
                .map(|i| {
                    if i < half {
                        (i % 4) as f32
                    } else {
                        (4 + i % 4) as f32
                    }
                })
                .collect();
            let wt = TensorOps::from_host(Dtype::F32, vec![t * TOPK], &f32b(&vec![0.5; t * TOPK]));
            let it = TensorOps::from_host(Dtype::F32, vec![t * TOPK], &f32b(&ids));
            let a = routed_forward_paged_prepared(spec, &xt, &wt, &it, &all, &ps_all);
            let b = routed_forward_paged_prepared(spec, &xt, &wt, &it, &waves, &ps_k);
            assert!(
                !a.is_poisoned() && !b.is_poisoned(),
                "{:?}/{:?}",
                a.err,
                b.err
            );
            let ab = eval_ops(a.step(), &mut gpu).await.expect("eval all");
            let bb = eval_ops(b.step(), &mut gpu).await.expect("eval waves");
            let mut va = vec![0u8; t * H * 2];
            let mut vb = vec![0u8; t * H * 2];
            gpu.dtoh(&ab, &mut va).await.unwrap();
            gpu.dtoh(&bb, &mut vb).await.unwrap();
            assert_eq!(va, vb, "T={t}: K=E 的 A16 down 与 grouped 档不逐位一致");
        }
    }

    /// **AWQ paged 门**：K = E（常驻，不搬页）vs K = 4（2 波搬页）逐位一致。
    /// 两条路走同一个 4bit 核、同一 combine 序 ⇒ 字节必须完全相同。
    #[tokio::test]
    async fn awq_paged_all_resident_matches_waves() {
        if !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        const H: usize = 256;
        const I: usize = 128;
        const E: usize = 8;
        const K: usize = 4;
        const T: usize = 3;
        const TOPK: usize = 2;
        let mut gpu = testkit::gpu_client().await;
        let (_, all) = awq_fixture(&mut gpu, E, E, I, H).await;
        let (_, waves) = awq_fixture(&mut gpu, E, K, I, H).await;

        let spec = MoeSpec::new(H, E, TOPK, I, 128, true).unwrap();
        let router: Vec<f32> = (0..E * H)
            .map(|i| ((i as f32 + 3.0) * 0.013).sin() * 0.05)
            .collect();
        let x: Vec<f32> = (0..T * H)
            .map(|i| ((i as f32 + 7.0) * 0.017).cos() * 0.5)
            .collect();
        let rt = TensorOps::from_host(Dtype::F32, vec![E, H], &f32b(&router));
        let xt = TensorOps::from_host(Dtype::F16, vec![T, H], &h16(&x));

        let ps_all = PagedSpec::new_awq(E, E).unwrap();
        let ps_k = PagedSpec::new_awq(E, K).unwrap();
        let a = routed_forward_paged(spec, &xt, &rt, &all, &ps_all);
        assert!(!a.is_poisoned(), "all-resident 毒化: {:?}", a.err);
        let b = routed_forward_paged(spec, &xt, &rt, &waves, &ps_k);
        assert!(!b.is_poisoned(), "waves 毒化: {:?}", b.err);
        let ab = eval_ops(a.step(), &mut gpu).await.expect("eval all");
        let bb = eval_ops(b.step(), &mut gpu).await.expect("eval waves");
        let mut want = vec![0u8; T * H * 2];
        let mut got = vec![0u8; T * H * 2];
        gpu.dtoh(&ab, &mut want).await.unwrap();
        gpu.dtoh(&bb, &mut got).await.unwrap();
        assert_eq!(want, got, "AWQ: K=E 常驻 vs K={K} 多波不逐位一致");
    }

    /// **跨步状态漂移门**（2026-12-17 立案）。
    ///
    /// 为什么需要：`res_slot`/`res_expert`/`lastuse` 与**槽 bank 的内容**都是
    /// 跨步常驻状态（LRU 换页），而真实 decode 是一条几百步的序列 ⇒ 「K<E 与
    /// K=E 逐位一致」必须在**槽已经被前几步换过若干轮之后**仍成立。上面几条门
    /// 只跑 1~2 步（且 ids 固定），照不出"状态漂移"类的错。
    ///
    /// 立案现场（2026-12-16）：`residency<1` 时同一 prompt、greedy、重入答案不同
    /// ⇒ 错值依赖驻留表状态。本门逐 step 对拍（t 交替 1/4：单波 + 多波）。
    #[tokio::test]
    async fn awq_paged_state_drift_matches_full() {
        if !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        const H: usize = 256;
        const I: usize = 512;
        const E: usize = 16;
        const K: usize = 5;
        const TOPK: usize = 4;
        const STEPS: usize = 24;
        let mut gpu = testkit::gpu_client().await;
        let (_, full) = awq_fixture(&mut gpu, E, E, I, H).await;
        let (_, paged) = awq_fixture(&mut gpu, E, K, I, H).await;
        let spec = MoeSpec::new(H, E, TOPK, I, 128, true).unwrap();
        let ps_all = PagedSpec::new_awq(E, E).unwrap();
        let ps_k = PagedSpec::new_awq(E, K).unwrap();
        for step in 0..STEPS {
            // 交替单波（t=1 ⇒ entries=TOPK=4 ≤ K）与多波（t=4 ⇒ entries=16 > K）。
            let t = if step % 3 == 0 { 1usize } else { 4usize };
            let total = t * TOPK;
            let x: Vec<f32> = (0..t * H)
                .map(|i| ((i as f32 + 0.37 * step as f32) * 0.017).cos() * 0.5)
                .collect();
            let xt = TensorOps::from_host(Dtype::F16, vec![t, H], &h16(&x));
            // 路由 id：确定性伪随机、每步不同 ⇒ 槽被反复换页（覆盖回搬/回顶）。
            let ids: Vec<f32> = (0..total)
                .map(|i| {
                    let z = (i as u64 * 2_654_435_761 + step as u64 * 40_503 + 17) % 1000;
                    ((z * E as u64) / 1000) as f32
                })
                .collect();
            let w: Vec<f32> = (0..total)
                .map(|i| 0.05 + 0.01 * ((i * 3 + step) % 7) as f32)
                .collect();
            let wt = TensorOps::from_host(Dtype::F32, vec![total], &f32b(&w));
            let it = TensorOps::from_host(Dtype::F32, vec![total], &f32b(&ids));
            let a = routed_forward_paged_prepared(spec, &xt, &wt, &it, &full, &ps_all);
            let b = routed_forward_paged_prepared(spec, &xt, &wt, &it, &paged, &ps_k);
            assert!(
                !a.is_poisoned() && !b.is_poisoned(),
                "step {step}: 毒化 {:?} / {:?}",
                a.err,
                b.err
            );
            let ab = eval_ops(a.step(), &mut gpu).await.expect("eval full");
            let bb = eval_ops(b.step(), &mut gpu).await.expect("eval paged");
            let mut va = vec![0u8; t * H * 2];
            let mut vb = vec![0u8; t * H * 2];
            gpu.dtoh(&ab, &mut va).await.unwrap();
            gpu.dtoh(&bb, &mut vb).await.unwrap();
            assert!(
                va.iter().any(|x| *x != 0),
                "step {step}: 参考输出全零 —— 门没有区分力"
            );
            assert_eq!(
                va, vb,
                "step {step} (t={t}): K={K} 搬页档与全驻留逐位不一致；ids={ids:?}"
            );
        }
    }

    /// **生产几何跨步门**（2026-12-17）：E=256 / H=2048 / I=512 / topk=8，
    /// K=230（= `residency 0.9`）与 T 交替 1/32（decode 单波 + chunk 多波）。
    /// 小几何门只能盖路径，盖不住“真形状下才现形”的寻址/波切。
    #[tokio::test]
    async fn awq_paged_state_drift_prod_geometry() {
        if !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        const H: usize = 2048;
        const I: usize = 512;
        const E: usize = 256;
        const K: usize = 230;
        const TOPK: usize = 8;
        const STEPS: usize = 10;
        let mut gpu = testkit::gpu_client().await;
        let (_, full) = awq_fixture(&mut gpu, E, E, I, H).await;
        let (_, paged) = awq_fixture(&mut gpu, E, K, I, H).await;
        let spec = MoeSpec::new(H, E, TOPK, I, 128, true).unwrap();
        let ps_all = PagedSpec::new_awq(E, E).unwrap();
        let ps_k = PagedSpec::new_awq(E, K).unwrap();
        for step in 0..STEPS {
            let t = if step % 2 == 0 { 1usize } else { 32usize };
            let total = t * TOPK;
            let x: Vec<f32> = (0..t * H)
                .map(|i| ((i as f32 + 0.11 * step as f32) * 0.013).cos() * 0.4)
                .collect();
            let xt = TensorOps::from_host(Dtype::F16, vec![t, H], &h16(&x));
            let ids: Vec<f32> = (0..total)
                .map(|i| {
                    let z = (i as u64 * 2_654_435_761 + step as u64 * 40_503 + 91) % 4096;
                    ((z * E as u64) / 4096) as f32
                })
                .collect();
            let w: Vec<f32> = (0..total)
                .map(|i| 0.05 + 0.01 * ((i * 5 + step) % 9) as f32)
                .collect();
            let wt = TensorOps::from_host(Dtype::F32, vec![total], &f32b(&w));
            let it = TensorOps::from_host(Dtype::F32, vec![total], &f32b(&ids));
            let a = routed_forward_paged_prepared(spec, &xt, &wt, &it, &full, &ps_all);
            let b = routed_forward_paged_prepared(spec, &xt, &wt, &it, &paged, &ps_k);
            assert!(
                !a.is_poisoned() && !b.is_poisoned(),
                "step {step}: 毒化 {:?} / {:?}",
                a.err,
                b.err
            );
            let ab = eval_ops(a.step(), &mut gpu).await.expect("eval full");
            let bb = eval_ops(b.step(), &mut gpu).await.expect("eval paged");
            let mut va = vec![0u8; t * H * 2];
            let mut vb = vec![0u8; t * H * 2];
            gpu.dtoh(&ab, &mut va).await.unwrap();
            gpu.dtoh(&bb, &mut vb).await.unwrap();
            assert!(
                va.iter().any(|x| *x != 0),
                "step {step}: 参考输出全零 —— 门没有区分力"
            );
            assert_eq!(va, vb, "step {step} (t={t}): 生产几何 K=<E 逐位不一致");
        }
    }

    /// 测试用 ring：R 行九段 + host expert 列表。
    async fn test_ring(
        gpu: &mut owl_cuda::GpuClient,
        r: usize,
        host_ids: Vec<u32>,
        i: usize,
        h: usize,
    ) -> PagedRing {
        async fn alloc(
            gpu: &mut owl_cuda::GpuClient,
            dtype: Dtype,
            elems: usize,
            shape: Vec<usize>,
            name: &str,
        ) -> TensorOps {
            let b = gpu.alloc_uninit(dtype, elems, name).await.unwrap();
            TensorOps::of_block(b.id, dtype, shape)
        }
        PagedRing {
            awq: AwqBankTensors {
                gate: alloc(
                    gpu,
                    Dtype::U8,
                    r * i * (h / 2),
                    vec![r * i, h / 2],
                    "ring.g",
                )
                .await,
                up: alloc(
                    gpu,
                    Dtype::U8,
                    r * i * (h / 2),
                    vec![r * i, h / 2],
                    "ring.u",
                )
                .await,
                down: alloc(
                    gpu,
                    Dtype::U8,
                    r * h * (i / 2),
                    vec![r * h, i / 2],
                    "ring.d",
                )
                .await,
                gate_scale: alloc(
                    gpu,
                    Dtype::BF16,
                    r * i * (h / 32),
                    vec![r * i, h / 32],
                    "ring.gs",
                )
                .await,
                up_scale: alloc(
                    gpu,
                    Dtype::BF16,
                    r * i * (h / 32),
                    vec![r * i, h / 32],
                    "ring.us",
                )
                .await,
                down_scale: alloc(
                    gpu,
                    Dtype::BF16,
                    r * h * (i / 32),
                    vec![r * h, i / 32],
                    "ring.ds",
                )
                .await,
                gate_zp: alloc(
                    gpu,
                    Dtype::U32,
                    r * (i / 8) * (h / 32),
                    vec![r * (i / 8), h / 32],
                    "ring.gz",
                )
                .await,
                up_zp: alloc(
                    gpu,
                    Dtype::U32,
                    r * (i / 8) * (h / 32),
                    vec![r * (i / 8), h / 32],
                    "ring.uz",
                )
                .await,
                down_zp: alloc(
                    gpu,
                    Dtype::U32,
                    r * (h / 8) * (i / 32),
                    vec![r * (h / 8), i / 32],
                    "ring.dz",
                )
                .await,
            },
            host_experts: TensorOps::from_host(Dtype::U32, vec![host_ids.len()], &u32b(&host_ids)),
            slots: r,
            cpu_experts: 0,
            cpu_flag: None,
            stream_list: None,
        }
    }

    #[tokio::test]
    async fn paged_map_from_list_smoke() {
        if !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        const H: usize = 256;
        const I: usize = 128;
        const E: usize = 8;
        const K: usize = 4;
        let mut gpu = testkit::gpu_client().await;
        let (_, layer) = awq_fixture(&mut gpu, E, K, I, H).await;
        let rs0 = eval_ops(layer.state.res_slot.step(), &mut gpu)
            .await
            .unwrap();
        let re0 = eval_ops(layer.state.res_expert.step(), &mut gpu)
            .await
            .unwrap();
        let mut rsb = vec![0u8; E * 4];
        let mut reb = vec![0u8; K * 4];
        gpu.dtoh(&rs0, &mut rsb).await.unwrap();
        gpu.dtoh(&re0, &mut reb).await.unwrap();
        let rsv: Vec<u32> = rsb
            .chunks_exact(4)
            .map(|x| u32::from_le_bytes([x[0], x[1], x[2], x[3]]))
            .collect();
        let rev: Vec<u32> = reb
            .chunks_exact(4)
            .map(|x| u32::from_le_bytes([x[0], x[1], x[2], x[3]]))
            .collect();
        eprintln!("[map] res_slot={rsv:?} res_expert={rev:?}");
        let offv: Vec<f32> = (0..=E).map(|i| (i * 2) as f32).collect();
        let off = TensorOps::from_host(Dtype::F32, vec![E + 1], &f32b(&offv));
        let rb = TensorOps::uninit(Dtype::F32, vec![2 * K]);
        let rs = TensorOps::uninit(Dtype::U32, vec![K]);
        let node = map_from_list(
            &layer.state.res_expert,
            &layer.state.res_slot,
            &off,
            &rb,
            &rs,
            K,
            K,
            0,
            K,
            0,
            true,
        );
        // 三个根必须**同一次求值**：`rb/rs` 是 `Op::Uninit` scratch，
        // 单独再 eval 会分配新块，读到的自然全是零（不是核没写）。
        let outs = eval_ops_multi(&[&node, &rb, &rs], &mut gpu, None)
            .await
            .expect("map");
        let mut b = vec![0u8; 2 * K * 4];
        let mut s = vec![0u8; K * 4];
        gpu.dtoh(&outs[1], &mut b).await.unwrap();
        gpu.dtoh(&outs[2], &mut s).await.unwrap();
        let bf: Vec<f32> = b
            .chunks_exact(4)
            .map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]]))
            .collect();
        let su: Vec<u32> = s
            .chunks_exact(4)
            .map(|x| u32::from_le_bytes([x[0], x[1], x[2], x[3]]))
            .collect();
        eprintln!("[map] bounds={bf:?} slots={su:?}");
        assert_eq!(&bf[..2 * K], &[0., 2., 2., 4., 4., 6., 6., 8.]);
        assert_eq!(su, vec![0, 1, 2, 3]);
    }

    /// **第二刀 ring 复制门**：host expert 的九段按批复制到 ring，字节必须
    /// 与 host store 对应 expert 一致；不碰 plan/state。
    #[tokio::test]
    async fn awq_ring_copy_matches_host_store() {
        if !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        const H: usize = 256;
        const I: usize = 128;
        const E: usize = 8;
        const K: usize = 4;
        const R: usize = 2;
        let mut gpu = testkit::gpu_client().await;
        let (_, mut layer) = awq_fixture(&mut gpu, E, K, I, H).await;
        let gw = I * H / 2;
        let gs = I * (H / 32) * 2;
        let gz = (I / 8) * (H / 32) * 4;
        let dw = H * I / 2;
        let ds = H * (I / 32) * 2;
        let dz = (H / 8) * (I / 32) * 4;
        async fn alloc(
            gpu: &mut owl_cuda::GpuClient,
            dtype: Dtype,
            elems: usize,
            shape: Vec<usize>,
            name: &str,
        ) -> TensorOps {
            let b = gpu.alloc_uninit(dtype, elems, name).await.unwrap();
            TensorOps::of_block(b.id, dtype, shape)
        }
        let ring = PagedRing {
            awq: AwqBankTensors {
                gate: alloc(
                    &mut gpu,
                    Dtype::U8,
                    R * I * (H / 2),
                    vec![R * I, H / 2],
                    "ring.g",
                )
                .await,
                up: alloc(
                    &mut gpu,
                    Dtype::U8,
                    R * I * (H / 2),
                    vec![R * I, H / 2],
                    "ring.u",
                )
                .await,
                down: alloc(
                    &mut gpu,
                    Dtype::U8,
                    R * H * (I / 2),
                    vec![R * H, I / 2],
                    "ring.d",
                )
                .await,
                gate_scale: alloc(
                    &mut gpu,
                    Dtype::BF16,
                    R * I * (H / 32),
                    vec![R * I, H / 32],
                    "ring.gs",
                )
                .await,
                up_scale: alloc(
                    &mut gpu,
                    Dtype::BF16,
                    R * I * (H / 32),
                    vec![R * I, H / 32],
                    "ring.us",
                )
                .await,
                down_scale: alloc(
                    &mut gpu,
                    Dtype::BF16,
                    R * H * (I / 32),
                    vec![R * H, I / 32],
                    "ring.ds",
                )
                .await,
                gate_zp: alloc(
                    &mut gpu,
                    Dtype::U32,
                    R * (I / 8) * (H / 32),
                    vec![R * (I / 8), H / 32],
                    "ring.gz",
                )
                .await,
                up_zp: alloc(
                    &mut gpu,
                    Dtype::U32,
                    R * (I / 8) * (H / 32),
                    vec![R * (I / 8), H / 32],
                    "ring.uz",
                )
                .await,
                down_zp: alloc(
                    &mut gpu,
                    Dtype::U32,
                    R * (H / 8) * (I / 32),
                    vec![R * (H / 8), I / 32],
                    "ring.dz",
                )
                .await,
            },
            host_experts: TensorOps::from_host(
                Dtype::U32,
                vec![E - K],
                &u32b(&(K..E).map(|x| x as u32).collect::<Vec<_>>()),
            ),
            slots: R,
            cpu_experts: 0,
            cpu_flag: None,
            stream_list: None,
        };
        let host_experts = ring.host_experts.clone();
        layer.ring = Some(ring);
        let _ = host_experts;
        let ps = PagedSpec::new_awq(E, K).unwrap().with_ring_slots(R);
        let spec = MoeSpec::new(H, E, 2, I, 128, true).unwrap();
        let dep = TensorOps::zeros(Dtype::F16, vec![1]);
        let node = copy_ring_awq(
            &spec,
            &ps,
            &layer,
            &layer.ring.as_ref().unwrap().host_experts,
            0,
            R,
            0,
            &dep,
        );
        assert!(!node.is_poisoned(), "ring copy 毒化: {:?}", node.err);
        let _ = eval_ops(node.step(), &mut gpu).await.expect("eval ring");
        let ring = layer.ring.as_ref().unwrap();
        let PagedHost::Awq(h) = &layer.host else {
            unreachable!()
        };
        for (name, hb, rb, part) in [
            ("gate", &h.gate, &ring.awq.gate, gw),
            ("up", &h.up, &ring.awq.up, gw),
            ("down", &h.down, &ring.awq.down, dw),
            ("gate_scale", &h.gate_scale, &ring.awq.gate_scale, gs),
            ("up_scale", &h.up_scale, &ring.awq.up_scale, gs),
            ("down_scale", &h.down_scale, &ring.awq.down_scale, ds),
            ("gate_zp", &h.gate_zp, &ring.awq.gate_zp, gz),
            ("up_zp", &h.up_zp, &ring.awq.up_zp, gz),
            ("down_zp", &h.down_zp, &ring.awq.down_zp, dz),
        ] {
            let mut want = vec![0u8; E * part];
            let mut got = vec![0u8; R * part];
            let hb_b = eval_ops(hb.step(), &mut gpu).await.unwrap();
            let rb_b = eval_ops(rb.step(), &mut gpu).await.unwrap();
            gpu.dtoh(&hb_b, &mut want).await.unwrap();
            gpu.dtoh(&rb_b, &mut got).await.unwrap();
            assert_eq!(
                &want[K * part..(K + 1) * part],
                &got[..part],
                "ring {name} slot0 与 host expert {K} 不一致"
            );
        }
        eprintln!("[ring] R={R}: host expert {K}..{} 九段复制一致", K + R);
    }

    /// **ring prefill 逐位门**：resident K 槽 + host ring 批处理（copy 与
    /// GEMM 双流）必须与 K=E 全驻留逐字节一致。
    #[tokio::test]
    async fn awq_ring_prefill_matches_all_resident() {
        if !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        const H: usize = 256;
        const I: usize = 256;
        const E: usize = 8;
        const K: usize = 4;
        const R: usize = 4;
        const T: usize = 39;
        const TOPK: usize = 2;
        let mut gpu = testkit::gpu_client().await;
        let (_, all) = awq_fixture(&mut gpu, E, E, I, H).await;
        let (_, mut ringl) = awq_fixture(&mut gpu, E, K, I, H).await;
        ringl.ring = Some(test_ring(&mut gpu, R, (K..E).map(|x| x as u32).collect(), I, H).await);

        let spec = MoeSpec::new(H, E, TOPK, I, 128, true).unwrap();
        let router: Vec<f32> = (0..E * H)
            .map(|i| ((i as f32 + 9.0) * 0.013).sin() * 0.05)
            .collect();
        let x: Vec<f32> = (0..T * H)
            .map(|i| ((i as f32 + 3.0) * 0.017).cos() * 0.5)
            .collect();
        let rt = TensorOps::from_host(Dtype::F32, vec![E, H], &f32b(&router));
        let xt = TensorOps::from_host(Dtype::F16, vec![T, H], &h16(&x));
        let ps_all = PagedSpec::new_with_quant(E, E, PagedQuant::AwqG32A8).unwrap();
        let ps_ring = PagedSpec::new_with_quant(E, K, PagedQuant::AwqG32A8)
            .unwrap()
            .with_ring_slots(R);
        let a = routed_forward_paged(spec, &xt, &rt, &all, &ps_all);
        let b = routed_forward_paged(spec, &xt, &rt, &ringl, &ps_ring);
        assert!(!a.is_poisoned(), "all: {:?}", a.err);
        assert!(!b.is_poisoned(), "ring: {:?}", b.err);
        let ab = eval_ops(a.step(), &mut gpu).await.expect("eval all");
        let bb = eval_ops(b.step(), &mut gpu).await.expect("eval ring");
        let mut want = vec![0u8; T * H * 2];
        let mut got = vec![0u8; T * H * 2];
        gpu.dtoh(&ab, &mut want).await.unwrap();
        gpu.dtoh(&bb, &mut got).await.unwrap();
        let diff = want
            .chunks_exact(2)
            .zip(got.chunks_exact(2))
            .filter(|(a, b)| a != b)
            .count();
        let nz = |v: &[u8]| v.chunks_exact(2).filter(|c| c != &[0, 0]).count();
        assert!(nz(&want) > 0, "K=E 参考输出全零（夹具失效）");
        assert!(nz(&got) > 0, "ring 输出全零（路径未发射）");
        assert_eq!(want, got, "ring prefill vs K=E 不逐位一致（diff={diff}）");
    }

    /// **回归门（2026-12-26）**：配置了 `prefill_share`（ring.cpu_experts>0）但
    /// 本 chunk 不满足 CPU-share 条件（t>max_t / 无 cpu_bridge）时，尾部
    /// cpu_experts 个 host expert 必须仍全部走 GPU ring；旧码把 gpu_host_n 固定
    /// 成 host_n−cpu_experts，静默漏掉尾部专家（prompt>1024 时质量退化）。
    #[tokio::test]
    async fn awq_ring_prefill_without_share_still_covers_tail_host_experts() {
        if !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        const H: usize = 256;
        const I: usize = 256;
        const E: usize = 8;
        const K: usize = 4;
        const R: usize = 4;
        const T: usize = 39;
        const TOPK: usize = 2;
        let mut gpu = testkit::gpu_client().await;
        let (_, all) = awq_fixture(&mut gpu, E, E, I, H).await;
        let (_, mut ringl) = awq_fixture(&mut gpu, E, K, I, H).await;
        let mut ring = test_ring(&mut gpu, R, (K..E).map(|x| x as u32).collect(), I, H).await;
        // CPU-share 配置在场，但 layer 没有 cpu_bridge ⇒ share_on=false。
        ring.cpu_experts = 2;
        ring.cpu_flag = Some(TensorOps::zeros(Dtype::U32, vec![E]));
        ring.stream_list = Some(TensorOps::zeros(Dtype::U32, vec![E - K - 2]));
        ringl.ring = Some(ring);

        let spec = MoeSpec::new(H, E, TOPK, I, 128, true).unwrap();
        let router: Vec<f32> = (0..E * H)
            .map(|i| ((i as f32 + 9.0) * 0.013).sin() * 0.05)
            .collect();
        let x: Vec<f32> = (0..T * H)
            .map(|i| ((i as f32 + 3.0) * 0.017).cos() * 0.5)
            .collect();
        let rt = TensorOps::from_host(Dtype::F32, vec![E, H], &f32b(&router));
        let xt = TensorOps::from_host(Dtype::F16, vec![T, H], &h16(&x));
        let ps_all = PagedSpec::new_with_quant(E, E, PagedQuant::AwqG32A8).unwrap();
        let ps_ring = PagedSpec::new_with_quant(E, K, PagedQuant::AwqG32A8)
            .unwrap()
            .with_ring_slots(R);
        let a = routed_forward_paged(spec, &xt, &rt, &all, &ps_all);
        let b = routed_forward_paged(spec, &xt, &rt, &ringl, &ps_ring);
        assert!(!a.is_poisoned(), "all: {:?}", a.err);
        assert!(!b.is_poisoned(), "ring: {:?}", b.err);
        let ab = eval_ops(a.step(), &mut gpu).await.expect("eval all");
        let bb = eval_ops(b.step(), &mut gpu).await.expect("eval ring");
        let mut want = vec![0u8; T * H * 2];
        let mut got = vec![0u8; T * H * 2];
        gpu.dtoh(&ab, &mut want).await.unwrap();
        gpu.dtoh(&bb, &mut got).await.unwrap();
        assert_eq!(want, got, "share_disabled ring prefill 漏掉尾部 host expert");
    }

    /// **ring prefill 生产几何回归门（2026-12-21 质量事故）**：
    /// H=1024 / I=512 / E=128 / K=64 / R=32 / T=39 / topk=8。
    /// 事故根因 = `route_after` 的父先求值、后换流：`xe`（dispatch/gather）第一次
    /// 求值落在 AUX 支流（排在 copy0 之后），而 `pre_q`/GEMM 在 COMPUTE 读它 ⇒
    /// R≥24 大几何输出零/NaN。本门把「R=32 生产几何 ring == K=E 逐位」钉住。
    #[tokio::test]
    async fn awq_ring_prefill_prod_geometry_matches_all_resident() {
        if !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        const H: usize = 2048;
        const I: usize = 512;
        const E: usize = 256;
        const K: usize = 64;
        const R: usize = 32;
        const T: usize = 39;
        const TOPK: usize = 8;
        let mut gpu = testkit::gpu_client().await;
        let (_, all) = awq_fixture(&mut gpu, E, E, I, H).await;
        let (_, mut ringl) = awq_fixture(&mut gpu, E, K, I, H).await;
        ringl.ring = Some(test_ring(&mut gpu, R, (K..E).map(|x| x as u32).collect(), I, H).await);

        let spec = MoeSpec::new(H, E, TOPK, I, 128, true).unwrap();
        let router: Vec<f32> = (0..E * H)
            .map(|i| ((i as f32 + 9.0) * 0.013).sin() * 0.05)
            .collect();
        let x: Vec<f32> = (0..T * H)
            .map(|i| ((i as f32 + 3.0) * 0.017).cos() * 0.5)
            .collect();
        let rt = TensorOps::from_host(Dtype::F32, vec![E, H], &f32b(&router));
        let xt = TensorOps::from_host(Dtype::F16, vec![T, H], &h16(&x));
        let ps_all = PagedSpec::new_with_quant(E, E, PagedQuant::AwqG32A8).unwrap();
        let ps_ring = PagedSpec::new_with_quant(E, K, PagedQuant::AwqG32A8)
            .unwrap()
            .with_ring_slots(R);
        let a = routed_forward_paged(spec, &xt, &rt, &all, &ps_all);
        let b = routed_forward_paged(spec, &xt, &rt, &ringl, &ps_ring);
        assert!(!a.is_poisoned(), "all: {:?}", a.err);
        assert!(!b.is_poisoned(), "ring: {:?}", b.err);
        let ab = eval_ops(a.step(), &mut gpu).await.expect("eval all");
        let bb = eval_ops(b.step(), &mut gpu).await.expect("eval ring");
        let mut want = vec![0u8; T * H * 2];
        let mut got = vec![0u8; T * H * 2];
        gpu.dtoh(&ab, &mut want).await.unwrap();
        gpu.dtoh(&bb, &mut got).await.unwrap();
        let nz = |v: &[u8]| v.chunks_exact(2).filter(|c| c != &[0, 0]).count();
        assert!(nz(&want) > 0, "K=E 参考输出全零（夹具失效）");
        assert!(nz(&got) > 0, "ring 输出全零（路径未发射）");
        assert_eq!(want, got, "生产几何 R=32 ring prefill 与 K=E 不逐位一致");
    }

    /// **生产几何多波门**（H=2048 / I=512 / E=256 / K=255 / T=39 / A8）：
    /// 与真实 Qwen4 专家层同形；K=255 只缺 1 个 expert，覆盖多波 DAG + 单波
    /// plan + `unpermute`/`combine_entries` 的 H=2048 网格（小几何覆盖不到）。
    #[tokio::test]
    async fn awq_prod_geom_multi_wave_matches_all_resident() {
        if !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        const H: usize = 2048;
        const I: usize = 512;
        const E: usize = 256;
        const K: usize = 255;
        const T: usize = 39;
        const TOPK: usize = 8;
        let mut gpu = testkit::gpu_client().await;
        let (_, all) = awq_fixture(&mut gpu, E, E, I, H).await;
        let (_, waves) = awq_fixture(&mut gpu, E, K, I, H).await;

        let spec = MoeSpec::new(H, E, TOPK, I, 128, true).unwrap();
        let router: Vec<f32> = (0..E * H)
            .map(|i| ((i as f32 + 3.0) * 0.013).sin() * 0.05)
            .collect();
        let x: Vec<f32> = (0..T * H)
            .map(|i| ((i as f32 + 7.0) * 0.017).cos() * 0.5)
            .collect();
        let rt = TensorOps::from_host(Dtype::F32, vec![E, H], &f32b(&router));
        let xt = TensorOps::from_host(Dtype::F16, vec![T, H], &h16(&x));

        let ps_all = PagedSpec::new_with_quant(E, E, PagedQuant::AwqG32A8).unwrap();
        let ps_k = PagedSpec::new_with_quant(E, K, PagedQuant::AwqG32A8).unwrap();
        let a = routed_forward_paged(spec, &xt, &rt, &all, &ps_all);
        let b = routed_forward_paged(spec, &xt, &rt, &waves, &ps_k);
        assert!(!a.is_poisoned(), "all-resident 毒化: {:?}", a.err);
        assert!(!b.is_poisoned(), "waves 毒化: {:?}", b.err);
        let ab = eval_ops(a.step(), &mut gpu).await.expect("eval all");
        let bb = eval_ops(b.step(), &mut gpu).await.expect("eval waves");
        let mut want = vec![0u8; T * H * 2];
        let mut got = vec![0u8; T * H * 2];
        gpu.dtoh(&ab, &mut want).await.unwrap();
        gpu.dtoh(&bb, &mut got).await.unwrap();
        let diff = want
            .chunks_exact(2)
            .zip(got.chunks_exact(2))
            .filter(|(a, b)| a != b)
            .count();
        eprintln!("[awq-prod] T={T} diff={diff}/{}", want.len() / 2);
        assert_eq!(want, got, "生产几何多波不逐位一致");
    }

    /// **fused gsrc 逐位门**：AWQ 生产路径的 fused gate/up + src_row 必须与
    /// `gate gsrc GEMM + up gsrc GEMM + silu_mul` 逐位一致。
    #[tokio::test]
    async fn awq_fused_gsrc_matches_separate() {
        if !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        const H: usize = 256;
        const I: usize = 128;
        const E: usize = 8;
        const T: usize = 3;
        const TOPK: usize = 2;
        const N: usize = T * TOPK; // 6 entries
        let mut gpu = testkit::gpu_client().await;
        let (_, layer) = awq_fixture(&mut gpu, E, E, I, H).await;
        let slot = match &layer.slot {
            PagedSlot::Awq(b) => b,
            _ => panic!("awq_fixture 必须产出 Awq slot"),
        };
        let x: Vec<f32> = (0..T * H)
            .map(|i| ((i as f32 + 13.0) * 0.017).sin() * 0.4)
            .collect();
        let xt = TensorOps::from_host(Dtype::F16, vec![T, H], &h16(&x));
        // 3 个 active expert，各 2 entries；src_row 把 entry 映射回 3 个 token。
        let mut off = vec![0f32; E + 1];
        for e in 0..E {
            off[e + 1] = if e < 3 {
                ((e + 1) * 2) as f32
            } else {
                N as f32
            };
        }
        let off_t = TensorOps::from_host(Dtype::F32, vec![E + 1], &f32b(&off));
        let src_v: Vec<f32> = (0..N).map(|i| (i % T) as f32).collect();
        let src_t = TensorOps::from_host(Dtype::F32, vec![N], &f32b(&src_v));
        use crate::layers::qwen4::moe::expert_gemm::{
            moe_expert_gate_up_silu_w4a16, moe_expert_gemm_w4a16_gsrc,
        };
        let gate = moe_expert_gemm_w4a16_gsrc(
            &xt,
            &off_t,
            &slot.gate,
            &slot.gate_scale,
            &slot.gate_zp,
            &src_t,
            N,
            I,
            H,
            E,
        );
        let up = moe_expert_gemm_w4a16_gsrc(
            &xt,
            &off_t,
            &slot.up,
            &slot.up_scale,
            &slot.up_zp,
            &src_t,
            N,
            I,
            H,
            E,
        );
        let sep = silu_mul(&gate, &up);
        let fused = moe_expert_gate_up_silu_w4a16(
            &xt,
            &off_t,
            &slot.gate,
            &slot.gate_scale,
            &slot.gate_zp,
            &slot.up,
            &slot.up_scale,
            &slot.up_zp,
            N,
            I,
            H,
            E,
            Some(&src_t),
        );
        assert!(!sep.is_poisoned(), "separate 毒化: {:?}", sep.err);
        assert!(!fused.is_poisoned(), "fused gsrc 毒化: {:?}", fused.err);
        let a = eval_ops(sep.step(), &mut gpu).await.expect("sep");
        let b = eval_ops(fused.step(), &mut gpu).await.expect("fused");
        let mut av = vec![0u8; N * I * 2];
        let mut bv = vec![0u8; N * I * 2];
        gpu.dtoh(&a, &mut av).await.unwrap();
        gpu.dtoh(&b, &mut bv).await.unwrap();
        assert_eq!(av, bv, "fused gsrc 与 separate gsrc+silu 必须逐位一致");
    }

    /// **W4A8 单 GEMM 探针**（临时诊断）：E=1 / rows=8 / cols=64，权重点积可手算。
    #[tokio::test]
    async fn w4a8_plain_probe() {
        if !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        let (rows, n, e) = (8usize, 3usize, 1usize);
        let cols: usize = std::env::var("OWL_W4A8_PROBE_COLS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(64);
        let mut gpu = testkit::gpu_client().await;
        // 权重 nibble：q[r,k] = ((r*3 + k) % 16)；zp 全 0；s = 1.0
        let mut w = vec![0u8; rows * (cols / 2)];
        for r in 0..rows {
            for k in 0..cols {
                let q = ((r * 3 + k) % 16) as u8;
                let byte = r * (cols / 2) + k / 2;
                if k % 2 == 0 {
                    w[byte] |= q;
                } else {
                    w[byte] |= q << 4;
                }
            }
        }
        // 诊断档：`OWL_W4A8_PROBE_ZP=1` 用带 zp/非均匀 scale 的 bank（与真实
        // 数据同形），否则 zp=0 / s=1（只验 int8 MMA 骨架）。
        let mode = std::env::var("OWL_W4A8_PROBE_MODE").unwrap_or_else(|_| "both".into());
        let groups = cols / 32;
        let sv: Vec<f32> = if mode == "s" || mode == "both" {
            (0..rows * groups)
                .map(|x| 0.002 + (x % 7) as f32 * 0.001)
                .collect()
        } else {
            vec![1.0f32; rows * groups]
        };
        let zv: Vec<u32> = if mode == "zp" || mode == "both" {
            zpw(rows, groups, 3)
        } else {
            vec![0u32; rows.div_ceil(8) * groups]
        };
        let w_t = TensorOps::from_host(Dtype::U8, vec![rows, cols / 2], &w);
        let s_t = TensorOps::from_host(Dtype::BF16, vec![rows, cols / 32], &bf16b(&sv));
        let z_t = TensorOps::from_host(Dtype::U32, vec![rows.div_ceil(8), cols / 32], &u32b(&zv));
        // 激活：±1（int8 精确）
        let x: Vec<f32> = (0..n * cols)
            .map(|i| if i % 3 == 0 { 1.0 } else { -1.0 })
            .collect();
        let x_t = TensorOps::from_host(Dtype::F16, vec![n, cols], &h16(&x));
        let off_t = TensorOps::from_host(Dtype::F32, vec![e + 1], &f32b(&[0.0, n as f32]));

        let a16 = crate::layers::qwen4::moe::expert_gemm::moe_expert_gemm_w4a16(
            &x_t, &off_t, &w_t, &s_t, &z_t, n, rows, cols, e,
        );
        use crate::layers::qwen4::moe::expert_gemm::{moe_expert_gemm_w4a8, moe_quant_i8_row};
        let (q8, qs8) = moe_quant_i8_row(&x_t, n, cols);
        let a8 = moe_expert_gemm_w4a8(
            &q8,
            &qs8,
            &off_t,
            &w_t,
            &s_t,
            &z_t,
            &TensorOps::zeros(Dtype::F32, vec![1]),
            false,
            n,
            rows,
            cols,
            e,
        );
        let b16 = eval_ops(a16.step(), &mut gpu).await.expect("eval 16");
        let b8 = eval_ops(a8.step(), &mut gpu).await.expect("eval 8");
        let mut v16 = vec![0u8; n * rows * 2];
        let mut v8 = vec![0u8; n * rows * 2];
        gpu.dtoh(&b16, &mut v16).await.unwrap();
        gpu.dtoh(&b8, &mut v8).await.unwrap();
        let f = |p: &[u8]| half::f16::from_le_bytes([p[0], p[1]]).to_f32();
        let g16: Vec<f32> = v16.chunks_exact(2).map(f).collect();
        let g8: Vec<f32> = v8.chunks_exact(2).map(f).collect();
        // host 参考：所有 (t, r)
        let want: Vec<f32> = (0..n * rows)
            .map(|i| {
                let (t, r) = (i / rows, i % rows);
                (0..cols)
                    .map(|k| {
                        let q = ((r * 3 + k) % 16) as f32;
                        let g = k / 32;
                        let z = ((zv[(r >> 3) * groups + g] >> (4 * (r & 7))) & 0xF) as f32;
                        (q - z) * sv[r * groups + g] * x[t * cols + k]
                    })
                    .sum()
            })
            .collect();
        let mut worst16 = 0.0f32;
        let mut worst8 = 0.0f32;
        for i in 0..n * rows {
            worst16 = worst16.max((g16[i] - want[i]).abs());
            worst8 = worst8.max((g8[i] - want[i]).abs());
        }
        eprintln!(
            "[probe] cols={cols} n={n} | a16 vs host {worst16:.4e} · a8 vs host {worst8:.4e}"
        );
        eprintln!("[probe] row0 want = {:?}", &want[..8]);
        eprintln!("[probe] row0 a8   = {:?}", &g8[..8]);
    }

    /// **W4A8 对拍门**（2026-12-06）：同一 bank / 同一路由下，
    /// W4A16（f16 激活）vs W4A8（per-token int8 激活 + 组 epilogue）
    /// 的 **gate→up→silu·mul→down** 全链必须落在 int8 量化界内。
    ///
    /// 判据：`max|Δ| ≤ 2e-2 · max|ref| + 2e-3`（吸收 f16 输出舍入 + 激活量化）。
    /// 只测语义；性能由 `w4a8_prefill_ab` 单独量。
    #[tokio::test]
    async fn awq_w4a8_matches_w4a16() {
        if !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        const H: usize = 256;
        const I: usize = 128;
        const E: usize = 2;
        let mut gpu = testkit::gpu_client().await;
        let put = |_v: Vec<u8>| async {};

        // 三组 bank（gate/up: [E*I, H]，down: [E*H, I]）
        let wg = nibq(E * I * (H / 2), 11);
        let wu = nibq(E * I * (H / 2), 12);
        let wd = nibq(E * H * (I / 2), 13);
        let sg: Vec<f32> = (0..E * I * (H / 32))
            .map(|x| 0.002 + (x % 5) as f32 * 0.001)
            .collect();
        let su: Vec<f32> = (0..E * I * (H / 32))
            .map(|x| 0.002 + (x % 7) as f32 * 0.001)
            .collect();
        let sd: Vec<f32> = (0..E * H * (I / 32))
            .map(|x| 0.002 + (x % 3) as f32 * 0.001)
            .collect();
        let zg = zpw(E * I, H / 32, 1);
        let zu = zpw(E * I, H / 32, 2);
        let zd = zpw(E * H, I / 32, 3);
        let _ = put;

        async fn upload(
            gpu: &mut owl_cuda::GpuClient,
            name: &str,
            dt: Dtype,
            n: usize,
            shape: Vec<usize>,
            bytes: &[u8],
        ) -> TensorOps {
            let b = gpu.alloc_uninit(dt, n, name).await.unwrap();
            gpu.htod_batch(&[(&b, 0, bytes)]).await.unwrap();
            TensorOps::of_block(b.id, dt, shape)
        }
        let wg_t = upload(
            &mut gpu,
            "w4a8.wg",
            Dtype::U8,
            wg.len(),
            vec![E * I, H / 2],
            &wg,
        )
        .await;
        let wu_t = upload(
            &mut gpu,
            "w4a8.wu",
            Dtype::U8,
            wu.len(),
            vec![E * I, H / 2],
            &wu,
        )
        .await;
        let wd_t = upload(
            &mut gpu,
            "w4a8.wd",
            Dtype::U8,
            wd.len(),
            vec![E * H, I / 2],
            &wd,
        )
        .await;
        let sg_t = upload(
            &mut gpu,
            "w4a8.sg",
            Dtype::BF16,
            sg.len(),
            vec![E * I, H / 32],
            &bf16b(&sg),
        )
        .await;
        let su_t = upload(
            &mut gpu,
            "w4a8.su",
            Dtype::BF16,
            su.len(),
            vec![E * I, H / 32],
            &bf16b(&su),
        )
        .await;
        let sd_t = upload(
            &mut gpu,
            "w4a8.sd",
            Dtype::BF16,
            sd.len(),
            vec![E * H, I / 32],
            &bf16b(&sd),
        )
        .await;
        let zg_t = upload(
            &mut gpu,
            "w4a8.zg",
            Dtype::U32,
            zg.len(),
            vec![E * (I / 8), H / 32],
            &u32b(&zg),
        )
        .await;
        let zu_t = upload(
            &mut gpu,
            "w4a8.zu",
            Dtype::U32,
            zu.len(),
            vec![E * (I / 8), H / 32],
            &u32b(&zu),
        )
        .await;
        let zd_t = upload(
            &mut gpu,
            "w4a8.zd",
            Dtype::U32,
            zd.len(),
            vec![E * (H / 8), I / 32],
            &u32b(&zd),
        )
        .await;

        // 路由：3 个 entry，2 个 expert（0 → 2 行，1 → 1 行）
        let n: usize = 3;
        // 诊断档：±0.5（int8 量化**精确**）—— 用来把"布局错"与"量化噪声"分开。
        let exact = std::env::var("OWL_W4A8_TEST_EXACT").ok().as_deref() == Some("1");
        let x: Vec<f32> = (0..n * H)
            .map(|i| {
                let v = ((i as f32 + 3.0) * 0.011).sin() * 0.6;
                if exact {
                    if v >= 0.0 {
                        0.5
                    } else {
                        -0.5
                    }
                } else {
                    v
                }
            })
            .collect();
        let x_t = TensorOps::from_host(Dtype::F16, vec![n, H], &h16(&x));
        let off_t = TensorOps::from_host(Dtype::F32, vec![E + 1], &f32b(&[0.0, 2.0, 3.0]));

        // ---- A16 链 ----
        let g16 = crate::layers::qwen4::moe::expert_gemm::moe_expert_gemm_w4a16(
            &x_t, &off_t, &wg_t, &sg_t, &zg_t, n, I, H, E,
        );
        let u16 = crate::layers::qwen4::moe::expert_gemm::moe_expert_gemm_w4a16(
            &x_t, &off_t, &wu_t, &su_t, &zu_t, n, I, H, E,
        );
        let a16 = silu_mul(&g16, &u16);
        let y16 = crate::layers::qwen4::moe::expert_gemm::moe_expert_gemm_w4a16(
            &a16, &off_t, &wd_t, &sd_t, &zd_t, n, H, I, E,
        );

        // ---- A8 链 ----
        use crate::layers::qwen4::moe::expert_gemm::{moe_expert_gemm_w4a8, moe_quant_i8_row};
        let (q8, qs8) = moe_quant_i8_row(&x_t, n, H);
        let g8 = moe_expert_gemm_w4a8(
            &q8,
            &qs8,
            &off_t,
            &wg_t,
            &sg_t,
            &zg_t,
            &TensorOps::zeros(Dtype::F32, vec![1]),
            false,
            n,
            I,
            H,
            E,
        );
        let u8 = moe_expert_gemm_w4a8(
            &q8,
            &qs8,
            &off_t,
            &wu_t,
            &su_t,
            &zu_t,
            &TensorOps::zeros(Dtype::F32, vec![1]),
            false,
            n,
            I,
            H,
            E,
        );
        let a8 = silu_mul(&g8, &u8);
        let (qa8, qas8) = moe_quant_i8_row(&a8, n, I);
        let y8 = moe_expert_gemm_w4a8(
            &qa8,
            &qas8,
            &off_t,
            &wd_t,
            &sd_t,
            &zd_t,
            &TensorOps::zeros(Dtype::F32, vec![1]),
            false,
            n,
            H,
            I,
            E,
        );

        // 分级诊断：gate / act 也各比一次（定位是第一段还是 down 段）。
        stage_diff(&mut gpu, "gate", &g16, &g8).await;
        stage_diff(&mut gpu, "act", &a16, &a8).await;
        let b16 = eval_ops(y16.step(), &mut gpu).await.expect("eval a16");
        let b8 = eval_ops(y8.step(), &mut gpu).await.expect("eval a8");
        let mut v16 = vec![0u8; n * H * 2];
        let mut v8 = vec![0u8; n * H * 2];
        gpu.dtoh(&b16, &mut v16).await.unwrap();
        gpu.dtoh(&b8, &mut v8).await.unwrap();
        let f = |p: &[u8]| half::f16::from_le_bytes([p[0], p[1]]).to_f32();
        let (mut worst, mut maxref) = (0.0f32, 0.0f32);
        for (p, q) in v16.chunks_exact(2).zip(v8.chunks_exact(2)) {
            let (a, b) = (f(p), f(q));
            worst = worst.max((a - b).abs());
            maxref = maxref.max(a.abs());
        }
        eprintln!("[w4a8] W4A16 vs W4A8: max|Δ|={worst:.4e} · max|ref|={maxref:.4e}");
        assert!(
            worst <= 2.0e-2 * maxref + 2.0e-3,
            "W4A8 与 W4A16 超差: max|Δ|={worst} > 2%·{maxref}+2e-3"
        );
    }

    /// **零拷贝银行门**（刀 A 的决定性前置，2026-12-07）：
    /// W4A16 expert GEMM 能不能**直接从锁页 host 内存**读权重（`cudaHostGetDevicePointer`
    /// 的 device alias），而不是先搬进 VRAM？
    ///
    /// 这是 Strata 在同一张 20G 卡上活下来的关键姿势（`q4_tier.cu` 的
    /// `cudaHostAlloc(Mapped)` 冷池 + `q4_moe.cu` 的 `slab_ptrs[e]` 原地读）。
    /// 我们这边的未知数只有一个：GEMM 的 B 载入走 `cp.async`（`owl_w4_cp_async_16`），
    /// 它对零拷贝 host 内存是否合法/优雅。本门直接比对：
    /// 同一份 nibble 放 VRAM vs 放 pinned host（device alias），输出必须**逐位一致**。
    #[tokio::test]
    async fn awq_gemm_reads_host_mapped_bank() {
        if !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        const H: usize = 256;
        const I: usize = 128;
        const E: usize = 1;
        let mut gpu = testkit::gpu_client().await;

        // 权重/scale/zp（一份字节，两处落地）
        let w_host = nibq(E * I * (H / 2), 7);
        let s_v: Vec<f32> = (0..E * I * (H / 32))
            .map(|x| 0.002 + (x % 7) as f32 * 0.001)
            .collect();
        let z_v = zpw(E * I, H / 32, 3);
        let wb = w_host.clone();
        let sb = bf16b(&s_v);
        let zb = u32b(&z_v);

        // ① VRAM 版
        let w_dev = gpu
            .alloc_uninit(Dtype::U8, wb.len(), "probe.w.dev")
            .await
            .unwrap();
        gpu.htod_batch(&[(&w_dev, 0, &wb)]).await.unwrap();
        let w_dev = TensorOps::of_block(w_dev.id, Dtype::U8, vec![E * I, H / 2]);
        // ② 锁页 host 版（host 写 + device alias）
        let (_hb, addr) = gpu.host_alloc(wb.len(), "probe.w.host").await.unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(wb.as_ptr(), addr as *mut u8, wb.len());
        }
        let w_host_blk = gpu
            .host_attach(addr, wb.len(), "probe.w.alias")
            .await
            .unwrap();
        let w_host_t = TensorOps::of_block(w_host_blk.id, Dtype::U8, vec![E * I, H / 2]);

        // 共用 scale/zp/激活/off
        let s_blk = gpu
            .alloc_uninit(Dtype::BF16, sb.len() / 2, "probe.s")
            .await
            .unwrap();
        gpu.htod_batch(&[(&s_blk, 0, &sb)]).await.unwrap();
        let s_t = TensorOps::of_block(s_blk.id, Dtype::BF16, vec![E * I, H / 32]);
        let z_blk = gpu
            .alloc_uninit(Dtype::U32, z_v.len(), "probe.z")
            .await
            .unwrap();
        gpu.htod_batch(&[(&z_blk, 0, &zb)]).await.unwrap();
        let z_t = TensorOps::of_block(z_blk.id, Dtype::U32, vec![E * (I / 8), H / 32]);
        let off_v = vec![0.0f32, 2.0]; // 2 行
        let off_t = TensorOps::from_host(Dtype::F32, vec![E + 1], &f32b(&off_v));
        let x: Vec<f32> = (0..2 * H)
            .map(|i| ((i as f32 + 5.0) * 0.017).cos() * 0.5)
            .collect();
        let x_t = TensorOps::from_host(Dtype::F16, vec![2, H], &h16(&x));

        let run = |w: &TensorOps| {
            crate::layers::qwen4::moe::expert_gemm::moe_expert_gemm_w4a16(
                &x_t, &off_t, w, &s_t, &z_t, 2, I, H, E,
            )
        };
        let a = eval_ops(run(&w_dev).step(), &mut gpu)
            .await
            .expect("eval vram");
        let b = eval_ops(run(&w_host_t).step(), &mut gpu)
            .await
            .expect("eval host");
        let mut va = vec![0u8; 2 * I * 2];
        let mut vb = vec![0u8; 2 * I * 2];
        gpu.dtoh(&a, &mut va).await.unwrap();
        gpu.dtoh(&b, &mut vb).await.unwrap();
        let mut worst = 0.0f32;
        for (p, q) in va.chunks_exact(2).zip(vb.chunks_exact(2)) {
            let p = half::f16::from_le_bytes([p[0], p[1]]).to_f32();
            let q = half::f16::from_le_bytes([q[0], q[1]]).to_f32();
            worst = worst.max((p - q).abs());
        }
        eprintln!("[zero-copy] W4A16 GEMM 读锁页 host 权重: max|diff| = {worst:.6}");
        assert_eq!(
            va, vb,
            "GEMM 从 pinned host 读权重的结果与 VRAM 不逐位一致（cp.async 不支持零拷贝?）"
        );
    }

    /// **CPU 行归约门**（P1 双轨制）：GPU routed + CPU dispatch 行按权重相加。
    #[tokio::test]
    async fn combine_cpu_rows_matches_scalar() {
        if !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        const T: usize = 2;
        const H: usize = 8;
        const N: usize = 3;
        let mut gpu = testkit::gpu_client().await;
        let routed: Vec<f32> = (0..T * H).map(|i| (i as f32) * 0.1).collect();
        let cpu: Vec<f32> = (0..N * H).map(|i| ((i % 7) as f32) * 0.2 - 0.3).collect();
        let row: Vec<u32> = vec![0, 1, 0];
        let weight: Vec<f32> = vec![0.5, 1.0, 0.25];
        let rt = TensorOps::from_host(Dtype::F16, vec![T, H], &h16(&routed));
        let ct = TensorOps::from_host(Dtype::F16, vec![N, H], &h16(&cpu));
        let rowt = TensorOps::from_host(Dtype::U32, vec![N], &u32b(&row));
        let wt = TensorOps::from_host(Dtype::F32, vec![N], &f32b(&weight));
        let dep = TensorOps::zeros(Dtype::U32, vec![1]);
        let node = combine_cpu_rows(&rt, &ct, &rowt, &wt, &dep, N, T, H);
        assert!(!node.is_poisoned(), "毒化: {:?}", node.err);
        let bs = eval_ops(node.step(), &mut gpu)
            .await
            .expect("eval combine cpu");
        let mut got = vec![0u8; T * H * 2];
        gpu.dtoh(&bs, &mut got).await.unwrap();
        for t in 0..T {
            for h in 0..H {
                let mut want = half::f16::from_f32(routed[t * H + h]).to_f32();
                for i in 0..N {
                    if row[i] as usize == t {
                        want += weight[i] * half::f16::from_f32(cpu[i * H + h]).to_f32();
                    }
                }
                let at = (t * H + h) * 2;
                let g = half::f16::from_le_bytes([got[at], got[at + 1]]).to_f32();
                assert!((g - want).abs() <= 1e-3, "t={t} h={h}: got {g} want {want}");
            }
        }
    }

    /// **CPU/GUP 拆分计数门**（2026-12-07）：`cpu_split` 是"CPU 腿划不划算"的唯一
    /// 决策面 —— 它按**每专家行数**（不是均值）划分 miss 集，计数必须精确。
    ///
    /// 形状：E=8，page 标记 4 个 miss 专家（0/2/3/6，行数 0/3/40/12），
    /// `rows_max = 26` ⇒ CPU 拿 0/2/6（3 个，15 行），剩 3 号 40 行留 GPU。
    #[tokio::test]
    async fn cpu_split_counts_by_rows() {
        if !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        const E: usize = 8;
        const K: usize = 4;
        let mut gpu = testkit::gpu_client().await;
        let (state, _pc) = awq_state(&mut gpu, E, K).await;
        let page: Vec<u32> = vec![1, 0, 1, 1, 0, 0, 1, 0];
        let page_t = TensorOps::from_host(Dtype::U32, vec![E], &u32b(&page));
        // 行数 per expert: [0, 0, 3, 40, 0, 0, 12, 0] ⇒ 前缀和（域 = E）
        // ⇒ miss（0/2/3/6）行数 0/3/40/12；rows_max=26 ⇒ CPU 拿 0/2/6（15 行）
        let rows: [usize; E] = [0, 0, 3, 40, 0, 0, 12, 0];
        let mut off = Vec::with_capacity(E + 1);
        let mut acc = 0usize;
        off.push(0.0f32);
        for r in rows {
            acc += r;
            off.push(acc as f32);
        }
        let off_t = TensorOps::from_host(Dtype::F32, vec![E + 1], &f32b(&off));
        let stat = TensorOps::uninit(Dtype::U32, vec![4]);
        let spec = PagedSpec::new_awq(E, K).unwrap();
        let st = PagedState {
            page: page_t,
            ..state
        };
        let node = cpu_split(&spec, &st, &off_t, &stat, 26);
        assert!(!node.is_poisoned(), "毒化: {:?}", node.err);
        let bs = eval_ops(node.step(), &mut gpu).await.expect("eval split");
        let mut sb = vec![0u8; 4 * 4];
        gpu.dtoh(&bs, &mut sb).await.unwrap();
        let st4: Vec<u32> = sb
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(
            st4,
            vec![4, 55, 3, 15],
            "stat 不符（n_miss/rows_miss/n_cpu/rows_cpu）"
        );
    }

    /// **多波驻留感知门**（刀 B 第二步，2026-12-06）：`plan` 的多波分支必须
    /// **保驻留者、只给新专家排波与搬页**（旧形态每波搬全部 expert ⇒ 3.2× 浪费）。
    ///
    /// 直接对核下断言（不经整层）：E=8 / K=2 / ids = 0..8（全体路由）⇒
    /// - 首步：2 个驻留保槽（`page=0`）、6 个新专家 `page=1`、wave ∈ {0,1,2,3}；
    /// - **每波 ≤ K 个 expert**（槽复用必须按波重置"已征用"表）；
    /// - 每波内槽号互不重复；
    /// - 第二步同样只搬 6 个（稳态 = E−K，不是 E）。
    #[tokio::test]
    async fn plan_multi_wave_is_residency_aware() {
        if !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        const H: usize = 256;
        const I: usize = 128;
        const E: usize = 8;
        const K: usize = 2;
        let mut gpu = testkit::gpu_client().await;
        let (_, layer) = awq_fixture(&mut gpu, E, K, I, H).await;
        let ps = PagedSpec::new_awq(E, K).unwrap();
        // ids = 0..E（每个 expert 命中一次）⇒ need_n = E > K ⇒ 多波
        let ids: Vec<f32> = (0..E as u32).map(|x| x as f32).collect();
        let ids_t = TensorOps::from_host(Dtype::F32, vec![E], &f32b(&ids));

        async fn read(gpu: &mut owl_cuda::GpuClient, t: &TensorOps, n: usize) -> Vec<u32> {
            let b = eval_ops(t.step(), gpu).await.unwrap();
            let mut raw = vec![0u8; n * 4];
            gpu.dtoh(&b, &mut raw).await.unwrap();
            raw.chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        }

        for round in 0..2 {
            let _ = eval_ops(plan(&ps, &ids_t, &layer, E).step(), &mut gpu)
                .await
                .expect("plan");
            let page = read(&mut gpu, &layer.state.page, E).await;
            let waves = read(&mut gpu, &layer.state.waves, E).await;
            let step_slot = read(&mut gpu, &layer.state.step_slot, E).await;
            let n_paged = page.iter().filter(|&&p| p == 1).count();
            eprintln!(
                "[plan-mw] round {round}: paged={n_paged} page={page:?} waves={waves:?} slot={step_slot:?}"
            );
            assert_eq!(
                n_paged,
                E - K,
                "round {round}: 只有 E−K 个新专家需要搬页（实得 {n_paged}）"
            );
            // 每波 ≤ K 个 expert
            let mut per_wave = [0usize; 8];
            for (x, w) in waves.iter().enumerate() {
                assert_ne!(*w, u32::MAX, "expert {x} 没落户");
                per_wave[*w as usize] += 1;
            }
            for (w, c) in per_wave.iter().enumerate() {
                assert!(*c <= K, "round {round}: wave {w} 有 {c} 个 expert > K={K}");
            }
            // 每波内槽号互不重复
            for w in 0..per_wave.len() {
                let mut slots: Vec<u32> = (0..E)
                    .filter(|&x| waves[x] as usize == w)
                    .map(|x| step_slot[x])
                    .collect();
                let n = slots.len();
                slots.sort_unstable();
                slots.dedup();
                assert_eq!(n, slots.len(), "round {round}: wave {w} 槽号重复");
            }
            // 保槽：驻留者（page=0）的槽号 = 上一轮的槽号
            for x in 0..E {
                if page[x] == 0 {
                    assert_eq!(waves[x], 0, "驻留者必须落在 wave 0（expert {x}）");
                }
            }
        }
        eprintln!(
            "[plan-mw] E={E} K={K}: 两轮均只搬 {} 个（旧形态 = {E}）",
            E - K
        );
    }

    /// **空闲槽改嫁的旧主必须清账**（2026-12-12 回归）。
    ///
    /// 多波 plan 会把「本步未路由的驻留槽」让给新 expert；若只改
    /// `res_expert[s]` 而不清旧主的 `res_slot[old]`，下一步单波会把别人的槽
    /// 当成命中（真实模型：prefill 多波 → decode 若干 token 后输出分叉）。
    #[tokio::test]
    async fn plan_multi_wave_clears_free_slot_residency() {
        if !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        const H: usize = 256;
        const I: usize = 128;
        const E: usize = 8;
        const K: usize = 4;
        let mut gpu = testkit::gpu_client().await;
        let (_, layer) = awq_fixture(&mut gpu, E, K, I, H).await;
        let ps = PagedSpec::new_awq(E, K).unwrap();

        // 驻留 0..3；本步路由 0,1,2（命中）+ 4,5,6,7（新）。
        // 空闲槽只有 3（expert 3 未路由），新 expert 4 会改嫁到槽 3。
        let ids: Vec<f32> = vec![0.0, 1.0, 2.0, 4.0, 5.0, 6.0, 7.0];
        let ids_t = TensorOps::from_host(Dtype::F32, vec![ids.len()], &f32b(&ids));
        let _ = eval_ops(plan(&ps, &ids_t, &layer, ids.len()).step(), &mut gpu)
            .await
            .expect("plan");

        async fn read(gpu: &mut owl_cuda::GpuClient, t: &TensorOps, n: usize) -> Vec<u32> {
            let b = eval_ops(t.step(), gpu).await.unwrap();
            let mut raw = vec![0u8; n * 4];
            gpu.dtoh(&b, &mut raw).await.unwrap();
            raw.chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        }
        let res_slot = read(&mut gpu, &layer.state.res_slot, E).await;
        let res_expert = read(&mut gpu, &layer.state.res_expert, K).await;
        assert_eq!(
            res_slot[3],
            u32::MAX,
            "expert 3 的槽被 expert 4 改嫁后仍留着 res_slot=3（旧主未清账）"
        );
        for (s, &expert) in res_expert.iter().enumerate().take(K) {
            let x = expert as usize;
            assert!(x < E, "槽 {s} 的 expert {x} 越界");
            assert_eq!(
                res_slot[x] as usize, s,
                "槽 {s} ↔ expert {x} 双向不一致（res_slot={}）",
                res_slot[x]
            );
        }
    }

    /// **LFU vs LRU 召回门**（合成偏斜路由）：E=32/K=4/top-2，热专家固定 4 个、
    /// 每步混入随机冷专家。LFU 应把热集钉住，总 miss 明显低于 LRU。
    #[tokio::test]
    async fn lfu_recall_beats_lru_on_skewed_routing() {
        if !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        const H: usize = 256;
        const I: usize = 64;
        const E: usize = 32;
        const K: usize = 4;
        const TOPK: usize = 2;
        let mut gpu = testkit::gpu_client().await;
        let (parts, mut lru) = awq_fixture(&mut gpu, E, K, I, H).await;
        let (_, mut lfu) = awq_fixture(&mut gpu, E, K, I, H).await;
        // 读 miss 的账：每层重建一个 plan_count 的 Bytes 镜像（同 id 视图）
        let pc = gpu.alloc(Dtype::U32, 1, "recall.pc.lru").await.unwrap();
        let pc2 = gpu.alloc(Dtype::U32, 1, "recall.pc.lfu").await.unwrap();
        lru.state.plan_count = TensorOps::of_block(pc.id, Dtype::U32, vec![1]);
        lfu.state.plan_count = TensorOps::of_block(pc2.id, Dtype::U32, vec![1]);
        let _ = parts;
        let spec = MoeSpec::new(H, E, TOPK, I, 64, true).unwrap();
        // 路由：0..3 号专家 +0.8（热），其余 0；每步 x 变 ⇒ 冷门专家随机上榜。
        let router: Vec<f32> = (0..E * H)
            .map(|i| {
                let e = i / H;
                let base = ((i as f32) * 0.017).sin() * 0.05;
                if e < 4 {
                    base + 0.8
                } else {
                    base
                }
            })
            .collect();
        let rt = TensorOps::from_host(Dtype::F32, vec![E, H], &f32b(&router));

        let steps = 60usize;
        let mut miss = [0u32; 2]; // [lru, lfu]
        for (which, layer, policy) in [
            (0usize, &lru, EvictPolicy::Lru),
            (1usize, &lfu, EvictPolicy::Lfu),
        ] {
            let ps = PagedSpec::new_awq(E, K).unwrap().with_evict(policy);
            for i in 0..steps {
                let x: Vec<f32> = (0..H)
                    .map(|j| (((j + i * 17) as f32) * 0.021).cos() * 0.5)
                    .collect();
                let xt = TensorOps::from_host(Dtype::F16, vec![1, H], &h16(&x));
                let y = routed_forward_paged(spec, &xt, &rt, layer, &ps);
                let _ = eval_ops(y.step(), &mut gpu).await.expect("lfu/lru");
                let mut c = [0u8; 4];
                let slab = if which == 0 { &pc } else { &pc2 };
                gpu.dtoh(slab, &mut c).await.unwrap();
                miss[which] += u32::from_le_bytes(c);
            }
        }
        eprintln!(
            "[recall] steps={steps} K={K} E={E}: LRU misses={} / LFU misses={}",
            miss[0], miss[1]
        );
        assert!(
            miss[1] < miss[0],
            "LFU 没有赢 LRU：LRU {} / LFU {}",
            miss[0],
            miss[1]
        );
    }

    /// **router 快核门**：tiled `router_logits` vs `matmul_nt`（同 f32 语义，
    /// 不同求和序）。logits 容差 + route 的 top-k **下标逐位相同**。
    #[tokio::test]
    async fn router_fast_matches_matmul_nt() {
        if !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        const E: usize = 256;
        const H: usize = 1024;
        const TOPK: usize = 8;
        let mut gpu = testkit::gpu_client().await;
        let router: Vec<f32> = (0..E * H)
            .map(|i| ((i as f32) * 0.0007).sin() * 0.05)
            .collect();
        let rt = TensorOps::from_host(Dtype::F32, vec![E, H], &f32b(&router));
        for t in [1usize, 5, 32, 64, 128, 256, 512, 1024] {
            let x: Vec<f32> = (0..t * H)
                .map(|i| ((i as f32 + 3.0) * 0.011).cos() * 0.5)
                .collect();
            let xt = TensorOps::from_host(Dtype::F32, vec![t, H], &f32b(&x));
            let slow = xt.matmul_nt(&rt);
            let fast = crate::layers::qwen4::moe::router_logits(&xt, &rt);
            for (nm, op) in [("slow", &slow), ("fast", &fast)] {
                let _ = eval_ops(op.step(), &mut gpu).await.expect("warm");
                gpu.sync().await.unwrap();
                let t0 = std::time::Instant::now();
                for _ in 0..3 {
                    let _ = eval_ops(op.step(), &mut gpu).await.expect("t");
                }
                gpu.sync().await.unwrap();
                eprintln!(
                    "[router-fast] T={t} {nm}: {:.3} ms",
                    t0.elapsed().as_secs_f64() * 1e3 / 3.0
                );
            }
            let a = eval_ops(slow.step(), &mut gpu).await.expect("slow");
            let b = eval_ops(fast.step(), &mut gpu).await.expect("fast");
            let mut va = vec![0u8; t * E * 4];
            let mut vb = vec![0u8; t * E * 4];
            gpu.dtoh(&a, &mut va).await.unwrap();
            gpu.dtoh(&b, &mut vb).await.unwrap();
            let f = |v: &[u8]| -> Vec<f32> {
                v.chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect()
            };
            let (la, lb) = (f(&va), f(&vb));
            let mut worst = 0.0f32;
            for (x, y) in la.iter().zip(&lb) {
                worst = worst.max((x - y).abs());
            }
            // top-k 下标逐位相同（同 f32 语义只差求和序）
            let r1 = crate::layers::qwen4::moe::route(&slow, t, E, TOPK, true);
            let r2 = crate::layers::qwen4::moe::route(&fast, t, E, TOPK, true);
            let c1 = eval_ops(r1.step(), &mut gpu).await.expect("route1");
            let c2 = eval_ops(r2.step(), &mut gpu).await.expect("route2");
            let mut w1 = vec![0u8; 2 * t * TOPK * 4];
            let mut w2 = vec![0u8; 2 * t * TOPK * 4];
            gpu.dtoh(&c1, &mut w1).await.unwrap();
            gpu.dtoh(&c2, &mut w2).await.unwrap();
            let n = t * TOPK;
            assert_eq!(
                &w1[4 * n..],
                &w2[4 * n..],
                "T={t}: top-k 下标不一致（f32 求和序翻转了路由）"
            );
            eprintln!("[router-fast] T={t}: max|Δlogits| = {worst:.3e}");
            assert!(worst <= 2e-4, "T={t}: logits 差 {worst} 超线");
        }
    }

    /// **MoE 逐算子微基准**（`OWL_AWQ_OPS=1`）：T=1/512 每节点墙钟（含节点税）。
    #[tokio::test]
    async fn awq_op_bench() {
        if std::env::var("OWL_AWQ_OPS").is_err() || !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_AWQ_OPS / OWL_TEST_DEVICE 未设");
            return;
        }
        const H: usize = 2048;
        const I: usize = 256;
        const E: usize = 256;
        const TOPK: usize = 8;
        let mut gpu = testkit::gpu_client().await;
        let z = |dt: Dtype, sh: Vec<usize>| TensorOps::zeros(dt, sh);
        let slot = AwqBankTensors {
            gate: z(Dtype::U8, vec![E * I, H / 2]),
            up: z(Dtype::U8, vec![E * I, H / 2]),
            down: z(Dtype::U8, vec![E * H, I / 2]),
            gate_scale: z(Dtype::BF16, vec![E * I, H / 32]),
            up_scale: z(Dtype::BF16, vec![E * I, H / 32]),
            down_scale: z(Dtype::BF16, vec![E * H, I / 32]),
            gate_zp: z(Dtype::U32, vec![E * (I / 8), H / 32]),
            up_zp: z(Dtype::U32, vec![E * (I / 8), H / 32]),
            down_zp: z(Dtype::U32, vec![E * (H / 8), I / 32]),
        };
        let router = TensorOps::from_host(
            Dtype::F32,
            vec![E, H],
            &f32b(
                &(0..E * H)
                    .map(|i| ((i as f32) * 0.001).sin())
                    .collect::<Vec<_>>(),
            ),
        );
        let bank = &slot;
        for t in [1usize, 512] {
            let x: Vec<f32> = (0..t * H)
                .map(|i| ((i as f32 + 1.0) * 0.013).sin() * 0.5)
                .collect();
            let xt = TensorOps::from_host(Dtype::F16, vec![t, H], &h16(&x));
            let slots = t * TOPK;
            let x32 = crate::layers::qwen4::moe::cast_f16_f32(&xt);
            let logits = x32.matmul_nt(&router);
            let routed = crate::layers::qwen4::moe::route(&logits, t, E, TOPK, true);
            let weights = routed.slice_view(0, vec![slots]);
            let ids = routed.slice_view(slots, vec![slots]);
            let off = crate::layers::qwen4::moe::offsets(&ids, E, slots);
            let inv = TensorOps::uninit(Dtype::U32, vec![slots]);
            let disp =
                crate::layers::qwen4::moe::dispatch(&ids, &weights, &off, &inv, E, slots, TOPK);
            let xe = gather(&xt, &disp, &off, slots, H, E);
            let gate = crate::layers::qwen4::moe::expert_gemm::moe_expert_gemm_w4a16(
                &xe,
                &off,
                &bank.gate,
                &bank.gate_scale,
                &bank.gate_zp,
                slots,
                I,
                H,
                E,
            );
            let up = crate::layers::qwen4::moe::expert_gemm::moe_expert_gemm_w4a16(
                &xe,
                &off,
                &bank.up,
                &bank.up_scale,
                &bank.up_zp,
                slots,
                I,
                H,
                E,
            );
            let gate_v = crate::layers::qwen4::moe::expert_gemm::moe_expert_gemv_w4a16(
                &xe,
                &off,
                &bank.gate,
                &bank.gate_scale,
                &bank.gate_zp,
                slots,
                I,
                H,
                E,
            );
            let act = silu_mul(&gate, &up);
            let down = crate::layers::qwen4::moe::expert_gemm::moe_expert_gemm_w4a16(
                &act,
                &off,
                &bank.down,
                &bank.down_scale,
                &bank.down_zp,
                slots,
                H,
                I,
                E,
            );
            let y = crate::layers::qwen4::moe::combine(&down, &disp, t, TOPK, H);
            let names: Vec<(&str, TensorOps)> = vec![
                ("router.matmul", logits),
                ("route", routed),
                ("offsets", off),
                ("dispatch", disp),
                ("gather", xe),
                ("gate.gemm", gate),
                ("gate.gemv", gate_v),
                ("up.gemm", up),
                ("silu", act),
                ("down.gemm", down),
                ("combine", y),
            ];
            for (name, op) in names {
                let _ = eval_ops(op.step(), &mut gpu).await.expect("warmup");
                gpu.sync().await.unwrap();
                let t0 = std::time::Instant::now();
                for _ in 0..3 {
                    let _ = eval_ops(op.step(), &mut gpu).await.expect("bench");
                }
                gpu.sync().await.unwrap();
                eprintln!(
                    "[moe-op] T={t:4} {name:14}: {:.3} ms",
                    t0.elapsed().as_secs_f64() * 1e3 / 3.0
                );
            }
        }
    }

    /// **AWQ 单层微基准**（`OWL_AWQ_BENCH=1` 才跑）：E=256/K=256 全驻留、
    /// TP 本地 I=256/H=2048；测 T ∈ {1,512,1024} 的 `routed_forward_paged`
    /// 墙钟（含 40 层可外推）。槽 bank 用 `zeros`（计时只看形状）。
    #[tokio::test]
    async fn awq_layer_bench() {
        if std::env::var("OWL_AWQ_BENCH").is_err() || !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_AWQ_BENCH / OWL_TEST_DEVICE 未设");
            return;
        }
        const H: usize = 2048;
        const I: usize = 256;
        const E: usize = 256;
        const TOPK: usize = 8;
        let mut gpu = testkit::gpu_client().await;
        let z = |dt: Dtype, sh: Vec<usize>| TensorOps::zeros(dt, sh);
        let slot = AwqBankTensors {
            gate: z(Dtype::U8, vec![E * I, H / 2]),
            up: z(Dtype::U8, vec![E * I, H / 2]),
            down: z(Dtype::U8, vec![E * H, I / 2]),
            gate_scale: z(Dtype::BF16, vec![E * I, H / 32]),
            up_scale: z(Dtype::BF16, vec![E * I, H / 32]),
            down_scale: z(Dtype::BF16, vec![E * H, I / 32]),
            gate_zp: z(Dtype::U32, vec![E * (I / 8), H / 32]),
            up_zp: z(Dtype::U32, vec![E * (I / 8), H / 32]),
            down_zp: z(Dtype::U32, vec![E * (H / 8), I / 32]),
        };
        let (state, _pc) = awq_state(&mut gpu, E, E).await;
        let layer = PagedExpertLayer {
            host: PagedHost::Awq(AwqHostBank {
                gate: z(Dtype::U8, vec![1]),
                up: z(Dtype::U8, vec![1]),
                down: z(Dtype::U8, vec![1]),
                gate_scale: z(Dtype::BF16, vec![1]),
                up_scale: z(Dtype::BF16, vec![1]),
                down_scale: z(Dtype::BF16, vec![1]),
                gate_zp: z(Dtype::U32, vec![1]),
                up_zp: z(Dtype::U32, vec![1]),
                down_zp: z(Dtype::U32, vec![1]),
                cpu: None,
            }),
            slot: PagedSlot::Awq(slot),
            state,
            ring: None,
            cpu_share: None,
            cpu_bridge: None,
        };
        let spec = MoeSpec::new(H, E, TOPK, I, 256, true).unwrap();
        let ps = PagedSpec::new_awq(E, E).unwrap();
        let router = TensorOps::from_host(
            Dtype::F32,
            vec![E, H],
            &f32b(
                &(0..E * H)
                    .map(|i| ((i as f32) * 0.001).sin())
                    .collect::<Vec<_>>(),
            ),
        );
        for t in [1024usize, 512, 1] {
            let entries = t * TOPK;
            let offv: Vec<f32> = (0..=E).map(|e| ((e * entries) / E) as f32).collect();
            // 设备常驻（避免把 host 上传的固定成本算进 GEMM 节点）
            let off_b = gpu.alloc(Dtype::F32, E + 1, "bench.off").await.unwrap();
            gpu.htod_batch(&[(&off_b, 0, &f32b(&offv))]).await.unwrap();
            let xe_b = gpu
                .alloc(Dtype::F16, entries * H, "bench.xe")
                .await
                .unwrap();
            let off = TensorOps::of_block(off_b.id, Dtype::F32, vec![E + 1]);
            let xe = TensorOps::of_block(xe_b.id, Dtype::F16, vec![entries, H]);
            let bank = match &layer.slot {
                PagedSlot::Awq(b) => b,
                _ => unreachable!("awq bench"),
            };
            let gate_only = crate::layers::qwen4::moe::expert_gemm::moe_expert_gemm_w4a16(
                &xe,
                &off,
                &bank.gate,
                &bank.gate_scale,
                &bank.gate_zp,
                entries,
                I,
                H,
                E,
            );
            // 底噪：一个纯 elementwise 节点的墙钟（同 eval_ops 路径）
            let tiny = TensorOps::zeros(Dtype::F16, vec![16, 256]);
            let tiny32 = crate::layers::qwen4::moe::cast_f16_f32(&tiny);
            let _ = eval_ops(tiny32.step(), &mut gpu)
                .await
                .expect("tiny warmup");
            gpu.sync().await.unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..10 {
                let _ = eval_ops(tiny32.step(), &mut gpu).await.expect("tiny");
            }
            gpu.sync().await.unwrap();
            eprintln!(
                "[awq-bench] 单 elementwise 节点: {:.3} ms",
                t0.elapsed().as_secs_f64() * 1e2
            );
            let _ = eval_ops(gate_only.step(), &mut gpu)
                .await
                .expect("gemm warmup");
            gpu.sync().await.unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..3 {
                let _ = eval_ops(gate_only.step(), &mut gpu).await.expect("gemm");
            }
            gpu.sync().await.unwrap();
            eprintln!(
                "[awq-bench] gate GEMM alone T={t}: {:.3} ms",
                t0.elapsed().as_secs_f64() * 1e3 / 3.0
            );
            let x: Vec<f32> = (0..t * H)
                .map(|i| ((i as f32 + 1.0) * 0.013).sin() * 0.5)
                .collect();
            let xt = TensorOps::from_host(Dtype::F16, vec![t, H], &h16(&x));
            // warmup
            let _ = eval_ops(
                routed_forward_paged(spec, &xt, &router, &layer, &ps).step(),
                &mut gpu,
            )
            .await
            .expect("warmup");
            gpu.sync().await.unwrap();
            let reps = 3;
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                let _ = eval_ops(
                    routed_forward_paged(spec, &xt, &router, &layer, &ps).step(),
                    &mut gpu,
                )
                .await
                .expect("bench");
            }
            gpu.sync().await.unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
            eprintln!(
                "[awq-bench] T={t} E={E} K={E}: {ms:.2} ms/layer（×40 ≈ {:.1} ms）",
                ms * 40.0
            );
            if std::env::var("OWL_AWQ_PROF").is_ok() {
                let _ = owl_shared::metrics::init_metrics(
                    owl_shared::metrics::MetricsStore::with_cap_level(
                        4096,
                        owl_shared::metrics::level::GPU,
                    ),
                );
                owl_shared::metrics::set_level(owl_shared::metrics::level::GPU);
                owl_shared::metrics::reset_metrics();
                for _ in 0..5 {
                    let _ = eval_ops(
                        routed_forward_paged(spec, &xt, &router, &layer, &ps).step(),
                        &mut gpu,
                    )
                    .await
                    .expect("prof");
                }
                gpu.sync().await.unwrap();
                let rows = owl_shared::metrics::query_metrics(
                    &owl_shared::metrics::MetricsFilter::new()
                        .tag_prefix("gpu.")
                        .limit(40),
                );
                for r in rows {
                    eprintln!(
                        "[awq-prof] {:46} n={:5} total={:8.2}ms avg={:7.3}ms",
                        r.tag,
                        r.count,
                        r.total.as_secs_f64() * 1e3,
                        r.avg.as_secs_f64() * 1e3
                    );
                }
            }
        }
    }

    fn bf16_to_f32(b: &[u8]) -> Vec<f32> {
        b.chunks_exact(2)
            .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
            .collect()
    }

    fn u32s(b: &[u8]) -> Vec<u32> {
        b.chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    /// **W4A8 全驻留层对照门**（2026-12-07）：K=E 的 A8 臂与 W4A16 同输入、同 bank，
    /// 只差 A 侧 per-token int8 量化 ⇒ 输出应在量化噪声内一致（不是逐位）。
    /// 守的是“A8 臂接线”（此前 K=E 整条走 A16，数值门根本没覆到）。
    #[tokio::test]
    async fn awq_a8_resident_matches_a16() {
        if !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        const H: usize = 256;
        const I: usize = 128;
        const E: usize = 8;
        const T: usize = 32; // > 16 才进 A8 臂
        const TOPK: usize = 2;
        let mut gpu = testkit::gpu_client().await;
        let (_, layer) = awq_fixture(&mut gpu, E, E, I, H).await;
        let spec = MoeSpec::new(H, E, TOPK, I, 128, true).unwrap();
        let router: Vec<f32> = (0..E * H)
            .map(|i| ((i as f32 + 3.0) * 0.013).sin() * 0.05)
            .collect();
        let x: Vec<f32> = (0..T * H)
            .map(|i| ((i as f32 + 7.0) * 0.017).cos() * 0.5)
            .collect();
        let rt = TensorOps::from_host(Dtype::F32, vec![E, H], &f32b(&router));
        let xt = TensorOps::from_host(Dtype::F16, vec![T, H], &h16(&x));
        let a16 = PagedSpec::new_with_quant(E, E, PagedQuant::AwqG32).unwrap();
        let a8 = PagedSpec::new_with_quant(E, E, PagedQuant::AwqG32A8).unwrap();
        let na = routed_forward_paged(spec, &xt, &rt, &layer, &a16);
        let nb = routed_forward_paged(spec, &xt, &rt, &layer, &a8);
        assert!(!na.is_poisoned(), "A16 毒化: {:?}", na.err);
        assert!(!nb.is_poisoned(), "A8 毒化: {:?}", nb.err);
        let ba = eval_ops(na.step(), &mut gpu).await.expect("eval a16");
        let bb = eval_ops(nb.step(), &mut gpu).await.expect("eval a8");
        let mut va = vec![0u8; T * H * 2];
        let mut vb = vec![0u8; T * H * 2];
        gpu.dtoh(&ba, &mut va).await.unwrap();
        gpu.dtoh(&bb, &mut vb).await.unwrap();
        let mut worst = 0.0f32;
        let mut peak = 0.0f32;
        for (a, b) in va.chunks_exact(2).zip(vb.chunks_exact(2)) {
            let a = half::f16::from_le_bytes([a[0], a[1]]).to_f32();
            let b = half::f16::from_le_bytes([b[0], b[1]]).to_f32();
            worst = worst.max((a - b).abs());
            peak = peak.max(a.abs());
        }
        let rel = worst / peak.max(1e-9);
        eprintln!("[awq-a8] A8 vs A16 max|Δ|={worst:.4e}（相对 {rel:.3e}, 峰值 {peak:.3e}）");
        assert!(rel <= 2e-2, "A8 与 A16 差 {rel}（超 int8 激活量化噪声线）");
    }

    /// **decode 专家 GEMV 单元基准**（2026-12-08）：真实 decode 形态
    /// n=8 entries（1 token × top_k 8），gate/up rows=512·cols=2048，
    /// down rows=2048·cols=512，slot/E=256。
    ///
    /// 判据 = **有效带宽**（只算被读到的权重字节）：
    /// gate 4 MiB / down 4 MiB（8 专家 × 512 KiB）。936 GB/s ⇒ 地板 ≈4.5 µs。
    ///
    /// ⚠️ **绝对值不可信**（2026-12-08 实测）：debug 264 µs / release 168 µs，
    /// 而引擎里同一发只 17.6 µs（nsys）。差在 `eval_ops` 的**逐节点主机路径**
    /// （单节点约 150 µs，引擎侧被图捕获摊掉）。⇒ 本 bench 只能作**相对 A/B**，
    /// 绝对值必须用 `nsys --cuda-graph-trace=node` 读设备时间（同 A1 的做法）。
    /// 跑法：`OWL_TEST_DEVICE=41:00.0 cargo test -p owl-models --lib \
    ///        w4a16_gemv_microbench -- --nocapture`
    #[tokio::test]
    async fn w4a16_gemv_microbench() {
        if !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        use crate::layers::qwen4::moe::expert_gemm::moe_expert_gemv_w4a16;
        const H: usize = 2048;
        const I: usize = 512;
        const E: usize = 256;
        let n = 8usize; // decode: 1 token × top_k 8
        let mut gpu = testkit::gpu_client().await;
        let (_parts, layer) = awq_fixture(&mut gpu, E, E, I, H).await;
        let PagedSlot::Awq(slot) = &layer.slot else {
            panic!("fixture 必须是 AWQ 槽");
        };
        // off = 8 个 entry 各占 1 个专家（稀疏：256 槽里只碰 8 个）
        let mut offv = vec![0f32; E + 1];
        for e in 0..E {
            offv[e + 1] = (e + 1).min(n) as f32;
        }
        let off = TensorOps::from_host(Dtype::F32, vec![E + 1], &f32b(&offv));
        async fn bench(gpu: &mut owl_cuda::GpuClient, node: &TensorOps, reps: usize) -> f64 {
            for _ in 0..3 {
                let _ = eval_ops(node.step(), gpu).await.expect("warm");
            }
            gpu.sync().await.unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                let _ = eval_ops(node.step(), gpu).await.expect("bench");
            }
            gpu.sync().await.unwrap();
            t0.elapsed().as_secs_f64() * 1e6 / reps as f64 // µs
        }
        eprintln!("[w4a16-gemv-bench] n={n} E=slot={E}（稀疏 8/256）");
        for (tag, rows, cols) in [("gate/up", I, H), ("down", H, I)] {
            let x: Vec<f32> = (0..n * cols)
                .map(|i| ((i as f32 + 3.0) * 0.0021).sin() * 0.4)
                .collect();
            let xt = TensorOps::from_host(Dtype::F16, vec![n, cols], &h16(&x));
            let w = if rows == I { &slot.gate } else { &slot.down };
            let sc = if rows == I {
                &slot.gate_scale
            } else {
                &slot.down_scale
            };
            let zp = if rows == I {
                &slot.gate_zp
            } else {
                &slot.down_zp
            };
            let node = moe_expert_gemv_w4a16(&xt, &off, w, sc, zp, n, rows, cols, E);
            let us = bench(&mut gpu, &node, 20).await;
            let mib = (n * rows * (cols / 2)) as f64 / (1024.0 * 1024.0);
            eprintln!(
                "[w4a16-gemv-bench] {tag:8} rows={rows} cols={cols}: {us:7.2} µs \
                 （权重 {mib:.1} MiB ⇒ {:.0} GB/s；936 GB/s 地板 {:.2} µs）",
                mib * 1024.0 * 1024.0 / (us * 1e-6) / 1e9,
                mib * 1024.0 * 1024.0 / 936e9 * 1e6
            );
        }
    }

    /// **W4A8 vs W4A16 单算子基准**（2026-12-07；真实 Qwen4 MoE 形状）。
    ///
    /// 形状（AWQ-INT4 检查点实测）：hidden=2048 / moe_inter=512 / E=slots=256 /
    /// top_k=8 ⇒ 每层 M = 8T, gate/up: N=512×K=2048, down: N=2048×K=512。
    /// 只量**核本身**（同一 bank、同一参数），不启服务、不跑端到端。
    ///
    /// 跑法：
    /// ```text
    /// OWL_TEST_DEVICE=41:00.0 cargo test -p owl-models --lib \
    ///   w4a8_gemm_microbench -- --nocapture
    /// ```
    #[tokio::test]
    async fn w4a8_gemm_microbench() {
        if !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        use crate::layers::qwen4::moe::expert_gemm::{
            moe_expert_gemm_w4a16, moe_expert_gemm_w4a8, moe_quant_i8_row,
        };
        const H: usize = 2048;
        const I: usize = 512;
        const E: usize = 256;
        const K: usize = 8;
        let mut gpu = testkit::gpu_client().await;
        let (_parts, layer) = awq_fixture(&mut gpu, E, E, I, H).await;
        let PagedSlot::Awq(slot) = &layer.slot else {
            panic!("fixture 必须是 AWQ 槽");
        };
        // off = 每专家行数的前缀和（M/E 整除档；只影响寻址，不影响耗时）
        let mk_off = |m: usize| -> TensorOps {
            let per = m / E;
            let v: Vec<f32> = (0..=E).map(|e| (e * per) as f32).collect();
            TensorOps::from_host(Dtype::F32, vec![E + 1], &f32b(&v))
        };
        async fn bench(gpu: &mut owl_cuda::GpuClient, node: &TensorOps, reps: usize) -> f64 {
            // 预热 2 次（首次含 JIT/模块加载/分配器暖场）
            for _ in 0..2 {
                let _ = eval_ops(node.step(), gpu).await.expect("warm eval");
            }
            gpu.sync().await.unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                let _ = eval_ops(node.step(), gpu).await.expect("bench eval");
            }
            gpu.sync().await.unwrap();
            t0.elapsed().as_secs_f64() * 1e3 / reps as f64
        }
        eprintln!("[w4a8-bench] H={H} I={I} E={E} top_k={K}（M = T·K；tflops = 2MNK/t）");
        for t in [256usize, 1024, 2048, 4096] {
            let m = t * K;
            if m > 8 << 20 {
                continue;
            }
            let x: Vec<f32> = (0..m * H)
                .map(|i| ((i as f32 + 5.0) * 0.0011).sin() * 0.4)
                .collect();
            let xt = TensorOps::from_host(Dtype::F16, vec![m, H], &h16(&x));
            let off = mk_off(m);
            // gate/up：N=I, K=H
            let g16 = moe_expert_gemm_w4a16(
                &xt,
                &off,
                &slot.gate,
                &slot.gate_scale,
                &slot.gate_zp,
                m,
                I,
                H,
                E,
            );
            let (q8, qs8) = moe_quant_i8_row(&xt, m, H);
            let tq = bench(&mut gpu, &q8, 5).await;
            let g8 = moe_expert_gemm_w4a8(
                &q8,
                &qs8,
                &off,
                &slot.gate,
                &slot.gate_scale,
                &slot.gate_zp,
                &no_src_row(),
                false,
                m,
                I,
                H,
                E,
            );
            let tg16 = bench(&mut gpu, &g16, 5).await;
            let tg8 = bench(&mut gpu, &g8, 5).await;
            // down：N=H, K=I
            let act: Vec<f32> = (0..m * I)
                .map(|i| ((i as f32 + 11.0) * 0.0023).cos() * 0.3)
                .collect();
            let at = TensorOps::from_host(Dtype::F16, vec![m, I], &h16(&act));
            let d16 = moe_expert_gemm_w4a16(
                &at,
                &off,
                &slot.down,
                &slot.down_scale,
                &slot.down_zp,
                m,
                H,
                I,
                E,
            );
            let (dq8, dqs8) = moe_quant_i8_row(&at, m, I);
            let tqd = bench(&mut gpu, &dq8, 5).await;
            let d8 = moe_expert_gemm_w4a8(
                &dq8,
                &dqs8,
                &off,
                &slot.down,
                &slot.down_scale,
                &slot.down_zp,
                &no_src_row(),
                false,
                m,
                H,
                I,
                E,
            );
            let td16 = bench(&mut gpu, &d16, 5).await;
            let td8 = bench(&mut gpu, &d8, 5).await;
            let flops = |n: usize, k: usize| 2.0 * m as f64 * n as f64 * k as f64;
            eprintln!(
                "[w4a8-bench] T={t:5} M={m:6} | quant {tq:7.2}/{tqd:7.2} ms \
                 (H/I) | gate16 {tg16:7.2}({:.1} TF) gate8 {tg8:7.2}({:.1} TF, {:.2}×) | \
                 down16 {td16:7.2}({:.1} TF) down8 {td8:7.2}({:.1} TF, {:.2}×)",
                flops(I, H) / tg16 / 1e9,
                flops(I, H) / tg8 / 1e9,
                tg16 / tg8,
                flops(H, I) / td16 / 1e9,
                flops(H, I) / td8 / 1e9,
                td16 / td8,
            );
        }
    }

    /// **P1 CPU share 单层对拍**（2026-12-08）：
    /// 同一份 AWQ 权重/激活/路由：
    /// - 参考 = 全 8 expert GPU；
    /// - 双轨 = GPU 只算前 N=4（CPU id 用 dummy 0 + weight 0），CPU pool 算
    ///   id>=N 的行，`combine_cpu_rows` 合并。
    ///
    /// 这个门只证两件事：① CPU 行归约语义对；② submit 后 GPU 先跑、CPU
    /// 后到的 wall 小于串行。整模接线（graph=false）在 P2。
    #[tokio::test]
    async fn awq_cpu_share_matches_full_gpu() {
        if !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        const H: usize = 256;
        const I: usize = 128;
        const E: usize = 8;
        const N: usize = 4;
        const T: usize = 2;
        const K: usize = 2;

        let mut gpu = testkit::gpu_client().await;
        // 同一份 raw host 权重同时喂 GPU bank（fixture）与 CPU 视图。
        let (parts, full_layer) = awq_fixture(&mut gpu, E, E, I, H).await;
        let cpu_ptrs = AwqHostPtrs {
            gate: HostRegion {
                ptr: parts[0].as_ptr() as usize,
                bytes: parts[0].len(),
            },
            up: HostRegion {
                ptr: parts[1].as_ptr() as usize,
                bytes: parts[1].len(),
            },
            down: HostRegion {
                ptr: parts[2].as_ptr() as usize,
                bytes: parts[2].len(),
            },
            gate_scale: HostRegion {
                ptr: parts[3].as_ptr() as usize,
                bytes: parts[3].len(),
            },
            up_scale: HostRegion {
                ptr: parts[4].as_ptr() as usize,
                bytes: parts[4].len(),
            },
            down_scale: HostRegion {
                ptr: parts[5].as_ptr() as usize,
                bytes: parts[5].len(),
            },
            gate_zp: HostRegion {
                ptr: parts[6].as_ptr() as usize,
                bytes: parts[6].len(),
            },
            up_zp: HostRegion {
                ptr: parts[7].as_ptr() as usize,
                bytes: parts[7].len(),
            },
            down_zp: HostRegion {
                ptr: parts[8].as_ptr() as usize,
                bytes: parts[8].len(),
            },
            experts: E,
            hidden: H,
            intermediate: I,
        };

        // GPU 子 bank：只取前 N 个 expert 的连续行。
        let PagedSlot::Awq(s) = &full_layer.slot else {
            panic!("fixture 必须是 AWQ")
        };
        let sub = AwqBankTensors {
            gate: s.gate.slice_view(0, vec![N * I, H / 2]),
            up: s.up.slice_view(0, vec![N * I, H / 2]),
            down: s.down.slice_view(0, vec![N * H, I / 2]),
            gate_scale: s.gate_scale.slice_view(0, vec![N * I, H / 32]),
            up_scale: s.up_scale.slice_view(0, vec![N * I, H / 32]),
            down_scale: s.down_scale.slice_view(0, vec![N * H, I / 32]),
            gate_zp: s.gate_zp.slice_view(0, vec![N * (I / 8), H / 32]),
            up_zp: s.up_zp.slice_view(0, vec![N * (I / 8), H / 32]),
            down_zp: s.down_zp.slice_view(0, vec![N * (H / 8), I / 32]),
        };
        let (sub_state, _) = awq_state(&mut gpu, N, N).await;
        let sub_layer = PagedExpertLayer {
            host: full_layer.host.clone(),
            slot: PagedSlot::Awq(sub),
            state: sub_state,
            ring: None,
            cpu_share: None,
            cpu_bridge: None,
        };

        let full_spec = MoeSpec::new(H, E, K, I, 256, true).unwrap();
        let sub_spec = MoeSpec::new(H, N, K, I, 256, true).unwrap();
        let ps_full = PagedSpec::new_awq(E, E).unwrap();
        let ps_sub = PagedSpec::new_awq(N, N).unwrap();

        // T=2, K=2：每 token 两个路由；故意让第 2 个落 CPU 区（>=N）。
        let ids_v = vec![1.0f32, 6.0, 2.0, 7.0];
        let w_v = vec![0.6f32, 0.4, 0.5, 0.5];
        let x: Vec<f32> = (0..T * H)
            .map(|i| ((i as f32 + 3.0) * 0.017).sin() * 0.5)
            .collect();
        let xt = TensorOps::from_host(Dtype::F16, vec![T, H], &h16(&x));
        let ids_t = TensorOps::from_host(Dtype::F32, vec![T * K], &f32b(&ids_v));
        let w_t = TensorOps::from_host(Dtype::F32, vec![T * K], &f32b(&w_v));

        // 参考：全 GPU。
        let full =
            routed_forward_paged_prepared(full_spec, &xt, &w_t, &ids_t, &full_layer, &ps_full);
        assert!(!full.is_poisoned(), "全 GPU 毒化: {:?}", full.err);
        let full_b = eval_ops(full.step(), &mut gpu).await.expect("eval full");
        gpu.sync().await.unwrap();

        // 双轨：CPU entry 用 dummy id 0 + weight 0（GPU 不跳过但贡献严格 0；
        // 真正的 -1 skip 需要 masked combine，P2 再补）。
        let ids_masked: Vec<f32> = ids_v
            .iter()
            .map(|&id| if id >= N as f32 { 0.0 } else { id })
            .collect();
        let w_masked: Vec<f32> = w_v
            .iter()
            .zip(&ids_v)
            .map(|(&w, &id)| if id >= N as f32 { 0.0 } else { w })
            .collect();
        let ids_m = TensorOps::from_host(Dtype::F32, vec![T * K], &f32b(&ids_masked));
        let w_m = TensorOps::from_host(Dtype::F32, vec![T * K], &f32b(&w_masked));
        let gpu_part =
            routed_forward_paged_prepared(sub_spec, &xt, &w_m, &ids_m, &sub_layer, &ps_sub);
        assert!(
            !gpu_part.is_poisoned(),
            "GPU 子 bank 毒化: {:?}",
            gpu_part.err
        );

        // CPU 行：同一 x，逐 entry 一个 job（P1 不做同 expert 合并）。
        let x_arc = std::sync::Arc::new(x.clone());
        let mut rows = Vec::new();
        let mut weights = Vec::new();
        for (i, &id) in ids_v.iter().enumerate() {
            if id >= N as f32 {
                rows.push((i / K) as u32);
                weights.push(w_v[i]);
            }
        }
        let n_cpu = rows.len();
        assert_eq!(n_cpu, 2, "本例应有 2 个 CPU entry");
        let make_jobs = || {
            ids_v
                .iter()
                .enumerate()
                .filter(|(_, &id)| id >= N as f32)
                .map(|(i, &id)| {
                    CpuJob::new(
                        0,
                        id as usize,
                        cpu_ptrs,
                        std::sync::Arc::clone(&x_arc),
                        vec![i / K],
                    )
                    .expect("cpu job")
                })
                .collect::<Vec<_>>()
        };

        let pool = CpuPool::new(23).expect("cpu pool");
        // CPU-only（同一批 job，不跑 GPU）：给重叠判据一个串行上界。
        pool.submit(make_jobs()).expect("submit cpu-only");
        let t = std::time::Instant::now();
        let _ = pool.wait().expect("wait cpu-only");
        let cpu_ms = t.elapsed().as_secs_f64() * 1e3;

        // 计时：GPU-only（masked）vs submit→GPU→sync→wait→combine。
        let t = std::time::Instant::now();
        let _ = eval_ops(gpu_part.step(), &mut gpu)
            .await
            .expect("eval masked");
        gpu.sync().await.unwrap();
        let gpu_ms = t.elapsed().as_secs_f64() * 1e3;

        pool.submit(make_jobs()).expect("submit");
        let t = std::time::Instant::now();
        let _gpu_b = eval_ops(gpu_part.step(), &mut gpu)
            .await
            .expect("eval masked 2");
        gpu.sync().await.unwrap();
        let cpu_done = pool.wait().expect("cpu wait");
        assert_eq!(cpu_done.len(), n_cpu);
        let mut cpu_f32 = Vec::with_capacity(n_cpu * H);
        for d in &cpu_done {
            assert_eq!(d.out.len(), H);
            cpu_f32.extend_from_slice(&d.out);
        }
        let cpu_t = TensorOps::from_host(Dtype::F16, vec![n_cpu, H], &h16(&cpu_f32));
        let row_t = TensorOps::from_host(Dtype::U32, vec![n_cpu], &u32b(&rows));
        let cw_t = TensorOps::from_host(Dtype::F32, vec![n_cpu], &f32b(&weights));
        let dep = TensorOps::zeros(Dtype::U32, vec![1]);
        let merged = combine_cpu_rows(&gpu_part, &cpu_t, &row_t, &cw_t, &dep, n_cpu, T, H);
        assert!(!merged.is_poisoned(), "combine 毒化: {:?}", merged.err);
        let merged_b = eval_ops(merged.step(), &mut gpu)
            .await
            .expect("eval merged");
        gpu.sync().await.unwrap();
        let share_ms = t.elapsed().as_secs_f64() * 1e3;

        // 对拍（F16 输出；CPU 是 f32 反量化，容差先按设计 2e-3）。
        let mut fb = vec![0u8; T * H * 2];
        let mut mb = vec![0u8; T * H * 2];
        gpu.dtoh(&full_b, &mut fb).await.unwrap();
        gpu.dtoh(&merged_b, &mut mb).await.unwrap();
        let f = |p: &[u8]| half::f16::from_le_bytes([p[0], p[1]]).to_f32();
        let (mut worst, mut max_ref) = (0.0f32, 0.0f32);
        for (p, q) in fb.chunks_exact(2).zip(mb.chunks_exact(2)) {
            let (a, b) = (f(p), f(q));
            worst = worst.max((a - b).abs());
            max_ref = max_ref.max(a.abs());
            assert!(b.is_finite(), "CPU share 输出非有限");
        }
        eprintln!(
            "[cpu-share] P1 T={T} K={K} E={E} N={N} CPU rows={n_cpu}: max|Δ|={worst:.4e} (ref {max_ref:.3e}) | gpu-only {gpu_ms:.3} ms / cpu-only {cpu_ms:.3} ms / share {share_ms:.3} ms (serial-sum {:.3})",
            gpu_ms + cpu_ms
        );
        assert!(worst <= 2e-3, "CPU share 与全 GPU 差 {worst:.4e} > 2e-3");
        // 计时只作诊断：P1 的 H=256/I=128 太小，GPU 0.5ms、CPU 0.03ms，
        // `from_host`/combine 的固定开销会盖过重叠收益；真实重叠判据放
        // 4080 整模 P2（H=2048/I=512、40 层、graph=false）。
    }
    /// **P2 host-op 门**：`CpuShareSubmit`/`CpuShareFinish` 走真实 eval 路径，
    /// 与全 GPU 参考对拍。GPU 子 bank=E 中前 N，CPU 用 pooled host 权重。
    #[tokio::test]
    async fn awq_cpu_share_host_op_matches_full_gpu() {
        if !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        const H: usize = 256;
        const I: usize = 128;
        const E: usize = 8;
        const N: usize = 4;
        const T: usize = 2;
        const K: usize = 2;

        let mut gpu = testkit::gpu_client().await;
        let (parts, full_layer) = awq_fixture(&mut gpu, E, E, I, H).await;
        let cpu_ptrs = AwqHostPtrs {
            gate: HostRegion {
                ptr: parts[0].as_ptr() as usize,
                bytes: parts[0].len(),
            },
            up: HostRegion {
                ptr: parts[1].as_ptr() as usize,
                bytes: parts[1].len(),
            },
            down: HostRegion {
                ptr: parts[2].as_ptr() as usize,
                bytes: parts[2].len(),
            },
            gate_scale: HostRegion {
                ptr: parts[3].as_ptr() as usize,
                bytes: parts[3].len(),
            },
            up_scale: HostRegion {
                ptr: parts[4].as_ptr() as usize,
                bytes: parts[4].len(),
            },
            down_scale: HostRegion {
                ptr: parts[5].as_ptr() as usize,
                bytes: parts[5].len(),
            },
            gate_zp: HostRegion {
                ptr: parts[6].as_ptr() as usize,
                bytes: parts[6].len(),
            },
            up_zp: HostRegion {
                ptr: parts[7].as_ptr() as usize,
                bytes: parts[7].len(),
            },
            down_zp: HostRegion {
                ptr: parts[8].as_ptr() as usize,
                bytes: parts[8].len(),
            },
            experts: E,
            hidden: H,
            intermediate: I,
        };
        let PagedSlot::Awq(s) = &full_layer.slot else {
            panic!("fixture 必须是 AWQ")
        };
        let sub = AwqBankTensors {
            gate: s.gate.slice_view(0, vec![N * I, H / 2]),
            up: s.up.slice_view(0, vec![N * I, H / 2]),
            down: s.down.slice_view(0, vec![N * H, I / 2]),
            gate_scale: s.gate_scale.slice_view(0, vec![N * I, H / 32]),
            up_scale: s.up_scale.slice_view(0, vec![N * I, H / 32]),
            down_scale: s.down_scale.slice_view(0, vec![N * H, I / 32]),
            gate_zp: s.gate_zp.slice_view(0, vec![N * (I / 8), H / 32]),
            up_zp: s.up_zp.slice_view(0, vec![N * (I / 8), H / 32]),
            down_zp: s.down_zp.slice_view(0, vec![N * (H / 8), I / 32]),
        };
        let (sub_state, _) = awq_state(&mut gpu, N, N).await;
        let pool = std::sync::Arc::new(CpuPool::new(23).expect("cpu pool"));
        let share = CpuShareLayer::new(0, pool, cpu_ptrs, N, 2, 0).expect("share");
        let sub_layer = PagedExpertLayer {
            host: full_layer.host.clone(),
            slot: PagedSlot::Awq(sub),
            state: sub_state,
            ring: None,
            cpu_share: Some(share),
            cpu_bridge: None,
        };

        let spec = MoeSpec::new(H, E, K, I, 256, true).unwrap();
        let ps_full = PagedSpec::new_awq(E, E).unwrap();
        let ps_sub = PagedSpec::new_awq(E, N).unwrap();
        let ids_v = vec![1.0f32, 6.0, 2.0, 7.0];
        let w_v = vec![0.6f32, 0.4, 0.5, 0.5];
        let x: Vec<f32> = (0..T * H)
            .map(|i| ((i as f32 + 3.0) * 0.017).sin() * 0.5)
            .collect();
        let xt = TensorOps::from_host(Dtype::F16, vec![T, H], &h16(&x));
        // 真模型里 weights/ids 是 route 平面 `[2,T·K]` 的两个 SliceView；
        // 这里必须同样用 packed + slice，才能覆盖 host-op 的 dtoh 偏移。
        let mut packed = w_v.clone();
        packed.extend_from_slice(&ids_v);
        let route_t = TensorOps::from_host(Dtype::F32, vec![2 * T * K], &f32b(&packed));
        let w_t = route_t.slice_view(0, vec![T * K]);
        let ids_t = route_t.slice_view(T * K, vec![T * K]);

        let full = routed_forward_paged_prepared(spec, &xt, &w_t, &ids_t, &full_layer, &ps_full);
        let shared = routed_forward_paged_prepared(spec, &xt, &w_t, &ids_t, &sub_layer, &ps_sub);
        assert!(!full.is_poisoned(), "full 毒化: {:?}", full.err);
        assert!(!shared.is_poisoned(), "share 毒化: {:?}", shared.err);
        let fb = eval_ops(full.step(), &mut gpu).await.expect("eval full");
        let sb = eval_ops(shared.step(), &mut gpu).await.expect("eval share");
        gpu.sync().await.unwrap();
        let mut fbv = vec![0u8; T * H * 2];
        let mut sbv = vec![0u8; T * H * 2];
        gpu.dtoh(&fb, &mut fbv).await.unwrap();
        gpu.dtoh(&sb, &mut sbv).await.unwrap();
        let f = |p: &[u8]| half::f16::from_le_bytes([p[0], p[1]]).to_f32();
        let (mut worst, mut max_ref) = (0.0f32, 0.0f32);
        for (p, q) in fbv.chunks_exact(2).zip(sbv.chunks_exact(2)) {
            let (a, b) = (f(p), f(q));
            worst = worst.max((a - b).abs());
            max_ref = max_ref.max(a.abs());
            assert!(b.is_finite(), "CPU share host-op 输出非有限");
        }
        eprintln!(
            "[cpu-share] P2 host-op T={T} K={K} E={E} N={N}: max|Δ|={worst:.4e} / ref {max_ref:.4e}"
        );
        assert!(worst <= 2e-3, "P2 host-op 差 {worst:.4e} > 2e-3");
    }
    /// **prefill CPU share 三个新核的门**（2026-12-20）：
    /// ① `quant_act_host` 与 CPU `QuantAct::quantize` **逐位一致**（x/scale/sum）；
    /// ② `prefill_publish` 的 masked route / host weight/expert / n / req++ 精确；
    /// ③ `combine_cpu_prefill` 的 `routed + Σ w·parts` 与标量参考一致。
    #[tokio::test]
    async fn prefill_share_kernels_match_reference() {
        use crate::layers::qwen4::moe::paged_cpu::QuantAct;
        use owl_iface::contract::DeviceClient;
        if !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        let mut gpu = testkit::gpu_client().await;
        const H: usize = 256;
        const T: usize = 4;
        const G: usize = H / 32;

        // ① quant_act_host vs CPU QuantAct（x16 是 F16，参考值必须先 f16 往返）
        let xv: Vec<f32> = (0..T * H)
            .map(|i| (((i as f32) + 1.0) * 0.037).sin() * 0.7)
            .collect();
        let xf16: Vec<f32> = xv
            .iter()
            .map(|&v| half::f16::from_f32(v).to_f32())
            .collect();
        let (xxb, xxh) = gpu
            .host_alloc(T * H, "t.pf.xq_x".to_string())
            .await
            .unwrap();
        let (xsb, xsh) = gpu
            .host_alloc(T * G * 4, "t.pf.xq_s".to_string())
            .await
            .unwrap();
        let (xub, xuh) = gpu
            .host_alloc(T * G * 4, "t.pf.xq_u".to_string())
            .await
            .unwrap();
        for (a, n) in [(xxh, T * H), (xsh, T * G * 4), (xuh, T * G * 4)] {
            unsafe { std::ptr::write_bytes(a as *mut u8, 0, n) };
        }
        let xq_x = TensorOps::of_block(xxb.id, Dtype::I8, vec![T, H]);
        let xq_scale = TensorOps::of_block(xsb.id, Dtype::F32, vec![T, G]);
        let xq_sum = TensorOps::of_block(xub.id, Dtype::U32, vec![T, G]);
        let xt = TensorOps::from_host(Dtype::F16, vec![T, H], &h16(&xv));
        // 全行命中：ids 都指向 cpu_flag=1 的专家 0（k=2, e=3）
        let q_ids_v: Vec<f32> = (0..T * 2).map(|_| 0.0).collect();
        let q_flag_v: Vec<u32> = vec![1, 0, 0];
        let q_ids = TensorOps::from_host(Dtype::F32, vec![T * 2], &f32b(&q_ids_v));
        let q_flag = TensorOps::from_host(Dtype::U32, vec![3], &u32b(&q_flag_v));
        let q_dep = TensorOps::zeros(Dtype::U32, vec![1]);
        let q = quant_act_host(&xt, &q_ids, &q_flag, &xq_x, &xq_scale, &xq_sum, &q_dep, T, H, 2, 3);
        assert!(!q.is_poisoned(), "quant_act_host 毒化: {:?}", q.err);
        let qb = eval_ops(q.step(), &mut gpu).await.expect("eval quant");
        let mut dummy = [0u8; 4];
        gpu.dtoh(&qb, &mut dummy).await.unwrap();
        let rows: Vec<&[f32]> = (0..T).map(|r| &xf16[r * H..(r + 1) * H]).collect();
        let want = QuantAct::quantize(&rows, H).expect("cpu quant");
        let got_x = unsafe { std::slice::from_raw_parts(xxh as *const i8, T * H) };
        let got_s = unsafe { std::slice::from_raw_parts(xsh as *const f32, T * G) };
        let got_u = unsafe { std::slice::from_raw_parts(xuh as *const i32, T * G) };
        for r in 0..T {
            let wd = want.row_desc(r).expect("row_desc");
            let wx = unsafe { std::slice::from_raw_parts(wd.x as *const i8, H) };
            let ws = unsafe { std::slice::from_raw_parts(wd.scale as *const f32, G) };
            let wu = unsafe { std::slice::from_raw_parts(wd.group_sum as *const i32, G) };
            assert_eq!(&got_x[r * H..(r + 1) * H], wx, "xq x 行 {r} 不逐位一致");
            for g in 0..G {
                assert_eq!(
                    got_s[r * G + g].to_bits(),
                    ws[g].to_bits(),
                    "scale r{r} g{g}"
                );
                assert_eq!(got_u[r * G + g], wu[g], "sum r{r} g{g}");
            }
        }

        // ①b 稀疏行过滤：只有含 CPU entry 的行写，其余行不动（保留哨兵）
        for (a, n) in [(xxh, T * H), (xsh, T * G * 4), (xuh, T * G * 4)] {
            unsafe { std::ptr::write_bytes(a as *mut u8, 0x5A, n) };
        }
        // row0: [0,1] 命中；row1: [1,2] 不命中；row2: [2,0] 命中；row3: [1,2] 不命中
        let ids_sel: Vec<f32> = vec![0.0, 1.0, 1.0, 2.0, 2.0, 0.0, 1.0, 2.0];
        let ids_sel_t = TensorOps::from_host(Dtype::F32, vec![T * 2], &f32b(&ids_sel));
        let q2 = quant_act_host(
            &xt,
            &ids_sel_t,
            &q_flag,
            &xq_x,
            &xq_scale,
            &xq_sum,
            &q_dep,
            T,
            H,
            2,
            3,
        );
        let q2b = eval_ops(q2.step(), &mut gpu).await.expect("eval quant sel");
        gpu.dtoh(&q2b, &mut dummy).await.unwrap();
        let got_x2 = unsafe { std::slice::from_raw_parts(xxh as *const i8, T * H) };
        let got_s2 = unsafe { std::slice::from_raw_parts(xsh as *const f32, T * G) };
        let got_u2 = unsafe { std::slice::from_raw_parts(xuh as *const i32, T * G) };
        for r in 0..T {
            let need = r == 0 || r == 2;
            let wd = want.row_desc(r).expect("row_desc");
            let wx = unsafe { std::slice::from_raw_parts(wd.x as *const i8, H) };
            let ws = unsafe { std::slice::from_raw_parts(wd.scale as *const f32, G) };
            let wu = unsafe { std::slice::from_raw_parts(wd.group_sum as *const i32, G) };
            if need {
                assert_eq!(&got_x2[r * H..(r + 1) * H], wx, "过滤后 x 行 {r}");
                for g in 0..G {
                    assert_eq!(got_s2[r * G + g].to_bits(), ws[g].to_bits());
                    assert_eq!(got_u2[r * G + g], wu[g]);
                }
            } else {
                assert!(
                    got_x2[r * H..(r + 1) * H].iter().all(|&b| b == 0x5A),
                    "未命中行 {r} 不应被写"
                );
                assert!(
                    (0..G).all(|g| got_s2[r * G + g].to_bits() == 0x5A5A5A5Au32
                        && got_u2[r * G + g] == 0x5A5A5A5A),
                    "未命中行 {r} scale/sum 不应被写"
                );
            }
        }

        // ② prefill_publish
        const N: usize = 6;
        const KK: usize = 2;
        const E: usize = 5;
        let ids_v = vec![3.0f32, 1.0, 2.0, 4.0, 0.0, 2.0];
        let w_v = vec![0.5f32, 0.25, 0.7, 0.3, 0.9, 0.1];
        let flag_v = vec![0u32, 0, 1, 0, 1];
        let (hwb, hwh) = gpu.host_alloc(N * 4, "t.pf.w".to_string()).await.unwrap();
        let (heb, heh) = gpu.host_alloc(N * 4, "t.pf.e".to_string()).await.unwrap();
        let (hnb, hnh) = gpu.host_alloc(4, "t.pf.n".to_string()).await.unwrap();
        let (hrb, hrh) = gpu.host_alloc(4, "t.pf.req".to_string()).await.unwrap();
        for (a, n) in [(hwh, N * 4), (heh, N * 4), (hnh, 4), (hrh, 4)] {
            unsafe { std::ptr::write_bytes(a as *mut u8, 0, n) };
        }
        let h_weight = TensorOps::of_block(hwb.id, Dtype::F32, vec![N]);
        let h_expert = TensorOps::of_block(heb.id, Dtype::U32, vec![N]);
        let h_n = TensorOps::of_block(hnb.id, Dtype::U32, vec![1]);
        let h_req = TensorOps::of_block(hrb.id, Dtype::U32, vec![1]);
        let ids_t = TensorOps::from_host(Dtype::F32, vec![N], &f32b(&ids_v));
        let w_t = TensorOps::from_host(Dtype::F32, vec![N], &f32b(&w_v));
        let flag_t = TensorOps::from_host(Dtype::U32, vec![E], &u32b(&flag_v));
        let dep = TensorOps::zeros(Dtype::U32, vec![1]);
        let m = prefill_publish(
            &ids_t, &w_t, &flag_t, &dep, &h_weight, &h_expert, &h_n, &h_req, N, KK, E,
        );
        assert!(!m.is_poisoned(), "prefill_publish 毒化: {:?}", m.err);
        let mb = eval_ops(m.step(), &mut gpu).await.expect("eval publish");
        let mut masked = vec![0u8; 2 * N * 4];
        gpu.dtoh(&mb, &mut masked).await.unwrap();
        let mf: Vec<f32> = masked
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let hw = unsafe { std::slice::from_raw_parts(hwh as *const f32, N) };
        let he = unsafe { std::slice::from_raw_parts(heh as *const u32, N) };
        for i in 0..N {
            let cpu = flag_v[ids_v[i] as usize] != 0;
            assert_eq!(hw[i], if cpu { w_v[i] } else { 0.0 }, "h_weight[{i}]");
            assert_eq!(
                he[i],
                if cpu { ids_v[i] as u32 } else { 0 },
                "h_expert[{i}]"
            );
            assert_eq!(mf[i], if cpu { 0.0 } else { w_v[i] }, "masked weight[{i}]");
            assert_eq!(
                mf[N + i],
                if cpu { -1.0 } else { ids_v[i] },
                "masked id[{i}]"
            );
        }
        assert_eq!(unsafe { *(hnh as *const u32) }, N as u32, "h_n");
        assert_eq!(unsafe { *(hrh as *const u32) }, 1u32, "h_req++");
        // masked ids 的 offsets/dispatch 契约（CPU entry 不计数、不铺平）
        {
            let ids_m = m.slice_view(N, vec![N]);
            let w_m = m.slice_view(0, vec![N]);
            let off_t = offsets(&ids_m, E, N);
            let ob = eval_ops(off_t.step(), &mut gpu).await.expect("eval off");
            let mut offb = vec![0u8; (E + 1) * 4];
            gpu.dtoh(&ob, &mut offb).await.unwrap();
            let offv: Vec<f32> = offb
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            assert_eq!(offv, vec![0., 1., 2., 2., 3., 3.], "masked offsets");
            let inv = TensorOps::uninit(Dtype::U32, vec![N]);
            let disp_t = dispatch(&ids_m, &w_m, &off_t, &inv, E, N, KK);
            let db = eval_ops(disp_t.step(), &mut gpu).await.expect("eval disp");
            let mut dispb = vec![0u8; 3 * N * 4];
            gpu.dtoh(&db, &mut dispb).await.unwrap();
            let dispv: Vec<f32> = dispb
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            assert_eq!(dispv[..3], [2.0, 0.0, 0.0], "disp token 段");
            assert_eq!(dispv[N..N + 3], [0.9, 0.25, 0.5], "disp weight 段");
        }

        // ③ combine_cpu_prefill
        const H2: usize = 16;
        const T2: usize = 2;
        const K2: usize = 2;
        let entries2 = T2 * K2;
        let routed_f: Vec<f32> = (0..T2 * H2).map(|i| (i as f32) * 0.1).collect();
        let parts_f: Vec<f32> = (0..entries2 * H2)
            .map(|i| ((i % 11) as f32) * 0.05 - 0.2)
            .collect();
        // parts 放 host-mapped 块（GPU 直接读 pinned host）
        let (pb, ph) = gpu
            .host_alloc(entries2 * H2 * 4, "t.pf.parts".to_string())
            .await
            .unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(
                parts_f.as_ptr() as *const u8,
                ph as *mut u8,
                entries2 * H2 * 4,
            );
        }
        let parts_t = TensorOps::of_block(pb.id, Dtype::F32, vec![entries2, H2]);
        let ids2 = vec![0.0f32, 1.0, 1.0, 2.0];
        let w2 = vec![0.25f32, 0.5, 0.75, 0.125];
        let flag2 = vec![0u32, 1, 0];
        let rt = TensorOps::from_host(Dtype::F16, vec![T2, H2], &h16(&routed_f));
        let i2 = TensorOps::from_host(Dtype::F32, vec![entries2], &f32b(&ids2));
        let w2t = TensorOps::from_host(Dtype::F32, vec![entries2], &f32b(&w2));
        let f2t = TensorOps::from_host(Dtype::U32, vec![3], &u32b(&flag2));
        let dep2 = TensorOps::zeros(Dtype::U32, vec![1]);
        let out = combine_cpu_prefill(&rt, &i2, &w2t, &f2t, &parts_t, &dep2, T2, K2, H2, 3);
        assert!(
            !out.is_poisoned(),
            "combine_cpu_prefill 毒化: {:?}",
            out.err
        );
        let ob = eval_ops(out.step(), &mut gpu).await.expect("eval combine");
        let mut got = vec![0u8; T2 * H2 * 2];
        gpu.dtoh(&ob, &mut got).await.unwrap();
        for row in 0..T2 {
            for col in 0..H2 {
                let mut acc = half::f16::from_f32(routed_f[row * H2 + col]).to_f32();
                for j in 0..K2 {
                    let ent = row * K2 + j;
                    if flag2[ids2[ent] as usize] != 0 {
                        acc += w2[ent] * parts_f[ent * H2 + col];
                    }
                }
                let want = half::f16::from_f32(acc).to_f32();
                let at = (row * H2 + col) * 2;
                let g = half::f16::from_le_bytes([got[at], got[at + 1]]).to_f32();
                assert!(
                    (g - want).abs() <= 1e-3,
                    "combine row{row} col{col}: got {g} want {want}"
                );
            }
        }
    }

    /// **动态挑选核门**（2026-12-20）：`select_cpu` 按本轮行数挑最重 G 个留 GPU。
    #[tokio::test]
    async fn select_cpu_partitions_heaviest_for_gpu() {
        use owl_iface::contract::DeviceClient;
        if !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        let mut gpu = testkit::gpu_client().await;
        const E: usize = 6;
        const K: usize = 2;
        // counts: e0=9(驻留), e1=0(驻留), e2=5, e3=0, e4=2, e5=4
        let rows = [9usize, 0, 5, 0, 2, 4];
        let mut offv = Vec::new();
        let mut acc = 0usize;
        offv.push(0.0f32);
        for r in rows {
            acc += r;
            offv.push(acc as f32);
        }
        let off = TensorOps::from_host(Dtype::F32, vec![E + 1], &f32b(&offv));
        let res_slot = TensorOps::from_host(
            Dtype::U32,
            vec![E],
            &u32b(&[0, 1, u32::MAX, u32::MAX, u32::MAX, u32::MAX]),
        );
        let res_expert = TensorOps::from_host(Dtype::U32, vec![K], &u32b(&[0, 1]));
        let g = 2usize;
        let (fb, fh) = gpu
            .host_alloc(E * 4, "t.sel.flag".to_string())
            .await
            .unwrap();
        let (sb, sh) = gpu.host_alloc(g * 4, "t.sel.sl".to_string()).await.unwrap();
        unsafe {
            std::ptr::write_bytes(fh as *mut u8, 0xFF, E * 4);
            std::ptr::write_bytes(sh as *mut u8, 0xFF, g * 4);
        }
        let flag_t = TensorOps::of_block(fb.id, Dtype::U32, vec![E]);
        let sl_t = TensorOps::of_block(sb.id, Dtype::U32, vec![g]);
        let node = select_cpu(&off, &res_slot, &res_expert, &flag_t, &sl_t, E, K, g);
        assert!(!node.is_poisoned(), "select_cpu 毒化: {:?}", node.err);
        let b = eval_ops(node.step(), &mut gpu).await.expect("eval select");
        let mut tmp = vec![0u8; 4];
        gpu.dtoh(&b, &mut tmp).await.unwrap();
        let flag = unsafe { std::slice::from_raw_parts(fh as *const u32, E) };
        let sl = unsafe { std::slice::from_raw_parts(sh as *const u32, g) };
        // 非驻留路由候选：e2(5), e4(2), e5(4) → 最重 G=2 = e2(5), e5(4) 留 GPU（升序排：
        // [e5(4), e2(5)]）；最省 e4(2) → CPU。
        assert_eq!(sl, &[5u32, 2u32], "stream_list 应是最重的 G 个");
        assert_eq!(flag, &[0u32, 0, 0, 0, 1, 0], "cpu_flag 只标最省的");
        // G=1：最重 e2 留 GPU，e4/e5 交 CPU
        let sl1 = TensorOps::of_block(sb.id, Dtype::U32, vec![1]);
        let node1 = select_cpu(&off, &res_slot, &res_expert, &flag_t, &sl1, E, K, 1);
        let b1 = eval_ops(node1.step(), &mut gpu)
            .await
            .expect("eval select1");
        gpu.dtoh(&b1, &mut tmp).await.unwrap();
        let sl_1 = unsafe { std::slice::from_raw_parts(sh as *const u32, 1) };
        assert_eq!(sl_1, &[2u32], "G=1 stream_list");
        let flag1 = unsafe { std::slice::from_raw_parts(fh as *const u32, E) };
        assert_eq!(flag1, &[0u32, 0, 0, 0, 1, 1], "G=1 cpu_flag");
    }

    /// 小 t 斜坡公式门（纯 CPU）：t=64→1、t=576→7、t≥1024→G_cap。
    #[test]
    fn prefill_ring_gpu_experts_ramp_formula() {
        assert_eq!(prefill_ring_gpu_experts(64, 11), 1);
        assert_eq!(prefill_ring_gpu_experts(288, 11), 4);
        assert_eq!(prefill_ring_gpu_experts(576, 11), 7);
        assert_eq!(prefill_ring_gpu_experts(1024, 11), 11);
        assert_eq!(prefill_ring_gpu_experts(1312, 11), 11);
        assert_eq!(prefill_ring_gpu_experts(2048, 11), 11);
        assert_eq!(prefill_ring_gpu_experts(39, 2), 1);
        assert_eq!(prefill_ring_gpu_experts(0, 11), 11);
        assert_eq!(prefill_ring_gpu_experts(64, 1), 1);
    }

    /// **ring prefill + prefill CPU share 全链门**（2026-12-20）：E=8/K=4/R=4/
    /// T=39（>16 触发 ring），host_experts 列表 [4..8) 尾部 2 个（6,7）交 CPU，
    /// 与 K=E 全驻留参考对拍（CPU 是 i8 近似，按相对误差门）。
    #[tokio::test]
    async fn awq_ring_prefill_cpu_share_matches_full() {
        use crate::layers::qwen4::moe::cpu_bridge::{
            CpuBridgeLayer, CpuBridgeRuntime, PrefillScratch, PrefillShare,
        };
        use crate::layers::qwen4::moe::cpu_pool::{CpuExpertMath, CpuPool};
        use crate::layers::qwen4::moe::cpu_row_pool::ExpertTable;
        use owl_iface::contract::DeviceClient;
        if !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        const H: usize = 256;
        // I=256：w4a8_map 核要求 cols % 256 == 0（W8V2_BK），down 的
        // cols=intermediate=256 才满足（I=128 时该核早退 → 输出全 0）。
        const I: usize = 256;
        const E: usize = 8;
        const K: usize = 4;
        const R: usize = 4;
        const T: usize = 39;
        const TOPK: usize = 2;
        const CPU_N: usize = 2;
        const MAX_T: usize = 64;
        let mut gpu = testkit::gpu_client().await;
        let (parts, all) = awq_fixture(&mut gpu, E, E, I, H).await;
        let (_, mut ringl) = awq_fixture(&mut gpu, E, K, I, H).await;
        let cpu_ptrs = AwqHostPtrs {
            gate: HostRegion {
                ptr: parts[0].as_ptr() as usize,
                bytes: parts[0].len(),
            },
            up: HostRegion {
                ptr: parts[1].as_ptr() as usize,
                bytes: parts[1].len(),
            },
            down: HostRegion {
                ptr: parts[2].as_ptr() as usize,
                bytes: parts[2].len(),
            },
            gate_scale: HostRegion {
                ptr: parts[3].as_ptr() as usize,
                bytes: parts[3].len(),
            },
            up_scale: HostRegion {
                ptr: parts[4].as_ptr() as usize,
                bytes: parts[4].len(),
            },
            down_scale: HostRegion {
                ptr: parts[5].as_ptr() as usize,
                bytes: parts[5].len(),
            },
            gate_zp: HostRegion {
                ptr: parts[6].as_ptr() as usize,
                bytes: parts[6].len(),
            },
            up_zp: HostRegion {
                ptr: parts[7].as_ptr() as usize,
                bytes: parts[7].len(),
            },
            down_zp: HostRegion {
                ptr: parts[8].as_ptr() as usize,
                bytes: parts[8].len(),
            },
            experts: E,
            hidden: H,
            intermediate: I,
        };
        // ring：host_experts = [4,5,6,7]，尾部 2 个（6,7）交 CPU
        let mut ring = test_ring(&mut gpu, R, (K..E).map(|x| x as u32).collect(), I, H).await;
        // 动态挑选档：cpu_flag/stream_list 为空设备张量，每层由 select_cpu 重写。
        ring.cpu_experts = CPU_N;
        let g_gpu = (E - K) - CPU_N;
        // 真块（非 Zeros 节点）：select_cpu 是 in-place 写 cpu_flag/stream_list，
        // 必须与生产同形（块实体）才能跨节点看到写入。
        let cf_b = gpu.alloc(Dtype::U32, E, "t.ring.flag").await.unwrap();
        let sl_b = gpu.alloc(Dtype::U32, g_gpu, "t.ring.sl").await.unwrap();
        ring.cpu_flag = Some(TensorOps::of_block(cf_b.id, Dtype::U32, vec![E]));
        ring.stream_list = Some(TensorOps::of_block(sl_b.id, Dtype::U32, vec![g_gpu]));
        ringl.ring = Some(ring);

        // 手工构造 CpuBridgeLayer + 共享 PrefillShare + 运行时
        let (req_b, req_h) = gpu.host_alloc(4, "t.br.req".to_string()).await.unwrap();
        let (done_b, done_h) = gpu.host_alloc(4, "t.br.done".to_string()).await.unwrap();
        let (n_b, n_h) = gpu.host_alloc(4, "t.br.n".to_string()).await.unwrap();
        let (err_b, err_h) = gpu.host_alloc(4, "t.br.err".to_string()).await.unwrap();
        let (ok_b, ok_h) = gpu.host_alloc(4, "t.br.ok".to_string()).await.unwrap();
        let entries = T * TOPK;
        for (a, n) in [(req_h, 4), (done_h, 4), (n_h, 4), (err_h, 4), (ok_h, 4)] {
            unsafe { std::ptr::write_bytes(a as *mut u8, 0, n) };
        }
        let pf_entries = MAX_T * TOPK;
        let groups = H / 32;
        let (wb, w_h) = gpu
            .host_alloc(pf_entries * 4, "t.pf.w".to_string())
            .await
            .unwrap();
        let (eb, e_h) = gpu
            .host_alloc(pf_entries * 4, "t.pf.e".to_string())
            .await
            .unwrap();
        let (xb, x_h) = gpu
            .host_alloc(MAX_T * H, "t.pf.xx".to_string())
            .await
            .unwrap();
        let (sb, s_h) = gpu
            .host_alloc(MAX_T * groups * 4, "t.pf.xs".to_string())
            .await
            .unwrap();
        let (ub, u_h) = gpu
            .host_alloc(MAX_T * groups * 4, "t.pf.xu".to_string())
            .await
            .unwrap();
        let (pb, p_h) = gpu
            .host_alloc(pf_entries * H * 4, "t.pf.p".to_string())
            .await
            .unwrap();
        for (a, n) in [
            (w_h, pf_entries * 4),
            (e_h, pf_entries * 4),
            (x_h, MAX_T * H),
            (s_h, MAX_T * groups * 4),
            (u_h, MAX_T * groups * 4),
            (p_h, pf_entries * H * 4),
        ] {
            unsafe { std::ptr::write_bytes(a as *mut u8, 0, n) };
        }
        let pf = std::sync::Arc::new(PrefillShare {
            max_t: MAX_T,
            max_entries: pf_entries,
            hidden: H,
            groups,
            weight: TensorOps::of_block(wb.id, Dtype::F32, vec![pf_entries]),
            expert: TensorOps::of_block(eb.id, Dtype::U32, vec![pf_entries]),
            xq_x: TensorOps::of_block(xb.id, Dtype::I8, vec![MAX_T, H]),
            xq_scale: TensorOps::of_block(sb.id, Dtype::F32, vec![MAX_T, groups]),
            xq_sum: TensorOps::of_block(ub.id, Dtype::U32, vec![MAX_T, groups]),
            parts: TensorOps::of_block(pb.id, Dtype::F32, vec![pf_entries, H]),
            host_weight: w_h as usize,
            host_expert: e_h as usize,
            host_xq_x: x_h as usize,
            host_xq_scale: s_h as usize,
            host_xq_sum: u_h as usize,
            host_parts: p_h as usize,
            scratch: std::sync::Mutex::new(PrefillScratch::default()),
        });
        let row_dev_b = gpu.alloc(Dtype::U32, 16 * TOPK, "t.br.row_dev").await.unwrap();
        let weight_dev_b = gpu.alloc(Dtype::F32, 16 * TOPK, "t.br.weight_dev").await.unwrap();
        let bridge_layer = std::sync::Arc::new(CpuBridgeLayer {
            layer: 0,
            gpu_experts: K,
            hidden: H,
            top_k: TOPK,
            max_entries: 16 * TOPK,
            max_t: 16,
            max_cpu: 0,
            ptrs: cpu_ptrs,
            expert_desc: ExpertTable::build(&cpu_ptrs).expect("expert table"),
            req: TensorOps::of_block(req_b.id, Dtype::U32, vec![1]),
            done: TensorOps::of_block(done_b.id, Dtype::U32, vec![1]),
            n: TensorOps::of_block(n_b.id, Dtype::U32, vec![1]),
            err: TensorOps::of_block(err_b.id, Dtype::U32, vec![1]),
            ok: TensorOps::of_block(ok_b.id, Dtype::U32, vec![1]),
            expert: pf.expert.clone(),
            row: pf.expert.clone(),
            weight: pf.weight.clone(),
            row_dev: TensorOps::of_block(row_dev_b.id, Dtype::U32, vec![16 * TOPK]),
            weight_dev: TensorOps::of_block(weight_dev_b.id, Dtype::F32, vec![16 * TOPK]),
            x: pf.parts.clone(),
            parts: pf.parts.clone(),
            host_req: req_h as usize,
            host_done: done_h as usize,
            host_n: n_h as usize,
            host_err: err_h as usize,
            host_expert: e_h as usize,
            host_row: e_h as usize,
            host_weight: w_h as usize,
            host_x: p_h as usize,
            host_parts: p_h as usize,
            stat_n: std::sync::atomic::AtomicU64::new(0),
            stat_ns: std::sync::atomic::AtomicU64::new(0),
            stat_max_ns: std::sync::atomic::AtomicU64::new(0),
            stat_entries: std::sync::atomic::AtomicU64::new(0),
            stat_entries_t1: std::sync::atomic::AtomicU64::new(0),
            stat_distinct: std::sync::atomic::AtomicU64::new(0),
            stat_n_t1: std::sync::atomic::AtomicU64::new(0),
            stat_entries_tn: std::sync::atomic::AtomicU64::new(0),
            stat_n_tn: std::sync::atomic::AtomicU64::new(0),
            host_scratch: std::sync::Mutex::new(Default::default()),
            stat_meta_ns: std::sync::atomic::AtomicU64::new(0),
            stat_xcopy_ns: std::sync::atomic::AtomicU64::new(0),
            stat_xq_ns: std::sync::atomic::AtomicU64::new(0),
            stat_works_ns: std::sync::atomic::AtomicU64::new(0),
            stat_qa_ns: std::sync::atomic::AtomicU64::new(0),
            stat_mk0_ns: std::sync::atomic::AtomicU64::new(0),
            stat_p0_ns: std::sync::atomic::AtomicU64::new(0),
            stat_mk1_ns: std::sync::atomic::AtomicU64::new(0),
            stat_p1_ns: std::sync::atomic::AtomicU64::new(0),
            stat_parts_ns: std::sync::atomic::AtomicU64::new(0),
            prefill: Some(std::sync::Arc::clone(&pf)),
        });
        let pool =
            std::sync::Arc::new(CpuPool::new_with_math(8, CpuExpertMath::I8).expect("cpu pool"));
        let rt_runtime = CpuBridgeRuntime::start(pool, vec![std::sync::Arc::clone(&bridge_layer)])
            .expect("bridge runtime");
        ringl.cpu_bridge = Some(std::sync::Arc::clone(&bridge_layer));

        let spec = MoeSpec::new(H, E, TOPK, I, 256, true).unwrap();
        // 每个 expert 均匀被路由（覆盖 resident 0..3 / GPU ring 4,5 / CPU 6,7）
        let ids_v: Vec<f32> = (0..entries).map(|i| (i % E) as f32).collect();
        let w_v: Vec<f32> = (0..entries)
            .map(|i| 0.2 + 0.05 * ((i % 5) as f32))
            .collect();
        let x: Vec<f32> = (0..T * H)
            .map(|i| ((i as f32 + 3.0) * 0.017).cos() * 0.5)
            .collect();
        let xt = TensorOps::from_host(Dtype::F16, vec![T, H], &h16(&x));
        let ids_t = TensorOps::from_host(Dtype::F32, vec![entries], &f32b(&ids_v));
        let w_t = TensorOps::from_host(Dtype::F32, vec![entries], &f32b(&w_v));
        let ps_all = PagedSpec::new_with_quant(E, E, PagedQuant::AwqG32A8).unwrap();
        let a = routed_forward_paged_prepared(spec, &xt, &w_t, &ids_t, &all, &ps_all);
        assert!(!a.is_poisoned(), "all 毒化: {:?}", a.err);
        let ab = eval_ops(a.step(), &mut gpu).await.expect("eval all");
        gpu.sync().await.unwrap();
        let mut want = vec![0u8; T * H * 2];
        gpu.dtoh(&ab, &mut want).await.unwrap();
        let f = |p: &[u8]| half::f16::from_le_bytes([p[0], p[1]]).to_f32();
        let g_dyn = prefill_ring_gpu_experts(T, g_gpu);
        assert!(
            g_dyn < g_gpu,
            "夹具 t=39 应触发小 t 斜坡（g_dyn={g_dyn}/cap={g_gpu}）"
        );
        let ps_ring = PagedSpec::new_with_quant(E, K, PagedQuant::AwqG32A8)
            .unwrap()
            .with_ring_slots(R)
            .with_prefill_share(CPU_N as f32 / (E - K) as f32, MAX_T);
        let b = routed_forward_paged_prepared(spec, &xt, &w_t, &ids_t, &ringl, &ps_ring);
        assert!(!b.is_poisoned(), "ring share 毒化: {:?}", b.err);
        let bb = eval_ops(b.step(), &mut gpu).await.expect("eval share");
        gpu.sync().await.unwrap();
        // 钉住 G 斜坡真的生效：cpu_flag 个数 = 非驻留专家数 − g_dyn
        let flg = ringl
            .ring
            .as_ref()
            .and_then(|r| r.cpu_flag.as_ref())
            .expect("ring.cpu_flag")
            .clone();
        let flb = eval_ops(flg.step(), &mut gpu).await.expect("eval flag");
        let mut fb = vec![0u8; E * 4];
        gpu.dtoh(&flb, &mut fb).await.unwrap();
        let n_cpu = fb
            .chunks_exact(4)
            .filter(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) != 0)
            .count();
        assert_eq!(
            n_cpu,
            (E - K) - g_dyn,
            "cpu_flag 个数不符（G 未按斜坡缩小）"
        );
        let mut got = vec![0u8; T * H * 2];
        gpu.dtoh(&bb, &mut got).await.unwrap();
        let (mut worst, mut max_ref) = (0.0f32, 0.0f32);
        let mut sum_sq = 0.0f64;
        let mut sum_ref = 0.0f64;
        let mut n = 0usize;
        let mut nz = 0usize;
        for (p, q) in want.chunks_exact(2).zip(got.chunks_exact(2)) {
            let (u, v) = (f(p), f(q));
            assert!(v.is_finite(), "share 输出非有限");
            if u.abs() > 1e-4 {
                nz += 1;
            }
            worst = worst.max((u - v).abs());
            max_ref = max_ref.max(u.abs());
            sum_sq += ((u - v) as f64).powi(2);
            sum_ref += (u as f64).powi(2);
            n += 1;
        }
        let rms = (sum_sq / n as f64).sqrt() as f32;
        let ref_rms = (sum_ref / n as f64).sqrt() as f32;
        eprintln!(
            "[prefill-share] g_dyn={g_dyn} T={T} E={E} K={K} R={R} cpu={CPU_N}: rms={rms:.4e}/{ref_rms:.3e} max|Δ|={worst:.4e}/{max_ref:.3e}"
        );
        assert!(nz > n / 4, "参考输出退化（nz={nz}/{n} 夹具失效）");
        assert!(
            rms <= 0.02 * ref_rms && worst <= 0.10 * max_ref,
            "CPU share 与全驻留误差过大：rms {rms:.4e}/{ref_rms:.3e} worst {worst:.4e}/{max_ref:.3e}"
        );
        assert_eq!(
            unsafe { *(req_h as *const u32) },
            1u32,
            "prefill 请求计数应为 1"
        );
        drop(rt_runtime);
    }

    /// 临时：static bridge 多行 verify（重复/交错专家）对拍 K=E 全驻留。
    #[tokio::test]
    async fn tmp_bridge_multirow_matches_full() {
        use crate::layers::qwen4::moe::cpu_bridge::CpuBridgeLayer;
        use crate::layers::qwen4::moe::cpu_bridge::CpuBridgeRuntime;
        use crate::layers::qwen4::moe::cpu_pool::{CpuExpertMath, CpuPool};
        use crate::layers::qwen4::moe::cpu_row_pool::ExpertTable;
        use owl_iface::contract::DeviceClient;
        if !testkit::gpu_enabled() {
            return;
        }
        const H: usize = 256;
        const I: usize = 256;
        const E: usize = 16;
        const K: usize = 8;
        const T: usize = 4;
        const TOPK: usize = 2;
        let mut gpu = testkit::gpu_client().await;
        let (parts, all) = awq_fixture(&mut gpu, E, E, I, H).await;
        let (_, mut brl) = awq_fixture(&mut gpu, E, K, I, H).await;
        let cpu_ptrs = AwqHostPtrs {
            gate: HostRegion {
                ptr: parts[0].as_ptr() as usize,
                bytes: parts[0].len(),
            },
            up: HostRegion {
                ptr: parts[1].as_ptr() as usize,
                bytes: parts[1].len(),
            },
            down: HostRegion {
                ptr: parts[2].as_ptr() as usize,
                bytes: parts[2].len(),
            },
            gate_scale: HostRegion {
                ptr: parts[3].as_ptr() as usize,
                bytes: parts[3].len(),
            },
            up_scale: HostRegion {
                ptr: parts[4].as_ptr() as usize,
                bytes: parts[4].len(),
            },
            down_scale: HostRegion {
                ptr: parts[5].as_ptr() as usize,
                bytes: parts[5].len(),
            },
            gate_zp: HostRegion {
                ptr: parts[6].as_ptr() as usize,
                bytes: parts[6].len(),
            },
            up_zp: HostRegion {
                ptr: parts[7].as_ptr() as usize,
                bytes: parts[7].len(),
            },
            down_zp: HostRegion {
                ptr: parts[8].as_ptr() as usize,
                bytes: parts[8].len(),
            },
            experts: E,
            hidden: H,
            intermediate: I,
        };
        let max_entries = 16 * TOPK;
        let (req_b, req_h) = gpu.host_alloc(4, "t.bm.req".to_string()).await.unwrap();
        let (done_b, done_h) = gpu.host_alloc(4, "t.bm.done".to_string()).await.unwrap();
        let (n_b, n_h) = gpu.host_alloc(4, "t.bm.n".to_string()).await.unwrap();
        let (err_b, err_h) = gpu.host_alloc(4, "t.bm.err".to_string()).await.unwrap();
        let (ok_b, ok_h) = gpu.host_alloc(4, "t.bm.ok".to_string()).await.unwrap();
        let (ex_b, ex_h) = gpu
            .host_alloc(max_entries * 4, "t.bm.ex".to_string())
            .await
            .unwrap();
        let (row_b, row_h) = gpu
            .host_alloc(max_entries * 4, "t.bm.row".to_string())
            .await
            .unwrap();
        let (w_b, w_h) = gpu
            .host_alloc(max_entries * 4, "t.bm.w".to_string())
            .await
            .unwrap();
        let (x_b, x_h) = gpu
            .host_alloc(16 * H * 4, "t.bm.x".to_string())
            .await
            .unwrap();
        let (p_b, p_h) = gpu
            .host_alloc(max_entries * H * 4, "t.bm.p".to_string())
            .await
            .unwrap();
        for (a, n) in [
            (req_h, 4),
            (done_h, 4),
            (n_h, 4),
            (err_h, 4),
            (ok_h, 4),
            (ex_h, max_entries * 4),
            (row_h, max_entries * 4),
            (w_h, max_entries * 4),
            (x_h, 16 * H * 4),
            (p_h, max_entries * H * 4),
        ] {
            unsafe { std::ptr::write_bytes(a as *mut u8, 0, n) };
        }
        let row_dev_b = gpu.alloc(Dtype::U32, max_entries, "t.bm.row_dev").await.unwrap();
        let weight_dev_b = gpu.alloc(Dtype::F32, max_entries, "t.bm.weight_dev").await.unwrap();
        let bridge = std::sync::Arc::new(CpuBridgeLayer {
            layer: 0,
            gpu_experts: K,
            hidden: H,
            top_k: TOPK,
            max_entries,
            max_t: 16,
            max_cpu: 0,
            ptrs: cpu_ptrs,
            expert_desc: ExpertTable::build(&cpu_ptrs).expect("expert table"),
            req: TensorOps::of_block(req_b.id, Dtype::U32, vec![1]),
            done: TensorOps::of_block(done_b.id, Dtype::U32, vec![1]),
            n: TensorOps::of_block(n_b.id, Dtype::U32, vec![1]),
            err: TensorOps::of_block(err_b.id, Dtype::U32, vec![1]),
            ok: TensorOps::of_block(ok_b.id, Dtype::U32, vec![1]),
            expert: TensorOps::of_block(ex_b.id, Dtype::U32, vec![max_entries]),
            row: TensorOps::of_block(row_b.id, Dtype::U32, vec![max_entries]),
            weight: TensorOps::of_block(w_b.id, Dtype::F32, vec![max_entries]),
            row_dev: TensorOps::of_block(row_dev_b.id, Dtype::U32, vec![max_entries]),
            weight_dev: TensorOps::of_block(weight_dev_b.id, Dtype::F32, vec![max_entries]),
            x: TensorOps::of_block(x_b.id, Dtype::F32, vec![16, H]),
            parts: TensorOps::of_block(p_b.id, Dtype::F32, vec![max_entries, H]),
            host_req: req_h as usize,
            host_done: done_h as usize,
            host_n: n_h as usize,
            host_err: err_h as usize,
            host_expert: ex_h as usize,
            host_row: row_h as usize,
            host_weight: w_h as usize,
            host_x: x_h as usize,
            host_parts: p_h as usize,
            stat_n: std::sync::atomic::AtomicU64::new(0),
            stat_ns: std::sync::atomic::AtomicU64::new(0),
            stat_max_ns: std::sync::atomic::AtomicU64::new(0),
            stat_entries: std::sync::atomic::AtomicU64::new(0),
            stat_entries_t1: std::sync::atomic::AtomicU64::new(0),
            stat_distinct: std::sync::atomic::AtomicU64::new(0),
            stat_n_t1: std::sync::atomic::AtomicU64::new(0),
            stat_entries_tn: std::sync::atomic::AtomicU64::new(0),
            stat_n_tn: std::sync::atomic::AtomicU64::new(0),
            host_scratch: std::sync::Mutex::new(Default::default()),
            stat_meta_ns: std::sync::atomic::AtomicU64::new(0),
            stat_xcopy_ns: std::sync::atomic::AtomicU64::new(0),
            stat_xq_ns: std::sync::atomic::AtomicU64::new(0),
            stat_works_ns: std::sync::atomic::AtomicU64::new(0),
            stat_qa_ns: std::sync::atomic::AtomicU64::new(0),
            stat_mk0_ns: std::sync::atomic::AtomicU64::new(0),
            stat_p0_ns: std::sync::atomic::AtomicU64::new(0),
            stat_mk1_ns: std::sync::atomic::AtomicU64::new(0),
            stat_p1_ns: std::sync::atomic::AtomicU64::new(0),
            stat_parts_ns: std::sync::atomic::AtomicU64::new(0),
            prefill: None,
        });
        let pool = std::sync::Arc::new(CpuPool::new_with_math(4, CpuExpertMath::I8).expect("pool"));
        let rt_runtime =
            CpuBridgeRuntime::start(pool, vec![std::sync::Arc::clone(&bridge)]).expect("rt");
        brl.cpu_bridge = Some(std::sync::Arc::clone(&bridge));
        let spec = MoeSpec::new(H, E, TOPK, I, 256, true).unwrap();
        // 4 tokens: [0,8],[1,9],[0,8],[1,9] => CPU pick [8,9,8,9] interleaved
        let ids_v = vec![0.0f32, 8.0, 1.0, 9.0, 0.0, 8.0, 1.0, 9.0];
        let w_v = vec![0.5f32; 8];
        let x: Vec<f32> = (0..T * H)
            .map(|i| ((i as f32 + 3.0) * 0.017).cos() * 0.5)
            .collect();
        let xt = TensorOps::from_host(Dtype::F16, vec![T, H], &h16(&x));
        let ids_t = TensorOps::from_host(Dtype::F32, vec![8], &f32b(&ids_v));
        let w_t = TensorOps::from_host(Dtype::F32, vec![8], &f32b(&w_v));
        let ps_all = PagedSpec::new_with_quant(E, E, PagedQuant::AwqG32A8).unwrap();
        let ps_br = PagedSpec::new_with_quant(E, K, PagedQuant::AwqG32A8)
            .unwrap()
            .with_evict(EvictPolicy::Static)
            .with_cpu_share(true);
        let a = routed_forward_paged_prepared(spec, &xt, &w_t, &ids_t, &all, &ps_all);
        let b = routed_forward_paged_prepared(spec, &xt, &w_t, &ids_t, &brl, &ps_br);
        assert!(!a.is_poisoned(), "all: {:?}", a.err);
        assert!(!b.is_poisoned(), "br: {:?}", b.err);
        let ab = eval_ops(a.step(), &mut gpu).await.expect("eval all");
        let bb = eval_ops(b.step(), &mut gpu).await.expect("eval br");
        gpu.sync().await.unwrap();
        let mut want = vec![0u8; T * H * 2];
        let mut got = vec![0u8; T * H * 2];
        gpu.dtoh(&ab, &mut want).await.unwrap();
        gpu.dtoh(&bb, &mut got).await.unwrap();
        let f = |p: &[u8]| half::f16::from_le_bytes([p[0], p[1]]).to_f32();
        let (mut worst, mut max_ref, mut sum_sq, mut sum_ref) = (0.0f32, 0.0f32, 0.0f64, 0.0f64);
        let mut n = 0usize;
        for (p, q) in want.chunks_exact(2).zip(got.chunks_exact(2)) {
            let (u, v) = (f(p), f(q));
            assert!(v.is_finite(), "bridge 输出非有限");
            worst = worst.max((u - v).abs());
            max_ref = max_ref.max(u.abs());
            sum_sq += ((u - v) as f64).powi(2);
            sum_ref += (u as f64).powi(2);
            n += 1;
        }
        let rms = (sum_sq / n as f64).sqrt() as f32;
        let ref_rms = (sum_ref / n as f64).sqrt() as f32;
        let fv = |v: &[u8]| {
            v.chunks_exact(2)
                .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect::<Vec<_>>()
        };
        let wv = fv(&want);
        let gv = fv(&got);
        eprintln!("[tmp-bridge] rms={rms:.4e}/{ref_rms:.3e} max={worst:.4e}/{max_ref:.3e} want0..8={:?} got0..8={:?}", &wv[..8], &gv[..8]);
        eprintln!(
            "[tmp-bridge] host_n={} req={} done={} h_ex={:?}",
            unsafe { *(n_h as *const u32) },
            unsafe { *(req_h as *const u32) },
            unsafe { *(done_h as *const u32) },
            (0..8)
                .map(|i| unsafe { *(ex_h as *const u32).add(i) })
                .collect::<Vec<_>>()
        );
        assert!(
            rms <= 0.02 * ref_rms && worst <= 0.10 * max_ref,
            "bridge 多行误差过大"
        );
        drop(rt_runtime);
    }
}

#[cfg(test)]
mod dispatch_tests {
    use super::*;

    /// Qwen4-35B-A3B 的构造期事实：E=256/K=8/H=2048/I=512、AWQ g32、K=E 全驻留。
    /// 分派必须自动落到：m1=GEMV、m2..16=fused-gsrc、m>16=separate/grouped。
    #[test]
    fn qwen4_awq_dispatch_is_automatic() {
        let spec = MoeSpec::new(2048, 256, 8, 512, 512, true).unwrap();
        let paged = PagedSpec::new_awq(256, 256).unwrap();
        let d = MoeDispatch::for_model(&spec, &paged);
        assert!(d.use_src_row, "AWQ 必须启用 src_row");
        assert_eq!(d.gate_up(1), GateUpArm::Gemv);
        assert_eq!(d.gate_up(5), GateUpArm::FusedGsrc);
        assert_eq!(d.gate_up(1024), GateUpArm::Separate);
        assert_eq!(d.down(1), DownArm::Gemv);
        assert_eq!(d.down(5), DownArm::Gemm);
        assert_eq!(d.down(1024), DownArm::Grouped);
    }

    /// **窗口档只接 K=E**（2026-12-17 复核）：单/多波分支的 `combine` 会读
    /// `id=−1` 条目的未初始化 disp pos ⇒ 消费者级门必须响亮拒。
    #[test]
    fn windowed_paged_requires_all_resident() {
        let spec = MoeSpec::new(2048, 8, 2, 512, 512, true)
            .unwrap()
            .with_expert_window(0, 4)
            .unwrap();
        let all = PagedSpec::new_awq(4, 4).unwrap();
        assert!(check_windowed_all_resident(&spec, &all).is_ok());
        let paged = PagedSpec::new_awq(4, 2).unwrap();
        let err = check_windowed_all_resident(&spec, &paged).expect_err("K<E 窗口档必须拒");
        assert!(err.contains("K=E"), "{err}");
        // 非窗口档：K<E 正常（搬页档的合法形态）
        let full = MoeSpec::new(2048, 8, 2, 512, 512, true).unwrap();
        assert!(check_windowed_all_resident(&full, &paged).is_ok());
    }

    /// **GGUF 档的构造期律**（2026-12-13）：只接 K=E；分派表不掺 AWQ 融合；
    /// 声明面 `routed_forward_paged` 不毒化且形状正确。
    #[test]
    fn gguf_paged_is_all_resident_and_declares_cleanly() {
        use crate::formats::gguf::GgmlTy;
        let tys = GgufExpertTys {
            gate: GgmlTy::Iq4Xs,
            up: GgmlTy::Iq4Xs,
            down: GgmlTy::Q4K,
        };
        // K=E ⇒ 可建；K<E ⇒ 构造期响亮拒（搬页核未移植）
        assert!(PagedSpec::new_with_quant(8, 8, PagedQuant::Gguf(tys)).is_ok());
        let err = PagedSpec::new_with_quant(8, 2, PagedQuant::Gguf(tys))
            .expect_err("K<E 必须拒");
        assert!(err.contains("K=E"), "{err}");
        // 分派表：一律 Separate/Grouped、不启用 src_row（日志/断言面）
        let spec = MoeSpec::new(2048, 8, 2, 512, 512, true).unwrap();
        let paged = PagedSpec::new_with_quant(8, 8, PagedQuant::Gguf(tys)).unwrap();
        let d = MoeDispatch::for_model(&spec, &paged);
        assert!(!d.use_src_row);
        assert_eq!(d.gate_up(5), GateUpArm::Separate);
        assert_eq!(d.down(1024), DownArm::Grouped);

        // 声明面：全驻留 Gguf 档的 routed_forward_paged 应干净（不毒化）
        let (h, i, e) = (2048usize, 512usize, 8usize);
        let rb = |ty: GgmlTy, k: usize, rows: usize| {
            let (be, bb) = ty.block();
            (rows * (k / be * bb), k / be * bb)
        };
        let (g_elems, g_rb) = rb(tys.gate, h, i);
        let (u_elems, u_rb) = rb(tys.up, h, i);
        let (dn_elems, d_rb) = rb(tys.down, i, h);
        let bank = GgufBankTensors {
            gate: TensorOps::zeros(Dtype::U8, vec![g_elems, g_rb]),
            up: TensorOps::zeros(Dtype::U8, vec![u_elems, u_rb]),
            down: TensorOps::zeros(Dtype::U8, vec![dn_elems, d_rb]),
        };
        let state = PagedState {
            res_slot: TensorOps::zeros(Dtype::U32, vec![e]),
            res_expert: TensorOps::zeros(Dtype::U32, vec![e]),
            lastuse: TensorOps::zeros(Dtype::U32, vec![e]),
            step: TensorOps::zeros(Dtype::U32, vec![1]),
            waves: TensorOps::zeros(Dtype::U32, vec![e]),
            step_slot: TensorOps::zeros(Dtype::U32, vec![e]),
            plan: TensorOps::zeros(Dtype::U32, vec![2 * e]),
            plan_count: TensorOps::zeros(Dtype::U32, vec![1]),
            hits: TensorOps::zeros(Dtype::U32, vec![e]),
            page: TensorOps::zeros(Dtype::U32, vec![e]),
            stat: PagedStat {
                tensor: TensorOps::zeros(Dtype::U32, vec![PagedStat::host_words(e)]),
                dev: None,
                host: 0,
                experts: e,
            },
        };
        let layer = PagedExpertLayer {
            host: PagedHost::Gguf(GgufHostBank {
                gate: bank.gate.clone(),
                up: bank.up.clone(),
                down: bank.down.clone(),
            }),
            slot: PagedSlot::Gguf(bank),
            state,
            ring: None,
            cpu_bridge: None,
            cpu_share: None,
        };
        let t = 3usize;
        let xs = TensorOps::zeros(Dtype::F16, vec![t, h]);
        let router = TensorOps::zeros(Dtype::F32, vec![e, h]);
        let y = routed_forward_paged(spec, &xs, &router, &layer, &paged);
        assert!(!y.is_poisoned(), "GGUF 全驻留声明面毒化: {:?}", y.err);
        assert_eq!(y.shape(), [t, h], "输出形状");
    }

    #[test]
    fn fp8_never_selects_w4a16_fused() {
        let spec = MoeSpec::new(2048, 256, 8, 512, 512, true).unwrap();
        let paged = PagedSpec::new(256, 256).unwrap();
        let d = MoeDispatch::for_model(&spec, &paged);
        assert!(!d.use_src_row);
        assert_eq!(d.gate_up(5), GateUpArm::Separate);
        assert_eq!(d.gate_up(1024), GateUpArm::Separate);
    }
}

#[cfg(test)]
mod adaptive_select_tests {
    use super::*;

    #[test]
    fn picks_hottest_missing_against_coldest_resident() {
        let heat = [10.0, 9.0, 1.0, 0.5];
        let res_expert = [0u32, 2];
        let lastuse = [5u32, 1];
        let s = select_swaps(&heat, &res_expert, &lastuse, &[], 1, 0, 0, 1, 0.5);
        assert_eq!(s.len(), 1);
        assert_eq!(s[0].hot, 1);
        assert_eq!(s[0].cold, 2);
        assert_eq!(s[0].slot, 1);
    }

    #[test]
    fn min_gain_suppresses_thrash() {
        let heat = [2.0, 2.0];
        let res_expert = [0u32];
        let lastuse = [1u32];
        assert!(select_swaps(&heat, &res_expert, &lastuse, &[], 1, 0, 0, 4, 1.5).is_empty());
    }

    #[test]
    fn deterministic_and_capped() {
        let heat = [1.0, 9.0, 8.0, 7.0, 0.0];
        let res_expert = [0u32, 4];
        let lastuse = [7u32, 0];
        let s = select_swaps(&heat, &res_expert, &lastuse, &[], 1, 0, 0, 1, 0.0);
        assert_eq!(s.len(), 1);
        assert_eq!((s[0].hot, s[0].cold, s[0].slot), (1, 4, 1));
    }

    /// **冷启动状态机收敛**：初始 placement 0..K，目标热集 64 个；
    /// 每拍 ≤swaps 个，多拍后必须收敛到目标热集且稳态 0 swap。
    #[test]
    fn cold_start_adaptive_converges_and_steadies() {
        let (e, k) = (256usize, 64usize);
        let mut heat = vec![1.0f32; e];
        let hot: Vec<usize> = (0..k).map(|i| (i * 73 + 19) % e).collect();
        for (rank, &x) in hot.iter().enumerate() {
            heat[x] = 1000.0 - rank as f32;
        }
        let mut res_expert: Vec<u32> = (0..k as u32).collect();
        let lastuse = vec![1u32; k];
        let last_move = vec![0u32; e];
        let mut round = 100u32;
        let mut swaps = 0usize;
        for _ in 0..40 {
            let sws = select_swaps(&heat, &res_expert, &lastuse, &last_move,
                                   round, 0, 0, 8, 1.5);
            if sws.is_empty() { break; }
            for sw in &sws {
                res_expert[sw.slot as usize] = sw.hot;
            }
            swaps += sws.len();
            round += 2;
        }
        let have: std::collections::HashSet<u32> = res_expert.iter().copied().collect();
        for &x in &hot { assert!(have.contains(&(x as u32)), "热专家 {x} 未换入"); }
        assert!(swaps <= 64 * 3, "冷启动换槽过多: {swaps}");
        let again = select_swaps(&heat, &res_expert, &lastuse, &last_move,
                                 round, 0, 0, 8, 1.5);
        assert!(again.is_empty(), "收敛后仍抖动: {again:?}");
    }

    #[test]
    fn topk_resident_is_steady_zero_swaps() {
        let heat = [1.0, 2.0, 10.0, 9.0];
        let res_expert = [2u32, 3];
        let lastuse = [1u32, 2];
        assert!(select_swaps(&heat, &res_expert, &lastuse, &[], 100, 0, 0, 4, 0.5).is_empty());
    }
}

#[cfg(test)]
mod cpu_sync_tests {
    use super::*;
    use crate::testkit;

    /// **graph 内 wait-flag 门**：CPU 写 host-mapped flag，捕获图里的自旋核被唤醒。
    /// 这条通过 = CPU 协同不需要 host-op、不需要关图。
    #[tokio::test]
    async fn wait_flag_graph_capture_wakes() {
        use owl_iface::contract::DeviceClient;
        if !testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        let mut gpu = testkit::gpu_client().await;
        let (flag_b, addr) = gpu
            .host_alloc(4, "test.wait.flag".to_string())
            .await
            .unwrap();
        unsafe { *(addr as *mut u32) = 0 };
        let flag = TensorOps::of_block(flag_b.id, Dtype::U32, vec![1]);
        let wait = wait_flag(&flag, 1, 100_000_000);

        gpu.graph_begin().await.unwrap();
        let done = crate::interpreters::eval_ops(wait.step(), &mut gpu)
            .await
            .unwrap();
        let gid = gpu.graph_end().await.unwrap();

        let h = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(20));
            unsafe { *(addr as *mut u32) = 1 };
        });
        gpu.graph_launch(gid).await.unwrap();
        gpu.sync().await.unwrap();
        h.join().unwrap();

        let mut b = [0u8; 4];
        gpu.dtoh(&done, &mut b).await.unwrap();
        assert_eq!(u32::from_le_bytes(b), 1, "wait-flag 未被 CPU 唤醒");
        gpu.graph_destroy(gid).await.unwrap();
    }
}
