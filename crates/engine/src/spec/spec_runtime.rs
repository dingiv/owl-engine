//! spec(投机解码)运行域(2026-10-14 拆分自 running.rs:Engine
//! 万能结构体按状态域拆解 —— 本模块收编**引擎级 spec 状态**:模式/深度/
//! 草稿器/统计/诊断门/B4 分母保鲜)。
//!
//! 生命周期注记:turn 域 spec 状态(TurnSpecState,七件套)随
//! ActiveTurn 生死,住 [`crate::turn`];本模块的字段是**跨 turn 引擎级**
//! 的(草稿器装载一次、统计全程累计、B4 分母跨 turn 保鲜)—— 两层
//! 不许混居,历史教训见 ActiveTurn::spec 头注(跨 turn 残留 = GDN 污染)。

use std::sync::Arc;

use owl_iface::contract::DeviceClient;
use owl_models::layers::rope::Rope;
use owl_shared::config::SpecDraft;

use crate::Result;
use owl_iface::contract::ModelError;

use crate::exec::mtp_ring::MtpRingPlan;
use crate::exec::mtp_window::MtpWindowCfg;

/// E5-M2b:spec 模式三态(C7 回退挂钩)。裁决在 boot:
/// depth>0 且检查点有 mtp.* → Mtp;dumb 诊断位 → Dumb(哑草稿 =
/// anchor 重复);否则 Off(无草稿器不白发 verify 税)。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum SpecMode {
    Off,
    Dumb,
    Mtp,
    /// DFlash2 码本选择器草稿(E5-DF;dflash2_dir)
    DFlash2,
}

/// 草稿器枚举(E5-DF;MTP 链式 / DFlash2 噪声块式双族)。
///
/// **只允许本模块与 [`DraftHead`] 的实现匹配它**;全仓其它位置一律走
/// trait 方法(族 = 数据 `family()`,族专面 = 显式下探 `as_dflash2()/as_mtp()`)。
#[derive(Clone)]
pub(crate) enum Drafter {
    Mtp(Arc<owl_models::layers::qwen35::mtp::MtpPredictor>),
    /// **Qwen4 内建 MTP**（`blk.40.nextn.*`，2026-12-13 W20）：草稿头住在主
    /// 模型里（`Qwen4Model.mtp`），本变体只持 `Arc<dyn CausalModel>` + 位数事实。
    Qwen4Mtp(Arc<crate::draft::qwen4_mtp::Qwen4MtpDrafter>),
    DFlash2(Arc<owl_models::layers::dflash2::DFlash2Draft>),
}

/// **草稿头族的共同面**(2026-11-04 clean-code)。
///
/// 为什么是「trait = 族/下探」而不是 `Box<dyn DraftHead>` 把 propose/verify
/// 也虚化:**两族的差异是结构性的,不是可互换行为** —— MTP 走链式 block
/// (m+1 步自回归 + 链池),DFlash2 走噪声块 + 码本选择器 + 环窗口 + taps,
/// 图拓扑、KV 布局、propose 签名都不同。把它们的**行为**硬塞进一个 dyn 接口,
/// 只会把编译期 match 换成运行期 downcast,**分支一个不减**。
///
/// 真正共享的是**族判定 + 深度/几何/窗口这些事实**:这些方法把"是哪个族"
/// 收敛到唯一一处 `match`(本文件),调用点不再出现 `Drafter::` 模式匹配;
/// 族专面的调用必须在 `as_*()` 之后进行(拿不到 = 该族不适用,提前返回)。
pub(crate) trait DraftHead {
    /// 族(数据;不是 `Drafter` 变体本身)
    fn family(&self) -> SpecMode;
    /// 族专面:DFlash2(选择器/环窗口/taps 全在这上面)
    fn as_dflash2(&self) -> Option<&owl_models::layers::dflash2::DFlash2Draft> {
        None
    }
    /// 族专面:DFlash2 的 Arc(propose 图闭包共享所有权用)
    fn dflash2_arc(&self) -> Option<Arc<owl_models::layers::dflash2::DFlash2Draft>> {
        None
    }
    /// 族专面:MTP 链式草稿头
    fn as_mtp(&self) -> Option<&owl_models::layers::qwen35::mtp::MtpPredictor> {
        None
    }
    /// MTP 的 Arc(图闭包共享所有权用)
    fn mtp_arc(&self) -> Option<Arc<owl_models::layers::qwen35::mtp::MtpPredictor>> {
        None
    }
    /// 族专面:**Qwen4 内建 MTP**（`blk.40.nextn.*`；与 27B 的 `MtpPredictor`
    /// 结构不同 ：4-stream HC + QSA + paged MoE）
    fn as_qwen4_mtp(&self) -> Option<&crate::draft::qwen4_mtp::Qwen4MtpDrafter> {
        None
    }
    fn qwen4_mtp_arc(&self) -> Option<Arc<crate::draft::qwen4_mtp::Qwen4MtpDrafter>> {
        None
    }
}

impl DraftHead for Drafter {
    /// **全仓唯一的族匹配**。
    fn family(&self) -> SpecMode {
        match self {
            Drafter::Mtp(_) | Drafter::Qwen4Mtp(_) => SpecMode::Mtp,
            Drafter::DFlash2(_) => SpecMode::DFlash2,
        }
    }
    fn as_dflash2(&self) -> Option<&owl_models::layers::dflash2::DFlash2Draft> {
        match self {
            Drafter::DFlash2(d) => Some(d),
            Drafter::Mtp(_) | Drafter::Qwen4Mtp(_) => None,
        }
    }
    fn dflash2_arc(&self) -> Option<Arc<owl_models::layers::dflash2::DFlash2Draft>> {
        match self {
            Drafter::DFlash2(d) => Some(Arc::clone(d)),
            Drafter::Mtp(_) | Drafter::Qwen4Mtp(_) => None,
        }
    }
    fn as_mtp(&self) -> Option<&owl_models::layers::qwen35::mtp::MtpPredictor> {
        match self {
            Drafter::Mtp(m) => Some(m),
            Drafter::Qwen4Mtp(_) | Drafter::DFlash2(_) => None,
        }
    }
    fn mtp_arc(&self) -> Option<Arc<owl_models::layers::qwen35::mtp::MtpPredictor>> {
        match self {
            Drafter::Mtp(m) => Some(Arc::clone(m)),
            Drafter::Qwen4Mtp(_) | Drafter::DFlash2(_) => None,
        }
    }
    fn as_qwen4_mtp(&self) -> Option<&crate::draft::qwen4_mtp::Qwen4MtpDrafter> {
        match self {
            Drafter::Qwen4Mtp(m) => Some(m),
            Drafter::Mtp(_) | Drafter::DFlash2(_) => None,
        }
    }
    fn qwen4_mtp_arc(&self) -> Option<Arc<crate::draft::qwen4_mtp::Qwen4MtpDrafter>> {
        match self {
            Drafter::Qwen4Mtp(m) => Some(Arc::clone(m)),
            Drafter::Mtp(_) | Drafter::DFlash2(_) => None,
        }
    }
}

/// spec 接受账(轮级;恒等门/接受率观测面)
#[derive(Default, Debug, Clone, Copy)]
pub(crate) struct SpecStats {
    pub rounds: usize,
    pub sum_m: usize,
    pub full: usize,
    pub partial: usize,
    pub zero: usize,
}

/// 引擎级 spec 运行态(组合叶;Engine 持有)。字段全
/// pub(crate) 供 exec 热路径直读,复合逻辑做成方法。
pub(crate) struct SpecRuntime {
    /// E5-M2:投机轮深(0 = 关;>0 = 每轮草稿数,调度发 SpecRound)
    pub depth: usize,
    /// E5-M2b:spec 模式三态(诊断面)
    #[allow(dead_code)] // 诊断面字段(写入后当前无读者;boot 裁决记录)
    pub mode: SpecMode,
    /// 草稿头(Mtp/DFlash2;embed/lm_head 共享 target 不持有;Arc =
    /// propose 图闭包共享)
    pub drafter: Option<Drafter>,
    /// DFlash2 草稿 rope(θ 1e7;DFlash2 模式 Some)
    pub draft_rope: Option<Arc<Rope>>,
    /// DFlash2 target taps 数(dflash 模式 = 5;其余 0)
    pub dflash_tap_count: usize,
    /// **DFlash2 taps 的 target 层号(0-based,升序)** —— 单一事实源:
    /// HF 草稿 = 家族常量 `[5,19,33,47,61]`;GGUF 草稿 = `dflash.target_layers - 1`
    /// (GGUF 侧是 1-based)。**禁止在调用点写死**:错一层 = AL 静默塌陷。
    /// 无 spec / 非 DFlash2 ⇒ 空。
    pub dflash_tap_ids: std::sync::Arc<Vec<usize>>,
    /// 噪声块 mask token(GGUF 草稿可能未导出 → 家族兜底,见 DraftSpec)
    pub dflash_mask_token: u32,
    /// **草稿池几何**(层数, hkv, hd;**分片后**;P2.1-b)—— 池分配/预算的单源。
    /// `None` = 非 DFlash2 档(池不分配)
    pub draft_geom: Option<(usize, usize, usize)>,
    /// **草稿环窗口**(token;DFlash2 = 检查点 sliding_window / 配置覆盖)。
    /// 0 = 非 DFlash2。⚠️ 当前 main 的 NC ring 固定 2048（K15 前），
    /// 本字段保留给后续可配窗口；不要在热路径依赖它。
    #[allow(dead_code)]
    pub draft_window: usize,
    /// **草稿算子环境**(2026-10-19):池面之外的另一半几何事实 ——
    /// `head_dim`/`grp` 取**草稿自己的**(DFlash2 = 128 / hq÷hkv),其余字段
    /// (硬件档/池量化/分派旋钮)与引擎 env 同源。
    ///
    /// **为什么单列**:草稿与主模型共用同一个 face ⇒ `face.op_env()` 只有
    /// 目标几何(hd=256);草稿的 `attn.naive_nc`(hd=**128**)若按目标几何解析,
    /// F16 变体在几何门响亮拒,BF16 变体的 ShapeFamily 曾过宽 ⇒ **静默按错几何**
    /// (2026-10-10 悬案的真因)。MTP/无草稿档 = 引擎 env(同一份)。
    pub draft_env: owl_models::env::EnvProvider,
    /// 草稿**权重/激活/池**的 dtype(单源 `qwen35::draft_exec_dt` = 恒 BF16;
    /// F16 路在 propose 残差流上溢出 —— 定谳见该函数注)
    pub draft_dt: owl_models::contract::Dtype,
    /// MTP 草稿注意力窗口(0 = full;仅 MTP 有消费者)
    pub mtp_window: MtpWindowCfg,
    /// MTP 草稿 KV 物理环(T5;None = 线性分配)
    pub mtp_ring: Option<MtpRingPlan>,
    /// 草稿链内容寻址复用（`[spec] mtp_chain_reuse`；false = 每会话重建整条链）
    pub mtp_chain_reuse: bool,
    /// 自适应 depth（MTP / DFlash2；`depth` = 上限，`depth_min` = 下限）。
    ///
    /// 两个消费面：①位置门（`depth_for_pos`，长 ctx 回 `depth_min`）；
    /// ②接受账阶梯（`exec::spec::depth_ladder_step`，AL 够不着 `adaptive_min_tpr`
    /// 就降、浅档吃满饱和就升）。DFlash2 只吃 ②：它的 `verify`/`fold` 图按
    /// `depth_candidates` 各捕一套，而 `propose` 的行宽恒等于 `spec.depth + 1`
    /// （`with_block_size(depth + 1)`，与 active depth 无关）⇒ 切档只换 verify/fold
    /// 的宽度，propose 图族不用多捕。
    pub adaptive_depth: bool,
    pub depth_min: usize,
    pub depth_switch_ctx: usize,
    /// **拉宽顶档**（长窗口；0 = 关）。拉宽发生在轮内 ⇒ 容量按 `depth_peak` 算。
    pub depth_max: usize,
    /// T1b 滚动降档门（tokens/round；仅 adaptive 生效）
    pub adaptive_min_tpr: f32,
    /// DFlash2 lookup-augmented drafting（LABD；仅 DFlash2）
    pub lookup: bool,
    pub lookup_nmin: usize,
    pub lookup_nmax: usize,
    pub lookup_nstrong: usize,
    pub lookup_agree: usize,
    /// 拉宽（跳顶档）门槛；0 = 旧语义（需 `match_len >= depth_max`）
    pub lookup_widen_min: usize,
    /// **强后缀接管草稿头**（二选一档）：命中时跳过 DFlash2 收割面。
    pub lookup_skip_propose: bool,
    /// DFlash2 选择器 walk 策略（AL 消融量具；缺省 conditional）
    pub dflash_walk: owl_shared::config::DflashWalk,
    /// **草稿 q 的 logit 缩放**（引擎常数 `DRAFT_Q_ALPHA`;1.0 = 原律）。
    /// 选择器边分过自信 ⇒ 乘 α 把 q 摊开,让拒绝采样拿到 `Σ min(p,q) > p(argmax)`。
    pub q_alpha: f32,
    /// **草稿 q 的均匀地板**（引擎常数 `DRAFT_Q_FLOOR`;0 = 不加）。
    pub q_floor: f32,
    /// **是否启用 host 侧草稿 q**（引擎常数 `DRAFT_Q_HOST`;固定 true）。
    pub q_host: bool,
    /// **[标定] q dump 路径**（`[probes] q_dump`;空 = 关）。
    pub q_dump: String,
    /// spec 接受账(M2b 恒等门覆盖断言:三路 m 分布 + 账目闭合)
    pub stats: SpecStats,
    /// taps/memory 探针落盘一次性门(OWL_DFLASH_PROBE;AL=0 排查)
    /// **批 verify 已被防呆门否决**（2026-11-25）：一旦实测两行组 taps 量级失衡，
    /// 本进程内永久放弃双 turn 合批（调度门据此不再发 `BatchSpec`）。
    /// 理由：缺陷是**结构性**的（第二行组残差污染），重试只会每轮多付一次 verify。
    pub batch_verify_disabled: bool,
    /// **批 verify 防呆门的节流计数**（2026-11-28）：门是 D2H 读 64×rows 个
    /// float（0.28ms/轮）。缺陷是结构性的 ⇒ 首轮 + 每 4 轮抽检即可，无需每轮。
    pub batch_gate_tick: u32,
    /// **强制 eager fold**（fold 路径恒等门用；运行期可翻，便于单 boot A/B）。
    pub force_eager_fold: bool,
    /// **双 turn 合批 spec 是否可用**（运行期；初值 = 编译期 `M2_BATCH_VERIFY`）。
    /// 单 boot A/B 让门能在一个进程里跑「合批开/关」四臂，不必重编。
    pub batch_spec_enabled: bool,
    pub mem_dumped: bool,
    /// concat 父块落盘一次性门(同上)
    pub mem_dumped2: bool,
    /// propose hidden 落盘一次性门(同上)
    pub hid_dumped: bool,
    /// B4 判据跨 turn 保鲜(2026-10-14):裸步成本 EWMA(ms)+ 其采样
    /// ctx。**为什么必须跨 turn**:TurnSpecState 随 turn 销毁 ⇒ 每 turn
    /// 起步分母 = 0 ⇒ 首个窗口只能用保守兜底线(2.5),在"真线 1.4 而
    /// AL≈2"的域会误降级并抖动。带 ctx 保鲜后,同档续聊直接沿用真线。
    pub carry_ms: f32,
    /// B4 保鲜 ctx(pos;涨过 25% 即作废,换档后旧采样失真)
    pub carry_ctx: usize,
    /// **请求关掉截断的一次性提示**(C3;每进程/rank 一次)
    ///
    /// 请求 `top_k >= 候选数(16..32) && top_p >= 1.0` 时,spec 的目标分布仍
    /// 只能在设备 top-32 候选上成形,而裸 decode 走整词表 ⇒ 两条路"口径不同"
    /// (只影响极端尾部质量)。这是一条**已知口径差**,用一次性 WARN 让它可见,
    /// 而不是靠人回忆。
    pub q_cfg_warned: bool,
    /// **最近一轮 spec 的全程耗时（ms）** —— 决策点用的轮成本口径。
    ///
    /// 为什么不能就地量：降级判决发生在 accept 之后、轮尾（fold / 边界快照 /
    /// ⑦ propose）之前 ⇒ 就地量会**系统性少算 ~6 ms**（实测 22.3 vs 28.3），
    /// 于是盈亏线偏低（22/19=1.16 被下限夹到 1.35，真值 28.3/19=1.49）⇒
    /// 引擎以为投机比实际便宜 ⇒ 该降级时迟迟不降（创作档 65% 的轮白亏）。
    /// 引擎级保鲜（跨 turn 不清零），轮尾写、下一轮决策点读（差一轮,无妨）。
    pub(crate) last_round_ms: f32,
    /// **上一轮 propose 未被收割**（suffix 接管草稿时置位）。
    pub propose_unharvested: bool,
    /// **走格消融臂自检失败的一次性告警位**（`dflash_walk != conditional`）：
    /// host 条件走格与设备 `sel` 对不上 ⇒ 该臂 AL 不可归因，只嚷一次。
    pub walk_warned: bool,
    /// **本步发射的草稿步长**（Qwen4 MTP 图档；0 = 无待收割）。
    /// 发射置 t、读回清 0 —— 一次发射一次收割，防重复 launch 写花 KV。
    pub qwen4_mtp_pending: usize,
    /// **Qwen4 MTP 的 `h` 出口宽度**（`hc*hidden`；0 = 本档不是 Qwen4 MTP）。
    ///
    /// 为什么要这一个数就够：Qwen4 的 MTP 头住在**主模型里**（`Qwen4Model.mtp`，
    /// GGUF 自带 `blk.40.nextn.*`），草稿面不另装检查点 ⇒ 引擎需要的只有
    /// 「图要开 `mtp_h` 输出槽、宽多少」这一个事实；其余几何/权重都在模型侧。
    pub qwen4_mtp_h: usize,
    /// **GGUF MTP 草稿的头子集档**（`[spec] mtp_draft_vocab`；缺省 `auto`）。
    pub mtp_draft_vocab: owl_shared::config::MtpDraftVocab,
    /// **草稿打分头的前缀行数上限**（`[spec] mtp_head_rows`；0 = 全表）。
    ///
    /// 唯一消费者 = 草稿步的打分头（`draft::qwen4_mtp::draft_head_logits`）：
    /// 图档与 eager 路都从这一个事实取值（同一处判据，不设第二套规范）。
    pub mtp_head_rows: usize,
}

impl SpecRuntime {
    /// 本档是不是 **Qwen4 内建 MTP**（`true` ⇒ 草稿器 = `Drafter::Qwen4Mtp`）。
    pub(crate) fn is_qwen4_mtp(&self) -> bool {
        self.qwen4_mtp_h > 0
    }

    /// `mtp_h` 的列宽（`hc*hidden`；0 = 本档无此出口）。
    pub(crate) fn qwen4_mtp_h_cols(&self) -> usize {
        self.qwen4_mtp_h
    }

    /// 草稿头子集档（`[spec] mtp_draft_vocab`；唯一消费者 = boot 的
    /// `build_draft_head_subset`）。
    pub(crate) fn mtp_draft_vocab(&self) -> owl_shared::config::MtpDraftVocab {
        self.mtp_draft_vocab
    }

    /// **草稿打分头的前缀行数上限**（0 = 全表；唯一消费者 =
    /// `draft::qwen4_mtp::draft_head_logits`，图档与 eager 路同源）。
    pub(crate) fn mtp_head_rows(&self) -> usize {
        self.mtp_head_rows
    }
}

impl SpecRuntime {
    pub(crate) fn depth(&self) -> usize {
        self.depth
    }

    pub(crate) fn depth_min(&self) -> usize {
        self.depth_min
    }

    pub(crate) fn adaptive(&self) -> bool {
        self.adaptive_depth
    }

    pub(crate) fn tap_count(&self) -> usize {
        self.dflash_tap_count
    }

    /// **上一轮 propose 图未被收割**（suffix 接管档）：下一轮
    /// `stage_propose_taps` 覆写输入槽之前必须先等它跑完（跨 face 无隐式顺序）。
    pub(crate) fn mark_propose_unharvested(&mut self) {
        self.propose_unharvested = true;
    }

    /// 取走并清零「未收割」标记（一次性；stage 处消费）。
    pub(crate) fn take_propose_unharvested(&mut self) -> bool {
        std::mem::take(&mut self.propose_unharvested)
    }

    pub(crate) fn mode(&self) -> SpecMode {
        self.mode
    }

    pub(crate) fn walk(&self) -> owl_shared::config::DflashWalk {
        self.dflash_walk
    }

    pub(crate) fn draft_env(&self) -> owl_models::env::EnvProvider {
        self.draft_env
    }

    pub(crate) fn mtp_window(&self) -> MtpWindowCfg {
        self.mtp_window
    }

    pub(crate) fn mtp_ring(&self) -> Option<MtpRingPlan> {
        self.mtp_ring
    }

    /// 草稿链内容寻址复用（缺省 true；A/B 与回退面）。
    pub(crate) fn mtp_chain_reuse(&self) -> bool {
        self.mtp_chain_reuse
    }

    pub(crate) fn force_eager_fold(&self) -> bool {
        self.force_eager_fold
    }

    pub(crate) fn last_round_ms(&self) -> f32 {
        self.last_round_ms
    }

    pub(crate) fn carry(&self) -> (f32, usize) {
        (self.carry_ms, self.carry_ctx)
    }

    pub(crate) fn set_carry(&mut self, ms: f32, ctx: usize) {
        self.carry_ms = ms;
        self.carry_ctx = ctx;
    }

    pub(crate) fn rounds(&self) -> usize {
        self.stats.rounds
    }
    #[cfg(test)]
    pub(crate) fn set_depth(&mut self, depth: usize) {
        self.depth = depth;
    }

    pub(crate) fn set_force_eager_fold(&mut self, on: bool) {
        self.force_eager_fold = on;
    }

    pub(crate) fn set_last_round_ms(&mut self, ms: f32) {
        self.last_round_ms = ms;
    }
    pub(crate) fn q_host(&self) -> bool {
        self.q_host
    }

    pub(crate) fn q_alpha(&self) -> f32 {
        self.q_alpha
    }

    pub(crate) fn q_floor(&self) -> f32 {
        self.q_floor
    }

    pub(crate) fn mask_token(&self) -> u32 {
        self.dflash_mask_token
    }

    pub(crate) fn q_cfg_warned(&self) -> bool {
        self.q_cfg_warned
    }

    pub(crate) fn mark_q_cfg_warned(&mut self) {
        self.q_cfg_warned = true;
    }

    pub(crate) fn walk_warned(&self) -> bool {
        self.walk_warned
    }

    pub(crate) fn mark_walk_warned(&mut self) {
        self.walk_warned = true;
    }

    pub(crate) fn hid_dumped(&self) -> bool {
        self.hid_dumped
    }

    pub(crate) fn mark_hid_dumped(&mut self) {
        self.hid_dumped = true;
    }

    pub(crate) fn next_batch_gate_tick(&mut self) -> u32 {
        self.batch_gate_tick = self.batch_gate_tick.wrapping_add(1);
        self.batch_gate_tick
    }

    pub(crate) fn batch_verify_disabled(&self) -> bool {
        self.batch_verify_disabled
    }

    pub(crate) fn disable_batch_verify(&mut self) {
        self.batch_verify_disabled = true;
    }

    pub(crate) fn reset_batch_gate(&mut self) {
        self.batch_verify_disabled = false;
        self.batch_gate_tick = 0;
    }
    pub(crate) fn batch_spec_enabled(&self) -> bool {
        self.batch_spec_enabled
    }

    pub(crate) fn set_batch_spec_enabled(&mut self, on: bool) {
        self.batch_spec_enabled = on;
    }

    pub(crate) fn mem_dumped(&self) -> bool {
        self.mem_dumped
    }

    pub(crate) fn mark_mem_dumped(&mut self) {
        self.mem_dumped = true;
    }

    pub(crate) fn mem_dumped2(&self) -> bool {
        self.mem_dumped2
    }

    pub(crate) fn mark_mem_dumped2(&mut self) {
        self.mem_dumped2 = true;
    }

    /// 一轮 spec 的接受账 + 轮成本（合批轮由调用方传 None，不写成本）。
    pub(crate) fn record_round(&mut self, m: usize, depth: usize, round_ms: Option<f32>) {
        self.stats.rounds += 1;
        self.stats.sum_m += m;
        if m == depth {
            self.stats.full += 1;
        } else if m == 0 {
            self.stats.zero += 1;
        } else {
            self.stats.partial += 1;
        }
        if let Some(ms) = round_ms {
            self.last_round_ms = ms;
        }
    }
}

impl SpecRuntime {
    /// 本档需要预捕获的 depth 列表（升序；无自适应 = 单档）。
    pub(crate) fn depth_max(&self) -> usize {
        self.depth_max
    }

    /// **窗口峰值** = `max(depth, depth_max)`：容量面（块表/准入/ctx 地板）一律按它算
    pub(crate) fn depth_peak(&self) -> usize {
        self.depth.max(self.depth_max)
    }

    pub(crate) fn depth_candidates(&self) -> Vec<usize> {
        depth_candidates_of(self.depth, self.adaptive_depth, self.depth_min, self.depth_max)
    }

    /// 按当前绝对位置选本轮 active depth。
    pub(crate) fn depth_for_pos(&self, pos: usize) -> usize {
        depth_for_pos_of(
            self.depth,
            self.adaptive_depth,
            self.depth_min,
            self.depth_switch_ctx,
            pos,
        )
    }
}

/// 纯函数（单测锚）：需要预捕获的 depth 列表。
fn depth_candidates_of(
    depth: usize,
    adaptive: bool,
    depth_min: usize,
    depth_max: usize,
) -> Vec<usize> {
    // 候选档 = 「阶梯上的两点（或单点）」∪「长窗口顶档」。
    // 中间档不捕（每档一套图），所以只可能有这三个点。
    let mut out = if depth == 0 {
        vec![0]
    } else if adaptive && depth_min > 0 && depth_min < depth {
        vec![depth_min, depth]
    } else {
        vec![depth]
    };
    if depth > 0 && depth_max >= depth && !out.contains(&depth_max) {
        out.push(depth_max.min(owl_shared::config::SPEC_DEPTH_MAX));
    }
    out
}

/// 纯函数（单测锚）：按绝对位置切档；越界/非法配置一律回上限，不 panic。
fn depth_for_pos_of(
    depth: usize,
    adaptive: bool,
    depth_min: usize,
    switch_ctx: usize,
    pos: usize,
) -> usize {
    if adaptive && depth_min > 0 && depth_min < depth && pos >= switch_ctx {
        depth_min
    } else {
        depth
    }
}

// ===========================================================================
// spec 域装载(2026-10-15 拆分自 engine.rs run():模式裁决 + 草稿器
// 装载 + 草稿 rope —— 引擎级 spec 事实的一次性收拢)
// ===========================================================================

/// spec 装载输入(boot 旋钮 + 检查点事实的显式快照;
/// 引擎内部零隐式依赖 —— 全部经此传入)
pub(crate) struct SpecBootInput<'a> {
    /// 投机深度原始值(0 = 关)
    pub(crate) depth_raw: usize,
    /// **流水线首段**（PP；2026-12-16 M5）：本段**只持 spec 骨架**
    /// （depth + verify 图 + 自己的 step 表），**不持草稿器** ——
    /// 草稿/head/接受都在末段。置 true 时：`blk.N.nextn.*` 缺失不拒
    /// （首段本来就不建 MTP），`drafter = None`，depth 照留
    /// （否则调度面 `spec_rt.depth()==0` ⇒ 静默回落普通 decode）。
    pub(crate) staged_first: bool,
    /// 草稿族(auto/mtp/dflash2;配置显式选择)
    pub(crate) family: SpecDraft,
    /// DFlash2 草稿检查点目录(None = 无该族草稿器)
    pub(crate) dflash2_dir: Option<&'a str>,
    /// MTP 草稿检查点目录 / GGUF 单文件(检查点自带 mtp.* 或 `blk.N.nextn.*` 时 Some)
    pub(crate) mtp_dir: Option<&'a std::path::Path>,
    /// 主模型 spec(GGUF MTP 与 target 同维;路径档不读它)
    pub(crate) spec: &'a owl_models::model::ModelSpec,
    /// 哑草稿诊断位(无真草稿器时的 Dumb 档)
    pub(crate) dumb: bool,
    /// 草稿池存储 dtype(`Bf16` 缺省 / `F8E4M3` = B6 偷显存;AL 有损需 A/B)。
    /// 单一真源 = `[spec] draft_kv_dtype`;内部一律用 dtype,不留布尔副本。
    pub(crate) draft_kv_dt: owl_models::contract::Dtype,
    /// 草稿环窗口(0 = auto = 检查点 sliding_window)
    pub(crate) draft_window: usize,
    /// 草稿环的一轮输出预留 token 数（`[spec] draft_ring_output_reserve`）
    pub(crate) draft_ring_reserve: usize,
    /// MTP 草稿注意力窗口(tok;0 = 关)
    pub(crate) mtp_window: usize,
    /// MTP 草稿 KV 物理环(T5)
    pub(crate) mtp_ring: bool,
    /// 草稿链内容寻址复用（`[spec] mtp_chain_reuse`）
    pub(crate) mtp_chain_reuse: bool,
    /// MTP 草稿注意力 sink(tok;仅 window>0 生效)
    pub(crate) mtp_sink: usize,
    /// 窗口生效的最小绝对 ctx(tok;0 = 不设额外门槛)
    pub(crate) mtp_window_min_ctx: usize,
    /// 自适应 depth（仅 MTP；两档图族 boot 期预捕获）
    pub(crate) adaptive_depth: bool,
    /// 自适应档下限 depth
    pub(crate) depth_min: usize,
    /// 切档 ctx 阈值（pos >= 阈值用下限）
    pub(crate) depth_switch_ctx: usize,
    /// 拉宽顶档（0 = 关）
    pub(crate) depth_max: usize,
    /// 拉宽门槛（0 = 旧语义）
    pub(crate) lookup_widen_min: usize,
    /// T1b 滚动降档门（tokens/round；仅 adaptive 生效）
    pub(crate) adaptive_min_tpr: f32,
    /// DFlash2 lookup-augmented drafting（LABD；仅 DFlash2）
    pub(crate) lookup: bool,
    pub(crate) lookup_nmin: usize,
    pub(crate) lookup_nmax: usize,
    pub(crate) lookup_nstrong: usize,
    pub(crate) lookup_agree: usize,
    /// 强后缀命中时跳过 DFlash2 收割面（二选一档；需 lookup）
    pub(crate) lookup_skip_propose: bool,
    /// **DFlash2 选择器 walk 策略**（`[probes] dflash_walk`;AL 消融量具）。
    /// `Conditional` = 设备核原律（零回归）；其余 = 收割面 host 走格
    /// （读 select 图的 `mcand` 槽）。只服务 DFlash2。
    pub(crate) dflash_walk: owl_shared::config::DflashWalk,
    /// **草稿 q 的 logit 缩放**（引擎常数 `DRAFT_Q_ALPHA`;1.0 = 原律）。
    pub(crate) q_alpha: f32,
    /// **草稿 q 的均匀地板**（引擎常数 `DRAFT_Q_FLOOR`;0 = 不加）。
    pub(crate) q_floor: f32,
    /// **是否启用 host 侧草稿 q**（引擎常数 `DRAFT_Q_HOST`;固定 true）。
    pub(crate) q_host: bool,
    /// **[标定] q dump 路径**（`[probes] q_dump`;空 = 关）。
    pub(crate) q_dump: String,
    /// **target 侧共享事实**(词表/层数/hidden;草稿不自带 —— 仅 GGUF 草稿
    /// 的声明校验与码本行数用)
    pub(crate) target: owl_models::formats::gguf::TargetFacts,
    /// DFlash2 taps 退回 last_hidden(排查开关)
    /// **本 rank 的 TP 计划**(P2.1-a;`None`/`is_single()` = 单卡 ⇒ 逐字节旧行为)。
    /// 草稿族双 rank 化的**唯一形状/装载单源**:草稿 spec 按它切、草稿权重按它装、
    /// 草稿 rope 按它分片 —— 与主干同 TpPlan(vLLM/SGLang 形态:同 TP group)。
    pub(crate) tp: Option<owl_models::plan::tp::TpPlan>,
    /// **装载旋钮**(`[load]`;与主干 loader 同源 —— 一处配置两处消费)
    pub(crate) load: owl_shared::config::LoadCfg,
    /// **Qwen4 内建 MTP 的 `h` 出口宽度**（`hc*hidden`；0 = 本档不是 Qwen4 MTP）。
    /// 由 boot 在**模型装好之后**从 `Qwen4Model.mtp` 取（草稿头住在主模型里）。
    pub(crate) qwen4_mtp_h: usize,
    /// **GGUF MTP 草稿的头子集档**（`[spec] mtp_draft_vocab`；只服务 Qwen4 MTP）。
    /// 子集选择在 boot 的 `build_draft_head_subset` 里消费（图捕获之前）。
    pub(crate) mtp_draft_vocab: owl_shared::config::MtpDraftVocab,
    /// **草稿打分头的前缀行数上限**（`[spec] mtp_head_rows`；0 = 全表）。
    pub(crate) mtp_head_rows: usize,
    /// 主模型头**能不能做行前缀子集**（int8 行头 / GGUF 块头）—— `mtp_head_rows > 0` 的前提。
    /// 判据由模型自己答（`Embedding::head_rows_capable`），不在引擎侧猜头型。
    pub(crate) head_rows_ok: bool,
    /// **主模型 Arc**（Qwen4 MTP 的草稿头住在模型里 ⇒ 草稿器持同一 Arc，
    /// 每步 `downcast_ref::<Qwen4Model>()` 取 `mtp`）。
    pub(crate) model: &'a Arc<dyn owl_models::model::CausalModel>,
    /// **引擎 env 快照**(已合入目标几何/硬件档;草稿环境以它为基底 ——
    /// 只覆盖草稿自己的几何,见 [`SpecRuntime::draft_env`])
    pub(crate) base_env: owl_models::env::EnvProvider,
}

/// **q 校准旋钮的族门**(纯函数;单测锚)。
///
/// - `q_alpha`/`q_floor` 值域:α 有限且 >0;ε ∈ [0,1)（值现已由引擎常数给定）；
/// - 非默认值时只服务 DFlash2(其余模式不消费 q,写了 = 白跑 A/B);
/// - `q_host` 固定 **true**；只拦内部误传的 `false` 用在非 DFlash2 档;
/// - `q_dump` 非空只服务 DFlash2,且需要 `q_host = true`(否则 dump 拿不到 q,
///   是静默 no-op —— `dump_q_calibration` 在 `q=None` 时直接返回)。
fn check_q_knobs(
    mode: SpecMode,
    q_alpha: f32,
    q_floor: f32,
    q_host: bool,
    q_dump: &str,
) -> Result<()> {
    if !(q_alpha.is_finite() && q_alpha > 0.0) {
        return Err(ModelError::Msg(format!(
            "草稿 q_alpha={q_alpha} 非法（需有限且 > 0；1.0 = 原律）"
        )));
    }
    if !(q_floor.is_finite() && (0.0..1.0).contains(&q_floor)) {
        return Err(ModelError::Msg(format!(
            "草稿 q_floor={q_floor} 非法（需 ∈ [0,1)）"
        )));
    }
    if (q_alpha != 1.0 || q_floor != 0.0) && mode != SpecMode::DFlash2 {
        return Err(ModelError::Msg(format!(
            "草稿 q_alpha/q_floor 只服务 DFlash2，但当前模式 = {mode:?}"
        )));
    }
    if !q_host && mode != SpecMode::DFlash2 {
        return Err(ModelError::Msg(format!(
            "草稿 q_host = false 只服务 DFlash2（当前模式 = {mode:?}；引擎常数固定 true）"
        )));
    }
    if !q_dump.is_empty() {
        if mode != SpecMode::DFlash2 {
            return Err(ModelError::Msg(format!(
                "[probes] q_dump = {q_dump:?} 只服务 DFlash2，但当前模式 = {mode:?}"
            )));
        }
        if !q_host {
            return Err(ModelError::Msg(
                "[probes] q_dump 需要 q_host = true（q_host 关时没有 q 可 dump）".into(),
            ));
        }
    }
    Ok(())
}

/// **E5-M2b/C7:spec 模式三态裁决** + 草稿器装载(草稿 embed/lm_head
/// 均共享 target 不持有)+ DFlash2 草稿 rope(θ 1e7,rotary 全维 128;
/// z-lab 检查点家族)。
///
/// 裁决律:depth>0 且 dflash2_dir → DFlash2;depth>0 且检查点有 mtp.*
/// → Mtp;dumb 诊断位 → Dumb;否则 Off(spec_depth 归零,调度回落
/// DecodeBatch —— 无草稿器不白发 verify 税)。深度上限:DFlash2 = 7
/// (block_size 8 = 1 锚 + 7 草稿,检查点家族定形)/ 其余 = 3
/// (kv_slots [u32;4] 契约)。
pub(crate) async fn load_spec_runtime<D: DeviceClient + 'static>(
    face: &mut D,
    inp: SpecBootInput<'_>,
) -> Result<SpecRuntime> {
    let mode = if inp.depth_raw == 0 {
        SpecMode::Off
    } else {
        match inp.family {
            SpecDraft::Mtp => {
                if inp.mtp_dir.is_none() && inp.qwen4_mtp_h == 0 && !inp.staged_first {
                    return Err(ModelError::Msg(
                        "spec.draft = \"mtp\" 但当前检查点没有 mtp.* / blk.N.nextn.* 头(27B AWQ/带 MTP 的 GGUF 自带;0.8B/外部草稿档请用 dflash2)"
                            .into(),
                    ));
                }
                SpecMode::Mtp
            }
            SpecDraft::Dflash2 => {
                if inp.dflash2_dir.is_none() {
                    return Err(ModelError::Msg(
                        "spec.draft = \"dflash2\" 但 model.dflash2_dir 为空".into(),
                    ));
                }
                SpecMode::DFlash2
            }
            SpecDraft::Auto => {
                if inp.dflash2_dir.is_some() {
                    SpecMode::DFlash2
                } else if inp.mtp_dir.is_some() || inp.qwen4_mtp_h > 0 {
                    SpecMode::Mtp
                } else if inp.dumb {
                    SpecMode::Dumb
                } else {
                    owl_shared::log_info!(
                        "boot",
                        "spec.depth>0 但无草稿器(非 mtp/dflash2 检查点)→ C7 回落 DecodeBatch"
                    );
                    SpecMode::Off
                }
            }
        }
    };
    // **深度 = 配置唯一真源**(2026-10-21):此前这里按族硬钳(DFlash2 `min(7)`、
    // MTP `min(3)`),MTP 因此只能跑 3 步 —— 而实测第 4~7 步接受率仍 70~80%
    // (depth 7 比 3 在 8k 上快 ~10%、512 上快 ~21%)。上限由 `[spec] depth`
    // 的校验面统一挡(`SPEC_DEPTH_MAX`,结构性行容量),此处不再截断。
    let depth = if mode == SpecMode::Off {
        0
    } else {
        inp.depth_raw
    };
    // **MTP 窗口只服务 MTP**(2026-10-21):非 MTP/Off 写非 0 = boot 拒,
    // 不静默忽略;window=0 时 sink 无消费者(允许缺省 64)。
    let mtp_window = MtpWindowCfg {
        window: inp.mtp_window,
        sink: inp.mtp_sink,
        min_ctx: inp.mtp_window_min_ctx,
    };
    // **自适应 depth 的 boot 门**（2026-10-21）：两档都必须在启动时预捕获
    // （`depth_candidates`），运行期只换图引用。配置面已做形状门，这里再按
    // **实际裁决出的模式**拒一次（auto 可能落到 Off）。
    //
    // DFlash2 的放行判据（2026-12-14 复核，取代 2026-11-03 的"不支持"记录）：
    // ①`verify`/`fold` 图族本就按 `depth_candidates` 逐档捕获（`graph_fleet` 的
    //   `graph:verify(depth=..)` / `graph:fold+propose(depth=..)` 两条都是 per-depth）；
    // ②`propose` 的行宽由 DFlash2 block 固定（`W = spec.depth + 1`，见
    //   `with_block_size(depth + 1)`），**与 active depth 无关** ⇒ 切档不用多捕 propose 图；
    // ③消费点已把草稿规范化到 active depth（`execute_spec_round` 的
    //   `drafts.resize(depth)/truncate(depth)`）⇒ verify 块行数恒 = active+1，
    //   不会带错形状去复用窄档图。
    // 因此 DFlash2 只需要 depth_min/depth 两个 verify+fold 桶，与 MTP 同构。
    if inp.adaptive_depth {
        // 只服务能按 `depth_candidates` 逐档捕图的族；其余草稿族仍拒。
        if !matches!(mode, SpecMode::Mtp | SpecMode::DFlash2) {
            return Err(ModelError::Msg(format!(
                "[spec] adaptive_depth 只服务 MTP/DFlash2，但当前模式 = {:?}（depth={}, draft={:?}）",
                mode, depth, inp.family
            )));
        }
        if inp.depth_min == 0 || inp.depth_min >= depth {
            return Err(ModelError::Msg(format!(
                "[spec] adaptive_depth 需 0 < depth_min < depth（实得 depth_min={}, depth={}）",
                inp.depth_min, depth
            )));
        }
        if inp.depth_min > owl_shared::config::SPEC_DEPTH_MAX {
            return Err(ModelError::Msg(format!(
                "[spec] depth_min={} 超结构上限 {}",
                inp.depth_min,
                owl_shared::config::SPEC_DEPTH_MAX
            )));
        }
        if inp.depth_switch_ctx == 0 {
            return Err(ModelError::Msg(
                "[spec] adaptive_depth 需 depth_switch_ctx > 0".into(),
            ));
        }
        if !inp.adaptive_min_tpr.is_finite() || inp.adaptive_min_tpr <= 0.0 {
            return Err(ModelError::Msg(format!(
                "[spec] adaptive_min_tpr 必须 > 0 且有限（实得 {}）",
                inp.adaptive_min_tpr
            )));
        }
        owl_shared::log_info!(
            "boot",
            "spec adaptive depth: max={} min={} switch_ctx={} min_tpr={}（候选桶 {:?}：每档一套 verify/fold 图；DFlash2 的 propose 恒按 max 宽度捕获）",
            depth,
            inp.depth_min,
            inp.depth_switch_ctx,
            inp.adaptive_min_tpr,
            depth_candidates_of(depth, inp.adaptive_depth, inp.depth_min, inp.depth_max)
        );
    }
    if inp.lookup_skip_propose && !inp.lookup {
        return Err(ModelError::Msg(
            "[spec] lookup_skip_propose = true 需要 lookup = true（后缀是草稿源）".into(),
        ));
    }
    if inp.lookup {
        // 2026-12-13：**MTP 档也吃 lookup**（抄 Strata `suffix_draft`，见
        // `exec/spec/verify.rs::acquire_drafts` 的 MTP 分支）；仍要求有投机深度。
        if !matches!(mode, SpecMode::DFlash2 | SpecMode::Mtp) {
            return Err(ModelError::Msg(format!(
                "[spec] lookup 只服务 DFlash2/MTP，但当前模式 = {:?}（depth={}, draft={:?}）",
                mode, depth, inp.family
            )));
        }
        if depth == 0 {
            return Err(ModelError::Msg(
                "[spec] lookup = true 但 depth = 0（无投机可查）".into(),
            ));
        }
        if inp.lookup_nmin == 0 || inp.lookup_nmax < inp.lookup_nmin {
            return Err(ModelError::Msg(format!(
                "[spec] lookup 阈值非法：nmin={} nmax={}（需 1 <= nmin <= nmax）",
                inp.lookup_nmin, inp.lookup_nmax
            )));
        }
        if inp.lookup_nstrong > inp.lookup_nmax {
            return Err(ModelError::Msg(format!(
                "[spec] lookup_nstrong={} 必须 <= lookup_nmax={}",
                inp.lookup_nstrong, inp.lookup_nmax
            )));
        }
        if inp.lookup_nmax > 128 || inp.lookup_agree > owl_shared::config::SPEC_DEPTH_MAX {
            return Err(ModelError::Msg(format!(
                "[spec] lookup 越界：nmax={}（上限 128）agree={}（上限 {}）",
                inp.lookup_nmax,
                inp.lookup_agree,
                owl_shared::config::SPEC_DEPTH_MAX
            )));
        }
        owl_shared::log_info!(
            "boot",
            "DFlash2 lookup: nmin={} nmax={} nstrong={} agree={}{}（host 后缀查找 + 草稿头融合）",
            inp.lookup_nmin,
            inp.lookup_nmax,
            inp.lookup_nstrong,
            inp.lookup_agree,
            if inp.lookup_skip_propose {
                " +skip_propose（强匹配直接接管草稿头，不读 sel）"
            } else {
                ""
            }
        );
    }
    // **q 校准旋钮只服务 DFlash2**（2026-11-03）：只影响接受率，不影响分布正确性。
    // 非法值 = boot 拒（不静默忽略：落错族/落错值就是白跑 A/B）。
    // 块实现收在 `check_q_knobs`（纯函数,单测锚）——含 q_host/q_dump 的族门：
    // 旧实现漏了这两条 ⇒ MTP/Off 档写 `q_dump` 是**静默 no-op**（dump 函数在
    // `q=None` 时直接返回），与 GGUF head_quant 静默忽略同一类配置说谎。
    check_q_knobs(mode, inp.q_alpha, inp.q_floor, inp.q_host, &inp.q_dump)?;
    if inp.q_alpha != 1.0 || inp.q_floor != 0.0 {
        owl_shared::log_info!(
            "boot",
            "DFlash2 草稿 q 校准：alpha={} floor={}（采样档：草稿从 q 抽签 + `Σ min(p,q)` 接受）",
            inp.q_alpha,
            inp.q_floor
        );
    }
    // **walk 策略只服务 DFlash2**（2026-11-03 S0 量具）：MTP/Off 档写非
    // conditional = boot 拒（不静默忽略 —— 它是一条消融旋钮，落错族就是白跑 A/B）。
    if !inp.dflash_walk.is_conditional() {
        if mode != SpecMode::DFlash2 {
            return Err(ModelError::Msg(format!(
                "[probes] dflash_walk={:?} 只服务 DFlash2，但当前模式 = {:?}（depth={}, draft={:?}）",
                inp.dflash_walk, mode, depth, inp.family
            )));
        }
        owl_shared::log_info!(
            "boot",
            "DFlash2 walk = {:?}（AL 消融：绕过设备核条件格 walk，收割面 host 按同一分数表重新走格；设备 sel 槽仅作对照）",
            inp.dflash_walk
        );
    }
    // **草稿头子集档只服务 Qwen4 内建 MTP**（2026-12-13 W22）：
    // `auto` 是缺省（旧档逐字不变；非 Qwen4 档不建子集 = 全表头），
    // 但**显式 opt-in 的 `en` 落到非 Qwen4 MTP 档就是白写** ⇒ 响亮拒（不静默忽略）。
    if inp.mtp_draft_vocab != owl_shared::config::MtpDraftVocab::Auto {
        if mode != SpecMode::Mtp {
            return Err(ModelError::Msg(format!(
                "[spec] mtp_draft_vocab={:?} 只服务 MTP，当前模式 = {:?}（depth={}, draft={:?}）",
                inp.mtp_draft_vocab, mode, depth, inp.family
            )));
        }
        if inp.qwen4_mtp_h == 0 && inp.mtp_draft_vocab == owl_shared::config::MtpDraftVocab::En {
            return Err(ModelError::Msg(
                "[spec] mtp_draft_vocab=en 只服务 Qwen4 内建 MTP（GGUF `blk.N.nextn.*`）；\
                 本档草稿头不是 Qwen4 模型 → 子集不生效，请删掉该键"
                    .into(),
            ));
        }
        owl_shared::log_info!(
            "boot",
            "草稿头子集档 = {}",
            inp.mtp_draft_vocab.label()
        );
    }
    // **草稿打分头的前缀上限**（`[spec] mtp_head_rows`；2026-12-14）。
    //
    // 判据链（都在这里一次判完，热路径不再问）：
    // ① 只服务 Qwen4 内建 MTP（别的族没有「草稿步重读全表头」这笔账）；
    // ② 只接 **int8 行量化**头（`owl_gemv_i8w_split_*` 的 rows 前缀核；
    //    GGUF 块槽头的子集走 `mtp_draft_vocab` 的挑选行，不走前缀）；
    // ③ 必须 `0 < N < vocab`（= vocab 时前缀核的早退分支会静默回全表）。
    if inp.mtp_head_rows > 0 {
        // 消费族（2026-12-14 扩）：MTP 链步（每步 m=1）+ **DFlash2 草稿块（W 行一次算头）**。
        // 两族共用同一条「id 序前缀」腿（`lm_head_matmul_cap`），判据也同一份。
        let mtp_ok = mode == SpecMode::Mtp && inp.qwen4_mtp_h != 0;
        let dflash_ok = mode == SpecMode::DFlash2;
        if !mtp_ok && !dflash_ok {
            return Err(ModelError::Msg(format!(
                "[spec] mtp_head_rows={} 只服务 Qwen4 内建 MTP / DFlash2 草稿块（depth={}, draft={:?}）",
                inp.mtp_head_rows, depth, inp.family
            )));
        }
        if !inp.head_rows_ok {
            return Err(ModelError::Msg(format!(
                "[spec] mtp_head_rows={} 只接 int8 行头（rtn-int8-row）或 GGUF 块头；\
                 当前头型没有行前缀核 ⇒ 前缀子集不存在",
                inp.mtp_head_rows
            )));
        }
        if inp.mtp_head_rows >= inp.target.vocab {
            return Err(ModelError::Msg(format!(
                "[spec] mtp_head_rows={} ≥ 词表 {} ⇒ 前缀子集无效（0 < N < vocab）",
                inp.mtp_head_rows, inp.target.vocab
            )));
        }
        owl_shared::log_info!(
            "boot",
            "草稿打分头（{:?}）：前缀前 {} 行 / 词表 {}（{:.0}% 行字节；id ≥ N 的 token 草不出来，\
             正确性不变）",
            mode,
            inp.mtp_head_rows,
            inp.target.vocab,
            100.0 * inp.mtp_head_rows as f64 / inp.target.vocab.max(1) as f64
        );
    }
    // **Qwen4 内建 MTP 的 depth 上限**（2026-12-13）：一条压缩组 = 4 步链，
    // 再深每轮至少跳一步且 verify 成本继续线性涨 ⇒ depth>4 = boot 拒
    // （不是运行期才发现：图桶只捕到 t = MAX_DEPTH+1）。
    if mode == SpecMode::Mtp && inp.qwen4_mtp_h > 0 && depth > crate::state::QWEN4_MTP_MAX_DEPTH {
        return Err(ModelError::Msg(format!(
            "[spec] depth={depth} 超过 Qwen4 MTP 上限 {}（图桶只捕到 t = {}；见 \
             `state::QWEN4_MTP_MAX_DEPTH`）",
            crate::state::QWEN4_MTP_MAX_DEPTH,
            crate::state::QWEN4_MTP_MAX_DEPTH + 1
        )));
    }
    if mtp_window.active() {
        if mode != SpecMode::Mtp {
            return Err(ModelError::Msg(format!(
                "[spec] mtp_window={} 只服务 MTP,但当前模式 = {:?}(depth={}, draft={:?});请关 window 或改用 mtp 档",
                mtp_window.window, mode, depth, inp.family
            )));
        }
        if mtp_window.sink >= mtp_window.window {
            return Err(ModelError::Msg(format!(
                "[spec] mtp_sink={} 必须小于 mtp_window={}",
                mtp_window.sink, mtp_window.window
            )));
        }
        owl_shared::log_info!(
            "boot",
            "MTP window: window={} sink={} min_ctx={} (page 对齐在 StatePool 分配后校验/打印)",
            mtp_window.window,
            mtp_window.sink,
            mtp_window.min_ctx
        );
    }
    if mode != SpecMode::Off {
        owl_shared::log_info!(
            "boot",
            "spec 模式 = {:?} depth={depth}(注:spec 轮恒 greedy,采样 parity 挂 D4 device accept)",
            mode
        );
    }
    // **T5 MTP 草稿 KV 物理环**(2026-11-04):只服务 MTP + window>0。
    // 容量 = max(min_ctx, sink + window + depth + page)，页对齐；短 ctx
    // 仍保留完整历史，长 ctx 只回收当前读集外的旧槽。读集不变。
    let mtp_ring = if inp.mtp_ring {
        if mode != SpecMode::Mtp {
            return Err(ModelError::Msg(format!(
                "[spec] mtp_ring = true 只服务 MTP，当前模式 = {mode:?}"
            )));
        }
        if !mtp_window.active() {
            return Err(ModelError::Msg(
                "[spec] mtp_ring = true 需要 mtp_window > 0".into(),
            ));
        }
        let page = inp.base_env.kv.page;
        if page == 0 {
            return Err(ModelError::Msg(
                "[spec] mtp_ring: 池 page = 0（池几何未定）".into(),
            ));
        }
        let ring = MtpRingPlan::new(page, mtp_window, depth, mtp_window.min_ctx)?;
        owl_shared::log_info!(
            "boot",
            "MTP ring: capacity={} tok / {} pages (sink={} ring={} depth={} min_ctx={})",
            ring.capacity_tokens(),
            ring.capacity_pages(),
            ring.sink_tokens(),
            ring.ring_tokens(),
            ring.depth(),
            ring.min_ctx()
        );
        Some(ring)
    } else {
        None
    };
    // 草稿器装载(C7;embed/lm_head 均共享 target)
    // 草稿 dtype:缺省 BF16(量化族/无草稿);DFlash2 分支按**检查点事实**改写
    // DFlash2 草稿池 ring(2026-10-22):检查点 config `sliding_window=2048`,
    // NC 核只读最近 2048 行;池留窗口+自块+输出预留(页对齐)。MTP/线性档为 0。
    let dflash_ring_cap = owl_models::layers::dflash2::draft_ring_slots_for(
        inp.base_env.kv.page.max(1),
        inp.draft_ring_reserve,
    );

    let mut draft_dt = owl_models::contract::Dtype::BF16;
    // DFlash2 草稿事实(HF / GGUF 两源共同填写;单一事实源)
    let mut dflash_tap_ids: std::sync::Arc<Vec<usize>> = std::sync::Arc::new(Vec::new());
    let mut dflash_mask_token = owl_models::layers::dflash2::MASK_TOKEN_ID;
    // (max_pos, rotary_dim, theta)
    let mut draft_rope_facts: Option<(usize, usize, f32)> = None;
    // (layers, hkv, hd, hq)
    let mut draft_geom_raw: Option<(usize, usize, usize, usize, usize)> = None;
    let drafter = match mode {
        SpecMode::Mtp if inp.staged_first => {
            // **PP 首段**（2026-12-16 M5）：不建草稿器 —— 草稿链/head/接受/
            // fold/propose 全在末段。本段只按 `depth` 捕 verify 图（ids → 4 条 h）。
            None
        }
        SpecMode::Mtp => {
            // ── **Qwen4 内建 MTP**（2026-12-13 W20）──
            //
            // 与 27B 的 MTP 头**结构性不同**：Qwen4 的 `blk.40.nextn.*` 是
            // 主模型的一层（4-stream HC + QSA + paged MoE），由
            // `Qwen4Model::build_mtp` 在**装载期**就已建好（`eval_load` 之前）
            // ⇒ 引擎不另装检查点，只持模型 Arc + 位数事实。
            //
            // 草稿池 dtype = **由 `[store.kv] draft_kv_dtype` 定**（2026-12-14）：
            // - `bf16`（缺省）= F16 池（QSA 的 f16 写/读核）；
            // - `fp8` = **U32 扁平字节账**（1 B/elem，每 token 4 KiB → 2 KiB），
            //   写核 `K0WriteFp8Knhd` + 读核 `sparse_attention_paged_fp8_chunk`
            //   都是现成的 QSA 臂；池/叶子/env 三处必须同档（下方 `draft_geom`
            //   的 Mtp 分支把 env 同步成 `Fp8E4M3`/`U32`）。
            // int8 草稿池（带 per-page scale 平面）仍未接线 ⇒ 响亮拒启。
            if inp.qwen4_mtp_h > 0 {
                match inp.draft_kv_dt {
                    owl_models::contract::Dtype::BF16 | owl_models::contract::Dtype::F8E4M3 => {}
                    other => {
                        return Err(ModelError::Msg(format!(
                            "Qwen4 MTP: 草稿池 dtype {other:?} 未接线（只接 bf16 / fp8；\
                             int8 的草稿面缺 scale 平面契约）"
                        )));
                    }
                }
                // 非 fp8 档的池元素宽（fp8 档由 `plan.draft_kv` 定成 U32 字节账）。
                draft_dt = owl_models::contract::Dtype::F16;
                let fp8 = inp.draft_kv_dt == owl_models::contract::Dtype::F8E4M3;
                owl_shared::log_info!(
                    "boot",
                    "Qwen4 MTP 草稿池 = {}（{}）",
                    if fp8 { "fp8(e4m3)" } else { "f16" },
                    if fp8 {
                        "U32 扁平字节账 1B/elem；K0WriteFp8 + fp8_chunk 读核"
                    } else {
                        "F16 2B/elem；f16 写/读核"
                    }
                );
                let model = std::sync::Arc::clone(inp.model);
                let d = crate::draft::qwen4_mtp::Qwen4MtpDrafter::new(model, inp.qwen4_mtp_h)?;
                owl_shared::log_info!(
                    "boot",
                    "Qwen4 MTP 草稿头（内建 blk.nextn；h 出口 {} 列；spec depth={depth}）",
                    inp.qwen4_mtp_h
                );
                Some(Drafter::Qwen4Mtp(std::sync::Arc::new(d)))
            } else {
            let dir = inp.mtp_dir.ok_or_else(|| ModelError::EngineInvariant {
                what: "Mtp 模式缺 mtp_dir(模式裁决与输入不一致)".into(),
            })?;
            // MTP 头 = 检查点内 BF16 权重 / GGUF Q6_K 块,经装载源归一到 F16;
            // 草稿池也按目标模型 dtype(F16)分配。**不是** BF16 草稿池。
            draft_dt = owl_models::contract::Dtype::F16;
            let is_gguf = dir.extension().and_then(|s| s.to_str()) == Some("gguf");
            // **几何单源 = target spec**(2026-10-28 propose 进图刀):
            //
            // MTP/NextN 头与目标模型**同维**(hidden / inter / heads / eps)是
            // 它的定义性质(fc 吃 [embed; hidden]、共享词表)⇒ 不需要也不该
            // 去重读草稿目录的 `config.json`。旧实现除了重读,还把
            // **`qwen3_8_27b()` 预设硬编码**写在这里 —— 对 4B/0.8B 蒸馏档
            // 而言,一旦 config 缺字段就会落到 27B 默认值上。
            //
            // ⚠️ **TP 暂拒**(2026-10-28 review):`inp.spec` 是 **已按本 rank
            // 分片**的 target spec(装载器 `shard_spec` 先跑过),而
            // `shard_draft_plan` 会**再切一次**(`ModelSpec::sharded` 不是幂等)
            // ⇒ 双 rank 下草稿头会被切成两半。旧代码在 GGUF 分支也是同形,
            // 只是从不报 —— 与其静默错值,不如拒后接线(草案:传入未分片事实
            // 或让 `sharded` 带幂等标记)。
            if inp.tp.is_some_and(|p| !p.is_single()) {
                return Err(ModelError::Msg(
                    "MTP 草稿 × TP 分片尚未接线:草稿几何必须来自**未分片**事实,\
                     而此处只有本 rank 的分片 spec(再切一次 = 静默错值;\
                     见 spec_runtime::SpecMode::Mtp 注释)"
                        .into(),
                ));
            }
            let spec = shard_draft_plan(inp.spec.clone(), inp.tp)?;
            // GGUF 档:MTP 头走**原生块**(逐键计划表)而不是 host 解到 F16 —
            // 27B 头 = Q6_K 12 张 + Q8_0 3 张 ⇒ 0.35 GB(对 0.86 GB),
            // 省下的 0.5 GB 直接还给 KV 池(fp8 池下 ≈ +16k 上下文),
            // 且草稿 GEMM 不再付解量化。
            // ⚠️ TP 档暂走 F16 头:原生块的 `eh_proj` 半拆只实现了**单卡全量**
            // (分片下的行/列窗口是另一套块算术);TP 需要的形状由 `shard_draft_plan` 给。
            let tp1 = inp.tp.as_ref().is_none_or(|p| p.world() == 1);
            let (mtp, native_blocks) = if is_gguf && tp1 {
                let g = owl_models::formats::gguf::Gguf::open(dir)?;
                let table = owl_models::formats::gguf::DraftGgufPlan::new(&g);
                let conv = owl_models::formats::gguf::GgufConvention::new();
                let plan = owl_models::module::PlanSource::keyed(
                    &table,
                    &conv,
                    owl_models::module::SourceFacts::GGUF,
                );
                let mtp = owl_models::layers::qwen35::mtp::MtpPredictor::from_spec_gguf(
                    &spec,
                    spec.layer_types.len(),
                    plan,
                );
                // 表里没解析到的键(型未移植/形状不符)会静默回落 F16 —— 必须上屏
                use owl_models::module::PlanTable as _;
                let un = table.take_unresolved();
                if !un.is_empty() {
                    owl_shared::log_warn!(
                        "boot",
                        "MTP 头有 {} 个键回落 F16(原生块表未解析):{:?}",
                        un.len(),
                        un
                    );
                }
                (mtp, true)
            } else {
                (
                    owl_models::layers::qwen35::mtp::MtpPredictor::from_spec(&spec),
                    false,
                )
            };
            let mut opts =
                draft_load_opts(face, owl_models::contract::Dtype::F16, inp.tp, &inp.load)?;
            // 原生块路径:源直接给压缩块字节(槽 U8),不再走 host 解量化
            opts.gguf_dequant = is_gguf && !native_blocks;
            owl_models::formats::load::load_from_dir(dir, face, &mtp, opts).await?;
            owl_shared::log_info!(
                "boot",
                "MTP 草稿头装载(spec depth={depth};{};权重={})",
                if is_gguf { "GGUF" } else { "HF/AWQ" },
                if native_blocks { "原生块" } else { "F16" }
            );
            Some(Drafter::Mtp(Arc::new(mtp)))
            }
        }
        SpecMode::DFlash2 => {
            // (draft_dt 在外层声明:下面按检查点事实改写)
            let dir = inp.dflash2_dir.ok_or_else(|| ModelError::EngineInvariant {
                what: "DFlash2 模式缺 dflash2_dir(模式裁决与输入不一致)".into(),
            })?;
            let t_draft = std::time::Instant::now();
            // 草稿装载 dtype = **草稿执行 dtype 单源**(恒 BF16;F16 路在
            // propose 残差流上溢出 —— 定谳见 `qwen35::draft_exec_dt` 注)
            draft_dt = owl_models::formats::qwen35::draft_exec_dt();
            let path = std::path::Path::new(dir);
            // **草稿源枚举**(2026-10-20 DFlash2-GGUF 线):目录 = HF 检查点;
            // 文件 = GGUF 草稿。一个配置键两种源 —— 由**路径形态**判别,
            // 不新增配置项(`site.draft_dir` 原样可用)。
            if path.is_file() {
                if let Some(tp) = inp.tp {
                    if !tp.is_single() {
                        return Err(ModelError::Msg(
                            "GGUF 草稿 v1 只支持单卡(TP 草稿分片挂 P4;请关 tp_draft 或换 HF 草稿)"
                                .into(),
                        ));
                    }
                }
                let boot = owl_models::formats::gguf::GgufDraftBoot::open(path, inp.target)?;
                let gs = &boot.spec;
                owl_shared::log_info!(
                    "boot",
                    "GGUF 草稿:{} · {} 层 {}H/{}KV/{}D · taps {:?}(GGUF 1-based 原值已归一) · \
                     block {} / conv {}·{} / selector rank {} top {} · mask {}",
                    path.display(),
                    gs.layers,
                    gs.hq,
                    gs.hkv,
                    gs.hd,
                    gs.tap_ids,
                    gs.block,
                    gs.conv_taps,
                    gs.conv_group,
                    gs.rank,
                    gs.top_k,
                    gs.mask_token
                );
                let d2 = boot.draft(draft_dt, inp.draft_kv_dt)?;
                let opts = draft_load_opts(face, draft_dt, inp.tp, &inp.load)?;
                let manifest = boot.load(face, &d2, opts).await?;
                owl_models::formats::load::manifest_mem_ledger(&manifest, "draft-mem");
                dflash_tap_ids = std::sync::Arc::new(gs.tap_ids.clone());
                dflash_mask_token = gs.mask_token;
                draft_rope_facts = Some((gs.rope_max_pos, gs.hd, gs.rope_theta));
                draft_geom_raw = Some((
                    gs.layers,
                    gs.hkv,
                    gs.hd,
                    gs.hq,
                    gs.sliding_window
                        .unwrap_or(owl_models::layers::dflash2::NC_WINDOW),
                ));
                owl_shared::log_info!(
                    "boot",
                    "DFlash2 GGUF 草稿装载(depth={depth};块字节驻留 + 码本反量化) {:.2}s",
                    t_draft.elapsed().as_secs_f32()
                );
                Some(Drafter::DFlash2(Arc::new(
                    d2.with_ring_cap(dflash_ring_cap).with_block_size(depth + 1),
                )))
            } else {
                // 声明:草稿检查点自己的 config(组件档)+ 起点格式探测 → fc 臂;
                // 装载走通用入口(BF16 全程;设备重排 = 能力自述裁决)
                let d2 = match inp.tp {
                    Some(tp) if !tp.is_single() => {
                        owl_models::formats::qwen35::dflash2_draft_sharded(
                            path,
                            inp.draft_kv_dt,
                            tp,
                        )?
                    }
                    _ => owl_models::formats::qwen35::dflash2_draft(path, inp.draft_kv_dt)?,
                };
                let opts = draft_load_opts(face, draft_dt, inp.tp, &inp.load)?;
                let draft_manifest =
                    owl_models::formats::load::load_from_dir(path, face, &d2, opts).await?;
                owl_models::formats::load::manifest_mem_ledger(&draft_manifest, "draft-mem");
                // **taps / mask 的唯一真源 = 草稿 config.json**（2026-12-05）：
                // 27B 是 [5,19,33,47,61]/248070；Qwen4 是
                // [19,23,27,31,35]/248077。硬编码家族常量会让 Qwen4 AL 静默塌陷。
                let facts = owl_models::formats::ckpt_config::CkptConfig::read(path)?
                    .dflash
                    .unwrap_or_default();
                if facts.target_layer_ids.is_empty() {
                    return Err(ModelError::Msg(format!(
                        "DFlash2 草稿 {} 的 dflash_config.target_layer_ids 为空",
                        path.display()
                    )));
                }
                if facts.target_layer_ids.windows(2).any(|w| w[0] >= w[1]) {
                    return Err(ModelError::Msg(format!(
                        "DFlash2 草稿 target_layer_ids {:?} 必须严格升序",
                        facts.target_layer_ids
                    )));
                }
                dflash_tap_ids = std::sync::Arc::new(facts.target_layer_ids);
                dflash_mask_token = facts
                    .mask_token_id
                    .unwrap_or(owl_models::layers::dflash2::MASK_TOKEN_ID);
                owl_shared::log_info!(
                    "boot",
                    "DFlash2 taps={:?} mask={}（草稿 config 单一真源）",
                    dflash_tap_ids,
                    dflash_mask_token
                );
                owl_shared::log_info!(
                    "boot",
                    "DFlash2 草稿装载(depth={depth};1.92B BF16 激活,sglang 对齐) {:.2}s",
                    t_draft.elapsed().as_secs_f32()
                );
                Some(Drafter::DFlash2(Arc::new(
                    d2.with_ring_cap(dflash_ring_cap).with_block_size(depth + 1),
                )))
            }
        }
        _ => None,
    };
    // DFlash2 草稿 rope(θ 1e7;z-lab 检查点家族)
    let draft_rope = match drafter.as_ref().map(|d| d.family()) {
        Some(SpecMode::DFlash2) => {
            let (max_pos, dim, theta) = draft_rope_facts.unwrap_or((262_144, 128, 1.0e7));
            let dr = Rope::new(max_pos, dim, dim, theta)?;
            let (shard, slice_id) = match inp.tp {
                Some(tp) => (tp.world(), tp.rank()),
                None => (1, 0),
            };
            let ctx = owl_models::module::LoaderCtx {
                dtype: owl_models::contract::Dtype::F16,
                shard,
                slice_id,
                device_repack: false,
                verify: false,
                debug_tap: false,
                staging_mb: inp.load.staging_mb,
                dump: false,
                mtp: false,
                stage: None,
            };
            owl_models::interpreters::eval_load(&dr, face, &dr.tables(), &ctx).await?;
            Some(Arc::new(dr))
        }
        _ => None,
    };
    // DFlash2 target taps 数(dflash 模式 = 5 层;taps 是唯一路径)
    let dflash_tap_count = if mode == SpecMode::DFlash2 {
        dflash_tap_ids.len()
    } else {
        0
    };
    if mode == SpecMode::DFlash2 {
        // 层号合法性(启动期判死:`tapped_hidden` 的结构保证是"层号必在域内")
        if let Some(&last) = dflash_tap_ids.last() {
            if last >= inp.target.layers {
                return Err(ModelError::Msg(format!(
                    "DFlash2 taps {dflash_tap_ids:?} 越界(target {} 层)",
                    inp.target.layers
                )));
            }
        }
    }
    // 草稿池几何(**分片后**;P2.1-b):从检查点声明 + 本 rank 计划算(不再用写死的 const)
    let (draft_geom, draft_window, draft_env) = match drafter.as_ref().map(|d| d.family()) {
        Some(SpecMode::Mtp) => {
            // MTP 草稿链池 = 独立页池,**存储 dtype 由 `[spec] draft_kv_dtype` 定**
            // (2026-10-21:此前恒 F16 —— 那条 864 MiB@192k 就是这么白吃的):
            // - fp8 ⇒ e4m3(U32 扁平字节账;每 token 2 KiB)
            // - 否则 ⇒ `draft_dt`(F16;每 token 4 KiB)
            // env 必须**与池同档**:池 F16 而 env 说 fp8(或反之)= 读写核错位
            // ⇒ 草稿全垃圾(2026-10-13 守卫就抓过这条)。
            let mut env = inp.base_env;
            env.quant = owl_models::module::QuantPlan::F16;
            let fp8 = inp.draft_kv_dt == owl_models::contract::Dtype::F8E4M3;
            env.kv.quant = if fp8 {
                owl_models::env::KvQuant::Fp8E4M3
            } else {
                owl_models::env::KvQuant::None
            };
            env.kv.dtype = if fp8 {
                owl_models::contract::Dtype::U32
            } else {
                draft_dt
            };
            // MTP extend(T=m+1≤4)在层内走 v2 伪序列臂:草稿池 F16、
            // 每行一条 MTP 页链、长 ctx 下远比 chunked prefill 的
            // per-query 全历史扫描便宜。只影响草稿 env,主 verify 仍按
            // 自己的 dispatch.verify_v2/FI 档。
            env.attn.verify_arm = owl_shared::config::VerifyArm::OwlV2;
            (None, 0, env)
        }
        Some(SpecMode::DFlash2) => {
            // GGUF 草稿:几何已在开箱时定(不重开容器);HF:从 config + 本 rank 计划算
            let g = match draft_geom_raw {
                Some((layers, hkv, hd, hq, window)) => owl_models::formats::qwen35::DraftGeom {
                    layers,
                    hq,
                    hkv,
                    hd,
                    window,
                },
                None => {
                    let dir = inp.dflash2_dir.ok_or_else(|| ModelError::EngineInvariant {
                        what: "DFlash2 模式缺 dflash2_dir".into(),
                    })?;
                    let tp = inp.tp.unwrap_or_else(owl_models::plan::tp::TpPlan::single);
                    owl_models::formats::qwen35::dflash2_draft_geom(std::path::Path::new(dir), tp)?
                }
            };
            // 草稿算子环境 = 引擎 env + **草稿几何**(几何门对账的单一来源;
            // 主模型路径不消费本字段 ⇒ 逐字节不变)
            let mut env = inp.base_env;
            env.kv.head_dim = g.hd;
            env.kv.grp = g.grp();
            // **草稿池的存储真值**:主池 fp8 不代表草稿池 fp8。草稿池
            // 默认 BF16;`draft_kv_dt` 才切 e4m3。env 必须跟着走,
            // 否则 KernelSelectionEnv 会把主池的 fp8 误报给草稿 picker。
            env.kv.quant = if inp.draft_kv_dt == owl_models::contract::Dtype::F8E4M3 {
                owl_models::env::KvQuant::Fp8E4M3
            } else {
                owl_models::env::KvQuant::None
            };
            env.kv.dtype = draft_dt;
            // **草稿权重 plan 是独立事实**:DFlash2 量化族 = W4A16(非 AWQ),
            // 未量化族 = F16。若沿用主干的 W4A8 tag,草稿 `marlin_gemm_w4a16_*`
            // 会在 picker 的 tag 过滤处被拒(2026-10-21 W4A8 组合实测)。
            let dir = inp.dflash2_dir.ok_or_else(|| ModelError::EngineInvariant {
                what: "DFlash2 模式缺 dflash2_dir(draft env 构造)".into(),
            })?;
            env.quant =
                if owl_models::formats::qwen35::draft_is_quantized(std::path::Path::new(dir))? {
                    owl_models::module::QuantPlan::W4A16
                } else {
                    owl_models::module::QuantPlan::F16
                };
            // 环窗口:配置覆盖优先(0=auto=检查点);当前 NC 核只实例化 2048
            let window = if inp.draft_window > 0 {
                inp.draft_window
            } else {
                g.window
            };
            let cap = owl_models::layers::dflash2::NC_WINDOW;
            if window != cap {
                return Err(ModelError::Msg(format!(
                    "[spec] draft_window={} 与草稿 NC 核当前窗口 {} 不一致:环容量必须等于核窗口。\
                     4k/8k 需先给 `owl_naive_attn_nc_*` 加运行时 window(或模板实例);\
                     当前只支持 {}。",
                    window, cap, cap
                )));
            }
            (Some((g.layers, g.hkv, g.hd)), window, env)
        }
        _ => (None, 0, inp.base_env),
    };
    Ok(SpecRuntime {
        depth,
        depth_max: inp.depth_max,
        lookup_widen_min: inp.lookup_widen_min,
        mode,
        drafter,
        draft_rope,
        dflash_tap_count,
        dflash_tap_ids,
        dflash_mask_token,
        draft_geom,
        draft_window,
        draft_env,
        draft_dt,
        mtp_window,
        mtp_ring,
        mtp_chain_reuse: inp.mtp_chain_reuse,
        adaptive_depth: inp.adaptive_depth,
        depth_min: inp.depth_min,
        depth_switch_ctx: inp.depth_switch_ctx,
        adaptive_min_tpr: inp.adaptive_min_tpr,
        lookup: inp.lookup,
        lookup_nmin: inp.lookup_nmin,
        lookup_nmax: inp.lookup_nmax,
        lookup_nstrong: inp.lookup_nstrong,
        lookup_agree: inp.lookup_agree,
        lookup_skip_propose: inp.lookup_skip_propose,
        dflash_walk: inp.dflash_walk,
        q_alpha: inp.q_alpha,
        q_floor: inp.q_floor,
        q_host: inp.q_host,
        q_dump: inp.q_dump,
        stats: SpecStats::default(),
        propose_unharvested: false,
        batch_verify_disabled: false,
        batch_gate_tick: 0,
        force_eager_fold: false,
        batch_spec_enabled: crate::state::M2_BATCH_VERIFY,
        mem_dumped: false,
        mem_dumped2: false,
        hid_dumped: false,
        // B4 分母跨 turn 保鲜(初值 0 = 未采样,首窗口用保守兜底线)
        carry_ms: 0.0,
        carry_ctx: 0,
        q_cfg_warned: false,
        last_round_ms: 0.0,
        walk_warned: false,
        qwen4_mtp_pending: 0,
        qwen4_mtp_h: inp.qwen4_mtp_h,
        mtp_draft_vocab: inp.mtp_draft_vocab,
        mtp_head_rows: inp.mtp_head_rows,
    })
}

/// **草稿装载 opts**(P2.1-a):与 [`LoadOpts::new`] 同律,只把分片协议换成
/// 本 rank 的(`tp = None`/单卡 ⇒ 与旧路径逐字节同物)。
fn draft_load_opts<D: DeviceClient>(
    face: &D,
    dtype: owl_models::contract::Dtype,
    tp: Option<owl_models::plan::tp::TpPlan>,
    load: &owl_shared::config::LoadCfg,
) -> Result<owl_models::formats::load::LoadOpts> {
    // **与主干 loader 同源**(一处配置两处消费;`with_cfg` 是唯一映射点)。
    // 旧实现用 `if let Ok` 吞掉非法 repack —— 配置面已校验,但直接构造
    // `EngineKnobs` 的测试/工具面会静默按 auto 跑;现在响亮上抛。
    let base = owl_models::formats::load::LoadOpts::new(face, dtype).with_cfg(load)?;
    Ok(match tp {
        Some(tp) if !tp.is_single() => owl_models::formats::load::LoadOpts {
            shard: tp.world(),
            slice_id: tp.rank(),
            ..base
        },
        _ => base,
    })
}

/// **草稿 spec 分片**(P2.1-a;纯函数委托 —— 形状单源在
/// `formats::qwen35::shard_draft_spec`,此处只做 `Option` 适配)。
fn shard_draft_plan(
    spec: owl_models::model::ModelSpec,
    tp: Option<owl_models::plan::tp::TpPlan>,
) -> Result<owl_models::model::ModelSpec> {
    match tp {
        Some(tp) if !tp.is_single() => owl_models::formats::qwen35::shard_draft_spec(spec, tp),
        _ => Ok(spec),
    }
}

#[cfg(test)]
mod q_knob_tests {
    use super::*;

    /// q 旋钮:值域 + 族门 + `q_dump` 对 `q_host` 的依赖。
    #[test]
    fn q_knobs_validate_value_and_family() {
        // 缺省(q_host=true)在任何模式都合法
        for m in [
            SpecMode::Off,
            SpecMode::Mtp,
            SpecMode::DFlash2,
            SpecMode::Dumb,
        ] {
            assert!(
                check_q_knobs(m, 1.0, 0.0, true, "").is_ok(),
                "{m:?} 缺省应放行"
            );
        }
        // 值域
        assert!(check_q_knobs(SpecMode::DFlash2, 0.0, 0.0, true, "").is_err());
        assert!(check_q_knobs(SpecMode::DFlash2, f32::NAN, 0.0, true, "").is_err());
        assert!(check_q_knobs(SpecMode::DFlash2, 1.0, 1.0, true, "").is_err());
        // 非默认 q 校准只服务 DFlash2
        assert!(check_q_knobs(SpecMode::Mtp, 1.5, 0.0, true, "").is_err());
        assert!(check_q_knobs(SpecMode::Off, 1.0, 0.2, true, "").is_err());
        // q_host 显式关:只服务 DFlash2
        assert!(check_q_knobs(SpecMode::Mtp, 1.0, 0.0, false, "").is_err());
        assert!(check_q_knobs(SpecMode::DFlash2, 1.0, 0.0, false, "").is_ok());
        // q_dump:只服务 DFlash2,且需要 q_host
        assert!(check_q_knobs(SpecMode::Mtp, 1.0, 0.0, true, "/tmp/q.jsonl").is_err());
        assert!(check_q_knobs(SpecMode::DFlash2, 1.0, 0.0, false, "/tmp/q.jsonl").is_err());
        assert!(check_q_knobs(SpecMode::DFlash2, 1.0, 0.0, true, "/tmp/q.jsonl").is_ok());
    }
}

#[cfg(test)]
mod adaptive_depth_tests {
    use super::*;

    #[test]
    fn candidates_and_switch_are_monotone() {
        assert_eq!(depth_candidates_of(3, false, 3, 0), vec![3]);
        assert_eq!(depth_candidates_of(7, true, 3, 0), vec![3, 7]);
        assert_eq!(depth_candidates_of(0, true, 3, 0), vec![0]);
        // 长窗口顶档：`{depth_min..=depth} ∪ {depth_max}`
        assert_eq!(depth_candidates_of(2, true, 2, 7), vec![2, 7]);
        assert_eq!(depth_candidates_of(2, false, 2, 7), vec![2, 7]);
        assert_eq!(depth_candidates_of(2, true, 1, 7), vec![1, 2, 7]);
        assert_eq!(depth_for_pos_of(7, true, 3, 49152, 0), 7);
        assert_eq!(depth_for_pos_of(7, true, 3, 49152, 49151), 7);
        assert_eq!(depth_for_pos_of(7, true, 3, 49152, 49152), 3);
        assert_eq!(depth_for_pos_of(7, false, 3, 49152, 999999), 7);
        // 非法 min >= max：不切，保持上限（boot 已拒，此处只证明纯函数不 panic）
        assert_eq!(depth_for_pos_of(3, true, 3, 49152, 999999), 3);
    }
}
