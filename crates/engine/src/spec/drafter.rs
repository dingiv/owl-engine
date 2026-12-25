//! **草稿器行为契约与族分派**。
//!
//! ```text
//! spec/
//!   drafter.rs    ← 本文件：`Drafter` 行为契约 + 族分派
//!   common.rs     ← 无族语义的纯数据：RoundSpec / DraftPlan / DraftOut /
//!                   AcceptOut / KvStepRows（页链→槽号/可见长/RoPE 位的算术）
//!   dflash/       ← 族①：DFlash2 独立草稿塔
//!   mtp/          ← 族②：27B 的 nextn 头（`MtpPredictor`）
//!   builtin_mtp/   ← 族③：Qwen4 内建 MTP（`blk.40.nextn.*`）
//! ```
//!
//! [`crate::spec::DraftSource`] 是**数据枚举**（持三族的 Arc，回答"哪个族在场"），
//! 族专面经 `DraftHead::as_*()` 下探；本文件的 [`Drafter`] 是**行为契约**
//! （`plan / propose / on_accept`），轮骨架（`spec/round.rs`）只认它，不认族。
//!
//! 族的代码（链页表 / prefill extend / 相位判据）一律住在本族目录里；
//! `common.rs` 只准放没有族名的纯数据与算术，共享层不得再出现族的下探。

use crate::spec::common::{AcceptOut, DraftOut, DraftPending, DraftPlan, RoundSpec};

use owl_iface::contract::DeviceClient;
use owl_models::ModelError;

use crate::engine::Engine;
use crate::spec::SpecMode;

/// 本模块的结果类型（与 `crate::Result` 同源）。
pub(crate) type Result<T> = std::result::Result<T, ModelError>;

/// **草稿族的唯一行为契约**。
///
/// 为什么是"族实现 trait、共享层只调 trait"而不是继续用 `if let Some(族arc)`：
/// 轮骨架（`spec/round.rs`）里每出现一个族专符号，就多一处"改甲族碰到乙族"
/// 的耦合（DFlash 的 taps/ring 门就长在 MTP 必经的路径上，见设计文档 §2）。
/// 契约收口后，共享层只剩 `plan / propose / on_accept` 三个调用点。
///
/// 泛型 `D` 只出现在 `propose`/`on_accept`（它们要设备面），`plan` 是纯数据换算
/// —— 所以调用点写 `q4.plan(&spec)` 不需要任何类型标注。
pub(crate) trait Drafter {
    /// 唯一族标识（数据面 [`SpecMode`]；不新增枚举）。
    ///
    /// M1 暂无消费者（轮骨架在 `plan/propose` 上就够）；M4 的 `SpecRt` 拆分
    /// 与 M5 的配置族门会用它做唯一分派口。
    #[allow(dead_code)]
    fn family(&self) -> SpecMode;

    /// 本轮计划：要几条草稿、草稿步几行、走哪个相位。
    fn plan(&self, spec: &RoundSpec<'_>) -> Result<DraftPlan>;

    /// **两段式的发射半**（可选）：把 propose 图先发出去，返回族内现场；
    /// 骨架在 fold/emit 的 host 工作之后调 [`Drafter::harvest`] 收割。
    ///
    /// `Ok(None)` = 本族不走两段式（默认：MTP 两族一段式，直接在 `propose` 里出草稿）。
    async fn launch<D: DeviceClient>(
        &self,
        _eng: &mut Engine<D>,
        _spec: &RoundSpec<'_>,
        _plan: &DraftPlan,
    ) -> Result<Option<DraftPending>> {
        Ok(None)
    }

    /// **两段式的收割半**（`launch` 返回 `Some` 之后由骨架调用）。
    ///
    /// 默认实现 = **响亮拒**：没实现发射却收到收割调用 = 接口误用。
    async fn harvest<D: DeviceClient>(
        &self,
        _eng: &mut Engine<D>,
        _pending: DraftPending,
        _spec: &RoundSpec<'_>,
        _plan: &DraftPlan,
    ) -> Result<DraftOut> {
        Err(ModelError::EngineInvariant {
            what: "Drafter::harvest: 该族没有两段式发射（launch 恒返回 None）".into(),
        })
    }

    /// 产草稿 token。图回放 / 链步 / 环滚动 / 选择器**全在族内**，外面不知道细节。
    ///
    /// `spec` 与本轮事实同源（`plan` 是它的派生）：族若要把本轮 verify 产物
    /// （`spec.hidden`）或块宽带进 propose，从这里取，别再让调用点分支传参。
    async fn propose<D: DeviceClient>(
        &self,
        eng: &mut Engine<D>,
        spec: &RoundSpec<'_>,
        plan: &DraftPlan,
    ) -> Result<DraftOut>;

    /// 接受之后的族内收尾（环滚动 / KV 物化 / encode；没有收尾的族 = 空实现）。
    ///
    /// 当前三族的接受后收尾均为空实现；保留接口供后续需要滚环 / 物化的族使用。
    #[allow(dead_code)]
    async fn on_accept<D: DeviceClient>(&self, eng: &mut Engine<D>, acc: &AcceptOut) -> Result<()>;
}

// ===========================================================================
// 数据枚举 → 行为契约的唯一分派口
// ===========================================================================
//
// `spec_runtime::Drafter` 是**数据**（持三族的 Arc），这里把行为契约接到它上面：
// 轮骨架只拿一个 `Drafter` 句柄（Clone 出来的 Arc 副本，避免与 `&mut Engine`
// 打架），不知道背后是哪一族。三族的族专代码仍在各自目录里。

impl Drafter for crate::spec::DraftSource {
    fn family(&self) -> SpecMode {
        crate::spec::DraftHead::family(self)
    }

    fn plan(&self, spec: &RoundSpec<'_>) -> Result<DraftPlan> {
        match self {
            crate::spec::DraftSource::Mtp(m) => m.plan(spec),
            crate::spec::DraftSource::BuiltinMtp(q) => q.plan(spec),
            crate::spec::DraftSource::DFlash2(d) => d.plan(spec),
        }
    }

    async fn launch<D: DeviceClient>(
        &self,
        eng: &mut Engine<D>,
        spec: &RoundSpec<'_>,
        plan: &DraftPlan,
    ) -> Result<Option<DraftPending>> {
        match self {
            crate::spec::DraftSource::Mtp(m) => {
                Drafter::launch(m.as_ref(), eng, spec, plan).await
            }
            crate::spec::DraftSource::BuiltinMtp(q) => {
                Drafter::launch(q.as_ref(), eng, spec, plan).await
            }
            crate::spec::DraftSource::DFlash2(d) => {
                Drafter::launch(d.as_ref(), eng, spec, plan).await
            }
        }
    }

    async fn harvest<D: DeviceClient>(
        &self,
        eng: &mut Engine<D>,
        pending: DraftPending,
        spec: &RoundSpec<'_>,
        plan: &DraftPlan,
    ) -> Result<DraftOut> {
        match self {
            crate::spec::DraftSource::Mtp(m) => {
                Drafter::harvest(m.as_ref(), eng, pending, spec, plan).await
            }
            crate::spec::DraftSource::BuiltinMtp(q) => {
                Drafter::harvest(q.as_ref(), eng, pending, spec, plan).await
            }
            crate::spec::DraftSource::DFlash2(d) => {
                Drafter::harvest(d.as_ref(), eng, pending, spec, plan).await
            }
        }
    }

    async fn propose<D: DeviceClient>(
        &self,
        eng: &mut Engine<D>,
        spec: &RoundSpec<'_>,
        plan: &DraftPlan,
    ) -> Result<DraftOut> {
        match self {
            crate::spec::DraftSource::Mtp(m) => {
                Drafter::propose(m.as_ref(), eng, spec, plan).await
            }
            crate::spec::DraftSource::BuiltinMtp(q) => {
                Drafter::propose(q.as_ref(), eng, spec, plan).await
            }
            crate::spec::DraftSource::DFlash2(d) => {
                Drafter::propose(d.as_ref(), eng, spec, plan).await
            }
        }
    }

    async fn on_accept<D: DeviceClient>(&self, eng: &mut Engine<D>, acc: &AcceptOut) -> Result<()> {
        match self {
            crate::spec::DraftSource::Mtp(m) => m.on_accept(eng, acc).await,
            crate::spec::DraftSource::BuiltinMtp(q) => q.on_accept(eng, acc).await,
            crate::spec::DraftSource::DFlash2(d) => d.on_accept(eng, acc).await,
        }
    }
}
