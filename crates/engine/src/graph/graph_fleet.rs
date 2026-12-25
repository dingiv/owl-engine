//! 图族域：收编**全部 GraphPlan 实例**（主会话图 + spec 三族图桶阵 +
//! 捕获三态结果）。
//!
//! `EngineBuilder::run()` 的图装配（主会话图 forward 闭包 / verify 桶形图 /
//! fold+propose 族 / DFlash2 propose 单图）封装在本模块，`run()` 只留编排。
//!
//! 图生命周期纪律（charter A1）：实例化后禁 trim / 池属性变更；相位定相
//! （perf tag 维度）须同步全部图 —— [`GraphFleet::set_phase`] 是唯一扇出点，
//! 禁止散点逐图设置（漏一张 = perf 归因错相）。

use std::sync::Arc;

use owl_iface::contract::{Bytes, DeviceClient, Dtype, ModelError};
use owl_models::env::EnvProvider;
use owl_models::layers::qwen35::gdn::GdnBuffers;
use owl_models::model::CausalModel;
use owl_models::module::{FiPrefillCtx, ForwardCtx, KvBuffers, TpCtx};
use owl_models::ops::PlanNode; // `TensorOps::op()`(槽叶 → 块 id)
use owl_models::tensor::TensorOps;

use crate::engine::EngineKnobs;
use crate::graph_plan::{
    GraphPlan, GraphPlanDesc, InputSlot, OutputSlot, PlanCtx, PlanOutcome, RowLayout,
};
use crate::spec::DraftHead as _;
use crate::spec::SpecRuntime;
use crate::mem::{ModelDims, StatePool};
use crate::Result;

/// **vLLM 同语义全局惩罚**的图输入槽(2026-12-18)。
///
/// 内容逐轮可变、形状固定 ⇒ 走 InputSlot(指针稳定,捕获安全):
/// - `pen_rep_bits`  : prompt ∪ output 位图(u32 bit-packed,ceil(vocab/32))
/// - `pen_out_bits`  : output 位图(仅 frequency==0 且 presence!=0 时读)
/// - `pen_out_counts`: output 逐 token 计数(u32 每 token,仅 frequency!=0 时读)
/// - `pen_scalars`   : [rep, presence, frequency](f32 设备指针)
/// - `pen_drafts`    : 本轮草稿前缀(行 r 吃 [..r];decode 图保留 1 槽占位)
fn penalty_input_slots(vocab_full: usize, drafts_len: usize) -> Vec<InputSlot> {
    let bits = vocab_full.div_ceil(32).max(1);
    let dl = drafts_len.max(1);
    vec![
        InputSlot::u32("pen_rep_bits", bits).rank1().init(vec![0.0; bits]),
        InputSlot::u32("pen_out_bits", bits).rank1().init(vec![0.0; bits]),
        InputSlot::u32("pen_out_counts", vocab_full.max(1))
            .rank1()
            .init(vec![0.0; vocab_full.max(1)]),
        InputSlot::f32("pen_scalars", 3)
            .rank1()
            .init(vec![1.0, 0.0, 0.0]),
        InputSlot::u32("pen_drafts", dl).rank1().init(vec![0.0; dl]),
    ]
}

type T = std::time::Instant;

/// 拆卸口径的小帮手(图示/桶族共用):记首错 + 告警,不短路。
pub(crate) fn record_close(
    slot: &mut Option<owl_iface::contract::ModelError>,
    r: crate::Result<()>,
) {
    if let Err(e) = r {
        owl_shared::log_warn!("graph-fleet", "图退役失败(继续拆卸):{e}");
        if slot.is_none() {
            *slot = Some(e);
        }
    }
}

/// **per-ring spec 结果缓冲（M2；2026-11-27 第 3 版）**。
///
/// **一个 active depth 的完整图族**（自适应 depth 的容器单元）。
///
/// 为什么 fold/propose 也要按 depth 分：propose 图的链步数/输出宽度由
/// `depth` 定形，fold 图又烘焙了**本 depth verify 图**的 `r{i}` 输出块；
/// 只补 verify 两张图而共用 propose/fold ⇒ d3 轮仍付 d7 propose 税，
/// 且 fold 会读到另一张 verify 图的陈旧记录。
/// **固定档 slab 的有效上限（MiB）**：`capture_slab_mb > 0` = 运维显式档；
/// `Some(0)`/未设 = 后端 64MiB 兜底；`None` = 动态定尺（不返回 Some）。
fn fixed_slab_mb(knobs: &crate::engine::EngineKnobs) -> Option<usize> {
    match knobs.cuda.capture_slab_mb {
        Some(mb) if mb > 0 => Some(mb),
        Some(_) => Some(64),
        None => None,
    }
}

pub(crate) struct DepthGraphs<D: DeviceClient> {
    pub depth: usize,
    /// verify 桶形图(T = depth+1;None = eager fallback)
    pub verify: Option<GraphPlan<D>>,
    /// fold 桶形图族(index = m,0..depth)
    pub fold: Vec<GraphPlan<D>>,
    /// propose 桶形图族(index = m,0..=depth)
    pub propose: Vec<GraphPlan<D>>,
    /// **M2：批记录直折图**（2026-11-27），**按批宽索引**（index = 批宽 W；
    /// 0/1 = 不适用）。记录槽**直接绑「同宽」批 verify 图**的 `r{i}`
    /// （W×rows_per 行），回放时用输入槽 `cu` 指定折哪一段
    /// （turn t = `[t·rows_per, t·rows_per + rows]`）。
    /// 省掉 stage 里每轮数百次记录 D2D 搬运。
    /// None = 捕获失败/未启用，退回"搬记录 + 本 ring fold 图"。
    ///
    /// **为什么按宽索引而不是一张图复用**：记录槽的叶是**该宽批 verify 图**
    /// 的输出块（行数 W·rows_per 已烘进图），跨宽借块 = 跨账本/越界。
    pub fold_batch: Vec<Option<GraphPlan<D>>>,
}

/// 图族(组合叶;Engine 持有)。字段 pub(crate) 供 exec 直读
/// (`graphs.session.face_mut()` 等),相位扇出走方法。
pub(crate) struct GraphFleet<D: DeviceClient> {
    /// 主会话图(prefill/decode 主路径;槽 = frontier/pos/kv_len/…)
    pub session: GraphPlan<D>,
    /// 捕获三态结果(Captured = 回放态;EagerFallback = 同闭包直发)
    pub capture_outcome: PlanOutcome,
    /// 按 depth 的 spec 图族（升序；无自适应 = 单元素）
    pub depths: Vec<DepthGraphs<D>>,
    /// **合批 decode 图**(B5.1 M1b;T = max_batch 定形,行 = 会话;None = eager)
    pub batch: Option<GraphPlan<D>>,
    /// **多路 spec verify 图族**(M2;index = 批宽 W，T=W·(depth+1))。
    /// 空/None = 该宽不可用；调度按「同时就绪的 turn 数」挑**最大可用宽**。
    pub spec_batch_verify: Vec<Option<GraphPlan<D>>>,
    /// **DFlash2 propose 图族**(E5-DF4;encode 全 W 行 + 噪声块 + selector,
    /// W=K+1 运行时定形)。index = 草稿池 ring(并发会话数),每 ring 一份 ——
    /// 图的 K/V 叶在捕获期烘焙成该 ring 的物理视图,不能用一张图跨 ring。
    /// 空 = eager/非 DFlash2。
    pub dflash: Vec<Option<GraphPlan<D>>>,
    /// **切档 propose 收割图族**(2026-10-26 propose 刀3;仅 rank0 建):
    /// 两半候选合并核 + selector 全在设备侧,输出 = select 单缓冲(前 K = drafts)。
    /// index 与 [`Self::dflash`] 同 ring;None = 回落 host 合并 + eager select。
    pub dflash_select: Vec<Option<GraphPlan<D>>>,
    /// **Qwen4 内建 MTP 的草稿步图**（W20 §38.10；index = 步长 t ∈ {1,2}）。
    ///
    /// 为什么必须进图：草稿步在 eager 路是 ~100 个节点 × ~20 µs 主机价 =
    /// **2.45 ms/轮**（占巡查轮 24%），而 GPU 只有 ~0.5 ms。桶形图把主机价
    /// 摊成一次回放 + 一张小表装填。
    pub builtin_mtp: Vec<Option<GraphPlan<D>>>,
    /// **草稿步的子集头**（2026-12-13 W22；`None` = 用全表头）。
    /// 捕获期烘进 `builtin_mtp` 图的闭包；eager 路从这里取。
    pub qwen4_head_pick: Option<crate::spec::DraftHeadPick>,
    /// **一轮草稿的接力缓冲**（`[depth]` F32 持久块）：每步的 `tok` 输出
    /// 用一次 4 B D2D 落到 `draft_out[step]`，轮末**一次** D2H 读回整轮草稿。
    /// 为什么：每步各自 D2H 会把"读回等排水"串进关键路径（实测 0.64 ms/步）。
    pub qwen4_draft_out: Option<Bytes>,
}
/// **臂事实**(2026-10-19 审查):boot 自证行原先只报"**面**登记"(`FI 节点登记=true`),
/// 而**臂**由 models 侧顺序决定 —— 两者可以不一致(实测:flavor `verify_fi=true`
/// 但 `verify_v2` 缺省 true 抢前 ⇒ 真跑 v2 核)。这里读 models 记的 `attn.arm.*`
/// 计数(每图 warmup 跑过一遍 ⇒ 生效臂计数 > 0),让报告**名实一致**。
fn arm_facts(prefix: &str) -> String {
    let rows = owl_shared::metrics::query_metrics(
        &owl_shared::metrics::MetricsFilter::new().tag_prefix(prefix),
    );
    let mut v: Vec<String> = rows
        .iter()
        .filter(|r| r.counter > 0)
        .map(|r| format!("{}={}", r.tag.trim_start_matches(prefix), r.counter))
        .collect();
    v.sort();
    if v.is_empty() {
        "无(warmup 未记录)".to_string()
    } else {
        v.join(" ")
    }
}

impl<D: DeviceClient> GraphFleet<D> {
    fn depth_slot(&self, depth: usize) -> Result<usize> {
        self.depths
            .iter()
            .position(|d| d.depth == depth)
            .ok_or_else(|| ModelError::EngineInvariant {
                what: format!(
                    "spec depth {depth} 图族缺席（已捕获: {:?}）",
                    self.depths.iter().map(|d| d.depth).collect::<Vec<_>>()
                ),
            })
    }

    /// 只读 verify 面（boot 检查/装配期用；None = 该档捕获降级）。
    pub(crate) fn verify_of(&self, depth: usize) -> Option<&GraphPlan<D>> {
        self.depths
            .iter()
            .find(|d| d.depth == depth)
            .and_then(|d| d.verify.as_ref())
    }

    /// 该档是否有 propose 图族（空 = eager propose）。
    pub(crate) fn has_propose(&self, depth: usize) -> bool {
        self.depths
            .iter()
            .find(|d| d.depth == depth)
            .is_some_and(|d| !d.propose.is_empty())
    }

    /// 该档是否有 fold 图族（空 = eager fold/replay）。
    pub(crate) fn has_fold(&self, depth: usize) -> bool {
        self.depths
            .iter()
            .find(|d| d.depth == depth)
            .is_some_and(|d| !d.fold.is_empty())
    }

    /// 热路径 verify 面（必须存在；缺失 = 装配不变量失守）。
    pub(crate) fn verify_mut(&mut self, depth: usize) -> Result<&mut GraphPlan<D>> {
        let i = self.depth_slot(depth)?;
        self.depths[i]
            .verify
            .as_mut()
            .ok_or_else(|| ModelError::EngineInvariant {
                what: format!("spec depth {depth} verify 图缺席（捕获降级）"),
            })
    }

    /// **M2：批记录直折图**（记录 = 同宽批 verify 图 `r{i}`，`cu` 选段）。
    pub(crate) fn has_fold_batch(&self, width: usize) -> bool {
        self.depths
            .iter()
            .any(|d| d.fold_batch.get(width).is_some_and(Option::is_some))
    }

    /// 取出批记录直折图（`depth` 必须与捕获档一致，`width` = 批宽）。
    pub(crate) fn fold_batch_mut(
        &mut self,
        depth: usize,
        width: usize,
    ) -> Option<&mut GraphPlan<D>> {
        let i = self.depth_slot(depth).ok()?;
        self.depths[i].fold_batch.get_mut(width)?.as_mut()
    }

    /// **本档的 verify 图**（S3 清理后只有 slot 0；per-ring 图已删）。
    ///
    /// `slot` 保留在签名里是为了让调用点显式表达「这是第几路」；非 0 返回
    /// None ⇒ 调用方响亮失败（不再有 per-ring verify 图可借）。
    pub(crate) fn verify_slot(&self, depth: usize, slot: usize) -> Option<&GraphPlan<D>> {
        if slot != 0 {
            return None;
        }
        self.depths
            .iter()
            .find(|d| d.depth == depth)?
            .verify
            .as_ref()
    }

    /// 同上，可变（stage 读输出槽用）。
    pub(crate) fn verify_slot_mut(
        &mut self,
        depth: usize,
        slot: usize,
    ) -> Option<&mut GraphPlan<D>> {
        if slot != 0 {
            return None;
        }
        self.depths
            .iter_mut()
            .find(|d| d.depth == depth)?
            .verify
            .as_mut()
    }

    /// **Qwen4 MTP 草稿步图**（`t` = 本步行数；None = 未捕获/非该档）。
    pub(crate) fn builtin_mtp_step_mut(&mut self, t: usize) -> Option<&mut GraphPlan<D>> {
        self.builtin_mtp.get_mut(t).and_then(|g| g.as_mut())
    }

    /// **一轮草稿的接力缓冲**（`[depth]` F32；`None` = 非 Qwen4-MTP 档）。
    pub(crate) fn qwen4_draft_out(&self) -> Option<&Bytes> {
        self.qwen4_draft_out.as_ref()
    }

    /// fold 桶（rows = 1..=depth+1；桶下标 = rows-1）。
    ///
    /// `rows = depth+1` = verify 满接受（anchor + 全部草稿）；图按
    /// `m=depth`（即 m1=depth+1）捕获，形状上界正好覆盖。
    pub(crate) fn fold_mut(&mut self, depth: usize, rows: usize) -> Result<&mut GraphPlan<D>> {
        if rows == 0 || rows > depth + 1 {
            return Err(ModelError::EngineInvariant {
                what: format!("fold rows={rows} 越界（active depth={depth}）"),
            });
        }
        let i = self.depth_slot(depth)?;
        // 单图(按最大 rows=depth+1 捕获)覆盖全部 rows;行数由 `cu` 输入在回放时给。
        self.depths[i]
            .fold
            .first_mut()
            .ok_or_else(|| ModelError::EngineInvariant {
                what: format!("spec depth {depth} fold 图缺席（eager 路径应由 has_fold 拦）"),
            })
    }

    /// propose 桶（m = 0..=depth）。
    pub(crate) fn propose_mut(&mut self, depth: usize, m: usize) -> Result<&mut GraphPlan<D>> {
        if m > depth {
            return Err(ModelError::EngineInvariant {
                what: format!("propose m={m} 越界（active depth={depth}）"),
            });
        }
        let i = self.depth_slot(depth)?;
        self.depths[i]
            .propose
            .get_mut(m)
            .ok_or_else(|| ModelError::EngineInvariant {
                what: format!("spec depth {depth} propose 图桶 m={m} 缺席"),
            })
    }

    /// **整族退休**(TP 双 rank 装配面的收尾;S4 ⑤-K2):逐图 `GraphPlan::close`
    /// (销毁图 + 归还输入槽)。
    ///
    /// 次序:图在时其钉块(staging/槽)被**图租约**钉住 ⇒ `PeerRelease`/
    /// `free_blocks` 一律被响亮拒 —— 所以必须先卸图,后释放外部资源。
    /// 拆卸面不允许把控制流带跑:失败仅告警 + 记首错,不短路(全量尝试)。
    pub(crate) async fn close(&mut self) -> Result<()> {
        let mut first: Option<owl_iface::contract::ModelError> = None;
        record_close(&mut first, self.session.close().await);
        for d in self.depths.iter_mut() {
            if let Some(g) = d.verify.as_mut() {
                record_close(&mut first, g.close().await);
            }
            for g in d.fold.iter_mut() {
                record_close(&mut first, g.close().await);
            }
            for g in d.propose.iter_mut() {
                record_close(&mut first, g.close().await);
            }
        }
        if let Some(g) = self.batch.as_mut() {
            record_close(&mut first, g.close().await);
        }
        for g in self.spec_batch_verify.iter_mut().flatten() {
            record_close(&mut first, g.close().await);
        }
        for g in self.dflash.iter_mut().flatten() {
            record_close(&mut first, g.close().await);
        }
        for g in self.dflash_select.iter_mut().flatten() {
            record_close(&mut first, g.close().await);
        }
        for g in self.builtin_mtp.iter_mut().flatten() {
            record_close(&mut first, g.close().await);
        }
        match first {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// **交还全族 eager 档的瞬态输出**(turn 收尾,先于 N4)。
    ///
    /// 旧实现只交还 `session` 图,verify/fold/propose/batch/dflash 的 eager
    /// fallback 输出会在 `Turn(t)` 名下跨 turn 挂着,被 N4 当泄漏兜底释放。
    /// 捕获图是 no-op(输出槽归图所有,不许动)。
    pub(crate) async fn release_eager_outputs(&mut self) -> Result<()> {
        let mut first: Option<owl_iface::contract::ModelError> = None;
        record_close(&mut first, self.session.release_eager_outputs().await);
        for d in self.depths.iter_mut() {
            if let Some(g) = d.verify.as_mut() {
                record_close(&mut first, g.release_eager_outputs().await);
            }
            for g in d.fold.iter_mut() {
                record_close(&mut first, g.release_eager_outputs().await);
            }
            for g in d.propose.iter_mut() {
                record_close(&mut first, g.release_eager_outputs().await);
            }
        }
        if let Some(g) = self.batch.as_mut() {
            record_close(&mut first, g.release_eager_outputs().await);
        }
        for g in self.dflash.iter_mut().flatten() {
            record_close(&mut first, g.release_eager_outputs().await);
        }
        for g in self.dflash_select.iter_mut().flatten() {
            record_close(&mut first, g.release_eager_outputs().await);
        }
        match first {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// 相位定相扇出(唯一入口;引擎 env 快照与各图 env 同步 ——
    /// GraphPlan 构造期只拿到 env 快照 ⇒ 逐相位显式下发,
    /// perf-framework.md §十.3)。
    pub(crate) fn set_phase(&mut self, p: owl_models::env::EvalPhase) {
        self.session.set_phase(p);
        for d in self.depths.iter_mut() {
            if let Some(g) = d.verify.as_mut() {
                g.set_phase(p);
            }
            for g in d.fold.iter_mut() {
                g.set_phase(p);
            }
            for g in d.propose.iter_mut() {
                g.set_phase(p);
            }
        }
        if let Some(g) = self.batch.as_mut() {
            g.set_phase(p);
        }
        for g in self.spec_batch_verify.iter_mut().flatten() {
            g.set_phase(p);
        }
        for g in self.dflash.iter_mut().flatten() {
            g.set_phase(p);
        }
        for g in self.dflash_select.iter_mut().flatten() {
            g.set_phase(p);
        }
    }

    /// 本 ring 的 DFlash2 propose 图（不存在 = eager 回退）。
    pub(crate) fn dflash_for(&self, ring: usize) -> Option<&GraphPlan<D>> {
        self.dflash.get(ring).and_then(|g| g.as_ref())
    }

    /// 本 ring 的 DFlash2 propose 图（可变借；调用方负责 `?`）。
    pub(crate) fn dflash_mut(&mut self, ring: usize) -> Option<&mut GraphPlan<D>> {
        self.dflash.get_mut(ring).and_then(|g| g.as_mut())
    }

    /// 本 ring 的切档收割图（None = host 合并/eager select）。
    pub(crate) fn dflash_select_for(&self, ring: usize) -> Option<&GraphPlan<D>> {
        self.dflash_select.get(ring).and_then(|g| g.as_ref())
    }

    /// 本 ring 的切档收割图（可变借）。
    pub(crate) fn dflash_select_mut(&mut self, ring: usize) -> Option<&mut GraphPlan<D>> {
        self.dflash_select.get_mut(ring).and_then(|g| g.as_mut())
    }

    /// 是否有任一提案图（启动期词表切分门的判据）。
    pub(crate) fn has_dflash(&self) -> bool {
        self.dflash.iter().any(Option::is_some)
    }

    /// **多路 spec verify 图**（按批宽取；None = 该宽回落单 turn spec）。
    pub(crate) fn spec_batch_verify(&self, width: usize) -> Option<&GraphPlan<D>> {
        self.spec_batch_verify.get(width).and_then(|g| g.as_ref())
    }

    pub(crate) fn spec_batch_verify_mut(&mut self, width: usize) -> Option<&mut GraphPlan<D>> {
        self.spec_batch_verify
            .get_mut(width)
            .and_then(|g| g.as_mut())
    }

    /// 已捕获的批宽（升序）。调度据此挑「≤ 就绪数」的最大宽。
    pub(crate) fn spec_batch_widths(&self) -> impl Iterator<Item = usize> + '_ {
        self.spec_batch_verify
            .iter()
            .enumerate()
            .filter_map(|(w, g)| g.as_ref().map(|_| w))
    }

    /// 是否存在任一批宽（调度门 / 诊断面用）。
    pub(crate) fn has_spec_batch(&self) -> bool {
        self.spec_batch_widths().next().is_some()
    }
}

// ===========================================================================
// 装配面(run() 委托;2026-10-15 自 engine.rs 下沉)
// ===========================================================================

/// 装配上下文(boot 侧只读事实的显式快照 —— 图装配零隐式依赖;
/// `pool` 借用:装配完成后 run() 仍要把 pool 移交 Engine)
pub(crate) struct FleetBoot<'a> {
    /// 解释器执行环境(捕获期烘焙进各图闭包;EnvProvider: Copy)
    pub(crate) env: EnvProvider,
    /// **张量并行上下文(S4 ⑤;`None` = 单卡)** —— 与 env 同律：装配期
    /// 烘进本族每张图(eager/捕获/piecewise 三路求值都带上);`clone` 为
    /// 轻句柄(每个 GraphPlan/桶各自持一份)。
    pub(crate) tp: Option<TpCtx>,
    /// 模型几何(hq/hkv/…/hidden/dtype;Copy)
    pub(crate) dims: ModelDims,
    pub(crate) pool: &'a StatePool,
    pub(crate) model: Arc<dyn CausalModel>,
    pub(crate) rope: owl_models::layers::rope::Rope,
    /// 引擎级 spec 运行态(模式/深度/草稿器/草稿 rope/tap 开关)
    pub(crate) spec: &'a SpecRuntime,
    /// 分词器（只读；`None` = TP 档 / 测试面）：草稿子集头的脚本判据用它。
    pub(crate) tok: Option<&'a owl_models::tokenizer::Tokenizer>,
    /// boot 旋钮(no_graph/ts_probe/capture_slab/debug)
    pub(crate) knobs: &'a EngineKnobs,
    /// **开池前图 slab 预留**(MiB;与 `engine::planned_graph_slab_mb` 同源)。
    /// 捕获后对账必须比这个,不能比固定历史常数 —— 图族计数/单图档已配置化。
    pub(crate) planned_slab_mb: u64,
    /// **段角色**（Layer Split；2026-12-13 M2）：`Whole` = 整模（单卡/TP 原路），
    /// `First` = 只算前半段（出口 = 4 条 HC 流），`Last` = 从 4 条流续算到 head。
    pub(crate) role: owl_models::layers::qwen4::StageRole,
}

impl<D: DeviceClient> GraphFleet<D> {
    /// **图族总装配**（`extra_faces` 是 pop 消费桶；顺序有语义）：
    /// ① 主会话图（warmup+捕获）→ ② 每档 verify（spec 且 ① Captured）
    /// → ③ 每档 fold/propose（依赖本档 verify 输出块）→ ④ DFlash2 单图。
    /// adaptive 档 = 多档循环；单档 = 历史顺序。
    ///
    /// 降级语义(A1.4):任何一环捕获失败只降级该环(对应回 eager 路),
    /// 不连锁;`capture_outcome` 只记主会话图(它决定回放态/直发态)。
    pub(crate) async fn assemble(
        face: D,
        vface: Option<D>,
        mut extra_faces: Vec<D>,
        boot: FleetBoot<'_>,
        t0: T,
    ) -> Result<Self> {
        // ① 主会话图
        // 合批 decode 图(B5.1):独立 face;捕获失败 ⇒ None
        let bface_src = if boot.knobs.max_batch > 1 && !boot.knobs.no_graph {
            face.face_clone()
        } else {
            None
        };
        // V1c:decode_fi 开 ⇒ 同图走 piecewise,断点挂 decode 核
        let (mut session, capture_outcome, decode_fi_node) =
            Self::plan_session(face, &boot, t0).await?;
        let mut phase = crate::engine::VramPhase::new();
        phase.mark_info("graph:session", session.face_mut().mem_info().await);
        // ② verify 桶形图（自适应档可能有多张：每个 active depth 一张）。
        // 先为每档领一张 face（第一张 = vface，其余从 extra_faces 头部取），
        // 再逐档建 verify → fold/propose；图族不能跨 depth 复用（见 DepthGraphs 注）。
        let depth_candidates = boot.spec.depth_candidates();
        let mut verify_faces: Vec<D> = Vec::new();
        if boot.spec.depth > 0 && matches!(capture_outcome, PlanOutcome::Captured) {
            if let Some(v) = vface {
                verify_faces.push(v);
            }
            while verify_faces.len() < depth_candidates.len() {
                let Some(f) = extra_faces.pop() else {
                    return Err(ModelError::EngineInvariant {
                        what: format!(
                            "verify face 不足（需要 {} 档，实得 {}；检查 fleet_faces 预算）",
                            depth_candidates.len(),
                            verify_faces.len()
                        ),
                    });
                };
                verify_faces.push(f);
            }
        }
        let mut depth_graphs: Vec<DepthGraphs<D>> = Vec::new();
        let mut verify_fi_node = false;
        if boot.spec.depth > 0 && !verify_faces.is_empty() {
            let mut faces = verify_faces.into_iter();
            for depth in depth_candidates {
                let vface = faces.next().ok_or_else(|| ModelError::EngineInvariant {
                    what: format!("verify face 缺席（depth={depth}）"),
                })?;
                let (verify, fi_node) = Self::plan_verify(vface, &boot, t0, depth, 1).await?;
                phase.mark_info(
                    &format!("graph:verify(depth={depth})"),
                    session.face_mut().mem_info().await,
                );
                verify_fi_node |= fi_node;
                let Some(vg) = verify.as_ref() else {
                    if boot.spec.adaptive_depth {
                        return Err(ModelError::Msg(format!(
                            "[spec] adaptive_depth 要求 depth={depth} 的 verify 图捕获成功，\
                             但该档降级为 eager；请查图捕获日志/显存预算"
                        )));
                    }
                    depth_graphs.push(DepthGraphs {
                        depth,
                        verify: None,
                        fold: Vec::new(),
                        propose: Vec::new(),
                        fold_batch: Vec::new(),
                    });
                    continue;
                };
                // **单 fold**（S3 清理）：solo 兜底也走 slot-0 verify + 这张 fold；
                // 批路径用 `fold_batch`（绑批图记录 + `cu` 选段）。per-ring 的
                // `verify_ring`/`fold_ring` 已删除 —— propose 的 tap 走输入槽，
                // verify 图本身与 ring 无关（GDN 行/页表都是输入）。
                // **段归属（M5-a/M5-b；2026-12-16）**：propose 用 **MTP 块（blk.40）+
                // head/mixer**，这些权重只装在**末段** ⇒ propose 全在末段。
                // **fold 却必须两段都建**（M5-b 步①b）：fold 图只吃 **本段 GDN 池叶 +
                // 本段 verify 的 `r{i}` 记录块**（`plan_fold_family`），与 MTP/head 无关；
                // 而 verify-split 档两段的主池都没被 verify 推进（出态写影子）⇒
                // **首段没有 fold 图就无法把已接受前缀提交回主池**（旧判据把 fold
                // 一起划给末段，是 M5-a 的图面缺口）。
                let (fold, propose) = {
                    let f = Self::plan_fold_family(vg, &mut extra_faces, &boot, t0, depth).await?;
                    let p = if boot.role == owl_models::layers::qwen4::StageRole::First {
                        Vec::new()
                    } else {
                        Self::plan_propose_family(vg, &mut extra_faces, &boot, t0, depth).await?
                    };
                    (f, p)
                };
                phase.mark_info(
                    &format!("graph:fold+propose(depth={depth})"),
                    session.face_mut().mem_info().await,
                );
                if boot.spec.adaptive_depth {
                    // fold 自 2026-10-22 起是**单图覆盖全部 rows**（`mmax = depth`），
                    // 不再按 m 桶计数；旧校验 `fold.len() == depth` 会让 adaptive
                    // 在任何 depth 上 1/depth 硬拒（MTP d3 实测 1/3）。
                    let want_fold = 1;
                    // DFlash2 的 propose 是独立 `dflash` 图（按 ring 捕获、taps
                    // 由 `stage_propose_taps(ring, depth)` 从当前档 verify 输出
                    // 拷入），不走 MTP 的 `DepthGraphs.propose` 桶。
                    let want_propose = if boot.spec.mode == crate::spec::SpecMode::DFlash2
                        || boot.role == owl_models::layers::qwen4::StageRole::First
                    {
                        0
                    } else {
                        depth + 1
                    };
                    if fold.len() != want_fold || propose.len() != want_propose {
                        return Err(ModelError::Msg(format!(
                            "[spec] adaptive_depth depth={depth} 图族不完整：\
                             fold {}/{want_fold}，propose {}/{want_propose}；\
                             这是启动期硬失败，避免运行期半档回退",
                            fold.len(),
                            propose.len()
                        )));
                    }
                }
                depth_graphs.push(DepthGraphs {
                    depth,
                    verify,
                    fold,
                    propose,
                    fold_batch: Vec::new(),
                });
            }
        }
        if boot.spec.adaptive_depth && depth_graphs.len() != boot.spec.depth_candidates().len() {
            return Err(ModelError::Msg(format!(
                "[spec] adaptive_depth 需要全部 depth 图族，实得 {} / {}（主会话图未捕获？）",
                depth_graphs.len(),
                boot.spec.depth_candidates().len()
            )));
        }
        // ③a.5 **多路 spec verify 图族**（M2）的捕获**必须排在 dflash ring 图之后**：
        // `extra_faces.pop()` 是后进先出，M2 先占一个 face 会把 ring0/ring1 的
        // propose 图挤到别的 face 上（实测：ring1 草稿整轮全错、AL=1.00，
        // 且偶发 `跨账本块` 硬错）。见 ③b 末尾的捕获点。

        // ③b **DFlash2 propose 图族**（固定 depth = spec.depth；adaptive 只服务 MTP）。
        //
        // **每草稿 ring 一张图**：K/V 叶在捕获期被烘成该 ring 的物理视图，
        // 一张图无法跨 ring 复用。并发档（max_batch=2）下第二会话原先只能走
        // eager propose；其草稿路径在 115k 双流实测会全出 mask（AL=1.00），
        // 且 eager 明显慢于图。这里按 ring 捕获，执行期按 active.gdn_slot 选图。
        let dflash_rings = if boot.spec.mode == crate::spec::SpecMode::DFlash2 {
            boot.knobs.max_batch.max(1)
        } else {
            0
        };
        let mut dflash = Vec::with_capacity(dflash_rings);
        let mut dflash_select = Vec::with_capacity(dflash_rings);
        if let Some(vg) = depth_graphs
            .iter()
            .find(|g| g.depth == boot.spec.depth)
            .and_then(|g| g.verify.as_ref())
        {
            for ring in 0..dflash_rings {
                // S3 清理：tap 已是 propose 图的输入槽，这里只用 slot-0 verify
                // 做「5 个 tap 声明在场」的校验（不再烘块指针）。
                let taps: Vec<Bytes> = (0..5)
                    .map(|i| {
                        vg.output_block(&format!("tap{i}")).ok_or_else(|| {
                            ModelError::EngineInvariant {
                                what: format!("tap{i} 输出槽缺席(草稿档位不一致)"),
                            }
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                let dg = Self::plan_dflash(&taps, &mut extra_faces, &boot, t0, ring).await?;
                // ③c **切档 propose 收割图**(刀3;仅 rank0 且词表切档):
                // 吃本 ring dflash 图的 topk/sel_proj 输出块 + peer 候选输入槽
                // ⇒ 图内合并 + selector,输出 select 单缓冲。
                let ds = match (dg.as_ref(), boot.spec.drafter.as_ref()) {
                    (Some(g), Some(d))
                        if d.family() == crate::spec::SpecMode::DFlash2
                            && boot.model.logits_vocab() != boot.model.vocab_size()
                            && boot.tp.as_ref().map(|t| t.plan.rank()).unwrap_or(0) == 0 =>
                    {
                        Self::plan_dflash_select(g, &mut extra_faces, &boot, t0).await?
                    }
                    _ => None,
                };
                dflash.push(dg);
                dflash_select.push(ds);
            }
        }
        // ③b.3 **草稿子集头**（W22）：图捕获**之前**建好（图要把它烘进去）。
        let mut qwen4_head_pick: Option<crate::spec::DraftHeadPick> = None;
        if boot.spec.is_builtin_mtp() {
            qwen4_head_pick = Self::build_draft_head_subset(&mut session, &boot).await?;
        }
        // ③b.4 **Qwen4 内建 MTP 的草稿步图族**（W20 §38.10）：`t = m+1`，
        // 覆盖到**满载轮**（`m = depth`）⇒ 桶数 = depth+2（含 t=1 的链步）。
        // 与 MTP 的 attach 面同源（pool.qsa_mtp_cache / mtp_kv_leaf 在捕获期烘进图）。
        // index = t ∈ 1..=buckets（0 不用）；face 不够时该桶降级 eager（有 WARN）。
        let buckets = (boot.spec.depth.max(1) + 1)
            .clamp(3, crate::mem::BUILTIN_MTP_MAX_DEPTH + 1);
        let mut builtin_mtp: Vec<Option<GraphPlan<D>>> = (0..=buckets).map(|_| None).collect();
        if boot.spec.is_builtin_mtp() {
            for (t, slot) in builtin_mtp.iter_mut().enumerate().take(buckets + 1).skip(1) {
                let g = Self::plan_builtin_mtp_step(
                    &mut extra_faces,
                    &boot,
                    t0,
                    t,
                    qwen4_head_pick.as_ref(),
                )
                .await?;
                if g.is_some() {
                    owl_shared::log_info!("boot", "Qwen4 MTP 草稿步图捕获(t={t})");
                }
                *slot = g;
            }
        }
        // ③b.4b **一轮草稿的接力缓冲**（每步 4 B D2D 落一格，轮末一次 D2H 读全轮）
        let qwen4_draft_out = if boot.spec.is_builtin_mtp() {
            let d = boot.spec.depth.max(1);
            Some(
                session
                    .face_mut()
                    .alloc_uninit(Dtype::F32, d, "qwen4.draft_out")
                    .await?,
            )
        } else {
            None
        };
        // ③b.5 **多路 spec verify 图族**（M2；index = 批宽 W，T=W·depth1）。
        // 仅生产 depth、无词表切、max_batch≥2 时捕获；失败/缺席 ⇒ 该宽回落。
        // **为什么按宽各捕一张**：图行数 / 记录槽 / 注意力 scratch 都已定形，
        // 跨宽借图 = 行布局错位（M2 的 P0 家族）。调度只挑已捕的宽。
        // **刻意排在 dflash ring 图之后**：face 分配是 LIFO，先占位会改掉
        // ring 图的 face（见 ③a.5 注释）。
        let mut spec_batch_verify: Vec<Option<GraphPlan<D>>> = Vec::new();
        // **词表切档（`tp_vocab_split`）同样捕获**（2026-11-27）：批 verify 图
        // 与单 verify 图同源（`plan_verify`），切档时自带 `tokv`（本 rank 半表
        // max/idx）与 `cand` 槽；收割面在 host 用两 rank 的 `tokv`/`logits`/`cand`
        // 做逐行拼接（`stage_batch_all`）。旧门直接跳过捕获 ⇒ 生产档
        // （`tp_vocab_split = true`）的 M2 静默失效（只剩单 turn spec）。
        if crate::mem::M2_BATCH_VERIFY && boot.spec.depth > 0 && boot.knobs.max_batch >= 2 {
            spec_batch_verify = (0..=boot.knobs.max_batch).map(|_| None).collect();
            // 捕 **1 / 2 / 最大宽**（中间宽由调度落回 2 或 MAX）：W=1 让**单 turn
            // spec 也走同一条批路径**（统一执行模型：不再有 solo/batch 两套
            // 收割），2 与 MAX 让并发档有桶。每张批图一份捕获 slab。
            let mut widths = vec![1usize, 2usize];
            if boot.knobs.max_batch > 2 {
                widths.push(boot.knobs.max_batch);
            }
            widths.sort_unstable();
            widths.dedup();
            // **结构不变量**（2026-11-27 verify-split）：批 verify 图存在 ⇒
            // 该 depth 的单 verify 图必须存在。引擎的 `spec_verify_split` 用它
            // 判「主池是否被 verify 推进」；只有批图、没有单图会让回卷语义分叉
            // （capture/restore 二选一错）⇒ 宁可该 boot 不捕批图，回单 turn。
            let prod_verify_ok = depth_graphs
                .iter()
                .any(|d| d.depth == boot.spec.depth && d.verify.is_some());
            if prod_verify_ok {
                for w in widths {
                    spec_batch_verify[w] =
                        Self::plan_batch_verify(&mut extra_faces, &boot, t0, boot.spec.depth, w)
                            .await?;
                }
            } else {
                owl_shared::log_warn!(
                    "boot",
                    "depth={} 的单 verify 图缺席 ⇒ 不捕批 verify 图（verify-split 的捕获/回卷判据要求单图在场）",
                    boot.spec.depth
                );
            }
        }
        // ③b.6 **M2 批记录直折图**（2026-11-27）：记录槽直接绑上一步批 verify 图的
        // `r{i}`（2·rows_per 行）⇒ 批轮 stage **不再搬 384×2 条记录**（实测 2.6ms/轮），
        // 回放时用输入槽 `cu=[lo, lo+rows]` 选本 turn 那一段。
        // 同一张核在批 verify 里已被验证能吃两段 varlen（`cu=[0,8,16]`），此处只是
        // 把"段起点"从 0 挪到 rows_per —— 语义同源。
        let fold_batch = if crate::mem::M2_BATCH_VERIFY && !spec_batch_verify.is_empty() {
            let depth = boot.spec.depth;
            let n_rec = boot.pool.gdn_count() * owl_shared::config::SPEC_FOLD_RECORDS_PER_LAYER;
            let mut fam: Vec<Option<GraphPlan<D>>> =
                (0..spec_batch_verify.len()).map(|_| None).collect();
            for (w, bg) in spec_batch_verify.iter().enumerate() {
                let Some(bg) = bg.as_ref() else { continue };
                let mut rec_blks: Vec<Bytes> = Vec::with_capacity(n_rec);
                for i in 0..n_rec {
                    let b = bg.output_block(&format!("r{i}")).ok_or_else(|| {
                        ModelError::EngineInvariant {
                            what: format!("批 verify 图 r{i} 输出槽缺席(直折图装配)"),
                        }
                    })?;
                    rec_blks.push(b);
                }
                let mut f = Self::plan_fold_family_from(
                    &rec_blks,
                    &mut extra_faces,
                    &boot,
                    t0,
                    depth,
                    w * (depth + 1),
                )
                .await?;
                fam[w] = f.pop();
            }
            Some(fam)
        } else {
            None
        };
        // ③.5 **合批 decode 图**(B5.1 M1b):T = max_batch 定形,行 = 会话。
        // 捕获失败只降级本环(eager 臂仍在执行器里),不连锁。
        let batch = if boot.knobs.max_batch > 1 {
            match bface_src {
                None => {
                    owl_shared::log_warn!("batch", "合批图:face_clone 不可用 ⇒ 走 eager 臂");
                    None
                }
                Some(bf) => match Self::plan_batch_decode(bf, &boot, t0).await {
                    Ok((g, outcome)) => {
                        if let PlanOutcome::EagerFallback { reason } = &outcome {
                            owl_shared::log_warn!("batch", "合批图捕获降级为 eager:{reason}");
                        }
                        Some(g)
                    }
                    Err(e) => {
                        owl_shared::log_warn!("batch", "合批图装配失败(回 eager):{e}");
                        None
                    }
                },
            }
        } else {
            None
        };
        phase.mark_info("graph:batch", session.face_mut().mem_info().await);
        // **现役臂自证**(2026-10-16 立;2026-10-18 改**事实位**)。
        // ⚠️ 判据 = 建树期"FI 面是否真登记"(`*_fi_node`),**不是旋钮** ——
        // 按旋钮猜曾把"FI 根本没进图、跑的是回落臂"报成 "FI(单图)"(坑册 §58)。
        {
            // 报法 = **请求臂 + 节点事实**:`fi(图内FI)` = 臂是 fi 且图里真有 FI 槽;
            // 若臂是 fi 但没有 `(图内FI)` 后缀 ⇒ 图/层两套真源打架(单键化前的
            // 静默坑),这一行直接暴露。
            let arm = |fi_node: bool, want: &str| -> String {
                if fi_node {
                    format!("{want}(图内FI)")
                } else {
                    want.to_string()
                }
            };
            let kv_label = if boot.pool.geom.is_int8() {
                "int8"
            } else if boot.pool.geom.is_fp8() {
                "fp8"
            } else {
                "f16"
            };
            owl_shared::log_info!(
                "boot",
                "现役臂: prefill={} | verify={} | decode={} | spec=depth{} | kv={}",
                if boot.pool.geom.is_int8() {
                    "int8"
                } else if boot.knobs.env.attn.fi {
                    "FI"
                } else {
                    "自研读核"
                },
                arm(verify_fi_node, boot.knobs.env.attn.verify_arm.as_str()),
                arm(decode_fi_node, boot.knobs.env.attn.decode_arm.as_str()),
                boot.spec.depth,
                kv_label,
            );
        }
        // **图显存总账**(2026-10-16;user 令"先归因"):所有已捕获图的 slab
        // 容量合计 —— 此前只有非 piecewise 的图能对上账(每条 `slab 定尺`),
        // 而 piecewise 的 34 条段 slab 在日志里完全不可见 ⇒ 归因靠猜。
        // 口径 = 各图 `graph_begin` 真分配容量(定尺 hint)之和。
        {
            let mb = |v: usize| v >> 20;
            let s = session.slab_bytes();
            let v: usize = depth_graphs
                .iter()
                .filter_map(|g| g.verify.as_ref())
                .map(|g| g.slab_bytes())
                .sum();
            let fo: usize = depth_graphs
                .iter()
                .flat_map(|g| g.fold.iter())
                .map(|g| g.slab_bytes())
                .sum();
            let fb: usize = fold_batch
                .as_ref()
                .map(|v| {
                    v.iter()
                        .filter_map(|o| o.as_ref())
                        .map(|g| g.slab_bytes())
                        .sum()
                })
                .unwrap_or(0);
            let pr: usize = depth_graphs
                .iter()
                .flat_map(|g| g.propose.iter())
                .map(|g| g.slab_bytes())
                .sum();
            let bv: usize = spec_batch_verify
                .iter()
                .flatten()
                .map(|g| g.slab_bytes())
                .sum();
            let n_fold: usize = depth_graphs.iter().map(|g| g.fold.len()).sum();
            let n_propose: usize = depth_graphs.iter().map(|g| g.propose.len()).sum();
            let df: usize = dflash.iter().flatten().map(|g| g.slab_bytes()).sum();
            let dfs: usize = dflash_select.iter().flatten().map(|g| g.slab_bytes()).sum();
            let total = s + v + fo + fb + pr + bv + df + dfs;
            owl_shared::log_info!(
                "boot",
                "slab 总账:session {}MiB + verify {}MiB + fold {}MiB({}) + batch-fold {}MiB + propose {}MiB({}) + batch-verify {}MiB + dflash {}MiB = {}MiB(Σ 已捕获图)‖ 引擎账 vram::live={}MiB(含池/权重/全部真分配)",
                mb(s),
                mb(v),
                mb(fo),
                n_fold,
                mb(fb),
                mb(pr),
                n_propose,
                mb(bv),
                mb(df + dfs),
                mb(total),
                owl_shared::vram::live_bytes() >> 20,
            );
            // **预算对账**(B1,2026-10-17;2026-12-02 改口径):池上限在**捕获之前**
            // 按 `planned_graph_slab_mb`(图族计数上界 × 单图档)扣过预留;
            // `GRAPH_SLAB_BUDGET` 只是 memory_components 的捕获前占位,捕获后
            // 已被实测回填。因此这里必须和**实际开池预留**比,拿历史常数比会在
            // DFlash2 d7(400MiB 预留 / 384MiB 实测)上产生假 WARN。
            let budget = (boot.planned_slab_mb as usize) << 20;
            let mbf = |v: usize| v as f64 / 1048576.0;
            if total > budget {
                owl_shared::log_warn!(
                    "boot",
                    "⚠️ 图 slab 预算对账:实测 {:.1}MiB > 开池预留 {}MiB(+{:.1}MiB,图族计数上界失准)⇒ 池上限可能偏大(请求级 OOM 风险):校准 planned_graph_slab_mb(engine.rs) 的图数与单图档,或下调 max_context_length / per_tok",
                    mbf(total),
                    boot.planned_slab_mb,
                    mbf(total - budget),
                );
            } else {
                owl_shared::log_info!(
                    "boot",
                    "图 slab 预算对账:实测 {:.1}MiB ≤ 开池预留 {}MiB(余量 {:.1}MiB ✓)",
                    mbf(total),
                    boot.planned_slab_mb,
                    mbf(budget - total),
                );
            }
        }
        // 批记录直折图挂到**生产 depth**（批 verify 图只按 `boot.spec.depth` 捕获）
        let mut depth_graphs = depth_graphs;
        if let Some(fb) = fold_batch {
            if let Some(g) = depth_graphs.iter_mut().find(|g| g.depth == boot.spec.depth) {
                g.fold_batch = fb;
            } else {
                owl_shared::log_warn!(
                    "boot",
                    "批记录直折图捕获成功但生产 depth {} 不在图族中 ⇒ 丢弃（退回搬记录）",
                    boot.spec.depth
                );
            }
        }
        Ok(Self {
            session,
            capture_outcome,
            depths: depth_graphs,
            batch,
            spec_batch_verify,
            dflash,
            dflash_select,
            builtin_mtp,
            qwen4_head_pick,
            qwen4_draft_out,
        })
    }

    /// ① 主会话图(槽 → 整模单树;状态句柄捕获,模型 Arc 共享)。
    /// 捕获期禁 Htod:常量标量走持久槽;KV/GDN 双槽分立 ——
    /// KV 槽 = 本 token 自己的格子(窗 = [slot-kv_len+1, slot],随步进;
    /// 2026-09-26 窗口语义探针定谳:slots 恒 0 读块外垃圾行);
    /// GDN 槽 = 序列状态格,turn 内恒 0(递推状态按序列累积)。
    /// **已捕获图族的 slab 总字节**(实测;session/verify/fold/propose/dflash)。
    ///
    /// 与 boot 日志“slab 总账”同口径 —— `MemoryPlan` 的 GraphSlab 项
    /// 在捕获后用它回填；开池前的预留上界见 `engine::planned_graph_slab_mb`。
    /// **M2 图族必须全算**（2026-11-27）：`fold_batch` / `spec_batch_verify`
    /// 都是**长期持有**的捕获 slab；旧实现漏掉它们 ⇒ 4 并发档漏记 GB 级、
    /// 池按虚假额度开满 ⇒ 首请求 OOM。（per-ring `verify_ring`/`fold_ring`
    /// 已在 S3 清理中删除。）
    pub(crate) fn slab_bytes(&self) -> usize {
        let session = self.session.slab_bytes();
        let verify: usize = self
            .depths
            .iter()
            .filter_map(|g| g.verify.as_ref())
            .map(|g| g.slab_bytes())
            .sum();
        let fold: usize = self
            .depths
            .iter()
            .flat_map(|g| g.fold.iter())
            .map(|g| g.slab_bytes())
            .sum();
        let fold_batch: usize = self
            .depths
            .iter()
            .flat_map(|g| g.fold_batch.iter().filter_map(|o| o.as_ref()))
            .map(|g| g.slab_bytes())
            .sum();
        let propose: usize = self
            .depths
            .iter()
            .flat_map(|g| g.propose.iter())
            .map(|g| g.slab_bytes())
            .sum();
        let batch_verify: usize = self
            .spec_batch_verify
            .iter()
            .flatten()
            .map(|g| g.slab_bytes())
            .sum();
        let dflash: usize = self.dflash.iter().flatten().map(|g| g.slab_bytes()).sum();
        let dflash_select: usize = self
            .dflash_select
            .iter()
            .flatten()
            .map(|g| g.slab_bytes())
            .sum();
        session + verify + fold + fold_batch + propose + batch_verify + dflash + dflash_select
    }

    /// **face 句柄克隆**(诊断/投影面出口:`GET /debug/blocks` 的 GPU 命令通道;
    /// 取主会话图的 face —— 克隆 = 同一个 actor 的另一个发送端)
    pub fn face_clone(&self) -> Option<D> {
        self.session.face_clone()
    }

    /// **设备上下文面**(生命周期节点 N1/N4/N5 用):主会话图的 face。
    ///
    /// 为什么改这一个就够:`DeviceHandle` 的 owner/class 上下文是 `Arc<Mutex<..>>`
    /// **共享**的(face_clone 出来的句柄与本体同源)⇒ 图族每张图各持一个句柄,
    /// 但设一次即全族生效(逐个设 = 漏设的温床)。
    pub(crate) fn dev_ctx_face_mut(&mut self) -> &mut D {
        self.session.face_mut()
    }

    /// 主会话图 face 的只读面(诊断计数:`hook_fail`/窗栈)
    pub(crate) fn dev_ctx_face(&self) -> &D {
        self.session.face_ref()
    }

    /// main 侧签名(V1c 宿主标量槽):额外返回 FI 断点臂的 `ctx_total` 槽
    async fn plan_session(
        face: D,
        boot: &FleetBoot<'_>,
        t0: T,
    ) -> Result<(GraphPlan<D>, PlanOutcome, bool)> {
        let env = boot.env;
        let tp = boot.tp.clone();
        let pool = boot.pool;
        let dims = boot.dims;
        let model = Arc::clone(&boot.model);
        let rp = boot.rope.clone();
        // **本 rank 的 logits 宽度**(P1.1 词表切档 = 半表;未切档 = 全词表):
        // decode 图的 logits 槽宽、设备 argmax 的 stride 都读它 ——
        // `vocab_size()` 仍是词表全量(embed/tokenizer 面用)。
        let vocab = boot.model.logits_vocab();
        let vocab_full = boot.model.vocab_size();
        let knobs = boot.knobs;
        let stage_role = boot.role;
        // **段事实**（PP）：hc 条流 × hidden = 段间载荷的行宽。
        // `Last` 必须有 Qwen4 的 hc 几何（其它模型 v1 不接层切）。
        let hc_facts = boot
            .model
            .as_any()
            .downcast_ref::<owl_models::layers::qwen4::Qwen4Model>()
            .map(|m| (m.hc(), m.hidden()));
        if stage_role != owl_models::layers::qwen4::StageRole::Whole && hc_facts.is_none() {
            return Err(owl_iface::contract::ModelError::Msg(
                "decode 图: layer split 只接 Qwen4（hc 几何缺失）".into(),
            ));
        }
        let hc_n = hc_facts.map(|(hc, _)| hc).unwrap_or(0);
        let hc_cols = hc_facts.map(|(hc, h)| hc * h).unwrap_or(0);
        // **候选槽**(2026-10-26;2026-10-31 扩到单卡):
        // - 词表切档:恒捕获 —— topk32 每轮 ~60µs/rank(0.2–0.4%),换来
        //   "请求级 temp>0 在 greedy flavor 上也不再回退 4MB logits";
        // - **单卡 + 采样档**(2026-10-31):同样捕获。原先这里 god 给了
        //   `head_split` ⇒ 单卡采样只能每步回读**整行 logits**(verify 是
        //   `depth1` 行)⇒ 实测 **89.6 → 67 t/s(-25%)**。候选槽一开,
        //   回读量从 `depth1 × vocab × 4B` 降到 `2 × depth1 × 32 × 4B`。
        // - 单卡 + greedy:不捕获(纯贪心不采样,不该付那 50µs)。
        let head_split = vocab != boot.model.vocab_size();
        let cand_on = head_split || knobs.sampler_enabled;
        // 本 rank 半表在全局词表里的起点(rank0=0 / rank1=half)。候选索引
        // 保持 local(host 合并照旧加偏移),只有设备端惩罚查历史时用全局 id。
        let vocab_offset = if head_split {
            vocab * boot.tp.as_ref().map(|t| t.plan.rank()).unwrap_or(0)
        } else {
            0
        };
        // taps 层号表(闭包 'static ⇒ Arc 持有;单一事实源 = SpecRuntime)
        let tap_ids = std::sync::Arc::clone(&boot.spec.dflash_tap_ids);
        let kv_caches = pool.kv_caches();
        let int8_planes: Vec<_> = (0..kv_caches.len())
            .map(|i| pool.kv_int8_planes(i))
            .collect();
        let gdn_caches = pool.gdn_caches();
        let bt_leaf = pool.bt_leaf();
        let bt_swa = pool.bt_swa_leaf();
        // **QSA（Qwen4）**：每层 cache + top-k 的 gmax。None = 本模型无 QSA
        // （槽/接线整体不出现，图拓扑与历史逐字节一致）。
        let qsa_kvs = pool.qsa_layer_caches();
        let qsa_gmax = pool.qsa_gmax();
        let qsa_on = qsa_kvs.is_some();
        let qsa_nb = pool.geom.nb;
        // **PLE（Qwen4）**：conv 状态叶（池）+ emb 宽度（模型层事实）。
        let ple_states = pool.ple_states();
        let ple_embed = boot
            .model
            .as_any()
            .downcast_ref::<owl_models::layers::qwen4::Qwen4Model>()
            .and_then(|m| m.ple())
            .map(|p| p.embed_dim());
        let ple_on = ple_embed.is_some();
        let ple_e = ple_embed.unwrap_or(0);
        let swa_layers: Vec<bool> = (0..pool.kvs().len()).map(|i| pool.kv_is_swa(i)).collect();
        let has_swa = pool.kv_has_swa();
        let attn_v2 = pool.attn_v2_scratch();
        // XQA 裸 decode 面(2026-10-13 ②):池常量件 + 两个图输入槽
        // (`xqa_seq` = kv_len 的 **u32 位型** —— 核按 `const uint32_t*` 读,
        //  直接写 f32 数值会拿到浮点位型;`xqa_sem` = 每轮写零)。
        // 槽只在 `decode_xqa` 开时才加 ⇒ 关时图拓扑与历史一致(零影响)。
        let xqa_decode_on = matches!(
            knobs.env.attn.decode_arm,
            owl_shared::config::DecodeArm::Xqa
        );
        let xqa_decode_ctx = if xqa_decode_on { pool.xqa_ctx() } else { None };
        let xqa_dec_sem_n = if xqa_decode_on { pool.xqa_sem_n() } else { 0 };
        // B4:decode 图 taps(DFlash2 降级期逐 token 草稿同步的取数面;
        // tapped_hidden 零额外计算,
        // 仅多 5 个 [1,hidden] 输出槽写;非 dflash 走原 forward(拓扑不变)
        let decode_taps = boot.spec.dflash_tap_count > 0;
        // **Qwen4 MTP 的 `h` 出口**（W20/W1）:verify 层的末层 4-stream 残差
        // (final mixer **之前**)是下一链步的种子。裸 decode 也要 —— 首轮
        // 草稿器探测路会拿单步 h 做草稿。0 = 本档非 Qwen4 MTP。
        let mtp_h_cols = boot.spec.builtin_mtp_h;
        let fi_kcv: (Vec<TensorOps>, Vec<TensorOps>) = kv_caches.iter().cloned().unzip();
        // **滑窗层的环页表**(boot 期写死的位型块;静态内容 ⇒ 不必图输入槽,
        // 直接按块地址烘)。`None` = 本档无滑窗层(Qwen 等);有滑窗层但缺块 ⇒
        // 模型侧毒化(不静默)。
        let fi_ring = pool.fi_ring_leaf();
        // **图档单图烘 plan 档**(2026-10-18;`[dispatch] fi_plan_bake`):
        // Some(ctx) = decode **不进 piecewise**,FI 核留图内,且喂 FI 的
        // `ctx_total` 用该上界烘死 ⇒ 烘出的调度表按上界枚举工作项(运行期
        // `chunk_start/end = min(.., kv_len)` 夹取;T=1 实测与逐 ctx 表同误差带)。
        // 上界必须 ≥ 任何可能出现的 ctx(否则表的工作项数 < 运行期 chunk 数 ⇒
        // V1 那个 stride 错),由配置校验拒启兜底。
        let plan_bake: Option<usize> = knobs.fi_plan_bake;
        // **单键臂 → 闭包常量**(2026-10-21 合并):闭包捕获 'static ⇒ 先取值
        let dfi_on = knobs.env.attn.decode_arm.uses_fi();
        let fi_nb = pool.geom.nb;
        // **臂事实位**(2026-10-18,同 verify 律):decode 侧 FI 面是否真登记。
        let dfi_node_seen = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let dfi_node_seen_c = dfi_node_seen.clone();
        let forward = move |sc: &PlanCtx| -> Result<()> {
            // FI 面持有处(活得比 ctx 长:FiPrefillCtx 借它们)
            let fi_tensors: (TensorOps, TensorOps, TensorOps, TensorOps);
            let ids = sc.input("frontier")?;
            let pos = sc.input("pos")?;
            let kv_len = sc.input("kv_len")?;
            let kv_slot = sc.input("kv_slot")?;
            let kv_slot_swa = sc
                .input_opt("kv_slot_swa")?
                .unwrap_or_else(|| kv_slot.clone());
            let bt_swa = bt_swa.clone().unwrap_or_else(|| bt_leaf.clone());
            let gdn_slot = sc.input("gdn_slot")?;
            // **QSA 步表**（T=1，W 固定 1 槽；无完成 group 时 work_slot=PAD ⇒
            // 压缩核整块跳过）。形状固定 ⇒ 捕获安全；内容每步由
            // `decode_step_inputs` 用 f32 位型写槽。
            let qsa_t2r = sc.input_opt("qsa_t2r")?;
            let qsa_lpos = sc.input_opt("qsa_lpos")?;
            let qsa_vis = sc.input_opt("qsa_vis")?;
            let qsa_wseq = sc.input_opt("qsa_wseq")?;
            let qsa_wgroup = sc.input_opt("qsa_wgroup")?;
            let qsa_wslot = sc.input_opt("qsa_wslot")?;
            let qsa_wpos = sc.input_opt("qsa_wpos")?;
            let qsa_base = sc.input_opt("qsa_base")?;
            let qsa_qstart = sc.input_opt("qsa_qstart")?;
            let qsa_bt_u32 = sc.input_opt("qsa_bt_u32")?;
            let qsa_bt_f32 = sc.input_opt("qsa_bt_f32")?;
            let ple_emb = sc.input_opt("ple_emb")?;
            let ple_slots = sc.input_opt("ple_slots")?;
            let ts_buf = sc.input_opt("ts_buf")?;
            // **B-3d 选择层视图**(`select_decode`;方案 A):页表与上下文长走
            // **图输入槽** —— 每轮由引擎写"选中页 ++ 新生成尾部"。
            // 为何必须走输入槽(而不是池里那块视图页表):图烘的是**指针**,
            // 池块指针虽稳,但 xqa_pt 的教训是「页表内容必须每轮可换」——
            // 输入槽正是为此存在(§7.6)。
            let sel_pt = sc.input_opt("sel_pt")?;
            let sel_len = sc.input_opt("sel_len")?;
            let (bt_step, len_step) = match (sel_pt, sel_len) {
                (Some(pt), Some(l)) => (pt, l),
                _ => (bt_leaf.clone(), kv_len.clone()),
            };
            let kvs_step: Vec<KvBuffers> = kv_caches
                .iter()
                .enumerate()
                .map(|(i, (k, v))| KvBuffers {
                    k_cache: k.clone(),
                    v_cache: v.clone(),
                    slots: if swa_layers[i] {
                        kv_slot_swa.clone()
                    } else {
                        kv_slot.clone()
                    },
                    kv_lens: len_step.clone(),
                    block_tables: if swa_layers[i] {
                        bt_swa.clone()
                    } else {
                        bt_step.clone()
                    },
                    int8: int8_planes[i].clone(),
                })
                .collect();
            let gdns_step: Vec<GdnBuffers> = gdn_caches
                .iter()
                .map(|g| GdnBuffers {
                    conv_q: g.conv_q.clone(),
                    conv_k: g.conv_k.clone(),
                    conv_v: g.conv_v.clone(),
                    rec: g.rec.clone(),
                    slots: gdn_slot.clone(),
                })
                .collect();
            let mut ctx = ForwardCtx::model_decode(1, &pos, &kvs_step, &rp, &gdns_step);
            let qsa_tables = match (
                &qsa_t2r,
                &qsa_lpos,
                &qsa_vis,
                &qsa_wseq,
                &qsa_wgroup,
                &qsa_wslot,
                &qsa_wpos,
                &qsa_base,
                &qsa_qstart,
                &qsa_bt_u32,
                &qsa_bt_f32,
                qsa_gmax,
            ) {
                (
                    Some(t2r),
                    Some(lpos),
                    Some(vis),
                    Some(wseq),
                    Some(wgroup),
                    Some(wslot),
                    Some(wpos),
                    Some(base),
                    Some(qstart),
                    Some(bt_u32),
                    Some(bt_f32),
                    Some(gmax),
                ) => Some(owl_models::layers::qwen4::qsa::QsaStepTables {
                    token_to_req: t2r,
                    logical_pos: lpos,
                    visible: vis,
                    work_seq: wseq,
                    work_group: wgroup,
                    work_slot: wslot,
                    work_pos: wpos,
                    seq_base: base,
                    query_start: qstart,
                    block_table_u32: bt_u32,
                    block_table_f32: bt_f32,
                    gmax,
                    // 图内 W 冻结（回放期可见量会变；缩 W 只服务 eager prefill）
                    w_cap: None,
                }),
                _ => None,
            };
            if let Some(kv) = qsa_kvs.as_deref() {
                ctx.qsa_kvs = Some(kv);
            }
            if let Some(t) = qsa_tables.as_ref() {
                ctx.qsa_tables = Some(t);
            }
            let ple_run = match (
                &ple_emb,
                &ple_slots,
                ple_states.as_ref().and_then(|v| v.first()),
            ) {
                (Some(e), Some(s), Some(st)) => Some(owl_models::layers::qwen4::ple::PleRun {
                    emb: e.clone(),
                    state: st.clone(),
                    slots: s.clone(),
                    state_cand: None,
                }),
                _ => None,
            };
            if let Some(r) = ple_run.as_ref() {
                ctx.ple = Some(r);
            }
            ctx.env = env; // 捕获期烘焙(图闭包 env 定格;回放沿用)
            ctx.ts_buf = ts_buf; // 刀D 时间戳探针(None = 关)
            ctx.attn_v2 = attn_v2.clone(); // v2 分页 decode scratch(None = v1)
                                           // XQA 裸 decode 臂(2026-10-13 ②):面 = pool 常量件 + 图输入 seq/sem
                                           // (sem 走输入槽的正解见工单 §2.7 —— 禁跨账本 memset 命令)
            if let Some(x) = xqa_decode_ctx.as_ref() {
                let seq_in = sc.input("xqa_seq")?;
                let pt_in = sc.input("xqa_pt")?;
                let sem_in = sc.input("xqa_sem")?;
                ctx.xqa = Some(owl_models::module::XqaVerifyCtx {
                    // 页表 = 输入槽(由核侧每轮写会话真链);verify 图同款
                    page_table: pt_in,
                    seq_lens: seq_in,
                    mask: x.mask.clone(),
                    semaphores: sem_in,
                    scratch: x.scratch.clone(),
                    q_seq_len: 1,
                    max_context_length_len: x.max_context_length_len,
                    sm_count: x.sm_count,
                });
            }
            // **FI 图内臂**(session/T=1;W3 转正 + W5 收口):表四件套槽 → U32
            // 视图 + FiPrefillCtx + `ctx_total` 烘上界;当步**精确**表由引擎在
            // 窗外族虚拟算子 `flashinfer_fi_plan_sync` 刷(图不烘表)。
            // ⚠️ 门 = **两件套都在场**(`dfi_on` + `plan_bake`):缺上界 ⇒ 本树
            // **不**换 FI 臂(回落 v2/XQA),而不是拿占位 ctx 烘表 —— 后者是
            // "文本连贯但错"的历史来源;校验层另有"FI 臂 ⇒ bake 在场"拒启门。
            if let (true, Some(bake)) = (dfi_on, plan_bake) {
                ctx.fi_plan_ctx = Some(bake);
                let blk_id = |t: &TensorOps| -> Result<u64> {
                    match t.op() {
                        owl_models::ops::Op::Block { id } => Ok(*id),
                        _ => Err(owl_iface::contract::ModelError::Msg(
                            "FI 表槽非块叶(内部契约违例)".into(),
                        )),
                    }
                };
                let (q_cu_t, idx_t, ind_t, ll_t) = (
                    TensorOps::of_block(blk_id(&sc.input("fi_q_cu")?)?, Dtype::U32, vec![2]),
                    TensorOps::of_block(blk_id(&sc.input("fi_indices")?)?, Dtype::U32, vec![fi_nb]),
                    TensorOps::of_block(blk_id(&sc.input("fi_indptr")?)?, Dtype::U32, vec![2]),
                    TensorOps::of_block(blk_id(&sc.input("fi_last_len")?)?, Dtype::U32, vec![1]),
                );
                fi_tensors = (q_cu_t, idx_t, ind_t, ll_t);
                ctx.fi = Some(FiPrefillCtx {
                    kcs: &fi_kcv.0,
                    vcs: &fi_kcv.1,
                    q_cu: &fi_tensors.0,
                    indices: &fi_tensors.1,
                    // 滑窗层 decode/verify 的环页表(静态块 ⇒ 每步零抖动)
                    indices_swa: fi_ring.as_ref(),
                    indptr: &fi_tensors.2,
                    last_len: &fi_tensors.3,
                });
                dfi_node_seen_c.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            // B4:降级期取数面 —— tapped_hidden 拿末层 hidden + 5 层 taps
            // (零额外前向;l m_head 与 forward 同式)。非 dflash 原路(位等价)
            // **W20/W1**:Qwen4 MTP 档额外走 `last_hidden_with_mtp_h`（同一条前向
            // 的两个出口）⇒ 多一个 `mtp_h` 输出槽；与 taps 互斥（一个档只有一族）。
            // **段入口（Last）**：4 条 h 槽 → `ctx.hc`（模型在 forward_streams
            // 起点消费；head 路径、mtp_h 出口、图拓扑都不分叉）。
            let hc_in: Option<Vec<TensorOps>> =
                if stage_role == owl_models::layers::qwen4::StageRole::Last {
                    Some(
                        (0..hc_n)
                            .map(|i| sc.input(&format!("h{i}")))
                            .collect::<Result<Vec<_>>>()?,
                    )
                } else {
                    None
                };
            if let Some(v) = hc_in.as_ref() {
                ctx.hc = Some(v.as_slice());
            }
            // **段出口（First）**：只出 4 条流（无 head/token）。整模路径逐字不变。
            let tree = if stage_role == owl_models::layers::qwen4::StageRole::First {
                let streams = model.streams_from_ids(&ids, &ctx)?;
                // **每流落成独立块**：HC 融合路径的 4 条流是**同一块**的视图
                // （`block.len = hc*hidden`），而输出槽的落账/段间 D2H 按块首
                // 读 —— 视图会让 h1..h3 读到别人的列。`concat_rows` 单入 =
                // 逐字节拷贝（f16 恒等），4 行 × 8 KiB/步，成本可忽略。
                for (i, s) in streams.iter().enumerate() {
                    let one = owl_models::layers::concat_rows(&[s], ctx.tokens, dims.hidden);
                    sc.output(format!("h{i}"), &one)?;
                }
                return Ok(());
            } else if mtp_h_cols > 0 {
                let q4 = model
                    .as_any()
                    .downcast_ref::<owl_models::layers::qwen4::Qwen4Model>()
                    .ok_or_else(|| {
                        owl_iface::contract::ModelError::Msg(
                            "decode 图: spec.draft=mtp 但主模型不是 Qwen4Model".into(),
                        )
                    })?;
                let (hidden, h_hc) = q4.last_hidden_with_mtp_h(&ids, &ctx);
                sc.output("mtp_h", &h_hc)?;
                model.embed().lm_head_matmul(&hidden, &ctx.env.gguf)
            } else if decode_taps {
                let (hidden, taps) = model.tapped_hidden(&ids, &ctx, tap_ids.as_slice());
                for (i, t) in taps.iter().enumerate() {
                    sc.output(format!("tap{i}"), t)?;
                }
                model.embed().lm_head_matmul(&hidden, &ctx.env.gguf)
            } else {
                model.forward(&ids, &ctx)
            };
            // E3 设备采样:token = argmax(logits)(f32 数值过线,契约 5)
            // ⚠️ P1.1:stride = **本 rank 的 logits 宽度**(词表切档 = 半表);
            // 用全量 `vocab_size()` 会跨行读(越界)。半表档的 token 只是**局部**
            // argmax —— 消费面走 host 拼接(见 `Engine::read_full_logits`)。
            let tok = owl_models::ops::argmax_f32idx(&tree, vocab, 0);
            sc.output("token", &tok)?;
            sc.output("logits", &tree)?;
            // **候选采样槽**(2026-10-26):裸 decode 采样不再回读整行 logits。
            // 槽恒随词表切捕获(请求级 temp 可在 greedy flavor 上打开采样);
            // 设备端 rep_penalty 也吃同一切档门,固定 hist/penalty 槽。
            if cand_on {
                let rep_bits = sc.input("pen_rep_bits")?;
                let out_bits = sc.input("pen_out_bits")?;
                let out_counts = sc.input("pen_out_counts")?;
                let pen = sc.input("pen_scalars")?;
                let drafts = sc.input("pen_drafts")?;
                let cand = owl_models::ops::topk32_of_logits(
                    &tree,
                    &rep_bits,
                    &out_bits,
                    &out_counts,
                    &pen,
                    &drafts,
                    1,
                    owl_models::layers::dflash2::TOPK_NPARTS,
                    vocab_offset,
                    0,
                );
                sc.output("cand", &cand)?;
            }
            Ok(())
        };

        let desc = GraphPlanDesc {
            inputs: {
                let mut v = vec![
                    InputSlot::f32("frontier", 1),
                    InputSlot::f32("pos", 1),
                    InputSlot::f32("kv_len", 1),
                    InputSlot::f32("kv_slot", 1),
                    InputSlot::f32("gdn_slot", 1).init(vec![0.0]),
                ];
                // **段入口槽**（PP 末段）：4 条 HC 流（f16，[1, hidden]）。
                // 首段/整模不出现 ⇒ 图拓扑与历史逐字节一致。
                if stage_role == owl_models::layers::qwen4::StageRole::Last {
                    let h = hc_cols / hc_n.max(1);
                    for i in 0..hc_n {
                        v.push(InputSlot::f16(format!("h{i}"), h).shape(vec![1, h]));
                    }
                }
                if has_swa {
                    v.push(InputSlot::f32("kv_slot_swa", 1));
                }
                // **QSA 步表槽**（decode T=1）：W 固定 1 槽（PAD = u32::MAX ⇒
                // 压缩核跳过），页表 [1, nb]（与 builds_metadata 的 stride 同源）。
                if ple_on {
                    // emb 由**窗外**查表核写槽（f16，每步 4KB）；slots 走常规
                    // f32 装填（与 GDN 同源槽号）。槽指针稳定 ⇒ 捕获安全。
                    v.push(InputSlot::f16("ple_emb", ple_e).shape(vec![1, ple_e]));
                    v.push(InputSlot::f32("ple_slots", 1).rank1());
                }
                if qsa_on {
                    v.push(InputSlot::u32("qsa_t2r", 1).rank1());
                    v.push(InputSlot::u32("qsa_lpos", 1).rank1());
                    v.push(InputSlot::u32("qsa_vis", 1).rank1());
                    v.push(InputSlot::u32("qsa_wseq", 1).rank1());
                    v.push(InputSlot::u32("qsa_wgroup", 1).rank1());
                    v.push(
                        InputSlot::u32("qsa_wslot", 1)
                            .rank1()
                            .init(vec![f32::from_bits(u32::MAX)]),
                    );
                    v.push(InputSlot::f32("qsa_wpos", 1).rank1());
                    v.push(InputSlot::u32("qsa_base", 1).rank1());
                    v.push(
                        InputSlot::u32("qsa_qstart", 2)
                            .rank1()
                            .init(vec![0.0, f32::from_bits(1)]),
                    );
                    v.push(InputSlot::u32("qsa_bt_u32", qsa_nb).shape(vec![1, qsa_nb]));
                    v.push(InputSlot::f32("qsa_bt_f32", qsa_nb).shape(vec![1, qsa_nb]));
                }
                if xqa_dec_sem_n > 0 {
                    v.push(InputSlot::f32("xqa_seq", 1).init(vec![0.0]));
                    v.push(InputSlot::f32("xqa_sem", xqa_dec_sem_n).init(vec![0.0; xqa_dec_sem_n]));
                    // XQA **页表必须走输入槽**(每轮写会话真页链):
                    // 常量恒等链 0..nb 只在"单会话独占池(块从 0 起)"时成立;
                    // 多会话(agent:每请求新会话,块链从空闲链续)会让 XQA
                    // 整段读到**别家 KV** —— 实测"答上一题"(§7.6 定谳,
                    // 2026-10-14)。init 保留恒等链(单会话行为不变);
                    // 槽尺寸 = 池 nb(与会话链上界一致,尾部补零)
                    v.push(
                        InputSlot::f32("xqa_pt", pool.geom.nb).init(
                            (0..pool.geom.nb)
                                .map(|i| f32::from_bits(i as u32))
                                .collect(),
                        ),
                    );
                }
                if knobs.select_decode {
                    // **B-3d 选择层视图**:`sel_pt` = 视图页链(nb 槽,尾补零),
                    // `sel_len` = 视图内 token 数(≤ 池 token 容量)。
                    // init = 恒等链 + 全量长(单会话且视图未启用时行为不变)
                    // 编码 = **数值 f32**(与 `write_bt` 同源:block_tables 在本族
                    // 声明为 F32 rank2;XQA 的位型编码是另一套,别混)
                    v.push(
                        InputSlot::f32("sel_pt", pool.geom.nb)
                            .init((0..pool.geom.nb).map(|i| i as f32).collect()),
                    );
                    v.push(InputSlot::f32("sel_len", 1).init(vec![1.0]));
                }
                if knobs.ts_probe {
                    v.push(InputSlot::f32("ts_buf", 4096));
                }
                // FI 断点臂(session/T=1;`decode_fi`):表四件套(位型过线,
                // u32 → f32)。init 与占位 ctx_total(=1 行)自洽:nb_pages=1
                if knobs.env.attn.decode_arm.uses_fi() {
                    v.push(InputSlot::f32("fi_q_cu", 2).init(vec![0.0, f32::from_bits(1)]));
                    v.push(
                        InputSlot::f32("fi_indices", pool.geom.nb).init(
                            (0..pool.geom.nb)
                                .map(|i| f32::from_bits(i as u32))
                                .collect(),
                        ),
                    );
                    v.push(InputSlot::f32("fi_indptr", 2).init(vec![0.0, f32::from_bits(1)]));
                    v.push(InputSlot::f32("fi_last_len", 1).init(vec![f32::from_bits(1)]));
                }
                if cand_on {
                    // 全局惩罚槽(形状不随内容变 => 不建桶;init 全中性)。
                    v.extend(penalty_input_slots(vocab_full, 1));
                }
                v
            },
            outputs: if stage_role == owl_models::layers::qwen4::StageRole::First {
                // **首段（PP）**：只产 4 条 HC 流（无 head/token）。
                (0..hc_n)
                    .map(|i| OutputSlot {
                        name: format!("h{i}"),
                        shape: vec![1, dims.hidden],
                        dtype: dims.dtype,
                        layout: RowLayout::Rows,
                    })
                    .collect()
            } else {
                let mut o = vec![
                    OutputSlot {
                        name: "logits".into(),
                        shape: vec![1, vocab],
                        dtype: dims.dtype,
                        layout: RowLayout::Rows,
                    },
                    OutputSlot {
                        name: "token".into(),
                        shape: vec![1],
                        dtype: Dtype::F32,
                        layout: RowLayout::Rows,
                    },
                ];
                if cand_on {
                    o.push(OutputSlot {
                        name: "cand".into(),
                        shape: vec![64],
                        dtype: Dtype::F32,
                        layout: RowLayout::BlockMajor { blocks: 2 },
                    });
                }
                if decode_taps {
                    for i in 0..5 {
                        o.push(OutputSlot {
                            name: format!("tap{i}"),
                            shape: vec![1, dims.hidden],
                            dtype: dims.dtype,
                            layout: RowLayout::Rows,
                        });
                    }
                }
                if mtp_h_cols > 0 {
                    // MTP 种子:末层 4-stream 残差（final mixer 之前）[1, hc*H]
                    o.push(OutputSlot {
                        name: "mtp_h".into(),
                        shape: vec![1, mtp_h_cols],
                        dtype: dims.dtype,
                        layout: RowLayout::Rows,
                    });
                }
                o
            },
            // 逃生开关(C1 禁 graph 裁决配套):no_graph → eager
            // 直发(decode 逐步 eval,无捕获回放)—— 图内/图外行为
            // A/B 的对照臂(2026-10-01 paged decode 质量案)
            capture: !knobs.no_graph,
            slab_fixed: fixed_slab_mb(knobs).is_some(),
            slab_mb: fixed_slab_mb(knobs),
            debug_probe: knobs.probes.debug,
            // 锚定活性回收(2026-10-15 归因之修②;理由同族桶形图):
            // plain = 分配总和 ⇒ 开 scoped,容量降到峰值活跃集;恒等门同族。
            reclaim_capture: true,
            warmup: true,
        };
        // **单图**(W3/W5):FI 在图内 + `ctx_total` 烘上界;段驱动件与断点面
        // 整体退役(它们曾在此承载 decode 的"每步按真 ctx 重算 plan")。
        let single_baked = plan_bake.is_some() && dfi_on;
        let (session, capture_outcome) = {
            let (g, o) = GraphPlan::plan(face, env, tp, desc, forward).await?;
            if single_baked {
                owl_shared::log_info!(
                    "boot",
                    "session 单图捕获(FI 图内 + plan 上界 {} 烘死) +{:.2}s",
                    plan_bake.unwrap_or(0),
                    t0.elapsed().as_secs_f32()
                );
            }
            (g, o)
        };
        if let PlanOutcome::EagerFallback { reason } = &capture_outcome {
            owl_shared::log_warn!("engine", "捕获降级为 eager:{reason}");
        }
        owl_shared::log_info!(
            "boot",
            "GraphPlan plan(warmup+捕获) {:.2}s",
            t0.elapsed().as_secs_f32()
        );
        owl_shared::log_info!(
            "boot",
            "decode 面事实:FI 节点登记={} | single_baked={} bake={:?} | 臂事实(attn.arm.decode.*):{}",
            dfi_node_seen.load(std::sync::atomic::Ordering::Relaxed),
            single_baked,
            plan_bake,
            arm_facts("attn.arm.decode.")
        );
        Ok((
            session,
            capture_outcome,
            dfi_node_seen.load(std::sync::atomic::Ordering::Relaxed),
        ))
    }

    /// **合批 decode 图**(B5.1 M1b;2026-10-20):T = `max_batch` 定形,
    /// 行 = 会话。槽面全部按行(`frontier/pos/kv_len/kv_slot/gdn_slot` [T]),
    /// 页表 = 持久 `bt_batch [T,nb]`(每步重写),注意力 = v2 seq 臂
    /// (`seqs=T`),输出 = 逐行 argmax + logits [T,vocab]。
    ///
    /// 捕获失败 ⇒ 执行器回 eager 臂(`graphs.batch = None`),语义不变。
    async fn plan_batch_decode(
        face: D,
        boot: &FleetBoot<'_>,
        t0: T,
    ) -> Result<(GraphPlan<D>, PlanOutcome)> {
        let env = boot.env;
        let tp = boot.tp.clone();
        let pool = boot.pool;
        let dims = boot.dims;
        let model = Arc::clone(&boot.model);
        let rp = boot.rope.clone();
        let batch = boot.knobs.max_batch;
        let vocab = boot.model.logits_vocab();
        let kv_caches = pool.kv_caches();
        let int8_planes: Vec<_> = (0..kv_caches.len())
            .map(|i| pool.kv_int8_planes(i))
            .collect();
        let gdn_caches = pool.gdn_caches();
        let scratch = pool
            .batch_attn_v2_scratch()
            .ok_or_else(|| ModelError::EngineInvariant {
                what: "合批图:batch_attn_v2 未分配(max_batch 档位不一致)".into(),
            })?;
        let bt8 = pool
            .bt_batch_leaf()
            .ok_or_else(|| ModelError::EngineInvariant {
                what: "合批图:bt_batch 未分配(max_batch 档位不一致)".into(),
            })?;
        let desc = GraphPlanDesc {
            inputs: vec![
                InputSlot::f32("frontier", batch),
                InputSlot::f32("pos", batch),
                InputSlot::f32("kv_len", batch),
                InputSlot::f32("kv_slot", batch),
                InputSlot::f32("gdn_slot", batch),
            ],
            outputs: vec![
                OutputSlot {
                    name: "logits".into(),
                    shape: vec![batch, vocab],
                    dtype: dims.dtype,
                    layout: RowLayout::Rows,
                },
                // **`rows` 行 = 本图批宽**(2026-11-27 修正):逐行 argmax 合一发
                // 只产出 `batch` 个元素;旧声明 `[8,1]` 是 Concat-8 槽时代的遗留
                // ⇒ `eval_current` 的"归约 N 元素 ≠ 声明 8"让本图**从未捕获成功**
                // (只打 WARN 回 eager,降级裸 decode 因此逐会话串行)。
                OutputSlot {
                    name: "token".into(),
                    shape: vec![batch, 1],
                    dtype: Dtype::F32,
                    layout: RowLayout::Rows,
                },
            ],
            capture: true,
            slab_fixed: fixed_slab_mb(boot.knobs).is_some(),
            slab_mb: fixed_slab_mb(boot.knobs),
            debug_probe: boot.knobs.probes.debug,
            reclaim_capture: true,
            warmup: true,
        };
        let forward = move |sc: &PlanCtx| -> Result<()> {
            let ids = sc.input("frontier")?;
            let pos = sc.input("pos")?;
            let kv_len = sc.input("kv_len")?;
            let kv_slot = sc.input("kv_slot")?;
            let gdn_slot = sc.input("gdn_slot")?;
            let kvs_step: Vec<KvBuffers> = kv_caches
                .iter()
                .enumerate()
                .map(|(i, (k, v))| KvBuffers {
                    k_cache: k.clone(),
                    v_cache: v.clone(),
                    slots: kv_slot.clone(),
                    kv_lens: kv_len.clone(),
                    block_tables: bt8.clone(),
                    int8: int8_planes[i].clone(),
                })
                .collect();
            let gdns_step: Vec<GdnBuffers> = gdn_caches
                .iter()
                .map(|g| GdnBuffers {
                    conv_q: g.conv_q.clone(),
                    conv_k: g.conv_k.clone(),
                    conv_v: g.conv_v.clone(),
                    rec: g.rec.clone(),
                    slots: gdn_slot.clone(),
                })
                .collect();
            let mut ctx = ForwardCtx::model_decode(batch, &pos, &kvs_step, &rp, &gdns_step);
            ctx.env = env;
            ctx.attn_v2 = Some(scratch.clone());
            ctx.v2_bt8 = Some(&bt8);
            let hidden = model.last_hidden(&ids, &ctx);
            let logits = model.embed().lm_head_matmul(&hidden, &ctx.env.gguf);
            sc.output("logits", &logits)?;
            // 逐行 argmax ⇒ **一发**(rows 行进 grid.y;语义与逐行逐位相同)
            let tok = owl_models::ops::argmax_f32idx_rows(&logits, vocab, batch, vocab);
            sc.output("token", &tok)?;
            Ok(())
        };
        let (g, o) = GraphPlan::plan(face, env, tp, desc, forward).await?;
        owl_shared::log_info!(
            "boot",
            "合批 decode 图计划(T={} / vocab={})完成 +{:.2}s outcome={:?}",
            batch,
            vocab,
            t0.elapsed().as_secs_f32(),
            o
        );
        Ok((g, o))
    }

    /// **多路 spec verify 图**（M2；宽 W，T=W·depth1）。
    ///
    /// v2 seq 臂：`seq_cu=[0,8,16]`、`gdn_slot[2]`、`bt8[16,nb]`；目标权重
    /// 一次遍历覆盖 W 路 verify。FI/XQA 批化留 M2b。
    async fn plan_batch_verify(
        extra_faces: &mut Vec<D>,
        boot: &FleetBoot<'_>,
        t0: T,
        depth: usize,
        batch: usize,
    ) -> Result<Option<GraphPlan<D>>> {
        let Some(face) = extra_faces.pop() else {
            owl_shared::log_warn!(
                "boot",
                "batch verify 图 face 耗尽（宽 {batch}）→ 该宽回落单 turn spec"
            );
            return Ok(None);
        };
        let (g, _) = Self::plan_verify(face, boot, t0, depth, batch).await?;
        Ok(g)
    }

    /// ② verify 桶形图(E5-M4;T = depth+1 定形;spec 模式专用)—— 消
    /// 投机轮的整模 eager 发射税(~830 发 × ~25µs)。FI **在图内**(W4 转正;
    /// plan ctx 烘上界 + 引擎每轮窗外刷精确表);输出 = tok/hid +
    /// **GDN fold 记录**(每层 6 件,tap 收集 → 多根共享 memo 单次归约,
    /// 刀 1.6 语义)。捕获失败 → None → 执行器落旧 eager verify+重放路。
    async fn plan_verify(
        vface: D,
        boot: &FleetBoot<'_>,
        t0: T,
        depth: usize,
        batch: usize,
    ) -> Result<(Option<GraphPlan<D>>, bool)> {
        let pool = boot.pool;
        let dims = boot.dims;
        let env = boot.env;
        let tp = boot.tp.clone();
        let knobs = boot.knobs;
        let batch = batch.max(1);
        let batch_mode = batch > 1;
        let depth1 = depth + 1;
        // **段角色（M5-a；2026-12-16）**：PP 档的 verify 图必须与 session 图同律分两段 ——
        // First = ids → 4 条 HC 流（无 head），Last = 4 条流 → head + `mtp_h`。
        // 未分段时 PP+投机是 boot 响亮拒（`service::boot::assemble_pipeline`），
        // 这里先就位的是**图面**；round 侧接线见 M5-b。
        let stage_role = boot.role;
        let hc_facts = boot
            .model
            .as_any()
            .downcast_ref::<owl_models::layers::qwen4::Qwen4Model>()
            .map(|m| (m.hc(), m.hidden()));
        if stage_role != owl_models::layers::qwen4::StageRole::Whole && hc_facts.is_none() {
            return Err(ModelError::Msg(
                "verify 图: layer split 只接 Qwen4（hc 几何缺失）".into(),
            ));
        }
        let hc_n = hc_facts.map(|(hc, _)| hc).unwrap_or(0);
        let _hc_cols = hc_facts.map(|(hc, h)| hc * h).unwrap_or(0);
        // 批 verify：每 turn depth+1 行，一次前向覆盖 B 个 turn。
        let rows = depth1 * batch;
        let tap_ids = std::sync::Arc::clone(&boot.spec.dflash_tap_ids);
        let model_v = Arc::clone(&boot.model);
        let rp_v = boot.rope.clone();
        let kv_caches = pool.kv_caches();
        let int8_planes: Vec<_> = (0..kv_caches.len())
            .map(|i| pool.kv_int8_planes(i))
            .collect();
        let gdn_caches = pool.gdn_caches();
        // **本段** GDN 层数（fold 记录件数 = 本数 × 8）。必须先取值：闭包 `move`
        // 之后 `gdn_caches` 不在场，而捕获日志与首段出口声明还要用它。
        let n_gdn = gdn_caches.len();
        // **QSA（Qwen4）verify 面**：与 decode 图同源（cache + step tables）。
        let qsa_kvs = pool.qsa_layer_caches();
        let qsa_gmax = pool.qsa_gmax();
        let qsa_on = qsa_kvs.is_some();
        let qsa_nb = pool.geom.nb;
        let ple_states = pool.ple_states();
        let ple_spec_states = pool.ple_spec_states();
        let ple_embed = boot
            .model
            .as_any()
            .downcast_ref::<owl_models::layers::qwen4::Qwen4Model>()
            .and_then(|m| m.ple())
            .map(|p| p.embed_dim());
        let ple_on = ple_embed.is_some();
        let ple_e = ple_embed.unwrap_or(0);
        // **verify-split**（2026-11-27）：verify 读主池、写 spec 状态缓冲 ⇒
        // 回卷不再需要轮首 capture（省 19MiB/槽 D2D + 其宿主 enqueue）。
        // 缓冲缺席（spec 未开）⇒ None = 旧原地。
        let gdn_caches_out = pool.spec_shadow_caches();
        let bt_leaf = pool.bt_leaf_flat();
        let bt_leaf_nb = *bt_leaf.shape().last().unwrap_or(&1);
        let verify_attn_v2 = if batch_mode {
            // 各宽图 tokens 不同 ⇒ 取**本宽前缀视图**（模型门是 seqs==tokens 精确相等）
            pool.batch_verify_attn_v2_for(rows)
        } else {
            // adaptive MTP 的 d3 图也走这里：scratch 按最大 depth 分配，
            // 必须取本 depth 的前缀视图；否则 seqs=8 != tokens=4 被模型门拒。
            pool.verify_attn_v2_scratch().and_then(|s| s.prefix(rows))
        };
        if batch_mode && verify_attn_v2.is_none() {
            return Err(ModelError::EngineInvariant {
                what: "批 verify 需要 batch_verify_attn_v2 scratch（max_batch>1 档）".into(),
            });
        }
        // XQA 面(2026-10-13 D3):池常量件 + 图槽 init(i32/u32 位型走私进
        // f32 账叶 —— 与 sm_scale/fi_scale_bits 同款约定)
        let xqa_pool_ctx = pool.xqa_ctx();
        let xqa_pt_nb = bt_leaf_nb;
        let xqa_pt_init: Vec<f32> = (0..xqa_pt_nb).map(|i| f32::from_bits(i as u32)).collect();
        let xqa_sem_n = xqa_pool_ctx
            .as_ref()
            .map(|x| x.semaphores.shape().iter().product::<usize>())
            .unwrap_or(0);
        // XQA verify 臂只在非 batch 档使用；batch 档 rows = (depth+1)*batch
        // 可能 > 32，u32 掩码无法表达。这里对超界项饱和到全 1，避免装配期
        // shift overflow；真正的 batch 路径不消费该槽。
        let xqa_mask_init: Vec<f32> = (0..rows)
            .map(|i| {
                let bits = if i < 31 {
                    (1u32 << (i + 1)) - 1
                } else {
                    u32::MAX
                };
                f32::from_bits(bits)
            })
            .collect();
        let key_dim = dims.nk * dims.hk;
        let value_dim = dims.nv * dims.hv;
        // piecewise(可断捕获图;2026-10-15 perf 会话立项):verify 图要把
        // **注意力核**移出捕获图(核的 plan 在 split 档依赖 ctx ⇒ 单图只对
        // 一个 ctx 有效)。开关 = `dispatch.verify_piecewise`;设计见
        // `docs/piecewise-断点图-设计与实现.md`。
        //
        // **verify 单图**(W4 转正 + W5 收口):FI 核留图内 + `ctx_total` 烘上界,
        // **表由引擎每轮发 `flashinfer_fi_plan_sync` 刷当轮精确值**(图不烘自携 restore;
        // 配置层已校验二者配套)。verify 恒随 `[dispatch] fi_plan_bake`
        // (`fi_plan_bake_verify` 旋钮已随断点面一并退役)。
        //
        // **批 verify 也走 FI**(2026-11-27 M2b):2026-10-20 的 R1 探针已证
        // 图档 plan 的形状只由 (B, T) 定(`padded/cta/split/int_bytes` 对切分恒定)
        // ⇒ 批图可以只烘一形状,表逐轮刷;核侧 B>1 已由
        // `crates/kernels/tests/fi_batch_run_parity.rs` 实测与两路单跑**逐字相等**。
        // 旧实现的 `!batch_mode` 门就是 M2 的 AL 天花板(强制 v2 臂 ⇒ DFlash2
        // 的离散 selector 读到 ~1% 偏差的 tap ⇒ 接受率 1.0)。
        let vfi_bake: Option<usize> = knobs.fi_plan_bake;
        // **臂 = 单值**(2026-10-21):verify 面是否带 FI 四件套槽,只看
        // `verify_arm`;从前是 `verify_fi` 布尔 + 层内 `verify_v2` 抢前的隐性组合。
        let fi_want = knobs.env.attn.verify_arm.uses_fi();
        let mut vouts = vec![
            OutputSlot {
                name: "tok".into(),
                shape: vec![rows, 1],
                dtype: Dtype::F32,
                layout: RowLayout::Rows,
            },
            OutputSlot {
                name: "hid".into(),
                shape: vec![rows, dims.hidden],
                dtype: dims.dtype,
                layout: RowLayout::Rows,
            },
            // A11(2026-10-14):per-row logits 出槽 —— 投机轮的**采样接受**
            // 需要各行目标分布(原先只有 argmax ⇒ spec 臂不采样 =
            // 请求温度失效;A7/A8 根因,见 agent 专项 §7.11)。
            // 贪心档不回读(零额外 D2H);仅采样档付 ~2.4MB/轮。
            OutputSlot {
                name: "logits".into(),
                shape: vec![rows, model_v.logits_vocab()],
                dtype: Dtype::F16,
                layout: RowLayout::Rows,
            },
        ];
        // **词表切面**(2026-10-26):只有 `logits_vocab < vocab` 才需要
        // "两半表合并"的分布式通路(tokv / cand)。未切档(单卡 / 关
        // `tp_vocab_split`)**零额外节点零额外槽** —— 不许为不存在的合并付税。
        let head_split = model_v.logits_vocab() != model_v.vocab_size();
        let vocab_full = model_v.vocab_size();
        let vocab_offset = if head_split {
            model_v.logits_vocab() * boot.tp.as_ref().map(|t| t.plan.rank()).unwrap_or(0)
        } else {
            0
        };
        // 设备端 greedy accept（单流；DP 词表切档不做，local argmax 不是全局 id）
        let accept_on = !batch_mode && depth > 0 && !head_split;
        // **禁止图内 fold（2026-12-19 定谳）**：图内 fold 的 `cu=[0, device_accept_m+1]`
        // 来自 `owl_spec_accept_greedy`（按 target argmax 与 drafts 比），而采样请求的
        // 接受行数由 host 拒绝采样决定（`m_host` 几乎恒不等于 `m_greedy`）。图内 fold
        // 会把主 GDN 态按**贪心 m** 推进 ⇒ 采样档 GDN 递归态错位，短 prompt 即退化成
        // 乱码（nospec 与贪心档不受影响）。图必须在采样前后都保持「主池停在 state@pos」，
        // 由 host `spec_fold_to(records, m_host+1)` 精确提交（那条路本来就完整）。
        let fold_on = false;
        if accept_on {
            vouts.push(OutputSlot {
                name: "accept".into(),
                shape: vec![rows + 4],
                dtype: Dtype::F32,
                layout: RowLayout::Rows,
            });
        }
        if fold_on {
            let ng = gdn_caches.len();
            let group4 = boot.model.fold_group4();
            let per = if boot.model.gdn_fold_replay3() { 2 } else { 4 };
            let n_roots = if group4 { ng + ng.div_ceil(4) } else { ng * per };
            for i in 0..n_roots {
                let shape = if group4 {
                    if i < ng {
                        vec![rows, dims.nk * dims.hk]
                    } else {
                        vec![rows, dims.nv, dims.hv]
                    }
                } else if per == 2 {
                    if i % 2 == 0 {
                        vec![rows, dims.nk * dims.hk]
                    } else {
                        vec![rows, dims.nv, dims.hv]
                    }
                } else {
                    match i % 4 {
                        0 => vec![rows, dims.nk * dims.hk],
                        1 => vec![rows, dims.nk * dims.hk],
                        2 => vec![rows, dims.nv * dims.hv],
                        _ => vec![rows, dims.nv, dims.hv],
                    }
                };
                vouts.push(OutputSlot {
                    name: format!("f{i}"),
                    shape,
                    dtype: Dtype::F16,
                    layout: RowLayout::Rows,
                });
            }
        }
        if head_split {
            vouts.push(OutputSlot {
                name: "tokv".into(),
                shape: vec![rows, 2],
                dtype: Dtype::F32,
                layout: RowLayout::Rows,
            });
        }
        // **候选槽**(2026-10-26;2026-10-31 扩到单卡见 session 图注释):
        // 词表切档恒捕获;单卡只在采样档捕获(单卡 greedy 付那 50µs 没意义)。
        let cand_on = head_split || knobs.sampler_enabled;
        if cand_on {
            vouts.push(OutputSlot {
                name: "cand".into(),
                shape: vec![2 * rows * 32],
                dtype: Dtype::F32,
                layout: RowLayout::BlockMajor { blocks: 2 },
            });
        }
        // DFlash2 target taps(E5-DF2;层输出残差流,sglang capture 同语义)
        // —— DFlash2 模式的主路径(子路径二分开关已于 2026-10-27 退役)
        let dflash_taps = boot.spec.dflash_tap_count > 0;
        let dflash_tap_decl = dflash_taps;
        // **Qwen4 MTP 的 `h` 种子出口**（W20/W1）：verify 图回传末层 4-stream
        // 残差（final mixer **之前**）`[rows, hc*H]`。与 DFlash2 taps 互斥。
        let mtp_h_cols = boot.spec.builtin_mtp_h;
        if mtp_h_cols > 0 {
            vouts.push(OutputSlot {
                name: "mtp_h".into(),
                shape: vec![rows, mtp_h_cols],
                dtype: dims.dtype,
                layout: RowLayout::Rows,
            });
        }
        if dflash_taps {
            for i in 0..5 {
                vouts.push(OutputSlot {
                    name: format!("tap{i}"),
                    shape: vec![rows, dims.hidden],
                    dtype: dims.dtype,
                    layout: RowLayout::Rows,
                });
            }
        }
        // **fold 记录槽**（每层 `SPEC_FOLD_RECORDS_PER_LAYER` 件，形状由 `f = i % per` 定）。
        //
        // **首段也要一份**（M5-b 步①，2026-12-16 定位）：PP 档首段 verify 的 GDN
        // 出态写的是**影子池**（`ctx.gdns_out` 在段分支之前就已设好）⇒ 主池仍停在
        // state@pos，只能靠**首段自己的**这 176/144 件记录折到 state@(pos+m)。
        // 旧实现把首段出口砍成只剩 `h{i}` ⇒ 首段能算不能回卷（图面缺口）。
        let fold_record_slots = |n_gdn: usize| -> Vec<OutputSlot> {
            (0..n_gdn * owl_shared::config::SPEC_FOLD_RECORDS_PER_LAYER)
                .map(|i| {
                    // [0] = q|k|v 打包行（行跨距 = 2K+V；2026-12 fold 合并刀）
                    let shape = match i % owl_shared::config::SPEC_FOLD_RECORDS_PER_LAYER {
                        0 => vec![rows, 2 * key_dim + value_dim],
                        1 | 2 => vec![rows, dims.nk, dims.hk],
                        3 => vec![rows, dims.nv, dims.hv],
                        _ => vec![rows, dims.nv],
                    };
                    OutputSlot {
                        name: format!("r{i}"),
                        shape,
                        dtype: dims.dtype,
                        layout: RowLayout::Rows,
                    }
                })
                .collect()
        };
        vouts.extend(fold_record_slots(n_gdn));
        let desc = GraphPlanDesc {
            inputs: {
                let mut v = vec![
                    InputSlot::f32("ids", rows),
                    InputSlot::f32("pos", rows),
                    InputSlot::f32("kv_slots", rows),
                    InputSlot::f32("kv_lens", rows),
                    // **rank1**(2026-11-25):与 eager 路同形。`InputSlot::f32` 默认
                    // `[1,len]`，而算子按 `cu_seqlens` 的**长度**推 batch(核内取
                    // `shape().last()`);rank2 会让 rank 敏感算子/准入表错位。
                    InputSlot::f32("gdn_slot", batch).rank1(),
                    InputSlot::f32("gdn_cu", batch + 1)
                        .rank1()
                        .init((0..=batch).map(|i| (i * depth1) as f32).collect()),
                    InputSlot::f32("bt8", rows * bt_leaf_nb),
                ];
                if qsa_on {
                    // QSA verify: S=rows 个独立 query（每行一个 token）。
                    v.push(InputSlot::u32("qsa_t2r", rows).rank1());
                    v.push(InputSlot::u32("qsa_lpos", rows).rank1());
                    v.push(InputSlot::u32("qsa_vis", rows).rank1());
                    v.push(InputSlot::u32("qsa_wseq", rows).rank1());
                    v.push(InputSlot::u32("qsa_wgroup", rows).rank1());
                    v.push(InputSlot::u32("qsa_wslot", rows).rank1().init(vec![
                        f32::from_bits(
                            u32::MAX
                        );
                        rows
                    ]));
                    v.push(InputSlot::f32("qsa_wpos", rows).rank1());
                    v.push(InputSlot::u32("qsa_base", 1).rank1());
                    v.push(
                        InputSlot::u32("qsa_qstart", 2)
                            .rank1()
                            .init(vec![0.0, f32::from_bits(rows as u32)]),
                    );
                    v.push(InputSlot::u32("qsa_bt_u32", qsa_nb).shape(vec![1, qsa_nb]));
                    v.push(InputSlot::f32("qsa_bt_f32", qsa_nb).shape(vec![1, qsa_nb]));
                }
                if ple_on {
                    v.push(InputSlot::f16("ple_emb", rows * ple_e).shape(vec![rows, ple_e]));
                    v.push(InputSlot::f32("ple_slots", 1).rank1());
                }
                if accept_on {
                    v.push(InputSlot::f32("spec_live", 1).rank1().init(vec![0.0]));
                    v.push(InputSlot::f32("spec_drafts", depth).rank1());
                }
                v.extend([
                    // XQA 面(2026-10-13 D3):seq_lens 逐轮变(u32 位型走私);
                    // 页表/掩码是常量,在槽 init 里填一次(捕获前 Htod 合法)
                    // ⚠️ **零长槽地雷**:`xqa_sem_n` 在"无 XQA 面"时为 0,
                    // 无条件声明就是零长槽 ⇒ 每轮 step 写 0 字节 ⇒ 后端
                    // `malloc_host(0)` 空指针崩(2026-10-13 挂账 #7 定谳:
                    // 0.8B spec 档踩的就是它 —— 之前只跑 fp8 门所以未暴露)。
                    // 取 `.max(1)`:拓扑恒常(不做条件声明),多写 4 字节无害。
                    InputSlot::f32("xqa_seq", 1).init(vec![0.0]),
                    InputSlot::f32("xqa_pt", xqa_pt_nb).init(xqa_pt_init.clone()),
                    InputSlot::f32("xqa_mask", rows).init(xqa_mask_init.clone()),
                    // semaphores 走**图输入槽**(每轮 step 写零):
                    // ⚠️ 曾用 `memset_zero` 命令 → 跨账本解析踩雷(见工单
                    // §2.7 定谳);输入槽与 xqa_seq 同一条已验证通路
                    InputSlot::f32("xqa_sem", xqa_sem_n.max(1)).init(vec![0.0; xqa_sem_n.max(1)]),
                    // FI 表四件套(位型过线:u32 → f32;核按 i32* 读)。init 与
                    // 占位 ctx_total(=depth1)自洽:nb_pages = ceil(T/page) = 1。
                    // **批档按序列数扩容**(M2b):`q_cu`/`indptr` = `b+1` 项,
                    // `last_len` = `b` 项 —— 当步真值由引擎逐轮写(B>1 的真页数
                    // 在宿主侧,`run` 侧只能给均分上界形状档)。
                    InputSlot::f32("fi_q_cu", batch + 1).init(
                        (0..=batch)
                            .map(|i| f32::from_bits((i * depth1) as u32))
                            .collect(),
                    ),
                    InputSlot::f32("fi_indices", pool.geom.nb).init(
                        (0..pool.geom.nb)
                            .map(|i| f32::from_bits(i as u32))
                            .collect(),
                    ),
                    InputSlot::f32("fi_indptr", batch + 1)
                        .init((0..=batch).map(|i| f32::from_bits(i as u32)).collect()),
                    InputSlot::f32("fi_last_len", batch)
                        .init(vec![f32::from_bits(depth1 as u32); batch]),
                ]);
                // 设备端重复惩罚槽**与候选槽同门**(`cand_on`):单卡采样档
                // 也要这两槽(2026-10-31)。原先 god 在 `head_split` 上
                // ⇒ 单卡采样捕获时闭包要槽、声明面没有 ⇒ 装配期响亮拒。
                if cand_on {
                    // 全局惩罚槽:verify 图每行吃 `pen_drafts[..row]`(batch 图
                    // 不消费惩罚,槽只占位;batch 有惩罚时上层回退整行 logits)。
                    v.extend(penalty_input_slots(vocab_full, depth));
                }
                // **段入口（Last）**：上一段的 4 条流 = 本图起点（与 session 图同名同形）。
                if stage_role == owl_models::layers::qwen4::StageRole::Last {
                    for i in 0..hc_n {
                        v.push(
                            // 元素数 = rows×hc_cols（rows = depth+1）—— 只写 hc_cols
                            // 会与 `.shape()` 声明的 [rows, hc_cols] 自相矛盾
                            // （boot 期 htod 响亮拒：src 32768B < 24576×F16）。
                            // **每条流 = 一条 hc 流**（宽 `hidden`，不是 hc*hidden）：
                            // 与 session 图的 `h{i}` 槽同宽同形（`[rows, hidden]`）。
                            InputSlot::f16(format!("h{i}"), rows * dims.hidden)
                                .shape(vec![rows, dims.hidden]),
                        );
                    }
                }
                v
            },
            outputs: if stage_role == owl_models::layers::qwen4::StageRole::First {
                // **首段（PP）**：4 条流出 + **自己的 fold 记录**（head/接受/候选/
                // logits 仍在末段）。记录件数按**本段** GDN 层数（K=22 ⇒ 22×8）。
                let mut v: Vec<OutputSlot> = (0..hc_n)
                    .map(|i| OutputSlot {
                        name: format!("h{i}"),
                        shape: vec![rows, dims.hidden],
                        dtype: dims.dtype,
                        layout: RowLayout::Rows,
                    })
                    .collect();
                v.extend(fold_record_slots(n_gdn));
                v
            } else {
                vouts
            },
            capture: !knobs.no_graph,
            slab_fixed: knobs.cuda.capture_slab_mb.is_some(),
            // 批 verify 的固定档按宽度抬升：w=8 时 rows=64，128MiB 会在
            // 捕获窗内被 `silu_and_mul` 等中间张量打满（2026-11-29 实测
            // 差 ~1.1MiB 即整图失败）。w≤4 维持 128，w>4 用 256（实测 192 仍在 gdn_conv 处差 384KiB）。
            slab_mb: if batch_mode {
                Some(if batch > 4 { 256 } else { 128 })
            } else {
                None
            },
            debug_probe: knobs.probes.debug,
            // 锚定活性回收(2026-10-15 归因之修②;理由同族桶形图):
            // plain = 分配总和 ⇒ 开 scoped,容量降到峰值活跃集;恒等门同族。
            reclaim_capture: true,
            warmup: true,
        };
        let fi_want_c = fi_want;
        // kcs/vcs = 主池叶子(FI 与其余臂同池;与 kv_caches 同源)
        let fi_kcv: (Vec<TensorOps>, Vec<TensorOps>) = kv_caches.iter().cloned().unzip();
        // **滑窗层的环页表**(boot 期写死的位型块;静态内容 ⇒ 不必图输入槽,
        // 直接按块地址烘)。`None` = 本档无滑窗层(Qwen 等);有滑窗层但缺块 ⇒
        // 模型侧毒化(不静默)。
        let fi_ring = pool.fi_ring_leaf();
        let fi_nb = pool.geom.nb; // 闭包 'static:借 boot 的字段必须先取值(同 kv_caches 纪律)
                                  // (2026-10-21 单键化后本闭包不再分 decode FI 臂 —— 此处曾取
                                  //  `dfi_on`,已随 decode 路径收口删除;prefill 面走 fi_want/vfi_bake)
                                  // 图内臂把 FI plan 的 ctx 烘成上界(表由引擎每轮 sync 成精确值)
        let vfi_bake_c = vfi_bake;
        // **臂事实位**(2026-10-18,同 "槽在场≠节点在场" 律):FI 面是否真登记进本图
        // —— 臂自证不许再按旋钮猜(本轮假绿的一半就是它)。
        let fi_node_seen = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let fi_node_seen_c = fi_node_seen.clone();
        let forward = move |sc: &PlanCtx| -> Result<()> {
            // FI 面持有处(活得比 ctx 长:FiPrefillCtx 借它们)
            let fi_tensors: (TensorOps, TensorOps, TensorOps, TensorOps);
            let ids = sc.input("ids")?;
            let pos = sc.input("pos")?;
            let slots_in = sc.input("kv_slots")?;
            let lens_in = sc.input("kv_lens")?;
            let gdn_slot = sc.input("gdn_slot")?;
            let gdn_cu = sc.input("gdn_cu")?;
            let bt8_in = sc.input("bt8")?;
            // **QSA（Qwen4）verify 步表**：每行一个 query（S=rows），
            // token_to_req/逻辑位/可见 group 与 work 表全部走图输入槽。
            let qsa_t2r = sc.input_opt("qsa_t2r")?;
            let qsa_lpos = sc.input_opt("qsa_lpos")?;
            let qsa_vis = sc.input_opt("qsa_vis")?;
            let qsa_wseq = sc.input_opt("qsa_wseq")?;
            let qsa_wgroup = sc.input_opt("qsa_wgroup")?;
            let qsa_wslot = sc.input_opt("qsa_wslot")?;
            let qsa_wpos = sc.input_opt("qsa_wpos")?;
            let qsa_base = sc.input_opt("qsa_base")?;
            let qsa_qstart = sc.input_opt("qsa_qstart")?;
            let qsa_bt_u32 = sc.input_opt("qsa_bt_u32")?;
            let qsa_bt_f32 = sc.input_opt("qsa_bt_f32")?;
            let ple_emb = sc.input_opt("ple_emb")?;
            let ple_slots = sc.input_opt("ple_slots")?;
            // §三十一:v2 臂在(seqs=depth1)→ 页表 = bt8([8×nb]);
            // 回退(无 scratch)→ 单表 bt_leaf(split/chunked 语义不变)
            let kv_bt = if verify_attn_v2.is_some() {
                bt8_in.clone()
            } else {
                bt_leaf.clone()
            };
            let kvs_step: Vec<KvBuffers> = kv_caches
                .iter()
                .enumerate()
                .map(|(i, (k, v))| KvBuffers {
                    k_cache: k.clone(),
                    v_cache: v.clone(),
                    slots: slots_in.clone(),
                    kv_lens: lens_in.clone(),
                    block_tables: kv_bt.clone(),
                    int8: int8_planes[i].clone(),
                })
                .collect();
            let gdns_step: Vec<GdnBuffers> = gdn_caches
                .iter()
                .map(|g| GdnBuffers {
                    conv_q: g.conv_q.clone(),
                    conv_k: g.conv_k.clone(),
                    conv_v: g.conv_v.clone(),
                    rec: g.rec.clone(),
                    slots: gdn_slot.clone(),
                })
                .collect();
            let gdns_out_step: Option<Vec<GdnBuffers>> = gdn_caches_out.as_ref().map(|cs| {
                cs.iter()
                    .map(|g| GdnBuffers {
                        conv_q: g.conv_q.clone(),
                        conv_k: g.conv_k.clone(),
                        conv_v: g.conv_v.clone(),
                        rec: g.rec.clone(),
                        slots: gdn_slot.clone(),
                    })
                    .collect()
            });
            let mut ctx = ForwardCtx::model_prefill(
                rows, &pos, &kvs_step, &rp_v, &gdns_step, &slots_in, &lens_in, &gdn_slot,
                // 捕获图:槽号是回放期输入(捕获期无真值)—— T=depth1
                // ≤ 16 < 64,chunked/scalar 臂结构上不可能启用,故
                // None 安全;若将来在此捕 ≥64 图,层侧会拒发(poisoned)
                // 而不是静默写槽 0(显式依赖律)
                None, 0, None,
            );
            // **段入口（Last）**：h{i} 输入叶 → `ctx.hc`（模型从流起，跳过 embed）。
            let hc_in: Option<Vec<TensorOps>> =
                if stage_role == owl_models::layers::qwen4::StageRole::Last {
                    let mut v = Vec::with_capacity(hc_n);
                    for i in 0..hc_n {
                        v.push(sc.input(&format!("h{i}"))?);
                    }
                    Some(v)
                } else {
                    None
                };
            if let Some(v) = hc_in.as_ref() {
                ctx.hc = Some(v.as_slice());
            }
            let qsa_tables = if let (
                Some(gmax),
                Some(t2r),
                Some(lpos),
                Some(vis),
                Some(wseq),
                Some(wgroup),
                Some(wslot),
                Some(wpos),
                Some(base),
                Some(qstart),
                Some(bt_u32),
                Some(bt_f32),
            ) = (
                qsa_gmax,
                &qsa_t2r,
                &qsa_lpos,
                &qsa_vis,
                &qsa_wseq,
                &qsa_wgroup,
                &qsa_wslot,
                &qsa_wpos,
                &qsa_base,
                &qsa_qstart,
                &qsa_bt_u32,
                &qsa_bt_f32,
            ) {
                Some(owl_models::layers::qwen4::qsa::QsaStepTables {
                    token_to_req: t2r,
                    logical_pos: lpos,
                    visible: vis,
                    work_seq: wseq,
                    work_group: wgroup,
                    work_slot: wslot,
                    work_pos: wpos,
                    seq_base: base,
                    query_start: qstart,
                    block_table_u32: bt_u32,
                    block_table_f32: bt_f32,
                    gmax,
                    w_cap: None, // 图内 W 冻结（同上）
                })
            } else {
                None
            };
            if let Some(kv) = qsa_kvs.as_deref() {
                ctx.qsa_kvs = Some(kv);
            }
            if let Some(t) = qsa_tables.as_ref() {
                ctx.qsa_tables = Some(t);
                // 投机 verify：主 carry 不能被 T 行全量推进（只接受前 m+1 行）
                // ⇒ 图内写候选，收 m 后由引擎拷贝精确那份回主 carry。
                if !batch_mode {
                    ctx.qsa_spec_cand = true;
                }
            }
            let ple_run = match (
                &ple_emb,
                &ple_slots,
                ple_states.as_ref().and_then(|v| v.first()),
            ) {
                (Some(e), Some(s), Some(st)) => Some(owl_models::layers::qwen4::ple::PleRun {
                    emb: e.clone(),
                    state: st.clone(),
                    slots: s.clone(),
                    state_cand: if batch_mode {
                        None
                    } else {
                        ple_spec_states.as_ref().and_then(|v| v.first()).cloned()
                    },
                }),
                _ => None,
            };
            if let Some(r) = ple_run.as_ref() {
                ctx.ple = Some(r);
            }
            // verify-split：GDN 出态 = spec 状态缓冲（读主池、写缓冲）。
            if let Some(ref out) = gdns_out_step {
                ctx.gdns_out = Some(out.as_slice());
            }
            // **FI 图内臂**(四件套槽 + `ctx_total` 烘上界;表由引擎窗外刷):
            // 门 = 两件套(`verify_fi` 意图 + `fi_plan_bake` 上界)都在场。
            if let (true, Some(bake)) = (fi_want_c, vfi_bake_c) {
                // 槽叶按块叶取 **U32 视图**(准入按声明 dtype 校验输入:
                // FI 表是 u32;值由引擎逐轮以位型写过线)
                let blk_id = |t: &TensorOps| -> Result<u64> {
                    match t.op() {
                        owl_models::ops::Op::Block { id } => Ok(*id),
                        _ => Err(owl_iface::contract::ModelError::Msg(
                            "FI 表槽非块叶(内部契约违例)".into(),
                        )),
                    }
                };
                // 形状 = 序列形状(b=1 时与历史逐字同:2 / nb / 2 / 1)
                let (q_cu_t, idx_t, ind_t, ll_t) = (
                    TensorOps::of_block(
                        blk_id(&sc.input("fi_q_cu")?)?,
                        Dtype::U32,
                        vec![batch + 1],
                    ),
                    TensorOps::of_block(blk_id(&sc.input("fi_indices")?)?, Dtype::U32, vec![fi_nb]),
                    TensorOps::of_block(
                        blk_id(&sc.input("fi_indptr")?)?,
                        Dtype::U32,
                        vec![batch + 1],
                    ),
                    TensorOps::of_block(
                        blk_id(&sc.input("fi_last_len")?)?,
                        Dtype::U32,
                        vec![batch],
                    ),
                );
                fi_tensors = (q_cu_t, idx_t, ind_t, ll_t);
                ctx.fi = Some(FiPrefillCtx {
                    kcs: &fi_kcv.0,
                    vcs: &fi_kcv.1,
                    q_cu: &fi_tensors.0,
                    indices: &fi_tensors.1,
                    // 滑窗层 decode/verify 的环页表(静态块 ⇒ 每步零抖动)
                    indices_swa: fi_ring.as_ref(),
                    indptr: &fi_tensors.2,
                    last_len: &fi_tensors.3,
                });
                ctx.fi_plan_ctx = Some(bake);
                fi_node_seen_c.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            ctx.seq_cu = Some(&gdn_cu);
            ctx.env = env;
            // §三十一:verify v2 臂(8 伪序列 partition 并行;scratch
            // = depth1 倍;bt8 = 8× 页链平铺,engine 每轮 host 写入)
            ctx.attn_v2 = verify_attn_v2.clone();
            ctx.v2_bt8 = Some(&bt8_in);
            // XQA verify 臂(2026-10-13 D3):面 = pool 常量件 + 图输入 seq
            if let Some(x) = xqa_pool_ctx.as_ref().filter(|_| !batch_mode) {
                let seq_in = sc.input("xqa_seq")?;
                let pt_in = sc.input("xqa_pt")?;
                let mk_in = sc.input("xqa_mask")?;
                let sem_in = sc.input("xqa_sem")?;
                ctx.xqa = Some(owl_models::module::XqaVerifyCtx {
                    page_table: pt_in,
                    seq_lens: seq_in,
                    mask: mk_in,
                    semaphores: sem_in,
                    scratch: x.scratch.clone(),
                    q_seq_len: rows,
                    max_context_length_len: x.max_context_length_len,
                    sm_count: x.sm_count,
                });
            }
            let tap: std::rc::Rc<std::cell::RefCell<Vec<TensorOps>>> =
                std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
            ctx.gdn_tap = Some(tap.clone());
            let vocab = model_v.logits_vocab();
            // **段出口（First）**：4 条流 + **本段 GDN 的 fold 记录**
            // （同 session 图：每流落成独立块；记录件数 = 本段 GDN 层数 × 8）。
            if stage_role == owl_models::layers::qwen4::StageRole::First {
                let streams = model_v.streams_from_ids(&ids, &ctx)?;
                for (i, st) in streams.iter().enumerate() {
                    let one = owl_models::layers::concat_rows(&[st], ctx.tokens, dims.hidden);
                    sc.output(format!("h{i}"), &one)?;
                }
                // tap 由 GDN 层在 `ctx.gdn_tap` 在场时按层序推入（每层 8 件，
                // `gdn.rs`）—— 与末段同一份记录语义，只是层集 = 本段。
                for (i, t) in tap.borrow().iter().enumerate() {
                    sc.output(format!("r{i}"), t)?;
                }
                return Ok(());
            }
            let (hidden, taps) = if mtp_h_cols > 0 {
                // W20/W1：Qwen4 MTP —— 同一条前向两个出口。`hid` 仍是 final mix
                // 之后（既有消费者：extend 的 hiddens），`mtp_h` 是 mixer **之前**
                // 的 4-stream 残差（MTP 的 hnorm 要逐 stream 归一，均值不能用）。
                let q4 = model_v
                    .as_any()
                    .downcast_ref::<owl_models::layers::qwen4::Qwen4Model>()
                    .ok_or_else(|| {
                        owl_iface::contract::ModelError::Msg(
                            "verify 图: spec.draft=mtp 但主模型不是 Qwen4Model".into(),
                        )
                    })?;
                // 段入口（Last）= 从上一段的 4 条流起；整模档 = 从 ids 起。
                let (h, h_hc) = match hc_in.as_ref() {
                    Some(hc) => q4.last_hidden_with_mtp_h_from_hc(hc.as_slice(), &ctx),
                    None => q4.last_hidden_with_mtp_h(&ids, &ctx),
                };
                sc.output("mtp_h", &h_hc)?;
                (h.clone(), vec![h])
            } else if dflash_tap_decl {
                let (h, t) = model_v.tapped_hidden(&ids, &ctx, tap_ids.as_slice());
                if dflash_taps {
                    for (i, t) in t.iter().enumerate() {
                        sc.output(format!("tap{i}"), t)?;
                    }
                }
                (h, t)
            } else {
                let h = model_v.last_hidden(&ids, &ctx);
                (h.clone(), vec![h])
            };
            let _ = &taps;
            let logits = model_v.embed().lm_head_matmul(&hidden, &ctx.env.gguf);
            // A11(2026-10-14):per-row logits 出槽 —— 投机轮的
            // **采样接受**需要各行目标分布(原先只出 argmax ⇒ spec 臂
            // 完全不采样,请求温度/top_p/seed 失效 = 事实贪心;
            // A7 工具遵循度塌陷 + A8 不可复现的根因,见
            // `docs/devlog/serving/agent-surface.md`）。
            // 仅采样档回读(贪心档零额外 D2H)。
            sc.output("logits", &logits)?;
            // 逐行 argmax ⇒ **一发**（rows 行进 grid.y；与逐行逐位相同）
            let tok = owl_models::ops::argmax_f32idx_rows(&logits, vocab, rows, vocab);
            sc.output("tok", &tok)?;
            // **分布式 argmax（2026-10-26）**：每行同时出（max 值, 索引）
            // ⇒ TP 词表切时两 rank 只需交换 8B/行（而非 4MB 半表 logits）。
            // 槽在 `head_split` 时已声明 ⇒ 此处必须同步发射，否则回放后
            // `read_output_f32("tokv")` 无块（"无输出 tokv(先 step)"）。
            if head_split {
                let tokv = owl_models::ops::argmax_validx_rows(&logits, vocab, rows, vocab);
                sc.output("tokv", &tokv)?;
            }
            // **候选槽**：与 `vouts`/输入槽同门（`cand_on`）—— 声明了槽就必须
            // 有节点填它（2026-12-07 回归：Qwen4 重构误删 tokv/cand 两条发射，
            // 词表切档（Qwen3.8-27B TP2）与单卡采样档全部在首请求被响亮拒）。
            if cand_on {
                let rep_bits = sc.input("pen_rep_bits")?;
                let out_bits = sc.input("pen_out_bits")?;
                let out_counts = sc.input("pen_out_counts")?;
                let pen = sc.input("pen_scalars")?;
                let drafts = sc.input("pen_drafts")?;
                let cand = owl_models::ops::topk32_of_logits(
                    &logits,
                    &rep_bits,
                    &out_bits,
                    &out_counts,
                    &pen,
                    &drafts,
                    rows,
                    owl_models::layers::dflash2::TOPK_NPARTS,
                    vocab_offset,
                    if batch_mode { 0 } else { depth },
                );
                sc.output("cand", &cand)?;
            }
            if accept_on {
                let live = sc.input("spec_live")?;
                let drafts = sc.input("spec_drafts")?;
                let accept = owl_models::ops::spec_accept_greedy(&tok, &drafts, &live, rows, depth);
                sc.output("accept", &accept)?;
                if fold_on {
                    let cu = accept.slice_view(rows + 2, vec![2]);
                    let rec_views: Vec<TensorOps> = tap.borrow().clone();
                    let gdns_in: Vec<owl_models::layers::qwen35::gdn::GdnBuffers> = gdn_caches
                        .iter()
                        .map(|g| owl_models::layers::qwen35::gdn::GdnBuffers {
                            conv_q: g.conv_q.clone(),
                            conv_k: g.conv_k.clone(),
                            conv_v: g.conv_v.clone(),
                            rec: g.rec.clone(),
                            slots: gdn_slot.clone(),
                        })
                        .collect();
                    let gdns_out: Vec<owl_models::layers::qwen35::gdn::GdnBuffers> = gdns_in
                        .iter()
                        .map(|g| owl_models::layers::qwen35::gdn::GdnBuffers {
                            conv_q: g.conv_q.clone(),
                            conv_k: g.conv_k.clone(),
                            conv_v: g.conv_v.clone(),
                            rec: g.rec.clone(),
                            slots: gdn_slot.clone(),
                        })
                        .collect();
                    let roots = model_v.fold_tree(
                        &rec_views,
                        &gdns_in,
                        &gdns_out,
                        &gdn_slot,
                        &cu,
                        0,
                        depth,
                        env.gdn.scalar,
                    )?;
                    for (i, r) in roots.iter().enumerate() {
                        sc.output(format!("f{i}"), r)?;
                    }
                }
            }
            sc.output("hid", &hidden)?;
            for (i, t) in tap.borrow().iter().enumerate() {
                sc.output(format!("r{i}"), t)?;
            }
            Ok(())
        };
        let (vg, voutcome) = GraphPlan::plan(vface, env, tp, desc, forward).await?;
        owl_shared::log_info!(
            "boot",
            "verify 面事实:FI 节点登记={} | bake={:?} | 段=0 断点=0 | 臂事实(attn.arm.verify.*):{}",
            fi_node_seen.load(std::sync::atomic::Ordering::Relaxed),
            vfi_bake,
            arm_facts("attn.arm.verify.")
        );
        match voutcome {
            PlanOutcome::Captured => {
                owl_shared::log_info!(
                    "boot",
                    "verify 桶形图捕获(T={depth1}×B{batch}={rows}, 段={stage_role:?}, \
                     fold 记录槽={} 件) +{:.2}s",
                    n_gdn * owl_shared::config::SPEC_FOLD_RECORDS_PER_LAYER,
                    t0.elapsed().as_secs_f32()
                );
                Ok((
                    Some(vg),
                    fi_node_seen.load(std::sync::atomic::Ordering::Relaxed),
                ))
            }
            other => {
                owl_shared::log_info!("boot", "verify 图降级({other:?})→ eager verify+重放路");
                Ok((None, false))
            }
        }
    }

    /// ③a fold 桶形图族(E5-M5;index = m,状态叶子 = **池 GDN 态**,
    /// `slots` 输入 = 会话行号 —— 与 eager 折叠**同形**(2026-10-19 §9.1(6)a):
    /// 旧形是"就地在 spec 快照缓冲里重放,再 restore 回池",快照缓冲被写成
    /// state@fed ⇒ 轮内**只能折一次**。改写池后:缓冲在轮内保持 pristine
    /// (= state@pos)⇒ 轮内可**多次**回卷(state@b 拍边界快照 → 再回卷
    /// state@fed),而每轮拷贝次数不增(restore 从尾部调到首部)。
    /// 记录 = verify 图输出块前缀视图,指针捕获期烘焙)。96 发射的
    /// eager fold → 单 graph_launch。
    /// 旧口：记录槽取自**单 verify 图**（M2 未启用）。
    async fn plan_fold_family(
        vg: &GraphPlan<D>,
        extra_faces: &mut Vec<D>,
        boot: &FleetBoot<'_>,
        t0: T,
        depth: usize,
    ) -> Result<Vec<GraphPlan<D>>> {
        let n_rec = boot.pool.gdn_count() * owl_shared::config::SPEC_FOLD_RECORDS_PER_LAYER;
        let rec_blks: Vec<Bytes> = (0..n_rec)
            .map(|i| {
                vg.output_block(&format!("r{i}"))
                    .ok_or_else(|| ModelError::EngineInvariant {
                        what: format!("fold 记录槽 r{i} 缺席(图装配与声明不一致)"),
                    })
            })
            .collect::<Result<Vec<_>>>()?;
        Self::plan_fold_family_from(&rec_blks, extra_faces, boot, t0, depth, depth + 1).await
    }

    /// **M2 口**：记录槽由调用方给（= `spec_rows[ring]` 的记录缓冲）。
    async fn plan_fold_family_from(
        rec_blks: &[Bytes],
        extra_faces: &mut Vec<D>,
        boot: &FleetBoot<'_>,
        t0: T,
        depth: usize,
        // 捕获时的记录行数（= m+1）。单 turn 档 = depth+1；**批记录直折** = 2·(depth+1)。
        cap_rows: usize,
    ) -> Result<Vec<GraphPlan<D>>> {
        let pool = boot.pool;
        let dims = boot.dims;
        let env = boot.env;
        let tp = boot.tp.clone();
        let knobs = boot.knobs;
        let mut fold_graphs = Vec::new();
        let roots_per_layer = if boot.model.gdn_fold_replay3() { 2 } else { 4 };
        let ng = pool.gdn_count();
        let group4 = boot.model.fold_group4();
        let n_roots = if group4 { ng + ng.div_ceil(4) } else { ng * roots_per_layer };
        // **单图覆盖全部 rows(2026-10-22)**:fold 的 m 只影响 record/输出视图形状
        // 与网格 tile 数(≤32 行恒 1 tile);conv/recurrence 核按设备侧 `cu=[0,rows]`
        // 截断 ⇒ 按**最大 rows + 1** 捕一张,回放时写 `cu` 即可。
        // 7 张桶图实测各 ~66 MiB 驱动侧 exec 内存,单图直接省 ~400 MiB。
        //
        // ⚠️ **必须多捕一行(2026-10-22 实测)**:按 `m1 = depth` 捕获时
        // rows=depth 的折叠状态错(65k AL 2.18 vs 2.96);`m1 = depth+1` 后与
        // 逐 m 桶图/eager 逐位一致(AL 2.955)。verify 记录块本身有 depth+1 行,
        // 多捕一行不越界。动这个数之前先跑 65k AL 恒等门。
        let m1 = cap_rows;
        let mmax = m1 - 1;
        if m1 > crate::graph::GRAPH_FOLD_ROWS_MAX {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "fold 单图: m1={m1} > 行容量上限 {}（批宽×每轮行数超了：下调 max_concurrency 或 spec.depth）",
                    crate::graph::GRAPH_FOLD_ROWS_MAX
                ),
            });
        }
        let rec_owned: std::sync::Arc<Vec<Bytes>> = std::sync::Arc::new(rec_blks.to_vec());
        for m in [mmax] {
            let m1 = m + 1;
            let rec_blks = std::sync::Arc::clone(&rec_owned);
            let model_f = Arc::clone(&boot.model);
            // **verify-split**（2026-11-27）：verify 不写主池 ⇒ fold 的读态 =
            // 写态 = 主池（原地重放）。spec 状态缓冲只做 verify 的出态。
            let gdn_caches_in = pool.gdn_caches();
            let gdn_caches_out = pool.gdn_caches();
            let rec_blks = rec_blks.clone();
            let scalar = env.gdn.scalar;
            let d = dims;
            let mut fouts = Vec::with_capacity(n_roots);
            for i in 0..n_roots {
                let shape = if group4 {
                    if i < ng {
                        vec![m1, d.nk * d.hk]
                    } else {
                        vec![m1, d.nv, d.hv]
                    }
                } else if roots_per_layer == 2 {
                    if i % 2 == 0 {
                        vec![m1, d.nk * d.hk]
                    } else {
                        vec![m1, d.nv, d.hv]
                    }
                } else {
                    match i % 4 {
                        0 => vec![m1, d.nk * d.hk],
                        1 => vec![m1, d.nk * d.hk],
                        2 => vec![m1, d.nv * d.hv],
                        _ => vec![m1, d.nv, d.hv],
                    }
                };
                fouts.push(OutputSlot {
                    name: format!("f{i}"),
                    shape,
                    dtype: Dtype::F16,
                    layout: RowLayout::Rows,
                });
            }
            let Some(fface) = extra_faces.pop() else {
                owl_shared::log_info!("boot", "fold 图 face 耗尽 → eager fold");
                break;
            };
            let (fg, fout) = GraphPlan::plan(
                fface,
                env,
                tp.clone(),
                GraphPlanDesc {
                    inputs: vec![
                        InputSlot::f32("slots", 1).init(vec![0.0]),
                        InputSlot::f32("cu", 2).init(vec![0.0, m1 as f32]),
                    ],
                    outputs: fouts,
                    capture: !knobs.no_graph,
                    slab_fixed: fixed_slab_mb(knobs).is_some(),
                    slab_mb: fixed_slab_mb(knobs),
                    debug_probe: knobs.probes.debug,
                    // 本族不加锚定回收(plain 口径:窗内块常驻 —— 历史行为零变化)
                    // 锚定活性回收(2026-10-15 归因之修②):本族 plain 口径是**分配总和**
                    // (verify 图实测 133MiB 而真活跃 ~19MB)⇒ 开 scoped 归约,
                    // slab 容量 = 峰值活跃集。机制门 = graph_plan::gpu_capture_reclaim_matches_eager
                    // + 族恒等门(fold/propose/verify 各有对拍)。
                    reclaim_capture: true,
                    warmup: true,
                },
                move |sc: &PlanCtx| -> Result<()> {
                    let slots = sc.input("slots")?;
                    let cu = sc.input("cu")?;
                    let rec_views: Vec<TensorOps> = rec_blks
                        .iter()
                        .enumerate()
                        .map(|(i, b)| {
                            let shape = match i % owl_shared::config::SPEC_FOLD_RECORDS_PER_LAYER {
                                // [0] = q|k|v 打包行（行跨距 = 2K+V）
                                0 => vec![m1, 2 * (d.nk * d.hk) + d.nv * d.hv],
                                1 | 2 => vec![m1, d.nk, d.hk],
                                3 => vec![m1, d.nv, d.hv],
                                _ => vec![m1, d.nv],
                            };
                            TensorOps::of_block(b.id, d.dtype, shape)
                        })
                        .collect();
                    let gdns_in: Vec<GdnBuffers> = gdn_caches_in
                        .iter()
                        .map(|l| GdnBuffers {
                            conv_q: l.conv_q.clone(),
                            conv_k: l.conv_k.clone(),
                            conv_v: l.conv_v.clone(),
                            rec: l.rec.clone(),
                            slots: slots.clone(),
                        })
                        .collect();
                    let gdns_out: Vec<GdnBuffers> = gdn_caches_out
                        .iter()
                        .map(|l| GdnBuffers {
                            conv_q: l.conv_q.clone(),
                            conv_k: l.conv_k.clone(),
                            conv_v: l.conv_v.clone(),
                            rec: l.rec.clone(),
                            slots: slots.clone(),
                        })
                        .collect();
                    let roots = model_f
                        .fold_tree(&rec_views, &gdns_in, &gdns_out, &slots, &cu, 0, m, scalar)?;
                    for (i, r) in roots.iter().enumerate() {
                        sc.output(format!("f{i}"), r)?;
                    }
                    Ok(())
                },
            )
            .await?;
            match fout {
                PlanOutcome::Captured => {
                    owl_shared::log_info!(
                        "boot",
                        "fold 单图捕获(rows≤{};m={m}) +{:.2}s",
                        depth + 1,
                        t0.elapsed().as_secs_f32()
                    );
                    fold_graphs.push(fg);
                }
                other => owl_shared::log_info!("boot", "fold 图降级(m={m},{other:?})→ eager fold"),
            }
        }
        Ok(fold_graphs)
    }

    /// ③b DFlash2 propose **每 ring 单图**(E5-DF4;encode 全 W=K+1 行 +
    /// 噪声块 + selector 运行时定形;多编行下轮被自块写/重编覆盖,幂等安全)。
    /// 输入槽 = tokens/anchor/enc_pos/enc_slots/prop_pos/prop_slots/
    /// kv_len;烘焙叶 = verify taps 槽 + **本 ring 的草稿池叶**。
    async fn plan_dflash(
        tap_blks_in: &[Bytes],
        extra_faces: &mut Vec<D>,
        boot: &FleetBoot<'_>,
        t0: T,
        ring: usize,
    ) -> Result<Option<GraphPlan<D>>> {
        let Some(d2) = boot.spec.drafter.as_ref().and_then(|d| d.dflash2_arc()) else {
            return Ok(None);
        };
        let pool = boot.pool;
        // **草稿环境**(非目标环境):草稿的 `attn.naive_nc` 等臂按草稿几何
        // (hd=128 / GQA 比)解析 —— 捕获期就固化在算子拾取里;用目标 env
        // (hd=256)会几何门拒(F16 路)或静默错几何(BF16 旧变体门过宽)。
        let env = boot.spec.draft_env;
        let tp = boot.tp.clone();
        let knobs = boot.knobs;
        if tap_blks_in.len() < 5 {
            return Err(ModelError::EngineInvariant {
                what: format!("dflash 需要 5 个 tap 槽，得 {}", tap_blks_in.len()),
            });
        }
        // S3：taps 不再烘进闭包（改为本图 `tap{i}` 输入槽）——这里只保留
        // 「调用方确实有 5 个 tap 源」的声明面校验。
        let _ = &tap_blks_in[..5];
        let kv_leaves = pool
            .dflash_kv_leaves(ring)
            .ok_or_else(|| ModelError::EngineInvariant {
                what: format!("dflash KV 池句柄缺席(ring={ring};档位/池几何不一致)"),
            })?;
        let bt_leaf = pool.bt_leaf_flat();
        let model_df = Arc::clone(&boot.model);
        let rp_df = boot
            .spec
            .draft_rope
            .as_ref()
            .ok_or_else(|| ModelError::EngineInvariant {
                what: "draft rope 缺席(草稿档位不一致)".into(),
            })?
            .clone();
        let d2g = Arc::clone(&d2);
        let block = d2.block();
        let depth = d2.depth();
        // 草稿打分头前缀上限（`[spec] mtp_head_rows`）：与 eager 路同源，烘进图。
        let head_rows = boot.spec.mtp_head_rows;
        // **切档形态**（P1.1 × P2.1）:propose 图只出"半表 top-16 候选 + proj" ——
        // host 合并两 rank 候选后由 rank0 跑 select（全表域）。判据 = 事实
        // （本 rank logits 宽 < 全量），与引擎侧 `head_split_active` 同律。
        let head_split = boot.model.logits_vocab() != boot.model.vocab_size();
        let sel_rank = d2g.selector_rank();
        let hidd = d2.hidden();
        let Some(gface) = extra_faces.pop() else {
            owl_shared::log_info!("boot", "dflash propose 图 face 耗尽 → eager propose");
            return Ok(None);
        };
        let (dg, dout) = GraphPlan::plan(
            gface,
            env,
            tp,
            GraphPlanDesc {
                inputs: {
                    let mut v = vec![
                        InputSlot::f32("tokens", block),
                        InputSlot::f32("anchor", 1),
                        InputSlot::f32("enc_pos", block),
                        InputSlot::f32("enc_slots", block),
                        InputSlot::f32("enc_kv_lens", block),
                        InputSlot::f32("prop_pos", block),
                        InputSlot::f32("prop_slots", block),
                        InputSlot::f32("prop_kv_lens", block),
                        InputSlot::f32("kv_len", 1),
                    ];
                    // **S3（2026-11-27）**：tap 改成本图**输入槽**，由引擎在
                    // verify 之后拷进来（批轮直接来自批图行组；单 turn 来自
                    // 本 ring 的单 verify 图）。不再借 verify 图输出槽当中转
                    // ⇒ 批路径可以退出 verify_ring。
                    for i in 0..5 {
                        v.push(
                            InputSlot::f16(format!("tap{i}"), block * hidd)
                                .shape(vec![block, hidd])
                                .init(vec![0.0; block * hidd]),
                        );
                    }
                    v
                },
                outputs: {
                    let mut o = if head_split {
                        vec![OutputSlot::f32(
                            "topk",
                            &[2 * depth * owl_models::layers::dflash2::TOP_K],
                        )]
                    } else {
                        // 单缓冲：drafts[0..depth] ‖ scores[depth..]；topk 另块。
                        vec![
                            OutputSlot::f32("sel", &[depth * (16 * 16 + 1)]),
                            OutputSlot::f32(
                                "topk_all",
                                &[2 * depth * owl_models::layers::dflash2::TOP_K],
                            ),
                        ]
                    };
                    if head_split {
                        o.push(OutputSlot {
                            name: "sel_proj".into(),
                            shape: vec![depth, sel_rank],
                            dtype: d2g.dtype(),
                            layout: RowLayout::Rows,
                        });
                    }
                    o.push(OutputSlot {
                        name: "e0".into(),
                        shape: vec![1],
                        dtype: Dtype::BF16,
                        layout: RowLayout::Rows,
                    });
                    o.push(OutputSlot {
                        name: "e1".into(),
                        shape: vec![1],
                        dtype: Dtype::BF16,
                        layout: RowLayout::Rows,
                    });
                    o.push(OutputSlot {
                        name: "e2".into(),
                        shape: vec![1],
                        dtype: Dtype::BF16,
                        layout: RowLayout::Rows,
                    });
                    o.push(OutputSlot {
                        name: "e3".into(),
                        shape: vec![1],
                        dtype: Dtype::BF16,
                        layout: RowLayout::Rows,
                    });
                    o.push(OutputSlot {
                        name: "e4".into(),
                        shape: vec![1],
                        dtype: Dtype::BF16,
                        layout: RowLayout::Rows,
                    });
                    o
                },
                capture: !knobs.no_graph,
                slab_fixed: fixed_slab_mb(knobs).is_some(),
                slab_mb: fixed_slab_mb(knobs),
                debug_probe: knobs.probes.debug,
                // 本族不加锚定回收(plain 口径:窗内块常驻 —— 历史行为零变化)
                // 锚定活性回收(2026-10-15 归因之修②;理由同族桶形图):
                // plain = 分配总和(主会话 13.6MiB / 该图实测总量级更高)⇒
                // 开 scoped,容量降到峰值活跃集;恒等门同族。
                reclaim_capture: true,
                warmup: true,
            },
            move |sc: &PlanCtx| -> Result<()> {
                let taps: Vec<TensorOps> = (0..5)
                    .map(|i| sc.input(&format!("tap{i}")))
                    .collect::<Result<Vec<_>>>()?;
                let tokens = sc.input("tokens")?;
                let anchor = sc.input("anchor")?;
                let enc_pos = sc.input("enc_pos")?;
                let enc_slots = sc.input("enc_slots")?;
                // 逐行可见长(含自身;eager dflash_encode 同式
                // pos+i+1 —— 原绑 enc_pos 缺自身 = AL 劣化根因)
                let enc_kv_lens = sc.input("enc_kv_lens")?;
                let prop_pos = sc.input("prop_pos")?;
                let prop_slots = sc.input("prop_slots")?;
                // propose 噪声块逐行可见长(fp+1+i;原绑标量
                // kv_len,1 值槽供 W 行读 = 越界垃圾)
                let prop_kv_lens = sc.input("prop_kv_lens")?;
                let kv_len = sc.input("kv_len")?;
                let bt = bt_leaf.clone();
                let enc_kvs: Vec<KvBuffers> = kv_leaves
                    .iter()
                    .map(|(k, v)| KvBuffers {
                        k_cache: k.clone(),
                        v_cache: v.clone(),
                        slots: enc_slots.clone(),
                        kv_lens: enc_kv_lens.clone(),
                        block_tables: bt.clone(),

                        int8: None,
                    })
                    .collect();
                let prop_kvs: Vec<KvBuffers> = kv_leaves
                    .iter()
                    .map(|(k, v)| KvBuffers {
                        k_cache: k.clone(),
                        v_cache: v.clone(),
                        slots: prop_slots.clone(),
                        kv_lens: prop_kv_lens.clone(),
                        block_tables: bt.clone(),

                        int8: None,
                    })
                    .collect();
                let mut ctx = ForwardCtx::minimal(block);
                // 草稿 ctx 的环境与图环境同源(层侧读 ctx.env 时零分歧)
                ctx.env = env;
                let mem = d2g.project_memory(&taps, &ctx);
                let enc_roots = d2g.encode_kv(&mem, &enc_pos, &enc_kvs, &rp_df, &ctx);
                for (i, r) in enc_roots.iter().enumerate() {
                    sc.output(format!("e{i}"), r)?;
                }
                // drafts = select 单缓冲前 7 元(offset 0;输出槽
                // 形状 = 整缓冲 —— dtoh 整父块契约)
                if head_split {
                    // **切档形态**:只出候选（整 topk 缓冲）+ proj
                    // （select 由 host 合并后跑）
                    let (_h, _cand, vals, proj, _l) = d2g.propose_block_split(
                        &tokens,
                        &prop_pos,
                        &prop_kvs,
                        &rp_df,
                        model_df.embed(),
                        &kv_len,
                        &ctx,
                        None,
                        head_rows,
                    );
                    // vals 是 topk 单缓冲的**前段视图** ⇒ 输出整父块
                    // （值区 ‖ 索引区;host 按同序切片）
                    sc.output("topk", &vals)?;
                    sc.output("sel_proj", &proj)?;
                    Ok(())
                } else {
                    let (_h, _drafts, scores, _l, _cand, topk) = d2g.propose_block(
                        &tokens,
                        &prop_pos,
                        &anchor,
                        &prop_kvs,
                        &rp_df,
                        model_df.embed(),
                        &kv_len,
                        &ctx,
                        None,
                        head_rows,
                    );
                    // `scores` 是 select 单缓冲的尾部视图；声明槽按整父块
                    // 宽度，host 从 sel[0..depth] 取 drafts、其后取 scores。
                    sc.output("sel", &scores)?;
                    sc.output("topk_all", &topk)
                }
            },
        )
        .await?;
        match dout {
            PlanOutcome::Captured => {
                owl_shared::log_info!(
                    "boot",
                    "dflash propose 图捕获(ring={ring},encode+propose 单图,W={block} 行) +{:.2}s",
                    t0.elapsed().as_secs_f32()
                );
                Ok(Some(dg))
            }
            other => {
                owl_shared::log_info!("boot", "dflash propose 图降级({other:?})→ eager propose");
                Ok(None)
            }
        }
    }

    /// ③c **切档 propose 收割图**(2026-10-26 propose 刀3)。
    ///
    /// 切档(`head_split`)时 propose 图只出「半表 top-16 候选 + sel_proj」,
    /// 收割要两步:① 两半候选合并成全表 top-K;② rank0 跑 selector。
    /// 原实现两步都在 host(eager):read0/read1 两次 dtoh + from_host 回写 +
    /// `eval_ops_scoped_env` 一次发射 ⇒ 每轮 ~0.8ms 的主机往返与同步。
    ///
    /// 本图把两步**整体下沉**:输入 = peer 的 topk 单缓冲(唯一需要主机同步
    /// 的一件,因为两 rank 的图是并发发射的,不能互相读对方本轮产物)+
    /// anchor;输出 = select 单缓冲(前 `rows` 元 = drafts)。
    /// 本 rank 的 `topk`/`sel_proj` 直接吃 dflash 图的**输出块**(刀2 已验证:
    /// 图输出块指针在捕获态恒定,可作 `Op::Block` 叶子被下游图消费)。
    ///
    /// 只建在 rank0(selector 的全表域码本/合并结果只在 rank0 用),rank1 不建。
    async fn plan_dflash_select(
        dg: &GraphPlan<D>,
        extra_faces: &mut Vec<D>,
        boot: &FleetBoot<'_>,
        t0: T,
    ) -> Result<Option<GraphPlan<D>>> {
        let Some(d2) = boot.spec.drafter.as_ref().and_then(|d| d.dflash2_arc()) else {
            return Ok(None);
        };
        let rows = d2.depth();
        let k = owl_models::layers::dflash2::TOP_K;
        let rank = d2.selector_rank();
        let half = boot.model.logits_vocab();
        let env = boot.spec.draft_env;
        let tp = boot.tp.clone();
        let knobs = boot.knobs;
        let topk_blk = dg
            .output_block("topk")
            .ok_or_else(|| ModelError::EngineInvariant {
                what: "select 图:propose 图输出槽 topk 缺席(切档声明不一致)".into(),
            })?;
        let proj_blk = dg
            .output_block("sel_proj")
            .ok_or_else(|| ModelError::EngineInvariant {
                what: "select 图:propose 图输出槽 sel_proj 缺席(切档声明不一致)".into(),
            })?;
        if topk_blk.len != 2 * rows * k {
            return Err(ModelError::EngineInvariant {
                what: format!("select 图:topk 槽长 {} ≠ 2·{}·{}", topk_blk.len, rows, k),
            });
        }
        let Some(sface) = extra_faces.pop() else {
            owl_shared::log_warn!(
                "boot",
                "select 图 face 耗尽 → 回落 host 合并 + eager select"
            );
            return Ok(None);
        };
        let d2s = Arc::clone(&d2);
        // P1（2026-12-01）：select 图不再吃 `capture_slab_mb=0` 的 64MiB 兜底档。
        // 实测 warmup 峰值 ~0.1MiB，两张图（max_concurrency=2）却钉住 128MiB，
        // 是 rank0/rank1 的真实容量差。
        //
        // 口径：
        // - 显式 `capture_slab_mb > 0` = 运维固定档，原样尊重；
        // - `capture_slab_mb = 0`（full.toml 缺省）= 全局 64MiB 兜底档，但 select
        //   单独降到 **4MiB/图**（仍为实测峰值的 ~40×；全局动态定尺的 4MiB floor
        //   会经 2×+2MiB 放大成 10MiB/图，达不到 ≤4MiB 目标）；
        // - 未设（None）= 走动态定尺，保留给未来无固定档的实验。
        let select_slab_mb = match knobs.cuda.capture_slab_mb {
            Some(mb) if mb > 0 => Some(mb),
            Some(_) => Some(4),
            None => None,
        };
        let (sg, sout) = GraphPlan::plan(
            sface,
            env,
            tp,
            GraphPlanDesc {
                inputs: vec![
                    // peer 的 topk 单缓冲(值区 ‖ 索引区;半表域 id)
                    InputSlot::f32("peercand", 2 * rows * k),
                    InputSlot::f32("anchor", 1),
                ],
                outputs: vec![
                    OutputSlot {
                        name: "sel".into(),
                        shape: vec![rows * (k * k + 1)],
                        dtype: Dtype::F32,
                        layout: RowLayout::Rows,
                    },
                    // 合并后的 值‖id 两半（全表域）：`[probes] dflash_walk` 消融臂
                    // 的 host 重走格读面（conditional 臂不读，零回归）。
                    OutputSlot {
                        name: "mcand".into(),
                        shape: vec![2 * rows * k],
                        dtype: Dtype::F32,
                        layout: RowLayout::Rows,
                    },
                ],
                capture: !knobs.no_graph,
                slab_fixed: select_slab_mb.is_some(),
                slab_mb: select_slab_mb,
                debug_probe: knobs.probes.debug,
                reclaim_capture: true,
                warmup: true,
            },
            move |sc: &PlanCtx| -> Result<()> {
                // 本 rank 的候选/proj = propose 图的输出块(只读叶子)
                let own = TensorOps::of_block(topk_blk.id, Dtype::F32, vec![2 * rows * k]);
                let peer = sc.input("peercand")?.reshape(vec![2 * rows * k]);
                let anchor = sc.input("anchor")?;
                let own_v = own.slice_view(0, vec![rows, k]);
                let own_i = own.slice_view(rows * k, vec![rows, k]);
                let peer_v = peer.slice_view(0, vec![rows, k]);
                let peer_i = peer.slice_view(rows * k, vec![rows, k]);
                // 两半合并(全序律与 host `merge_topk_two_halves` 逐位同;
                // 单测 = crates/kernels/tests/topk_merge_halves.rs)
                let merged = TensorOps::call(owl_models::ops::SemanticKernel::TopkMergeHalves)
                    .aux(&[rows])
                    .arg(&own_v)
                    .arg(&own_i)
                    .arg(&peer_v)
                    .arg(&peer_i)
                    .arg_i32(half as i32)
                    .arg_i32(rows as i32)
                    .arg_i32(k as i32)
                    .with_shape(Dtype::F32, vec![2 * rows * k]);
                let cand = merged.slice_view(rows * k, vec![rows, k]);
                let vals = merged.slice_view(0, vec![rows, k]);
                let proj = TensorOps::of_block(proj_blk.id, proj_blk.dtype, vec![rows, rank]);
                let (drafts, scores) = d2s
                    .selector()
                    .select_from_candidates(&cand, &vals, &proj, &anchor, rows);
                // drafts 是 select 单缓冲的前缀视图 ⇒ 输出整父块
                // (host 从 sel[0..rows] 取 drafts,与未切档档同约定)
                let _ = drafts;
                sc.output("sel", &scores)?;
                sc.output("mcand", &merged)?;
                Ok(())
            },
        )
        .await?;
        match sout {
            PlanOutcome::Captured => {
                owl_shared::log_info!(
                    "boot",
                    "select 图捕获(两半候选合并 + selector 单图;rows={rows} k={k} rank={rank}) +{:.2}s",
                    t0.elapsed().as_secs_f32()
                );
                Ok(Some(sg))
            }
            other => {
                owl_shared::log_warn!(
                    "boot",
                    "select 图降级({other:?})→ 回落 host 合并 + eager select"
                );
                Ok(None)
            }
        }
    }

    /// **③b.3 草稿子集头**（W22）：按"脚本判据"从 tokenizer 选 token，把头的
    /// 对应**块字节行**拷进一张小表（`[n_sub, row_bytes]` U8）。
    ///
    /// 判据（与 Strata `tools/draft_vocab.py` 同精神，实现简化）：
    /// 保留 **纯 ASCII** 的 token、**含 CJK/假名/谚文**的 token、以及 **special/added**
    /// token —— 前两类覆盖英中（Strata #137 的教训：只留英文时中文几乎不可草），
    /// 其余脚本（西里尔/阿拉伯…）不保 ⇒ 那些语言只会"草不出来"，**不影响正确性**。
    ///
    /// 为什么必须逐 run 拷：子集 id 稀疏（成百上千段），`copy_block_at` 一次一段；
    /// 段数 ~1e4 × 15 µs ≈ 0.15 s（boot 可接受）。
    /// **子集下标 → token id 的设备映射表**（`[rows]` F32 持久块，`row_to_id` 的副本）。
    ///
    /// 图档闭包用它把草稿头的 argmax（**子集下标域**）换成 **token id**（embedding
    /// 的查表域）—— 这样链步的 token 接力可以全在设备侧完成，不再每步 D2H。
    /// 表是**常量**（boot 建一次，图里烘死）；词表切换（不同档）走 boot 重建。
    async fn draft_head_id_map(session: &mut GraphPlan<D>, ids: &[u32]) -> Result<Bytes> {
        let raw: Vec<u8> = ids.iter().flat_map(|&v| (v as f32).to_le_bytes()).collect();
        session
            .face_mut()
            .htod_async(Dtype::F32, &vec![ids.len()], &raw, "qwen4.draft_head_map")
            .await
    }

    async fn build_draft_head_subset(
        session: &mut GraphPlan<D>,
        boot: &FleetBoot<'_>,
    ) -> Result<Option<crate::spec::DraftHeadPick>> {
        use crate::spec::{
            select_draft_vocab, DraftHeadI8Subset, DraftHeadPick, DraftHeadSubset,
        };
        let q4 = match boot
            .model
            .as_any()
            .downcast_ref::<owl_models::layers::qwen4::Qwen4Model>()
        {
            Some(m) => m,
            None => return Ok(None),
        };
        // 档位来自 `[spec] mtp_draft_vocab`（单一事实源；零 env）：
        // `full` = 关子集，草稿步用全表头（W22 之前的行为，逐位一致）。
        let vocab_mode = boot.spec.mtp_draft_vocab;
        if vocab_mode == owl_shared::config::MtpDraftVocab::Full {
            owl_shared::log_info!("boot", "草稿子集头: mtp_draft_vocab=full ⇒ 用全表头");
            return Ok(None);
        }
        // 头型分叉（两条存储形态，同一子集判据）：
        // ① GGUF 块槽 ⇒ 拷块字节（`expert_gguf_gemm` 打分）
        // ② int8 行量化头 ⇒ 拷 q 行 + s 行（`lm_head_i8_bank` 打分）
        // 其它（f16/GGUF tied 无块槽…）⇒ 全表/前缀头，返回 None。
        let t0 = std::time::Instant::now();
        let i8_head = if q4.embed.head_gguf().is_none() {
            q4.embed.head_i8_parts()
        } else {
            None
        };
        let gguf_head = q4.embed.head_gguf();
        let Some(tok) = boot.tok else {
            return Ok(None);
        };
        let ids = match select_draft_vocab(tok, q4.vocab_size(), boot.spec.mtp_draft_vocab) {
            Ok(v) => v,
            Err(e) => {
                owl_shared::log_warn!("boot", "草稿子集头: 选子集失败({e}) ⇒ 用全表头");
                return Ok(None);
            }
        };
        if ids.len() < DraftHeadSubset::MIN_ROWS {
            owl_shared::log_warn!(
                "boot",
                "草稿子集头: 子集只有 {} 行（< {}）⇒ 用全表头",
                ids.len(),
                DraftHeadSubset::MIN_ROWS
            );
            return Ok(None);
        }
        // 连续 run 合并（相邻 id 直接连段），一段一次 D2D
        let mut runs: Vec<(usize, usize)> = Vec::new(); // (start, len) in ids-array index
        for (i, _) in ids.iter().enumerate() {
            match runs.last_mut() {
                Some((st, ln)) if *st + *ln == i && ids[i] == ids[i - 1] + 1 => *ln += 1,
                _ => runs.push((i, 1)),
            }
        }
        let n_sub = ids.len();
        // **优先级**（唯一规范）：挑选行子集在场 ⇒ `[spec] mtp_head_rows` 不生效。
        // 两条路都能省字节，但子集是"按内容选行"（中英都保住），前缀是"按 id 截断"
        // （砍 CJK）⇒ 同时开时让子集赢，并**说出来**（不静默忽略配置）。
        if boot.spec.mtp_head_rows > 0 {
            owl_shared::log_info!(
                "boot",
                "草稿子集头在场（{n_sub} 行）⇒ [spec] mtp_head_rows={} 不生效（挑选行优先）",
                boot.spec.mtp_head_rows
            );
        }
        // ① **GGUF 块槽头**：拷块字节（原路，逐 run D2D）
        if let Some((head, ty, k)) = gguf_head {
            let (rows, row_bytes) = (head.shape()[0], head.shape()[1]);
            let head_blk = match head.op() {
                owl_models::ops::Op::Block { id } => {
                    owl_iface::contract::Bytes::new(*id, 0, Dtype::U8, 2)
                }
                _ => {
                    owl_shared::log_warn!("boot", "草稿子集头: 头表不是块叶 ⇒ 用全表头");
                    return Ok(None);
                }
            };
            let bank = session
                .face_mut()
                .alloc_uninit(Dtype::U8, n_sub * row_bytes, "qwen4.draft_head_subset")
                .await?;
            let bank_view = TensorOps::of_block(bank.id, Dtype::U8, vec![n_sub, row_bytes]);
            {
                let face = session.face_mut();
                for (st, ln) in &runs {
                    // 源 = 头表第 ids[*st] 行；目标 = bank 第 *st 行
                    face.copy_block_at(
                        &head_blk,
                        ids[*st] as usize * row_bytes,
                        &bank,
                        *st * row_bytes,
                        ln * row_bytes,
                    )
                    .await
                    .map_err(|e| ModelError::EngineInvariant {
                        what: format!("草稿子集头: 拷行段失败 (id {} 起 {ln} 行): {e}", ids[*st]),
                    })?;
                }
            }
            // 单槽区间常量块（`expert_gguf_gemm` 的 off = {0,1}）
            let off = session
                .face_mut()
                .htod_async(
                    Dtype::F32,
                    &vec![2],
                    &[0.0f32, 1.0]
                        .iter()
                        .flat_map(|f| f.to_le_bytes())
                        .collect::<Vec<u8>>(),
                    "qwen4.draft_head_off",
                )
                .await?;
            owl_shared::log_info!(
                "draft-head-subset",
                "gguf-blocks {n_sub} 行 / {:.1} MiB（表 {rows} 行 {:.0} MiB 的 {:.0}%）、{}\
                 段 D2D、{:.2}s",
                (n_sub * row_bytes) as f64 / (1u64 << 20) as f64,
                (rows * row_bytes) as f64 / (1u64 << 20) as f64,
                100.0 * n_sub as f64 / rows as f64,
                runs.len(),
                t0.elapsed().as_secs_f32()
            );
            // **设备侧映射表**（`id = map[子集下标]`；图内换域，链步不再回 host）
            let map = Self::draft_head_id_map(session, &ids).await?;
            return Ok(Some(DraftHeadPick::Gguf(DraftHeadSubset {
                bank: bank_view,
                ty,
                rows: n_sub,
                row_to_id: ids,
                off: TensorOps::of_block(off.id, Dtype::F32, vec![2]),
                map: Some(map),
                k,
            })));
        }
        // ② **int8 行量化头**：拷 q 行（行主，k 字节）+ s 行（4 B）
        let Some((q, s, hrows)) = i8_head else {
            owl_shared::log_info!(
                "boot",
                "草稿子集头: 头表既不是 GGUF 块槽也不是 int8 行量化 ⇒ 用全表/前缀头"
            );
            return Ok(None);
        };
        let k = q.shape().last().copied().unwrap_or(0);
        if hrows != q4.vocab_size() {
            // 词表切档（TP 分片头）下标域不是全词表 ⇒ 本子集不适用（不猜）
            owl_shared::log_warn!(
                "boot",
                "草稿子集头: int8 头行数 {hrows} ≠ 词表 {}（词表切档？）⇒ 用全表/前缀头",
                q4.vocab_size()
            );
            return Ok(None);
        }
        if k == 0 || k != q4.embed().d_dim() {
            owl_shared::log_warn!(
                "boot",
                "草稿子集头: int8 头行宽 {k} ≠ hidden {} ⇒ 用全表/前缀头",
                q4.embed().d_dim()
            );
            return Ok(None);
        }
        let q_blk = match q.op() {
            owl_models::ops::Op::Block { id } => {
                owl_iface::contract::Bytes::new(*id, 0, Dtype::I8, 2)
            }
            _ => {
                owl_shared::log_warn!("boot", "草稿子集头: int8 头 q 不是块叶 ⇒ 用全表头");
                return Ok(None);
            }
        };
        let s_blk = match s.op() {
            owl_models::ops::Op::Block { id } => {
                owl_iface::contract::Bytes::new(*id, 0, Dtype::F32, 1)
            }
            _ => {
                owl_shared::log_warn!("boot", "草稿子集头: int8 头 s 不是块叶 ⇒ 用全表头");
                return Ok(None);
            }
        };
        let q_bank = session
            .face_mut()
            .alloc_uninit(Dtype::I8, n_sub * k, "qwen4.draft_head_i8_q")
            .await?;
        let s_bank = session
            .face_mut()
            .alloc_uninit(Dtype::F32, n_sub, "qwen4.draft_head_i8_s")
            .await?;
        // 逐 run 拷 q（k B/行）与 s（4 B/行）：一条 `copy_batch`（段数 ~1e4 也一次往返）
        let mut copies: Vec<(
            owl_iface::contract::Bytes,
            usize,
            owl_iface::contract::Bytes,
            usize,
            usize,
        )> = Vec::with_capacity(2 * runs.len());
        for (st, ln) in &runs {
            let row = ids[*st] as usize;
            copies.push((q_blk.clone(), row * k, q_bank.clone(), *st * k, ln * k));
            copies.push((s_blk.clone(), row * 4, s_bank.clone(), *st * 4, ln * 4));
        }
        session
            .face_mut()
            .copy_batch(&copies)
            .await
            .map_err(|e| ModelError::EngineInvariant {
                what: format!("草稿子集头: int8 拷行段失败({} 段): {e}", copies.len()),
            })?;
        // **自检**（boot；2 行 × 2 块）：拷完逐字节比一次源/宿 ⇒ `copy_block/copy_batch`
        // 的偏移或 dtype 口径错了会当场响亮失败，而不是训出一堆怪草稿后才归因。
        {
            let face = session.face_mut();
            for (probe, idx) in [(0usize, 0usize), (n_sub - 1, n_sub - 1)] {
                let src_row = ids[probe] as usize;
                let mut want = vec![0u8; k];
                face.dtoh_at(&q_blk, src_row * k, &mut want).await?;
                let mut got = vec![0u8; k];
                face.dtoh_at(&q_bank, idx * k, &mut got).await?;
                if want != got {
                    let first = want
                        .iter()
                        .zip(got.iter())
                        .position(|(a, b)| a != b)
                        .unwrap_or(0);
                    return Err(ModelError::EngineInvariant {
                        what: format!(
                            "草稿子集头: int8 q 拷行自检失败（子集第 {probe} 行 = id {src_row}，\
                             首差字节 {first}: {:?} vs {:?}）",
                            want[first], got[first]
                        ),
                    });
                }
                let mut want_s = vec![0u8; 4];
                face.dtoh_at(&s_blk, src_row * 4, &mut want_s).await?;
                let mut got_s = vec![0u8; 4];
                face.dtoh_at(&s_bank, idx * 4, &mut got_s).await?;
                if want_s != got_s {
                    return Err(ModelError::EngineInvariant {
                        what: format!(
                            "草稿子集头: int8 s 拷行自检失败（子集第 {probe} 行 = id {src_row}）"
                        ),
                    });
                }
            }
        }
        owl_shared::log_info!(
            "draft-head-subset",
            "i8-rows {n_sub} 行 / {:.1} MiB（头 {hrows} 行 {:.0} MiB 的 {:.0}%）、{}\
             段 copy_batch、{:.2}s",
            (n_sub * (k + 4)) as f64 / (1u64 << 20) as f64,
            (hrows * (k + 4)) as f64 / (1u64 << 20) as f64,
            100.0 * n_sub as f64 / hrows as f64,
            runs.len(),
            t0.elapsed().as_secs_f32()
        );
        let map = Self::draft_head_id_map(session, &ids).await?;
        Ok(Some(DraftHeadPick::I8(DraftHeadI8Subset {
            q: TensorOps::of_block(q_bank.id, Dtype::I8, vec![n_sub, k]),
            s: TensorOps::of_block(s_bank.id, Dtype::F32, vec![n_sub]),
            rows: n_sub,
            row_to_id: ids,
            map: Some(map),
        })))
    }

    /// **③b.4 Qwen4 内建 MTP 的草稿步图**（W20 §38.10；`t` = 本步行数 = m+1 ≤ depth+1）。
    ///
    /// 语义与 `Engine::builtin_mtp_steps` 的 eager 版**逐位同源**（同一套算子声明），
    /// 只是把 ~100 个节点的主机价摊成一次回放：
    ///
    /// ```text
    /// h[t, hc·H] + tok_ext[t] → MtpFront（组RMS + 逐 stream eh_proj）
    ///   → 一层 Qwen4（HC → QSA（草稿池 KV + indexer cache）→ combine → HC → MoE → combine）
    ///   → HC head_mix → 末行 lm_head → argmax = 草稿
    /// ```
    ///
    /// 输入槽 = 草稿池的 K/V 叶（捕获期烘死）+ 每步小表（位型过线）；
    /// 输出 = `tok`（末行 argmax）。`res_hc` 不进图 —— depth>1 的链步未接线（W6）。
    async fn plan_builtin_mtp_step(
        extra_faces: &mut Vec<D>,
        boot: &FleetBoot<'_>,
        _t0: T,
        t: usize,
        sub: Option<&crate::spec::DraftHeadPick>,
    ) -> Result<Option<GraphPlan<D>>> {
        let pool = boot.pool;
        let _dims = boot.dims;
        let knobs = boot.knobs;
        let tp = boot.tp.clone();
        // 草稿池面：KV 叶 + indexer cache + gmax（boot 期已备齐，缺 = 只 skit）
        let Some((kc, vc)) = pool.mtp_kv_leaf() else {
            return Ok(None);
        };
        let Some(qsa_cache) = pool.qsa_mtp_cache() else {
            return Ok(None);
        };
        let gmax = pool.qsa_mtp_gmax().unwrap_or(0);
        let nb = pool.geom.nb;
        let cols = boot.spec.builtin_mtp_h;
        let vocab = boot.model.logits_vocab();
        // **打分头前缀上限**（`[spec] mtp_head_rows`；0 = 全表）—— 图里烘成常量：
        // 改档必须重捕（boot 期一次性事实，与 depth 同律）。
        let head_rows = boot.spec.mtp_head_rows;
        let env = boot.spec.draft_env;
        let model = Arc::clone(&boot.model);
        let rope = boot.rope.clone();
        // **归因档**（`[probes] force_eager_mtp_step`；生产恒 false）：图内越界在
        // CUDA graph 里没有核名 —— 降成 eager 后每个核都是具名发射
        // （配 `CUDA_LAUNCH_BLOCKING=1` + `[cuda] trace_ring` 点名现场）。
        if knobs.probes.force_eager_mtp_step {
            owl_shared::log_info!(
                "boot",
                "Qwen4 MTP 草稿步图(t={t}) 被 [probes] force_eager_mtp_step 关掉 ⇒ eager"
            );
            return Ok(None);
        }
        let Some(face) = extra_faces.pop() else {
            owl_shared::log_warn!("boot", "Qwen4 MTP 草稿步图(t={t}) face 耗尽 → eager");
            return Ok(None);
        };
        // 子集头随图捕获（`sub` 的 bank/off 都是持久块 ⇒ 图里烘死）
        let pick_ref = sub.cloned();
        let mut pins = vec![
            InputSlot::f16("h", t * cols).shape(vec![t, cols]),
            InputSlot::f32("tok_ext", t).rank1(),
            InputSlot::f32("pos_ext", t).rank1(),
            InputSlot::f32("slots_ext", t).rank1(),
            InputSlot::f32("lens_ext", t).rank1(),
            // QSA 步表（与 decode/verify 图同名同义；u32 走 f32 位型）
            InputSlot::u32("qsa_t2r", t).rank1(),
            InputSlot::u32("qsa_lpos", t).rank1(),
            InputSlot::u32("qsa_vis", t).rank1(),
            // 工作项定宽 = t（每行最多完成 1 个 group；空位写 wslot = u32::MAX）
            InputSlot::u32("qsa_wseq", t).rank1(),
            InputSlot::u32("qsa_wgroup", t).rank1(),
            InputSlot::u32("qsa_wslot", t)
                .rank1()
                .init(vec![f32::from_bits(u32::MAX); t]),
            InputSlot::f32("qsa_wpos", t).rank1(),
            InputSlot::u32("qsa_base", 1).rank1(),
            InputSlot::u32("qsa_qstart", 2)
                .rank1()
                .init(vec![0.0, f32::from_bits(t as u32)]),
            // 页表宽 = 池宽（链短于池宽时补 0；build_metadata 只读有效页）
            InputSlot::u32("qsa_bt_u32", nb).shape(vec![1, nb]),
            InputSlot::f32("qsa_bt_f32", nb).shape(vec![1, nb]),
        ];
        // 图槽恒为 [1, len]（PlanCtx 的声明形）⇒ 闭包里 reshape 回 [t]
        pins.shrink_to_fit();
        let (g, outcome) = GraphPlan::plan(
            face,
            env,
            tp,
            GraphPlanDesc {
                inputs: pins,
                outputs: vec![
                    OutputSlot {
                        name: "tok".into(),
                        shape: vec![1, 1],
                        dtype: Dtype::F32,
                        layout: RowLayout::Rows,
                    },
                    // 链步的 h 接力（`res_hc`，= llama.cpp `t_h_nextn`）：
                    // depth>1 的下一步直接从这里 D2D 拷末行，不落 host。
                    OutputSlot {
                        name: "res_hc".into(),
                        shape: vec![t, cols],
                        dtype: Dtype::F16,
                        layout: RowLayout::Rows,
                    },
                ],
                capture: !knobs.no_graph,
                slab_fixed: fixed_slab_mb(knobs).is_some(),
                slab_mb: fixed_slab_mb(knobs),
                debug_probe: knobs.probes.debug,
                reclaim_capture: true,
                warmup: true,
            },
            move |sc: &PlanCtx| -> Result<()> {
                let h = sc.input("h")?.reshape(vec![t, cols]);
                let tok_t = sc.input("tok_ext")?.reshape(vec![t]);
                let pos_t = sc.input("pos_ext")?.reshape(vec![t]);
                let slots_t = sc.input("slots_ext")?.reshape(vec![t]);
                let lens_t = sc.input("lens_ext")?.reshape(vec![t]);
                let t2r = sc.input("qsa_t2r")?.reshape(vec![t]);
                let lpos = sc.input("qsa_lpos")?.reshape(vec![t]);
                let vis = sc.input("qsa_vis")?.reshape(vec![t]);
                let wseq = sc.input("qsa_wseq")?.reshape(vec![t]);
                let wgroup = sc.input("qsa_wgroup")?.reshape(vec![t]);
                let wslot = sc.input("qsa_wslot")?.reshape(vec![t]);
                let wpos = sc.input("qsa_wpos")?.reshape(vec![t]);
                let qbase = sc.input("qsa_base")?;
                let qstart = sc.input("qsa_qstart")?;
                let bt_u32 = sc.input("qsa_bt_u32")?;
                let bt_f32 = sc.input("qsa_bt_f32")?;
                let tables = owl_models::layers::qwen4::qsa::QsaStepTables {
                    token_to_req: &t2r,
                    logical_pos: &lpos,
                    visible: &vis,
                    work_seq: &wseq,
                    work_group: &wgroup,
                    work_slot: &wslot,
                    work_pos: &wpos,
                    seq_base: &qbase,
                    query_start: &qstart,
                    block_table_u32: &bt_u32,
                    block_table_f32: &bt_f32,
                    gmax,
                    // 图档冻结 W = budget + compress - 1（与 decode 图同律）
                    w_cap: None,
                };
                let kv = KvBuffers {
                    k_cache: kc.clone(),
                    v_cache: vc.clone(),
                    slots: slots_t.clone(),
                    kv_lens: lens_t.clone(),
                    block_tables: bt_f32.clone(),

                    int8: None,
                };
                let q4 = model
                    .as_any()
                    .downcast_ref::<owl_models::layers::qwen4::Qwen4Model>()
                    .ok_or_else(|| ModelError::Msg("Qwen4 MTP 步图: 主模型不是 Qwen4".into()))?;
                let mtp = q4
                    .mtp
                    .as_ref()
                    .ok_or_else(|| ModelError::Msg("Qwen4 MTP 步图: 模型未建 MTP 头".into()))?;
                let mut ctx = ForwardCtx::minimal(t);
                ctx.kind = if t == 1 {
                    owl_models::module::StepKind::Decode
                } else {
                    owl_models::module::StepKind::Prefill
                };
                ctx.pos = Some(&pos_t);
                ctx.kv = Some(&kv);
                ctx.kv_slots = Some(&slots_t);
                ctx.kv_lens = Some(&lens_t);
                ctx.qsa_tables = Some(&tables);
                ctx.qsa_cache = Some(&qsa_cache);
                ctx.rope = Some(&rope);
                ctx.env = env;
                ctx.paged = mtp.paged_layer();
                let e = owl_models::module::Module::forward(q4.embed(), &tok_t, &ctx);
                let out = mtp.forward_streams(&h, &e, &ctx)?;
                let yw = out.y.shape()[1];
                let last_y = out.y.slice_view((t - 1) * yw, vec![1, yw]);
                // **打分头**：唯一真源 = `draft_head_logits`（与 eager 路同源）。
                // 子集在场的输出是**子集下标**（host 用 `row_to_id` 映回）；
                // `mtp_head_rows > 0` 的前缀子集输出下标**直接是 token id**。
                let (logits, n_rows) = crate::spec::draft_head_logits(
                    q4,
                    pick_ref.as_ref(),
                    &env.gguf,
                    &last_y,
                    head_rows,
                    vocab,
                );
                let idx = owl_models::ops::argmax_f32idx(&logits, n_rows, 0);
                // **子集下标 → token id**（图内一步换域）：链步的 embedding 查表、
                // 以及本图的 `tok` 输出都必须是**全词表 id**。子集缺席时 argmax
                // 已经是 id（全表头），不做任何事。
                let tok = match pick_ref.as_ref().and_then(|p| p.map_blk()) {
                    Some(map) => {
                        let table = TensorOps::of_block(map.id, Dtype::F32, vec![n_rows, 1]);
                        owl_models::ops::gather_table_rows(&table, &idx, 1, 1)
                    }
                    None => idx,
                };
                sc.output("tok", &tok)?;
                sc.output("res_hc", &out.h)
            },
        )
        .await?;
        match outcome {
            PlanOutcome::Captured => Ok(Some(g)),
            other => {
                owl_shared::log_info!("boot", "Qwen4 MTP 步图(t={t}) 降级({other:?}) → eager");
                Ok(None)
            }
        }
    }

    /// ③c MTP propose 桶形图族(E5-M5;index = m ∈ 0..=depth —— 全接受
    /// m=depth 也要出下轮草稿;extend m+1 行 + k-1 链步;
    /// hidden = verify hid 槽前缀视图;lm_head/链全部入图)。
    async fn plan_propose_family(
        vg: &GraphPlan<D>,
        extra_faces: &mut Vec<D>,
        boot: &FleetBoot<'_>,
        _t0: T,
        depth: usize,
    ) -> Result<Vec<GraphPlan<D>>> {
        let Some(mtp) = boot.spec.drafter.as_ref().and_then(|d| d.mtp_arc()) else {
            return Ok(Vec::new());
        };
        let pool = boot.pool;
        let dims = boot.dims;
        // MTP 草稿层/链步池是 F16(StatePool 按目标 dims.dtype 分配),
        // 不能用主 env(fp8 生产档会选到 fp8 读核)。
        let env = boot.spec.draft_env;
        let tp = boot.tp.clone();
        let knobs = boot.knobs;
        let spec_depth = depth;
        let mut propose_graphs = Vec::new();
        let hid_blk = vg
            .output_block("hid")
            .ok_or_else(|| ModelError::EngineInvariant {
                what: "verify 图输出槽 hid 缺席(图装配与声明不一致)".into(),
            })?;
        // 链步 decode 读核 scratch(seqs=1;与 draft.rs eager 路同源):
        // kNHD 池落 v1 = 布局错位 → 草稿垃圾(2026-10-13 守卫捕获)
        let attn_v2_pool = pool.attn_v2_scratch();
        let extend_v2_pool = pool.verify_attn_v2_scratch();
        for m in 0..=spec_depth {
            // move 闭包逐个消耗 → 每轮取一份克隆
            let attn_v2_p = attn_v2_pool.clone();
            let extend_v2_p = extend_v2_pool.as_ref().and_then(|s| s.prefix(m + 1));
            let m1 = m + 1;
            let model_p = Arc::clone(&boot.model);
            let mtp = Arc::clone(&mtp);
            let rp_p = boot.rope.clone();
            let kv_leaf = pool
                .mtp_kv_leaf()
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "MTP KV 池句柄缺席(draft 档位不一致)".into(),
                })?;
            let bt_leaf = pool
                .bt_mtp_leaf()
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "MTP 块表槽缺席(草稿档位不一致)".into(),
                })?;
            let bt_nb = *bt_leaf.shape().last().unwrap_or(&1);
            let hid = hid_blk.clone();
            let env_p = env;
            let vocab = boot.model.vocab_size();
            let mut pins = vec![
                InputSlot::f32("tok_ext", m1),
                InputSlot::f32("pos_ext", m1),
                InputSlot::f32("slots_ext", m1),
                InputSlot::f32("lens_ext", m1),
            ];
            // MTP extend 的 v2 伪序列页表(每行同一条 MTP 页链)
            pins.push(InputSlot::f32("v2_bt8", m1 * bt_nb));
            for j in 0..spec_depth - 1 {
                pins.push(InputSlot::f32(format!("c{j}_pos"), 1));
                pins.push(InputSlot::f32(format!("c{j}_slots"), 1));
                pins.push(InputSlot::f32(format!("c{j}_lens"), 1));
                // Windowed-MTP：chain 每步自己的读表（window=0 时填完整链）
                pins.push(InputSlot::f32(format!("c{j}_bt"), bt_nb));
            }
            pins.push(InputSlot::f32("seq_cu", 2).init(vec![0.0, m1 as f32]));
            let Some(pface) = extra_faces.pop() else {
                return Err(owl_iface::contract::ModelError::Msg(format!(
                    "propose 图 face 耗尽(m={m}/depth={spec_depth}):检查 fleet_faces(depths) 预算（每档 fold+propose + verify）"
                )));
            };
            let (pg, pout) = GraphPlan::plan(
                pface,
                env,
                tp.clone(),
                GraphPlanDesc {
                    inputs: pins,
                    outputs: vec![OutputSlot {
                        name: "drafts".into(),
                        shape: vec![spec_depth, 1],
                        dtype: Dtype::F32,
                        layout: RowLayout::Rows,
                    }],
                    capture: !knobs.no_graph,
                    slab_fixed: fixed_slab_mb(knobs).is_some(),
                    slab_mb: fixed_slab_mb(knobs),
                    debug_probe: knobs.probes.debug,
                    // 本族不加锚定回收(plain 口径:窗内块常驻 —— 历史行为零变化)
                    // 锚定活性回收(2026-10-15 归因之修②):本族 plain 口径是**分配总和**
                    // (verify 图实测 133MiB 而真活跃 ~19MB)⇒ 开 scoped 归约,
                    // slab 容量 = 峰值活跃集。机制门 = graph_plan::gpu_capture_reclaim_matches_eager
                    // + 族恒等门(fold/propose/verify 各有对拍)。
                    reclaim_capture: true,
                    warmup: true,
                },
                move |sc: &PlanCtx| -> Result<()> {
                    // PlanCtx 输入声明形 [1, len] → flatten(行主前缀)
                    let tok_ext = sc.input("tok_ext")?.reshape(vec![m1]);
                    let pos_ext = sc.input("pos_ext")?.reshape(vec![m1]);
                    let slots_ext = sc.input("slots_ext")?.reshape(vec![m1]);
                    let lens_ext = sc.input("lens_ext")?.reshape(vec![m1]);
                    let seq_cu = sc.input("seq_cu")?;
                    let v2_bt8 = sc.input("v2_bt8")?.reshape(vec![m1, bt_nb]);
                    let bt = bt_leaf.clone();
                    let kv_ext = KvBuffers {
                        k_cache: kv_leaf.0.clone(),
                        v_cache: kv_leaf.1.clone(),
                        slots: slots_ext.clone(),
                        kv_lens: lens_ext.clone(),
                        block_tables: bt.clone(),

                        int8: None,
                    };
                    let hid_view = TensorOps::of_block(hid.id, dims.dtype, vec![m1, dims.hidden]);
                    let mut chain: Vec<(TensorOps, KvBuffers)> = Vec::new();
                    for j in 0..spec_depth - 1 {
                        let pos_c = sc.input(&format!("c{j}_pos"))?;
                        let slots_c = sc.input(&format!("c{j}_slots"))?;
                        let lens_c = sc.input(&format!("c{j}_lens"))?;
                        let bt_c = sc.input(&format!("c{j}_bt"))?;
                        chain.push((
                            pos_c,
                            KvBuffers {
                                k_cache: kv_leaf.0.clone(),
                                v_cache: kv_leaf.1.clone(),
                                slots: slots_c.clone(),
                                kv_lens: lens_c.clone(),
                                block_tables: bt_c,

                                int8: None,
                            },
                        ));
                    }
                    let chain_refs: Vec<(&TensorOps, &KvBuffers)> =
                        chain.iter().map(|(p, k)| (p, k)).collect();
                    let droot = mtp.propose_ext(
                        &tok_ext,
                        &hid_view,
                        &pos_ext,
                        &kv_ext,
                        &slots_ext,
                        &lens_ext,
                        &seq_cu,
                        &chain_refs,
                        model_p.embed(),
                        &rp_p,
                        vocab,
                        env_p,
                        // 图步链读核也走 v2(同 draft.rs:kNHD 池落 v1 = 错位)
                        attn_v2_p.clone(),
                        extend_v2_p.clone(),
                        Some(&v2_bt8),
                    );
                    sc.output("drafts", &droot)
                },
            )
            .await?;
            match pout {
                PlanOutcome::Captured => {
                    owl_shared::log_info!("boot", "propose 桶形图捕获(m={m})");
                    propose_graphs.push(pg);
                }
                other => {
                    owl_shared::log_info!("boot", "propose 图降级(m={m},{other:?})→ eager propose")
                }
            }
        }
        Ok(propose_graphs)
    }
}
