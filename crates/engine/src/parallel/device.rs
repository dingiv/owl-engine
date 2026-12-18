//! **执行设备域**：rank0 / peer 束 + 视觉 merged 缓存。
//!
//! 这一户拥有 `RankDev`（每 rank 的池/图/模型/env/spec 运行态）与 VLM 缓存；
//! logits 读面、相位、图族事实、swap 等设备侧方法落在这里。

use super::*;
use crate::engine::RankDev;
use crate::sampling::concat_head_rows;
use crate::sched::turn::{chain_alloc_tokens, generation_target_for, GenerationKind};
use crate::spec::DraftHead as _;
use crate::vision::VlmMergedCache;
use owl_iface::contract::DeviceClient;
use owl_models::ops::PlanNode;
use owl_store::Store;

/// 执行设备域（单卡 = 1 rank；TP = 2 rank）。
pub struct DeviceSet<D: DeviceClient> {
    /// **主 rank**：单卡 = 唯一；TP = rank0；**PP = 首段**。
    ///
    /// 为什么 PP 把**首段**放主位（`parallel/pp.rs` 的 `into_running` 定谳）：
    /// PLE 查表、step 输入表、prefill 段表都在这一面 —— 与 `SpecRuntime` 的
    /// **决策面**同侧（`dev.spec_rt` 是调度/轮读的那份）。段切分因此不动任何
    /// 写面；只产 4 条流的末段放 `peer`。
    ///
    /// ⚠️ **头/采样/`mtp_h`/草稿器在末段**（`peer`）⇒ 投机读面走 [`Self::spec_dev`]，
    /// 不许直接读 `dev`（旧注释把两者写反过，2026-12-16 订正）。
    pub(crate) dev: RankDev<D>,
    /// 次 rank：TP = rank1（镜像）；PP = **末段**（head / 采样 / MTP 草稿）。
    pub(crate) peer: Option<RankDev<D>>,
    pub(crate) vlm_cache: [VlmMergedCache; 2],
    /// **流水线段数**（1 = 单卡/TP；2 = PP）。
    pub(crate) stages: usize,
    /// **段间 hand-off**（仅 PP；`None` = 单卡/TP）。
    pub(crate) link: Option<crate::parallel::StageLink>,
    /// **prefill 乒乓**（仅 PP；两级都 `None` = 单卡/TP 或管道空）。
    ///
    /// 两级的原因（2026-12-16 实测定谳）：只把「末段入队」延后一个 chunk、
    /// D2H 仍留在**同一拍**时，host 会**阻塞在 D2H 上等首段算完**（首段设备
    /// 时间 ≈92 ms > 本拍剩余 host 工作 0）⇒ 设备重叠了（nsys 同忙 0→51 ms）
    /// 而 `prefill.enq.wall` 不变（204 vs 204.6）。把 D2H 也延后一拍，它才有
    /// 93 ms 的 host 工作（上一拍末段的入队）垫在中间 ⇒ 等待≈0。
    pub(crate) pp_ready: Option<PpPipe>,
    pub(crate) pp_inflight: Option<PpInflight>,
    /// **P2P 段间 hand-off**（2026-12-16；boot 期握手成功才有）。
    ///
    /// 有它就用**单级**流水（host 不碰载荷、也不等设备）：设备侧由
    /// `owl_ho_publish/wait` 游标把次序钉住。没有则退回 host bounce 的两级档。
    pub(crate) pp_p2p: Option<PpP2p>,
    /// **P2P 档的滞后队列**（≤2 条）：`call c` 只把 chunk c 的 ready 发布出去，
    /// `stage1(c−2)` 才是本拍做的事 —— 两拍滞后才让“自旋已被满足”成立，
    /// 从而不撞末段入队里的整流同步（实测单拍滞后仍 +64 ms）。
    pub(crate) pp_pending: std::collections::VecDeque<PpPipe>,
}

/// **PP 段间 P2P 资产**（boot 期一次分配；两段各持自己那份游标）。
///
/// 形状（首段 = `dev`，末段 = `peer`）：
/// - `ready_own[i][s]`：首段自己的槽（2 槽 × hc 条流），chunk 出口抄进去；
/// - `ready_alias[i][s]`：末段导入的**只读**别名（核直接读，实测 6.3 GB/s）；
/// - `rel_own`：末段自己的 release 游标块；`rel_alias`：首段导入的别名；
/// - 游标**各住自己一侧**（跨卡写被驱动拒，实测 `CUDA_ERROR_INVALID_VALUE`）。
pub(crate) struct PpP2p {
    pub(crate) ready_own: Vec<Vec<owl_iface::contract::Bytes>>,
    pub(crate) ready_alias: Vec<Vec<owl_iface::contract::Bytes>>,
    pub(crate) ready_flags_own: owl_iface::contract::Bytes,
    pub(crate) ready_flags_alias: owl_iface::contract::Bytes,
    pub(crate) rel_own: owl_iface::contract::Bytes,
    pub(crate) rel_alias: owl_iface::contract::Bytes,
    pub(crate) err_first: owl_iface::contract::Bytes,
    pub(crate) err_last: owl_iface::contract::Bytes,
    pub(crate) cap_rows: usize,
    pub(crate) hidden: usize,
    /// 每 chunk 递增（1 起；0 = 从未写过）。
    pub(crate) seq: u32,
}

/// **prefill 乒乓的在飞载荷**（M4 步②；2026-12-16）。
///
/// 语义：首段（`peer` 位）已算完 chunk `c`、4 条 HC 流已 D2H 回 host，
/// 但末段（`dev` 位 = head 侧）**还没入队** —— 下一次 `execute_prefill`
/// 才消费它。这样 `[stage1(c−1) 入队]` 与 `[stage0(c) 入队 + 算]` 叠在
/// 同一段时间里，而串行档是 `stage0(c−1) → handoff → stage1(c−1) → stage0(c)`。
///
/// 身份字段（`turn`/`sid`/`gdn_slot`）不是装饰：载荷只在同一 turn 的相邻
/// chunk 之间有义，换 turn 的滞留载荷意味着上一 turn 被弃置 ⇒ 由调用点
/// 显式处置（响亮告警 + 弃置，绝不静默当成新 turn 的输入）。
pub(crate) struct PpPipe {
    /// 段间载荷（4 条流，直接喂 `ChunkHost::hc_in`；每流 F16 `[t, hidden]`）。
    pub(crate) hs: Vec<owl_models::TensorOps>,
    /// 本 chunk 的行数（= `chunk_ids.len()`）。
    pub(crate) t: usize,
    /// 本 chunk 的 token（末段入队要用：位置/页链/草稿影子都从它推）。
    pub(crate) chunk_ids: Vec<u32>,
    pub(crate) base: usize,
    pub(crate) turn: u64,
    pub(crate) sid: u64,
    pub(crate) gdn_slot: usize,
    /// P2P 档：本 chunk 用的槽号与序号（host bounce 档恒 0）。
    pub(crate) slot: usize,
    pub(crate) seq: u32,
}

/// **PP 乒乓的第一级**：首段（末段之前那段）的出口块**还在设备上**，等下一拍
/// 的 `dtoh` 才读回 host（M4 步②；2026-12-16）。
///
/// 为什么不在产出它的那一拍就读：`dtoh` 必须排空 COMPUTE（= 等首段算完
/// ≈92 ms），放在产出拍 = 100% 暴露；放在下一拍，前面有上一段入队的
/// ≈93 ms host 工作垫着，等待才≈0。
pub(crate) struct PpInflight {
    /// 首段出口的 4 个设备块（`ChunkHost::hc_out` 收集的 `Bytes`）。
    pub(crate) blocks: Vec<owl_iface::contract::Bytes>,
    pub(crate) t: usize,
    pub(crate) chunk_ids: Vec<u32>,
    pub(crate) base: usize,
    pub(crate) turn: u64,
    pub(crate) sid: u64,
    pub(crate) gdn_slot: usize,
}

impl<D: DeviceClient> DeviceSet<D> {
    pub(crate) fn new(dev: RankDev<D>, peer: Option<RankDev<D>>) -> Self {
        Self {
            dev,
            peer,
            vlm_cache: [VlmMergedCache::default(), VlmMergedCache::default()],
            stages: 1,
            link: None,
            pp_ready: None,
            pp_inflight: None,
            pp_p2p: None,
            pp_pending: std::collections::VecDeque::new(),
        }
    }

    /// **PP 装配**（首段 = dev，末段 = peer）。
    ///
    /// 为什么首段放主位：**PLE 的每步查表写槽**、KV 页表重写、step 输入表
    /// 都是 `dev` 面；把它们保持原样，代价只是 logits/token 的读面改成
    /// “PP 时读 peer”（见 [`Self::read_full_logits`] 等三个自适口）。
    pub(crate) fn new_pipeline(
        first: RankDev<D>,
        last: RankDev<D>,
        link: crate::parallel::StageLink,
    ) -> Self {
        Self {
            dev: first,
            peer: Some(last),
            vlm_cache: [VlmMergedCache::default(), VlmMergedCache::default()],
            stages: 2,
            link: Some(link),
            pp_ready: None,
            pp_inflight: None,
            pp_p2p: None,
            pp_pending: std::collections::VecDeque::new(),
        }
    }

    /// 是否流水线档（两段）。
    pub(crate) fn is_pipeline(&self) -> bool {
        self.stages > 1
    }

    /// **投机面（spec face）归属段**（M5-b；2026-12-16）。
    ///
    /// PP 里草稿器 / `mtp_h` 出口 / head / 采样槽 / fold / propose **全在末段**
    /// （`peer`），而 `dev` 是首段（PLE 查表、step 输入表在那一面）。
    /// 投机代码此前一律写死 `device.dev`，于是 PP 上即使图分好了段，
    /// 轮内读的仍是首段（无 head / 无草稿器）⇒ 静默或错读。
    ///
    /// 单卡 / TP：`stages == 1` ⇒ 恒 `dev`（旧行为逐字不变）。
    pub(crate) fn spec_dev(&self) -> &RankDev<D> {
        if self.is_pipeline() {
            self.peer.as_ref().unwrap_or(&self.dev)
        } else {
            &self.dev
        }
    }

    /// 见 [`Self::spec_dev`]。
    pub(crate) fn spec_dev_mut(&mut self) -> &mut RankDev<D> {
        if !self.is_pipeline() {
            return &mut self.dev;
        }
        match self.peer.as_mut() {
            Some(peer) => peer,
            None => &mut self.dev,
        }
    }

    /// 投机运行态（`SpecRuntime`）—— 与 [`Self::spec_dev`] 同一归属。
    pub(crate) fn spec_rt(&self) -> &crate::spec::SpecRuntime {
        &self.spec_dev().spec_rt
    }
}

impl<D: DeviceClient> DeviceSet<D> {
    /// 池页宽（0 = 未分页；调用方自行按语义取 `page1`）。
    pub(crate) fn page(&self) -> usize {
        self.dev.pool.geom.page
    }

    /// 池页宽，至少 1（大多数热路径的安全口径）。
    pub(crate) fn page1(&self) -> usize {
        self.page().max(1)
    }

    pub(crate) fn paged(&self) -> bool {
        self.dev.pool.geom.paged
    }

    pub(crate) fn pool_nb(&self) -> usize {
        self.dev.pool.geom.nb
    }

    pub(crate) fn block_bytes(&self) -> usize {
        self.dev.pool.block_bytes()
    }

    pub(crate) fn gdn_count(&self) -> usize {
        self.dev.pool.gdn_count()
    }

    pub(crate) fn snap_capacity(&self) -> usize {
        self.dev.pool.snap_capacity()
    }

    pub(crate) fn snap_used(&self) -> usize {
        self.dev.pool.snap_used()
    }

    pub(crate) fn hidden(&self) -> usize {
        self.dev.pool.geom.dims.hidden
    }

    pub(crate) fn dtype(&self) -> owl_models::Dtype {
        self.dev.pool.geom.dims.dtype
    }

    pub(crate) fn kv_dtype(&self) -> owl_iface::contract::Dtype {
        self.dev.pool.geom.kv_dtype
    }

    pub(crate) fn is_fp8(&self) -> bool {
        self.dev.pool.geom.is_fp8()
    }

    pub(crate) fn is_int8(&self) -> bool {
        self.dev.pool.geom.is_int8()
    }
}

impl<D: DeviceClient> DeviceSet<D> {
    /// 捕获三态结果(Captured = 回放态;EagerFallback = 同闭包直发)
    /// **face 句柄克隆**(HTTP 调试投影面出口;见 `apps/server` 的 `/debug/blocks`)
    pub fn face_clone(&self) -> Option<D> {
        self.dev.graphs.face_clone()
    }
    pub fn capture_outcome(&self) -> &crate::graph_plan::PlanOutcome {
        &self.dev.graphs.capture_outcome
    }
    /// 是否带 TP peer 束(双 rank 执行态;单卡 = false)
    pub fn has_peer(&self) -> bool {
        self.peer.is_some()
    }
    pub fn has_batch_graph(&self) -> bool {
        self.dev.graphs.batch.is_some()
    }
    /// **诊断出口**：读主 rank（rank0）会话图的命名输出（如 `logits`/`token`）。
    /// `None` = 该图无此输出槽。G8 对拍/数值归因用（S4 ⑤-K3）。
    /// ⚠️ **P1.1 词表切档下 `logits` 是半表**（本 rank 宽度 = `logits_vocab()`）；
    /// 要全表请用 [`Self::read_full_logits`]（唯一的“半表→全表”出口）。
    pub async fn read_output_f32(&mut self, name: &str) -> Result<Option<Vec<f32>>> {
        // **PP**：输出（token/logits/cand）都在**末段**（peer）⇒ 自适路由。
        if self.is_pipeline() {
            return self.read_peer_output_f32(name).await;
        }
        if !self.dev.graphs.session.has_output(name) {
            return Ok(None);
        }
        Ok(Some(self.dev.graphs.session.read_output_f32(name).await?))
    }
    /// **P1.1 词表切：logits 的“全表”读出口**（采样/诊断/接受判据的**唯一**入口）。
    ///
    /// - 未切档（`head_split = false`）：单次读 —— 与旧
    ///   `session.read_output_f32("logits")` **逐字节等价**（零开销）；
    /// - 词表切档：本 rank 半表 + peer 半表在 **host 拼接**（两 rank 同一进程
    ///   ⇒ 无新传输设施；列序 = 全局词表序：rank0 低半 + rank1 高半）。
    ///
    /// 形状 = `[rows, 2·half]`（`rows` 由半表长度推出：decode = 1，verify = depth+1）。
    /// **词表切实效判据**（P1.1）：本 rank 的 logits 宽 < 全量词表。
    /// **不读意图位**（`spec.head_split`）—— 意图可能被模型结构否定（tied 表
    /// 装载期已响亮拒；但“事实在模型里”才是拼接面的唯一判据）。
    pub(crate) fn head_split_active(&self) -> bool {
        self.dev.boot.model.logits_vocab() != self.dev.boot.model.vocab_size()
    }
    /// **候选采样读面**(2026-10-26;**2026-10-31 扩到单卡**):裸 decode 的
    /// `cand` 表 → 每行候选并集(全局索引升序)。`None` = 图没有候选槽
    /// (greedy 档 flavor / 未开采样)⇒ 调用方回退 `read_full_logits`。
    ///
    /// 两种拓扑:
    /// - **词表切**:本 rank 半表 + peer 半表,索引加 `/half_vocab` 偏移后 host 合并;
    /// - **单卡**(2026-10-31):本设备已经是**全词表行** ⇒ 直接解析 `[2·rows·K]`
    ///   (与 merge 同一布局,索引已全局)。此前单卡没有这条路 ⇒ 采样档每步回读
    ///   整行(verify 是 `depth1` 行)logits,实测 **-25%** 解码。
    pub(crate) async fn read_session_cands(&mut self) -> Result<Option<Vec<Vec<(f32, u32)>>>> {
        if self.is_pipeline() {
            let peer = self.peer.as_mut().ok_or_else(|| {
                owl_iface::contract::ModelError::EngineInvariant {
                    what: "PP: 缺末段（peer）".into(),
                }
            })?;
            return Self::cands_of(peer).await;
        }
        if !self.dev.graphs.session.has_output("cand") {
            return Ok(None);
        }
        let a = self.dev.graphs.session.read_output_f32("cand").await?;
        let Some(p) = self.peer.as_mut() else {
            // 单卡:全词表行的 top-K,索引已全局
            return Ok(Some(crate::sampling::parse_local_cands(&a)));
        };
        let half = self.dev.boot.model.logits_vocab();
        let b = p.graphs.session.read_output_f32("cand").await?;
        Ok(Some(crate::sampling::merge_sample_cands(&a, &b, 1, half)?))
    }
    pub(crate) async fn read_full_logits(&mut self, name: &str) -> Result<Vec<f32>> {
        // **PP**：logits 只在末段；读面自适（调用点零改动）。
        if self.is_pipeline() {
            return self.read_peer_full_logits(name).await;
        }
        let a = self.dev.graphs.session.read_output_f32(name).await?;
        if !self.head_split_active() {
            return Ok(a);
        }
        let half = self.dev.boot.model.logits_vocab();
        let p = self
            .peer
            .as_mut()
            .ok_or_else(|| ModelError::EngineInvariant {
                what: "词表切档缺 peer：半表拼接无对端（装配不一致）".into(),
            })?;
        let b = p.graphs.session.read_output_f32(name).await?;
        concat_head_rows(&a, &b, half)
    }
    /// **诊断出口**：读 peer（rank1）会话图输出（TP 对拍；**单卡 = None**）。
    /// 用途:G8 的"两 rank 同值"实证(AR 后两 rank 应**逐位相同**)。
    pub async fn read_peer_output_f32(&mut self, name: &str) -> Result<Option<Vec<f32>>> {
        let Some(p) = self.peer.as_mut() else {
            return Ok(None);
        };
        if !p.graphs.session.has_output(name) {
            return Ok(None);
        }
        Ok(Some(p.graphs.session.read_output_f32(name).await?))
    }
    /// 会话图是否有某输出槽（PP 路由到末段）。
    pub(crate) fn has_output(&self, name: &str) -> bool {
        if self.is_pipeline() {
            self.peer
                .as_ref()
                .is_some_and(|p| p.graphs.session.has_output(name))
        } else {
            self.dev.graphs.session.has_output(name)
        }
    }

    /// **末段（peer）的全表 logits**（PP；无词表切 —— PP v1 拒 `tp_vocab_split`）。
    pub(crate) async fn read_peer_full_logits(&mut self, name: &str) -> Result<Vec<f32>> {
        let p = self
            .peer
            .as_mut()
            .ok_or_else(|| ModelError::EngineInvariant {
                what: "PP: 缺末段（peer）—— logits 读不到".into(),
            })?;
        p.graphs.session.read_output_f32(name).await
    }

    /// 单个 rank 的候选表解析（PP 的末段 / 单卡共用）。
    async fn cands_of(r: &mut RankDev<D>) -> Result<Option<Vec<Vec<(f32, u32)>>>> {
        if !r.graphs.session.has_output("cand") {
            return Ok(None);
        }
        let a = r.graphs.session.read_output_f32("cand").await?;
        Ok(Some(crate::sampling::parse_local_cands(&a)))
    }

    /// 切"合批 spec 是否可用"（运行期；初值 = 编译期 `M2_BATCH_VERIFY`）。
    /// 顺带清 `batch_verify_disabled` 闩锁（否则上一臂的防呆门会污染下一臂）。
    pub fn set_batch_spec_enabled(&mut self, on: bool) {
        self.dev.spec_rt.batch_spec_enabled = on;
        self.dev.spec_rt.batch_verify_disabled = false;
        self.dev.spec_rt.batch_gate_tick = 0;
    }
    /// 切"eager fold"（`fold 图` ↔ `eager 记录重放`）。
    /// ⚠️ TP 档下 eager fold 有已知算术错误（见设计卷 §10.13），门里请按档取舍。
    pub fn set_force_eager_fold(&mut self, on: bool) {
        self.dev.spec_rt.force_eager_fold = on;
    }
    /// 本 build 是否**装了**合批 verify 图（≠ 运行期开关）。
    pub fn batch_spec_available(&self) -> bool {
        self.dev.graphs.has_spec_batch()
    }
    pub(crate) fn set_phase(&mut self, p: owl_models::env::EvalPhase) {
        self.dev.set_phase(p);
        self.dev.graphs.set_phase(p);
        // **TP 两 rank 相位必须同步**（2026-12-15）：AR leg 选择读 `ctx.env.phase`
        // （decode_like ⇒ ar2_cap 384KiB vs 256KiB）；旧代码只设 dev，peer 的
        // `RankDev.phase` 恒为 boot 相位（Unk）⇒ 在 (256KiB,384KiB] 载荷上 dev
        // 走 ar2、peer 走 f8/v1，游标永久失步。
        if let Some(peer) = self.peer.as_mut() {
            peer.set_phase(p);
            peer.graphs.set_phase(p);
        }
    }
    /// 丢弃两 rank 尚未 encode 的 DFlash2 tap 根块（仅中断路径）。
    ///
    /// 正常 turn 终局必须走 [`Self::drain_pending_dflash_all`]：encode 是
    /// 草稿 KV 的唯一写路径，丢掉会让下一 turn 命中前缀缓存时草稿 KV 缺口。
    pub(crate) async fn discard_pending_dflash_all(&mut self) -> Result<()> {
        let mut first: Option<ModelError> = None;
        if let Err(e) = self.dev.discard_pending_dflash().await {
            first = Some(e);
        }
        if let Some(peer) = self.peer.as_mut() {
            if let Err(e) = peer.discard_pending_dflash().await {
                if first.is_none() {
                    first = Some(e);
                }
            }
        }
        match first {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
    /// 补跑两 rank 尚未 encode 的 DFlash2 tap 根块（正常 turn 终局）。
    ///
    /// 短轮（首 token 后立即完成）会跨过 `pump` 起点的 drain，若直接收尾，
    /// `concat(hidden, taps)` 根块既会进 N4 清单，草稿 KV 也会缺这一段。
    /// 两 rank 都尝试；返回第一个错误，不因 rank0 失败跳过 rank1。
    pub(crate) async fn drain_pending_dflash_all(&mut self) -> Result<()> {
        let mut first: Option<ModelError> = None;
        if let Err(e) = self.dev.drain_pending_dflash().await {
            first = Some(e);
        }
        if let Some(peer) = self.peer.as_mut() {
            if let Err(e) = peer.drain_pending_dflash().await {
                if first.is_none() {
                    first = Some(e);
                }
            }
        }
        match first {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
    /// **句柄计数三元组**(诊断面;`/debug/vram`):`(hook_fail, window_unclosed, 窗内块数)`
    ///
    /// 判据:三者非零 = 有事件没入账 / 有窗未收 —— **可见**比"账看起来平"更重要。
    pub fn handle_probe(&self) -> (u64, u64, usize) {
        self.dev.graphs.dev_ctx_face().ledger_probe()
    }
    /// **默认池账(逐 rank;2026-10-20 §23.9)**:`/debug/vram` 的 `pools` 行。
    ///
    /// 为什么要它:`RELEASE_THRESHOLD=∞` 下**已 free 的块仍占物理显存**(池缓存);
    /// 块账只见 live ⇒ "物理 − live" 这部分在双 rank 上只长在 peer 一侧
    /// (实测 +3.3 GiB),不读数就只能瞎猜。
    // 结构性豁免(2026-11-02 clippy 清理):类型面 = 派发/表项签名;起别名会藏住"这一串到底是什么"
    #[allow(clippy::type_complexity)]
    pub async fn pool_probe(
        &mut self,
    ) -> Vec<(u8, std::result::Result<(u64, u64, u64, u64), String>)> {
        let mut out: Vec<(u8, std::result::Result<(u64, u64, u64, u64), String>)> = Vec::new();
        let r = self
            .dev
            .graphs
            .session
            .face_mut()
            .mem_pool_stats()
            .await
            .map_err(|e| e.to_string());
        out.push((0, r));
        if let Some(p) = self.peer.as_mut() {
            let r = p
                .graphs
                .session
                .face_mut()
                .mem_pool_stats()
                .await
                .map_err(|e| e.to_string());
            out.push((1, r));
        }
        out
    }
    /// **逐 rank 设备显存实况**(只读;`/debug/vram` 的驱动残差/闭合账):
    /// `(free, total)`。TP2 必须逐卡取 —— 只读 rank0 会把另一张卡算漏。
    #[allow(clippy::type_complexity)] // (rank, (free,total)/err) 是驱动查询的原始面
    pub async fn mem_info_all(&mut self) -> Vec<(u8, std::result::Result<(u64, u64), String>)> {
        let mut out: Vec<(u8, std::result::Result<(u64, u64), String>)> = Vec::new();
        let r = self
            .dev
            .graphs
            .session
            .face_mut()
            .mem_info()
            .await
            .map_err(|e| e.to_string());
        out.push((0, r));
        if let Some(p) = self.peer.as_mut() {
            let r = p
                .graphs
                .session
                .face_mut()
                .mem_info()
                .await
                .map_err(|e| e.to_string());
            out.push((1, r));
        }
        out
    }
    /// **设备显存实况**(rank0;兼容旧调用面):`(free, total)`。
    pub async fn mem_info(&mut self) -> std::result::Result<(u64, u64), String> {
        self.mem_info_all()
            .await
            .into_iter()
            .next()
            .map(|(_, r)| r)
            .unwrap_or_else(|| Err("mem_info: 无 rank 读数".into()))
    }
    /// **默认池缓存回收(逐 rank)** —— turn 收尾 / 压力旁路调。
    ///
    /// 语义:`cuMemPoolTrimTo(0)` 把池内**已 free 的缓存页**还给 OS(不改块账)。
    /// 返回逐 rank 的 `(rank, Ok(释放字节)/Err(原因))` —— 失败**如实带出**
    /// (调用方决定是否响亮;本函数不吞)。
    pub async fn trim_pools(&mut self) -> Vec<(u8, std::result::Result<u64, String>)> {
        let mut out: Vec<(u8, std::result::Result<u64, String>)> = Vec::new();
        let r = self
            .dev
            .graphs
            .session
            .face_mut()
            .mem_pool_trim()
            .await
            .map_err(|e| e.to_string());
        out.push((0, r));
        if let Some(p) = self.peer.as_mut() {
            let r = p
                .graphs
                .session
                .face_mut()
                .mem_pool_trim()
                .await
                .map_err(|e| e.to_string());
            out.push((1, r));
        }
        out
    }
    /// **块账房快照(逐 rank)**:`/debug/vram` 与事件账做**全等门**的右值。
    ///
    /// 返回逐 rank 的 `Result`(不合并成败):"后端不支持"与"真出错"都如实带出文本,
    /// 由报告面分别标——**不静默降级成 None**。
    pub async fn block_ledger_probe(
        &mut self,
    ) -> Vec<(
        u8,
        std::result::Result<Vec<owl_iface::contract::BlockLedgerRow>, String>,
    )> {
        #[allow(clippy::type_complexity)]
        let mut out: Vec<(
            u8,
            std::result::Result<Vec<owl_iface::contract::BlockLedgerRow>, String>,
        )> = Vec::new();
        let ranks: Vec<(u8, &mut RankDev<D>)> = {
            let mut v: Vec<(u8, &mut RankDev<D>)> = vec![(0, &mut self.dev)];
            if let Some(p) = self.peer.as_mut() {
                v.push((1, p));
            }
            v
        };
        for (rank, dev) in ranks {
            let r = dev
                .graphs
                .dev_ctx_face_mut()
                .block_ledger_dump()
                .await
                .map_err(|e| e.to_string());
            out.push((rank, r));
        }
        out
    }
    /// **宿主腿一条 swap 落到每个 rank**(2026-10-20;双卡 KVMem 立案 §23.8)。
    ///
    /// `pieces[p]` = store 用**第 p 个 rank 自己的块 id** 组的片(两侧池句柄是两套,
    /// 不能靠偏移平移);宿主槽 = `world` 个平面,偏移由 store 的 `out/in_pieces`
    /// 按 `plane × 单页字节` 落好。
    /// 槽台 = **一次借台**,两条命令之间原箱传递 ⇒ 一次落账、一条链一份预算。
    /// 单卡(`world = 1`)= 与历史逐字相同。
    // 结构性豁免(2026-11-02 clippy 清理):循环变量是**维度序**(多数组同索引 / 手工归约要显式序);zip 会藏住对应关系
    #[allow(clippy::needless_range_loop)]
    pub(crate) async fn swap_all_ranks(
        &mut self,
        world: usize,
        dir: owl_iface::contract::SwapDir,
        pieces: &[Vec<owl_iface::contract::SwapPiece>],
        table: owl_store::SlotTable,
    ) -> Result<owl_store::SlotTable> {
        if pieces.len() != world {
            return Err(owl_iface::contract::ModelError::EngineInvariant {
                what: format!(
                    "宿主腿 swap({dir:?}): 片组数 {} ≠ world {world}(store 组片与装配不一致)",
                    pieces.len()
                ),
            });
        }
        let mut table = table;
        for p in 0..world {
            let pcs = &pieces[p];
            let conn = match p {
                0 => {
                    self.dev
                        .graphs
                        .session
                        .face_mut()
                        .swap(dir, pcs, Box::new(table))
                        .await
                }
                _ => match self.peer.as_mut() {
                    Some(pr) => {
                        pr.graphs
                            .session
                            .face_mut()
                            .swap(dir, pcs, Box::new(table))
                            .await
                    }
                    None => {
                        return Err(owl_iface::contract::ModelError::EngineInvariant {
                            what: format!(
                                "宿主腿 swap({dir:?}): world = {world} 但 peer 束缺席(装配不一致)"
                            ),
                        });
                    }
                },
            };
            let conn = conn.map_err(|e| {
                owl_iface::contract::ModelError::Msg(format!(
                    "宿主腿 swap({dir:?}) rank{p} 失败(engine 编排): {e}"
                ))
            })?;
            table = owl_store::SlotTable::reclaim(conn)?;
        }
        Ok(table)
    }
    /// 所有 rank 是否都支持分离式 swap（CPU/mock 面回退串行）。
    pub(crate) fn supports_swap_begin(&self) -> bool {
        self.dev.graphs.session.face_ref().supports_swap_begin()
            && self
                .peer
                .as_ref()
                .is_none_or(|p| p.graphs.session.face_ref().supports_swap_begin())
    }

    /// **按 rank 发一条分离式 swap**（跨批流水用；表所有权随命令进出）。
    pub(crate) fn swap_rank_begin(
        &mut self,
        rank: usize,
        dir: owl_iface::contract::SwapDir,
        pieces: &[owl_iface::contract::SwapPiece],
        table: owl_store::SlotTable,
    ) -> Result<owl_iface::contract::SwapWaiter> {
        let face = match rank {
            0 => self.dev.graphs.session.face_mut(),
            _ => match self.peer.as_mut() {
                Some(pr) => pr.graphs.session.face_mut(),
                None => {
                    return Err(owl_iface::contract::ModelError::EngineInvariant {
                        what: format!("宿主腿 swap_begin({dir:?}): rank{rank} 但 peer 束缺席"),
                    });
                }
            },
        };
        face.swap_begin(dir, pieces, Box::new(table)).map_err(|e| {
            owl_iface::contract::ModelError::Msg(format!(
                "宿主腿 swap_begin({dir:?}) rank{rank}: {e}"
            ))
        })
    }

    /// **发一条分离式 stage-out**(2026-10-27;调用前必须 `can_defer_out`)。
    pub(crate) fn swap_out_begin(
        &mut self,
        pieces: &[Vec<owl_iface::contract::SwapPiece>],
        table: owl_store::SlotTable,
    ) -> Result<owl_iface::contract::SwapWaiter> {
        let w = self.dev.graphs.session.face_mut().swap_begin(
            owl_iface::contract::SwapDir::Out,
            &pieces[0],
            Box::new(table),
        )?;
        Ok(w)
    }
    /// **装配后置失败时的收尾**（F-05）：只关图族（staging 的 PeerRelease
    /// 需要 `TpEngine` 的 GpuClient 特化面，不在此处）。给 `EngineBuilder::run`
    /// 在 prewarm 失败时用，避免已捕获的图族被无声 Drop。
    pub(crate) async fn close_graphs_on_boot_failure(mut self) {
        if let Err(e) = self.dev.graphs.close().await {
            owl_shared::log_warn!("boot", "装配失败收尾:rank0 图族关闭失败: {e}");
        }
        if let Some(peer) = self.peer.as_mut() {
            if let Err(e) = peer.graphs.close().await {
                owl_shared::log_warn!("boot", "装配失败收尾:rank1 图族关闭失败: {e}");
            }
        }
    }
    /// **视图页表写两 rank**(TP;槽号两侧一致 ⇒ 同一份页表)。
    ///
    /// 只写 rank0 的后果(实测):peer 的 attention 读捕获期旧视图 ⇒ ~8k 起输出退化。
    pub(crate) async fn write_select_view_all(&mut self, pages: &[u32]) -> Result<()> {
        {
            let face = self.dev.graphs.session.face_mut();
            self.dev.pool.write_select_view(face, pages).await?;
        }
        if let Some(pr) = self.peer.as_mut() {
            let face = pr.graphs.session.face_mut();
            pr.pool.write_select_view(face, pages).await?;
        }
        Ok(())
    }
}

impl<D: DeviceClient> DeviceSet<D> {
    /// 推进到下一个事件点(每调用 = 活跃 turn 的一个采样步,或 turn 的
    /// 启动切换;`Idle` = 队列排空且无活跃,调用方可安全挂起等新提交)。
    /// **S0 调度/执行分离**:本函数 = 调度(纯主机侧决策,零设备 IO)
    /// + 执行(设备侧照办)—— 决策面可单测,执行器无决策权
    ///   (调度层铺开 §S0;对标 vLLM v1 schedule/execute 分离)。
    ///
    /// 相位定相:**引擎 env + 各 GraphPlan 的 env 快照**同步。
    /// 相位是 perf tag 维度(`interp.host.node.<phase>.<核>`),GraphPlan
    /// 构造期只拿到 env 快照 ⇒ 逐相位显式下发(perf-framework.md §十.3)。
    /// **设备归属/类别上下文**(生命周期节点 N1/N4/N5)。
    ///
    /// 两 rank 一起设(上下文各引擎一份、账本共用):只设 rank0 会让 rank1 的
    /// 分配归错 owner —— 而这正是"谁占着多少"要回答的问题。
    pub(crate) fn set_dev_ctx(
        &mut self,
        owner: owl_iface::handle::Owner,
        class: owl_iface::handle::AssetClass,
    ) {
        for dev in std::iter::once(&mut self.dev).chain(self.peer.as_mut()) {
            let f = dev.graphs.dev_ctx_face_mut();
            f.set_owner(owner);
            f.set_class(class);
        }
    }
}

impl<D: DeviceClient> DeviceSet<D> {
    /// **N4 TurnEnd**:turn 收尾后的归属 —— 会话仍活 ⇒ `Session(s)`(它持有 KV/快照
    /// 与 GDN 行,跨 turn),临时会话焚毁 ⇒ `System`;类别回 `Unclassified`
    /// (turn 相位结束,后续分配未分类就**可见地**落 Unclassified 桶)。
    pub(crate) fn set_ctx_after_turn(&mut self, session_id: u64) {
        self.set_dev_ctx(
            owl_iface::handle::Owner::Session(session_id),
            owl_iface::handle::AssetClass::Unclassified,
        );
    }

    /// **生成相位一个 pump 步内可能长到的最远 token 位**（Phase 2 预留上界）。
    ///
    /// 一个 spec 轮会连续做两段增长：
    /// 1. verify 行 `pos..pos+depth`（scheduler 已按 `pos+spec+1` 增长）；
    /// 2. 轮末 propose 的草稿链（⑦，发生在 `act.fed = pos+m+1` 之后）。
    ///
    /// 因此 `step_need` 必须按**本轮最终位**预留，而不是只按 verify 行：
    /// - 裸 decode / Dumb：`pos + depth + 1`；
    /// - MTP：`pos + m + depth`（propose 链），`m ≤ depth` ⇒ `pos + 2·depth`；
    /// - DFlash2：`pos + m + 1 + (depth+1)`（`fp + block`），`m ≤ depth`
    ///   ⇒ `pos + 2·depth + 2`。
    ///
    /// 这里用配置的最大 `depth`（自适应降档只会更小），宁多勿少。
    pub(crate) fn generation_target(&self, pos: usize) -> usize {
        // **按峰值预留**（长窗口）：`spec.depth_max` 会在**轮内**把 verify 拉到顶档，
        // 而块表必须轮首就够宽 ⇒ 容量一律用 `depth_peak()`。`depth_max` 不配时
        // `depth_peak() == depth()`，行为与旧版逐字同。
        generation_target_for(pos, self.dev.spec_rt.depth_peak(), self.generation_kind())
    }

    /// 本进程的草稿档位（`generation_target_for` 的档位入参真源）。
    fn generation_kind(&self) -> GenerationKind {
        // 族 = 数据(trait 单点);这里只做三态映射,不再模式匹配变体
        match self.dev.spec_rt.drafter.as_ref().map(|d| d.family()) {
            Some(crate::spec::SpecMode::DFlash2) => GenerationKind::DFlash2,
            Some(crate::spec::SpecMode::Mtp) => GenerationKind::Mtp,
            _ => GenerationKind::None,
        }
    }

    /// **准入 alloc 面（块表可消费总槽）** —— 单源：
    /// [`chain_alloc_tokens`] 的 token 上界按页宽折算。
    /// 超卖档的准入面只是工作集，但块表仍会长到整条链 ⇒ alloc 必须覆盖全程。
    pub(crate) fn chain_alloc_slots(&self, prompt_tokens: usize, max_new: usize) -> usize {
        let page = self.dev.pool.geom.page.max(1);
        let tokens = chain_alloc_tokens(
            prompt_tokens,
            max_new,
            self.dev.spec_rt.depth,
            self.generation_kind(),
        );
        tokens.div_ceil(page).max(1)
    }
}

impl<D: DeviceClient> DeviceSet<D> {
    /// 释放一条快照在设备池里的镜像槽（不碰 store 内容账）。
    pub(crate) fn clear_snap_slot(&mut self, key: owl_store::SnapKey, slot: u32) {
        if self.dev.pool.snap_slot_of(key).is_some() {
            self.dev.pool.snap_clear_slot(slot);
        }
        if let Some(pr) = self.peer.as_mut() {
            if pr.pool.snap_slot_of(key).is_some() {
                pr.pool.snap_clear_slot(slot);
            }
        }
    }
}

impl<D: DeviceClient> DeviceSet<D> {
    /// GDN 状态格画像(首末层 conv_v/rec;owl_gdn_slot_profile 委托)
    pub(crate) async fn probe_gdn_dump(&mut self, gdn_slot: usize, step: u64) -> Result<()> {
        if step >= 6 {
            return Ok(());
        }
        let lines = {
            let face = self.dev.graphs.session.face_mut();
            self.dev.pool.gdn_slot_profile(face, gdn_slot, step).await?
        };
        for l in lines {
            // GDN 画像行(probes.gdn_dump 门内;行体自含格式,只挂 tag)
            owl_shared::log_debug!("gdn-dump", "{l}");
        }
        Ok(())
    }

    /// ⚙ diag:把"当前槽所在页"的 KV 字节 d2h 落盘(层 0 的 k 池;写者足迹取证)。
    /// 落 `/tmp/kv-{tag}.bin` + `/tmp/kv-meta.txt`(blk/off/hkv/hd/page/字节数)。
    pub(crate) async fn dump_kv_page(
        &mut self,
        store: &Store,
        sid: u64,
        kv_slot: u32,
        tag: &str,
    ) -> Result<()> {
        let d = &self.dev.pool.geom.dims;
        let page = self.dev.pool.geom.page;
        let (hkv, hd) = (d.hkv, d.hd);
        // fp8/int8 池 = 1B/元素(扁平 u8 账;int8 V 是 token-major int8);
        // f16 池 = 2B ✓。旧口径把 int8 当 f16 ⇒ 页字节翻倍、dump 越界。
        let esize = if self.dev.pool.geom.is_fp8() || self.dev.pool.geom.is_int8() {
            1
        } else {
            d.dtype.size_bytes()
        };
        let row_bytes = hkv * hd * esize;
        let blk = {
            let p = (kv_slot as usize) / page;
            store.session_block_table(sid)?.get(p).copied().unwrap_or(0)
        };
        let pool_leaf = self.dev.pool.kv_caches()[0].0.clone();
        let pool_id = match pool_leaf.op() {
            owl_models::ops::Op::Block { id } => *id,
            _ => return Ok(()),
        };
        let n = row_bytes * page;
        let face = self.dev.graphs.session.face_mut();
        // 记名(全量):KV 页 dump 探针的临时块(按 tag 区分调用点)
        let scratch = face
            .alloc(
                owl_iface::contract::Dtype::U32,
                n / 4,
                &format!("probe.kv_page.{tag}"),
            )
            .await?;
        let src =
            owl_iface::contract::Bytes::new(pool_id, n / 4, owl_iface::contract::Dtype::U32, 0);
        face.copy_block_at(&src, blk as usize * n, &scratch, 0, n)
            .await?;
        let mut buf = vec![0u8; n];
        face.dtoh(&scratch, &mut buf).await?;
        if let Err(e) = face.free(&[scratch.id]).await {
            owl_shared::log_warn!("executor", "释放临时 scratch 失败（继续收尾）: {e}");
        }
        std::fs::write(crate::debug::probe_path(&format!("kv-{tag}.bin")), &buf)
            .map_err(|e| owl_iface::contract::ModelError::Msg(format!("kv dump 落盘: {e}")))?;
        let meta = format!(
            "tag={tag} slot={kv_slot} blk={blk} off={} hkv={hkv} hd={hd} page={page} row_bytes={row_bytes} page_bytes={n}\n",
            kv_slot as usize % page
        );
        {
            use std::io::Write as _;
            let mut f = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(crate::debug::probe_path("kv-meta.txt"))
                .map_err(|e| owl_iface::contract::ModelError::Msg(format!("kv meta: {e}")))?;
            f.write_all(meta.as_bytes())
                .map_err(|e| owl_iface::contract::ModelError::Msg(format!("kv meta 写: {e}")))?;
        }
        Ok(())
    }
}

/// ## ⚠️ 临时诊断面（A6 定位，2026-12-15；**A6 结案时整段删除**）：
/// 一步结束后**一次性**回读：每 QSA 层 "本 turn 全链 K 页" 的 FNV + 每 GDN 层
/// conv_v/rec 的 slot 行 FNV → 日志（tag `a6`/`a1`）。跨进程对拍 ⇒ 首个不同的层。
/// **非掩蔽**：只在步末 D2H（不是每 launch），不会像 law/taps 那样把竞态压掉。
/// 开关 = `[probes] layer_fnv`（2026-12-18 前是 `OWL_DIAG_LAYER_FNV` env）。
async fn probe_layer_fnv<D: DeviceClient>(
    r: &mut RankDev<D>,
    store: &Store,
    sid: u64,
    _kv_slot: u32,
    gdn_slot: usize,
    side: &str,
    tag: &str,
) -> Result<()> {
    use owl_models::ops::Op;
    let geom = &r.pool.geom;
    let page = geom.page.max(1);
    let esize = if geom.is_fp8() || geom.is_int8() {
        1
    } else {
        geom.dims.dtype.size_bytes()
    };
    let row_bytes = geom.dims.hkv * geom.dims.hd * esize;
    let page_bytes = row_bytes * page;
    let chain = store.session_block_table(sid)?.to_vec();
    // 块表落盘 = "读者寻址"的事实源（跨进程对拍先分它）；目录由 `probe_path_in` 负责建。
    match crate::debug::probe_path_in("kdbg", &format!("bt-{side}-{tag}.txt")) {
        Ok(p) => {
            if let Err(e) = std::fs::write(&p, format!("{chain:?}\n")) {
                owl_shared::log_warn!("a6", "块表落盘失败 {p}: {e}");
            }
        }
        Err(e) => owl_shared::log_warn!("a6", "kdbg 目录不可用: {e}"),
    }
    let fnv = |b: &[u8]| {
        b.iter().fold(0xcbf29ce484222325u64, |a, &x| {
            (a ^ x as u64).wrapping_mul(0x100000001b3)
        })
    };
    // **已写满的中段页**（整页 32 行都由本轮写入 ⇒ 不含陈旧尾巴）：
    // 若它们跨轮就不同 ⇒ 分歧在本层之前（输入侧），而不是"本层自己的输出"。
    // **全链每页**都要比（A6 要的是"首个不同的层"，页级粒度越高越灵敏）
    let mut probes: Vec<(String, u32)> = Vec::new();
    for (pi, b) in chain.iter().enumerate() {
        probes.push((format!("p{pi}"), *b));
    }
    for (kvi, (k, _v)) in r.pool.kv_caches().iter().enumerate() {
        let mut total = 0xcbf29ce484222325u64;
        let Op::Block { id } = k.op() else { continue };
        let src = owl_iface::contract::Bytes::new(
            *id,
            page_bytes / 4,
            owl_iface::contract::Dtype::U32,
            0,
        );
        for (_ptag, blk) in probes.iter() {
            let mut buf = vec![0u8; page_bytes];
            r.graphs
                .session
                .face_mut()
                .dtoh_at(&src, *blk as usize * page_bytes, &mut buf)
                .await?;
            total = (total ^ fnv(&buf)).wrapping_mul(0x100000001b3);
        }
        owl_shared::log_info!(
            "a6",
            "{tag} {side} k{kvi} fnv={total:016x} pages={}",
            probes.len()
        );
    }
    // **QSA 池内容**（compressed / carry）：判定"漂移是写侧变了还是读侧变错地址"。
    if let Some(q) = r.pool.qsa_layer_caches() {
        for (i, l) in q.iter().enumerate() {
            for (tag2, t) in [
                ("cmp", &l.compressed),
                ("car", &l.carry),
                ("carlen", &l.carry_len),
            ] {
                let Op::Block { id } = t.op() else { continue };
                let n: usize = t.shape().iter().product();
                let nb = n * t.dtype().size_bytes();
                let src = owl_iface::contract::Bytes::new(
                    *id,
                    nb / 4,
                    owl_iface::contract::Dtype::U32,
                    0,
                );
                let mut buf = vec![0u8; nb];
                r.graphs
                    .session
                    .face_mut()
                    .dtoh_at(&src, 0, &mut buf)
                    .await?;
                owl_shared::log_info!("a1", "{tag} {side} q{i}/{tag2} fnv={:016x}", fnv(&buf));
                if i == 0 && tag2 == "cmp" {
                    // 池原文 + 块表落盘：离线核对"读者地址 ⊂ 写者地址"
                    if let Ok(p) =
                        crate::debug::probe_path_in("kdbg", &format!("cmp-{side}-{tag}.bin"))
                    {
                        if let Err(e) = std::fs::write(&p, &buf) {
                            owl_shared::log_warn!("a6", "池原文落盘失败 {p}: {e}");
                        }
                    }
                }
            }
        }
    }
    for (gi, g) in r.pool.gdn_caches().iter().enumerate() {
        for (name, t) in [("cv", &g.conv_v), ("rec", &g.rec)] {
            let Op::Block { id } = t.op() else { continue };
            let shape = t.shape().to_vec();
            let row_elems: usize = shape[1..].iter().product();
            let n = row_elems * t.dtype().size_bytes();
            let src = owl_iface::contract::Bytes::new(*id, n / 4, t.dtype(), 0);
            let mut buf = vec![0u8; n];
            r.graphs
                .session
                .face_mut()
                .dtoh_at(&src, gdn_slot * n, &mut buf)
                .await?;
            owl_shared::log_info!("a1", "{tag} {side} g{gi}/{name} fnv={:016x}", fnv(&buf));
        }
    }
    Ok(())
}

impl<D: DeviceClient> DeviceSet<D> {
    /// **诊断面**（`[probes] layer_fnv`，默认关）：逐 rank 把当前槽的 K 页 + GDN 状态打日志
    /// 并落 `fnv`/块表 —— A1/A6/A7 定位「首个分歧层」用；关档零成本。
    pub(crate) async fn probe_layer_fnv_all(
        &mut self,
        store: &Store,
        sid: u64,
        kv_slot: u32,
        gdn_slot: usize,
        tag: &str,
    ) -> Result<()> {
        probe_layer_fnv(&mut self.dev, store, sid, kv_slot, gdn_slot, "dev", tag).await?;
        if let Some(p) = self.peer.as_mut() {
            probe_layer_fnv(p, store, sid, kv_slot, gdn_slot, "peer", tag).await?;
        }
        Ok(())
    }

    /// **prefill 收割半(主 rank)**:读 token + 记账 + seed 落地(host 写只在主 rank)
    pub(crate) async fn harvest_prefill(
        &mut self,
        boot: &super::BootCtx,
        ingress: &mut crate::sched::turn::TurnLedger,
        tail: Option<crate::sched::PrefillTail>,
        boot_seq: u64,
    ) -> Result<Option<u32>> {
        let Some(t) = tail else { return Ok(None) };
        // **PP**：tail 由末段（peer）产出 ⇒ 收割也在末段。
        let h = if self.is_pipeline() {
            self.peer
                .as_mut()
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "PP: 缺末段（peer）—— prefill tail 收不到".into(),
                })?
                .prefill_harvest(t, true)
                .await?
        } else {
            self.dev.prefill_harvest(t, true).await?
        };
        // P1.1:词表切档的设备 token 只是**半表局部** argmax ⇒ 用发布进会话图槽的
        // 末行半表(两 rank)拼接出全表,host argmax 重算。
        // 未切档 = 设备 token 原值(逐字节等价)。
        //
        // 采样档（vLLM 同律）：首 token 也必须走完整采样管线，不能用设备 argmax
        // 代替。prefill 末块把末行 logits 发布进 session 输出槽后，这里复用
        // `read_full_logits`（TP 词表切自动拼全表），按 prompt/空 output 施加
        // 全局惩罚，再 temperature / top-k / top-p 采样（RNG 步号 = 0，与后续
        // decode 的 `seed_base ^ step*C` 同构）。
        let token = if ingress.active_turn()?.sampler_on {
            let mut logits = self.read_full_logits("logits").await?;
            let vocab = self.dev.boot.model.vocab_size();
            if logits.len() < vocab {
                return Err(ModelError::EngineInvariant {
                    what: format!(
                        "prefill 首 token 采样: logits 槽 {} < 全词表 {}",
                        logits.len(),
                        vocab
                    ),
                });
            }
            let act = ingress.active_turn()?;
            let seed = act
                .seed
                .unwrap_or_else(|| act.id.wrapping_mul(0x9E3779B97F4A7C15));
            let mut rng = seed; // 首 token = step 0
            crate::sampling::sample_with_penalties(
                &mut logits[..vocab],
                &act.sampler,
                &mut rng,
                &act.prompt_ids,
                &act.out,
                &[],
            )
        } else if self.head_split_active() {
            let logits = self.read_full_logits("logits").await?;
            logits
                .iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |a, (i, &v)| {
                    if v > a.1 {
                        (i, v)
                    } else {
                        a
                    }
                })
                .0 as u32
        } else {
            h.token
        };
        crate::utils::mfact(boot_seq, "pf.last", token as u64);
        crate::utils::mfact(boot_seq, "pf.eos", boot.tok.is_eos(token) as u64);
        if let Some(hb) = h.seed_hidden {
            ingress.tspec()?.spec_seed_hidden = Some(hb);
        }
        Ok(Some(token))
    }
}

impl<D: DeviceClient> DeviceSet<D> {
    /// 单个活跃 turn 的弃置清理(块链归还 / 还 GDN 行 / N4 节点)。
    /// `turn_id` = 事件与准入口径的 turn id(与 `act.id` 同源,显式传入
    /// 以免调用方各自猜)。
    /// **归还本 turn 的 VLM merged 根块**（每 rank 各自的 face）。
    ///
    /// `merged` 是 turn 域块（`vlm.merged.copy` / `vlm.merged.peer` / 多图
    /// combine 根），跨 prefill chunk 被 `drain_turn_stale` 的 keep 集保护；
    /// turn 结束时必须显式还，否则 N4 审计会把它当未归还（视觉 turn 每图 2 块）。
    /// 缓存块是 `Owner::Cache`，不在 `merged` 里，不能在这里碰。
    pub(crate) async fn free_vlm_merged(&mut self, act: &crate::sched::turn::ActiveTurn) {
        let dev_id = act
            .vlm
            .as_ref()
            .and_then(|v| v.merged.as_ref())
            .map(|(b, _, _)| b.id);
        let peer_id = act
            .vlm_peer
            .as_ref()
            .and_then(|v| v.merged.as_ref())
            .map(|(b, _, _)| b.id);
        if let Some(id) = dev_id {
            if let Err(e) = self.dev.graphs.session.face_mut().free(&[id]).await {
                owl_shared::log_warn!("vlm", "turn 收尾:归还 dev merged 失败: {e}");
            }
        }
        if let Some(id) = peer_id {
            if let Some(p) = self.peer.as_mut() {
                if let Err(e) = p.graphs.session.face_mut().free(&[id]).await {
                    owl_shared::log_warn!("vlm", "turn 收尾:归还 peer merged 失败: {e}");
                }
            }
        }
    }
}
