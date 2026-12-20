//! 客户端会话账（`AgentSession`）。
//!
//! 从 `session.rs` 拆出：会话 token/位置/图像/快照布局是**账本数据**，
//! 与 Store 的生命周期组合分开维护；公开路径仍为
//! `owl_store::session::{AgentSession, ImgSpan, Pos3}`。

use owl_iface::contract::ModelError;

use super::Result;
use crate::kv::ChainCursor;

/// 一段图像占位(**含** `<|vision_start|>` / `<|vision_end|>` 标记)的坐标账。
///
/// 两套坐标(必须同时记):
/// - `[start, end)` = **padded** 序列里的删除候选(整页对齐;连 pad 一起删);
/// - `[text_start, text_end)` = **unpadded**(客户端可见)序列里的图像项 ——
///   下一轮的删除识别在文本坐标里做。
///
/// `grid` 与 engine 的 `GridThw` 是同一个 tuple 类型；store 不依赖
/// `owl-models`，故这里直接写 `(usize, usize, usize)`。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImgSpan {
    /// padded 段首(= pad_before 块起点;**页对齐**)
    pub start: usize,
    /// padded 段尾(不含;含 pad_after 块)
    pub end: usize,
    /// unpadded 段首(客户端文本坐标)
    pub text_start: usize,
    /// unpadded 段尾(不含)
    pub text_end: usize,
    /// 段首 pad 块长度(padded `start` → 图像项起点)
    pub pad_before: usize,
    /// 段尾 pad 块长度(padded `end` 前的尾巴)
    pub pad_after: usize,
    /// 图像 patch 网格(重建 m-RoPE 位置表要用 —— 位置推进 `max(h,w)/merge`)
    pub grid: (usize, usize, usize),
    /// 客户端标记:这段将来可能被删(未标记 = 永不吸收删除)
    pub evict: bool,
    /// **图像内容指纹**(64 位;0 = 未知/无内容)。
    ///
    /// 用途 = 块身份([`crate::BlockTag`]):token 流里图像只是字面相同的
    /// 占位符,**只有它**能把"同文本不同截图"区分开。由 `submit` 侧按
    /// `VlmImageKey`(像素位哈希)盖章;`pad_image_spans` 本身不知道像素,留 0。
    pub img_tag: u64,
}

impl ImgSpan {}

/// 把 token 前缀切点向前收到**不切进任何图像段 / pad 块内部**的边界。
///
/// 图像段内 token 串（`<|image_pad|>` 游程等）必须整段保留：把前缀切在
/// `start < len < end` 会留下“半张图”的 token 却丢掉 span，下一轮
/// `positions_after_splice` / 位置账无法拼接（真机 400:
/// “图像段跨越尾巴起点”）。pad 块是引擎插入的整页对齐空白，切在 pad
/// 中间同样会让 `pads` 账把半块丢掉、`unpad` 对不上客户端文本。
/// 命中跨越时退到段/块起点（多个取最早）。
pub fn clamp_prefix_outside_images(
    spans: &[ImgSpan],
    pads: &[(usize, usize)],
    len: usize,
) -> usize {
    let cut_span = spans
        .iter()
        .filter(|sp| sp.start < len && len < sp.end)
        .map(|sp| sp.start);
    let cut_pad = pads
        .iter()
        .filter(|(lo, hi)| *lo < len && len < *hi)
        .map(|(lo, _)| *lo);
    cut_span.chain(cut_pad).min().unwrap_or(len)
}

/// **位置三元组**(与 `MropeCfg` 的 `[T,H,W]` 同序;i32 足够覆盖 262k)。
pub type Pos3 = [i32; 3];

/// 客户端会话账(引擎侧感知面;KV cache 连续性的记账形态)
#[derive(Clone, Debug)]
pub struct AgentSession {
    /// 会话 id(引擎分配;submit 按 session_id 归队)
    pub(crate) id: u64,
    /// KV 槽基址(M0.5 遗留;E2b 真块表后由 `block_table` 取代)
    #[allow(dead_code)] // M0.5 遗留字段，仅保留构造兼容；无生产读取点。
    pub(crate) slot_base: usize,
    /// 会话 token 账(S1 前缀守卫的比对基准):已入 KV 的 token 原文,
    /// 顺序 = prompt 段 + 生成段;`guard()` 逐 id 比对。
    /// **这是历史长度的唯一真源**，不再另设 `cached_len`。
    pub(crate) tokens: Vec<u32>,
    /// 物理块链(E2b 真块表):逻辑块序 → 物理块 id;块池共享。
    /// 只在 turn 内由本表持有；turn 末 `release_turn_table` 归还，
    /// 下一轮按内容/位置重新取链或全量重建，不跨 turn 钉住块。
    pub(crate) block_table: Vec<u32>,
    /// **逐块内容身份**(与 `block_table` 对齐;2026-11-13 leave-gap 同会话复用)。
    ///
    /// 长度 = `chain.blocks()`(完整块数)。leave-gap 后的 gapped 链会把
    /// **非紧凑 position 签名**折进块身份（`block_tags_pos`），因此它也能
    /// 安全发布到共享树；这里仍保留 session-local 快路：同一 turn 内表还在手
    /// 时直接用 `block_hashes`，少一次树查询。
    pub(crate) block_hashes: Vec<crate::ChainHash>,
    /// **本会话是否持有一条 gapped 链**（leave-gap 后；2026-11-13）。
    ///
    /// 只表示**当前 turn 内**持有 leave-gap 链；turn 末表一律释放，下一轮按
    /// 内容+位置签名重新 reuse，不保留跨 turn 表引用。
    pub(crate) local_chain: bool,
    /// **图像段账**(前缀无感删除;2026-10-23):上轮 prompt 里各图像占位段
    /// (含页对齐 pad)的会话坐标 + 网格 + 客户端可删标记。
    /// 生命周期跟随 `tokens`:turn 收口由 `set_img_spans` 写回,`reopen_chain`/`rebase` 清空。
    pub(crate) img_spans: Vec<ImgSpan>,
    /// **pad 区间账**(padded 坐标,升序):`unpad(tokens, pads)` = 客户端可见
    /// 序列。与 `img_spans` 同一次写回(两处各写一份 = 下一轮 diff 拿错坐标)。
    pub(crate) pads: Vec<(usize, usize)>,
    /// **逐 token 的 m-RoPE 绝对位置**(leave-gap;2026-10-25)。
    /// 与 `tokens` 等长;文本 `[p,p,p]`,图像 `[t,h,w]`。
    /// 删除图标段后幸存 token 的位置**不移动**,新尾巴从 `max_pos+1` 追加。
    /// 非 leave-gap 时写紧凑位置，作为统一账。
    pub(crate) positions: Vec<[i32; 3]>,
    /// 当前最大绝对位置(三轴取 max;空账 = 0)。
    pub(crate) max_pos: i32,
    /// 位置账代数(consolidation/rebase 时递增;缓存/诊断面用)。
    pub(crate) position_epoch: u32,
    /// E5:LRU 逐出账(SessionTable.tick 触达时间;越小越老)
    /// MTP 草稿链块链(E5-M2b):独立页池的第二链;mtp 模式由
    /// propose 路径 ensure_for_len,与 target 链同步跨 turn 存续。
    ///
    /// ⚠️ **例外:临时会话(`ephemeral`)turn 末即还**（2026-12-13）——
    /// 草稿链页池只有一条满 ctx 的量（`mtp_pages = nb`），而它不可按内容
    /// 复用（依赖 hidden）⇒ 客户端没给会话 id 的请求留着它毫无用处，只会
    /// 把池吃干（实测 3 个 ~2k turn 后 `mtp 链:KV 块池纯分配不足`，之后
    /// 每个请求都失败）。见 `StatePool::mtp_block_bytes` 与 §41.7。
    pub(crate) mtp_block_table: Vec<u32>,
    /// **临时会话**（客户端 `submit(session=None)` 自动开的）：本 turn 收尾
    /// 即还草稿链（target 链仍交缓存面，供内容身份跨请求命中）。
    pub(crate) ephemeral: bool,
    /// 本会话的草稿链里有**多少页是从别处借来的**（内容寻址复用；0 = 自建）。
    ///
    /// 消费点：`exec` 的 MTP extend 用它在"继承前缀"时**只清 per-session 的
    /// carry、不清压缩行**（压缩行按物理页寻址，属于捐赠者，清了就把借来的
    /// 组键抹掉 ⇒ 草稿索引器瞎选）。
    pub(crate) mtp_inherited_pages: usize,
    // (S2b:GDN 行不再是会话资源 —— 行随 **turn** 借还,见 `ActiveTurn.gdn_slot`
    //  与 `StateStore::{borrow_row, return_row}`;会话只剩身份 + token 历史)
    /// E5:LRU 触达时间(SessionTable.tick;越小越老,逐出候选)
    pub(crate) last_use: u64,
    /// **会话尾锚点快照**（L1 资产；v4）。
    ///
    /// 最近一次 turn 结束/中断的最后完整页边界。跨 turn 保留 —— 空闲会话的
    /// 尾锚点是 **Tail 角色**（最后淘汰，但空间不足时可逐出；不是 pin）。
    /// 前缀失配 `rebase()` 时清空。
    pub(crate) tail_snap: Option<crate::SnapKey>,
    /// **尾锚点的 token offset**（页对齐；与 `tail_snap` 同源）。
    ///
    /// v4 的 Tail/History 布局按 token 位置重算，必须知道尾快照落在哪。
    pub(crate) tail_at: Option<usize>,
    /// **当前持久快照布局点**（Tail + History；页对齐 token offset，升序）。
    ///
    /// turn 收口时从 `ActiveTurn.msg_snaps` 写回，跨 turn 保留；下一轮
    /// submit 用它携带同 offset 的键并重算 Tail/History。
    pub(crate) msg_snaps: Vec<usize>,
    /// **与 `msg_snaps` 同序的角色**（Tail / History）。
    pub(crate) msg_snap_roles: Vec<crate::SnapRole>,
    /// **与 `msg_snaps` 同序的快照键**（L1 资产）。
    ///
    /// 布局重算只改角色，不搬内容；`None` = 该边界没拍/已被逐出。
    pub(crate) msg_snap_keys: Vec<Option<crate::SnapKey>>,
    /// **上一轮 prompt 段的 padded 长度**（生成段接在其后）。
    ///
    /// 内容身份只要求覆盖到这里：生成段是**模型产物**，客户端回填时按文本
    /// 重新渲染再分词，末段本来就对不上（2026-11-16 真机定谳：要求覆盖整账
    /// 会让每一轮都认不出会话 ⇒ 会话表每轮 +1）。`0` = 还没收过口 ⇒ 不可
    /// 用于身份匹配。
    pub(crate) prompt_boundary: usize,
    /// **链哈希游标**(快照键真源):已哈希整块数 + 链尾内容身份。
    /// 懒惰推进(只喂新增整块)⇒ 全 turn O(n);键必须是**内容身份**
    /// (物理块号会被回收复用 —— `crate::ChainCursor` 头注)。
    /// 生命周期跟随链:前缀失配 `rebase()` 归零;前缀命中由调度层 `seed()`。
    pub(crate) chain: ChainCursor,
}

impl AgentSession {
    /// 新会话(零缓存起步;块表空,首次 turn 由账房分配)
    pub fn new(id: u64, slot_base: usize) -> Self {
        Self {
            id,
            slot_base,
            tokens: Vec::new(),
            block_table: Vec::new(),
            block_hashes: Vec::new(),
            local_chain: false,
            mtp_block_table: Vec::new(),
            mtp_inherited_pages: 0,
            ephemeral: false,
            last_use: 0,
            tail_snap: None,
            tail_at: None,
            msg_snaps: Vec::new(),
            msg_snap_roles: Vec::new(),
            msg_snap_keys: Vec::new(),
            chain: ChainCursor::new(),
            prompt_boundary: 0,
            img_spans: Vec::new(),
            pads: Vec::new(),
            positions: Vec::new(),
            max_pos: 0,
            position_epoch: 0,
        }
    }

    /// 前缀守卫(S1):客户端全量重发的 prompt,其**上一轮 prompt 段**是否与
    /// `tokens` 逐 id 一致。true = 历史可作内容寻址的提示;false = 失配。
    ///
    /// **生成段不参与比对（2026-12-17 长任务 TTFT 定谳）**：客户端下一轮按
    /// 文本模板重渲染 assistant/tool 消息，本服务存的是模型生成的原始 token；
    /// 两者在生成尾段本来就允许不同。旧实现比较整条 `tokens`（含生成段），
    /// 于是 pi/agent 工具回路每几轮就触发 `内容身份候选…历史失配` ⇒ 新建会话
    /// ⇒ 丢掉会话尾快照 ⇒ 长上下文每轮按旧 History 边界（约 58k）重算 100k+
    /// token，TTFT 30–45s。身份只需覆盖上一轮 **prompt 边界**（`prompt_boundary`）。
    pub fn guard(&self, prompt: &[u32]) -> bool {
        let boundary = self.prompt_boundary.min(self.tokens.len());
        if boundary == 0 {
            return true; // 空账/已重置：全量 prefill
        }
        if prompt.len() < boundary {
            return false;
        }
        // 接缝处允许 `MATCH_TAIL_TOLERANCE`（模板尾部/末尾 BPE 合并容差；
        // 与 `SessionTable::match_prefix` 同一口径，避免同一对话因模板 3~4
        // 枚 token 的差异被新会话化）。
        let n = self.tokens[..boundary]
            .iter()
            .zip(prompt[..boundary].iter())
            .take_while(|(a, b)| a == b)
            .count();
        n + super::MATCH_TAIL_TOLERANCE >= boundary
    }

    /// **上一轮 prompt 段的可见长度**（unpadded；内容身份的参考长度）。
    ///
    /// `None` = 还没收过口（`prompt_boundary = 0`）或 pad 账坏（越界/乱序/
    /// 跨出 prompt 段）—— 调用方据此把该会话排除在身份匹配之外。
    pub fn prompt_visible_len(&self) -> Option<usize> {
        if self.prompt_boundary == 0 || self.prompt_boundary > self.tokens.len() {
            return None;
        }
        let mut cursor = 0usize;
        let mut skip = 0usize;
        for &(lo, hi) in &self.pads {
            if lo < cursor || hi <= lo || hi > self.prompt_boundary {
                return None;
            }
            skip += hi - lo;
            cursor = hi;
        }
        Some(self.prompt_boundary - skip)
    }

    /// **去掉图像段后的可见 prompt**（会话身份用；2026-12-01）。
    ///
    /// GUI agent 每轮换截图：图像占位 token 相同、像素不同，按 token 比较
    /// 会在图像处“看起来相同”，随后在图像后的文本处失配。身份判据应只看
    /// **文本骨架**——图像段无论内容/数量如何都从投影里去掉；图像 KV 的
    /// 正确性另由块身份里的 `img_tag` 守住。
    ///
    /// 返回 `None` = 账未收口 / pad 或图像段越界乱序（宁可不认，不猜）。
    pub(super) fn visible_prompt_without_images(&self) -> Option<Vec<u32>> {
        if self.prompt_boundary == 0 || self.prompt_boundary > self.tokens.len() {
            return None;
        }
        let mut visible = Vec::with_capacity(self.prompt_boundary);
        let mut i = 0usize;
        let mut pad = 0usize;
        while i < self.prompt_boundary {
            while pad < self.pads.len() && self.pads[pad].0 <= i {
                let (lo, hi) = self.pads[pad];
                if lo != i || hi <= lo || hi > self.prompt_boundary {
                    return None;
                }
                i = hi;
                pad += 1;
            }
            if i >= self.prompt_boundary {
                break;
            }
            visible.push(self.tokens[i]);
            i += 1;
        }
        let mut out = Vec::with_capacity(visible.len());
        let mut cursor = 0usize;
        for sp in &self.img_spans {
            if sp.text_start < cursor || sp.text_start >= sp.text_end || sp.text_end > visible.len()
            {
                return None;
            }
            out.extend_from_slice(&visible[cursor..sp.text_start]);
            cursor = sp.text_end;
        }
        out.extend_from_slice(&visible[cursor..]);
        Some(out)
    }

    /// **客户端可见前缀的公共长度**(内容身份;2026-11-16)。
    ///
    /// 与 [`Self::guard`] 的分工:`guard` 比的是 **padded** 序列(它守的是
    /// KV 账);这里比的是 **unpadded**(客户端可见)序列 —— 会话身份来自
    /// 客户端发来的原文,图像 pad 是引擎侧派生量,不参与身份。
    ///
    /// 实现上**跳过 pad 区间**而不是构造 unpad 副本(零分配;会话账可达
    /// 数十万 token,每轮重建副本会把 submit 变成 O(历史) 拷贝)。
    ///
    /// 返回 = 从头逐 id 相同的可见 token 数。`pads` 账非法(越界/乱序/
    /// 空区间)⇒ 按"到此为止"处理:宁可判成不是同一条链,也不按坏账拼接。
    pub fn common_prefix_text(&self, prompt: &[u32]) -> usize {
        let mut i = 0usize;
        let mut pad = 0usize;
        let mut n = 0usize;
        while i < self.tokens.len() && n < prompt.len() {
            while pad < self.pads.len() && self.pads[pad].0 <= i {
                let (lo, hi) = self.pads[pad];
                if lo != i || hi <= lo || hi > self.tokens.len() {
                    return n;
                }
                i = hi;
                pad += 1;
            }
            if i >= self.tokens.len() || self.tokens[i] != prompt[n] {
                break;
            }
            i += 1;
            n += 1;
        }
        n
    }

    /// **首个分叉位置**(诊断;`None` = 前缀全同)。
    ///
    /// 用途:`[dbg prefix]` 取证 —— 守卫失配时告诉人"第几个 token 开始不同、
    /// 两侧各是什么",而不是只报一个 `cached_tokens=0`(那要人肉二分)。
    /// 上界 = `min(tokens.len(), prompt.len())`。
    pub fn first_divergence(&self, prompt: &[u32]) -> Option<usize> {
        let n = self.tokens.len().min(prompt.len());
        (0..n).find(|&i| self.tokens[i] != prompt[i])
    }

    /// 账本重置(链面):只清 `tokens/positions/chain` 等账面；块表由
    /// `Store::reset_session_for_rebuild` / `Store::commit_session_prefix`
    /// 在归还旧链后替换（本函数不碰设备表，避免账/链两处各清一半）。
    ///
    /// **不清 L1 资产**(`tail_snap` / `msg_snaps` / `msg_snap_keys`):
    /// 前缀命中的续写路径走 `reopen_chain`(内部调本函数),那一次不是重建;
    /// L1 资产要到 turn 收口/fresh 重建时才由 `rebase` 处理。否则每轮命中都会
    /// 把旧 tail 的 Tail 归属丢掉(旧 key 永久留在 Tail 角色,见 2026-11-13
    /// 前置评审)。
    pub(super) fn reset(&mut self) {
        // 内容身份的参考边界随账清零（历史长度唯一真源 = `tokens.len()`）
        self.prompt_boundary = 0;
        self.tokens.clear();
        self.block_hashes.clear();
        self.chain.reset();
        self.img_spans.clear();
        self.pads.clear();
        self.positions.clear();
        self.max_pos = 0;
    }

    /// **重开链**（前缀命中续写）：消费旧会话，清空 token/位置/链游标，
    /// **保留 L1 快照资产**（tail/msg 边界属于同一条对话，不能因本轮重开链
    /// 而丢归属）。与 [`Self::rebase`] 的分工：rebase 是换了一条链，L1 全清；
    /// 本函数只清执行态，调用方随后把新块表/哈希写回。
    ///
    /// 返回新值，调用方必须用 [`SessionTable::put`] 替换旧账 —— 不再提供
    /// `&mut self` 的 reset 公共入口。
    pub(crate) fn reopen_chain(mut self) -> Result<Self> {
        self.reset();
        // 链游标归零；L1 快照资产保留（它们是同一条对话的历史边界）。
        Ok(self)
    }

    /// **整段重建**(前缀失配 / 位置压实):消费旧会话,返回全新账。
    ///
    /// 不再提供 `&mut self` 的 rebase:调用方必须把旧值销毁、把新值放回
    /// 会话表,避免"手里还捏着旧账引用"的半态。L1 资产属于旧链,这里
    /// 一并清掉;前缀命中的续写路径**不得**走本函数。
    pub(crate) fn rebase(mut self) -> Self {
        self.reset();
        // 旧 tail/布局点属于旧链;内容仍可由 L2/L3 按 LRU/角色回收。
        self.tail_snap = None;
        self.tail_at = None;
        self.msg_snaps.clear();
        self.msg_snap_roles.clear();
        self.msg_snap_keys.clear();
        self.local_chain = false;
        self.position_epoch = self.position_epoch.wrapping_add(1);
        self
    }

    /// **写入当前前缀的位置账**(删除/前缀命中后、turn 收口前使用)。
    ///
    /// `positions` 必须与 `tokens` 同长;越界 = 结构错(显式拒,不静默截断)。
    pub(crate) fn set_positions(&mut self, positions: &[[i32; 3]]) -> Result<()> {
        // FIXME: 不推荐可变范式。
        if positions.len() != self.tokens.len() {
            return Err(owl_iface::contract::ModelError::EngineInvariant {
                what: format!(
                    "位置账长度 {} ≠ token 账 {}（会话 {}）",
                    positions.len(),
                    self.tokens.len(),
                    self.id
                ),
            });
        }
        self.positions.clear();
        self.positions.extend_from_slice(positions);
        self.max_pos = self
            .positions
            .iter()
            .flat_map(|p| p.iter())
            .copied()
            .max()
            .unwrap_or(0);
        Ok(())
    }

    /// **图像段账写回**(turn 收口;坐标 = `tokens` 的 prompt 段坐标)。
    ///
    /// 只由 `commit_turn` 的调用点写(单一产地):spans 与 `tokens` 必须
    /// 描述同一份 prompt —— 两处各写一份 = 下一轮删除识别拿错坐标。
    pub(crate) fn set_img_spans(&mut self, spans: Vec<ImgSpan>, pads: Vec<(usize, usize)>) {
        // FIXME:  不推荐可变范式。
        self.img_spans = spans;
        self.pads = pads;
    }

    /// 会话 KV 预算校验:全量 prompt + 本 turn 生成长度 ≤ 槽区容量
    #[cfg(test)]
    pub fn fits(&self, prompt_len: usize, max_new: usize, capacity: usize) -> bool {
        prompt_len.max(self.tokens.len()) + max_new <= capacity
    }

    /// 提交一个 turn 的历史增量:全量 prompt 长度 → 历史前缀之后的新增段。
    /// 返回 None = prompt 没有超出历史（纯生成续段）。
    #[cfg(test)]
    pub fn delta_range(&self, prompt_len: usize) -> Option<(usize, usize)> {
        if prompt_len > self.tokens.len() {
            Some((self.tokens.len(), prompt_len))
        } else {
            None
        }
    }

    /// 回填账(turn 收口):KV 此刻已含「prompt 全量 + 生成段」,GDN
    /// 状态跨 turn 连续。账本 = prompt ++ generated；历史长度唯一真源
    /// 就是 `tokens.len()`。
    pub(crate) fn commit_turn(
        &mut self,
        prompt: &[u32],
        generated: &[u32],
        positions: &[[i32; 3]],
    ) -> Result<()> {
        // FIXME: 不推荐可变范式。要改东西，就创建一个新的。
        let total = prompt.len() + generated.len();
        if positions.len() != total {
            return Err(owl_iface::contract::ModelError::EngineInvariant {
                what: format!(
                    "turn 收口位置账 {} ≠ prompt+generated {}（会话 {}）",
                    positions.len(),
                    total,
                    self.id
                ),
            });
        }
        self.tokens.clear();
        self.tokens.extend_from_slice(prompt);
        self.tokens.extend_from_slice(generated);
        // 内容身份只要求覆盖**上一轮 prompt 段**（生成段由客户端按文本重渲染，
        // 尾部必然不同 —— 2026-11-16 真机定谳）
        self.prompt_boundary = prompt.len();
        self.positions.clear();
        self.positions.extend_from_slice(positions);
        self.max_pos = self
            .positions
            .iter()
            .flat_map(|p| p.iter())
            .copied()
            .max()
            .unwrap_or(0);
        Ok(())
    }

    /// **会话 LRU 选中后的尾删**（2026-11-27 用户裁决）。
    ///
    /// KV 过期必须是“先按 session LRU 选冷会话，再在**该会话内从链尾
    /// 向内**删块”；删完剩下来的头前缀仍可复用。只有整条链都被删空时
    /// 才由调用方 close 会话，避免留下无主垃圾。
    ///
    /// `keep_tokens` 必须页对齐；本函数只改**会话账**，树上的尾块由调用方
    /// 先 `prune_branch` 掉。L1 快照/消息边界属于被删尾部 ⇒ 一并清空，
    /// 下次按 KV 前缀重新拍（GDN 快照算法独立，不复用这里的规则）。
    pub(crate) fn truncate_prefix(&mut self, keep_tokens: usize, page: usize) -> Result<()> {
        if page == 0 || !keep_tokens.is_multiple_of(page) {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "truncate_prefix: keep_tokens {keep_tokens} 非页对齐(page={page}, session={})",
                    self.id
                ),
            });
        }
        if keep_tokens > self.tokens.len() || keep_tokens > self.positions.len() {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "truncate_prefix: keep_tokens {keep_tokens} 超出账 len(tokens)={} len(pos)={}（session={}）",
                    self.tokens.len(),
                    self.positions.len(),
                    self.id
                ),
            });
        }
        // 绝不能把前缀截到图像段内部：否则留下半张图的 token 却丢掉 span，
        // 下一轮位置拼接会响亮 400（“图像段跨越尾巴起点”）。
        let keep_tokens =
            (clamp_prefix_outside_images(&self.img_spans, &self.pads, keep_tokens) / page)
            .saturating_mul(page)
            .min(keep_tokens);
        let keep_blocks = keep_tokens / page;
        let tail = if keep_blocks == 0 {
            None
        } else {
            self.block_hashes.get(keep_blocks - 1).copied()
        };
        self.tokens.truncate(keep_tokens);
        self.positions.truncate(keep_tokens);
        self.block_hashes.truncate(keep_blocks);
        match tail {
            Some(h) => self.chain.seed(keep_blocks, h),
            None => self.chain.reset(),
        }
        self.prompt_boundary = self.prompt_boundary.min(keep_tokens);
        self.img_spans.retain(|sp| sp.end <= keep_tokens);
        self.pads.retain(|(_, hi)| *hi <= keep_tokens);
        // 被砍掉的尾部边界不再可信；快照归属由 store 的 GDN 策略另行回收。
        self.tail_snap = None;
        self.tail_at = None;
        self.msg_snaps.clear();
        self.msg_snap_roles.clear();
        self.msg_snap_keys.clear();
        self.local_chain = false;
        self.position_epoch = self.position_epoch.wrapping_add(1);
        self.max_pos = self
            .positions
            .iter()
            .flat_map(|p| p.iter())
            .copied()
            .max()
            .unwrap_or(0);
        Ok(())
    }
}

impl AgentSession {
    /// **本会话最后一个持久快照边界**（关停刷盘/持久资产用）。
    #[cfg(test)]
    pub(crate) fn persistent_snap_at(&self) -> Option<(usize, crate::SnapKey)> {
        self.msg_snaps
            .iter()
            .zip(self.msg_snap_keys.iter())
            .rev()
            .find_map(|(at, key)| key.map(|k| (*at, k)))
            .or_else(|| self.tail_at.zip(self.tail_snap))
    }

    /// **本会话最后一个可复用快照边界**（过期/配对淘汰用）。
    ///
    /// 与 [`Self::persistent_snap_at`] 的差别：这里取 **msg_snap 与 tail_snap
    /// 中较新的一个**，而不是“有 msg_snap 就永远不看 Tail”。
    ///
    /// 为什么必须这样：一次 turn 收口后，最新的 155k Tail 可能只在
    /// `tail_snap` 里，而 `msg_snaps` 最后一个点还是旧的 80k 消息边界。
    /// 旧实现会在 80k 处截断，把 155k 的 KV 尾当垃圾丢掉 —— 下一轮只剩
    /// 80k 可复用，75k 重算（2026-12-01 3080 现场）。过期锚点必须取
    /// **最新的可复用边界**，不能拿旧 msg_snap 一票否决新 Tail。
    pub(crate) fn latest_reusable_snap_at(&self) -> Option<(usize, crate::SnapKey)> {
        let msg = self
            .msg_snaps
            .iter()
            .zip(self.msg_snap_keys.iter())
            .rev()
            .find_map(|(at, key)| key.map(|k| (*at, k)));
        let tail = self.tail_at.zip(self.tail_snap);
        match (msg, tail) {
            (Some((ma, mk)), Some((ta, tk))) => {
                if ta > ma {
                    Some((ta, tk))
                } else {
                    Some((ma, mk))
                }
            }
            (Some(m), None) => Some(m),
            (None, tail) => tail,
        }
    }
}

impl AgentSession {
    /// **同会话链命中**（原 `owl-engine` 私有 helper，2026-11-28 下沉）。
    ///
    /// 同一 turn 内 `block_table` 仍在手时，用 `block_hashes` 直接构造
    /// `ChainHit`，省一次内容树查询。返回 `None` = 身份账不齐，调用方退回共享树。
    pub(crate) fn local_chain_hit(&self, page: usize, max_tokens: usize) -> Option<crate::ChainHit> {
        let chain = self.chain.blocks();
        if page == 0 || self.block_hashes.len() != chain {
            return None;
        }
        let blocks = chain.min(max_tokens / page).min(self.block_table.len());
        if blocks == 0 {
            return None;
        }
        let slots: Vec<Option<u32>> = self.block_table[..blocks]
            .iter()
            .map(|slot| {
                if crate::KvBlockStore::is_host_placeholder(*slot) {
                    None
                } else {
                    Some(*slot)
                }
            })
            .collect();
        Some(crate::ChainHit {
            matched_blocks: blocks,
            slots,
            hashes: self.block_hashes[..blocks].to_vec(),
        })
    }
}
