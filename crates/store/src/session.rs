//! 客户端 Session:agent 连续会话(应用层词汇;2026-09-26 用户裁定)。
//!
//! # 三层词汇(引擎侧权威定义)
//!
//! - **Session(本模块)**:一个 agent 的**连续会话**(多轮 prompt)。
//!   引擎侧的感知形态 = **KV cache 区域 + 会话 token 账**:客户端每轮
//!   发全量 prompt,引擎对已缓存前缀**不重算**(增量 prefill 只喂新增
//!   token)—— 这就是"引擎感知 session"的全部含义;
//! - **Turn**(turn.rs):用户发来一条新消息(全量 prompt)→ 一个推理
//!   生命周期(提交 → 推理 → 产出文本/工具调用);
//! - **Step**:turn 内一次**推理段** —— 模型推理出工具调用 → 客户端
//!   执行工具 → 结果回传 → 继续推理 = 下一个 step。step 的 prompt 段
//!   内部再走 chunked prefill(块循环)。
//!
//! 层级:Session ⊃ Turn ⊃ Step。图捕获/回放的底层概念(GraphPlan)与
//! 本模块无关。
//!
//! **2026-11-15 自 `owl-engine::serve::session` 下沉到 `owl-store`**：
//! KV/快照/准入的容量决策需要直接看到会话账（`tokens` / 链 / 快照资产），
//! 会话账因此与 `Rel`/`BlockLeg`/`StateStore` 同屋；engine 侧保留
//! `crate::session` 路径兼容。
//!
//! **2026-11-16 语义收口**：历史长度只有一个真源 = `tokens.len()`；
//! 不再维护第二份 `cached_len`。设备表覆盖的前缀属于 turn 执行态
//! (`ActiveTurn.cached_start` / `BeginPlan`)，由调度面持有；会话账只记历史。
//!
//! # M0.5 形态
//!
//! 单槽串行:同一时刻一个活跃 session 独占 KV 槽区(0 号区起);
//! `tokens` 记录会话历史，**历史长度唯一真源 = `tokens.len()`**；
//! 实际可复用面由 store 内容树/快照回答，不再维护第二份 `cached_len`。
//!
//! **S0 接线(2026-09-26)**:SessionTable 已入 Engine —— 同会话
//! turn 开启时跳过 GDN 重置;`submit(None)` = 临时会话(每 turn 独立,终了即焚)。
//! **S1 token 账 + 前缀守卫(同日精简版落地)**:`tokens` 账存已入 KV 的
//! token 原文,`guard()` 比对新 prompt 前缀 —— 失配(客户端改写历史/
//! 模板渲染不稳定)**回退全量重算**(正确性优先,缓存命中其次);
//! 真前缀匹配/radix 树随 M2 continuous batching 立项。

use owl_iface::contract::ModelError;

use crate::{BlockClass, BlockLeg, ChainCursor, LegConfig, PoolLayout, Rel};

mod facade;
mod mtp;
mod sessions;
pub use mtp::MtpStore;
pub use sessions::SessionStore;

/// 会话账错误（契约面 `ModelError`；不是存储 I/O 的 `StoreError`）。
type Result<T> = std::result::Result<T, ModelError>;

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

impl ImgSpan {
    /// padded 序列里的两个 pad 块(`(lo, hi)` 半开区间)。
    pub fn pad_ranges(&self) -> [(usize, usize); 2] {
        [
            (self.start - self.pad_before, self.start),
            (self.end - self.pad_after, self.end),
        ]
    }
}

/// **位置三元组**(与 `MropeCfg` 的 `[T,H,W]` 同序;i32 足够覆盖 262k)。
pub type Pos3 = [i32; 3];

/// 客户端会话账(引擎侧感知面;KV cache 连续性的记账形态)
#[derive(Clone, Debug)]
pub struct AgentSession {
    /// 会话 id(引擎分配;submit 按 session_id 归队)
    pub id: u64,
    /// KV 槽基址(M0.5 遗留;E2b 真块表后由 `block_table` 取代)
    pub slot_base: usize,
    /// 会话 token 账(S1 前缀守卫的比对基准):已入 KV 的 token 原文,
    /// 顺序 = prompt 段 + 生成段;`guard()` 逐 id 比对。
    /// **这是历史长度的唯一真源**，不再另设 `cached_len`。
    pub tokens: Vec<u32>,
    /// 物理块链(E2b 真块表):逻辑块序 → 物理块 id;块池共享。
    /// 只在 turn 内由本表持有；turn 末 `release_turn_table` 归还，
    /// 下一轮按内容/位置重新取链或全量重建，不跨 turn 钉住块。
    pub block_table: Vec<u32>,
    /// **逐块内容身份**(与 `block_table` 对齐;2026-11-13 leave-gap 同会话复用)。
    ///
    /// 长度 = `chain.blocks()`(完整块数)。leave-gap 后的 gapped 链会把
    /// **非紧凑 position 签名**折进块身份（`block_tags_pos`），因此它也能
    /// 安全发布到共享树；这里仍保留 session-local 快路：同一 turn 内表还在手
    /// 时直接用 `block_hashes`，少一次树查询。
    pub block_hashes: Vec<crate::ChainHash>,
    /// **本会话是否持有一条 gapped 链**（leave-gap 后；2026-11-13）。
    ///
    /// 只表示**当前 turn 内**持有 leave-gap 链；turn 末表一律释放，下一轮按
    /// 内容+位置签名重新 reuse，不保留跨 turn 表引用。
    pub local_chain: bool,
    /// **图像段账**(前缀无感删除;2026-10-23):上轮 prompt 里各图像占位段
    /// (含页对齐 pad)的会话坐标 + 网格 + 客户端可删标记。
    /// 生命周期跟随 `tokens`:turn 收口由 `set_img_spans` 写回,`reopen_chain`/`rebase` 清空。
    pub img_spans: Vec<ImgSpan>,
    /// **pad 区间账**(padded 坐标,升序):`unpad(tokens, pads)` = 客户端可见
    /// 序列。与 `img_spans` 同一次写回(两处各写一份 = 下一轮 diff 拿错坐标)。
    pub pads: Vec<(usize, usize)>,
    /// **逐 token 的 m-RoPE 绝对位置**(leave-gap;2026-10-25)。
    /// 与 `tokens` 等长;文本 `[p,p,p]`,图像 `[t,h,w]`。
    /// 删除图标段后幸存 token 的位置**不移动**,新尾巴从 `max_pos+1` 追加。
    /// 非 leave-gap 时写紧凑位置，作为统一账。
    pub positions: Vec<[i32; 3]>,
    /// 当前最大绝对位置(三轴取 max;空账 = 0)。
    pub max_pos: i32,
    /// 位置账代数(consolidation/rebase 时递增;缓存/诊断面用)。
    pub position_epoch: u32,
    /// E5:LRU 逐出账(SessionTable.tick 触达时间;越小越老)
    /// MTP 草稿链块链(E5-M2b):独立页池的第二链;mtp 模式由
    /// propose 路径 ensure_for_len,与 target 链同步跨 turn 存续
    pub mtp_block_table: Vec<u32>,
    // (S2b:GDN 行不再是会话资源 —— 行随 **turn** 借还,见 `ActiveTurn.gdn_slot`
    //  与 `StateStore::{borrow_row, return_row}`;会话只剩身份 + token 历史)
    /// E5:LRU 触达时间(SessionTable.tick;越小越老,逐出候选)
    pub last_use: u64,
    /// **会话尾锚点快照**（L1 资产；v4）。
    ///
    /// 最近一次 turn 结束/中断的最后完整页边界。跨 turn 保留 —— 空闲会话的
    /// 尾锚点是 **Tail 角色**（最后淘汰，但空间不足时可逐出；不是 pin）。
    /// 前缀失配 `rebase()` 时清空。
    pub tail_snap: Option<crate::SnapKey>,
    /// **尾锚点的 token offset**（页对齐；与 `tail_snap` 同源）。
    ///
    /// v4 的 Tail/History 布局按 token 位置重算，必须知道尾快照落在哪。
    pub tail_at: Option<usize>,
    /// **当前持久快照布局点**（Tail + History；页对齐 token offset，升序）。
    ///
    /// turn 收口时从 `ActiveTurn.msg_snaps` 写回，跨 turn 保留；下一轮
    /// submit 用它携带同 offset 的键并重算 Tail/History。
    pub msg_snaps: Vec<usize>,
    /// **与 `msg_snaps` 同序的角色**（Tail / History）。
    pub msg_snap_roles: Vec<crate::SnapRole>,
    /// **与 `msg_snaps` 同序的快照键**（L1 资产）。
    ///
    /// 布局重算只改角色，不搬内容；`None` = 该边界没拍/已被逐出。
    pub msg_snap_keys: Vec<Option<crate::SnapKey>>,
    /// **上一轮 prompt 段的 padded 长度**（生成段接在其后）。
    ///
    /// 内容身份只要求覆盖到这里：生成段是**模型产物**，客户端回填时按文本
    /// 重新渲染再分词，末段本来就对不上（2026-11-16 真机定谳：要求覆盖整账
    /// 会让每一轮都认不出会话 ⇒ 会话表每轮 +1）。`0` = 还没收过口 ⇒ 不可
    /// 用于身份匹配。
    pub prompt_boundary: usize,
    /// **链哈希游标**(快照键真源):已哈希整块数 + 链尾内容身份。
    /// 懒惰推进(只喂新增整块)⇒ 全 turn O(n);键必须是**内容身份**
    /// (物理块号会被回收复用 —— `crate::ChainCursor` 头注)。
    /// 生命周期跟随链:前缀失配 `rebase()` 归零;前缀命中由调度层 `seed()`。
    pub chain: ChainCursor,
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

    /// 前缀守卫(S1):客户端全量重发的 prompt,其历史前缀是否与
    /// `tokens` 逐 id 一致。true = 历史可作内容寻址的提示;false = 失配。
    ///
    /// **不再把“历史长度”当“设备驻留长度”**：命中面由 store 内容树回答；
    /// 本函数只回答历史是否连续，用于诊断/旧键降级。
    pub fn guard(&self, prompt: &[u32]) -> bool {
        prompt.len() >= self.tokens.len() && self.tokens == prompt[..self.tokens.len()]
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
    fn visible_prompt_without_images(&self) -> Option<Vec<u32>> {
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
    fn reset(&mut self) {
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
    pub fn reopen_chain(mut self) -> Self {
        self.reset();
        self
    }

    /// **整段重建**(前缀失配 / 位置压实):消费旧会话,返回全新账。
    ///
    /// 不再提供 `&mut self` 的 rebase:调用方必须把旧值销毁、把新值放回
    /// 会话表,避免"手里还捏着旧账引用"的半态。L1 资产属于旧链,这里
    /// 一并清掉;前缀命中的续写路径**不得**走本函数。
    pub fn rebase(mut self) -> Self {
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
    pub fn set_positions(&mut self, positions: &[[i32; 3]]) -> Result<()> {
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
    pub fn set_img_spans(&mut self, spans: Vec<ImgSpan>, pads: Vec<(usize, usize)>) {
        // FIXME:  不推荐可变范式。
        self.img_spans = spans;
        self.pads = pads;
    }

    /// 会话 KV 预算校验:全量 prompt + 本 turn 生成长度 ≤ 槽区容量
    pub fn fits(&self, prompt_len: usize, max_new: usize, capacity: usize) -> bool {
        prompt_len.max(self.tokens.len()) + max_new <= capacity
    }

    /// 提交一个 turn 的历史增量:全量 prompt 长度 → 历史前缀之后的新增段。
    /// 返回 None = prompt 没有超出历史（纯生成续段）。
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
    pub fn commit_turn(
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
    pub fn truncate_prefix(&mut self, keep_tokens: usize, page: usize) -> Result<()> {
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
    pub fn persistent_snap_at(&self) -> Option<(usize, crate::SnapKey)> {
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
    pub fn latest_reusable_snap_at(&self) -> Option<(usize, crate::SnapKey)> {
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

/// **L1 快照键沿用**(纯;2026-11-12 二刀)。
///
/// 按 token offset 对齐上一轮的 `msg_snaps` / `msg_snap_keys`:纯 append
/// (前缀守卫生效)时位置一一对应;新出现的边界 = `None`(等本 turn 拍)。
/// old 位置不在 new 里(截短/回撤)= 丢弃;old 键已被逐出 = `None`。
pub fn carry_msg_snap_keys(
    old_points: &[usize],
    old_keys: &[Option<crate::SnapKey>],
    new_points: &[usize],
) -> Vec<Option<crate::SnapKey>> {
    let mut out = vec![None; new_points.len()];
    for (i, at) in new_points.iter().enumerate() {
        if let Ok(j) = old_points.binary_search(at) {
            out[i] = old_keys.get(j).copied().flatten();
        }
    }
    out
}

/// **L1 会话资产只读投影**(2026-11-12 三层架构)。
///
/// 只回答"这个会话拥有哪些资产":历史长度、尾锚点快照、消息边界;
/// 不暴露物理槽号 / tier —— 那些属于 L2/L3。
#[derive(Clone, Debug)]
pub struct SessionAssets {
    /// 会话 id。
    pub id: u64,
    /// 会话历史长度(token；`tokens.len()` 的唯一投影)。
    pub history_len: usize,
    /// 本会话的尾锚点快照(L1 资产;`None` = 无/已逐出)。
    pub tail_snap: Option<crate::SnapKey>,
    /// 尾锚点 offset（页对齐 token）。
    pub tail_at: Option<usize>,
    /// 持久快照布局点（Tail + History；页对齐 token offset；升序）。
    pub msg_snaps: Vec<usize>,
    /// 与 `msg_snaps` 同序的角色。
    pub msg_snap_roles: Vec<crate::SnapRole>,
    /// 与 `msg_snaps` 同序的快照键（`None` = 未拍/已逐出）
    pub msg_snap_keys: Vec<Option<crate::SnapKey>>,
    /// 是否为 leave-gap 后的本地链（仅 turn 内）
    pub local_chain: bool,
    /// LRU 触达时钟(越小越老；仅淘汰顺序用)。
    pub last_use: u64,
}

/// **内容身份匹配的尾部容差**（token）。
///
/// 客户端把新消息接在会话账后面时，BPE 会在**接缝**处重新合并（会话账末尾
/// 1~3 个 token 的编号可能变）⇒ "短方被完整覆盖"允许末尾这么多对不上。
///
/// **不能大**：容差就是"认错对话"的窗口 —— 容差 ≥ chat 模板前缀长度时，
/// 无关对话只靠模板前缀就能匹配上（2026-11-16 真机故障形态：每个请求都
/// 命中 MRU 会话，`cached_tokens` 报一个假 32）。
pub const MATCH_TAIL_TOLERANCE: usize = 4;

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// 会话注册表(E2b 多会话:会话 × 块链 × GDN 格绑定;池容量策略在
/// 引擎侧账房)
#[derive(Default, Debug)]
pub struct SessionTable {
    sessions: std::collections::HashMap<u64, AgentSession>,
    next_id: u64,
    /// E5:LRU 触达时钟(get_or_create 递增;会话账 last_use)
    tick: u64,
}

impl SessionTable {
    /// **会话账查询**(显式 `Result`;2026-10-17 裁决:账缺失**不 panic**)。
    pub fn session(&self, id: u64) -> Result<&AgentSession> {
        self.sessions
            .get(&id)
            .ok_or_else(|| owl_iface::contract::ModelError::EngineInvariant {
                what: format!("会话账缺失(会话 {id} 不在账)"),
            })
    }

    /// **空闲期的最近会话 KV pin**（只给 `Maintain::Idle`，不进准入）。
    ///
    /// 与准入保护面严格分开：准入用 `admission_protect(turn)` 的**实际复用
    /// 前缀**，这里用最近会话的整条当前链，目的只是让 Idle housekeeping
    /// 不要把刚用完的 200k 前缀下沉/搬盘；下一轮 admission 仍可按零复用
    /// 回收 stale tail，不会自锁。
    pub fn recent_session_chain(&self) -> Vec<crate::ChainHash> {
        self.sessions
            .values()
            .max_by_key(|s| s.last_use)
            .map(|s| s.block_hashes.clone())
            .unwrap_or_default()
    }

    /// **最近会话的尾锚点快照**（保护面；2026-11-27 244k 重启只命中 4k 的根因）。
    ///
    /// GDN 快照是独立算法；Tail 不是 pin，压力下会被逐。关停/空闲维护必须
    /// 把当前会话的尾锚点列为保护，否则 KV 全在盘上也没有可组合的 GDN 边界。
    pub fn latest_tail_snap(&self) -> Option<crate::SnapKey> {
        self.sessions
            .values()
            .max_by_key(|s| s.last_use)
            .and_then(|s| s.tail_snap)
    }

    /// **最近会话最后一个持久布局快照**（Tail/History 中最新一个非空键）。
    ///
    /// `tail_snap` 可能是生成段 `Transient`（不可落盘）；真正能支撑重启
    /// 召回的是 `msg_snap_keys` 里最后一个 Durable 边界。保护/刷盘都要用它。
    pub fn latest_persistent_snap(&self) -> Option<crate::SnapKey> {
        self.sessions
            .values()
            .max_by_key(|s| s.last_use)
            .and_then(|s| s.msg_snap_keys.iter().rev().find_map(|k| *k))
    }

    /// **最近会话最后一个持久快照的 (token offset, key)**。
    ///
    /// 关停刷盘用：KV 只能刷到这张快照的边界；超出部分的 KV 没有 GDN
    /// 状态可组合，刷了也是不可复用的垃圾。
    pub fn latest_persistent_snap_at(&self) -> Option<(usize, crate::SnapKey)> {
        self.sessions
            .values()
            .max_by_key(|s| s.last_use)
            .and_then(|s| s.persistent_snap_at())
    }

    /// 指定会话的最后一个持久快照 `(token offset, key)`。
    pub fn persistent_snap_at(&self, id: u64) -> Option<(usize, crate::SnapKey)> {
        self.sessions.get(&id)?.persistent_snap_at()
    }

    /// 指定会话的最后一个**可复用**快照 `(token offset, key)`（过期锚点用）。
    pub fn latest_reusable_snap_at(&self, id: u64) -> Option<(usize, crate::SnapKey)> {
        self.sessions.get(&id)?.latest_reusable_snap_at()
    }

    /// 同上(可变)。
    pub fn session_mut(&mut self, id: u64) -> Result<&mut AgentSession> {
        self.sessions
            .get_mut(&id)
            .ok_or_else(|| owl_iface::contract::ModelError::EngineInvariant {
                what: format!("会话账缺失(会话 {id} 不在账)"),
            })
    }

    /// 把会话从账中取出（所有权转移；用于"销毁旧账 → 新建替换"路径）。
    /// 取出后调用方必须在所有成功/失败路径把新账 `put` 回来。
    pub fn take(&mut self, id: u64) -> Result<AgentSession> {
        self.sessions
            .remove(&id)
            .ok_or_else(|| owl_iface::contract::ModelError::EngineInvariant {
                what: format!("会话账缺失(会话 {id} 不在账)"),
            })
    }

    /// 把新账放回表中（`take` 的配对口；重复 id = 结构错，响亮拒绝）。
    pub fn put(&mut self, session: AgentSession) -> Result<()> {
        let id = session.id;
        if self.sessions.insert(id, session).is_some() {
            return Err(owl_iface::contract::ModelError::EngineInvariant {
                what: format!("会话账重复插入(会话 {id} 已在账)"),
            });
        }
        self.next_id = self.next_id.max(id.saturating_add(1));
        Ok(())
    }

    /// 新表(空账；首次 `submit` 隐式建会话)。
    pub fn new() -> Self {
        Self::default()
    }

    /// 取或建(首次 submit 隐式建会话;session_id = 0 起步)。
    ///
    /// **S2b(§28)**:会话**不再占 GDN 行**(行 = 活跃 turn 的资源,随 turn 借还)
    /// ⇒ 建会话不再有"格耗尽"这条路,也不再需要"LRU 逐出会话"来腾格。
    /// 能挂多少会话只受**缓存面 + 宿主预算**约束(§2.3 的目标形态)。
    pub fn get_or_create(&mut self, id: Option<u64>) -> Result<(u64, &mut AgentSession)> {
        let id = id.unwrap_or_else(|| {
            let id = self.next_id;
            self.next_id += 1;
            id
        });
        self.tick += 1;
        let tick = self.tick;
        if self.sessions.contains_key(&id) {
            // 已存在会话直接复用(不占新格;last_use 触达 = LRU 新鲜度)
            if let Some(s) = self.sessions.get_mut(&id) {
                s.last_use = tick;
                return Ok((id, s));
            }
            unreachable!("contains_key 已判定");
        }
        let next = self.next_id;
        let s = self
            .sessions
            .entry(id)
            .or_insert_with(|| AgentSession::new(id, 0));
        s.last_use = tick;
        self.next_id = next.max(id + 1);
        Ok((id, s))
    }

    /// **会话身份 = 内容身份**:在**空闲**会话里找与 `prompt` 最长公共前缀的
    /// 一条(原始算法 §32;2026-11-16)。
    ///
    /// - **完整覆盖**：公共前缀必须盖住 `min(会话可见长, prompt 长)` ——
    ///   同一条对话的续写（会话账 ⊑ prompt）或客户端截短重发（prompt ⊑ 会话账）
    ///   都满足；只在**模板前缀**上撞车的无关对话盖不住 ⇒ 不算。
    ///   ⚠️ 这条 2026-11-16 真机定谳：只按"≥ 一页"判会让所有请求都匹配到
    ///   MRU 会话（chat 模板的 `<|im_start|>system…` 本身就超过一页），
    ///   于是每轮都把别人的账 rebase 掉（`cached_tokens` 假命中 32）。
    /// - `min_tokens` = 命中下限(实参 = 一页):更短的对话没有区分度;
    /// - 平手取 `last_use` 最大(MRU):同前缀的两条会话里,刚用过的那条才是
    ///   客户端正在续写的那条;
    /// - `busy` = 活跃/排队会话:它们的账是"未来态"(尾部正在写),不参与匹配
    ///   —— 匹配到它们会让 P4 的同会话串行把两个不相干的请求串成一串。
    ///
    /// 返回 `(会话 id, 命中可见 token 数)`;`None` = 没有会话够格(调用方新建)。
    /// 匹配是**只读**的(不 touch `last_use`):"命中"只有引擎确认要续写时才成立。
    pub fn match_prefix(
        &self,
        prompt: &[u32],
        min_tokens: usize,
        busy: &std::collections::HashSet<u64>,
    ) -> Option<(u64, usize)> {
        if prompt.is_empty() {
            return None;
        }
        // (id, 命中长度, last_use)
        let mut best: Option<(u64, usize, u64)> = None;
        for s in self.sessions.values() {
            if busy.contains(&s.id) {
                continue;
            }
            // 上界剪枝:(tokens 的可见长 ≤ tokens.len(),故它只是**上界**)
            // 连上界都赢不过现最佳就不必扫。取 `<` 而非 `<=`:平手仍可能
            // 靠 MRU 胜出。
            if let Some((_, bn, _)) = best {
                if s.tokens.len().min(prompt.len()) < bn {
                    continue;
                }
            }
            // 参考长 = **上一轮 prompt 段**（不含生成段）。账不可信（未收口/
            // pad 坏）⇒ 该会话退出身份匹配，不猜一个数字。
            let Some(ref_len) = s.prompt_visible_len() else {
                continue;
            };
            let n = s.common_prefix_text(prompt);
            // 短的一方必须被完整覆盖（接缝处允许 `MATCH_TAIL_TOLERANCE`）。
            //
            // **图像尾部例外**（2026-12-01）：GUI agent 每轮换截图时，图像内容
            // 在中间改变 ⇒ 公共前缀停在图像段起点，旧账的 prompt 段无法被完整
            // 覆盖。此时仍应认作同一条对话：前缀文本相同，图像差异由
            // `image_pad_law` / 块身份处理；否则每轮都新建会话，丢掉图片尾部
            // KV，64K 上下文会多 prefill 6–11k token。
            let at_image = s
                .img_spans
                .iter()
                .any(|sp| sp.evict && sp.text_start <= n && n < sp.text_end);
            // **长前缀 + 可删图**：真实 GUI agent 的图像位置会随上一轮
            // leave-gap/页对齐移动，`n` 未必精确落在旧 `text_start` 内；
            // 只要公共前缀覆盖较短一方的 ≥75% 且旧账有可删图，仍认作同一
            // 条对话。短前缀不走这条，避免系统提示撞车。
            //
            // 85% 太高：GUI agent 滑窗删**最老一张**时，公共前缀会停在第一张
            // 图的位置（3080 实测 66k/81k = 81.5%）⇒ 新建 session、整个后缀
            // 不复用。75% 覆盖该形状，同时仍要求旧账有 evict 图 + ≥32k 前缀。
            const LONG_IMAGE_PREFIX: usize = 32 * 1024;
            const LONG_IMAGE_COVERAGE_PCT: usize = 75;
            let shorter = ref_len.min(prompt.len());
            let long_image_continuation = n >= LONG_IMAGE_PREFIX
                && n.saturating_mul(100) >= shorter.saturating_mul(LONG_IMAGE_COVERAGE_PCT)
                && s.img_spans.iter().any(|sp| sp.evict);
            if n < min_tokens
                || (n + MATCH_TAIL_TOLERANCE < shorter && !at_image && !long_image_continuation)
            {
                continue;
            }
            let better = match best {
                None => true,
                Some((_, bn, bl)) => n > bn || (n == bn && s.last_use > bl),
            };
            if better {
                best = Some((s.id, n, s.last_use));
            }
        }
        best.map(|(id, n, _)| (id, n))
    }

    /// **图像内容变化时的会话身份**（2026-12-01）。
    ///
    /// 与 [`Self::match_prefix`] 同律，但比较的是**去掉图像段后的文本投影**：
    /// - 老账必须有可删图像（否则不属于本路径）；
    /// - 新 prompt 的投影由调用方给（已去掉图像占位）；
    /// - 仍要求投影公共前缀**完整覆盖较短一方**，避免只靠系统提示撞车。
    ///
    /// 返回 `(会话 id, 文本投影公共前缀)`。
    pub fn match_prefix_text_only(
        &self,
        prompt: &[u32],
        min_tokens: usize,
        busy: &std::collections::HashSet<u64>,
    ) -> Option<(u64, usize)> {
        if prompt.is_empty() {
            return None;
        }
        let mut best: Option<(u64, usize, u64)> = None;
        for s in self.sessions.values() {
            if busy.contains(&s.id) || !s.img_spans.iter().any(|sp| sp.evict) {
                continue;
            }
            let Some(old) = s.visible_prompt_without_images() else {
                continue;
            };
            if old.is_empty() {
                continue;
            }
            let n = common_prefix_len(&old, prompt);
            if n < min_tokens || n + MATCH_TAIL_TOLERANCE < old.len().min(prompt.len()) {
                continue;
            }
            let better = match best {
                None => true,
                Some((_, bn, bl)) => n > bn || (n == bn && s.last_use > bl),
            };
            if better {
                best = Some((s.id, n, s.last_use));
            }
        }
        best.map(|(id, n, _)| (id, n))
    }

    /// E5:LRU 逐出候选(最老触达;调用方保证无活跃 turn ——
    /// actor 纪律:submit 与 pump 不相交)。None = 表空
    pub fn lru_victim(&self) -> Option<u64> {
        self.sessions
            .values()
            .min_by_key(|s| s.last_use)
            .map(|s| s.id)
    }

    /// 会话数（会话表上限的判据；F-22）。
    /// 会话数（会话表上限的判据；F-22）。
    pub fn len(&self) -> usize {
        self.sessions.len()
    }

    /// 会话表是否为空。
    pub fn is_empty(&self) -> bool {
        self.sessions.is_empty()
    }

    /// **LRU 淘汰候选（排除忙碌会话）**：`busy` 至少包含活跃/排队 turn 的
    /// 会话 id；空闲会话才可被淘汰（设备表在 turn 收口已归还，淘汰只丢
    /// host token 历史 ⇒ 下轮全量重算，正确性不变）。
    pub fn lru_victim_excluding(&self, busy: &std::collections::HashSet<u64>) -> Option<u64> {
        self.sessions
            .values()
            .filter(|s| !busy.contains(&s.id))
            .min_by_key(|s| s.last_use)
            .map(|s| s.id)
    }

    /// 按 id 查会话账(不存在 = `None`；带错误的入口是
    /// [`Self::session`]/[`Self::session_mut`])。
    pub fn get(&self, id: u64) -> Option<&AgentSession> {
        self.sessions.get(&id)
    }

    /// 按 id 查会话账(可变;不存在 = `None`)。
    pub fn get_mut(&mut self, id: u64) -> Option<&mut AgentSession> {
        self.sessions.get_mut(&id)
    }

    /// 全部会话(只读;会话资产投影 / 诊断)。
    pub fn iter(&self) -> impl Iterator<Item = &AgentSession> {
        self.sessions.values()
    }

    /// **L1 资产只读投影**(`/debug/vram` 的 `sessions` 面;按会话 id 升序)。
    pub fn assets(&self) -> Vec<SessionAssets> {
        let mut out: Vec<SessionAssets> = self
            .sessions
            .values()
            .map(|s| SessionAssets {
                id: s.id,
                history_len: s.tokens.len(),
                tail_snap: s.tail_snap,
                tail_at: s.tail_at,
                msg_snaps: s.msg_snaps.clone(),
                msg_snap_roles: s.msg_snap_roles.clone(),
                msg_snap_keys: s.msg_snap_keys.clone(),
                local_chain: s.local_chain,
                last_use: s.last_use,
            })
            .collect();
        out.sort_by_key(|s| s.id);
        out
    }

    /// 会话结束(客户端显式关闭;KV 区域归还 —— M0.5 单槽 = 账本清理)
    pub fn close(&mut self, id: u64) -> Result<()> {
        self.sessions
            .remove(&id)
            .map(|_| ())
            .ok_or_else(|| owl_iface::contract::ModelError::Msg(format!("session {id} 不存在")))?;
        Ok(())
    }
}

// ===========================================================================
// Store(2026-10-14 拆分自 running.rs:Engine 万能结构体
// 按状态域拆解 —— 本节收编**会话账 + 双块账房**及其复合操作)
// ===========================================================================

/// 块腿几何(boot 一次;S3-3 后 engine 只认 `BlockLeg`,`KvStore` 收成 store 内部件)。
pub struct BankPlan {
    /// 池块容量(**管理面**页数)
    pub nb: usize,
    /// 单块 token 数(页)
    pub page: usize,
    /// target 池每页字节(`StatePool::block_bytes()`)
    pub block_bytes: usize,
    /// MTP 池每页字节(`StatePool::mtp_block_bytes()`;未开 = 0)
    pub mtp_block_bytes: usize,
    /// paged 池(legacy 无块表)
    pub paged: bool,
    /// MTP 草稿链页池启用
    pub mtp: bool,
    /// MTP 草稿 KV 物理环(占位不向 BlockLeg 领页;表由 ring 映射)
    pub mtp_ring: bool,
    /// 前缀缓存开关(容量策略见 [`crate::CachePolicy`])
    pub prefix_cache: bool,
    /// target 腿宿主层预算(字节;0 = 关层,REQ C4 默认关)
    pub host_bytes: usize,
    /// **TP world**(2026-10-20):宿主腿每条链占 `world` 个平面
    /// (单卡 1;双 rank 2 ⇒ 单链宿主字节 = world × 单页,**预算语义不变**)。
    pub world: usize,
}

/// **同会话前缀查询的产物**（`Store::session_prefix_hit`）。
///
/// `positioned` 是查询时的会话事实：gapped 链或本 turn 带位置洞。调用方据此
/// 决定是否采用 session-local 快路；`common` 只用于诊断日志，不参与复用面。
pub struct SessionPrefixHit {
    /// 内容树 / session-local 合并后的块命中。
    pub hit: crate::ChainHit,
    /// 两腿召回面（KV + 快照）。
    pub recall: crate::RecallHit,
    /// 本次是否走 gapped/session-local 语义。
    pub positioned: bool,
    /// 会话 tokens 与 prompt 的公共前缀（token 数）。
    pub common: usize,
}

/// **leave-gap 删除后的会话重写包**（`Store::commit_image_gap`）。
///
/// engine 只负责算新链/位置账；旧 target/MTP 表的摘除与释放留在 Store，
/// 避免调用方同时持有会话、target 腿和 MTP 腿三把可变引用。
pub struct ImageGapCommit {
    /// 新链的逐块内容身份（与 `block_table` 等长）。
    pub block_hashes: Vec<crate::ChainHash>,
    /// 新链覆盖的 prompt 前缀（padded token）。
    pub tokens: Vec<u32>,
    /// 新 target 块表。
    pub block_table: Vec<u32>,
    /// 与 `tokens` 等长的位置账。
    pub positions: Vec<[i32; 3]>,
    /// 删除后的图像段账。
    pub img_spans: Vec<ImgSpan>,
    /// 删除后的 pad 区间账。
    pub pads: Vec<(usize, usize)>,
    /// 内容身份参考边界（prompt 段长度）。
    pub prompt_boundary: usize,
    /// 页宽（链游标 seed 用）。
    pub page: usize,
    /// 新链尾内容身份。
    pub tail_hash: crate::ChainHash,
    /// 重映射后的快照布局点。
    pub msg_snaps: Vec<usize>,
    /// 与 `msg_snaps` 同序的快照角色。
    pub msg_snap_roles: Vec<crate::SnapRole>,
    /// 与 `msg_snaps` 同序的快照键。
    pub msg_snap_keys: Vec<Option<crate::SnapKey>>,
    /// 新尾锚点。
    pub tail_snap: Option<crate::SnapKey>,
    /// 新尾锚点 token offset。
    pub tail_at: Option<usize>,
}

impl AgentSession {
    /// **同会话链命中**（原 `owl-engine` 私有 helper，2026-11-28 下沉）。
    ///
    /// 同一 turn 内 `block_table` 仍在手时，用 `block_hashes` 直接构造
    /// `ChainHit`，省一次内容树查询。返回 `None` = 身份账不齐，调用方退回共享树。
    pub fn local_chain_hit(&self, page: usize, max_tokens: usize) -> Option<crate::ChainHit> {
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
                if crate::is_host_placeholder(*slot) {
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

/// **一次链游标推进的产物**（`Store::advance_session_chain`）。
pub struct ChainAdvance {
    /// 推进后的链尾快照键。
    pub key: crate::SnapKey,
    /// 本次新增的逐块身份 + 块号。
    pub per_block: Vec<(crate::ChainHash, usize)>,
    /// 推进前的链尾（增量登记起点）。
    pub parent0: crate::ChainHash,
}

/// **turn 收口时的会话账提交包**（`Store::commit_turn_ledger`）。
///
/// 引用字段由调用方持有；Store 只在 `&mut AgentSession` 上落账，不再把
/// `session_mut` 借给 engine。
pub struct TurnLedgerCommit<'a> {
    /// 本 turn 的完整 prompt。
    pub prompt_ids: &'a [u32],
    /// 本 turn 生成段。
    pub out: &'a [u32],
    /// 本 turn 的位置账。
    pub positions: &'a [[i32; 3]],
    /// 图像段账。
    pub img_spans: Vec<ImgSpan>,
    /// pad 区间账。
    pub img_pads: Vec<(usize, usize)>,
    /// 最后一张快照。
    pub last_snap: Option<crate::SnapKey>,
    /// 最后一张快照的 token offset。
    pub last_snap_at: Option<usize>,
    /// 持久快照布局点。
    pub msg_snaps: Vec<usize>,
    /// 与 `msg_snaps` 同序的角色。
    pub msg_snap_roles: Vec<crate::SnapRole>,
    /// 与 `msg_snaps` 同序的键。
    pub msg_snap_keys: Vec<Option<crate::SnapKey>>,
}

/// **中断前缀落账包**（`Store::commit_written_prefix`）。
pub struct WrittenPrefixCommit<'a> {
    /// 本 turn 的完整 prompt。
    pub prompt_ids: &'a [u32],
    /// 实际写入的 prompt 前缀长度。
    pub written: usize,
    /// 位置账。
    pub positions: &'a [[i32; 3]],
    /// 图像段账。
    pub img_spans: Vec<ImgSpan>,
    /// pad 区间账。
    pub img_pads: Vec<(usize, usize)>,
    /// 最后一张快照。
    pub last_snap: Option<crate::SnapKey>,
    /// 最后一张快照的 token offset。
    pub last_snap_at: Option<usize>,
    /// 持久快照布局点。
    pub msg_snaps: Vec<usize>,
    /// 与 `msg_snaps` 同序的角色。
    pub msg_snap_roles: Vec<crate::SnapRole>,
    /// 与 `msg_snaps` 同序的键。
    pub msg_snap_keys: Vec<Option<crate::SnapKey>>,
}

/// 会话 + 块账房(组合叶;Engine 持有)。会话账与两套物理块链
/// (target 链 / MTP 草稿链)的变更永远两者同屋 —— 逐出/关闭/重置
/// 都是"账 + 链"复合操作,拆散在两处曾是泄漏温床。
///
/// **S3-2(2026-10-16)**:两本账(物理块引用账 + 前缀内容树)已自 engine
/// 迁入 `owl-store`(`KvStore` = 槽池 + 内容身份前缀树),engine 只留
/// 会话块表(`Vec<u32>`)与设备叶子 —— 裁决①的落点。设备叶子(池缓冲)
/// 仍归 `StatePool`;store 只发槽号与身份。
/// **S3b(2026-10-17)**:target 链从裸 `BlockLeg` 升为 **`Rel` 门面**
/// (块腿 + 状态账 + 预算 + 准入账;设计卷 §23.1)—— engine 经门面走,
/// 准入判决也从这里出。MTP 链仍为裸腿(独立页池,裁决④推后 S5)。
pub struct Store {
    /// 会话账 + MTP 从属账房。
    sessions: SessionStore,
    /// target 链门面(块腿 = `rel.leg`;预算/准入账同屋)
    rel: Rel,
}

impl Store {
    /// 只读：按 id 取会话账（唯一语义入口）。
    pub fn session(&self, id: u64) -> Result<&AgentSession> {
        self.sessions.session(id)
    }
    /// `Option` 形态（诊断/淘汰候选；不存在 = None）。
    pub fn session_opt(&self, id: u64) -> Option<&AgentSession> {
        self.sessions.get(id)
    }
    /// **按槽位补丁修改 target 块表**（stage-in / offload 回滚的唯一入口）。
    ///
    /// 所有下标/槽号先全量校验，再统一写入；失败不留半截表。占位槽
    /// (`HOST_PLACEHOLDER`) 合法，真槽必须落在设备池容量内。
    pub fn patch_block_slots(&mut self, sid: u64, patches: &[(usize, u32)]) -> Result<()> {
        let total = self.rel.slots_total();
        let s = self.sessions.session_mut(sid)?;
        let mut seen = std::collections::BTreeSet::new();
        for (idx, slot) in patches {
            if *idx >= s.block_table.len() {
                return Err(ModelError::EngineInvariant {
                    what: format!(
                        "patch_block_slots: session={sid} 下标 {idx} 越界(表长 {})",
                        s.block_table.len()
                    ),
                });
            }
            if !seen.insert(*idx) {
                return Err(ModelError::EngineInvariant {
                    what: format!("patch_block_slots: session={sid} 下标 {idx} 重复"),
                });
            }
            if !crate::is_host_placeholder(*slot) && *slot as usize >= total {
                return Err(ModelError::EngineInvariant {
                    what: format!("patch_block_slots: session={sid} 槽 {slot} 越界(共 {total} 槽)"),
                });
            }
        }
        for (idx, slot) in patches {
            s.block_table[*idx] = *slot;
        }
        Ok(())
    }

    /// **替换 target 块表前缀**（coverage 视图 sink/in 的唯一入口）。
    ///
    /// 只允许覆盖已存在的前缀，不允许借机增长/缩短会话表；槽号先全量校验。
    pub fn commit_block_table_prefix(&mut self, sid: u64, prefix: &[u32]) -> Result<()> {
        let total = self.rel.slots_total();
        let s = self.sessions.session_mut(sid)?;
        if prefix.len() > s.block_table.len() {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "commit_block_table_prefix: session={sid} prefix={} > 表长 {}",
                    prefix.len(),
                    s.block_table.len()
                ),
            });
        }
        for &slot in prefix {
            if !crate::is_host_placeholder(slot) && slot as usize >= total {
                return Err(ModelError::EngineInvariant {
                    what: format!(
                        "commit_block_table_prefix: session={sid} 槽 {slot} 越界(共 {total} 槽)"
                    ),
                });
            }
        }
        s.block_table[..prefix.len()].copy_from_slice(prefix);
        Ok(())
    }

    /// **发布会话链到共享树**（sessions + rel 复合口）。
    /// 位置账与 token 账不齐 = 拒绝发布（返回 None），由调用方决定日志。
    pub fn publish_session_chain(
        &mut self,
        session: u64,
        tags: &[crate::BlockTag],
    ) -> Result<Option<crate::kv::CacheUpdate>> {
        let Some(s) = self.sessions.get(session) else {
            return Ok(None);
        };
        if s.positions.len() != s.tokens.len() {
            return Ok(None);
        }
        let up = self
            .rel
            .register_chain_owned_tagged(&s.tokens, &s.block_table, session, tags)?;
        Ok(Some(up))
    }

    /// **同会话前缀查询**（内容树 + session-local 快路一次算完）。
    ///
    /// 这是原 `with_session_rel_mtp` 闭包里“读会话 + 读/写两腿”的只读半边：
    /// 查询阶段不修改会话/块表，调用方拿到 [`SessionPrefixHit`] 后再决定
    /// 复用面（裁剪、懒回灌），最后经 [`Self::commit_session_prefix`] 一次性
    /// 落账。
    // 结构性豁免：查询参数就是 store 的只读接口面，拆结构体只会多一层装箱。
    #[allow(clippy::too_many_arguments)]
    pub fn session_prefix_hit(
        &mut self,
        sid: u64,
        prompt: &[u32],
        tags: &[crate::BlockTag],
        session_tags: &[crate::BlockTag],
        prompt_positions: &[[i32; 3]],
        positions_gap: bool,
        page: usize,
        turn_id: u64,
    ) -> Result<SessionPrefixHit> {
        let (tree_hit, tree_recall) = self
            .rel
            .match_prefix_tagged(prompt, tags)
            .map_err(ModelError::from)?;
        let s = self
            .sessions
            .get(sid)
            .ok_or_else(|| ModelError::EngineInvariant {
                what: format!("session_prefix_hit: 会话 {sid} 不在账"),
            })?;
        let positioned = s.local_chain || positions_gap;
        if !positioned {
            return Ok(SessionPrefixHit {
                hit: tree_hit,
                recall: tree_recall,
                positioned,
                common: 0,
            });
        }

        let common = s
            .tokens
            .iter()
            .zip(prompt.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let mut local = s.local_chain_hit(page, common);
        // turn 末 table 已释放，但 gapped 链的 block_hashes 仍保留：用
        // hashes + store 层账重建连续前缀；设备给真槽，宿主给 None。
        if local.is_none() && !s.block_hashes.is_empty() {
            let limit = s.block_hashes.len().min(common / page);
            let mut slots: Vec<Option<u32>> = Vec::new();
            for h in s.block_hashes.iter().take(limit) {
                match self.rel.carrier_of(*h) {
                    Ok(crate::Carrier::Device(slot)) => slots.push(Some(slot)),
                    Ok(crate::Carrier::Host) => slots.push(None),
                    _ => break,
                }
            }
            let blocks = slots.len();
            if blocks > 0 {
                local = Some(crate::ChainHit {
                    matched_blocks: blocks,
                    slots,
                    hashes: s.block_hashes[..blocks].to_vec(),
                });
                owl_shared::log_info!(
                    "kvmem",
                    "session-local 从 hashes 重建(设备前缀):session={:#x} turn={} blocks={}",
                    sid,
                    turn_id,
                    blocks
                );
            }
        }

        if let Some(h) = local.as_mut() {
            let full = h.matched_blocks;
            let mut usable = full;
            for i in 0..full {
                let lo = i * page;
                let hi = lo + page;
                let tag_ok = session_tags
                    .get(i)
                    .zip(tags.get(i))
                    .is_some_and(|(a, b)| a == b);
                let pos_ok = s
                    .positions
                    .get(lo..hi)
                    .zip(prompt_positions.get(lo..hi))
                    .is_some_and(|(a, b)| a == b);
                if !tag_ok || !pos_ok {
                    usable = i;
                    break;
                }
            }
            if usable == 0 {
                local = None;
            } else {
                if usable < full {
                    owl_shared::log_info!(
                        "img-evict",
                        "session-local 截断:session={:#x} turn={} full={} usable={} 块(page={} tok) ⇒ 从该块前复用",
                        sid,
                        turn_id,
                        full,
                        usable,
                        page
                    );
                }
                h.matched_blocks = usable;
                h.hashes.truncate(usable);
                h.slots.truncate(usable);
            }
        }

        match local {
            Some(hit) => {
                let blocks = hit.matched_blocks;
                let snap_tier = self
                    .rel
                    .state_locate(crate::SnapKey::at_boundary(hit.hashes[blocks - 1]));
                let kv_tier = if hit.slots.iter().any(|x| x.is_some()) {
                    Some(crate::Tier::Gpu)
                } else {
                    Some(crate::Tier::Host)
                };
                owl_shared::counter_add!("kvmem.session_local_hit", 1);
                owl_shared::counter_add!("kvmem.session_local_blocks", blocks as u64);
                Ok(SessionPrefixHit {
                    hit,
                    recall: crate::RecallHit {
                        kv_tier,
                        snap_tier,
                        blocks,
                    },
                    positioned,
                    common,
                })
            }
            None => {
                owl_shared::log_info!(
                    "img-evict",
                    "session-local 未用:session={:#x} turn={} chain={} bh={} table={} common={} blocks={} tree_m={}",
                    sid,
                    turn_id,
                    s.chain.blocks(),
                    s.block_hashes.len(),
                    s.block_table.len(),
                    common,
                    common / page,
                    tree_hit.matched_blocks
                );
                Ok(SessionPrefixHit {
                    hit: tree_hit,
                    recall: tree_recall,
                    positioned,
                    common,
                })
            }
        }
    }

    /// **前缀命中后的链落账**：对驻留块加引用，释放旧 target/MTP 表，
    /// 重开链并写入本次复用面。
    ///
    /// `chain` / `hashes` 必须与 `m` 同长；占位槽不参与引用账（回灌侧
    /// `alloc_slot + rebind` 会建立）。所有失败都在会话表被替换前上抛。
    pub fn commit_session_prefix(
        &mut self,
        sid: u64,
        m: usize,
        chain: &[u32],
        hashes: &[crate::ChainHash],
        tail: crate::ChainHash,
    ) -> Result<()> {
        if m == 0 || m > chain.len() || m > hashes.len() {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "commit_session_prefix 长度不一致：session={sid} m={m} table={} hashes={}",
                    chain.len(),
                    hashes.len()
                ),
            });
        }
        for &slot in &chain[..m] {
            if !crate::is_host_placeholder(slot) {
                self.rel.incref(slot)?;
            }
        }
        let (mut old_mtp, mut old_table) = {
            let s = self.sessions.session_mut(sid)?;
            (
                std::mem::take(&mut s.mtp_block_table),
                std::mem::take(&mut s.block_table),
            )
        };
        self.sessions.mtp_release_table(&mut old_mtp)?;
        self.rel.release_table(&mut old_table)?;
        let old = self.sessions.take(sid)?;
        let mut next = old.reopen_chain();
        next.chain.seed(m, tail);
        next.block_table = chain[..m].to_vec();
        next.block_hashes = hashes[..m].to_vec();
        self.sessions.put(next)
    }

    /// **leave-gap 删除后的会话重写**（唯一入口）。
    ///
    /// 与旧闭包语义逐项一致：先归还旧 MTP 表（失败则不改会话），再写
    /// token/位置/快照布局，最后摘下旧 target 表并交还块腿。
    pub fn commit_image_gap(&mut self, sid: u64, c: ImageGapCommit) -> Result<()> {
        let mut old_mtp = {
            let s = self.sessions.session_mut(sid)?;
            std::mem::take(&mut s.mtp_block_table)
        };
        self.sessions.mtp_release_table(&mut old_mtp)?;

        let mut old_table = {
            let s = self.sessions.session_mut(sid)?;
            s.block_hashes = c.block_hashes;
            s.tokens = c.tokens;
            s.prompt_boundary = c.prompt_boundary;
            s.set_img_spans(c.img_spans, c.pads);
            s.chain.seed(s.tokens.len() / c.page.max(1), c.tail_hash);
            s.set_positions(&c.positions)?;
            s.position_epoch = s.position_epoch.wrapping_add(1);
            s.msg_snaps = c.msg_snaps;
            s.msg_snap_roles = c.msg_snap_roles;
            s.msg_snap_keys = c.msg_snap_keys;
            s.tail_snap = c.tail_snap;
            s.tail_at = c.tail_at;
            let old = std::mem::take(&mut s.block_table);
            s.block_table = c.block_table;
            s.local_chain = true;
            old
        };
        self.rel.release_table(&mut old_table)?;
        Ok(())
    }

    /// **提交中断前缀账**（Abort/中途收口；只改历史账，不碰设备表）。
    ///
    /// `positions` 不足时清空位置账（与旧路径同语义）；图像段账由调用方
    /// 用 `img_evict::ledger_prefix` 算好后传入，Store 不再依赖图像模块。
    pub fn commit_written_prefix(&mut self, sid: u64, c: WrittenPrefixCommit<'_>) -> Result<()> {
        if c.written > c.prompt_ids.len() {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "commit_written_prefix: session={sid} written={} > prompt={}",
                    c.written,
                    c.prompt_ids.len()
                ),
            });
        }
        let s = self.sessions.session_mut(sid)?;
        s.tokens.clear();
        s.tokens.extend_from_slice(&c.prompt_ids[..c.written]);
        s.prompt_boundary = c.written;
        if c.positions.len() >= c.written {
            s.set_positions(&c.positions[..c.written])?;
        } else {
            owl_shared::log_warn!(
                "prefix",
                "中断落账:位置账 {} < prompt 前缀 {} ⇒ 位置账清空(session={sid:#x})",
                c.positions.len(),
                c.written
            );
            s.positions.clear();
        }
        s.set_img_spans(c.img_spans, c.img_pads);
        if c.last_snap.is_some() {
            s.tail_snap = c.last_snap;
            s.tail_at = c.last_snap_at;
        }
        s.msg_snaps = c.msg_snaps;
        s.msg_snap_roles = c.msg_snap_roles;
        s.msg_snap_keys = c.msg_snap_keys;
        Ok(())
    }

    /// **提交 turn 收口账**（tokens/位置/图像/快照布局一次落账）。
    pub fn commit_turn_ledger(&mut self, sid: u64, c: TurnLedgerCommit<'_>) -> Result<()> {
        let s = self.sessions.session_mut(sid)?;
        s.commit_turn(c.prompt_ids, c.out, c.positions)?;
        s.set_img_spans(c.img_spans, c.img_pads);
        if c.last_snap.is_some() {
            s.tail_snap = c.last_snap;
            s.tail_at = c.last_snap_at;
        }
        s.msg_snaps = c.msg_snaps;
        s.msg_snap_roles = c.msg_snap_roles;
        s.msg_snap_keys = c.msg_snap_keys;
        Ok(())
    }

    /// **提交会话位置账**（位置压实/测试；长度必须与 tokens 相等）。
    pub fn commit_session_positions(&mut self, sid: u64, positions: &[[i32; 3]]) -> Result<()> {
        self.sessions.session_mut(sid)?.set_positions(positions)
    }

    /// **推进会话链游标**（spec/prefill 边界唯一入口）。
    ///
    /// 同时维护 `block_hashes`：长度与游标对齐时追加，旧账超前时截断，
    /// 结构性不齐则清空并禁用 session-local 复用（响亮留痕）。
    pub fn advance_session_chain(
        &mut self,
        sid: u64,
        page: usize,
        seg: &[u32],
        full_blocks: usize,
        tags: &[crate::BlockTag],
    ) -> Result<ChainAdvance> {
        let s = self.sessions.session_mut(sid)?;
        let start = s.chain.blocks();
        let parent0 = s.chain.tail();
        let tail = s
            .chain
            .advance(page, seg, full_blocks, tags.get(start..).unwrap_or(&[]))
            .ok_or_else(|| ModelError::EngineInvariant {
                what: format!(
                    "链哈希游标推进失败:sid={sid} start={start} 目标 {full_blocks} 块                      seg={} tags={}",
                    seg.len(),
                    tags.len()
                ),
            })?;
        let mut per_block = Vec::with_capacity(full_blocks.saturating_sub(start));
        let mut parent = parent0;
        for b in start..full_blocks {
            let lo = (b - start) * page;
            parent = crate::kv::hash_block(
                parent,
                &seg[lo..lo + page],
                tags.get(b).copied().unwrap_or(0),
            );
            per_block.push((parent, b));
        }
        debug_assert_eq!(parent, tail, "逐块重放尾哈希须与 advance 一致(身份单源)");
        let mut hashes_ok = s.block_hashes.len() == start;
        if s.block_hashes.len() > start {
            s.block_hashes.truncate(start);
            hashes_ok = true;
        }
        if !hashes_ok {
            owl_shared::log_warn!(
                "snap",
                "block_hashes 长度 {} ≠ 链游标 {}（session={sid:#x}）⇒ 清空;本会话暂不做 session-local 复用",
                s.block_hashes.len(),
                start
            );
            s.block_hashes.clear();
        }
        if hashes_ok {
            s.block_hashes.extend(per_block.iter().map(|(h, _)| *h));
        }
        Ok(ChainAdvance {
            key: crate::SnapKey::at_boundary(tail),
            per_block,
            parent0,
        })
    }

    /// **用会话自己的 token 账 + 调用方给的块指纹做前缀命中**。
    pub fn match_session_prefix_tagged(
        &mut self,
        sid: u64,
        tags: &[crate::BlockTag],
    ) -> Result<(crate::ChainHit, crate::RecallHit)> {
        let s = self.sessions.get(sid).ok_or_else(|| {
            owl_iface::contract::ModelError::EngineInvariant {
                what: format!("match_session_prefix_tagged: 会话 {sid} 不在账"),
            }
        })?;
        self.rel
            .match_prefix_tagged(&s.tokens, tags)
            .map_err(Into::into)
    }

    /// **准入 dry-run**（store 唯一产地；engine 不拆 `rel`）。
    pub fn plan_admission(
        &self,
        turn: u64,
        floor: crate::TurnFloor,
        ctx_tokens: usize,
        reserved_slots: usize,
        alloc_slots: usize,
        protect: &crate::Protected,
    ) -> crate::AdmissionPlan {
        self.rel.plan_admission(
            turn,
            floor,
            ctx_tokens,
            reserved_slots,
            alloc_slots,
            protect,
        )
    }

    /// **准入提交**：只收 engine 实际完成的地板/槽数。
    pub fn commit_admission(
        &mut self,
        turn: u64,
        floor_bytes: usize,
        reserved_slots: usize,
        alloc_slots: usize,
    ) -> crate::StoreResult<crate::AdmissionApplied> {
        self.rel
            .commit_admission(turn, floor_bytes, reserved_slots, alloc_slots)
    }

    /// **turn 终局归还**（Grant + 准入账 + GDN 行一次收口）。
    pub fn finish_turn(&mut self, turn: u64) -> crate::StoreResult<crate::TurnRelease> {
        self.rel.finish_turn(turn)
    }

    /// **准入快照票**：为 active turn 预留一条快照槽（复合账口）。
    pub fn reserve_snap_for_turn(&mut self, turn: u64) -> Result<()> {
        let grant = self.rel.reserve_snap(turn)?;
        let bytes = self.rel.snap_file_bytes();
        self.rel.consume_capacity(grant.id, 1, bytes)?;
        Ok(())
    }

    /// **尾删会话账 + KV 树**（唯一入口）。
    ///
    /// `tail` = 删除前链尾身份；`drop_blocks` 由本函数按
    /// `tokens.len()/page − keep_tokens/page` 计算，调用方不再自己拼
    /// `prune_branch + truncate_prefix` 两套账。返回实际删掉的尾块数。
    /// `tail=None` 且确有尾块 = 结构错，响亮拒。
    pub fn truncate_session_tail(
        &mut self,
        sid: u64,
        keep_tokens: usize,
        page: usize,
        tail: Option<crate::ChainHash>,
    ) -> Result<usize> {
        let s = self.sessions.session(sid)?;
        if page == 0 || !keep_tokens.is_multiple_of(page) {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "truncate_session_tail: keep_tokens {keep_tokens} 非页对齐(page={page}, session={sid})"
                ),
            });
        }
        if keep_tokens > s.tokens.len() || keep_tokens > s.positions.len() {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "truncate_session_tail: keep_tokens {keep_tokens} 超出账 len(tokens)={} len(pos)={}（session={sid}）",
                    s.tokens.len(),
                    s.positions.len()
                ),
            });
        }
        let full_blocks = s.tokens.len() / page;
        let keep_blocks = keep_tokens / page;
        let want_drop = full_blocks.saturating_sub(keep_blocks);
        if want_drop == 0 {
            return Ok(0);
        }
        let tail = tail.ok_or_else(|| ModelError::EngineInvariant {
            what: format!(
                "truncate_session_tail: session={sid} 有 {want_drop} 个尾块但无 tail 身份"
            ),
        })?;
        let dropped = self.rel.prune_branch(tail, want_drop)?;
        if dropped == 0 {
            return Ok(0);
        }
        // **只按树实际丢掉的块截会话账**：prune 可能因共享引用少丢，
        // 会话账不能越过树先截（否则账/链错位）。
        let actual_keep =
            keep_tokens.saturating_add(want_drop.saturating_sub(dropped).saturating_mul(page));
        self.sessions
            .session_mut(sid)?
            .truncate_prefix(actual_keep, page)?;
        Ok(dropped)
    }

    /// **消费本 turn 的 Grant 增长会话块表**（sessions + rel 同屋借用）。
    /// 返回增长后的块表长度。
    pub fn ensure_for_len(
        &mut self,
        sid: u64,
        grant: crate::ReservationId,
        target: usize,
    ) -> Result<usize> {
        let s = self.sessions.session_mut(sid)?;
        self.rel.ensure_for_len(grant, &mut s.block_table, target)?;
        Ok(s.block_table.len())
    }

    /// **MTP 腿增长**（sessions + MTP 同屋借用）。
    pub fn ensure_mtp_for_len(&mut self, sid: u64, cover: usize) -> Result<Vec<u32>> {
        self.sessions.ensure_mtp_for_len(sid, cover)
    }

    /// **替换 MTP 块表**（ring 映射 / 线性档重建的唯一入口）。
    ///
    /// 先归还旧表并把旧表放回会话（失败路径不丢账），再写新表。
    pub fn commit_mtp_table(&mut self, sid: u64, table: Vec<u32>) -> Result<()> {
        self.sessions.commit_mtp_table(sid, table)
    }

    /// boot 构造(target 链门面 + MTP 链账房;几何随池)。前缀缓存
    /// 只挂 target 链(容量 = 池半);MTP 链无前缀缓存,非 mtp 模式
    /// 0 块 —— 误用 = 结构化报错(池耗尽语义)。
    ///
    /// `inputs`/`policy` = 准入预算与姿态(engine 在池/图落位后实测组装;
    /// 见 `EngineBuilder::run`)。装配失败 = **启动失败**(A5.1:没有数字不跑)。
    pub fn new(
        plan: BankPlan,
        inputs: crate::BudgetInputs,
        policy: crate::AdmissionPolicy,
        target_layout: PoolLayout,
        mtp_layout: Option<PoolLayout>,
        ledger: crate::SharedLedger,
    ) -> Result<Self> {
        // **缓存容量 = 整池**(2026-10-22 用户令:删 `prefix_cache_share`)。
        // 前缀缓存可以持有全部设备页 + 宿主槽;新请求进来时按
        // `KvStore::ensure_for_len` 逐出设备叶 → 宿主,宿主不够再走磁盘。
        let cache = if plan.paged && plan.prefix_cache {
            crate::CachePolicy::Share { permille: 1000 }
        } else {
            crate::CachePolicy::Off
        };
        let mut rel = Rel::open_world(
            inputs,
            policy,
            LegConfig {
                slots: plan.nb,
                block_tokens: plan.page,
                block_bytes: plan.block_bytes,
                cache,
                host_bytes: plan.host_bytes,
                class: BlockClass::KvPage,
                label: "target",
            },
            ledger,
            plan.world.max(1),
        )?;
        rel.attach_pool(target_layout)?;
        let mtp_ring = plan.mtp_ring;
        let mut leg_mtp = BlockLeg::open(LegConfig {
            slots: if plan.mtp && !mtp_ring { plan.nb } else { 0 },
            block_tokens: plan.page,
            block_bytes: if plan.mtp && !mtp_ring {
                plan.mtp_block_bytes
            } else {
                1
            },
            cache: crate::CachePolicy::Off,
            host_bytes: 0,
            class: BlockClass::KvPage,
            label: "mtp",
        })?;
        if !mtp_ring {
            if let Some(l) = mtp_layout {
                leg_mtp.attach_pool(l)?;
            }
        }
        Ok(Self {
            sessions: SessionStore::new(MtpStore::new(leg_mtp, mtp_ring)),
            rel,
        })
    }

    // （块腿的复合口做成**自由函数**:借用只落在 `&mut KvStore` 那一个字段上
    //   —— 调用点多处仍持 `&mut AgentSession`(会话表另行借出),方法口会整借
    //   bank 而冲突;自由函数与"字段不相交"的借用形状对齐。）

    /// 取或建(S2b 后**无逐出**):会话不再占 GDN 行 ⇒ 没有"格耗尽"这条路。
    /// 历史资源的回收由**缓存面 LRU + 宿主预算**负责(§2.3 目标形态);
    /// 会话表本身只存元数据(µs 级)。
    pub fn get_or_create(&mut self, id: Option<u64>) -> Result<u64> {
        self.sessions.get_or_create(id).map(|(id, _)| id)
    }

    /// 显式关会话(客户端声明不再续;账本清票,双链归还账房 ——
    /// 与 evict/burn 三路径同构;2026-10-15 结案拆分时挂的 FIXME:
    /// 原只还 target 链漏 MTP 页,mtp 模式下显式 close = 页池泄漏)。
    pub fn close(&mut self, id: u64) -> Result<()> {
        self.release_session_chains(id)?;
        self.sessions.close(id)?;
        // **快照归属随会话一起收口**：否则 LRU 淘汰/临时会话烧毁后，
        // 快照仍记在已不存在的 session 名下（id 复用时会串到新会话）。
        self.detach_session_snaps(id);
        Ok(())
    }

    /// 会话关闭后的快照归属释放（幂等；无快照 = 0）。
    fn detach_session_snaps(&mut self, id: u64) {
        let detached = self.rel.detach_session_snaps(id);
        if detached > 0 {
            owl_shared::metrics::with_metrics_store(|m| {
                m.counter_add("snap.session.detached", detached as u64, file!(), line!());
            });
        }
    }

    /// 单会话双链归还(target 链 + MTP 链;逐出/关闭/烧毁共用的
    /// 复合操作 —— 链归还必须与账本操作同屋,防单边清理)。
    /// 归还失败(槽引用账不平)**不许静默**:记 warn 再抛(律 #1)。
    pub fn release_session_chains(&mut self, id: u64) -> Result<()> {
        // 先摘表(借用随块结束),再归还 —— 归还口是 self 的方法(账房自肃)
        let mut table = Vec::new();
        let mut mtp_table = Vec::new();
        if let Some(s) = self.sessions.get_mut(id) {
            table = std::mem::take(&mut s.block_table);
            mtp_table = std::mem::take(&mut s.mtp_block_table);
        }
        // **两条链都尝试**：target 失败不许截断 MTP 归还；失败时把未动的表
        // 放回会话，保证下次 close/burn 还能重试（release_table 已做全量校验，
        // 失败时表内容不变）。
        let target = self.rel.release_table(&mut table).map_err(ModelError::from);
        if target.is_err() {
            if let Some(s) = self.sessions.get_mut(id) {
                s.block_table = table;
            }
        }
        let mtp = self.release_mtp_table(&mut mtp_table);
        if mtp.is_err() {
            if let Some(s) = self.sessions.get_mut(id) {
                s.mtp_block_table = mtp_table;
            }
        }
        match (target, mtp) {
            (Ok(()), Ok(())) => Ok(()),
            (Err(e), Ok(())) | (Ok(()), Err(e)) => Err(e),
            (Err(a), Err(b)) => Err(ModelError::EngineInvariant {
                what: format!("双链归还均失败: target={a}; mtp={b}"),
            }),
        }
    }

    /// **段边界池账同步**（S3b §23.2；2026-11-15 自 engine 下沉）。
    ///
    /// 真源 = 块腿报告的设备驻留字节 + 活跃 turn 的块表（按槽号去重）。
    /// 恒等式：`reserved(唯一活跃实占) + session_held + cache = 池实占`。
    /// 共享前缀出现在多个 turn 的块表里时，保留面只计一次。
    ///
    /// `active` = `(turn, session)` 列表；store 直接读自己的会话账，不再由
    /// 引擎在外部拼 slots（session 感知落在同屋）。
    pub fn sync_pool_account(&mut self, active: &[(u64, u64)]) -> Result<()> {
        let block_bytes = self.rel.slot_bytes();
        let occupied = self.rel.occupied_bytes();
        let movable = self.rel.movable_bytes();

        // **先全量预检，再写账**：缺会话/缺 turn/槽宽漂移必须在任何
        // `set_*` 之前拒绝，否则前面的 turn 已改、后面的没改，准入账半态。
        if block_bytes == 0 {
            return Err(ModelError::EngineInvariant {
                what: "sync_pool_account: block_bytes = 0".into(),
            });
        }
        let known_width = self.rel.admission().slot_bytes();
        if known_width != 0 && known_width != block_bytes {
            return Err(ModelError::EngineInvariant {
                what: format!("sync_pool_account: 槽宽漂移 {known_width} ≠ {block_bytes}"),
            });
        }
        let mut per_turn: Vec<(u64, Vec<u32>)> = Vec::with_capacity(active.len());
        for (turn, session) in active {
            let s = self
                .sessions
                .get(*session)
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: format!("sync_pool_account: 活跃 turn {turn} 的会话 {session} 不在账"),
                })?;
            if !self.rel.admission().has_active(*turn) {
                return Err(ModelError::EngineInvariant {
                    what: format!("sync_pool_account: 活跃 turn {turn} 不在准入账"),
                });
            }
            let slots: Vec<u32> = s
                .block_table
                .iter()
                .copied()
                .filter(|b| !crate::is_host_placeholder(*b))
                .collect();
            per_turn.push((*turn, slots));
        }

        for (turn, slots) in &per_turn {
            self.rel
                .admission_mut()
                .set_active_slots(*turn, slots.iter().copied(), block_bytes)?;
        }
        self.rel.admission_mut().set_cache_bytes(movable);
        let held = self.rel.admission().reserved_bytes();
        let accounted = movable.saturating_add(held);
        if accounted > occupied {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "sync_pool_account: 账不闭合 occupied={occupied} < movable={movable} + held={held}"
                ),
            });
        }
        self.rel
            .admission_mut()
            .set_session_held(occupied - accounted);
        Ok(())
    }

    /// **turn 末释放设备表**（2026-11-15 自 engine 下沉）。
    ///
    /// 表出账归还（引用减一）；**历史 `tokens` 保留**，turn 执行态的
    /// 驻留前缀由 `ActiveTurn.cached_start` 持有。不在 turn 之间保留任何
    /// `block_table`；所有块回到 store 缓存面，下一轮按内容命中。
    pub fn release_turn_table(&mut self, session_id: u64) -> Result<()> {
        let mut table = Vec::new();
        if let Some(s) = self.sessions.get_mut(session_id) {
            table = std::mem::take(&mut s.block_table);
            // `block_hashes` 保留到下一次复用：它是 session-local
            // 前缀命中的加速账，不持有设备槽，也不参与准入保护面。
            s.chain.reset();
            s.local_chain = false;
        }
        self.rel.release_table(&mut table)?;
        Ok(())
    }

    // **会话表软上限已退休**（2026-11-16 用户裁决：会话数不设上限 ——
    // 常驻成本 = 元数据 + 可驱逐资产，上限由池 + host/disk 预算 + 淘汰机制给；
    // 硬约束只有"同时推进" = `store.gdn.gdn_slots`）。原 `enforce_session_cap` 删除。

    /// MTP 链归还:线性档走块腿;ring 档只清表(页池固定,不归槽)。
    fn release_mtp_table(&mut self, table: &mut Vec<u32>) -> Result<()> {
        self.sessions.mtp_release_table(table)?;
        Ok(())
    }

    /// **会话重建前置**（`plan_fresh` / 位置压实共用）：双链归还 + 账本
    /// rebase。复合操作必须与 bank 同屋 —— engine 不再自己拆 `sessions`
    /// 与 `leg_mtp` 后逐项归还（拆开就是单边泄漏的入口）。
    ///
    /// 归还失败时 `release_session_chains` 会把未归还的表放回会话，
    /// 本函数不 rebase、原样上抛；下一次 close/重建仍可重试。
    pub fn reset_session_for_rebuild(&mut self, id: u64) -> Result<()> {
        self.release_session_chains(id)?;
        let old = self.sessions.take(id)?;
        self.sessions.put(old.rebase())?;
        // 旧 KV 链已归零 ⇒ 旧 GDN 快照不能继续挂在本会话名下（否则新一轮
        // 会带着旧边界的“孤儿快照”进入布局）。内容不在这里删，降级为
        // 无主 History 由 GDN 自己的策略回收。
        self.detach_session_snaps(id);
        Ok(())
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod bank_tests;
