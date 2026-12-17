//! **草稿族的共享纯数据**（M1；施工单见 `roadmap.local/2026-12-14-*分道-设计.md` §3）。
//!
//! 本文件**只放无族语义的类型**：本轮事实（[`RoundSpec`]）、族的计划
//! （[`DraftPlan`]）、草的产出（[`DraftOut`]）、接受账（[`AcceptOut`]），
//! 以及 KV 步表的纯算术（[`KvStepRows`]）。
//!
//! ⚠️ 这里**不许**出现任何族的专有概念（环窗口 / 选择器 / 链步 / 压缩组…）：
//! 族专的东西一律留在 `draft/<族>/` 里。判据 = 施工单 §5 的机检（本文件 0 命中）。

use owl_iface::contract::{Bytes, ModelError};

use crate::Result;

/// **草稿的相位**：首轮（turn 内还没有 verify 产物）vs 轮末（吃本轮 verify 块）。
///
/// 两者的**种子来源**不同（首轮 = prefill 尾巴的 `h`；轮末 = verify 图输出槽），
/// 所以族内要分开走；但共享层只把它当数据带过去。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum DraftPhase {
    /// 首轮：还没有 verify 产物。
    First,
    /// 轮末：本轮 verify 块（`[d1..dm, bonus]`）已在手。
    Round,
}

/// **本轮事实**（共享层已定；族内 `plan()` 只读，不改）。
pub(crate) struct RoundSpec<'a> {
    /// 本轮 target 的输入 token（轮末 = bonus；首轮 = 当步 token）。
    pub(crate) token: u32,
    /// target 位置（= 本轮 verify 块第 0 行的位置）。
    pub(crate) pos: usize,
    /// 草稿文本坐标（影子序列的紧凑位置；族不用时忽略）。
    #[allow(dead_code)]
    pub(crate) draft_pos: usize,
    /// 本轮 depth（= verify 块行数 − 1 = 最多要几条草稿）。
    pub(crate) depth: usize,
    /// 本轮 verify 块 `[ids[0..=m], bonus]`（首轮为空：还没有 verify 产物）。
    pub(crate) block: &'a [u32],
    /// 本轮 verify 的 `hidden` 根块（27B MTP 的 eager 轮末要吃它的行 0..m；
    /// 其余族不用）。`None` = 本轮还没有 verify 产物。
    pub(crate) hidden: Option<&'a Bytes>,
    /// 本轮是**多路合批轮**（taps/行组由批路径预先 stage；族的两段式发射
    /// 不再自己搬 tap）。
    pub(crate) batch: bool,
}

impl<'a> RoundSpec<'a> {
    /// 首轮：没有 verify 块。
    pub(crate) fn first(token: u32, pos: usize, draft_pos: usize, depth: usize) -> Self {
        Self {
            token,
            pos,
            draft_pos,
            depth,
            block: &[],
            hidden: None,
            batch: false,
        }
    }

    /// 轮末：带本轮 verify 块（`toks` = `[d1..dm, bonus]`）。
    pub(crate) fn round(
        token: u32,
        pos: usize,
        draft_pos: usize,
        depth: usize,
        block: &'a [u32],
    ) -> Self {
        Self {
            token,
            pos,
            draft_pos,
            depth,
            block,
            hidden: None,
            batch: false,
        }
    }

    /// 带本轮 verify 的 `hidden` 根块（只有需要它的族调用）。
    pub(crate) fn with_hidden(mut self, hidden: &'a Bytes) -> Self {
        self.hidden = Some(hidden);
        self
    }

    /// 标记本轮是合批轮（taps/行组由批路径预先 stage）。
    pub(crate) fn with_batch(mut self, batch: bool) -> Self {
        self.batch = batch;
        self
    }
}

/// **族的计划**：要几条草稿、草稿步几行、走哪个相位。
///
/// 语义边界（M1 现状，M4 收口）：
/// * `depth` / `rows` 描述**草稿侧**要跑的行数（首轮 = 1，轮末 = 块宽 `m+1`）；
/// * **verify 块的行数仍由共享层持有**（`SpecPrepared`）—— 它要等 `SpecRt`
///   拆分（M4）之后才会跟着 `DraftPlan` 走。
#[derive(Clone, Debug)]
pub(crate) struct DraftPlan {
    pub(crate) phase: DraftPhase,
    /// 本轮最多要几条草稿（= 本轮 depth）。
    pub(crate) depth: usize,
    /// 草稿步要跑的行数（首轮 = 1；轮末 = `block.len()`）。
    ///
    /// M1 的消费点还从 `block.len()` / verify 图槽自取行数（纯搬家的原样）；
    /// M4 收口后verify 块行数也从这里取。
    #[allow(dead_code)]
    pub(crate) rows: usize,
    /// 本轮 anchor token（首轮 = 当步 token；轮末 = bonus = `block.last()`）。
    pub(crate) anchor: u32,
    /// target 位置（= 本轮 verify 块第 0 行的位置）。
    pub(crate) pos: usize,
    /// 轮末的 verify 块（首轮为空）。
    pub(crate) block: Vec<u32>,
}

impl DraftPlan {
    /// 轮末的 `m`（= 接受块宽 − 1；首轮没有意义）。
    pub(crate) fn block_m(&self) -> Result<usize> {
        let n = self.block.len();
        if n == 0 {
            return Err(ModelError::EngineInvariant {
                what: "DraftPlan: 轮末档的 verify 块为空".into(),
            });
        }
        Ok(n - 1)
    }
}

/// **草稿产出**：本轮草出来的草稿 token（长度 = `depth`，链步跳过处补哨兵）。
pub(crate) struct DraftOut {
    pub(crate) tokens: Vec<u32>,
}

/// **接受账**（`on_accept` 的入参；M1 只有 Qwen4-MTP 在用，且它是空实现）。
///
/// 现在只带两个标量就够：族自己的收尾（环滚动 / KV 物化 / 索引器 encode）
/// 需要的会话坐标由族自己从引擎取。M3/M4 迁第二、三族时如需要更多字段再长。
#[allow(dead_code)]
pub(crate) struct AcceptOut {
    /// 本轮接受了几条草稿（`m`）。
    pub(crate) accepted: usize,
    /// 本轮 verify 块实际算了几行（= `m + 1`，预算尽的尾轮会小于 `depth+1`）。
    pub(crate) rows: usize,
}

/// **一行草稿步的 KV 步表**（纯数据 + 纯算术；无族语义）。
///
/// 行号 = **token 自己的位置**：第 i 行写 `slots[i]` 槽、可见长度 `lens[i]`、
/// RoPE 位置 `pos[i]`。三个数组都是 F32 承载（解释器的槽/长/位约定）。
pub(crate) struct KvStepRows {
    /// 行 → 物理槽号
    pub(crate) slots: Vec<f32>,
    /// 行 → 可见长度（含本行 = `pos + 1`）
    pub(crate) lens: Vec<f32>,
    /// 行 → RoPE 位置
    pub(crate) pos: Vec<f32>,
}

impl KvStepRows {
    /// 由页链 `bt`（下标 = 逻辑页号）与每页行数 `page` 生成 `[base, base+t)` 的步表。
    pub(crate) fn build(bt: &[u32], page: usize, base: usize, t: usize) -> Result<Self> {
        if page == 0 {
            return Err(ModelError::EngineInvariant {
                what: "KvStepRows: page = 0".into(),
            });
        }
        let slot_at = |p: usize| -> Result<f32> {
            let pg = *bt
                .get(p / page)
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: format!("KvStepRows: 页链 {} 页 < 位置 {p}", bt.len()),
                })?;
            Ok((pg * page as u32 + (p % page) as u32) as f32)
        };
        let mut slots = Vec::with_capacity(t);
        let mut lens = Vec::with_capacity(t);
        let mut pos = Vec::with_capacity(t);
        for i in 0..t {
            slots.push(slot_at(base + i)?);
            lens.push((base + i + 1) as f32);
            pos.push((base + i) as f32);
        }
        Ok(Self { slots, lens, pos })
    }
}

/// **两段式 propose 的族内现场**（不透明句柄：骨架只负责"在发射与收割之间插入
/// fold/emit 的 host 工作"，不解释内容）。
///
/// 为什么需要它：DFlash2 的 propose 图有 ~3 ms GPU 工作，而 ⑥ 的 fold/快照在
/// host 侧也要 1~2 ms —— 两者无数据依赖（propose 写草稿池、fold 写主池），
/// 所以"先发图、做完 host 活再收割"是实测收益（`spec.propose.harvest` 1.84 ms/轮）。
/// 这条两段式是**族的实现细节**：MTP 两族一段式（`launch` 返回 `None`）。
pub(crate) struct DraftPending(Box<dyn std::any::Any + Send>);

impl DraftPending {
    pub(crate) fn new<T: std::any::Any + Send>(v: T) -> Self {
        Self(Box::new(v))
    }

    /// 取回族自己的现场（**响亮拒**：类型不符 = 接口误用，不是"就当没有"）。
    pub(crate) fn downcast<T: std::any::Any + Send>(self) -> Result<T> {
        self.0
            .downcast::<T>()
            .map(|b| *b)
            .map_err(|_| ModelError::EngineInvariant {
                what: "DraftPending: 现场的族类型与收割方不符（launch/harvest 不同源）".into(),
            })
    }
}
