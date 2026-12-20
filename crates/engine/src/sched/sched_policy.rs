//! **调度政策**：准入与相位 —— **两个互不耦合的状态机**（纯数据/纯函数）。
//!
//! # 为什么单独成文件
//!
//! 准入（"谁能进"）与相位（"这一拍谁跑"）是**两件事**，混在 `schedule()` 里会互相
//! 污染判据（历史教训：三套"谁该走"的判据，见 store 设计卷 §30）。本模块：
//!
//! - **零 I/O、零设备、零引擎类型**（只 `use std`）—— 单测不需要卡；
//! - **事实全部由外部注入**：每次调用把 `StoreFacts`（store 的池/层账）与
//!   `&[TurnFacts]`（引擎的活跃/队首事实）传进来；本模块**不查**任何全局/单例；
//! - **状态机只记自己的账**（会话守卫、退避时刻、时间片游标），不碰会话/KV/GDN。
//!   内存是否够由 store 的 `plan_admission` 判；本模块不再算第二套容量。
//!
//! # 两个状态机
//!
//! ```text
//! ┌─────────────── Admission（准入）───────────────┐   ┌────────── PhaseSched（相位）──────────┐
//! │ 输入: StoreFacts + 队首/活跃 TurnFacts           │   │ 输入: &[TurnFacts]（相位/欠账）        │
//! │ 状态: 无（会话守卫/退避/页账都在 store）         │   │ 状态: rr 游标 / 距上一片 prefill 的拍数 │
//! │ 输出: 容量快照；门控判决由 store 给               │   │ 输出: Plan{kind, turn}                 │
//! │ 律: A1..A4（见下）                               │   │ 律: P1..P4（见下）                     │
//! └──────────────────────────────────────────────────┘   └────────────────────────────────────────┘
//! ```
//!
//! 两者的唯一共同输入是 `TurnFacts` 的**只读快照**；**没有共享可变状态**。
//!
//! # 不变式
//!
//! ## 准入（门控已下沉 store）
//! - **A1 单一放行口**：引擎先问 store 的准入门控（`admission_gate_check`：
//!   槽位/同会话/退避），再问 store `plan_admission`（完整预算/腾位）；两边都
//!   `Admit` 才启动。其它路径不得自行判定"容量够"。
//! - **A2 内存口径归 store**：租约/地板/腾位计划由 `plan_admission` /
//!   `ReservationLedger` 持有；本模块只读 `StoreFacts.in_flight_turns`，
//!   不再算第二套 `need_pages`。
//! - **A3 在跑者不受新人影响**：预留账满 ⇒ 新人 `Hold`/`Reject`，**绝不**驱逐/收缩
//!   已在跑的 turn（"实质性进展"底线）。
//! - **A4 拒绝可行动**：必带 `Reason`（内存/槽位/会话/排队超时）+ `retry_after_ms`。
//!
//! ## 相位（PhaseSched）
//! - **P1 在位者 ITL 上界**：每 [`SLICE_EVERY`] 拍 decode 之后**至多**插一片
//!   prefill；由此 `ITL_A ≤ solo_ITL + slice_ms / (SLICE_EVERY + 1)`（可写成门）。
//!   节奏是**内核常数**（2026-11-16 用户裁决）；操作员没有旋钮。
//! - **P2 一片一个 turn**：prefill 片 = **引擎的正常一步**（`prefill_chunk` ∩
//!   剩余，含块长/页对齐规则），一次只喂一个；片长**不在本模块**（一处口径）。
//! - **P3 批优先**：全活跃都在 gen 且批位够 ⇒ `BatchDecode`（权重摊薄）；
//!   相位混合 ⇒ 单动作（批门要求同相位，不许硬拼）；
//! - **P4 公平**：prefill 新 owner 按 **SJF-remaining + cache-hit + aging**
//!   （非抢占；owner 跑完 prefill 才换人）；gen 挑 round-robin。
//!
//! # 与引擎的接线（2026-11-18 现行）
//!
//! ```text
//! schedule:
//!   store.admission_gate_check(...)             // 先判槽位/会话/退避
//!   store.plan_admission(floor, ctx, ...)       // 再纯 dry-run，判完整预算/腾位
//!     ├ Admit    -> store.commit_admission(实际值) -> start
//!     ├ EvictThen-> engine 执行 plan_need/swap -> 重新 plan
//!     └ Queue/Reject -> 留队/出队 + 事件
//! 每拍执行:
//!   match phase.next(&actives, batch_ok, Instant::now()) { Some(Plan{..}) => 发对应 StepAction, None => Idle }
//! ```

// ===========================================================================
// §2 外部注入的事实（只读快照）
// ===========================================================================

/// 一条 turn 的只读事实（队首或活跃；引擎注入）
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TurnFacts {
    pub turn: u64,
    pub session: u64,
    /// prompt token 数（已 tokenize）
    pub prompt_tokens: usize,
    /// **已驻留会话前缀**（`cached_hit`；0 = 无复用）。
    ///
    /// 准入/封顶必须把这段当作"已在池里"而不是再要一份：
    /// 旧算式把 `session_held` 与全量 ctx 地板相加，128k 会话每轮都被
    /// 双算，最终把 `max_new` 压到 0 并拒掉明明放得下的请求
    /// （2026-11-13 真机 turn5：ctx 133597 + 已驻留 131904 ⇒ 4175+4122 > 8192）。
    pub cached_tokens: usize,
    /// 本 turn 生成预算（含预算收缩前的请求值）
    pub max_new: usize,
    /// 已喂入的 prompt token 数（prefill 进度；= prompt_tokens 即进 gen）
    pub fed: usize,
    /// 已产出 token 数（gen 进度）
    pub out_len: usize,
    pub phase: PhaseSz,
    /// 投机档（depth > 0）—— 批门要求无投机
    pub spec: bool,
}

/// 相位（**事实**，不是决策）
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhaseSz {
    /// `fed < prompt_tokens`
    Prefill,
    /// `fed == prompt_tokens`，正常 decode
    Gen,
    /// 投机轮（verify/spec）
    Spec,
}

impl TurnFacts {
    /// 距 prompt 灌完还差多少 token（0 = 已进 gen）
    pub fn prefill_left(&self) -> usize {
        self.prompt_tokens.saturating_sub(self.fed)
    }
}

// ===========================================================================
// §4 相位状态机（PhaseSched）
// ===========================================================================

/// **时间片节奏（内核常数）**：每 `SLICE_EVERY` 拍 decode 之后**至多**插一片
/// prefill（= 在位者 ITL 上界的实现）；慢 decode 由 [`PREFILL_INTERVAL_MS`]
/// 再兜底提前。
///
/// 2026-11-29 C2 复测（单 3090 Ti / 2.6k 新请求 / 片长 256）：
/// - 2 拍：A while-B **24.6 t/s**、during p50 **152.6ms**、B TTFT 2.28s；
/// - 4 拍：A while-B **55.9–61.3 t/s**、during p50 **32.1–32.8ms**、
///   B TTFT **2.65–2.73s**（一次外部负载下 3.8s）。
///   ⇒ 短 prefill 选 4 拍：A 的典型间隔回到 solo 水平，B TTFT 只涨 ~0.4s；
///   片长仍由 [`PREFILL_SLICE_TOKENS`] 限。
///
/// **长 prefill 改用 2 拍**（`remaining > PREFILL_LONG_REMAINING`）：8.8k
/// prompt 若也走 4 拍，B TTFT 会被 decode 配额拉到 20s 级；长请求的片数多，
/// 每片少给 2 拍 decode 换 TTFT，短请求仍享受 4 拍平滑。
pub const SLICE_EVERY: usize = 4;
/// 长 prefill（剩余 > [`PREFILL_LONG_REMAINING`]）的 decode 拍数。
pub const SLICE_EVERY_LONG: usize = 2;
/// 短/长 prefill 的分界（token；剩余大于它走 [`SLICE_EVERY_LONG`]）。
pub const PREFILL_LONG_REMAINING: usize = 4096;

/// **时间预算兜底（ms）**：自上一片 prefill **完成**起，若在位 decode 的拍数还没到
/// [`SLICE_EVERY`]，但墙钟已经过去这么久，就提前插下一片。
///
/// 为什么需要它：`SLICE_EVERY` 是“拍数”，同样的 4 拍在 AL 高时可能是
/// 120ms，在降级/长 ctx 时可能是 300ms。只按拍数会让第二个请求的 TTFT
/// 被第一个请求的 decode 速度拖长（实测同一 C2 配方 B 墙钟 2.6–4.0s）。
/// 时间兜底把上界重新钉到墙钟：快 decode 仍走 4 拍（不抢在位者），
/// 慢 decode 提前插片（第二个请求的 TTFT 不随 AL 漂移）。
///
/// 这是引擎常数：100ms 由 prefill 片本身 ~120–146ms + 一拍 decode
/// 的 C2 余量反推；不是操作员旋钮。
pub const PREFILL_INTERVAL_MS: u64 = 100;

/// **缓存命中/同会话追问的 prefill 优先级加成**（2026-11-28 用户裁决）：
/// 追问的 prefill 通常极短（prefix cache），先跑完先 decode 对交互体验最好。
/// 只影响 **选新 owner** 的排序，不抢占当前 owner（避免 prefill 串台）。
pub const PREFILL_CACHE_PRIORITY: u32 = 2;

/// **aging 粒度**：一个 pending prefill 每等 `PREFILL_AGING_SLICES` 次
/// prefill 决策，有效优先级 +1（防持续短请求把长 prompt 饿死）。
pub const PREFILL_AGING_SLICES: u32 = 4;

/// aging 上限（避免无限插队；达到后仍按剩余长度排序）。
pub const PREFILL_AGING_MAX: u32 = 4;

/// **有 gen 在跑时的 prefill 片长上限**（2026-11-28 用户裁决 C2）。
///
/// 没有 gen 时 prefill 用满 `prefill_chunk`（TTFT 优先）；
/// 有 gen 时每片 ≤ 此值。2026-11-29 实测（单 3090 / 2.6k）：256 tok 片
/// **120–146ms**、128 tok 片 **64ms**；128 片数翻倍 ⇒ B TTFT 2.7→5.1s，
/// 192 也更差（总 decode 配额随片数增加）⇒ **256 是折中点**。
/// 引擎常数（不设旋钮）：操作员既算不出也不该算 —— 与 `SLICE_EVERY` 同律。
pub const PREFILL_SLICE_TOKENS: usize = 256;

/// 本拍 prefill 的**块长上限**：有 gen 时 `min(prefill_chunk, PREFILL_SLICE_TOKENS)`，
/// 无 gen 时用满 `prefill_chunk`。调度器把它交给 `prefill_step_chunk_msg`。
pub fn prefill_cap(prefill_chunk: usize, has_gen: bool) -> usize {
    let chunk = prefill_chunk.max(1);
    if has_gen {
        chunk.min(PREFILL_SLICE_TOKENS)
    } else {
        chunk
    }
}

/// 本拍动作（**只表达"谁/什么相位"**；片长/设备派生量留给引擎）
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// 灌一片 prefill（片长 = 引擎的正常一步：`prefill_chunk` ∩ 剩余）
    Prefill,
    /// 单行 decode
    Decode,
    /// 多行 decode（批；`batch_ok` 由引擎按硬件/投机/选择层事实注入）
    BatchDecode,
}

/// 本拍计划
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub kind: Kind,
    /// 目标 turn（BatchDecode = 0，表示"全部可批的 gen 行"）
    pub turn: u64,
}

/// 相位状态机
#[derive(Debug, Default)]
pub struct PhaseSched {
    /// 距上一片 prefill 的 decode 拍数（P1）
    decodes_since_slice: usize,
    /// gen 相位 round-robin 游标（P4）
    rr: usize,
    /// 上一拍挑中的 turn（同优先级时轮转用；0 = 无）
    last: u64,
    /// **prefill 独占 owner**（并发档）：一个 turn 的 prefill 从首片到末片
    /// 连续跑完，才允许另一个 pending turn 开始 prefill。
    ///
    /// 为什么不是"逐片轮转/抢占"：多个 prefill 共用一个 session 图的输入槽 /
    /// FI 表 / 末块 logits 面；逐片交替会让两个 turn 的 prefill 状态串台
    /// （实测：同 prompt 两路 greedy 首 token 后即分叉，AL 3.23→2.1）。
    /// decode 仍可并发；只有 prefill 串行化，单 turn 路径零变化。
    /// **新 owner** 按 SJF-remaining + cache-hit + aging 选；高优先级不抢占。
    prefill_owner: Option<u64>,
    /// **pending prefill 的等待计数**（key = turn id；每次 prefill 决策给
    /// 未选中的 pending +1、选中的清零）。aging 用；不跨 turn 生命周期。
    prefill_wait: std::collections::HashMap<u64, u32>,
    /// 上一片 prefill **完成**的墙钟时刻（时间预算兜底；`None` = 当前没有
    /// prefill 欠账）。只由本机读写，decision 仍是“谁跑/何时插片”。
    last_prefill_at: Option<std::time::Instant>,
    /// 上一拍发出的 prefill 是否尚未在下一拍确认完成。prefill 的墙钟必须
    /// 从**执行完**起算，不能从发出决策时起算（否则 prefill 自身 ~140ms
    /// 会让下一拍立即再次命中时间预算 ⇒ 连续 prefill 饿死 decode）。
    prefill_in_flight: bool,
}

impl PhaseSched {
    pub fn new() -> Self {
        Self::default()
    }

    /// **本拍计划**（纯函数 + 两个游标；`batch_ok` = 引擎的批门外因，
    /// 如 TP/选择层/投机/带图 turn —— 本模块不判断这些，只接受一个布尔）。
    ///
    /// **片长不在这里**：prefill 片 = 引擎的正常一步（`prefill_chunk` ∩ 剩余，
    /// 含块长/页对齐规则）。本机只决定**谁跑**与**何时插片** —— 一处口径。
    pub fn next(
        &mut self,
        actives: &[TurnFacts],
        batch_ok: bool,
        now: std::time::Instant,
    ) -> Option<Plan> {
        if actives.is_empty() {
            self.prefill_owner = None;
            self.prefill_wait.clear();
            self.last_prefill_at = None;
            self.prefill_in_flight = false;
            return None;
        }
        // 上一拍是 prefill：本拍才拿到它的完成时刻（prefill 自身耗时不
        // 计入 decode 配额，否则会连续插片把在位者冻住）。
        if self.prefill_in_flight {
            self.last_prefill_at = Some(now);
            self.prefill_in_flight = false;
        }
        // 相位分类
        let gen: Vec<&TurnFacts> = actives
            .iter()
            .filter(|t| t.phase != PhaseSz::Prefill)
            .collect();
        let pending: Vec<&TurnFacts> = actives
            .iter()
            .filter(|t| t.phase == PhaseSz::Prefill)
            .collect();
        if pending.is_empty() {
            self.prefill_owner = None;
            self.prefill_wait.clear();
            self.last_prefill_at = None;
            self.prefill_in_flight = false;
        }

        // P3:全 gen ⇒ 批（批本身就是"人人前进"，不受时间片约束）。
        // 行数（min(活跃, max_batch)）由引擎按自己的几何闸——本机只说"该批"。
        if pending.is_empty() {
            if gen.len() >= 2 && batch_ok {
                self.decodes_since_slice = self.decodes_since_slice.saturating_add(1);
                self.last = 0;
                return Some(Plan {
                    kind: Kind::BatchDecode,
                    turn: 0,
                });
            }
            let tid = self.pick_gen(&gen);
            self.decodes_since_slice = self.decodes_since_slice.saturating_add(1);
            self.last = tid;
            return Some(Plan {
                kind: Kind::Decode,
                turn: tid,
            });
        }

        // 有 prefill 欠账：没有 gen 可跑 ⇒ prefill **独占**（不切片）。
        // 判据：切片只为"保护在位者"；没有在位者时切片只会白拉长自己的 TTFT
        // （真机实测 106→638ms，2026-10-20）。
        if gen.is_empty() {
            let t = self.pick_prefill_owned(&pending);
            self.decodes_since_slice = 0;
            self.prefill_in_flight = true;
            self.last = t.turn;
            return Some(Plan {
                kind: Kind::Prefill,
                turn: t.turn,
            });
        }

        // P1：每 `every` 拍 decode 之后插一片；若拍数没到但墙钟
        // 已经超过 [`PREFILL_INTERVAL_MS`]，也提前插片（时间预算兜底）。
        // `every` 按**当前/下一个 owner** 的剩余长度选：短 prefill 4 拍（A 平滑），
        // 长 prefill 2 拍（B TTFT 不被 decode 配额拖爆）。用 owner 而不是
        // “全部 pending”：否则等在后排的短请求会把长 owner 的节奏也改成 4 拍。
        let pacing = self
            .prefill_owner
            .and_then(|id| pending.iter().find(|t| t.turn == id).copied())
            .unwrap_or_else(|| {
                pending
                    .iter()
                    .min_by_key(|t| (t.prefill_left(), t.turn))
                    .copied()
                    .expect("pending 非空")
            });
        let every = if pacing.prefill_left() > PREFILL_LONG_REMAINING {
            SLICE_EVERY_LONG
        } else {
            SLICE_EVERY
        };
        let interval_due = self.decodes_since_slice > 0
            && self.last_prefill_at.is_some_and(|t| {
                now.saturating_duration_since(t)
                    >= std::time::Duration::from_millis(PREFILL_INTERVAL_MS)
            });
        if self.decodes_since_slice >= every || interval_due {
            let t = self.pick_prefill_owned(&pending);
            self.decodes_since_slice = 0;
            self.prefill_in_flight = true;
            self.last = t.turn;
            return Some(Plan {
                kind: Kind::Prefill,
                turn: t.turn,
            });
        }

        // 否则 decode（相位混合时批门不成立 ⇒ 单行）
        let tid = self.pick_gen(&gen);
        self.decodes_since_slice = self.decodes_since_slice.saturating_add(1);
        self.last = tid;
        Some(Plan {
            kind: Kind::Decode,
            turn: tid,
        })
    }

    /// prefill owner 选择：owner 仍在 pending 就继续；否则按
    /// **SJF-remaining + cache-hit 优先 + aging** 挑新 owner（2026-11-28 裁决）。
    ///
    /// 非抢占：owner 一旦选定就跑到 prefill 完成（多个 prefill 共用一个
    /// session 图输入槽/FI 表，逐片换人会串台，旧实测 AL 3.23→2.1）。
    /// 高优先级/aging 只影响**下一个 owner**，不打断当前 owner。
    fn pick_prefill_owned<'a>(&mut self, pending: &[&'a TurnFacts]) -> &'a TurnFacts {
        debug_assert!(!pending.is_empty(), "pick_prefill_owned: 空集不许进来");
        let keep = self
            .prefill_owner
            .and_then(|id| pending.iter().find(|t| t.turn == id).copied());
        let chosen = match keep {
            Some(t) => t,
            None => {
                let t = pick_prefill_sjf(pending, &self.prefill_wait);
                self.prefill_owner = Some(t.turn);
                t
            }
        };
        // 每次 prefill 决策：选中的清零（在推进），其余 +1（aging 账）。
        // 只保留 pending 的账，turn 离开自动清掉。
        let mut live = std::collections::HashSet::with_capacity(pending.len());
        for t in pending {
            live.insert(t.turn);
            let w = self.prefill_wait.entry(t.turn).or_insert(0);
            if t.turn == chosen.turn {
                *w = 0;
            } else {
                *w = w.saturating_add(1);
            }
        }
        self.prefill_wait.retain(|id, _| live.contains(id));
        chosen
    }

    /// P4:round-robin（跳过上一拍挑中的；单元素时直接返回其 turn id）。
    ///
    /// 返回 **turn id** 而不是引用:调用方紧接着要改自己的游标(借用不可交叠)。
    /// **全 gen 但本拍不能批**（spec 未就绪/有洞/降级）⇒ 取单 turn。
    ///
    /// 与 `next` 的 Decode 臂**同一套轮转律**（`pick_gen` + `decodes_since_slice`），
    /// 只是入口事实是「全 gen」（`next` 在 `batch_ok` 时直接返回 BatchDecode，
    /// 不带 turn）。S4：批/单的决策统一在 scheduler，本方法只服务「批不成」的
    /// 单 turn 回退。
    pub fn pick_decode_turn(&mut self, actives: &[TurnFacts]) -> Option<u64> {
        let gen: Vec<&TurnFacts> = actives
            .iter()
            .filter(|t| t.phase != PhaseSz::Prefill)
            .collect();
        if gen.is_empty() {
            return None;
        }
        let tid = self.pick_gen(&gen);
        self.decodes_since_slice = self.decodes_since_slice.saturating_add(1);
        self.last = tid;
        Some(tid)
    }

    fn pick_gen(&mut self, gen: &[&TurnFacts]) -> u64 {
        debug_assert!(!gen.is_empty(), "pick_gen: 空集不许进来（调用方已判）");
        if gen.len() == 1 {
            return gen[0].turn;
        }
        let n = gen.len();
        let mut i = self.rr % n;
        if gen[i].turn == self.last {
            i = (i + 1) % n;
        }
        self.rr = (i + 1) % n;
        gen[i].turn
    }
}

/// **prefill 排序键**：优先级降序 → 剩余升序 → turn id 升序。
///
/// - `priority = cache_hit * 2 + min(wait / AGING, AGING_MAX)`；
///   `cache_hit = cached_tokens > 0`（同会话追问/前缀命中）；
/// - `remaining = prompt_tokens - fed`（SJF；剩余最短先）。
fn prefill_rank(t: &TurnFacts, wait: u32) -> (std::cmp::Reverse<u32>, usize, u64) {
    let cache_hit = u32::from(t.cached_tokens > 0) * PREFILL_CACHE_PRIORITY;
    let aging = (wait / PREFILL_AGING_SLICES).min(PREFILL_AGING_MAX);
    let remaining = t.prompt_tokens.saturating_sub(t.fed);
    (std::cmp::Reverse(cache_hit + aging), remaining, t.turn)
}

/// 新 owner 选择：SJF-remaining + cache-hit + aging（见 [`prefill_rank`]）。
fn pick_prefill_sjf<'a>(
    pending: &[&'a TurnFacts],
    wait: &std::collections::HashMap<u64, u32>,
) -> &'a TurnFacts {
    debug_assert!(!pending.is_empty(), "pick_prefill_sjf: 空集不许进来");
    let mut best = pending[0];
    let mut best_key = prefill_rank(best, wait.get(&best.turn).copied().unwrap_or(0));
    for t in &pending[1..] {
        let key = prefill_rank(t, wait.get(&t.turn).copied().unwrap_or(0));
        if key < best_key {
            best = t;
            best_key = key;
        }
    }
    best
}

// ===========================================================================
// §5 单测（纯；零 GPU）
// ===========================================================================

/// 相位测试的默认墙钟：每次取当前时刻，短测试内不会触发
/// [`PREFILL_INTERVAL_MS`] 时间兜底（需要测时显式传基准时刻）。
#[cfg(test)]
fn now0() -> std::time::Instant {
    std::time::Instant::now()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn turn(id: u64, sess: u64, prompt: usize, max_new: usize) -> TurnFacts {
        TurnFacts {
            turn: id,
            session: sess,
            prompt_tokens: prompt,
            cached_tokens: 0,
            max_new,
            fed: prompt, // 默认已进 gen
            out_len: 0,
            phase: PhaseSz::Gen,
            spec: false,
        }
    }

    /// 相位：全 gen 两行 ⇒ BatchDecode；混合 ⇒ 每 `SLICE_EVERY` 拍 decode 后
    /// 插 1 片 prefill；独跑 prefill 不被切片（片长归引擎）。
    #[test]
    fn phase_slices_prefill_after_slice_every_decodes() {
        let mut p = PhaseSched::new();
        let mut gen = turn(1, 10, 128, 64);
        let mut pre = turn(2, 11, 4096, 64);
        pre.fed = 0;
        pre.phase = PhaseSz::Prefill;
        let two = [gen, pre];
        for k in 0..SLICE_EVERY {
            assert_eq!(
                p.next(&two, true, now0()),
                Some(Plan {
                    kind: Kind::Decode,
                    turn: 1
                }),
                "第 {k} 拍应为 Decode（时间片未到）"
            );
        }
        assert_eq!(
            p.next(&two, true, now0()),
            Some(Plan {
                kind: Kind::Prefill,
                turn: 2
            }),
            "时间片到点应插一片 prefill"
        );
        gen.phase = PhaseSz::Gen;
        pre.phase = PhaseSz::Gen;
        let two = [gen, pre];
        assert_eq!(
            p.next(&two, true, now0()),
            Some(Plan {
                kind: Kind::BatchDecode,
                turn: 0
            })
        );
        assert_eq!(
            p.next(&[gen], true, now0()),
            Some(Plan {
                kind: Kind::Decode,
                turn: 1
            })
        );
        assert_eq!(p.next(&[], true, now0()), None);
    }
}

// ===========================================================================
// §7 边界用例（纯；每个都是"真机上会遇到的一种情形"）
// ===========================================================================
#[cfg(test)]
mod edge_tests {
    use super::*;

    fn gen(id: u64, sess: u64, prompt: usize, max_new: usize) -> TurnFacts {
        TurnFacts {
            turn: id,
            session: sess,
            prompt_tokens: prompt,
            cached_tokens: 0,
            max_new,
            fed: prompt,
            out_len: 0,
            phase: PhaseSz::Gen,
            spec: false,
        }
    }

    fn pre(id: u64, sess: u64, prompt: usize, fed: usize, max_new: usize) -> TurnFacts {
        TurnFacts {
            turn: id,
            session: sess,
            prompt_tokens: prompt,
            cached_tokens: 0,
            max_new,
            fed,
            out_len: 0,
            phase: PhaseSz::Prefill,
            spec: false,
        }
    }

    // ── 相位：时间片常数 / 独跑 / 公平 / 投机 ─────────────────────

    /// 混合相位：先 decode，满 `SLICE_EVERY` 拍才插一片 prefill —— 在位者
    /// ITL 上界的实现（旧 K=0 的"prefill 独占"会把 decode 冻结 3.8s）。
    #[test]
    fn phase_mixed_decodes_until_slice_due() {
        let mut p = PhaseSched::new();
        let a = gen(1, 10, 100, 64);
        let b = pre(2, 11, 1000, 0, 64);
        for _ in 0..SLICE_EVERY {
            assert_eq!(
                p.next(&[a, b], true, now0()).expect("plan").kind,
                Kind::Decode,
                "时间片未到必须让在位者前进"
            );
        }
        assert_eq!(
            p.next(&[a, b], true, now0()).expect("plan").kind,
            Kind::Prefill,
            "时间片到点插一片"
        );
        // 片付过 ⇒ 游标归零，再走一轮 decode
        assert_eq!(
            p.next(&[a, b], true, now0()).expect("plan").kind,
            Kind::Decode
        );
    }

    /// 没有 gen 可跑 ⇒ prefill **独占**（不切片；否则白拉长自己的 TTFT）。
    #[test]
    fn phase_lone_prefill_is_not_sliced() {
        let mut p = PhaseSched::new();
        let b = pre(2, 11, 1000, 100, 64); // 剩 900
        for _ in 0..3 {
            let plan = p.next(&[b], true, now0()).expect("plan");
            assert_eq!(
                (plan.kind, plan.turn),
                (Kind::Prefill, 2),
                "独跑应一直 prefill（片长归引擎）"
            );
        }
    }

    /// gen 轮转公平：3 人依次轮转，不连续点同一个。
    #[test]
    fn phase_gen_round_robin_is_fair() {
        let mut p = PhaseSched::new();
        let acts = [
            gen(1, 10, 100, 64),
            gen(2, 11, 100, 64),
            gen(3, 12, 100, 64),
        ];
        let mut seq = Vec::new();
        for _ in 0..6 {
            seq.push(p.next(&acts, false, now0()).expect("plan").turn);
        }
        assert_eq!(seq, vec![1, 2, 3, 1, 2, 3], "round-robin 应轮满一圈再回头");
    }

    /// 投机相位（`Spec`）算 gen：它可以被 decode，不算 prefill 欠账。
    #[test]
    fn phase_spec_is_gen_not_prefill() {
        let mut p = PhaseSched::new();
        let mut spec = gen(1, 10, 100, 64);
        spec.phase = PhaseSz::Spec;
        let b = pre(2, 11, 1000, 0, 64);
        let first = p.next(&[spec, b], true, now0()).expect("plan");
        assert_eq!(
            (first.kind, first.turn),
            (Kind::Decode, 1),
            "Spec 应能先跑 decode"
        );
    }

    /// C2：有 gen 时切片 ≤ PREFILL_SLICE_TOKENS；无 gen 时用满 chunk。
    #[test]
    fn phase_prefill_cap_bounds_slice_when_gen() {
        assert_eq!(prefill_cap(2048, false), 2048, "无 gen：TTFT 优先，用满");
        assert_eq!(
            prefill_cap(2048, true),
            PREFILL_SLICE_TOKENS,
            "有 gen：有界切片"
        );
        assert_eq!(prefill_cap(128, true), 128, "小于上限：不放大");
        assert_eq!(prefill_cap(0, false), 1, "0 也必须是正长度");
    }

    /// **prefill owner 粘住**：owner 未离开 pending 前不换人；
    /// owner 完成（离开 pending）后才让下一个 pending turn 开始。
    /// 新 owner 按 SJF-remaining 选（2026-11-28 裁决）。
    #[test]
    fn phase_prefill_owner_sticks_until_done() {
        let mut p = PhaseSched::new();
        let a = pre(3, 10, 1000, 50, 64); // 剩 950
        let b = pre(5, 11, 1000, 200, 64); // 剩 800 ⇒ SJF 选 b
        assert_eq!(p.next(&[a, b], true, now0()).expect("plan").turn, 5);
        // b 仍欠 prefill（fed 前进但未完成）⇒ 继续 b
        let mut b2 = b;
        b2.fed = 500; // 剩 500
        assert_eq!(p.next(&[a, b2], true, now0()).expect("plan").turn, 5);
        // b 完成（离开 pending）⇒ 有 gen 时先 decode 2 拍，再插 a 的 prefill
        let mut b3 = b2;
        b3.phase = PhaseSz::Gen;
        let mut saw_a = false;
        for _ in 0..(SLICE_EVERY + 2) {
            let plan = p.next(&[a, b3], true, now0()).expect("plan");
            match plan.kind {
                Kind::Decode => assert_eq!(plan.turn, 5, "b 完成后先 decode b"),
                Kind::Prefill => {
                    assert_eq!(plan.turn, 3, "decode 配额用尽后 owner 切到 a");
                    saw_a = true;
                    break;
                }
                Kind::BatchDecode => panic!("单 gen 不应出现 BatchDecode"),
            }
        }
        assert!(saw_a, "应在 {SLICE_EVERY} 拍 decode 后插入 a 的 prefill");
    }

    /// prefill 挑选：**SJF-remaining** 优先；同剩余按 turn id 定序（确定性）。
    #[test]
    fn phase_prefill_picks_shortest_remaining_then_smallest_turn() {
        let mut p = PhaseSched::new();
        let a = pre(5, 10, 1000, 200, 64); // 剩 800
        let b = pre(3, 11, 1000, 50, 64); // 剩 950
        let plan = p.next(&[a, b], true, now0()).expect("plan");
        assert_eq!(plan.turn, 5, "剩余最短者先（SJF）");
        let c = pre(7, 12, 1000, 200, 64); // 剩 800，与 a 同
        let mut p2 = PhaseSched::new();
        let plan = p2.next(&[c, a], true, now0()).expect("plan");
        assert_eq!(plan.turn, 5, "同剩余 ⇒ turn id 小者先");
    }

    /// 长 prefill（剩余 > 4096）只等 2 拍 decode；短 prefill 等 4 拍。
    #[test]
    fn phase_long_prefill_uses_two_ticks() {
        let mut p = PhaseSched::new();
        let a = gen(1, 10, 100, 64);
        let b = pre(2, 11, 9000, 0, 64); // 剩 9000 ⇒ 长
        assert_eq!(
            p.next(&[a, b], true, now0()).expect("plan").kind,
            Kind::Decode
        );
        assert_eq!(
            p.next(&[a, b], true, now0()).expect("plan").kind,
            Kind::Decode
        );
        assert_eq!(
            p.next(&[a, b], true, now0()).expect("plan").kind,
            Kind::Prefill,
            "长 prefill 第 3 拍必须插片（2 拍配额）"
        );
    }

    /// 时间预算兜底：拍数未到（1 拍 < SLICE_EVERY），但墙钟超过
    /// `PREFILL_INTERVAL_MS` 时，必须提前插 prefill —— 第二个请求的 TTFT
    /// 不能被在位者的慢 decode 拖长。
    #[test]
    fn phase_prefill_time_budget_preempts_decode_count() {
        let mut p = PhaseSched::new();
        let a = gen(1, 10, 100, 64);
        let b = pre(2, 11, 1000, 0, 64);
        let t0 = std::time::Instant::now();
        // 先跑满短 prefill 的 decode 配额，触发第一片 prefill（建立 last_prefill_at）
        for k in 0..SLICE_EVERY {
            assert_eq!(
                p.next(
                    &[a, b],
                    true,
                    t0 + std::time::Duration::from_millis(k as u64)
                )
                .expect("plan")
                .kind,
                Kind::Decode
            );
        }
        assert_eq!(
            p.next(
                &[a, b],
                true,
                t0 + std::time::Duration::from_millis(SLICE_EVERY as u64)
            )
            .expect("plan")
            .kind,
            Kind::Prefill
        );
        // 片后只走 1 拍；按拍数还差 1 拍，但墙钟已过 100ms ⇒ 提前插片
        // 下一拍确认上一片完成（计时从完成时刻起），并走 1 拍 decode
        assert_eq!(
            p.next(&[a, b], true, t0 + std::time::Duration::from_millis(3))
                .expect("plan")
                .kind,
            Kind::Decode
        );
        // 拍数只有 1（< SLICE_EVERY），但墙钟已过 100ms ⇒ 提前插片
        assert_eq!(
            p.next(&[a, b], true, t0 + std::time::Duration::from_millis(150))
                .expect("plan")
                .kind,
            Kind::Prefill,
            "超过 PREFILL_INTERVAL_MS 必须提前插片"
        );
    }

    /// cache-hit/追问优先：剩余更长也应先跑（前缀命中 ⇒ 很快能进 decode）。
    #[test]
    fn phase_prefill_cache_hit_outranks_short_normal() {
        let mut p = PhaseSched::new();
        let normal = pre(3, 10, 800, 0, 64); // 剩 800，无缓存
        let mut cached = pre(5, 11, 1500, 600, 64); // 剩 900，但 cached_tokens=600
        cached.cached_tokens = 600;
        // 注意 pre() 的 prompt=1500/fed=600 ⇒ 剩 900；cache-hit 优先级 2 > 0
        assert_eq!(
            p.next(&[normal, cached], true, now0()).expect("plan").turn,
            5
        );
    }

    /// aging：长 prompt 等待足够多次 prefill 决策后，优先级压过普通短请求。
    #[test]
    fn phase_prefill_aging_beats_starvation() {
        let long = pre(3, 10, 2000, 0, 64); // 剩 2000
        let short = pre(5, 11, 100, 0, 64); // 剩 100
                                            // 不进状态机，直接钉排序键：
        let k_short = prefill_rank(&short, 0);
        assert!(k_short < prefill_rank(&long, 0), "初始 SJF：短请求先");
        // 等 8 次决策（aging +2）后，长请求优先于普通短请求
        let k_long_aged = prefill_rank(&long, 8);
        assert!(k_long_aged < prefill_rank(&short, 0), "aging 后长请求先");
        // aging 上限：wait 16 即到上限 4，再加也不会无限插队
        assert_eq!(
            prefill_rank(&long, 16).0,
            prefill_rank(&long, 1000).0,
            "aging 到上限后不再增长"
        );
    }

}

#[cfg(test)]
mod pick_decode_tests {
    use super::*;

    fn f(turn: u64, phase: PhaseSz) -> TurnFacts {
        TurnFacts {
            turn,
            session: turn,
            prompt_tokens: 100,
            cached_tokens: 0,
            max_new: 64,
            fed: if phase == PhaseSz::Prefill { 32 } else { 100 },
            out_len: 0,
            phase,
            spec: true,
        }
    }

    /// S4：全 gen 批不成时的单 turn 回退必须**跳过 prefill**，并在 gen 间轮转。
    #[test]
    fn pick_decode_turn_skips_prefill_and_rotates() {
        let facts = [
            f(1, PhaseSz::Prefill),
            f(2, PhaseSz::Gen),
            f(3, PhaseSz::Spec),
        ];
        let mut s = PhaseSched::default();
        assert_eq!(s.pick_decode_turn(&facts), Some(2));
        assert_eq!(s.pick_decode_turn(&facts), Some(3));
        assert_eq!(s.pick_decode_turn(&facts), Some(2));
    }

    #[test]
    fn pick_decode_turn_none_when_all_prefill() {
        let facts = [f(1, PhaseSz::Prefill), f(2, PhaseSz::Prefill)];
        let mut s = PhaseSched::default();
        assert_eq!(s.pick_decode_turn(&facts), None);
    }
}
