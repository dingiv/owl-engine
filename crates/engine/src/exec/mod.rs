//! 执行器(设备侧照办;2026-10-01 拆分自 engine.rs §3;2026-10-10 再拆
//! 六模块:phases 调度三相位/spec 轮机器/draft 草稿器面/prefill_chunk
//! 块式预填)。终局状态收口在 `running/turn_runtime.rs`，快照拍摄在
//! `running/snapshot_runtime.rs`；本模块只剩执行实现，入口统一经
//! 执行方法直接挂 `Engine`（跨域编排），不再有 `ExecRuntime` 借用壳。
//! S0 决策/执行分离的**执行半**:调度面(scheduler.rs)产出 SchedulerOutput,
//! 本模块无决策权。状态块触碰一律经 StatePool(state.rs),不直摸块句柄。

use owl_iface::contract::{Bytes, DeviceClient, Dtype, ModelError};
use owl_models::interpreters::eval_ops_scoped_env;
use owl_models::layers::qwen35::gdn::GdnBuffers;
use owl_models::module::{FiPrefillCtx, ForwardCtx, KvBuffers};
use owl_models::tokenizer::Tokenizer;
use owl_models::TensorOps;

use crate::graph_plan::f32b;
use crate::scheduler::BeginPlan;

/// **双 rank 镜像执行**(S6f):`dev` 必跑;`peer` 在场则**并发**跑同一动作。
///
/// 为什么是宏而不是对象:两边的 future 都**借用各自 rank 的 `&mut`** ——
/// 用闭包传会撞上 `for<'a> FnOnce(&'a mut RankDev) -> Future<'a>` 的高阶
/// 生命周期(只能靠 Box 表达,热路径不划算)。宏展开保持零开销,同时把
/// **纪律**收进一处:两半**都**校验(`join2` 等另一半到底,吞错 = 挂住)、
/// 错误先报 peer、单卡直跑零分支。
///
/// 用法(先拆借再调用,避免 `&mut self` 双借):
/// ```ignore
/// let (dev, peer) = (&mut self.device.dev, self.device.peer.as_mut());
/// mirror2!(dev, peer,
///     d => d.pool.write_bt(d.graphs.session.face_mut(), &table),
///     p => p.pool.write_bt(p.graphs.session.face_mut(), &table))
/// ```
macro_rules! mirror2 {
    ($dev:expr, $peer:expr, $d:ident => $fd:expr, $p:ident => $fp:expr) => {{
        match $peer {
            None => {
                let $d = $dev;
                $fd.await
            }
            Some($p) => {
                let $d = $dev;
                let (r0, r1) = $crate::exec::join2($fd, $fp).await;
                r1?;
                r0
            }
        }
    }};
}

pub(crate) use mirror2;

/// **U32 位型走私**(引擎内唯一入口):把 u32 账以 f32 承载过线。
///
/// 池/表的数值面恒 f32(`bt`/`xqa_pt`/`fi_*` 同约定),页号/长度这些
/// u32 只能**位型**过线;`from_bits` 与 `to_le_bytes` 两种编码都在这里,
/// 不再各文件各写一个闭包。
pub(crate) fn u32s_as_f32(v: &[u32]) -> Vec<f32> {
    v.iter().map(|x| f32::from_bits(*x)).collect()
}

/// **把一块池张量整块清零**（设备 memset；`Bytes` 由块 id 现拼）。
///
/// 为什么要有这个口：QSA 的 `carry/carry_len`（跨 chunk raw-K tail）与
/// `compressed`（压缩组键）都是**池内常驻小账** —— boot 时清零，但**跨会话
/// 复用**。新序列必须从 0 起步，否则 `prepare_compress` 会把**上一任会话的
/// 尾 K** 补进本序列的第一个压缩组：目标侧 hidden 轻微不同（argmax 通常不变，
/// 但 `mtp_h` 变 ⇒ 草稿 AL 随 boot/前序请求摇摆，实测 0.886~0.932）。
///
/// 语义 = "清零这一块"；非池块叶 = 结构失守，**响亮拒**（不静默跳过）。
pub(crate) async fn zero_pool_block<D: DeviceClient>(
    face: &mut D,
    t: &TensorOps,
    what: &str,
) -> Result<()> {
    use owl_models::ops::PlanNode as _;
    let n: usize = t.shape().iter().product();
    let bytes = n * t.dtype().size_bytes();
    let id = match t.op() {
        owl_models::ops::Op::Block { id } => *id,
        _ => {
            return Err(ModelError::EngineInvariant {
                what: format!("zero_pool_block({what}): 不是池块叶（池契约变更？）"),
            })
        }
    };
    face.memset_zero(&Bytes::new(id, bytes, Dtype::U8, 2), bytes)
        .await
}

/// **非阻塞版 [`zero_pool_block`]**（2026-12-16 M5-c）：同语义、**不等回执**。
///
/// 为什么必须有一个非阻塞口：`memset_zero` 走 `submit(..).await`，而 `MemsetZero`
/// 的 ack 落点 = **该流排到此处的全部前序工作** ⇒ 在 prefill chunk 之后清草稿
/// carry（`[nb, states, 1, idx_dim]` 的压缩组键等，256 KB 量级）会白等整条 chunk
/// 流水（实测 `prefill.mtp.ext.zero` p50 **16.4 ms**，纯等待）。
///
/// 安全性：写走 `UpStream::Compute`，消费方（MTP 前向的核）也在 COMPUTE 流上 ⇒
/// 同流 FIFO 已结构性保序；错误由下一个 chunk 边界的 `settle_pending_writes` 上抛。
pub(crate) async fn zero_pool_block_queued<D: DeviceClient>(
    face: &mut D,
    t: &TensorOps,
    what: &str,
) -> Result<()> {
    use owl_models::ops::PlanNode as _;
    let n: usize = t.shape().iter().product();
    let bytes = n * t.dtype().size_bytes();
    let id = match t.op() {
        owl_models::ops::Op::Block { id } => *id,
        _ => {
            return Err(ModelError::EngineInvariant {
                what: format!("zero_pool_block_queued({what}): 不是池块叶（池契约变更？）"),
            })
        }
    };
    face.write_bytes_on_queued(
        owl_iface::contract::UpStream::Compute,
        &Bytes::new(id, bytes, Dtype::U8, 2),
        0,
        vec![0u8; bytes],
    )
    .await
}

/// **手工 join 两 future**(S4 ⑤-K3):引擎 lib **不依赖 async 运行时/组合器**
/// (只有 owl-* + half)—— 两 rank 的设备半必须**并发推进**(见
/// `phases.rs` 的 TP 驱动注:单边先行会让对端的 AR 撞 5s 自旋超时)。
/// 语义 = `futures::join!`:两 future 都推进到完成,返回各自结果。
pub(crate) async fn join2<A, B>(a: A, b: B) -> (A::Output, B::Output)
where
    A: std::future::Future,
    B: std::future::Future,
{
    use std::task::Poll;
    let (mut a, mut b) = (Box::pin(a), Box::pin(b));
    let (mut ra, mut rb) = (None, None);
    std::future::poll_fn(|cx| {
        if ra.is_none() {
            if let Poll::Ready(v) = a.as_mut().poll(cx) {
                ra = Some(v);
            }
        }
        if rb.is_none() {
            if let Poll::Ready(v) = b.as_mut().poll(cx) {
                rb = Some(v);
            }
        }
        if ra.is_some() && rb.is_some() {
            Poll::Ready(())
        } else {
            Poll::Pending
        }
    })
    .await;
    (ra.expect("join2 a"), rb.expect("join2 b"))
}

/// **候选合并**(分布式采样,2026-10-26):两 rank 各 32 个 `(val, idx)`
/// (半表域)→ 每行全局索引升序的并集(≤64)。
///
/// 为什么按**索引升序**:[`crate::sampler::sample_from_candidates`] 复用
/// `distribution` 的扫描序(index 升序 + 严格 `>`)才与全表路径逐位等价。
/// **单卡候选表解析**(2026-10-31):`[2·rows·K]` 扁平 → 每行 `(值, 全局索引)`
/// 按索引升序(与 [`merge_sample_cands`] 的产物**同一形态**,下游无需分支)。
///
/// 布局由 `topk32_of_logits` 定义:前 `rows·K` 是值、后 `rows·K` 是索引(as f32);
/// 单卡时 `vocab_offset = 0` ⇒ 索引已全局,不需再加偏移。
pub(crate) fn parse_local_cands(a: &[f32]) -> Vec<Vec<(f32, u32)>> {
    const K: usize = 32;
    let rows = a.len() / (2 * K);
    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        let mut u: Vec<(f32, u32)> = Vec::with_capacity(K);
        for k in 0..K {
            u.push((a[r * K + k], a[rows * K + r * K + k] as u32));
        }
        u.sort_unstable_by_key(|&(_, i)| i);
        out.push(u);
    }
    out
}

pub(crate) fn merge_sample_cands(
    a: &[f32],
    b: &[f32],
    rows: usize,
    half_vocab: usize,
) -> Result<Vec<Vec<(f32, u32)>>> {
    const K: usize = 32;
    let need = 2 * rows * K;
    if a.len() < need || b.len() < need {
        return Err(ModelError::EngineInvariant {
            what: format!(
                "分布式采样候选尺寸不符:a={} b={} 需 {}",
                a.len(),
                b.len(),
                need
            ),
        });
    }
    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        let mut u: Vec<(f32, u32)> = Vec::with_capacity(2 * K);
        for k in 0..K {
            u.push((a[r * K + k], a[rows * K + r * K + k] as u32));
            u.push((
                b[r * K + k],
                b[rows * K + r * K + k] as u32 + half_vocab as u32,
            ));
        }
        u.sort_unstable_by_key(|&(_, i)| i);
        out.push(u);
    }
    Ok(out)
}

/// PLE 每步输入（emb / 状态叶子；P4 收口）
pub mod nanprobe;
pub mod phases;
pub mod ple;

pub mod qsa;

pub mod coverage;
pub mod draft_text;
/// **E4 接入面(声明;未实现)**——见 `docs/arch/三流事件序-设计与迁移.md` §6
#[allow(dead_code)] // E4 声明面(未接线;见模块头:全部 Err(未实现),调用即响亮拒 ⇒ 不静默)
pub mod e4_api;
/// 前缀无感删除:设备半(后缀 K 原地重转)
/// **KV 池页的宿主解码面**(单源;f16 / fp8 e4m3 两侧)
pub mod kvpage;
/// **DFlash2 lookup-augmented drafting**(LABD;宿主后缀查找 + 草稿头融合)
pub mod lookup;
/// **MTP 草稿注意力读视图**(Windowed-MTP;纯函数)
pub mod mtp_ring;
pub mod mtp_window;
pub mod prefill_chunk;
pub mod proposal_q;
/// **Qwen4 内建 MTP**（`blk.N.nextn.*`）的草稿步（W20/W5）
pub mod spec;

/// 本轮块指纹（仅执行域内部使用）。
pub(in crate::exec) fn turn_block_tags(
    ingress: &crate::running::Ingress,
    memory: &crate::running::Memory,
    sid: u64,
    page: usize,
) -> Vec<owl_store::BlockTag> {
    if let Some(act) = ingress.active_slice().iter().find(|a| a.session_id == sid) {
        let total = act.prompt_ids.len() + act.out.len();
        return crate::img_evict::block_tags_pos(total, page, &act.img_spans, &act.positions);
    }
    match memory.bank.session_opt(sid) {
        Some(s) => {
            crate::img_evict::block_tags_pos(s.tokens.len(), page, &s.img_spans, &s.positions)
        }
        None => Vec::new(),
    }
}

/// 同上，但把 spec 轮内已提交、尚未进 `act.out` 的尾 token 也算进块身份。
pub(in crate::exec) fn turn_block_tags_with_tail(
    ingress: &crate::running::Ingress,
    memory: &crate::running::Memory,
    sid: u64,
    page: usize,
    tail: &[u32],
) -> Vec<owl_store::BlockTag> {
    let Some(act) = ingress.active_slice().iter().find(|a| a.session_id == sid) else {
        return turn_block_tags(ingress, memory, sid, page);
    };
    let total = act.prompt_ids.len() + act.out.len() + tail.len();
    let mut positions = act.positions.clone();
    if positions.len() < total {
        let base = act.next_rope_pos;
        positions.extend((0..total - positions.len()).map(|i| [base.saturating_add(i as i32); 3]));
    }
    crate::img_evict::block_tags_pos(total, page, &act.img_spans, &positions)
}

use crate::turn::TurnEvent;

/// E5-M5 spec 分相探针(owl-metrics 直用 API:release 恒开,热路径每轮
/// ~8 条环形推入 ≈ µs 级;/debug/metrics 查询。宏是 debug-only,装载域
/// 「直用 API」双轨纪律的 server 侧复刻)
pub(crate) fn mrec(tag: &str, dur: std::time::Duration) {
    owl_shared::metrics::with_metrics_store(|s| {
        s.timer_record_tag(tag, dur, file!(), line!());
    });
}
/// **时间轴锚点**（2026-12-16 M5-d）：记"距参考点多少 ms"，而不是一段时长。
///
/// 为什么要它：PP 的 verify/decode 是"首段 → 搬运 → 末段"的串行链，光看时长分不清
/// 「两张卡的忙碌区间」与「中间的空气」——把各事件**相对轮首**的偏移打出来，
/// p50 拼回去就是一条时间轴（卡1 忙 [x,y]、卡2 忙 [y',z]、气泡 y'-y）。
pub(crate) fn mrec_at(tag: &str, t0: &std::time::Instant) {
    mrec(tag, t0.elapsed());
}
pub(crate) fn mcnt(tag: &str, n: u64) {
    owl_shared::metrics::with_metrics_store(|s| s.counter_add(tag, n, file!(), line!()));
}
/// 事实计数器(E5-DF4 崩坏排查):per-boot 命名空间记事实值
/// (token id / m / pos……counter 累计语义下每 tag 只记一次 = 事实值)
pub(crate) fn mfact(boot: u64, fact: &str, v: u64) {
    // **置值语义**(`counter_set`)而非累加:S4 ⑤-K3 起双 rank 会各写一次同名事实
    // (AR 之后两侧同值 ⇒ 幂等);累加会让 63 位 checksum 当场溢出(实测定谳)。
    owl_shared::metrics::with_metrics_store(|s| {
        s.counter_set(&format!("b{boot}.{fact}"), v, file!(), line!());
    });
}
type Result<T> = std::result::Result<T, ModelError>;

/// 增量解码(全量重解后取后缀差分;多字节字符跨 token 边界时以
/// 全文重解兜底,流式末字符可能延后一笔)
pub(crate) fn decode_delta(tok: &Tokenizer, out: &[u32], decoded: &mut String) -> String {
    const REPL: &str = "\u{FFFD}";
    let full = tok.decode(out);
    let common = decoded
        .as_bytes()
        .iter()
        .zip(full.as_bytes())
        .take_while(|(a, b)| a == b)
        .count();
    let mut cut = common;
    while cut > 0 && (!full.is_char_boundary(cut) || !decoded.is_char_boundary(cut)) {
        cut -= 1;
    }
    let mut emit = full[cut..].to_string();
    if emit.ends_with(REPL) {
        emit.truncate(emit.len() - REPL.len());
    }
    *decoded = full[..cut + emit.len()].to_string();
    emit
}

/// **采样接受的前缀长度**(A11,2026-10-14):首个 `drafts[i] != sampled[i]`
/// 的 `i`。语义 = 发射 `sampled[0..=m]`(前 m 个恰等于 drafts,末位是
/// 在拒绝点的重抽)。
///
/// 分布正确性(逐位归纳):发 x 的概率 =
///   P(s=draft)·1[x=draft] + P(s≠draft)·P(s=x | s≠draft) = p_target(x)
/// —— 即"抽-比"式投机采样,**不依赖草稿分布**(DFlash2 选择器只有 lattice
/// 码本、无全词表分布 ⇒ 无法用 p/q 比值式)。
pub(crate) fn spec_sampled_accept_prefix(drafts: &[u32], sampled: &[u32]) -> usize {
    drafts
        .iter()
        .zip(sampled.iter())
        .take_while(|(d, s)| d == s)
        .count()
}

/// **非 DFlash2（one-hot 草稿）采样接受的纯逻辑**:`sampled` = 逐行目标抽样
/// (长 `live+1`),返回 `(m, 提交序列)`。
///
/// 提交序列 = `sampled[0..=m]`:前 m 个恰等于 drafts(被接受),末位是拒绝点的
/// 重抽(可能全接受 ⇒ 末位 = 第 live 行抽样 = bonus)。
pub(crate) fn sample_accept(drafts: &[u32], sampled: &[u32]) -> (usize, Vec<u32>) {
    let m = spec_sampled_accept_prefix(drafts, sampled);
    (
        m,
        sampled[..=m.min(sampled.len().saturating_sub(1))].to_vec(),
    )
}

/// **惩罚历史入账**(`rep_penalty` 的成员集):只吃**已提交**的 token。
///
/// 2026-11-03 定谳:旧实现边抽样边 `hist.push`,把 `live+1` 个候选全部入账,
/// 而真正提交的只有 `m+1` 个 ⇒ 被拒/未提交的 token 也进了惩罚集
/// (`rep_penalty = 1.0` 时无感;开启后是语义错,与裸 decode 不一致)。
/// 统一走这里,新路径想漏也漏不了。
pub(crate) fn hist_commit(hist: &mut Vec<u32>, emitted: &[u32]) {
    hist.extend_from_slice(emitted);
}

/// 字节偏移向下取 char 边界(超界 = 全长;切 `&str` 前必须过一道)
pub(crate) fn floor_boundary(s: &str, i: usize) -> usize {
    if i >= s.len() {
        return s.len();
    }
    let mut i = i;
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// **stop 尾缓冲上界**:返回最大的 `end` 使 `s[..end]` 的尾部不包含任一停止串的
/// **真前缀**(否则半截停止串会被当成正文流给客户端,命中时收不回来)。
/// 空 `stops` = 全长(零开销)。
pub(crate) fn safe_end(s: &str, stops: &[String]) -> usize {
    let mut end = s.len();
    for st in stops {
        // 尾部 k 字节(1 ≤ k < |st|)若恰为 st 的前缀 ⇒ 回退到该起点
        let maxk = (st.len() - 1).min(s.len());
        for k in (1..=maxk).rev() {
            let cut = s.len() - k;
            if s.is_char_boundary(cut) && st.starts_with(&s[cut..]) && cut < end {
                end = cut;
                break;
            }
        }
    }
    end
}

#[cfg(test)]
mod spec_accept_tests {
    use super::spec_sampled_accept_prefix;

    /// 全同 ⇒ 全接受(深度 = drafts 长度)
    #[test]
    fn all_match_accepts_everything() {
        assert_eq!(spec_sampled_accept_prefix(&[1, 2, 3], &[1, 2, 3, 9]), 3);
    }

    /// 首个不等处停(末位是重抽,不参与接受)
    #[test]
    fn first_mismatch_stops() {
        assert_eq!(spec_sampled_accept_prefix(&[1, 2, 3], &[1, 7, 3, 4]), 1);
        assert_eq!(spec_sampled_accept_prefix(&[1, 2, 3], &[9, 2, 3, 4]), 0);
    }

    /// 边界:空草稿 / 采样表短于草稿(取较短者,不越界)
    #[test]
    fn bounds_are_safe() {
        assert_eq!(spec_sampled_accept_prefix(&[], &[1]), 0);
        assert_eq!(spec_sampled_accept_prefix(&[1, 2], &[1]), 1);
    }

    /// 🔴 **红包(2026-11-03)**:`hist` 只许吃**已提交** token。
    ///
    /// 修前:边抽样边 push(live+1 个全进惩罚集),而实际只提交 m+1 个
    /// ⇒ 被拒/未提交的 token 也进 `rep_penalty` 历史。修后:先判接受,
    /// 再按 emitted 入账。
    #[test]
    fn hist_only_gets_committed_tokens() {
        use super::{hist_commit, sample_accept};
        // drafts = [5,6,7];逐行抽样 = [5,6,9,10] ⇒ 第 2 位拒,bonus=9
        let drafts = [5u32, 6, 7];
        let sampled = [5u32, 6, 9, 10];
        let (m, emitted) = sample_accept(&drafts, &sampled);
        assert_eq!((m, emitted.as_slice()), (2, &[5u32, 6, 9][..]));
        let mut hist = vec![1u32];
        hist_commit(&mut hist, &emitted);
        assert_eq!(hist, vec![1, 5, 6, 9], "只有已提交 token 能进惩罚集");
        assert!(!hist.contains(&7), "未提交的 draft 不得入账");
        assert!(!hist.contains(&10), "被拒行之后的抽样不得入账");

        // 全接受:emitted = drafts + bonus(第 live 行抽样)
        let (m, emitted) = sample_accept(&drafts, &[5, 6, 7, 11]);
        assert_eq!((m, emitted.as_slice()), (3, &[5u32, 6, 7, 11][..]));
        let mut hist = Vec::new();
        hist_commit(&mut hist, &emitted);
        assert_eq!(hist, vec![5, 6, 7, 11]);
    }
}

#[cfg(test)]
mod stop_tests {
    use super::{floor_boundary, safe_end};

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| x.to_string()).collect()
    }

    /// 空 stop 列表 = 零回吐(全长)
    #[test]
    fn no_stops_returns_full_len() {
        assert_eq!(safe_end("abc", &[]), 3);
    }

    /// 尾部是停止串的**真前缀** ⇒ 回退(半截不许流给客户端)
    #[test]
    fn holdback_on_partial_prefix() {
        let stops = s(&["</tool_call>"]);
        assert_eq!(safe_end("abc</", &stops), 3, "`</` 是前缀 ⇒ 回吐");
        assert_eq!(safe_end("abc</to", &stops), 3);
        assert_eq!(safe_end("abc", &stops), 3, "无前缀 ⇒ 原样");
        assert_eq!(safe_end("abc<x", &stops), 5, "`<x` 不是前缀 ⇒ 放行");
        // 完整串不算"部分前缀":命中由调用方的 `find` 单独判定(本函数只
        // 负责把**半截**留住)。故此处 = 全长
        assert_eq!(safe_end("abc</tool_call>", &stops), 15);
    }

    /// 多串 / 长串前缀关系(短串是长串前缀时按最长回吐)
    #[test]
    fn holdback_multiple_stops() {
        let stops = s(&["\n\n", "STOP", "<|im_end|>"]);
        assert_eq!(safe_end("hi\n", &stops), 2);
        assert_eq!(safe_end("hi<|im_e", &stops), 2);
        assert_eq!(safe_end("hiSTO", &stops), 2);
        assert_eq!(safe_end("hi XX", &stops), 5);
    }

    /// floor_boundary:绝不切进多字节字符中间(中文/emoji)
    #[test]
    fn boundary_is_char_safe() {
        assert_eq!(floor_boundary("中文", 1), 0);
        assert_eq!(floor_boundary("中文", 3), 3);
        assert_eq!(floor_boundary("中文", 99), 6);
        let e = "a😀b";
        assert_eq!(floor_boundary(e, 2), 1, "emoji 中间回退到 1");
        assert_eq!(floor_boundary(e, 5), 5);
    }
}
