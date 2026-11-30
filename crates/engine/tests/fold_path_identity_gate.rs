//! **fold 路径恒等门（27B / 单卡）**：`fold 图` 与 `eager fold` 必须逐 token 相同。
//!
//! 背景（2026-11-25）：exec 拆账显示 fold 图 ≈ **1.0ms**/turn、eager fold ≈ **11.0ms**/turn
//! （10×）。合批/并发档为了"正确优先"一律走 eager，直接吃掉 ~20ms/轮 —— 但放宽前必须先证
//! 两条路**数值等价**。历史上观测到"fold 图在部分接受下状态写坏"（文本退化），却拿不出
//! 可复现的判据；本门就是那个判据：**只换 fold 路径，其余全同，比逐 token 输出**。
//!
//! 开关：`[probes] force_eager_fold`（生产恒 false；仅本门使用）。
//!
//! 运行：
//! ```bash
//! OWL_TEST_DEVICE=41:00.0 \
//!   cargo test -p owl-engine --test fold_path_identity_gate -- --nocapture
//! ```
use owl_engine::{Engine, EngineBuilder, EngineConfig, EngineKnobs, TurnEvent};

const MAX_SEQ: usize = 1024;
const MAX_NEW: usize = 48;

fn gpu_ordinal() -> Option<usize> {
    owl_cuda::test_device_ordinal_opt()
}

fn resource(name: &str) -> Option<String> {
    owl_shared::testkit::resource(name)
}

async fn boot(dir: &str, ddir: &str) -> Engine<owl_engine::GpuFace> {
    let mut knobs = EngineKnobs {
        sampler_enabled: false, // greedy：恒等门口径
        raw_completion: true,
        prefix_cache: false, // 无跨 turn 前缀复用 ⇒ 两臂上下文完全同源
        max_batch: 2,
        gdn_slots: 2, // 与 dflash2_concurrent_gate 同档：省固定面显存
        ..Default::default()
    };
    knobs.draft.depth = 7;
    knobs.draft.dflash2_dir = Some(ddir.to_string());
    knobs.snap_device_slots = 1;
    knobs.pool_tokens = Some(2048);
    let mut engine = EngineBuilder::new(EngineConfig {
        device_ordinal: gpu_ordinal().expect("OWL_TEST_DEVICE"),
        max_context_length_tokens: MAX_SEQ,
        prefill_chunk: 32,
        knobs,
    })
    .expect("27B 构造");
    let loaded = engine
        .loader()
        .load_qwen38_27b_awq(
            std::path::Path::new(dir),
            std::path::Path::new(dir),
            owl_models::module::QuantPlan::F16,
            owl_models::module::QuantPlan::W4A16Awq,
        )
        .await
        .expect("27B 装载");
    engine.run(loaded).await.expect("27B 装配")
}

#[allow(dead_code)] // 由同文件其余测试按需启用；保留统一驱动函数
async fn drive(r: &mut Engine<owl_engine::GpuFace>, sid: u64, prompt: &str) -> Vec<u32> {
    let (sid, turn) = r
        .submit_session_ex(Some(sid), prompt, MAX_NEW, true)
        .expect("submit");
    let plen = r.ingress.turn_prompt_len(turn).expect("prompt len");
    loop {
        match r.pump().await.expect("pump") {
            TurnEvent::Completed { turn: t, .. } if t == turn => break,
            TurnEvent::Failed { turn: t, err } => panic!("t{t} 失败: {err}"),
            _ => {}
        }
    }
    let toks = r.memory.session_token_ids(sid).expect("session 账");
    toks[plen..].to_vec()
}

/// **两路并发**（max_batch=2 档）：同时 submit、一起 pump。
/// 返回 (p1 的生成, p2 的生成)。批 spec 是否真的合批由运行期开关决定。
async fn drive_pair(
    r: &mut Engine<owl_engine::GpuFace>,
    sid_base: u64,
    p1: &str,
    p2: &str,
) -> (Vec<u32>, Vec<u32>) {
    let (s1, t1) = r
        .submit_session_ex(Some(sid_base), p1, MAX_NEW, true)
        .expect("submit 1");
    let (s2, t2) = r
        .submit_session_ex(Some(sid_base + 1), p2, MAX_NEW, true)
        .expect("submit 2");
    let l1 = r.ingress.turn_prompt_len(t1).expect("len1");
    let l2 = r.ingress.turn_prompt_len(t2).expect("len2");
    let (mut d1, mut d2) = (false, false);
    while !(d1 && d2) {
        match r.pump().await.expect("pump") {
            TurnEvent::Completed { turn, .. } if turn == t1 => d1 = true,
            TurnEvent::Completed { turn, .. } if turn == t2 => d2 = true,
            TurnEvent::Failed { turn, err } => panic!("t{turn} 失败: {err}"),
            TurnEvent::Idle => break,
            _ => {}
        }
    }
    let a = r.memory.session_token_ids(s1).expect("账1")[l1..].to_vec();
    let b = r.memory.session_token_ids(s2).expect("账2")[l2..].to_vec();
    (a, b)
}

#[test]
fn fold_graph_matches_eager_fold() {
    if gpu_ordinal().is_none() {
        eprintln!("[fold-gate] skip: OWL_TEST_DEVICE 未设");
        return;
    }
    let Some(dir) = resource("ckpt:27b-awq") else {
        eprintln!("[fold-gate] skip: ckpt:27b-awq 未设");
        return;
    };
    let Some(ddir) = resource("ckpt:dflash2") else {
        eprintln!("[fold-gate] skip: ckpt:dflash2 未设");
        return;
    };
    // 两段 prompt：一段英文短句（AL 高、多为部分接受）、一段列举（AL 低、m=0 密集）
    let prompts = [
        "The quick brown fox jumps over the lazy dog. Count to five.",
        "Name three colors, then stop.",
    ];

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    rt.block_on(async move {
        // **单 boot 四臂**（唯一变量 = fold 路径 × 合批开关）：
        //   A: 单 turn + fold 图      B: 单 turn + eager
        //   C: 合批   + fold 图      D: 合批   + eager
        // 两路并发提交（max_batch=2），每臂 2 prompt × 48 tok。
        let mut r = boot(&dir, &ddir).await;
        let has_batch = r.device.batch_spec_available();

        fn batch_rounds() -> u64 {
            owl_shared::metrics::collect_metrics(
                &owl_shared::metrics::MetricsFilter::new().tag("spec.batch.round"),
            )
            .first()
            .map(|r| r.counter)
            .unwrap_or(0)
        }

        async fn arm(
            r: &mut Engine<owl_engine::GpuFace>,
            base: u64,
            prompts: &[&str; 2],
            batch: bool,
            eager: bool,
        ) -> (Vec<u32>, Vec<u32>) {
            r.device.set_batch_spec_enabled(batch);
            r.device.set_force_eager_fold(eager);
            drive_pair(r, base, prompts[0], prompts[1]).await
        }

        // **丢弃用的预热对**：进程首跑的 prefill/decode 走首次路径（与后续
        // 轮不同的 bucket/graph 布线），实测它与后续所有臂都不一致 —— 那是
        // 冷启动效应，不是被检对象。预热后四臂必须完全等价。
        let _warm = arm(&mut r, 1, &prompts, false, false).await;

        let b0 = batch_rounds();
        let a = arm(&mut r, 100, &prompts, false, false).await;
        let b1 = batch_rounds();
        let b = arm(&mut r, 200, &prompts, false, true).await;
        let b2 = batch_rounds();
        let c = arm(&mut r, 300, &prompts, true, false).await;
        let b3 = batch_rounds();
        let d = arm(&mut r, 400, &prompts, true, true).await;
        let b4 = batch_rounds();
        eprintln!(
            "[fold-gate] 各臂批轮数: A={} B={} C={} D={}（合批臂必须 >0）",
            b1 - b0,
            b2 - b1,
            b3 - b2,
            b4 - b3
        );
        if has_batch {
            assert!(
                b3 > b2 && b4 > b3,
                "合批臂没有真的合批（C={} D={}）⇒ 恒等门是空门",
                b3 - b2,
                b4 - b3
            );
        }

        let show = |tag: &str, v: &(Vec<u32>, Vec<u32>)| {
            eprintln!(
                "[fold-gate] {tag}: s1 {} tok / s2 {} tok  head1={:?}",
                v.0.len(),
                v.1.len(),
                &v.0[..8.min(v.0.len())]
            );
        };
        show("A 单turn+fold图", &a);
        show("B 单turn+eager ", &b);
        show("C 合批+fold图   ", &c);
        show("D 合批+eager    ", &d);

        let cmp = |name: &str, x: &(Vec<u32>, Vec<u32>), y: &(Vec<u32>, Vec<u32>)| -> usize {
            let mut bad = 0;
            for (i, (p, q)) in [(&x.0, &y.0), (&x.1, &y.1)].into_iter().enumerate() {
                if p != q {
                    bad += 1;
                    let n = p.len().min(q.len());
                    let at = (0..n).find(|&k| p[k] != q[k]).unwrap_or(n);
                    eprintln!(
                        "[fold-gate] **{name} 分歧 (session{i})** len {} vs {} 首差 @{at}\n                           x[{at}..]: {:?}\n  y[{at}..]: {:?}",
                        p.len(),
                        q.len(),
                        &p[at..(at + 8).min(p.len())],
                        &q[at..(at + 8).min(q.len())]
                    );
                }
            }
            bad
        };

        if !has_batch {
            eprintln!(
                "[fold-gate] 本 build 未装合批 verify 图（M2_BATCH_VERIFY=false）⇒ 只验单 turn 两臂；\n                   要跑合批臂请用 `M2_BATCH_VERIFY=true` 的 build。"
            );
            let bad = cmp("B(单turn+eager) vs A", &b, &a);
            assert_eq!(bad, 0, "单 turn 两臂不等价（{bad} 处分歧）");
            eprintln!("[fold-gate] 全绿（单 turn 两臂）");
            return;
        }
        // 基准 = A（单 turn + fold 图，已被上一版门证明与 eager 等价）
        let mut bad = 0;
        bad += cmp("B(单turn+eager) vs A", &b, &a);
        bad += cmp("C(合批+fold图) vs A", &c, &a);
        bad += cmp("D(合批+eager) vs A", &d, &a);
        assert_eq!(bad, 0, "fold/合批臂与基准不等价（{bad} 处分歧）");
        eprintln!("[fold-gate] 全绿：四臂逐 token 等价");
    });
}
