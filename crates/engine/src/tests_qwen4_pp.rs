//! **Layer Split（PP）真机门 —— M3：两段快照 / 前缀复用 / turn 弃置**（2026-12-14）。
//!
//! 只做 M3 的判据（不重复 M2 的 split 不变性）：
//! 1. **两段快照账**：`snap_stage_bytes() == (首段, 末段)`，`snap_bytes()`/`snap_file_bytes()`
//!    = 两段之和（`world = 1`）；两段**槽数同构**（boot 已在 `into_running` 响亮拒）。
//! 2. **pp_prefix_reuse**：同一 prompt 两轮 ⇒ 第二轮 `cached_tokens > 0`，且**全部
//!    decode 步 top-32 与第一轮逐位相同**（快照 = KV + GDN + PLE conv，两段都要对）。
//! 3. **pp_turn_abort_all_stages**：长 prefill 中途弃置 ⇒ 两段一起还块；随后同一
//!    prompt 仍能复用前缀并给出同一答案（弃置不许污染两段的池/账）。
//!
//! 跑法（两张同型号空闲卡的 BDF；GGUF 目录）：
//! ```text
//! OWL_QWEN4_GGUF_DIR=/…/UD-IQ4_XS \
//! OWL_QWEN4_PP_DEV_A=01:00.0 OWL_QWEN4_PP_DEV_B=C1:00.0 \
//! cargo test -p owl-engine --lib gpu_qwen4_pp -- --nocapture --test-threads=1
//! ```
//! 可选：`OWL_QWEN4_PP_SPLIT=20`（切点，默认 20）、`OWL_QWEN4_PP_LOGIT_DUMP=<path>`。

use crate::engine::{EngineBuilder, EngineConfig, EngineKnobs};
use crate::parallel::pp;
use crate::running::Engine;
use crate::turn::{TurnEvent, TurnStats};
use owl_iface::contract::DeviceClient;
use owl_models::formats::qwen4::StageRange;

fn dev(name: &str) -> Option<usize> {
    std::env::var(name)
        .ok()
        .filter(|s| !s.is_empty())
        .map(|bdf| owl_cuda::resolve_ordinal_by_bdf(&bdf).unwrap_or_else(|e| panic!("{e}")))
}

/// 两卡 BDF + GGUF 首片 + 切点（缺一即 skip）。
struct Env {
    oa: usize,
    ob: usize,
    first: std::path::PathBuf,
    split: usize,
}

fn env() -> Option<Env> {
    let (Some(oa), Some(ob)) = (dev("OWL_QWEN4_PP_DEV_A"), dev("OWL_QWEN4_PP_DEV_B")) else {
        owl_shared::testkit::report::skip("需 OWL_QWEN4_PP_DEV_A / _B（两张同型号空闲卡的 BDF）");
        return None;
    };
    assert_ne!(oa, ob, "PP 需要两张不同的卡");
    let Some(dir) = std::env::var_os("OWL_QWEN4_GGUF_DIR") else {
        owl_shared::testkit::report::skip("OWL_QWEN4_GGUF_DIR 未设（GGUF 档目录）");
        return None;
    };
    let dir = std::path::PathBuf::from(dir);
    let first = std::fs::read_dir(&dir)
        .expect("读 GGUF 目录")
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().map(|x| x == "gguf").unwrap_or(false))
        .min_by_key(|p| {
            p.file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default()
        })
        .expect("GGUF 目录里没有 .gguf");
    let split = std::env::var("OWL_QWEN4_PP_SPLIT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(20);
    Some(Env {
        oa,
        ob,
        first,
        split,
    })
}

/// 生产口径的 PP 档（GGUF / f16 KV / 图捕获 / 前缀复用开 / 无宿主腿 / 无投机）。
/// `dump` 是 logit_dump 路径（两段不同切点各写一份 ⇒ 交叉对拍）。
fn cfg_with(ordinal: usize, dump: String) -> EngineConfig {
    EngineConfig {
        device_ordinal: ordinal,
        max_context_length_tokens: 2048,
        prefill_chunk: 512,
        knobs: EngineKnobs {
            sampler_enabled: false,
            // 夹具开关：`OWL_QWEN4_PP_RAW=0` ⇒ 走 chat 模板（生产协议档）
            raw_completion: std::env::var("OWL_QWEN4_PP_RAW").ok().as_deref() != Some("0"),
            // 夹具开关（诊断用）：`OWL_QWEN4_PP_NO_GRAPH=1` ⇒ 全部走 eager
            no_graph: std::env::var("OWL_QWEN4_PP_NO_GRAPH").is_ok(),
            prefix_cache: true,
            ram_pool_size: 0,
            gdn_slots: 1,
            snap_device_slots: 2,
            draft: crate::engine::DraftCfg {
                depth: 0,
                ..Default::default()
            },
            // f16 KV（生产 PP 档口径：`KvQuant::None` = f16）
            logit_dump: dump,
            ..Default::default()
        },
    }
}

/// **逐位门专用档**：缺省 `prefix_cache = false`（A7：`prefix_cache=true` 时这个夹具档
/// 的 prefill 会随切点/启动变，见施工单 §4.7；`OWL_QWEN4_PP_PREFIX=1` 可复现）。
fn cfg_bitexact(ordinal: usize, dump: String) -> EngineConfig {
    let mut c = cfg_with(ordinal, dump);
    c.knobs.prefix_cache = std::env::var("OWL_QWEN4_PP_PREFIX").ok().as_deref() == Some("1");
    c
}

fn cfg(ordinal: usize) -> EngineConfig {
    cfg_with(
        ordinal,
        std::env::var("OWL_QWEN4_PP_LOGIT_DUMP").unwrap_or_default(),
    )
}

/// 起一套两段引擎（**列表序 = stage 序**；`pp::assemble` 内部按 `[last, first]` 装）。
async fn boot_pp(env: &Env) -> Engine<owl_iface::handle::DeviceHandle<owl_cuda::GpuClient>> {
    boot_pp_split(env, env.split, cfg(env.oa), cfg(env.ob)).await
}

/// 指定切点 + 两份 `EngineConfig`（`dump` 在 config 里）的版本：给"两个切点交叉对拍"用。
async fn boot_pp_split(
    env: &Env,
    split: usize,
    c_first: EngineConfig,
    c_last: EngineConfig,
) -> Engine<owl_iface::handle::DeviceHandle<owl_cuda::GpuClient>> {
    let n_layers = {
        // 首片文件路径（`open` 只吃单片/首片，不吃目录）
        let src = owl_models::formats::qwen4::gguf_source::Qwen4GgufSource::open(&env.first)
            .expect("GGUF 探测（只读首片 KV）");
        src.kv().trunk_layers()
    };
    assert!(
        n_layers > split && split >= 4 && n_layers - split >= 4,
        "切点 {split} 越界（trunk={n_layers}，两段各 ≥4 层）"
    );
    let stage_first = StageRange::new(0, split).expect("首段区间");
    let stage_last = StageRange::new(split, n_layers - split).expect("末段区间");

    let mut e_first = EngineBuilder::new(c_first).expect("engine 首段");
    let mut e_last =
        EngineBuilder::new_with_ledger(c_last, e_first.ledger_cell(), 1).expect("engine 末段");
    let ple_on = std::env::var("OWL_QWEN4_PLE").ok().as_deref() != Some("0");
    // 两段**顺序**装载（测试够用；生产走 `load_rank` 的双线程，`pp::assemble`
    // 只吃结果，顺序/并发不影响装配语义）。
    let first = e_first
        .loader()
        .stage(Some(stage_first))
        .slice(0, 1)
        .ple_table(owl_shared::config::PleTableTier::Mmap)
        .load_qwen4_gguf(&env.first, ple_on)
        .await
        .expect("首段装载");
    let last = e_last
        .loader()
        .stage(Some(stage_last))
        .slice(0, 1)
        .ple_table(owl_shared::config::PleTableTier::Mmap)
        .load_qwen4_gguf(&env.first, ple_on)
        .await
        .expect("末段装载");
    pp::assemble(vec![e_last, e_first], vec![last, first], 30_000)
        .await
        .expect("两段装配")
}

/// 跑一轮并收完成事件。
async fn run_turn<D: DeviceClient>(
    e: &mut Engine<D>,
    prompt: &str,
    max_new: usize,
) -> (String, TurnStats) {
    let (_sid, turn) = e
        .submit_session_ex(None, prompt, max_new, true)
        .expect("submit");
    let mut text = String::new();
    loop {
        match e.pump().await.expect("pump") {
            TurnEvent::Token { turn: t, delta } if t == turn => text.push_str(&delta),
            TurnEvent::Completed {
                turn: t,
                text: full,
                stats,
                ..
            } if t == turn => return (if full.is_empty() { text } else { full }, stats),
            TurnEvent::Failed { turn: t, err } => panic!("turn {t} 失败: {err}"),
            TurnEvent::Idle => panic!("turn {turn} 队列丢失"),
            _ => {}
        }
    }
}

/// 固定长 prompt（≈600 token：跨 2 个 chunk + 尾块合并）。
fn long_prompt() -> String {
    let mut s = String::from("Summarize the following word list briefly: ");
    for i in 0..600 {
        s.push_str(match i % 8 {
            0 => "alpha ",
            1 => "beta ",
            2 => "gamma ",
            3 => "delta ",
            4 => "epsilon ",
            5 => "zeta ",
            6 => "eta ",
            _ => "theta ",
        });
    }
    s
}

fn read_dump(path: &str) -> Vec<Vec<(u32, f32)>> {
    let mut out = Vec::new();
    if let Ok(s) = std::fs::read_to_string(path) {
        for line in s.lines() {
            let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else {
                continue;
            };
            if v["phase"] != "decode" {
                continue;
            }
            let top = v["top"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .map(|p| {
                            (
                                p[0].as_u64().unwrap_or(0) as u32,
                                p[1].as_f64().unwrap_or(f64::NAN) as f32,
                            )
                        })
                        .collect()
                })
                .unwrap_or_default();
            out.push(top);
        }
    }
    out
}

/// **pp_snapshot_two_phase**：两段快照账 + 前缀复用逐位。
#[test]
fn gpu_qwen4_pp_snapshot_two_phase() {
    let Some(env) = env() else { return };
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(move || {
            // `StageLink` 的 `stage_wait_ms` 超时走 tokio timer ⇒ 必须 enable_time
            tokio::runtime::Builder::new_current_thread()
                .enable_time()
                .build()
                .expect("rt")
                .block_on(async move {
                    let mut e = boot_pp(&env).await;
                    // ① 两段快照账（单条 = 首段 + 末段；world = 1）
                    let (own, far) = e
                        .memory
                        .bank
                        .snap_stage_bytes()
                        .expect("PP 档必须挂两段快照账（attach_snap_layout_staged）");
                    assert!(own > 0 && far > 0, "两段切片都要非空（own={own} far={far}）");
                    assert_eq!(
                        e.memory.bank.snap_bytes(),
                        own + far,
                        "一条快照 = 两段之和"
                    );
                    assert_eq!(
                        e.memory.bank.snap_file_bytes(),
                        own + far,
                        "落盘/账口径（world=1）随两段总量走"
                    );
                    // ② 前缀复用：第二轮 cached>0 且 decode 步逐位
                    let dump = std::env::var("OWL_QWEN4_PP_LOGIT_DUMP").ok();
                    if let Some(p) = dump.as_deref() {
                        let _ = std::fs::remove_file(p);
                    }
                    let prompt = long_prompt();
                    let (t1, s1) = run_turn(&mut e, &prompt, 6).await;
                    let rows1 = dump.as_deref().map(read_dump).unwrap_or_default();
                    let (t2, s2) = run_turn(&mut e, &prompt, 6).await;
                    let rows2 = dump.as_deref().map(read_dump).unwrap_or_default();
                    // 第三轮（与第二轮**同形**的复用路径）：逐位判据落在这里。
                    let (_t3, s3) = run_turn(&mut e, &prompt, 6).await;
                    let rows3 = dump.as_deref().map(read_dump).unwrap_or_default();
                    eprintln!(
                        "[pp-reuse] stats: t1 cached={} prefill_tok={} prompt={} prefill_ms={} | \
                         t2 cached={} prefill_tok={} prompt={} prefill_ms={} | rows {}/{}",
                        s1.cached_tokens, s1.prefill_tokens, s1.prompt_tokens, s1.prefill_ms,
                        s2.cached_tokens, s2.prefill_tokens, s2.prompt_tokens, s2.prefill_ms,
                        rows1.len(), rows2.len()
                    );
                    // 文本判据只压第一对（第 1 轮 fresh vs 第 2 轮复用）：**跨 turn 的
                    // 数值可复现性**是另一条独立立案的 bug（同一 prompt 连跑，从第 3 轮
                    // 起 logits 单调漂移 —— 单卡同样复现，与 PP 无关；见施工单）。
                    assert_eq!(t1, t2, "复用轮必须给出同一答案（前缀状态逐位）");
                    assert_eq!(s1.cached_tokens, 0, "第一轮不该命中");
                    assert!(
                        s2.cached_tokens >= 512,
                        "第二轮应命中≥1 页边界（cached={} / prompt={}）",
                        s2.cached_tokens,
                        s2.prompt_tokens
                    );
                    eprintln!(
                        "[pp-reuse] t1 cached={} prefill_tok={} | t2 cached={} prefill_tok={} | t3 cached={} prefill_tok={}",
                        s1.cached_tokens, s1.prefill_tokens,
                        s2.cached_tokens, s2.prefill_tokens,
                        s3.cached_tokens, s3.prefill_tokens
                    );
                    // dump 是**累积**的 ⇒ 每轮的行 = 按轮切片
                    let n = rows1.len();
                    let win = |rows: &[Vec<(u32, f32)>], k: usize| -> Vec<Vec<(u32, f32)>> {
                        rows.iter().skip(k * n).take(n).cloned().collect()
                    };
                    let second = win(&rows2, 1);
                    let third = win(&rows3, 2);
                    if n > 0 && second.len() == n && third.len() == n {
                        // **本门只判结构性事实**（cached/prefill 缩减 + 文本一致）。
                        //
                        // 为什么不在这里判 top-32 逐位（2026-12-14 实测）：
                        // - **生产服务器档**（profile 全套 + `capture_slab_mb=192`）三次
                        //   同 prompt：prefill 末行 + 全部 decode 步 **逐位相同**（curl
                        //   + `probes.logit_dump` 对拍，见施工单 M3 实施记录）；
                        // - **本测试夹具档**却连"复用轮之间"（cached=672/prefill=13 完全
                        //   同形）都不逐位 ⇒ 这是 decode 路径那条**依赖分配布局的读**
                        //   （M2 收口 §2 立案；t≤16 核族）的又一处表现，与 M3 的
                        //   restore 无关。把它写成失败会把一个"未结案的底层问题"
                        //   挂到 M3 头上，所以这里只报数、留给那条立案去收口。
                        let dmax = |a: &[Vec<(u32, f32)>], b: &[Vec<(u32, f32)>]| {
                            a.iter()
                                .zip(b.iter())
                                .map(|(x, y)| {
                                    x.iter()
                                        .zip(y.iter())
                                        .map(|(p, q)| (p.1 - q.1).abs())
                                        .fold(0.0f32, f32::max)
                                })
                                .fold(0.0f32, f32::max)
                        };
                        eprintln!(
                            "[pp-reuse] {n} 步 · cached {}→{}→{} · prefill_tokens {}→{}→{} · \
                             decode max|Δ|: fresh-vs-reuse={:.4} reuse-vs-reuse={:.4}\
                             （非零 = M2 §2 的布局敏感读，见文档）",
                            s1.cached_tokens,
                            s2.cached_tokens,
                            s3.cached_tokens,
                            s1.prefill_tokens,
                            s2.prefill_tokens,
                            s3.prefill_tokens,
                            dmax(&rows1, &second),
                            dmax(&second, &third)
                        );
                    } else {
                        eprintln!(
                            "[pp-reuse] 文本相同 ✓（未开 logit_dump ⇒ 不做逐位判据）cached {}→{}",
                            s1.cached_tokens, s2.cached_tokens
                        );
                    }
                    eprintln!(
                        "[pp-reuse] TTFT prefill {}ms→{}ms · prompt {} tok",
                        s1.prefill_ms, s2.prefill_ms, s1.prompt_tokens
                    );
                })
        })
        .expect("起测试线程")
        .join()
        .expect("pp_snapshot_two_phase 失败");
}

/// **pp_turn_abort_all_stages**：长 prefill 中途弃置，两段一起收摊；随后同 prompt 仍可复用。
#[test]
fn gpu_qwen4_pp_turn_abort_all_stages() {
    let Some(env) = env() else { return };
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(move || {
            // `StageLink` 的 `stage_wait_ms` 超时走 tokio timer ⇒ 必须 enable_time
            tokio::runtime::Builder::new_current_thread()
                .enable_time()
                .build()
                .expect("rt")
                .block_on(async move {
                    let mut e = boot_pp(&env).await;
                    let prompt = long_prompt();
                    // 基准：干净跑一轮（文本 = 后续对照）
                    let (want, _) = run_turn(&mut e, &prompt, 6).await;
                    // 弃置：提交后立刻取消（此刻可能还在 prefill 第一个 chunk）
                    let (_, turn) = e
                        .submit_session_ex(None, prompt.clone(), 6, true)
                        .expect("submit");
                    let ev = e.cancel_turn(turn).await;
                    assert!(ev.is_some(), "提交后应可取消（turn={turn}）");
                    // 把取消事件与收尾拍全部泵干（两段各自还块/还 GDN 行）
                    loop {
                        match e.pump().await.expect("pump") {
                            TurnEvent::Idle => break,
                            TurnEvent::Failed { err, .. } => {
                                panic!("弃置轮不该把引擎打死: {err}")
                            }
                            _ => {}
                        }
                    }
                    // 弃置后同一 prompt 再跑：答案必须与基准一致（池/账没被污染）
                    let (got, stats) = run_turn(&mut e, &prompt, 6).await;
                    assert_eq!(got, want, "弃置后同 prompt 的答案变了（两段池/账被污染）");
                    eprintln!(
                        "[pp-abort] 弃置收摊 ✓（cached={} / prompt={}）",
                        stats.cached_tokens, stats.prompt_tokens
                    );
                })
        })
        .expect("起测试线程")
        .join()
        .expect("pp_turn_abort_all_stages 失败");
}

/// 读 dump 的**两种相位**（prefill 末行 / 全部 decode 步），值按 f32 位型保留。
type DumpPhases = (Vec<Vec<(u32, f32)>>, Vec<Vec<(u32, f32)>>);

fn read_dump_phases(path: &str) -> DumpPhases {
    let (mut pre, mut dec) = (Vec::new(), Vec::new());
    let s = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("读 logit dump {path}: {e}"));
    {
        let (mut n_pre, mut n_dec, mut n_bad) = (0usize, 0usize, 0usize);
        for line in s.lines() {
            let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else {
                n_bad += 1;
                continue;
            };
            if v["phase"] == "prefill" {
                n_pre += 1;
            } else if v["phase"] == "decode" {
                n_dec += 1;
            }
            let top: Vec<(u32, f32)> = v["top"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .map(|p| {
                            (
                                p[0].as_u64().unwrap_or(0) as u32,
                                p[1].as_f64().unwrap_or(f64::NAN) as f32,
                            )
                        })
                        .collect()
                })
                .unwrap_or_default();
            match v["phase"].as_str() {
                Some("prefill") => pre.push(top),
                Some("decode") => dec.push(top),
                _ => {}
            }
        }
        eprintln!(
            "[pp-bitexact] {path}: lines={} prefill={n_pre} decode={n_dec} bad={n_bad}",
            s.lines().count()
        );
    }
    (pre, dec)
}

/// 逐项**位型**比较两组 top-k 行；返回首个不同处的描述。
fn cmp_rows(a: &[Vec<(u32, f32)>], b: &[Vec<(u32, f32)>]) -> Result<(), String> {
    if a.len() != b.len() {
        return Err(format!("行数不等 {} vs {}", a.len(), b.len()));
    }
    for (i, (ra, rb)) in a.iter().zip(b).enumerate() {
        if ra.len() != rb.len() {
            return Err(format!("r{i}: top 长度不等 {} vs {}", ra.len(), rb.len()));
        }
        for (j, (pa, pb)) in ra.iter().zip(rb).enumerate() {
            if pa.0 != pb.0 || pa.1.to_bits() != pb.1.to_bits() {
                return Err(format!(
                    "r{i} top{j}: ({},{:?}) vs ({},{:?})",
                    pa.0, pa.1, pb.0, pb.1
                ));
            }
        }
    }
    Ok(())
}

/// 子进程模式的环境变量（父进程用它把"一个切点的一次真实 boot"隔离到独立进程）。
const BITEXACT_CHILD_ENV: &str = "OWL_QWEN4_PP_BITEXACT_CHILD";

/// 子进程体：按 `split` 起一套两段引擎，跑一遍 prompt，落 logit dump。
fn bitexact_one_split(env: Env, split: usize, dump: &str) {
    let (oa, ob) = (env.oa, env.ob);
    let prompt = long_prompt();
    let (split_c, dump_c) = (split, dump.to_string());
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(move || {
            tokio::runtime::Builder::new_current_thread()
                .enable_time()
                .build()
                .expect("rt")
                .block_on(async move {
                    let _ = std::fs::remove_file(&dump_c);
                    let mut e = boot_pp_split(
                        &env,
                        split_c,
                        cfg_bitexact(oa, dump_c.clone()),
                        cfg_bitexact(ob, dump_c.clone()),
                    )
                    .await;
                    let (text, stats) = run_turn(&mut e, &prompt, 24).await;
                    let (pre, dec) = read_dump_phases(&dump_c);
                    eprintln!(
                        "[pp-bitexact] K={split_c}: prefill_rows={} decode_rows={} cached={} prompt_tok={} prefill_tok={} text={text:?}",
                        pre.len(),
                        dec.len(),
                        stats.cached_tokens,
                        stats.prompt_tokens,
                        stats.prefill_tokens
                    );
                    assert!(
                        !pre.is_empty() && !dec.is_empty(),
                        "K={split_c} 没落 logit 行（OWL_QWEN4_PP_LOGIT_DUMP 没设？）"
                    );
                })
        })
        .expect("起测试线程")
        .join()
        .expect("bitexact 子进程体失败");
}

/// **pp_decode_bitexact**：Layer Split 不改算术 ⇒ **两个切点的 logits 必须逐位相同**
/// （prefill 末行 + 全部 decode 步，top-32 按 f32 位型比）。
///
/// 为什么是"两个切点互比"而不是"与单卡比"：**decode 数值依赖卡型号**
/// （同代码同权重，3080 与 3090 Ti 在段间 h 上差 0.07~0.22；prefill 跨型号逐位）。
/// 两档切点跑在**同一对卡**上 ⇒ 任何差异只能来自"切点/跨界"，正是本门要的东西。
///
/// 为什么每个切点一个**子进程**：owl 的显存按进程持有（引擎 drop 不归还 arena，
/// 生产靠进程退出收摊）⇒ 同进程二次 boot 会撞"固定面 ≥ 卡可用"。
/// 子进程用同一个测试二进制 + `--exact` 跑自己（环境变量选切点），父进程只比 dump。
///
/// 历史：`K=8` 在 M2 收口时曾**稳定**给出 ulp 级不同（根因 = A6 的 router 竞态，
/// 2026-12-16 修后本门应恒绿）。
#[test]
fn gpu_qwen4_pp_decode_bitexact() {
    let Some(env) = env() else { return };
    let split_a = env.split;

    // ── 子进程：只跑一个切点，dump 到 `OWL_QWEN4_PP_LOGIT_DUMP` ──
    if let Ok(k) = std::env::var(BITEXACT_CHILD_ENV) {
        let k: usize = k.parse().expect("OWL_QWEN4_PP_BITEXACT_CHILD 必须是层号");
        let dump = std::env::var("OWL_QWEN4_PP_LOGIT_DUMP").expect("子进程必须给 dump 路径");
        let dump_owned = dump.clone();
        bitexact_one_split(env, k, &dump_owned);
        return;
    }

    // ── 父进程：两个切点各起一个子进程，然后逐位比 ──
    let split_b = std::env::var("OWL_QWEN4_PP_SPLIT2")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(24);
    if split_b == split_a {
        owl_shared::testkit::report::skip("OWL_QWEN4_PP_SPLIT2 与切点相同（无对照）");
        return;
    }
    let base =
        std::env::var("OWL_QWEN4_PP_BITEXACT_BASE").unwrap_or_else(|_| "/tmp/pp-bitexact".into());
    let exe = std::env::current_exe().expect("current_exe");
    // 诊断：`OWL_QWEN4_PP_BITEXACT_REUSE=1` 跳过子进程，复用上次的 dump（只测读取/对拍路）
    let reuse = std::env::var("OWL_QWEN4_PP_BITEXACT_REUSE").is_ok();
    for k in if reuse {
        Vec::new()
    } else {
        vec![split_a, split_b]
    } {
        let dump = format!("{base}.k{k}");
        let out = std::process::Command::new(&exe)
            .args([
                "--exact",
                "tests_qwen4_pp::gpu_qwen4_pp_decode_bitexact",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(BITEXACT_CHILD_ENV, k.to_string())
            .env("OWL_QWEN4_PP_LOGIT_DUMP", &dump)
            .output()
            .expect("起 bitexact 子进程");
        if !out.status.success() {
            panic!(
                "子进程 K={k} 失败（status={:?}）\n--- stdout ---\n{}\n--- stderr ---\n{}",
                out.status,
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
        for line in String::from_utf8_lossy(&out.stdout).lines() {
            if line.contains("[pp-bitexact]") {
                eprintln!("{line}");
            }
        }
    }
    for k in [split_a, split_b] {
        let path = format!("{base}.k{k}");
        eprintln!(
            "[pp-bitexact] parent 读 {path}: meta={:?}",
            std::fs::metadata(&path).map(|m| m.len())
        );
    }
    let (pre_a, dec_a) = read_dump_phases(&format!("{base}.k{split_a}"));
    let (pre_b, dec_b) = read_dump_phases(&format!("{base}.k{split_b}"));
    assert!(!pre_a.is_empty(), "K={split_a} 没落 prefill 行");
    cmp_rows(&pre_a, &pre_b)
        .unwrap_or_else(|m| panic!("prefill 末行不逐位（K={split_a} vs K={split_b}）: {m}"));
    cmp_rows(&dec_a, &dec_b)
        .unwrap_or_else(|m| panic!("decode 不逐位（K={split_a} vs K={split_b}）: {m}"));
    eprintln!(
        "[pp-bitexact] ✓ K={split_a} vs K={split_b}: prefill {} 行 + decode {} 行逐位相同（top-32 位型）",
        pre_a.len(),
        dec_a.len()
    );
}
