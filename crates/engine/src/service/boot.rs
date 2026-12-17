//! **引擎 init（装配 + 装载 + 启动）** —— 2026-11-15 P1 自 `apps/server` 下沉。
//!
//! 原实现散在 `apps/server/src/main.rs`（`engine_of` / `engine_of_tp` /
//! `load_shard` / `executor_main`）+ `config.rs`（选卡）。下沉后：
//!
//! ```text
//! 选卡 → 卡锁 → 单卡/TP 装配 → 装载（TP 双线程并行）→ run → 武装调试门 → ready
//! ```
//!
//! 线程纪律：本函数**在引擎线程内**跑（`EngineService::boot` spawn 的那条）；
//! `Engine` 非 Send，建/泵/销毁必须同线程。失败 = 结构化 `Err` 经
//! `ready` 交回 `boot`（server 不参与任何装配细节）。

use std::path::PathBuf;

use owl_iface::contract::ModelError;

use super::devices::{resolve_devices, Devices};
use crate::engine::{EngineBuilder, EngineConfig};
use crate::Result;
use crate::{LoadArm, LoadIntent, LoadedModel, TpEngine, TpOpts};

/// `[parallel]` + 站点面（选卡所需的全部输入）。
#[derive(Clone, Debug)]
pub struct DeviceOpts {
    pub parallel: owl_shared::config::ParallelCfg,
    pub gpu_min_free_ratio: f64,
    /// 卡锁身份（端口/角色；仅日志与冲突提示用）
    pub lock_port: u16,
    pub lock_role: Option<String>,
}

/// 一次 boot 的完整输入（server 侧只做字段搬运，零装配逻辑）。
#[derive(Clone, Debug)]
pub struct BootSpec {
    pub devices: DeviceOpts,
    /// 引擎旋钮（`device_ordinal` 由 boot 逐 rank 回填）
    pub engine: EngineConfig,
    pub model: PathBuf,
    /// 装载面事实（臂/意图由引擎自己换算 —— 白名单只在这里判）
    pub format: owl_shared::config::ModelFormat,
    pub qwen4_ple: bool,
    /// Paged Experts 的每层槽数（None = 未给；与 `paged_experts_residency` 二选一）。
    pub paged_experts_slots: Option<usize>,
    /// `[store.moe] residency`：驻留比例（装载器按 `num_experts` 换算成槽数）。
    pub paged_experts_residency: Option<f32>,
    /// `[store.moe] allow_partial_numeric_risk`：`residency < 1.0` 且无 CPU 腿时的
    /// 逃生门（默认 false ⇒ 拒启）。见下方数值护栏。
    pub moe_allow_partial_numeric_risk: bool,
    /// `[store.ple] table`：PLE 表落地（pinned / mmap）。
    pub ple_table: owl_shared::config::PleTableTier,
    /// `[store.moe] evict`：槽驱逐策略（lru / lfu）。
    pub moe_evict: owl_shared::config::MoeEvict,
    /// `[store.moe] profile`：按热度放置的 STRP profile（空 = 关）。
    pub moe_profile: String,
    /// `[store.moe] heat_dump`：在线热度档落点（空 = 关）。
    pub moe_heat_dump: String,
    /// `[store.moe] ring_slots`：第二刀 prefill ring 槽数（0 = 关）。
    pub moe_ring_slots: usize,
    /// `[store.moe] adaptive`：turn 边界 decayed-LFU 重平衡（P1）。
    pub moe_adaptive: owl_models::layers::qwen4::moe::paged::AdaptiveCfg,
    /// `[store.moe] pcie_frac`：有桥时 miss 的 PCIe 车道份额（0..1）。
    pub moe_pcie_frac: f32,
    /// `[store.moe] cpu_*`（P2；None = 纯 GPU）。
    pub moe_cpu: Option<crate::PagedCpuCfg>,
    pub quant: owl_shared::config::QuantScheme,
    pub head_quant: owl_shared::config::HeadQuant,
    pub embed_quant: owl_shared::config::EmbedQuant,
    /// Qwen4 稠密主干量化（F16 / I8W）。
    pub dense_quant: owl_shared::config::DenseQuant,
    /// TP 拓扑/通信档（`TpOpts` 的换算也归引擎）
    pub tp_ar: owl_shared::config::TpArMode,
    pub tp_comm: owl_shared::config::TpCommMode,
    pub tp_ar_f8: bool,
    /// `runtime.tp_vocab_split`（装载面）
    pub tp_vocab_split: bool,
    /// 调试门（boot 完成后武装；`Off` = 不碰）
    pub step_gate: StepGate,
    pub perf_dump: Option<PathBuf>,
    /// 请求通道深度
    pub channel_capacity: usize,
}

/// 单步/粘滞调试门（原 `[probes] step_gate*`；武装点在 **run 之后**）
#[derive(Clone, Copy, Debug, Default)]
pub struct StepGate {
    pub mode: owl_shared::stepgate::StepMode,
    pub ms: u64,
    pub us: u64,
    pub every: u64,
}

/// boot 完成回执（日志/诊断面用；server 不消费内部字段）
#[derive(Clone, Debug)]
pub struct Booted {
    pub devices: Devices,
    pub capture: String,
}

/// **选卡**（引擎线程内调用；失败 = 结构化 Err）。
pub fn resolve(spec: &BootSpec) -> Result<Devices> {
    resolve_devices(&spec.devices.parallel, spec.devices.gpu_min_free_ratio)
        .map_err(ModelError::Msg)
}

/// **装配 + 装载 + run**（引擎线程内调用；失败 = 结构化 Err）。
pub async fn assemble(
    spec: &BootSpec,
    devices: &Devices,
) -> Result<(crate::Engine<crate::GpuFace>, Booted)> {
    let pipeline = spec.devices.parallel.mode == owl_shared::config::ParallelMode::Pipeline;
    let t0 = std::time::Instant::now();
    let world = devices.world();
    // **装载白名单在此判死**（非白名单组合 = boot 期拒，不等到装载到一半才报缺键）；
    // 臂 → 计划 / 头表覆盖 → LoadIntent 的换算也在这里（server 不再知道这些）。
    let arm =
        crate::load_arm_of(spec.format, spec.quant).map_err(|e| ModelError::Msg(e.to_string()))?;
    let intent = crate::LoadIntent::of(arm, spec.head_quant, spec.embed_quant);
    let tp = TpOpts {
        ar_f8: spec.tp_ar_f8,
        ar_fused: spec.tp_ar.uses_fused(),
        ar2: spec.tp_ar.uses_ar2(),
        ar2_push: spec.tp_ar.uses_ar2_push(),
        comm: spec.tp_comm,
    };
    owl_shared::log_info!("boot", "装载臂 = {}", arm.name());
    if arm == LoadArm::F16Base {
        owl_shared::log_info!(
            "boot",
            "[model] safetensors × w4a16 按 f16/bf16 基线装载(G128 pack-quantized 档待接线,届时按键面探测分流)"
        );
    }
    let engine_cfg = |ordinal: usize| -> EngineConfig {
        let mut c = spec.engine.clone();
        c.device_ordinal = ordinal;
        c
    };
    let mut phase_used: Option<u64> = None;
    let running = if pipeline {
        // **Layer Split（pipeline）**（2026-12-13 M2）：两段装配（首段/末段）。
        assemble_pipeline(spec, devices, arm, &intent).await?
    } else {
        match world {
            // ── 单卡档（装载 = 恒等分片，与 TP 走同一个 load_shard）──────────
            1 => {
                let mut engine = EngineBuilder::new(engine_cfg(devices.device()))?;
                vram_phase("engine:context", engine.mem_info().await, &mut phase_used);
                owl_shared::log_info!("boot", "设备绑定 {:.2}s", t0.elapsed().as_secs_f32());
                let model = load_shard(spec, arm, &intent, &mut engine, 0, 1, None).await?;
                owl_shared::log_info!(
                    "boot",
                    "权重/tokenizer/rope 装载 {:.2}s",
                    t0.elapsed().as_secs_f32()
                );
                vram_phase("engine:weights", engine.mem_info().await, &mut phase_used);
                let running = engine.run(model).await?;
                owl_shared::log_info!(
                    "boot",
                    "引擎装配(run)总计 {:.2}s",
                    t0.elapsed().as_secs_f32()
                );
                running
            }
            // ── TP 档（world = 2；rank 序 = devices 列表序）────────────────────
            2 => {
                let ord = devices.ordinals();
                let mut engine0 = EngineBuilder::new(engine_cfg(ord[0]))?;
                vram_phase("engine:context", engine0.mem_info().await, &mut phase_used);
                // rank1 的账本/设备序**在装载前**从 rank0 接过（装载即发事件）
                let mut engine1 =
                    EngineBuilder::new_with_ledger(engine_cfg(ord[1]), engine0.ledger_cell(), 1)?;
                let (join0, join1) = std::thread::scope(|scope| {
                    let h0 = scope
                        .spawn(|| load_rank(spec, arm, &intent, &mut engine0, 0, 2, None, "rank0"));
                    let h1 = scope
                        .spawn(|| load_rank(spec, arm, &intent, &mut engine1, 1, 2, None, "rank1"));
                    (h0.join(), h1.join())
                });
                let model0 =
                    join0.map_err(|_| ModelError::Msg("TP rank0 装载线程 panic".into()))??;
                let model1 =
                    join1.map_err(|_| ModelError::Msg("TP rank1 装载线程 panic".into()))??;
                vram_phase(
                    "engine:tp-weights",
                    engine0.mem_info().await,
                    &mut phase_used,
                );
                owl_shared::log_info!(
                    "boot",
                    "TP2 分片装载(rank0 ordinal {} / rank1 ordinal {}):{:.2}s",
                    ord[0],
                    ord[1],
                    t0.elapsed().as_secs_f32()
                );
                let tp = TpEngine::assemble_with(vec![engine0, engine1], vec![model0, model1], tp)
                    .await?;
                if spec.tp_ar_f8 {
                    owl_shared::log_info!(
                        "boot",
                        "TP2 **AR fp8 载荷档**已开(runtime.tp_ar_f8):载荷 e4m3(1.031×)"
                    );
                }
                owl_shared::log_info!(
                    "boot",
                    "TP2 装配完成(分档 + staging 握手 + 双 rank 图捕获):{:.2}s",
                    t0.elapsed().as_secs_f32()
                );
                let running = tp.run().await?;
                owl_shared::log_info!(
                    "boot",
                    "引擎装配(run)总计 {:.2}s",
                    t0.elapsed().as_secs_f32()
                );
                running
            }
            // config 层只放 1/2；到这里 = 内部不变量破了 ⇒ 响亮拒，不静默降级
            n => {
                return Err(ModelError::Msg(format!(
                    "设备束 world = {n} 不受支持(单卡 1 / TP 2;config 层守门漏了)"
                )))
            }
        }
    };
    // 调试门武装：**必须在 run 之后**（boot 期 warmup/图捕获也跑解释器，
    // 若一开始就 Single 会自锁；见 `owl_shared::stepgate` 模块头纪律 1）。
    if spec.step_gate.mode != owl_shared::stepgate::StepMode::Off {
        owl_shared::stepgate::configure_ex(
            spec.step_gate.mode,
            spec.step_gate.ms,
            spec.step_gate.us,
            spec.step_gate.every,
        );
        owl_shared::log_info!(
            "boot",
            "调试门已武装:mode={} interval={}(ms={} us={}) every={}(状态面 GET /debug/step;发步 POST /debug/step/release/<n>)",
            spec.step_gate.mode.name(),
            if spec.step_gate.us > 0 {
                format!("{}us", spec.step_gate.us)
            } else {
                format!("{}ms", spec.step_gate.ms)
            },
            spec.step_gate.ms,
            spec.step_gate.us,
            spec.step_gate.every
        );
    }
    let capture = format!("{:?}", running.device.capture_outcome());
    Ok((
        running,
        Booted {
            devices: devices.clone(),
            capture,
        },
    ))
}

/// 单 rank 分片装载（TP 档两条线程并行调用；单卡 = 恒等分片）。
///
/// 每个装载线程自带 `current_thread` runtime（GPU 设备面在独立线程，不会被
/// 主泵阻塞）。
#[allow(clippy::too_many_arguments)] // 显式参数按契约展开
fn load_rank(
    spec: &BootSpec,
    arm: LoadArm,
    intent: &LoadIntent,
    engine: &mut EngineBuilder<owl_cuda::GpuClient>,
    rank: usize,
    world: usize,
    stage: Option<owl_models::formats::qwen4::StageRange>,
    tag: &'static str,
) -> Result<LoadedModel> {
    let t = std::time::Instant::now();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| ModelError::Msg(format!("TP {tag} loader runtime: {e}")))?;
    let out = rt.block_on(load_shard(spec, arm, intent, engine, rank, world, stage));
    owl_shared::log_info!(
        "boot",
        "TP2 {tag} 装载 {:.2}s{}",
        t.elapsed().as_secs_f32(),
        if out.is_ok() { "" } else { "(失败)" }
    );
    out
}

/// 单 rank 装载（`load_arm` 是唯一的臂 → 装载器分派点）。
async fn load_shard(
    spec: &BootSpec,
    arm: LoadArm,
    intent: &LoadIntent,
    engine: &mut EngineBuilder<owl_cuda::GpuClient>,
    rank: usize,
    world: usize,
    // **流水线段**（PP；`None` = 整模/TP）。
    stage: Option<owl_models::formats::qwen4::StageRange>,
) -> Result<LoadedModel> {
    let mut loader = engine
        .loader()
        .stage(stage)
        .slice(rank, world)
        .vocab_split(spec.tp_vocab_split)
        .ple_table(spec.ple_table)
        .head_plan(crate::head_plan_of(spec.head_quant))
        .dense_plan(crate::dense_plan_of(spec.dense_quant))
        .mtp(matches!(
            spec.engine.knobs.draft.family,
            owl_shared::config::SpecDraft::Mtp
        ));
    // **Qwen4 GGUF**（2026-12-13）：同一个 `format = gguf` 家族里按**文件架构**分家 ——
    // `qwen4exp` 走独立模型（HC/GDN-qkv-gate/QSA/PLE 全不同），其余走通用 GGUF 源。
    // 探针只读首片 KV（~ms）；不匹配则原路继续。
    if matches!(arm, LoadArm::Gguf(_)) {
        let arch = owl_models::formats::gguf::Gguf::open(&spec.model)
            .and_then(|g| g.arch().map(|a| a.to_string()))
            .map_err(|e| {
                ModelError::Msg(format!("GGUF 架构探针（{}）: {e}", spec.model.display()))
            })?;
        if arch == "qwen4exp" {
            owl_shared::log_info!(
                "boot",
                "[gguf] 架构 {arch} ⇒ Qwen4 GGUF 直读（PLE={}）",
                spec.qwen4_ple
            );
            return loader.load_qwen4_gguf(&spec.model, spec.qwen4_ple).await;
        }
    }
    if matches!(arm, LoadArm::Qwen4Fp8 | LoadArm::Qwen4Awq) {
        use owl_models::layers::qwen4::moe::paged::PagedQuant;
        use owl_shared::config::QuantScheme;
        let quant = match (arm, spec.quant) {
            (LoadArm::Qwen4Fp8, QuantScheme::Fp8) => PagedQuant::Fp8,
            // `w4a8` = 专家侧也走 int8 张量核（2026-12-06）；`w4a16` = 旧档基线。
            (LoadArm::Qwen4Awq, QuantScheme::W4a8) => PagedQuant::AwqG32A8,
            (LoadArm::Qwen4Awq, QuantScheme::W4a16) => PagedQuant::AwqG32,
            (LoadArm::Qwen4Fp8, q) => {
                return Err(ModelError::Msg(format!(
                    "Qwen4 FP8 档只接 quant = fp8，得到 {q:?}"
                )));
            }
            (LoadArm::Qwen4Awq, q) => {
                return Err(ModelError::Msg(format!(
                    "Qwen4 AWQ 档只接 quant = w4a8，得到 {q:?}"
                )));
            }
            _ => {
                return Err(ModelError::Msg(format!(
                    "Qwen4 装载:不支持的 (arm={arm:?}, quant={:?}) 组合",
                    spec.quant
                )));
            }
        };
        // ── **数值护栏（2026-12-17）**：`residency < 1.0` 且无 CPU 腿 ⇒ 拒启 ──
        //
        // 实测（同 build、41:00、`temperature=0`、纯文本 3 token）：
        //   全驻留 ⇒ `9*43+34` → `421`、`中国的首都是哪里` → `中国的首都是北京`；
        //   `residency=0.9` 或 `0.5`（+ `evict=lru`，无 cpu_share/cpu_bridge）
        //   ⇒ 同一问题答"胡话"（MoE 静默错值：无 NaN、无报错、无日志）。
        //
        // 为什么必须在 boot 拦：这类错误**没有任何运行时征候**，只有拿金标问题去问
        // 才会暴露；而 `residency<1` 的唯一用途是省显存（大分辨率视觉档）⇒ 一不小心
        // 整套性能/质量结论都建在错值上（本轮就发生过，见施工单 §7.24）。
        // 逃生门 = `[store.moe] allow_partial_numeric_risk = true`。
        if let Some(r) = spec.paged_experts_residency {
            if r < 1.0 && spec.moe_cpu.is_none() && !spec.moe_allow_partial_numeric_risk {
                return Err(ModelError::Msg(format!(
                    "[store.moe] residency = {r} < 1.0 且未开 CPU 腿（cpu_share/cpu_bridge）\
                     ⇒ MoE 会**静默算错**（实测 residency=0.9/0.5 时 `9*43+34` 答胡话，\
                     全驻留答 421）。修法三选一：①residency = 1.0；\
                     ②开 `[store.moe] cpu_share = true`（CPU 腿，另行验收）；\
                     ③确认要拿错值排障时显式给 `[store.moe] allow_partial_numeric_risk = true`"
                )));
            }
        }
        // 分档：给了槽数或比例 ⇒ Paged；都没给 ⇒ FP8 走全驻留档、AWQ 响亮拒。
        let paged = spec.paged_experts_slots.is_some() || spec.paged_experts_residency.is_some();
        return if paged {
            loader
                .load_qwen4_paged_with_cpu_adaptive(
                    &spec.model,
                    spec.qwen4_ple,
                    spec.paged_experts_slots.unwrap_or(0),
                    spec.paged_experts_residency,
                    quant,
                    spec.moe_evict,
                    &spec.moe_profile,
                    &spec.moe_heat_dump,
                    spec.moe_ring_slots,
                    spec.moe_cpu,
                    spec.moe_adaptive,
                    spec.moe_pcie_frac,
                )
                .await
        } else if matches!(arm, LoadArm::Qwen4Fp8) {
            loader
                .load_qwen4_with_ple(&spec.model, spec.qwen4_ple)
                .await
        } else {
            Err(ModelError::Msg(
                "Qwen4 AWQ 必须走 Paged Experts（[store.moe] enabled = true + residency|device_slots）"
                    .into(),
            ))
        };
    }
    loader.load_arm(&spec.model, arm, intent).await
}

/// boot 分相显存取证行（`[vram-phase]`；与引擎内 `VramPhase` 同一格式）。
fn vram_phase(tag: &str, info: Result<(u64, u64)>, last: &mut Option<u64>) {
    match info {
        Ok((free, total)) => {
            let used = total.saturating_sub(free);
            let delta = last.map(|p| used as i64 - p as i64).unwrap_or(0);
            owl_shared::log_info!(
                "vram-phase",
                "{tag}: used={:.1}MiB free={:.1}MiB delta={:+.1}MiB live={:.1}MiB",
                used as f64 / 1048576.0,
                free as f64 / 1048576.0,
                delta as f64 / 1048576.0,
                owl_shared::vram::live_bytes() as f64 / 1048576.0,
            );
            *last = Some(used);
        }
        Err(e) => owl_shared::log_info!("vram-phase", "{tag}: 查询失败({e})"),
    }
}

/// **Layer Split（PP）两段装配**（2026-12-13 M2）。
///
/// 段序：`ord[0]` = 首段（层 0..K），`ord[1]` = 末段（K..L，head/草稿）。
/// 主位 = 末段（`DeviceSet.dev`）—— logits/token/采样/step 输入表都不必改。
async fn assemble_pipeline(
    spec: &BootSpec,
    devices: &Devices,
    arm: LoadArm,
    intent: &LoadIntent,
) -> Result<crate::Engine<crate::GpuFace>> {
    use owl_models::formats::qwen4::StageRange;

    // **投机分卡 = M5**（2026-12-13）：PP v1 只跑无投机档。spec 的图族/草稿链
    // 归属要先分卡（verify/fold/propose/MTp）—— 未接线前必须响亮拒，
    // 不许“cfg 说 depth>0、执行面按 Off 跑”的静默失配。
    // **M5-a（2026-12-16）**：verify 图已按段拆开（首段只出 4 条流、末段吃流出
    // head+mtp_h）⇒ boot 期可以真捕获两段图；**轮内接线（M5-b）未完成**，
    // 由 `execute_spec_round` 对 PP 响亮拒。这里只保留"只接 MTP"这一条实质约束
    // （DFlash2 的 tap 跨界 = M6，配置层已拒）。
    if spec.format != owl_shared::config::ModelFormat::Gguf {
        return Err(ModelError::Msg(format!(
            "[pp] layer split v1 只接 format = \"gguf\"（实得 {:?}）",
            spec.format
        )));
    }
    let ord = devices.ordinals();
    if ord.len() != 2 {
        return Err(ModelError::Msg(format!(
            "[pp] layer split 需要 2 张卡（得 {}）",
            ord.len()
        )));
    }
    // 层数探测（GGUF KV；~ms，零权重）
    let l = {
        let src = owl_models::formats::qwen4::gguf_source::Qwen4GgufSource::open(&spec.model)
            .map_err(|e| ModelError::Msg(format!("[pp] GGUF 探测失败: {e}")))?;
        let l = src.kv().trunk_layers();
        if l == 0 {
            return Err(ModelError::Msg("[pp] GGUF trunk_layers = 0".into()));
        }
        l
    };
    let k = match &spec.devices.parallel.layer_split {
        owl_shared::config::LayerSplit::At(v) if v.len() == 1 => v[0],
        owl_shared::config::LayerSplit::At(_) => {
            return Err(ModelError::Msg(
                "[pp] layer_split v1 只接 1 个切点（2 段）".into(),
            ))
        }
        // `auto`（M2 临时）：按层数对半；M3 再换成按 free/字节账的搜索。
        owl_shared::config::LayerSplit::Auto => l / 2,
    };
    if k < 4 || l - k < 4 {
        return Err(ModelError::Msg(format!(
            "[pp] layer_split = {k} 越界：两段各至少 4 层（QSA 每 4 层一个），L={l}"
        )));
    }
    let stage_first = StageRange::new(0, k)?;
    let stage_last = StageRange::new(k, l - k)?;
    owl_shared::log_info!(
        "pp",
        "layer split: layers 0-{} (ord {}) + {}-{} (ord {})",
        k - 1,
        ord[0],
        k,
        l - 1,
        ord[1]
    );

    let mut cfg_first = spec.engine.clone();
    cfg_first.device_ordinal = ord[0];
    // **首段保留 depth，只关"草稿器"**（2026-12-16 M5）：`spec_runtime` 按
    // `SpecBootInput::staged_first` 判「有 depth、无草稿器」——verify 图照建
    // （ids → 4 条 h），草稿/head/接受在末段。旧的 `depth = 0` 会让调度面
    // `spec_rt.depth()==0` ⇒ **静默回落普通 decode**（实测 `spec.round` 一次不出现）。
    let mut cfg_last = spec.engine.clone();
    cfg_last.device_ordinal = ord[1];

    let mut engine_first = EngineBuilder::new(cfg_first)?;
    let mut engine_last = EngineBuilder::new_with_ledger(cfg_last, engine_first.ledger_cell(), 1)?;
    let t_load = std::time::Instant::now();
    let (join_first, join_last) = std::thread::scope(|scope| {
        let hf = scope.spawn(|| {
            load_rank(
                spec,
                arm,
                intent,
                &mut engine_first,
                0,
                1,
                Some(stage_first),
                "pp-first",
            )
        });
        let hl = scope.spawn(|| {
            load_rank(
                spec,
                arm,
                intent,
                &mut engine_last,
                0,
                1,
                Some(stage_last),
                "pp-last",
            )
        });
        (hf.join(), hl.join())
    });
    let model_first = join_first.map_err(|_| ModelError::Msg("pp 首段装载线程 panic".into()))??;
    let model_last = join_last.map_err(|_| ModelError::Msg("pp 末段装载线程 panic".into()))??;
    owl_shared::log_info!(
        "boot",
        "layer split 分段装载(首段 ord {} / 末段 ord {}):{:.2}s",
        ord[0],
        ord[1],
        t_load.elapsed().as_secs_f32()
    );
    crate::parallel::pp::assemble(
        vec![engine_last, engine_first],
        vec![model_last, model_first],
        spec.devices.parallel.stage_wait_ms,
    )
    .await
}
