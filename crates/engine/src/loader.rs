//! 模型装载面(ModelLoader;2026-10-01 拆分自 engine.rs §1)。
//!
//! 面向上层的模型加载器(经引擎的 face;spec 声明驱动):权重 +
//! tokenizer + rope 按 spec 装载为 [`LoadedModel`],错误在 load 边界
//! 落地(装载即校验)。
//!
//! **2026-11-04 clean-code 第三步**:`load_*` 六个入口的十二步重复流程收成
//! 一条 [`ModelLoader::load_source`];格式差异(声明/计划/词表/rope/视觉/
//! 草稿)由 [`ModelSource`] 回答(见 `owl_models::formats::model_source`),
//! 本文件不再认识 HF `/` GGUF 细节。
//!
//! metrics 装载分相 = **直用 API 恒开**(装载一次性路径,release 有
//! 数据;区别于热路径宏 debug 展开/release 零开销的双轨纪律,见
//! owl-shared metrics 模块)。

use std::path::Path;
use std::sync::Arc;

use owl_iface::contract::{DeviceClient, ModelError};
use owl_models::formats::load::{load_component, load_from_dir, LoadOpts};
use owl_models::formats::model_source::{
    DraftPolicy, GgufFileSource, HfDirSource, HfKind, HfSourceCfg, LoadPhases, ModelSource,
    PlanIntent, RopeFacts, VisionSource,
};
use owl_models::layers::rope::Rope;
use owl_models::layers::vision::VisionTower;
use owl_models::model::{CausalModel, Model, ModelSpec};
use owl_models::module::QuantPlan;
use owl_models::tokenizer::Tokenizer;
use owl_models::vlm::{Vlm, VlmCfg};

type Result<T> = std::result::Result<T, ModelError>;

/// Qwen3.5/3.8 族 rope 事实(表长 262144 / rotary 64 / θ 1e7)。
const ROPE_QWEN35: RopeFacts = RopeFacts {
    max_pos: 262_144,
    rotary_dim: 64,
    theta: 10_000_000.0,
};

/// 已装载模型(权重在设备 + tokenizer 解析 + rope 表;[`EngineBuilder::run`]
/// 的输入 —— EngineBuilder 见 engine.rs)
pub struct LoadedModel {
    pub(crate) model: Arc<dyn CausalModel>,
    pub(crate) tokenizer: Tokenizer,
    pub(crate) rope: Rope,
    pub(crate) spec: ModelSpec,
    /// 量化方案(环境真值;`EnvProvider.quant` 注入源)。
    /// **`None` = 逐张量计划**(GGUF 档:单一值表达不了 —— 型是**逐键**事实,
    /// 见 `PlanSource::Keyed`/`GgufPlan`;不许拿一个代表值糊过去)。
    pub(crate) quant_plan: Option<owl_models::module::QuantPlan>,
    /// MTP 头检查点目录(E5-M2b;Some = 检查点自带 mtp.*,spec 可选真草稿)
    pub(crate) mtp_dir: Option<std::path::PathBuf>,
    /// **视觉塔装配**(`[vision] enabled`;Some = 本档是 VLM)。
    /// 文本主干与 `model` **同一份 Arc**;塔是额外权重(每 rank 一份)。
    pub(crate) vlm: Option<std::sync::Arc<Vlm>>,
    /// PLE 大表装载事实（`Some` = 引擎 boot 期装 pinned host 表）
    pub(crate) ple: Option<PleLoad>,
    /// **MoE 专家分布事实**（`Some` = 本档有 paged 专家 bank；boot 交给 store 登账）
    pub(crate) moe: Option<MoeLoad>,
}

/// **MoE bank 的装载事实**（实测字节 + 初始放置）。
///
/// 为什么由 loader 交出、由 store 记：bank 是 loader 建的（只有它有源与槽），
/// 而"多少在显存 / 多少在 host / 下一步换谁"属于**账房**（要和 KV、快照抢同一张卡）。
#[derive(Clone, Debug)]
pub(crate) struct MoeLoad {
    pub geom: owl_store::MoeGeom,
    /// **实测**显存字节（bank 构建期累加，不是"专家数×平均"）。
    pub device_bytes: usize,
    /// **实测** host 字节（K=E 档 = 0：host 字段只是设备槽的别名）。
    pub host_bytes: usize,
    /// `placement[layer][slot]` = 该槽上的专家（K=E 档 = `0..K`）。
    pub placement: Vec<Vec<u32>>,
}

/// **PLE 大表的装载事实**（2026-12-05）：`Some` = 引擎 boot 期要把
/// `ple_embedding.ngram_embedding.shard_*` 流式装进 pinned host 段。
///
/// 为什么放在 rank 件而不是模型里：表不是模型层的权重（不进 `Loadable`），
/// 它的消费者是**引擎每步的查表器**；目录是装载期事实，boot 不再解析配置。
#[derive(Clone, Debug)]
pub struct PleLoad {
    pub dir: std::path::PathBuf,
    /// **GGUF 档**：`Some(首片)` ⇒ 表在 gguf 里（`per_layer_token_embd`，IQ4_NL），
    /// 装载器走 `GgufPleTable`（零分配，每步 host gather 行字节 + 设备解量化）。
    pub gguf: Option<std::path::PathBuf>,
    pub cfg: owl_models::ple::config::PleCfg,
    /// 检查点自带的 n-gram 布局（三块 I64 buffer；**真值**，不用 `synthesize`）
    pub layout: owl_models::ple::hash::NgramLayout,
    /// 表落地方式（`[store.ple] table`；pinned / mmap）。
    pub table: owl_shared::config::PleTableTier,
}

/// **rank 侧模型件**(TP 装配面):`LoadedModel` 去掉 tokenizer ——
/// tokenizer 是 host 侧唯一物(两侧各留一份纯浪费);其余件每 rank 各一份。
pub(crate) struct RankModel {
    pub(crate) model: Arc<dyn CausalModel>,
    pub(crate) rope: Rope,
    /// **分片 spec**(形状单源;与设备池/层同源)
    pub(crate) spec: ModelSpec,
    /// 量化方案(环境真值;`EnvProvider.quant` 注入源;`None` = 逐张量,见 [`LoadedModel`])
    pub(crate) quant_plan: Option<owl_models::module::QuantPlan>,
    /// MTP 头检查点目录(E5-M2b;Some = 检查点自带 mtp.*)
    pub(crate) mtp_dir: Option<std::path::PathBuf>,
    /// 视觉塔装配(Some = VLM;文本主干与 `model` 同 Arc)
    pub(crate) vlm: Option<std::sync::Arc<Vlm>>,
    /// PLE 大表装载事实(Some = 本档 PLE 开启且检查点带表)
    pub(crate) ple: Option<PleLoad>,
    /// **MoE bank 装载事实**（Some = 本档有 paged 专家；boot 交给 store 登账）
    pub(crate) moe: Option<MoeLoad>,
}

impl LoadedModel {
    /// 量化方案(装配期护栏消费面;S6 2026-10-17:TP 档暂不支持量化档,
    /// 见 `parallel/tp.rs` 的 ④ 护栏与 `docs/devlog/comm/tp2-design.md`）。
    pub fn quant_plan(&self) -> Option<owl_models::module::QuantPlan> {
        self.quant_plan
    }

    /// 拆件:`(rank 侧模型件, tokenizer)`。
    pub(crate) fn into_parts(self) -> (RankModel, Tokenizer) {
        let LoadedModel {
            model,
            tokenizer,
            rope,
            spec,
            quant_plan,
            mtp_dir,
            vlm,
            ple,
            moe,
        } = self;
        (
            RankModel {
                model,
                rope,
                spec,
                quant_plan,
                mtp_dir,
                vlm,
                ple,
                moe,
            },
            tokenizer,
        )
    }
}

/// 面向上层的模型加载器(经引擎的 face;spec 声明驱动)
/// **CPU+GPU 协同配置**（P2；`[store.moe] cpu_*` 的引擎侧投影）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PagedCpuCfg {
    pub gpu_experts: usize,
    pub max_deferred: usize,
    pub threads: usize,
    pub math: owl_shared::config::MoeCpuMath,
    /// `true` = graph 内 CpuBridge（host-mapped req/done）；`false` = P2 host-op share。
    pub bridge: bool,
    /// bridge 每层 CPU entry 预算；0 = 全部 miss。
    pub bridge_max: usize,
    /// **prefill CPU share**：ring.host_experts 尾部这一比例交 CPU（0 = 关）。
    pub prefill_share: f32,
    /// prefill CPU share 的 chunk 上限（token 数）。
    pub prefill_max_t: usize,
}

/// 默认 CPU worker 数：逻辑核/2（物理核）留 1 个给 host/GPU 发射。
fn default_cpu_threads() -> usize {
    let logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2);
    (logical / 2).saturating_sub(1).max(1)
}

/// 把 CPU share 绑定到已建好的 PagedRuntime（每层一个 CpuShareLayer）。
fn attach_cpu_share(
    runtime: &mut owl_models::layers::qwen4::moe::paged::PagedRuntime,
    cpu: PagedCpuCfg,
    tp_rank: usize,
) -> Result<()> {
    use owl_models::layers::qwen4::moe::cpu_pool::{CpuExpertMath, CpuPool, CpuShareLayer};
    use owl_models::layers::qwen4::moe::paged::PagedHost;
    use std::sync::Arc;

    if cpu.gpu_experts == 0 || cpu.gpu_experts >= runtime.spec.experts {
        return Err(ModelError::Msg(format!(
            "[store.moe] cpu_gpu_experts={} 必须在 [1, {})",
            cpu.gpu_experts, runtime.spec.experts
        )));
    }
    if cpu.gpu_experts != runtime.spec.slots {
        return Err(ModelError::Msg(format!(
            "[store.moe] cpu_gpu_experts={} 必须等于 device_slots={}（GPU 子 bank 与 CPU 分界同源）",
            cpu.gpu_experts, runtime.spec.slots
        )));
    }
    // CPU 只在 TP rank0 算；rank1 仍用同一 N 槽 GPU 子 bank，CPU 区 expert
    // 由 paged copy 从 host 搬（与 rank0 的 CPU 结果在 AR 后等价）。
    if tp_rank != 0 {
        return Ok(());
    }
    let threads = if cpu.threads == 0 {
        default_cpu_threads()
    } else {
        cpu.threads
    };
    let math = match cpu.math {
        owl_shared::config::MoeCpuMath::F32 => CpuExpertMath::F32,
        owl_shared::config::MoeCpuMath::I8 => CpuExpertMath::I8,
    };
    let pool = Arc::new(CpuPool::new_with_math(threads, math).map_err(ModelError::Msg)?);
    let n = runtime.layers.len();
    for (i, layer) in runtime.layers.iter_mut().enumerate() {
        let PagedHost::Awq(bank) = &layer.host else {
            return Err(ModelError::Msg(
                "[store.moe] cpu_share 第一版只接 AWQ host bank".into(),
            ));
        };
        let ptrs = bank.cpu.ok_or_else(|| {
            ModelError::Msg(format!(
                "[store.moe] cpu_share: 层 {i} 没有 CPU host bank（K=E 别名档必须强制 resident=false）"
            ))
        })?;
        // 最后一层强制 0（SGLang 同款）：避免末层 CPU 尾巴拉长整轮。
        let max_deferred = if i + 1 == n { 0 } else { cpu.max_deferred };
        layer.cpu_share = Some(
            CpuShareLayer::new(
                i,
                Arc::clone(&pool),
                ptrs,
                cpu.gpu_experts,
                max_deferred,
                tp_rank,
            )
            .map_err(ModelError::Msg)?,
        );
    }
    owl_shared::log_info!(
        "boot",
        "[store.moe] cpu_share: gpu_experts={} / threads={} / math={:?} / max_deferred={}（末层 0）",
        cpu.gpu_experts,
        threads,
        cpu.math,
        cpu.max_deferred
    );
    Ok(())
}

async fn bridge_host_alloc<D: DeviceClient>(
    face: &mut D,
    layer: usize,
    name: &str,
    bytes: usize,
) -> Result<(owl_iface::contract::Bytes, u64)> {
    face.host_alloc(bytes, format!("cpu-bridge.{layer}.{name}"))
        .await
}

/// **graph 内 CPU-miss 桥装载**（2026-12-13）。
///
/// 每层分配 host-mapped：req/done/n/err/ok + expert/row/weight/x/parts。
/// 全部在 capture 前完成；dispatcher 只轮询 req，不碰 TensorOps/GPU。
async fn attach_cpu_bridge<D: DeviceClient>(
    face: &mut D,
    runtime: &mut owl_models::layers::qwen4::moe::paged::PagedRuntime,
    cpu: PagedCpuCfg,
    hidden: usize,
    top_k: usize,
    tp_rank: usize,
) -> Result<()> {
    use owl_iface::contract::Dtype;
    use owl_models::layers::qwen4::moe::cpu_bridge::{
        CpuBridgeLayer, CpuBridgeRuntime, PrefillScratch, PrefillShare, CPU_BRIDGE_MAX_T,
    };
    use owl_models::layers::qwen4::moe::cpu_pool::{CpuExpertMath, CpuPool};
    use owl_models::layers::qwen4::moe::cpu_row_pool::ExpertTable;
    use owl_models::layers::qwen4::moe::paged::PagedHost;
    use owl_models::TensorOps;

    if tp_rank != 0 {
        return Err(ModelError::Msg(
            "[store.moe] cpu_bridge 第一版只接单卡 rank0（TP rank1 的 mask 会不一致）".into(),
        ));
    }
    if hidden == 0 || top_k == 0 {
        return Err(ModelError::Msg(format!(
            "[store.moe] cpu_bridge: hidden={hidden} top_k={top_k} 非法"
        )));
    }
    if cpu.gpu_experts != runtime.spec.slots {
        return Err(ModelError::Msg(format!(
            "[store.moe] cpu_bridge: cpu_gpu_experts={} 必须等于 device_slots={}",
            cpu.gpu_experts, runtime.spec.slots
        )));
    }
    if cpu.gpu_experts == 0 || cpu.gpu_experts >= runtime.spec.experts {
        return Err(ModelError::Msg(format!(
            "[store.moe] cpu_bridge: cpu_gpu_experts={} 必须在 [1, {})",
            cpu.gpu_experts, runtime.spec.experts
        )));
    }
    if runtime.spec.rank.is_some()
        && runtime.spec.evict != owl_models::layers::qwen4::moe::paged::EvictPolicy::Static
    {
        return Err(ModelError::Msg(
            "[store.moe] cpu_bridge 阈值 mask 只支持 id 前缀；配 profile 请用 evict=static".into(),
        ));
    }
    let threads = if cpu.threads == 0 {
        default_cpu_threads()
    } else {
        cpu.threads
    };
    let math = match cpu.math {
        owl_shared::config::MoeCpuMath::F32 => CpuExpertMath::F32,
        owl_shared::config::MoeCpuMath::I8 => CpuExpertMath::I8,
    };
    if math != CpuExpertMath::I8 {
        // **响亮拒绝**：bridge 的行并行路径只实现 per-group int8 量化
        // （`QuantAct` + `gemv_i8_rows_view_into`）。旧 `CpuJob` 的 f32 臂
        // 已随 T>1 合并被删除（2026-12-18，见 cpu_bridge 头注）。
        return Err(ModelError::Msg(
            "[store.moe] cpu_bridge 只支持 cpu_math=\"i8\"（行并行核是 int8 量化路径；\
             f32 臂已随 T>1 合并删除，别静默降级）"
                .into(),
        ));
    }
    let pool = Arc::new(CpuPool::new_with_math(threads, math).map_err(ModelError::Msg)?);
    let max_entries = CPU_BRIDGE_MAX_T * top_k;
    let bridge_max = cpu.bridge_max;
    // **prefill CPU share 的共享 host 缓冲**（全层共用一份；流序保证同一时刻
    // 至多一层在飞，见 `PrefillShare` 头注）。只在 prefill_share > 0 时分配。
    let prefill = if cpu.prefill_share > 0.0 {
        if !hidden.is_multiple_of(32) {
            return Err(ModelError::Msg(format!(
                "[store.moe] prefill_share: hidden={hidden} 必须是 32 的整倍"
            )));
        }
        let max_t = cpu.prefill_max_t.max(1);
        let pf_entries = max_t * top_k;
        let groups = hidden / 32;
        let (wb, wh) = bridge_host_alloc(face, 0, "prefill.weight", pf_entries * 4).await?;
        let (eb, eh) = bridge_host_alloc(face, 0, "prefill.expert", pf_entries * 4).await?;
        let (xqb, xqh) = bridge_host_alloc(face, 0, "prefill.xq_x", max_t * hidden).await?;
        let (xsb, xsh) = bridge_host_alloc(face, 0, "prefill.xq_scale", max_t * groups * 4).await?;
        let (xub, xuh) = bridge_host_alloc(face, 0, "prefill.xq_sum", max_t * groups * 4).await?;
        let (pb, ph) = bridge_host_alloc(face, 0, "prefill.parts", pf_entries * hidden * 4).await?;
        for (addr, bytes) in [
            (wh, pf_entries * 4),
            (eh, pf_entries * 4),
            (xqh, max_t * hidden),
            (xsh, max_t * groups * 4),
            (xuh, max_t * groups * 4),
            (ph, pf_entries * hidden * 4),
        ] {
            // SAFETY: 每段都是本函数刚 host_alloc 的 owner 段，长度按分配参数。
            unsafe { std::ptr::write_bytes(addr as *mut u8, 0, bytes) };
        }
        Some(Arc::new(PrefillShare {
            max_t,
            max_entries: pf_entries,
            hidden,
            groups,
            weight: TensorOps::of_block(wb.id, Dtype::F32, vec![pf_entries]),
            expert: TensorOps::of_block(eb.id, Dtype::U32, vec![pf_entries]),
            xq_x: TensorOps::of_block(xqb.id, Dtype::I8, vec![max_t, hidden]),
            xq_scale: TensorOps::of_block(xsb.id, Dtype::F32, vec![max_t, groups]),
            xq_sum: TensorOps::of_block(xub.id, Dtype::U32, vec![max_t, groups]),
            parts: TensorOps::of_block(pb.id, Dtype::F32, vec![pf_entries, hidden]),
            host_weight: wh as usize,
            host_expert: eh as usize,
            host_xq_x: xqh as usize,
            host_xq_scale: xsh as usize,
            host_xq_sum: xuh as usize,
            host_parts: ph as usize,
            scratch: std::sync::Mutex::new(PrefillScratch::default()),
        }))
    } else {
        None
    };
    let mut bridges = Vec::with_capacity(runtime.layers.len());

    for (i, layer) in runtime.layers.iter_mut().enumerate() {
        let PagedHost::Awq(bank) = &layer.host else {
            return Err(ModelError::Msg(
                "[store.moe] cpu_bridge 第一版只接 AWQ host bank".into(),
            ));
        };
        let ptrs = bank.cpu.ok_or_else(|| {
            ModelError::Msg(format!("[store.moe] cpu_bridge: 层 {i} 没有 CPU host bank"))
        })?;
        let (req_b, req_h) = bridge_host_alloc(face, i, "req", 4).await?;
        let (done_b, done_h) = bridge_host_alloc(face, i, "done", 4).await?;
        let (n_b, n_h) = bridge_host_alloc(face, i, "n", 4).await?;
        let (err_b, err_h) = bridge_host_alloc(face, i, "err", 4).await?;
        let (ok_b, ok_h) = bridge_host_alloc(face, i, "ok", 4).await?;
        let (ex_b, ex_h) = bridge_host_alloc(face, i, "expert", max_entries * 4).await?;
        let (row_b, row_h) = bridge_host_alloc(face, i, "row", max_entries * 4).await?;
        let (w_b, w_h) = bridge_host_alloc(face, i, "weight", max_entries * 4).await?;
        let (x_b, x_h) = bridge_host_alloc(face, i, "x", CPU_BRIDGE_MAX_T * hidden * 4).await?;
        let (parts_b, parts_h) =
            bridge_host_alloc(face, i, "parts", max_entries * hidden * 4).await?;
        for (addr, bytes) in [
            (req_h, 4),
            (done_h, 4),
            (n_h, 4),
            (err_h, 4),
            (ok_h, 4),
            (ex_h, max_entries * 4),
            (row_h, max_entries * 4),
            (w_h, max_entries * 4),
            (x_h, CPU_BRIDGE_MAX_T * hidden * 4),
            (parts_h, max_entries * hidden * 4),
        ] {
            // SAFETY: 每段都是本函数刚 `host_alloc` 的 owner 段，长度按分配参数。
            unsafe { std::ptr::write_bytes(addr as *mut u8, 0, bytes) };
        }
        let b = Arc::new(CpuBridgeLayer {
            layer: i,
            gpu_experts: cpu.gpu_experts,
            hidden,
            top_k,
            max_entries,
            max_t: CPU_BRIDGE_MAX_T,
            ptrs,
            expert_desc: ExpertTable::build(&ptrs).map_err(ModelError::Msg)?,
            max_cpu: bridge_max,
            req: TensorOps::of_block(req_b.id, Dtype::U32, vec![1]),
            done: TensorOps::of_block(done_b.id, Dtype::U32, vec![1]),
            n: TensorOps::of_block(n_b.id, Dtype::U32, vec![1]),
            err: TensorOps::of_block(err_b.id, Dtype::U32, vec![1]),
            ok: TensorOps::of_block(ok_b.id, Dtype::U32, vec![1]),
            expert: TensorOps::of_block(ex_b.id, Dtype::U32, vec![max_entries]),
            row: TensorOps::of_block(row_b.id, Dtype::U32, vec![max_entries]),
            weight: TensorOps::of_block(w_b.id, Dtype::F32, vec![max_entries]),
            x: TensorOps::of_block(x_b.id, Dtype::F32, vec![CPU_BRIDGE_MAX_T, hidden]),
            parts: TensorOps::of_block(parts_b.id, Dtype::F32, vec![max_entries, hidden]),
            host_req: req_h as usize,
            host_done: done_h as usize,
            host_n: n_h as usize,
            host_err: err_h as usize,
            host_expert: ex_h as usize,
            host_row: row_h as usize,
            host_weight: w_h as usize,
            host_x: x_h as usize,
            host_parts: parts_h as usize,
            stat_n: std::sync::atomic::AtomicU64::new(0),
            stat_ns: std::sync::atomic::AtomicU64::new(0),
            stat_max_ns: std::sync::atomic::AtomicU64::new(0),
            stat_entries: std::sync::atomic::AtomicU64::new(0),
            stat_entries_t1: std::sync::atomic::AtomicU64::new(0),
            stat_distinct: std::sync::atomic::AtomicU64::new(0),
            stat_n_t1: std::sync::atomic::AtomicU64::new(0),
            stat_entries_tn: std::sync::atomic::AtomicU64::new(0),
            stat_n_tn: std::sync::atomic::AtomicU64::new(0),
            host_scratch: std::sync::Mutex::new(Default::default()),
            stat_meta_ns: std::sync::atomic::AtomicU64::new(0),
            stat_xcopy_ns: std::sync::atomic::AtomicU64::new(0),
            stat_xq_ns: std::sync::atomic::AtomicU64::new(0),
            stat_works_ns: std::sync::atomic::AtomicU64::new(0),
            stat_qa_ns: std::sync::atomic::AtomicU64::new(0),
            stat_mk0_ns: std::sync::atomic::AtomicU64::new(0),
            stat_p0_ns: std::sync::atomic::AtomicU64::new(0),
            stat_mk1_ns: std::sync::atomic::AtomicU64::new(0),
            stat_p1_ns: std::sync::atomic::AtomicU64::new(0),
            stat_parts_ns: std::sync::atomic::AtomicU64::new(0),
            prefill: prefill.clone(),
        });
        layer.cpu_bridge = Some(Arc::clone(&b));
        bridges.push(b);
    }

    let bridge = CpuBridgeRuntime::start(pool, bridges).map_err(ModelError::Msg)?;
    runtime.cpu_bridge = Some(bridge);
    owl_shared::log_info!(
        "boot",
        "[store.moe] cpu_bridge: gpu_experts={} / threads={} / math={:?} / max_t={} / max_entries={} / cpu_budget={} / prefill_share={:.2}@t≤{}（captured graph 保留）",
        cpu.gpu_experts,
        threads,
        cpu.math,
        CPU_BRIDGE_MAX_T,
        max_entries,
        if bridge_max == 0 { "all".to_string() } else { bridge_max.to_string() },
        cpu.prefill_share,
        cpu.prefill_max_t
    );
    Ok(())
}

pub struct ModelLoader<'a, D: DeviceClient> {
    face: &'a mut D,
    /// **装载旋钮**(`[load]` 段;从配置来 —— 用户裁决 2026-10-19:不读 env)
    load: owl_shared::config::LoadCfg,
    /// `(slice_id, shard)`;缺省 `(0, 1)` = 单卡全量(S4 ②;见 [`ModelLoader::slice`])
    slice: (usize, usize),
    /// **lm_head 词表切**(`runtime.tp_vocab_split`;P1.1) —— 装载前写入
    /// `ModelSpec::head_split`(形状单源;装载规则随之切 out 维)。
    vocab_split: bool,
    /// **rope 外推/缩放**(`[model.rope]`;缺省关。只对 GGUF 档生效)
    rope: owl_shared::config::RopeCfg,
    /// 单 turn 预算(`runtime.max_context_length`;YaRN 表长至少覆盖它)
    max_context_length: usize,
    /// **rope 表位置容量**(= max_context_length + 图片 gap 预留;0 = 同 max_context_length)。
    rope_pos_cap: usize,
    /// 视觉塔(`[vision] enabled`;false = 纯文本路径逐字节不变)
    vision: bool,
    /// 视觉塔线性层 GEMM 档（`[vision] gemm`;F16 = cuBLASLt f16）
    vision_gemm: owl_models::layers::vision::VisionGemm,
    /// **Qwen4 MTP 头装载**（`spec.draft = mtp`；false = 不建/不装，DFlash2 档零开销）
    /// 检查点目录档（`spec.draft = mtp` ⇒ `ctx.mtp`）；GGUF 档走 `build_mtp`。
    mtp: bool,
    /// GGUF 视觉塔单文件(`[vision] path`;None = 同目录唯一候选)
    mmproj: Option<std::path::PathBuf>,
    /// MTP 头覆盖路径(目录或 `.gguf`;None = 检查点自带)
    mtp_override: Option<std::path::PathBuf>,
    /// **PLE 表落地方式**（`[store.ple] table`）。
    ple_table: owl_shared::config::PleTableTier,
    /// **Qwen4 lm_head 计划**（`[model] head_quant`；F16 = 关闭）。
    head_plan: QuantPlan,
    /// **Qwen4 稠密主干计划**（由 `[model] quant` 派生；F16 = 关闭）。
    dense_plan: QuantPlan,
    /// **Qwen4 MTP 稠密件的计划**（`[spec] mtp_dense_quant`；2026-12-14）。
    /// `F16` = 旧行为；`W4G32Derive` = 装载期 host 量化成 g32 三件套（只影响 AL）。
    mtp_dense_plan: QuantPlan,
    /// **Qwen4 GGUF 内建 MTP 头**（`[spec] draft = mtp`/auto ⇒ 建；
    /// `eval_load` **之前**构造 —— 源释放后没有第二次机会）。
    build_mtp: bool,
    /// **流水线段**（PP / Layer Split；2026-12-13 M1；None = 整模/TP）。
    /// 只裁层表（[`Qwen4Cfg::staged`]），不切任何维度。
    stage: Option<owl_models::formats::qwen4::StageRange>,
}

impl<D: DeviceClient + 'static> ModelLoader<'_, D> {
    /// 构造(工厂;face 由 [`EngineBuilder::loader`](crate::EngineBuilder::loader) 借出)
    pub(crate) fn new<'a>(
        face: &'a mut D,
        load: owl_shared::config::LoadCfg,
    ) -> ModelLoader<'a, D> {
        ModelLoader {
            face,
            load,
            slice: (0, 1),
            vocab_split: false,
            rope: owl_shared::config::RopeCfg::default(),
            max_context_length: 0,
            rope_pos_cap: 0,
            vision: false,
            vision_gemm: owl_models::layers::vision::VisionGemm::F16,
            mmproj: None,
            mtp_override: None,
            ple_table: owl_shared::config::PleTableTier::Pinned,
            head_plan: QuantPlan::F16,
            dense_plan: QuantPlan::F16,
            mtp_dense_plan: QuantPlan::F16,
            build_mtp: false,
            mtp: false,
            stage: None,
        }
    }

    /// **流水线段**（PP M1）：只裁层表，不切维度。v1 仅 Qwen4 GGUF 档支持
    /// （其余臂在 `load_qwen4_impl` 响亮拒）。
    pub fn stage(mut self, st: Option<owl_models::formats::qwen4::StageRange>) -> Self {
        self.stage = st;
        self
    }

    /// **建 Qwen4 内建 MTP 头**（`blk.N.nextn.*`）。只在 `[spec] draft = mtp`
    /// 或 auto 且配置有深度的档打开 —— 建了不跑投机 = 白占 37 MB 显存。
    pub fn build_mtp(mut self, on: bool) -> Self {
        self.build_mtp = on;
        self
    }

    /// MTP 头覆盖(`[model].mtp_dir`;None = 检查点自带)
    pub fn mtp_override(mut self, p: Option<std::path::PathBuf>) -> Self {
        self.mtp_override = p;
        self
    }

    /// **Qwen4 MTP 头装载**（`spec.draft = mtp`；与主权重同一源，必须在
    /// `eval_load` 之前建好）。
    pub fn mtp(mut self, on: bool) -> Self {
        self.mtp = on;
        self
    }

    /// **rope 外推档**(`[model.rope]` + `runtime.max_context_length`;GGUF 装载用)。
    ///
    /// 显式依赖律:调用方(引擎)把配置**传进来**,本模块零 env 读取。
    pub fn rope(mut self, rope: owl_shared::config::RopeCfg, max_context_length: usize) -> Self {
        self.rope = rope;
        self.max_context_length = max_context_length;
        self
    }

    /// **rope 表位置容量**（`runtime.max_context_length + gap 预留`）。
    ///
    /// 表长 = `max(模型原生, 本值)`；多出来的位置只允许被图片 leave-gap 消费
    /// （正常会话 `pos_hi = n_tokens ≤ max_context_length` 进不来）。
    pub fn rope_pos_cap(mut self, pos_cap: usize) -> Self {
        self.rope_pos_cap = pos_cap;
        self
    }

    /// **切片装载**(S4 ②;确定性分片协议):`(slice_id, shard)` —— 本 rank 只装
    /// 模型的 `1/shard`(形状与权重都按规则表切;零协调,多 rank 可并行装载)。
    /// `shard = 1`(缺省)= 单卡全量。
    pub fn slice(mut self, slice_id: usize, shard: usize) -> Self {
        self.slice = (slice_id, shard);
        self
    }

    /// **视觉塔装载**(`[vision] enabled`;2026-10-20 视觉接线第一刀)。
    /// 缺省 false = 纯文本路径逐字节不变。
    pub fn vision(mut self, on: bool) -> Self {
        self.vision = on;
        self
    }

    /// **视觉塔线性层 GEMM 档**(`[vision] gemm`；f16 / int8 / fp8)。
    /// 缺省 F16 = f16 cuBLASLt（逐字节旧行为）。int8 需构建 feature
    /// `cutlass-i8`（缺核 = 跑期响亮拒）；fp8 走 cuBLASLt e4m3（无额外 feature）。
    pub fn vision_gemm(mut self, gemm: owl_models::layers::vision::VisionGemm) -> Self {
        self.vision_gemm = gemm;
        self
    }

    /// **GGUF 视觉塔单文件**(`[vision] path`;None = 同目录唯一
    /// `mmproj*.gguf`)。仅 GGUF 档消费;HF/AWQ 档写本键 = 响亮拒。
    pub fn mmproj(mut self, p: Option<std::path::PathBuf>) -> Self {
        self.mmproj = p;
        self
    }

    /// **lm_head 词表切档**(`runtime.tp_vocab_split`;P1.1 2026-10-19)
    ///
    /// 装载前把意图位写入 `ModelSpec::head_split` —— 形状/层/装载规则全部
    /// 从它派生(`ModelSpec::sharded` 是唯一真源)。与 `slice` 同律:
    /// **显式声明**,引擎内部零 env 读取。
    pub fn vocab_split(mut self, on: bool) -> Self {
        self.vocab_split = on;
        self
    }

    /// **PLE 表落地方式**（`[store.ple] table`；pinned / mmap）。
    pub fn ple_table(mut self, t: owl_shared::config::PleTableTier) -> Self {
        self.ple_table = t;
        self
    }

    /// lm_head 计划（Qwen4 专用；其它 arms 用各自显式参数）。
    pub fn head_plan(mut self, plan: QuantPlan) -> Self {
        self.head_plan = plan;
        self
    }

    /// Qwen4 稠密主干计划（F16 / I8W）。
    /// **MTP 稠密件的计划**（`[spec] mtp_dense_quant`；唯一真源 = 引擎 boot）。
    pub fn mtp_dense_plan(mut self, plan: QuantPlan) -> Self {
        self.mtp_dense_plan = plan;
        self
    }

    pub fn dense_plan(mut self, plan: QuantPlan) -> Self {
        self.dense_plan = plan;
        self
    }

    /// **设备重排裁决**(配置三态 + 能力自述;`RepackPath::resolve` 唯一收口)。
    ///
    /// 只有 AWQ 源消费(SafeTensors/GGUF 无重排面);在源 open 期注入,
    /// 因为源的首键物化就会用到这条。
    fn repack_choice(&self) -> Result<bool> {
        let auto =
            owl_models::module::RepackPath::resolve(None, self.face.device_kernels()).is_device();
        Ok(self
            .load
            .repack_device()
            .map_err(ModelError::Msg)?
            .unwrap_or(auto))
    }

    /// 装载选项(本 slice 的 `(slice_id, shard)` + `[load]` 旋钮)
    ///
    /// `[load]` 旋钮走 `LoadOpts::with_cfg`(唯一映射点);设备重排取**源已
    /// 裁决**的结果(AWQ 在源 open 期注入,其余源恒 false)。
    fn load_opts(
        &self,
        src: &dyn ModelSource,
        dtype: owl_models::contract::Dtype,
    ) -> Result<LoadOpts> {
        let (id, n) = self.slice;
        let mut opts = LoadOpts::plain(dtype).with_cfg(&self.load)?;
        opts.shard = n;
        opts.slice_id = id;
        opts.head_split = self.vocab_split;
        opts.device_repack = Some(src.device_repack());
        Ok(opts)
    }

    /// rope 表装载 ctx(同 slice 口径;rope 是 Replicate,但保持一致)
    ///
    /// **诊断旋钮来自 `[load]`**(2026-12-05 L4):此前 `verify`/`debug_tap`/`dump`
    /// 三格硬编码 false ⇒ 配置里的 `[load] verify = true` 在 Qwen4 这条装载路径上
    /// 是空转(`verify_loaded` 收 `ctx.verify`,根本没被点亮)。
    fn shard_ctx(&self, dtype: owl_models::contract::Dtype) -> owl_models::module::LoaderCtx {
        let (id, n) = self.slice;
        owl_models::module::LoaderCtx {
            dtype,
            shard: n,
            slice_id: id,
            device_repack: false,
            verify: self.load.verify,
            debug_tap: self.load.debug_tap,
            staging_mb: self.load.staging_mb,
            dump: self.load.dump,
            mtp: false,
            stage: self.stage,
        }
    }

    /// **唯一装载流**(2026-11-04 clean-code):源 → 模型/权重/词表/rope/视觉。
    ///
    /// 十二步的差异全部下沉到 [`ModelSource`]:
    /// - 维度/分片:`src.spec()`;
    /// - 计划(单值/逐键)与能力校验:`src.build_model()`;
    /// - 词表/rope/视觉/草稿:`src.tokenizer()/rope()/vision()/draft_dir()`。
    ///
    /// 本函数只保留**设备面顺序**:建模 → 权重 → 词表 → rope → 视觉。
    /// **Qwen3.5 族的唯一装载口**（2026-12-19）：模型构造 + 权重装载走
    /// [`owl_models::formats::qwen35::load::Qwen35Loader`]（= 与 Qwen4 同一个
    /// `FamilyLoad` 契约 + 同一条 `load_with` 流程）；本函数只做**引擎侧记账**
    /// （词表 / rope / 视觉 / 分相日志 / `LoadedModel` 装配）。
    async fn load_source(
        &mut self,
        src: Box<dyn ModelSource>,
        intent: &crate::LoadIntent,
    ) -> Result<LoadedModel> {
        let t_flow = std::time::Instant::now();
        let _scope = self.face.scoped_ctx(
            owl_iface::handle::Owner::System,
            owl_iface::handle::AssetClass::Weight,
        );
        // metrics 早 init(幂等):`/debug/metrics` 的直用 API 记账需要 store 在场
        let _ = owl_shared::metrics::init_metrics(owl_shared::metrics::MetricsStore::new());

        let spec = src.spec().clone();
        let opts = self.load_opts(&*src, spec.dtype)?;
        let ctx = opts.ctx();
        let t_plan = std::time::Instant::now();
        let plan = owl_models::formats::qwen35::load::Qwen35LoadPlan {
            intent: PlanIntent {
                quant: intent.quant,
                head: intent.head,
                embed: intent.embed,
                rope_cap: self.rope_pos_cap.max(self.max_context_length),
            },
            log_tag: "qwen35",
        };
        let t_weights = std::time::Instant::now();
        let (built_model, _manifest, src, quant_plan) =
            owl_models::formats::qwen35::load::Qwen35Loader::new(self.face, src)
                .load(plan, &ctx)
                .await?;
        let t_weights = t_weights.elapsed();
        let t_plan = t_plan.elapsed() - t_weights;
        let arc_model = Arc::new(built_model);

        // Qwen3.5 sliding 层 alt rope 是 host 计算表（不在检查点里），
        // 与主 rope 同一条 `eval_load` 通道装载（Model 自持）。
        if let Some(alt) = arc_model.alt_rope() {
            let ctx = self.shard_ctx(spec.dtype);
            owl_models::interpreters::eval_load(alt, self.face, &alt.tables(), &ctx).await?;
        }

        let tok = src.tokenizer()?;
        let rope = src.rope(
            &self.rope,
            self.max_context_length,
            self.rope_pos_cap.max(self.max_context_length),
        )?;
        src.log_facts(&rope, tok.n_tokens, &self.rope);
        let ctx = self.shard_ctx(spec.dtype);
        owl_models::interpreters::eval_load(&rope, self.face, &rope.tables(), &ctx).await?;

        let t_vision = std::time::Instant::now();
        let vlm = match src.vision() {
            None => None,
            Some(VisionSource::InCkpt) => {
                self.load_vision_into(src.root(), &arc_model, spec.dtype)
                    .await?
            }
            Some(VisionSource::ExternalDir(dir)) => {
                self.load_vision_into(dir, &arc_model, spec.dtype).await?
            }
            Some(VisionSource::Mmproj(text)) => {
                self.load_vision_gguf(text, &spec, &arc_model, spec.dtype)
                    .await?
            }
        };
        let t_vision = t_vision.elapsed();
        let model: Arc<dyn CausalModel> = arc_model;

        src.log_phases(&LoadPhases {
            open: src.open_duration(),
            plan: t_plan,
            weights: t_weights,
            vision: t_vision,
            total: src.open_duration() + t_flow.elapsed(),
        });

        Ok(LoadedModel {
            model,
            tokenizer: tok.tokenizer,
            rope,
            spec,
            quant_plan,
            mtp_dir: self.mtp_override.clone().or_else(|| src.draft_dir()),
            vlm,
            ple: None,
            moe: None,
        })
    }

    /// **按装载臂装载 —— 唯一分派点**(2026-11-04 clean-code)。
    ///
    /// 三条臂的差异收敛在这里(而不是 server 的 `load_shard`):
    /// - 旋钮统一走 [`LoadIntent`];每臂**只取自己认的**,
    ///   不认的**响亮拒**(不再静默忽略 —— GGUF 的 head/embed 就是历史静默项);
    /// - `mtp_override` 是 loader 的构造期字段(引擎注入),与臂无关。
    pub async fn load_arm(
        &mut self,
        dir: &Path,
        arm: crate::LoadArm,
        intent: &crate::LoadIntent,
    ) -> Result<LoadedModel> {
        match arm {
            // AWQ pack-quantized 家族(cyankiwi 系;int4 已由产出方烘焙)
            crate::LoadArm::AwqInt4 | crate::LoadArm::AwqA8 => {
                self.load_awq(dir, dir, intent).await
            }
            // 普通 HF safetensors 目录(白名单下只有 nvfp4 / f16 基线两档)
            crate::LoadArm::NvFp4 | crate::LoadArm::F16Base => {
                self.load_safetensors_intent(dir, intent).await
            }
            // GGUF 单文件:超参/词表/rope/权重全从文件来 ⇒ head/embed 覆盖由
            // 源的 `build_model` 响亮拒(计划是**逐张量**事实)。
            crate::LoadArm::Gguf(_) => {
                let src = self.gguf_source(dir)?;
                self.load_source(Box::new(src), intent).await
            }
            // Qwen4 是独立模型类型，走专用装载入口（不实现 ModelSource）。
            crate::LoadArm::Qwen4Fp8 => self.load_qwen4(dir).await,
            crate::LoadArm::Qwen4Awq => Err(ModelError::Msg(
                "Qwen4 AWQ 只走 Paged Experts 装载入口（boot 的 load_shard 分派）".into(),
            )),
        }
    }

    /// GGUF 单文件源(配置自洽校验:vision/mmproj 组合)
    fn gguf_source(&self, path: &Path) -> Result<GgufFileSource> {
        GgufFileSource::open(
            path,
            self.slice,
            self.vocab_split,
            self.vision,
            self.mmproj.is_some(),
        )
    }

    /// **通用 Qwen3.5 HF 目录装载**(维度事实 = `config.json` + 形状兜底;
    /// `preset` = 家族声明基座)。
    ///
    /// 与 [`load_qwen35_0_8b`](Self::load_qwen35_0_8b) **同源**,只把"档位预设"
    /// 参数化。两个消费者:
    /// ① 任意 Qwen3.5 HF 档(4B/9B…)上引擎;
    /// ② **交叉源对拍**:同一模型的 HF 快照 vs GGUF(同 dims 两源 ⇒ 只比权重语义;
    ///    见 `tests_gguf::gpu_gguf_4b_vs_hf_4b`)。
    ///
    /// `rope` = (rotary_dim, theta, max_pos) 三件套 —— **必须显式给**:
    /// HF 的 rope 参数还没进 `ModelSpec`(家族档现在硬编码在各自装载器里),
    /// 显式入参让"交叉源对拍"能用**同一组** rope 事实(否则比的是两件事)。
    #[allow(clippy::arc_with_non_send_sync)]
    pub async fn load_qwen35_hf(
        &mut self,
        dir: &Path,
        preset: ModelSpec,
        rope: (usize, f32, usize),
    ) -> Result<LoadedModel> {
        if self.vision || self.mmproj.is_some() {
            return Err(ModelError::Msg(
                "load_qwen35_hf:通用 HF 档尚未接视觉塔（视觉塔请走 0.8B/27B/GGUF 专用装载器）"
                    .into(),
            ));
        }
        let src = HfDirSource::open(
            dir,
            HfSourceCfg {
                preset: &preset,
                kind: HfKind::SafeTensors,
                log_tag: "qwen35-hf",
                tokenizer_dir: None,
                shard: self.slice,
                vocab_split: self.vocab_split,
                rope: RopeFacts {
                    max_pos: rope.2,
                    rotary_dim: rope.0,
                    theta: rope.1,
                },
                draft: DraftPolicy::Off,
                vision: false,
                vision_path: None,
                device_repack: false,
            },
        )?;
        let intent = crate::LoadIntent {
            quant: QuantPlan::F16,
            head: QuantPlan::F16,
            embed: None,
        };
        self.load_source(Box::new(src), &intent).await
    }

    /// **GGUF 单文件装载**(2026-10-19 gguf 轮;设计 §四 L4 / REQ-GGUF-02)。
    ///
    /// 四件事实全从**同一个文件**取(单文件自给):
    /// 维度(`spec_from_gguf`)· 词表(`build_vocab` + `tokenizer.ggml.*`)·
    /// rope(`rope_facts`)· 权重(`GgufSource` —— 块字节原样,零解量化)。
    ///
    /// 三条与 HF 路径的差异(**设计使然**,不是遗漏):
    /// 1. **计划是逐张量的** ⇒ `PlanSource::Keyed`;构造期尾声取走未解析键
    ///    (非空 = 响亮拒;禁静默落 F16,设计 I-2);
    /// 2. **tokenizer 不经目录**(`from_parts`;HF 目录在场也只读打印);
    /// 3. **quant_plan = None**(逐张量;单一值表达不了)。
    #[allow(clippy::arc_with_non_send_sync)]
    pub async fn load_gguf(&mut self, path: &Path) -> Result<LoadedModel> {
        let src = self.gguf_source(path)?;
        // `quant` 不参与 GGUF 计划(逐键看文件);字面量只为满足接口,
        // head/embed 覆盖位空 = 单文件默认语义。
        let intent = crate::LoadIntent {
            quant: QuantPlan::F16,
            head: QuantPlan::F16,
            embed: None,
        };
        self.load_source(Box::new(src), &intent).await
    }

    /// **视觉塔装载**(`[vision] enabled`;两档共用同一份 —— 0.8B 与 27B 的
    /// 检查点都是 `Qwen3_5ForConditionalGeneration`,自带 `model.visual.*`)。
    ///
    /// 文本主干已装好(量化/分片/头计划)⇒ 只补视觉段;塔权重**每 rank 全量**
    /// 视觉塔按本 slice 的 `(slice_id, shard)` 切 qkv/proj/MLP/merger；
    /// patch_embed/pos_embed/LayerNorm 复制（vLLM Qwen2/3-VL 同款）。
    ///
    /// **前置由源回答**:`VisionSource::InCkpt` 已经保证 `[vision] enabled` 且
    /// 未给 `[vision] path`(HF 档给了 path 在源 open 期就响亮拒)——
    /// 这里不再重复守卫(死分支,2026-11-04 收编)。
    async fn load_vision_into(
        &mut self,
        dir: &Path,
        model: &Arc<Model>,
        dtype: owl_iface::contract::Dtype,
    ) -> Result<Option<Arc<Vlm>>> {
        let raw = owl_shared::file_loader::read(dir.join("config.json")).map_err(|e| {
            ModelError::Msg(format!(
                "视觉装载:config.json 读取失败({}): {e}",
                dir.display()
            ))
        })?;
        let vcfg = {
            let mut c = VlmCfg::from_json(&raw)?;
            c.vision.gemm = self.vision_gemm;
            c
        };
        let plan = owl_models::plan::tp::TpPlan::new(self.slice.0, self.slice.1)
            .map_err(ModelError::Msg)?;
        let tower = VisionTower::new_tp(vcfg.vision, plan)?;
        let mut topts = LoadOpts::new(self.face, dtype).with_cfg(&self.load)?;
        // 与文本主干同一 (slice_id, shard)：视觉层按显式规则切
        // qkv/proj/MLP/merger；patch/pos/norm 由各自 Want 保持 Replicate。
        topts.shard = self.slice.1;
        topts.slice_id = self.slice.0;
        load_from_dir(dir, self.face, &tower, topts).await?;
        let vlm = Vlm::from_model(Arc::clone(model), tower, vcfg)?;
        owl_shared::log_info!(
            "boot",
            "视觉塔已装载(model.visual.*;TP{}/{} 切 qkv·proj·MLP·merger，patch/pos/norm 复制)",
            self.slice.0,
            self.slice.1
        );
        Ok(Some(Arc::new(vlm)))
    }

    /// **GGUF 视觉塔装载**(2026-10-21):文本 `.gguf` 只提供 text/mRoPE/词表,
    /// 塔权重从同目录 `mmproj-*.gguf` 取。
    ///
    /// `mmproj` 显式路径优先;缺省 = 同目录 **唯一** 的 `mmproj*.gguf`
    /// (多个候选/没有 = 响亮拒,避免静默装错量化档)。
    ///
    /// **前置由源回答**:`VisionSource::Mmproj` 已经保证 `enabled` 且
    /// 不同时存在自相矛盾配置 —— 这里不再重复守卫(死分支,2026-11-04 收编)。
    async fn load_vision_gguf(
        &mut self,
        text: &owl_models::formats::gguf::Gguf,
        text_spec: &ModelSpec,
        model: &Arc<Model>,
        dtype: owl_iface::contract::Dtype,
    ) -> Result<Option<Arc<Vlm>>> {
        let path = self.resolve_mmproj(text.path.as_path())?;
        let mm = owl_models::formats::gguf::Gguf::open(&path).map_err(|e| {
            ModelError::Msg(format!("GGUF 视觉塔:打开 {} 失败: {e}", path.display()))
        })?;
        let vcfg = {
            let mut c = VlmCfg::from_gguf(text, &mm, text_spec.clone())?;
            c.vision.gemm = self.vision_gemm;
            c
        };
        let plan = owl_models::plan::tp::TpPlan::new(self.slice.0, self.slice.1)
            .map_err(ModelError::Msg)?;
        let tower = VisionTower::new_tp(vcfg.vision, plan)?;
        let src = owl_models::formats::gguf::MmprojSource::from_gguf(mm)?;
        let mut opts = LoadOpts::plain(dtype).with_cfg(&self.load)?;
        // mmproj 无重排面；TP 切分由视觉层显式规则 + 通用 ShardedSource 完成。
        opts.shard = self.slice.1;
        opts.slice_id = self.slice.0;
        load_component(self.face, &tower, &src, opts).await?;
        let vlm = Vlm::from_model(Arc::clone(model), tower, vcfg)?;
        owl_shared::log_info!(
            "boot",
            "GGUF 视觉塔已装载:{}（TP{}/{} 切 qkv·proj·MLP·merger，patch/pos/norm 复制）",
            path.display(),
            self.slice.0,
            self.slice.1
        );
        Ok(Some(Arc::new(vlm)))
    }

    /// mmproj 路径解析:显式优先;缺省只在**同目录唯一候选**时自动选。
    fn resolve_mmproj(&self, text_path: &Path) -> Result<std::path::PathBuf> {
        owl_models::formats::gguf::resolve_mmproj_path(text_path, self.mmproj.as_deref())
    }

    /// **Qwen4-35B-A3B 官方 FP8 装载**（2026-12-04，engine 接流）。
    ///
    /// 与 `load_source` 并列：Qwen4 是独立 `Qwen4Model`，不实现
    /// `ModelSource`（后者返回 Qwen35 `Model`）。这里直接调用模型层的
    /// `load_qwen4_dir`（已含 TP bank / eval_load），再补 tokenizer + rope +
    /// 引擎兼容 `ModelSpec`。
    #[allow(clippy::arc_with_non_send_sync)]
    pub async fn load_qwen4(&mut self, dir: &Path) -> Result<LoadedModel> {
        self.load_qwen4_with_ple(dir, true).await
    }

    /// **Paged Experts 档**（Qwen4 专用）：MoE 层不装载 E-bank，host store +
    /// K 槽 + 驻留状态由本入口构建后 attach 到模型。
    #[allow(clippy::too_many_arguments)] // 显式参数按契约展开
    pub async fn load_qwen4_paged(
        &mut self,
        dir: &Path,
        enable_ple: bool,
        slots: usize,
        residency: Option<f32>,
        quant: owl_models::layers::qwen4::moe::paged::PagedQuant,
        evict: owl_shared::config::MoeEvict,
        profile: &str,
        heat_dump: &str,
    ) -> Result<LoadedModel> {
        self.load_qwen4_paged_with_cpu(
            dir, enable_ple, slots, residency, quant, evict, profile, heat_dump, 0, None,
        )
        .await
    }

    /// P2：带 CPU share 的 Paged 装载（旧签名 = CPU None，测试零改动）。
    #[allow(clippy::too_many_arguments)]
    pub async fn load_qwen4_paged_with_cpu(
        &mut self,
        dir: &Path,
        enable_ple: bool,
        slots: usize,
        residency: Option<f32>,
        quant: owl_models::layers::qwen4::moe::paged::PagedQuant,
        evict: owl_shared::config::MoeEvict,
        profile: &str,
        heat_dump: &str,
        ring_slots: usize,
        cpu: Option<PagedCpuCfg>,
    ) -> Result<LoadedModel> {
        self.load_qwen4_paged_with_cpu_adaptive(
            dir,
            enable_ple,
            slots,
            residency,
            quant,
            evict,
            profile,
            heat_dump,
            ring_slots,
            cpu,
            owl_models::layers::qwen4::moe::paged::AdaptiveCfg::default(),
            0.0,
        )
        .await
    }

    /// P1：带 turn 边界 decayed-LFU 重平衡配置的 Paged 装载。
    #[allow(clippy::too_many_arguments)]
    pub async fn load_qwen4_paged_with_cpu_adaptive(
        &mut self,
        dir: &Path,
        enable_ple: bool,
        slots: usize,
        residency: Option<f32>,
        quant: owl_models::layers::qwen4::moe::paged::PagedQuant,
        evict: owl_shared::config::MoeEvict,
        profile: &str,
        heat_dump: &str,
        ring_slots: usize,
        cpu: Option<PagedCpuCfg>,
        adaptive: owl_models::layers::qwen4::moe::paged::AdaptiveCfg,
        pcie_frac: f32,
    ) -> Result<LoadedModel> {
        let cfg = owl_models::formats::qwen4::Qwen4Cfg::from_path(&dir.join("config.json"))?;
        // `[store.moe] residency` → 每层槽数（唯一换算点：这里才知道 E）。
        let slots = match residency {
            None => slots,
            Some(r) => {
                if slots != 0 {
                    return Err(ModelError::Msg(
                        "[store.moe] device_slots 与 residency 只能给一个".into(),
                    ));
                }
                let e = cfg.text.moe.num_experts;
                let want = (e as f64 * r as f64).round() as usize;
                let want = want.clamp(1, e);
                owl_shared::log_info!(
                    "boot",
                    "[store.moe] residency {r:.3} × {e} experts ⇒ 每层 {want} 槽（{:.1}% 驻留）",
                    want as f64 / e as f64 * 100.0
                );
                want
            }
        };
        let policy = match evict {
            owl_shared::config::MoeEvict::Lru => {
                owl_models::layers::qwen4::moe::paged::EvictPolicy::Lru
            }
            owl_shared::config::MoeEvict::Lfu => {
                owl_models::layers::qwen4::moe::paged::EvictPolicy::Lfu
            }
            owl_shared::config::MoeEvict::Static => {
                owl_models::layers::qwen4::moe::paged::EvictPolicy::Static
            }
            owl_shared::config::MoeEvict::Host => {
                owl_models::layers::qwen4::moe::paged::EvictPolicy::Host
            }
        };
        if policy == owl_models::layers::qwen4::moe::paged::EvictPolicy::Static && cpu.is_none() {
            return Err(ModelError::Msg(
                "[store.moe] evict=static 需要 cpu_bridge=true".into(),
            ));
        }
        if let Some(cpu) = cpu {
            if cpu.max_deferred > cfg.text.moe.top_k {
                return Err(ModelError::Msg(format!(
                    "[store.moe] cpu_max_deferred={} > top_k={}",
                    cpu.max_deferred, cfg.text.moe.top_k
                )));
            }
        }
        let spec = owl_models::layers::qwen4::moe::paged::PagedSpec::new_with_quant(
            cfg.text.moe.num_experts,
            slots,
            quant,
        )
        .map_err(ModelError::Msg)?
        .with_evict(policy);
        // `[store.moe] heat_dump`：在线热度档落点（空 = 关）。
        let spec = if heat_dump.trim().is_empty() {
            spec
        } else {
            spec.with_heat_dump(Some(std::path::PathBuf::from(heat_dump)))
        };
        // `[store.moe] profile`：按路由热度放置（STRP v1；Strata 兼容）。
        // ⚠️ STRP 的专家号是**全局 id**、行宽 = 全局 E；这与 `PagedSpec.experts`
        // （单卡 = 全局 E，**EP 下 = 本地窗口**）只在单卡档同尺。EP 档要么在
        // 读入时减 `expert_base`、要么拒 —— 目录档 EP 已在 model 之前被拒，
        // GGUF 档没有 profile（`[store.moe]` 只收 format=qwen4）。
        let spec = if profile.trim().is_empty() {
            spec
        } else {
            let rank = read_expert_profile(
                Path::new(profile),
                cfg.text.num_hidden_layers,
                cfg.text.moe.num_experts,
            )?;
            let spec = spec.with_rank(rank);
            // **K=E 全驻留 + profile = 语义矛盾**（2026-12-17 复核）：全驻留
            // 分支不走 plan/slot_ids，按 expert id 直接寻址槽 bank，而 profile
            // 会把槽序置换 ⇒ 读错专家。这里在装载之前就拒（不等 build 期）。
            if spec.slots == spec.experts {
                return Err(ModelError::Msg(format!(
                    "[store.moe] profile 只在 K<E 搬页档有意义（得 device_slots/residency = K=E={}）",
                    spec.experts
                )));
            }
            spec
        };
        // **prefill CPU share 守卫**（2026-12-20）：需要 cpu_bridge + ring≥2 +
        // K<E + A8（CPU i8 腿与 W4A8 同口径）+ chunk 上限 ∈ [17, 4096]。
        let (pf_share, pf_max_t) = cpu
            .map(|c| (c.prefill_share, c.prefill_max_t))
            .unwrap_or((0.0, 0));
        if pf_share > 0.0 {
            if pf_share.is_nan() || pf_share >= 1.0 {
                return Err(ModelError::Msg(format!(
                    "[store.moe] prefill_cpu_share={pf_share} 必须 < 1.0（GPU ring 至少留 1 个专家位）"
                )));
            }
            let bridge_on = cpu.map(|c| c.bridge).unwrap_or(false);
            if !bridge_on {
                return Err(ModelError::Msg(
                    "[store.moe] prefill_cpu_share 需要 cpu_bridge = true".into(),
                ));
            }
            if slots >= cfg.text.moe.num_experts {
                return Err(ModelError::Msg(format!(
                    "[store.moe] prefill_cpu_share 只在 K<E 有意义（device_slots={slots} = E={}）",
                    cfg.text.moe.num_experts
                )));
            }
            if ring_slots < 2 {
                return Err(ModelError::Msg(format!(
                    "[store.moe] prefill_cpu_share 需要 ring_slots ≥ 2（得 {ring_slots}）"
                )));
            }
            if quant != owl_models::layers::qwen4::moe::paged::PagedQuant::AwqG32A8 {
                return Err(ModelError::Msg(
                    "[store.moe] prefill_cpu_share 只接 w4a8（QuantScheme::W4a8 ⇒ AwqG32A8）"
                        .into(),
                ));
            }
            if !(17..=4096).contains(&pf_max_t) {
                return Err(ModelError::Msg(format!(
                    "[store.moe] prefill_cpu_share 的 prefill_max_t={pf_max_t} 必须在 [17, 4096]"
                )));
            }
        }
        let spec = spec
            .with_ring_slots(ring_slots)
            .with_prefill_share(pf_share, pf_max_t)
            .with_cpu_share(cpu.is_some())
            .with_adaptive(adaptive)
            // pcie_frac×256 ⇒ 0..256（plan 核的 pcie_num）
            .with_pcie_num((pcie_frac.clamp(0.0, 1.0) * 256.0).round() as u32);
        self.load_qwen4_impl(Qwen4Src::Dir(dir), enable_ple, Some(spec), cpu)
            .await
    }

    /// **Qwen4 GGUF 档**（2026-12-13，点火入口）：单文件（可 split）直读，
    /// 专家全驻留（K=E，槽 bank = 3D 专家张量原样字节）。
    ///
    /// `first_shard` = `…-00001-of-0000N.gguf`（或目录：自动挑首片）。
    /// 同目录须有 tokenizer（`tokenizer-compat/tokenizer.json` 或 `tokenizer.json`，
    /// `ms download Qwen/Qwen4-35B-A3B --include "tokenizer*" …` 即可补齐）。
    pub async fn load_qwen4_gguf(
        &mut self,
        first_shard: &Path,
        enable_ple: bool,
    ) -> Result<LoadedModel> {
        self.load_qwen4_impl(Qwen4Src::Gguf(first_shard), enable_ple, None, None)
            .await
    }

    /// `enable_ple = false` = P0 smoke（不装载/不注入 PLE；输出非官方语义）。
    pub async fn load_qwen4_with_ple(
        &mut self,
        dir: &Path,
        enable_ple: bool,
    ) -> Result<LoadedModel> {
        self.load_qwen4_impl(Qwen4Src::Dir(dir), enable_ple, None, None)
            .await
    }

    // FIXME: 我有没有跟你说过，不准用这个句名函数？要把这些加载具体模型的东西，全部写成一个trait，然后实现成一个实现类。你是当耳旁风啊？
    async fn load_qwen4_impl(
        &mut self,
        src: Qwen4Src<'_>,
        enable_ple: bool,
        paged: Option<owl_models::layers::qwen4::moe::paged::PagedSpec>,
        cpu: Option<PagedCpuCfg>,
    ) -> Result<LoadedModel> {
        let dir = src.tokenizer_dir();
        if self.mmproj.is_some() {
            return Err(ModelError::Msg(
                "Qwen4 loader: mmproj 未接线（视觉塔只从检查点 model.visual.* 装；\
                 [vision] path 不支持）"
                    .into(),
            ));
        }
        if self.vocab_split {
            return Err(ModelError::Msg(
                "Qwen4 loader: lm_head 词表切未接线（tp_vocab_split 请关）".into(),
            ));
        }
        // **源分家**（2026-12-13）：HF 目录 = config.json；GGUF = 文件 KV（`to_qwen4_cfg`）。
        let gguf_src = match src {
            Qwen4Src::Gguf(p) => Some(std::sync::Arc::new(
                owl_models::formats::qwen4::gguf_source::Qwen4GgufSource::open(p)?,
            )),
            Qwen4Src::Dir(_) => None,
        };
        let cfg = match (&gguf_src, src) {
            (Some(g), _) => g.kv().to_qwen4_cfg()?,
            (None, Qwen4Src::Dir(d)) => {
                owl_models::formats::qwen4::Qwen4Cfg::from_path(&d.join("config.json"))?
            }
            (None, Qwen4Src::Gguf(p)) => {
                return Err(ModelError::Msg(format!(
                    "Qwen4 loader: GGUF 源 {} 未建立 gguf_src（内部状态不一致）",
                    p.display()
                )));
            }
        };
        let local = match self.stage {
            // **流水线段**（PP M1）：v1 只接 GGUF 档（其余臂的 staged 装载面
            // 未验；静默忽略切点 = 配置谎言）。
            Some(st) if gguf_src.is_none() => {
                return Err(ModelError::Msg(format!(
                    "Qwen4 loader: layer split（区间 [{}, {})）v1 只接 format = gguf；\
                     当前档不是 GGUF（M1 边界）",
                    st.first,
                    st.end()
                )));
            }
            // 只裁层表，不切维度（`sharded` 的切分语义在这里不参与）
            Some(st) => cfg.staged(st)?,
            None => cfg.sharded(self.slice.0, self.slice.1)?,
        };
        let dtype = owl_iface::contract::Dtype::F16;
        let mut ctx = self.shard_ctx(dtype);
        // 首段判定（`StageRange::first == 0`；None = 整模 ⇒ 不是首段的概念不成立）
        let is_first_stage = self.stage.is_some_and(|st| st.first == 0);
        // **MTP 只在非首段建**（PP M5）：草稿层/专家 bank/键面全在末段。
        // 首段建它 = 白占 2.5 GiB + 把 `blk.40` 的键写进首段的计划（首段连
        // proposer 都没有）。`ctx.mtp` 与专家 bank 的 `want_mtp` 必须同源。
        let want_mtp = self.build_mtp && !is_first_stage;
        ctx.mtp = want_mtp;
        let paged_for_build = paged.clone();
        // GGUF 档：专家规格由**文件事实**定（K=E 全驻留；类型 = 逐投影块型）。
        let gguf_spec = match &gguf_src {
            // 槽数 = **本地**专家数（EP 窗口；TP2 时 E/world）。
            Some(g) => Some(owl_models::formats::qwen4::load::qwen4_gguf_paged_spec(
                g,
                local.text.moe.local_experts,
            )?),
            None => None,
        };
        // **专家 bank 的源页并行预读**（GGUF）：16.25 GiB 冷盘单流只有
        // 0.55–0.7 GB/s（页错误串行）⇒ 24 s；4 流聚合 2.2 GB/s（本盘实测天花板）
        // ⇒ 与主干装载重叠后约 7–8 s，之后 DMA 走页缓存。
        // 预读 = `pread` 填页缓存（I/O 提示，**不进数据通路**）；DMA 仍是
        // `htod_borrowed`（零 CPU 拷贝）。
        // **后台预读**：与主干装载并行（主干 ~7 s，预取 ~3.6 s ⇒ 完全掩盖）
        // **只预读本段 + 本 rank 专家窗口**（2026-12-17 复核）：旧版遍历
        // `0..block_count` 全量读（TP2 每 rank 16.8 GiB，实际 DMA 8.12 GiB；
        // PP 还白读别的段）。MTP bank 在末段（`blk.{mtp}`）⇒ `want_mtp` 时
        // 区间多含一层（与 `build_qwen4_mtp_bank_gguf` 同源）。
        let pf_first = self.stage.map(|s| s.first).unwrap_or(0);
        let pf_end = pf_first + local.text.num_hidden_layers + usize::from(want_mtp);
        let pf_window = (local.text.moe.expert_base, local.text.moe.local_experts);
        let prefetch_handle = gguf_src.as_ref().map(|g| {
            let g = std::sync::Arc::clone(g);
            let pf_end = pf_end.min(g.kv().block_count);
            std::thread::spawn(move || {
                let t0 = std::time::Instant::now();
                let (n, bytes) = g.prefetch_experts_parallel(4, pf_first..pf_end, pf_window);
                let d = t0.elapsed();
                crate::utils::mrec("loader.gguf.prefetch", d);
                owl_shared::log_info!(
                    "gguf-prefetch",
                    "{n} 个专家张量、层 [{pf_first},{pf_end})、窗口 [{},+{}) 预读 {:.2} GiB / {:.2}s（{:.2} GB/s，resident={:.2}）",
                    pf_window.0,
                    pf_window.1,
                    bytes as f64 / (1u64 << 30) as f64,
                    d.as_secs_f64(),
                    bytes as f64 / 1e9 / d.as_secs_f64().max(1e-9),
                    g.experts_resident_ratio(pf_first..pf_end, pf_window)
                );
            })
        });
        // **MoE bank 事实**（哪档建的都从这里出去给 store 登账）。
        let mut moe_facts: Option<MoeLoad> = None;
        // **一个族一个装载类 + 一份参数**（2026-12-19）：原来这里是
        // `{dir,gguf} × {ple,head,paged}` 的 5 个自由函数分支 —— 组合写在函数名里。
        let plan = owl_models::formats::qwen4::load::Qwen4LoadPlan {
            enable_ple,
            paged: paged.clone(),
            head_plan: self.head_plan,
            dense_plan: self.dense_plan,
            mtp_dense_plan: self.mtp_dense_plan,
            // **MTP 只在非首段建**（PP；2026-12-16 M5）：草稿链/`mtp_h` 出口/head
            // 都在末段；首段建它 = 白占 + 把 blk.40 的键写进首段的计划。
            build_mtp: want_mtp,
        };
        let mut q4 = owl_models::formats::qwen4::load::Qwen4Loader::new(self.face);
        let (mut qmodel, manifest) = match gguf_src.as_ref() {
            Some(g) => {
                // **MTP 头**（`blk.N.nextn.*`）由装载类的 `pre_eval` 建：
                // `eval_load` 之后源释放，没有第二次装载机会（施工单 §37.5-4）。
                q4.load_gguf_from(g.as_ref(), plan, &ctx).await?
            }
            None => q4.load_dir(dir, plan, &ctx).await?,
        };
        if let (Some(g), Some(spec)) = (&gguf_src, &gguf_spec) {
            // 预读线程必须在 DMA 前收口（否则 DMA 与预读抢 I/O）
            if let Some(h) = prefetch_handle {
                let tj = std::time::Instant::now();
                // 预读线程 panic 不许吞：它的产出只是预热，但"线程死了"必须看得见。
                if h.join().is_err() {
                    owl_shared::log_warn!(
                        "gguf-prefetch",
                        "预读线程 panic（预热不完整，不阻塞装载）"
                    );
                }
                let d = tj.elapsed();
                crate::utils::mrec("loader.gguf.prefetch.join", d);
                owl_shared::log_info!("gguf-prefetch", "join {:.2}s", d.as_secs_f64());
            }
            // GGUF：槽 bank = 整张 3D 专家张量的原样字节（K=E；零解量化）。
            // **层区间**：PP 只建本段（`first..first+n`）—— bank 层号就是
            // `blk.{l}`，不能从 0 起（否则末段会把首层的专家装进来）。
            let tb = std::time::Instant::now();
            let first = self.stage.map(|s| s.first).unwrap_or(0);
            let runtime = crate::mem::build_qwen4_paged_gguf(
                self.face,
                g,
                &local,
                spec.clone(),
                first,
            )
            .await?;
            let d = tb.elapsed();
            crate::utils::mrec("loader.gguf.bank", d);
            owl_shared::log_info!("gguf-bank", "建 bank+attach 前耗时 {:.2}s", d.as_secs_f64());
            moe_facts = Some(MoeLoad {
                device_bytes: runtime.device_bytes,
                host_bytes: runtime.host_bytes,
                geom: owl_store::MoeGeom {
                    layers: runtime.layers.len(),
                    experts: runtime.spec.experts,
                    slots: runtime.spec.slots,
                    expert_bytes: runtime
                        .device_bytes
                        .checked_div(runtime.layers.len().max(1) * runtime.spec.slots.max(1))
                        .unwrap_or(0),
                },
                placement: runtime.placement.clone(),
            });
            qmodel.attach_paged(runtime)?;
            // ── **MTP 草稿层的第二份 K=E bank**（W20/W4）──
            //
            // 必须**在这里**建：源（`Qwen4GgufSource`）与 MTP 的 `PagedSpec`
            // 都在手，且 `Qwen4Mtp` 是唯一消费者。不建 ⇒ 草稿前向缺专家
            // （`experts_ready()` 会响亮拒，不是静默垃圾）。
            if want_mtp {
                // 规格 = **MTP 块自己的**张量事实（Q5_K；与主干的 IQ4_XS/Q4_K
                // 不同型 —— 见 `qwen4_gguf_mtp_paged_spec` 注）
                let mtp_spec = owl_models::formats::qwen4::load::qwen4_gguf_mtp_paged_spec(
                    g,
                    local.text.moe.local_experts,
                )?;
                let declared = qmodel
                    .mtp
                    .as_ref()
                    .and_then(|m| m.paged_spec())
                    .ok_or_else(|| {
                        ModelError::Msg(
                            "MTP 专家 bank: build_mtp=true 但 MTP 未建 / 未声明 paged 专家".into(),
                        )
                    })?;
                if declared.quant != mtp_spec.quant {
                    return Err(ModelError::Msg(format!(
                        "MTP 专家 bank: 模型声明 {:?} ≠ 文件事实 {:?}",
                        declared.quant, mtp_spec.quant
                    )));
                }
                // MTP 块号 = **绝对** trunk 层数（GGUF `blk.{trunk}`；block_count 已含它）。
                let mtp_layer = qmodel.mtp_layer_index();
                let tmb = std::time::Instant::now();
                let rt = crate::mem::build_qwen4_mtp_bank_gguf(
                    self.face, g, &local, mtp_spec, mtp_layer,
                )
                .await?;
                let d = tmb.elapsed();
                crate::utils::mrec("loader.gguf.bank.mtp", d);
                owl_shared::log_info!(
                    "gguf-bank.mtp",
                    "建 bank 耗时 {:.2}s（1 层，K=E）",
                    d.as_secs_f64()
                );
                if let Some(m) = qmodel.mtp.as_mut() {
                    m.attach_paged(rt)?;
                }
            }
        } else if let Some(spec) = paged_for_build {
            let mut runtime = crate::mem::build_qwen4_paged(
                self.face, dir, &cfg, &local, spec, self.slice,
            )
            .await?;
            if let Some(cpu) = cpu {
                if cpu.bridge {
                    attach_cpu_bridge(
                        self.face,
                        &mut runtime,
                        cpu,
                        cfg.text.hidden_size,
                        cfg.text.moe.top_k,
                        self.slice.0,
                    )
                    .await?;
                } else {
                    attach_cpu_share(&mut runtime, cpu, self.slice.0)?;
                }
            }
            moe_facts = Some(MoeLoad {
                device_bytes: runtime.device_bytes,
                host_bytes: runtime.host_bytes,
                geom: owl_store::MoeGeom {
                    layers: runtime.layers.len(),
                    experts: runtime.spec.experts,
                    slots: runtime.spec.slots,
                    expert_bytes: runtime
                        .device_bytes
                        .checked_div(runtime.layers.len().max(1) * runtime.spec.slots.max(1))
                        .unwrap_or(0),
                },
                placement: runtime.placement.clone(),
            });
            qmodel.attach_paged(runtime)?;
        }
        // **MTP 的专家 bank（检查点目录档 / AWQ）**：GGUF 档已在上面挂好；
        // 这里补 C 线那份（`mtp.layers.0.*` 前缀、1 层、K=E 全驻留）。
        if self.mtp && qmodel.mtp.is_some() && gguf_src.is_none() {
            let declared = qmodel.mtp_paged_spec().ok_or_else(|| {
                ModelError::Msg(
                    "MTP 专家 bank: 模型未声明 paged 专家档（build_mtp 时漏传?）".into(),
                )
            })?;
            let tmb = std::time::Instant::now();
            let rt = crate::mem::build_qwen4_mtp_paged(
                self.face,
                dir,
                &cfg,
                &local,
                declared.clone(),
                self.slice,
            )
            .await?;
            qmodel.attach_mtp_paged(rt)?;
            owl_shared::log_info!(
                "boot",
                "MTP 专家 bank 已 attach（AWQ 档）：1 层 / E={} / K={} / {:?} / {:.1}s",
                declared.experts,
                declared.slots,
                declared.quant,
                tmb.elapsed().as_secs_f64()
            );
        }
        // **按段判据**（PP M5 修正，2026-12-16）：`want_mtp` 才是“本段该有 MTP 头”的
        // 唯一真源（首段不建）。用 `self.mtp`（= `spec.draft = mtp` 的全局旗）在这里判，
        // 首段恒错报“模型没有 MTP 头”——而末段其实已经建好（`gguf-bank.mtp40` +
        // 129k 行 draft-head-subset），实测误导了好几次“旋钮是不是没开”。
        if want_mtp && qmodel.mtp.is_none() {
            owl_shared::log_warn!(
                "boot",
                "spec.draft = mtp 但模型没有 MTP 头（检查点缺 mtp.* / 本档未接线）"
            );
        }
        let bytes: usize = manifest
            .entries()
            .iter()
            .map(|e| e.shape.iter().product::<usize>() * e.dtype.size_bytes())
            .sum();
        owl_shared::log_info!(
            "boot",
            "Qwen4 文本权重已装：{} 键 / {:.2} GiB / rank {}/{}",
            manifest.entries().len(),
            bytes as f64 / (1u64 << 30) as f64,
            self.slice.0,
            self.slice.1
        );

        // **视觉塔**(`[vision] enabled`;2026-12-07)：检查点自带 `model.visual.*`
        // （两个 Qwen4 档都是 BF16 塔权重）。文本主干已装好 ⇒ 只补视觉段，
        // 分片参数与主干同一 `(slice_id, shard)`（qkv/proj/MLP/merger 切，
        // patch/pos/norm 复制）。
        let vlm = if self.vision {
            let hf = src.hf_dir()?;
            let raw = std::fs::read(hf.join("config.json")).map_err(|e| {
                ModelError::Msg(format!(
                    "Qwen4 视觉装载:config.json 读取失败({}): {e}",
                    hf.display()
                ))
            })?;
            let vcfg = {
                let mut c = VlmCfg::from_qwen4(&raw)?;
                c.vision.gemm = self.vision_gemm;
                c
            };
            // **预处理契约来自检查点**（2026-12-07 真图面）：图像预处理是塔的
            // 输入契约，不是服务面的自由参数。没有这份 config 就无法确定
            // resize/patchify 口径 ⇒ 拒启；与塔几何或引擎实现面不一致也拒启
            // （否则塔会静默收错形状/错归一化的像素）。
            let pp_path = hf.join("preprocessor_config.json");
            let pp_raw = std::fs::read(&pp_path).map_err(|e| {
                ModelError::Msg(format!(
                    "视觉装载:{} 读取失败({e})——图像预处理契约不可确定",
                    pp_path.display()
                ))
            })?;
            let pspec = owl_models::vlm::preprocess::Spec::from_preprocessor_json(&pp_raw)
                .map_err(|e| ModelError::Msg(format!("视觉装载:{e}")))?;
            let (vp, vt, vm) = (vcfg.vision.patch, vcfg.vision.temporal, vcfg.vision.merge);
            if (pspec.patch, pspec.temporal, pspec.merge) != (vp, vt, vm) {
                return Err(ModelError::Msg(format!(
                    "视觉装载:config.json 的 visual 几何 patch/temporal/merge = {vp}/{vt}/{vm}，\
                     但 preprocessor_config.json = {}/{}/{}（两边必须同源）",
                    pspec.patch, pspec.temporal, pspec.merge
                )));
            }
            if let Some(why) = pspec.unsupported_reason() {
                return Err(ModelError::Msg(format!(
                    "视觉装载:预处理语义超出引擎实现面（{why}）；\
                     引擎只实现 Qwen2-VL 口径（patch16/temporal2/merge2/0.5-0.5）"
                )));
            }
            owl_shared::log_info!(
                "boot",
                "图像预处理契约：patch={} temporal={} merge={} min_pixels={} max_pixels={} mean/std={:?}/{:?}",
                pspec.patch,
                pspec.temporal,
                pspec.merge,
                pspec.min_pixels,
                pspec.max_pixels,
                pspec.mean,
                pspec.std
            );
            // **塔 = 每 rank 完整复制**（2026-12-07 性能定谳）：TP 切塔（qkv/proj/
            // MLP/merger 行并行）会在每层引入 3 次 AR，3520 patch 图上 AR ≈ 50ms，
            // 大于"头/MLP 减半"省下的算力；复制档零 AR 且两 rank 输出同源。
            // 代价 = 塔权重 0.75 GiB/rank（3090 余量够）。
            let tower = VisionTower::new(vcfg.vision);
            let mut topts = LoadOpts::new(self.face, dtype).with_cfg(&self.load)?;
            topts.shard = 1;
            topts.slice_id = 0;
            // **源族显式声明**：视觉段恒为 BF16 裸权重（FP8/AWQ 档都不量化塔）。
            // 不能用 `load_from_dir` 的 `detect`：Qwen4-FP8 目录里有一枚 PLE 的
            // `.weight_scale`（`ple_embedding.ngram_embedding.weight_scale`）⇒
            // detect 会把它当成 pack-quantized 半套而响亮拒；目录还带 PLE 的
            // I64 偏移表 ⇒ 必须走 `open_dir_allow_metadata`（I64/BOOL 不进索引）。
            let tsrc =
                owl_models::formats::safetensors::SafeTensorsSource::open_dir_allow_metadata(hf)?;
            let t_vision = std::time::Instant::now();
            load_component(self.face, &tower, &tsrc, topts).await?;
            owl_shared::log_info!(
                "boot",
                "Qwen4 视觉塔已装：model.visual.* {:.2}s（每 rank 复制，无 TP 切分/AR）",
                t_vision.elapsed().as_secs_f32()
            );
            Some(Arc::new(Vlm::from_tower(tower, vcfg)?))
        } else {
            None
        };

        // tokenizer-compat 是官方给 Jinja 生态的兼容词表；原生 tiktoken
        // 编码器尚未接（P0 短上下文先用兼容 tokenizer.json）。
        let tok_dir = if dir
            .join("tokenizer-compat")
            .join("tokenizer.json")
            .is_file()
        {
            dir.join("tokenizer-compat")
        } else {
            dir.to_path_buf()
        };
        let tok_spec = owl_models::formats::qwen3_5_0_8b().tokenizer;
        // Qwen4 走**官方分段协议**（system 段 = Reasoning effort、assistant 以
        // `<think>`(248068) 起手、数据段 allow_special=false）；其它家族仍用
        // `TokenizerSpec` 的前后缀对。
        let tokenizer = Tokenizer::from_spec(&tok_dir, &tok_spec)?
            .with_protocol(owl_models::tokenizer::Protocol::Qwen4);

        let rotary_dim =
            (local.text.qsa.head_dim as f32 * local.text.partial_rotary_factor).round() as usize;
        let max_pos = self.max_context_length.max(rotary_dim).max(1);
        let rope = Rope::new(
            max_pos,
            local.text.qsa.head_dim,
            rotary_dim,
            local.text.rope_theta,
        )?;
        let rctx = self.shard_ctx(dtype);
        owl_models::interpreters::eval_load(&rope, self.face, &rope.tables(), &rctx).await?;

        let spec = owl_models::formats::qwen4::load::compat_spec(&local, dtype, tok_spec.clone());
        // PLE 大表的装载事实：只有 `enable_ple` 且配置带 PLE 时才给 ——
        // 表本体（128 shard × F8）由引擎 boot 流式装进 pinned host 段。
        let ple = match enable_ple.then_some(local.text.ple.as_ref()).flatten() {
            None => None,
            Some(c) => {
                // **GGUF 档**：布局来自文件 KV（三块 I64 权威事实），表本体
                // 留在 mmap 里（`GgufPleTable`），不读全表、不进显存。
                if let Some(g) = &gguf_src {
                    let layout = g.kv().ngram_layout()?;
                    owl_shared::log_info!(
                        "gguf-ple",
                        "表内嵌：{} 行 × {} 维 IQ4_NL（host mmap，按行 gather + 设备解量化）",
                        g.ple_facts()?.0,
                        g.ple_facts()?.1
                    );
                    Some(PleLoad {
                        dir: dir.to_path_buf(),
                        gguf: match src {
                            Qwen4Src::Gguf(p) => Some(p.to_path_buf()),
                            _ => None,
                        },
                        cfg: c.clone(),
                        layout,
                        table: self.ple_table,
                    })
                } else {
                    let hf = src.hf_dir()?;
                    let layout = owl_models::formats::qwen4::load::load_ple_layout(hf, &cfg)?;
                    Some(PleLoad {
                        dir: hf.to_path_buf(),
                        gguf: None,
                        cfg: c.clone(),
                        layout,
                        table: self.ple_table,
                    })
                }
            }
        };
        // **装载分相汇总**（2026-12-19）：Qwen4 与 Qwen3.5 走同一套
        // `load.fam.<族>.<相>` + 逐键相（`load.convert` / `load.htod` / …）探针，
        // 这里与 27B 的 `load_awq` 对称打印，装载速度才可跨族/跨 build 对拍。
        owl_shared::metrics::query_metrics(
            &owl_shared::metrics::MetricsFilter::new().tag_prefix("load."),
        );
        owl_shared::metrics::log_top_info("load.", 20);
        let model: Arc<dyn CausalModel> = Arc::new(qmodel);
        // **MTP 头事实**（2026-12-13 W15d 立案）：本 GGUF 的 `blk.40.nextn.*`
        // 就是 MTP 草稿层（`Qwen4GgufSource::mtp_layers() > 0`），但**草稿面还没接**
        // `qwen4exp`（`gguf spec: 架构 qwen4exp 未接通`）⇒ 现在**不能**把主文件当
        // `mtp_dir` 报出去：`spec.draft = "auto"` 会挑 mtp 然后装配失败（实测把
        // 默认档直接弄崩）。待草稿面接通后改一行 = 这里换成
        // `gguf_src.filter(mtp_layers>0).map(main_path)`。
        //
        // 为什么这是 decode 的头号杠杆：没有草稿器 ⇒ **AL = 1.00**（`/debug/metrics`
        // 的 `decode.step` 计数 = 生成 token 数），若接通 MTP 拿到 AL≈2 就是 +100% t/s。
        Ok(LoadedModel {
            model,
            tokenizer,
            rope,
            spec,
            quant_plan: None,
            mtp_dir: self.mtp_override.clone(),
            vlm,
            ple,
            moe: moe_facts,
        })
    }

    /// Qwen3.5-0.8B(维度/键基座从**检查点**读:config.json 优先 + 形状
    /// 兜底;族预设只供 tokenizer 声明;装载走通用入口)
    // A3 同步隔离:引擎单线程模型;Arc 仅作共享句柄,不跨线程发送。
    #[allow(clippy::arc_with_non_send_sync)]
    pub async fn load_qwen35_0_8b(&mut self, dir: &Path) -> Result<LoadedModel> {
        self.load_qwen35_safetensors(dir, QuantPlan::F16, QuantPlan::F16, None)
            .await
    }

    /// **通用 HF safetensors 档(带量化计划)**(2026-10-28 装载管线 P2)。
    ///
    /// 与 [`Self::load_qwen35_0_8b`](Self::load_qwen35_0_8b) **同源**;差别只有
    /// 三个计划参数(主干 / 头 / 表)。为什么要这个入口:原函数把
    /// `QuantPlan::F16` **硬编码**在体内 ⇒ `[model] quant = "nvfp4"` 即使被
    /// 配置面接受也永远装不到(nvfp4 臂的声明根本不会产生 —— 实测 `quant=F16`
    /// 的 boot 日志就是那次静默失配的现场)。
    ///
    /// `quant_plan` 同时作为 `LoadedModel.quant_plan` 交给装配面:它决定
    /// `kernel-env` 的 tag 派生(没它就没有 `quant.nvfp4` ⇒ 算子被白名单拒)。
    #[allow(clippy::arc_with_non_send_sync)]
    pub async fn load_qwen35_safetensors(
        &mut self,
        dir: &Path,
        quant_plan: QuantPlan,
        head_plan: QuantPlan,
        embed_plan: Option<QuantPlan>,
    ) -> Result<LoadedModel> {
        let intent = crate::LoadIntent {
            quant: quant_plan,
            head: head_plan,
            embed: embed_plan,
        };
        self.load_safetensors_intent(dir, &intent).await
    }

    /// safetensors 目录源(装载意图已经算好;`load_arm` 与公开入口共用)
    async fn load_safetensors_intent(
        &mut self,
        dir: &Path,
        intent: &crate::LoadIntent,
    ) -> Result<LoadedModel> {
        let preset = owl_models::formats::qwen3_5_0_8b();
        let src = HfDirSource::open(
            dir,
            HfSourceCfg {
                preset: &preset,
                kind: HfKind::SafeTensors,
                log_tag: "safetensors",
                tokenizer_dir: None,
                shard: self.slice,
                vocab_split: self.vocab_split,
                rope: ROPE_QWEN35,
                draft: DraftPolicy::Probe,
                vision: self.vision,
                vision_path: self.mmproj.as_deref(),
                device_repack: false,
            },
        )?;
        self.load_source(Box::new(src), intent).await
    }

    /// W4A16 装载(E3;llm-compressor 产物目录):装载期重排到 marlin
    /// 布局,q_proj 等全部达标 Linear 走 foreign GEMM(REQ-PRE-01)
    #[allow(clippy::arc_with_non_send_sync)]
    pub async fn load_qwen35_0_8b_w4a16(
        &mut self,
        dir: &Path,
        tokenizer_dir: &Path,
    ) -> Result<LoadedModel> {
        if self.vision {
            return Err(ModelError::Msg(
                "[vision] enabled = true:0.8B 档尚未接视觉塔(仅 27B AWQ 档)".into(),
            ));
        }
        if self.mmproj.is_some() {
            return Err(ModelError::Msg(
                "[vision] path 仅用于 format = \"gguf\"（0.8B-W4A16 档无 mmproj 路径）".into(),
            ));
        }
        let preset = owl_models::formats::qwen3_5_0_8b();
        let src = HfDirSource::open(
            dir,
            HfSourceCfg {
                preset: &preset,
                kind: HfKind::W4A16,
                log_tag: "0.8B-W4A16",
                tokenizer_dir: Some(tokenizer_dir),
                shard: self.slice,
                vocab_split: self.vocab_split,
                rope: ROPE_QWEN35,
                draft: DraftPolicy::Off,
                vision: false,
                vision_path: None,
                device_repack: false,
            },
        )?;
        let intent = crate::LoadIntent {
            quant: QuantPlan::W4A16,
            head: QuantPlan::F16,
            embed: None,
        };
        self.load_source(Box::new(src), &intent).await
    }

    /// Qwen3.8-27B AWQ-INT4 装载(2026-10-01;cyankiwi g32-asym 检查点):
    /// marlin kU4(has_zp)内核;rope 与 0.8B 同参(theta 1e7 + rotary 64)。
    /// `head_plan`(C1,2026-10-11):untied lm_head 量化计划(唯一映射点
    /// owl_shared::config::HeadQuant → owl_models QuantPlan;量化方案
    /// = 配置枚举,loader 零硬编码)。
    ///
    /// `quant`(S2,2026-10-17;2026-10-17 由 `w4a8: bool` 升格为方案枚举):
    /// **主干**量化 plan —— `QuantPlan::W4A16Awq`(今天行为)/ `W4A8Awq`
    /// (a8 布局 + 激活 int8 + int8 张量核)。显式参数而非 env:量化方案改
    /// 语义(不是诊断旋钮),且入口(server boot)经 `engine::quant_plan_of`
    /// 从 `model.quant` 映射。**非主干两位 plan 在此响亮拒**(F16/W4A16
    /// 走 0.8B 线;馈错 = 静默降级到全部 f16,正是本仓禁止的那类错)。
    #[allow(clippy::arc_with_non_send_sync)]
    pub async fn load_qwen38_27b_awq(
        &mut self,
        dir: &Path,
        tokenizer_dir: &Path,
        head_plan: QuantPlan,
        quant: QuantPlan,
    ) -> Result<LoadedModel> {
        self.load_qwen38_27b_awq_with_embed(dir, tokenizer_dir, head_plan, quant, None)
            .await
    }

    /// **表计划覆盖入口**(P8,2026-10-22):`embed_plan = Some(I8W)` ⇒ embed 表
    /// int8(q/s 派生键;省 ~1.2G);`None` = 走检查点原表计划。
    #[allow(clippy::arc_with_non_send_sync)]
    pub async fn load_qwen38_27b_awq_with_embed(
        &mut self,
        dir: &Path,
        tokenizer_dir: &Path,
        head_plan: QuantPlan,
        quant: QuantPlan,
        embed_plan: Option<QuantPlan>,
    ) -> Result<LoadedModel> {
        let intent = crate::LoadIntent {
            quant,
            head: head_plan,
            embed: embed_plan,
        };
        self.load_awq(dir, tokenizer_dir, &intent).await
    }

    /// AWQ 目录源 + 装载计时(`load.27b.total` 是既有观测面,必须保留)
    async fn load_awq(
        &mut self,
        dir: &Path,
        tokenizer_dir: &Path,
        intent: &crate::LoadIntent,
    ) -> Result<LoadedModel> {
        let _ = owl_shared::metrics::init_metrics(owl_shared::metrics::MetricsStore::new());
        owl_shared::metrics::with_metrics_store(|s| {
            s.timer_begin("load.27b.total", file!(), line!());
        });
        let preset = owl_models::formats::qwen3_8_27b();
        let device_repack = self.repack_choice()?;
        let src = HfDirSource::open(
            dir,
            HfSourceCfg {
                preset: &preset,
                kind: HfKind::Awq,
                log_tag: "27B-AWQ",
                tokenizer_dir: Some(tokenizer_dir),
                shard: self.slice,
                vocab_split: self.vocab_split,
                rope: ROPE_QWEN35,
                draft: DraftPolicy::Directory,
                vision: self.vision,
                vision_path: self.mmproj.as_deref(),
                device_repack,
            },
        )?;
        let out = self.load_source(Box::new(src), intent).await?;
        owl_shared::metrics::with_metrics_store(|s| {
            let _ = s.timer_end("load.27b.total", file!(), line!());
        });
        owl_shared::metrics::query_metrics(
            &owl_shared::metrics::MetricsFilter::new().tag_prefix("load."),
        );
        owl_shared::metrics::log_top_info("load.", 20);
        Ok(out)
    }
}

/// **STRP v1 profile 读取**（`[store.moe] profile`；与 Strata 的
/// `tools/make_profile.py` / `--expert-profile` 同格式）：
///
/// ```text
/// magic "STRP" | u32 version=1 | u32 n_layers | u32 n_experts |
/// **Qwen4 的权重来源**（2026-12-13）：HF 目录 vs GGUF 单文件（可 split）。
#[derive(Clone, Copy, Debug)]
pub enum Qwen4Src<'a> {
    /// HF / AWQ / FP8 目录（`config.json` + safetensors）
    Dir(&'a Path),
    /// GGUF 首片文件（tokenizer 取**同目录**；视觉/PLE 表仍需 HF 目录）
    Gguf(&'a Path),
}

impl Qwen4Src<'_> {
    /// tokenizer 所在目录（GGUF 与 `.gguf` 同目录）。
    fn tokenizer_dir(&self) -> &Path {
        match self {
            Self::Dir(p) => p,
            Self::Gguf(p) => p.parent().unwrap_or(Path::new(".")),
        }
    }

    /// 需要 HF 目录的件（视觉塔 / PLE 表）用的目录；GGUF 档**响亮拒**。
    fn hf_dir(&self) -> Result<&Path> {
        match self {
            Self::Dir(p) => Ok(p),
            Self::Gguf(_) => Err(ModelError::Msg(
                "Qwen4 GGUF: 本件需要 HF 目录（视觉塔走 `model.visual.*`、PLE 表是 safetensors \
                 分片），GGUF 档请关掉对应开关（首版点火 = 纯文本 + PLE off）"
                    .into(),
            )),
        }
    }
}

/// u32 want | u32 n_ranked | n_ranked × (u16 layer, u16 expert)
/// ```
///
/// 语义：pair 的**文件顺序 = 路由热度降序**；本函数把它折成每层一条排名
/// （长度 n_experts，未被列出的 expert 按 id 升序补尾 —— 不静默丢）。
/// 维度不符 / 版本不符 / pair 越界 ⇒ 响亮拒（不静默降级成"按 id 填"）。
pub fn read_expert_profile(path: &Path, layers: usize, experts: usize) -> Result<Vec<Vec<u32>>> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)
        .map_err(|e| ModelError::Msg(format!("profile {}: 打不开: {e}", path.display())))?;
    let mut head = [0u8; 24];
    f.read_exact(&mut head)
        .map_err(|e| ModelError::Msg(format!("profile {}: 头部读失败: {e}", path.display())))?;
    if &head[0..4] != b"STRP" {
        return Err(ModelError::Msg(format!(
            "profile {}: 不是 STRP v1（magic 不符）",
            path.display()
        )));
    }
    let u = |i: usize| {
        u32::from_le_bytes([
            head[4 + i * 4],
            head[5 + i * 4],
            head[6 + i * 4],
            head[7 + i * 4],
        ])
    };
    let (version, nl, ne, _want, n_ranked) = (u(0), u(1), u(2), u(3), u(4));
    if version != 1 {
        return Err(ModelError::Msg(format!(
            "profile {}: 版本 {version} ≠ 1",
            path.display()
        )));
    }
    if nl as usize != layers || ne as usize != experts {
        return Err(ModelError::Msg(format!(
            "profile {}: {nl}×{ne} 与模型 {layers}×{experts} 不符",
            path.display()
        )));
    }
    let mut raw = vec![0u8; n_ranked as usize * 4];
    f.read_exact(&mut raw)
        .map_err(|e| ModelError::Msg(format!("profile {}: 排名段读失败: {e}", path.display())))?;
    let mut rank: Vec<Vec<u32>> = vec![Vec::with_capacity(experts); layers];
    for i in 0..n_ranked as usize {
        let l = u16::from_le_bytes([raw[i * 4], raw[i * 4 + 1]]) as usize;
        let e = u16::from_le_bytes([raw[i * 4 + 2], raw[i * 4 + 3]]) as usize;
        if l >= layers || e >= experts {
            return Err(ModelError::Msg(format!(
                "profile {}: 第 {i} 对 (layer {l}, expert {e}) 越界",
                path.display()
            )));
        }
        if rank[l].contains(&(e as u32)) {
            continue; // 重复 pair：首个出现位置即热度位置
        }
        rank[l].push(e as u32);
    }
    for (l, r) in rank.iter_mut().enumerate() {
        r.truncate(experts);
        let mut seen = vec![false; experts];
        for &x in r.iter() {
            seen[x as usize] = true;
        }
        for (e, s) in seen.iter().enumerate() {
            if !s {
                r.push(e as u32);
            }
        }
        debug_assert_eq!(r.len(), experts, "层 {l} 排名补齐后必须 = E");
    }
    Ok(rank)
}

#[cfg(test)]
mod profile_tests {
    use super::read_expert_profile;

    fn write_strp(path: &std::path::Path, nl: u32, ne: u32, pairs: &[(u16, u16)]) {
        let mut v = Vec::new();
        v.extend_from_slice(b"STRP");
        for x in [1u32, nl, ne, pairs.len() as u32, pairs.len() as u32] {
            v.extend_from_slice(&x.to_le_bytes());
        }
        for (l, e) in pairs {
            v.extend_from_slice(&l.to_le_bytes());
            v.extend_from_slice(&e.to_le_bytes());
        }
        std::fs::write(path, v).unwrap();
    }

    #[test]
    fn strp_v1_ranking_and_tail_fill() {
        let p = std::env::temp_dir().join("owl-strp-test.bin");
        // 层1：expert 3 最热、其次 1；层0：只有 2 被列出 ⇒ 其余按 id 升序补尾
        write_strp(&p, 2, 4, &[(1, 3), (1, 1), (0, 2)]);
        let r = read_expert_profile(&p, 2, 4).expect("读 profile");
        assert_eq!(r[0], vec![2, 0, 1, 3]);
        assert_eq!(r[1], vec![3, 1, 0, 2]);
        // 维度不符 ⇒ 拒
        assert!(read_expert_profile(&p, 3, 4).is_err());
        assert!(read_expert_profile(&p, 2, 8).is_err());
        // magic 不符 ⇒ 拒
        std::fs::write(&p, b"NOPE").unwrap();
        assert!(read_expert_profile(&p, 2, 4).is_err());
        let _ = std::fs::remove_file(&p);
    }
}
