//! 全量配置总账 + 统一 loader(2026-10-10 显式配置模块;显式依赖律终点)。
//!
//! **定位**:全 workspace 唯一的配置**定义面** —— 每个配置键在此登记
//! (键名/类型/缺省/归属 module),[`OwlConfig::load`] 是唯一 loader。
//! 消费方(engine/cuda/models/server)一律 `from_config(&OwlConfig)`
//! 组装各自的 knobs/options,**零 env 直读、零散点 parse**。
//!
//! **叠加式加载**(配置层不认识名字:profile 只是预先写好的
//! 一份配置文件,由入口(`-p <profile_path>`)直接给出路径当
//! "基准文件"传入):
//!
//! ```text
//! Default(代码缺省) → Flavor/Profile(基准档) → 位置参数 → --site → CLI(--set/旗标)
//!                   → [intent] 派生(只填空;显式低层键优先)
//! ```
//!
//! **意图层**(2026-10-20,`config::{intent,memory,resolve}`):`profiles/*.toml`
//! 只写 6–10 个意图键(`model/hardware/goal/context/concurrency/spec/kv/kvmem/
//! graphs/reuse`),由唯一派生器展开成低层键;`context = "max"` 用内存模型
//! 求解(与引擎 `[vram-gov]` 同算式,另补 activation/稳定裕度)。**派生结果仍是
//! 一份 `OwlConfig`**;每个叶子键的来源记在 [`Origins`](`ResolvedConfig::origins`)
//! —— `--check` / `--print-config` / `--explain` 都读它。旧低层档/testdata
//! 无 `[intent]` ⇒ 解析器不介入,零变化。
//!
//! **继承 `extends`**(2026-10-18):任一被加载的文件可在顶层写
//! `extends = "other.toml"`(相对路径 = 相对本文件目录)—— 被继承者先合并、
//! 本文件覆盖之,链可嵌套;环/超深/类型非法 = 响亮拒。子档只写「与 base 不同的
//! 项」(站点档 base.toml → 设备档 → 实验档)。字符串直载(`from_toml_str`)
//! 无文件上下文 ⇒ 含 extends 即拒。
//!
//! 预设档只锁"**必须成套**"的旋钮(避免手拼组合踩约束,如 spec depth
//! 无草稿目录空转、verify 图撞缺省 slab);实验旋钮在用户文件临时改即可,
//! 无需绕预设。**env 彻底退出正式配置链**(缩编裁决:env 只剩 OWL_CONFIG
//! 路径兜底等隐藏键 + 测试域账外自读)。
//!
//! **类型纪律**:枚举严格(ModelFormat/QuantScheme/ParallelMode/SamplerMode ——
//! 反序列化非法值直接报错;GraphInstantiateFlags 结构化布尔位面),不许 String 和稀泥;
//!
//! **全量配置总账**(键 → module;新键必须在此登记,禁止账外键):
//!
//! | module | 键 | 类型/缺省 |
//! |---|---|---|
//! | (顶层) | extends | String 或 [String] / 无 —— 继承(按序覆盖,**后者胜**);
//! |   |   | 相对路径 = 相对**声明它的文件**目录,也支持绝对;BOM/环/超深/类型非法 = 拒启。|
//! |   |   | 子档可只写差异;完整性按**合并结果**判(父辈字段算数)。直载 `from_toml_str` 不解析 |
//! | (顶层) | intent | 表 / 无 —— **意图层**(派生后摘除;见 `config/intent.rs`) |
//! | (顶层) | site | 表 / 无 —— **站点映射**(model_path/draft_path/bind/device;
//! |   |   | 派生后摘除;路径/卡位不入库) |
//! | server | bind | String / "127.0.0.1:8135" |
//! | server | template_vars | String / ""(chat 模板变量文件；模板变量不属于引擎配置) |
//! | server | template_path | Option / None(模板覆盖) |
//! | runtime | max_concurrency | usize / 1(同时活跃请求上限；GDN 状态格由它派生) |
//! | runtime | max_generation_length | usize / 32768(单请求生成上限；未带 max_tokens 也用它) |
//! | runtime | max_context_length | usize / 4096 |
//! | runtime | prefill_chunk | usize / 512（性能旋钮；尾块合并收成引擎定值 0） |
//! | runtime | max_batch | ~~派生~~（= min(max_concurrency,8)；不是 TOML 键） |
//! | ~~runtime~~ | *(slice_every / slice_tokens 2026-11-16 退役：相位节奏 = 内核常数 `SLICE_EVERY`=8，片长归引擎的正常 prefill 步)* |
//! | runtime | admission_on_full | String / "reject"(准入满员姿态;`reject` \| `queue` \| `queue:<ms>`) |
//! | runtime | ttft_on_expire | TtftOnExpire / "ignore"(首 token 超期动作;`ignore` 静默继续 \| `warn` 警告继续 \| `stop` 警告并停) |
//! | ~~runtime~~ | *(腾挪/压力 8 键 2026-11-16 退役：`idle_compact` / `pressure_*` / `host_pressure_*`)* | → `owl_store::PressurePolicy`（零旋钮；水位由池几何导出） |
//! | runtime | test_device | 测试域(不入 toml) |
//! | parallel | mode | ParallelMode 枚举 single\|tensor / single |
//! | parallel | device | [String] 卡位(BDF / UUID / find-name;**禁 CUDA 序号**);空 = 自动挑空闲卡 |
//! | parallel | tp_ar / tp_ar_f8 / tp_vocab_split | TP 档(见字段注;tp_ar = v1\|fused\|ar2) |
//! | model | format | ModelFormat 枚举 safetensors\|awq\|gguf / safetensors |
//! | model | path / name | Option<PathBuf> / None(模型目录或 .gguf 单文件) |
//! | model | quant | QuantScheme(safetensors/awq: w4a16\|w4a8;gguf: q4k\|iq4\|iq3) |
//! | model | mtp_dir | Option<String> / None(MTP 头覆盖;None = 检查点自带 / 同 GGUF 文件) |
//! | model | head_quant | HeadQuant 枚举("off"\|"rtn-int4-g32"\|"rtn-int8-row")/ off |
//! | store.kv | kv_dtype | KvDtype 枚举 `f16\|fp8\|int8` / f16(主 KV 池存储格式;2026-11-04 由两个布尔合成单键) |
//! | store.gdn | snap_device_slots / snap_session_cap / snap_tail_keep / snap_session_device_cap | usize / 4、30、12、0 |
//! | store | vram_budget / vram_activation_reserve | f64、u64 / 0.97、714 |
//! | store | vram_offbook_bound_mb | u64 / 1536(**闭合审计绊线**：少算/多算超它即拒启) |
//! | store | prefix_cache | bool / true(缓存可占整池;逐出到 host/disk) |
//! | vision | enabled | bool / false(视觉塔开关;`path` 可指向 GGUF `mmproj-*.gguf` 或 HF/AWQ 独立 SafeTensors 塔目录) |
//! | vision | image_evict | bool / false(**前缀无感删除**:图像段打标记 ⇒ 页对齐 + 删除即位置帧平移,需 `[store] prefix_cache`) |
//! | vision | image_evict_pad | str / "。"(图像段页对齐 pad 词;必须恰 1 token;空 = 自动) |
//! | vision | max_pixels / path | usize 0 / Option None(图像预处理像素封顶 / 视觉塔权重路径) |
//! | vision | graph | bool / **true**(视觉塔按 grid 捕获 CUDA 图:小网格首图捕获、后续 htod+回放) |
//! | ~~store~~ | *(prefill_align_tail / snap_msg_boundary / snap_evict_anchor 2026-11-16 退役：删键**默认开**，门由消费者/几何导出)* |
//! | ~~store.gdn~~ | *(snap_decode_stride / snap_msg_min_gap / snap_msg_min_span 2026-11-17 退役；snap_msg_recent / snap_structural_reserve 2026-11-18 v4 退役 —— 统一为 `snap_session_cap` + `snap_tail_keep`)* |
//! | store | ram_pool_size | usize / 0(**宿主总池**,KV 与快照共享;0 = 关层) |
//! | store | disk_pool_size | usize / 0(**磁盘总池**,KV 与快照共享;0 = 关层) |
//! | store | disk_pool_dir | String / ""(磁盘内容目录;**重启扫目录回填账**;空 = 关层) |
//! | spec | depth / draft / dumb | usize 0(off)、SpecDraft auto/mtp/dflash2、flag |
//! | spec | draft_window / draft_ring_output_reserve | usize / 0(auto 2048)、2048(DFlash2 环窗口 / 一轮输出预留) |
//! | store.kv | draft_kv_dtype | DraftKvDtype `bf16\|fp8` / bf16（2026-11-16 由 `[spec]` 迁入） |
//! | ~~spec~~ | *(dflash_walk 2026-11-17 迁 `[probes] dflash_walk`：AL 消融量具，不是生产配置)* |
//! | ~~spec~~ | *(q_alpha / q_floor / q_host 2026-11-17 退役：q 默认值已定谳，收成引擎常数；标定 dump 迁 `[probes] q_dump`)* |
//! | spec | mtp_window / mtp_sink | usize / 0、64(MTP 草稿读视图;0 = full) |
//! | spec | mtp_head_rows | usize / 0(MTP/DFlash2 草稿打分头只算前 N 行;0 = 全表;只接 int8-row 头) |
//! | spec | mtp_dense_quant | MtpDenseQuant `f16\|w4g32` / f16(MTP 稠密件装载期量化;只影响 AL) |
//! | spec | mtp_window_min_ctx | usize / 0(短 ctx 不压缩的门槛) |
//! | spec | adaptive_depth / depth_min / depth_max / depth_switch_ctx / adaptive_min_tpr | flag / false、3、0、49152、3.0(MTP 多档图族 + T1b 门；depth_max = 长窗口上限) |
//! | sampling | mode | SamplerMode 枚举("greedy"\\|"sampling")/ sampling |
//! | sampling | temp / topk / topp / rep_penalty / frequency_penalty / presence_penalty | 1.0 / 20 / 0.95 / 1.0 / 0.0 / 0.0 |
//! | load | verify / debug_tap | flag / false |
//! | dispatch | qkv_fuse / gdn_fused_decode / gdn_fused_decode_v2 | bool / 全真(**正语义**) |
//! | dispatch | force_naive_prefill | flag / false(原 `prefill_split` 已退役:FI 恒在用,分支不可达) |
//! | dispatch | ~~flashinfer~~ | **已移除(2026-10-13):FI 恒启用,无开关** |
//! | dispatch | gdn_chunked | bool / **true**(定谳;形状门自动回落) |
//! | dispatch | gdn_scalar | flag / false |
//! | dispatch | resolve_trace / host_argmax / ts_probe | flag / false |
//! | kernel | verify_arm / decode_arm | **单值枚举** / "owlv2" 缺省(fi、xqa 为候选;decode 无 prefill) |
//! | kernel | gguf_mmvq_l2_mib | usize / **4**(0 = 关;GGUF 小 n 装得进 L2 ⇒ 让 MMVQ 赢) |
//! | kernel | gguf_tile / gguf_cublas / gguf_mmq2 / gguf_mmq / gguf_smem | bool / 全 true |
//! | kernel | fi_cuda_graph | bool / false(图档瓦;FI 臂的配套件) |
//! | kernel | fi_plan | FiPlanMode 枚举 baked\|host-sync / host-sync(plan 表权威;baked 上界恒 = max_context_length) |
//! | spec | depth | usize / 0;上限 = `SPEC_DEPTH_MAX` = 15(超限拒启) |
//! | dispatch | allowed_ops | **已退役**(旧键 `deny_unknown_fields` 拒启;准入走 tag filter) |
//! | dispatch | tag_wildcard | bool / false(诊断 `*`:跳过 tag 过滤) |
//! | kvmem | select_decode / select_partial / index / index_gpu / pool_overcommit | flag / false、true(index_gpu 缺省 true) |
//! | kvmem | workspace_per_req / select_sink / select_recent / recall_every | usize / 2240、2、4、1 |
//! | kvmem | coverage_probe / analyze_at_ctx / coverage_scheme_probe / coverage_scheme_min_ctx / coverage_analyze_every | 见字段注(诊断面) |
//! | kvmem | evict_policy / dense_floor_mib | 见字段注(lru\|lrfu[:λ]) |
//! | kvmem | bulk_drop_when_tier_full | bool / false(整枝塌缩:宿主/磁盘装不下时允许一次丢整段) |
//! | probes | step_profile / perf_level / gdn_dump / debug | flag / false |
//! | probes | step_gate / step_gate_ms / step_gate_us / step_gate_every | StepMode("off"\|"sticky"\|"single") / 50 / 0(覆盖 ms) / 1 |
//! | log | level / tags_allow / tags_deny / file / max_mb / keep / timestamp | 见模块 |
//! | probes | trace_gate / dflash_probe / raw_completion / prompt_dump / live_diag | flag / false |
//! | probes | dflash_walk | DflashWalk 枚举("conditional"|"fixed_pred"|"unary")/ conditional(AL 消融量具；只服务 DFlash2) |
//! | probes | q_dump | String / ""(草稿 q 标定 JSONL 路径；空 = 关) |
//! | probes | logit_dump | String / ""(逐步 logits top-K 的 JSONL 路径；id+值；空 = 关) |
//! | probes | prefill_bisect | flag / false(层间 hidden 行 checksum;诊断) |
//! | probes | kv_dump_at | Option<usize> / None(KV 页差分落点) |
//! | cuda | srv_timing / cap_prof / launch_sync / launch_time | flag / false |
//! | cuda | trace_ring | usize / 0(关;>0 = 发射账容量) |
//! | cuda | d2h_prof / gpu_prof / free_legacy | flag / false |
//! | cuda | graph_flags | { upload } / false |
//! | cuda | capture_slab_mb | Option<usize> / None(hint 定量) |
//! | cuda | *(nvrtc_include/native_aot 2026-10-13 退役 —— NVRTC 已删)* | — |
//! | graph | no_graph | flag / false(总闸:eager 直发,跳过**全部**图捕获) |
//! | agent | template_path | Option<String> / None(相对路径 = 相对 model.dir;`[agent]` 段已解散，现住 `[server]`) |

//! | agent | auto_disable_thinking_with_tools | flag / false(有工具即关思考) |
//! | agent | default_reasoning_effort | Option<String> / None(OpenAI 同名协议值,
//! |   |   | 模板值域 none/low/medium/high…;None = 不传让模板取默认) |
//!
//! 账外键(不入公共面):测试私有旋钮(OWL_GATE_*/OWL_E2E_*/OWL_SWEEP_*/
//! OWL_WS_MUL/SPLIT_*/MARLIN_*/FI_DEBUG/OWL_27B_STRICT/OWL_HF_PARITY ——
//! 测试用例自由直读)、构建期键(build.rs 例外)、OWL_CONFIG(loader 路径
//! 兜底,server 入口读)、OWL_TEST_CONF(`#[owl_test]` 的**唯一**测试环境档
//! 入口 —— 每用例 overlay 改走 `testdata/cases/**` 约定路径,见 testkit::case
//! 与 docs/arch/owl-test-macro.md)。

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::file_loader;

pub mod intent;
pub mod memory;
pub mod resolve;

pub use intent::Intent;
pub use resolve::{Origin, Origins, ResolveMeta};

// ============================================================================
// §1 枚举与位面(严格类型;非法值反序列化即报错,不许 String 和稀泥)
// ============================================================================

/// **模型格式**(`model.format`;2026-10-21 取代 `model.kind`)。
///
/// 语义 = **权重怎么摆**,与"量化到几比特"正交(后者是 `model.quant`)：
/// - `safetensors` = 普通 HF 检查点目录(`config.json` + `*.safetensors`);
/// - `awq` = AWQ pack-quantized 家族(cyankiwi 系;int4 权重已烘焙);
/// - `gguf` = `.gguf` 单文件(超参/词表/模板/rope/权重全从文件取)。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelFormat {
    /// 普通 HF safetensors 目录
    #[default]
    Safetensors,
    /// AWQ pack-quantized 检查点
    Awq,
    /// Qwen4 官方 block-FP8 目录（routed experts FP8 + PLE host）
    #[serde(rename = "qwen4")]
    Qwen4,
    /// GGUF 单文件
    Gguf,
}

/// 并行模式(`parallel.mode`;2026-10-21;2026-12-13 加 `pipeline`)。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ParallelMode {
    /// 单卡(默认;`device` 0 项 = 自动挑,1 项 = 钉卡)
    #[default]
    Single,
    /// 张量并行(TP2;`device` 0 项 = 自动挑两张,2 项 = 钉卡)
    Tensor,
    /// **流水线并行 / Layer Split**(v1 只 2 段;`device` 2 项,列表序 = stage 序)。
    ///
    /// 与 `tensor` 的根本差别:**不切任何张量、不做归约** —— 层切成连续区间,
    /// 每段算完把 4 条 HC 流搬到下一段;每层算术与单卡逐位相同。
    /// 收益是**容量**(每卡只装自己那段的权重/专家/KV),不是单步速度。
    Pipeline,
}

/// **层切点**(`parallel.layer_split`;2026-12-13 M1)。
///
/// 语义 = **后一段的首层号列表**(严格升序):
/// - `Auto` = boot 期按两卡 free 与本段每层字节账算;
/// - `At([20])` = 第二段从第 20 层起(v1 只接 1 个切点 ⇒ 2 段)。
///
/// 配置写法是**字符串**(`"auto"` / `"20"` / `"18,31"`),不用表结构 ——
/// 字符串解析在 [`FromStr`] 单点,拒空项/0 起点/非升序。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum LayerSplit {
    #[default]
    Auto,
    At(Vec<usize>),
}

impl LayerSplit {
    /// 本档是否显式切点(诊断/日志用)。
    pub fn is_auto(&self) -> bool {
        matches!(self, Self::Auto)
    }
}

impl std::str::FromStr for LayerSplit {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        let t = s.trim();
        if t.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        if t.is_empty() {
            return Err("`layer_split` 为空：写 \"auto\" 或首层号（如 \"20\"）".into());
        }
        let mut at = Vec::new();
        for part in t.split(',') {
            let p = part.trim();
            let v: usize = p.parse().map_err(|_| {
                format!("`layer_split` 项 {p:?} 不是整数（例：\"auto\" / \"20\" / \"18,31\"）")
            })?;
            if v == 0 {
                return Err(format!("`layer_split` 含 0（首层号必须 ≥ 1；得 {t:?}）"));
            }
            if at.last().is_some_and(|&prev| v <= prev) {
                return Err(format!("`layer_split` 必须严格升序（得 {t:?}）"));
            }
            at.push(v);
        }
        Ok(Self::At(at))
    }
}

impl std::fmt::Display for LayerSplit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::At(v) => {
                let joined: Vec<String> = v.iter().map(|x| x.to_string()).collect();
                f.write_str(&joined.join(","))
            }
        }
    }
}

impl Serialize for LayerSplit {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for LayerSplit {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl serde::de::Visitor<'_> for V {
            type Value = LayerSplit;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("`auto` 或首层号（如 20 / \"20\" / \"18,31\"）")
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<LayerSplit, E> {
                v.parse().map_err(E::custom)
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<LayerSplit, E> {
                if v == 0 {
                    return Err(E::custom("layer_split 含 0（首层号必须 ≥ 1）"));
                }
                Ok(LayerSplit::At(vec![v as usize]))
            }
            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<LayerSplit, E> {
                if v <= 0 {
                    return Err(E::custom("layer_split 必须 ≥ 1"));
                }
                Ok(LayerSplit::At(vec![v as usize]))
            }
        }
        d.deserialize_any(V)
    }
}

/// **TP all-reduce 拓扑档**(`parallel.tp_ar`;2026-10-27 单键化)。
///
/// 三档是能力阶梯:每级在自己形状门不满足时**显式**落回下一级
/// (形状门在 `models::interpreters::eval` 的 AR 发射处)。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TpArMode {
    /// **两核**：`stage`(写本端槽) → `reduce`(读对端槽)；载荷不限
    #[serde(rename = "stage-reduce")]
    #[default]
    StageReduce,
    /// **单核融合**（stage+reduce 同核 + 尾部 rendezvous）；fp8 载荷仍走两核
    #[serde(rename = "fused-rendezvous")]
    FusedRendezvous,
    /// **单核 barrier-only，pull**（写本端槽、读对端槽）；非 fp8 小包 ≤256KiB
    #[serde(rename = "barrier-pull")]
    BarrierPull,
    /// **单核 barrier-only，push**（写对端槽、读本端槽；P2P store）；
    /// 与 `BarrierPull` 相对。
    /// 目的：让两卡同时向对方发数据，减少对端读延迟与“一卡等另一卡”。
    /// **实测（2026-11-17，3090 TP2/d5/136k）：与 pull 中性（95.3 vs 94.6 t/s，
    /// 6.07 vs 6.13 J/tok）**；需 `PROT_READWRITE` peer alias。
    /// ⚠️ **3080 对勿开**（P2P 写方向风险；保持 `barrier-pull`）。
    #[serde(rename = "barrier-push")]
    BarrierPush,
}

impl TpArMode {
    /// 拓扑字符串(日志/`--print-config` 自证)
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StageReduce => "stage-reduce",
            Self::FusedRendezvous => "fused-rendezvous",
            Self::BarrierPull => "barrier-pull",
            Self::BarrierPush => "barrier-push",
        }
    }

    /// 融合核是否在场(`Fused`/`Ar2` 都自带 fused 回落)
    pub const fn uses_fused(self) -> bool {
        matches!(
            self,
            Self::FusedRendezvous | Self::BarrierPull | Self::BarrierPush
        )
    }

    /// barrier-only AR-2 是否在场
    pub const fn uses_ar2(self) -> bool {
        matches!(self, Self::BarrierPull | Self::BarrierPush)
    }

    /// AR-2 是否走 push（写对端槽、读本端槽）
    pub const fn uses_ar2_push(self) -> bool {
        matches!(self, Self::BarrierPush)
    }
}

/// **TP 卡间通信通道**(`parallel.tp_comm`;2026-11-04)。
///
/// - `p2p`(缺省)= 现役 VMM peer alias + 自研 AR 核(需要可用的 P2P 驱动);
/// - `host` = pinned host-mapped staging(`cudaHostAlloc MAPPED|PORTABLE`),
///   复用同一套 stage/reduce 协议与图回放;不需要 `cuDeviceCanAccessPeer`/BAR1。
///   这是无 P2P 驱动环境的兜底通道,带宽/延迟低于 P2P。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TpCommMode {
    /// 现役 P2P(VMM peer alias)
    #[default]
    P2p,
    /// pinned host-mapped 中转(无 P2P 兜底)
    Host,
}

impl TpCommMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::P2p => "p2p",
            Self::Host => "host",
        }
    }
}

/// 采样模式(sampling.mode;原 `!= "greedy"` 字符串和稀泥废除)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SamplerMode {
    /// 贪心(恒等门/测试口径)
    Greedy,
    /// 采样(缺省 = 成功推理默认姿势)
    #[default]
    Sampling,
}

/// **主 KV 池存储格式**(`[store.kv] kv_dtype`)。
///
/// 2026-11-04 用户裁决:原 `kv_fp8` / `kv_int8` **两个布尔**表达三种状态,
/// 既允许 `true+true`(互斥门才拦)、也让"f16"只能靠"都没写"隐含表达 ——
/// 违「模型状态不收隐式组合」。收敛成一个枚举:`f16 | fp8 | int8`。
///
/// 类型纪律:非法值 = 反序列化期响亮拒(`deny_unknown_fields` 之上再加
/// serde 枚举,`--set store.kv.kv_dtype=x` 当场上报可用值)。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum KvDtype {
    /// 主池 f16(缺省;64 KiB/token)
    #[default]
    F16,
    /// fp8 **e4m3**(32 KiB/token;`kernel.prefill_shadow` 只对本档有效)
    Fp8,
    /// **int8**(K int8 + V token-major + 两张 scale;30 系默认档)
    Int8,
}

impl KvDtype {
    /// 日志/`--print-config` 用的稳定词形(与 TOML 取值逐字一致)。
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Fp8 => "fp8",
            Self::Int8 => "int8",
        }
    }

    /// 主池每元素字节数(K 与 V 同宽):f16 = 2,其余 = 1。
    pub fn bytes_per_elem(self) -> usize {
        match self {
            Self::F16 => 2,
            Self::Fp8 | Self::Int8 => 1,
        }
    }
}

/// **草稿池 KV 存储格式**(`[store.kv] draft_kv_dtype`)。
///
/// 2026-11-04 与主池同批:草稿池原先也是"布尔当 dtype"(`draft_kv_fp8`),
/// 收敛成枚举。草稿只有两档:BF16(缺省,环窗口 2048 的 bf16 池)/ fp8 e4m3
/// (偷显存档 —— 池体积减半,读核走 K0WriteFp8 / NaiveAttnNcFp8kv)。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DraftKvDtype {
    /// bf16(缺省;草稿执行 dtype = BF16)
    #[default]
    Bf16,
    /// fp8 e4m3
    Fp8,
}

impl DraftKvDtype {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
        }
    }
}

impl std::fmt::Display for DraftKvDtype {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::fmt::Display for KvDtype {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// lm_head 量化方案(model.head_quant;2026-10-11 由 bool 升格:
/// 量化方案是一等配置面,新增方案 = 加枚举值 + loader 映射,
/// 禁回生字符串/布尔和稀泥)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum HeadQuant {
    /// 关闭(untied lm_head 保持 f16 直读;对照系)
    #[default]
    Off,
    /// **已禁用（2026-12-08 用户裁决）**：lm_head 最低 q8，禁止 int4。
    /// 枚举保留以解析历史配置文件，配置门会响亮拒绝。
    RtnInt4G32,
    /// **per-row 对称 int8**(P1.5-a,2026-10-20):`s_o = absmax/127`,
    /// `q = RN-even(w/s)`;装载期现算。m=1 走 `owl_gemv_i8w_bf16`
    /// (单步 1.76 → ~0.89 ms);spec m=7/8 走 `owl_gemv_i8w_mt_*`
    /// (2026-10-22,权重只读一遍;8 token 2.07 ms / 7 token 1.45 ms)。
    /// 质量门 = top-1 ≥99.9% + 贪心 256 逐字。
    RtnInt8Row,
    // 预留:GptqInt4G128(需自采 hidden states 产量化,另案)、
    // RtnInt8G128(中间档)——加值时同步 loader 映射与质量门台账
}

/// **稠密主干量化方案**（内部派生，**不是配置键**）。
///
/// 唯一真源 = `[model] quant`：Qwen4 + `w4a16`/`w4a8` ⇒ 稠密主干
/// **block-FP8**（`Fp8`）；其余 ⇒ `F16`。不再提供 `[model] dense_quant`
/// 覆盖键 —— 该键曾让 `quant=w4a16` 的档实际跑 F16/I8。
///
/// 为什么 Qwen4 AWQ 默认不再是 W4A16：2026-12-19 的 64K 自然文本 A/B
/// 已证伪「W4A16 dense 长上下文可用」——W4A16 输出丢 marker，F16 正确；
/// W4A16 相对 F16 省 2332 MiB，而 block-FP8 约只多 ~1 GiB 且保留 8-bit
/// 尾数，24G 单卡生产档仍可装下（详见 roadmap.local
/// `2026-12-19-Qwen4-100K上下文-Pi-agent-实测.md` §7）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DenseQuant {
    #[default]
    F16,
    /// **W4A16（AWQ g32-sym，装载期 RTN）**：保留为旧档/对照（显式构造
    /// `EngineKnobs` 用；`[model] quant` 不再派生到它）。
    W4a16,
    /// **block-FP8（E4M3 + 128×128 `scale_inv`）**：稠密主干（BF16 裸权重）
    /// 装载期按 128×128 块现量化，走既有 `GemmF8wA16TcMt*` / `GemvF8wF16`
    /// 核族（sm86 无 FP8 MMA，核内块反量化后走 f16/bf16 Tensor Core）。
    Fp8,
}

/// **embedding 表量化方案**(model.embed_quant;P8 2026-10-22)。
///
/// 27B 的 `embed_tokens` 是 2,425 MiB(f16);int8 per-row 后 ~1.2G,
/// 查表走 `owl_embed_i8_f16`。只支持 untied(独立 lm_head);tied 档
/// 构造期响亮拒。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EmbedQuant {
    /// f16 表(检查点原样;对照/默认)
    #[default]
    F16,
    /// per-row 对称 int8(q/s 派生键;装载期 RTN)
    I8,
}

/// 稠密主干计划由 `[model] quant` 派生（唯一真源；不再有 `dense_quant` 配置键）。
pub fn dense_quant_of(quant: QuantScheme, format: ModelFormat) -> DenseQuant {
    if format == ModelFormat::Qwen4 && matches!(quant, QuantScheme::W4a16 | QuantScheme::W4a8) {
        DenseQuant::Fp8
    } else {
        DenseQuant::F16
    }
}

/// **主干量化方案**(model.quant;2026-10-17 由 `w4a8: bool` 升格 ——
/// 量化方案是一等配置面,同 [`HeadQuant`] 先例)。
///
/// 命名 = 行业记法 `W{权重精度}A{激活精度}`:**W4A16 = weight-only
/// quantization(WOQ)**,**W4A8 = weight-and-activation quantization**
/// (激活侧也量化)。完整方案 = WxAy × 粒度 × 算法 × 动静态,本键只承载
/// **主干层**这一维(head_quant / 草稿 / mtp 各自独立 plan)。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum QuantScheme {
    /// W4A16(权重 4bit + 激活 f16)。**配合 `format` 决定布局**:
    /// `format=safetensors` = 装载期 RTN/marlin 重排;`format=awq` = AWQ
    /// pack-quantized g32-asym(权重已烘焙 int4 + zp)。
    #[serde(rename = "w4a16")]
    #[default]
    W4a16,
    /// **NVFP4 块缩放**(权重与激活都是 `e2m1` 数据 + 每 16 个 k 一个 `e4m3` 缩放;
    /// 2026-10-28)。只配 `format = "safetensors"`:装载期把 f16 权重 RTN 量化成
    /// `q`(`u8`)+ `sf`(`u8`,CUTLASS 交错布局),前向 = 设备侧激活量化 + CUTLASS
    /// `m16n8k64` 块缩放 MMA(sm_12x 的 `a` 档指令)。
    ///
    /// **两条核、一层配置**(2026-11-08):`m ≤ 8` 走 `cu/nvfp4/nvfp4_gemv.cu`
    /// 的纯 SIMT 流式反量化(FP4 张量核在 m=1 上只会把 1 行塞进 128 行 tile 空转,
    /// 实测 242 GB/s);`m > 8` 走 CUTLASS blockscaled 主循环。分流在**库内**
    /// (`owl_nvfp4_gemv_ok` 建 plan 时判形状 + SF 布局),不占配置面、不改槽序。
    #[serde(rename = "nvfp4")]
    Nvfp4,
    /// **GGUF 块型**(`format=gguf` 专用;声明口径 —— 实际逐张量型从文件读,
    /// 本键用于 tag filter/预检与"档-文件不一致"的响亮拒)。
    #[serde(rename = "q4k")]
    Q4k,
    #[serde(rename = "iq4")]
    Iq4,
    #[serde(rename = "iq3")]
    Iq3,
    /// W4A8 × AWQ 同源权重(权重 = a8 布局三件套;激活 per-token int8 +
    /// `marlin_gemm_w4a8_awq`(kS8×kU4,int8 张量核))。
    /// 实测(单卡 3090 Ti @32k):prefill +48~50% / TTFT −33% / decode 不变;
    /// 代价 = 装载 +14.5s(a8 重物化,设备重排核待补)+ **质量门 S3 待过**
    /// (非逐字同 —— int8 激活有损)。施工/门/回滚见
    /// `docs/arch/W4A8-算子家族-设计与施工.md`。
    #[serde(rename = "w4a8")]
    W4a8,
    /// Qwen4 官方 FP8（只配 format = "qwen4"；expert bank 128×128 block scale）
    #[serde(rename = "fp8")]
    Fp8,
    // 加新方案 = 枚举值 + loader 映射(engine::quant_plan_of)+ 质量门台账;
    // **不要先加"未实现"的占位值**(2026-10-27 剪:w8a8i/w8a8f/w8a8 三个
    // 占位值只换来一条恒拒的 validate 分支)。
}

/// 图实例化旗标(cuda.graph_flags;原裸 u64 魔数 2/4 收口为结构化位面)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GraphInstantiateFlags {
    /// UPLOAD=0b10(实例化后预热上传)
    pub upload: bool,
    // DEVICE_LAUNCH=0b100 已删(2026-10-27):驱动直接拒
    // (`CUDA_ERROR_INVALID_VALUE`,见 docs/devlog/memory/longctx-attribution.md §175),
    // 全仓零消费者 —— 留着只是一个能把 boot 打死的开关。
}

impl GraphInstantiateFlags {
    /// cuda GraphInstantiateWithFlags 位面(唯一出口;与位定义同尺)
    pub fn to_bits(self) -> u64 {
        (self.upload as u64) << 1
    }
}

// ============================================================================
// §2 config modules(每 module 管一个功能域;deny_unknown = 键名打错拒启)
// ============================================================================

/// GGUF 小 n 判据缺省:4 MiB(见 `DispatchCfg::gguf_mmvq_l2_mib`)
fn default_gguf_mmvq_l2_mib() -> usize {
    4
}

fn default_admission_on_full() -> String {
    "reject".to_string()
}

fn default_max_concurrency() -> usize {
    1
}

/// 进程装配面
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RuntimeCfg {
    // **`gpu_min_free_ratio` 已删**（2026-11-16 用户裁决）：自动选卡的"避让
    // 阈值"是引擎自决（`GPU_MIN_FREE_RATIO` = 0.9），不是操作员旋钮。
    // **`max_concurrency` = 同时推进的唯一用户旋钮**（2026-11-18 恢复）：
    // 服务面 permit 数、引擎活跃 turn 槽位、`store.gdn.gdn_slots` 都从它派生。
    // `gdn_slots` 是内部派生字段，不再接受 TOML 输入。
    /// **会话总数不设上限**（2026-11-16 原始算法裁决）。
    ///
    /// 常驻成本 = 元数据 + **可驱逐资产**（块链/快照/索引）；上限由池 +
    /// host/disk 预算 + 淘汰机制给。硬约束只有"同时推进"：
    /// `max_concurrency`。旧 `max_sessions` 软上限已删。
    ///
    /// 会话身份 = **内容身份**（无键请求按 prompt 前缀认会话），因此也不再
    /// 需要"隐式会话 0"开关（旧 `implicit_session`）。
    /// **单请求生成上限**：客户端未给 `max_tokens` 时默认用它；
    /// 给了则 `min(客户端, 本值)`（上下文窗口另夹）。
    pub max_generation_length: usize,
    // **`queue_wait_ms` 已删**（2026-11-16 用户裁决）：它与
    // `admission_on_full = "queue:<ms>"` 是同一个"等多久"（两处毫秒必有一处
    // 失效）⇒ 唯一来源 = `admission_on_full`，服务面的 HTTP 排队超时也从它派生。
    // **`keepalive_ms` 已删**（2026-11-16 用户裁决）：SSE 探活是**传输层策略**
    // （服务面定值 1000ms），不是引擎行为。
    pub max_context_length: usize,
    // **`gap_reserve_factor` 已删**（2026-11-16 用户裁决）：图片 leave-gap 的
    // 位置预留是**引擎实现细节**（定值 = `GAP_RESERVE_FACTOR` = 0.5×max_context_length），
    // 操作员既算不出也不该算 —— rope 表长与位置压实的触发点是引擎自己的账。
    pub prefill_chunk: usize,
    /// **内部派生**：= `min(max_concurrency, 8)`；不是 TOML 键。
    ///
    /// >1 ⇒ 调度面把最多 N 个活跃 turn 的 decode 拼成一次 T=N 前向。
    /// > `max_concurrency` 已决定活跃 turn 数；合批不再单独配置。
    #[serde(skip)]
    pub max_batch: usize,
    /// **最大同时活跃请求数**（用户唯一并发旋钮）。
    ///
    /// 服务面 permit 数、引擎活跃 turn 上限、GDN 状态格数都从它派生；
    /// `[store.gdn].gdn_slots` 是内部派生字段，不再作为 TOML 键。
    #[serde(default = "default_max_concurrency")]
    pub max_concurrency: usize,
    // **`prefill_tail_merge` 已删**（2026-11-16 用户裁决）：合并与否取决于
    // 「prefill 的激活工作区预算」，那是引擎自己的账。当前定值 =
    // `PREFILL_TAIL_MERGE = 0`（不合并；2048+512 会贴 OOM 边，全档实测值），
    // 等工作区预算可查询后再自算（roadmap 3.4 保持 🧭）。
    /// **相位时间片已退役**（2026-11-16 用户裁决 B）：
    /// `slice_every` / `slice_tokens` 两键删除 —— 节奏 = 内核常数
    /// `sched_policy::SLICE_EVERY`（= 8；出处是该档实测 `max_gap ≈ 0.9s`，
    /// 不做时间片会把 decode 冻结 3.8s），片长 = 引擎的正常 prefill 步
    /// （`prefill_chunk` ∩ 剩余）。为什么切片由引擎自己知道（有人在 decode +
    /// 有人欠 prefill），操作员无需也无法告诉它。
    // **准入三旋钮已删**（2026-11-16 用户裁决）：
    // `newcomer_min_tokens` / `min_gen_tokens` / `max_queue` 是"给新人留头寸"
    // 的补丁层。原始算法的预算已经**保底**：一轮在 submit 时就按
    // 「本请求上下文 + 本请求 max_tokens」预留（先被 `max_generation_length` 与窗口夹过），
    // 装不下就拒/排队 ⇒ 在跑的 turn 不会被新人挤占，也不需要公平性旋钮去补贴它。
    // （2026-11-17 裁决 A：不再预留整档 `max_generation_length` —— 近窗 prompt 会被挤出准入。）
    /// **准入满员姿态**（`[runtime] admission_on_full`；2026-11-05 从 env 收编）：
    /// `"reject"`（缺省）/ `"queue"`（最多等 30s）/ `"queue:<ms>"`。
    /// 坏值 = boot 拒启（`validate` 与引擎构造都走同一解析）。
    #[serde(default = "default_admission_on_full")]
    pub admission_on_full: String,
    /// **首 token 超期动作**（`[runtime] ttft_on_expire`；2026-11-18 用户裁决）。
    ///
    /// - `ignore`（缺省/静默）：超过预算不打印、不停止，继续等首 token；
    /// - `warn`：打印一次 WARN，但**不停止**；
    /// - `stop`：打印 WARN 并强停该 turn（旧行为）。
    ///
    /// 只影响“首 token 门”的处置；预算算式仍由 `crate::ttft_gate` 定值。
    #[serde(default)]
    pub ttft_on_expire: TtftOnExpire,
    // **腾挪/压力策略的 8 个键已删**（2026-11-16 用户裁决）：
    // `idle_compact` / `pressure_low_pct` / `pressure_high_pct` /
    // `host_pressure_low_pct` / `host_pressure_high_pct` /
    // `host_pressure_request_slots` / `host_pressure_request_snaps` /
    // `host_pressure_interval_ms` —— 水位是池几何的函数、每次腾多少是 store
    // 的延迟预算、空转要不要整理由**真实余量**回答 ⇒ 全部搬进
    // `owl_store::PressurePolicy`（零旋钮），引擎只读现场信号并执行。
    /// **测试设备门控值**(不入 toml;测试入口自填):`OWL_TEST_DEVICE` 的 **BDF**
    /// (如 `41:00.0`)。`Some` = GPU 门已过。**CUDA 序号禁用**(序会漂)。
    #[serde(skip)]
    pub test_device: Option<String>,
}

/// **准入满员姿态**（配置词汇；引擎侧映射到 `owl_store::QueuePolicy`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdmissionOnFullCfg {
    Reject,
    Queue { max_wait_ms: u64 },
}

/// **首 token 超期动作**（`[runtime] ttft_on_expire`）。
///
/// 只决定“门到点后做什么”，不改预算算式：
/// - [`Self::Ignore`]（缺省）：静默，继续；
/// - [`Self::Warn`]：WARN 一次，继续；
/// - [`Self::Stop`]：WARN 并强停 turn（旧行为）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TtftOnExpire {
    /// 静默忽略（不打印、不停止）。
    #[default]
    Ignore,
    /// 打印警告，但继续等待首 token。
    Warn,
    /// 打印警告并强停该 turn。
    Stop,
}

impl RuntimeCfg {
    /// **唯一解析**：`reject` / `queue` / `queue:<ms>`（大小写不敏感）。
    /// `validate` 与 `EngineKnobs::from_config` 都调这里 —— 不许第二套解析。
    pub fn parse_admission_on_full(&self) -> Result<AdmissionOnFullCfg, String> {
        let s = self.admission_on_full.trim().to_ascii_lowercase();
        match s.split_once(':') {
            None if s == "reject" => Ok(AdmissionOnFullCfg::Reject),
            None if s == "queue" => Ok(AdmissionOnFullCfg::Queue {
                max_wait_ms: 30_000,
            }),
            Some(("queue", ms)) => ms
                .parse::<u64>()
                .map(|max_wait_ms| AdmissionOnFullCfg::Queue { max_wait_ms })
                .map_err(|_| format!("[runtime] admission_on_full 坏值:{s}(期望 queue:<毫秒>)")),
            _ => Err(format!(
                "[runtime] admission_on_full 坏值:{s}(期望 reject | queue | queue:<毫秒>)"
            )),
        }
    }
}

/// **并行面**(`[parallel]`;2026-10-21 从 runtime 拆出，卡位与 TP 旋钮归此)。
///
/// **卡位唯一真源 = `device`**：字符串列表，每项按 [`crate::device::DeviceSpec`]
/// 解析 —— **BDF**(`41:00.0`)/ **UUID**(`GPU-…`)/ **名字子串**(`3090`)，
/// **禁 CUDA 序号**(序会漂；AGENTS.md 有多次判例)。
/// - 空列表 = 自动挑空闲卡(single 挑 1 张 / tensor 挑 2 张)；
/// - 按**列表序去重消费**：`["3090","3090"]` = 两张不同的 3090
///   (每条 spec 只在本列表尚未占用的候选里取，取不满 = 响亮拒)。
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ParallelCfg {
    /// 并行模式(缺省 single；`layer` 暂未支持 = 拒启)
    pub mode: ParallelMode,
    /// 卡位(BDF / UUID / find-name；**禁 CUDA 序号**；空 = 自动挑)
    pub device: Vec<String>,
    /// **TP 通信数据腿：fp8 载荷**(§47 第二步 2026-10-19)⇒ 交 `TpOpts.ar_f8`。
    /// **两侧同装配 ⇒ 同档**(不同档 = 收端按错 dtype 解读)。
    #[serde(default)]
    pub tp_ar_f8: bool,
    /// **lm_head 词表切**(P1.1 2026-10-19)
    ///
    /// `true` ⇒ 每 rank 只建/只算/只持**自己那半词表**的 lm_head 行
    /// (`ModelSpec::head_split` → `head_vocab = vocab / world`)：
    /// decode 的头部 GEMM 减半、每卡省 ~1.18 GiB；代价 = logits 需 host 侧
    /// 拼接。**缺省 `false` = 逐字节旧行为**；需 world = 2(词表必须被 2 整除)。
    #[serde(default)]
    pub tp_vocab_split: bool,
    /// **AR 拓扑档位**(2026-10-27 单键化;原 `tp_ar_fused`/`tp_ar2`/
    /// `tp_one_stage`/`tp_push` 四布尔)。
    ///
    /// 三档是一条**能力阶梯**(每级在形状门不满足时落回下一级):
    /// - `v1`(缺省)= 两核:stage 写本端槽 → reduce 读对端槽;
    /// - `fused` = 非 fp8 载荷走单核(stage+reduce 同核两阶段,少一个发射);
    ///   fp8 载荷仍走 v1 两核(融合核只有 f32/f16/bf16 实例);
    /// - `ar2` = 非 fp8 **小包**(≤256KiB)走 barrier-only AR-2(单 block,
    ///   produced/consumed 相对游标 + release/acquire);其余落 `fused` / v1。
    ///
    /// 两 rank 必须同档。旧四布尔的"中性/互斥"实验档已在同一轮剪掉:
    /// `tp_push`(3090 对读写对称)、`tp_one_stage`(对称 arena,实测中性)。
    #[serde(default)]
    pub tp_ar: TpArMode,
    /// **TP 卡间通信通道**(2026-11-04;`p2p` | `host`)。
    /// `host` = pinned host-mapped 中转,专供**没有 P2P 驱动**的环境;
    /// 与 `tp_ar` 正交(但当前 host 只支持 `tp_ar = "stage-reduce"`)。
    #[serde(default)]
    pub tp_comm: TpCommMode,
    /// **层切点**(`mode = "pipeline"` 专用;2026-12-13)。
    ///
    /// 非 pipeline 档必须保持缺省 `auto`(显式切点在单卡/TP 下无效 ⇒ 拒启,
    /// 不静默忽略 —— 配置谎言比崩溃更难查)。
    #[serde(default)]
    pub layer_split: LayerSplit,
    /// **段间 hand-off 等待上限**(毫秒;`mode = "pipeline"` 专用)。
    /// 0 = 不限。超时 = 结构化错 + turn abort(引擎不重启)。
    #[serde(default = "default_stage_wait_ms")]
    pub stage_wait_ms: u64,
}

/// `parallel.stage_wait_ms` 缺省(30 s;与 Strata 的 `STRATA_SPLIT_WAIT_MS` 同量级)。
pub const fn default_stage_wait_ms() -> u64 {
    30_000
}

impl Default for ParallelCfg {
    fn default() -> Self {
        Self {
            mode: ParallelMode::Single,
            device: Vec::new(),
            tp_ar_f8: false,
            tp_vocab_split: false,
            tp_ar: TpArMode::StageReduce,
            tp_comm: TpCommMode::P2p,
            layer_split: LayerSplit::Auto,
            stage_wait_ms: default_stage_wait_ms(),
        }
    }
}

/// **rope 外推(YaRN,静态)** —— `[model.rope]`(2026-10-20,长上下文冲击)。
///
/// 官方事实(Qwen3.8):262144 native,**1M via YaRN**;官方配方 = factor 4.0
/// (1M)/ 2.0(524k),`original_max_position_embeddings = 262144`,beta_fast=32,
/// beta_slow=1。语义与 vLLM `YaRNScalingRotaryEmbedding` **同式**(唯一权威):
/// 频率按 ramp 在"线性插值(÷factor)"与"外推(原频)"之间混合,cos/sin 乘
/// `mscale = 0.1·ln(factor)+1`。
///
/// 只对 **GGUF 单文件档**生效(HF 家族档的 rope 事实由各自装载器硬编码 ——
/// 显式入参,不做第二套规范)。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RopeCfg {
    /// 缩放因子(**1.0 = 关**;2.0 → 524k;4.0 → 1M)。表长 =
    /// `max(模型 context, original×factor, max_context_length)`。
    pub yarn_factor: f64,
    /// `original_max_position_embeddings`(**0 = 用模型自带 context_length**)
    pub original_max: usize,
    /// YaRN `beta_fast`(vLLM 缺省 32)
    pub beta_fast: f64,
    /// YaRN `beta_slow`(vLLM 缺省 1)
    pub beta_slow: f64,
    /// 额外 attention 乘子(乘在 `0.1·ln(factor)+1` 上;**1.0 = vLLM 缺省**)
    pub attention_factor: f64,
}

impl Default for RopeCfg {
    fn default() -> Self {
        Self {
            yarn_factor: 1.0,
            original_max: 0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            attention_factor: 1.0,
        }
    }
}

impl RopeCfg {
    /// YaRN 是否真的开着(唯一判据)。
    pub fn yarn_on(&self) -> bool {
        self.yarn_factor > 1.0
    }
}

/// **视觉面**(`[vision]`)。2026-11-04 用户裁决:视觉相关键原本散在
/// `[model]`(塔开关/路径)、`[server]`(像素上限)、`[store]`(图像段删除)三处,
/// 收编成一个 section —— "开塔/换塔/限像素/删图缓存"是一件事的四个侧面。
///
/// **缺省 = 纯文本**:`enabled = false` 时其余字段零副作用,文本路径逐字节不变。
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct VisionCfg {
    /// **视觉塔开关**。`true` = 装载视觉塔(检查点 `model.visual.*`,GGUF 档为
    /// `path` 指向的 `mmproj-*.gguf`),引擎允许 VLM 请求。检查点没有
    /// `vision_config` 而置 true = 装载期响亮拒。
    pub enabled: bool,
    /// **视觉塔权重路径**(不写 = 检查点内置)。
    /// - HF/AWQ:指向独立视觉塔目录(`config.json` + `model.safetensors`,
    ///   键 = `model.visual.*`);不写 = 检查点内置;
    /// - GGUF:指向 `mmproj-*.gguf` 单文件;不写 = 同目录**唯一**候选
    ///   (多个/没有 ⇒ 响亮拒);
    /// - `enabled = false` 却给了 path = 配置自相矛盾(装载期响亮拒)。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<PathBuf>,
    /// **单图像素上限**(`smart_resize` 封顶;0 = 内置 4096² = 实际不缩)。
    /// 图像 token 数 ∝ 像素:1 MP ≈ 646 tok、0.5 MP ≈ 281 tok;
    /// 真机 GUI agent 每轮 +1 张截图 ⇒ 每 100 tok ≈ 135 ms prefill(135k 上下文)。
    pub max_pixels: usize,
    /// **前缀无感删除(图像段)**。客户端给图像打 `owl_evict` 标记 ⇒ 引擎把
    /// 该段补 pad 到页对齐并记为候选;真删时保留后缀页、**不转 K、不移动
    /// 幸存 token 的 position**。需 `[store] prefix_cache` + 分页 KV。
    /// 缺省 false = 逐字节旧行为(引擎不自作主张)。
    pub image_evict: bool,
    /// 图像段页对齐 pad 词(**必须恰 1 token**;空串 = 自动 `。`→` `→`\\n`)。
    pub image_evict_pad: String,
    /// **视觉塔按 grid 捕获 CUDA 图**（2026-12-07，缺省 **true**）。
    ///
    /// 小网格（≤1024 patch）首次 eager 求值后捕获一张图，后续同 grid 的图片
    /// 只 htod 像素 + 回放（host 固定成本 → ~0.6ms）；大图仍 eager。只对
    /// **复制档塔**（`tp_world == 1`）生效；捕获失败自动回落 eager（该 grid
    /// 标记不重试）。图根块归图的 slab，拷贝进缓存后**不 free**。
    pub graph: bool,
    /// **视觉塔线性层 GEMM 档**（2026-12-11，缺省 `f16`）。
    ///
    /// `int8` = CUTLASS int8 GEMM + per-row 权重量化（评估期）+ per-token 激活
    /// 量化 + 反量化尾巴。只在带 `cutlass-i8` feature 的构建里可用（缺核 = 跑期
    /// 响亮拒，不静默回落）；只对**复制档塔**（`tp_world == 1`）生效。
    pub gemm: VisionGemm,
}

/// **视觉塔线性层 GEMM 档**（`[vision] gemm`）。
///
/// 2026-12-11：原接线期的 `OWL_VIS_I8` env 门收编为配置枚举 —— 引擎行为
/// 必须由配置显式声明（AGENTS 纪律），env 只许出现在测试夹具里。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VisionGemm {
    /// f16 cuBLASLt（BIAS/GELU epilogue；缺省 = 逐字节旧行为）
    #[default]
    F16,
    /// int8 CUTLASS（`cutlass-i8` feature；权重 per-row 对称量化；实验档）
    Int8,
    /// **fp8 e4m3 cuBLASLt**（固定量程铸 + `alpha=sA·sW`；2026-12-11 定案档）
    Fp8,
}

impl VisionGemm {
    /// 日志/`--print-config` 用的稳定词形（与 TOML 取值逐字一致）。
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Int8 => "int8",
            Self::Fp8 => "fp8",
        }
    }
}

impl Default for VisionCfg {
    fn default() -> Self {
        Self {
            enabled: false,
            path: None,
            max_pixels: 0,
            image_evict: false,
            image_evict_pad: "。".to_string(),
            graph: true,
            gemm: VisionGemm::F16,
        }
    }
}

/// 模型资产面
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[derive(Default)]
pub struct ModelCfg {
    /// **模型格式**(取代旧 `kind`;与 `quant` 共同决定装载器 + 权重布局)
    pub format: ModelFormat,
    /// **rope 外推/缩放**(`[model.rope]`;缺省关。GGUF 档生效)
    pub rope: RopeCfg,
    /// **模型路径**:目录(`safetensors`/`awq` 检查点)或 `.gguf` 单文件
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// **MTP 头覆盖路径**(2026-10-21;`None` = 用 `model.path` 自带 mtp.* /
    /// 同 GGUF 文件)。用于"主模型 + 外部 GGUF MTP 头"的验证档;
    /// 支持目录(HF/AWQ)或 `.gguf` 单文件。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mtp_dir: Option<String>,
    /// C1(2026-10-11):untied lm_head 头部量化方案(枚举严格;映射点
    /// 在 engine loader:HeadQuant → QuantPlan)。质量门台账见枚举值注。
    pub head_quant: HeadQuant,
    /// **embedding 表量化**(P8 2026-10-22;默认 f16 = 行为不变)。
    /// 映射点 = `engine::embed_plan_of`;`i8` 省 ~1.2G,需质量门。
    pub embed_quant: EmbedQuant,
    /// **主干量化方案**(量化方案 = 配置枚举,loader 零硬编码;映射点 =
    /// `engine::quant_plan_of`)。**只作用于主干层** —— lm_head / 草稿 /
    /// mtp 各自独立 plan(选层排除在本仓是结构性的,不需要名字正则)。
    pub quant: QuantScheme,
    /// Qwen4 PLE 注入（仅 `format = "qwen4"` 有意义；默认开）。
    /// `false` = P0 smoke（不装载/不注入 PLE；输出非官方语义，仅接线门）。
    /// **表的位置**（pinned / mmap / 磁盘）在 `[store.ple]`，不在本段。
    #[serde(default = "default_true")]
    pub qwen4_ple: bool,
}

/// **`vram_activation_reserve` 中属于图执行/warmup 的派生部分**(MiB)。
///
/// 单值 `vram_activation_reserve` 同时服务两件事:
/// - 池 cap 预算:整值(含图执行 320 + warmup 138 + 运行时余量);
/// - `vram-guard` 运行时硬预算:只该扣**真余量** —— 图/warmup 已经分配,
///   再扣一次会让 2×112k 首 chunk 撞 `vram-hard-budget`(2026-11-16 实测)。
///
/// 运行时余量 = `vram_activation_reserve - 本常数`。
pub const POOL_GRAPH_WARMUP_RESERVE_MB: u64 = 458;

/// **KV 池子域**（`[store.kv]`；2026-11-16 用户裁决：kv 作为 store 的子域）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StoreKvCfg {
    /// **主 KV 池存储格式**(→ `KvQuant`)。既是存储 dtype 也是池几何
    /// (32/64 KiB 每 token),所以归池面而不是算子臂。
    ///
    /// 2026-11-04:`kv_fp8`/`kv_int8` 两布尔合成本枚举(见 [`KvDtype`]);
    /// 旧键已被 `deny_unknown_fields` 拒启 —— 迁移 = 写一行
    /// `kv_dtype = "int8"`(`--set store.kv.kv_dtype=int8`)。
    pub kv_dtype: KvDtype,
    /// **草稿池 KV 存储格式**(`[store.kv] draft_kv_dtype`；2026-11-16 由
    /// `[spec]` 迁入 —— 草稿 KV 也是 KV)。
    ///
    /// 2026-11-04 与主池同批:草稿池原先也是"布尔当 dtype"(`draft_kv_fp8`),
    /// 收敛成枚举。草稿只有两档:BF16(缺省,环窗口 2048 的 bf16 池)/ fp8 e4m3
    /// (偷显存档 —— 池体积减半,读核走 K0WriteFp8 / NaiveAttnNcFp8kv)。
    pub draft_kv_dtype: DraftKvDtype,
}

impl Default for StoreKvCfg {
    fn default() -> Self {
        Self {
            kv_dtype: KvDtype::F16,
            draft_kv_dtype: DraftKvDtype::Bf16,
        }
    }
}

/// **GDN 状态子域**（`[store.gdn]`；2026-11-16 用户裁决：gdn 作为 store 的子域）。
///
/// 这里放"每活跃 turn 一格 GDN 行"的几何（`gdn_slots`）与 **GDN 状态快照**
/// 的容量/边界策略（设备槽数 / 消息边界点 / 每会话上限）。拍摄节奏与
/// 最小间距是引擎常数，不在这里暴露。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StoreGdnCfg {
    /// **内部派生**：= `[runtime].max_concurrency`；不是 TOML 键。
    #[serde(skip)]
    pub gdn_slots: usize,
    /// GDN 快照池**设备槽数**（池几何 = 显存预算的一部分；不是行为旋钮）。
    ///
    /// 每槽 = 一条 GDN 行 × 层数（27B ≈ 148.5 MiB/槽，TP2 两 rank 各半）。
    /// 它决定设备上能同时留住多少条快照资产；容量必须由操作员按卡型给定，
    /// 引擎无法从宿主/磁盘池反推（那是下沉落点，不是设备池）。
    /// 快照拍摄节奏（`snap_decode_stride`）已收为引擎常数，不再与容量混在一个段。
    pub snap_device_slots: usize,
    /// 消息开启标记的**文本覆盖**（空 = 用模型的 `ChatFormat.im_open`，
    /// 如 Qwen 系 `<|im_start|>`）。引擎 boot 时把它 tokenize 成 id 序列；
    /// 扫描代码只认参数 `open_ids`，不写死任何字面量。
    pub snap_msg_delim: String,
    /// **每会话持久快照上限**（Tail + History；0 = 不限 = 旧行为）。
    ///
    /// **不是 LRU 的重复**：全局 LRU 只排序“谁先被逐”，一条活跃长会话仍可
    /// 吃满 `snap_device_slots` 设备槽与整条宿主层；本键是单会话资产护栏。只数
    /// **非 Transient** 条目（设备 + 宿主 + 盘都算）；`Transient` 是
    /// decode/spec rollback 的页边界快照，设备槽内自限、逐出零成本，不计入。
    /// 超限时先删 History，History 空后才动 Tail。
    pub snap_session_cap: usize,
    /// **尾部连续保留张数**（v4；`0` = 不设连续尾，全部按 History 均匀选）。
    ///
    /// 最近 `snap_tail_keep` 张快照连续保留，保证 append、浅回撤、工具结果续写的
    /// TTFT；更早的点按 token 位置均匀选 `snap_session_cap - snap_tail_keep` 张。
    /// `snap_tail_keep > snap_session_cap` 时 Tail 只保留最后 `snap_session_cap` 张。
    pub snap_tail_keep: usize,
    /// **单会话 GPU 驻留快照上限**（Tail + History；0 = 不额外限制）。
    ///
    /// 这是 `snap_session_cap` 的“设备子集”护栏：单会话可以有 30 张持久快照，
    /// 但只允许其中 N 张同时留在 GPU；超出时先淘汰该会话最密的 History
    /// 内部点，History 空后才动最老 Tail。`Transient` 不计入（它随 decode
    /// 页边界产生、逐出即丢）。必须 <= `snap_device_slots` 与 `snap_session_cap`。
    pub snap_session_device_cap: usize,
    /// **基础快照密度**（页；1 页 = `store.gdn` 的块宽 = 32 token；0 = 关密度）。
    ///
    /// 语义 = “每 N 页 KV **期望**有一张快照”；落点从链尾向链头**等间距**推进
    /// （间距全局一致，无递增、无 bonus）。它是**指导值**，不是上限也不是
    /// 淘汰依据：锚点（tail / fork）优先于密度，装不下时先放宽密度（间距 ×2）
    /// 也不先删锚点。
    ///
    /// 取代旧 `[store] snap_ratio`（固定比例配额）与“每链均匀撒点”布局。
    pub snap_density_pages: usize,
    /// **分叉边界钉成锚点**（`true` = 分叉点快照永不被密度选点挤出）。
    ///
    /// 分叉点是分支复用的唯一入口（换尾 / 回缩 / 分支追问），必须由位置决定
    /// 去留。`false` 只用于对照臂/诊断。
    pub snap_pin_fork: bool,
}

impl Default for StoreGdnCfg {
    fn default() -> Self {
        Self {
            gdn_slots: 1,
            snap_device_slots: 4,
            snap_msg_delim: String::new(),
            snap_session_cap: 30,
            snap_tail_keep: 12,
            snap_session_device_cap: 0,
            snap_density_pages: 128,
            snap_pin_fork: true,
        }
    }
}

/// **存储面**（`[store]`；2026-11-16 由 `[store]` 改名并嵌套 kv/gdn 子域）。
///
/// 分层：`[store]` 顶层放**宿主/磁盘层与显存治理**（用户裁决：host/disk 平铺），
/// `[store.kv]` 放主 KV 池 dtype，`[store.gdn]` 放 GDN 行几何 + 状态快照策略。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StoreCfg {
    /// **前缀缓存开/关**。
    pub prefix_cache: bool,
    /// **宿主总池**(MiB;0 = 关层)。KV 块与 GDN 快照**共享**这一层。
    ///
    /// 2026-11-18 用户裁决：不再用 `snap_host_mb` 预切状态快照域分片 ——
    /// 总池按实际需求由两个账域竞争，store 的 `plan_*` / `StoreCore` 统一出序。
    pub ram_pool_size: usize,
    /// **磁盘总池**(MiB;0 = 关层;S6)。KV 与快照共享这一层，宿主装不下时的
    /// 第二落点(内容不丢)。
    ///
    /// 目录由 `disk_pool_dir` 指定;进程重启后**扫目录回填账**(内容惰性读回)。
    pub disk_pool_size: usize,
    /// **磁盘内容目录**(空 = 关层;两个账域子目录 `kv/` 与 `snap/` 自动分)。
    ///
    /// 目录必须**独占**(同一目录给两个引擎用会互相扫到对方的块);
    /// 不存在时 boot 自动创建。
    pub disk_pool_dir: String,
    /// **显存治理占比**(0..1;0 = 治理禁用,1.0 = 吃满驱动 free)。
    ///
    /// `target_total = 驱动 total × vram_budget`。2026-11-13 由 `vram_target`
    /// 更名，语义不变（旧键已拒）。绝对上限不再单设键 —— 用占比表达。
    pub vram_budget: f64,
    /// **运行时激活/固定预留 MiB**：图执行 320 + warmup 138 + 运行时余量。
    /// 用于池 cap 与 CUDA 硬预算 `free − reserve`；**不是** KV 池容量，
    /// 也不是 `vram_budget` 的重复（占比管总量，本键管池外瞬态/碎片）。
    pub vram_activation_reserve: u64,
    /// **账本闭合绊线（MiB）**（`[store] vram_offbook_bound_mb`；2026-12-14）。
    ///
    /// boot 每次做**闭合审计**：`committed = Σ组件 + 池` 与驱动"已用"对账，
    /// **少算**（有物理消费者没登记）或**多算**（重复登记/估算过大）超过本界即**拒启**。
    ///
    /// 为什么需要：过去账算错只能靠人肉读 boot 日志；将来新增一种资源类型
    /// （新的 scratch / 新的池 / 新的图档）只要忘了登记成 `ComponentId`，
    /// 就会立刻在这里现形，而不是几个月后"怎么又 OOM 了"。
    ///
    /// **它是绊线不是目标**：41:00 MTP 档实测未登记 ≈ 1.3 GiB（CUDA context 380 +
    /// 分配器余量 662 + prefill/xqa scratch ~180），故缺省 1536。收紧它就要先把
    /// 这些占用登记成组件。
    pub vram_offbook_bound_mb: u64,
    /// **关掉解释器活性中途回收**(诊断/对照臂;缺省 false = 开回收)。
    /// 原 `OWL_NO_RECLAIM` env。⚠️ 开会无界常驻(长请求 OOM),只作取证。
    pub no_reclaim: bool,
    /// 主 KV 池子域（`[store.kv]`）。
    pub kv: StoreKvCfg,
    /// GDN 行几何 + 状态快照子域（`[store.gdn]`）。
    pub gdn: StoreGdnCfg,
    /// **MoE expert 权重的分层**（`[store.moe]`）：device 槽 → host → disk。
    pub moe: StoreMoeCfg,
    /// **PLE(n-gram) 表的位置**（`[store.ple]`）：pinned host / mmap。
    pub ple: StorePleCfg,
}

impl Default for StoreCfg {
    fn default() -> Self {
        Self {
            prefix_cache: true,
            ram_pool_size: 0,
            disk_pool_size: 0,
            disk_pool_dir: String::new(),
            vram_budget: 0.97,
            vram_activation_reserve: 714,
            vram_offbook_bound_mb: 1536,
            no_reclaim: false,
            kv: StoreKvCfg::default(),
            gdn: StoreGdnCfg::default(),
            moe: StoreMoeCfg::default(),
            ple: StorePleCfg::default(),
        }
    }
}

/// **MoE expert 权重的分层**（`[store.moe]`；2026-12-05 用户裁决：expert 分层
/// 归 store 子域，与 KV/GDN 同构）。
///
/// 当前实现 = 每层 `device_slots` 个 GPU 槽 + **全部** expert 常驻 pinned
/// host（`host = "pinned"`）；不活跃 expert 由设备端 LRU 驱逐，miss 时 copy 核
/// 直接读 host UVA。`mmap` 与磁盘层是路线图（见
/// `docs/arch/qwen4-paged-experts-设计.md` §12.4.1），**未接线 ⇒ 拒启**。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StoreMoeCfg {
    /// 开 Paged Experts（原 `[model] paged_experts`；Qwen4 专用）。
    pub enabled: bool,
    /// 每层 GPU 槽数（**与 `residency` 二选一**；1..=1024；E 上限 1024）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_slots: Option<usize>,
    /// **专家驻留比例**（`(0,1]`；与 `device_slots` 二选一）。
    ///
    /// `residency = 0.8` ⇒ 每层 `round(E × 0.8)` 个槽驻留显存，其余留在 pinned host 层
    /// —— 这是"显存放多少 / 内存放多少"的语义旋钮（对标 Strata 的 `--expert-cache N`
    /// 槽数口径：`6400 / (40×256) = 0.625`）。绝对槽数留给需要精确对拍的场合；
    /// 日常调参用比例，换模型/换 E 时不用重算。
    ///
    /// 不做"自动缩容到显存装得下"：装不下就由 boot 的显存账**响亮拒**（静默夹会让
    /// 报出的驻留率对应不存在的槽）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residency: Option<f32>,
    /// host 层：`pinned`（pinned host UVA；当前唯一实现）。
    /// `mmap` / `off` 是路线图，未接线 ⇒ boot 响亮拒（不做静默降级）。
    pub host: String,
    /// 磁盘层目录（空 = 关；非空 = 磁盘 tier，未接线 ⇒ 拒启）。
    pub disk_dir: String,
    /// 槽驱逐策略：`lru`（纯近期）| `lfu`（频率 + 近期；在线计数，带老化）。
    pub evict: MoeEvict,
    /// **第二刀：prefill ring 槽数**（每层 R 个 host expert 的复制中转；
    /// 0 = 关，生产默认 0）。R=2..4 时额外 ~139..278 MiB @40 层。
    #[serde(default)]
    pub ring_slots: usize,
    /// **热点缓存重平衡**（P1；2026-12-19 起缺省开）。按长期热度 top-K
    /// 目标驻留集做差异换槽：新换入的 hot expert 有保护期、被换出的有冷却期，
    /// 每层积累足够路由证据（E×top_k 条）才允许换；稳态驻留集=目标集时 0 swap。
    /// 换槽会改变“哪个 expert 走 i8 CPU 车道”，⇒ 开了就不逐字节可复现
    /// （要逐位就 `adaptive = false`）。
    #[serde(default = "default_true")]
    pub adaptive: bool,
    /// 每层每 turn 最多换入几个 expert（1..=64）。
    #[serde(default = "default_adapt_swaps")]
    pub adapt_swaps: usize,
    /// 热度衰减系数（(0,1]；每 turn 一次）。
    #[serde(default = "default_adapt_decay")]
    pub adapt_decay: f32,
    /// 换入阈值：hot > cold × (1 + min_gain) 才换。
    #[serde(default = "default_adapt_min_gain")]
    pub adapt_min_gain: f32,
    /// **自适应节奏（轮）**：>0 = 每 `adapt_every` 个 decode/verify 轮重排一次
    /// （对标 Strata `--adapt-every`，它默认 2~4 轮、官方注 +8% 命中）；
    /// 0 = 只在 turn 末（旧行为，128 token 的 turn 等于 128 轮才一拍，实测等于没学）。
    #[serde(default = "default_adapt_every")]
    pub adapt_every: u32,
    /// **全局换入预算**（0 = 沿用每层 `adapt_swaps`）。
    #[serde(default = "default_adapt_swaps_total")]
    pub adapt_swaps_total: usize,
    /// **CPU+GPU 协同**（P2；默认关）：SGLang KT 式 submit→GPU→sync。
    /// 第一版硬要求 `[cuda] graph = false`。
    #[serde(default)]
    pub cpu_share: bool,
    /// **graph 内 CPU-miss 协同**（2026-12-13；默认关）：host-mapped
    /// req/done + 持久 CpuPool；必须保持 `[cuda] graph = true`。
    #[serde(default)]
    pub cpu_bridge: bool,
    /// **数值护栏逃生门**（2026-12-17）：`residency < 1.0` 且**无 CPU 腿**时，
    /// boot 默认**响亮拒启** —— 实测（同 build、41:00、纯文本 3 token）：
    /// 全驻留答 `9*43+34` → `421`；`residency=0.9`/`0.5` 答"胡话"（MoE 静默错值，
    /// 无 NaN 无报错）。静默错值是最坏一类 ⇒ 默认拒；只有排障时才把它置 true。
    #[serde(default)]
    pub allow_partial_numeric_risk: bool,
    /// 前 N 个 expert 留 GPU；N < E，且必须等于 `device_slots`。
    #[serde(default)]
    pub cpu_gpu_experts: usize,
    /// 每 token 最多推几个 expert 给 CPU；最后一层强制 0。
    #[serde(default)]
    pub cpu_max_deferred: usize,
    /// **cpu_bridge 每层最多由 CPU 算几个 entry**（0 = 全部 miss）。
    /// CPU 腿比 GPU hit 慢时，只把预算内的 entry 交给 CPU，其余仍走
    /// GPU copy/GEMM；避免 CPU 成为整层 critical path。
    #[serde(default)]
    pub cpu_bridge_max: usize,
    /// **PCIe 车道份额**（0..1；`[store.moe] pcie_frac`，对标 Strata `--pcie-frac`）。
    ///
    /// 有 `cpu_bridge` 且 `evict=static` 时，每层 distinct miss 的**最后**
    /// `pcie_frac×256/256` 个交给 GPU 直接读 pinned host（零拷贝、不占槽），
    /// 其余交 CPU 池 ⇒ 两条车道并行。0 = 全给 CPU（旧行为）。
    pub pcie_frac: f32,
    /// CPU pool worker 数；0 = 物理核数-1（由引擎按机器算）。
    #[serde(default)]
    pub cpu_threads: usize,
    /// CPU 数值路径：f32（严格）| i8（快，相对误差 ~0.6%）。
    #[serde(default)]
    pub cpu_math: MoeCpuMath,
    /// **prefill CPU share**（2026-12-20；对标 Strata prefill CPU share）：
    /// ring.host_experts 尾部这一比例的冷专家交 CPU 池（host bank 直读、零
    /// PCIe），其余走 GPU ring 拷贝。0 = 关；需 cpu_bridge + ring_slots ≥ 2。
    #[serde(default)]
    pub prefill_cpu_share: f32,
    /// prefill CPU share 的 chunk 上限（token 数；超过走纯 ring 流式）。
    #[serde(default = "default_prefill_max_t")]
    pub prefill_max_t: usize,
    /// **可变槽预算**（2026-12-22）：每层设备 bank 过度分配容量（K≤E/4 时
    /// capacity=2K），总活跃槽保持 layers×K 由全局 top-B 自适应在层间分配；
    /// 用于高卸载档（K64）把固定每层 K 的 oracle 上限往上抬。
    #[serde(default)]
    pub variable_slots: bool,
}

/// `[store.moe] evict` 的取值。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MoeEvict {
    /// 纯 LRU（lastuse 最小者先走；2026-12-05 前的唯一行为）。
    Lru,
    /// 频率优先：受害者 = `(hits 最小, lastuse 最小)`；hits 每 1024 步减半。
    Lfu,
    /// 静态 decode 热集：miss 不驱逐/不搬页，交 CPU。
    Static,
    /// host-direct：miss 不驱逐/不搬页，GPU 读 E 行 host bank。
    Host,
}

fn default_adapt_swaps() -> usize {
    4
}

/// **热度衰减缺省 0.92** —— Strata `#4870` 的 mid-coverage 缺省（它基缺省是 0.7）。
/// 实测 K=64：0.7 → 命中 78.5%，0.92 → **80.7%**（同 verify）。衰减太快 = 只记
/// 最近几轮 ⇒ 换槽在噪声上追涨杀跌。
fn default_adapt_decay() -> f32 {
    // **0.98（2026-12-19 实测）**：0.92 的 EWMA 在一个请求（~70 轮）内忘得太快
    // ⇒ K=128 放置损失 8.8 点（覆盖 88.2% vs 理想 96.9%）；改 0.98 后损失
    // **2.4 点**（覆盖 94.7%）、CPU 腿 152→103 µs、verify 16.62→13.74、
    // dist/call 3.64→**1.86**（Strata 同档 1.57）。
    0.98
}

fn default_adapt_min_gain() -> f32 {
    1.5
}

/// 自适应节奏缺省：**2 轮**一次 —— 照抄 Strata 的 **mid-coverage 缺省**
/// （`#4870`: 覆盖率 15~65% 时 `every=2 / swaps=192 / decay=0.92`；我们取 2）。
/// 实测 K=64：every=2 + 96 个 ≈ **verify 21.15 → 16.09 ms、命中 68.5 → 78.5%**
/// （every=4 + 8 个只有 −2~−4 ms）。
fn default_adapt_every() -> u32 {
    2
}

/// 全局换入预算缺省：**96** 次/次重排 —— 直接照抄 Strata `adapt_swaps = 96`。
///
/// 一开始我按“我们一个 expert ≈ 1.5 MiB H2D ≈ 100 µs”把它压到 8，实测反而
/// 只赚 −2~−4 ms：**收敛速度**才是关键（3 个请求里 5803 次换槽 ≈ 2.3 个
/// 缓存量的周转）。改成 96/2 轮后 verify **−5.06 ms**；再试 192 反而更差
/// （搬运堆上来、命中不涨）⇒ 96 是对的。
fn default_adapt_swaps_total() -> usize {
    96
}

/// `[store.moe] cpu_math`：CPU 账域的数值路径。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MoeCpuMath {
    /// AVX2 f32（严格口径；CPU share 的默认）
    #[default]
    F32,
    /// AVX2 per-group int8（~2×；相对误差 ~0.6%，仅冷 expert opt-in）
    I8,
}

impl Default for StoreMoeCfg {
    fn default() -> Self {
        Self {
            enabled: false,
            device_slots: None,
            residency: None,
            host: "pinned".into(),
            disk_dir: String::new(),
            evict: MoeEvict::Lru,
            cpu_share: false,
            cpu_bridge: false,
            allow_partial_numeric_risk: false,
            ring_slots: 0,
            adaptive: true,
            adapt_swaps: default_adapt_swaps(),
            adapt_decay: default_adapt_decay(),
            adapt_min_gain: default_adapt_min_gain(),
            adapt_every: default_adapt_every(),
            adapt_swaps_total: default_adapt_swaps_total(),
            cpu_gpu_experts: 0,
            cpu_max_deferred: 0,
            cpu_bridge_max: 0,
            // 0 = 全给 CPU（实测最优；host 车道要等 GPU 侧的行共享，见 full.toml 注释）
            pcie_frac: 0.0,
            cpu_threads: 0,
            cpu_math: MoeCpuMath::F32,
            prefill_cpu_share: 0.0,
            prefill_max_t: default_prefill_max_t(),
            variable_slots: false,
        }
    }
}

fn default_prefill_max_t() -> usize {
    1024
}

/// **PLE 表的落地方式**（`[store.ple] table`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PleTableTier {
    /// 一整块 pinned host-mapped 段（UVA；GPU 查表核直读）。
    Pinned,
    /// 检查点 shard 的只读 mmap（page cache 支撑；host gather + H2D）。
    Mmap,
}

/// **PLE(n-gram) 表的位置**（`[store.ple]`；2026-12-05）。
///
/// `pinned` = 47.68 GiB pinned 段（不可换出）；`mmap` = 文件映射
/// （页可回收，host gather 每步 2–4 MiB H2D）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StorePleCfg {
    /// `pinned` | `mmap`。
    pub table: PleTableTier,
    /// 磁盘层目录（空 = 关；非空 = 磁盘 tier，未接线 ⇒ 拒启）。
    pub disk_dir: String,
}

impl Default for StorePleCfg {
    fn default() -> Self {
        Self {
            table: PleTableTier::Pinned,
            disk_dir: String::new(),
        }
    }
}

/// **驱逐策略**(`[kvmem].evict_policy`;TOML 字符串)
///
/// | 值 | 语义 |
/// |---|---|
/// | `lru` | 纯近期(现役基线;`last_use` 升序出序) |
/// | `lrfu` | attention-aware LRFU(缺省 λ = 0.9) |
/// | `lrfu:0.8` | 同上,显式 λ(**0 < λ < 1**) |
///
/// ⚠️ 这条是**配置面单源**:λ 只在这里解析(非法值 = boot 响亮拒),
/// `engine::EngineKnobs::evict_policy_of` 只做词汇映射。
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum EvictPolicyCfg {
    /// 纯近期(按 `last_use` 升序出序)。
    #[default]
    Lru,
    /// attention-aware LRFU:被召回点命中的块 keep-score 抬升。
    Lrfu {
        /// 衰减系数(0,1);`lrfu` 缺省 = 0.9。
        lambda: f32,
    },
}

impl EvictPolicyCfg {
    /// **LRFU 缺省 λ**(与 `owl_store::LrfuPolicy::new` 的文档同值)。
    pub const LRFU_DEFAULT_LAMBDA: f32 = 0.9;
}

impl Serialize for EvictPolicyCfg {
    fn serialize<S>(&self, s: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        match self {
            Self::Lru => s.serialize_str("lru"),
            Self::Lrfu { lambda } if *lambda == Self::LRFU_DEFAULT_LAMBDA => {
                s.serialize_str("lrfu")
            }
            Self::Lrfu { lambda } => s.serialize_str(&format!("lrfu:{lambda}")),
        }
    }
}

impl<'de> Deserialize<'de> for EvictPolicyCfg {
    fn deserialize<D>(d: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        use serde::de::Error as _;
        let s = String::deserialize(d)?;
        match s.as_str() {
            "lru" => Ok(Self::Lru),
            "lrfu" => Ok(Self::Lrfu {
                lambda: Self::LRFU_DEFAULT_LAMBDA,
            }),
            other => {
                let Some(raw) = other.strip_prefix("lrfu:") else {
                    return Err(D::Error::custom(format!(
                        "[kvmem].evict_policy = \"{other}\" 非法:期望 `lru` | `lrfu` | `lrfu:<λ>`(0<λ<1)"
                    )));
                };
                let lambda: f32 = raw.parse().map_err(|_| {
                    D::Error::custom(format!(
                        "[kvmem].evict_policy = \"{other}\" 非法:λ 不是数(期望 0<λ<1 的浮点)"
                    ))
                })?;
                if !(lambda > 0.0 && lambda < 1.0) {
                    return Err(D::Error::custom(format!(
                        "[kvmem].evict_policy = \"{other}\" 非法:λ={lambda} 须 0<λ<1(0=只记最近一次,1=永不衰减)"
                    )));
                }
                Ok(Self::Lrfu { lambda })
            }
        }
    }
}

/// **KVMem 选择层(B 轴)** —— 低显存档位的突破项。
///
/// 适用区间:**设备 KV 池 < 上下文长**(超卖档)。它让"设备上只留工作集、
/// 全量 KV 在宿主"成立 —— 同池尺寸下"全量常驻"引擎必然 OOM。
/// **高显存档不需要它**(池 ≥ ctx 时请关掉:每边界一次召回都是纯开销)。
///
/// 语义(与设计卷 `docs/arch/kvmem-选择层-设计与施工.md` 同源):
/// - 索引 = 逐 (块,层,KV 头) 的 **Mean-K**(按块采,不随召回变);
/// - 召回点 = **prefill 块边界**:末 W=8 行的 query 面 → 打分 → sink/recent 保底 + 按分 top-k;
/// - 位置方案 **A**(原位置稀疏):K 一字不改,只换页表 ⇒ 零 re-RoPE;
/// - 视图只接 **decode**(prefill 用全链);
/// - `recall_every` 是**唯一改渐近线**的旋钮:单次打分是 O(块数) 线性,
///   但"每边界都打" ⇒ 一次 prefill 累计 **O(块数²)**。
///
/// ⚠️ 与 `probes.coverage_probe` 的分工:那个是**诊断面**(真实质量全量扫描,
/// 单次成本含 `ctx` 因子 ⇒ 全军 O(ctx²))。**生产档只需 `select_decode`**,
/// 不要为了开功能而把探针一起打开。
/// **prefill 过去视图口径**(2026-10-27;见 [`KvmemCfg::prefill_view`])。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PrefillViewMode {
    /// 只在链上出现洞(已下沉)时换表 —— 旧行为,池内走全量链。
    #[default]
    OnHole,
    /// 总是用选择层视图(prefill 与 decode 同源)⇒ attention ∝ 工作集。
    /// **语义变更**(过去只读选中块),默认不开。
    Always,
}

impl PrefillViewMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OnHole => "on-hole",
            Self::Always => "always",
        }
    }
}

/// **prefill 召回点的选块口径**(2026-10-28;参照实现 `repos/ninfer-kvmem-actkv`)。
///
/// 两边都是**原位置稀疏**(方案 A,不变 K、不 re-RoPE),差别只在"挑哪批块":
///
/// - `topk`(缺省 = 我们现有行为):sink + recent + **按 cosine 分数补足**。
///   选中块**散布在全文档**,相邻可见块之间常有空洞。
/// - `recency`(参考实现的 prefill 路径 `pick_prefill_ungrouped`):
///   sink + **从最新块往前填满** ⇒ 可见面是"头部 + 一段**连续**的近期窗口",
///   与普通滑动窗口推理同分布。
///
/// 为何要有这个开关:参考实现的**产品路径在 prefill 用 recency、decode 用 top-k**,
/// 而我们 prefill 一直用 top-k。实测(2026-10-28,23k 文档 / ws 17408):
/// top-k 窗口下模型对"末尾事实"都答不出(out=1),而同一可见量的 dense 运行正常
/// ⇒ 怀疑 scattered 窗口是 OOD。本开关用来做受控对照。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PrefillSelectMode {
    /// 按 cosine 分数补足(缺省 = 旧行为,逐位可回退)。
    #[default]
    Topk,
    /// 从最新块往前填满(参考实现的 prefill 口径;`store::select_recency`)。
    Recency,
}

/// 召回打分口径(见 [`KvmemCfg::score_mode`])。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ScoreModeCfg {
    /// 余弦 + GQA 组内 max(缺省 = 历史行为,折叠热路)
    #[default]
    CosineMax,
    /// 余弦 + 组内均值
    CosineMean,
    /// **参照实现默认**:逐 token × (层,查询头) 对候选块 softmax
    SoftmaxMean,
    /// 原始 logit 均值(对照)
    LogitMean,
}

impl ScoreModeCfg {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CosineMax => "cosine-max",
            Self::CosineMean => "cosine-mean",
            Self::SoftmaxMean => "softmax-mean",
            Self::LogitMean => "logit-mean",
        }
    }
}

impl PrefillSelectMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Topk => "topk",
            Self::Recency => "recency",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct KvmemCfg {
    /// **生产总开关**:选择层接进 decode(建视图页表 + 每步展开)。
    pub select_decode: bool,
    /// **部分宿主驻留**:被逐块下沉到宿主、链上留占位符。
    /// 需 `select_decode` 同开(链上出洞后必须有懂洞的消费方 = 视图页表);
    /// 开了它会**自动关 XQA 裸 decode 臂**(页表语义不共戴)。
    pub select_partial: bool,
    /// **索引采集**(打分的前置件;`select_decode` 蕴含它,单独开无意义)。
    pub index: bool,
    /// **索引采集走设备块级 Mean-K 归约**(缺省 `true`)。
    ///
    /// `true` = 池内 K 不回读，GPU 逐块算逆 RoPE 均值，只 D2H 32 KiB/块；
    /// `false` = 旧 host 路径（整页 K D2H + host 逆 RoPE），保留作 golden/排障。
    pub index_gpu: bool,
    /// **每 turn 工作集(对外口径;`token` 数)** —— 一个**活跃 turn** 在设备 KV
    /// 池里最多**常驻**多少 KV(含 `select_sink` / `select_recent` 保底)。
    ///
    /// 为什么要这个口径而不是"召回预算块数":它同时是
    /// ①**准入地板**(本 turn 至少要有这么多 KV 直接驻留设备)
    /// ②**召回预算**(视图 = 保底 + 按分 top-k)
    /// ③**池下限算式**里每 turn 的那一项
    /// —— 三处必须是同一个数,所以配置只给**一个** token 数,
    /// 内部三件(块数/字节/每 turn 页数)在**装配期**由页几何派生
    /// (唯一产地 = `engine::derive_turn_ws`;boot 打 `[turn-ws]` 自证行)。
    ///
    /// 缺省 = 2240 tok(= 70 页 × 32 tok = 保底 6 + 召回 64 块,与旧 `select_blocks=64` 等值)。
    /// 页宽契约 = 32 token(设计卷 §1 铁律②)。
    pub workspace_per_req: usize,
    /// **verify 视图带宽上限(token;0 = 跟随 `workspace_per_req`)**。
    ///
    /// 只影响 DFlash2/投机 verify 读的 KV 面,不影响 decode 的视图:
    /// verify 需要 `depth+1` 行同时扫上下文,视图越长,每轮的 KV 带宽/时延
    /// 越线性增长(90k 实测:2.2k→16k 视图,verify 轮 ≈51→194ms,AL 3.0→1.6)。
    /// 非 0 时 verify 只取**视图尾部最近 N token**(选中块按时间序 + 尾部),
    /// decode 仍用完整 `workspace_per_req` —— 用“草稿验证看近处”换 AL。
    pub verify_view_tokens: usize,
    /// **GQA 查询头聚合**:`mean` | `max`(上游产品脚本默认 `max`)。
    pub gqa_aggregation: GqaAggregationCfg,
    /// **最终 query replay**(KVMem §5.2;缺省关)。
    ///
    /// 末个 prefill chunk 前拍 GDN 快照；最终召回/视图装配后恢复快照，
    /// 用新视图重跑该 chunk，再 decode。否则最后一个 query 的 hidden 仍是
    /// 旧视图算出的，选中块再对也进不了当前 query。
    ///
    /// 当前只支持 `spec.depth = 0`(草稿环 replay 另立刀)。
    pub query_replay: bool,
    /// 保底 sink(时间序最前的若干块;论文 always-retained)。
    pub select_sink: usize,
    /// 保底 recent(时间序最后的若干块)。
    pub select_recent: usize,
    /// **保底 sink / recent 的 token 口径**(参照实现 `resolve_kvmem_keep_allocation`;
    /// 缺省 0 = 用块数 `select_sink`/`select_recent`)。
    ///
    /// 为什么要 token 口径:参照实现的配方是 `sink/recent = 12288/1024` **token**
    /// (B=36864)⇒ sink 占预算 1/3。我们缺省只有 2 块(64 tok),长 system /
    /// tools schema 几乎全在保底面外。boot 期按页宽换成块数(**单源**:之后
    /// 全仓只认 `select_sink`/`select_recent` 的块口径)。
    pub select_sink_tokens: usize,
    /// 见 [`Self::select_sink_tokens`](recent 侧;缺省 0 = 用块数)。
    pub select_recent_tokens: usize,
    /// **召回打分的 scorer**(参照实现默认 = `page-softmax`;我们的历史值 = cosine-max)。
    ///
    /// - `cosine-max`(缺省):逐 (层, KV 头) 余弦、GQA 组内取 max —— **折叠热路**
    ///   (窗 Σ + 头 Σ)⇒ 50×~24× 便宜,但**不能配大 query 窗**(实测 512 窗反而变差);
    /// - `cosine-mean`:同上,组内取均值;
    /// - `softmax-mean`(参照实现默认):**逐 token × (层,查询头) 对候选块做 softmax**
    ///   —— 语义上更对(注意力是分布),但**不可折叠** ⇒ host 侧代价
    ///   `W × 层 × 查询头 × 块 × dim`(72k/2240 块 ≈ 14 GFLOP/边界)⇒
    ///   **必须上 GPU 才可用**(参照实现就是这么做的:page LSE 内核)。
    /// - `logit-mean`:原始 logit 均值(对照用)。
    pub score_mode: ScoreModeCfg,
    /// **query 窗 token 数**(打分用最近多少行;缺省 64 = 旧行为)。
    /// 参照实现默认 **512**(`--kvmem-query-max-tokens`)。窗越大越不容易
    /// "只盯最后几个字",代价 = 打分线性放慢。
    pub select_query_tokens: usize,
    /// **一跳邻接传播强度 α**(参照实现 `propagate_query_scores`;缺省 0 = 关)。
    /// >0 ⇒ 高分块带上左右邻(选中集成"段"而不是"散点")。
    /// > 参照缺省 = 0.2(page-softmax 打分)/ 0(cosine 打分)。
    pub select_graph_alpha: f64,
    /// **时间序分层抽样块数**(P1-3 覆盖率门;缺省 0 = 关)。
    ///
    /// 在「sink 之后、recent 之前」的中间区间**等距分桶各取一块**,与
    /// sink/recent 同级**先占预算**(top-k 只填剩下的)。用途:纯 top-k 下
    /// 注意力分散的文档会整段不可见 ⇒ 全文通读/对比类任务退化成瞎猜。
    /// 判据/门见 `roadmap.local/26-10-28-KVMem-位置定谳与三修.md` §7。
    pub select_stratified: usize,
    /// **召回节奏**:每 k 个块边界做一次**完整召回**(打分+按分选择),
    /// 其余边界**只采索引、不干预驻留**(驻留交给 A 轴,下一次完整召回时对齐)。
    /// **末个边界永远是完整召回**(decode 消费的视图取自它)。
    pub recall_every: usize,
    /// **prefill 窗口(仅追加 turn;0 = 关)**。
    ///
    /// 只在**前缀命中**的 turn 生效(`cached_start > 0`):把本 chunk 的过去
    /// KV 视图裁成 `sink + 最近 window` 两段,attention 从 O(ctx) 降到
    /// O(window);冷 prefill(`cached_start == 0`)不受影响,仍走全量链。
    ///
    /// 语义边界:被裁掉的中间 KV **不参与全注意力层**,但 GDN 递归状态仍带
    /// 全历史;只改 prefill 的过去视图,不改 decode、不搬块、不改前缀缓存。
    /// 按页向上/向下取整(页宽 32)。与 `select_partial` 不共存(后者已有自己
    /// 的稀疏视图与宿主占位符语义)。
    pub prefill_window_tokens: usize,
    /// 窗口前保留的 sink token 数(系统提示 / tools schema;按页向上取整)。
    /// 只有 `prefill_window_tokens > 0` 时有意义。
    pub prefill_window_sink_tokens: usize,
    /// **prefill 的过去视图口径**(2026-10-27)。
    ///
    /// - `on-hole`(缺省,= 旧行为):只在链上出现占位符(已下沉)时才换视图表。
    ///   池内(≤`max_context_length` 以内的池容量)时 prefill 走**全量链** ⇒ attention O(ctx),
    ///   而 decode 走**选中集** ⇒ 同一请求里两套口径。
    /// - `always`:prefill 与 decode 同源 —— 只看选中集 + 尾部窗口。
    ///   attention 从 ∝ctx 变成 ∝工作集(单卡 3090 / 27B / w4a8 / 64k:
    ///   prefill **1791 → 1994 t/s**,+10.5%);代价 = 过去只读选中块,
    ///   **是语义变更**。默认不开:质量门(长文 QA/检索命中率)尚未立。
    pub prefill_view: PrefillViewMode,
    /// **prefill 召回点的选块口径**(缺省 `topk` = 旧行为;`recency` = 参考实现口径)。
    /// 只在 `recall_every` 的**完整召回**边界生效;decode 的视图取自末个边界。
    /// 受控对照用:[`PrefillSelectMode`]。
    pub prefill_select: PrefillSelectMode,
    /// K/V 全量回读 + host 逐元素解码 + `true_block_mass`(逐 query 行 ×(层,头)
    /// 扫**全 ctx**)+ 论文口径对照 + 方案 A/B 对照 + 覆盖率/上界报告。
    /// 单边界成本**含 ctx 因子** ⇒ 全军 O(ctx²)(27B/8k 实测单次 6.3s = 墙钟 32%)。
    /// 🔴 **测性能不要开它** —— 生产面只需 `select_decode`。
    pub coverage_probe: bool,
    /// **分析边界目标 ctx**(诊断面;0/未设 = **最后一个边界**)。
    ///
    /// 为什么要有它:边界只在"chunk 末且页对齐"处发生 ⇒ 同一个 prompt 下,
    /// "最后一个边界"的位置**随 chunk 漂移** ⇒ 覆盖率读数跨 chunk **不可比**
    /// (实测 chunk 1024/512/256 ⇒ 分析@3072/3584/3840 ⇒ top8 87.5%/12.4%/6.8%)。
    /// 钉住 ctx 后:query 面 `[ctx−8, ctx)` 与块数 `ctx/page` **都与 chunk 无关**
    /// ⇒ 读数逐位可比。要求该 ctx 是 chunk 的整数倍(否则取不到该边界)。
    pub analyze_at_ctx: usize,
    /// **方案 A/B 对照档**（诊断面；2026-11-05 从 env 收编）：多读一份 V +
    /// host 侧算 A/B/dense。只在 `coverage_probe` 时有意义。
    pub coverage_scheme_probe: bool,
    /// 方案对照的最小 ctx（0 = 每个边界都算）。
    pub coverage_scheme_min_ctx: usize,
    /// **重诊断步进**（0 = 每个边界都诊断；诊断面）。
    pub coverage_analyze_every: usize,
    /// **驱逐策略**(缺省 `lru`):`lru` = 纯近期;`lrfu[:λ]` = attention-aware
    /// LRFU(召回点选中的块抬 keep-score)⇒ 出序时"又冷又没被注意力用过"的先下沉。
    /// λ 参数在此解析(A4 收口,2026-10-19)。
    pub evict_policy: EvictPolicyCfg,
    /// **整枝塌缩**(2026-10-23):Drop 轮是否允许"一张票丢一整段"。
    ///
    /// 缺省 `false` = 保守:只要宿主/磁盘层还有空位,就保持逐块(先让链缩小到
    /// 装得进宿主 → 轮一下沉/轮 1.5 搬盘,内容优先保留)。**没有分层**的档位
    /// 本来就走整枝(没地方可搬)。
    ///
    /// 开 = 当这条链**这一轮搬不走**时(宿主剩余槽 < 链长,且磁盘也接不了)
    /// 允许整枝丢 —— 避免"宿主/磁盘长期满 + 深冷枝"时要 O(深度) 个调度轮才腾干净。
    /// 语义前提(用户裁决 2026-10-23):淘汰只看**时间**(新鲜度),不看内容"贵不贵"。
    pub bulk_drop_when_tier_full: bool,
    /// **准入地板**(MiB;`None` = 跟随虚拟化姿态)。
    ///
    /// 语义 = "本 turn 至少要有多少 **KV 页**直接驻留在设备"
    /// (`owl_store::protocol::TurnFloor::Pages`)。MiB 在装配期按**池页宽**换成页数
    /// (向上取整;与池下限算式同一把尺)。它决定**准入判据**:
    /// - `None` + 虚拟化开 ⇒ **0** = "只要工作集装得下就准入"(低显存档默认);
    /// - `None` + 虚拟化关 ⇒ **Strict** = 要全量 dense 放得下(旧行为);
    /// - `Some(n)` ⇒ `n` MiB(仅当虚拟化开才被接受,否则 boot 响亮拒)。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dense_floor_mib: Option<u64>,
    /// **允许设备池小于上下文**(锁①;缺省关)。
    ///
    /// 关着时池有硬下限 `nb ≥ ceil(seq_tokens/page)`(`state.rs`)—— 即
    /// **选择层只省访问面、不省显存**。开着才允许池真的压小(池由剩余显存自动定)。
    /// 只有虚拟化开才被接受。
    #[serde(default)]
    pub pool_overcommit: bool,
}

impl KvmemCfg {
    /// **虚拟化是否真的开着**:两件缺一不可。
    ///
    /// - `select_decode` = 有懂洞的消费方(视图页表接进 decode);
    /// - `select_partial` = 链上会真的出洞(被逐块下沉)。
    ///
    /// 两件必须同真才能"让链超出池容量"——否则链要么出洞无人懂(静默错页),
    /// 要么永远不出洞(池装不下就 `Exhausted`)。这是**所有解锁类护栏的唯一判据**。
    pub fn virtualization_enabled(&self) -> bool {
        self.select_decode && self.select_partial
    }
}

/// **GQA 查询头聚合**(KVMem 产品口径;`[kvmem].gqa_aggregation`)。
///
/// - `mean` = 每个 KV 头先把组内 query head 取均,再与 k̄ 做余弦;
/// - `max` = 组内逐 query head 算余弦,取最大(上游 `start-ninfer` 默认)。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GqaAggregationCfg {
    Mean,
    #[default]
    Max,
}

/// **草稿族选择**(`[spec] draft`;2026-10-21 MTP 接回)。
///
/// `auto` = 有 `spec.draft_path` 走 DFlash2,否则检查点自带 `mtp.*` /
/// GGUF `blk.N.nextn.*` 走 MTP;两者都没有则回落 DecodeBatch。
/// 显式 `mtp` / `dflash2` 用于同检查点两族并存时钉死(缺资产 = 响亮拒)。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SpecDraft {
    #[default]
    Auto,
    Mtp,
    Dflash2,
}

impl SpecDraft {
    /// 缺省 `auto` 不进全字段 schema(旧档无需补写)
    pub fn is_auto(&self) -> bool {
        matches!(self, Self::Auto)
    }
}

/// **MTP 稠密件的装载期量化档**（`[spec] mtp_dense_quant`；2026-12-14）。
///
/// 背景：Qwen4 的 AWQ 检查点只把**路由专家**打成 INT4；MTP 的**稠密件**
/// （`fc_embedding/fc_hidden`、attn q/k/v/o、HC mixer、shared expert、indexer）
/// 是 BF16、没有打包伴生件 ⇒ 缺省按 F16 装（2 B/参数，每步多读 ~110 MB）。
///
/// `w4g32` = 装载期在 **host** 把 BF16 现量化成自研 W4A16 核直吃的 g32 三件套
/// （口径 = `formats::transform::W4G32Pack`，与 AWQ 专家的 g32 bank 同源）。
/// **只改草稿权重** ⇒ 只影响 AL（草稿能草出什么），不影响输出正确性
/// （接受侧 target 仍是全精度）—— 与 `mtp_draft_vocab` 同一条纪律。
///
/// 前提：`spec.draft = mtp` + 单卡；其余档写非 `f16` = boot 拒（不静默忽略）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MtpDenseQuant {
    /// 缺省：全精度（bf16→f16）直读，走 cuBLAS —— 旧行为逐字节不变
    #[default]
    F16,
    /// **装载期 W4 g32**（110 MB → 28 MB/步）：草稿权重现量化，AL 需实测
    #[serde(rename = "w4g32")]
    W4G32,
}

/// **GGUF MTP 草稿的头子集档**(`[spec] mtp_draft_vocab`;2026-12-13 W22)。
///
/// 背景：草稿步每轮要对全词表算一次 argmax ⇒ 读 340 MB 头权重（0.61 ms）。
/// 子集头只读被选中的行（Strata 的 `draft_vocab.bin` 同款），接受侧 target
/// 仍是全表 ⇒ **只影响「能草出什么」，不影响输出正确性**。
///
/// 只服务 **Qwen4 内建 MTP**（GGUF 自带 `blk.N.nextn.*`）；其它草稿族/无草稿
/// 写了非 `auto` = boot 拒（不静默忽略）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MtpDraftVocab {
    /// **出厂档**（≈52% 行 / 207 MiB）：`ASCII 且 id < 64k` ∪ **CJK/假名/谚文全留**。
    /// 英文/代码与中文都能草（中文 AL 实测 0.72）。
    ///
    /// ⚠️ **2026-12-13 实测（4080/GGUF，MTP d3）**：CJK 那半子集在英文负载上是**纯税** ——
    /// `auto` vs `en` 同窗 A/B：`spec.propose` **2.682 → 2.200 ms**（−0.48）、
    /// `spec.round` **13.284 → 12.839 ms**（−3.4%），**verify 与接受长度完全不变**
    /// （两臂均 96 轮 / 195 tok）。旧注释里的"只贵 ~0.04 ms/轮"是错的（差 10×）。
    /// ⇒ 纯英文/代码负载建议点名 `en`；中文负载必须留 `auto`（`en` 下中文 AL≈1.0）。
    #[default]
    Auto,
    /// **纯英/代码档**（≈26% 行 / 102 MiB，= Strata `draft_vocab_en.bin`）：
    /// 只留 `ASCII 且 id < 64k`。中文几乎草不出来（AL≈1.0 ⇒ 中文负载≈无投机）。
    En,
    /// **关掉子集**：草稿步用全表头（≈398 MiB 行字节；草稿读回多 ~0.5 ms/轮）。
    /// 等价于 W22 之前的行为（逐位一致）。
    Full,
}

impl MtpDraftVocab {
    /// 缺省 `auto` 是否要点名（日志/文档用）
    pub fn is_auto(&self) -> bool {
        matches!(self, Self::Auto)
    }

    /// boot 日志用的短名
    pub fn label(&self) -> &'static str {
        match self {
            Self::Auto => "auto(ascii≤64k ∪ CJK 全留)",
            Self::En => "en(纯 ASCII≤64k)",
            Self::Full => "full(全表头,关子集)",
        }
    }
}

/// **DFlash2 选择器 walk 的"读哪一行"策略**(`[probes] dflash_walk`;
/// 2026-11-03 S0 AL 消融旋钮)。
///
/// 选择器的分数表是 `scores[e, prev, c] = unary[e,c] + A[pred]·proj[e]·B[cand]`,
/// 第 e 步读哪一行决定"条件化"的强弱。设备核
/// (`crates/kernels/cu/dflash/dflash_select.cu`) 的贪心 walk 是 `Conditional`。
///
/// 这**不是调优旋钮,是量具**:DDTree/Bole 一类"树投机"用逐位置**边际**
/// `q_i(v)` 造树,而 owl 的格 walk 是**条件化**的（依赖上一步选中的候选）。
/// 两者的 AL 差决定树该按边际造（差 ≈ 0）还是必须按条件兄弟造（差 ≫ 0）。
/// 生产档保持缺省（逐字节不变）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DflashWalk {
    /// 核内原律：第 e 步读 `scores[e, 上一步**选中**的候选, ·]`
    #[default]
    Conditional,
    /// 每步都读 `scores[e, 0, ·]`（条件于**固定参考前驱** `cand[e-1][0]`;
    /// 砍掉"上一步抽中谁 → 这一步读哪行"的反馈环）
    FixedPred,
    /// 每步只读 `unary[e, ·]`（逐位置边际，**完全丢弃边缘分**;
    /// 等价于 DDTree 的 `q_i(v)`）
    Unary,
}

impl DflashWalk {
    /// 缺省 `conditional` 是否要点名（日志/文档用）
    pub fn is_conditional(&self) -> bool {
        matches!(self, Self::Conditional)
    }
}

/// 投机解码(spec 三态/草稿族/草稿池量化/B4 降级参数/verify 图诊断)
///
/// ⚠️ 非 `Copy`(2026-10-21):`draft_path` 是 `Option<PathBuf>`。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SpecCfg {
    pub depth: usize,
    /// 草稿族(缺省 auto;显式选择见 [`SpecDraft`])
    pub draft: SpecDraft,
    /// **DFlash2 草稿检查点目录**(⚠️ 须 W4A16 量化家族 syvai 系;BF16 源
    /// (z-lab)喂引擎 = 草稿全噪声 AL=0;装载期家族嗅探拒启)。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_path: Option<PathBuf>,
    pub dumb: bool,
    // **`draft_kv_dtype` 已搬**（2026-11-16 用户裁决）：草稿 KV 也是 KV，
    // 归 `[store.kv]`（见 `StoreKvCfg::draft_kv_dtype`）。
    /// **DFlash2 草稿环窗口(token;0 = auto = 检查点 `sliding_window`)**。
    /// 草稿池按这个窗口做环形缓冲(不再按 pool_tokens 全量物化);
    /// 当前 NC 核只实例化 2048,写非 2048 = boot 拒(等核支持 4k/8k)。
    pub draft_window: usize,
    /// **DFlash2 草稿环的一轮输出预留(token;缺省 2048)**。
    /// decode 写 `prompt_end..` 时先占预留区，避免覆写 prompt 的最后一个
    /// 滑窗；`>= max_generation_length` 时任意合法输出都不会让下一轮前缀
    /// 命中缺窗口头。每会话固定显存 = `(2048 + 16 + reserve) * draft_per_tok`。
    /// 0 = 不预留（只保留窗口+自块；长输出后靠 canonical 门清零兜底）。
    pub draft_ring_output_reserve: usize,
    // **`dflash_walk` 已迁 `[probes]`**（2026-11-17）：AL 消融量具不属于生产
    // spec 配置；非 conditional 只服务 DFlash2。
    // **q 默认值已收为引擎常数**（2026-11-17）：
    //   q_alpha = 1.0 / q_floor = 0.0 / q_host = true。
    // 真机 A/B 已定谳（摊平 q 只会掉 AL；host q 高 ~8%），这些不是生产旋钮。
    // 标定 dump 路径归 `[probes] q_dump`，不再挂在 `[spec]`。
    /// **DFlash2 lookup-augmented drafting(LABD)**：在当前请求的 token 历史里
    /// 找当前后缀的最近一次出现，用其后续 token 覆盖/补齐草稿块。
    /// 只服务 DFlash2（`draft=dflash2` 或 `auto`+`draft_path`）；MTP/Off 写了 = boot 拒。
    /// 缺省 false（旧档逐字节不变）。
    pub lookup: bool,
    /// lookup 后缀最短匹配（token；含当前末 token）。vLLM 缺省 6。
    pub lookup_nmin: usize,
    /// lookup 后缀最长匹配（token）。vLLM 缺省 12（长于 12 会偏好更老的长匹配）。
    pub lookup_nmax: usize,
    /// 头块覆盖的强匹配阈值：`match_len >= lookup_nstrong` 直接覆盖。
    /// vLLM 缺省 6（与 nmin 同值 = 任意 nmin 匹配都覆盖）。
    pub lookup_nstrong: usize,
    /// 头块弱匹配所需的草稿一致性：`match_len >= nmin && agree >= lookup_agree`。
    /// vLLM 缺省 0（不要求一致，与 nstrong=nmin 配合）。
    pub lookup_agree: usize,
    /// **lookup 接管草稿头（二选一档）**：强后缀命中（`match_len >=
    /// lookup_nstrong`）时**跳过 DFlash2 的收割面**（不读 `sel` 槽），草稿
    /// 直接用后缀的后继 token（不足 depth 位按提案周期补齐）；未命中仍走
    /// DFlash2（含既有融合档）。propose 图**仍然发射**（草稿 KV 链依赖它），
    /// 省的是 D2H 等待（`spec.propose.read_sel`）而不是 GPU 计算。
    /// 前提 `lookup = true`；缺省 false（旧档逐字节不变）。
    pub lookup_skip_propose: bool,
    /// **拉宽（跳顶档）门槛**：后缀命中 `match_len >= lookup_widen_min` 时本轮 verify
    /// 走 `spec.depth_max` 档。`0` = 旧语义（需命中盖满顶档 `match_len >= depth_max`）。
    /// 2026-12-14 实测：边际一行只值 0.289 ms（T=3 8.97 / T=8 10.41 ms 同 build），
    /// 而一个 token 值 ~3.8 ms ⇒ 放宽只要够准就是正期望（Strata `lookup_max_t=12` 同型）。
    ///
    /// 缺省 0 = 旧语义。
    pub lookup_widen_min: usize,
    /// **lookup 接管草稿头（二选一档）**：强后缀命中（`match_len >=
    /// lookup_nstrong`）时**跳过 DFlash2 的收割面**（不读 `sel` 槽），草稿
    /// 直接用后缀的后继 token（不足 depth 位按提案周期补齐）；未命中仍走
    /// DFlash2（含既有融合档）。propose 图**仍然发射**（草稿 KV 链依赖它），
    /// 省的是 D2H 等待（`spec.propose.read_sel`）而不是 GPU 计算。
    /// 前提 `lookup = true`；缺省 false（旧档逐字节不变）。
    /// **MTP 草稿注意力的滑动窗口(token;0 = 关闭,走全上下文)**。
    /// 只作用于 MTP draft 的读;target verify 始终全上下文。
    /// 页粒度由运行时按 `StatePool::geom.page` 向上取整;启动日志打印
    /// effective 值。非 MTP 档写非 0 = boot 拒(不静默忽略)。
    pub mtp_window: usize,
    /// **MTP 草稿注意力 sink(token;只保留最老的前缀)**。
    /// 仅 `mtp_window > 0` 时生效;按页向上取整。推荐 64。
    /// `mtp_window=0` 时本值无消费者。
    pub mtp_sink: usize,
    /// 窗口生效的最小绝对上下文(token;0 = 不设额外门槛)。
    /// 短 ctx 下草稿尾部仍需要完整历史;8k d7 实测 window=4032 会掉 AL。
    pub mtp_window_min_ctx: usize,
    /// **MTP 草稿 KV 物理环**(T5;缺省 false)。只服务 MTP + window>0。
    /// 容量 = `max(min_ctx, sink + window + depth + page)`(页对齐)：
    /// 短 ctx 仍保留完整历史，长 ctx 只覆盖当前读集，**不改变读集**。
    pub mtp_ring: bool,
    /// **草稿链的内容寻址复用**（2026-12-11；缺省 true）。
    ///
    /// 草稿链页池只有一份满 ctx 的量（`mtp_pages = nb`），而"每个新会话都重建
    /// 整条链"会让 235k 追问需要 2×7360 页（池 8192）⇒ 首请求即拒。链前缀与
    /// target 一样是 token 前缀的纯函数，故按页尾 `ChainHash` 借同一批物理页。
    /// 关掉 = 退回"每会话重建整条链"（A/B 与回退面）。
    pub mtp_chain_reuse: bool,
    /// **GGUF MTP 草稿的头子集档**(2026-12-13)：草稿步只给子集行打分。
    /// 只服务 Qwen4 内建 MTP；`full` = 关子集（W22 之前的行为）。
    /// 子集只影响草稿分布，**不影响输出正确性**（接受侧 target 仍全表）。
    pub mtp_draft_vocab: MtpDraftVocab,
    /// **草稿步打分头的前缀行数上限**（`[spec] mtp_head_rows`；0 = 全表）。
    ///
    /// 为什么：草稿步每步都要对词表算一次 argmax。int8-row 头（`rtn-int8-row`）
    /// 在 AWQ 档是 **508 MB**，一步一读 ⇒ 3090 Ti 上实测 **0.95 ms/步**
    /// （= 2026-12-14 定的「propose 2.36 ms 的主犯」）。只给**前 N 行**打分
    /// 就把这一步压到 ~0.13 ms。
    ///
    /// 判据：int8-row 头的行序**就是 token id 序** ⇒ 前 N 行的 argmax 下标
    /// 直接是真 id（与 Strata `--mtp-vocab N` 同律，不需要映射表）。
    /// 只影响**草稿分布**（id ≥ N 的 token 草不出来）；接受侧 target 仍全表
    /// ⇒ **输出正确性不变**。
    ///
    /// **消费族（2026-12-14 扩）**：①MTP 链步（每步 m=1）；②**DFlash2 草稿块**
    /// （`propose_block` 一次对 W 行算头）。两族共用同一条「id 序前缀」腿；
    /// DFlash2 的 propose 每轮真流过的权重里**头占 59%**（实测 254/430 MiB）⇒
    /// 这是它唯一的单笔大杠杆（预期 −0.4~0.7 ms/轮）。
    ///
    /// 前提：`head_quant = rtn-int8-row`（其余头型 boot 拒）。
    /// GGUF 块槽头走 `mtp_draft_vocab` 的**挑选行**子集，与本键互为替代
    /// （子集在场时本键不生效，boot 日志点名）。
    ///
    /// 缺省 0 = 全表（旧档逐字节不变）。
    pub mtp_head_rows: usize,
    /// **MTP 稠密件的装载期量化档**（`[spec] mtp_dense_quant`；2026-12-14）。
    ///
    /// 缺省 `f16` = 旧行为（bf16→f16 直读，cuBLAS）；`w4g32` = 装载期 host 量化成
    /// 自研 W4A16 g32 三件套（110 MB→28 MB/步）。**只改草稿权重 ⇒ 只影响 AL**。
    /// 只服务 Qwen4 内建 MTP + 单卡；其余档写非 `f16` = boot 拒。
    pub mtp_dense_quant: MtpDenseQuant,
    /// **自适应 depth（MTP / DFlash2）**：短 ctx 用 `depth`，长 ctx 回 `depth_min`；
    /// 另有接受账阶梯（下面 `adaptive_min_tpr`）双向切档。
    /// 两档都必须在 boot 期预捕获 verify/fold 图族（DFlash2 的 propose 恒按
    /// `depth` 宽度捕获，不随档变）；运行期只换图引用，禁止在线重捕。
    /// 缺省 false（旧档逐字节不变）。
    pub adaptive_depth: bool,
    /// 自适应档的下限 depth（仅 `adaptive_depth = true` 时生效）。
    pub depth_min: usize,
    /// **长窗口上限 depth**（0 = 关闭变宽 = 旧行为）。
    ///
    /// 与 `depth_min` 一起把「窗口形态」做成三段：`depth_min ..= depth_max`。
    /// `depth` 仍是**标称档**（`propose` 图族只捕这一档）；`depth_max` 只让
    /// `verify`/`fold` 多捕更高几档，运行期由 **lookup 强命中**（`match_len >=
    /// `lookup_nstrong`）把本轮窗口拉宽到「不超过 `match_len` 的最大已捕档」，
    /// 拉宽的轮**跳过 propose**（草稿全由后缀提供，见 `spec.propose.skip_long`）。
    ///
    /// 前提：`adaptive_depth = true` 且 `depth_min <= depth <= depth_max`；
    /// 只服务 MTP（DFlash2 的 propose 图按 ring 捕获，不参与本机制）。
    ///
    /// 缺省 0 = 关（旧档行为逐字不变）。
    pub depth_max: usize,
    /// 切档 ctx 阈值（token 位置；`pos >= depth_switch_ctx` 用 `depth_min`）。
    pub depth_switch_ctx: usize,
    /// T1b 滚动降档门：窗口 `tokens/round = m+1` 低于它即回 `depth_min`。
    /// 默认 3.0（MATH 32k d7 实测 4.98；DOCS 29.7k d7 实测 2.80）。
    ///
    /// **怎么给草稿族定这个线（成本判据）**：降一档省的是一轮的行成本，亏的是
    /// 那几个位置的接受数 ⇒ 盈亏线 = `(行成本 × 行数差) / ms_per_token`。
    ///
    /// ⚠️ **行成本是分档的，不是每行线性**（Qwen4/4080 实测，DFlash2：
    /// 3 行 10.48 / 4 行 10.55 / 5 行 11.13 / 8 行 13.18 ms ⇒ 第 4 行 0.07 ms、
    /// 第 5 行 0.58、第 6~8 每行 0.7；见 `docs/devlog/spec/dflash2-design.md` §九）。
    /// ⇒ 只能用**候选两档的实测行差**算，不能用平均行成本。例：DFlash2 (3,2)
    /// 的行差是 0.07 ms，线 ≈ 1%，而实测 AL 差就有 0.20 ⇒ **该族不该开阶梯**
    /// （开了反损）；MTP 链步是 0.94 ms/步、线 ≈ 15%，3.0 合理。
    pub adaptive_min_tpr: f32,
    /// **TP 档放行投机解码**(P2.1-c;缺省 false = 响亮拒)。
    /// 打开 = "草稿族双 rank 化"这条路的显式闸门:草稿 spec/权重按本 rank 计划
    /// 分片、草稿池几何按分片 hkv、草稿 AR 与主干共用同一条 AR 序列。
    /// **配置显式声明**(不读 env)—— 分相纪律:未验完的档不许静默放行。
    pub tp_draft: bool,
}

/// 采样参数预设（`[sampling.non_thinking]` 用；与 [`SamplingCfg`] 的数值字段同义）。
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SamplingPreset {
    pub temp: f32,
    pub topk: usize,
    pub topp: f32,
    pub rep_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
}

impl Default for SamplingPreset {
    fn default() -> Self {
        Self {
            temp: 1.0,
            topk: 20,
            topp: 0.95,
            rep_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
        }
    }
}

/// 采样参数
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SamplingCfg {
    pub mode: SamplerMode,
    pub temp: f32,
    pub topk: usize,
    pub topp: f32,
    /// vLLM `repetition_penalty`（prompt∪output，每个不同 token 一次；1.0=关）
    pub rep_penalty: f32,
    /// vLLM `frequency_penalty`（output 出现次数线性扣分；0.0=关）
    pub frequency_penalty: f32,
    /// vLLM `presence_penalty`（output 出现过即扣一次；0.0=关）
    pub presence_penalty: f32,
    /// **非思考模式采样覆盖**（`[sampling.non_thinking]`）：请求
    /// `enable_thinking=false` 且未显式给采样字段时由服务面使用；`None` =
    /// 与上列参数共用（旧档逐字节不变）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub non_thinking: Option<SamplingPreset>,
}

/// 装载域(校验/观测)
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LoadCfg {
    pub verify: bool,
    pub debug_tap: bool,
    /// **暂存槽上限 MiB**(原 `OWL_LOAD_STAGING_MB`;缺省 128)。
    /// 单键超过它就按段流式装载(`0` = 不设上限)。**从配置来,不读 env**(用户裁决 2026-10-19)。
    pub staging_mb: usize,
    /// **设备重排裁决**:"auto"(缺省;能力自述 `RepackPath::resolve`)/ "device" / "cpu"。
    /// 装载旋钮入配置面(此前只有隐式裁决,无显式入口)。
    pub repack: String,
    /// 逐键字节 dump(原 `OWL_LOAD_DUMP`;诊断面)
    pub dump: bool,
}

impl LoadCfg {
    /// `repack` 三态解析(非法值**响亮拒**;缺省 auto)
    pub fn repack_device(&self) -> Result<Option<bool>, String> {
        match self.repack.as_str() {
            "auto" | "" => Ok(None),
            "device" => Ok(Some(true)),
            "cpu" => Ok(Some(false)),
            other => Err(format!(
                "[load] repack = {other:?} 非法(只认 auto|device|cpu)"
            )),
        }
    }
}

impl Default for LoadCfg {
    fn default() -> Self {
        Self {
            verify: false,
            debug_tap: false,
            staging_mb: 128,
            repack: "auto".into(),
            dump: false,
        }
    }
}

/// **verify(T=depth+1)注意力臂**（单值、有序、互斥;2026-10-21 取代三布尔面）。
///
/// 为什么不是布尔：臂选择原本是 `attention.rs` 里的**明文 `if` 序列**，
/// 而配置是三个可自由组合的布尔 ⇒ 「开了 FI 却一直跑 v2」是**可表示**的
/// 配置（实测截获，见路线图 §9.1）。枚举把「想要哪个臂」这件事收成一个值，
/// 层内只做**线性尝试**（本级能力门不满足 → 下一级），不再有优先级坑。
///
/// 取值（`serde` 小写串）：`owlv2`(缺省) ·  `fi` ·  `xqa`。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum VerifyArm {
    /// owl v2 伪序列臂（T=depth+1 行各自一条页链；长 ctx 实测最慢但零附加前提）
    #[default]
    #[serde(rename = "owlv2")]
    OwlV2,
    /// FI 断点臂（图内单发 + plan 表窗外刷；**需 `fi_plan_bake`**）
    Fi,
    /// XQA spec-dec 臂（kNHD fp8 池；feature `xqa`）
    Xqa,
}

impl VerifyArm {
    /// 日志/自证行用短名（与 `attn.arm.verify.*` 的标签同字）
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OwlV2 => "owlv2",
            Self::Fi => "fi",
            Self::Xqa => "xqa",
        }
    }

    /// 本臂是否使用 FI（= 图面必须带 FI 四件套槽 + plan 上界）
    pub const fn uses_fi(self) -> bool {
        matches!(self, Self::Fi)
    }
}

/// **decode(T=1)注意力臂**（同律:单值、有序、互斥）。
///
/// 取值：`owlv2`(缺省，= 分页 **owl v2 主核 + LSE 归并**）· `fi`（需 `fi_plan_bake`）· `xqa`。
///
/// ⚠️ 缺省档**曾经叫 `prefill`**（历史日志标签"prefill族"的遗留）—— 那是错名：
/// 该臂跑的是 `owl_paged_attention_v2*` + reduce 的 **decode 形状核**，
/// 与 prefill 族（qo_len=T 单遍）毫无关系。2026-10-21 随单键化一并正名
/// （与 [`VerifyArm::OwlV2`] 同名同义:同一个 v2 分页族）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DecodeArm {
    /// owl v2 分页主核（flash-decoding:partials + LSE 归并；缺省）
    #[default]
    #[serde(rename = "owlv2")]
    OwlV2,
    /// FI 图内臂（session 图分段捕获；**需 `fi_plan_bake`**）
    Fi,
    /// XQA 裸 decode 臂（kNHD fp8 池；feature `xqa`）
    Xqa,
}

impl DecodeArm {
    /// 日志/自证行用短名（与 `attn.arm.decode.*` 的标签同字）
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OwlV2 => "owlv2",
            Self::Fi => "fi",
            Self::Xqa => "xqa",
        }
    }

    /// 本臂是否使用 FI（= session 图必须带 FI 四件套槽 + plan 上界）
    pub const fn uses_fi(self) -> bool {
        matches!(self, Self::Fi)
    }
}

/// **verify 图的行容量上限**(= `depth + 1` 的最大值;**单一产地**)。
///
/// 为什么是 16:DFlash2 NInfer 路线 K=1..15 ⇒ W=K+1 最大 16。
/// 它只约束 verify 图/输入槽/`kv_slots` 的行数；GDN fold 记录是另一个
/// 常量 [`SPEC_FOLD_RECORDS_PER_LAYER`]（6 件/层），不要混用。
/// 这是**结构性**上限 —— `[spec] depth` 超出即拒启(不静默截断;
/// 2026-10-21 前该处是 `depth_raw.min(3/7)` 的硬钳,MTP 因此只能跑 3 步)。
pub const SPEC_VERIFY_ROWS_MAX: usize = 16;

/// **每层 GDN fold 记录件数**（与 verify 行数无关）。**单一产地**：
/// `owl_models::spec::REC_PER_LAYER` 是它的别名。
///
/// 布局（2026-12-15 起 6 件）：[0] = q|k|v **打包行**（行跨距 = 2K+V，
/// `conv_replay3` 按 `xs/xo_*` 直读）、[1] = q_n、[2] = k_n、[3] = v_c、
/// [4] = g、[5] = beta。原先的「conv 三 raw」三件合并成一件，
/// 目的 = verify 图每层省 3 发 `narrow_strided`（30 层 ≈ −90 节点）。
///
/// 历史上它和 `SPEC_VERIFY_ROWS_MAX` 都是 8，被误当同一常量使用；
/// 两者必须解耦，否则会去找不存在的 r{16..31} 输出槽。
pub const SPEC_FOLD_RECORDS_PER_LAYER: usize = 6;

/// **MTP/投机深度的上限**(= 行容量 - 1)
pub const SPEC_DEPTH_MAX: usize = SPEC_VERIFY_ROWS_MAX - 1;

/// **FI plan 表权威档**(`kernel.fi_plan`;2026-10-27 单键化)。
///
/// 原为 `fi_plan_bake` + `fi_plan_restore` 两个布尔,`validate` 强制互反
/// —— 两个键编码同一个二值档位(而且反向可表示成"两个都开"的非法态)。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FiPlanMode {
    /// 图自携 plan:捕获窗内把本 plan 的表烘进图的 memcpy 节点,
    /// `ctx_total` 用 `runtime.max_context_length` 作上界烘死(单序列 ctx 的天然上界)。
    /// 需 `fi_cuda_graph = true`。
    Baked,
    /// **host 为表的唯一权威**(缺省):图不烘表,引擎每次图 launch 前用
    /// `flashinfer_fi_plan_sync` 刷当步精确表。v2 臂 / eager 档 / 降级档走这里。
    #[default]
    HostSync,
}

impl FiPlanMode {
    /// 是否”图自带表”(= 旧 `fi_plan_bake = true` / `fi_plan_restore = false`)
    pub const fn bakes(self) -> bool {
        matches!(self, Self::Baked)
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Baked => "baked",
            Self::HostSync => "host-sync",
        }
    }
}

/// **GDN chunked 六核的中间量精度**（2026-11-30 用户裁决：可配置，不再硬编码）。
///
/// - `bf16`：历史生产档（FLA fork 原始配方；7 位尾数，长递推下 rec 态误差较大）
/// - `f16` ：高精度档（10 位尾数；32k/64k/128k 质量门与速度均优于 bf16）
///
/// 六核 `shared` 实测两档一致 ⇒ 运行期只换 cubin 与 scratch dtype，不改几何。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GdnPrecision {
    #[default]
    Bf16,
    F16,
}

impl GdnPrecision {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
        }
    }
    pub fn is_f16(self) -> bool {
        matches!(self, Self::F16)
    }
}

/// 解释器分派面(models EnvProvider 组装源;**正语义** —— true = 开,
/// env 面的 NO_FUSE 反开关是兼容遗留,不入 toml)
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct KernelCfg {
    /// W2 qkv 融合(缺省真;2026-10-04 k-probe 硬门定谳)
    pub qkv_fuse: bool,
    /// **GGUF 小 n 的 MMVQ 判据**(MiB;`0` = 关 = 一律走复用臂)。
    ///
    /// 语义:「整张量 ≤ 本值(装得进 L2)且 `m ≤ TILE_MT` ⇒ 让 MMVQ 赢」
    /// (MMVQ 按 token 重读权重,但读的是 L2)。缺省 4 MiB(3090 Ti L2 = 6 MiB 留余量)
    /// —— `ssm_alpha/beta`(n=48)每发 34.2 µs → 5.1 µs,verify −2.8 ms/轮。
    #[serde(default = "default_gguf_mmvq_l2_mib")]
    pub gguf_mmvq_l2_mib: usize,
    /// **INT8 verify 四行 pack**(2026-11-23):`true` = 相邻四行 verify
    /// 共享 K/V 页链(一行 CTA 算 4×6 个 q head,K/V 只读一遍);
    /// `false` = 退回两行 pack。仅 `tokens >= 4` 生效。
    #[serde(default)]
    pub int8_verify_pack4: bool,
    /// 诊断二分:强制 naive 回退(paged 数值质量 A/B)。
    /// (原 `prefill_split` 已退役:2026-10-19 审计定谳"主路走 FI,
    ///  split 只在 FI 缺席时上阵";FI 面自 2026-10-13 起恒在 ⇒ 分支不可达。)
    pub force_naive_prefill: bool,
    /// verify(T=depth+1)走的注意力臂 —— **单键、有序、互斥**(2026-10-21)。
    ///
    /// 旧面 = 三个布尔(`verify_v2` / `verify_xqa` / `verify_fi`)叠加，臂由
    /// `attention.rs` **明文顺序**决定 ⇒ 「开了 `verify_fi` 却什么都没变」是可
    /// 表示的真实配置(实测截获:`verify_v2` 缺省 true 抢前，FI 节点登记了但
    /// 永不执行)。现改为**一个枚举**:想要哪个臂就只写哪一个值，不存在
    /// 「两个开关谁先命中」。
    ///
    /// 取值(次序 = 图层尝试序，每级都在**能力门**不满足时显式落下一级):
    /// - `"owlv2"`(缺省)·  `"fi"` · `"xqa"`
    ///
    /// 能力门:FI 需 `fi_plan_bake` 在场(否则拒启);XQA 需 feature `xqa` + kNHD fp8 池(否则落 v2)。
    #[serde(default)]
    pub verify_arm: VerifyArm,
    /// decode(T=1)走的注意力臂 —— 同上，同样**单键**。
    ///
    /// 旧面 = `decode_fi` / `decode_xqa` 两个布尔(同为「谁先命中」语义)。
    /// 取值:`"owlv2"`(缺省，分页 owl v2 主核 + LSE 归并)· `"fi"`(需 `fi_plan_bake`)· `"xqa"`。
    #[serde(default)]
    pub decode_arm: DecodeArm,
    /// **decode 走"单图烘 plan"**(2026-10-18 图档单图 W3):
    /// `true` = ① decode **不进 piecewise**(FI 核留捕获图内);
    /// ② 喂 FI 的 `ctx_total` 用 **`runtime.max_context_length`** 作上界烘死
    /// (单序列 ctx 的天然上界,随档位走 —— 换 max_context_length 不必两处手改)。
    /// `false`(缺省)= 现状(piecewise 断点 + 每步重算精确表)。
    ///
    /// ⚠️ 配套:本键 = `baked` 时 `fi_cuda_graph` 必须 true;
    /// `decode_arm`/`verify_arm` = fi 只在本键 = `baked` 时才能装配。
    #[serde(default)]
    pub fi_plan: FiPlanMode,
    /// **FI plan 走图档瓦**(上游 `enable_cuda_graph=true`):`cta_tile_q` 取最坏情形、
    /// `padded_batch_size = max(2·SM/hkv, tiles)` ⇒ **plan 形状对 ctx 全域恒定**
    /// (2026-10-18 实测:ctx 32→262144 一条直线 `padded=42/cta=16|64/split=1/int_bytes=618|650`)
    /// ⇒ 这是"FI 进捕获图"的结构前提(形状恒定 ⇒ 一张图 + 换表内容即可)。
    /// 关 = eager 瓦(历史行为;形状随 ctx 跳变 16 段)。
    /// 投递:C++ 侧读 `getenv("FI_CUDA_GRAPH")`,故由引擎装配期经
    /// `owl_kernels::family::flashinfer::configure` **唯一**写入(env 与 Rust 原子一次落)。
    #[serde(default)]
    pub fi_cuda_graph: bool,
    /// **prefill-only FP8→F16 影子**(复辟键,原 2026-10-27 退役)。
    ///
    /// 算子级实测(单 3080 / hd=256 / hkv=4 / page32 / ctx=139264):
    /// fp8 KV 的 prefill 注意力 **比 f16 慢 21~26%**(sm86 无 fp8 MMA,kernel 每
    /// 瓦片要把 e4m3 反量化成 half 再算),而 decode(T=1)上 fp8 快 2×。
    /// 影子 = 保留 fp8 主池(容量),prefill 先反量化本层 KV 进 dense f16 staging,
    /// 再走 FI f16 臂。代价:单层 staging,262k ≈ 512 MiB/rank。
    /// **仅 `[store.kv] kv_dtype = "fp8"` 有效**(f16/int8 主池没有可反量化的源)。
    #[serde(default)]
    pub prefill_shadow: bool,
    /// FlashInfer prefill 面
    pub gdn_chunked: bool,
    pub gdn_scalar: bool,
    /// GDN chunked 六核中间量精度（bf16 历史档 / f16 高精度档）
    #[serde(default)]
    pub gdn_precision: GdnPrecision,
    /// GDN decode 融合 D1(缺省真)
    pub gdn_fused_decode: bool,
    /// D1-v2(缺省真;2026-10-04 三重验证后翻)
    pub gdn_fused_decode_v2: bool,
    // ---- GGUF 预填臂(2026-10-21 收编;原 `OWL_GGUF_*` env)----
    //
    // 五个布尔 = **同一族**的臂开关:每次 `gguf_quant_gemm` 按 `m` 与臂集
    // 顺序挑第一条满足门的臂。缺省全开 = 生产行为;关掉某臂 = 回退下一臂
    // (A/B 与「怀疑某臂」时的一键回退)。
    /// 复用臂(tile;`m ≥ 8`)
    pub gguf_tile: bool,
    /// dequant + cuBLAS 臂(`m ≥ 64`)
    pub gguf_cublas: bool,
    /// int8-MMA MMQ 臂(head 版;`m ≥ 64`)
    pub gguf_mmq2: bool,
    /// **同输入组批一发**（2026-12-13 W24）：k/v、gate/up 各两发并一发
    /// （`owl_mmq2_grp2_*_j8`）。
    ///
    /// 2026-12-13 夜**翻默认**：台子逐位门（组批 == 逐张单发）+ 真机文本门
    /// （Paris / 9*43+34 两档输出逐字节相同）+ verify 轮 p50 13.07 → 12.62 ms
    /// （**−2.7~3.4%**，两对背靠背同窗）。关掉 = 一键回退（`--set kernel.gguf_group=false`）。
    pub gguf_group: bool,
    /// 官方 MMQ 臂(`m ≥ 32`)
    pub gguf_mmq: bool,
    /// smem 复用臂(`m ≥ 64`)
    pub gguf_smem: bool,
    pub resolve_trace: bool,
    pub host_argmax: bool,
    pub ts_probe: bool,
    /// **tag 过滤通配符**(诊断/兜底;`true` = `*`,全部放行)。
    /// 生产缺省 false;配置派生 `TagFilter` 仍按 W4A16/GGUF/KV/feature 过滤。
    pub tag_wildcard: bool,
}

/// 性能框架分级(映射到 `owl_shared::metrics::level`;见
/// docs/arch/perf-framework.md §一)。`off` = 零成本基线对照臂。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PerfLevel {
    Off,
    Counters,
    #[default]
    Host,
    Gpu,
}

impl PerfLevel {
    pub fn to_u8(self) -> u8 {
        match self {
            Self::Off => 0,
            Self::Counters => 1,
            Self::Host => 2,
            Self::Gpu => 3,
        }
    }
}

/// 日志级别(映射到 `owl_shared::log::Level`;`off` = 静音)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LogLevel {
    Off,
    Error,
    #[default]
    Warn,
    Info,
    Debug,
    Trace,
}

impl LogLevel {
    pub fn to_u8(self) -> u8 {
        match self {
            Self::Off => crate::log::LVL_OFF,
            Self::Error => crate::log::LVL_ERROR,
            Self::Warn => crate::log::LVL_WARN,
            Self::Info => crate::log::LVL_INFO,
            Self::Debug => crate::log::LVL_DEBUG,
            Self::Trace => crate::log::LVL_TRACE,
        }
    }
}

/// 日志面(logger 框架;模块头见 `crates/shared/src/log.rs`)
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LogCfg {
    /// 级别阈值(off/error/warn/info/debug/trace;**缺省 warn**)
    pub level: LogLevel,
    /// tag 前缀白名单(空 = 全放行)
    pub tags_allow: Vec<String>,
    /// tag 前缀黑名单(优先于白名单)
    pub tags_deny: Vec<String>,
    /// tee 落盘路径(None = 仅 stderr)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<std::path::PathBuf>,
    /// 单文件上限 MiB(0 = 不 rotation)
    pub max_mb: u64,
    /// rotation 保留份数
    pub keep: usize,
    /// 前置 `2026-10-14T00:12:33.123Z ` 时间戳
    pub timestamp: bool,
}

/// serde 缺省 = true(布尔配置项的显式缺省;避免 `#[serde(default)]` 落到 false)
/// **图片 leave-gap 的位置预留**（`max_context_length` 的倍数；引擎定值，不是配置项）。
///
/// 语义：可用上下文仍是 `max_context_length`（token 预算不变），但 rope 表按
/// `max_context_length + 0.5·max_context_length` 建 —— 多出来的位置**只允许被 image leave-gap 消费**
/// （正常会话 pos_hi = n_tokens ≤ max_context_length，进不了这一段）。
/// 262144 档 ⇒ 预留 131072 位置（≈65 张 2k 截图）；用尽即触发一次位置压实。
pub const GAP_RESERVE_FACTOR: f64 = 0.5;

/// **自动选卡的空闲占比阈值**（引擎定值）：候选卡 `free/total` 低于它 ⇒
/// auto-pick 跳过（避让非 owl 进程/未持锁实例）；显式 spec 命中且全被跳 ⇒ 响亮拒启。
pub const GPU_MIN_FREE_RATIO: f64 = 0.9;

fn default_true() -> bool {
    true
}

/// 诊断探针族(boot 一次解析,热路径零 env)
///
/// ⚠️ 非 `Copy`(2026-10-21):`gdn_touch`/`gdn_zero_scratch` 是名单串,
/// 收编 env 后必须持有 `String`。
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ProbesCfg {
    pub step_profile: bool,
    /// **MoE 换页审计**（`[probes] moe_audit`；2026-12-11）：turn 末把每层的
    /// miss 计数 + 路由热度直方图 + **换页事件环**（内核已写在 host-mapped
    /// `stat` 块里，零 D2H）与 store 的专家账（显存/host 各多少）一起打：
    /// 摘要 + 判定一行、最热专家一行、最近 3 条换页轨迹。用于审计
    /// "换页是否合理 / 顶掉的是否比来者更热 / 账与设备态是否自洽"。
    ///
    /// 只读、零副作用；关掉 = 不打这几行。**不是**决策路径。
    /// 需同时编 `moe-audit` feature（编辑期红旗，不编则整段代码不存在）。
    pub moe_audit: bool,
    /// **turn 末专家缓存诊断**（`[probes] expert_cache_diag`；2026-12-22）：
    /// turn 收口时扫描各层 host-mapped 路由直方图并打印命中/覆盖/放置缺口。
    /// 纯诊断，生产默认关（实测每 turn ~1.04ms）；需要看命中诊断时显式开。
    #[serde(default)]
    pub expert_cache_diag: bool,
    /// 性能分级(off/counters/host/gpu;缺省 host = 历史行为)
    pub perf_level: PerfLevel,
    pub gdn_dump: bool,
    pub debug: bool,
    pub trace_gate: bool,
    pub dflash_probe: bool,
    /// **草稿逐位追踪**（2026-11-17）：只打印**已经在关键路径上读回**的
    /// draft/accept 账（`exec/draft.rs` 收割面 + `exec/spec.rs` 接受账），
    /// **不新增 dtoh/sync** ⇒ TP2 档可用（`dflash_probe` 的 prefill 读探针仍禁）。
    #[serde(default)]
    pub draft_trace: bool,
    /// **DFlash2 选择器 walk 策略**（AL 消融量具，不是生产调参面）。
    /// `conditional` = 设备核原律；其余值在收割面 host 重走格。只服务 DFlash2。
    pub dflash_walk: DflashWalk,
    pub raw_completion: bool,
    /// **[标定] 草稿 q 的 dump 路径**（空 = 关；`[probes] q_dump`）。
    /// 每轮一行 JSONL：raw 行（已乘 α）/ 候选 id / 目标 p（top-32）。
    /// 这是离线拟合 q 的唯一事实源，不属于生产调参面；只服务 DFlash2。
    pub q_dump: String,
    /// **[诊断] 逐步 logits top-K 落盘**（JSONL；空 = 关；`[probes] logit_dump`）。
    ///
    /// 每行 = `{phase,turn,step,pos,k,top:[[id,val],…]}`（值降序，top-32），
    /// 覆盖 **prefill 末行（首 token）** 与 **每个 decode 步**。
    /// 为何不用 `[probes] debug` 的 `logits-dump`：那个只有 piece 文本 +
    /// 2 位小数，同形 piece 撞车、0.1 量级差异被抹平 ⇒ 跨实现对拍
    /// 只能看不能算（见 `devlog/kernels/swa-decode-分区重叠-立案与修复.md`）。
    /// ⚠️ 每步多一次全表 D2H（vocab×4B）+ 落盘；只作诊断，生产恒空。
    #[serde(default)]
    pub logit_dump: String,
    /// 渲染后 prompt 落盘(/tmp/owl-prompt-*.txt;诊断面 —— 原
    /// OWL_PROMPT_DUMP env,2026-10-15 随 env 退出配置链收编)
    #[serde(default)]
    pub prompt_dump: bool,
    /// **层间 prefill bisect**(诊断,非生产):在含全局 token 520 的
    /// **非末块**上用 `Model::last_hidden_taps` 单遍求值,回读
    /// `l0..l4/l7/l15/l31/l47/l63` 的该行 checksum。
    /// ⚠️ 探针自身会额外 alloc/dtoh;其 dtoh 会顺带同步设备,曾因此
    /// 把 1k 质量门「治好」(真实修复是末块前 sync,见 2026-11-04 交接)。
    /// 只用于层间定位,不能当生产路径或质量门。
    #[serde(default)]
    pub prefill_bisect: bool,
    // ---- 2026-10-21 env 收编 ----
    /// 解释器活性收尾归因打印(原 `OWL_LIVE_DIAG`;`models::eval` 消费)
    #[serde(default)]
    pub live_diag: bool,
    // 2026-10-27 配置面剪枝:原 24 个"纯打印/一次性排障"旗标已退役
    // (prefill_cksum / fact_probe / view_hash_block / propose_eager /
    //  dflash_eager / dflash_noencode / dflash_dumb / gdn_dump_all /
    //  pf_bisect / pf_stages / pf_fin_check / pf_taps / gdn_dbg / pf_fence /
    //  recon_dbg / vram_dbg / idx_dbg / cov_dump / store_hook_dbg / l3_audit /
    //  gdn_diag / gdn_touch / gdn_zero_scratch / gdn_fresh_scratch)。
    // 对应调查均已结案;排障改走 `[log] level` + tag 面,不再逐项留开关。
    /// **单步/粘滞调试门**(2026-10-14;见 `crate::stepgate` 模块头):
    /// 解释器检查点的运行期档位。⚠️ 需以 `--features stepgate` 构建才生效;
    /// 未编入时入口会**可见地告警**(不静默失效)。
    pub step_gate: crate::stepgate::StepMode,
    /// **KV 页字节差分落点**(`<pos>` = 在该 decode 步前后各 d2h 一页,一次;
    /// 写者足迹取证面)—— 原 `OWL_KV_DUMP` env(同上收编)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_dump_at: Option<usize>,
    /// 粘滞档每检查点睡眠毫秒(缺省 50)
    #[serde(default = "default_step_gate_ms")]
    pub step_gate_ms: u64,
    /// **亚毫秒档**(µs;>0 时覆盖 `step_gate_ms`,粘滞等待走自旋)
    #[serde(default)]
    pub step_gate_us: u64,
    /// 每 N 个检查点停一次(缺省 1 = 每点都停)
    #[serde(default = "default_step_gate_every")]
    pub step_gate_every: u64,
    /// **强制 eager fold**（M2 fold 路径恒等门用；生产恒 false）。
    /// `true` = 绕开 fold 图，用 `fold_tree` 的 ops 树逐根重放（慢 ~10×）。
    #[serde(default)]
    pub force_eager_fold: bool,
    /// **强制 eager MTP 草稿步**（越界归因用；生产恒 false）。
    ///
    /// `true` = `plan_builtin_mtp_step` 不捕图（boot 期响亮说明）⇒ 草稿步走
    /// `builtin_mtp_steps` eager 路。用途：图内越界在 CUDA graph 里没有核名/行号，
    /// 降成 eager 后每个核都是**具名发射**（配 `CUDA_LAUNCH_BLOCKING=1` +
    /// `[cuda] trace_ring` 即可点名现场）。数值语义不变（同一套算子声明）。
    #[serde(default)]
    pub force_eager_mtp_step: bool,
    /// **M2 合批竞态二分**：三键各自只加 dtoh/sync，不改变计算语义；生产恒 false。
    /// - `m2_diag_verify`：批 verify 图后读两 rank `hid`（TP2 一致性）
    /// - `m2_diag_stage`：`stage_batch_turn` 后读 peer `r0` + 本 rank staged `tap0`/`r0`
    /// - `m2_diag_rows`：批图原始输出全量读（logits/tap0..4/hid/r0..r7）
    #[serde(default)]
    pub m2_diag_verify: bool,
    #[serde(default)]
    pub m2_diag_stage: bool,
    #[serde(default)]
    pub m2_diag_rows: bool,
    /// **MTP 草稿链 KV 的逐位指纹**（2026-12-15；`[probes] mtp_chain_hash`）。
    ///
    /// 每个 prefill chunk 末尾把**草稿 KV 池叶**（k/v 两片）D2H 一遍并打印
    /// `[mtp-chain-hash]`（FNV-1a 64，k/v 各一枚）。用途 = **链 KV 逐位门**：
    /// catch-up 的等价性（例如 KV-only 前向）只能用它判，不能靠 AL/端到端 hash
    /// 反推（AL 是彩票，端到端 hash 会把草稿噪声当数值变化）。
    /// 代价 = 每 chunk 一次 O(池) 回读（fp8 池 ≈33 MiB @32k ctx）；生产恒 false。
    #[serde(default)]
    pub mtp_chain_hash: bool,
    /// **MTP 图步「种子拷贝前探针」**（2026-12-15；`[probes] mtp_step_peek`）。
    ///
    /// 每次 `builtin_mtp_graph_step` 在 D2D 拷种子**之前**同步读源块头 4B 并打印
    /// `[mtp-step] ... dtoh=ok|err`。判据分叉（视频越界案必需，二者错因完全不同）：
    /// - 读**失败** ⇒ 前面的核已把流打傻（粘性错误），这次拷贝只是「票据」；
    /// - 读**成功** ⇒ 本次拷贝自己踩空（源/目标块的 VA 真有坏页）。
    ///   ⚠️ 每步多一次 D2H **+ 同步**（会改变时序 ⇒ 可能遮住竞态）；生产恒 false。
    #[serde(default)]
    pub mtp_step_peek: bool,
    /// **深度阶梯的判定轨迹**（`[probes] ladder_trace`；只读 host 账，零 dtoh/sync）。
    ///
    /// 每轮一行 `[spec-ladder]`，把 `depth_ladder_step` 的**全部输入**与结论打出来：
    /// 本轮 active depth / m / 窗口轮数·token·饱和轮 / 窗口 AL / 两条滞回计数 /
    /// 本步动作（Hold/Moved）。用途 = 分清"没接通"（零行）与"接错机制"
    /// （有行但状态不随语料变、升档永不触发）。生产恒 false。
    #[serde(default)]
    pub ladder_trace: bool,
    /// **逐层 FNV 定位面**（原 `OWL_DIAG_LAYER_FNV` env，2026-12-18 clean-code 轮收编）。
    ///
    /// 一步结束后一次性回读：每 QSA 层全链 K 页 FNV + 每 GDN 层 conv_v/rec 行 FNV，
    /// 另落块表/池原文到 `probe_dump` 根下的 `kdbg/`（跨进程对拍 ⇒ 首个分歧层）。
    /// 代价 = 每步 O(层×页) dtoh（**非掩蔽**：只在步末，不是每 launch）⇒ 生产恒 false。
    #[serde(default)]
    pub layer_fnv: bool,
}

fn default_step_gate_ms() -> u64 {
    50
}

fn default_step_gate_every() -> u64 {
    1
}

/// CUDA 设备面(诊断旗标 + 图实例化位面 + slab 定档 + nvrtc 工具链)
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CudaCfg {
    /// **图捕获总闸**(取代旧 `[graph] no_graph`,2026-10-21 取正语义):
    /// `false` = eager 直发(连 decode/verify/fold/propose 族一起关)。
    #[serde(default = "default_true")]
    pub graph: bool,
    pub srv_timing: bool,
    pub cap_prof: bool,
    pub launch_sync: bool,
    /// **同步点分解掩码**(诊断 A/B,2026-10-15):`launch_sync` 是「全部同步点」
    /// 的合称,不是单一变量 —— 要做归因必须逐点开关。位定义见 [`sync_bit`];
    /// 0(缺省)= 生产语义。`launch_sync = true` 时本字段被覆盖为 [`sync_bit::ALL`]。
    #[serde(default)]
    pub sync_mask: u32,
    pub launch_time: bool,
    pub d2h_prof: bool,
    pub gpu_prof: bool,
    pub free_legacy: bool,
    pub graph_flags: GraphInstantiateFlags,
    /// 捕获 slab 固定档 MiB(None = warmup 计量定量)。
    /// `Some(0)` = 全局 64MiB 兜底档；**DFlash2 select 图例外**（4MiB/图，
    /// 见 `plan_dflash_select`；2026-12-01 P1）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capture_slab_mb: Option<usize>,
    /// **发射参数数值审计**（诊断面，缺省 false）。
    ///
    /// 每次发射前对**实参做两道数值检查**（只告警、不拒绝；按 (核,实参位) 去重）：
    /// - `BlockSlice`：`byte_offset + elems·size ≤ 该块账长`（越块即点名）；
    /// - `U64`：值 ≥ 1 GiB ⇒ 很可能是"把地址/偏移当标量传"（过大量级）。
    ///   动机 = 2026-12-15 越界案：死亡地址 `0xc9de10000` 越出所有活块 8 GiB，
    ///   而 host 只把 id 与标量交给核 —— 标量面此前**完全没有数值审计**。
    #[serde(default)]
    pub arg_audit: bool,
    /// **默认池回收开关**（`cuMemPoolTrimTo(0)`；缺省 true）。
    ///
    /// turn 收尾 / 压力旁路 / 空转期各清一次"已 free 的池页"。`false` = 一次都不 trim
    /// （显存多占不还 OS）。诊断档：2026-12-16 越界案的唯一幸存嫌疑是
    /// 「trim 与在飞异步命令/图内 MEM_ALLOC 交织」⇒ 关掉它做单变量 A/B。
    #[serde(default = "default_true")]
    pub pool_trim: bool,
    /// **发射账容量**(0 = 关;>0 ⇒ server 记最近 N 条命令,含流/核名/块地址)。
    /// 查询:`GET /debug/launches[/<n>[/<kind>]]`;见 cuda::trace 模块头。
    #[serde(default)]
    pub trace_ring: usize,
    // nvrtc_include(2026-10-13 退役):NVRTC 编译路径已删 —— 设备码一律
    // 构建期 cubin 资产(源哈希查表),include 路径是构建期 `nvcc` 的事。
    // 键已从配置面移除(不许留死键,`deny_unknown_fields` 会让旧档拒启 →
    // 显式暴露"该档还在用已退役旋钮")。
}

impl Default for CudaCfg {
    /// 手写(derive 会把 `graph` 落成 false):`cuda.graph` 缺省 **true**,
    /// 与 `#[serde(default = "default_true")]` 同值 —— `OwlConfig::default()`
    /// 同时是"完整档 schema",两个缺省必须一致。
    fn default() -> Self {
        Self {
            graph: true,
            srv_timing: false,
            cap_prof: false,
            launch_sync: false,
            sync_mask: 0,
            launch_time: false,
            d2h_prof: false,
            gpu_prof: false,
            free_legacy: false,
            graph_flags: GraphInstantiateFlags::default(),
            // Some(0) = 固定档语义：graph_begin 走 64MiB 兜底，避免动态定尺
            // 在 DFlash2 propose 图上少算（旧 full.toml 的 capture_slab_mb = 0 同义）。
            capture_slab_mb: Some(0),
            arg_audit: false,
            pool_trim: true,
            trace_ring: 0,
        }
    }
}

/// 同步点分解掩码的位定义(`cuda.sync_mask`;诊断 A/B 用)。
///
/// 6 处同步点分两类:**跨流 IO 序**(HTOD/DTOH/FENCE —— 拷贝流与 COMPUTE 之间的
/// 内存可见性)与 **host 领先**(LAUNCH/GRAPH/ALLOC —— host 是否等设备追上)。
/// `launch_sync = true` 曾把两类一起钉死 ⇒ "能治好" 但归因不明;分开才能指认
/// 是哪一对跨流/哪一处领先在竞速。
pub mod sync_bit {
    /// `try_htod`:H2D DMA 后 `sync` H2D 流(host 等上传真落定)
    pub const HTOD: u32 = 1 << 0;
    /// `dtoh`:退回整流 `COMPUTE.synchronize()`(旧语义;否则 = 事件定向等待)
    pub const DTOH: u32 = 1 << 1;
    /// 块回收栅栏:任一 Owned 块 ⇒ H2D + D2H 都等(旧语义;否则 = 按块定向)
    pub const FENCE: u32 = 1 << 2;
    /// 逐 eager launch 后 `COMPUTE.synchronize()`
    pub const LAUNCH: u32 = 1 << 3;
    /// 图回放后 `COMPUTE.synchronize()`
    pub const GRAPH: u32 = 1 << 4;
    /// alloc/memset 后 `COMPUTE.synchronize()`
    pub const ALLOC: u32 = 1 << 5;
    /// **家族 runtime scratch 上传·实验位**(A13,2026-10-15):拷贝前先排空
    /// COMPUTE(让流序分配落定)。定谳时用过;现生产缺省已修为同流 async。
    pub const SCRATCH_SYNC_UP: u32 = 1 << 6;
    /// **家族 runtime scratch 上传·回退位**:**复现 A13** —— `DeviceRes::upload`
    /// 非捕获分支退回 "NULL 流同步拷贝"(2026-10-09 试刀行为)。
    /// ⚠️ 置位 = 故意把写序抹掉(写进尚未落定的异步分配 ⇒ 静默丢写),
    /// 仅供 A/B 与仪器验证;生产不得置位。
    pub const SCRATCH_UP_LEGACY: u32 = 1 << 7;
    /// `launch_sync` 的全部六点(仍不含 scratch 上传位 —— 它们在语义上不是"多一道同步")
    pub const ALL: u32 = HTOD | DTOH | FENCE | LAUNCH | GRAPH | ALLOC;
}

/// 服务面(HTTP 监听 + 模板/工具链;2026-10-21 由 `[server]`+`[agent]` 合并)
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ServerCfg {
    /// HTTP 监听地址(原 `[runtime] bind`)
    pub bind: String,
    /// **原始请求 JSON 落盘目录**(空 = 关;每请求一份 body,供前端联调
    /// 精确复现。含业务数据/图片 data URL,开启前确认隐私与磁盘容量)。
    pub request_dump_dir: String,
    /// 模板路径覆盖:None/空 = 模型快照 `<model.path>/chat_template.jinja`;
    /// 相对路径 = 相对模型目录。**不动快照**换模板的运维抓手。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub template_path: Option<String>,
    /// **chat 模板变量文件**（`chat_template.toml`；空 = 自动找
    /// `<model.dir>/chat_template.toml`；相对路径 = 相对模型目录）。
    ///
    /// 2026-11-16 用户裁决：**模板变量不属于引擎配置**。`tool_call_format` /
    /// `auto_disable_thinking_with_tools` / `reasoning_effort` 这些 jinja 变量
    /// 全部搬进这个独立文件（扁平表，一个键 = 一个模板变量）；引擎配置里只留
    /// 这个**文件路径**。
    #[serde(default)]
    pub template_vars: String,
}

impl Default for ServerCfg {
    fn default() -> Self {
        Self {
            bind: "127.0.0.1:8135".into(),
            request_dump_dir: String::new(),
            template_path: None,
            template_vars: String::new(),
        }
    }
}

// ============================================================================
// §3 总对象
// ============================================================================

/// 全量配置对象(loader 唯一产物;进程内冻结,只读下传)
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OwlConfig {
    pub runtime: RuntimeCfg,
    pub model: ModelCfg,
    /// 视觉面(见 [`VisionCfg`])
    pub vision: VisionCfg,
    pub store: StoreCfg,
    pub kvmem: KvmemCfg,
    pub spec: SpecCfg,
    pub sampling: SamplingCfg,
    pub load: LoadCfg,
    pub kernel: KernelCfg,
    pub parallel: ParallelCfg,
    /// 诊断探针：全默认时不进入公开 schema / `full.toml`；高级用户仍可 `--set`。
    pub probes: ProbesCfg,
    /// CUDA 诊断/调优：全默认时不进入公开 schema / `full.toml`；`graph` 缺省即生产值。
    pub cuda: CudaCfg,
    pub server: ServerCfg,
    pub log: LogCfg,
}

impl RuntimeCfg {
    /// **gap 预留的 token 数**（0 = 关）。
    ///
    /// `GAP_RESERVE_FACTOR = 0.5` ⇒ `max_context_length / 2`。只影响 rope 表长与位置压实
    /// 触发点，**不改** token 预算（`max_context_length`）。
    ///
    /// 2026-11-16：倍数不是配置项（引擎定值），operator 没有信息量去改它。
    pub fn gap_reserve_tokens(&self) -> usize {
        (self.max_context_length as f64 * GAP_RESERVE_FACTOR).round() as usize
    }

    /// **rope 表的位置容量** = 可用上下文 + gap 预留。
    ///
    /// 正常会话永远到不了 `(max_context_length, pos_cap]`（pos_hi = n_tokens ≤ max_context_length）；
    /// 这一段专属 leave-gap。核里对 pos 无边界检查 ⇒ 超限必须在引擎侧挡/压实。
    pub fn rope_pos_cap(&self) -> usize {
        self.max_context_length
            .saturating_add(self.gap_reserve_tokens())
    }
}

impl Default for RuntimeCfg {
    fn default() -> Self {
        Self {
            max_generation_length: 32768,
            max_context_length: 4096,
            prefill_chunk: 512,
            max_batch: 1,
            max_concurrency: 1,
            admission_on_full: default_admission_on_full(),
            ttft_on_expire: TtftOnExpire::default(),
            test_device: None,
        }
    }
}

impl Default for KvmemCfg {
    /// 缺省全关 = "高显存档直接关掉它"(功能只在池 < ctx 的档位有意义)。
    /// `recall_every = 1` = 每个边界都完整召回(旧行为;逐位可回退)。
    fn default() -> Self {
        Self {
            select_decode: false,
            select_partial: false,
            prefill_window_tokens: 0,
            prefill_window_sink_tokens: 8192,
            prefill_view: PrefillViewMode::default(),
            prefill_select: PrefillSelectMode::default(),
            index: false,
            index_gpu: true,
            // 2240 tok = 70 页 × 32 tok = 保底 6 + 召回 64 块(与旧 `select_blocks=64` 等值)
            workspace_per_req: 2240,
            // 0 = verify 与 decode 同视图(旧行为,逐位不变)
            verify_view_tokens: 0,
            gqa_aggregation: GqaAggregationCfg::Max,
            query_replay: false,
            select_sink: 2,
            select_recent: 4,
            select_stratified: 0,
            select_sink_tokens: 0,
            select_recent_tokens: 0,
            select_query_tokens: 64,
            score_mode: ScoreModeCfg::default(),
            select_graph_alpha: 0.0,
            recall_every: 1,
            coverage_probe: false,
            analyze_at_ctx: 0,
            coverage_scheme_probe: false,
            coverage_scheme_min_ctx: 0,
            coverage_analyze_every: 0,
            evict_policy: EvictPolicyCfg::Lru,
            bulk_drop_when_tier_full: false,
            dense_floor_mib: None,
            pool_overcommit: false,
        }
    }
}

impl Default for SpecCfg {
    fn default() -> Self {
        Self {
            tp_draft: false,
            depth: 0,
            draft: SpecDraft::Auto,
            draft_path: None,
            dumb: false,
            draft_window: 0,
            draft_ring_output_reserve: 2048,
            lookup: false,
            lookup_nmin: 6,
            lookup_nmax: 12,
            lookup_nstrong: 6,
            lookup_agree: 0,
            lookup_skip_propose: false,
            lookup_widen_min: 0,
            mtp_window: 0,
            mtp_sink: 64,
            mtp_window_min_ctx: 0,
            mtp_ring: false,
            mtp_chain_reuse: true,
            mtp_draft_vocab: MtpDraftVocab::Auto,
            mtp_head_rows: 0,
            mtp_dense_quant: MtpDenseQuant::F16,
            adaptive_depth: false,
            depth_min: 3,
            depth_max: 0,
            depth_switch_ctx: 49152,
            adaptive_min_tpr: 3.0,
        }
    }
}

impl Default for KernelCfg {
    /// 分派缺省:三大融合生产默认开(2026-10-04 k-probe/金标/步时定谳)
    fn default() -> Self {
        Self {
            qkv_fuse: true,
            int8_verify_pack4: true,
            gguf_mmvq_l2_mib: default_gguf_mmvq_l2_mib(),
            force_naive_prefill: false,
            verify_arm: VerifyArm::OwlV2,
            decode_arm: DecodeArm::OwlV2,
            // piecewise 段驱动件:**缺省关**(2026-10-15 立项;A/B 先证机制
            // 零回归,定谱后再翻默认 —— 同 verify_xqa 的翻法)
            fi_plan: FiPlanMode::HostSync,
            // FI plan 图档瓦(2026-10-18 图档单图立案):**缺省关** —— 图档单图的
            // 其余件(W2 关自携 / W3 单图)未落地前开它只是换瓦片口径,不产生图。
            fi_cuda_graph: false,
            prefill_shadow: false,
            // 2026-10-20:**定谳后翻默认**(FLA 五核,生产 spec-dflash 长期在跑;
            // 形状/T 门不满足时层内自动回落 varlen,无行为风险)
            gdn_chunked: true,
            gdn_scalar: false,
            gdn_precision: GdnPrecision::Bf16,
            gdn_fused_decode: true,
            gdn_fused_decode_v2: true,
            // GGUF 预填臂:缺省全开(生产行为;关掉 = 回退下一臂)
            gguf_tile: true,
            gguf_cublas: true,
            gguf_mmq2: true,
            gguf_group: true,
            gguf_mmq: true,
            gguf_smem: true,
            tag_wildcard: false,
            resolve_trace: false,
            host_argmax: false,
            ts_probe: false,
        }
    }
}

impl Default for SamplingCfg {
    fn default() -> Self {
        Self {
            mode: SamplerMode::default(),
            temp: 1.0,
            topk: 20,
            topp: 0.95,
            rep_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            non_thinking: None,
        }
    }
}

// ============================================================================
// §5 统一 loader(Default → 基准文件 → 覆盖文件;两文件均可 `extends` 继承链;
// deny_unknown 在最终反序列化生效)
// ============================================================================

/// TOML Value 深合并(覆盖层写回基座;表递归,标量/数组整体覆盖)
pub(crate) fn merge(base: &mut toml::Value, over: toml::Value) {
    match (base, over) {
        (toml::Value::Table(b), toml::Value::Table(o)) => {
            for (k, v) in o {
                match b.get_mut(&k) {
                    Some(bv) if bv.is_table() && v.is_table() => merge(bv, v),
                    _ => {
                        b.insert(k, v);
                    }
                }
            }
        }
        (b, o) => *b = o,
    }
}

/// 把一层 TOML 的**叶子路径**记进来源表(表递归;标量/数组整体记)。
///
/// 只记显式写过的键 —— 派生键由 [`resolve::apply`] 补记,缺省键 = `Default`。
fn record_origins(v: &toml::Value, prefix: &str, origin: &Origin, out: &mut Origins) {
    match v {
        toml::Value::Table(t) => {
            for (k, v) in t {
                let path = if prefix.is_empty() {
                    k.clone()
                } else {
                    format!("{prefix}.{k}")
                };
                record_origins(v, &path, origin, out);
            }
        }
        _ => {
            out.insert(prefix.to_string(), origin.clone());
        }
    }
}

/// **退役键迁移门**(2026-10-17):键**改名**不是“静默忽略”,而是响亮拒绝 +
/// 当面指明新键。`deny_unknown_fields` 本就会拒(unknown field),这里追加的
/// 是**可操作**的那一半(点名新键 + 值域)—— 使用者不必去翻旧分支。
///
/// 新增退役键 = 在表里加一行(`旧写法 → 新写法`)。
/// **全字段显式校验**(配置档):把 `Default` 序列化出来的**全键表**当作 schema,
/// 逐层比对文件里是否**每一个键都在场**;缺一个都拒启(列出全量,一次改完)。
///
/// 例外(自然豁免):`Option::None` 与 `skip_serializing_if` 的字段不出现在
/// schema 里,因此**不要求**写(例如 `runtime.device.*` 三件互斥)。
fn check_explicit_complete(file_v: &toml::Value, path: &Path) -> Result<(), String> {
    let schema = toml::Value::try_from(OwlConfig::default())
        .map_err(|e| format!("内部:schema 序列化失败 {e}"))?;
    let mut missing: Vec<String> = Vec::new();
    let mut extra: Vec<String> = Vec::new();
    collect_missing(&schema, file_v, "", &mut missing);
    collect_extra(&schema, file_v, "", &mut extra);
    if missing.is_empty() && extra.is_empty() {
        return Ok(());
    }
    missing.sort();
    extra.sort();
    let mut msg = format!(
        "配置档 `{}` 与 full schema 不精确匹配(缺 {} / 多 {}；缺省不再隐式兜底 ⇒ 拒启):",
        path.display(),
        missing.len(),
        extra.len()
    );
    if !missing.is_empty() {
        msg.push_str("\n缺:\n  ");
        msg.push_str(&missing.join("\n  "));
    }
    if !extra.is_empty() {
        msg.push_str("\n多:\n  ");
        msg.push_str(&extra.join("\n  "));
    }
    msg.push_str("\n生成完整档的最快方式:\n  server -p <旧档> --print-config > <新档>.toml");
    Err(msg)
}

/// 递归比对:schema 有的键,文件里必须有。
fn collect_missing(schema: &toml::Value, got: &toml::Value, prefix: &str, out: &mut Vec<String>) {
    let toml::Value::Table(st) = schema else {
        return;
    };
    for (k, sv) in st {
        let path = if prefix.is_empty() {
            k.clone()
        } else {
            format!("{prefix}.{k}")
        };
        match got.get(k) {
            None => out.push(path),
            Some(gv) => {
                if let toml::Value::Table(_) = sv {
                    // 表:只在文件也给了表时递归(标量覆盖整表 = 结构错误,交给反序列化)
                    if let toml::Value::Table(_) = gv {
                        collect_missing(sv, gv, &path, out);
                    }
                }
            }
        }
    }
}

/// `Option` 字段的 NULL 值无法在 TOML 里表达；这些键允许在 full 中显式给出，
/// 也允许缺省（其余键必须精确匹配）。
const OPTIONAL_SCHEMA_KEYS: &[&str] = &[
    "kvmem.dense_floor_mib",
    "model.name",
    "model.path",
    "server.template_path",
    "sampling.non_thinking",
    "spec.draft_path",
    "vision.path",
    // `Option<usize>` + skip_serializing_if = None ⇒ 不在 schema 里，
    // 但 Paged Experts 档必须显式给（`[store.moe] enabled = true` 时）。
    "store.moe.device_slots",
    "store.moe.residency",
];

/// 递归比对:文件里有、schema 没有的键 = 多配（Option 键豁免）。
fn collect_extra(schema: &toml::Value, got: &toml::Value, prefix: &str, out: &mut Vec<String>) {
    let toml::Value::Table(gt) = got else {
        return;
    };
    let schema_table = match schema {
        toml::Value::Table(st) => Some(st),
        _ => None,
    };
    for (k, gv) in gt {
        let path = if prefix.is_empty() {
            k.clone()
        } else {
            format!("{prefix}.{k}")
        };
        if OPTIONAL_SCHEMA_KEYS.contains(&path.as_str()) {
            continue;
        }
        let Some(st) = schema_table else {
            out.push(path);
            continue;
        };
        match st.get(k) {
            None => out.push(path),
            Some(sv) => {
                if let (toml::Value::Table(_), toml::Value::Table(_)) = (sv, gv) {
                    collect_extra(sv, gv, &path, out);
                }
            }
        }
    }
}

fn reject_retired_keys(v: &toml::Value) -> Result<(), String> {
    if v.get("flavor").is_some() {
        return Err(
            "顶层 `flavor` 已移除:配置档统一走 `profiles/`;继承请写 `extends = \"相对路径.toml\"`,用户启动用 `-p <profile_path>`"
                .to_string(),
        );
    }
    // **`[store]` → `[store]` 段级改名**（2026-11-16 用户裁决）：段名+嵌套一起变，
    // 逐键报太吵 —— 一处点名三个去向（可行动 > 完整）。
    if v.get("pool").is_some() {
        return Err(
            "`[store]` 已改名为 `[store]`（2026-11-16）：基础键（prefix_cache / host_* / \
             disk_* / vram_* / no_reclaim）留在 `[store]`；\
             `kv_dtype` → `[store.kv]`；`gdn_slots` 与 `snap_*` → `[store.gdn]`。\
             迁移：`server -p <旧档> --print-config > <新档>.toml`"
                .to_string(),
        );
    }
    /// (module, 退役键, 迁移指引)
    const RETIRED: &[(&str, &str, &str)] = &[
        (
            "store",
            "vram_target",
            "已更名(2026-11-13): 改用 `[store] vram_budget`(0..1 占比,语义不变);绝对上限不再单设键",
        ),
        (
            "model",
            "w4a8",
            "W4A8 档位已从 bool 升格为量化方案枚举 —— 改用 `[model] quant = \"w4a8\"`(值域:\"w4a16\"|\"w4a8\";缺省 \"w4a16\")",
        ),
        (
            "kernel",
            "allowed_ops",
            "算子白名单已退役(2026-10-20):准入由 `model.kind/quant/head_quant`、`store.kv.kv_dtype`、`spec.depth`、`vision.enabled`、`runtime.tp_ordinals` 自动派生 tag filter;删掉本键。诊断需要全放行时用 `tag_wildcard = true`",
        ),
        (
            "kernel",
            "verify_piecewise",
            "piecewise(分段捕获 + 断点)已整体退役(2026-10-18 W5):FI 核恒留捕获图内、表由 `fi_plan_sync` 窗外刷 —— 删掉该键",
        ),
        (
            "kernel",
            "break_at_out",
            "断点面随 piecewise 退役(W5):该诊断键无数据源 —— 删掉该键",
        ),
        (
            "kernel",
            "fi_plan_bake_verify",
            "verify 恒随 `fi_plan_bake` 走单图(W4 转正 + W5) —— 删掉该键",
        ),
        (
            "probes",
            "fi_bucket",
            "FI plan 桶化随宿主标量槽退役(W5;表恒按当轮精确 ctx 刷) —— 删掉该键",
        ),
        (
            "probes",
            "pw_dump_tok",
            "piecewise 断点面已退役(W5):该 dump 无数据源 —— 删掉该键",
        ),
        // ---- 2026-10-27 配置面剪枝(死开关 / 死枚举值 / 一次性探针)----
        (
            "model",
            "awq27b_dir",
            "已退役(2026-10-27):零读取的早期 E2E 门控 —— 删掉该键",
        ),
        (
            "runtime",
            "server_url",
            "已退役(2026-10-27):零读取 —— 删掉该键",
        ),
        (
            "store",
            "vram_budget_mb",
            "已删除(2026-11-16):绝对上限改用 `[store] vram_budget` 占比表达；删掉本键",
        ),
        (
            "store",
            "block_pool_bytes",
            "已删除(2026-11-16):解释器块池只是实验/诊断面，生产固定关（0）；测试直接注入 InterpEnv",
        ),
        (
            "store",
            "checkpoint_max_mb",
            "已删除(2026-11-16):主动 checkpoint 在磁盘层启用后自动运行；单次复制量是内部策略，不再配置",
        ),
        (
            "store",
            "checkpoint_min_gap_ms",
            "已删除(2026-11-16):主动 checkpoint 节拍是内部策略(5s)，不再配置",
        ),
        (
            "spec",
            "draft_kv_dtype",
            "已迁移(2026-11-16):草稿 KV 也是 KV —— 改用 `[store.kv] draft_kv_dtype`(值域不变:\"bf16\"|\"fp8\")",
        ),
        (
            "spec",
            "notaps",
            "已退役(2026-10-27):DFlash2 施工期二分臂(taps 已是主路径)—— 删掉该键",
        ),
        (
            "spec",
            "tapdecl",
            "已退役(2026-10-27):TAPDECL 声明期二分臂 —— 删掉该键",
        ),
        (
            "kernel",
            "marlin_w4a8_m8",
            "已退役(2026-10-27):3080 A/B 持平/略慢(权重都只读一遍)—— 删掉该键",
        ),
        (
            "kernel",
            "xqa_prefill",
            "已退役(2026-10-27):自陈慢 4.1×;`fi_min_tokens = 1` 已让 FI 通吃,缺口可选 —— 删掉该键",
        ),
        (
            "kernel",
            "gguf_cublas_tile",
            "已退役(2026-10-27):无档使用的诊断行窗 —— 删掉该键",
        ),
        (
            "kernel",
            "prefill_split",
            "已退役(2026-10-27):prefill 走 FI 主臂,该分块路径在 FI 缺席时才可达\
             (FI 面自 2026-10-13 恒在)⇒ 死分支 —— 删掉该键",
        ),
        (
            "kernel",
            "fi_min_tokens",
            "已退役(2026-10-27):缺省恒 1、所有档都是 1 ⇒ 等价常量(FI 通吃)—— 删掉该键",
        ),
        (
            "kernel",
            "fi_plan_bake",
            "2026-10-27 单键化:改用 `[kernel] fi_plan = \"baked\" | \"host-sync\"`(原 bake/restore 两布尔必须互反)",
        ),
        (
            "kernel",
            "fi_plan_restore",
            "2026-10-27 单键化:改用 `[kernel] fi_plan = \"baked\" | \"host-sync\"`(host-sync = 原 restore=true)",
        ),
        (
            "parallel",
            "tp_push",
            "已退役(2026-10-27):3090 对实测读写对称、无档开启 —— 删掉该键",
        ),
        (
            "parallel",
            "tp_one_stage",
            "已退役(2026-10-27):对称 arena 实测中性、无档开启 —— 删掉该键",
        ),
        (
            "parallel",
            "tp_ar_fused",
            "2026-10-27 单键化:改用 `[parallel] tp_ar = \"stage-reduce\" | \"fused-rendezvous\" | \"barrier-pull\" | \"barrier-push\"`",
        ),
        (
            "parallel",
            "tp_ar2",
            "2026-10-27 单键化:改用 `[parallel] tp_ar = \"stage-reduce\" | \"fused-rendezvous\" | \"barrier-pull\" | \"barrier-push\"`",
        ),
    ];
    for (module, key, hint) in RETIRED {
        if v.get(*module).and_then(|m| m.get(*key)).is_some() {
            return Err(format!("[{module}] {key} 退役键:{hint}"));
        }
    }
    // **2026-11-24 磁盘目录键重命名**：`disk_dir` → `disk_pool_dir`，旧名不保留兼容。
    if let Some(store) = v.get("store") {
        if store.get("disk_dir").is_some() {
            return Err("[store] disk_dir 已改名为 disk_pool_dir；旧键不再兼容，请更新配置".into());
        }
    }
    // **2026-11-23 快照键重命名**：旧名不保留兼容，直接拒并点名新名。
    if let Some(gdn) = v.get("store").and_then(|s| s.get("gdn")) {
        for (old, new) in [
            ("snap_max", "snap_device_slots"),
            ("snap_tail", "snap_tail_keep"),
        ] {
            if gdn.get(old).is_some() {
                return Err(format!(
                    "[store.gdn] {old} 已改名为 {new}；旧键不再兼容，请更新配置"
                ));
            }
        }
    }
    // 嵌套表的两层键(退役键表只支持一层,故单独列)
    if v.get("cuda")
        .and_then(|m| m.get("graph_flags"))
        .and_then(|m| m.get("device_launch"))
        .is_some()
    {
        return Err(
            "[cuda.graph_flags] device_launch 退役键:驱动直接拒(CUDA_ERROR_INVALID_VALUE),全仓零消费者 —— 删掉该键"
                .to_string(),
        );
    }
    // **2026-10-27 剪枝:一次性探针**(纯打印/dump;对应调查均已结案)。
    // 排障改走 `[log] level` + tag 面,不再逐项留开关。
    const RETIRED_PROBES: &[&str] = &[
        "prefill_cksum",
        "fact_probe",
        "view_hash_block",
        "propose_eager",
        "dflash_eager",
        "dflash_noencode",
        "dflash_dumb",
        "gdn_dump_all",
        "pf_bisect",
        "pf_stages",
        "pf_fin_check",
        "pf_taps",
        "gdn_dbg",
        "pf_fence",
        "recon_dbg",
        "vram_dbg",
        "idx_dbg",
        "cov_dump",
        "store_hook_dbg",
        "l3_audit",
        "gdn_diag",
        "gdn_touch",
        "gdn_zero_scratch",
        "gdn_fresh_scratch",
    ];
    if let Some(p) = v.get("probes") {
        for key in RETIRED_PROBES {
            if p.get(*key).is_some() {
                return Err(format!(
                    "[probes] {key} 退役键(2026-10-27):一次性排障探针已剪掉 —— 删掉该键"
                ));
            }
        }
    }
    // **2026-10-21 schema v2 的搬迁提示**(结构重组,不是同一键改名能表达的):
    // 整段搬走的用"段存在即拒",单键搬走的逐键拒 —— 一律给出可行动的新写法。
    const MOVED_SECTIONS: &[(&str, &str)] = &[
        ("graph", "`[graph] no_graph` 已并入 `[cuda] graph`(语义取正:graph = false 才是 eager 直发)"),
        ("agent", "`[agent]` 已解散:并发旋钮 → `[runtime]`(max_concurrency / max_generation_length / queue_wait_ms);模板面 → `[server]`(template_path / template_vars)；**模板变量本身**住 `chat_template.toml`(2026-11-16)；会话身份 = 内容身份(无 implicit_session/max_sessions 键) - 2026-11-16 原始算法"),
        ("dispatch", "`[dispatch]` 已更名为 `[kernel]`(字段名不变)"),
    ];
    for (section, hint) in MOVED_SECTIONS {
        if v.get(*section).is_some() {
            return Err(format!("[{section}] 段已退役:{hint}"));
        }
    }
    const MOVED_KEYS: &[(&str, &str, &str)] = &[
        ("runtime", "bind", "监听地址已搬到 `[server] bind`"),
        (
            "runtime",
            "device",
            "卡位已统一到 `[parallel] device = [\"<BDF|UUID|名字>\"]`(空 = 自动挑;禁 CUDA 序号)",
        ),
        (
            "runtime",
            "device_ordinal",
            "显式 ordinal 退役:卡位用 `[parallel] device`(BDF / UUID / 名字子串)",
        ),
        (
            "runtime",
            "tp_ordinals",
            "TP 卡位改用 `[parallel] mode = \"tensor\"` + `device = [\"41:00.0\", \"42:00.0\"]`",
        ),
        (
            "server",
            "max_concurrency",
            "并发上限请写 `[runtime] max_concurrency`（GDN 行与 max_batch 由它派生）",
        ),
        (
            "model",
            "kind",
            "已由 `[model] format`(safetensors|awq|gguf)+ `quant` 取代",
        ),
        (
            "model",
            "dir",
            "已更名为 `[model] path`(目录或 .gguf 单文件)",
        ),
        ("model", "dflash2_dir", "已搬到 `[spec] draft_path`"),
        (
            "model",
            "vision_dir",
            "已更名为 `[vision] path`(留空 = 检查点内置视觉塔)",
        ),
    ];
    for (module, key, hint) in MOVED_KEYS {
        if v.get(*module).and_then(|m| m.get(*key)).is_some() {
            return Err(format!("[{module}] {key} 退役键:{hint}"));
        }
    }
    Ok(())
}

/// **配置继承**(`extends`;顶层键;2026-10-18)。
///
/// 语义:`extends = "other.toml"` 或 `extends = ["a.toml","b.toml"]` ⇒ 先按序
/// 合并各父档(后者覆盖前者;相对路径 = 相对**声明它的本文件**目录),再合并
/// 本文件(本文件覆盖全部父辈) ⇒ 子档只写「与 base 不同的项」。
/// 链可嵌套;环/超深 = 响亮拒。
const EXTENDS_KEY: &str = "extends";
/// extends 链深上限(含起点;防病态链/手滑)
const EXTENDS_MAX_DEPTH: usize = 8;

/// TOML 值的类型名(报错用;显式 match —— 不依赖 toml crate 的辅助 API 漂移)
pub(crate) fn toml_type_name(v: &toml::Value) -> &'static str {
    match v {
        toml::Value::String(_) => "字符串",
        toml::Value::Integer(_) => "整数",
        toml::Value::Float(_) => "浮点",
        toml::Value::Boolean(_) => "布尔",
        toml::Value::Datetime(_) => "日期时间",
        toml::Value::Array(_) => "数组",
        toml::Value::Table(_) => "表",
    }
}

/// 读一个配置档并**递归展开 `extends`**,把「被继承者 → 自身」依序合并进 `out`。
///
/// `depth` = 当前链深;`chain` = 已展开的**规范化**路径(环检测 + 报错直接打印链)。
/// 只做文件面,不碰配置语义(反序列化/validate 在 `load` 末尾统一做)。
fn load_config_into(
    path: &Path,
    out: &mut toml::Value,
    depth: usize,
    chain: &mut Vec<PathBuf>,
    origins: &mut Origins,
) -> Result<(), String> {
    if depth >= EXTENDS_MAX_DEPTH {
        let mut shown: Vec<String> = chain.iter().map(|p| p.display().to_string()).collect();
        shown.push(path.display().to_string());
        return Err(format!(
            "extends 链深超上限 {EXTENDS_MAX_DEPTH}:{}",
            shown.join(" → ")
        ));
    }
    let canon = path
        .canonicalize()
        .map_err(|e| format!("配置 {} 读取失败: {e}", path.display()))?;
    if let Some(pos) = chain.iter().position(|p| p == &canon) {
        let mut shown: Vec<String> = chain[pos..]
            .iter()
            .map(|p| p.display().to_string())
            .collect();
        shown.push(canon.display().to_string());
        return Err(format!("extends 成环:{}", shown.join(" → ")));
    }
    let raw = file_loader::read_to_string(path)
        .map_err(|e| format!("配置 {} 读取失败: {e}", path.display()))?;
    let mut v: toml::Value =
        toml::from_str(&raw).map_err(|e| format!("配置 {} 解析失败: {e}", path.display()))?;
    // 取走顶层 `extends`(必须在最终反序列化前摘掉;类型非法 = 响亮拒,不静默忽略)。
    //
    // 两种形态(2026-10-21):`extends = "a.toml"`(单串)或
    // `extends = ["a.toml", "b.toml"]`(**数组,按序覆盖 —— 后者胜**)。
    // 相对路径 = 相对**声明它的这个文件**的目录;绝对路径原样用。
    let parents: Vec<PathBuf> = match v.as_table_mut().and_then(|t| t.remove(EXTENDS_KEY)) {
        None => Vec::new(),
        Some(toml::Value::String(s)) => {
            if s.trim().is_empty() {
                return Err(format!("配置 {}:{EXTENDS_KEY} 不能是空字符串", path.display()));
            }
            vec![PathBuf::from(s)]
        }
        Some(toml::Value::Array(items)) => {
            let mut out_paths = Vec::with_capacity(items.len());
            for (i, it) in items.into_iter().enumerate() {
                match it {
                    toml::Value::String(s) if !s.trim().is_empty() => out_paths.push(PathBuf::from(s)),
                    toml::Value::String(_) => {
                        return Err(format!(
                            "配置 {}:{EXTENDS_KEY}[{i}] 不能是空字符串",
                            path.display()
                        ))
                    }
                    other => {
                        return Err(format!(
                            "配置 {}:{EXTENDS_KEY}[{i}] 必须是文件路径字符串,得到 {}",
                            path.display(),
                            toml_type_name(&other)
                        ))
                    }
                }
            }
            out_paths
        }
        Some(other) => {
            return Err(format!(
                "配置 {}:{EXTENDS_KEY} 必须是文件路径(字符串)或路径数组,得到 {};\n              例:extends = [\"full.toml\"]",
                path.display(),
                toml_type_name(&other)
            ))
        }
    };
    chain.push(canon);
    // 按列表序依次合并(后列覆盖前列);最后合并本文件 ⇒ 自身覆盖全部父辈。
    for p in parents {
        let p = if p.is_absolute() {
            p
        } else {
            path.parent().unwrap_or_else(|| Path::new(".")).join(p)
        };
        load_config_into(&p, out, depth + 1, chain, origins)?;
    }
    chain.pop();
    // 本层显式键的来源 = 文件路径(后层覆盖前层 ⇒ 后写覆盖来源)
    let origin = Origin::File(path.display().to_string());
    record_origins(&v, "", &origin, origins);
    merge(out, v);
    Ok(())
}

/// **带来源/意图元数据的解析产物**(boot 与 `--check` 走同一函数)。
///
/// `config` 是最终 [`OwlConfig`];`origins` 是逐键来源;`meta` 只在
/// `[intent]` 存在时有值(意图/派生规则/内存估算)。
#[derive(Clone, Debug)]
pub struct ResolvedConfig {
    pub config: OwlConfig,
    pub origins: Origins,
    pub meta: Option<ResolveMeta>,
    /// 参与加载的层(文件路径 / `cli`;按优先级从低到高)
    pub layers: Vec<String>,
}

impl ResolvedConfig {
    pub fn intent(&self) -> Option<&resolve::IntentMeta> {
        self.meta.as_ref().map(|m| &m.intent)
    }

    pub fn estimate(&self) -> Option<&memory::MemoryEstimate> {
        self.meta.as_ref().and_then(|m| m.estimate.as_ref())
    }

    /// 逐键来源(未写/未派生 ⇒ `Default`)
    pub fn origin(&self, key: &str) -> Origin {
        self.origins.get(key).cloned().unwrap_or(Origin::Default)
    }

    /// 生效值(把 [`OwlConfig`] 序列化回 TOML 值后按点路径取)
    pub fn effective_value(&self, key: &str) -> Result<toml::Value, String> {
        let v = toml::Value::try_from(&self.config)
            .map_err(|e| format!("生效配置序列化失败(print/explain 面): {e}"))?;
        resolve::get(&v, key)
            .cloned()
            .ok_or_else(|| format!("键 {key:?} 不在生效配置里(点路径,如 pool.prefill_chunk)"))
    }

    /// 单键解释:`值 + 来源 + 派生规则`
    pub fn explain(&self, key: &str) -> Result<String, String> {
        let v = self.effective_value(key)?;
        let o = self.origin(key);
        let mut out = format!("{key} = {v}\n  来源: {}\n", o.describe());
        if let Some(m) = &self.meta {
            if let Some(rule) = m.intent.rules.get(key) {
                out.push_str(&format!("  规则: {rule}\n"));
            }
        }
        if matches!(o, Origin::Default) {
            out.push_str("  (未在档/派生中写 ⇒ 代码缺省;总账见 config/mod.rs 顶部)\n");
        }
        Ok(out)
    }

    /// 只保留**生效配置里存在**的来源键(派生后 `intent.*`/`site` 原文不再展示)
    fn prune_origins(origins: &mut Origins, config: &OwlConfig) -> Result<(), String> {
        let v = toml::Value::try_from(config)
            .map_err(|e| format!("生效配置序列化失败(来源裁剪): {e}"))?;
        origins.retain(|k, _| resolve::get(&v, k).is_some());
        Ok(())
    }

    /// 生效配置 → TOML 文本(`--print-config --format toml`)
    pub fn to_toml_pretty(&self) -> Result<String, String> {
        toml::to_string_pretty(&self.config).map_err(|e| format!("生效配置 TOML 序列化失败: {e}"))
    }
}

/// 解析一条 `--set key=value`(点路径;值先按 TOML 字面量解析,失败按字符串)
///
/// 例:`--set pool.prefill_chunk=1024` / `--set log.level=info` /
/// `--set intent.context="max"`(intent 键也可覆盖,在派生之前合并)。
pub fn parse_cli_set(s: &str) -> Result<(String, toml::Value), String> {
    let (k, raw) = s.split_once('=').ok_or_else(|| {
        format!("--set {s:?} 非法:须 key=value(点路径,如 pool.prefill_chunk=512)")
    })?;
    let key = k.trim();
    if key.is_empty() || key.split('.').any(|seg| seg.is_empty()) {
        return Err(format!(
            "--set {s:?} 非法键 {key:?}(点路径,如 pool.prefill_chunk)"
        ));
    }
    let raw = raw.trim();
    let val = match toml::from_str::<toml::Value>(&format!("v = {raw}")) {
        Ok(toml::Value::Table(mut t)) => t.remove("v").expect("内部不变量:单键表"),
        _ => toml::Value::String(raw.to_string()),
    };
    Ok((key.to_string(), val))
}

/// **配置档完整度策略**(2026-10-21)。
///
/// 背景:生产/预检要求「档必须全字段显式」(缺一拒启,启动点可复现);
/// 而 `--print-config` 是**迁移工具** —— 它的用途正是把旧半份档补成全量档,
/// 故必须放行半份输入(否则工具与其建议互相锁死)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Completeness {
    /// 缺任何键 = 拒启(生产 / `--check` / 测试)
    Enforce,
    /// 允许半份档,输出含全部缺省(`--print-config` 专用)
    Tolerate,
}

impl OwlConfig {
    /// **统一 loader**(Default → 基准文件 → 覆盖文件;CLI 由入口决定前两者的
    /// 取值)。每个文件都可声明 `extends` 继承另一档 —— 被继承者先合并、本文件
    /// 覆盖之(见 [`load_config_into`])。`deny_unknown_fields` 在最终反序列化
    /// 生效 —— 任一文件里任何账外键、枚举非法值 = Err 拒启。
    pub fn load(base: Option<&Path>, file: Option<&Path>) -> Result<Self, String> {
        match file {
            Some(f) => Self::load_chain(base, &[f]),
            None => Self::load_chain(base, &[]),
        }
    }

    /// **多层链加载**(2026-10-18):`base`(可选)→ `layers` 按序叠加。
    /// 每层都支援 `extends`(显式路径 → 该层的父层);名字查找已移除。
    /// 用途:`OWL_TEST_CONF → 用例 overlay` 这条测试链(见 `testkit::case`)。
    pub fn load_chain(base: Option<&Path>, layers: &[&Path]) -> Result<Self, String> {
        Self::load_resolved(base, layers, &[], Completeness::Enforce).map(|r| r.config)
    }

    /// **带来源/意图解析的加载入口**(boot / `--check` / `--print-config` 同一函数)
    ///
    /// 顺序:`base`(profile)→ `layers`(位置参数 / `--site`)→ `cli`
    /// (`--set` / 日志/性能旗标)→ `[intent]` 派生(显式低层键覆盖派生)→
    /// 反序列化 + `validate`。`origins` 记录**每个叶子键**的来源。
    pub fn load_resolved(
        base: Option<&Path>,
        layers: &[&Path],
        cli: &[(String, toml::Value)],
        completeness: Completeness,
    ) -> Result<ResolvedConfig, String> {
        Self::load_resolved_ex(base, layers, cli, completeness)
    }

    /// **`--print-config` 专用(宽松档)**:跳过"全字段显式"门。
    ///
    /// 理由:该门拒启时提示"用 `--print-config` 生成完整档",而生成器本身
    /// 不能先被同一道门挡住(自举)。宽松档只服务"把半份档展开成完整档"
    /// 这一件事,正常启动仍走 [`Self::load_resolved`](严格)。
    pub fn load_resolved_for_print(
        base: Option<&Path>,
        layers: &[&Path],
        cli: &[(String, toml::Value)],
    ) -> Result<ResolvedConfig, String> {
        Self::load_resolved_ex(base, layers, cli, Completeness::Tolerate)
    }

    fn load_resolved_ex(
        base: Option<&Path>,
        layers: &[&Path],
        cli: &[(String, toml::Value)],
        completeness: Completeness,
    ) -> Result<ResolvedConfig, String> {
        let mut v = toml::Value::Table(toml::map::Map::new());
        let mut origins = Origins::new();
        let mut layer_names: Vec<String> = Vec::new();
        if let Some(b) = base {
            // **配置档必须全字段显式**(2026-10-21 用户裁决):
            // 缺任何键 = **拒启**,不再用代码缺省兜底(旧行为让各会话跑在
            // "半份配置 + 旧缺省"上,启动点不可复现)。
            //
            // 站点层(`layers`)与 CLI 仍是**覆盖层**(它们只覆写,不负责补全)。
            let mut file_v = toml::Value::Table(toml::map::Map::new());
            let mut file_origins = Origins::new();
            load_config_into(b, &mut file_v, 0, &mut Vec::new(), &mut file_origins)?;
            // **两档并立**(2026-10-21):
            // ① **完整档**(无 `[intent]`)= 每一键都显式(可复现,不靠代码缺省);
            // ② **意图档**(有 `[intent]`)= 显式声明**目标**(模型/硬件/ctx/目标),
            //    其余由 `resolve::apply` **确定性派生** —— 派生面本身是单源,
            //    故豁免全字段门(否则意图机制无法存在:`[model]` 全键与
            //    `intent.model` 会成为两个真源)。
            let is_intent = file_v.get("intent").is_some();
            if completeness == Completeness::Enforce && !is_intent {
                check_explicit_complete(&file_v, b)?;
            }
            load_config_into(b, &mut v, 0, &mut Vec::new(), &mut origins)?;
            layer_names.push(b.display().to_string());
        }
        for p in layers {
            load_config_into(p, &mut v, 0, &mut Vec::new(), &mut origins)?;
            layer_names.push(p.display().to_string());
        }
        if !cli.is_empty() {
            let mut root = toml::Value::Table(toml::map::Map::new());
            for (k, val) in cli {
                resolve::set_path(&mut root, k, val.clone());
                origins.insert(k.clone(), Origin::Cli);
            }
            merge(&mut v, root);
            layer_names.push("cli".into());
        }
        let meta = resolve::apply(&mut v, &mut origins)?;
        reject_retired_keys(&v)?;
        let mut config: Self = v
            .try_into()
            .map_err(|e| format!("配置反序列化失败(账外键或非法枚举值): {e}"))?;
        config.bind_derived();
        config.validate()?;
        ResolvedConfig::prune_origins(&mut origins, &config)?;
        Ok(ResolvedConfig {
            config,
            origins,
            meta,
            layers: layer_names,
        })
    }

    /// TOML 字符串直载(测试/ops 便捷;与 load 同一反序列化面 + 同一语义门)。
    /// **不解析 `extends`**(无文件上下文 —— 继承请走文件加载);**支持
    /// `[intent]`**(测试派生器用,来源记为 `<inline>`)。
    pub fn from_toml_str(s: &str) -> Result<Self, String> {
        Self::from_toml_str_resolved(s).map(|r| r.config)
    }

    /// 字符串直载 → 完整解析产物(`[intent]` 可用;`extends` 拒)
    pub fn from_toml_str_resolved(s: &str) -> Result<ResolvedConfig, String> {
        let mut v: toml::Value =
            toml::from_str(s).map_err(|e| format!("配置解析失败(账外键或非法枚举值): {e}"))?;
        if v.get(EXTENDS_KEY).is_some() {
            return Err(format!(
                "配置含 `{EXTENDS_KEY}`:继承需要文件上下文 —— 用 OwlConfig::load / 服务端配置档(字符串直载不解析 extends)"
            ));
        }
        let mut origins = Origins::new();
        record_origins(&v, "", &Origin::File("<inline>".into()), &mut origins);
        let meta = resolve::apply(&mut v, &mut origins)?;
        reject_retired_keys(&v)?;
        let mut config: Self = v
            .try_into()
            .map_err(|e| format!("配置反序列化失败(账外键或非法枚举值): {e}"))?;
        config.bind_derived();
        config.validate()?;
        ResolvedConfig::prune_origins(&mut origins, &config)?;
        Ok(ResolvedConfig {
            config,
            origins,
            meta,
            layers: vec!["<inline>".into()],
        })
    }

    /// **派生内部字段**：GDN 状态格数听 `max_concurrency`（不是独立配置）。
    fn bind_derived(&mut self) {
        self.runtime.max_batch = self.runtime.max_concurrency.min(8);
        self.store.gdn.gdn_slots = self.runtime.max_concurrency;
    }

    /// **跨字段语义门**(D1,2026-10-17):反序列化只能保证**形状**(账外键 /
    /// 枚举合法),字段之间的**语义**在这里拒 —— 三处入口(server / cli /
    /// 配置档)同守,不再各自写一份。
    ///
    /// 规则①`runtime.max_concurrency ≥ 1`：它是"同时推进"的唯一用户旋钮；
    /// `store.gdn.gdn_slots` 是它的内部派生量。
    pub fn validate(&self) -> Result<(), String> {
        // **非思考采样预设的数值域**（与 OpenAI/vLLM 同口径；非法即拒启）。
        if let Some(p) = self.sampling.non_thinking {
            if !p.temp.is_finite() || p.temp < 0.0 {
                return Err(format!(
                    "[sampling.non_thinking] temp = {} 必须是 >= 0 的有限数",
                    p.temp
                ));
            }
            if !p.topp.is_finite() || p.topp <= 0.0 || p.topp > 1.0 {
                return Err(format!(
                    "[sampling.non_thinking] topp = {} 必须在 (0, 1]",
                    p.topp
                ));
            }
            if !p.rep_penalty.is_finite() || p.rep_penalty <= 0.0 {
                return Err(format!(
                    "[sampling.non_thinking] rep_penalty = {} 必须是大于 0 的有限数",
                    p.rep_penalty
                ));
            }
            for (name, v) in [
                ("frequency_penalty", p.frequency_penalty),
                ("presence_penalty", p.presence_penalty),
            ] {
                if !v.is_finite() || !(-2.0..=2.0).contains(&v) {
                    return Err(format!(
                        "[sampling.non_thinking] {name} = {v} 必须在 [-2, 2]"
                    ));
                }
            }
        }
        // **[model.rope] 只对 GGUF 单文件档生效**(2026-11-05 响亮拒):
        // HF/AWQ 档的 rope 事实由装载器硬编码(family 参数),YaRN 无接线。
        // 配置写了却静默不生效 = 配置说谎(用户以为 1M,实际仍是 262k 表)。
        if self.model.rope.yarn_on() && self.model.format != ModelFormat::Gguf {
            return Err(format!(
                "[model.rope] yarn_factor = {} 只对 format = \"gguf\" 生效;\
                 {:?} 档的 rope 事实硬编码在装载器里(不支持 YaRN)—— \
                 请改用 GGUF 档或把 yarn_factor 设回 1.0",
                self.model.rope.yarn_factor, self.model.format
            ));
        }
        // 2026-11-04:`kv_fp8`/`kv_int8` 两布尔已并为 `kv_dtype`(枚举三类)。
        // 旧键在反序列化期就被 `deny_unknown_fields` 拒 ⇒ 这里不再有"互斥"可查。
        // 唯一保留的跨键语义:`prefill_shadow` 只对 fp8 主池有意义。
        if self.kernel.prefill_shadow && self.store.kv.kv_dtype != KvDtype::Fp8 {
            return Err(format!(
                "[kernel] prefill_shadow = true 只对 fp8 主池有效(当前 [store.kv] kv_dtype = \"{}\");\
                 请改 kv_dtype = \"fp8\" 或关掉 prefill_shadow",
                self.store.kv.kv_dtype
            ));
        }
        // INT8 verify 已接线（2026-11-03 P1）：T=depth+1 行复用
        // owl_int8_decode_gqa_tc_split + reduce；配置面不再拒绝 spec。
        // **投机深度上限**(2026-10-21):verify 图行容量 `SPEC_VERIFY_ROWS_MAX` 是
        // 结构性事实(verify 图 T=depth+1;DFlash2 W=K+1 上限)—— 超限**拒启**,不静默截断。
        if self.spec.depth > SPEC_DEPTH_MAX {
            return Err(format!(
                "[spec] depth = {} 超结构上限 {} (verify 图行容量 {}=depth+1;DFlash2 K=1..15 的 W=K+1 上限;改它需同步 verify 图/拼接槽/kv_slots)",
                self.spec.depth, SPEC_DEPTH_MAX, SPEC_VERIFY_ROWS_MAX
            ));
        }
        // **q 校准默认值已定谳**（2026-11-17）：q_alpha/q_floor/q_host 不再是
        // 配置键，值域由引擎常数保证；旧 `[spec] q_*` 由 deny_unknown_fields 拒启。
        // **prefill shadow 仅限 fp8 主 KV 池**(2026-10-26 用户裁决):
        // 这是 FP8→F16 的 prefill-only 影子;f16 主池没有可反量化的源,
        // 开启即无意义。默认关;显式开 + f16 池 = 配置面直接拒启,
        // 不留给运行期静默 no-op。
        // **DFlash2 lookup 自洽**(2026-10-22):只服务 DFlash2;nmin/nmax/
        // nstrong/agree 的代数关系在配置面先拒，boot 再按实际裁决模式兜底。
        // **二选一档**(2026-12-12):`lookup_skip_propose` 只在 lookup 之上加
        // "强匹配接管收割面"，单独打开没有后缀源 ⇒ 配置面响亮拒。
        if self.spec.lookup_skip_propose && !self.spec.lookup {
            return Err(
                "[spec] lookup_skip_propose = true 需要 lookup = true（后缀是草稿源）".to_string(),
            );
        }
        if self.spec.lookup {
            if self.spec.depth == 0 {
                return Err("[spec] lookup = true 但 depth = 0（无投机可查）".to_string());
            }
            if self.spec.lookup_nmin == 0 {
                return Err("[spec] lookup_nmin 必须 >= 1".to_string());
            }
            if self.spec.lookup_nmax < self.spec.lookup_nmin {
                return Err(format!(
                    "[spec] lookup_nmax = {} 必须 >= lookup_nmin = {}",
                    self.spec.lookup_nmax, self.spec.lookup_nmin
                ));
            }
            if self.spec.lookup_nmax > 128 {
                return Err(format!(
                    "[spec] lookup_nmax = {} 超上限 128",
                    self.spec.lookup_nmax
                ));
            }
            if self.spec.lookup_nstrong > self.spec.lookup_nmax {
                return Err(format!(
                    "[spec] lookup_nstrong = {} 必须 <= lookup_nmax = {}",
                    self.spec.lookup_nstrong, self.spec.lookup_nmax
                ));
            }
            if self.spec.lookup_agree > SPEC_DEPTH_MAX {
                return Err(format!(
                    "[spec] lookup_agree = {} 超结构上限 {}",
                    self.spec.lookup_agree, SPEC_DEPTH_MAX
                ));
            }
        }
        // **MTP 窗口自洽**(2026-10-21):sink 是窗口之外的前缀;若 sink
        // 吃掉了整个 window,配置语义不成立。window=0 时 sink 无消费者,
        // 允许保留缺省 64(旧的 profile 无需补键)。
        if self.spec.mtp_window > 0 && self.spec.mtp_sink >= self.spec.mtp_window {
            return Err(format!(
                "[spec] mtp_sink = {} 必须小于 mtp_window = {}(sink 是最老前缀,window 是最近窗口)",
                self.spec.mtp_sink, self.spec.mtp_window
            ));
        }
        // window 只服务 MTP；显式 DFlash2 / auto+draft_path 在配置面先拒，
        // 不等到加载草稿才发现（boot 仍兜底 auto→Off/Dumb 的情况）。
        if self.spec.mtp_window > 0 {
            let dflash2_explicit = matches!(self.spec.draft, SpecDraft::Dflash2);
            let dflash2_auto = matches!(self.spec.draft, SpecDraft::Auto)
                && self
                    .spec
                    .draft_path
                    .as_ref()
                    .is_some_and(|p| !p.as_os_str().is_empty());
            if dflash2_explicit || dflash2_auto {
                return Err(
                    "[spec] mtp_window 只服务 MTP；当前档是 DFlash2（显式或 auto+draft_path）。\n请删掉 mtp_window，或把 draft 改成 \"mtp\""
                        .to_string(),
                );
            }
            if self.spec.depth == 0 {
                return Err(
                    "[spec] mtp_window > 0 但 depth = 0（MTP 已关，窗口无消费者）".to_string(),
                );
            }
        }
        // **MTP ring 自洽**(2026-11-04):ring 只服务窗口读视图；没有
        // window 就没有可回收的读集，必须拒启而不是静默退化成线性。
        if self.spec.mtp_ring {
            if self.spec.mtp_window == 0 {
                return Err(
                    "[spec] mtp_ring = true 但 mtp_window = 0（ring 只服务窗口读视图）".to_string(),
                );
            }
            if self.spec.depth == 0 {
                return Err("[spec] mtp_ring = true 但 depth = 0（MTP 已关）".to_string());
            }
            if !matches!(self.spec.draft, SpecDraft::Mtp) {
                let dflash2_auto = matches!(self.spec.draft, SpecDraft::Auto)
                    && self
                        .spec
                        .draft_path
                        .as_ref()
                        .is_some_and(|p| !p.as_os_str().is_empty());
                if dflash2_auto || matches!(self.spec.draft, SpecDraft::Dflash2) {
                    return Err("[spec] mtp_ring 只服务 MTP；当前档是 DFlash2".to_string());
                }
            }
            // ring 是**单物理环**：同一环不按会话分片，两个并发 turn 的草稿写
            // 会互相覆盖。`mtp_ring` 只服务"一次一个 turn"的档位（开环的档位
            // 本来就是低并发测速档）。
            if self.runtime.max_concurrency > 1 || self.runtime.max_batch > 1 {
                return Err(
                    "[spec] mtp_ring 是单 turn 的固定物理环：请保持 runtime.max_concurrency=1 / max_batch=1（并发两 turn 会互相覆盖环内容）"
                        .to_string(),
                );
            }
        }
        // **自适应 depth 自洽**(2026-10-21):只在 MTP 上成立；两档图族在
        // boot 期都要捕获，运行期不再重捕。阈值 0 = 永远走下限，语义不成立。
        if self.spec.adaptive_depth {
            if self.spec.depth == 0 {
                return Err("[spec] adaptive_depth = true 但 depth = 0（无投机可切）".to_string());
            }
            if self.spec.depth_min == 0 {
                return Err("[spec] adaptive_depth = true 但 depth_min = 0".to_string());
            }
            // 变宽档（`depth_max > 0`）允许 `depth_min == depth`（标称档 = 下限，
            // 只往上长）；不变宽时保持旧的严格两档语义，免得旧档形状漂移。
            let depth_max = self.spec.depth_max;
            if depth_max > 0 {
                if self.spec.depth_min > self.spec.depth {
                    return Err(format!(
                        "[spec] depth_min = {} 必须 <= depth = {}（depth_max 档）",
                        self.spec.depth_min, self.spec.depth
                    ));
                }
                if depth_max < self.spec.depth {
                    return Err(format!(
                        "[spec] depth_max = {} 必须 >= depth = {}",
                        depth_max, self.spec.depth
                    ));
                }
                if depth_max > SPEC_DEPTH_MAX {
                    return Err(format!(
                        "[spec] depth_max = {} 超结构上限 {}",
                        depth_max, SPEC_DEPTH_MAX
                    ));
                }
            } else if self.spec.depth_min >= self.spec.depth {
                return Err(format!(
                    "[spec] adaptive_depth 需 depth_min < depth（实得 {} >= {}）",
                    self.spec.depth_min, self.spec.depth
                ));
            }
            if self.spec.depth_min > SPEC_DEPTH_MAX {
                return Err(format!(
                    "[spec] depth_min = {} 超结构上限 {}",
                    self.spec.depth_min, SPEC_DEPTH_MAX
                ));
            }
            if self.spec.depth_switch_ctx == 0 {
                return Err("[spec] adaptive_depth = true 但 depth_switch_ctx = 0".to_string());
            }
            if !self.spec.adaptive_min_tpr.is_finite() || self.spec.adaptive_min_tpr <= 0.0 {
                return Err(format!(
                    "[spec] adaptive_min_tpr 必须 > 0 且有限（实得 {}）",
                    self.spec.adaptive_min_tpr
                ));
            }
        }
        // **并行面自洽**(2026-10-21;卡位唯一真源 = `[parallel] device`)。
        //   · device 条数必须与 mode 匹配(0 = 自动挑,单卡 1,tensor 2);
        //   · 每项必须是 BDF / UUID / 名字子串 —— **CUDA 序号拒**(序会漂);
        //   · AR 拓扑档需 tensor(单卡无 AR 可切)。
        let par = &self.parallel;
        match par.mode {
            ParallelMode::Single if par.device.len() > 1 => {
                return Err(format!(
                    "[parallel] mode = single 只能给 0 或 1 个 device,实得 {} 个: {:?}",
                    par.device.len(),
                    par.device
                ));
            }
            ParallelMode::Tensor if !matches!(par.device.len(), 0 | 2) => {
                return Err(format!(
                    "[parallel] mode = tensor 需 0(自动挑两张)或 2 个 device,实得 {} 个: {:?}",
                    par.device.len(),
                    par.device
                ));
            }
            ParallelMode::Pipeline if !matches!(par.device.len(), 0 | 2) => {
                return Err(format!(
                    "[parallel] mode = pipeline 需 0(自动挑两张)或 2 个 device,实得 {} 个: {:?}",
                    par.device.len(),
                    par.device
                ));
            }
            _ => {}
        }
        for d in &par.device {
            crate::device::DeviceSpec::parse(d)
                .map_err(|e| format!("[parallel] device = {d:?}: {e}"))?;
        }
        if par.tp_ar != TpArMode::StageReduce && par.mode != ParallelMode::Tensor {
            return Err(format!(
                "[parallel] tp_ar = \"{}\" 需 mode = \"tensor\"(单卡档无 TP 通信,档位无效)",
                par.tp_ar.as_str()
            ));
        }
        if par.tp_comm != TpCommMode::P2p && par.mode != ParallelMode::Tensor {
            return Err(format!(
                "[parallel] tp_comm = \"{}\" 需 mode = \"tensor\"(单卡档无卡间通信,通道无效)",
                par.tp_comm.as_str()
            ));
        }
        if par.tp_comm == TpCommMode::Host && par.tp_ar != TpArMode::StageReduce {
            return Err(format!(
                "[parallel] tp_comm = \"host\" 当前只支持 tp_ar = \"stage-reduce\"(实得 \"{}\");\
                 fused/ar2 的 host 腿尚未验收,响亮拒启",
                par.tp_ar.as_str()
            ));
        }
        // **pipeline 专属面**(2026-12-13 M1):layer_split 只在 pipeline 下有意义;
        // pipeline 与 TP 面互斥(层切不切张量、无 AR)。
        if par.mode != ParallelMode::Pipeline {
            if !par.layer_split.is_auto() {
                return Err(format!(
                    "[parallel] layer_split = \"{}\" 需 mode = \"pipeline\"\
                     （单卡/tensor 档下切点无效;删掉该键或把 mode 改成 pipeline）",
                    par.layer_split
                ));
            }
        } else {
            if par.tp_ar_f8
                || par.tp_vocab_split
                || par.tp_ar != TpArMode::StageReduce
                || par.tp_comm != TpCommMode::P2p
            {
                return Err("[parallel] mode = pipeline 与 TP 面互斥：\
                     tp_ar_f8/tp_vocab_split/tp_ar/tp_comm 必须保持缺省\
                     （层切不切张量、无 all-reduce）"
                    .into());
            }
            if let LayerSplit::At(at) = &par.layer_split {
                if at.len() > 1 {
                    return Err(format!(
                        "[parallel] layer_split = \"{}\"：v1 只接 2 段（1 个切点），\
                         N>2 段只保留字段、执行面未实现",
                        par.layer_split
                    ));
                }
            }
            // **v1 的五个硬边界**（2026-12-13 B1）：这些项都要求"单本账/单段视图"，
            // 分卡下各自需要两本/两张表 —— 未接线前必须响亮拒，不许静默半开。
            if self.kvmem.select_decode || self.kvmem.select_partial {
                return Err(
                    "[parallel] mode = pipeline v1 不接 KVMem 选择层（select_decode/select_partial）：\
                     每段要各自建视图页表与索引（未接线）。请关掉这两个开关"
                        .into(),
                );
            }
            if self.store.ram_pool_size > 0 || self.store.disk_pool_size > 0 {
                return Err(format!(
                    "[parallel] mode = pipeline 只接设备池：store.ram_pool_size={} / \
                     store.disk_pool_size={}（宿主/盘层当前是**单本块账**，分卡要每段一本；v1 未接线）。\
                     请把两者都设为 0",
                    self.store.ram_pool_size, self.store.disk_pool_size
                ));
            }
            if self.runtime.max_concurrency > 1 {
                return Err(format!(
                    "[parallel] mode = pipeline v1 只接 max_concurrency = 1（批 verify/多会话分卡未接线；\
                     实得 {}）",
                    self.runtime.max_concurrency
                ));
            }
            if self.vision.enabled {
                return Err(
                    "[parallel] mode = pipeline v1 不接视觉塔（塔固定落首段，分卡路径未验）。\
                     请把 [vision].enabled 设为 false"
                        .into(),
                );
            }
            if self.spec.depth > 0 && self.spec.draft == SpecDraft::Dflash2 {
                return Err(
                    "[parallel] mode = pipeline v1 只接 MTP 投机（DFlash2 的 5 个 tap 跨界 = M6）。\
                     请把 [spec].draft 改成 \"mtp\" 或把 spec.depth 设为 0"
                        .into(),
                );
            }
        }
        // **format × quant 的组合门**(2026-10-21;2026-10-30 收紧为白名单口径)。
        //
        // 语义权威 = `owl_engine::load_arm_of`(装载臂白名单:awq+w4a16 /
        // safetensors+nvfp4 / gguf+q4k·iq4·iq3 / safetensors+w4a16 基线;
        // awq+w4a8 为 legacy 档)。本处只求**离线**(`--check`,零 GPU)就能抓到
        // 词表域错配 —— 不重写那张表,只挡"连词表都进不去的"组合。
        match (self.model.format, self.model.quant) {
            (ModelFormat::Gguf, QuantScheme::Q4k | QuantScheme::Iq4 | QuantScheme::Iq3) => {}
            (ModelFormat::Gguf, q) => {
                return Err(format!(
                    "[model] format = \"gguf\" 的 quant 只认 q4k/iq4/iq3(块型),实得 {q:?}"
                ));
            }
            (_, QuantScheme::Q4k | QuantScheme::Iq4 | QuantScheme::Iq3) => {
                return Err(
                    "[model] quant = q4k/iq4/iq3 只配 format = \"gguf\"(safetensors/awq 无块型)"
                        .to_string(),
                );
            }
            // NVFP4 是权重+激活的块缩放格式(白名单族之一;safetensors 目录)
            (ModelFormat::Safetensors, QuantScheme::Nvfp4) => {}
            (ModelFormat::Qwen4, QuantScheme::Fp8) => {}
            // Qwen4 AWQ-INT4（g32）：routed experts 预量化；dense 主干 BF16。
            // 只与 [store.moe] enabled 组合（全驻留 AWQ 未接线）。
            // `w4a16` = 同一 AWQ bank、专家 GEMM 只做反量化（`PagedQuant::AwqG32`，
            // boot 已有该映射）—— 它是 W4A8 的对照档，基线测量必须能起。
            (ModelFormat::Qwen4, QuantScheme::W4a8 | QuantScheme::W4a16) => {}
            (ModelFormat::Qwen4, q) => {
                return Err(format!(
                    "[model] format = \"qwen4\" 的 quant 只认 fp8 / w4a8 / w4a16，实得 {q:?}"
                ));
            }
            (_, QuantScheme::Fp8) => {
                return Err(format!(
                    "[model] quant = \"fp8\" 只配 format = \"qwen4\"（Qwen4 官方 FP8），实得 format = {:?}",
                    self.model.format
                ));
            }
            (_, QuantScheme::Nvfp4) => {
                return Err(format!(
                    "[model] quant = \"nvfp4\" 只配 format = \"safetensors\"(NVFP4 块缩放权重),实得 format = {:?}",
                    self.model.format
                ));
            }
            // 纯 HF 目录上没有"w4a8 布局"的含义:a8 布局三件套只由 AWQ 源产出
            (ModelFormat::Safetensors, QuantScheme::W4a8) => {
                return Err(
                    "[model] quant = \"w4a8\" 只配 format = \"awq\"(a8 布局由 AWQ 源产出)"
                        .to_string(),
                );
            }
            _ => {}
        }
        // **MoE expert 分层**（`[store.moe]`）：显式声明设备槽；host/disk
        // 只接已实现的档位，未接线的值**响亮拒**（不做静默降级）。
        if self.store.moe.enabled {
            if self.model.format != ModelFormat::Qwen4
                || !matches!(
                    self.model.quant,
                    QuantScheme::Fp8 | QuantScheme::W4a8 | QuantScheme::W4a16
                )
            {
                return Err(format!(
                    "[store.moe] enabled 只配 format = \"qwen4\" + quant = \"fp8\"|\"w4a8\"|\"w4a16\"，实得 {:?}/{:?}",
                    self.model.format, self.model.quant
                ));
            }
            match (self.store.moe.device_slots, self.store.moe.residency) {
                (Some(_), Some(_)) => {
                    return Err(
                        "[store.moe] device_slots 与 residency 是同一件事的两种写法，只能给一个"
                            .to_string(),
                    );
                }
                (Some(k), None) if (1..=1024).contains(&k) => {}
                (Some(k), None) => {
                    return Err(format!("[store.moe] device_slots = {k} 必须在 [1,1024]"));
                }
                (None, Some(r)) if r > 0.0 && r <= 1.0 && r.is_finite() => {}
                (None, Some(r)) => {
                    return Err(format!(
                        "[store.moe] residency = {r} 必须在 (0,1]（= 驻留显存的专家比例）"
                    ));
                }
                (None, None) => {
                    return Err(
                        "[store.moe] enabled = true 必须给 residency（比例）或 device_slots（绝对槽数）"
                            .to_string(),
                    );
                }
            }
        } else if self.store.moe.device_slots.is_some() || self.store.moe.residency.is_some() {
            return Err(
                "[store.moe] device_slots / residency 只在 enabled = true 时有效（不静默忽略）"
                    .to_string(),
            );
        }
        if self.store.moe.adaptive {
            // **2026-12-19 放宽**：`cpu_share`（host-op 提交点）仍然要求 GPU 子 bank
            // 固定为前 N 个 expert（它的 masked ids 用 id 前缀）。但 **`cpu_bridge`
            // + `evict=static` 已改成读本轮 `page[]`（驻留表）** ⇒ 驻留集合可以随
            // turn 边界自适应移动（滑向委托：只有这一组合能开 adaptive）。其他组合
            // （cpu_bridge + lru/lfu）依旧拒，因为 publish 那时走 `ex >= gpu_experts`。
            let bridge_ok = self.store.moe.cpu_bridge
                && !self.store.moe.cpu_share
                && self.store.moe.evict == MoeEvict::Static;
            if self.store.moe.cpu_share || (self.store.moe.cpu_bridge && !bridge_ok) {
                return Err(
                    "[store.moe] adaptive 只与「cpu_bridge + evict=static」同开（mask 读驻留表）；\
                     与 cpu_share / 搬页档同时开会把 CPU 掩码算错"
                        .to_string(),
                );
            }
            if !(1..=64).contains(&self.store.moe.adapt_swaps) {
                return Err(format!(
                    "[store.moe] adapt_swaps = {} 必须在 [1,64]",
                    self.store.moe.adapt_swaps
                ));
            }
            if !(self.store.moe.adapt_decay > 0.0 && self.store.moe.adapt_decay <= 1.0) {
                return Err(format!(
                    "[store.moe] adapt_decay = {} 必须在 (0,1]",
                    self.store.moe.adapt_decay
                ));
            }
            if !(self.store.moe.adapt_min_gain >= 0.0 && self.store.moe.adapt_min_gain.is_finite())
            {
                return Err(format!(
                    "[store.moe] adapt_min_gain = {} 必须 >= 0 且有限",
                    self.store.moe.adapt_min_gain
                ));
            }
        }
        if self.store.moe.host != "pinned" {
            return Err(format!(
                "[store.moe] host = {:?} 未接线（只接 \"pinned\"；mmap/off 是路线图）",
                self.store.moe.host
            ));
        }
        if !self.store.moe.disk_dir.is_empty() {
            return Err(
                "[store.moe] disk_dir 非空 = 磁盘层，未接线（当前 host 装全部 expert）".to_string(),
            );
        }
        // CPU+GPU 协同（P2）：第一版只接 eager；GPU 子 bank 必须显式给槽数，
        // 且 GPU expert 数必须等于槽数（否则 CPU 分界和 paged copy 各说各话）。
        if self.store.moe.cpu_share && self.store.moe.cpu_bridge {
            return Err("[store.moe] cpu_share 与 cpu_bridge 只能开一个".to_string());
        }
        if self.store.moe.cpu_share {
            if self.cuda.graph {
                return Err(
                    "[store.moe] cpu_share = true 要求 [cuda] graph = false（层内 host submit/sync 不能进图）"
                        .to_string(),
                );
            }
            if self.store.moe.cpu_gpu_experts == 0 {
                return Err("[store.moe] cpu_share 必须给 cpu_gpu_experts > 0".to_string());
            }
            if self.store.moe.cpu_threads > 256 {
                return Err(format!(
                    "[store.moe] cpu_threads = {} 超过 256",
                    self.store.moe.cpu_threads
                ));
            }
        } else if self.store.moe.cpu_bridge {
            if !self.cuda.graph {
                return Err(
                    "[store.moe] cpu_bridge = true 要求 [cuda] graph = true（桥本身不破图）"
                        .to_string(),
                );
            }
            if self.store.moe.cpu_gpu_experts == 0 {
                return Err("[store.moe] cpu_bridge 必须给 cpu_gpu_experts > 0".to_string());
            }
            if self.store.moe.cpu_max_deferred != 0 {
                return Err(
                    "[store.moe] cpu_bridge 不吃 cpu_max_deferred（必须为 0；CPU 区预算用 cpu_bridge_max）"
                        .to_string(),
                );
            }
            if self.store.moe.cpu_bridge_max > 16 * 32 {
                return Err(format!(
                    "[store.moe] cpu_bridge_max = {} 超过 16*32 上限",
                    self.store.moe.cpu_bridge_max
                ));
            }
            if self.store.moe.cpu_threads > 256 {
                return Err(format!(
                    "[store.moe] cpu_threads = {} 超过 256",
                    self.store.moe.cpu_threads
                ));
            }
            let ps = self.store.moe.prefill_cpu_share;
            if !ps.is_finite() || !(0.0..1.0).contains(&ps) {
                return Err(format!(
                    "[store.moe] prefill_cpu_share = {ps} 必须在 [0, 1)（GPU ring 至少要留 1 个专家位）"
                ));
            }
            if ps > 0.0 {
                if self.store.moe.ring_slots < 2 {
                    return Err(format!(
                        "[store.moe] prefill_cpu_share 需要 ring_slots ≥ 2（得 {}）",
                        self.store.moe.ring_slots
                    ));
                }
                if self.store.moe.cpu_math != MoeCpuMath::I8 {
                    return Err(
                        "[store.moe] prefill_cpu_share 只接 cpu_math = \"i8\"（行并行核是 i8）"
                            .to_string(),
                    );
                }
                if !(17..=4096).contains(&self.store.moe.prefill_max_t) {
                    return Err(format!(
                        "[store.moe] prefill_max_t = {} 必须在 [17, 4096]",
                        self.store.moe.prefill_max_t
                    ));
                }
            }
        } else if self.store.moe.cpu_gpu_experts != 0
            || self.store.moe.cpu_max_deferred != 0
            || self.store.moe.cpu_bridge_max != 0
            || self.store.moe.cpu_threads != 0
            || self.store.moe.cpu_math != MoeCpuMath::F32
            || self.store.moe.prefill_cpu_share != 0.0
        {
            return Err(
                "[store.moe] cpu_* 只在 cpu_share / cpu_bridge = true 时有效（不静默忽略）"
                    .to_string(),
            );
        }
        if !self.store.ple.disk_dir.is_empty() {
            return Err("[store.ple] disk_dir 非空 = 磁盘层，未接线".to_string());
        }
        // AWQ 没有全驻留臂：必须开 store.moe（否则会到装载期才报）。
        if self.model.format == ModelFormat::Qwen4
            && self.model.quant == QuantScheme::W4a8
            && !self.store.moe.enabled
        {
            return Err(
                "[model] qwen4 + w4a8 只接 Paged Experts：[store.moe] enabled = true".to_string(),
            );
        }

        // **lm_head 精度下限（2026-12-08 用户裁决）**：最低 q8（int8/F16），
        // 禁止 int4。枚举保留给历史配置解析，但配置门一律拒。
        if matches!(self.model.head_quant, HeadQuant::RtnInt4G32) {
            return Err(
                "[model] head_quant = rtn-int4-g32 已禁用：lm_head 最低 q8（int8/F16）".to_string(),
            );
        }

        // **头/表量化 × 骨架源的约束**(2026-10-28 review):
        //
        // `lm_head.i8q/i8s`(以及表的 q/s)是 **AWQ 源装载期现算的派生键**
        // (`awq_build` 读 bf16 源、写 int8 派生键);纯 safetensors 源不会造它们。
        // 旧行为:整条量化链在 safetensors 档被**静默忽略**(loader 里写死 F16),
        // 配了跟没配一样;现在配置面真生效 ⇒ 必须在 boot 前把配不出来的组合拒掉,
        // 不能让它跑到装载期才报“缺键”。
        if matches!(
            self.model.format,
            ModelFormat::Safetensors | ModelFormat::Qwen4
        ) {
            // Qwen4 的 `Qwen4BankSource` 从 F16 基权重现派生 i8q/i8s
            // （2026-12-06）；只放行 per-row int8，其余头方案仍要 AWQ 源。
            let qwen4_i8_head = self.model.format == ModelFormat::Qwen4
                && matches!(self.model.head_quant, HeadQuant::RtnInt8Row);
            if !matches!(self.model.head_quant, HeadQuant::Off) && !qwen4_i8_head {
                return Err(format!(
                    "[model] head_quant = {:?} 需要 AWQ 源(AWQ 源装载期从 bf16 现算 `lm_head.i8q/i8s`),\
                     format = \"safetensors\" 没有这两个派生键 —— 请设 head_quant = \"off\"\
                     或改用 format = \"awq\"",
                    self.model.head_quant
                ));
            }
            if !matches!(self.model.embed_quant, EmbedQuant::F16) {
                return Err(format!(
                    "[model] embed_quant = {:?} 同样需要 AWQ 源(表的 int8 也是装载期派生键),\
                     format = \"safetensors\" 请保持 embed_quant = \"f16\"",
                    self.model.embed_quant
                ));
            }
        }
        // **前缀缓存份额**:0..=1(0 = 不留缓存设备份额;1 = 可占满设备池)。
        // 越界 = 配置错(算式在 store,静默夹会让"我要 150% 池"变成别的东西)。
        // **前缀无感删除的依赖门**(2026-10-23):删除路径靠**内容寻址**取回旧链,
        // 没有前缀缓存就没有旧链可拼接 ⇒ 开着 `image_evict` 却没开 `prefix_cache`
        // 是"配了但永远不会生效",按静默降级拒启。
        if self.vision.image_evict && !self.store.prefix_cache {
            return Err(
                "[vision] image_evict = true 需要 [store] prefix_cache = true\
                 (删除路径要按内容身份取回旧链,前缀缓存关掉就没有可拼接的旧链)"
                    .to_string(),
            );
        }
        // **磁盘层的配置自洽**(S6):给了配额就必须给目录(否则"要磁盘"变成静默关层);
        // 给了目录但没配额 = 空目录守着不用(允许,但 boot 日志会显示关层)。
        // 目录给多个引擎共用 = 互相扫到对方的块 ⇒ 拒(独占是硬约束)。
        let disk_bytes = self.store.disk_pool_size;
        if disk_bytes > 0 && self.store.disk_pool_dir.trim().is_empty() {
            return Err(format!(
                "[store] 给了磁盘配额({} MiB)却没给 disk_pool_dir —— 要么补目录,要么把配额清零\
                 (静默关层会让「别急着丢」的承诺失效)",
                disk_bytes
            ));
        }
        // **生成预算自洽**（2026-11-17 裁决 A：预留 = 上下文 + 请求 max_tokens）。
        // `max_generation_length = 0` ⇒ 请求的输出上限定死为 0（生成被关死）——
        // 那是配置错误，不是"关掉生成"的开关。
        if self.runtime.max_generation_length == 0 {
            return Err(
                "[runtime] max_generation_length = 0 —— 请求的生成上限被夹到 0（模型只吐空回复）；\
                 要短生成请把请求的 max_tokens 调小，不要把档上限设为 0"
                    .to_string(),
            );
        }
        if self.store.gdn.snap_session_cap == 0 {
            return Err(
                "[store.gdn] snap_session_cap = 0 不再合法:0 会变成\"单会话无限快照\" ⇒ \
                 长会话可吃光缓存池。必须显式给 >= 1 的每会话上限"
                    .to_string(),
            );
        }
        if self.store.gdn.snap_session_device_cap > 0 {
            if self.store.gdn.snap_session_device_cap > self.store.gdn.snap_session_cap {
                return Err(format!(
                    "[store.gdn] snap_session_device_cap={} > snap_session_cap={} \
                     —— 单会话 GPU 上限不能大于该会话的持久快照总上限",
                    self.store.gdn.snap_session_device_cap, self.store.gdn.snap_session_cap
                ));
            }
            if self.store.gdn.snap_session_device_cap > self.store.gdn.snap_device_slots {
                return Err(format!(
                    "[store.gdn] snap_session_device_cap={} > snap_device_slots={} \
                     —— 单会话 GPU 上限不能超过全局设备槽数",
                    self.store.gdn.snap_session_device_cap, self.store.gdn.snap_device_slots
                ));
            }
            if self.vision.image_evict
                && self.store.gdn.snap_session_device_cap < self.store.gdn.snap_tail_keep
            {
                return Err(format!(
                    "[store.gdn] snap_session_device_cap={} < snap_tail_keep={} \
                     —— image_evict 要求连续 Tail 全部落在 GPU；请提高单会话 GPU 上限或降低 tail",
                    self.store.gdn.snap_session_device_cap, self.store.gdn.snap_tail_keep
                ));
            }
        }
        // **合批上限的自洽门**(B5.1;2026-10-20):批 = 每会话一行 GDN 状态,
        // 且 M1 的页表按行铺(无选择层视图)。任一不成立 ⇒ 拒启(不许"配了
        // 但静默退回串行")。
        if self.runtime.max_batch > 1 {
            if self.runtime.max_concurrency < self.runtime.max_batch {
                return Err(format!(
                    "[runtime] max_concurrency({}) < max_batch({})—— 合批每会话要一格 GDN 状态",
                    self.runtime.max_concurrency, self.runtime.max_batch
                ));
            }
            if self.kvmem.select_decode {
                return Err(
                    "[runtime] max_batch > 1 与 [kvmem] select_decode 不共戴天                     (M1 合批页表按行铺,不做选择层视图)"
                        .into(),
                );
            }
        }
        // 准入姿态：坏值必须在 boot 前拒（env 收编后的单一解析点）。
        self.runtime.parse_admission_on_full()?;
        // **`max_concurrency` 是"同时推进"的唯一用户旋钮**：0 拒启。
        if self.runtime.max_concurrency == 0 {
            return Err(
                "[runtime] max_concurrency = 0 —— 它是「同时推进的 turn 上限」的唯一旋钮\
                 （服务面 permit / 引擎槽位 / GDN 行都从它派生）；请写 ≥ 1"
                    .to_string(),
            );
        }
        // **FI 单图烘 plan 的上界律**(2026-10-18 W3):喂进去的 `ctx_total` 被烘死
        // ⇒ 图自携的表按该上界枚举工作项;若真实 ctx 超过它,运行期算出的 chunk 数
        // 会超过表里的工作项数 ⇒ partial 行 stride 错(设计卷 §2.2 的 V1 形态,
        // 实测 T=8 max|Δ|=1.39)。**只许上界 ≥ 任何可能 ctx**,这里 fail-fast。
        // 单图烘 plan 档必须"图不烘表"(否则回放那次 memcpy 把同步进去的表盖掉
        // ⇒ 又回 inert 表)。2026-10-27:`fi_plan_bake`/`fi_plan_restore` 两布尔
        // 已收成一个 `fi_plan` 枚举(原 validate 在此强制二者互反)。
        // **W5 意图配套门**（2026-10-18）：FI 臂只有"图内臂"一种承载（核留图内 +
        // `ctx_total` 烘上界 + 表由 `fi_plan_sync` 窗外刷）。缺上界 ⇒ 捕获期会拿
        // **占位 ctx** 烘表（文本连贯但错，历史踩过）⇒ 响亮拒绝，不给静默错值。
        // **prefill 窗口**：只服务“前缀命中后的追加 turn”，且不能与
        // `select_partial` 的宿主占位符视图混用（两套过去视图语义）。
        if self.kvmem.prefill_window_tokens > 0 {
            if self.kvmem.select_partial {
                return Err("[kvmem] prefill_window_tokens 与 select_partial 不共存：\
                     后者已有自己的稀疏视图/宿主占位符语义。请二选一。"
                    .to_string());
            }
            if !self.store.prefix_cache {
                return Err(
                    "[kvmem] prefill_window_tokens > 0 需要 [store] prefix_cache = true\
                     （窗口只对前缀命中的追加 turn 生效，冷 prefill 不裁）。"
                        .to_string(),
                );
            }
        }
        // **部分驻留 × 投机 = 视图化 verify 档**(2026-10-23):
        // `select_partial` 下沉过的块在会话链上是宿主占位符;verify 必须走
        // **逐行视图页表**(`exec/spec.rs::verify_view_tables`)。第一版只实现
        // v2 臂;FI/XQA 的逐行页表未实现 ⇒ 响亮拒,不静默跑错。
        if self.kvmem.select_partial {
            if !matches!(self.kernel.decode_arm, DecodeArm::OwlV2) {
                return Err(
                    "[kvmem] select_partial = true 目前只支持 [kernel] decode_arm = \"owlv2\":\
                     FI/XQA 的页表直接读会话链,遇宿主占位符会 CUDA 700 + 上下文毒化。\
                     请改 v2(或关 select_partial)。"
                        .to_string(),
                );
            }
            if self.spec.depth > 0 && matches!(self.kernel.verify_arm, VerifyArm::Xqa) {
                return Err("[kvmem] select_partial = true 与 [spec] depth > 0 不支持 \
                     verify_arm = \"xqa\"(视图页表未实现)。\
                     请改 v2 或 fi(或关 select_partial / 关投机)。"
                    .to_string());
            }
        }

        // **臂 × FI 前置件的一致性门**(2026-10-21 单键化):FI 臂(verify/decode
        // 任一)只有在 `fi_plan = "baked"` 在场时才能捕获(图内臂 + 窗外刷表)。
        // 拒启而不是自动补 —— 静默补一个上界会让 `ctx_total` 烘错。
        for (key, uses_fi) in [
            ("verify_arm", self.kernel.verify_arm.uses_fi()),
            ("decode_arm", self.kernel.decode_arm.uses_fi()),
        ] {
            if uses_fi && !self.kernel.fi_plan.bakes() {
                return Err(format!(
                    "[kernel] {key} = \"fi\" 需要 `fi_plan = \"baked\"`\
                     (FI 核只能走图内臂 + 窗外刷表:上界恒 = max_context_length)"
                ));
            }
        }
        if self.kernel.fi_plan.bakes() && !self.kernel.fi_cuda_graph {
            return Err(
                "[kernel] fi_plan = \"baked\" 需要 fi_cuda_graph = true（图档瓦让 plan 形状对 ctx 恒定，                 单图才可能服务任意 ctx）"
                    .to_string(),
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_全缺省() {
        let c = OwlConfig::default();
        assert_eq!(c.server.bind, "127.0.0.1:8135");
        assert_eq!(c.runtime.max_context_length, 4096);
        assert_eq!(c.model.format, ModelFormat::Safetensors);
        assert!(c.store.prefix_cache);
        assert_eq!(c.sampling.mode, SamplerMode::Sampling);
        assert!(c.kernel.qkv_fuse && c.kernel.gdn_fused_decode);
        assert!(!c.cuda.graph_flags.upload);
        assert!(c.cuda.graph);
    }

    /// `[agent]` 已解散(2026-10-21):会话面 → `[runtime]`、模板/工具面 → `[server]`。
    #[test]
    fn 会话与模板面缺省与账外键() {
        let c = OwlConfig::default();
        assert!(c.server.template_path.is_none());
        assert_eq!(c.runtime.max_generation_length, 32768);
        assert_eq!(
            c.server.template_vars, "",
            "空 = 自动找快照旁的 chat_template.toml"
        );
        // 账外键 / 非法枚举 = 拒启(deny_unknown_fields + 严格枚举)
        assert!(OwlConfig::from_toml_str("[server]\ntemplate_pathz = \"x\"").is_err());
        // **模板变量不再是引擎配置键**（2026-11-16 用户裁决）
        assert!(
            OwlConfig::from_toml_str("[server]\ntool_call_format = \"yaml\"").is_err(),
            "模板变量必须去 chat_template.toml"
        );
        let c = OwlConfig::from_toml_str(
            "[runtime]\nmax_generation_length = 32768\n\
             [server]\ntemplate_vars = \"/tmp/ct.toml\"\n",
        )
        .expect("合法键应通过");
        assert_eq!(c.server.template_vars, "/tmp/ct.toml");
        assert_eq!(c.runtime.max_generation_length, 32768);
        // **会话面旧键已退役**（2026-11-16 原始算法：会话数不设上限、身份 = 内容身份）
        for k in ["max_sessions", "implicit_session"] {
            let src = format!("[runtime]\n{k} = 1\n");
            assert!(
                OwlConfig::from_toml_str(&src).is_err(),
                "{k} 必须被 unknown-field 拒启"
            );
        }
        // 旧段 = 响亮退役提示
        let e =
            OwlConfig::from_toml_str("[agent]\ntool_call_format = \"xml\"\n").expect_err("必须拒");
        assert!(e.contains("[agent]"), "拒语应点名段: {e}");
    }

    #[test]
    fn 枚举严格_非法值拒() {
        assert!(OwlConfig::from_toml_str("[model]\nformat = \"awq27bb\"").is_err());
        assert!(OwlConfig::from_toml_str("[sampling]\nmode = \"greedy1\"").is_err());
        assert!(OwlConfig::from_toml_str("[store]\nprefix_cache = \"nope\"").is_err());
    }

    #[test]
    fn 账外键拒_deny_unknown() {
        assert!(OwlConfig::from_toml_str("[model]\nformatz = \"awq\"").is_err());
        assert!(OwlConfig::from_toml_str("[no such module]\nx = 1").is_err());
        // 2026-11-16:`int8_prefill_sync` 删除;同日根因修复(GDN 表同流)后,
        // 末块栅栏本身也已删除 —— 不再有任何运行时 sync。
        // 旧档写这个键 = 响亮拒启(不许静默继承/忽略)。
        let e = OwlConfig::from_toml_str("[runtime]\nint8_prefill_sync = false\n")
            .expect_err("已删键必须拒启");
        assert!(e.contains("int8_prefill_sync"), "拒语应点名旧键: {e}");
    }

    /// **主干量化方案**(2026-10-17 由 `w4a8: bool` 升格):缺省 = w4a16
    /// (今天行为);合法值两档;非法值**结构化拒**;**退役键 `w4a8` 响亮拒**
    /// —— 拒语要点名新键与值域(可行动,不是一律 unknown field)。
    #[test]
    fn quant_scheme_枚举与退役键门() {
        assert_eq!(OwlConfig::default().model.quant, QuantScheme::W4a16);
        let c =
            OwlConfig::from_toml_str("[model]\nformat = \"awq\"\nquant = \"w4a8\"").expect("a8 档");
        assert_eq!(c.model.quant, QuantScheme::W4a8);
        let c = OwlConfig::from_toml_str("[model]\nquant = \"w4a16\"").expect("a16 档");
        // a8 布局只对 AWQ 源成立:纯 HF 目录 × w4a8 = 组合门拒(2026-10-30)
        let e = OwlConfig::from_toml_str("[model]\nformat = \"safetensors\"\nquant = \"w4a8\"")
            .expect_err("裸目录 × w4a8 必须拒");
        assert!(e.contains("awq"), "拒语应点名正确格式: {e}");
        assert_eq!(c.model.quant, QuantScheme::W4a16);
        let e = OwlConfig::from_toml_str("[model]\nquant = \"w4a9\"").expect_err("非法档拒");
        assert!(e.contains("w4a9"), "拒语应带现场: {e}");
        for old in ["[model]\nw4a8 = true", "[model]\nw4a8 = false"] {
            let e = OwlConfig::from_toml_str(old).expect_err("退役键必须拒(开/关同罪)");
            assert!(
                e.contains("退役键") && e.contains("quant = \"w4a8\""),
                "拒语应点名新键: {e}"
            );
        }
    }

    /// `allowed_ops` 已退役:旧档必须**响亮拒**并指向 tag filter / `tag_wildcard`。
    #[test]
    fn allowed_ops_退役键响亮拒() {
        let e = OwlConfig::from_toml_str("[kernel]\nallowed_ops = []\n")
            .expect_err("旧 allowed_ops 必须拒");
        assert!(e.contains("退役键") && e.contains("tag_wildcard"), "{e}");
    }

    /// `vram_target` 更名为 `vram_budget`:旧键必须响亮拒并指向新键。
    #[test]
    fn vram_target_退役键指向_vram_budget() {
        let e = OwlConfig::from_toml_str("[store]\nvram_target = 0.99\n")
            .expect_err("旧 vram_target 必须拒");
        assert!(e.contains("退役键") && e.contains("vram_budget"), "{e}");
    }

    /// **合批上限自洽门**(B5.1):gdn_slots 不足 / 与 TP / 选择层互斥 ⇒ 拒启
    /// （顺带覆盖 `admission_on_full` 的三种形态解析）
    #[test]
    fn admission_on_full_parses_three_forms_and_rejects_bad() {
        use super::AdmissionOnFullCfg;
        let mut cfg = OwlConfig::default();
        assert_eq!(
            cfg.runtime.parse_admission_on_full(),
            Ok(AdmissionOnFullCfg::Reject)
        );
        cfg.runtime.admission_on_full = "queue".into();
        assert_eq!(
            cfg.runtime.parse_admission_on_full(),
            Ok(AdmissionOnFullCfg::Queue {
                max_wait_ms: 30_000
            })
        );
        cfg.runtime.admission_on_full = "queue:1500".into();
        assert_eq!(
            cfg.runtime.parse_admission_on_full(),
            Ok(AdmissionOnFullCfg::Queue { max_wait_ms: 1500 })
        );
        cfg.runtime.admission_on_full = "queue:abc".into();
        assert!(cfg.runtime.parse_admission_on_full().is_err());
        cfg.runtime.admission_on_full = "reject:1".into();
        assert!(cfg.runtime.parse_admission_on_full().is_err());
        // validate 必须复用同一解析（坏值 boot 前拒）。
        cfg.runtime.admission_on_full = "nope".into();
        assert!(cfg.validate().is_err(), "坏值必须被 validate 拒");
    }

    /// **TTFT 超期动作**：缺省静默（ignore）；warn / stop 可显式选；坏值拒启。
    #[test]
    fn ttft_on_expire_defaults_to_ignore_and_parses_warn_stop() {
        use super::TtftOnExpire;
        assert_eq!(
            OwlConfig::default().runtime.ttft_on_expire,
            TtftOnExpire::Ignore
        );
        let c = OwlConfig::from_toml_str("[runtime]\nttft_on_expire = \"warn\"\n").expect("warn");
        assert_eq!(c.runtime.ttft_on_expire, TtftOnExpire::Warn);
        let c = OwlConfig::from_toml_str("[runtime]\nttft_on_expire = \"stop\"\n").expect("stop");
        assert_eq!(c.runtime.ttft_on_expire, TtftOnExpire::Stop);
        let e = OwlConfig::from_toml_str("[runtime]\nttft_on_expire = \"nope\"\n")
            .expect_err("坏值必须拒启");
        assert!(e.contains("ttft_on_expire"), "拒语应点名键: {e}");
    }

    #[test]
    fn max_concurrency_derives_batch_and_gdn_slots() {
        let c = OwlConfig::from_toml_str("[runtime]\nmax_concurrency = 2\n").expect("合法并发档");
        assert_eq!(c.runtime.max_batch, 2, "max_batch 由 max_concurrency 派生");
        assert_eq!(
            c.store.gdn.gdn_slots, 2,
            "gdn_slots 由 max_concurrency 派生"
        );
        // max_batch 不再是 TOML 键
        assert!(OwlConfig::from_toml_str("[runtime]\nmax_batch = 2\n").is_err());
        // 超卖档强制串行（选择层视图与合批不共戴）
        assert!(
            OwlConfig::from_toml_str(
                "[runtime]\nmax_concurrency = 2\n[kvmem]\nselect_decode = true\n"
            )
            .is_err(),
            "max_concurrency>1 + 选择层视图应拒"
        );
    }

    /// **`max_generation_length = 0` 拒启**（2026-11-17 A：请求上限被夹到 0 = 空回复）。
    #[test]
    fn validate_rejects_zero_max_generation_length() {
        let e = OwlConfig::from_toml_str("[runtime]\nmax_generation_length = 0\n")
            .expect_err("max_generation_length = 0 必须拒启");
        assert!(e.contains("max_generation_length"), "拒语应点名键: {e}");
        OwlConfig::from_toml_str("[runtime]\nmax_generation_length = 8192\n").expect("正数合规");
    }

    /// **`max_concurrency` = 同时推进的唯一用户旋钮**；gdn_slots/max_batch 派生。
    #[test]
    fn max_concurrency_is_the_only_concurrency_truth() {
        let e = OwlConfig::from_toml_str("[runtime]\nmax_concurrency = 0\n")
            .expect_err("max_concurrency = 0 必须拒启");
        assert!(e.contains("max_concurrency"), "拒语应点名键: {e}");
        let c = OwlConfig::from_toml_str("[runtime]\nmax_concurrency = 8\n").expect("8 合规");
        assert_eq!(c.store.gdn.gdn_slots, 8);
        assert_eq!(c.runtime.max_batch, 8);
        assert!(
            OwlConfig::from_toml_str("[store.gdn]\ngdn_slots = 1\n").is_err(),
            "gdn_slots 不再是 TOML 键"
        );
        OwlConfig::default().validate().expect("缺省档合规");
    }

    /// **注意力臂单键化(2026-10-21)**:verify/decode 各**一个**枚举值。
    ///
    /// 为什么钉这个门:旧面是三个/两个布尔 + 图层里一段明文 `if` 顺序 ⇒
    /// `verify_fi = true` 配上缺省的 `verify_v2 = true` 是**可表示**的配置,
    /// 而实际跑的是 v2(FI 整条臂白开,只有 boot 的 `臂事实` 能看出来)。
    /// 本门三条:①枚举字面量 ②旧布尔键**拒启**(不再有第二套接口)
    /// ③`fi` 臂缺 `fi_plan_bake` 拒启(不是静默补上界)。
    #[test]
    fn attn_arm_is_single_valued() {
        use VerifyArm::{Fi, OwlV2, Xqa};
        let arm =
            |t: &str| -> VerifyArm { toml::from_str::<KernelCfg>(t).expect("解析").verify_arm };
        assert_eq!(arm(""), OwlV2, "缺省 = owlv2(生产基线零变化)");
        assert_eq!(arm("verify_arm = \"owlv2\""), OwlV2);
        assert_eq!(arm("verify_arm = \"fi\""), Fi);
        assert_eq!(arm("verify_arm = \"xqa\""), Xqa);
        // 旧臂名已退役：`v2` 改成 `owlv2`，`prefill` 不是 verify 臂。
        for old in [
            "[kernel]\ndecode_arm = \"v2\"\n",
            "[kernel]\nverify_arm = \"prefill\"\n",
        ] {
            let e = OwlConfig::from_toml_str(old).expect_err("旧臂名必须拒启");
            assert!(
                e.contains("unknown variant"),
                "旧臂名拒语应点 unknown variant: {e}"
            );
        }
        // 旧面:三布尔键已被 deny_unknown_fields 拒绝(响亮,不是静默忽略)
        for old in [
            "verify_v2 = false",
            "verify_fi = true",
            "verify_xqa = false",
        ] {
            let e = OwlConfig::from_toml_str(&format!("[kernel]\n{old}\n"))
                .expect_err("旧布尔键必须拒启");
            assert!(e.contains("unknown field"), "拒语应点名账外键: {e}");
        }
        // decode 侧同律
        assert_eq!(
            toml::from_str::<KernelCfg>("decode_arm = \"owlv2\"")
                .expect("解析")
                .decode_arm,
            DecodeArm::OwlV2
        );
        // `fi` 臂 = 图内臂 + 窗外刷表 ⇒ 缺上界拒启(不静默补)
        let e = OwlConfig::from_toml_str("[kernel]\nverify_arm = \"fi\"\n")
            .expect_err("fi 臂缺 fi_plan=baked 必须拒");
        assert!(e.contains("fi_plan"), "拒语应指向缺件: {e}");
        let e = OwlConfig::from_toml_str("[kernel]\ndecode_arm = \"fi\"\n")
            .expect_err("decode fi 臂缺 fi_plan=baked 必须拒");
        assert!(e.contains("fi_plan"), "拒语应指向缺件: {e}");
        // 配上就过(与生产 spec-dflash 档同形)
        OwlConfig::from_toml_str(
            "[kernel]\nverify_arm = \"fi\"\ndecode_arm = \"fi\"\n             fi_cuda_graph = true\nfi_plan = \"baked\"\n",
        )
        .expect("fi 臂 + 两件套 = 合规");
    }

    /// **部分驻留 × 投机 = v2/fi 双臂**(2026-10-27 放开 fi):视图化 verify
    /// 原本只接了 v2(逐行 `bt8`);FI 的页表通道是 `fi_indices` 单链 +
    /// `ctx_total`,换成视图链即可 ⇒ 实测 verify 每轮 51 → 24 ms。
    /// XQA 的视图页表仍未实现 ⇒ 只拒它。
    #[test]
    fn select_partial_spec_rejects_only_xqa_verify() {
        let base = "[kvmem]\nselect_partial = true\nselect_decode = true\n\
                    [spec]\ndepth = 7\n";
        OwlConfig::from_toml_str(&format!(
            "{base}[kernel]\nverify_arm = \"owlv2\"\ndecode_arm = \"owlv2\"\n"
        ))
        .expect("partial + spec + v2/v2 = 合规(视图化 verify)");
        OwlConfig::from_toml_str(&format!(
            "{base}[kernel]\nverify_arm = \"fi\"\ndecode_arm = \"owlv2\"\n\
             fi_plan = \"baked\"\nfi_cuda_graph = true\n"
        ))
        .expect("partial + spec + fi verify = 合规(2026-10-27 接通视图链)");
        let e = OwlConfig::from_toml_str(&format!(
            "{base}[kernel]\nverify_arm = \"owlv2\"\ndecode_arm = \"fi\"\n\
             fi_plan = \"baked\"\nfi_cuda_graph = true\n"
        ))
        .expect_err("partial + spec + fi decode 必须拒启");
        assert!(
            e.contains("owlv2") && e.contains("select_partial"),
            "拒语要可行动: {e}"
        );
        // 关掉投机 = 合法(实测 8192 decode 40.2 t/s)
        let no_spec = base.replace("depth = 7", "depth = 0");
        OwlConfig::from_toml_str(&no_spec).expect("partial + 无投机 = 合规");
        // 关掉 partial 只留视图 = 合法(实测 8192 decode 35.1 t/s)
        OwlConfig::from_toml_str("[kvmem]\nselect_decode = true\n[spec]\ndepth = 7\n")
            .expect("视图 + 投机 = 合规");
    }

    /// **A4 收口(2026-10-19)**:`lrfu:λ` 解析回配置面。
    ///
    /// 病根 = 配置枚举只落 `lru|lrfu`(单元枚举),λ 固定 0.9 ⇒ 文档写的
    /// `lrfu:0.8` 在 `deny_unknown_fields` 下**直接拒启**(配置面/实现两边不一致)。
    /// 本门钉三条:①三档字面量 ②λ 真传下去 ③非法值(boot 边界)响亮拒。
    #[test]
    fn evict_policy_parses_lambda() {
        let get = |toml: &str| -> EvictPolicyCfg {
            toml::from_str::<KvmemCfg>(toml).expect("解析").evict_policy
        };
        assert_eq!(get(""), EvictPolicyCfg::Lru, "缺省 = lru");
        assert_eq!(get("evict_policy = \"lru\""), EvictPolicyCfg::Lru);
        assert_eq!(
            get("evict_policy = \"lrfu\""),
            EvictPolicyCfg::Lrfu { lambda: 0.9 }
        );
        assert_eq!(
            get("evict_policy = \"lrfu:0.8\""),
            EvictPolicyCfg::Lrfu { lambda: 0.8 },
            "λ 必须真进枚举(旧版这里直接拒)"
        );
        assert_eq!(
            get("evict_policy = \"lrfu:0.25\""),
            EvictPolicyCfg::Lrfu { lambda: 0.25 }
        );
        // λ 边界与拼写错 = 结构化拒(不许静默落 lru / 0.9)
        for bad in [
            "[kvmem]\nevict_policy = \"lru:0.5\"",
            "[kvmem]\nevict_policy = \"lrfu:0\"",
            "[kvmem]\nevict_policy = \"lrfu:1\"",
            "[kvmem]\nevict_policy = \"lrfu:1.5\"",
            "[kvmem]\nevict_policy = \"lrfu:-0.1\"",
            "[kvmem]\nevict_policy = \"lrfu:x\"",
            "[kvmem]\nevict_policy = \"LRFU\"",
            "[kvmem]\nevict_policy = \"\"",
        ] {
            let e = OwlConfig::from_toml_str(bad).expect_err("必须拒");
            assert!(e.contains("evict_policy"), "拒语应点名键: {e}");
        }
    }

    #[test]
    fn 正语义分派与合法文件() {
        let c = OwlConfig::from_toml_str(
            "[kernel]\nqkv_fuse = false\ngdn_fused_decode_v2 = false\n[runtime]\nmax_concurrency = 1\n",
        )
        .expect("合法文件应通过");
        assert!(!c.kernel.qkv_fuse);
        assert!(!c.kernel.gdn_fused_decode_v2);
        assert_eq!(c.store.gdn.gdn_slots, 1);
    }
}

#[cfg(test)]
mod retired_runtime_keys {
    use super::*;

    /// **2026-11-16 第三批退役键**：`slice_every` / `slice_tokens`（相位节奏
    /// 收成内核常数 `sched_policy::SLICE_EVERY`；片长 = 引擎的正常 prefill 步）。
    #[test]
    fn phase_slice_keys_are_retired() {
        for k in ["slice_every", "slice_tokens"] {
            let src = format!("[runtime]\n{k} = 8\n");
            let e = OwlConfig::from_toml_str(&src).expect_err("退役键必须拒启");
            assert!(
                e.contains("unknown field") || e.contains(k),
                "拒语应点名键: {e}"
            );
        }
        // 健康档不受影响（相位策略全在引擎）
        OwlConfig::from_toml_str("[runtime]\nmax_context_length = 128\n").expect("合法档");
    }

    /// **2026-11-16 第二批退役键**：`queue_wait_ms`（并入 `admission_on_full`）、
    /// `keepalive_ms`（传输层定值）、`prefill_tail_merge`（引擎定值 0）、
    /// `gpu_min_free_ratio` / `gap_reserve_factor`（引擎定值）。
    #[test]
    fn retired_runtime_keys_are_rejected() {
        for k in [
            "queue_wait_ms",
            "keepalive_ms",
            "prefill_tail_merge",
            "gpu_min_free_ratio",
            "gap_reserve_factor",
            "slice_every",
            "slice_tokens",
        ] {
            let src = format!("[runtime]\n{k} = 1\n");
            assert!(
                OwlConfig::from_toml_str(&src).is_err(),
                "{k} 必须被 unknown-field 拒启（已删/已派生）"
            );
        }
        OwlConfig::from_toml_str("[runtime]\nmax_context_length = 128\n").expect("合法档");
    }
}

#[cfg(test)]
mod retired_pool_keys {
    use super::*;

    /// **2026-11-16 第四批退役键**（`[store]`）：三个“删键默认开”的开关 ——
    /// 末段页对齐 / 消息边界快照 / 删图锚点快照。它们都是**正确性资产**
    /// （没有它们就丢复用面），门由消费者/几何导出，不再作操作员旋钮。
    #[test]
    fn snapshot_default_on_knobs_are_retired() {
        for k in [
            "prefill_align_tail",
            "snap_msg_boundary",
            "snap_evict_anchor",
        ] {
            let src = format!("[store]\n{k} = true\n");
            let e = OwlConfig::from_toml_str(&src).expect_err("退役键必须拒启");
            assert!(
                e.contains("unknown field") || e.contains(k),
                "{k} 拒语应点名键: {e}"
            );
        }
        OwlConfig::from_toml_str("[runtime]\nmax_concurrency = 1\n").expect("健康档");
        // 消费者门仍在：关 prefix_cache / snap_device_slots=0 即自然退化（不需要开关）
        let c = OwlConfig::from_toml_str(
            "[store.gdn]\nsnap_device_slots = 0\n[store]\nprefix_cache = false\n",
        )
        .expect("合法档");
        assert_eq!(c.store.gdn.snap_device_slots, 0);
        assert!(!c.store.prefix_cache);
    }

    /// **2026-11-18 v4 退役键**（`[store.gdn]`）：拍摄节流 / 消息间距 /
    /// 切块最小步长 / 旧“最近 K 条 + 结构保留位”。旧键必须 unknown-field
    /// 拒启，不能留成静默 no-op。容量/角色键 `snap_device_slots` /
    /// `snap_session_cap` / `snap_tail_keep` 保留。
    #[test]
    fn snapshot_policy_knobs_are_retired() {
        for k in [
            "snap_decode_stride",
            "snap_msg_min_gap",
            "snap_msg_min_span",
            "snap_msg_recent",
            "snap_structural_reserve",
        ] {
            let src = format!("[store.gdn]\n{k} = 1\n");
            let e = OwlConfig::from_toml_str(&src).expect_err("退役键必须拒启");
            assert!(
                e.contains("unknown field") || e.contains(k),
                "{k} 拒语应点名键: {e}"
            );
        }
        let c = OwlConfig::from_toml_str(
            "[store.gdn]\nsnap_device_slots = 4\nsnap_session_cap = 30\nsnap_tail_keep = 12\n",
        )
        .expect("容量/角色键仍是合法档");
        assert_eq!(c.store.gdn.snap_device_slots, 4);
        assert_eq!(c.store.gdn.snap_session_cap, 30);
        assert_eq!(c.store.gdn.snap_tail_keep, 12);
        let d = OwlConfig::from_toml_str("[store.gdn]\nsnap_device_slots = 4\n").expect("默认档");
        assert_eq!(d.store.gdn.snap_session_cap, 30);
        assert_eq!(d.store.gdn.snap_tail_keep, 12);
        assert_eq!(d.store.gdn.snap_session_device_cap, 0);
    }

    /// 单会话 GPU 快照上限：可解析，且 > 全局槽 / > 会话总上限 /
    /// image_evict 下 < tail 都必须响亮拒。
    #[test]
    fn snap_session_device_cap_is_validated() {
        let ok = OwlConfig::from_toml_str(
            "[store.gdn]\nsnap_device_slots = 8\nsnap_session_cap = 30\n             snap_tail_keep = 6\nsnap_session_device_cap = 8\n",
        )
        .expect("8 <= 8/30/6 ⇒ 合法");
        assert_eq!(ok.store.gdn.snap_session_device_cap, 8);

        for (extra, want) in [
            (
                "snap_device_slots = 8\nsnap_session_device_cap = 9\n",
                "snap_device_slots",
            ),
            (
                "snap_device_slots = 32\nsnap_session_device_cap = 31\n",
                "snap_session_cap",
            ),
        ] {
            let src = format!("[store.gdn]\nsnap_session_cap = 30\nsnap_tail_keep = 6\n{extra}");
            let e = OwlConfig::from_toml_str(&src).expect_err("非法上限必须拒");
            assert!(e.contains(want), "拒语应点名 {want}: {e}");
        }

        let e = OwlConfig::from_toml_str(
            "[store.gdn]\nsnap_device_slots = 8\nsnap_session_cap = 30\n             snap_tail_keep = 6\nsnap_session_device_cap = 4\n             [vision]\nimage_evict = true\n",
        )
        .expect_err("image_evict 下 GPU 上限 < tail 必须拒");
        assert!(
            e.contains("snap_session_device_cap") && e.contains("snap_tail_keep"),
            "{e}"
        );
    }

    /// **2026-11-23 重命名**：旧键不保留兼容，直接拒并点名新名。
    #[test]
    fn old_snapshot_knobs_are_rejected() {
        for (old, new) in [
            ("snap_max", "snap_device_slots"),
            ("snap_tail", "snap_tail_keep"),
        ] {
            let src = format!("[store.gdn]\n{old} = 6\n");
            let e = OwlConfig::from_toml_str(&src).expect_err("旧键必须拒");
            assert!(e.contains(old) && e.contains(new), "{old} 拒语: {e}");
        }
    }

    /// **2026-11-24 重命名**：`[store] disk_dir` 旧键必须拒并点名新键。
    #[test]
    fn old_disk_dir_key_is_rejected() {
        let e =
            OwlConfig::from_toml_str("[store]\ndisk_dir = \"/tmp/owl\"\n").expect_err("旧键必须拒");
        assert!(
            e.contains("disk_dir") && e.contains("disk_pool_dir"),
            "拒语应点名旧/新键: {e}"
        );
    }

    #[test]
    fn validate_rejects_zero_snap_session_cap() {
        let e = OwlConfig::from_toml_str("[store.gdn]\nsnap_session_cap = 0\n")
            .expect_err("snap_session_cap = 0 必须拒启(0 不是无限)");
        assert!(
            e.contains("snap_session_cap") && e.contains("0"),
            "拒语应点名 0: {e}"
        );
    }
}

#[cfg(test)]
mod tp_ar_tests {
    use super::*;

    /// `tp_ar` 四档:缺省 stage-reduce;非缺省需 TP;字面量严格(打错 = 拒启)。
    #[test]
    fn tp_ar_defaults_to_stage_reduce_and_requires_tensor() {
        let c = OwlConfig::from_toml_str("[runtime]\nmax_context_length = 128\n").expect("解析");
        assert_eq!(
            c.parallel.tp_ar,
            TpArMode::StageReduce,
            "缺省必须 stage-reduce(逐字节旧行为)"
        );
        let e = OwlConfig::from_toml_str("[parallel]\ntp_ar = \"barrier-pull\"\n")
            .expect_err("单卡必须拒");
        assert!(e.contains("tensor"), "拒语应点名 tensor: {e}");
        let c = OwlConfig::from_toml_str(
            "[parallel]\nmode = \"tensor\"\ndevice = [\"41:00.0\", \"42:00.0\"]\ntp_ar = \"barrier-pull\"\n",
        )
        .expect("TP2 + barrier-pull 合法");
        assert_eq!(c.parallel.tp_ar, TpArMode::BarrierPull);
        assert!(c.parallel.tp_ar.uses_fused() && c.parallel.tp_ar.uses_ar2());
        assert!(!TpArMode::StageReduce.uses_fused() && !TpArMode::FusedRendezvous.uses_ar2());
        let c = OwlConfig::from_toml_str(
            "[parallel]\nmode = \"tensor\"\ndevice = [\"41:00.0\", \"42:00.0\"]\ntp_ar = \"barrier-push\"\n",
        )
        .expect("TP2 + barrier-push 合法");
        assert_eq!(c.parallel.tp_ar, TpArMode::BarrierPush);
        assert!(c.parallel.tp_ar.uses_ar2() && c.parallel.tp_ar.uses_ar2_push());
        assert!(!TpArMode::BarrierPull.uses_ar2_push() && !TpArMode::StageReduce.uses_ar2_push());
    }

    /// 旧四布尔(含已退役的 push / one_stage)必须**响亮拒**,不留第二套接口。
    #[test]
    fn retired_tp_switches_are_rejected() {
        for (key, val) in [
            ("tp_push", "true"),
            ("tp_one_stage", "true"),
            ("tp_ar_fused", "true"),
            ("tp_ar2", "true"),
        ] {
            let e = OwlConfig::from_toml_str(&format!("[parallel]\n{key} = {val}\n"))
                .expect_err("退役键必须拒");
            assert!(e.contains("退役"), "{key} 拒语应点名退役: {e}");
        }
    }
}

#[cfg(test)]
mod mtp_draft_vocab_tests {
    use super::*;

    /// `[spec] mtp_draft_vocab` 三档：缺省 `auto`；字面量严格；退役/打错 = 拒。
    #[test]
    fn mtp_draft_vocab_defaults_to_auto_and_parses_three_modes() {
        let c = OwlConfig::from_toml_str("[runtime]\nmax_context_length = 128\n").expect("解析");
        assert_eq!(
            c.spec.mtp_draft_vocab,
            MtpDraftVocab::Auto,
            "缺省必须 auto（≡ W22 的 52% 出厂档）"
        );
        assert!(c.spec.mtp_draft_vocab.is_auto());
        for (lit, want) in [
            ("auto", MtpDraftVocab::Auto),
            ("en", MtpDraftVocab::En),
            ("full", MtpDraftVocab::Full),
        ] {
            let c = OwlConfig::from_toml_str(&format!("[spec]\nmtp_draft_vocab = \"{lit}\"\n"))
                .unwrap_or_else(|e| panic!("{lit} 应可解析: {e}"));
            assert_eq!(c.spec.mtp_draft_vocab, want, "{lit}");
        }
        let e = OwlConfig::from_toml_str("[spec]\nmtp_draft_vocab = \"cjk\"\n")
            .expect_err("未知字面量必须拒");
        assert!(e.contains("mtp_draft_vocab"), "拒语应点名键: {e}");
    }
}

#[cfg(test)]
mod mtp_head_rows_tests {
    use super::*;

    /// `[spec] mtp_head_rows`：缺省 0（全表，旧档逐字节不变）；显式值原样进配置。
    ///
    /// 值域（`0 < N < vocab`）在 boot 门里判 —— vocab 是装载期事实，配置层
    /// 不该猜；这里只锁"解析不吞键、缺省不变"。
    #[test]
    fn mtp_head_rows_defaults_to_full_table() {
        let c = OwlConfig::from_toml_str("[runtime]\nmax_context_length = 128\n").expect("解析");
        assert_eq!(c.spec.mtp_head_rows, 0, "缺省必须 0 = 全表");
        let c = OwlConfig::from_toml_str("[spec]\nmtp_head_rows = 32768\n").expect("解析");
        assert_eq!(c.spec.mtp_head_rows, 32_768);
        // 负值/非整数 = 拒（serde 的 usize）
        let e = OwlConfig::from_toml_str("[spec]\nmtp_head_rows = -1\n").expect_err("负值必须拒");
        assert!(e.contains("mtp_head_rows"), "拒语应点名键: {e}");
    }
}

#[cfg(test)]
mod mtp_dense_quant_tests {
    use super::*;

    /// `[spec] mtp_dense_quant`：缺省 `f16`（旧档逐字节不变）；`w4g32` 可解析；
    /// 打错 = 拒（点名键）。
    #[test]
    fn mtp_dense_quant_defaults_to_f16_and_parses_w4g32() {
        let c = OwlConfig::from_toml_str("[runtime]\nmax_context_length = 128\n").expect("解析");
        assert_eq!(c.spec.mtp_dense_quant, MtpDenseQuant::F16, "缺省必须 f16");
        let c = OwlConfig::from_toml_str("[spec]\nmtp_dense_quant = \"w4g32\"\n").expect("解析");
        assert_eq!(c.spec.mtp_dense_quant, MtpDenseQuant::W4G32);
        let e = OwlConfig::from_toml_str("[spec]\nmtp_dense_quant = \"w4a16\"\n")
            .expect_err("未知字面量必须拒");
        assert!(e.contains("mtp_dense_quant"), "拒语应点名键: {e}");
    }
}

#[cfg(test)]
mod tp_comm_tests {
    use super::*;

    /// `tp_comm` 缺省 p2p;host 需 tensor;host 当前只配 v1;字面量严格。
    #[test]
    fn tp_comm_defaults_p2p_and_host_requires_v1_tensor() {
        let c = OwlConfig::from_toml_str("[runtime]\nmax_context_length = 128\n").expect("解析");
        assert_eq!(c.parallel.tp_comm, TpCommMode::P2p, "缺省必须 p2p");
        let e =
            OwlConfig::from_toml_str("[parallel]\ntp_comm = \"host\"\n").expect_err("单卡必须拒");
        assert!(e.contains("tensor"), "拒语应点名 tensor: {e}");
        let c = OwlConfig::from_toml_str(
            "[parallel]\nmode = \"tensor\"\ndevice = [\"41:00.0\", \"42:00.0\"]\ntp_comm = \"host\"\n",
        )
        .expect("TP2 + host 合法");
        assert_eq!(c.parallel.tp_comm, TpCommMode::Host);
        let e = OwlConfig::from_toml_str(
            "[parallel]\nmode = \"tensor\"\ndevice = [\"41:00.0\", \"42:00.0\"]\ntp_comm = \"host\"\ntp_ar = \"fused-rendezvous\"\n",
        )
        .expect_err("host+fused 暂拒");
        assert!(e.contains("stage-reduce"), "拒语应点名 stage-reduce: {e}");
        assert!(OwlConfig::from_toml_str("[parallel]\ntp_comm = \"shm\"\n").is_err());
    }
}

#[cfg(test)]
mod extends_tests {
    use super::*;

    /// 建临时目录/写档(每个用例一个目录;退出前自清)
    fn tmp_dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("owl_cfg_ext_{}_{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        file_loader::create_dir_all(&d).expect("mkdir");
        d
    }
    fn write(p: &Path, body: &str) {
        file_loader::write(p, body).expect("写档");
    }

    /// **extends 数组:按序覆盖(后者胜)** + 相对路径相对**声明它的文件**。
    ///
    /// 语义(用户裁决 2026-10-21):`extends = ["a.toml", "b.toml"]` ⇒ 先 a 后 b,
    /// 同键 b 覆盖 a;随后本文件覆盖全部父辈。子档只写差异即可。
    #[test]
    fn extends_数组按序覆盖_相对路径() {
        let d = tmp_dir("array");
        write(
            &d.join("a.toml"),
            "[runtime]\nmax_context_length = 111\n[store.gdn]\nsnap_device_slots = 1\n",
        );
        write(
            &d.join("b.toml"),
            "[runtime]\nmax_context_length = 222\n[store.gdn]\nsnap_device_slots = 2\n",
        );
        let child = d.join("child.toml");
        write(
            &child,
            "extends = [\"a.toml\", \"b.toml\"]\n\n[runtime]\nmax_concurrency = 1\n",
        );
        let c = OwlConfig::load(None, Some(&child)).expect("load");
        assert_eq!(c.runtime.max_context_length, 222, "后列覆盖前列");
        assert_eq!(c.store.gdn.snap_device_slots, 2, "后列覆盖前列");
        assert_eq!(c.store.gdn.gdn_slots, 1, "自身键生效");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// **图片 gap 预留是引擎定值**（2026-11-16：倍数不再是配置项）：
    /// `GAP_RESERVE_FACTOR = 0.5` ⇒ `max_context_length / 2`；旧键写了即拒启。
    #[test]
    fn gap_reserve_is_engine_fixed() {
        let c = OwlConfig::from_toml_str("[runtime]\nmax_context_length = 262144\n").expect("解析");
        assert_eq!(c.runtime.gap_reserve_tokens(), 131_072, "0.5 × 262144");
        assert_eq!(c.runtime.rope_pos_cap(), 393_216, "ctx + 预留");
        let c = OwlConfig::from_toml_str("[runtime]\nmax_context_length = 1024\n").expect("解析");
        assert_eq!(c.runtime.gap_reserve_tokens(), 512);
        for k in ["gap_reserve_factor", "gpu_min_free_ratio"] {
            let src = format!("[runtime]\n{k} = 0.5\n");
            assert!(
                OwlConfig::from_toml_str(&src).is_err(),
                "{k} 必须被 unknown-field 拒启（引擎定值）"
            );
        }
    }

    /// **绝对路径 + 环检测**:`a → b → a` 必须响亮拒(打印链)。
    #[test]
    fn extends_绝对路径与环检测() {
        let d = tmp_dir("cycle_abs");
        let a = d.join("a.toml");
        let b = d.join("b.toml");
        write(&a, &format!("extends = [\"{}\"]\n", b.display()));
        write(&b, &format!("extends = [\"{}\"]\n", a.display()));
        let e = OwlConfig::load(None, Some(&a)).expect_err("环必须拒");
        assert!(e.contains("环"), "拒语应点名环: {e}");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// **完整性按合并结果判**:只写差异的档(extends 全量档)必须过 `Enforce` 门;
    /// 去掉 extends 后同一份内容必须被拒(否则"半份档"会偷偷跑起来)。
    #[test]
    fn extends_完整性按合并结果判() {
        let d = tmp_dir("complete");
        let full = crate::profiles::profile_path("full").expect("full 档路径");
        let child = d.join("child.toml");
        write(
            &child,
            &format!(
                "extends = [\"{}\"]\n\n[runtime]\nmax_context_length = 8192\n",
                full.display()
            ),
        );
        let c = OwlConfig::load_resolved(Some(&child), &[], &[], Completeness::Enforce)
            .expect("继承后是全量档,应过完整性门");
        assert_eq!(c.config.runtime.max_context_length, 8192);
        // 同一份内容去掉 extends ⇒ 缺字段拒
        let lone = d.join("lone.toml");
        write(&lone, "[runtime]\nmax_context_length = 8192\n");
        let e = OwlConfig::load_resolved(Some(&lone), &[], &[], Completeness::Enforce)
            .expect_err("半份档必须拒");
        assert!(e.contains("未显式声明") || e.contains("不精确匹配"), "{e}");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// 真实链路:基准档 + 站点档(extends 父档) + 子档覆盖。
    /// 父档提供部署面、子档只写差异 —— 预设档未覆盖处仍保留。
    #[test]
    fn extends_父档先合并子档覆盖() {
        let d = tmp_dir("merge");
        let site = d.join("site.toml");
        write(
            &site,
            "[runtime]\nmax_context_length = 12345\n[store.gdn]\nsnap_device_slots = 2\n",
        );
        let child = d.join("child.toml");
        write(&child, "extends = \"site.toml\"\n\n[spec]\ndepth = 5\n");
        let base = crate::profiles::profile_path("qwen38_27b-3090").expect("预设档");
        let c = OwlConfig::load(Some(&base), Some(&child)).expect("load");
        assert_eq!(c.spec.depth, 5, "子档覆盖基准/父档");
        assert_eq!(
            c.runtime.max_context_length, 12345,
            "父档提供、基准未写者生效"
        );
        assert_eq!(c.store.gdn.snap_device_slots, 2, "父档覆盖基准");
        assert_eq!(
            c.sampling.mode,
            SamplerMode::Greedy,
            "基准未被子/父覆盖处保留"
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    /// 链式继承(孙 extends 子 extends 父);相对路径 = 相对各自文件目录。
    #[test]
    fn extends_链式与相对路径() {
        let d = tmp_dir("chain");
        let sub = d.join("sub");
        file_loader::create_dir_all(&sub).expect("mkdir sub");
        write(
            &d.join("grand.toml"),
            "[runtime]\nmax_context_length = 777\n",
        );
        write(
            &sub.join("mid.toml"),
            "extends = \"../grand.toml\"\n[spec]\ndepth = 4\n",
        );
        let leaf = sub.join("leaf.toml");
        write(
            &leaf,
            "extends = \"mid.toml\"\n[store.gdn]\nsnap_device_slots = 3\n",
        );
        let c = OwlConfig::load(None, Some(&leaf)).expect("load");
        assert_eq!(c.runtime.max_context_length, 777, "祖父档向上传递");
        assert_eq!(c.spec.depth, 4, "子档在链中保留");
        assert_eq!(c.store.gdn.snap_device_slots, 3, "孙档自己的键在最上层");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// 成环 = 响亮拒(不静默截断);报错点名链上文件。
    #[test]
    fn extends_成环响亮拒() {
        let d = tmp_dir("cycle");
        write(&d.join("a.toml"), "extends = \"b.toml\"\n");
        write(&d.join("b.toml"), "extends = \"a.toml\"\n");
        let e = OwlConfig::load(None, Some(&d.join("a.toml"))).expect_err("必须拒");
        assert!(e.contains("成环"), "报错要点名环:{e}");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// 非字符串 extends / 空串 / 缺失父档 = 各自响亮拒(带路径与类型名)。
    #[test]
    fn extends_非法与缺失都响亮拒() {
        let d = tmp_dir("bad");
        let bad_ty = d.join("bad_ty.toml");
        write(&bad_ty, "extends = 5\n");
        let e = OwlConfig::load(None, Some(&bad_ty)).expect_err("类型非法必须拒");
        assert!(
            e.contains("字符串") && e.contains("整数"),
            "要点名得到什么:{e}"
        );

        let empty = d.join("empty.toml");
        write(&empty, "extends = \"  \"\n");
        let e = OwlConfig::load(None, Some(&empty)).expect_err("空串必须拒");
        assert!(e.contains("空字符串"), "{e}");

        let missing = d.join("missing.toml");
        write(&missing, "extends = \"nope.toml\"\n");
        let e = OwlConfig::load(None, Some(&missing)).expect_err("缺失父档必须拒");
        assert!(e.contains("nope.toml"), "要点名找不到的父档:{e}");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// 字符串直载没有文件上下文 ⇒ 含 extends 的文本响亮拒(不静默忽略)。
    #[test]
    fn extends_字符串直载拒() {
        let e = OwlConfig::from_toml_str("extends = \"x.toml\"\n").expect_err("必须拒");
        assert!(e.contains("文件上下文"), "{e}");
    }

    /// `extends` 绝对路径 = 文件自带基准层(与相对路径同语义)。
    #[test]
    fn extends_绝对路径基准() {
        let d = tmp_dir("extends_abs");
        let base = crate::profiles::profile_path("qwen38_27b-3090").expect("预设档");
        let conf = d.join("test-conf.toml");
        write(
            &conf,
            &format!(
                "extends = \"{}\"\n\n[spec]\ndepth = 5\n\n[runtime]\nmax_context_length = 2048\n",
                base.display()
            ),
        );
        let c = OwlConfig::load(None, Some(&conf)).expect("load");
        assert_eq!(c.spec.depth, 5, "文件覆盖基准");
        assert_eq!(c.runtime.max_context_length, 2048, "文件键到手");
        assert_eq!(c.sampling.mode, SamplerMode::Greedy, "基准未覆盖处保留");
        // 基准档 `qwen38_27b-3090` 自 2026-11-04 起是 **INT8 主池**
        // (旧断言写 `kv_fp8` —— 本轮换枚举时发现它早就红了,一并订正)。
        assert_eq!(c.store.kv.kv_dtype, KvDtype::Int8, "基准行为面保留");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// `flavor` 顶层键已退役 = 响亮拒(名字查找不再存在)。
    #[test]
    fn flavor_键退役响亮拒() {
        let d = tmp_dir("flavor_bad");
        let bad = d.join("bad.toml");
        write(&bad, "flavor = \"spec-dflash\"\n");
        let e = OwlConfig::load(None, Some(&bad)).expect_err("退役键必须拒");
        assert!(e.contains("已移除"), "{e}");
        let e2 = OwlConfig::from_toml_str("flavor = \"spec-dflash\"\n").expect_err("直载必须拒");
        assert!(e2.contains("已移除"), "{e2}");
        let _ = std::fs::remove_dir_all(&d);
    }
}

#[cfg(test)]
mod config_overlay_tests {
    use super::*;

    /// 基准文件 + 覆盖文件叠加(入口只给文件路径)
    #[test]
    fn load_基准文件与覆盖文件叠加() {
        let dir = std::env::temp_dir().join(format!("owl_cfg_two_{}", std::process::id()));
        file_loader::create_dir_all(&dir).expect("mkdir");
        let over = dir.join("over.toml");
        file_loader::write(&over, "[spec]\ndepth = 5\n").expect("w");
        let base = crate::profiles::profile_path("qwen38_27b-3090").expect("预设档");
        let c = OwlConfig::load(Some(&base), Some(&over)).expect("load");
        assert_eq!(c.spec.depth, 5, "覆盖文件优先");
        assert_eq!(c.sampling.mode, SamplerMode::Greedy, "基准未覆盖处保留");
        let c2 = OwlConfig::load(Some(&base), None).expect("load base only");
        assert_eq!(c2.spec.depth, 7, "spec-dflash 预设 = d7");
        assert_eq!(c2.model.head_quant, HeadQuant::RtnInt8Row, "C1 int8 头");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod auto_pool_tests {
    use super::*;

    #[test]
    fn dflash2_lookup_validation() {
        let ok = OwlConfig::from_toml_str(
            "[spec]\ndepth = 7\ndraft = \"dflash2\"\nlookup = true\nlookup_nmin = 6\nlookup_nmax = 12\nlookup_nstrong = 6\nlookup_agree = 0\n",
        )
        .expect("lookup 合法档");
        assert!(ok.spec.lookup);
        let bad = OwlConfig::from_toml_str(
            "[spec]\ndepth = 7\nlookup = true\nlookup_nmin = 13\nlookup_nmax = 12\n",
        )
        .expect_err("nmax < nmin 必拒");
        assert!(bad.contains("lookup_nmax"), "{bad}");
        let bad = OwlConfig::from_toml_str("[spec]\ndepth = 7\nlookup = true\nlookup_nmax = 129\n")
            .expect_err("nmax 超上限必拒");
        assert!(bad.contains("128"), "{bad}");
    }

    /// **walk 策略枚举**（2026-11-03 S0 量具）：三值严格，缺省 conditional。
    #[test]
    fn dflash_walk_parses_strictly() {
        let c = OwlConfig::from_toml_str("[probes]\n").expect("缺省档");
        assert_eq!(c.probes.dflash_walk, DflashWalk::Conditional);
        let c = OwlConfig::from_toml_str("[probes]\ndflash_walk = \"unary\"\n").expect("unary 臂");
        assert_eq!(c.probes.dflash_walk, DflashWalk::Unary);
        let c = OwlConfig::from_toml_str("[probes]\ndflash_walk = \"fixed_pred\"\n")
            .expect("fixed_pred 臂");
        assert_eq!(c.probes.dflash_walk, DflashWalk::FixedPred);
        let bad = OwlConfig::from_toml_str("[probes]\ndflash_walk = \"marginal\"\n")
            .expect_err("未知名必拒");
        assert!(bad.contains("dflash_walk"), "{bad}");
        assert!(
            OwlConfig::from_toml_str("[spec]\ndepth = 7\ndflash_walk = \"unary\"\n").is_err(),
            "旧 [spec] dflash_walk 必须拒启"
        );
    }

    /// **q 默认值不再是配置键**（2026-11-17）：旧三键必须拒启；标定 dump 归
    /// `[probes] q_dump`，空串 = 关，非空路径原样保留。
    #[test]
    fn q_defaults_are_constants_and_dump_moved_to_probes() {
        for (k, v) in [("q_alpha", "0.3"), ("q_floor", "0.25"), ("q_host", "false")] {
            let src = format!("[spec]\ndepth = 7\n{k} = {v}\n");
            let e = OwlConfig::from_toml_str(&src).expect_err("旧 q 配置键必须拒启");
            assert!(
                e.contains("unknown field") || e.contains(k),
                "{k} 拒语应点名键: {e}"
            );
        }
        let c = OwlConfig::from_toml_str("[probes]\nq_dump = \"/tmp/q.jsonl\"\n")
            .expect("probes.q_dump 合法");
        assert_eq!(c.probes.q_dump, "/tmp/q.jsonl");
        assert_eq!(OwlConfig::default().probes.q_dump, "");
    }

    #[test]
    fn spec_draft_family_parses_strictly() {
        let c = OwlConfig::from_toml_str("[spec]\ndepth = 3\ndraft = \"mtp\"\n").expect("mtp 档");
        assert_eq!(c.spec.draft, SpecDraft::Mtp);
        let c = OwlConfig::from_toml_str("[spec]\ndepth = 7\ndraft = \"dflash2\"\n")
            .expect("dflash2 档");
        assert_eq!(c.spec.draft, SpecDraft::Dflash2);
        let c = OwlConfig::from_toml_str("[spec]\ndepth = 3\n").expect("缺省 auto");
        assert_eq!(c.spec.draft, SpecDraft::Auto);
        assert!(OwlConfig::from_toml_str("[spec]\ndraft = \"eagle\"\n").is_err());
    }

    /// **自适应 depth 配置门**(2026-10-21):两档必须单调、阈值非零。
    #[test]
    fn adaptive_depth_validation() {
        let ok = OwlConfig::from_toml_str(
            "[spec]\ndepth = 7\ndraft = \"mtp\"\nadaptive_depth = true\ndepth_min = 3\ndepth_switch_ctx = 49152\nadaptive_min_tpr = 4.0\n",
        );
        assert!(ok.is_ok(), "合法自适应档: {ok:?}");
        assert_eq!(ok.as_ref().unwrap().spec.adaptive_min_tpr, 4.0);
        let bad = OwlConfig::from_toml_str(
            "[spec]\ndepth = 3\ndraft = \"mtp\"\nadaptive_depth = true\ndepth_min = 3\n",
        );
        let e = bad.expect_err("depth_min 必须小于 depth");
        assert!(e.contains("depth_min"), "{e}");
        let bad = OwlConfig::from_toml_str(
            "[spec]\ndepth = 7\ndraft = \"mtp\"\nadaptive_depth = true\ndepth_min = 3\ndepth_switch_ctx = 0\n",
        );
        let e = bad.expect_err("阈值不能为 0");
        assert!(e.contains("depth_switch_ctx"), "{e}");
        let bad = OwlConfig::from_toml_str(
            "[spec]\ndepth = 7\ndraft = \"mtp\"\nadaptive_depth = true\ndepth_min = 3\nadaptive_min_tpr = 0.0\n",
        );
        let e = bad.expect_err("T1b 门必须 > 0");
        assert!(e.contains("adaptive_min_tpr"), "{e}");
    }

    /// **投机深度上限是真门**(2026-10-21):`depth ≤ SPEC_DEPTH_MAX`
    /// (结构性 = verify 图行容量 - 1;DFlash2 W=K+1 上限)——
    /// 超限**拒启**,不再像旧代码那样 `min(3/7)` 静默截断。
    #[test]
    fn spec_depth_over_structural_max_is_refused() {
        assert_eq!(SPEC_DEPTH_MAX, 15);
        let ok = OwlConfig::from_toml_str(&format!(
            "[spec]\ndepth = {SPEC_DEPTH_MAX}\ndraft = \"mtp\"\n"
        ));
        assert!(ok.is_ok(), "上限内应可配: {ok:?}");
        let bad = OwlConfig::from_toml_str(&format!("[spec]\ndepth = {}\n", SPEC_DEPTH_MAX + 1));
        let e = bad.expect_err("超上限必拒");
        assert!(e.contains("超结构上限"), "{e}");
        // 0 = 关投机,永远合法
        assert!(OwlConfig::from_toml_str("[spec]\ndepth = 0\n").is_ok());
    }

    /// MTP 窗口缺省/显式/自洽门(2026-10-21)
    #[test]
    fn mtp_window_defaults_and_validation() {
        let c = OwlConfig::from_toml_str("[spec]\ndepth = 3\ndraft = \"mtp\"\n").expect("缺省");
        assert_eq!((c.spec.mtp_window, c.spec.mtp_sink), (0, 64));
        let c = OwlConfig::from_toml_str(
            "[spec]\ndepth = 7\ndraft = \"mtp\"\nmtp_window = 4032\nmtp_sink = 64\nmtp_window_min_ctx = 8192\n",
        )
        .expect("窗口档");
        assert_eq!((c.spec.mtp_window, c.spec.mtp_sink), (4032, 64));
        assert_eq!(c.spec.mtp_window_min_ctx, 8192);
        let e = OwlConfig::from_toml_str(
            "[spec]\ndepth = 3\ndraft = \"mtp\"\nmtp_window = 64\nmtp_sink = 64\n",
        )
        .expect_err("sink 吃满 window 必拒");
        assert!(e.contains("mtp_sink"), "{e}");
        let e =
            OwlConfig::from_toml_str("[spec]\ndepth = 7\ndraft = \"dflash2\"\nmtp_window = 4032\n")
                .expect_err("DFlash2 配 window 必拒");
        assert!(e.contains("只服务 MTP"), "{e}");
        let e = OwlConfig::from_toml_str("[spec]\ndepth = 0\ndraft = \"mtp\"\nmtp_window = 4032\n")
            .expect_err("depth=0 配 window 必拒");
        assert!(e.contains("depth = 0"), "{e}");
    }

    /// 显式 `max_concurrency` 驱动内部派生量。
    #[test]
    fn explicit_max_concurrency_derives_gdn_slots() {
        let c = OwlConfig::from_toml_str("[runtime]\nmax_concurrency = 6\n").expect("合法档");
        assert_eq!(c.store.gdn.gdn_slots, 6);
        assert_eq!(c.runtime.max_batch, 6);
    }

    /// **准入三旋钮已退役**（2026-11-16 用户裁决）：预算 = 上下文 + 最大输出
    /// 长度，在 submit 时预留；旧键 = `unknown field` 拒启。
    #[test]
    fn admission_knobs_are_retired() {
        for k in ["newcomer_min_tokens", "min_gen_tokens", "max_queue"] {
            let src = format!("[runtime]\n{k} = 1\n");
            assert!(
                OwlConfig::from_toml_str(&src).is_err(),
                "{k} 必须被 unknown-field 拒启（已删）"
            );
        }
    }

    /// **腾挪/压力 8 键已退役**（2026-11-16 用户裁决）：策略搬进
    /// `owl_store::PressurePolicy`（零旋钮，水位由池几何导出）⇒ 旧键必须拒启。
    #[test]
    fn pressure_knobs_are_retired() {
        for k in [
            "idle_compact",
            "pressure_low_pct",
            "pressure_high_pct",
            "host_pressure_low_pct",
            "host_pressure_high_pct",
            "host_pressure_request_slots",
            "host_pressure_request_snaps",
            "host_pressure_interval_ms",
        ] {
            let src = format!("[runtime]\n{k} = 1\n");
            assert!(
                OwlConfig::from_toml_str(&src).is_err(),
                "{k} 必须被 unknown-field 拒启（已搬进 store）"
            );
        }
        // 健康档不受影响（水位/上限全在 store 内部）
        OwlConfig::from_toml_str("[runtime]\nmax_concurrency = 1\n").expect("合法档");
    }
}

#[cfg(test)]
mod rope_cfg_tests {
    use super::*;

    /// YaRN 只在 GGUF 单文件档有接线;其余档给了 = 配置说谎 ⇒ 拒启。
    #[test]
    fn yarn_is_gguf_only() {
        let mut c = OwlConfig::default();
        c.model.format = ModelFormat::Awq;
        c.model.rope.yarn_factor = 2.0;
        let e = c.validate().expect_err("AWQ + YaRN 必须拒");
        assert!(e.contains("只对 format = \"gguf\" 生效"), "{e}");

        c.model.format = ModelFormat::Gguf;
        c.model.quant = QuantScheme::Q4k;
        c.validate().expect("GGUF 档 YaRN 合法");

        // yarn 关(1.0)= 惰性字段,任何档位都合法
        c.model.format = ModelFormat::Awq;
        c.model.quant = QuantScheme::W4a16;
        c.model.rope.yarn_factor = 1.0;
        c.validate().expect("yarn_factor = 1.0 不参与");
    }
}

#[cfg(test)]
mod pipeline_cfg_tests {
    use super::*;

    #[test]
    fn layer_split_parses_strictly() {
        assert_eq!("auto".parse::<LayerSplit>().unwrap(), LayerSplit::Auto);
        assert_eq!(
            "20".parse::<LayerSplit>().unwrap(),
            LayerSplit::At(vec![20])
        );
        assert_eq!(
            "18,31".parse::<LayerSplit>().unwrap(),
            LayerSplit::At(vec![18, 31])
        );
        for bad in ["", "0", "20,18", "x", "20,20", "18,"] {
            assert!(bad.parse::<LayerSplit>().is_err(), "{bad:?} 必须拒");
        }
    }

    #[test]
    fn layer_split_serde_is_string() {
        let mut c = OwlConfig::default();
        c.parallel.mode = ParallelMode::Pipeline;
        c.parallel.layer_split = LayerSplit::At(vec![20]);
        let t = toml::to_string(&c).unwrap();
        assert!(t.contains("layer_split = \"20\""), "{t}");
        let back: OwlConfig = toml::from_str(&t).unwrap();
        assert_eq!(back.parallel.layer_split, LayerSplit::At(vec![20]));
        assert_eq!(back.parallel.stage_wait_ms, default_stage_wait_ms());
    }

    #[test]
    fn pipeline_guards() {
        let mut c = OwlConfig::default();
        // 非 pipeline 档给切点 = 配置说谎 ⇒ 拒
        c.parallel.layer_split = LayerSplit::At(vec![20]);
        let e = c.validate().expect_err("single + layer_split 必须拒");
        assert!(e.contains("需 mode = \"pipeline\""), "{e}");

        // pipeline + TP 面 = 拒
        c.parallel.mode = ParallelMode::Pipeline;
        c.parallel.layer_split = LayerSplit::Auto;
        c.validate().expect("pipeline auto 合法");
        c.parallel.tp_vocab_split = true;
        assert!(c.validate().is_err(), "pipeline + tp_vocab_split 必须拒");
        c.parallel.tp_vocab_split = false;
        c.parallel.tp_ar = TpArMode::BarrierPull;
        assert!(c.validate().is_err(), "pipeline + tp_ar 必须拒");
        c.parallel.tp_ar = TpArMode::StageReduce;

        // device 条数：pipeline 只接 0/2
        c.parallel.device = vec!["41:00.0".into()];
        assert!(c.validate().is_err(), "pipeline + 1 device 必须拒");
        c.parallel.device = vec!["41:00.0".into(), "42:00.0".into()];
        c.validate().expect("pipeline 两卡合法");

        // v1 只接 2 段（1 个切点）
        c.parallel.layer_split = LayerSplit::At(vec![18, 31]);
        let e = c.validate().expect_err("N>2 段必须拒");
        assert!(e.contains("v1 只接 2 段"), "{e}");
    }

    /// **pipeline v1 的五个硬边界**（2026-12-13 B1）：每一项都要求
    /// “单本账 / 单段视图”，未接线前必须响亮拒。
    #[test]
    fn pipeline_v1_boundaries() {
        let mut c = OwlConfig::default();
        c.parallel.mode = ParallelMode::Pipeline;
        c.parallel.layer_split = LayerSplit::Auto;
        c.validate().expect("缺省 pipeline 档应合法");

        c.runtime.max_concurrency = 2;
        assert!(c.validate().is_err(), "max_concurrency > 1 必须拒");
        c.runtime.max_concurrency = 1;

        c.vision.enabled = true;
        assert!(c.validate().is_err(), "视觉塔必须拒");
        c.vision.enabled = false;

        c.store.ram_pool_size = 64;
        assert!(c.validate().is_err(), "宿主层必须拒");
        c.store.ram_pool_size = 0;

        c.store.disk_pool_size = 64;
        assert!(c.validate().is_err(), "盘层必须拒");
        c.store.disk_pool_size = 0;

        c.kvmem.select_decode = true;
        assert!(c.validate().is_err(), "KVMem 选择层必须拒");
        c.kvmem.select_decode = false;

        // DFlash2 只在“真的开投机”时才是问题（depth=0 = 无草稿器）
        c.spec.draft = SpecDraft::Dflash2;
        c.validate().expect("depth=0 时 draft 族不参与");
        c.spec.depth = 4;
        assert!(c.validate().is_err(), "DFlash2 + depth>0 必须拒");
        c.spec.depth = 0;
        c.spec.draft = SpecDraft::Auto;

        c.validate().expect("逐项复原后必须重新合法");
    }
}
