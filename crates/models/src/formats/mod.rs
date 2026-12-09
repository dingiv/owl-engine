//! 模型加载域(**2026-09-30 重组**:格式源 + 装载执行收拢一域)。
//!
//! | 模块 | 职责 | 入口 |
//! |---|---|---|
//! | [`mmap`] | 只读映射原语 + 全 dtype 条目索引(两源共享底座;零数据拷贝) | [`mmap::open_raw_index`] |
//! | [`safetensors`] | f16 基线流式源(mmap 直解码/F16C/DONTNEED;F32/BF16) | [`safetensors::SafeTensorsSource`] |
//! | [`w4a16`] | W4A16 量化源(ct pack-quantized → marlin 懒物化;g128-sym) | [`w4a16::W4A16Source`] |
//! | [`kind`] | 起点格式探测(目录嗅探,零数据拷贝) | [`kind::detect`] |
//! | [`spec`] | 起点维度事实(config.json 优先 + 形状兜底) | [`spec::ModelSpec`](crate::model::ModelSpec) |
//! | [`family`] | 模型族策略（Qwen35 / Qwen4；具体实现住 `family/`） | [`family::HfFamily`] |
//! | [`qwen4_bank`] | Qwen4 expert per-expert → 连续 F8 bank | [`qwen4_bank::Qwen4BankSource`] |
//! | [`qwen4_load`] | Qwen4 单卡装载入口（bank + eval_load） | [`qwen4_load::load_qwen4_dir`] |
//! | [`load`] | 装载域解释器(Loadable::layout → 取数/变换/物化/流水) | [`load::load_from_dir`] |
//! | [`awq_build`] | AWQ 源的**字节物化面**(缓存取用口/打包器;自 awq.rs 拆出) | [`awq_build`] |
//! | [`util`] | **格式无关共享助手**(marlin 谓词 / 位型转换;两源同用,不得寄生于某一源) | [`util::marlin_eligible`] |
//!
//! 分层纪律:**源(safetensors/w4a16)只管「键 → 字节」**,执行(load)
//! 只管「字节 → 设备块」—— 源不懂设备,执行不懂格式。新格式(如
//! AWQ g32-asym、W4A8)按 [`WeightSource`](crate::module::WeightSource)
//! 契约另起子模块,勿塞进既有源。
//!
//! 兼容出口:crate 根再导出 `SafeTensorsSource`/`W4A16Source`/
//! `marlin_eligible`/`marlin_n_pack`;`crate::interpreters::eval_load`
//! 经 interpreters 模块 shim 转发(历史调用面不动)。

pub mod awq;
pub(crate) mod awq_build;
pub mod ckpt_config;
/// **检查点声明面**(源无关;`--check` 单一路径的接口;2026-11-04 clean-code)
pub mod decl;
/// **模型族策略**（Qwen35 / Qwen4；具体实现住 `family/`）
pub mod family;
/// **GGUF 起点族**(2026-10-19;容器解析 + 元数据 + 内嵌词表 + 键约定 + 块字节源)
pub mod gguf;
pub mod kind;
pub mod load;
pub mod mmap;
/// **模型源统一个口**(`ModelSource`;装载流只认接口,不认格式;2026-11-04 clean-code)
pub mod model_source;
pub mod ple_mmap;
pub mod qwen35;
pub mod qwen4;
pub mod qwen4_bank;
pub mod qwen4_fp8;
pub mod qwen4_load;
pub mod qwen4_gguf;
pub mod qwen4_gguf_source;
pub mod qwen4_manifest;
pub mod qwen4_ref;
pub mod safetensors;
/// **装载面分片化**(S4 ②;确定性分片协议:pass + 源包装)
pub mod shard;
/// **源精度轴**(2026-10-28 装载管线 P1):`SrcDtype` + `decode_to_f32`
pub mod source;
pub mod spec;
/// **目标格式变换面**(P1):`Transform` / `SlotDecl` / `Place` / `NvFp4Pack`
pub mod transform;
pub mod util;
pub mod w4a16;

/// 刀2 虚拟合并键:{base}in_proj_qkvz = row-stack({base}in_proj_qkv,
/// {base}in_proj_z)。装载期列拼接(vLLM 同款 in_proj_qkvz 单投影);
/// 两源同 k,行堆叠 = 字节拼接,零数值风险。各源(awq/safetensors)
/// 在自身键面上合成,层侧声明单合并 Linear。
pub(crate) fn split_qkvz(base: &str) -> Option<(String, String)> {
    let prefix = base.strip_suffix("in_proj_qkvz")?;
    Some((format!("{prefix}in_proj_qkv"), format!("{prefix}in_proj_z")))
}

/// **MLP gate+up 虚拟合并键**:{base}gate_up_proj = row-stack(gate_proj, up_proj)。
/// 与 qkvz 同律：两源同 k，行堆叠 = 字节拼接；层侧声明单 merged Linear，
/// 输出 `[T, 2I]`，再走 `SiluAndMulMerged`（省一次 GEMM 发射/改善小 N tile）。
pub(crate) fn split_gate_up(base: &str) -> Option<(String, String)> {
    let prefix = base.strip_suffix("gate_up_proj")?;
    Some((format!("{prefix}gate_proj"), format!("{prefix}up_proj")))
}

/// 两段行堆叠合并键的统一入口（qkvz / gate_up）。
///
/// **只认两段**：三段合并（[`split_multi`] 的 `qkv_proj`）走 `split_multi` ——
/// 两段专用调用点（a8 键族等）拿到三段键会返回 `None`，宁可响亮缺键，
/// 不静默只拼前两段。
pub(crate) fn split_merged(base: &str) -> Option<(String, String)> {
    split_qkvz(base).or_else(|| split_gate_up(base))
}

/// **q|k|v 三段合并键**（Qwen4 QSA 的单卡 decode 档）：
/// `{base}qkv_proj = row-stack(q_proj, k_proj, v_proj)`。
///
/// 与 gate_up 同律（同 k，out 维行堆叠 = 字节拼接）：装载期按 **n 维**拼成
/// 一条 bank，层侧 **1 发** marlin + 3 段 `narrow_strided` 切出 q/k/v
/// （每层 −2 发；Qwen4 40 层里 10 层 QSA ⇒ decode −20 发/步）。
/// 段长事实由层声明（`with_segments_for("qkv_proj", [q_out, k_out, v_out])`）。
pub(crate) fn split_qkv(base: &str) -> Option<Vec<String>> {
    // ⚠️ 顺序不能与 `in_proj_qkvz` 混：`in_proj_qkvz` 尾不是 `qkv_proj`，
    // 而 `*_qkv_proj` 也不会被 `split_qkvz` 命中（尾字面不同）。
    let prefix = base.strip_suffix("qkv_proj")?;
    Some(vec![
        format!("{prefix}q_proj"),
        format!("{prefix}k_proj"),
        format!("{prefix}v_proj"),
    ])
}

/// **N 段行堆叠合并键的唯一入口**（qkvz / gate_up / qkv）。
///
/// 返回子基键序列（顺序 = 源侧行堆叠顺序 = 层侧 narrow 顺序）。
pub(crate) fn split_multi(base: &str) -> Option<Vec<String>> {
    if let Some(parts) = split_qkv(base) {
        return Some(parts);
    }
    split_merged(base).map(|(a, b)| vec![a, b])
}

pub use awq::AwqSource;
pub use kind::{detect, CheckpointKind, Detection, QuantScheme};
pub use load::{eval_load, load_component, load_from_dir, open_source, LoadOpts};
pub use qwen35::{hybrid_3to1, load_tokenizer, qwen3_5_0_8b, qwen3_8_27b, Qwen35Convention};
pub use qwen4_bank::Qwen4BankSource;
pub use qwen4_load::{
    compat_spec, load_qwen4_dir, open_qwen4_source, open_qwen4_source_sharded, Qwen4BankGeom,
};
pub use safetensors::SafeTensorsSource;
pub use util::{marlin_eligible, marlin_n_pack};
pub use w4a16::W4A16Source;
