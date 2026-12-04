//! **模型族策略**：一个族一个实现，主流程只认 [`HfFamily`]。
//!
//! 这里不是“格式源”（见 [`crate::formats::model_source`]），而是**同一 HF
//! 目录格式下的架构差异**：
//!
//! - 声明预设（Spark 的 tokenizer/dtype/几何）；
//! - 键约定（Qwen35 / Spark）；
//! - 权重源包装（Spark 的融合 qkv / 标量 gate 虚拟键）；
//! - `PlanSource` 的源事实（Spark norm 已 ×w）；
//! - rope 事实（Spark full 层 64/θ5e6，sliding 层 256/θ1e4）；
//! - 装载意图能力门（Spark 只接 F16 基线）。
//!
//! `HfDirSource` 只持 `Box<dyn HfFamily>`，不再枚举 `HfFamily::Spark`/
//! `HfFamily::Qwen35`；新增模型族 = 在 `family/` 下加一个实现并在
//! [`from_config`] 的注册表里登记，不改装载主干。

use std::path::Path;

use crate::contract::ModelError;
use crate::formats::model_source::{HfKind, PlanIntent, RopeFacts, SourceModel};
use crate::formats::safetensors::SafeTensorsSource;
use crate::model::ModelSpec;
use crate::module::{SourceFacts, WeightSource};

pub mod qwen35;
pub mod spark;

pub use qwen35::Qwen35Family;
pub use spark::SparkFamily;

/// **HF 模型族策略**（对象安全；`HfDirSource` 持 trait object）。
pub trait HfFamily: Send + Sync {
    /// 诊断名（`qwen35` / `spark2_5`）。
    fn name(&self) -> &'static str;

    /// 是否是本族（只看 `config.json` 的模型事实，不看目录名）。
    fn matches(&self, config: &serde_json::Value) -> bool;

    /// 族自带的声明预设（`None` = 沿用调用方给的 Qwen 档预设）。
    fn preset(&self) -> Option<ModelSpec> {
        None
    }

    /// 本族接受的源格式；缺省全接受。
    fn validate_kind(&self, _kind: HfKind) -> Result<(), ModelError> {
        Ok(())
    }

    /// rope 事实；缺省沿用调用方配置（Qwen 的 `[model.rope]`/档位）。
    fn rope_facts(&self, cfg: RopeFacts) -> RopeFacts {
        cfg
    }

    /// `PlanSource` 的源事实（norm 烘焙 / 融合键形态）。
    fn source_facts(&self) -> SourceFacts {
        SourceFacts::HF
    }

    /// 包装 SafeTensors 权重源；缺省直通（Qwen）。
    fn wrap_safetensors(
        &self,
        src: SafeTensorsSource,
        _base: &str,
        _spec: &ModelSpec,
    ) -> Result<Box<dyn WeightSource + Send + Sync>, ModelError> {
        Ok(Box::new(src))
    }

    /// 构造主干模型（计划检查 + 键约定 + `Model::new_with_embed`）。
    fn build_model(
        &self,
        spec: &ModelSpec,
        base: &str,
        kind: HfKind,
        intent: &PlanIntent,
    ) -> Result<SourceModel, ModelError>;
}

/// **族注册表**（唯一分派点；新增族只改这里 + 一个 `family/*.rs`）。
fn registry() -> Vec<Box<dyn HfFamily>> {
    vec![Box::new(SparkFamily), Box::new(Qwen35Family)]
}

/// **架构感知器**：从已解析的 `config.json` 选族。
///
/// 注册表里没有命中 = **未知架构，响亮拒绝**；绝不回退到 Qwen
/// （回退会把 `model_type` 拼错/新模型静默按 Qwen 几何装载，属于
/// "静默托管"，本仓禁止）。
pub fn from_config(config: &serde_json::Value) -> Result<Box<dyn HfFamily>, ModelError> {
    let families = registry();
    if let Some(family) = families.into_iter().find(|family| family.matches(config)) {
        return Ok(family);
    }
    let model_type = config
        .get("model_type")
        .and_then(|v| v.as_str())
        .unwrap_or("<missing>");
    Err(ModelError::Msg(format!(
        "未知模型架构 model_type={model_type:?}；当前只支持 qwen3_5 / spark2_5。 \
         新增架构请在 crates/models/src/formats/family/ 下实现 HfFamily 并登记注册表"
    )))
}

/// 读目录 `config.json` 并选族（只读一次配置；不碰权重）。
pub fn detect(dir: &Path) -> Result<Box<dyn HfFamily>, ModelError> {
    let raw = owl_shared::file_loader::read(dir.join("config.json"))
        .map_err(|e| ModelError::Msg(format!("HfFamily: 读 {}/config.json: {e}", dir.display())))?;
    let config: serde_json::Value = serde_json::from_slice(&raw)
        .map_err(|e| ModelError::Msg(format!("HfFamily: config.json 解析: {e}")))?;
    from_config(&config)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_selects_family_from_config_model_type() {
        let spark = from_config(&serde_json::json!({ "model_type": "spark2_5" })).expect("Spark");
        assert_eq!(spark.name(), "spark2_5");
        assert!(spark.preset().is_some(), "Spark 必须自带给声明预设");

        let qwen = from_config(&serde_json::json!({ "model_type": "qwen3_5" })).expect("Qwen");
        assert_eq!(qwen.name(), "qwen35");
        assert!(qwen.preset().is_none(), "Qwen 沿用调用方档位预设");
    }

    #[test]
    fn unknown_architecture_is_rejected() {
        let err = match from_config(&serde_json::json!({ "model_type": "unknown_arch" })) {
            Ok(_) => panic!("未知架构必须拒绝"),
            Err(e) => e,
        };
        assert!(err.to_string().contains("未知模型架构"), "{err}");
        assert!(err.to_string().contains("qwen3_5"), "{err}");
        assert!(err.to_string().contains("spark2_5"), "{err}");
    }
}
