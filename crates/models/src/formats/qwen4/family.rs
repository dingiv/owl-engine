//! Qwen4 族的**声明/检查桩**（2026-12-04）。
//!
//! Qwen4 的权重装载走独立 `Qwen4Model` + `Qwen4BankSource`（不是
//! `HfFamily::build_model` 的 Qwen35 `Model`），本族只负责：
//! - `--check` 能识别 `model_type = "qwen4_moe"`；
//! - 不把 Qwen4 误判成未知架构。
//!
//! 真正的 Qwen4 装载入口 = `ModelLoader::load_qwen4`。

use crate::contract::ModelError;
use crate::formats::model_source::{HfKind, PlanIntent, SourceModel};
use crate::model::ModelSpec;

use super::super::family::HfFamily;

pub struct Qwen4Family;

impl HfFamily for Qwen4Family {
    fn name(&self) -> &'static str {
        "qwen4"
    }

    fn matches(&self, config: &serde_json::Value) -> bool {
        if config.get("model_type").and_then(|v| v.as_str()) == Some("qwen4_moe") {
            return true;
        }
        config
            .get("architectures")
            .and_then(|v| v.as_array())
            .is_some_and(|archs| {
                archs
                    .iter()
                    .any(|a| a.as_str().is_some_and(|s| s.starts_with("Qwen4")))
            })
    }

    fn build_model(
        &self,
        _spec: &ModelSpec,
        _base: &str,
        _kind: HfKind,
        _intent: &PlanIntent,
    ) -> Result<SourceModel, ModelError> {
        Err(ModelError::Msg(
            "Qwen4 走专用 loader（ModelLoader::load_qwen4），不由 HfFamily::build_model 构造"
                .into(),
        ))
    }
}
