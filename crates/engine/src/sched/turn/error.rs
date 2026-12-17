//! 提交边界结构化错误面。

use owl_iface::contract::ModelError;

/// **提交边界的错误面**（2026-11-16 P3）。
///
/// 为什么需要：服务面要按「是不是准入拒绝」选 HTTP 语义（429 + `Retry-After`
/// vs 400/500）。旧做法 = 解析 `admission:<code> retry_ms=<n>` 错误串 —— 那是
/// 人读文本，改一个字就静默改变协议行为。现在拒绝在产生点结构化。
#[derive(Clone, Debug)]
pub enum SubmitError {
    /// 准入拒绝（服务面翻 429）
    Rejected(crate::sched::turn::AdmissionReject),
    /// 其余错误（原样；`Display` 与旧口径一致）
    Engine(ModelError),
}

impl SubmitError {
    /// 退回旧错误面（`ModelError::Msg`，文案 = 结构化拒绝的 `Display`）。
    pub fn into_model_error(self) -> ModelError {
        match self {
            Self::Rejected(r) => ModelError::Msg(r.to_string()),
            Self::Engine(e) => e,
        }
    }

    /// 转成 turn 事件面（`Rejected`/`Failed` 的 `err` 字段）。
    pub fn into_turn_error(self) -> crate::sched::turn::TurnError {
        match self {
            Self::Rejected(r) => crate::sched::turn::TurnError::rejected(r),
            Self::Engine(e) => crate::sched::turn::TurnError::new(e.to_string()),
        }
    }

    /// 结构化拒绝（非准入错误 = `None`）。
    pub fn reject(&self) -> Option<&crate::sched::turn::AdmissionReject> {
        match self {
            Self::Rejected(r) => Some(r),
            Self::Engine(_) => None,
        }
    }
}

impl std::fmt::Display for SubmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Rejected(r) => f.write_str(&r.to_string()),
            Self::Engine(e) => std::fmt::Display::fmt(e, f),
        }
    }
}

impl From<ModelError> for SubmitError {
    fn from(e: ModelError) -> Self {
        Self::Engine(e)
    }
}

impl From<owl_store::StoreError> for SubmitError {
    fn from(e: owl_store::StoreError) -> Self {
        // store 侧已有 `From<StoreError> for ModelError`(唯一换算在 store)
        Self::Engine(e.into())
    }
}

