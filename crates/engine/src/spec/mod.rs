//! **投机解码域**：草稿器族（DFlash2 / 27B MTP / Qwen4-MTP）+ 轮机器 + 查找式草稿。
//!
//! 原来的 `draft/`、`spec/`、`exec/spec/` 三处投机代码在此统一定居。
//! 子模块私有，只由本文件对外暴露有限接口。

use owl_iface::contract::{Bytes, DeviceClient, Dtype, ModelError};
use owl_models::TensorOps;

use crate::sched::turn::TurnEvent;
use crate::sampling::{hist_commit, merge_sample_cands, sample_accept};
use crate::utils::{
    mcnt, mrec, mrec_at,
};

type Result<T> = std::result::Result<T, ModelError>;

mod batch;
mod common;
mod dflash;
mod draft_ring;
mod draft_text;
mod drafter;
mod lookup;
mod machine;
mod mtp;
mod proposal_q;
mod native_mtp;
mod round;
mod snap;
mod spec_runtime;
mod verify;

pub(crate) use common::*;
pub(crate) use draft_ring::*;
pub(crate) use draft_text::*;
pub(crate) use drafter::Drafter;
pub(crate) use lookup::*;
pub(crate) use machine::*;
pub(crate) use mtp::*;
pub(crate) use proposal_q::*;
pub(crate) use native_mtp::{
    draft_head_logits, select_draft_vocab, DraftHeadI8Subset, DraftHeadPick, DraftHeadSubset,
    Qwen4MtpDrafter,
};
pub(crate) use spec_runtime::*;
