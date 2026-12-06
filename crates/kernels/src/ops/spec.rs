//! 投机解码 round 侧算子（设备端 accept）。
//!
//! 首个成员：`owl_spec_accept_greedy` —— verify 的 greedy 接受。
//! 它把 host 的 `take_while(drafts[i] == target[i])` 搬进显存，
//! 让 `m / bonus / emitted` 成为图内值，而不是 D2H 后的 host 值。

use owl_macros::kernel_tags;

use crate::contract::{Dtype, Law};
use crate::spec::{meta_of, CaptureEvidence, Determinism, KernelMeta, KernelSpec, Param};

pub static SPEC_ACCEPT_GREEDY: KernelMeta = meta_of::<SpecAcceptGreedy>();

/// `owl_spec_accept_greedy` —— verify 逐行 argmax × drafts → `m/bonus/emitted`。
///
/// 输出单块 `[rows+2]` U32（`m`, `bonus`, `emitted…`），便于图内传递；
/// 纯设备、无 host 工作，可捕获。
pub struct SpecAcceptGreedy;

#[kernel_tags("dom.elem", "role.elem", "phase.verify")]
impl KernelSpec for SpecAcceptGreedy {
    const ENTRY: &'static str = "owl_spec_accept_greedy";
    const SRC: &'static str = "cu/spec/accept_greedy.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("target", Dtype::F32, 1),
        Param::t_in("drafts", Dtype::F32, 1),
        Param::t_in("live", Dtype::F32, 1),
        Param::i32("rows"),
        Param::i32("depth"),
        Param::t_out("out", Dtype::F32, 1),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}
