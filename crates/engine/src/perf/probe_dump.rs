//! **诊断 dump 根目录（engine 侧唯一入口）**。
//!
//! 路径族本体已上移 `owl_shared::probe_io`（2026-12-18 clean-code 轮）——
//! 因为 `owl-models` 的解释器（law/taps 取证）也要落盘，而它看不到 engine 的私有口；
//! 两处各写一套 `/tmp/kdbg/…` 的后果是「目录从无人建 + `let _ =` 吞错」。
//!
//! 本模块只做**转发**，保持既有调用点 `crate::probe_dump::probe_path(…)` 不变。
//! 新增调用点请直接用 [`probe_path_in`]（它负责建目录）。

pub(crate) use owl_shared::probe_io::{probe_path, probe_path_in};

#[cfg(test)]
mod tests {
    use super::*;
    use owl_shared::probe_io::PROBE_ROOT;

    #[test]
    fn path_joins_under_single_root() {
        assert_eq!(probe_path("owl_x.bin"), "/tmp/owl_x.bin");
        assert!(probe_path("kv-a.bin").starts_with(PROBE_ROOT));
    }

    #[test]
    fn sub_dir_path_creates_parent() {
        let p = probe_path_in("owl-selftest/engine_probe", "x.bin").expect("建目录");
        assert!(std::path::Path::new(&p).parent().expect("父").is_dir());
        let _ = std::fs::remove_dir_all(format!("{PROBE_ROOT}/owl-selftest"));
    }
}
