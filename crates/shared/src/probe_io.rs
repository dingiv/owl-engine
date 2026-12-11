//! 诊断 dump 的**唯一路径族**（跨 crate 单源；2026-12-18 clean-code 轮立）。
//!
//! **为什么存在**：同一件事曾有三套写法 —— `engine::probe_dump::probe_path`
//! （dflash/kv/prompt）、各文件的裸 `format!("/tmp/kdbg/…")`（A1/A6 取证）、
//! 以及 `owl-models` 解释器里的 `std::fs::write("/tmp/kdbg/…")`（模型 crate
//! 看不到 engine 的私有口）。后果不是"风格不统一"，而是**诊断面静默失效**：
//! `kdbg/` 从无人建目录，三个写入点又都 `let _ =` 吞错 ⇒ 真要取证时才发现盘上空空。
//!
//! **纪律**：
//! - 根目录只有 [`PROBE_ROOT`] 一处；
//! - 需要子目录的面（多文件取证）用 [`probe_path_in`]，它**顺手建目录**；
//! - 失败上抛给调用方 —— 诊断面通常"降级不毁请求"，但那必须由调用方显式
//!   `log_warn!` 说明，不许 `let _ =` 吞掉。
//!
//! **边界**：本模块只管路径与建目录，不管策略（开关由 `[probes]` 配置面决定，
//! 见 `owl_shared::config::ProbesCfg`）；写文件本身仍经 [`crate::file_loader`]。

/// dump 根目录（与历史行为一致 = `/tmp`；换根只改这一行）。
pub const PROBE_ROOT: &str = "/tmp";

/// 根下直接落盘的路径（单文件面）。
pub fn probe_path(name: &str) -> String {
    format!("{PROBE_ROOT}/{name}")
}

/// 子目录下的路径，**顺手建目录**（多文件取证面，如 `kdbg/`）。
pub fn probe_path_in(sub: &str, name: &str) -> std::io::Result<String> {
    let dir = format!("{PROBE_ROOT}/{sub}");
    crate::file_loader::create_dir_all(&dir)?;
    Ok(format!("{dir}/{name}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn joins_under_single_root() {
        assert_eq!(probe_path("owl_x.bin"), "/tmp/owl_x.bin");
        assert!(probe_path("kv-a.bin").starts_with(PROBE_ROOT));
    }

    #[test]
    fn sub_dir_is_created() {
        let p = probe_path_in("owl-selftest/probe_io", "x.bin").expect("建目录");
        assert!(p.ends_with("/x.bin"));
        assert!(std::path::Path::new(&p).parent().expect("父目录").is_dir());
        assert_eq!(
            std::fs::remove_dir_all(format!("{PROBE_ROOT}/owl-selftest")).is_ok(),
            true
        );
    }
}
