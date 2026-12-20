//! **`DeviceHandle` 转发完整性门**（2026-12-11）。
//!
//! 为什么需要它：`DeviceHandle` 是**记账闸口** —— 显存块的 alloc/free 记账、
//! 归属/类别上下文、以及"后端账本快照"都由这层统一暴露。但契约上很多方法
//! **带默认实现**（CPU/mock 面用不着、或迁移期先给个空实现），而 `DeviceHandle`
//! 的转发是**逐方法手写**的 ⇒ 漏一个，上层拿到的就是默认值而不是后端真值，
//! 而且**编译不报错、运行不报错**，只是"永远拿不到数据"。
//!
//! 真实事故（2026-12-11）：闭合审计加了 `alloc_census_report` 想打印"谁占着"，
//! 结果 `DeviceHandle` 没转发 ⇒ 审计永远打不出清单，只能报一个差额，
//! 排查方向被引到"有人在绕过 store 分配"上（错的方向）。
//!
//! 这条门用**哨兵值**钉住"默认实现必须被转发"：谁再漏，就红在这里。

use owl_iface::command::{BatchOutcome, Command, Outcome};
use owl_iface::contract::{DeviceClient, ModelError};
use owl_iface::handle::DeviceHandle;

/// 最小后端：只实现**必选**方法，默认实现全部留给契约；`alloc_census_report`
/// 覆写成哨兵（真实后端覆写成真账本）。
struct SentinelFace;

impl DeviceClient for SentinelFace {
    async fn alloc_census_report(&self, top: usize) -> Option<String> {
        Some(format!("sentinel:{top}"))
    }

    async fn exec(&mut self, _cmd: Command) -> Result<Outcome, ModelError> {
        Err(ModelError::Msg("哨兵后端: exec 不该被调用".into()))
    }

    async fn exec_batch(&mut self, _cmds: Vec<Command>) -> Result<BatchOutcome, ModelError> {
        Err(ModelError::Msg("哨兵后端: exec_batch 不该被调用".into()))
    }

    fn queue(&mut self, _cmd: Command) -> Result<usize, ModelError> {
        Err(ModelError::Msg("哨兵后端: queue 不该被调用".into()))
    }

    async fn flush(&mut self) -> Result<BatchOutcome, ModelError> {
        Err(ModelError::Msg("哨兵后端: flush 不该被调用".into()))
    }
}

#[tokio::test]
async fn handle_forwards_alloc_census_report() {
    let h = DeviceHandle::new(SentinelFace, None);
    assert_eq!(
        h.alloc_census_report(3).await.as_deref(),
        Some("sentinel:3"),
        "DeviceHandle 没转发 alloc_census_report ⇒ 上层闭合审计/排障永远拿不到\
         \"谁占着\"（默认实现 = None = 静默降级）"
    );
}

/// 同一类洞的入口清单：**契约上带默认实现的、有返回值的**方法必须被转发。
///
/// 新增这类方法时在这里补一行；不补 => 这条测试覆盖不到新洞（显式提醒）。
/// **`settle_pending_writes` 必须真转发**（2026-12-19）：缺省实现恒 `Ok(())`，
/// 漏转发 ⇒ 引擎 face 的类型 `DeviceHandle<GpuClient>` 会把 queued free/copy/写
/// 的 server 错误全部静默吞掉。哨兵后端把它做成 `Err("sentinel.settle")`。
struct SettleErrFace;

impl DeviceClient for SettleErrFace {
    async fn settle_pending_writes(&mut self) -> Result<(), ModelError> {
        Err(ModelError::Msg("sentinel.settle".into()))
    }

    async fn exec(&mut self, _cmd: Command) -> Result<Outcome, ModelError> {
        Err(ModelError::Msg("哨兵后端: exec 不该被调用".into()))
    }

    async fn exec_batch(&mut self, _cmds: Vec<Command>) -> Result<BatchOutcome, ModelError> {
        Err(ModelError::Msg("哨兵后端: exec_batch 不该被调用".into()))
    }

    fn queue(&mut self, _cmd: Command) -> Result<usize, ModelError> {
        Err(ModelError::Msg("哨兵后端: queue 不该被调用".into()))
    }

    async fn flush(&mut self) -> Result<BatchOutcome, ModelError> {
        Err(ModelError::Msg("哨兵后端: flush 不该被调用".into()))
    }
}

#[tokio::test]
async fn handle_forwards_settle_pending_writes() {
    let mut h = DeviceHandle::new(SettleErrFace, None);
    let e = h
        .settle_pending_writes()
        .await
        .expect_err("DeviceHandle 漏转发 settle_pending_writes ⇒ 默认 Ok(()) 静默吞错");
    assert!(
        format!("{e}").contains("sentinel.settle"),
        "实得错误应透传内层哨兵: {e}"
    );
}

#[tokio::test]
async fn defaulted_value_returning_methods_are_forwarded() {
    let h = DeviceHandle::new(SentinelFace, None);
    // vram_snapshot：默认 = 零值（"治理禁用"）。哨兵没覆写它，所以这里判的是
    // 转发**至少不 panic 且语义为"后端没实现"**；真正的洞由覆写类方法覆盖。
    let _ = h.vram_snapshot();
    // 分配账本快照：已覆写哨兵 ⇒ 必须转发到。
    assert!(h.alloc_census_report(1).await.is_some());
}
