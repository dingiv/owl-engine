//! **所有模型族共用的装载契约**（2026-12-19 用户裁决）。
//!
//! 问题（改前）：`formats/qwen4/load.rs` 用 **8 个顶层自由函数**表达
//! `{dir,gguf} × {ple,head,paged,dense-w4}` 的组合，每个模型族各写一套
//! 「建模型 → 开源 → 装载」的外层流程 ⇒ 接口不唯一（同一件事有两条以上规范），
//! 新族上来还要再抄一遍。
//!
//! 现在只有两层：
//!
//! ```text
//! ① 契约（本文件）：一个族 **一个实现类**（Qwen4Loader / Qwen35Loader / 将来的 …）
//! ② 流程（本文件 `load_with`，唯一一份）：
//!      build（建空模型 + 打开权重源）→ pre_eval（族钩子）
//!      → eval_load（**既有装载解释器**：走 Loadable::layout 取字节/物化/上卡）
//!      → post_eval（族钩子）→ 交出 Extra（GGUF 档要把源还给调用方取 bank）
//! ```
//!
//! 纪律：
//! - 族只实现 `build`/钩子，**不写装载循环**（那份逻辑只有 `eval_load` 一处）；
//! - 装载参数一律收进族的 `Plan`（`Qwen4LoadPlan`），不再用函数名表达组合；
//! - 新族 = 新实现类 + 在引擎侧一行构造，流程零复制。

use std::time::Instant;

use owl_iface::contract::{DeviceClient, ModelError};

use crate::formats::load::eval_load;
use crate::module::LoadManifest;
use crate::module::{Loadable, LoaderCtx, WeightSource};

/// **族装载契约**：一族一个实现类。`D` = 设备面（静态派发，无 `dyn`）。
///
/// 关联类型说明：
/// - `Model`：本族建出来的模型（Qwen4 是 `Qwen4Model`，Qwen3.5 是 `Model`）；
/// - `Source`：本族的权重源（目录 bank / 稠密 W4 / GGUF / HF 目录）；
/// - `Plan`：装载参数（原来用函数名区分的那些组合，全部变成这里的字段）；
/// - `Extra`：装载完要交给调用方的东西（GGUF 档 = 源本身；其余 = `()`）。
pub trait FamilyLoad<D: DeviceClient> {
    type Model: Loadable;
    type Source: WeightSource;
    type Plan;
    type Extra;

    /// 族名（日志/诊断；`"qwen4"` / `"qwen35"`）。
    const FAMILY: &'static str;

    /// 设备面（`build` 与 `eval_load` 共用同一个）。
    fn face(&mut self) -> &mut D;

    /// ① **建空模型 + 打开权重源**（族特有；不碰装载循环）。
    fn build(
        &mut self,
        plan: &Self::Plan,
        ctx: &LoaderCtx,
    ) -> Result<(Self::Model, Self::Source), ModelError>;

    /// ② `eval_load` **之前**的族钩子。
    ///
    /// Qwen4 的 MTP 头必须在这里建：它要在主权重装载**同一个源**上跑，
    /// 而 `eval_load` 之后源就释放了（没有第二次机会）。
    fn pre_eval(
        &mut self,
        _model: &mut Self::Model,
        _src: &Self::Source,
        _plan: &Self::Plan,
        _ctx: &LoaderCtx,
    ) -> Result<(), ModelError> {
        Ok(())
    }

    /// ③ `eval_load` **之后**的族钩子（默认无）。
    fn post_eval(
        &mut self,
        _model: &mut Self::Model,
        _src: &Self::Source,
        _plan: &Self::Plan,
        _ctx: &LoaderCtx,
    ) -> Result<(), ModelError> {
        Ok(())
    }

    /// ④ 源的去向：`()` = 丢弃；GGUF 档 = 交还调用方（取专家 bank 用）。
    fn take_extra(&mut self, src: Self::Source) -> Self::Extra;
}

/// **装载相计时**（2026-12-19 用户要求："加载速度这边也埋一些针"）。
///
/// 两个出口（同一份数据）：
/// - `log_info!("load-fam")` 一行，人类可读：`[load-fam] qwen4 相: build=… eval=…`；
/// - `owl_shared::metrics` 的 `load.fam.<族>.<相>`（程序化/跨 build 对拍）。
///
/// 记账点 = 流程的四个相（`build` / `pre_eval` / `eval` / `post_eval`），
/// 开销 = 每相一次 `Instant::now()`（装载是一次性路径，量级 µs）。
struct PhaseTimer {
    family: &'static str,
    phase: &'static str,
    t0: Instant,
}

impl PhaseTimer {
    fn new(family: &'static str, phase: &'static str) -> Self {
        Self {
            family,
            phase,
            t0: Instant::now(),
        }
    }
    fn stop(self) -> std::time::Duration {
        let d = self.t0.elapsed();
        owl_shared::metrics::with_metrics_store(|s| {
            s.timer_record_tag(
                &format!("load.fam.{}.{}", self.family, self.phase),
                d,
                file!(),
                line!(),
            )
        });
        d
    }
}

/// **唯一的外层装载流程**（所有模型族共用）。
///
/// 顺序即契约：`build` → `pre_eval` → `eval_load` → `post_eval`。
pub async fn load_with<D, L>(
    loader: &mut L,
    plan: L::Plan,
    ctx: &LoaderCtx,
) -> Result<(L::Model, LoadManifest, L::Extra), ModelError>
where
    D: DeviceClient,
    L: FamilyLoad<D>,
{
    // metrics 必须在相计时之前 init（幂等；引擎侧通常已 init，库内测试/单测没 init）
    let _ = owl_shared::metrics::init_metrics(owl_shared::metrics::MetricsStore::new());
    let t_all = Instant::now();
    let (mut model, src) = {
        let p = PhaseTimer::new(L::FAMILY, "build");
        let out = loader.build(&plan, ctx)?;
        p.stop();
        out
    };
    let t_build = t_all.elapsed();
    {
        let p = PhaseTimer::new(L::FAMILY, "pre_eval");
        loader.pre_eval(&mut model, &src, &plan, ctx)?;
        p.stop();
    }
    let t_pre = t_all.elapsed();
    let manifest = {
        let p = PhaseTimer::new(L::FAMILY, "eval");
        let m = eval_load(&model, loader.face(), &src, ctx).await?;
        p.stop();
        m
    };
    let t_eval = t_all.elapsed();
    {
        let p = PhaseTimer::new(L::FAMILY, "post_eval");
        loader.post_eval(&mut model, &src, &plan, ctx)?;
        p.stop();
    }
    let t_post = t_all.elapsed();
    owl_shared::log_info!(
        "load-fam",
        "{} 装载相: build={:.3}s pre_eval={:.3}s eval={:.3}s post_eval={:.3}s ⇒ 合计 {:.3}s（键 {} 条 / {:.1} MiB）",
        L::FAMILY,
        t_build.as_secs_f64(),
        (t_pre - t_build).as_secs_f64(),
        (t_eval - t_pre).as_secs_f64(),
        (t_post - t_eval).as_secs_f64(),
        t_post.as_secs_f64(),
        manifest.entries().len(),
        manifest.entries().iter().map(|e| e.shape.iter().product::<usize>() * e.dtype.size_bytes()).sum::<usize>() as f64 / (1024.0 * 1024.0),
    );
    Ok((model, manifest, loader.take_extra(src)))
}
