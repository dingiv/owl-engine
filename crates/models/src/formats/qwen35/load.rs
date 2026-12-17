//! **Qwen3.5 族的装载类**（2026-12-19）：与 Qwen4 **同一个契约**
//! [`crate::formats::loader::FamilyLoad`]，**同一条外层流程**
//! [`crate::formats::loader::load_with`]。
//!
//! 与 Qwen4 的差别只在「源」和「计划」：
//!
//! ```text
//! Qwen4  : 源 = Qwen4BankSource / Qwen4DenseW4Source / Qwen4GgufSource
//!          计划 = Qwen4LoadPlan（bank/paged/head/dense/mtp 量化档 + PLE）
//! Qwen3.5: 源 = HfDirSource / GgufFileSource（本模块统一成 `Qwen35Source`）
//!          计划 = `PlanIntent`（quant/head/embed/rope_cap）
//! ```
//!
//! 于是引擎侧不再有「每个模型一个 `load_qwenXX_*` 自由函数」：
//! `ModelLoader` 只构造族装载类 + 传一个 plan，剩下的（装载 + 词表/rope/视觉
//! 装配）走同一套记账。

use owl_iface::contract::{DeviceClient, ModelError};

use crate::contract::Dtype;
use crate::formats::model_source::{ModelSource, PlanIntent};
use crate::model::Model;
use crate::module::LoadManifest;
use crate::module::{LoaderCtx, NativeCopy, PrefetchRange, Taken, WeightSource};

/// **一族一个 Plan**：Qwen3.5 的装载**参数**（源是 loader 的状态，不在 plan 里）。
pub struct Qwen35LoadPlan<'a> {
    /// 计划意图（量化/头/表/rope 容量）。
    pub intent: PlanIntent,
    /// 供诊断：来源 tag（`27B-AWQ` / `GGUF` …）。
    pub log_tag: &'a str,
}

/// **权重源包装**：把「族源（`ModelSource`）」收成本 crate 的 `WeightSource` 面。
///
/// 为什么要包一层：`load_with` 的 `Source` 必须实现 `WeightSource`，而族源只
/// 承诺 `weights() -> &dyn WeightSource`；包装体持有源，`take_extra` 再原样
/// 交回引擎（它还要拿源去取 tokenizer / rope / vision / draft_dir）。
pub struct Qwen35Source(pub Box<dyn ModelSource>);

impl Qwen35Source {
    fn inner(&self) -> &dyn WeightSource {
        self.0.weights()
    }
}

impl WeightSource for Qwen35Source {
    fn owns_shard(&self) -> bool {
        self.inner().owns_shard()
    }
    fn raw_slice(&self, key: &str) -> Taken<&[u8]> {
        self.inner().raw_slice(key)
    }
    fn raw_slice_at(&self, key: &str, expert: usize) -> Taken<&[u8]> {
        self.inner().raw_slice_at(key, expert)
    }
    fn prefetch(&self, keys: &[&str]) {
        self.inner().prefetch(keys)
    }
    fn prefetch_many(&self, ranges: &[PrefetchRange<'_>]) {
        self.inner().prefetch_many(ranges)
    }
    fn prefetch_per_rank(&self) -> bool {
        self.inner().prefetch_per_rank()
    }
    fn prefetch_finish(&self) {
        self.inner().prefetch_finish()
    }
    fn take(&self, key: &str) -> Taken<Vec<f32>> {
        self.inner().take(key)
    }
    fn take_range(&self, key: &str, offset_elems: usize, len: usize) -> Taken<Vec<f32>> {
        self.inner().take_range(key, offset_elems, len)
    }
    fn elem_len(&self, key: &str) -> Taken<usize> {
        self.inner().elem_len(key)
    }
    fn elem_shape(&self, key: &str) -> Taken<Vec<usize>> {
        self.inner().elem_shape(key)
    }
    fn native_dtype(&self, key: &str) -> Taken<Dtype> {
        self.inner().native_dtype(key)
    }
    fn copy_native_into(
        &self,
        key: &str,
        offset_elems: usize,
        len: usize,
        dst: &mut [u8],
    ) -> Taken<()> {
        self.inner().copy_native_into(key, offset_elems, len, dst)
    }
    fn copy_native_many(&self, copies: &[NativeCopy<'_>], dst: &mut [u8]) -> Taken<()> {
        self.inner().copy_native_many(copies, dst)
    }
    fn convert_chunk_into_bytes(
        &self,
        key: &str,
        offset_elems: usize,
        len: usize,
        dst: &mut [u8],
        dtype: Dtype,
    ) -> Taken<()> {
        self.inner()
            .convert_chunk_into_bytes(key, offset_elems, len, dst, dtype)
    }
}

/// **门面类**：一族一个装载类（与 [`crate::formats::qwen4::load::Qwen4Loader`] 同形）。
pub struct Qwen35Loader<'a, D: DeviceClient> {
    face: &'a mut D,
    source: Option<Box<dyn ModelSource>>,
    quant_plan: Option<Option<crate::module::QuantPlan>>,
}

impl<'a, D: DeviceClient> Qwen35Loader<'a, D> {
    /// 工厂：设备面 + 已打开的族源（HF 目录 / GGUF 单文件，按装载臂构造）。
    pub fn new(face: &'a mut D, source: Box<dyn ModelSource>) -> Self {
        Self {
            face,
            source: Some(source),
            quant_plan: None,
        }
    }

    /// 装载并交出 `(模型, 清单, 族源, 单值计划)`。
    ///
    /// 族源要交回：引擎随后用它取 tokenizer / rope / vision / `draft_dir`。
    pub async fn load(
        &mut self,
        plan: Qwen35LoadPlan<'a>,
        ctx: &LoaderCtx,
    ) -> Result<
        (
            Model,
            LoadManifest,
            Box<dyn ModelSource>,
            Option<crate::module::QuantPlan>,
        ),
        ModelError,
    > {
        let (model, manifest, (src, quant)) =
            crate::formats::loader::load_with(self, plan, ctx).await?;
        Ok((model, manifest, src.0, quant))
    }
}

impl<'a, D: DeviceClient> crate::formats::loader::FamilyLoad<D> for Qwen35Loader<'a, D> {
    type Model = Model;
    type Source = Qwen35Source;
    type Plan = Qwen35LoadPlan<'a>;
    type Extra = (Qwen35Source, Option<crate::module::QuantPlan>);

    const FAMILY: &'static str = "qwen35";

    fn face(&mut self) -> &mut D {
        self.face
    }

    fn build(
        &mut self,
        plan: &Self::Plan,
        _ctx: &LoaderCtx,
    ) -> Result<(Self::Model, Self::Source), ModelError> {
        // 族源的**模型构造**统一在这里：HF 目录 / GGUF 只差 `ModelSource` 的实现。
        let source = self
            .source
            .take()
            .ok_or_else(|| ModelError::Msg("Qwen35 loader: 源已交出（build 只跑一次）".into()))?;
        let t = std::time::Instant::now();
        let built = source.build_model(&plan.intent)?;
        let d = t.elapsed();
        owl_shared::metrics::with_metrics_store(|s| {
            s.timer_record_tag("load.qwen35.build_model", d, file!(), line!())
        });
        owl_shared::log_info!("load-fam", "qwen35 建模型 {:.3}s", d.as_secs_f64());
        self.quant_plan = Some(built.quant_plan);
        Ok((built.model, Qwen35Source(source)))
    }

    fn take_extra(&mut self, src: Self::Source) -> Self::Extra {
        (src, self.quant_plan.flatten())
    }
}
