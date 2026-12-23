//! **PLE 每步输入产出器**（P4 收口，2026-12-05）。
//!
//! 引擎每步要交给模型三件（见 `models::layers::qwen4::ple::PleRun`）：
//!
//! ```text
//! emb   [T, E] f16    n-gram 行号 → host 表查表（`owl_ple_lookup_fp8`）
//! state [slots, C, (K-1)·D] f32   StatePool 的 conv 状态块（按序列槽）
//! slots [S] f32       与 GDN 同源的 slot 号
//! ```
//!
//! 本模块只负责**第一件**（emb）+ 行号计算；`state`/`slots` 由调用方从
//! `StatePool::ple_states()` 与 GDN 的槽表现取（同源纪律见
//! `mem::state::PleStatePlan::check_slots`）。
//!
//! # 行号的两个易错点
//!
//! 1. **跨 chunk 上下文**：n-gram 跨块（trigram 需要前 2 个 token）⇒ 调用方
//!    必须传 `context`（`PleCfg::context_len()` 个前置 token）。缺上下文 =
//!    行号错（不报错，只是查错行）⇒ 本模块要求 `context.len() >= context_len`。
//! 2. **行号上界**：核内不查边界（越界 = 读相邻 host 页）。本模块按
//!    `table.rows()` **逐条校验**，越界 = `Err`。

use owl_iface::contract::{Bytes, DeviceClient, Dtype, ModelError, Shape};
use owl_kernels::client::ple::PleLookupCall;
use owl_models::ple::config::PleCfg;
use owl_models::ple::hash::NgramLayout;
use owl_models::TensorOps;

use crate::loader::PleLoad;
use crate::ple::PleHostTable;
use crate::ple::PleTable;

/// PLE 的常驻运行时（cfg + 行布局 + 表）。
///
/// 生命周期 = 引擎 boot 后整段；`table` 是 pinned host 段或 mmap 表
/// （见 `[store.ple] table`）。
pub(crate) struct PleRuntime {
    cfg: PleCfg,
    layout: NgramLayout,
    table: PleTable,
    /// **常驻 `ple.ids` 设备块**（boot 期分配，256 KiB）：旧形每轮
    /// `htod_async` 现分配 + `free`（各一条 host/server 命令）；
    /// verify 每轮 `spec.prep.ple.write` p50 ~0.16ms，复用后只一条
    /// `htod_batch` 写。`None` = 测试桩/未走 load 的实例（回退旧形）。
    ids_pool: Option<Bytes>,
}

impl PleRuntime {
    pub(crate) fn new(
        cfg: PleCfg,
        layout: NgramLayout,
        table: impl Into<PleTable>,
    ) -> Result<Self, ModelError> {
        let table: PleTable = table.into();
        if layout.ngram_heads() != cfg.ngram_heads() {
            return Err(ModelError::Msg(format!(
                "PLE runtime: layout heads={} ≠ cfg heads={}",
                layout.ngram_heads(),
                cfg.ngram_heads()
            )));
        }
        // 表行数必须覆盖布局（否则行号必然越界）。
        let need = layout.total_rows();
        if table.rows() < need {
            return Err(ModelError::Msg(format!(
                "PLE runtime: host 表 {} 行 < 布局需要的 {need} 行",
                table.rows()
            )));
        }
        if table.dim() != cfg.head_dim() {
            return Err(ModelError::Msg(format!(
                "PLE runtime: 表宽 {} ≠ head_dim {}",
                table.dim(),
                cfg.head_dim()
            )));
        }
        Ok(Self {
            cfg,
            layout,
            table,
            ids_pool: None,
        })
    }

    /// **从检查点把 PLE 大表装进 pinned host 段**（2026-12-05）。
    ///
    /// - 检查点里的 shard 已是 **F8_E4M3**（`weight_scale` 一个 BF16 标量），
    ///   所以装载 = 逐 shard 原始字节直拷进 host 段，**零量化**；
    /// - `attach_host = Some(addr)` = TP 对端：只挂同一段（不读盘、不写）；
    /// - `publish` = owner 分配完成后立刻把 host 地址发给对端（对端先挂上，
    ///   等首步推理时 owner 早已写完；两 rank 的 boot 本来就由 TP 汇合同步）。
    pub(crate) async fn load<D: DeviceClient>(
        face: &mut D,
        load: &PleLoad,
        attach_host: Option<u64>,
        publish: Option<&crate::engine::PleShare>,
        mode: owl_shared::config::PleTableTier,
    ) -> Result<Self, ModelError> {
        let cfg = load.cfg.clone();
        let layout = load.layout.clone();
        let (table, report) =
            crate::ple::PleTableLoader::load(face, load, attach_host, publish, mode)
                .await?;
        report.log("qwen4");
        owl_shared::log_info!(
            "boot",
            "PLE 表就绪：{} 行 × {} 维 × F8（{} MiB）· scale {:.6} · {:.1}s（{}，零显存）",
            table.rows(),
            table.dim(),
            table.bytes() / (1 << 20),
            table.scale(),
            report.total_s,
            table.kind()
        );
        let mut rt = Self::new(cfg, layout, table)?;
        // 256 KiB 常驻 ids 池（65536 行 × u32；覆盖 decode/verify/常见 prefill
        // 分块）；更大 n_ids（罕见巨型 chunk）走旧 htod_async 路径。
        let pool = face
            .alloc(Dtype::U32, 1usize << 16, "ple.ids.pool")
            .await?
            .view(Dtype::U32, 1);
        rt.ids_pool = Some(pool);
        Ok(rt)
    }

    pub(crate) fn cfg(&self) -> &PleCfg {
        &self.cfg
    }

    /// 段是否已在本进程内（TP 对端只 attach：不读盘）。诊断面用。
    #[cfg(test)]
    pub(crate) fn table_bytes(&self) -> usize {
        self.table.bytes()
    }

    /// 每 token 的 embedding 宽度 `E = heads × head_dim`。
    pub(crate) fn embed_dim(&self) -> usize {
        self.cfg.ple_embed_dim
    }

    /// 前端需要的上下文 token 数（= ngram_size-1）。
    pub(crate) fn context_len(&self) -> usize {
        self.cfg.context_len()
    }

    /// `tokens`（本步，`[lo,hi)`）+ `context`（前置）→ 每 (token, head) 的表行号。
    ///
    /// 行号按 `table.rows()` 逐条校验；`context` 不足 = `Err`（不静默补零）。
    pub(crate) fn row_ids(&self, tokens: &[u32], context: &[u32]) -> Result<Vec<u32>, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::Msg("PLE ids: tokens 为空".into()));
        }
        if context.len() < self.context_len() {
            return Err(ModelError::Msg(format!(
                "PLE ids: context {} 不足 {}（ngram 跨块需要前文）",
                context.len(),
                self.context_len()
            )));
        }
        let qsl = [0u32, tokens.len() as u32];
        let rows =
            owl_models::ple::hash::ngram_ids(&self.cfg, &self.layout, tokens, &qsl, context)?;
        let limit = self.table.rows();
        let mut out = Vec::with_capacity(rows.len());
        for (i, r) in rows.into_iter().enumerate() {
            if r >= limit {
                return Err(ModelError::Msg(format!(
                    "PLE ids: 第 {i} 条行号 {r} 越界（表 {limit} 行）"
                )));
            }
            out.push(r as u32);
        }
        Ok(out)
    }

    /// **别名自检**（2026-12-05，L4 定谳面）：设备侧真查几行，与 host 侧
    /// 同一批字节的 CPU 反量化结果逐位比。
    ///
    /// 为什么需要：`host_attach` 收下一个 `u64` 就直接
    /// `cuMemHostGetDevicePointer_v2` —— **没有任何东西证明这个别名真能看到
    /// 那张表**。rank1 的整条 PLE 注入都建在它上面，而"看不见"时的表现是
    /// 输出退化（不是报错），此前只能靠外部分析猜。
    ///
    /// 判据：`h = f16(e4m3(host_byte) * scale)`（查表核同式）；任一行不
    /// 一致 = 别名不可用 ⇒ 结构化拒（宁可 boot 失败，不要静默变蠢）。
    pub(crate) async fn verify_alias<D: DeviceClient>(
        face: &mut D,
        table: &PleHostTable,
        rows_to_probe: &[u64],
    ) -> Result<(), ModelError> {
        let dim = table.dim();
        let n_rows = table.rows();
        if rows_to_probe.is_empty() || dim == 0 {
            return Err(ModelError::Msg("PLE 别名自检: 参数为空".into()));
        }
        let host = table.as_bytes();
        let scale = table.scale();
        let want: Vec<f32> = rows_to_probe
            .iter()
            .flat_map(|r| {
                let off = (*r as usize) * dim;
                host[off..off + dim].iter().map(|b| {
                    half::f16::from_f32(owl_models::ple::fp8::e4m3_to_f32(*b) * scale).to_f32()
                })
            })
            .collect();

        let ids_bytes: Vec<u8> = rows_to_probe
            .iter()
            .flat_map(|r| (*r as u32).to_le_bytes())
            .collect();
        let ids = face
            .htod_async(
                Dtype::U32,
                &Shape::from(vec![rows_to_probe.len()]),
                &ids_bytes,
                "ple.alias.ids",
            )
            .await?;
        let out = face
            .alloc(Dtype::F16, rows_to_probe.len() * dim, "ple.alias.out")
            .await?;
        let call = PleLookupCall::new(
            ids,
            table.block(),
            out.clone().view(Dtype::F16, 2),
            rows_to_probe.len() as u64,
            dim as u64,
            scale,
        )
        .map_err(|e| ModelError::Msg(format!("PLE 别名自检: builder: {e}")))?;
        let _ = face.launch(call.to_launch()).await?;
        let mut buf = vec![0u8; rows_to_probe.len() * dim * 2];
        face.dtoh(&out, &mut buf).await?;
        let got: Vec<f32> = buf
            .chunks_exact(2)
            .map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect();
        let mut bad = Vec::new();
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            if g.to_bits() != w.to_bits() {
                bad.push(format!(
                    "row={} col={} {g} vs {w}",
                    rows_to_probe[i / dim],
                    i % dim
                ));
            }
        }
        if !bad.is_empty() {
            return Err(ModelError::Msg(format!(
                "PLE 别名自检失败: {}/{} 个元素不符（表 {} 行 × {} 列，行 {:?}）: {}",
                bad.len(),
                got.len(),
                n_rows,
                dim,
                rows_to_probe,
                bad.iter().take(4).cloned().collect::<Vec<_>>().join(" | ")
            )));
        }
        owl_shared::log_info!(
            "ple-table",
            "别名自检通过：行 {:?} × {dim} 列逐位一致（设备读 == host 读）",
            rows_to_probe
        );
        Ok(())
    }

    /// 行号 → `emb [T, E]` f16 设备块（查表核读 pinned host 表）。
    ///
    /// 返回 `(查表结果, 设备块 id)`：块由本函数 `face.alloc` 新建，**调用方在
    /// 用完这一 chunk 后必须 free 那个块 id**（`TensorOps::id()` 是**声明节点号**，
    /// 不是设备块 id —— 拿它去 free 会是"幽灵归还"；2026-12-14 实测踩过）。
    pub(crate) async fn emb<D: DeviceClient>(
        &self,
        face: &mut D,
        tokens: &[u32],
        context: &[u32],
    ) -> Result<(TensorOps, u64), ModelError> {
        let t = tokens.len();
        let rows = self.row_ids(tokens, context)?;
        let n_ids = rows.len();
        let out = face
            .alloc(Dtype::F16, n_ids * self.table.dim(), "ple.emb")
            .await?
            .view(Dtype::F16, 2);

        self.write_emb(face, &rows, &out, t).await?;
        Ok((
            TensorOps::of_block(out.id, Dtype::F16, vec![t, self.embed_dim()]),
            out.id,
        ))
    }

    /// **查表写进既有设备块**（decode 图槽：槽是持久块，指针必须稳定）。
    ///
    /// `out` 是 f16 的一段 `n_ids × dim`；调用方保证容量（槽声明）。
    pub(crate) async fn emb_into<D: DeviceClient>(
        &self,
        face: &mut D,
        tokens: &[u32],
        context: &[u32],
        out: &owl_iface::contract::Bytes,
        t: usize,
    ) -> Result<(), ModelError> {
        let t_ids = std::time::Instant::now();
        let rows = self.row_ids(tokens, context)?;
        crate::utils::mrec("spec.prep.ple.ids", t_ids.elapsed());
        if rows.len() != t * self.cfg.ngram_heads() {
            return Err(ModelError::Msg(format!(
                "PLE emb_into: 行号数 {} ≠ T({t}) × heads({})",
                rows.len(),
                self.cfg.ngram_heads()
            )));
        }
        let need = rows.len() * self.table.dim();
        if out.len < need {
            return Err(ModelError::Msg(format!(
                "PLE emb_into: 目标块 {} 元素 < 需要 {need}",
                out.len
            )));
        }
        let t_wr = std::time::Instant::now();
        let r = self.write_emb(face, &rows, out, t).await;
        crate::utils::mrec("spec.prep.ple.write", t_wr.elapsed());
        r
    }

    /// 单发查表（`out` = f16 块；行数 = `t × heads`）。
    async fn write_emb<D: DeviceClient>(
        &self,
        face: &mut D,
        rows: &[u32],
        out: &owl_iface::contract::Bytes,
        _t: usize,
    ) -> Result<(), ModelError> {
        let dim = self.table.dim();
        let n_ids = rows.len();
        // **GGUF 档**（2026-12-13）：表是 IQ4_NL 块 ⇒ host 只搬行字节，
        // 反量化在设备核 `gguf.dequant_rows`（与 embed 查表同一条核）。
        if let Some(t) = self.table.gguf() {
            let t_probe = std::time::Instant::now();
            let n_ids = rows.len();
            let rb = t.row_bytes();
            let mut raw = vec![0u8; n_ids * rb];
            let p_g = std::time::Instant::now();
            t.gather_blocks(rows, &mut raw)?;
            crate::utils::mrec("spec.prep.ple.gather", p_g.elapsed());
            // **暂存复用**（boot 期已分配）：ids 只填一次，每步只传行字节。
            let st = t.staging_for(n_ids)?;
            let p_h = std::time::Instant::now();
            face.htod_borrowed(&st.blocks, 0, &raw).await?;
            crate::utils::mrec("spec.prep.ple.htod", p_h.elapsed());
            let out_t = TensorOps::of_block(out.id, Dtype::F16, vec![n_ids, dim]);
            let tbl_t = TensorOps::of_block(st.blocks.id, Dtype::U8, vec![st.cap_rows, rb]);
            let ids_t = TensorOps::of_block(st.ids.id, Dtype::F32, vec![st.cap_rows]);
            let y = TensorOps::call_dst(&out_t, owl_models::ops::SemanticKernel::GgufDequantRows)
                .arg(&tbl_t)
                .arg(&ids_t)
                .arg_i32(dim as i32)
                .arg_i32(n_ids as i32)
                .arg_i32(n_ids as i32)
                .aux(&[t.ty().code() as usize, n_ids, dim])
                .with_shape(Dtype::F16, vec![n_ids, dim]);
            let p_e = std::time::Instant::now();
            owl_models::interpreters::eval_ops(&y, face)
                .await
                .map_err(|e| ModelError::Msg(format!("PLE(gguf) 解量化: {e}")))?;
            crate::utils::mrec("spec.prep.ple.eval", p_e.elapsed());
            if owl_shared::env_reader::flag("OWL_PLE_TIMING") {
                owl_shared::log_debug!(
                    "ple-timing",
                    "n={n_ids} 行 {:.3} ms",
                    t_probe.elapsed().as_secs_f64() * 1e3
                );
            }
            return Ok(());
        }
        if let PleTable::Mmap(t) = &self.table {
            // mmap 档：host gather → f16 → htod 进目标槽（每步 2–4 MiB）。
            let mut buf = vec![0u8; n_ids * dim * 2];
            t.gather_f16(rows, &mut buf)?;
            face.htod_batch(&[(out, 0, &buf)]).await?;
            return Ok(());
        }
        let ids_bytes: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
        // 常驻池有容量 ⇒ 视图块长度 = n_ids（`PleLookupCall::new` 的 len 校验
        // 只认视图 len；底层 pool 余量不读）+ 单条 `htod_batch` 覆写。
        let (ids, pooled) = match &self.ids_pool {
            Some(pool) if n_ids <= pool.len => {
                (Bytes::new(pool.id, n_ids, Dtype::U32, 1), true)
            }
            _ => (
                face.htod_async(Dtype::U32, &Shape::from(vec![n_ids]), &ids_bytes, "ple.ids")
                    .await?,
                false,
            ),
        };
        if pooled {
            face.htod_batch(&[(&ids, 0, &ids_bytes)]).await?;
        }
        let block = self
            .table
            .block()
            .ok_or_else(|| ModelError::Msg("PLE emb: pinned 档缺设备别名块".into()))?;
        let call = PleLookupCall::new(
            // `clone`：探针（`OWL_QWEN4_PLE_PROBE`）要在发射后回读 `ids` 块。
            ids.clone(),
            block,
            // 视图阶数是**线格式事实**（rank 0 会被准入表拒）
            out.clone().view(Dtype::F16, 2),
            n_ids as u64,
            dim as u64,
            self.table.scale(),
        )
        .map_err(|e| ModelError::Msg(format!("PLE emb: builder: {e}")))?;
        let _ = face.launch(call.to_launch()).await?;
        // **L4 质量探针**（`OWL_QWEN4_PLE_PROBE`）：查表结果逐位对 host 真值。
        // 关档 = 零成本；开档 = 每 chunk 两次 D2H + 一次 host 反量化。
        // 为什么留着：这是"权重/表/行号/反量化"四条链唯一的端到端证据面；
        // 2026-12-06 的整模型 NaN 排查就靠它把 PLE 表从嫌疑名单里划掉。
        if owl_shared::env_reader::flag("OWL_QWEN4_PLE_PROBE") {
            let Some(host) = self.table.pinned() else {
                return Err(ModelError::Msg(
                    "PLE 探针: 只支持 pinned 档（GPU 查表路）；mmap 档走 host gather".into(),
                ));
            };
            self.probe_emb(face, rows, &ids, &ids_bytes, out, host)
                .await?;
        }
        // 常驻池块不归还（boot 期模型生命周期）；回退的每轮块仍按流序 free。
        if !pooled {
            face.free(&[ids.id]).await?;
        }
        Ok(())
    }

    /// 诊断：`ids` 是否真落地 + `out` 是否与 host 表逐位一致（按真实行号）。
    async fn probe_emb<D: DeviceClient>(
        &self,
        face: &mut D,
        rows: &[u32],
        ids: &owl_iface::contract::Bytes,
        ids_bytes: &[u8],
        out: &owl_iface::contract::Bytes,
        table: &crate::ple::PleHostTable,
    ) -> Result<(), ModelError> {
        let dim = self.table.dim();
        let mut got_ids = vec![0u8; ids_bytes.len()];
        face.dtoh(ids, &mut got_ids).await?;
        let bad_ids = got_ids
            .chunks_exact(4)
            .zip(ids_bytes.chunks_exact(4))
            .filter(|(a, b)| a != b)
            .count();
        let mut got = vec![0u8; out.len.min(rows.len() * dim) * 2];
        face.dtoh(out, &mut got).await?;
        let host = table.as_bytes();
        let scale = table.scale();
        let mut bad = 0usize;
        let mut nan = 0usize;
        let mut first: Option<(usize, u16, u16, u32)> = None;
        for (i, g) in got.chunks_exact(2).enumerate() {
            let g = u16::from_le_bytes([g[0], g[1]]);
            let r = rows[i / dim];
            let off = (r as usize) * dim + i % dim;
            let want =
                half::f16::from_f32(owl_models::ple::fp8::e4m3_to_f32(host[off]) * scale).to_bits();
            if half::f16::from_bits(g).is_nan() {
                nan += 1;
            }
            if g != want {
                bad += 1;
                if first.is_none() {
                    first = Some((i, g, want, r));
                }
            }
        }
        let tag = match first {
            None => "逐位一致".to_string(),
            Some((i, g, w, r)) => format!(
                "首个差异 idx={i} row={r} got={:#06x}({}) want={:#06x}({})",
                g,
                half::f16::from_bits(g).to_f32(),
                w,
                half::f16::from_bits(w).to_f32()
            ),
        };
        owl_shared::log_info!(
            "ple-probe",
            "ids {bad_ids}/{n_ids} 不符 · emb {bad}/{n_elems} 不符（NaN {nan}）· 行号 {}..{} · {tag}",
            rows.first().copied().unwrap_or(0),
            rows.iter().copied().max().unwrap_or(0),
            n_ids = rows.len(),
            n_elems = got.chunks_exact(2).count(),
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use owl_models::module::WeightSource as _;

    /// 最小 GpuClient 装配（与 `tests/ple_lookup_gate.rs` 同款 server 线程）。
    fn assemble(ordinal: usize) -> owl_cuda::GpuClient {
        use owl_cuda::{Command, DeviceSelector, GpuClient, GpuServer};
        let (tx, rx) = std::sync::mpsc::channel::<Command>();
        let ids: Vec<&str> = owl_kernels::spec::KERNEL_TAGS
            .iter()
            .map(|t| t.id)
            .filter(|id| *id != "quant.nvfp4")
            .collect();
        let tag_filter = owl_kernels::tag_filter::TagFilter::from_ids(&ids)
            .expect("tag filter")
            .with_prod_kv_layouts();
        let diag = owl_cuda::DiagOpts {
            tag_filter,
            ..Default::default()
        };
        let server = GpuServer::with_diag(rx, DeviceSelector::Ordinal(ordinal), None, diag, false);
        let client = GpuClient::new(tx);
        std::thread::Builder::new()
            .name(format!("owl-ple-emb-gate-{ordinal}"))
            .spawn(move || server.run().expect("server run 异常退出"))
            .expect("起 server 线程失败");
        client
    }

    /// **真机门**：`PleRuntime::emb` 与检查点逐位一致（2026-12-05）。
    ///
    /// 覆盖：128 shard 的**装入顺序**、行号 → 行的映射、E4M3×scale → f16。
    /// 语义真值 = 直接读检查点里被查到的那些行（不经过 host 表）。
    ///
    /// `OWL_QWEN4_FP8=<官方目录> OWL_TEST_DEVICE=41:00.0 cargo test -p owl-engine
    ///  --lib exec::ple::tests::emb_matches_checkpoint -- --nocapture`
    #[test]
    fn emb_matches_checkpoint_if_env() {
        let Some(dir) = std::env::var_os("OWL_QWEN4_FP8") else {
            return;
        };
        let Some(ord) = owl_cuda::test_device_ordinal_opt() else {
            return;
        };
        let dir = std::path::PathBuf::from(dir);
        let cfg = owl_models::formats::qwen4::Qwen4Cfg::from_path(&dir.join("config.json"))
            .expect("Qwen4 config");
        let ple_cfg = cfg.text.ple.clone().expect("本档配置必须带 PLE");
        let layout =
            owl_models::formats::qwen4::load::load_ple_layout(&dir, &cfg).expect("检查点布局");
        let mode = match std::env::var("OWL_PLE_TABLE").ok().as_deref() {
            Some("mmap") => owl_shared::config::PleTableTier::Mmap,
            _ => owl_shared::config::PleTableTier::Pinned,
        };
        let load = PleLoad {
            dir: dir.clone(),
            gguf: None,
            cfg: ple_cfg.clone(),
            layout: layout.clone(),
            table: mode,
        };
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("rt")
            .block_on(async {
                let mut gpu = assemble(ord);
                let t0 = std::time::Instant::now();
                let rt = PleRuntime::load(&mut gpu, &load, None, None, mode)
                    .await
                    .expect("PLE 表装载");
                owl_shared::log_info!(
                    "ple-emb",
                    "表 {:.2} GiB 装载 {:.1}s",
                    rt.table_bytes() as f64 / (1u64 << 30) as f64,
                    t0.elapsed().as_secs_f32()
                );
                let tokens = [248045u32, 8678, 198];
                let ctx = [ple_cfg.eos_token_id, ple_cfg.eos_token_id];
                let rows = rt.row_ids(&tokens, &ctx).expect("rows");
                let n = tokens.len() * rt.embed_dim();
                let out = gpu
                    .alloc(Dtype::F16, n, "ple.test.emb")
                    .await
                    .expect("alloc");
                rt.emb_into(&mut gpu, &tokens, &ctx, &out, tokens.len())
                    .await
                    .expect("emb_into");
                let mut buf = vec![0u8; n * 2];
                gpu.dtoh(&out, &mut buf).await.expect("dtoh");
                (rows, buf)
            });
        let (rows, buf) = rt;
        let dim = ple_cfg.head_dim();
        let padded = layout
            .padded_rows(ple_cfg.vocab_pad_divisor)
            .expect("padded");
        let rows_per = padded / ple_cfg.split_ngram_parts as u64;
        let scale = {
            let src =
                owl_models::formats::safetensors::SafeTensorsSource::open_dir_allow_metadata(&dir)
                    .expect("source");
            let key = format!(
                "model.language_model.layers.{}.ple.ple_embedding.ngram_embedding.weight_scale",
                ple_cfg.layer_index - 1
            );
            src.take(&key).expect("take scale").expect("scale")[0]
        };
        let src =
            owl_models::formats::safetensors::SafeTensorsSource::open_dir_allow_metadata(&dir)
                .expect("source");
        let mut want = vec![0u16; rows.len() * dim];
        let mut row_buf = vec![0u8; dim];
        for (i, &r) in rows.iter().enumerate() {
            let shard = (r as u64 / rows_per) as usize;
            let off = ((r as u64 % rows_per) as usize) * dim;
            let key = format!(
                "model.language_model.layers.{}.ple.ple_embedding.ngram_embedding.shard_{}.weight",
                ple_cfg.layer_index - 1,
                shard
            );
            let got = src
                .copy_native_into(&key, off, dim, &mut row_buf)
                .expect("copy row");
            assert!(got.is_some(), "行 {r} 取字节失败");
            for d in 0..dim {
                let v = owl_models::ple::fp8::e4m3_to_f32(row_buf[d]) * scale;
                want[i * dim + d] = half::f16::from_f32(v).to_bits();
            }
        }
        let got: Vec<u16> = buf
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(got.len(), want.len());
        let bad = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        let first = got.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(0);
        assert_eq!(
            bad,
            0,
            "PLE emb 与检查点不一致：{bad}/{} 个 f16 位不同（首个 idx {first}: got {} want {}）",
            got.len(),
            got.get(first).copied().unwrap_or(0),
            want.get(first).copied().unwrap_or(0)
        );
        owl_shared::log_info!("ple-emb", "{} 行 × {dim} 维逐位一致（T={}）", rows.len(), 3);
    }
    use owl_models::ple::config::PleCfg;
    use owl_models::ple::hash::NgramLayout;

    /// 合成一个 (cfg, layout)：head_dim 取小值，行数够用。
    fn cfg_and_layout() -> (PleCfg, NgramLayout) {
        // head_dim = ple_embed_dim / ngram_heads = 16 / ((3-1)·2) = 4
        let text = serde_json::json!({
            "ple_layer_ids": [2],
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "ngram_vocab_size_base": 64,
            "vocab_size": 128,
            "ple_embed_dim": 16,
            "hc_count": 1,
            "hidden_size": 8,
            "ple_conv_kernel_size": 4,
            "eos_token_id": 0,
            "split_ngram_parts": 1,
            "make_ngram_vocab_size_divisible_by": 1,
            "seed": 12345,
        });
        let cfg = PleCfg::from_text_config(&text, 2, 0).expect("cfg");
        let layout = NgramLayout::synthesize(&cfg).expect("layout");
        (cfg, layout)
    }

    fn table_stub(rows: u64, dim: usize, scale: f32) -> PleHostTable {
        // 只构造句柄做纯逻辑测试（不触碰 host 指针）：行号校验只看 rows/dim。
        PleHostTable::stub(rows, dim, scale)
    }

    #[test]
    fn row_ids_cover_all_heads_and_respect_table() {
        let (cfg, layout) = cfg_and_layout();
        let rt = PleRuntime::new(cfg, layout, table_stub(1 << 20, 4, 0.5)).expect("runtime");
        let tokens = [7u32, 9, 11];
        let context = [3u32, 5];
        let rows = rt.row_ids(&tokens, &context).expect("ids");
        // T × heads（trigram: 2 个阶 × 2 头）
        assert_eq!(rows.len(), tokens.len() * 4);
        assert!(rows.iter().all(|r| *r < (1 << 20)));
    }

    #[test]
    fn row_ids_require_full_context() {
        // context 不足（ngram_size=3 ⇒ 需要 2 个）
        let (cfg, layout) = cfg_and_layout();
        let rt = PleRuntime::new(cfg, layout, table_stub(1 << 20, 4, 0.5)).expect("runtime");
        let err = rt.row_ids(&[1, 2], &[0]).expect_err("context 不足必须拒");
        assert!(err.to_string().contains("context"), "{err}");
    }

    /// 行号上界守卫：constructor 已保证 `表行 >= 布局行`，所以核侧再查一次
    /// 只是**兜底**（正常路径不触发）。这里用一张"恰好够"的表验证合法上界。
    #[test]
    fn row_ids_stay_below_table_rows() {
        let (cfg, layout) = cfg_and_layout();
        let need = layout.total_rows();
        let rt = PleRuntime::new(cfg, layout, table_stub(need, 4, 0.5)).expect("runtime");
        let rows = rt.row_ids(&[1, 2, 3, 4], &[5, 6]).expect("ids");
        assert!(rows.iter().all(|r| (*r as u64) < need), "行号越界");
    }

    #[test]
    fn table_too_small_for_layout_is_rejected() {
        let (cfg, layout) = cfg_and_layout();
        let need = layout.total_rows();
        let err = match PleRuntime::new(cfg, layout, table_stub(need - 1, 4, 0.5)) {
            Ok(_) => panic!("表太小必须拒"),
            Err(e) => e,
        };
        assert!(err.to_string().contains("行"), "{err}");
    }
}
