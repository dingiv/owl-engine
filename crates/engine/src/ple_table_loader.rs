//! **PLE 大表专用装载器**（2026-12-05）。
//!
//! PLE 表不是模型层的权重：它是 128 个 `F8_E4M3` shard。两种落地
//! （`[store.ple] table`）：
//!
//! - `pinned`：装进一块 **pinned host-mapped 段**（`PleHostTable`，UVA
//!   设备别名；零显存），查表核直读 host alias；
//! - `mmap`：直接映射检查点 shard（不复制/不 pin），运行期 host gather →
//!   f16 → `htod` 进 `ple_emb` 槽。
//!
//! 因此它不能走 `eval_load` 的“权重 → 设备块”路径，单独一个 loader 更清楚
//! （下面流程 = pinned 档）：
//!
//! ```text
//! open source/index        mmap 33 shards
//! read scale               一个 BF16 标量
//! host_alloc               128 个 shard 的 pinned 段（不是 cudaMalloc）
//! copy shards              8 路并行：mmap → pinned（F8 原字节，零解量化）
//! attach (TP rank1)        UVA 挂 rank0 的同一段（不读盘、不分配）
//! ```
//!
//! 每次装载打印**锚点账**：open / scale / alloc / copy / total，以及
//! 单 shard 的 min/p50/max 和最慢 shard；冷盘时能直接看出卡在
//! `host_alloc`、磁盘读，还是 pinned 写。
//!
//! 不变量：
//! - 只接受 `shards > 0` 且 `padded % shards == 0`；
//! - 每个 worker 只写 `bytes_mut().chunks_mut` 的互不相交块；
//! - 源 shard 是 F8 原生字节；缺键/ dtype 不符 = 结构化拒。

use std::time::Instant;

use owl_iface::contract::{DeviceClient, ModelError};
use owl_models::formats::safetensors::SafeTensorsSource;
use owl_models::module::WeightSource as _;

use crate::engine::PleShare;
use crate::loader::PleLoad;
use crate::mem::ple_host::PleHostTable;
use crate::mem::ple_table::PleTable;
use owl_models::formats::ple_mmap::PleMmapTable;

/// 装载锚点（全部秒；`copy_s` 是 128 shard 的墙钟，不是 CPU 时间）。
#[derive(Clone, Debug, Default)]
pub(crate) struct PleTableLoadReport {
    pub rows: u64,
    pub dim: usize,
    pub shards: usize,
    pub workers: usize,
    pub bytes: usize,
    pub open_s: f32,
    pub scale_s: f32,
    pub alloc_s: f32,
    pub copy_s: f32,
    /// mmap 档：建映射 + 指纹的墙钟（不含后续按需入页）。
    pub mmap_s: f32,
    /// 表内容指纹（每 shard 三段 4 KiB 采样；确定性锚点）的墙钟。
    pub fingerprint_s: f32,
    pub total_s: f32,
    pub shard_min_s: f32,
    pub shard_p50_s: f32,
    pub shard_max_s: f32,
    pub slowest: Option<(usize, f32)>,
    pub attached: bool,
}

impl PleTableLoadReport {
    /// 装载分相：数值进 metrics（`[probes] perf_level` 门后可按 `--perf-dump` 取），
    /// 一行人读日志走 `log_info!`（tag `ple-table`；级别 = `[log] level`）。
    ///
    /// 2026-12-18 clean-code 轮：原实现直写 stderr 并把四相拼进一行 —— 既绕过
    /// 日志框架（无级别/tag/落盘），又让计时无法聚合。
    pub(crate) fn log(&self, tag: &str) {
        crate::exec::mrec(
            "ple.table.total",
            std::time::Duration::from_secs_f32(self.total_s),
        );
        crate::exec::mrec(
            "ple.table.open",
            std::time::Duration::from_secs_f32(self.open_s),
        );
        crate::exec::mrec(
            "ple.table.scale",
            std::time::Duration::from_secs_f32(self.scale_s),
        );
        crate::exec::mrec(
            "ple.table.alloc",
            std::time::Duration::from_secs_f32(self.alloc_s),
        );
        crate::exec::mrec(
            "ple.table.copy",
            std::time::Duration::from_secs_f32(self.copy_s),
        );
        crate::exec::mrec(
            "ple.table.mmap",
            std::time::Duration::from_secs_f32(self.mmap_s),
        );
        if self.mmap_s > 0.0 {
            owl_shared::log_info!(
                "ple-table",
                "{tag}: mmap open {:.3}s / total {:.2}s · {}×{} F8 / {} shard × {:.1} GiB（零 pinned；按需入页）",
                self.mmap_s,
                self.total_s,
                self.rows,
                self.dim,
                self.shards,
                self.bytes as f64 / (1u64 << 30) as f64
            );
            return;
        }
        if self.attached {
            owl_shared::log_info!(
                "ple-table",
                "{tag}: attach {:.2}s / total {:.2}s（rank1 挂 rank0 段，零读盘零分配）",
                self.alloc_s,
                self.total_s
            );
            return;
        }
        let gbps = if self.copy_s > 0.0 {
            self.bytes as f64 / (1u64 << 30) as f64 / self.copy_s as f64
        } else {
            0.0
        };
        owl_shared::log_info!(
            "ple-table",
            "{tag}: open {:.3}s + scale {:.3}s + host_alloc {:.2}s + copy {:.2}s + fp {:.2}s = total {:.2}s · \
             {}×{} F8 / {} shard × {:.1} GiB / {} workers · {:.2} GiB/s · shard min/p50/max {:.1}/{:.1}/{:.1}ms · slowest #{} {:.1}ms",
            self.open_s,
            self.scale_s,
            self.alloc_s,
            self.copy_s,
            self.fingerprint_s,
            self.total_s,
            self.rows,
            self.dim,
            self.shards,
            self.bytes as f64 / (1u64 << 30) as f64,
            self.workers,
            gbps,
            self.shard_min_s * 1e3,
            self.shard_p50_s * 1e3,
            self.shard_max_s * 1e3,
            self.slowest.map(|x| x.0).unwrap_or(0),
            self.slowest.map(|x| x.1).unwrap_or(0.0) * 1e3
        );
    }
}

/// **表内容指纹**（每 shard 三段 4 KiB 采样，FNV-1a 64）。
///
/// 用途 = boot 日志里的**确定性锚点**：两次 boot 的 `fold` 必须逐位相同。
/// 表是 19 GiB，全量哈希太贵；每 shard 取 0 / 37% / 73% 三个窗口，
/// 足以抓到"某个 shard 没装 / 装到错偏移"这类整块错误。
fn table_fingerprint(table: &mut PleHostTable, shards: usize) -> (u64, u64, usize, usize) {
    const WIN: usize = 4096;
    let bytes = table.bytes_mut();
    if shards == 0 || bytes.len() < shards * WIN {
        return (0, 0, 0, 0);
    }
    let shard_bytes = bytes.len() / shards;
    let mut fold = 0xcbf2_9ce4_8422_2325u64;
    let mut xor = 0u64;
    let mut zero_win = 0usize;
    let mut n_win = 0usize;
    for sh in 0..shards {
        let base = sh * shard_bytes;
        for frac in [0.0f64, 0.37, 0.73] {
            let off = base + ((shard_bytes - WIN) as f64 * frac) as usize;
            let w = &bytes[off..off + WIN];
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            let mut nz = false;
            for b in w {
                h ^= *b as u64;
                h = h.wrapping_mul(0x1_0000_01b3);
                nz |= *b != 0;
            }
            fold = fold.rotate_left(5) ^ h;
            xor ^= h;
            n_win += 1;
            if !nz {
                zero_win += 1;
            }
        }
    }
    (fold, xor, zero_win, n_win)
}

pub(crate) struct PleTableLoader;

impl PleTableLoader {
    /// 打开/分配/流式写入 PLE 表。`attach_host` = Some 时只挂载（rank1）。
    pub(crate) async fn load<D: DeviceClient>(
        face: &mut D,
        load: &PleLoad,
        attach_host: Option<u64>,
        publish: Option<&PleShare>,
        mode: owl_shared::config::PleTableTier,
    ) -> Result<(PleTable, PleTableLoadReport), ModelError> {
        let t_total = Instant::now();
        // **GGUF 档**（2026-12-13）：表内嵌在 gguf 里（IQ4_NL 块），
        // 零分配 / 零拷贝 —— 每步 host gather 行字节 + 设备解量化。
        if let Some(first) = &load.gguf {
            let t = Instant::now();
            let table = super::mem::ple_gguf::GgufPleTable::open(first, load.cfg.head_dim(), mode)?;
            let rows = table.rows();
            let dim = table.dim();
            let need = load.layout.padded_rows(load.cfg.vocab_pad_divisor)?;
            if rows < need {
                return Err(ModelError::Msg(format!(
                    "PLE(gguf): 表 {rows} 行 < 布局需要 {need} 行"
                )));
            }
            // **Pinned 档在 GGUF 档退化为 mmap**（2026-12-11 实测）：驱动拒绝
            // pin file-backed mmap（`cuMemHostRegister` = CUDA_ERROR_INVALID_VALUE），
            // 而 CPU 拷贝 10.7 GiB 又违反"装载期不许 CPU 拷贝" ⇒ 直接用 mmap 切片
            // （按行 gather，代价 = 运行期偶发缺页，实测 0.19~2.3 ms/turn）。
            // 设备暂存：单步最大行数 = 预填块 × PLE 头数（Qwen4：chunk 1024 × 16）。
            // 开机期分配（turn 之外）；给 4× 余量覆盖 verify/投机行。
            let heads = load.cfg.ngram_heads().max(1);
            // 单步最大行数 = chunk × heads；chunk 取 4096（配置上限）⇒ 给足余量。
            let cap_rows = (4096usize * heads).max(1024);
            table.alloc_staging(face, cap_rows).await?;
            let report = PleTableLoadReport {
                rows,
                dim,
                shards: load.cfg.split_ngram_parts,
                workers: 0,
                bytes: table.bytes(),
                open_s: t.elapsed().as_secs_f32(),
                total_s: t_total.elapsed().as_secs_f32(),
                ..Default::default()
            };
            return Ok((PleTable::Gguf(table), report));
        }
        let cfg = &load.cfg;
        let padded = load.layout.padded_rows(cfg.vocab_pad_divisor)?;
        let dim = cfg.head_dim();
        let shards = cfg.split_ngram_parts;
        if shards == 0 || !padded.is_multiple_of(shards as u64) {
            return Err(ModelError::Msg(format!(
                "PLE 表: padded_rows {padded} 不能被 shard 数 {shards} 整除"
            )));
        }
        let rows_per = padded / shards as u64;
        let n_elems = (rows_per as usize)
            .checked_mul(dim)
            .ok_or_else(|| ModelError::Msg("PLE 表: 单 shard 元素数溢出".into()))?;
        let base = format!("model.language_model.layers.{}.ple", cfg.layer_index - 1);

        let t_open = Instant::now();
        let src = SafeTensorsSource::open_dir_allow_metadata(&load.dir)?;
        let open_s = t_open.elapsed().as_secs_f32();

        let t_scale = Instant::now();
        let scale_key = format!("{base}.ple_embedding.ngram_embedding.weight_scale");
        let scale = src
            .take(&scale_key)?
            .and_then(|v| v.first().copied())
            .ok_or_else(|| ModelError::Msg(format!("PLE 表: 检查点缺 {scale_key}")))?;
        let scale_s = t_scale.elapsed().as_secs_f32();

        let mut report = PleTableLoadReport {
            rows: padded,
            dim,
            shards,
            workers: 0,
            bytes: (padded as usize)
                .checked_mul(dim)
                .ok_or_else(|| ModelError::Msg("PLE 表: 表字节溢出".into()))?,
            open_s,
            scale_s,
            ..Default::default()
        };

        if mode == owl_shared::config::PleTableTier::Mmap {
            if attach_host.is_some() || publish.is_some() {
                return Err(ModelError::Msg(
                    "PLE 表: mmap 档不做跨 rank attach/publish（每 rank 各自映射）".into(),
                ));
            }
            let t = Instant::now();
            let table = PleMmapTable::open(&load.dir, &base, shards, padded, dim, scale)?;
            report.mmap_s = t.elapsed().as_secs_f32();
            report.total_s = t_total.elapsed().as_secs_f32();
            let (fold, xor) = table.fingerprint()?;
            owl_shared::log_info!(
                "ple-table",
                "mmap 指纹: shards={shards} fold={fold:016x} xor={xor:016x}（两次 boot 必须一致）"
            );
            return Ok((PleTable::Mmap(table), report));
        }
        if let Some(host) = attach_host {
            let t = Instant::now();
            let table =
                PleHostTable::attach(face, host, padded, dim, scale, "ple.table.attach").await?;
            // **attach 必须自证**：设备侧真查几行，与 host 侧字节的 CPU 反量化
            // 逐位比。看不见表时表现为"输出变蠢"而不是报错，这里把它变成
            // 结构化失败（2026-12-05 L4）。
            crate::exec::ple::PleRuntime::verify_alias(face, &table, &[0, padded / 2, padded - 1])
                .await?;
            report.attached = true;
            report.alloc_s = t.elapsed().as_secs_f32();
            report.total_s = t_total.elapsed().as_secs_f32();
            return Ok((PleTable::Pinned(table), report));
        }

        let t_alloc = Instant::now();
        let mut table = PleHostTable::alloc(face, padded, dim, scale, "ple.table").await?;
        report.alloc_s = t_alloc.elapsed().as_secs_f32();

        const PLE_WORKERS: usize = 8;
        let workers = PLE_WORKERS.min(shards);
        let per_worker = shards.div_ceil(workers);
        let chunk_bytes = per_worker
            .checked_mul(n_elems)
            .ok_or_else(|| ModelError::Msg("PLE 表: worker 块字节溢出".into()))?;
        let keys: Vec<String> = (0..shards)
            .map(|i| format!("{base}.ple_embedding.ngram_embedding.shard_{i}.weight"))
            .collect();
        let t_copy = Instant::now();
        let mut shard_times: Vec<(usize, f32)> = Vec::with_capacity(shards);
        std::thread::scope(|scope| -> Result<(), ModelError> {
            let mut handles = Vec::new();
            for (wi, chunk) in table.bytes_mut().chunks_mut(chunk_bytes).enumerate() {
                let first = wi * per_worker;
                let last = (first + per_worker).min(shards);
                if first >= last {
                    break;
                }
                let keys = &keys;
                let src = &src;
                handles.push(
                    scope.spawn(move || -> Result<Vec<(usize, f32)>, ModelError> {
                        let mut out = Vec::with_capacity(last - first);
                        for (i, key) in keys.iter().enumerate().take(last).skip(first) {
                            let off = (i - first) * n_elems;
                            let dst = &mut chunk[off..off + n_elems];
                            let t = Instant::now();
                            let got = src.copy_native_into_retain(key, 0, n_elems, dst)?;
                            if got.is_none() {
                                return Err(ModelError::Msg(format!(
                                    "PLE 表: {key} 没有 F8_E4M3 原始字节通道"
                                )));
                            }
                            out.push((i, t.elapsed().as_secs_f32()));
                        }
                        Ok(out)
                    }),
                );
            }
            for h in handles {
                let mut part = h
                    .join()
                    .map_err(|_| ModelError::Msg("PLE 表: 装载线程 panic".into()))??;
                shard_times.append(&mut part);
            }
            Ok(())
        })?;
        report.copy_s = t_copy.elapsed().as_secs_f32();
        report.workers = workers;
        report.total_s = t_total.elapsed().as_secs_f32();
        if shard_times.len() != shards {
            return Err(ModelError::Msg(format!(
                "PLE 表: 实际装入 {} shard ≠ {shards}",
                shard_times.len()
            )));
        }
        // **发布点 = 拷贝完成后**（2026-12-05 L4 定谳）。
        //
        // 此前是 `alloc` 一回来就 publish：对端拿到的是一个**还没内容**的段，
        // 它什么时候开始读取决于两个 rank 装载线程的相对进度 ⇒ 同一 prompt
        // 在不同进程里时好时坏（PLE 开必现，PLE 关不出现）。表指针放进
        // 设备别名读，主机侧写完不代表对端可见性就绪；这里用"写完再发地址"
        // 把时序钉死（UVA 段设备侧读取发生在首步推理，远晚于本函数返回）。
        if let Some(share) = publish {
            share.publish(table.host_addr())?;
        }

        let t_fp = Instant::now();
        let (fold, xor, zero_win, n_win) = table_fingerprint(&mut table, shards);
        report.fingerprint_s = t_fp.elapsed().as_secs_f32();
        report.total_s = t_total.elapsed().as_secs_f32();
        owl_shared::log_info!(
            "ple-table",
            "指纹: shards={shards} fold={fold:016x} xor={xor:016x} 零窗={zero_win}/{n_win}\
             （两次 boot 必须一致；不一致 = 表装载非确定）"
        );
        shard_times.sort_by(|a, b| a.1.total_cmp(&b.1));
        report.shard_min_s = shard_times.first().map(|x| x.1).unwrap_or(0.0);
        report.shard_p50_s = shard_times[shards / 2].1;
        report.shard_max_s = shard_times.last().map(|x| x.1).unwrap_or(0.0);
        report.slowest = shard_times.last().copied();
        Ok((PleTable::Pinned(table), report))
    }
}
