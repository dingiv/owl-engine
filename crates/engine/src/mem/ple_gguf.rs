//! **GGUF 内嵌 PLE 大表**（2026-12-13，Qwen4 GGUF 点火）。
//!
//! Qwen4 的 GGUF 把 PLE 表放在 `per_layer_token_embd.weight`（160,003,584 行 ×
//! `ple_embed_dim` 维，**IQ4_NL 块**，32 元素/块、18 B/块）。与 HF 档的
//! 「128 个 F8_E4M3 shard + 一个全局 scale」不同，这里**没有 scale**，
//! 解量化必须按块做。
//!
//! 纪律（用户裁决 2026-12-13：不在 CPU 上解码/切数组）：
//! - host 只做**行字节搬运**（`memcpy` 需要的那 `T×heads` 行，每行
//!   `dim/32×18` B；T=1024/16 头/128 维 ⇒ ~1.2 MiB）；
//! - 反量化在**设备核** `gguf.dequant_rows`（与 embed 查表同一条核）上做。
//!
//! 只读；不做 LRU/预取（页由内核 page cache 管）。行号越界 = 结构化错误。

use std::path::Path;

use owl_iface::contract::ModelError;
use owl_models::formats::qwen4_gguf_source::Qwen4GgufSource;

/// **每步复用的设备暂存**（2026-12-13：早先每步 `htod` 都新分配
/// `ple.blocks`/`ple.ids.sub` ⇒ 一轮 32 token 泄漏 65 块，N4 未归还清单报警）。
#[derive(Clone)]
pub(crate) struct PleStaging {
    pub(crate) blocks: owl_iface::contract::Bytes,
    pub(crate) ids: owl_iface::contract::Bytes,
    pub(crate) cap_rows: usize,
}

/// GGUF 版 PLE 表句柄（自有 mmap；`Drop` = munmap）。
pub(crate) struct GgufPleTable {
    src: Qwen4GgufSource,
    rows: u64,
    dim: usize,
    row_bytes: usize,
    ty: owl_models::formats::gguf::GgmlTy,
    /// **常驻副本**（`[store.ple] table="pinned"` 在 GGUF 档的真实语义）。
    ///
    /// 为什么必须有：GGUF 的 PLE 表只能 mmap，而 10.7 GiB 的**文件页**在内存
    /// 压力下会被淘汰 —— 实测每轮 32 行的 gather 要 **0.19~2.3 ms**（同一二进制，
    /// 随邻居占内存漂 12×），且一轮产生 ~40 次 **major fault**（`/proc/PID/stat`
    /// 采样定谳），单次随机页触碰 112 µs（独立进程直读同文件实测）。
    /// 拷进匿名内存 = 不可被页缓存回收（无 swap）⇒ 稳态 ~10 µs/轮。
    /// `None` = 档位是 mmap / 内存不够 / 分配失败 ⇒ 退回 mmap 切片（行为同前）。
    pinned: Option<Vec<u8>>,
    /// 设备暂存（**只增不减**；行数变大时重分配一次）。
    staging: std::sync::Mutex<Option<PleStaging>>,
}

impl GgufPleTable {
    /// 打开**首片**并核对表几何（`dim` = 期望的 `ple_embed_dim`）。
    pub(crate) fn open(
        first_shard: &Path,
        dim: usize,
        tier: owl_shared::config::PleTableTier,
    ) -> Result<Self, ModelError> {
        let src = Qwen4GgufSource::open(first_shard)?;
        let (rows, got_dim, ty, row_bytes) = src.ple_facts()?;
        if dim != 0 && got_dim != dim {
            return Err(ModelError::Msg(format!(
                "PLE(gguf): 表宽 {got_dim} ≠ cfg.head_dim {dim}"
            )));
        }
        // **开机预热整表**（2026-12-13 性能第一步）：PLE 是 mmap 按行 gather，
        // 每行一次缺页实测 ~100 µs ⇒ 512-token prefill 8192 行 ≈ +0.8 s
        // （实测 prefill 482 vs PLE-off 1885 t/s）。这里把整表 pread 进页缓存，
        // 与随后的专家 bank DMA 重叠（那时磁盘空闲）。
        {
            let t = std::time::Instant::now();
            let (bytes, skipped) = src.prefetch_ple_parallel(4);
            let d = t.elapsed();
            crate::exec::mrec("ple.gguf.prefetch", d);
            if skipped {
                owl_shared::log_info!("gguf-ple", "表已在页缓存（跳过预热）");
            } else {
                owl_shared::log_info!(
                    "gguf-ple",
                    "预热 {:.2} GiB / {:.2}s（{:.2} GB/s，页缓存）",
                    bytes as f64 / (1u64 << 30) as f64,
                    d.as_secs_f64(),
                    bytes as f64 / 1e9 / d.as_secs_f64().max(1e-9)
                );
            }
        }
        // **常驻化**（2026-12-13 W29）：`table="pinned"` 在 GGUF 档此前只有
        // "mmap + 预热"，等于把热数据交给页缓存去淘汰。这里拷进匿名内存，
        // 然后 `MADV_DONTNEED` 把文件页还给内核（净占用不变）。
        // 门槛：MemAvailable ≥ 1.25× 表字节，否则**明确拒绝**（响亮，不静默 OOM）。
        let mut pinned: Option<Vec<u8>> = None;
        if tier == owl_shared::config::PleTableTier::Pinned {
            let (rb, all) = src.ple_table()?;
            let need = all.len();
            let avail = mem_available_bytes().unwrap_or(0);
            if (avail as f64) < need as f64 * 1.25 {
                owl_shared::log_warn!(
                    "gguf-ple",
                    "常驻副本跳过: MemAvailable {:.1} GiB < 表 {:.1} GiB × 1.25 ⇒ 退回 mmap（每轮会有 major fault）",
                    avail as f64 / (1u64 << 30) as f64,
                    need as f64 / (1u64 << 30) as f64
                );
            } else {
                let t = std::time::Instant::now();
                let mut v: Vec<u8> = Vec::new();
                match v.try_reserve_exact(need) {
                    Ok(()) => {
                        v.extend_from_slice(all);
                        src.ple_dontneed();
                        let d = t.elapsed();
                        crate::exec::mrec("ple.gguf.pin", d);
                        owl_shared::log_info!(
                            "gguf-ple",
                            "常驻副本 {:.2} GiB（匿名内存，行宽 {rb}B）/ {:.2}s",
                            need as f64 / (1u64 << 30) as f64,
                            d.as_secs_f64()
                        );
                        pinned = Some(v);
                    }
                    Err(e) => {
                        owl_shared::log_warn!("gguf-ple", "常驻副本分配失败({e}) ⇒ 退回 mmap")
                    }
                }
            }
        }
        Ok(Self {
            src,
            rows,
            dim: got_dim,
            row_bytes,
            ty,
            pinned,
            staging: std::sync::Mutex::new(None),
        })
    }

    /// 取表字节：优先**常驻副本**，否则 mmap 切片。
    fn table_bytes(&self) -> Result<(usize, &[u8]), ModelError> {
        match &self.pinned {
            Some(v) => Ok((self.row_bytes, v.as_slice())),
            None => self.src.ple_table(),
        }
    }

    pub(crate) fn rows(&self) -> u64 {
        self.rows
    }
    pub(crate) fn dim(&self) -> usize {
        self.dim
    }
    pub(crate) fn row_bytes(&self) -> usize {
        self.row_bytes
    }
    pub(crate) fn ty(&self) -> owl_models::formats::gguf::GgmlTy {
        self.ty
    }
    pub(crate) fn bytes(&self) -> usize {
        self.rows as usize * self.row_bytes
    }

    /// 取（必要时扩容）设备暂存：`blocks[cap, row_bytes]` U8 + `ids[cap]` F32（0..cap）。
    /// **开机期分配设备暂存**（必须在 turn 之外：`face.alloc*` 的块挂在
    /// 当前 turn 名下、turn 结束即回收 —— 在 decode 里分配会得到"下一 turn
    /// 已被释放"的句柄，表现为整轮空输出 + N4 未归还清单报警）。
    ///
    /// `cap_rows` = 单步最大行数（`chunk × heads`）；超了**响亮拒**
    /// （不静默扩容：turn 内扩容同样会挂到 turn 账上）。
    pub(crate) async fn alloc_staging<D: owl_iface::contract::DeviceClient>(
        &self,
        face: &mut D,
        cap_rows: usize,
    ) -> Result<(), ModelError> {
        use owl_iface::contract::Dtype;
        let cap = cap_rows.next_power_of_two().max(64);
        let blocks = face
            .alloc_uninit(Dtype::U8, cap * self.row_bytes, "ple.blocks")
            .await?;
        let ids = face.alloc_uninit(Dtype::F32, cap, "ple.ids.sub").await?;
        let ident: Vec<u8> = (0..cap as u32)
            .flat_map(|v| (v as f32).to_le_bytes())
            .collect();
        face.htod_borrowed(&ids, 0, &ident).await?;
        let mut g = self.staging.lock().unwrap_or_else(|e| e.into_inner());
        *g = Some(PleStaging {
            blocks,
            ids,
            cap_rows: cap,
        });
        Ok(())
    }

    /// 取已分配的暂存（行数超容量 ⇒ 响亮拒，见 [`Self::alloc_staging`]）。
    pub(crate) fn staging_for(&self, rows: usize) -> Result<PleStaging, ModelError> {
        let g = self.staging.lock().unwrap_or_else(|e| e.into_inner());
        match g.as_ref() {
            Some(s) if s.cap_rows >= rows => Ok(s.clone()),
            Some(s) => Err(ModelError::Msg(format!(
                "PLE(gguf): 本步 {rows} 行 > 暂存容量 {} 行（chunk×heads 超出开机预算）",
                s.cap_rows
            ))),
            None => Err(ModelError::Msg(
                "PLE(gguf): 设备暂存未分配（boot 期 alloc_staging 缺失）".into(),
            )),
        }
    }

    /// **按行号 gather 原始块字节**（`ids.len() × row_bytes`，零解码）。
    pub(crate) fn gather_blocks(&self, ids: &[u32], out: &mut [u8]) -> Result<(), ModelError> {
        let need = ids.len() * self.row_bytes;
        if out.len() < need {
            return Err(ModelError::Msg(format!(
                "PLE(gguf) gather: 目标 {}B < 需 {need}B",
                out.len()
            )));
        }
        // **表查一次**（2026-12-13 W28）：原实现对每行调一次 `ple_rows_bytes`，
        // 每次都重做 `set.tensor()` + `tensor_bytes()` 两次名字解析 ⇒ 32 行 =
        // 64 次查表 = 0.40 ms/步（搬的字节只有 2.3 KB）。整表只读 ⇒ 切一次。
        let t_lk = std::time::Instant::now();
        let (rb, table) = self.table_bytes()?;
        crate::exec::mrec("spec.prep.ple.lookup", t_lk.elapsed());
        if rb != self.row_bytes {
            return Err(ModelError::Msg(format!(
                "PLE(gguf) gather: 行宽 {} ≠ 表的 {rb}",
                self.row_bytes
            )));
        }
        let t_cp = std::time::Instant::now();
        for (i, id) in ids.iter().enumerate() {
            if *id as u64 >= self.rows {
                return Err(ModelError::Msg(format!(
                    "PLE(gguf) gather: 行号 {id} 越界（表 {} 行）",
                    self.rows
                )));
            }
            let lo = *id as usize * rb;
            out[i * rb..(i + 1) * rb].copy_from_slice(&table[lo..lo + rb]);
        }
        crate::exec::mrec("spec.prep.ple.copy", t_cp.elapsed());
        Ok(())
    }
}

/// `/proc/meminfo` 的 `MemAvailable`（字节）。读不到 ⇒ `None`（调用方按 0 处理 ⇒ 不常驻）。
fn mem_available_bytes() -> Option<u64> {
    let txt = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}
