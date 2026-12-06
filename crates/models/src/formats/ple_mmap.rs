//! **PLE 大表的 mmap 只读视图**（`[store.ple] table = "mmap"`；2026-12-05）。
//!
//! 与 pinned 档（`PleHostTable`，一块 47.68 GiB `cuMemHostAlloc` 段）相对：
//! 本档**不复制、不 pin 内存**，直接把检查点里的 128 个
//! `...ngram_embedding.shard_{i}.weight`（F8_E4M3）按只读 mmap 映射，
//! 行号 → `(shard, row)` → 文件页。页由内核 page cache 管理，内存压力下
//! 可回收（pinned 段不可换出）。
//!
//! 使用面：GPU 查表核需要 pinned UVA ⇒ mmap 档改为**host gather**：
//! `gather_f16(ids)` 把 `T×heads` 行按 `f32 = e4m3(byte) * scale` 转成 f16
//! 字节，再由引擎 `htod` 进 `ple_emb` 槽。每次的载荷很小
//! （T=1024 × 16 head × 128 维 × 2B = 4 MiB）。
//!
//! 边界：这里只做**读**；不写表、不做 LRU（page cache 自己管）、不碰设备。
//! 行号越界 = 结构化错误（不静默读相邻页）。

use std::path::Path;

use rayon::prelude::*;

use crate::contract::ModelError;
use crate::formats::mmap::open_raw_index;

/// 一个 shard 在映射文件里的位置（行数固定 = `rows_per_shard`）。
#[derive(Clone, Copy, Debug)]
struct ShardRef {
    map_ix: usize,
    start: usize,
}

/// mmap 版 PLE 表（只读；`Mmap` 句柄由本结构持有，Drop = munmap）。
pub struct PleMmapTable {
    maps: Vec<crate::formats::mmap::Mmap>,
    shards: Vec<ShardRef>,
    rows_per_shard: u64,
    rows: u64,
    dim: usize,
    scale: f32,
    /// e4m3 字节 → f16 位型（含全局 scale；gather 的查表）
    lut: [u16; 256],
}

impl PleMmapTable {
    /// 打开检查点目录里的全部 PLE shard（**零拷贝**；只建映射 + 校验）。
    ///
    /// `base` = `model.language_model.layers.{L-1}.ple`；`shards` =
    /// `split_ngram_parts`；`padded_rows` 必须被 shards 整除。
    pub fn open(
        dir: &Path,
        base: &str,
        shards: usize,
        padded_rows: u64,
        dim: usize,
        scale: f32,
    ) -> Result<Self, ModelError> {
        if shards == 0 || dim == 0 {
            return Err(ModelError::Msg("PLE(mmap): shards/dim 必须 > 0".into()));
        }
        if !padded_rows.is_multiple_of(shards as u64) {
            return Err(ModelError::Msg(format!(
                "PLE(mmap): padded_rows {padded_rows} 不能被 shards {shards} 整除"
            )));
        }
        let rows_per_shard = padded_rows / shards as u64;
        let shard_bytes = (rows_per_shard as usize)
            .checked_mul(dim)
            .ok_or_else(|| ModelError::Msg("PLE(mmap): 单 shard 字节数溢出".into()))?;
        let (maps, raw) = open_raw_index(dir)?;
        let mut refs = Vec::with_capacity(shards);
        for i in 0..shards {
            let key = format!("{base}.ple_embedding.ngram_embedding.shard_{i}.weight");
            let e = raw
                .get(&key)
                .ok_or_else(|| ModelError::Msg(format!("PLE(mmap): 检查点缺 {key}")))?;
            if e.dtype != safetensors::Dtype::F8_E4M3 {
                return Err(ModelError::Msg(format!(
                    "PLE(mmap): {key} dtype {:?} ≠ F8_E4M3",
                    e.dtype
                )));
            }
            if e.nbytes != shard_bytes {
                return Err(ModelError::Msg(format!(
                    "PLE(mmap): {key} 字节 {} ≠ rows_per_shard {rows_per_shard} × dim {dim} = {shard_bytes}",
                    e.nbytes
                )));
            }
            refs.push(ShardRef {
                map_ix: e.map_ix,
                start: e.start,
            });
        }
        let mut lut = [0u16; 256];
        for (b, slot) in lut.iter_mut().enumerate() {
            let v = crate::ple::fp8::e4m3_to_f32(b as u8) * scale;
            *slot = half::f16::from_f32(v).to_bits();
        }
        Ok(Self {
            maps,
            shards: refs,
            rows_per_shard,
            rows: padded_rows,
            dim,
            scale,
            lut,
        })
    }

    pub fn rows(&self) -> u64 {
        self.rows
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// 表字节数（诊断/日志；= rows×dim，**不等于 RSS** —— mmap 按需入页）。
    pub fn bytes(&self) -> usize {
        (self.rows as usize).saturating_mul(self.dim)
    }

    /// 一行 FP8 原始字节（`dim` 字节；越界 = 结构化拒）。
    pub fn row(&self, id: u64) -> Result<&[u8], ModelError> {
        if id >= self.rows {
            return Err(ModelError::Msg(format!(
                "PLE(mmap): 行号 {id} 越界（表 {} 行）",
                self.rows
            )));
        }
        let shard = (id / self.rows_per_shard) as usize;
        let local = (id % self.rows_per_shard) as usize;
        let r = self.shards[shard];
        Ok(self.maps[r.map_ix].bytes(r.start + local * self.dim, self.dim))
    }

    /// `ids` → `[ids.len(), dim]` f16（LE）字节。
    ///
    /// 目标布局 = 行主序（第 i 个 id 的 `dim` 个 f16 连续），与
    /// `owl_ple_lookup_fp8` 的输出同布局 ⇒ 调用方直接 `htod` 进 `ple_emb`。
    pub fn gather_f16(&self, ids: &[u32], out: &mut [u8]) -> Result<(), ModelError> {
        let want = ids
            .len()
            .checked_mul(self.dim)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| ModelError::Msg("PLE(mmap): gather 字节数溢出".into()))?;
        if out.len() != want {
            return Err(ModelError::Msg(format!(
                "PLE(mmap): gather 目标 {}B ≠ {}×{}×2 = {want}B",
                out.len(),
                ids.len(),
                self.dim
            )));
        }
        // 逐行并行：每行独立，写不相交区间；行内按 LUT 转 f16。
        out.par_chunks_mut(self.dim * 2)
            .zip(ids.par_iter())
            .try_for_each(|(dst, id)| -> Result<(), ModelError> {
                let src = self.row(*id as u64)?;
                for (i, b) in src.iter().enumerate() {
                    dst[i * 2..i * 2 + 2].copy_from_slice(&self.lut[*b as usize].to_le_bytes());
                }
                Ok(())
            })
    }

    /// 内容指纹（boot 锚点）：每 shard 取首/中/尾三行，FNV-1a 64。
    ///
    /// 轻量（384 次行读，触页很少）；用于两次 boot 的确定性对照。
    pub fn fingerprint(&self) -> Result<(u64, u64), ModelError> {
        let mut fold = 0xcbf2_9ce4_8422_2325u64;
        let mut xor = 0u64;
        for sh in 0..self.shards.len() {
            let base_row = sh as u64 * self.rows_per_shard;
            for frac in [0.0f64, 0.5, 1.0] {
                // 尾样本 = 本 shard 最后一行（不是下一 shard 首行）。
                let last = self.rows_per_shard.saturating_sub(1);
                let off = ((last as f64) * frac) as u64;
                let mut r = base_row + off;
                if r >= self.rows {
                    r = self.rows - 1;
                }
                let row = self.row(r)?;
                let mut h = 0xcbf2_9ce4_8422_2325u64;
                for b in row {
                    h ^= *b as u64;
                    h = h.wrapping_mul(0x1_0000_01b3);
                }
                fold = fold.rotate_left(5) ^ h;
                xor ^= h;
            }
        }
        Ok((fold, xor))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::TensorView;

    /// 两个 shard 的 F8 小表 → mmap 打开 → gather 与逐字节解码对拍。
    #[test]
    fn mmap_gather_matches_fp8_decode() {
        let dim = 8usize;
        let rows_per = 4u64;
        let dir = std::env::temp_dir().join(format!(
            "owl-ple-mmap-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        // 两个 shard：字节值覆盖 0..255 的确定性序列
        let s0: Vec<u8> = (0..(rows_per as usize * dim))
            .map(|i| (i * 37 % 256) as u8)
            .collect();
        let s1: Vec<u8> = (0..(rows_per as usize * dim))
            .map(|i| (i * 91 + 7) % 256)
            .map(|v| v as u8)
            .collect();
        let views = vec![
            (
                "model.language_model.layers.2.ple.ple_embedding.ngram_embedding.shard_0.weight"
                    .to_string(),
                TensorView::new(
                    safetensors::Dtype::F8_E4M3,
                    vec![rows_per as usize, dim],
                    &s0,
                )
                .unwrap(),
            ),
            (
                "model.language_model.layers.2.ple.ple_embedding.ngram_embedding.shard_1.weight"
                    .to_string(),
                TensorView::new(
                    safetensors::Dtype::F8_E4M3,
                    vec![rows_per as usize, dim],
                    &s1,
                )
                .unwrap(),
            ),
        ];
        safetensors::serialize_to_file(views, None, &dir.join("model.safetensors")).unwrap();

        let scale = 0.5f32;
        let t = PleMmapTable::open(
            &dir,
            "model.language_model.layers.2.ple",
            2,
            rows_per * 2,
            dim,
            scale,
        )
        .expect("open");
        assert_eq!(t.rows(), 8);
        assert_eq!(t.dim(), dim);

        let ids = [0u32, 3, 4, 7];
        let mut got = vec![0u8; ids.len() * dim * 2];
        t.gather_f16(&ids, &mut got).unwrap();
        let mut want = Vec::new();
        for id in ids {
            let row = if id < 4 {
                &s0[(id as usize) * dim..(id as usize + 1) * dim]
            } else {
                &s1[((id - 4) as usize) * dim..((id - 4) as usize + 1) * dim]
            };
            for b in row {
                let v = crate::ple::fp8::e4m3_to_f32(*b) * scale;
                want.extend_from_slice(&half::f16::from_f32(v).to_bits().to_le_bytes());
            }
        }
        assert_eq!(got, want, "gather 与 e4m3×scale→f16 不一致");

        let fp1 = t.fingerprint().unwrap();
        let fp2 = t.fingerprint().unwrap();
        assert_eq!(fp1, fp2, "指纹必须确定");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
