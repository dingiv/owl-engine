//! PLE host 表(FP8 E4M3FN + per-tensor scale)的 CPU 参考面。
//!
//! 物理布局 = checkpoint 的**扁平大表**:`[total_rows, head_dim]`,行主;
//! 16 个 head 通过 `NgramLayout::offsets` 落在同一张表的不同行段
//! (不是 16 张独立表)。查表 = `ids[row]` → 一行 `head_dim` 字节。
//!
//! P2 的设备侧会把这 `data` 放进 pinned host-mapped 段(`host_alloc`),
//! 用 UVA 核直接读;本模块只负责“字节 → f32”的语义,不碰设备。

use crate::contract::ModelError;

use super::fp8::{dequantize_row, e4m3_to_f32, quantize_per_tensor};

/// FP8 PLE 表(单副本;TP 行切分在装载层做,不在本结构里)。
#[derive(Debug, Clone)]
pub struct PleTable {
    rows: u64,
    dim: usize,
    data: Vec<u8>,
    scale: f32,
}

impl PleTable {
    /// 从已量化的字节构造(装载器 / disk-offload 用)。
    pub fn from_fp8(rows: u64, dim: usize, data: Vec<u8>, scale: f32) -> Result<Self, ModelError> {
        if dim == 0 {
            return Err(ModelError::Msg("PLE table: dim 必须 > 0".into()));
        }
        let want = (rows as usize)
            .checked_mul(dim)
            .ok_or_else(|| ModelError::Msg("PLE table: rows × dim 溢出 usize".into()))?;
        if data.len() != want {
            return Err(ModelError::Msg(format!(
                "PLE table: 字节数 {} ≠ rows({rows}) × dim({dim}) = {want}",
                data.len()
            )));
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err(ModelError::Msg(format!(
                "PLE table: scale 必须是有限正数,得到 {scale}"
            )));
        }
        Ok(Self {
            rows,
            dim,
            data,
            scale,
        })
    }

    /// 从 f32 参考表现场量化(合成权重 / BF16 checkpoint 的在线量化)。
    pub fn from_f32_quantized(rows: u64, dim: usize, values: &[f32]) -> Result<Self, ModelError> {
        if dim == 0 {
            return Err(ModelError::Msg("PLE table: dim 必须 > 0".into()));
        }
        let want = (rows as usize)
            .checked_mul(dim)
            .ok_or_else(|| ModelError::Msg("PLE table: rows × dim 溢出 usize".into()))?;
        if values.len() != want {
            return Err(ModelError::Msg(format!(
                "PLE table: f32 值数 {} ≠ rows({rows}) × dim({dim}) = {want}",
                values.len()
            )));
        }
        let (data, scale) = quantize_per_tensor(values);
        Self::from_fp8(rows, dim, data, scale)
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

    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// 一行原始 FP8 字节(装载/调试面)。
    pub fn row_bytes(&self, row: u64) -> Result<&[u8], ModelError> {
        if row >= self.rows {
            return Err(ModelError::Msg(format!(
                "PLE table: row {row} 越界(rows={})",
                self.rows
            )));
        }
        let start = row as usize * self.dim;
        Ok(&self.data[start..start + self.dim])
    }

    /// 查一行并解量化到 `out`(`out.len() >= dim`)。
    pub fn lookup_row(&self, row: u64, out: &mut [f32]) -> Result<(), ModelError> {
        if out.len() < self.dim {
            return Err(ModelError::Msg(format!(
                "PLE table: 输出长度 {} < dim {}",
                out.len(),
                self.dim
            )));
        }
        let bytes = self.row_bytes(row)?;
        for (i, &b) in bytes.iter().enumerate() {
            out[i] = e4m3_to_f32(b) * self.scale;
        }
        Ok(())
    }

    /// 按 id 列表批量查表:`out` 必须恰好 `ids.len() × dim`。
    pub fn lookup_into(&self, ids: &[u64], out: &mut [f32]) -> Result<(), ModelError> {
        let want = ids
            .len()
            .checked_mul(self.dim)
            .ok_or_else(|| ModelError::Msg("PLE table: ids × dim 溢出 usize".into()))?;
        if out.len() != want {
            return Err(ModelError::Msg(format!(
                "PLE table: 输出长度 {} ≠ ids({}) × dim({}) = {want}",
                out.len(),
                ids.len(),
                self.dim
            )));
        }
        for (i, &id) in ids.iter().enumerate() {
            let start = i * self.dim;
            let bytes = self.row_bytes(id)?;
            for (j, &b) in bytes.iter().enumerate() {
                out[start + j] = e4m3_to_f32(b) * self.scale;
            }
        }
        Ok(())
    }

    /// 把整行解量化成新的 `Vec`(测试/小表用;大表请用 `lookup_row`)。
    pub fn row_f32(&self, row: u64) -> Result<Vec<f32>, ModelError> {
        let bytes = self.row_bytes(row)?;
        dequantize_row(bytes, self.scale)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup_matches_quantized_values() {
        let rows = 3u64;
        let dim = 4usize;
        let values: Vec<f32> = (0..12).map(|i| (i as f32 - 5.0) * 0.25).collect();
        let table = PleTable::from_f32_quantized(rows, dim, &values).unwrap();
        assert_eq!(table.rows(), rows);
        assert_eq!(table.dim(), dim);
        assert_eq!(table.data().len(), 12);

        let mut all = vec![0f32; 12];
        table.lookup_into(&[0, 1, 2], &mut all).expect("lookup");
        // per-tensor scale 下,最大 ULP = 32 × scale(exp=15 的 binade),
        // 量化误差 <= 半个 ULP。
        let tol = table.scale() * 16.0 + 1e-6;
        for (i, (a, b)) in values.iter().zip(all.iter()).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "i={i} want={a} got={b} scale={} tol={tol}",
                table.scale()
            );
        }
    }

    #[test]
    fn lookup_row_and_errors() {
        let table = PleTable::from_fp8(2, 2, vec![0x38, 0x00, 0xC0, 0x00], 0.5).unwrap();
        let mut row = [0f32; 2];
        table.lookup_row(0, &mut row).unwrap();
        assert_eq!(row, [0.5, 0.0]);
        table.lookup_row(1, &mut row).unwrap();
        assert_eq!(row, [-1.0, 0.0]);
        assert!(table.lookup_row(2, &mut row).is_err());
        assert!(table.lookup_row(0, &mut [0f32; 1]).is_err());
        assert!(table.lookup_into(&[0], &mut [0f32; 3]).is_err());
        assert!(PleTable::from_fp8(1, 2, vec![0], 1.0).is_err());
        assert!(PleTable::from_fp8(1, 2, vec![0, 0], 0.0).is_err());
    }

    #[test]
    fn zero_table_is_valid() {
        let table = PleTable::from_f32_quantized(2, 2, &[0.0; 4]).unwrap();
        assert_eq!(table.scale(), 1.0);
        assert_eq!(table.row_f32(0).unwrap(), vec![0.0, 0.0]);
    }
}
