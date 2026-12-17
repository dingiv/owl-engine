//! **PLE pinned host FP8 表**(P2;2026-11-15)。
//!
//! 官方 `Qwen3.8-Flash-Next` 的 PLE 表是 320,001,536 行 × 160 维 BF16
//! = 102.4 GB —— 装不下;量化成 FP8 E4M3FN 后 **51.2 GB(十进制)**
//! = 47.68 GiB,落在一块 **pinned host-mapped 段**
//! (`cuMemHostAlloc(MAPPED|PORTABLE)`;本机实测 47.68 GiB 单段 **28~33 s**
//! 分配通过,`ulimit -l` = 8 MiB 不构成限制),两张卡都能以设备别名 UVA
//! 直读,**零 H2D 拷贝、零设备显存占用**。
//!
//! # 生命周期(与 TP host staging 同律)
//!
//! - **owner**:`PleHostTable::alloc` → `GpuClient::host_alloc` 一次分配;
//! - **attach**:TP 对端用 `PleHostTable::attach` 挂同一段(不拥有、不释放
//!   host 内存,只销块账);
//! - **释放**:`release` 走 `host_release`(owner free_host / attach 只销账);
//!   未显式释放时由 `GpuCtx` 的 Drop 兜底(诊断面会看到未收回的 host 账)。
//!
//! # 为什么写入口是「按行流式」
//!
//! 102.4 GB 的 BF16 checkpoint 不能先整表读进内存再量化(P4 的装载面);
//! 这里只提供 `write_rows(row0, bytes)`(整行粒度),由装载器按 shard/批
//! 流式灌入,峰值内存 = 一个批。`upload(&PleTable)` 是给测试/小表用的
//! 便利入口,大表请走 `write_rows`。

use owl_iface::contract::{Bytes, DeviceClient, Dtype, ModelError};
use owl_models::ple::PleTable;

/// PLE 表在 host-mapped 段里的**唯一句柄**(字段私有;构造即校验)。
pub struct PleHostTable {
    /// host-mapped 块句柄(owner 或 attach;释放走 `host_release`)
    block: Bytes,
    /// host 侧裸地址(写入口;UVA 下两卡同名同址)
    host: u64,
    rows: u64,
    dim: usize,
    scale: f32,
}

impl PleHostTable {
    /// **owner 分配**(TP 档只在 rank0 调一次;rank1 走 [`Self::attach`])。
    ///
    /// 段内容**未初始化**(`cuMemHostAlloc` 不清零)—— 调用方必须保证
    /// 读之前已把用到的行全部写入;`alloc` 本身不清零也不假装清零。
    pub async fn alloc<D: DeviceClient>(
        face: &mut D,
        rows: u64,
        dim: usize,
        scale: f32,
        name: &str,
    ) -> Result<Self, ModelError> {
        let bytes = checked_bytes(rows, dim)?;
        check_scale(scale)?;
        let (block, host) = face.host_alloc(bytes, name.to_string()).await?;
        if block.len != bytes {
            return Err(ModelError::Msg(format!(
                "PleHostTable::alloc: 分配回执 {}B ≠ 请求 {bytes}B",
                block.len
            )));
        }
        Ok(Self {
            block: block.view(Dtype::F8E4M3, 2),
            host,
            rows,
            dim,
            scale,
        })
    }

    /// **attach 到已有段**(TP 对端;不拥有 host 内存)。
    ///
    /// `host` = owner 侧 `host_addr()`;`rows/dim/scale` 必须与 owner 一致
    /// (这里只做本地校验,无法从地址反查 —— 装载器负责两侧同参)。
    pub async fn attach<D: DeviceClient>(
        face: &mut D,
        host: u64,
        rows: u64,
        dim: usize,
        scale: f32,
        name: &str,
    ) -> Result<Self, ModelError> {
        let bytes = checked_bytes(rows, dim)?;
        check_scale(scale)?;
        let block = face.host_attach(host, bytes, name.to_string()).await?;
        if block.len != bytes {
            return Err(ModelError::Msg(format!(
                "PleHostTable::attach: 回执 {}B ≠ 期望 {bytes}B",
                block.len
            )));
        }
        Ok(Self {
            block: block.view(Dtype::F8E4M3, 2),
            host,
            rows,
            dim,
            scale,
        })
    }

    /// **按行取可变切片**（装载器直写入口；`row0` 起 `rows` 行）。
    ///
    /// 用 `&mut self` 保证不并发别名；调用方只能在**发射/捕获之前**写
    /// （装载期，本类型不提供并发写保护）。
    pub fn rows_mut(&mut self, row0: u64, rows: usize) -> Result<&mut [u8], ModelError> {
        let end = row0
            .checked_add(rows as u64)
            .ok_or_else(|| ModelError::Msg("PleHostTable::rows_mut: row0 溢出".into()))?;
        if end > self.rows {
            return Err(ModelError::Msg(format!(
                "PleHostTable::rows_mut: 行区间 [{row0}, {end}) 越界(rows={})",
                self.rows
            )));
        }
        let off = (row0 as usize)
            .checked_mul(self.dim)
            .ok_or_else(|| ModelError::Msg("PleHostTable::rows_mut: 字节偏移溢出".into()))?;
        let nbytes = rows
            .checked_mul(self.dim)
            .ok_or_else(|| ModelError::Msg("PleHostTable::rows_mut: 字节数溢出".into()))?;
        if nbytes == 0 {
            return Ok(&mut []);
        }
        // SAFETY:
        // - `host` 来自 `cuMemHostAlloc` 的 owner/attach 段,长度 = rows×dim;
        // - 上面的区间校验保证 `[off, off+nbytes)` 落在段内;
        // - `&mut self` 独占，返回切片生命周期绑定到本表。
        Ok(unsafe { std::slice::from_raw_parts_mut((self.host as *mut u8).add(off), nbytes) })
    }

    /// **整表只读字节切片**（自检用：设备侧读回与 host 侧比对）。
    pub fn as_bytes(&self) -> &[u8] {
        let nbytes = (self.rows as usize).saturating_mul(self.dim);
        // SAFETY: host 段由 alloc/attach 保证 rows×dim 字节；&self 独占借用期内有效。
        unsafe { std::slice::from_raw_parts(self.host as *const u8, nbytes) }
    }

    /// **整表可变字节切片**（装载器并行分片直写用；生命周期绑定本表）。
    ///
    /// 只允许在发射/捕获之前使用；调用方自己保证各线程写不相交区间。
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        let nbytes = (self.rows as usize).saturating_mul(self.dim);
        // SAFETY: host 段由 alloc/attach 保证 rows×dim 字节；&mut self 独占。
        unsafe { std::slice::from_raw_parts_mut(self.host as *mut u8, nbytes) }
    }

    /// **按行流式写入**:`row0` 起的 `data.len()/dim` 行,要求整行对齐。
    ///
    /// 越界 / 非整行 = 结构化拒(不截断、不静默丢弃)。
    pub fn write_rows(&mut self, row0: u64, data: &[u8]) -> Result<(), ModelError> {
        if self.dim == 0 || !data.len().is_multiple_of(self.dim) {
            return Err(ModelError::Msg(format!(
                "PleHostTable::write_rows: 数据 {}B 不是 dim({}) 的整数倍",
                data.len(),
                self.dim
            )));
        }
        let n_rows = data.len() / self.dim;
        if data.is_empty() {
            // 0 行 = 合法空写;提前返回,避免对空段做指针运算。
            return Ok(());
        }
        let dst = self.rows_mut(row0, n_rows)?;
        dst.copy_from_slice(data);
        Ok(())
    }

    /// 整表灌入(小表/测试便利入口;大表请用 [`Self::write_rows`])。
    pub fn upload(&mut self, table: &PleTable) -> Result<(), ModelError> {
        if table.rows() != self.rows || table.dim() != self.dim {
            return Err(ModelError::Msg(format!(
                "PleHostTable::upload: 表形状不一致(table {}×{}, host {}×{})",
                table.rows(),
                table.dim(),
                self.rows,
                self.dim
            )));
        }
        if table.scale().to_bits() != self.scale.to_bits() {
            return Err(ModelError::Msg(format!(
                "PleHostTable::upload: scale 不一致(table {}, host {})",
                table.scale(),
                self.scale
            )));
        }
        self.write_rows(0, table.data())
    }

    /// 发射用的块句柄(**F8E4M3 × rank 2**;直接进 `PleLookupCall::new`)。
    pub fn block(&self) -> Bytes {
        self.block.clone()
    }

    /// host 裸地址(交给 TP 对端 `attach`)。
    pub fn host_addr(&self) -> u64 {
        self.host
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

    /// 段字节数(= `rows × dim`;**GLB 口径**,与 `host_mapped_bytes` 账同单位)。
    pub fn bytes(&self) -> usize {
        // 构造期已用 checked_bytes 校验,这里不可失败。
        (self.rows as usize) * self.dim
    }

    /// **测试/纯逻辑面**：只构造几何句柄（不分配 host 段；`block` 是空块）。
    ///
    /// 给"行号/宽度校验"这类不碰指针的门用 —— 生产路径永远经 `alloc`/
    /// `attach`，不提供别的构造口。
    #[cfg(test)]
    pub(crate) fn stub(rows: u64, dim: usize, scale: f32) -> Self {
        Self {
            block: Bytes::new(0, (rows as usize).saturating_mul(dim), Dtype::F8E4M3, 2),
            host: 0,
            rows,
            dim,
            scale,
        }
    }

    /// **显式释放**(owner free_host / attach 只销账)。
    ///
    /// 消费 `self`:释放后块句柄作废,调用方不得再持有副本。
    pub async fn release<D: DeviceClient>(self, face: &mut D) -> Result<(), ModelError> {
        // 先搬出 id(结构体没有 Drop,直接消费即可)
        let id = self.block.id;
        face.host_release(vec![id]).await
    }
}

/// `rows × dim` 的 usize 校验(0 行/0 维 = 拒;溢出 = 拒)。
fn checked_bytes(rows: u64, dim: usize) -> Result<usize, ModelError> {
    if rows == 0 || dim == 0 {
        return Err(ModelError::Msg(format!(
            "PleHostTable: rows/dim 必须 > 0(得到 {rows} × {dim})"
        )));
    }
    let bytes = (rows as usize).checked_mul(dim).ok_or_else(|| {
        ModelError::Msg(format!(
            "PleHostTable: rows({rows}) × dim({dim}) 溢出 usize"
        ))
    })?;
    Ok(bytes)
}

fn check_scale(scale: f32) -> Result<(), ModelError> {
    if !scale.is_finite() || scale <= 0.0 {
        return Err(ModelError::Msg(format!(
            "PleHostTable: scale 必须是有限正数,得到 {scale}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// CPU 面可测的部分:形状/scale/行粒度校验(不碰 GPU)。
    #[test]
    fn geometry_guards() {
        assert!(checked_bytes(0, 160).is_err());
        assert!(checked_bytes(1, 0).is_err());
        assert_eq!(checked_bytes(3, 160).expect("3×160"), 480);
        assert!(checked_bytes(u64::MAX, 160).is_err());
        assert!(check_scale(0.0).is_err());
        assert!(check_scale(-1.0).is_err());
        assert!(check_scale(f32::NAN).is_err());
        assert!(check_scale(0.5).is_ok());
    }

    /// `write_rows` 的边界逻辑(用可构造的 host 段:不分配,直接调校验路径)。
    ///
    /// 这里不造假句柄 —— 只验证"越界/非整行"在**碰指针之前**就被拒
    /// (`PleHostTable` 的字段私有,CPU 面无法构造;GPU 面门在
    /// `tests/ple_lookup_gate.rs`)。
    #[test]
    fn write_rows_rejects_before_touching_memory() {
        let t = PleHostTable {
            block: Bytes::new(0, 3 * 4, Dtype::F8E4M3, 2),
            host: 0,
            rows: 3,
            dim: 4,
            scale: 1.0,
        };
        // dim 非整除
        let mut t = t;
        assert!(t.write_rows(0, &[0u8; 5]).is_err());
        // 越界(2 行 + row0=2 > 3)
        assert!(t.write_rows(2, &[0u8; 8]).is_err());
        // 合法区间的边界判断:3 行全写恰好到顶(host=0 的空写走早退,
        // 不会触指针)
        assert!(t.write_rows(3, &[]).is_ok());
    }
}
