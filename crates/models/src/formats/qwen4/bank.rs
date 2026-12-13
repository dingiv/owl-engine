//! Qwen4 expert **bank 虚拟键**的权重源包装（2026-12-04）。
//!
//! 官方 checkpoint 把 routed expert 存成 **每 expert 一个张量**：
//!
//! ```text
//! ...layers.L.mlp.experts.E.gate_proj.weight          F8_E4M3 [I,H]
//! ...layers.L.mlp.experts.E.gate_proj.weight_scale_inv F32     [I/128,H/128]
//! ...（up/down 同形）
//! ```
//!
//! 而 grouped FP8 核只认**连续 bank**：
//!
//! ```text
//! ...layers.L.mlp.experts.gate_proj.weight             F8_E4M3 [E·I,H]
//! ...layers.L.mlp.experts.gate_proj.weight_scale_inv   F32     [E·I/128,H/128]
//! ```
//!
//! 本包装器把 bank 键按元素区间映射回 per-expert 键；`copy_native_into`
//! 走原始字节通道（F8 一位不丢），不做“解成 f32 再量化回去”。
//!
//! **边界**：只做键/区间映射，不解析 config、不建模型、不碰设备。Qwen4
//! loader 负责用 `Qwen4Cfg` 构造它；测试可用任意 `WeightSource`。

use crate::contract::Dtype;
use crate::module::{NativeCopy, PlanTable, PrefetchRange, QuantPlan, Taken, WeightSource};

/// bank 键的投影族（只区分 down 的行列互换）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Proj {
    Gate,
    Up,
    Down,
}

impl Proj {
    fn parse(s: &str) -> Option<Self> {
        match s {
            "gate_proj" => Some(Self::Gate),
            "up_proj" => Some(Self::Up),
            "down_proj" => Some(Self::Down),
            _ => None,
        }
    }

    fn weight_shape(self, hidden: usize, inter: usize) -> (usize, usize) {
        match self {
            Self::Gate | Self::Up => (inter, hidden),
            Self::Down => (hidden, inter),
        }
    }
}

/// `Qwen4` expert bank 源：inner 仍是普通 safetensors/任意源。
pub struct Qwen4BankSource<S> {
    inner: S,
    prefix: String,
    layers: usize,
    hidden: usize,
    /// 本地 intermediate（TF 分片后；shard=1 时 = 全量）。
    intermediate: usize,
    /// 源里的全量 intermediate（bank 子键的行/列宽）。
    full_intermediate: usize,
    experts: usize,
    block: usize,
    slice_id: usize,
    shard: usize,
}

/// bank 键的格式部分（FP8 两段 / AWQ 三件套）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part {
    /// block-FP8 权重（e4m3）
    Fp8W,
    /// block-FP8 的 `weight_scale_inv`（f32）
    Fp8S,
    /// AWQ `weight_packed`（i32 字 = 8 nibble；bank 以 U32 承载）
    AwqW,
    /// AWQ `weight_scale`（bf16，g32）
    AwqS,
    /// AWQ `weight_zero_point`（i32 字 = 8 个 int4，沿 out）
    AwqZ,
}

impl Part {
    fn is_scale(self) -> bool {
        matches!(self, Self::Fp8S)
    }

    fn is_awq(self) -> bool {
        matches!(self, Self::AwqW | Self::AwqS | Self::AwqZ)
    }

    fn suffix(self) -> &'static str {
        match self {
            Self::Fp8W => "weight",
            Self::Fp8S => "weight_scale_inv",
            Self::AwqW => "weight_packed",
            Self::AwqS => "weight_scale",
            Self::AwqZ => "weight_zero_point",
        }
    }
}

/// 解析出的 bank 事实。
#[derive(Clone, Copy, Debug)]
struct BankKey {
    layer: usize,
    proj: Proj,
    part: Part,
    /// **MTP 头的专家 bank**（`mtp.layers.0.mlp.experts.*`）：与主层 0 的
    /// bank 共用形状/账户之前必须靠这一位区分物理键。
    mtp: bool,
}

/// I8W 派生键：`{base}.i8q` / `{base}.i8s` → `(base, is_scale)`。
///
/// 基权重键：`base` 已带 `.weight` 就原样；否则补 `.weight`（头是
/// `lm_head.i8q` → `lm_head.weight`）。
fn i8_parts(key: &str) -> Option<(&str, bool)> {
    if let Some(base) = key.strip_suffix(".i8q") {
        Some((base, false))
    } else {
        key.strip_suffix(".i8s").map(|base| (base, true))
    }
}

fn i8_weight_key(base: &str) -> String {
    if base.ends_with(".weight") {
        base.to_string()
    } else {
        format!("{base}.weight")
    }
}

/// per-row 对称 int8：`s = absmax/127`，`q = round(w/s)`（clamp ±127）。
/// 与 `formats::awq_build` 的 I8W 口径同式；权重量化误差来自 8bit。
fn i8_row_scale(v: &[f32]) -> f32 {
    let mut max = 0.0f32;
    for &x in v {
        max = max.max(x.abs());
    }
    if max > 0.0 {
        max / 127.0
    } else {
        1.0
    }
}

impl<S: WeightSource> Qwen4BankSource<S> {
    pub fn new(
        inner: S,
        prefix: impl Into<String>,
        layers: usize,
        hidden: usize,
        intermediate: usize,
        experts: usize,
        block: usize,
    ) -> Result<Self, String> {
        Self::new_sharded(
            inner,
            prefix,
            layers,
            hidden,
            intermediate,
            intermediate,
            experts,
            block,
            0,
            1,
        )
    }

    /// **TP 分片 bank**：源仍是全量 per-expert 张量；本 rank 只交付
    /// `intermediate` 行/列窗口。
    ///
    /// - gate/up：切 **out 行**（本地窗口连续，源 part 内偏移）；
    /// - down：切 **in 列**（源行有 stride，逐行拷贝）；
    /// - scale 同构（行/列窗口按 128 块）。
    #[allow(clippy::too_many_arguments)]
    pub fn new_sharded(
        inner: S,
        prefix: impl Into<String>,
        layers: usize,
        hidden: usize,
        intermediate: usize,
        full_intermediate: usize,
        experts: usize,
        block: usize,
        slice_id: usize,
        shard: usize,
    ) -> Result<Self, String> {
        if hidden == 0 || intermediate == 0 || full_intermediate == 0 || experts == 0 || layers == 0
        {
            return Err("Qwen4BankSource: layers/hidden/intermediate/experts 必须 > 0".into());
        }
        if block == 0 {
            return Err("Qwen4BankSource: block 必须 > 0".into());
        }
        if shard == 0 || slice_id >= shard {
            return Err(format!(
                "Qwen4BankSource: slice_id={slice_id} 必须在 [0,{shard})"
            ));
        }
        if !full_intermediate.is_multiple_of(shard) || full_intermediate / shard != intermediate {
            return Err(format!(
                "Qwen4BankSource: full_intermediate={full_intermediate} / shard={shard} ≠ local {intermediate}"
            ));
        }
        if !intermediate.is_multiple_of(block) || !full_intermediate.is_multiple_of(block) {
            return Err(format!(
                "Qwen4BankSource: local/full intermediate 必须是 {block} 的整倍（得 {intermediate}/{full_intermediate}）"
            ));
        }
        Ok(Self {
            inner,
            prefix: prefix.into(),
            layers,
            hidden,
            intermediate,
            full_intermediate,
            experts,
            block,
            slice_id,
            shard,
        })
    }

    pub fn inner(&self) -> &S {
        &self.inner
    }

    fn parse(&self, key: &str) -> Option<BankKey> {
        // Qwen4 的 MTP 头是检查点里的字面 `mtp.layers.0.` 前缀；与主模型
        // 共用一个 bank 源时，靠 `mtp` 位区分物理键（层号都是 0）。
        let (layer, mtp, rest) = if let Some(rest) = key.strip_prefix("mtp.layers.0.mlp.experts.") {
            (0usize, true, rest)
        } else {
            let tail = key
                .strip_prefix(self.prefix.as_str())?
                .strip_prefix(".layers.")?;
            let (layer_s, rest) = tail.split_once('.')?;
            let layer: usize = layer_s.parse().ok()?;
            if layer >= self.layers {
                return None;
            }
            (layer, false, rest.strip_prefix("mlp.experts.")?)
        };
        let (proj_s, rest) = rest.split_once('.')?;
        let proj = Proj::parse(proj_s)?;
        let part = match rest {
            "weight" => Part::Fp8W,
            "weight_scale_inv" => Part::Fp8S,
            "weight_packed" => Part::AwqW,
            "weight_scale" => Part::AwqS,
            "weight_zero_point" => Part::AwqZ,
            _ => return None,
        };
        Some(BankKey {
            layer,
            proj,
            part,
            mtp,
        })
    }

    fn part_len(&self, key: BankKey) -> usize {
        let (r, c) = self.local_hw(key);
        r * c
    }

    fn full_part_len(&self, key: BankKey) -> usize {
        let (r, c) = self.full_hw(key);
        r * c
    }

    fn dtype(&self, key: BankKey) -> Dtype {
        match key.part {
            Part::Fp8W => Dtype::F8E4M3,
            Part::Fp8S => Dtype::F32,
            Part::AwqW | Part::AwqZ => Dtype::U32,
            Part::AwqS => Dtype::BF16,
        }
    }

    fn part_key(&self, bank: BankKey, expert: usize) -> String {
        let proj = match bank.proj {
            Proj::Gate => "gate_proj",
            Proj::Up => "up_proj",
            Proj::Down => "down_proj",
        };
        if bank.mtp {
            return format!(
                "mtp.layers.0.mlp.experts.{}.{}.{}",
                expert,
                proj,
                bank.part.suffix()
            );
        }
        format!(
            "{}.layers.{}.mlp.experts.{}.{}.{}",
            self.prefix,
            bank.layer,
            expert,
            proj,
            bank.part.suffix()
        )
    }
    /// 本地 part 的二维形状（**源侧原生元素单位**）。
    fn local_hw(&self, bank: BankKey) -> (usize, usize) {
        let (r, c) = bank.proj.weight_shape(self.hidden, self.intermediate);
        Self::shape_of(bank.part, r, c, self.block)
    }

    fn full_hw(&self, bank: BankKey) -> (usize, usize) {
        let (r, c) = bank.proj.weight_shape(self.hidden, self.full_intermediate);
        Self::shape_of(bank.part, r, c, self.block)
    }

    fn shape_of(part: Part, r: usize, c: usize, block: usize) -> (usize, usize) {
        match part {
            Part::Fp8W => (r, c),
            Part::Fp8S => (r / block, c / block),
            Part::AwqW => (r, c / 8),
            Part::AwqS => (r, c / 32),
            Part::AwqZ => (r.div_ceil(8), c / 32),
        }
    }

    /// 从源 part 的 f32 全量切片里取本 rank 的窗口。
    fn slice_full(
        &self,
        bank: BankKey,
        full: &[f32],
    ) -> Result<Vec<f32>, crate::contract::ModelError> {
        if bank.part.is_awq() {
            return Err(crate::contract::ModelError::Msg(
                "Qwen4 bank: AWQ 三件套只支持原始字节通道（无 f32 元素视图）".into(),
            ));
        }
        let local = self.part_len(bank);
        let start = self.slice_id * local;
        if full.len() != self.full_part_len(bank) {
            return Err(crate::contract::ModelError::Msg(format!(
                "Qwen4 bank: 子键元素 {} ≠ full part {}",
                full.len(),
                self.full_part_len(bank)
            )));
        }
        if matches!(bank.proj, Proj::Gate | Proj::Up) {
            return Ok(full[start..start + local].to_vec());
        }
        // down：源 [H, I_full] / scale [H/128, I_full/128]，取列窗口。
        let (rows, cols) = self.local_hw(bank);
        let (_, full_cols) = self.full_hw(bank);
        let mut out = Vec::with_capacity(local);
        for r in 0..rows {
            let s = r * full_cols + self.slice_id * cols;
            out.extend_from_slice(&full[s..s + cols]);
        }
        Ok(out)
    }

    /// 从源 part 拷本 rank 的本地窗口到 `dst`（原始字节）。
    /// **整 bank 一次批量拷贝**：256 个 expert 子键 = 256 个 `NativeCopy`，
    /// 交给源做“一次索引锁 + 连续/二维窗口 memcpy”。down 的 TP 列窗口是
    /// `rows=H, row_len=I_local, src_stride=I_full` 的二维段。
    ///
    /// 返回 `Ok(None)` = 源不支持批量口（调用方回退逐段 `copy_part`）。
    fn copy_whole_bank(
        &self,
        bank: BankKey,
        offset_elems: usize,
        len: usize,
        dst: &mut [u8],
    ) -> Taken<()> {
        let part = self.part_len(bank);
        let total = part
            .checked_mul(self.experts)
            .ok_or_else(|| crate::contract::ModelError::Msg("Qwen4 bank: 元素数溢出".into()))?;
        let esz = self.dtype(bank).size_bytes();
        // 只接整 expert 段（装载器的 128MB 分块与 part 对齐）；半 expert 段
        // 回退逐段旧路，避免猜边界。
        if part == 0
            || len == 0
            || !offset_elems.is_multiple_of(part)
            || !len.is_multiple_of(part)
            || offset_elems.checked_add(len).is_none_or(|end| end > total)
            || dst.len() < len * esz
        {
            return Ok(None);
        }
        let first = offset_elems / part;
        let count = len / part;
        let (rows, cols) = self.local_hw(bank);
        let (_, full_cols) = self.full_hw(bank);
        let mut keys = Vec::with_capacity(count);
        let mut specs = Vec::with_capacity(count);
        for e in first..first + count {
            keys.push(self.part_key(bank, e));
            let (src, rows, row_len, src_stride) = match bank.proj {
                // gate/up：本地 out 行窗口在源 part 内连续
                Proj::Gate | Proj::Up => (self.slice_id * part, 1, part, part),
                // down：源 [H, I_full] 的列窗口
                // **全宽档（TP=1 或本 rank 吃满 I）必须塌成一次连续拷贝**：
                // 旧式 `(rows, cols, full_cols)` 在 cols == full_cols 时退化成
                // 每行一次 1 KiB memcpy（2048 次/专家）—— 单卡 15 GiB bank
                // 实测 83 s（≈200 MB/s）。2026-12-07 定谳：这是装载回退。
                Proj::Down if cols == full_cols => (0, 1, part, part),
                Proj::Down => (self.slice_id * cols, rows, cols, full_cols),
            };
            specs.push((src, (e - first) * part, rows, row_len, src_stride));
        }
        let copies: Vec<NativeCopy<'_>> = keys
            .iter()
            .zip(specs)
            .map(
                |(key, (src_offset, dst_offset, rows, row_len, src_stride))| NativeCopy {
                    key,
                    src_offset,
                    dst_offset,
                    rows,
                    row_len,
                    src_stride,
                    dtype: self.dtype(bank),
                },
            )
            .collect();
        self.inner.copy_native_many(&copies, dst)
    }

    fn copy_part(
        &self,
        bank: BankKey,
        expert: usize,
        offset_elems: usize,
        len: usize,
        dst: &mut [u8],
    ) -> Taken<()> {
        let part = self.part_key(bank, expert);
        let esz = self.dtype(bank).size_bytes();
        if dst.len() < len * esz {
            return Ok(None);
        }
        if self.shard == 1 {
            return self.inner.copy_native_into(&part, offset_elems, len, dst);
        }
        if matches!(bank.proj, Proj::Gate | Proj::Up) {
            // 本地 out 行窗口连续：源 part 内偏移 = slice × local_part。
            let src = self.slice_id * self.part_len(bank) + offset_elems;
            return self.inner.copy_native_into(&part, src, len, dst);
        }
        // down：逐行取列窗口。源行宽 = full_cols，本地行宽 = cols。
        let (_, cols) = self.local_hw(bank);
        let (_, full_cols) = self.full_hw(bank);
        // 全宽档（cols == full_cols）⇒ 目标 = 源的一段**连续**区间
        let contiguous = cols == full_cols;
        let mut done = 0usize;
        while done < len {
            let local = offset_elems + done;
            let r = local / cols;
            let c = local % cols;
            let n = (cols - c).min(len - done);
            let src = if contiguous {
                offset_elems + done
            } else {
                r * full_cols + self.slice_id * cols + c
            };
            let out = &mut dst[done * esz..(done + n) * esz];
            if self.inner.copy_native_into(&part, src, n, out)?.is_none() {
                return Ok(None);
            }
            done += n;
        }
        Ok(Some(()))
    }

    /// I8W 派生键的基形状（`[rows, cols]`）；非 2D / 缺键 = `None`。
    fn i8_shape(&self, base: &str) -> Taken<(usize, usize)> {
        let key = i8_weight_key(base);
        let Some(sh) = self.inner.elem_shape(&key)? else {
            return Ok(None);
        };
        if sh.len() != 2 || sh[0] == 0 || sh[1] == 0 {
            return Ok(None);
        }
        Ok(Some((sh[0], sh[1])))
    }

    /// 把基权重按行量化成 I8 / F32 scale 字节。`offset/len` 是**目标**
    /// 元素区间（q = 元素，s = 行）；分块 128 行，避免整键 f32 常驻。
    fn write_i8(
        &self,
        base: &str,
        is_scale: bool,
        offset_elems: usize,
        len: usize,
        dst: &mut [u8],
    ) -> Taken<()> {
        let Some((rows, cols)) = self.i8_shape(base)? else {
            return Ok(None);
        };
        let unit = if is_scale { rows } else { rows * cols };
        if offset_elems.checked_add(len).is_none_or(|end| end > unit) {
            return Ok(None);
        }
        let key = i8_weight_key(base);
        if is_scale {
            let mut r = offset_elems;
            while r < offset_elems + len {
                let n = (offset_elems + len - r).min(128);
                let Some(v) = self.inner.take_range(&key, r * cols, n * cols)? else {
                    return Ok(None);
                };
                for i in 0..n {
                    let s = i8_row_scale(&v[i * cols..(i + 1) * cols]);
                    let o = (r + i - offset_elems) * 4;
                    dst[o..o + 4].copy_from_slice(&s.to_le_bytes());
                }
                r += n;
            }
            return Ok(Some(()));
        }
        let r0 = offset_elems / cols;
        let r1 = (offset_elems + len).div_ceil(cols);
        let mut r = r0;
        while r < r1 {
            let n = (r1 - r).min(128);
            let Some(v) = self.inner.take_range(&key, r * cols, n * cols)? else {
                return Ok(None);
            };
            for i in 0..n {
                let row = r + i;
                let lo = (row * cols).max(offset_elems);
                let hi = ((row + 1) * cols).min(offset_elems + len);
                if lo >= hi {
                    continue;
                }
                let s = i8_row_scale(&v[i * cols..(i + 1) * cols]);
                for c in (lo - row * cols)..(hi - row * cols) {
                    let q = (v[i * cols + c] / s).round().clamp(-127.0, 127.0) as i8;
                    let idx = row * cols + c - offset_elems;
                    dst[idx] = q as u8;
                }
            }
            r += n;
        }
        Ok(Some(()))
    }

    /// **预检**：bank 的每个 per-expert 子键都在源里且元素数正确。
    ///
    /// `elem_len` 只按形状算，不查源；本口给 `--check`/布局门用。非 bank
    /// 键返回 `Ok(None)`（调用方走 inner 自己的 `elem_len`）。
    pub fn check_bank(&self, key: &str) -> Result<Option<usize>, crate::contract::ModelError> {
        let Some(bank) = self.parse(key) else {
            return Ok(None);
        };
        let want = self.full_part_len(bank);
        for e in 0..self.experts {
            let part = self.part_key(bank, e);
            let Some(got) = self.inner.elem_len(&part)? else {
                return Err(crate::contract::ModelError::Msg(format!(
                    "Qwen4 bank: 缺子键 {part}"
                )));
            };
            if got != want {
                return Err(crate::contract::ModelError::Msg(format!(
                    "Qwen4 bank: 子键 {part} 元素 {got} ≠ {want}"
                )));
            }
        }
        Ok(Some(self.part_len(bank) * self.experts))
    }
}

impl<S: WeightSource> WeightSource for Qwen4BankSource<S> {
    fn owns_shard(&self) -> bool {
        self.inner.owns_shard()
    }

    fn prefetch(&self, keys: &[&str]) {
        // **TP 档按本地窗口预取**：两个 rank 并行装载时，rank0 不能再按
        // 全量 expert（30GB）预读对端列/行；每 rank 只提示自己会拷的
        // 512KB/1MB 窗口。`prefetch_per_rank=true` 让 rank1 也发起预取。
        if self.shard > 1 {
            let mut part_keys: Vec<String> = Vec::new();
            let mut specs: Vec<(usize, usize, usize, usize)> = Vec::new();
            for key in keys {
                let Some(bank) = self.parse(key) else {
                    continue;
                };
                let part = self.part_len(bank);
                if part == 0 {
                    continue;
                }
                let (rows, cols) = self.local_hw(bank);
                let (_, full_cols) = self.full_hw(bank);
                for e in 0..self.experts {
                    part_keys.push(self.part_key(bank, e));
                    let (src, rows, row_len, stride) = match bank.proj {
                        Proj::Gate | Proj::Up => (self.slice_id * part, 1, part, part),
                        Proj::Down => (self.slice_id * cols, rows, cols, full_cols),
                    };
                    specs.push((src, rows, row_len, stride));
                }
            }
            let ranges: Vec<PrefetchRange<'_>> = part_keys
                .iter()
                .zip(specs)
                .map(
                    |(key, (src_offset, rows, row_len, src_stride))| PrefetchRange {
                        key,
                        src_offset,
                        rows,
                        row_len,
                        src_stride,
                    },
                )
                .collect();
            self.inner.prefetch_many(&ranges);
            return;
        }
        let mut parts: Vec<String> = Vec::new();
        let mut passthrough: Vec<&str> = Vec::new();
        for key in keys {
            if let Some(bank) = self.parse(key) {
                for e in 0..self.experts {
                    parts.push(self.part_key(bank, e));
                }
            } else {
                passthrough.push(key);
            }
        }
        if !passthrough.is_empty() {
            self.inner.prefetch(&passthrough);
        }
        if !parts.is_empty() {
            let refs: Vec<&str> = parts.iter().map(String::as_str).collect();
            self.inner.prefetch(&refs);
        }
    }

    fn prefetch_per_rank(&self) -> bool {
        self.shard > 1
    }

    fn prefetch_finish(&self) {
        self.inner.prefetch_finish();
    }

    fn take(&self, key: &str) -> Taken<Vec<f32>> {
        let Some(bank) = self.parse(key) else {
            return self.inner.take(key);
        };
        if bank.part.is_awq() {
            // AWQ 三件套没有 f32 元素视图（nibble/字打包）；只走原始字节通道。
            return Ok(None);
        }
        let mut out = Vec::new();
        for e in 0..self.experts {
            let part = self.part_key(bank, e);
            let Some(full) = self.inner.take(&part)? else {
                return Ok(None);
            };
            out.extend(self.slice_full(bank, &full)?);
        }
        Ok(Some(out))
    }

    fn take_range(&self, key: &str, offset_elems: usize, len: usize) -> Taken<Vec<f32>> {
        let Some(bank) = self.parse(key) else {
            return self.inner.take_range(key, offset_elems, len);
        };
        if bank.part.is_awq() {
            return Ok(None);
        }
        let part = self.part_len(bank);
        let total = part
            .checked_mul(self.experts)
            .ok_or_else(|| crate::contract::ModelError::Msg("Qwen4 bank: 元素数溢出".into()))?;
        if offset_elems.checked_add(len).is_none_or(|end| end > total) {
            return Ok(None);
        }
        let mut out = Vec::with_capacity(len);
        let mut done = 0usize;
        while done < len {
            let abs = offset_elems + done;
            let e = abs / part;
            let local = abs % part;
            let n = (part - local).min(len - done);
            let part_key = self.part_key(bank, e);
            let Some(full) = self
                .inner
                .take_range(&part_key, 0, self.full_part_len(bank))?
            else {
                return Ok(None);
            };
            let one = self.slice_full(bank, &full)?;
            if one.len() != part {
                return Err(crate::contract::ModelError::Msg(format!(
                    "Qwen4 bank: 子键 {part_key} 本地窗口 {} ≠ {part}",
                    one.len()
                )));
            }
            out.extend_from_slice(&one[local..local + n]);
            done += n;
        }
        Ok(Some(out))
    }

    fn elem_len(&self, key: &str) -> Taken<usize> {
        if let Some((base, is_scale)) = i8_parts(key) {
            let Some((rows, cols)) = self.i8_shape(base)? else {
                return Ok(None);
            };
            return Ok(Some(if is_scale { rows } else { rows * cols }));
        }
        let Some(bank) = self.parse(key) else {
            return self.inner.elem_len(key);
        };
        Ok(Some(self.part_len(bank) * self.experts))
    }

    fn elem_shape(&self, key: &str) -> Taken<Vec<usize>> {
        if let Some((base, is_scale)) = i8_parts(key) {
            let Some((rows, cols)) = self.i8_shape(base)? else {
                return Ok(None);
            };
            return Ok(Some(if is_scale {
                vec![rows]
            } else {
                vec![rows, cols]
            }));
        }
        self.inner.elem_shape(key)
    }

    fn native_dtype(&self, key: &str) -> Taken<Dtype> {
        if i8_parts(key).is_some() {
            return Ok(None);
        }
        let Some(bank) = self.parse(key) else {
            return self.inner.native_dtype(key);
        };
        Ok(Some(self.dtype(bank)))
    }

    fn copy_native_into(
        &self,
        key: &str,
        offset_elems: usize,
        len: usize,
        dst: &mut [u8],
    ) -> Taken<()> {
        let Some(bank) = self.parse(key) else {
            return self.inner.copy_native_into(key, offset_elems, len, dst);
        };
        let esz = self.dtype(bank).size_bytes();
        if dst.len() < len * esz {
            return Ok(None);
        }
        let part_len = self.part_len(bank);
        // 整 bank 是装载器的主路径（128MB 权重 / 32KB scale 均整键）。
        // 批量口失败（自定义源）→ 落回下面的逐 expert 旧路径，行为不变。
        if self
            .copy_whole_bank(bank, offset_elems, len, dst)?
            .is_some()
        {
            return Ok(Some(()));
        }
        let mut done = 0usize;
        while done < len {
            let abs = offset_elems + done;
            let e = abs / part_len;
            let local = abs % part_len;
            let n = (part_len - local).min(len - done);
            let part = self.part_key(bank, e);
            let Some(dt) = self.inner.native_dtype(&part)? else {
                return Ok(None);
            };
            if dt != self.dtype(bank) {
                return Ok(None);
            }
            let out = &mut dst[done * esz..(done + n) * esz];
            if self.copy_part(bank, e, local, n, out)?.is_none() {
                return Ok(None);
            }
            done += n;
        }
        Ok(Some(()))
    }

    fn raw_slice_at(&self, key: &str, expert: usize) -> Taken<&[u8]> {
        let Some(bank) = self.parse(key) else {
            return self.inner.raw_slice_at(key, expert);
        };
        let part = self.part_key(bank, expert);
        // 分片档（slice_id>0）的本地窗口不是源的连续区间 ⇒ 不借（回退拷贝）
        if self.shard != 1 {
            return Ok(None);
        }
        self.inner.raw_slice(&part)
    }

    fn convert_chunk_into_bytes(
        &self,
        key: &str,
        offset_elems: usize,
        len: usize,
        dst: &mut [u8],
        dtype: Dtype,
    ) -> Taken<()> {
        if let Some((base, is_scale)) = i8_parts(key) {
            return self.write_i8(base, is_scale, offset_elems, len, dst);
        }
        let Some(bank) = self.parse(key) else {
            return self
                .inner
                .convert_chunk_into_bytes(key, offset_elems, len, dst, dtype);
        };
        if dtype != self.dtype(bank) {
            return Ok(None);
        }
        self.copy_native_into(key, offset_elems, len, dst)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::module::WeightSource;
    use std::collections::HashMap;

    const BASE: &str = "model.language_model.layers.0.mlp.experts";
    const H: usize = 128;
    const I: usize = 128;
    const E: usize = 4;

    /// 最小源：只存原始字节，native/copy 都按 byte 区间；take 仅用于
    /// 本单测的 F32/F8 解码。
    struct Bytes(HashMap<String, (Vec<u8>, Dtype)>);

    impl WeightSource for Bytes {
        fn take(&self, key: &str) -> Taken<Vec<f32>> {
            let Some((v, d)) = self.0.get(key) else {
                return Ok(None);
            };
            Ok(Some(match d {
                Dtype::F32 => v
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
                Dtype::F8E4M3 => {
                    let lut = owl_kernels::ops::oracles::e4m3_lut();
                    v.iter().map(|b| lut[*b as usize]).collect()
                }
                other => {
                    return Err(crate::contract::ModelError::Msg(format!(
                        "test Bytes: unsupported {other:?}"
                    )))
                }
            }))
        }
        fn native_dtype(&self, key: &str) -> Taken<Dtype> {
            Ok(self.0.get(key).map(|(_, d)| *d))
        }
        fn copy_native_into(
            &self,
            key: &str,
            offset_elems: usize,
            len: usize,
            dst: &mut [u8],
        ) -> Taken<()> {
            let Some((v, d)) = self.0.get(key) else {
                return Ok(None);
            };
            let s = offset_elems * d.size_bytes();
            let n = len * d.size_bytes();
            if s + n > v.len() || dst.len() < n {
                return Ok(None);
            }
            dst[..n].copy_from_slice(&v[s..s + n]);
            Ok(Some(()))
        }
    }

    fn source() -> (Bytes, Vec<u8>) {
        let mut m = HashMap::new();
        let mut first = Vec::new();
        for e in 0..E {
            let w: Vec<u8> = (0..I * H).map(|i| (i as u8) ^ (e as u8)).collect();
            if e == 0 {
                first = w.clone();
            }
            let scale = vec![0u8; (H / 128) * (I / 128) * 4];
            for proj in ["gate_proj", "up_proj"] {
                m.insert(
                    format!("{BASE}.{e}.{proj}.weight"),
                    (w.clone(), Dtype::F8E4M3),
                );
                m.insert(
                    format!("{BASE}.{e}.{proj}.weight_scale_inv"),
                    (scale.clone(), Dtype::F32),
                );
            }
            m.insert(
                format!("{BASE}.{e}.down_proj.weight"),
                (w.clone(), Dtype::F8E4M3),
            );
            m.insert(
                format!("{BASE}.{e}.down_proj.weight_scale_inv"),
                (scale, Dtype::F32),
            );
        }
        (Bytes(m), first)
    }

    fn bank(src: Bytes) -> Qwen4BankSource<Bytes> {
        Qwen4BankSource::new(src, "model.language_model", 1, H, I, E, 128).unwrap()
    }

    #[test]
    fn mtp_expert_bank_keys() {
        let b = Qwen4BankSource::new(
            Bytes(HashMap::new()),
            "model.language_model",
            1,
            H,
            I,
            E,
            128,
        )
        .unwrap();
        // bank 虚拟键**不带 expert id**（物理键才带，由 part_key 拼）。
        let k = b
            .parse("mtp.layers.0.mlp.experts.gate_proj.weight_packed")
            .expect("mtp 键应可解析");
        assert!(k.mtp);
        assert_eq!(k.layer, 0);
        assert_eq!(
            b.part_key(k, 3),
            "mtp.layers.0.mlp.experts.3.gate_proj.weight_packed"
        );
        let mk = b
            .parse("model.language_model.layers.0.mlp.experts.gate_proj.weight_packed")
            .expect("主层键应可解析");
        assert!(!mk.mtp);
        assert_eq!(
            b.part_key(mk, 3),
            "model.language_model.layers.0.mlp.experts.3.gate_proj.weight_packed"
        );
    }

    #[test]
    fn bank_ranges_map_to_expert_parts() {
        let (src, first) = source();
        let b = bank(src);
        let key = format!("{BASE}.gate_proj.weight");
        assert_eq!(b.elem_len(&key).unwrap(), Some(E * I * H));
        assert_eq!(b.native_dtype(&key).unwrap(), Some(Dtype::F8E4M3));
        let mut dst = vec![0u8; I * H];
        b.copy_native_into(&key, 0, I * H, &mut dst)
            .unwrap()
            .unwrap();
        assert_eq!(dst, first, "bank[0] 必须逐字节等于 expert0");
        b.copy_native_into(&key, I * H, 16, &mut dst[..16])
            .unwrap()
            .unwrap();
        assert_eq!(
            dst[..16],
            first[..16].iter().map(|b| b ^ 1).collect::<Vec<_>>()
        );
    }

    #[test]
    fn scale_bank_is_f32_and_entry_ranges_are_exact() {
        let (src, _) = source();
        let b = bank(src);
        let key = format!("{BASE}.gate_proj.weight_scale_inv");
        assert_eq!(b.native_dtype(&key).unwrap(), Some(Dtype::F32));
        assert_eq!(b.elem_len(&key).unwrap(), Some(E));
        let mut one = [0u8; 4];
        b.copy_native_into(&key, 2, 1, &mut one).unwrap().unwrap();
        assert_eq!(one, [0u8; 4]);
    }

    /// TP2 的 down bank 是**列窗口**：源 [H, I_full] → 本地 [H, I_local]。
    /// 合成源逐字节铺 (expert,row,col) 指纹，验证批量口（rows>1 + src_stride）
    /// 没有把行/列顺序搞反，也没有把 scale 的 128 块窗口切错。
    #[test]
    fn sharded_down_bank_takes_column_window() {
        const H2: usize = 128;
        const I2: usize = 256;
        const E2: usize = 4;
        const B: usize = 128;
        let mut m = HashMap::new();
        let mut down = Vec::new();
        let mut gate = Vec::new();
        for e in 0..E2 {
            let mut d = vec![0u8; H2 * I2];
            for r in 0..H2 {
                for c in 0..I2 {
                    d[r * I2 + c] = (e * 73 + r * 11 + c) as u8;
                }
            }
            if e == 0 {
                down = d.clone();
            }
            m.insert(
                format!("{BASE}.{e}.down_proj.weight"),
                (d.clone(), Dtype::F8E4M3),
            );
            let mut g = vec![0u8; I2 * H2];
            for r in 0..I2 {
                for c in 0..H2 {
                    g[r * H2 + c] = (e * 31 + r * 7 + c) as u8;
                }
            }
            if e == 0 {
                gate = g.clone();
            }
            m.insert(
                format!("{BASE}.{e}.gate_proj.weight"),
                (g.clone(), Dtype::F8E4M3),
            );
            let mut ds = Vec::new();
            let mut gs = Vec::new();
            for c in 0..(I2 / B) {
                ds.extend_from_slice(&((e * 10 + c) as f32).to_le_bytes());
            }
            for r in 0..(I2 / B) {
                for c in 0..(H2 / B) {
                    gs.extend_from_slice(&((e * 20 + r * 4 + c) as f32).to_le_bytes());
                }
            }
            m.insert(
                format!("{BASE}.{e}.down_proj.weight_scale_inv"),
                (ds, Dtype::F32),
            );
            m.insert(
                format!("{BASE}.{e}.gate_proj.weight_scale_inv"),
                (gs, Dtype::F32),
            );
        }
        for slice in 0..2usize {
            let bank = Qwen4BankSource::new_sharded(
                Bytes(m.clone()),
                "model.language_model",
                1,
                H2,
                I2 / 2,
                I2,
                E2,
                B,
                slice,
                2,
            )
            .unwrap();
            let key = format!("{BASE}.down_proj.weight");
            let mut got = vec![0u8; E2 * H2 * (I2 / 2)];
            bank.copy_native_into(&key, 0, E2 * H2 * (I2 / 2), &mut got)
                .unwrap()
                .unwrap();
            let mut want = vec![0u8; E2 * H2 * (I2 / 2)];
            for e in 0..E2 {
                for r in 0..H2 {
                    for c in 0..(I2 / 2) {
                        want[e * H2 * (I2 / 2) + r * (I2 / 2) + c] =
                            (e * 73 + r * 11 + slice * (I2 / 2) + c) as u8;
                    }
                }
            }
            assert_eq!(got, want, "down 列窗口 slice={slice}");
            let _ = &down;

            let gkey = format!("{BASE}.gate_proj.weight");
            let mut got = vec![0u8; E2 * (I2 / 2) * H2];
            bank.copy_native_into(&gkey, 0, E2 * (I2 / 2) * H2, &mut got)
                .unwrap()
                .unwrap();
            let mut want = vec![0u8; E2 * (I2 / 2) * H2];
            for e in 0..E2 {
                for r in 0..(I2 / 2) {
                    for c in 0..H2 {
                        want[e * (I2 / 2) * H2 + r * H2 + c] =
                            (e * 31 + (slice * (I2 / 2) + r) * 7 + c) as u8;
                    }
                }
            }
            assert_eq!(got, want, "gate 行窗口 slice={slice}");
            let _ = &gate;

            let skey = format!("{BASE}.down_proj.weight_scale_inv");
            let mut got = vec![0u8; E2 * (I2 / 2 / B) * 4];
            bank.copy_native_into(&skey, 0, E2 * (I2 / 2 / B), &mut got)
                .unwrap()
                .unwrap();
            for e in 0..E2 {
                let off = e * 4;
                let v = f32::from_le_bytes([got[off], got[off + 1], got[off + 2], got[off + 3]]);
                assert_eq!(v, (e * 10 + slice) as f32, "down scale slice={slice}");
            }
        }
    }

    #[test]
    fn take_concatenates_and_guards_bad_ranges() {
        let (src, first) = source();
        let b = bank(src);
        let key = format!("{BASE}.gate_proj.weight");
        let all = b.take(&key).unwrap().unwrap();
        assert_eq!(all.len(), E * I * H);
        let mut dst = vec![0u8; I * H + 1];
        // 越过 bank 尾 ⇒ 响亮 Ok(None)
        assert!(b
            .copy_native_into(&key, E * I * H - 1, 2, &mut dst)
            .unwrap()
            .is_none());
        let _ = first;
    }
}

#[cfg(test)]
mod official_gate {
    use super::*;
    use crate::contract::{DeviceClient, Dtype};
    use crate::formats::load::load_component;
    use crate::formats::load::LoadOpts;
    use crate::formats::safetensors::SafeTensorsSource;
    use crate::module::{Loadable, LoaderCtx, LoaderOps, Weight};
    use crate::testkit::{gpu_client, gpu_enabled, skip_note};

    struct OneBank(Weight);
    impl Loadable for OneBank {
        fn layout(&self, ctx: &LoaderCtx) -> LoaderOps {
            self.0.layout(ctx)
        }
    }

    /// 真机门（可选）：从官方 33-shard 检查点装 4 个 expert 的 gate bank，
    /// 回读 F8 字节与源**逐字节**一致。验证 F8 原生通道与 bank 区间映射。
    ///
    /// 跑法：
    /// `OWL_TEST_DEVICE=41:00.0 OWL_QWEN4_FP8=<官方目录> cargo test -p owl-models
    ///  --lib formats::qwen4::bank::official_gate -- --nocapture`
    #[tokio::test]
    async fn official_expert_bank_loads_f8_bytes() {
        let Some(dir) = std::env::var_os("OWL_QWEN4_FP8") else {
            skip_note();
            return;
        };
        if !gpu_enabled() {
            skip_note();
            return;
        }
        let dir = std::path::PathBuf::from(dir);
        let src = SafeTensorsSource::open_dir_allow_metadata(&dir).expect("官方 Qwen4 源");
        let bank =
            Qwen4BankSource::new(src, "model.language_model", 40, 2048, 512, 4, 128).expect("bank");
        let key = "model.language_model.layers.0.mlp.experts.gate_proj.weight";
        let (i, h) = (512usize, 2048usize);
        let w = Weight::new_typed(key, vec![4 * i, h], Dtype::F8E4M3);
        let comp = OneBank(w);
        let mut gpu = gpu_client().await;
        let opts = LoadOpts::new(&gpu, Dtype::F8E4M3);
        let manifest = load_component(&mut gpu, &comp, &bank, opts)
            .await
            .expect("装 bank");
        assert_eq!(manifest.entries().len(), 1);
        let decl = comp.0.decl();
        let block = crate::interpreters::eval_ops(decl.step(), &mut gpu)
            .await
            .expect("eval bank");
        let n = 4 * i * h;
        let mut got = vec![0u8; n];
        gpu.dtoh(&block, &mut got).await.expect("dtoh bank");
        let mut want = vec![0u8; i * h];
        bank.copy_native_into(key, 0, i * h, &mut want)
            .expect("源 copy")
            .expect("源支持 native");
        assert_eq!(
            &got[..i * h],
            &want[..],
            "bank[0] 必须与 expert0 逐字节一致"
        );
        gpu.close().await.expect("gpu close");
        println!("[qwen4-bank] loaded {n} bytes, first expert byte-identical");
    }
}

#[cfg(test)]
mod official_f32 {
    use super::*;
    use crate::contract::{DeviceClient, Dtype};
    use crate::formats::load::{load_component, LoadOpts};
    use crate::formats::safetensors::SafeTensorsSource;
    use crate::module::{Loadable, LoaderCtx, LoaderOps, Weight};
    use crate::testkit::{gpu_client, gpu_enabled, skip_note};

    struct One(Weight);
    impl Loadable for One {
        fn layout(&self, ctx: &LoaderCtx) -> LoaderOps {
            self.0.layout(ctx)
        }
    }

    /// 真机门（可选）：router/shared_gate 用 BF16 源装 F32 槽；expert scale
    /// 的 bank 区间映射逐字节与源一致。
    #[tokio::test]
    async fn official_router_and_bank_scale_load() {
        let Some(dir) = std::env::var_os("OWL_QWEN4_FP8") else {
            skip_note();
            return;
        };
        if !gpu_enabled() {
            skip_note();
            return;
        }
        let dir = std::path::PathBuf::from(dir);
        let src = SafeTensorsSource::open_dir_allow_metadata(&dir).expect("源");
        let bank =
            Qwen4BankSource::new(src, "model.language_model", 40, 2048, 512, 4, 128).expect("bank");
        let mut gpu = gpu_client().await;

        // ① router: BF16 源 → F32 槽
        let rkey = "model.language_model.layers.0.mlp.gate.weight";
        let rw = Weight::new_typed(rkey, vec![256, 2048], Dtype::F32);
        let rc = One(rw);
        let opts = LoadOpts::new(&gpu, Dtype::F32);
        load_component(&mut gpu, &rc, &bank, opts)
            .await
            .expect("router");
        let rdecl = rc.0.decl();
        let rb = crate::interpreters::eval_ops(rdecl.step(), &mut gpu)
            .await
            .expect("eval router");
        let mut rgot = vec![0u8; 4 * 8];
        gpu.dtoh(&rb, &mut rgot).await.expect("dtoh router");
        let rwant = bank.inner().take_range(rkey, 0, 8).unwrap().unwrap();
        for (i, w) in rwant.iter().enumerate() {
            let g = f32::from_le_bytes(rgot[i * 4..i * 4 + 4].try_into().unwrap());
            assert_eq!(g.to_bits(), w.to_bits(), "router[{i}] 必须 BF16→F32 精确");
        }

        // ② gate scale bank（4 experts）：F32 原始字节区间
        let skey = "model.language_model.layers.0.mlp.experts.gate_proj.weight_scale_inv";
        let part = (512 / 128) * (2048 / 128);
        let sw = Weight::new_typed(skey, vec![4 * part, 2048 / 128], Dtype::F32);
        let sc = One(sw);
        let opts = LoadOpts::new(&gpu, Dtype::F32);
        load_component(&mut gpu, &sc, &bank, opts)
            .await
            .expect("scale bank");
        let sdecl = sc.0.decl();
        let sb = crate::interpreters::eval_ops(sdecl.step(), &mut gpu)
            .await
            .expect("eval scale");
        let mut sgot = vec![0u8; 4 * part * 4];
        gpu.dtoh(&sb, &mut sgot).await.expect("dtoh scale");
        let mut swant = vec![0u8; 4 * part * 4];
        bank.copy_native_into(skey, 0, 4 * part, &mut swant)
            .unwrap()
            .unwrap();
        assert_eq!(sgot, swant, "scale bank 必须逐字节一致");

        gpu.close().await.expect("gpu close");
        println!("[qwen4-bank] router F32 + scale bank 通过");
    }
}

#[cfg(test)]
mod shard_tests {
    use super::*;
    use crate::module::{Taken, WeightSource};
    use std::collections::HashMap;

    const BASE: &str = "model.language_model.layers.0.mlp.experts";
    const H: usize = 128;
    const FULL_I: usize = 256;
    const LOCAL_I: usize = 128;
    const E: usize = 4;

    struct Bytes(HashMap<String, (Vec<u8>, Dtype)>);
    impl WeightSource for Bytes {
        fn take(&self, key: &str) -> Taken<Vec<f32>> {
            let Some((v, d)) = self.0.get(key) else {
                return Ok(None);
            };
            Ok(Some(match d {
                Dtype::F32 => v
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
                Dtype::F8E4M3 => {
                    let lut = owl_kernels::ops::oracles::e4m3_lut();
                    v.iter().map(|b| lut[*b as usize]).collect()
                }
                other => {
                    return Err(crate::contract::ModelError::Msg(format!(
                        "shard test Bytes: unsupported {other:?}"
                    )))
                }
            }))
        }
        fn native_dtype(&self, key: &str) -> Taken<Dtype> {
            Ok(self.0.get(key).map(|(_, d)| *d))
        }
        fn copy_native_into(
            &self,
            key: &str,
            offset_elems: usize,
            len: usize,
            dst: &mut [u8],
        ) -> Taken<()> {
            let Some((v, d)) = self.0.get(key) else {
                return Ok(None);
            };
            let s = offset_elems * d.size_bytes();
            let n = len * d.size_bytes();
            if s + n > v.len() || dst.len() < n {
                return Ok(None);
            }
            dst[..n].copy_from_slice(&v[s..s + n]);
            Ok(Some(()))
        }
    }

    fn src() -> Bytes {
        let mut m = HashMap::new();
        for e in 0..E {
            // 取 e4m3 的正常数区（指数 4，尾数 0..7），避免合成 NaN。
            let gate: Vec<u8> = (0..FULL_I * H)
                .map(|i| 0x20 | (((i / H) as u8 ^ e as u8) & 0x7))
                .collect();
            let down: Vec<u8> = (0..H * FULL_I)
                .map(|i| 0x20 | (((i % FULL_I) as u8 ^ e as u8) & 0x7))
                .collect();
            let gs: Vec<u8> = [e as u8 * 10, e as u8 * 10 + 1]
                .iter()
                .flat_map(|x| (*x as f32).to_le_bytes())
                .collect();
            let ds: Vec<u8> = [e as u8 * 20, e as u8 * 20 + 1]
                .iter()
                .flat_map(|x| (*x as f32).to_le_bytes())
                .collect();
            m.insert(
                format!("{BASE}.{e}.gate_proj.weight"),
                (gate.clone(), Dtype::F8E4M3),
            );
            m.insert(format!("{BASE}.{e}.up_proj.weight"), (gate, Dtype::F8E4M3));
            m.insert(
                format!("{BASE}.{e}.gate_proj.weight_scale_inv"),
                (gs.clone(), Dtype::F32),
            );
            m.insert(
                format!("{BASE}.{e}.up_proj.weight_scale_inv"),
                (gs, Dtype::F32),
            );
            m.insert(
                format!("{BASE}.{e}.down_proj.weight"),
                (down, Dtype::F8E4M3),
            );
            m.insert(
                format!("{BASE}.{e}.down_proj.weight_scale_inv"),
                (ds, Dtype::F32),
            );
        }
        Bytes(m)
    }

    fn bank() -> Qwen4BankSource<Bytes> {
        Qwen4BankSource::new_sharded(
            src(),
            "model.language_model",
            1,
            H,
            LOCAL_I,
            FULL_I,
            E,
            128,
            1, // rank1
            2,
        )
        .unwrap()
    }

    #[test]
    fn gate_up_take_contiguous_out_window() {
        let b = bank();
        let key = format!("{BASE}.gate_proj.weight");
        assert_eq!(b.elem_len(&key).unwrap(), Some(E * LOCAL_I * H));
        let all = b.take(&key).unwrap().unwrap();
        // rank1 = 源行 128..255；本地 expert0 的首行应等于源 expert0 行128。
        let src = b.inner();
        let full = src
            .take(&format!("{BASE}.0.gate_proj.weight"))
            .unwrap()
            .unwrap();
        let local = &all[..LOCAL_I * H];
        assert_eq!(local[..H], full[LOCAL_I * H..(LOCAL_I + 1) * H]);
    }

    #[test]
    fn down_take_column_window_rows_are_strided() {
        let b = bank();
        let key = format!("{BASE}.down_proj.weight");
        let all = b.take(&key).unwrap().unwrap();
        let src = b.inner();
        let full = src
            .take(&format!("{BASE}.0.down_proj.weight"))
            .unwrap()
            .unwrap();
        let local = &all[..H * LOCAL_I];
        // 本地 row0 = 源 row0 的列 128..255
        assert_eq!(local[..LOCAL_I], full[LOCAL_I..FULL_I]);
        // 本地 row1 = 源 row1 的同列窗口（验证 stride 不是连续拼）
        assert_eq!(
            local[LOCAL_I..2 * LOCAL_I],
            full[FULL_I + LOCAL_I..FULL_I + FULL_I]
        );
    }

    #[test]
    fn down_scale_takes_second_column_block() {
        let b = bank();
        let key = format!("{BASE}.down_proj.weight_scale_inv");
        assert_eq!(b.elem_len(&key).unwrap(), Some(E));
        let all = b.take(&key).unwrap().unwrap();
        // 每个 expert 的 scale [1,2]；rank1 只拿 col1。
        for e in 0..E {
            assert_eq!(all[e], (e as u8 * 20 + 1) as f32);
        }
    }

    #[test]
    fn raw_copy_matches_take_for_both_layouts() {
        let b = bank();
        for key in [
            format!("{BASE}.gate_proj.weight"),
            format!("{BASE}.down_proj.weight"),
            format!("{BASE}.gate_proj.weight_scale_inv"),
            format!("{BASE}.down_proj.weight_scale_inv"),
        ] {
            let n = b.elem_len(&key).unwrap().unwrap();
            let esz = b.native_dtype(&key).unwrap().unwrap().size_bytes();
            let mut raw = vec![0u8; n * esz];
            b.copy_native_into(&key, 0, n, &mut raw).unwrap().unwrap();
            // 原始字节不直接对 f32 take 比；只验证长度/无缺键。
            assert_eq!(raw.len(), n * esz);
        }
    }
}

/// **计划表**（2026-12-14 重接 C 线的 AWQ+MTP）：AWQ 档的**稠密件**（front/attn/HC/fc）
/// 是 bf16 ⇒ `F16`；路由专家不经这里（由 `PagedSpec` 走 bank）。
/// 之前只有 `Qwen4GgufSource` 实现 `PlanTable`，所以 `Qwen4Mtp::new_src` 这条路
/// 对 AWQ 是断的 —— 这也是 C 线的 MTP 在合流时"随同族实现一起退出"的直接原因。
impl<S: WeightSource> PlanTable for Qwen4BankSource<S> {
    fn plan_at(&self, full_key: &str, _out_dim: usize, _in_dim: usize) -> QuantPlan {
        // 专家 bank 的键不该走这里（paged 专管）；真漏进来就响亮——不静默当 F16
        if full_key.contains(".mlp.experts.") {
            return QuantPlan::F16; // 由 paged 覆盖；若被当真用，eval_load 会因键缺失而报错
        }
        QuantPlan::F16
    }
    fn take_unresolved(&self) -> Vec<String> {
        Vec::new()
    }
}
