//! **Qwen4 GGUF 的权重源**（2026-12-12，`feat/qwen4-gguf`）。
//!
//! 设计：`roadmap.local/2026-12-12-Qwen4-GGUF-接入-设计.md` §6.5 / §6.5.2。
//!
//! 三条纪律（与 `formats/gguf/source.rs` 同）：
//! 1. **零解量化驻留**：量化块按 GGUF 字节原样交付（槽 `U8`，形状
//!    `[rows, row_bytes]`），`convert_chunk_into_bytes` 只做**搬**；
//! 2. **行置换在字节面**：`attn_qkv_gate` 的 v/z 段、`ssm_beta_alpha` 的
//!    β/a 段按 v-head 重排 —— 因为装载器按**字节**分块（偏移可能非行对齐），
//!    这类键**整段物化一次**（置换后）再按偏移服务；其余键零拷贝切片；
//! 3. **列置换不上源**：`ssm_out` 的内维置换由激活侧虚拟键
//!    （`GgufSource::PERM_TAIL` 同款）承担，源只交付原始块字节。
//!
//! 值变换：`ssm_a` 在 GGUF 里是 `-exp(A_log)`，此处交 `A_log`（`ln(-x)`）。

use std::collections::HashMap;
use std::sync::Mutex;

use crate::contract::{Dtype, ModelError};
use crate::formats::gguf::dequant::dequant_all;
use crate::formats::qwen4_gguf::{
    col_perm_bytes, join_rows_bytes, permute_rows_bytes, ssm_a_to_log, GgufSet, Qwen4GgufKv,
};
use crate::module::{PlanTable, QuantPlan, Taken, WeightSource};

/// Qwen4 GGUF 权重源。
pub struct Qwen4GgufSource {
    set: GgufSet,
    kv: Qwen4GgufKv,
    /// **主 GGUF 首片路径**（2026-12-13 W15d）：MTP 头就在**本文件**里
    /// （`blk.<n>.nextn.*`），`draft_dir()` 要用它把"检查点自带 MTP"告诉引擎。
    path: std::path::PathBuf,
    /// 需行置换的键 → **整段物化一次**的字节（置换后）；其余键不走这里。
    permuted: Mutex<HashMap<String, std::sync::Arc<Vec<u8>>>>,
    /// 模型问过但 GGUF 里没有的键（构造期尾声**响亮拒**）。
    unresolved: Mutex<Vec<String>>,
    /// **`ssm_out` 内维列序表**（q8_1 块粒度；逐层同值 ⇒ 惰性算一次）。
    col_perm: std::sync::OnceLock<std::sync::Arc<Vec<u8>>>,
}

impl Qwen4GgufSource {
    pub fn open(first_shard: &std::path::Path) -> Result<Self, ModelError> {
        let set = GgufSet::open_any(first_shard)?;
        let kv = Qwen4GgufKv::read(&set)?;
        Ok(Self {
            set,
            kv,
            path: first_shard.to_path_buf(),
            permuted: Mutex::new(HashMap::new()),
            unresolved: Mutex::new(Vec::new()),
            col_perm: std::sync::OnceLock::new(),
        })
    }

    /// **MTP 层数**（2026-12-13 W15d）：`blk.<n>.nextn.*` 就在**本文件**里
    /// ⇒ `> 0` 时引擎可把主文件当草稿检查点（`spec.draft = "mtp"`）。
    pub fn mtp_layers(&self) -> usize {
        self.kv.mtp_layers
    }

    /// 主 GGUF 首片路径（配 [`Self::mtp_layers`] 一起交给引擎当 `mtp_dir`）。
    pub fn main_path(&self) -> &std::path::Path {
        &self.path
    }

    /// 取走"模型问过但 GGUF 没有"的键（构造期尾声消费）。
    pub fn take_unresolved(&self) -> Vec<String> {
        PlanTable::take_unresolved(self)
    }

    pub fn kv(&self) -> &Qwen4GgufKv {
        &self.kv
    }
    pub fn set(&self) -> &GgufSet {
        &self.set
    }

    /// **PLE 大表的事实**：`(rows, dim, ty, row_bytes)`（`per_layer_token_embd`）。
    ///
    /// 物理表 160,003,584 行（128 分片 × 1,250,028，尾部 padding 498 行）；
    /// 逻辑行都落在前面 ⇒ 按 `id * row_bytes` 线性寻址。
    pub fn ple_facts(&self) -> Result<(u64, usize, crate::formats::gguf::GgmlTy, usize), ModelError> {
        let name = "per_layer_token_embd.weight";
        let (_, t) = self
            .set
            .tensor(name)
            .ok_or_else(|| ModelError::Msg(format!("Qwen4 GGUF: 缺 PLE 表 {name}")))?;
        let (be, bb) = t.ty.block();
        let inner = t.inner() as usize;
        if !inner.is_multiple_of(be) {
            return Err(ModelError::Msg(format!(
                "Qwen4 GGUF: PLE 表内维 {inner} 非块宽 {be} 整倍"
            )));
        }
        Ok((t.rows(), inner, t.ty, inner / be * bb))
    }

    /// **丢弃 PLE 表的文件页缓存**（常驻副本已就位后用；净内存不涨）。
    pub fn ple_dontneed(&self) {
        self.set.dontneed("per_layer_token_embd.weight");
    }

    /// **整表一次取**（PLE host gather 的热路径）：`(row_bytes, 全表字节)`。
    ///
    /// 为什么单独开这一口：`ple_rows_bytes` 每次调用都要 `set.tensor()` +
    /// `tensor_bytes()` 各查一遍（名字解析 + 锁），而 gather 是**逐行**调它的
    /// ⇒ 32 行 = 64 次查表 = 实测 **0.40 ms/步**（2026-12-13 W28 定谳：
    /// `spec.prep.ple.gather` p50 0.403 ms，而搬的字节只有 32×72 = 2.3 KB）。
    /// 表只读、整块在场 ⇒ 查一次、按行切片。
    pub fn ple_table(&self) -> Result<(usize, &[u8]), ModelError> {
        let (rows, _dim, _ty, row_bytes) = self.ple_facts()?;
        let all = self
            .set
            .tensor_bytes("per_layer_token_embd.weight")
            .ok_or_else(|| ModelError::Msg("Qwen4 GGUF: PLE 表无字节".into()))?;
        let need = rows as usize * row_bytes;
        if all.len() < need {
            return Err(ModelError::Msg(format!(
                "Qwen4 GGUF: PLE 表字节 {} < 行×行宽 {need}",
                all.len()
            )));
        }
        Ok((row_bytes, all))
    }

    /// **PLE 表的一段行字节**（`[lo, hi)`，零拷贝；供每步 host gather）。
    pub fn ple_rows_bytes(&self, lo: u64, hi: u64) -> Result<&[u8], ModelError> {
        let name = "per_layer_token_embd.weight";
        let (rows, _dim, _ty, row_bytes) = self.ple_facts()?;
        if hi > rows || lo > hi {
            return Err(ModelError::Msg(format!(
                "Qwen4 GGUF: PLE 行区间 [{lo}, {hi}) 越界（共 {rows} 行）"
            )));
        }
        let all = self
            .set
            .tensor_bytes(name)
            .ok_or_else(|| ModelError::Msg("Qwen4 GGUF: PLE 表无字节".into()))?;
        let (a, b) = (lo as usize * row_bytes, hi as usize * row_bytes);
        all.get(a..b)
            .ok_or_else(|| ModelError::Msg("Qwen4 GGUF: PLE 行区间越界（字节）".into()))
    }

    /// **预热专家 bank 的源页**（`WILLNEED`；零 CPU 拷贝、非阻塞）。
    ///
    /// 为什么要有：bank 是 16.25 GiB 的**冷盘**读取，直接 DMA 实测 0.73 GB/s
    /// （页错误单线程）⇒ 24 s；`WILLNEED` 把内核预读排进 I/O 队列，与主干装载
    /// 重叠后再 DMA 就走页缓存。调用点 = 引擎在 `eval_load` **之前**。
    pub fn prefetch_experts(&self) -> usize {
        let mut n = 0usize;
        for l in 0..self.kv.block_count {
            for proj in ["gate", "up", "down"] {
                let phys = format!("blk.{l}.ffn_{proj}_exps.weight");
                if self.set.tensor(&phys).is_some() {
                    self.set.willneed(&phys);
                    n += 1;
                }
            }
        }
        n
    }

    /// **并行预读专家 bank 的源页**（`pread` 填页缓存；每流 ~0.55 GB/s 冷盘，
    /// 4–6 流聚合 ~2.2 GB/s —— 这块盘冷读就是这么宽）。
    ///
    /// 与 [`Self::prefetch_experts`]（`WILLNEED`）的分工：`WILLNEED` 是**异步提示**
    /// （内核队列深度不受控，实测让 DMA 更慢）；本函数是**确定性预读**：调用方
    /// 起线程、与主干装载重叠，最后 join 再 DMA ⇒ DMA 走页缓存（~5 GB/s）。
    ///
    /// 返回 (张量数, 字节数)。
    pub fn prefetch_experts_parallel(&self, threads: usize) -> (usize, usize) {
        let mut names: Vec<String> = Vec::new();
        for l in 0..self.kv.block_count {
            for proj in ["gate", "up", "down"] {
                names.push(format!("blk.{l}.ffn_{proj}_exps.weight"));
            }
        }
        let bytes: usize = names
            .iter()
            .filter_map(|n| self.set.tensor_span(n))
            .sum();
        let n = names.len();
        if threads <= 1 {
            for name in &names {
                self.set.readahead(name);
            }
            return (n, bytes);
        }
        let chunk = n.div_ceil(threads);
        std::thread::scope(|sc| {
            for part in names.chunks(chunk.max(1)) {
                let set = &self.set;
                sc.spawn(move || {
                    for name in part {
                        set.readahead(name);
                    }
                });
            }
        });
        (n, bytes)
    }

    /// **并行预读 PLE 大表**（`pread` 填页缓存；4 流聚合 ~2 GB/s）。
    ///
    /// 为什么要：GGUF 档 PLE 是 **mmap 按行 gather**，每行一次缺页实测 ~100 µs
    /// （512-token prefill 要 8192 行 ⇒ +0.8 s；实测 prefill 482 vs PLE-off 1885 t/s）。
    /// 开机预热整表（11.5 GiB，~5 s，与 bank DMA 重叠）后，缺页退化为页缓存命中。
    ///
    /// 返回 (字节数, 是否被跳过[已热])。
    pub fn prefetch_ple_parallel(&self, threads: usize) -> (usize, bool) {
        let name = "per_layer_token_embd.weight";
        let Some((shard, off, bytes)) = self.set.tensor_span3(name) else {
            return (0, true);
        };
        if self.set.resident_ratio(name) > 0.98 {
            return (0, true);
        }
        let set = &self.set;
        let threads = threads.max(1);
        let chunk = bytes.div_ceil(threads);
        std::thread::scope(|sc| {
            for i in 0..threads {
                let a = off + i * chunk;
                let b = (off + (i + 1) * chunk).min(off + bytes);
                if a >= b {
                    continue;
                }
                sc.spawn(move || set.readahead_at(shard, a, b - a));
            }
        });
        (bytes, false)
    }

    /// 专家源页 resident 占比（诊断：1.0 = 已热）
    pub fn experts_resident_ratio(&self) -> f32 {
        let mut sum = 0f32;
        let mut n = 0usize;
        for l in 0..self.kv.block_count {
            for proj in ["gate", "up", "down"] {
                let phys = format!("blk.{l}.ffn_{proj}_exps.weight");
                if self.set.tensor(&phys).is_some() {
                    sum += self.set.resident_ratio(&phys);
                    n += 1;
                }
            }
        }
        if n == 0 { 0.0 } else { sum / n as f32 }
    }

    /// **`ssm_out` 的内维列序表**（= 激活侧 gather 表，q8_1 块粒度）。
    ///
    /// 语义：目标第 `b` 个 32 元素块取源第 `table[b]` 块（文件 = ggml tiled 序，
    /// 目标 = GDN 产出的 grouped 序）。长度 = `value_dim / 32`。
    fn col_perm(&self) -> Result<std::sync::Arc<Vec<u8>>, ModelError> {
        if let Some(v) = self.col_perm.get() {
            return Ok(v.clone());
        }
        let kv = &self.kv;
        let table = crate::formats::gguf::transform::vhead_q8_blocks(
            kv.ssm_group_count,
            kv.ssm_time_step_rank,
            kv.ssm_state_size,
        )?;
        let bytes: Vec<u8> = table.iter().flat_map(|v| v.to_le_bytes()).collect();
        let arc = std::sync::Arc::new(bytes);
        let _ = self.col_perm.set(arc.clone());
        Ok(arc)
    }

    /// 本键是否 = `ssm_out` 列序表（虚拟键）。
    fn is_col_perm(key: &str) -> bool {
        key.contains("ssm_out_perm")
    }

    /// 键的字节视图（**普通/段键零拷贝**；合并键与需行置换的键物化一份）。
    ///
    /// 行窗（`start`/`rows`）与置换规格**只从 [`Qwen4GgufKv::key_facts`] 取** ——
    /// 键面解析全仓一份（两处各判一次曾把 `in_proj_qkv` 的 v 段置换静默漏掉）。
    fn window(&self, key: &str) -> Result<Window<'_>, ModelError> {
        // **合并键**：`indexer.index_qk_proj` = q ⊕ k（同为原生型、同内维）
        if key.contains("indexer.index_qk_proj") {
            let kf = self.kv.key_facts(&self.set, key)?;
            let layer = kf_layer(&kf.phys);
            let qk = format!("blk.{layer}.indexer.q_proj.weight");
            let kk = format!("blk.{layer}.indexer.k_proj.weight");
            let (qb, kb) = (
                self.set.tensor_bytes(&qk).ok_or_else(|| {
                    ModelError::Msg(format!("qwen4-gguf: 缺字节 {qk}"))
                })?,
                self.set.tensor_bytes(&kk).ok_or_else(|| {
                    ModelError::Msg(format!("qwen4-gguf: 缺字节 {kk}"))
                })?,
            );
            let mut g = self.permuted.lock().unwrap_or_else(|e| e.into_inner());
            let arc = g
                .entry(key.to_string())
                .or_insert_with(|| std::sync::Arc::new(join_rows_bytes(qb, kb, kf.row_bytes)))
                .clone();
            return Ok(Window::Owned(arc));
        }
        let kf = self.kv.key_facts(&self.set, key)?;
        let raw = self
            .set
            .tensor_bytes(&kf.phys)
            .ok_or_else(|| ModelError::Msg(format!("qwen4-gguf: 缺字节 {}", kf.phys)))?;
        let begin = kf.start * kf.row_bytes;
        let end = begin + kf.rows * kf.row_bytes;
        let seg = raw.get(begin..end).ok_or_else(|| {
            ModelError::Msg(format!(
                "qwen4-gguf: {} 行窗越界（行 {}..{} × {}B > 张量 {}B）",
                kf.phys,
                kf.start,
                kf.start + kf.rows,
                kf.row_bytes,
                raw.len()
            ))
        })?;
        let Some(spec) = kf.perm else {
            return Ok(Window::Plain(seg));
        };
        // 置换在**字节面**（装载器按字节分块 ⇒ 偏移可能非行对齐）
        let mut g = self.permuted.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(v) = g.get(key) {
            return Ok(Window::Owned(v.clone()));
        }
        // 只置换子区间（v 段在 q|k|v 里、β/a 各占一半）
        let mut out = seg.to_vec();
        let table = spec.table(&self.kv);
        let sub_start = spec.start * kf.row_bytes;
        let sub_end = sub_start + spec.rows * kf.row_bytes;
        let permuted = permute_rows_bytes(
            out.get(sub_start..sub_end).ok_or_else(|| {
                ModelError::Msg(format!(
                    "qwen4-gguf: {key} 置换子区间越界（{}..{} > {}B）",
                    sub_start,
                    sub_end,
                    out.len()
                ))
            })?,
            spec.rows,
            kf.row_bytes,
            &table,
        );
        out[sub_start..sub_end].copy_from_slice(&permuted);
        let arc = std::sync::Arc::new(out);
        g.insert(key.to_string(), arc.clone());
        Ok(Window::Owned(arc))
    }
}

/// 键的字节视图：借用文件映射（零拷贝）或物化一份（合并/置换）。
enum Window<'a> {
    Plain(&'a [u8]),
    Owned(std::sync::Arc<Vec<u8>>),
}

impl Window<'_> {
    fn as_slice(&self) -> &[u8] {
        match self {
            Window::Plain(s) => s,
            Window::Owned(a) => a.as_slice(),
        }
    }
}

/// **1-D 逐头还原序**：`out[perm[g]] = src[g]`（`perm[g] = h` = 文件位 g ↔ HF 位 h）。
fn unpermute_1d(src: &[f32], perm: &[u32], what: &str) -> Result<Vec<f32>, ModelError> {
    if src.len() != perm.len() {
        return Err(ModelError::Msg(format!(
            "qwen4-gguf: {what} 长度 {} ≠ 置换表 {}",
            src.len(),
            perm.len()
        )));
    }
    let mut out = vec![0f32; src.len()];
    for (g, &h) in perm.iter().enumerate() {
        out[h as usize] = src[g];
    }
    Ok(out)
}

/// 物理名里的层号（`blk.{i}.…` ⇒ i；无则 0）。
fn kf_layer(phys: &str) -> usize {
    phys.strip_prefix("blk.")
        .and_then(|r| r.split_once('.'))
        .and_then(|(i, _)| i.parse().ok())
        .unwrap_or(0)
}

impl PlanTable for Qwen4GgufSource {
    fn plan_at(&self, full_key: &str, _out_dim: usize, _in_dim: usize) -> QuantPlan {
        if Self::is_col_perm(full_key) {
            // 表的 dtype 由 `Weight::new_typed_u32` 声明 ⇒ 计划不参与
            return QuantPlan::F16;
        }
        match self.kv.key_facts(&self.set, full_key) {
            Ok(kf) if kf.native => QuantPlan::F16,
            Ok(kf) => QuantPlan::Gguf(kf.ty),
            Err(e) => {
                let mut m = self.unresolved.lock().unwrap_or_else(|x| x.into_inner());
                m.push(format!("{full_key} ({e})"));
                QuantPlan::F16
            }
        }
    }
    fn take_unresolved(&self) -> Vec<String> {
        let mut m = self.unresolved.lock().unwrap_or_else(|x| x.into_inner());
        std::mem::take(&mut *m)
    }
}

impl Qwen4GgufSource {
}

impl WeightSource for Qwen4GgufSource {
    fn elem_len(&self, key: &str) -> Taken<usize> {
        if Self::is_col_perm(key) {
            return Ok(Some(self.col_perm()?.len() / 4));
        }
        let kf = self.kv.key_facts(&self.set, key)?;
        // U8 槽 = 字节口径（形状 `[rows, row_bytes]`，见设计 §6.5.2）
        Ok(Some(if kf.native {
            kf.rows * kf.inner
        } else {
            kf.rows * kf.row_bytes
        }))
    }

    fn elem_shape(&self, key: &str) -> Taken<Vec<usize>> {
        if Self::is_col_perm(key) {
            return Ok(Some(vec![self.col_perm()?.len() / 4]));
        }
        let kf = self.kv.key_facts(&self.set, key)?;
        Ok(Some(if kf.native {
            vec![kf.rows, kf.inner]
        } else {
            vec![kf.rows, kf.row_bytes]
        }))
    }

    fn native_dtype(&self, key: &str) -> Taken<Dtype> {
        if Self::is_col_perm(key) {
            return Ok(Some(Dtype::U32));
        }
        let kf = self.kv.key_facts(&self.set, key)?;
        Ok(Some(if kf.native {
            kf.ty.native_dtype().unwrap_or(Dtype::F32)
        } else {
            Dtype::U8
        }))
    }

    /// **原始字节通道**（原生型：BF16/F32 直上卡，转换交给设备 cast 核）。
    ///
    /// 只服务"字节原样"的键：值变换键（`ssm_a` 的 `ln(-x)`）返回 `Ok(None)`，
    /// 由元素通道（[`Self::convert_chunk_into_bytes`]）承担。
    fn copy_native_into(
        &self,
        key: &str,
        offset_elems: usize,
        len: usize,
        dst: &mut [u8],
    ) -> Taken<()> {
        if key.ends_with(".ssm_a") || key.ends_with(".A_log") {
            return Ok(None);
        }
        let kf = self.kv.key_facts(&self.set, key)?;
        let Some(native) = kf.ty.native_dtype() else {
            return Ok(None); // 块量化：走 U8 字节通道
        };
        let esz = native.size_bytes();
        let w = self.window(key)?;
        let bytes = w.as_slice();
        let (Some(off), Some(n)) = (offset_elems.checked_mul(esz), len.checked_mul(esz)) else {
            return Err(ModelError::Msg(format!(
                "qwen4-gguf: {key} 字节区间溢出（off {offset_elems} × {esz}, len {len}）"
            )));
        };
        let Some(end) = off.checked_add(n) else {
            return Err(ModelError::Msg(format!(
                "qwen4-gguf: {key} 字节区间溢出（{off}+{n}）"
            )));
        };
        if dst.len() < n {
            return Err(ModelError::Msg(format!(
                "qwen4-gguf: {key} 目标缓冲 {}B < 需 {n}B",
                dst.len()
            )));
        }
        if end > bytes.len() {
            return Err(ModelError::Msg(format!(
                "qwen4-gguf: {key} 字节区间越界（{off}+{n} > {}）",
                bytes.len()
            )));
        }
        dst[..n].copy_from_slice(&bytes[off..end]);
        Ok(Some(()))
    }

    fn take(&self, key: &str) -> Taken<Vec<f32>> {
        if Self::is_col_perm(key) {
            return Err(ModelError::Msg(
                "qwen4-gguf: `ssm_out_perm` 是 U32 表，只走字节通道".into(),
            ));
        }
        let kf = self.kv.key_facts(&self.set, key)?;
        let bytes = self.window(key)?;
        let bytes = bytes.as_slice();
        let mut v = if kf.native {
            // 原生型：按 F32/F16/BF16 解
            match kf.ty.native_dtype() {
                Some(Dtype::F32) => bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
                Some(Dtype::F16) => bytes
                    .chunks_exact(2)
                    .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                    .collect(),
                Some(Dtype::BF16) => bytes
                    .chunks_exact(2)
                    .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32())
                    .collect(),
                _ => {
                    return Err(ModelError::Msg(format!(
                        "qwen4-gguf: {key} 原生型 {:?} 不支持",
                        kf.ty
                    )))
                }
            }
        } else {
            dequant_all(kf.ty, &bytes, kf.rows, kf.inner)?
        };
        // **HC norm 的 +1 还原**（2026-12-13 点火实案）：GGUF 转换器把
        // `hc_{attn,ffn}_norm` / `output_hc_norm` 烘焙成 HF 值 **+1**
        // （HF 侧语义是 `×(1+w)`），而 owl 的 HC 核（`HcNormConcat` /
        // `rmsnorm(..., add_one=true)`）本来就做 `×(1+w)` ⇒ 原样装载等于
        // `×(2+w)`，整个 HC 流被错缩放（实测 = 全文乱码）。
        //
        // 解法 = **源侧还原成 HF 值**（与 `ssm_a` 的值变换同族）：模型侧保持
        // HF 语义，`SourceFacts::norm_baked_plus_one` 也因此传 false。
        //
        // **2026-12-13 扩表**（与 HF 逐张量对拍定谳）：`attn_{q,k}_norm` 与
        // `indexer.{q,k}_norm` 同样被烘焙 +1（对拍：不减 1 时 cos 0.63–0.98）。
        // `ssm_norm`（linear_attn.norm）**不烘焙**（cos=1.000 原样）。
        let minus_one = key.contains(".hc_norm")
            // **MTP 输入面两个 RMS**（2026-12-13 W20 定谳）：`nextn.hnorm` /
            // `nextn.enorm` 同样被转换器烘焙 +1（逐张量对拍：got[0]=0.8882 vs
            // HF −0.1118 ⇒ got = 1 + HF）。模型侧 `MtpFront` 走
            // `rmsnorm(..., w_off=true)` = ×(1+w) ⇒ 不还原 = γ 变 **2+w**，
            // 草稿输入整体偏 ⇒ AL 只剩 0.4（端到端只是"草稿不太准"，极难归因）。
            || kf.phys.ends_with("nextn.hnorm.weight")
            || kf.phys.ends_with("nextn.enorm.weight")
            || kf.phys.ends_with("attn_q_norm.weight")
            || kf.phys.ends_with("attn_k_norm.weight")
            || kf.phys.ends_with("indexer.q_norm.weight")
            || kf.phys.ends_with("indexer.k_norm.weight")
            // PLE 三个 norm 同样 +1（对拍拟合：want = got − 1，a=1.0000）
            || kf.phys.ends_with("ple_norm_conv.weight")
            || kf.phys.ends_with("ple_norm_key.weight")
            || kf.phys.ends_with("ple_norm_query.weight");
        if minus_one {
            for x in v.iter_mut() {
                *x -= 1.0;
            }
        }
        // ---- 值/序变换（GGUF 转换器烘焙的东西在此**还原成 HF 语义**）----
        //
        // 三类 1-D/低秩件在文件里是 **v-head 重排序**（与 `attn_qkv_gate` 的
        // v/z 段同一张表 `vhead_perm`），而 owl 的 GDN 按 HF grouped 序取用：
        // ① `ssm_a`：存 `-exp(A_log)` ⇒ 先 `ln(-x)`，再逐头还原序；
        // ② `ssm_dt.bias`：逐头还原序；
        // ③ `ssm_conv1d`：`[kernel, q|k|v]`，**v 段（通道轴）**逐头还原序。
        // 漏一档 = 该件静默错值（点火首跑：三档全漏 ⇒ 全文乱码）。
        let kv = &self.kv;
        let (nk, nv, hd) = (
            kv.ssm_group_count,
            kv.ssm_time_step_rank,
            kv.ssm_state_size,
        );
        let phys = kf.phys.as_str();
        if phys == "blk" || phys.ends_with("ssm_a") {
            // ① ssm_a：ln(-x) 后还原序（表长 nv，hd=1）
            let perm = crate::formats::qwen4_gguf::vhead_perm(nk, nv, 1);
            v = v
                .into_iter()
                .map(|x| ssm_a_to_log(x).map_err(ModelError::Msg))
                .collect::<Result<Vec<_>, _>>()?;
            v = unpermute_1d(&v, &perm, "ssm_a")?;
        } else if phys.ends_with("ssm_dt.bias") || phys.ends_with("ssm_dt") {
            // ② dt_bias：还原序（表长 nv，hd=1）
            let perm = crate::formats::qwen4_gguf::vhead_perm(nk, nv, 1);
            v = unpermute_1d(&v, &perm, "ssm_dt")?;
        } else if phys.ends_with("ssm_conv1d.weight") {
            // ③ conv1d：GGML `[kern, channels]` 展平后**恰好** = owl 的
            // `[channels, kern]`（行主序）⇒ 只差 v 段（通道轴）的逐头还原序。
            // 通道块 = `hd × kern` 个元素（一个 v-head 的全部 kernel 系数）。
            let kern = kf.inner;
            let conv_dim = kf.rows;
            let key_dim = nk * hd;
            let want = 2 * key_dim + nv * hd;
            if conv_dim != want || v.len() != conv_dim * kern {
                return Err(ModelError::Msg(format!(
                    "qwen4-gguf: conv1d 形状 {conv_dim}×{kern} ≠ 期望 {want}×kern",
                )));
            }
            // 表按**头**取（hd=1 ⇒ 长度 nv）；搬的粒度 = 一个头的全部 kernel 系数
            let perm = crate::formats::qwen4_gguf::vhead_perm(nk, nv, 1);
            let v0 = 2 * key_dim;
            let blk = hd * kern;
            let mut out = v.clone();
            for (g, &h) in perm.iter().enumerate() {
                let src = (v0 + g as usize * hd) * kern;
                let dst = (v0 + h as usize * hd) * kern;
                out[dst..dst + blk].copy_from_slice(&v[src..src + blk]);
            }
            v = out;
        }
        Ok(Some(v))
    }

    /// **原始字节视图（零拷贝）**：只服务"字节原样"的键（普通 / 段）；
    /// 合并键与需行置换的键返回 `Ok(None)`（那两档要走 [`Self::window`] 物化）。
    ///
    /// 消费者 = 专家 bank 的零拷贝播种（`engine::mem::expert_pool::seed_direct`）
    /// 与 H2D 直发路径。
    fn raw_slice(&self, key: &str) -> Taken<&[u8]> {
        if key.contains("indexer.index_qk_proj") {
            return Ok(None);
        }
        let kf = self.kv.key_facts(&self.set, key)?;
        if kf.perm.is_some() {
            return Ok(None);
        }
        let raw = self
            .set
            .tensor_bytes(&kf.phys)
            .ok_or_else(|| ModelError::Msg(format!("qwen4-gguf: 缺字节 {}", kf.phys)))?;
        let begin = kf.start * kf.row_bytes;
        let end = begin + kf.rows * kf.row_bytes;
        match raw.get(begin..end) {
            Some(s) => Ok(Some(s)),
            None => Err(ModelError::Msg(format!(
                "qwen4-gguf: {} 行窗越界（行 {}..{} × {}B > {}B）",
                kf.phys,
                kf.start,
                kf.start + kf.rows,
                kf.row_bytes,
                raw.len()
            ))),
        }
    }

    /// **单专家整块**（专家 bank 的播种口）：`key` 的层/投影 + 专家号 ⇒
    /// 3D 张量里一段连续整块（GGML 专家是最外维，已验连续性）。
    fn raw_slice_at(&self, key: &str, expert: usize) -> Taken<&[u8]> {
        let g = self
            .kv
            .gguf_name_of(key)
            .ok_or_else(|| ModelError::Msg(format!("Qwen4 GGUF: 未映射的键 {key}")))?;
        if g.expert.is_none() {
            return Ok(None); // 非专家键：本口不适用
        }
        let proj = g
            .name
            .rsplit_once("ffn_")
            .and_then(|(_, rest)| rest.strip_suffix("_exps"))
            .ok_or_else(|| {
                ModelError::Msg(format!("Qwen4 GGUF: 专家键名不像 ffn_*_exps: {}", g.name))
            })?;
        let (slice, _) = self.kv.expert_slice(&self.set, g.layer, proj, expert)?;
        Ok(Some(slice))
    }

    fn convert_chunk_into_bytes(
        &self,
        key: &str,
        offset_elems: usize,
        len: usize,
        dst: &mut [u8],
        dtype: Dtype,
    ) -> Taken<()> {
        if Self::is_col_perm(key) {
            // 列序表：U32 元素口径 → 原始字节直拷
            let perm = self.col_perm()?;
            let (off, n) = (offset_elems * 4, len * 4);
            let end = off + n;
            if dtype != Dtype::U32 || dst.len() < n || end > perm.len() {
                return Err(ModelError::Msg(format!(
                    "qwen4-gguf: {key} 列序表取数违约（dtype {dtype:?}, off {off} len {n}, \
                     表 {}B, dst {}B）",
                    perm.len(),
                    dst.len()
                )));
            }
            dst[..n].copy_from_slice(&perm[off..end]);
            return Ok(Some(()));
        }
        if dtype != Dtype::U8 {
            // 元素槽（embed/lm_head 的强制解量化路）：整取后按元素区间切成目标 dtype
            let Some(v) = self.take(key)? else {
                return Ok(None);
            };
            let Some(win) = v.get(offset_elems..offset_elems + len) else {
                return Ok(None);
            };
            let out = match dtype {
                Dtype::F16 => {
                    let mut b = vec![0u8; len * 2];
                    for (i, x) in win.iter().enumerate() {
                        b[i * 2..i * 2 + 2]
                            .copy_from_slice(&half::f16::from_f32(*x).to_le_bytes());
                    }
                    b
                }
                Dtype::BF16 => {
                    let mut b = vec![0u8; len * 2];
                    for (i, x) in win.iter().enumerate() {
                        b[i * 2..i * 2 + 2]
                            .copy_from_slice(&half::bf16::from_f32(*x).to_le_bytes());
                    }
                    b
                }
                Dtype::F32 => win.iter().flat_map(|x| x.to_le_bytes()).collect(),
                _ => {
                    return Err(ModelError::Msg(format!(
                        "qwen4-gguf: {key} 不支持的交付 dtype {dtype:?}"
                    )))
                }
            };
            if dst.len() < out.len() {
                return Err(ModelError::Msg(format!(
                    "qwen4-gguf: {key} 目标缓冲 {}B < 需 {}B",
                    dst.len(),
                    out.len()
                )));
            }
            dst[..out.len()].copy_from_slice(&out);
            return Ok(Some(()));
        }
        let bytes = self.window(key)?;
        let bytes = bytes.as_slice();
        // U8 槽：offset/len 是**字节**口径（见设计 §6.5.2）
        let (off, n) = (offset_elems, len);
        if off + n > bytes.len() {
            return Err(ModelError::Msg(format!(
                "qwen4-gguf: {key} 字节区间越界（{off}+{n} > {}）",
                bytes.len()
            )));
        }
        if dst.len() < n {
            return Err(ModelError::Msg(format!(
                "qwen4-gguf: {key} 目标缓冲 {}B < 需 {n}B",
                dst.len()
            )));
        }
        dst[..n].copy_from_slice(&bytes[off..off + n]);
        Ok(Some(()))
    }
}

// 供未来 M3（`index_qk_proj` 合并键 / `eh_proj` 拆半）复用的两个原语再导出
#[allow(dead_code)]
pub(crate) fn join_qk(a: &[u8], b: &[u8], row_bytes: usize) -> Vec<u8> {
    join_rows_bytes(a, b, row_bytes)
}

#[allow(dead_code)]
pub(crate) fn perm_table(kv: &Qwen4GgufKv) -> Vec<u8> {
    col_perm_bytes(kv)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::module::WeightSource;

    fn first_shard() -> Option<std::path::PathBuf> {
        let dir = std::env::var("OWL_QWEN4_GGUF_DIR").ok()?;
        std::fs::read_dir(&dir)
            .ok()?
            .flatten()
            .map(|e| e.path())
            .find(|p| p.to_string_lossy().contains("-00001-of-"))
    }

    #[test]
    fn real_gguf_source_shapes_and_bytes() {
        let Some(first) = first_shard() else {
            return; // 未设 = 跳过
        };
        let src = Qwen4GgufSource::open(&first).expect("open source");

        // 普通量化键：U8 槽 + [rows, row_bytes] 形状
        let k = "model.language_model.layers.0.linear_attn.out_proj.weight";
        assert_eq!(src.native_dtype(k).unwrap(), Some(Dtype::U8));
        let shape = src.elem_shape(k).unwrap().expect("shape");
        assert_eq!(shape.len(), 2);
        assert_eq!(shape[0], 2048, "ssm_out 行数");
        // U8 槽第二维 = 行字节数（块口径），不是 inner
        let kf0 = src.kv().key_facts(src.set(), k).unwrap();
        assert_eq!(shape[1], kf0.row_bytes);
        let total: usize = shape.iter().product();
        assert_eq!(src.elem_len(k).unwrap(), Some(total));

        // U8 槽按**字节**取：整段字节数 == elem_len（U8）
        let mut buf = vec![0u8; total];
        src.convert_chunk_into_bytes(k, 0, total, &mut buf, Dtype::U8)
            .unwrap()
            .expect("bytes");
        // 前 16 字节应与文件里该张量的前 16 字节一致（零拷贝切片）
        let kf = src.kv().key_facts(src.set(), k).unwrap();
        let raw = src.set().tensor_bytes(&kf.phys).unwrap();
        assert_eq!(&buf[..16], &raw[..16]);

        // 需要行置换的段键：整段物化后按字节服务（长度不变）
        let z = "model.language_model.layers.0.linear_attn.in_proj_z.weight";
        let zs = src.elem_shape(z).unwrap().expect("z shape");
        let zn: usize = zs.iter().product();
        assert_eq!(zs[0], 4096, "z 段行数");
        let mut zbuf = vec![0u8; zn];
        src.convert_chunk_into_bytes(z, 0, zn, &mut zbuf, Dtype::U8)
            .unwrap()
            .expect("z bytes");

        // 原生型：F32 norm 走元素通道
        let n = "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight";
        assert_eq!(src.native_dtype(n).unwrap(), Some(Dtype::F32));
        let vals = src.take(n).unwrap().expect("take norm");
        assert_eq!(vals.len(), 8192);
        assert!(vals.iter().all(|x| x.is_finite()));

        // ssm_a：值变换（GGUF -exp(A_log) → A_log）
        let a = "model.language_model.layers.0.linear_attn.A_log";
        let av = src.take(a).unwrap().expect("take ssm_a");
        assert_eq!(av.len(), 32);
        assert!(av.iter().all(|x| x.is_finite()), "A_log 必须有限");
    }

    /// **GGUF 逻辑值 vs HF 检查点逐张量对拍**（真文件；`OWL_QWEN4_HF_FP8=<FP8 目录>`）。
    ///
    /// 这是"键面/段表/置换/值变换"的**总门**：GGUF 与 FP8 是同一模型的两份产物，
    /// 逐元素余弦必须 ≈1（4bit 量化噪声量级）。任何一类键错位（段首/置换方向/
    /// 烘焙 +1/ln(-x)）都会在对应行**当场红**，不用靠猜端到端输出。
    #[test]
    fn real_gguf_matches_hf_checkpoint_per_tensor() {
        let Some(first) = first_shard() else {
            return;
        };
        let Some(hf) = std::env::var_os("OWL_QWEN4_HF_FP8").map(std::path::PathBuf::from) else {
            return; // 未设 = 跳过
        };
        let src = Qwen4GgufSource::open(&first).expect("open source");
        // (模型键, 允许的余弦下限) —— 4bit 档 0.98；Q8_0/原生 0.999
        let cases: &[(&str, f64)] = &[
            ("model.language_model.layers.0.attn_hyper_connection.hc_norm.weight", 0.999),
            ("model.language_model.layers.0.mlp_hyper_connection.hc_norm.weight", 0.999),
            ("model.language_model.layers.0.linear_attn.A_log", 0.999),
            ("model.language_model.layers.0.linear_attn.dt_bias", 0.999),
            ("model.language_model.layers.0.linear_attn.conv1d.weight", 0.98),
            ("model.language_model.layers.0.linear_attn.out_proj.weight", 0.999),
            ("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", 0.98),
            ("model.language_model.layers.0.linear_attn.in_proj_z.weight", 0.98),
            ("model.language_model.layers.0.linear_attn.in_proj_a.weight", 0.999),
            ("model.language_model.layers.0.linear_attn.in_proj_b.weight", 0.999),
            ("model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight", 0.98),
            ("model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight", 0.98),
            ("model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight", 0.98),
            // 4bit 专家（IQ4_XS gate/up、Q4_K down）实测 cos 0.946–0.963、
            // relRMS 0.29–0.33（vs FP8 参考）—— 两种 4bit 格式同量级，是量化噪声
            // 而非错映射（错映射会像早先的逆置换那样 <0.2）。
            ("model.language_model.layers.0.mlp.experts.0.gate_proj.weight", 0.94),
            ("model.language_model.layers.0.mlp.experts.0.down_proj.weight", 0.94),
            ("model.language_model.layers.0.mlp.experts.1.gate_proj.weight", 0.94),
            ("model.language_model.layers.0.mlp.experts.5.down_proj.weight", 0.94),
            ("model.language_model.layers.0.mlp.shared_expert.up_proj.weight", 0.999),
            ("model.language_model.layers.3.self_attn.q_proj.weight", 0.999),
            ("model.language_model.layers.3.self_attn.v_proj.weight", 0.999),
            ("model.language_model.layers.3.self_attn.o_proj.weight", 0.999),
            // **合并键**（owl = q ⊕ k 行拼接；HF 侧就是一条 `index_qk_proj`）
            ("model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight", 0.999),
            ("model.language_model.layers.3.self_attn.indexer.q_layernorm.weight", 0.999),
            ("model.language_model.layers.3.self_attn.indexer.k_layernorm.weight", 0.999),
            ("model.language_model.layers.3.self_attn.q_norm.weight", 0.999),
            ("model.language_model.layers.3.self_attn.k_norm.weight", 0.999),
            ("model.language_model.layers.0.linear_attn.norm.weight", 0.999),
            ("model.language_model.layers.1.ple.norm_key.weight", 0.999),
            ("model.language_model.layers.1.ple.norm_query.weight", 0.999),
            ("model.language_model.layers.1.ple.norm_conv.weight", 0.999),
            ("model.language_model.layers.1.ple.key_proj.weight", 0.98),
            ("model.language_model.layers.1.ple.value_proj.weight", 0.98),
            ("model.language_model.layers.1.ple.conv1d.weight", 0.98),
            ("model.language_model.layers.3.attn_hyper_connection.hc_norm.weight", 0.999),
            // 路由件（tiny，但错一位就选错专家）
            ("model.language_model.layers.0.mlp.gate.weight", 0.999),
            ("model.language_model.layers.0.mlp.shared_expert_gate.weight", 0.999),
            // 模块级最终 HC（每 token 一次，错了全盘皆错）
            ("model.language_model.hyper_connection_mixer.hc_norm.weight", 0.999),
            ("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", 0.98),
            ("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", 0.98),
            ("model.language_model.embed_tokens.weight", 0.98),
            ("lm_head.weight", 0.999),
        ];
        let mut bad = Vec::new();
        // **MTP 头（blk.{trunk}.nextn.*）**：GGUF 名字与 HF 名字**不同族**
        // （HF = `mtp.pre_fc_norm_hidden` / `mtp.fc_hidden` / `mtp.layers.0.*`），
        // 所以单独走一张 (owl 键, HF 键, cos 下限) 表。这四件是草稿分布的
        // 直接乘数：norm 少减一个 1 / eh_proj 半拆错 ⇒ 草稿整体偏，而端到端
        // 只是"AL 低"，极难归因（2026-12-13 W20 就是这么悬着的）。
        let mtp_cases: &[(&str, &str, f64)] = &[
            ("mtp.nextn.hnorm", "mtp.pre_fc_norm_hidden.weight", 0.999),
            ("mtp.nextn.enorm", "mtp.pre_fc_norm_embedding.weight", 0.999),
            (
                "mtp.hyper_connection_mixer.hc_norm",
                "mtp.hyper_connection_mixer.hc_norm.weight",
                0.999,
            ),
            (
                "mtp.layers.0.attn_hyper_connection.hc_norm",
                "mtp.layers.0.attn_hyper_connection.hc_norm.weight",
                0.999,
            ),
            (
                "mtp.layers.0.mlp_hyper_connection.hc_norm",
                "mtp.layers.0.mlp_hyper_connection.hc_norm.weight",
                0.999,
            ),
            (
                "mtp.layers.0.self_attn.q_norm",
                "mtp.layers.0.self_attn.q_norm.weight",
                0.999,
            ),
            (
                "mtp.layers.0.self_attn.indexer.q_layernorm",
                "mtp.layers.0.self_attn.indexer.q_layernorm.weight",
                0.999,
            ),
            ("mtp.layers.0.mlp.gate", "mtp.layers.0.mlp.gate.weight", 0.999),
            (
                "mtp.layers.0.mlp.shared_expert_gate",
                "mtp.layers.0.mlp.shared_expert_gate.weight",
                0.999,
            ),
        ];
        for (key, hf_key, min_cos) in mtp_cases {
            let Some((want, _)) = fp8_read(&hf, hf_key) else {
                eprintln!("[cos] {hf_key}: HF 侧缺失 ⇒ 跳过");
                continue;
            };
            let got = match src.take(key) {
                Ok(Some(v)) => v,
                other => {
                    eprintln!("[cos] {key}: 源取数 {other:?} ⇒ 跳过（键面另行门）");
                    continue;
                }
            };
            if got.len() != want.len() {
                bad.push(format!(
                    "{key}: 元素数 {} ≠ HF {}",
                    got.len(),
                    want.len()
                ));
                continue;
            }
            let dot: f64 = got
                .iter()
                .zip(&want)
                .map(|(a, b)| *a as f64 * *b as f64)
                .sum();
            let na: f64 = got.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
            let nb: f64 = want.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
            let cos = if na > 0.0 && nb > 0.0 { dot / (na * nb) } else { 1.0 };
            let mean = |v: &[f32]| v.iter().map(|x| *x as f64).sum::<f64>() / v.len() as f64;
            eprintln!(
                "[cos-mtp] {key}: cos={cos:.6}（HF {hf_key}）got[0..4]={:?} mean={:.4} | want[0..4]={:?} mean={:.4}",
                &got[..4.min(got.len())],
                mean(&got),
                &want[..4.min(want.len())],
                mean(&want)
            );
            if cos < *min_cos {
                bad.push(format!("{key}: cos {cos:.6} < {min_cos}"));
            }
        }
        for (key, min_cos) in cases {
            let Some((want, wshape)) = fp8_read(&hf, key) else {
                eprintln!("[cos] {key}: HF 侧缺失 ⇒ 跳过");
                continue;
            };
            let mut got = match src.take(key) {
                Ok(Some(v)) => v,
                other => panic!("[cos] {key}: 源取数失败 {other:?}"),
            };
            // `ssm_out` 的**内维**列序在源侧保持 tiled（置换在激活侧做）⇒
            // 对拍前先按 v-head 表把列还原，否则比的是"错位后的张量"。
            if key.ends_with("linear_attn.out_proj.weight") {
                let kv = src.kv();
                let (nk, nv, hd) = (
                    kv.ssm_group_count,
                    kv.ssm_time_step_rank,
                    kv.ssm_state_size,
                );
                let perm = crate::formats::qwen4_gguf::vhead_perm(nk, nv, hd);
                let cols = nv * hd;
                let rows = got.len() / cols;
                let mut out = got.clone();
                for r in 0..rows {
                    let base = r * cols;
                    for (g, &h) in perm.iter().enumerate() {
                        out[base + h as usize] = got[base + g];
                    }
                }
                got = out;
            }
            assert_eq!(
                got.len(),
                want.len(),
                "[cos] {key}: 元素数 {} ≠ HF {}（shape {wshape:?}）",
                got.len(),
                want.len()
            );
            let (cos, rel) = cos_rel(&got, &want);
            eprintln!(
                "[cos] {key}: cos={cos:.6} relRMS={rel:.4e}（HF shape {wshape:?}）"
            );
            if cos < *min_cos {
                // 诊断：给出两边的统计与最佳仿射拟合 want ≈ a·got + b
                let (n, mg, mw) = (
                    got.len() as f64,
                    got.iter().map(|x| *x as f64).sum::<f64>() / got.len() as f64,
                    want.iter().map(|x| *x as f64).sum::<f64>() / want.len() as f64,
                );
                let (mut sxy, mut sxx) = (0f64, 0f64);
                for (g, w) in got.iter().zip(&want) {
                    let (g, w) = (*g as f64, *w as f64);
                    sxy += (g - mg) * (w - mw);
                    sxx += (g - mg) * (g - mg);
                }
                let a = sxy / sxx.max(1e-30);
                let b = mw - a * mg;
                eprintln!(
                    "      [fit] want ≈ {a:.4}·got + {b:.4}（mean got {mg:.4} / want {mw:.4}; n={n}）\
                     \n      [head] got {:?}\n             want {:?}",
                    &got[..6.min(got.len())],
                    &want[..6.min(want.len())]
                );
            }
            if cos < *min_cos {
                bad.push(format!("{key}: cos {cos:.6} < {min_cos}"));
            }
        }
        assert!(bad.is_empty(), "逐张量对拍失败:\n{}", bad.join("\n"));
    }

    /// 余弦 + 归一化 RMS 误差
    fn cos_rel(a: &[f32], b: &[f32]) -> (f64, f64) {
        let (mut ab, mut aa, mut bb, mut d2) = (0f64, 0f64, 0f64, 0f64);
        for (x, y) in a.iter().zip(b) {
            let (x, y) = (*x as f64, *y as f64);
            ab += x * y;
            aa += x * x;
            bb += y * y;
            d2 += (x - y) * (x - y);
        }
        let cos = ab / (aa.sqrt() * bb.sqrt()).max(1e-30);
        (cos, (d2 / bb.max(1e-30)).sqrt())
    }

    /// 从 HF 检查点读一张量的逻辑 f32（FP8 解 e4m3 再乘 per-tensor scale）。
    fn fp8_read(dir: &std::path::Path, key: &str) -> Option<(Vec<f32>, Vec<usize>)> {
        use safetensors::Dtype as SD;
        let (maps, raw) = crate::formats::mmap::open_raw_index(dir).ok()?;
        let e = raw.get(key)?;
        let bytes = maps[e.map_ix].bytes(e.start, e.nbytes);
        let mut v: Vec<f32> = match e.dtype {
            SD::F8_E4M3 => bytes
                .iter()
                .map(|b| crate::ple::fp8::e4m3_to_f32(*b))
                .collect(),
            SD::BF16 => bytes
                .chunks_exact(2)
                .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect(),
            SD::F16 => bytes
                .chunks_exact(2)
                .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect(),
            SD::F32 => bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            other => {
                eprintln!("[cos] {key}: HF dtype {other:?} 未接（跳过）");
                return None;
            }
        };
        if e.dtype == SD::F8_E4M3 {
            // per-tensor scale（Qwen4 FP8 档：`weight_scale_inv`；兼容 `weight_scale`）
            let skey = [format!("{key}_scale_inv"), format!("{key}_scale")]
                .into_iter()
                .find(|k| raw.contains_key(k))?;
            let se = &raw[&skey];
            let sb = maps[se.map_ix].bytes(se.start, se.nbytes);
            let scale = match se.dtype {
                SD::BF16 => half::bf16::from_le_bytes([sb[0], sb[1]]).to_f32(),
                SD::F32 => f32::from_le_bytes([sb[0], sb[1], sb[2], sb[3]]),
                other => {
                    eprintln!("[cos] {skey}: scale dtype {other:?} 未接");
                    return None;
                }
            };
            for x in v.iter_mut() {
                *x *= scale;
            }
        }
        Some((v, e.shape.clone()))
    }

    /// **专家切片 + 原始字节视图**（真文件）：64 个专家的块必须**首尾相接**
    /// 且与整张 3D 张量字节逐段相同（bank 播种的零拷贝前提）。
    #[test]
    fn real_gguf_expert_slices_are_contiguous_and_exact() {
        let Some(first) = first_shard() else {
            return;
        };
        let src = Qwen4GgufSource::open(&first).expect("open source");
        let kv = src.kv();
        for proj in ["gate", "up", "down"] {
            let ef = kv.expert_facts(src.set(), 0, proj).expect("专家事实");
            let key = format!(
                "model.language_model.layers.0.mlp.experts.0.{proj}_proj.weight"
            );
            let mut at = 0usize;
            for e in [0usize, 1, 2, 63, 127, 255] {
                let slice = WeightSource::raw_slice_at(&src, &key, e)
                    .expect("切片")
                    .expect("专家键必须有切片");
                assert_eq!(slice.len(), ef.expert_bytes, "{proj} 专家 {e} 字节数");
                // 与本层 3D 张量的第 e 段逐字节相同
                let all = src.set().tensor_bytes(&ef.phys).expect("整张");
                assert_eq!(slice, &all[e * ef.expert_bytes..(e + 1) * ef.expert_bytes]);
                at = e;
            }
            let _ = at;
            // 非专家键 ⇒ 本口不适用（响亮地 None，交给通用路）
            let not_expert = "model.language_model.layers.0.linear_attn.out_proj.weight";
            assert!(WeightSource::raw_slice_at(&src, not_expert, 0)
                .expect("非专家键")
                .is_none());
        }
        // 普通键的 raw_slice = 零拷贝段（与 convert 通道逐字节同）
        let k = "model.language_model.layers.0.linear_attn.out_proj.weight";
        let raw = src
            .raw_slice(k)
            .expect("raw_slice")
            .expect("普通键应零拷贝");
        let kf = kv.key_facts(src.set(), k).expect("facts");
        assert_eq!(raw.len(), kf.rows * kf.row_bytes);
        let mut buf = vec![0u8; raw.len()];
        src.convert_chunk_into_bytes(k, 0, raw.len(), &mut buf, Dtype::U8)
            .expect("bytes")
            .expect("bytes");
        assert_eq!(raw, buf.as_slice(), "raw_slice 与字节通道必须逐字节相同");
        // 需置换的段键 ⇒ None（消费方必须走 window 物化）
        let z = "model.language_model.layers.0.linear_attn.in_proj_z.weight";
        assert!(src.raw_slice(z).expect("z").is_none(), "置换键不给零拷贝视图");
    }

    /// **置换在字节面**（真文件）：段整段物化后 = 原始行的 v-head 重排；
    /// `in_proj_qkv` 只重排 v 子区间（q|k 原样）—— 分段边界错位会在这里当场红。
    #[test]
    fn real_gguf_row_permutation_is_bytewise() {
        let Some(first) = first_shard() else {
            return;
        };
        let src = Qwen4GgufSource::open(&first).expect("open source");
        let kv = src.kv();
        let perm = crate::formats::qwen4_gguf::vhead_perm(
            kv.ssm_group_count,
            kv.ssm_time_step_rank,
            kv.ssm_state_size,
        );
        assert!(
            perm.iter().enumerate().any(|(g, &h)| g as u32 != h),
            "本档必须是真置换（否则本门无意义）"
        );
        let get = |key: &str| -> (Vec<u8>, usize, usize, String) {
            let kf = kv.key_facts(src.set(), key).expect("facts");
            let n = kf.rows * kf.row_bytes;
            let mut buf = vec![0u8; n];
            src.convert_chunk_into_bytes(key, 0, n, &mut buf, Dtype::U8)
                .expect("bytes")
                .expect("bytes");
            (buf, kf.rows, kf.row_bytes, kf.phys)
        };
        // z 段：Q5_K 整段重排
        let zkey = "model.language_model.layers.0.linear_attn.in_proj_z.weight";
        let (zb, zrows, rb, phys) = get(zkey);
        let raw = src.set().tensor_bytes(&phys).expect("raw");
        let kf = kv.key_facts(src.set(), zkey).expect("facts");
        let seg = &raw[kf.start * rb..(kf.start + zrows) * rb];
        for g in [0usize, 1, 17, 4095] {
            let h = perm[g] as usize;
            // 输出是 HF 序：out[h] = src[g]
            assert_eq!(
                &zb[h * rb..(h + 1) * rb],
                &seg[g * rb..(g + 1) * rb],
                "z 的 HF 行 {h} 应取原始行 {g}"
            );
        }
        // in_proj_qkv：q|k 不置换、v 段置换（段首 = 2·nk·hd）
        let qkey = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight";
        let (qb, qrows, rb2, phys2) = get(qkey);
        assert_eq!(rb2, rb);
        let raw2 = src.set().tensor_bytes(&phys2).expect("raw2");
        assert_eq!(qrows, 8192, "q|k|v 整段");
        assert_eq!(&qb[..rb], &raw2[..rb], "q 首行必须原样");
        let v0 = qrows - kv.ssm_time_step_rank * kv.ssm_state_size; // 4096
        for g in [0usize, 5] {
            let h = perm[g] as usize;
            assert_eq!(
                &qb[(v0 + h) * rb..(v0 + h + 1) * rb],
                &raw2[(v0 + g) * rb..(v0 + g + 1) * rb],
                "v 的 HF 行 {h} 应取原始行 {g}"
            );
        }
    }
}
