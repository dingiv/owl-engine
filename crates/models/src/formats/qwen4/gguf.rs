//! **Qwen4 GGUF 接入**（2026-12-12，分支 `feat/qwen4-gguf`）。
//!
//! 设计：`packages/owl-worktrees/roadmap.local/2026-12-12-Qwen4-GGUF-接入-设计.md`
//!
//! 本模块只做**格式面**的事（零设备、零模型构造）：
//!
//! 1. [`GgufSet`]：**split GGUF**（`-00001-of-00003.gguf`）合并成一个逻辑文件。
//!    事实：每片有独立 KV，tensor info 只描述本片张量、偏移是**片内**的
//!    （设计 §2.2 / R1）。KV 以 `split.no == 0` 那片为准，其余片只做一致性校验。
//! 2. [`Qwen4GgufKv`]：把 GGUF 的 `qwen4exp.*` KV 读成我方几何（设计 §2.3），
//!    并在读的时候执行 §5 的四条不变量（错即响拒，不当"以后再炸"）。
//!
//! 张量名 ↔ 模块的映射表在 [`Qwen4GgufKv::expected_tensors`]（M2 的装载清单门），
//! 与 llama.cpp `src/models/qwen4exp.cpp` 的 `create_merged` 语义一致：
//! **融合名优先、拆分名兜底**。

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::contract::ModelError;
use crate::formats::gguf::reader::{Gguf, TensorInfo};
use crate::formats::gguf::GgmlTy;
use crate::formats::qwen4::{
    LayerKind, Qwen4Cfg, Qwen4GdnCfg, Qwen4MoeCfg, Qwen4QsaCfg, Qwen4TextCfg,
};
use crate::module::QuantPlan;
use crate::ple::config::PleCfg;
use crate::ple::hash::NgramLayout;

// ─────────────────────────────────────────────────────────────────────────────
// split GGUF
// ─────────────────────────────────────────────────────────────────────────────

/// 一片 GGUF（按 `split.no` 排序后的视图）。
pub struct GgufSet {
    /// `shards[0]` = `split.no == 0`（KV 权威片）。
    shards: Vec<Gguf>,
    /// 名字 → (片号, 条目下标)
    by_name: BTreeMap<String, (u16, usize)>,
    /// 各片的 split.no（与 `shards` 同序）
    split_no: Vec<u16>,
}

impl GgufSet {
    /// 从**任意一片**打开整组（自动发现 `-NNNNN-of-MMMMM.gguf` 兄弟片）。
    pub fn open_any(path: &Path) -> Result<Self, ModelError> {
        let files = split_siblings(path)?;
        Self::open_files(&files)
    }

    /// 显式给出各片路径（顺序无关：按 KV `split.no` 或文件名片号排序）。
    ///
    /// **实测事实（2026-12-12，unsloth UD-IQ4_XS）**：split GGUF **只有首片**
    /// 带 `general.architecture` 等全局 KV；后续片只带 `split.*` + 本片张量表。
    /// ⇒ arch 取"第一个有该键的片"，其余片**仅在有时**校验相等；片号/片数用
    /// 文件名兜底（KV 有则交叉校验）。
    pub fn open_files(paths: &[PathBuf]) -> Result<Self, ModelError> {
        if paths.is_empty() {
            return Err(ModelError::Msg("GgufSet: 空文件列表".into()));
        }
        // (片号, 路径, 打开的文件)
        let mut tagged: Vec<(u16, PathBuf, Gguf)> = Vec::with_capacity(paths.len());
        for p in paths {
            let g = Gguf::open(p)?;
            let kv_no = g
                .kv
                .opt_u32("split.no")
                .map_err(|e| ModelError::Msg(format!("GgufSet: {}: split.no: {e}", p.display())))?;
            let no = match kv_no {
                Some(n) => n as u16,
                None => split_index_of_name(p)?,
            };
            tagged.push((no, p.clone(), g));
        }
        tagged.sort_by_key(|(no, _, _)| *no);
        let n = tagged.len() as u16;
        // 片号必须 0..n-1 且不重复
        for (i, (no, p, _)) in tagged.iter().enumerate() {
            if *no != i as u16 {
                return Err(ModelError::Msg(format!(
                    "GgufSet: 片号不连续（位置 {i} 得 {no}，文件 {}）——缺片或重名",
                    p.display()
                )));
            }
        }
        // KV 里的 split.count（有则必须等于实际片数）
        for (no, p, g) in &tagged {
            if let Some(c) =
                g.kv.opt_u32("split.count")
                    .map_err(|e| ModelError::Msg(format!("GgufSet: split.count: {e}")))?
            {
                if c as u16 != n {
                    return Err(ModelError::Msg(format!(
                        "GgufSet: 片 {no} 的 split.count={c} ≠ 实际 {} 片（{}）",
                        n,
                        p.display()
                    )));
                }
            }
        }
        // 架构：取第一个带 general.architecture 的片，其余"有则须相等"
        let mut arch: Option<String> = None;
        for (_, p, g) in &tagged {
            match g.arch() {
                Ok(a) => match &arch {
                    None => arch = Some(a.to_string()),
                    Some(w) if w == a => {}
                    Some(w) => {
                        return Err(ModelError::Msg(format!(
                            "GgufSet: 架构不一致（{w} vs {a}，{}）",
                            p.display()
                        )))
                    }
                },
                Err(_) => continue, // 后续片允许缺 arch
            }
        }
        let arch = arch
            .ok_or_else(|| ModelError::Msg("GgufSet: 所有分片都缺 general.architecture".into()))?;
        if arch != "qwen4exp" {
            return Err(ModelError::Msg(format!(
                "GgufSet: 架构 {arch}（本模块只接 qwen4exp）"
            )));
        }
        let mut by_name = BTreeMap::new();
        for (idx, (no, _, g)) in tagged.iter().enumerate() {
            for (ix, t) in g.tensors.iter().enumerate() {
                if let Some((prev_no, _)) = by_name.insert(t.name.clone(), (idx as u16, ix)) {
                    return Err(ModelError::Msg(format!(
                        "GgufSet: 张量 {} 同时出现在片 {prev_no} 与 {no}",
                        t.name
                    )));
                }
            }
        }
        Ok(Self {
            split_no: tagged.iter().map(|(n, _, _)| *n).collect(),
            shards: tagged.into_iter().map(|(_, _, g)| g).collect(),
            by_name,
        })
    }

    /// KV（权威片 = `split.no == 0`）。
    pub fn kv(&self) -> &crate::formats::gguf::KvTable {
        &self.shards[0].kv
    }

    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    pub fn shard(&self, i: usize) -> &Gguf {
        &self.shards[i]
    }

    /// 名字 → `(片号, 条目)`。
    pub fn tensor(&self, name: &str) -> Option<(u16, &TensorInfo)> {
        let (no, ix) = *self.by_name.get(name)?;
        Some((no, &self.shards[no as usize].tensors[ix]))
    }

    /// 张量字节（跨片自动解引用到正确的 mmap 切片）。
    pub fn tensor_bytes(&self, name: &str) -> Option<&[u8]> {
        let (no, ix) = *self.by_name.get(name)?;
        Some(self.shards[no as usize].bytes(ix))
    }

    /// **按名提示内核预读**（`WILLNEED`；零 CPU 拷贝）。名字不存在 ⇒ 静默跳过
    /// （预取是提示，不是校验 —— 校验由 `key_facts` 在装载时响亮拒）。
    pub fn willneed(&self, name: &str) {
        if let Some((no, ix)) = self.by_name.get(name) {
            self.shards[*no as usize].willneed(*ix);
        }
    }

    /// **按名丢弃页缓存**（`MADV_DONTNEED`；配"匿名常驻副本"用）。
    pub fn dontneed(&self, name: &str) {
        if let Some((no, ix)) = self.by_name.get(name) {
            self.shards[*no as usize].dontneed(*ix);
        }
    }

    /// 按名的**文件区间**（片号、文件偏移、字节数）：预取按片并行时用。
    pub fn tensor_span3(&self, name: &str) -> Option<(usize, usize, usize)> {
        let (no, ix) = self.by_name.get(name)?;
        let g = &self.shards[*no as usize];
        let t = &g.tensors[*ix];
        Some((
            *no as usize,
            (g.data_offset + t.offset) as usize,
            t.nbytes as usize,
        ))
    }

    /// 按 (片, 区间) 同步预读（多线程并行时由调用方分片）。
    pub fn readahead_at(&self, shard: usize, off: usize, len: usize) {
        if let Some(g) = self.shards.get(shard) {
            g.readahead_range(off, len);
        }
    }

    /// 按 (片, 区间) 的 resident 页占比（与 `readahead_at` 同坐标）。
    pub fn resident_ratio_at(&self, shard: usize, off: usize, len: usize) -> f32 {
        match self.shards.get(shard) {
            Some(g) => g.resident_ratio_range(off, len),
            None => 0.0,
        }
    }

    /// **按名 `pread` 进缓冲**（整张量；装载期大块用）。
    pub fn read_into_at(
        &self,
        shard: usize,
        off: usize,
        len: usize,
        dst: &mut [u8],
    ) -> std::io::Result<()> {
        match self.shards.get(shard) {
            Some(g) => g.read_into_range(off, len, dst),
            None => Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "gguf: 片号越界",
            )),
        }
    }

    /// 按名**同步预读**（`pread` 填页缓存；~0.55 GB/s/流冷盘，可多线程并行）。
    /// 名字不存在 ⇒ 静默跳过（预取是提示）。
    pub fn readahead(&self, name: &str) {
        if let Some((no, ix)) = self.by_name.get(name) {
            let _ = self.shards[*no as usize].readahead(*ix);
        }
    }

    /// 张量字节数（预取账用；缺名 ⇒ None）。
    pub fn tensor_span(&self, name: &str) -> Option<usize> {
        let (no, ix) = self.by_name.get(name)?;
        Some(self.shards[*no as usize].tensors[*ix].nbytes as usize)
    }

    /// 按名的 resident 占比（warm ⇒ 1.0；缺名按 0）。
    pub fn resident_ratio(&self, name: &str) -> f32 {
        match self.by_name.get(name) {
            Some((no, ix)) => self.shards[*no as usize].resident_ratio(*ix),
            None => 0.0,
        }
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.by_name.keys().map(|s| s.as_str())
    }

    pub fn tensor_count(&self) -> usize {
        self.by_name.len()
    }

    /// 量化型直方图：型名 → (张量数, 总字节)。
    pub fn ty_histogram(&self) -> BTreeMap<&'static str, (usize, u64)> {
        let mut out: BTreeMap<&'static str, (usize, u64)> = BTreeMap::new();
        for g in &self.shards {
            for t in &g.tensors {
                let e = out.entry(t.ty.name()).or_insert((0, 0));
                e.0 += 1;
                e.1 += t.nbytes;
            }
        }
        out
    }

    pub fn summary(&self) -> String {
        let total: u64 = self
            .shards
            .iter()
            .flat_map(|g| g.tensors.iter())
            .map(|t| t.nbytes)
            .sum();
        let hist = self
            .ty_histogram()
            .into_iter()
            .map(|(k, (n, b))| format!("{k}×{n}({:.2}G)", b as f64 / 1e9))
            .collect::<Vec<_>>()
            .join(" ");
        format!(
            "gguf-set: {} 片 · arch={} · {} 张量 · {:.2} GB · {}",
            self.shards.len(),
            self.shards[0].arch().unwrap_or("?"),
            self.tensor_count(),
            total as f64 / 1e9,
            hist
        )
    }

    /// 诊断用：片号序列。
    pub fn split_numbers(&self) -> &[u16] {
        &self.split_no
    }
}

/// 文件名里的片号（`X-00002-of-00003.gguf` ⇒ 2；单片 ⇒ 0）。
fn split_index_of_name(path: &Path) -> Result<u16, ModelError> {
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| ModelError::Msg(format!("GgufSet: 非法文件名 {}", path.display())))?;
    let Some((stem, _)) = name.rsplit_once("-of-") else {
        return Ok(0);
    };
    let (_, no_s) = stem
        .rsplit_once('-')
        .ok_or_else(|| ModelError::Msg(format!("GgufSet: 分片名无法解析 {name}")))?;
    no_s.parse::<u16>()
        .map_err(|_| ModelError::Msg(format!("GgufSet: 片号非数字（{name}）")))
}

/// `X-00001-of-00003.gguf` → 三片路径（按片号升序）。单片文件返回自身。
pub fn split_siblings(path: &Path) -> Result<Vec<PathBuf>, ModelError> {
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| ModelError::Msg(format!("GgufSet: 非法文件名 {}", path.display())))?;
    // 形如 "<stem>-NNNNN-of-MMMMM.gguf"
    let Some((stem, rest)) = name.rsplit_once("-of-") else {
        return Ok(vec![path.to_path_buf()]);
    };
    let Some((_no_str, ext)) = rest.split_once('.') else {
        return Ok(vec![path.to_path_buf()]);
    };
    let (head, no_s) = stem
        .rsplit_once('-')
        .ok_or_else(|| ModelError::Msg(format!("GgufSet: 无法解析分片名 {name}")))?;
    let no: u32 = no_s
        .parse()
        .map_err(|_| ModelError::Msg(format!("GgufSet: 片号非数字 {no_s}")))?;
    let count: u32 = ext
        .strip_prefix("gguf")
        .and_then(|_| rest.split_once('.').map(|(c, _)| c))
        .unwrap_or("")
        .parse()
        .or_else(|_| {
            // rest = "00003.gguf" ⇒ 取 "00003"
            rest.split('.')
                .next()
                .unwrap_or("")
                .parse::<u32>()
                .map_err(|_| ModelError::Msg("x".into()))
        })
        .map_err(|_| ModelError::Msg(format!("GgufSet: 无法解析片数 ({name})")))?;
    if count == 0 || no == 0 {
        return Err(ModelError::Msg(format!("GgufSet: 片号/片数非法 ({name})")));
    }
    let mut out = Vec::with_capacity(count as usize);
    for i in 1..=count {
        out.push(path.with_file_name(format!("{head}-{i:05}-of-{count:05}.gguf")));
    }
    for p in &out {
        if !p.exists() {
            return Err(ModelError::Msg(format!(
                "GgufSet: 缺分片 {}（split.count={count}）",
                p.display()
            )));
        }
    }
    Ok(out)
}

// ─────────────────────────────────────────────────────────────────────────────
// KV → 几何
// ─────────────────────────────────────────────────────────────────────────────

/// GGUF `qwen4exp.*` KV 读出来的**几何事实**（不做模型构造）。
///
/// 与 `Qwen4Cfg` 的关系：字段一一对应（`to_text_cfg()` 在 M1b 落），
/// 本结构存在的意义是**先能把 --check 的事实打印出来**，并在此处执行不变量。
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4GgufKv {
    pub arch: String,
    /// 词表大小（= `tokenizer.ggml.tokens` 数组长度）。
    pub vocab_size: usize,
    pub block_count: usize,
    pub context_length: usize,
    pub embedding_length: usize,
    pub head_count: usize,
    pub head_count_kv: usize,
    pub key_length: usize,
    pub value_length: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub rope_dim: usize,
    pub rope_sections: Vec<u32>,
    pub expert_count: usize,
    pub expert_used: usize,
    pub expert_ff: usize,
    pub expert_ff_shared: usize,
    // GDN
    pub ssm_conv_kernel: usize,
    pub ssm_state_size: usize,
    pub ssm_group_count: usize,
    pub ssm_time_step_rank: usize,
    pub ssm_inner_size: usize,
    // 层型
    pub recurrent_layers: Vec<bool>,
    pub full_attention_interval: usize,
    pub compress_ratios: Vec<u32>,
    // indexer
    pub indexer_heads: usize,
    pub indexer_key_length: usize,
    pub indexer_top_k: usize,
    // HC
    pub hc_count: usize,
    pub hc_low_rank: usize,
    // PLE
    pub ple_layers: Vec<u32>,
    pub ple_ngram_size: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_conv_kernel: usize,
    pub ple_eos_token_id: u32,
    pub ple_image_token_id: Option<u32>,
    pub ple_layer_multipliers: Vec<f32>,
    pub ple_head_offsets: Vec<u32>,
    pub ple_head_vocab_sizes: Vec<u32>,
    /// PLE 表行宽（= `embedding_length_per_layer_input`）。
    pub ple_head_dim: usize,
    /// 主 GGUF 内嵌的 MTP 层数（实测 1；0 = 无 MTP）。
    pub mtp_layers: usize,
}

impl Qwen4GgufKv {
    pub fn expected_arch() -> &'static str {
        "qwen4exp"
    }

    /// 从 KV 读全量事实 + 执行不变量（设计 §5）。
    pub fn read(set: &GgufSet) -> Result<Self, ModelError> {
        let kv = set.kv();
        let p = |k: &str| format!("qwen4exp.{k}");
        let u = |k: &str| -> Result<usize, ModelError> {
            kv.usize(&p(k))
                .map_err(|e| ModelError::Msg(format!("Qwen4 GGUF: {e}")))
        };
        let arch = set
            .shard(0)
            .arch()
            .map_err(|e| ModelError::Msg(format!("Qwen4 GGUF: {e}")))?
            .to_string();
        if arch != Self::expected_arch() {
            return Err(ModelError::Msg(format!(
                "Qwen4 GGUF: general.architecture = {arch} ≠ {}",
                Self::expected_arch()
            )));
        }
        let recurrent = kv
            .opt_bools(&p("attention.recurrent_layers"))
            .map_err(|e| ModelError::Msg(format!("Qwen4 GGUF: {e}")))?
            .ok_or_else(|| ModelError::Msg("Qwen4 GGUF: 缺 attention.recurrent_layers".into()))?;
        let vocab_size = kv
            .array_len("tokenizer.ggml.tokens")
            .map_err(|e| ModelError::Msg(format!("Qwen4 GGUF: tokenizer.ggml.tokens: {e}")))?
            .ok_or_else(|| ModelError::Msg("Qwen4 GGUF: 缺 tokenizer.ggml.tokens".into()))?;
        let ki = Qwen4GgufKv {
            arch,
            vocab_size,
            block_count: u("block_count")?,
            context_length: u("context_length")?,
            embedding_length: u("embedding_length")?,
            head_count: u("attention.head_count")?,
            head_count_kv: u("attention.head_count_kv")?,
            key_length: u("attention.key_length")?,
            value_length: u("attention.value_length")?,
            rms_eps: kv
                .f32(&p("attention.layer_norm_rms_epsilon"))
                .map_err(|e| ModelError::Msg(format!("Qwen4 GGUF: {e}")))?,
            rope_theta: kv
                .f32(&p("rope.freq_base"))
                .map_err(|e| ModelError::Msg(format!("Qwen4 GGUF: {e}")))?,
            rope_dim: u("rope.dimension_count")?,
            rope_sections: kv
                .opt_u32s(&p("rope.dimension_sections"))
                .map_err(|e| ModelError::Msg(format!("Qwen4 GGUF: {e}")))?
                .unwrap_or_default(),
            expert_count: u("expert_count")?,
            expert_used: u("expert_used_count")?,
            expert_ff: u("expert_feed_forward_length")?,
            expert_ff_shared: u("expert_shared_feed_forward_length")?,
            ssm_conv_kernel: u("ssm.conv_kernel")?,
            ssm_state_size: u("ssm.state_size")?,
            ssm_group_count: u("ssm.group_count")?,
            ssm_time_step_rank: u("ssm.time_step_rank")?,
            ssm_inner_size: u("ssm.inner_size")?,
            recurrent_layers: recurrent,
            full_attention_interval: u("full_attention_interval")?,
            compress_ratios: kv
                .opt_u32s(&p("attention.compress_ratios"))
                .map_err(|e| ModelError::Msg(format!("Qwen4 GGUF: {e}")))?
                .unwrap_or_default(),
            indexer_heads: u("attention.indexer.head_count")?,
            indexer_key_length: u("attention.indexer.key_length")?,
            indexer_top_k: u("attention.indexer.top_k")?,
            hc_count: u("hyper_connection.count")?,
            hc_low_rank: u("hyper_connection.low_rank")?,
            ple_layers: kv
                .opt_u32s(&p("ple.layers"))
                .map_err(|e| ModelError::Msg(format!("Qwen4 GGUF: {e}")))?
                .unwrap_or_default(),
            ple_ngram_size: kv
                .opt_usize(&p("ple.ngram_size"))
                .map_err(|e| ModelError::Msg(format!("Qwen4 GGUF: {e}")))?
                .unwrap_or(0),
            ple_heads_per_ngram: kv
                .opt_usize(&p("ple.heads_per_ngram"))
                .map_err(|e| ModelError::Msg(format!("Qwen4 GGUF: {e}")))?
                .unwrap_or(0),
            ple_conv_kernel: kv
                .opt_usize(&p("ple.conv_kernel"))
                .map_err(|e| ModelError::Msg(format!("Qwen4 GGUF: {e}")))?
                .unwrap_or(0),
            ple_eos_token_id: kv
                .opt_u32(&p("ple.eos_token_id"))
                .map_err(|e| ModelError::Msg(format!("Qwen4 GGUF: {e}")))?
                .unwrap_or(0),
            ple_image_token_id: kv
                .opt_u32(&p("ple.image_token_id"))
                .map_err(|e| ModelError::Msg(format!("Qwen4 GGUF: {e}")))?,
            ple_layer_multipliers: kv
                .opt_f32s(&p("ple.layer_multipliers"))
                .map_err(|e| ModelError::Msg(format!("Qwen4 GGUF: {e}")))?
                .unwrap_or_default(),
            ple_head_offsets: kv
                .opt_u32s(&p("ple.head_offsets"))
                .map_err(|e| ModelError::Msg(format!("Qwen4 GGUF: {e}")))?
                .unwrap_or_default(),
            ple_head_vocab_sizes: kv
                .opt_u32s(&p("ple.head_vocab_sizes"))
                .map_err(|e| ModelError::Msg(format!("Qwen4 GGUF: {e}")))?
                .unwrap_or_default(),
            mtp_layers: 0, // 由 `detect_mtp()` 按张量存在性回填
            ple_head_dim: kv
                .opt_usize(&p("embedding_length_per_layer_input"))
                .map_err(|e| ModelError::Msg(format!("Qwen4 GGUF: {e}")))?
                .unwrap_or(0),
        };
        ki.validate()?;
        let mut ki = ki;
        ki.mtp_layers = ki.detect_mtp(set);
        ki.validate()?;
        Ok(ki)
    }

    /// 设计 §5 的不变量（失败即拒；这四条能抓住 90% 的"格式理解错"）。
    pub fn validate(&self) -> Result<(), ModelError> {
        let e = |m: String| ModelError::Msg(format!("Qwen4 GGUF 不变量: {m}"));
        if self.block_count == 0 || self.embedding_length == 0 {
            return Err(e("block_count / embedding_length 必须 > 0".into()));
        }
        if self.recurrent_layers.len() != self.block_count {
            return Err(e(format!(
                "attention.recurrent_layers 长度 {} ≠ block_count {}",
                self.recurrent_layers.len(),
                self.block_count
            )));
        }
        if self.compress_ratios.len() != self.block_count && !self.compress_ratios.is_empty() {
            return Err(e(format!(
                "attention.compress_ratios 长度 {} ≠ block_count {}",
                self.compress_ratios.len(),
                self.block_count
            )));
        }
        if self.hc_count < 2 {
            return Err(e(format!(
                "hyper_connection.count = {}（必须 > 1）",
                self.hc_count
            )));
        }
        // PLE：头数 = (ngram_size-1) × heads_per_ngram，且 head_offsets/vocab_sizes 同长
        let heads = self.ple_ngram_heads();
        if heads > 0 {
            if self.ple_head_offsets.len() != heads || self.ple_head_vocab_sizes.len() != heads {
                return Err(e(format!(
                    "PLE 头数 {heads} ≠ head_offsets {} / head_vocab_sizes {}",
                    self.ple_head_offsets.len(),
                    self.ple_head_vocab_sizes.len()
                )));
            }
            if self.ple_layer_multipliers.len() != self.ple_ngram_size {
                return Err(e(format!(
                    "layer_multipliers 长度 {} ≠ ngram_size {}",
                    self.ple_layer_multipliers.len(),
                    self.ple_ngram_size
                )));
            }
            // 表行数 = Σ head_vocab_sizes（llama.cpp 的行号布局）
            let rows: u64 = self.ple_head_vocab_sizes.iter().map(|v| *v as u64).sum();
            if self.ple_head_dim == 0 || rows == 0 {
                return Err(e("PLE 表行数/行宽为 0".into()));
            }
            if let Some(&first) = self.ple_layers.first() {
                if first as usize >= self.block_count {
                    return Err(e(format!(
                        "ple.layers 含越界层 {first}（共 {}）",
                        self.block_count
                    )));
                }
            }
        }
        Ok(())
    }

    /// PLE 头数：`(ngram_size - 1) × heads_per_ngram`（llama.cpp 同式）。
    pub fn ple_ngram_heads(&self) -> usize {
        self.ple_ngram_size
            .saturating_sub(1)
            .saturating_mul(self.ple_heads_per_ngram)
    }

    /// 每层类型（`recurrent_layers[i] = true` ⇒ GDN）。
    pub fn layer_kinds(&self) -> Vec<LayerKind> {
        self.recurrent_layers
            .iter()
            .map(|&r| {
                if r {
                    LayerKind::LinearAttention
                } else {
                    LayerKind::IndexedAttention
                }
            })
            .collect()
    }

    pub fn summary(&self) -> String {
        format!(
            "qwen4exp: {} 层（{} GDN / {} QSA）· H={} · Hq={} Hkv={} hd={}/{} · E={} top{} ff={} shexp={} · \
             HC {} 流/rank {} · indexer {}H×{} top{} · PLE 层 {:?} ngram={}×{} 头 {} 行宽 {} · conv {} · rope {}@{:.0}",
            self.block_count,
            self.recurrent_layers.iter().filter(|r| **r).count(),
            self.recurrent_layers.iter().filter(|r| !**r).count(),
            self.embedding_length,
            self.head_count,
            self.head_count_kv,
            self.key_length,
            self.value_length,
            self.expert_count,
            self.expert_used,
            self.expert_ff,
            self.expert_ff_shared,
            self.hc_count,
            self.hc_low_rank,
            self.indexer_heads,
            self.indexer_key_length,
            self.indexer_top_k,
            self.ple_layers,
            self.ple_ngram_size,
            self.ple_heads_per_ngram,
            self.ple_ngram_heads(),
            self.ple_head_dim,
            self.ple_conv_kernel,
            self.rope_dim,
            self.rope_theta
        )
    }

    /// **期望张量表**（M1b 装载清单门；2026-12-12 用真文件 912 张量实测钉死）。
    ///
    /// 角色表（实测）：
    /// - 全局 6：`token_embd/output/per_layer_token_embd/output_hc_{norm,up,down}`
    /// - 每层 14：`ffn_gate_inp`、`ffn_gate_inp_shexp`、`ffn_{gate,up,down}_shexp`、
    ///   `ffn_{gate,up,down}_exps`、`hc_{attn,ffn}_{norm,up,down_inject}`
    /// - GDN 层 +7：`attn_qkv_gate`、`ssm_{out,beta_alpha,a,dt.bias,conv1d,norm}`
    /// - QSA 层 +10：`attn_{q,k,v,output,q_norm,k_norm}`、`indexer.{q,k}_{proj,norm}`
    /// - PLE 层 +6：`ple_{key,value,conv1d,norm_conv,norm_key,norm_query}`
    /// - MTP 块（`blk.<block_count>`）+6：`nextn.{eh_proj,enorm,hnorm,hc_head_norm,hc_head_up,hc_head_down}`
    pub fn expected_tensors(&self) -> Vec<String> {
        let mut v = vec![
            "token_embd.weight".to_string(),
            "output.weight".to_string(),
            "per_layer_token_embd.weight".to_string(),
            "output_hc_norm.weight".to_string(),
            "output_hc_up.weight".to_string(),
            "output_hc_down.weight".to_string(),
        ];
        // ⚠️ 实测：`qwen4exp.block_count = 41` **已含** MTP 层（40 主干 + 1 MTP），
        // 所以这里直接用它，别再 +mtp_layers（会 double count）。
        let blocks = self.block_count;
        for l in 0..blocks {
            let b = |n: &str| format!("blk.{l}.{n}");
            for n in [
                "ffn_gate_inp.weight",
                "ffn_gate_inp_shexp.weight",
                "ffn_gate_shexp.weight",
                "ffn_up_shexp.weight",
                "ffn_down_shexp.weight",
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
                "hc_attn_norm.weight",
                "hc_attn_up.weight",
                "hc_attn_down_inject.weight",
                "hc_ffn_norm.weight",
                "hc_ffn_up.weight",
                "hc_ffn_down_inject.weight",
            ] {
                v.push(b(n));
            }
            let gdn = self.recurrent_layers.get(l).copied().unwrap_or(false);
            if gdn {
                for n in [
                    "attn_qkv_gate.weight",
                    "ssm_out.weight",
                    "ssm_beta_alpha.weight",
                    "ssm_a",
                    "ssm_dt.bias",
                    "ssm_conv1d.weight",
                    "ssm_norm.weight",
                ] {
                    v.push(b(n));
                }
            } else {
                // MTP 块（l == block_count）也是 QSA 形态
                for n in [
                    "attn_q.weight",
                    "attn_k.weight",
                    "attn_v.weight",
                    "attn_output.weight",
                    "attn_q_norm.weight",
                    "attn_k_norm.weight",
                    "indexer.q_proj.weight",
                    "indexer.k_proj.weight",
                    "indexer.q_norm.weight",
                    "indexer.k_norm.weight",
                ] {
                    v.push(b(n));
                }
            }
            // PLE 层号是 **0-based**（真文件：ple_layer_ids=[2] ⇒ blk.1）
            if self.is_ple_layer(l) {
                for n in [
                    "ple_key.weight",
                    "ple_value.weight",
                    "ple_conv1d.weight",
                    "ple_norm_conv.weight",
                    "ple_norm_key.weight",
                    "ple_norm_query.weight",
                ] {
                    v.push(b(n));
                }
            }
            if self.mtp_layers > 0 && l == self.block_count.saturating_sub(1) {
                for n in [
                    "nextn.eh_proj.weight",
                    "nextn.enorm.weight",
                    "nextn.hnorm.weight",
                    "nextn.hc_head_norm.weight",
                    "nextn.hc_head_up.weight",
                    "nextn.hc_head_down.weight",
                ] {
                    v.push(b(n));
                }
            }
        }
        v
    }

    /// 本层是否 PLE 层。
    ///
    /// ⚠️ 层号基准有歧义：HF 的 `ple_layer_ids` 是 **1-based**（我方 `PleCfg` 同），
    /// llama.cpp 的 `LLM_KV_PLE_LAYERS` 按 **0-based** 用。GGUF 里是哪种由
    /// 转换器决定 ⇒ 这里两种都认，**M1b 用真文件 + llama.cpp 对拍钉死**（设计 R3）。
    pub fn is_ple_layer(&self, l0: usize) -> bool {
        // 2026-12-12 定谳（真文件）：GGUF 的 `ple.layers` 是 **0-based**（PLE 张量在 blk.1）。
        self.ple_layers.contains(&(l0 as u32))
    }

    /// 主 GGUF 是否内嵌 MTP 层。
    ///
    /// 实测：`block_count` **已含** MTP 块 ⇒ 检查**最后一块**的 `nextn.eh_proj`。
    fn detect_mtp(&self, set: &GgufSet) -> usize {
        let last = self.block_count.saturating_sub(1);
        let k = format!("blk.{last}.nextn.eh_proj.weight");
        usize::from(set.tensor(&k).is_some())
    }

    /// **KV → `Qwen4Cfg`**（装载入口用它构造模型；与 HF `config.json` 解析的
    /// 结果逐字段相等，只有 4 个"GGUF 不携带"的派生常量例外，见 [`Self::derived_constants`]）。
    ///
    /// 映射规则（全部来自实测 KV）：
    /// - `num_hidden_layers` = **trunk_layers**（`block_count` 含 MTP，必须减掉）；
    /// - `vocab_size` = `tokenizer.ggml.tokens` 长度（248320）；
    /// - `partial_rotary_factor` = `rope.dimension_count / head_dim`（64/256 = 0.25）；
    /// - `mrope_section` = `rope.dimension_sections` **去掉尾部 0**（GGUF 补到 4 段：[11,11,10,0] → [11,11,10]）；
    /// - `indexer.compress_ratio` = `attention.compress_ratios` 的**非零最大值**（=4；GDN 层为 0）；
    /// - `eos_token_id` = `ple.eos_token_id`（248044；`tokenizer.ggml.eos_token_id`=248046 是聊天结束符，**不同物**）；
    /// - `output_gate_type` = `"sigmoid"`、`norm_topk_prob = true`（GGUF 不携带，取 HF 官方值）。
    pub fn to_qwen4_cfg(&self) -> Result<Qwen4Cfg, ModelError> {
        let trunk = self.trunk_layers();
        let mut layer_types = self.layer_kinds();
        layer_types.truncate(trunk);
        let mut mrope = self.rope_sections.clone();
        while mrope.last() == Some(&0) {
            mrope.pop();
        }
        let compress = self
            .compress_ratios
            .iter()
            .copied()
            .max()
            .unwrap_or(1)
            .max(1) as usize;
        let ple_layer_ids: Vec<usize> = self
            .ple_layers
            .iter()
            .map(|l| *l as usize + 1) // GGUF 0-based → 我方 1-based
            .collect();
        let ple = if ple_layer_ids.is_empty() {
            None
        } else {
            Some(PleCfg {
                layer_index: ple_layer_ids[0],
                dense_layer_id: 0,
                ngram_size: self.ple_ngram_size,
                heads_per_ngram: self.ple_heads_per_ngram,
                // GGUF 只给每个 head 的**实际**桶大小（prime），基数是派生量
                ngram_vocab_size_base: self.ple_head_vocab_sizes.iter().copied().min().unwrap_or(0)
                    as u64,
                unigram_vocab_size: self.vocab_size as u64,
                seed: 1234, // GGUF 不携带（HF 亦无该键，转换器缺省）
                ple_embed_dim: self.ple_head_dim * self.ple_ngram_heads(),
                hc_count: self.hc_count,
                hidden_size: self.embedding_length,
                conv_kernel_size: self.ple_conv_kernel,
                eos_token_id: self.ple_eos_token_id,
                split_ngram_parts: 128, // GGUF 不携带（= 物理分片数）
                vocab_pad_divisor: 512, // GGUF 不携带（转换器的 pad 倍数）
            })
        };
        let text = Qwen4TextCfg {
            vocab_size: self.vocab_size,
            hidden_size: self.embedding_length,
            num_hidden_layers: trunk,
            num_attention_heads: self.head_count,
            num_key_value_heads: self.head_count_kv,
            head_dim: self.key_length,
            max_position_embeddings: self.context_length,
            rms_norm_eps: self.rms_eps,
            rope_theta: self.rope_theta,
            partial_rotary_factor: self.rope_dim as f32 / self.key_length.max(1) as f32,
            mrope_section: mrope.into_iter().map(|x| x as usize).collect(),
            layer_types,
            gdn: Qwen4GdnCfg {
                num_key_heads: self.ssm_group_count,
                num_value_heads: self.ssm_time_step_rank,
                key_head_dim: self.ssm_state_size,
                value_head_dim: self.ssm_state_size,
                conv_kernel_dim: self.ssm_conv_kernel,
                output_gate_type: "sigmoid".into(),
            },
            qsa: Qwen4QsaCfg {
                num_heads: self.head_count,
                num_kv_heads: self.head_count_kv,
                head_dim: self.key_length,
                partial_rotary_factor: self.rope_dim as f32 / self.key_length.max(1) as f32,
                indexer_n_heads: self.indexer_heads,
                indexer_kv_heads: 1,
                indexer_head_dim: self.indexer_key_length,
                indexer_budget: self.indexer_top_k,
                indexer_compress_ratio: compress,
                indexer_groups: self.indexer_top_k / compress,
            },
            moe: Qwen4MoeCfg {
                num_experts: self.expert_count,
                top_k: self.expert_used,
                intermediate_size: self.expert_ff,
                shared_intermediate_size: self.expert_ff_shared,
                norm_topk_prob: true,
                // 文件里的专家数 = 全局域；窗口只在 `Qwen4Cfg::sharded()` 里开。
                expert_base: 0,
                local_experts: self.expert_count,
            },
            hc_count: self.hc_count,
            hc_lowrank: self.hc_low_rank,
            ple_layer_ids,
            ple,
            mtp_layers: self.mtp_layers,
            eos_token_id: self.ple_eos_token_id,
        };
        let cfg = Qwen4Cfg {
            text,
            vision: None, // GGUF 的视觉在独立 mmproj，本轮不接
            quant: None,  // GGUF 不是 HF 量化配置
            image_token_id: self.ple_image_token_id,
        };
        Ok(cfg)
    }

    /// **融合张量的段表**（M2 装载面用）：局部键（不带 `blk.N.`）→
    /// (物理 GGUF 名, 起始行, 行数, 是否需要 v-head 行置换)。
    ///
    /// 三个融合张量的实测布局（§2.2）：
    /// - `attn_qkv_gate`：`[q(nk·hd) | k(nk·hd) | v(nv·hd, perm) | z(nv·hd, perm)]`
    /// - `ssm_beta_alpha`：`[β(nv) | a(nv)]`（perm）
    /// - `hc_{attn,ffn}_down_inject`：`[down(low_rank) | inject(hc)]`（无 perm）
    ///
    /// 消费方式：`GgufSource` 的"虚拟键 → 物理键 + 行区间"（现有 `eh_half` 的推广：
    /// 2 半 → N 段；块对齐校验与 strided 拷贝逻辑直接复用）。
    pub fn seg_plan(&self, local: &str) -> Option<SegPlan> {
        let pack = self.gdn_pack();
        let (low, inj) = self.hc_pack();
        let (beta, alpha) = self.beta_alpha_pack();
        let (nk_hd, nv_hd) = (pack.q, pack.v);
        let seg = |phys: &str, start: usize, rows: usize, perm: Option<PermSpec>| SegPlan {
            phys: phys.to_string(),
            start,
            rows,
            perm,
        };
        // `attn_qkv_gate` 的段（行数）：q=nk·hd、k=nk·hd、v=nv·hd、z=nv·hd
        let qk = nk_hd * 2;
        let v_end = qk + nv_hd;
        // `v` 段按 `nv*hd` 表置换（相对段首 `qk`）；`z` 整段置换
        let v_perm = PermSpec {
            start: qk,
            rows: nv_hd,
            kv_head: true,
        };
        let z_perm = PermSpec {
            start: 0,
            rows: nv_hd,
            kv_head: true,
        };
        // β/a：头级置换（表长 nv）
        let b_perm = PermSpec {
            start: 0,
            rows: beta,
            kv_head: false,
        };
        let a_perm = PermSpec {
            start: 0,
            rows: alpha,
            kv_head: false,
        };
        match local {
            // owl 的 `in_proj_qkv` 是 **q|k|v 整段**（8192 行），只有 v 子区间置换
            "linear_attn.in_proj_qkv" => Some(seg("attn_qkv_gate", 0, v_end, Some(v_perm))),
            "linear_attn.in_proj_z" => Some(seg("attn_qkv_gate", v_end, nv_hd, Some(z_perm))),
            "linear_attn.in_proj_b" => Some(seg("ssm_beta_alpha", 0, beta, Some(b_perm))),
            "linear_attn.in_proj_a" => Some(seg("ssm_beta_alpha", beta, alpha, Some(a_perm))),
            "attn_hyper_connection.input_mix_weight_down" => {
                Some(seg("hc_attn_down_inject", 0, low, None))
            }
            "attn_hyper_connection.block_inject_weight" => {
                Some(seg("hc_attn_down_inject", low, inj, None))
            }
            "mlp_hyper_connection.input_mix_weight_down" => {
                Some(seg("hc_ffn_down_inject", 0, low, None))
            }
            "mlp_hyper_connection.block_inject_weight" => {
                Some(seg("hc_ffn_down_inject", low, inj, None))
            }
            _ => None,
        }
    }

    /// **局部键 → 物理张量 + 段 + 置换**（装载源的地基；M2 第一件）。
    ///
    /// `local` 是不带 `blk.N.` 的模块局部键（与 HF 侧同名，见附录 A），
    /// `layer` 是主干层号（0-based）。返回 `None` = 不需要段/置换的普通键
    /// （直接按 GGUF 名取，如 `attn_output` / `ffn_*_shexp` / `ssm_out`）。
    ///
    /// **专家 bank 的连续性在此断言**：GGML 布局下 expert 是最外维 ⇒
    /// `nbytes == experts × ff × row_bytes`（真文件门已验）。
    /// **段几何校验 + 字节视图**（`start/rows` 由 [`Self::seg_hit`] 定 —— 唯一口径）。
    ///
    /// 校验两件在文件面"必然成立"的事：段不越界、内维是块宽整倍。
    /// 返回的 `bytes` 指向**整个物理张量**（段用 [`SegView::range`] 切）。
    pub fn seg_view<'a>(
        &self,
        set: &'a GgufSet,
        layer: usize,
        sp: &SegPlan,
    ) -> Result<SegView<'a>, ModelError> {
        let phys = format!("blk.{layer}.{}.weight", sp.phys);
        let (_, t) = set
            .tensor(&phys)
            .ok_or_else(|| ModelError::Msg(format!("Qwen4 GGUF: 缺张量 {phys}")))?;
        let (be, _) = t.ty.block();
        let total_rows = t.rows() as usize;
        if sp.start + sp.rows > total_rows {
            return Err(ModelError::Msg(format!(
                "Qwen4 GGUF: {phys} 段越界（start {} + rows {} > {total_rows}）",
                sp.start, sp.rows
            )));
        }
        if !t.inner().is_multiple_of(be as u64) {
            return Err(ModelError::Msg(format!(
                "Qwen4 GGUF: {phys} 内维 {} 非块宽 {be} 整倍",
                t.inner()
            )));
        }
        let bytes = set
            .tensor_bytes(&phys)
            .ok_or_else(|| ModelError::Msg(format!("Qwen4 GGUF: {phys} 无字节")))?;
        Ok(SegView {
            phys,
            ty: t.ty,
            start: sp.start,
            rows: sp.rows,
            perm: sp.perm,
            row_bytes: t.row_bytes() as usize,
            inner: t.inner() as usize,
            native: t.ty.native_dtype().is_some(),
            bytes,
        })
    }

    /// 专家 3D 张量的事实 + **连续性断言**（`nbytes == E×ff×row_bytes`）。
    pub fn expert_facts(
        &self,
        set: &GgufSet,
        layer: usize,
        proj: &str,
    ) -> Result<ExpertFacts, ModelError> {
        let phys = format!("blk.{layer}.ffn_{proj}_exps.weight");
        let (_, t) = set
            .tensor(&phys)
            .ok_or_else(|| ModelError::Msg(format!("Qwen4 GGUF: 缺张量 {phys}")))?;
        if t.ne.len() != 3 {
            return Err(ModelError::Msg(format!(
                "Qwen4 GGUF: {phys} 应是 3 维，得 {:?}",
                t.ne
            )));
        }
        let (expert, ff) = (t.ne[2] as usize, t.ne[1] as usize);
        let row_bytes = t.row_bytes() as usize;
        let want = expert * ff * row_bytes;
        if t.nbytes as usize != want {
            return Err(ModelError::Msg(format!(
                "Qwen4 GGUF: {phys} 非连续（nbytes {} ≠ E {}×ff {}×row_bytes {row_bytes} = {want}）",
                t.nbytes, expert, ff
            )));
        }
        if expert != self.expert_count {
            return Err(ModelError::Msg(format!(
                "Qwen4 GGUF: {phys} 专家数 {expert} ≠ KV {}",
                self.expert_count
            )));
        }
        Ok(ExpertFacts {
            phys,
            ty: t.ty,
            experts: expert,
            ff,
            row_bytes,
            inner: t.inner() as usize,
            // 单专家的字节数（= 2D 视图的整块）
            expert_bytes: ff * row_bytes,
        })
    }

    /// **段表命中**（键面 → 段）：[`Self::key_facts`] 与源侧取字节**共用这一条
    /// 回退链**（唯一口径）。
    ///
    /// 为什么必须共用：模型侧发的键是**层内局部键**（GDN/QSA 发裸 `in_proj_qkv`，
    /// HC 发带前缀的 `attn_hyper_connection.*`），而段表用 HF 全名。两处各判一次
    /// 曾让 `in_proj_qkv` 的 v 段置换被静默漏掉（`rows` 走段、字节走整张量）。
    pub fn seg_hit(&self, full_key: &str, layer: usize) -> Option<SegPlan> {
        let k = full_key.strip_suffix(".weight").unwrap_or(full_key);
        let local = k
            .rsplit_once(&format!("layers.{layer}."))
            .map(|(_, l)| l)
            .unwrap_or(k);
        self.seg_plan(local)
            .or_else(|| self.seg_plan(&format!("linear_attn.{local}")))
            .or_else(|| self.seg_plan(&format!("attn_hyper_connection.{local}")))
            .or_else(|| self.seg_plan(&format!("mlp_hyper_connection.{local}")))
    }

    /// **任意模型键的事实**（源 `elem_shape`/`elem_len`/`native_dtype` 的唯一查询口）。
    ///
    /// 三类键统一成 `KeyFacts`：
    /// - **段键**（`attn_qkv_gate` 的 q|k|v|z、`ssm_beta_alpha` 的 β|a、
    ///   `hc_*_down_inject` 的 down|inject）⇒ 行区间由 [`Self::seg_plan`] 定；
    /// - **专家键**（`mlp.experts.{e}.{proj}_proj`）⇒ 行数 = `ff`、整块连续；
    /// - **普通键**（其余）⇒ 整张量。
    ///
    /// `native` = GGML 原生型（F32/F16/BF16）⇒ 走元素通道；否则走块字节通道。
    /// `start`/`perm` 描述**本键在物理张量里的行窗**与**窗内需置换的子区间** ——
    /// 源侧据此切字节，不再自己解析一遍键面。
    pub fn key_facts(&self, set: &GgufSet, full_key: &str) -> Result<KeyFacts, ModelError> {
        let g = self
            .gguf_name_of(full_key)
            .ok_or_else(|| ModelError::Msg(format!("Qwen4 GGUF: 未映射的键 {full_key}")))?;
        let phys = g.phys_name();
        let (_, t) = set
            .tensor(&phys)
            .ok_or_else(|| ModelError::Msg(format!("Qwen4 GGUF: 缺张量 {phys}")))?;
        let native = t.ty.native_dtype().is_some();
        // 专家：行数 = ff（ne[1]），内维 = ne[0]
        if let Some(_e) = g.expert {
            // 物理名形如 `blk.{i}.ffn_{proj}_exps` ⇒ 取 proj
            let proj = g
                .name
                .rsplit_once("ffn_")
                .and_then(|(_, rest)| rest.strip_suffix("_exps"))
                .ok_or_else(|| {
                    ModelError::Msg(format!("Qwen4 GGUF: 专家键名不像 ffn_*_exps: {}", g.name))
                })?;
            let ef = self.expert_facts(set, g.layer, proj)?;
            let e = g.expert.unwrap_or(0);
            if e >= ef.experts {
                return Err(ModelError::Msg(format!(
                    "Qwen4 GGUF: 专家号 {e} 越界（{} 共 {} 个）",
                    ef.phys, ef.experts
                )));
            }
            return Ok(KeyFacts {
                phys,
                ty: ef.ty,
                rows: ef.ff,
                inner: ef.inner,
                row_bytes: ef.row_bytes,
                native,
                // **行窗起点 = 该专家的首行**（3D 张量按 [E][rows][k] 展平）
                start: e * ef.ff,
                perm: None,
                expert: g.expert,
            });
        }
        // **合并键** `index_qk_proj` = indexer.q_proj ⊕ indexer.k_proj（行相加）
        if full_key.contains("indexer.index_qk_proj") {
            let qn = format!("blk.{}.indexer.q_proj.weight", g.layer);
            let kn = format!("blk.{}.indexer.k_proj.weight", g.layer);
            let (_, qt) = set
                .tensor(&qn)
                .ok_or_else(|| ModelError::Msg(format!("Qwen4 GGUF: 缺 {qn}")))?;
            let (_, kt) = set
                .tensor(&kn)
                .ok_or_else(|| ModelError::Msg(format!("Qwen4 GGUF: 缺 {kn}")))?;
            if qt.row_bytes() != kt.row_bytes() {
                return Err(ModelError::Msg(format!(
                    "Qwen4 GGUF: {qn}/{kn} 行字节不一致（{} vs {}）",
                    qt.row_bytes(),
                    kt.row_bytes()
                )));
            }
            return Ok(KeyFacts {
                phys: qn,
                ty: qt.ty,
                rows: qt.rows() as usize + kt.rows() as usize,
                inner: qt.inner() as usize,
                row_bytes: qt.row_bytes() as usize,
                native,
                start: 0,
                perm: None,
                expert: None,
            });
        }
        // 段键：行数 = 段宽；**几何校验与字节视图同源**（源侧不再自己解析键面）
        if let Some(sp) = self.seg_hit(full_key, g.layer) {
            let v = self.seg_view(set, g.layer, &sp)?;
            return Ok(KeyFacts {
                phys: v.phys,
                ty: v.ty,
                rows: v.rows,
                inner: v.inner,
                row_bytes: v.row_bytes,
                native: v.native,
                start: v.start,
                perm: v.perm,
                expert: None,
            });
        }
        Ok(KeyFacts {
            phys,
            ty: t.ty,
            rows: t.rows() as usize,
            inner: t.inner() as usize,
            row_bytes: t.row_bytes() as usize,
            native,
            start: 0,
            perm: None,
            expert: None,
        })
    }

    /// **单个专家的字节切片**（专家臂的唯一取数口）。
    ///
    /// 事实（已验，见 [`Self::expert_facts`]）：GGML 布局下 expert 是最外维 ⇒
    /// 单专家 = 张量里**一段连续整块** `[off, off+expert_bytes)`，
    /// `off = e × expert_bytes`，块对齐天然成立（`expert_bytes = ff × row_bytes`）。
    /// 消费方 = `PagedQuant::Gguf(ty)` 的 per-expert 2D `GgufGemm`
    /// （2D 视图 rows=`ff`、row_bytes 不变）。
    pub fn expert_slice<'a>(
        &self,
        set: &'a GgufSet,
        layer: usize,
        proj: &str,
        e: usize,
    ) -> Result<(&'a [u8], ExpertFacts), ModelError> {
        let ef = self.expert_facts(set, layer, proj)?;
        if e >= ef.experts {
            return Err(ModelError::Msg(format!(
                "Qwen4 GGUF: 专家号 {e} 越界（{} 个）",
                ef.experts
            )));
        }
        let all = set
            .tensor_bytes(&ef.phys)
            .ok_or_else(|| ModelError::Msg(format!("Qwen4 GGUF: {} 无字节", ef.phys)))?;
        let off = e * ef.expert_bytes;
        Ok((&all[off..off + ef.expert_bytes], ef))
    }

    /// **HF/owl 全键 → GGUF 张量名**（装载源的键面；M2 第二件）。
    ///
    /// 输入是模型侧真实发出的键（实测形如
    /// `model.language_model.layers.0.linear_attn.in_proj_qkv.weight`；
    /// 也接受去掉 `model.language_model.` 前缀的形态）。
    /// 返回 `None` = 本模块不认识（交给调用方响亮拒）。
    ///
    /// 注意：**融合张量的分段/置换由 [`Self::resolve`] / [`Self::seg_plan`] 决定**，
    /// 这里只给物理张量名与（专家号）。
    pub fn gguf_name_of(&self, full_key: &str) -> Option<GgufName> {
        let k = full_key.strip_suffix(".weight").unwrap_or(full_key);
        let k = k.strip_prefix("model.language_model.").unwrap_or(k);
        // 全局
        match k {
            "lm_head" => return Some(GgufName::g("output", 0, None)),
            "model.embed_tokens" | "embed_tokens" => {
                return Some(GgufName::g("token_embd", 0, None))
            }
            "hyper_connection_mixer.hc_norm" => {
                return Some(GgufName::g("output_hc_norm", 0, None))
            }
            "hyper_connection_mixer.input_mix_weight_up" => {
                return Some(GgufName::g("output_hc_up", 0, None))
            }
            "hyper_connection_mixer.input_mix_weight_down" => {
                return Some(GgufName::g("output_hc_down", 0, None))
            }
            _ => {}
        }
        // ── **MTP 块**（2026-12-13 W19：GGUF 自带草稿；`blk.{bc-1}`）──────────
        //
        // 语义锚 = llama.cpp `qwen4exp.cpp::graph_mtp`（2026-12-13 读源码定谳）：
        //   h_norm = groupedRMS(h[hc][H], nextn.hnorm)   （gamma 转换器已折成 1+w）
        //   e_norm = RMS(emb(t), nextn.enorm) 再 repeat 到 hc 条
        //   res_hc = eh_proj @ concat(e_norm, h_norm)     **逐 stream**（in = 2H）
        //   → hc_mix(attn) → QSA → combine → hc_mix(ffn) → MoE → combine
        //   → flat = res_hc（下一步的 h）+ head_mix(=hc_head_*) → 共享 output
        //
        // 键面（owl 侧）：
        // - `mtp.nextn.{hnorm,enorm,eh_proj}` → `blk.{last}.nextn.*`
        // - `mtp.hyper_connection_mixer.*`（head mix = `HyperConnection::Final`）
        //   → `blk.{last}.nextn.hc_head_{norm,up,down}`
        // - `mtp.layers.0.*` → `blk.{last}.*`（MTP 就是一层 Qwen4：QSA+MoE+HC）
        if let Some(rest) = k.strip_prefix("mtp.nextn.") {
            let last = self.trunk_layers();
            return Some(GgufName::g(&format!("blk.{last}.nextn.{rest}"), last, None));
        }
        if let Some(rest) = k.strip_prefix("mtp.hyper_connection_mixer.") {
            let last = self.trunk_layers();
            let n = match rest {
                "hc_norm" => "hc_head_norm",
                "input_mix_weight_up" => "hc_head_up",
                "input_mix_weight_down" => "hc_head_down",
                _ => return None,
            };
            return Some(GgufName::g(&format!("blk.{last}.nextn.{n}"), last, None));
        }
        if let Some(rest) = k.strip_prefix("mtp.layers.0.") {
            let last = self.trunk_layers();
            // 逐层语法**单源**复用（attn/HC/MoE/专家/裸局部键全在此）
            return self.gguf_name_of(&format!("layers.{last}.{rest}"));
        }
        // 逐层
        let rest = k.strip_prefix("layers.")?;
        let (i_str, local) = rest.split_once('.')?;
        let i: usize = i_str.parse().ok()?;
        let map = |n: &str| Some(GgufName::g(&format!("blk.{i}.{n}"), i, None));
        // **MTP 块**（`i == trunk_layers()`）的两个**模块级**键族：front 的
        // `nextn.*` 与 head mix 的 `hyper_connection_mixer.*`（llama.cpp 把它们
        // 挂在 MTP 块内，名字是 `blk.40.nextn.*`）。
        if i == self.trunk_layers() {
            if let Some(rest) = local.strip_prefix("nextn.") {
                return map(&format!("nextn.{rest}"));
            }
            if let Some(rest) = local.strip_prefix("hyper_connection_mixer.") {
                let n = match rest {
                    "hc_norm" => "hc_head_norm",
                    "input_mix_weight_up" => "hc_head_up",
                    "input_mix_weight_down" => "hc_head_down",
                    _ => return None,
                };
                return map(&format!("nextn.{n}"));
            }
        }
        // ① 带前缀的已知键（HF 全名/层内带子前缀）
        let prefixed = match local {
            "linear_attn.in_proj_qkv" => Some(map("attn_qkv_gate")),
            "linear_attn.in_proj_z" => Some(map("attn_qkv_gate")),
            "linear_attn.in_proj_a" => Some(map("ssm_beta_alpha")),
            "linear_attn.in_proj_b" => Some(map("ssm_beta_alpha")),
            "linear_attn.out_proj" => Some(map("ssm_out")),
            "linear_attn.conv1d" => Some(map("ssm_conv1d")),
            "linear_attn.A_log" => Some(map("ssm_a")),
            "linear_attn.dt_bias" => Some(map("ssm_dt")),
            "linear_attn.norm" => Some(map("ssm_norm")),
            "self_attn.q_proj" => Some(map("attn_q")),
            "self_attn.k_proj" => Some(map("attn_k")),
            "self_attn.v_proj" => Some(map("attn_v")),
            "self_attn.o_proj" => Some(map("attn_output")),
            "self_attn.q_norm" => Some(map("attn_q_norm")),
            "self_attn.k_norm" => Some(map("attn_k_norm")),
            "self_attn.indexer.q_proj" => Some(map("indexer.q_proj")),
            "self_attn.indexer.k_proj" => Some(map("indexer.k_proj")),
            "self_attn.indexer.q_norm" => Some(map("indexer.q_norm")),
            "self_attn.indexer.k_norm" => Some(map("indexer.k_norm")),
            // owl 的 indexer 合并键（q|k 一条）；形状/字节由 key_facts/源做 join
            "self_attn.indexer.index_qk_proj" => Some(map("indexer.q_proj")),
            // HF 名是 `*_layernorm`，GGUF 是 `indexer.{q,k}_norm`
            "self_attn.indexer.q_layernorm" => Some(map("indexer.q_norm")),
            "self_attn.indexer.k_layernorm" => Some(map("indexer.k_norm")),
            "mlp.gate" => Some(map("ffn_gate_inp")),
            "mlp.shared_expert_gate" => Some(map("ffn_gate_inp_shexp")),
            "mlp.shared_expert.gate_proj" => Some(map("ffn_gate_shexp")),
            "mlp.shared_expert.up_proj" => Some(map("ffn_up_shexp")),
            "mlp.shared_expert.down_proj" => Some(map("ffn_down_shexp")),
            // 共享专家在 owl 侧就是 `Mlp`，局部键是裸 `gate_proj/up_proj/down_proj`
            // （Qwen4 40 层全是 MoE ⇒ 裸 proj 名只可能是 shared expert）
            "gate_proj" => Some(map("ffn_gate_shexp")),
            "up_proj" => Some(map("ffn_up_shexp")),
            "down_proj" => Some(map("ffn_down_shexp")),
            "attn_hyper_connection.hc_norm" => Some(map("hc_attn_norm")),
            "attn_hyper_connection.input_mix_weight_up" => Some(map("hc_attn_up")),
            "attn_hyper_connection.input_mix_weight_down" => Some(map("hc_attn_down_inject")),
            "attn_hyper_connection.block_inject_weight" => Some(map("hc_attn_down_inject")),
            "mlp_hyper_connection.hc_norm" => Some(map("hc_ffn_norm")),
            "mlp_hyper_connection.input_mix_weight_up" => Some(map("hc_ffn_up")),
            "mlp_hyper_connection.input_mix_weight_down" => Some(map("hc_ffn_down_inject")),
            "mlp_hyper_connection.block_inject_weight" => Some(map("hc_ffn_down_inject")),
            "ple.key_proj" => Some(map("ple_key")),
            "ple.value_proj" => Some(map("ple_value")),
            "ple.conv1d" => Some(map("ple_conv1d")),
            "ple.norm_conv" => Some(map("ple_norm_conv")),
            "ple.norm_key" => Some(map("ple_norm_key")),
            "ple.norm_query" => Some(map("ple_norm_query")),
            _ => None,
        };
        if let Some(v) = prefixed {
            return v;
        }
        // ② 层内**裸**局部键（GDN/QSA 模块直接发 `out_proj`/`q_proj`…）：
        // 同名不同物 ⇒ 按本层 kind（KV `recurrent_layers`）消歧。
        if self.recurrent_layers.get(i).copied().unwrap_or(false) {
            let v = match local {
                "out_proj" => Some(map("ssm_out")),
                "in_proj_qkv" => Some(map("attn_qkv_gate")),
                "in_proj_z" => Some(map("attn_qkv_gate")),
                "in_proj_a" => Some(map("ssm_beta_alpha")),
                "in_proj_b" => Some(map("ssm_beta_alpha")),
                "conv1d" => Some(map("ssm_conv1d")),
                "A_log" => Some(map("ssm_a")),
                "dt_bias" => Some(map("ssm_dt")),
                "norm" => Some(map("ssm_norm")),
                _ => None,
            };
            if let Some(v) = v {
                return v;
            }
        } else {
            let v = match local {
                "q_proj" => Some(map("attn_q")),
                "k_proj" => Some(map("attn_k")),
                "v_proj" => Some(map("attn_v")),
                "o_proj" => Some(map("attn_output")),
                "q_norm" => Some(map("attn_q_norm")),
                "k_norm" => Some(map("attn_k_norm")),
                "indexer.q_proj" => Some(map("indexer.q_proj")),
                "indexer.k_proj" => Some(map("indexer.k_proj")),
                "indexer.q_norm" => Some(map("indexer.q_norm")),
                "indexer.k_norm" => Some(map("indexer.k_norm")),
                // owl 的 indexer 把 q|k 合成一条 `index_qk_proj`；GGUF 拆两个张量。
                // 计划取 q 的型（实测两者同为 BF16）；**字节面由源做 join**
                // （src 侧规则：`index_qk_proj` = concat(indexer.q_proj, indexer.k_proj)）。
                "indexer.index_qk_proj" => Some(map("indexer.q_proj")),
                _ => None,
            };
            if let Some(v) = v {
                return v;
            }
        }
        // ③ 路由专家：mlp.experts.{E}.{gate,up,down}_proj
        if let Some(rest) = local.strip_prefix("mlp.experts.") {
            let (e_str, proj) = rest.split_once('.')?;
            let e: usize = e_str.parse().ok()?;
            let proj = proj.strip_suffix("_proj")?;
            if !matches!(proj, "gate" | "up" | "down") {
                return None;
            }
            return Some(GgufName::g(&format!("blk.{i}.ffn_{proj}_exps"), i, Some(e)));
        }
        None
    }

    /// **GGUF 不携带、只能派生/取缺省**的 PLE 常量（等价性门要跳过这四项）。
    pub fn derived_constants() -> [&'static str; 4] {
        [
            "ple.ngram_vocab_size_base",
            "ple.seed",
            "ple.split_ngram_parts",
            "ple.vocab_pad_divisor",
        ]
    }

    /// **GDN 层打包布局**（2026-12-12 与 FP8 检查点逐元素对拍定谳，cos ≥ 0.999）。
    ///
    /// 事实（`blk.0`，Q5_K vs FP8 E4M3+块缩放）：
    /// - `attn_qkv_gate`（12288 行）= `[q | k | v(perm) | z(perm)]`，q=k=nk·hd、v=z=nv·hd；
    /// - `ssm_beta_alpha`（64 行）= **`[b | a]`**（beta 在前），按 v-head 置换；
    /// - `ssm_out` 的**内维**(4096) 也按同一置换（量化件只能在激活侧做，见 `transform.rs`）；
    /// - `hc_*_down_inject`（260 行）= `[down(low_rank) | inject(hc)]`，**无置换**（cos=1.0000）。
    pub fn gdn_pack(&self) -> GdnPack {
        let nk = self.ssm_group_count; // num_key_heads
        let nv = self.ssm_time_step_rank; // num_value_heads
        let hd = self.ssm_state_size; // key/value head dim
        GdnPack {
            q: nk * hd,
            k: nk * hd,
            v: nv * hd,
            z: nv * hd,
            perm: vhead_perm(nk, nv, hd),
        }
    }

    /// v-head 置换表（GGUF 行号 → HF 行号），逐元素复制用。
    ///
    /// 与 `formats/gguf/transform.rs::vhead_deperm` 同一公式的**反查方向**
    /// （实测：HF 段按 `vhead_deperm` 重排即得 GGUF 段）。
    pub fn hc_pack(&self) -> (usize, usize) {
        (self.hc_low_rank, self.hc_count)
    }

    /// `[β | a]` 两段的宽度（都是 nv）。
    pub fn beta_alpha_pack(&self) -> (usize, usize) {
        (self.ssm_time_step_rank, self.ssm_time_step_rank)
    }

    /// **PLE n-gram 布局**：GGUF 自带三块权威事实
    /// （`ple.layer_multipliers` / `ple.head_offsets` / `ple.head_vocab_sizes`），
    /// 直接走 [`NgramLayout::from_checkpoint`] —— **不需要** HF 的 `seed` /
    /// `ngram_vocab_size_base` / `split_ngram_parts` / `vocab_pad_divisor`
    /// （那四个键 GGUF 不携带，也不该携带：布局是数据不是配置）。
    pub fn ngram_layout(&self) -> Result<NgramLayout, ModelError> {
        if self.ple_ngram_size == 0 {
            return Err(ModelError::Msg("Qwen4 GGUF: 无 PLE（ngram_size=0）".into()));
        }
        let mult: Vec<i64> = self
            .ple_layer_multipliers
            .iter()
            .map(|v| *v as i64)
            .collect();
        let sizes: Vec<i64> = self
            .ple_head_vocab_sizes
            .iter()
            .map(|v| *v as i64)
            .collect();
        let offs: Vec<i64> = self.ple_head_offsets.iter().map(|v| *v as i64).collect();
        NgramLayout::from_checkpoint(&mult, &sizes, &offs, self.ple_ngram_size)
    }

    /// 主干层数（= `block_count` − MTP 层数）。
    pub fn trunk_layers(&self) -> usize {
        self.block_count.saturating_sub(self.mtp_layers)
    }

    /// 融合名的**拆分兜底**（GGUF 可能存成两个张量；llama.cpp 同语义）。
    pub fn tensor_alternatives(name: &str) -> &'static [&'static str] {
        if name.ends_with(".attn_qkv_gate.weight") {
            &[".attn_qkv.weight", ".attn_gate.weight"]
        } else if name.ends_with(".ssm_beta_alpha.weight") {
            &[".ssm_beta.weight", ".ssm_alpha.weight"]
        } else {
            &[]
        }
    }
}

/// **逐键计划表**（`module::PlanTable` 的 Qwen4-GGUF 实现）。
///
/// 这是"点火"的第一个 P0 件：`Qwen4Model::new(cfg, plan)` 只吃**单一**计划，
/// 而 GGUF 是逐张量型（Q5_K/Q4_K/IQ4_XS/IQ4_NL/Q8_0/Q6_K/F32/BF16 混型）。
/// 模型构造改成吃本表后，每个 `Linear` 拿到的计划就与文件里的字节一致。
///
/// 纪律（与 Qwen35 的 `GgufPlan` 同）：
/// - 原生型（F32/F16/BF16）⇒ `QuantPlan::F16`（f16 直读臂）；
/// - 量化型 ⇒ `QuantPlan::Gguf(ty)`；
/// - **问不到的键记进 `unresolved`**，由构造期尾声**响亮拒**（禁静默落 F16）。
pub struct Qwen4GgufPlan<'a> {
    set: &'a GgufSet,
    kv: &'a Qwen4GgufKv,
    unresolved: std::sync::Mutex<Vec<String>>,
}

impl<'a> Qwen4GgufPlan<'a> {
    pub fn new(set: &'a GgufSet, kv: &'a Qwen4GgufKv) -> Self {
        Self {
            set,
            kv,
            unresolved: std::sync::Mutex::new(Vec::new()),
        }
    }

    fn note(&self, key: &str, why: String) {
        let mut m = self.unresolved.lock().unwrap_or_else(|e| e.into_inner());
        m.push(format!("{key} ({why})"));
    }

    /// 本键在文件里的 ggml 型（`None` = 不认识/不存在）。
    pub fn ty_of(&self, full_key: &str) -> Option<GgmlTy> {
        let g = self.kv.gguf_name_of(full_key)?;
        let phys = g.phys_name();
        self.set.tensor(&phys).map(|(_, t)| t.ty)
    }

    /// 取走未解析清单（构造期尾声消费；取走即清）。
    pub fn take_unresolved(&self) -> Vec<String> {
        let mut m = self.unresolved.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *m)
    }
}

/// 原生型判定（GGUF 侧 F32/F16/BF16 走 f16 直读臂）。
pub fn is_native(ty: GgmlTy) -> bool {
    ty.native_dtype().is_some()
}

impl crate::module::PlanTable for Qwen4GgufPlan<'_> {
    fn plan_at(&self, full_key: &str, _out_dim: usize, _in_dim: usize) -> QuantPlan {
        match self.ty_of(full_key) {
            Some(ty) if is_native(ty) => QuantPlan::F16,
            Some(ty) => QuantPlan::Gguf(ty),
            None => {
                self.note(full_key, "键不在 GGUF 里".into());
                QuantPlan::F16
            }
        }
    }

    fn take_unresolved(&self) -> Vec<String> {
        Qwen4GgufPlan::take_unresolved(self)
    }
}

/// HF/owl 全键映射到的 GGUF 张量（见 [`Qwen4GgufKv::gguf_name_of`]）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufName {
    /// GGUF 张量名（不带 `.weight`）。
    pub name: String,
    /// 所属层号（全局张量为 0）。
    pub layer: usize,
    /// 路由专家的 expert 号（非专家张量 = `None`）。
    pub expert: Option<usize>,
}

impl GgufName {
    fn g(name: &str, layer: usize, expert: Option<usize>) -> Self {
        Self {
            name: name.to_string(),
            layer,
            expert,
        }
    }

    /// 物理张量名（带 GGUF 的后缀规则：绝大部分是 `.weight`，
    /// `ssm_a` 是**裸键**，`ssm_dt` 是 `.bias` —— 实测）。
    pub fn phys_name(&self) -> String {
        if self.name.ends_with(".ssm_a") || self.name == "ssm_a" {
            self.name.clone()
        } else if self.name.ends_with(".ssm_dt") || self.name == "ssm_dt" {
            format!("{}.bias", self.name)
        } else {
            format!("{}.weight", self.name)
        }
    }
}

/// **`ssm_out` 的列置换表（字节形态）**：`GgufSource` 的虚拟键
/// `PERM_TAIL`（`.ssm_out.perm`）要一份**常驻显存**的 u32 表，供激活侧
/// `owl_gguf_col_gather` 使用。表长 = `nv × hd`（Qwen4：32×128 = 4096 项）。
///
/// 方向：`perm[g] = h`（GGUF 列 g ← HF 列 h），与 `vhead_perm` 一致。
pub fn col_perm_bytes(kv: &Qwen4GgufKv) -> Vec<u8> {
    let pack = kv.gdn_pack();
    let mut out = Vec::with_capacity(pack.perm.len() * 4);
    for p in &pack.perm {
        out.extend_from_slice(&p.to_le_bytes());
    }
    out
}

/// **`ssm_a` 的值变换**：GGUF 存 `-exp(A_log)`，owl 的 GDN 要 `A_log`
/// ⇒ 逐元素 `ln(-x)`（实测：unsloth 与 ggml-org 两档同约定；`x` 必须 < 0）。
///
/// 返回 `Err` 描述 = 值域失守（禁静默 NaN）。
pub fn ssm_a_to_log(x: f32) -> Result<f32, String> {
    if !x.is_finite() || x >= 0.0 {
        return Err(format!("ssm_a 值域非法（必须 < 0）：{x}"));
    }
    Ok((-x).ln())
}

/// 任意模型键的事实（见 [`Qwen4GgufKv::key_facts`]）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyFacts {
    pub phys: String,
    pub ty: GgmlTy,
    pub rows: usize,
    pub inner: usize,
    pub row_bytes: usize,
    /// GGML 原生型（F32/F16/BF16）。
    pub native: bool,
    /// **本键在物理张量里的起始行**（融合张量的段首；普通键 = 0）。
    pub start: usize,
    /// 段内需 v-head 行置换的子区间（`None` = 不置换）。
    pub perm: Option<PermSpec>,
    pub expert: Option<usize>,
}

/// **按行把两段块字节接起来**（owl 的合并键 `indexer.index_qk_proj` = GGUF 的
/// `indexer.q_proj` ⊕ `indexer.k_proj`；两者同型同内维，行数相加）。
///
/// 与源里 `eh_proj` 的"整张拆两半"互为逆操作；都只在**行**上做 ⇒ 块对齐。
pub fn join_rows_bytes(a: &[u8], b: &[u8], row_bytes: usize) -> Vec<u8> {
    assert!(row_bytes > 0, "join_rows_bytes: row_bytes = 0");
    assert_eq!(a.len() % row_bytes, 0, "join_rows_bytes: a 不是整行");
    assert_eq!(b.len() % row_bytes, 0, "join_rows_bytes: b 不是整行");
    let mut out = Vec::with_capacity(a.len() + b.len());
    out.extend_from_slice(a);
    out.extend_from_slice(b);
    out
}

/// **按行还原序一段块字节**（v/z/β/a 段用；搬整行，行 = 内维的完整块链）。
///
/// `perm[g] = h`（GGUF 行 g ↔ HF 行 h）⇒ **输出是 HF 序**：
/// `out[h] = src[g]`（即 `out[perm[g]] = src[g]`）。
///
/// ⚠️ 方向是 2026-12-13 与 HF 检查点逐张量对拍**定谳**的：早先写成
/// `out[g] = src[perm[g]]`（= 施加置换而非还原），z/β/a 的 cos 只有 0.08–0.17
/// —— 那是**逆置换**，静默错值。
pub fn permute_rows_bytes(src: &[u8], rows: usize, row_bytes: usize, perm: &[u32]) -> Vec<u8> {
    assert_eq!(
        src.len(),
        rows * row_bytes,
        "permute_rows_bytes: 长度不是 rows×row_bytes"
    );
    assert_eq!(perm.len(), rows, "permute_rows_bytes: 置换表长度 ≠ 行数");
    let mut out = vec![0u8; src.len()];
    for g in 0..rows {
        let h = perm[g] as usize;
        debug_assert!(h < rows);
        out[h * row_bytes..(h + 1) * row_bytes]
            .copy_from_slice(&src[g * row_bytes..(g + 1) * row_bytes]);
    }
    out
}

/// 一次 [`Qwen4GgufKv::seg_view`] 的结果（段；`bytes` 指向整个物理张量）。
pub struct SegView<'a> {
    pub phys: String,
    pub ty: GgmlTy,
    pub start: usize,
    pub rows: usize,
    /// 段内置换规格（`None` = 不置换）。
    pub perm: Option<PermSpec>,
    pub row_bytes: usize,
    /// 内维（块轴；`dequant_all` 需要）。
    pub inner: usize,
    /// GGML 原生型（原生 ⇒ 元素通道，否则块字节通道）。
    pub native: bool,
    pub bytes: &'a [u8],
}

impl SegView<'_> {
    /// 本段的字节区间（行主序、块对齐 ⇒ 连续）。
    pub fn range(&self) -> std::ops::Range<usize> {
        let a = self.start * self.row_bytes;
        a..a + self.rows * self.row_bytes
    }
    pub fn slice(&self) -> &[u8] {
        &self.bytes[self.range()]
    }
}

/// 专家 3D 张量的事实（见 [`Qwen4GgufKv::expert_facts`]）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertFacts {
    pub phys: String,
    pub ty: GgmlTy,
    pub experts: usize,
    pub ff: usize,
    pub row_bytes: usize,
    /// 内维（块轴）。
    pub inner: usize,
    pub expert_bytes: usize,
}

/// 融合张量里的一段（见 [`Qwen4GgufKv::seg_plan`]）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegPlan {
    /// 物理 GGUF 名（不带 `blk.N.` 前缀、不带 `.weight`）。
    pub phys: String,
    /// 起始**行**（GGML 外维；块沿内维，所以行级切片天然块对齐）。
    pub start: usize,
    pub rows: usize,
    /// 段内需要按 v-head 置换的**子区间**（`start`、`rows`，相对段首）与表种类。
    /// `None` = 不置换；`kv_head=true` = 表长 `nv*hd`（v/z），否则 `nv`（β/a）。
    pub perm: Option<PermSpec>,
}

/// 段内置换规格（相对段首的行区间 + 表种类）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PermSpec {
    pub start: usize,
    pub rows: usize,
    pub kv_head: bool,
}

impl PermSpec {
    /// 该段的置换表（`kv_head` ⇒ `nv*hd` 项，否则 `nv` 项）。
    pub fn table(&self, kv: &Qwen4GgufKv) -> Vec<u32> {
        let nv = kv.ssm_time_step_rank;
        let nk = kv.ssm_group_count;
        let hd = if self.kv_head { kv.ssm_state_size } else { 1 };
        vhead_perm(nk, nv, hd)
    }
}

/// GDN 投影在主 GGUF 里的打包（见 [`Qwen4GgufKv::gdn_pack`]）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GdnPack {
    pub q: usize,
    pub k: usize,
    pub v: usize,
    pub z: usize,
    /// GGUF 行号 → HF 行号（v/z 段用）。
    pub perm: Vec<u32>,
}

impl GdnPack {
    pub fn fused_rows(&self) -> usize {
        self.q + self.k + self.v + self.z
    }
    /// 四段的行区间（左闭右开）。
    pub fn segments(&self) -> [(usize, usize); 4] {
        let (a, b, c) = (self.q, self.q + self.k, self.q + self.k + self.v);
        [(0, a), (a, b), (b, c), (c, c + self.z)]
    }
}

/// v-head 置换表（GGUF 行号 g → HF 行号 h）。
///
/// 实测公式（`nk`=k 头数、`nv`=v 头数、`hd`=头维）：
/// `h = (g % nk) * (nv / nk) + g / nk`。
pub fn vhead_perm(nk: usize, nv: usize, hd: usize) -> Vec<u32> {
    let vpr = (nv / nk.max(1)).max(1);
    let mut p = Vec::with_capacity(nv * hd);
    for g in 0..nv {
        let h = (g % nk) * vpr + g / nk;
        for e in 0..hd {
            p.push((h * hd + e) as u32);
        }
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 64-bit FNV-1a（行指纹；仅测试用）
    fn fnv(b: &[u8]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for x in b {
            h ^= *x as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    #[test]
    fn split_name_parse_and_expand() {
        // 只验命名解析（不碰 I/O）：用不存在路径走"缺片"分支之前先看解析结果
        let p = PathBuf::from("/tmp/definitely-missing-Qwen4-00001-of-00003.gguf");
        let e = split_siblings(&p).unwrap_err().to_string();
        assert!(e.contains("缺分片"), "实际: {e}");
        let single = PathBuf::from("/tmp/some-model.gguf");
        assert_eq!(split_siblings(&single).unwrap(), vec![single]);
    }

    #[test]
    fn ple_heads_and_layer_kinds() {
        let mut kv = Qwen4GgufKv {
            arch: "qwen4exp".into(),
            vocab_size: 248320,
            block_count: 4,
            context_length: 16384,
            embedding_length: 2048,
            head_count: 16,
            head_count_kv: 2,
            key_length: 256,
            value_length: 256,
            rms_eps: 1e-6,
            rope_theta: 1e7,
            rope_dim: 64,
            rope_sections: vec![11, 11, 10, 32],
            expert_count: 256,
            expert_used: 8,
            expert_ff: 512,
            expert_ff_shared: 512,
            ssm_conv_kernel: 4,
            ssm_state_size: 128,
            ssm_group_count: 16,
            ssm_time_step_rank: 16,
            ssm_inner_size: 4096,
            recurrent_layers: vec![true, true, true, false],
            full_attention_interval: 4,
            compress_ratios: vec![1, 1, 1, 4],
            indexer_heads: 4,
            indexer_key_length: 128,
            indexer_top_k: 2048,
            hc_count: 4,
            hc_low_rank: 256,
            ple_layers: vec![2],
            ple_ngram_size: 3,
            ple_heads_per_ngram: 8,
            ple_conv_kernel: 4,
            ple_eos_token_id: 248046,
            ple_image_token_id: Some(248056),
            ple_layer_multipliers: vec![1.0, 2.0, 3.0],
            ple_head_offsets: vec![0; 16],
            ple_head_vocab_sizes: vec![10_000_224; 16],
            ple_head_dim: 128,
            mtp_layers: 0,
        };
        assert_eq!(kv.ple_ngram_heads(), 16);
        kv.validate().expect("不变量应通过");
        assert_eq!(
            kv.layer_kinds(),
            vec![
                LayerKind::LinearAttention,
                LayerKind::LinearAttention,
                LayerKind::LinearAttention,
                LayerKind::IndexedAttention
            ]
        );
        // 期望表（合成档 4 层：3 GDN + 1 QSA，PLE 层 = blk.1，无 MTP）：
        // 全局 6 + GDN 3×21 + QSA 1×24 + PLE 6
        let n = kv.expected_tensors().len();
        assert_eq!(n, 6 + 3 * 21 + 24 + 6, "得 {n}");
        // 头数不符 ⇒ 响拒
        kv.ple_head_offsets.truncate(15);
        assert!(kv.validate().is_err());
    }

    /// **MTP 键面门**（2026-12-13 W19）：真文件下 `gguf_name_of`/`key_facts`
    /// 必须把 owl 侧的全部 MTP 键解析到 `blk.40.*`，且几何/型与 llama.cpp
    /// `graph_mtp` 的用法一致。
    ///
    /// 为什么先钉键面：MTP 草稿的装载面是"最后一次机会"（模型构造完源就释放），
    /// 键错一个就是 boot 期"缺键"——AWQ 线就是在 `mtp.pre_fc_norm_hidden` 上现形的。
    #[test]
    fn gguf_mtp_key_face_resolves_on_real_file() {
        let Ok(dir) = std::env::var("OWL_QWEN4_GGUF_DIR") else {
            return; // 未设 = 跳过（仓里不放 32GB 资产）
        };
        let first = std::fs::read_dir(&dir)
            .expect("读目录")
            .flatten()
            .map(|e| e.path())
            .find(|p| p.to_string_lossy().contains("-00001-of-"))
            .unwrap_or_else(|| panic!("目录里没有 -00001-of- 分片: {dir}"));
        let set = GgufSet::open_any(&first).expect("打开分片组");
        let kv = Qwen4GgufKv::read(&set).expect("读 KV");
        assert_eq!(kv.mtp_layers, 1);
        let last = kv.trunk_layers(); // = 40
                                      // (owl 键, 期望物理名, rows, inner, 原生?)
                                      // (owl 键, 期望物理名, rows, inner, 原生?) —— 1-D 张量按 KeyFacts 约定
                                      // 记 (rows=1, inner=n)。
        let cases: &[(&str, &str, usize, usize, bool)] = &[
            // 输入面（原生 F32/F16/BF16 元素通道）
            (
                "mtp.nextn.hnorm",
                "blk.40.nextn.hnorm.weight",
                1,
                8192,
                true,
            ),
            (
                "mtp.nextn.enorm",
                "blk.40.nextn.enorm.weight",
                1,
                2048,
                true,
            ),
            // eh_proj = [2H, H] 逐 stream 用（in = concat(e_norm, h_norm)）
            (
                "mtp.nextn.eh_proj",
                "blk.40.nextn.eh_proj.weight",
                2048,
                4096,
                false,
            ),
            // 输出面（head mix = HyperConnection::Final）
            (
                "mtp.hyper_connection_mixer.hc_norm",
                "blk.40.nextn.hc_head_norm.weight",
                1,
                8192,
                true,
            ),
            (
                "mtp.hyper_connection_mixer.input_mix_weight_up",
                "blk.40.nextn.hc_head_up.weight",
                8192,
                256,
                false,
            ),
            (
                "mtp.hyper_connection_mixer.input_mix_weight_down",
                "blk.40.nextn.hc_head_down.weight",
                256,
                8192,
                false,
            ),
            // MTP 层本体（与主干同语法：QSA + HC + MoE）
            (
                "mtp.layers.0.self_attn.q_proj",
                "blk.40.attn_q.weight",
                8192,
                2048,
                false,
            ),
            (
                "mtp.layers.0.self_attn.k_proj",
                "blk.40.attn_k.weight",
                512,
                2048,
                false,
            ),
            (
                "mtp.layers.0.self_attn.v_proj",
                "blk.40.attn_v.weight",
                512,
                2048,
                false,
            ),
            (
                "mtp.layers.0.self_attn.o_proj",
                "blk.40.attn_output.weight",
                2048,
                4096,
                false,
            ),
            (
                "mtp.layers.0.self_attn.q_norm",
                "blk.40.attn_q_norm.weight",
                1,
                256,
                true,
            ),
            (
                "mtp.layers.0.self_attn.k_norm",
                "blk.40.attn_k_norm.weight",
                1,
                256,
                true,
            ),
            (
                "mtp.layers.0.self_attn.indexer.q_proj",
                "blk.40.indexer.q_proj.weight",
                512,
                2048,
                true,
            ),
            (
                "mtp.layers.0.self_attn.indexer.k_proj",
                "blk.40.indexer.k_proj.weight",
                128,
                2048,
                true,
            ),
            (
                "mtp.layers.0.mlp.gate",
                "blk.40.ffn_gate_inp.weight",
                256,
                2048,
                true,
            ),
            (
                "mtp.layers.0.mlp.shared_expert_gate",
                "blk.40.ffn_gate_inp_shexp.weight",
                1,
                2048,
                true,
            ),
            (
                "mtp.layers.0.mlp.shared_expert.gate_proj",
                "blk.40.ffn_gate_shexp.weight",
                512,
                2048,
                false,
            ),
            (
                "mtp.layers.0.mlp.shared_expert.up_proj",
                "blk.40.ffn_up_shexp.weight",
                512,
                2048,
                false,
            ),
            (
                "mtp.layers.0.mlp.shared_expert.down_proj",
                "blk.40.ffn_down_shexp.weight",
                2048,
                512,
                false,
            ),
            (
                "mtp.layers.0.attn_hyper_connection.hc_norm",
                "blk.40.hc_attn_norm.weight",
                1,
                8192,
                true,
            ),
            (
                "mtp.layers.0.attn_hyper_connection.input_mix_weight_up",
                "blk.40.hc_attn_up.weight",
                8192,
                256,
                false,
            ),
            (
                "mtp.layers.0.attn_hyper_connection.input_mix_weight_down",
                "blk.40.hc_attn_down_inject.weight",
                260,
                8192,
                false,
            ),
            (
                "mtp.layers.0.mlp_hyper_connection.hc_norm",
                "blk.40.hc_ffn_norm.weight",
                1,
                8192,
                true,
            ),
            (
                "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up",
                "blk.40.hc_ffn_up.weight",
                8192,
                256,
                false,
            ),
            (
                "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down",
                "blk.40.hc_ffn_down_inject.weight",
                260,
                8192,
                false,
            ),
            // 路由专家（3D 块字节：rows = ff，inner = H）
            (
                "mtp.layers.0.mlp.experts.0.gate_proj",
                "blk.40.ffn_gate_exps.weight",
                512,
                2048,
                false,
            ),
        ];
        for &(key, phys, rows, inner, native) in cases {
            let g = kv
                .gguf_name_of(key)
                .unwrap_or_else(|| panic!("未映射的 MTP 键 {key}"));
            assert_eq!(g.phys_name(), phys, "{key}: 物理名");
            let kf = kv
                .key_facts(&set, key)
                .unwrap_or_else(|e| panic!("{key}: key_facts 失败: {e}"));
            assert_eq!(kf.phys, phys, "{key}: KeyFacts.phys");
            assert_eq!((kf.rows, kf.inner), (rows, inner), "{key}: 几何");
            assert_eq!(kf.native, native, "{key}: 原生/块字节通道");
            // 段键在 MTP 层必须**不**命中（只有 hc_*_down_inject 会命中）
            if key.contains("down_inject") {
                let sp = kv.seg_hit(key, last);
                assert!(sp.is_some(), "{key}: down|inject 应走段键");
            }
        }
        // 专家：e=7 的行窗起点 = 7·ff（3D 展平）
        let kf = kv
            .key_facts(&set, "mtp.layers.0.mlp.experts.7.down_proj")
            .expect("专家 down key_facts");
        assert_eq!(kf.rows, 2048, "down 的行数 = hidden");
        assert_eq!(kf.start, 7 * 2048, "专家行窗起点 = e·ff");
        eprintln!(
            "[gguf-mtp] 键面 {} 项全部解析到 blk.{last}（含专家行窗）✓",
            cases.len()
        );
    }

    /// **真文件清单门**（M1b）：`OWL_QWEN4_GGUF_DIR=<UD-IQ4_XS 目录>` 时逐名对拍。
    #[test]
    fn real_gguf_matches_expected_table() {
        let Ok(dir) = std::env::var("OWL_QWEN4_GGUF_DIR") else {
            return; // 未设 = 跳过（仓里不放 32GB 资产）
        };
        let first = std::fs::read_dir(&dir)
            .expect("读目录")
            .flatten()
            .map(|e| e.path())
            .find(|p| p.to_string_lossy().contains("-00001-of-"))
            .unwrap_or_else(|| panic!("目录里没有 -00001-of- 分片: {dir}"));
        let set = GgufSet::open_any(&first).expect("打开分片组");
        let kv = Qwen4GgufKv::read(&set).expect("读 KV");
        assert_eq!(kv.block_count, 41, "block_count 已含 MTP 层");
        assert_eq!(kv.trunk_layers(), 40);
        assert_eq!(kv.mtp_layers, 1, "主 GGUF 应内嵌 1 个 MTP 层");
        assert_eq!(kv.ple_layers, vec![1], "PLE 层应为 0-based blk.1");
        let want: std::collections::BTreeSet<String> = kv.expected_tensors().into_iter().collect();
        let have: std::collections::BTreeSet<String> =
            set.tensor_names().map(|s| s.to_string()).collect();
        let missing: Vec<_> = want.difference(&have).cloned().collect();
        let extra: Vec<_> = have.difference(&want).cloned().collect();
        assert!(
            missing.is_empty() && extra.is_empty(),
            "清单失配: 缺 {} 个 {:?} / 多 {} 个 {:?}",
            missing.len(),
            &missing[..missing.len().min(8)],
            extra.len(),
            &extra[..extra.len().min(8)]
        );
        assert_eq!(have.len(), 912, "实测 912 张量");
        // 布局定谳（R8 关闭）：12288 = 2048+2048+4096+4096；260 = 256+4；64 = 32+32
        let pack = kv.gdn_pack();
        assert_eq!(
            pack.segments(),
            [(0, 2048), (2048, 4096), (4096, 8192), (8192, 12288)]
        );
        let (_, t) = set.tensor("blk.0.attn_qkv_gate.weight").expect("qkv_gate");
        assert_eq!(t.rows() as usize, pack.fused_rows(), "qkv_gate 行数");
        let (_, t) = set
            .tensor("blk.0.ssm_beta_alpha.weight")
            .expect("beta_alpha");
        assert_eq!(t.rows() as usize, 64);
        let (b, a) = kv.beta_alpha_pack();
        assert_eq!(b + a, t.rows() as usize);
        let (low, inj) = kv.hc_pack();
        let (_, t) = set
            .tensor("blk.0.hc_attn_down_inject.weight")
            .expect("down_inject");
        assert_eq!(low + inj, t.rows() as usize, "down_inject = low_rank + hc");
        assert_eq!(pack.perm.len(), kv.ssm_time_step_rank * kv.ssm_state_size);
        // PLE 布局（R9 关闭）：GGUF 自带三块事实 ⇒ 总行数必须 = 表张量行数
        let nl = kv.ngram_layout().expect("PLE 布局");
        let (_, ple_tab) = set.tensor("per_layer_token_embd.weight").expect("PLE 表");
        // 逻辑行数 = Σ head_vocab_sizes = 160,003,086；物理表 = 128 分片 ×
        // 1,250,028 = 160,003,584（**尾部 498 行 padding**，逻辑行都落在前面，
        // 所以按 `r * row_bytes` 线性寻址即可）。
        assert_eq!(
            nl.total_rows(),
            160_003_086,
            "逻辑行数 = Σ head_vocab_sizes"
        );
        assert_eq!(ple_tab.rows(), 160_003_584, "物理表 = 128 × 1,250,028");
        assert!(ple_tab.rows() >= nl.total_rows(), "物理表必须覆盖逻辑行");
        assert_eq!(nl.sizes().len(), kv.ple_ngram_heads());
        assert_eq!(nl.offsets()[0], 0);
        assert_eq!(nl.multipliers().len(), kv.ple_ngram_size);
        // 段表自检：q|k 与 z 拼回 12288；β|a 拼回 64；down|inject 拼回 260
        let qkv = kv.seg_plan("linear_attn.in_proj_qkv").expect("qkv 段");
        let z = kv.seg_plan("linear_attn.in_proj_z").expect("z 段");
        assert_eq!((qkv.start, qkv.rows), (0, 8192), "q|k|v 整段");
        assert_eq!((z.start, z.rows), (8192, 4096), "v 之后才是 z");
        assert_eq!(qkv.rows + z.rows, 12288, "q|k|v + z = 12288");
        let b = kv.seg_plan("linear_attn.in_proj_b").expect("β 段");
        let a = kv.seg_plan("linear_attn.in_proj_a").expect("a 段");
        assert_eq!((b.start, b.rows, a.start, a.rows), (0, 32, 32, 32));
        let d = kv
            .seg_plan("attn_hyper_connection.input_mix_weight_down")
            .expect("down 段");
        let i = kv
            .seg_plan("attn_hyper_connection.block_inject_weight")
            .expect("inject 段");
        assert_eq!((d.start, d.rows, i.start, i.rows), (0, 256, 256, 4));
        assert!(
            z.perm.is_some() && b.perm.is_some() && d.perm.is_none(),
            "置换声明"
        );
        // seg_view() 段落字节：q|k|v 整段 = 8192 行 × row_bytes；z 段紧随其后
        let sq = kv
            .seg_hit(
                "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
                0,
            )
            .expect("qkv 段命中");
        let rq = kv.seg_view(&set, 0, &sq).expect("qkv 视图");
        assert_eq!((rq.start, rq.rows), (0, 8192));
        assert_eq!(rq.range().len(), 8192 * rq.row_bytes);
        let sz = kv
            .seg_hit("model.language_model.layers.0.in_proj_z.weight", 0)
            .expect("裸局部键也要命中 z 段");
        let rz = kv.seg_view(&set, 0, &sz).expect("z 视图");
        assert_eq!(rz.bytes.len(), rq.bytes.len(), "同一张物理张量");
        assert_eq!(rz.range().len(), 4096 * rz.row_bytes);
        assert_eq!(rz.start, 8192, "z 段首");
        // Rust 侧 dequant 冒烟（装载面要用的同一函数）：HC up（Q6_K，普通张量）
        let (_, up) = set.tensor("blk.0.hc_attn_up.weight").expect("hc_attn_up");
        let (up_rows, up_inner) = (up.rows() as usize, up.inner() as usize);
        let up_bytes = set.tensor_bytes("blk.0.hc_attn_up.weight").unwrap();
        let v = crate::formats::gguf::dequant::dequant_all(up.ty, up_bytes, up_rows, up_inner)
            .expect("dequant HC up");
        assert_eq!(v.len(), up_rows * up_inner);
        assert!(v.iter().all(|x| x.is_finite()), "dequant 出非有限值");
        // 单专家（连续整块）：Rust 侧 dequant 出来必须有限、形状对
        let ef = kv.expert_facts(&set, 0, "gate").unwrap();
        let all = set.tensor_bytes(&ef.phys).unwrap();
        let d = crate::formats::gguf::dequant::dequant_all(
            ef.ty,
            &all[0..ef.expert_bytes],
            ef.ff,
            ef.inner,
        )
        .expect("dequant 单专家");
        assert_eq!(d.len(), ef.ff * ef.inner);
        assert!(d.iter().all(|x| x.is_finite()), "专家 dequant 出非有限值");
        // 专家臂取数口：expert_slice(e) = 连续整块，与张量字节直切逐字节相等
        let (b7, ef7) = kv.expert_slice(&set, 0, "gate", 7).expect("expert 7");
        assert_eq!(b7.len(), ef7.expert_bytes);
        assert_eq!(
            b7.as_ptr() as usize - all.as_ptr() as usize,
            7 * ef7.expert_bytes
        );
        assert!(kv.expert_slice(&set, 0, "gate", 256).is_err(), "越界必须拒");
        // 行置换：真文件 z 段（Q5_K）按 vhead_perm 重排后是**纯置换**（行哈希多重集不变）
        let perm = pack.perm.clone();
        let z_rows = rz.rows;
        let z_bytes = rz.slice();
        let out = permute_rows_bytes(z_bytes, z_rows, rz.row_bytes, &perm);
        assert_eq!(out.len(), z_bytes.len());
        let mut a: Vec<u64> = (0..z_rows)
            .map(|r| fnv(&z_bytes[r * rz.row_bytes..(r + 1) * rz.row_bytes]))
            .collect();
        let mut b: Vec<u64> = (0..z_rows)
            .map(|r| fnv(&out[r * rz.row_bytes..(r + 1) * rz.row_bytes]))
            .collect();
        a.sort_unstable();
        b.sort_unstable();
        assert_eq!(a, b, "行置换必须是纯重排（不丢行、不重复）");
        // 合并键：`indexer.index_qk_proj` = q ⊕ k（均为 BF16，行主序）
        let (_, qp) = set.tensor("blk.3.indexer.q_proj.weight").expect("q_proj");
        let (_, kp) = set.tensor("blk.3.indexer.k_proj.weight").expect("k_proj");
        let (qb, kb) = (
            set.tensor_bytes("blk.3.indexer.q_proj.weight").unwrap(),
            set.tensor_bytes("blk.3.indexer.k_proj.weight").unwrap(),
        );
        let rb = qp.row_bytes() as usize;
        let joined = join_rows_bytes(qb, kb, rb);
        assert_eq!(joined.len(), qb.len() + kb.len());
        assert_eq!(joined.len() / rb, qp.rows() as usize + kp.rows() as usize);
        assert_eq!(&joined[..qb.len()], qb, "先 q 后 k");
        // ssm_a 值变换：GGUF 的 -exp(A_log) → A_log，再回推必须吻合
        let a_raw = set.tensor_bytes("blk.0.ssm_a").unwrap();
        let vals: Vec<f32> = a_raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(vals.len(), kv.ssm_time_step_rank, "ssm_a 元素数");
        for &x in &vals {
            let a = ssm_a_to_log(x).expect("ssm_a 值域");
            let back = -a.exp(); // x = -exp(A_log)
            assert!(
                ((back - x) / x).abs() < 1e-5,
                "ln(-x) 逆变换不吻合（x={x} back={back}）"
            );
        }
        assert!(ssm_a_to_log(1.0).is_err(), "正值必须响拒");
        // key_facts：三类键统一（普通 / 段 / 专家）
        let kf = kv
            .key_facts(
                &set,
                "model.language_model.layers.0.linear_attn.out_proj.weight",
            )
            .unwrap();
        assert_eq!(
            (kf.rows, kf.inner, kf.row_bytes),
            (2048, 4096, kf.row_bytes)
        );
        assert!(
            kf.perm.is_none() && kf.expert.is_none() && !kf.native,
            "ssm_out 是 Q8_0 块"
        );
        let kf = kv
            .key_facts(
                &set,
                "model.language_model.layers.0.linear_attn.in_proj_z.weight",
            )
            .unwrap();
        assert_eq!(kf.rows, 4096, "z 段");
        assert!(kf.perm.is_some(), "z 段要置换");
        assert_eq!(kf.start, 8192, "z 段首 = q|k|v 之后");
        let kf = kv
            .key_facts(
                &set,
                "model.language_model.layers.0.mlp.experts.5.up_proj.weight",
            )
            .unwrap();
        assert_eq!((kf.rows, kf.expert), (512, Some(5)));
        let kf = kv
            .key_facts(
                &set,
                "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight",
            )
            .unwrap();
        assert!(kf.native, "F32 norm 是原生型");
        // 1-D 张量：rows = 1、inner = 8192（GGML ne[0]）
        assert_eq!((kf.rows, kf.inner), (1, 8192));
        // ssm_out 列置换表：nv×hd 项 u32，首项 0、末项自洽
        let perm_bytes = col_perm_bytes(&kv);
        assert_eq!(perm_bytes.len(), 4096 * 4, "Qwen4: 32 头 × 128 维");
        let first =
            u32::from_le_bytes([perm_bytes[0], perm_bytes[1], perm_bytes[2], perm_bytes[3]]);
        assert_eq!(first, 0);
        // 表必须是 0..NV 头的完整排列（按头块校验：每 hd 项一组）
        let mut heads: Vec<u32> = (0..kv.ssm_time_step_rank)
            .map(|g| {
                let i = g * kv.ssm_state_size * 4;
                u32::from_le_bytes([
                    perm_bytes[i],
                    perm_bytes[i + 1],
                    perm_bytes[i + 2],
                    perm_bytes[i + 3],
                ]) / kv.ssm_state_size as u32
            })
            .collect();
        heads.sort_unstable();
        assert_eq!(
            heads,
            (0..kv.ssm_time_step_rank as u32).collect::<Vec<_>>(),
            "头排列完整"
        );
        // 专家 3D 连续性（gate/up/down 三张都要过）
        for proj in ["gate", "up", "down"] {
            let ef = kv.expert_facts(&set, 0, proj).expect("专家事实");
            assert_eq!(ef.experts, 256);
            assert_eq!(ef.expert_bytes * ef.experts, {
                let (_, t) = set.tensor(&ef.phys).unwrap();
                t.nbytes as usize
            });
        }
        // down 的 ff 是 hidden（[512,2048,256]），gate/up 的 ff 是 512
        assert_eq!(kv.expert_facts(&set, 0, "down").unwrap().ff, 2048);
        assert_eq!(kv.expert_facts(&set, 0, "gate").unwrap().ff, 512);
        // **专家逐投影型**（专家核的实例集由此定；40 层同型是常态）
        {
            let mut sig = None;
            for layer in [0usize, 1, 3, 39] {
                let tys = (
                    kv.expert_facts(&set, layer, "gate").unwrap().ty,
                    kv.expert_facts(&set, layer, "up").unwrap().ty,
                    kv.expert_facts(&set, layer, "down").unwrap().ty,
                );
                eprintln!("[expert-ty] layer {layer}: gate/up/down = {:?}", tys);
                assert_eq!(tys.0, tys.1, "gate/up 应同型（fused 核的前提；异型走两发）");
                if let Some(s) = sig {
                    assert_eq!(s, tys, "专家型跨层不一致（layer {layer}）");
                } else {
                    sig = Some(tys);
                }
            }
        }
        // 键映射：模型侧真实键 → GGUF 名（逐项在文件里存在）
        let cases: &[(&str, &str, Option<usize>)] = &[
            (
                "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
                "blk.0.attn_qkv_gate",
                None,
            ),
            (
                "model.language_model.layers.0.linear_attn.in_proj_z.weight",
                "blk.0.attn_qkv_gate",
                None,
            ),
            (
                "model.language_model.layers.0.linear_attn.in_proj_a.weight",
                "blk.0.ssm_beta_alpha",
                None,
            ),
            (
                "model.language_model.layers.0.linear_attn.out_proj.weight",
                "blk.0.ssm_out",
                None,
            ),
            (
                "model.language_model.layers.0.linear_attn.A_log",
                "blk.0.ssm_a",
                None,
            ),
            (
                "model.language_model.layers.0.linear_attn.dt_bias",
                "blk.0.ssm_dt",
                None,
            ),
            (
                "model.language_model.layers.0.linear_attn.conv1d.weight",
                "blk.0.ssm_conv1d",
                None,
            ),
            (
                "model.language_model.layers.0.linear_attn.norm.weight",
                "blk.0.ssm_norm",
                None,
            ),
            (
                "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight",
                "blk.0.hc_attn_norm",
                None,
            ),
            (
                "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight",
                "blk.0.hc_attn_down_inject",
                None,
            ),
            (
                "model.language_model.layers.0.mlp.experts.7.gate_proj.weight",
                "blk.0.ffn_gate_exps",
                Some(7),
            ),
            (
                "model.language_model.layers.0.mlp.shared_expert.up_proj.weight",
                "blk.0.ffn_up_shexp",
                None,
            ),
            (
                "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
                "output_hc_down",
                None,
            ),
            ("lm_head.weight", "output", None),
            (
                "model.language_model.embed_tokens.weight",
                "token_embd",
                None,
            ),
        ];
        // 逐键计划表（P0 件）：量化型 → Gguf(ty)，原生型 → F16，未知 → unresolved
        let plan = Qwen4GgufPlan::new(&set, &kv);
        use crate::module::PlanTable;
        assert_eq!(
            plan.plan_at(
                "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
                12288,
                2048
            ),
            QuantPlan::Gguf(GgmlTy::Q5K)
        );
        assert_eq!(
            plan.plan_at(
                "model.language_model.layers.0.mlp.experts.3.gate_proj.weight",
                512,
                2048
            ),
            QuantPlan::Gguf(GgmlTy::Iq4Xs)
        );
        assert_eq!(
            plan.plan_at(
                "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight",
                8192,
                1
            ),
            QuantPlan::F16,
            "F32 norm ⇒ f16 直读臂"
        );
        assert_eq!(
            plan.plan_at("lm_head.weight", 248320, 2048),
            QuantPlan::Gguf(GgmlTy::Q6K)
        );
        assert_eq!(plan.take_unresolved().len(), 0, "正常键不应进 unresolved");
        let _ = plan.plan_at("layers.0.no_such_weight.weight", 1, 1);
        assert_eq!(plan.take_unresolved().len(), 1, "未知键必须进 unresolved");
        // **端到端构造门**：用真 cfg + PlanSource::keyed 造整个 Qwen4Model（不碰设备），
        // 断言"模型问过的每个键都在 GGUF 里"（unresolved 必须为空）。
        {
            use crate::module::{KeyConvention, LlamaFamily, PlanSource, SourceFacts};
            let cfg = kv.to_qwen4_cfg().expect("cfg");
            let keys = LlamaFamily::new("model.language_model");
            // 抽一个代表性键核对约定拼法（PlanSource 内部就用这两口）
            assert_eq!(
                keys.layer_key(0, "linear_attn.in_proj_qkv"),
                "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
            );
            assert_eq!(
                keys.embed_key("weight"),
                "model.language_model.embed_tokens.weight"
            );
            let plan2 = Qwen4GgufPlan::new(&set, &kv);
            let src = PlanSource::keyed(
                &plan2,
                &keys,
                SourceFacts {
                    norm_baked_plus_one: true,        // 实测：GGUF 烘焙 +1
                    merged_segments_may_differ: true, // 逐张量型 ⇒ 融合键分段异型
                    ..SourceFacts::default()
                },
            );
            let model = crate::layers::qwen4::Qwen4Model::new_full_src(&cfg, src, false, None)
                .expect("按 GGUF 计划构造 Qwen4Model");
            assert_eq!(model.layers.len(), 40, "主干层数");
            // 未解析键门已由构造器自担（`new_full_src` 尾声响亮拒）⇒
            // 构造成功本身 = "模型问过的每个键都在 GGUF 里"。此处再打反向门：
            // 人为判缺一个键 ⇒ 构造必须 Err（禁静默落 F16）。
            {
                use std::cell::RefCell;
                struct MissingOne<'p, 'a> {
                    inner: &'p Qwen4GgufPlan<'a>,
                    missed: RefCell<Vec<String>>,
                }
                impl crate::module::PlanTable for MissingOne<'_, '_> {
                    fn plan_at(&self, k: &str, o: usize, i: usize) -> QuantPlan {
                        if k == "model.language_model.layers.0.gate_proj.weight" {
                            self.missed.borrow_mut().push(k.to_string());
                            return QuantPlan::F16;
                        }
                        self.inner.plan_at(k, o, i)
                    }
                    fn take_unresolved(&self) -> Vec<String> {
                        std::mem::take(&mut *self.missed.borrow_mut())
                    }
                }
                let bad = MissingOne {
                    inner: &plan2,
                    missed: RefCell::new(Vec::new()),
                };
                let src_bad = PlanSource::keyed(&bad, &keys, SourceFacts::GGUF);
                let err =
                    crate::layers::qwen4::Qwen4Model::new_full_src(&cfg, src_bad, false, None)
                        .err()
                        .expect("缺键必须响亮拒");
                let msg = format!("{err}");
                assert!(
                    msg.contains("未解析键") && msg.contains("layers.0.gate_proj"),
                    "错误文案应点名未解析键：{msg}"
                );
            }
        }
        for (hf_key, want, want_e) in cases {
            let g = kv
                .gguf_name_of(hf_key)
                .unwrap_or_else(|| panic!("未映射 {hf_key}"));
            assert_eq!(&g.name, want, "{hf_key}");
            assert_eq!(g.expert, *want_e, "{hf_key}");
            // 物理名必须真实存在（.weight / 裸键 / .bias 三种后缀）
            let phys = g.phys_name();
            assert!(set.tensor(&phys).is_some(), "文件里没有 {phys}");
        }
        // KV → Qwen4Cfg（M2 地基）：与 HF config 解析逐字段相等（四个派生常量除外）
        let hf = Qwen4Cfg::from_path(
            &std::path::Path::new(
                &std::env::var("OWL_QWEN4_CFG_DIR").expect("同设 OWL_QWEN4_CFG_DIR"),
            )
            .join("config.json"),
        )
        .expect("读 HF config");
        let mut gg = kv.to_qwen4_cfg().expect("KV→cfg");
        if let (Some(a), Some(b)) = (gg.text.ple.as_mut(), hf.text.ple.as_ref()) {
            a.ngram_vocab_size_base = b.ngram_vocab_size_base;
            a.seed = b.seed;
            a.split_ngram_parts = b.split_ngram_parts;
            a.vocab_pad_divisor = b.vocab_pad_divisor;
        }
        assert_eq!(
            gg.text,
            hf.text,
            "KV→cfg 与 HF config 不等（{:?}）",
            Qwen4GgufKv::derived_constants()
        );
        if hf.image_token_id.is_some() {
            assert_eq!(gg.image_token_id, hf.image_token_id);
        }
    }
}
