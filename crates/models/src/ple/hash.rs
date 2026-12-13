//! n-gram id 生成 —— `Qwen4ExpNGramEmbedding` 的整数域移植。
//!
//! 逐行对应 vLLM:
//! - `_splitmix64` / `_is_prime_64` / `_nth_prime_after`;
//! - `_make_layer_multipliers` / `_make_vocab_layout`;
//! - `compute_ngram_ids` 的 CPU 路径(`_shift_precompute` + `_shift_apply`
//!   折叠成一次反向扫描;语义逐位相同)。
//!
//! **整数语义**:PyTorch int64 乘法溢出 = 二补码回绕 ⇒
//! `i64::wrapping_mul`;`torch.remainder` 对正除数是 floored ⇒
//! `i64::rem_euclid`。两者合起来与 Triton 内核的「remainder < 0 再加 size」
//! 修法一致。

use crate::contract::ModelError;

use super::config::PleCfg;

const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
const PLE_LAYER_PRIME: u64 = 10_007;

/// 一层的 hash 表布局(与 checkpoint 的 3 个 I64 buffer 同构)。
///
/// - `multipliers`:`[ngram_size]`,splitmix64 派生的奇数乘子;
/// - `sizes` / `offsets`:`[ngram_heads]`,每个 head 的 prime 桶大小与
///   全局行偏移(offsets 连续、首项 0);
/// - `total_rows` = 最后一个 offset + size。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NgramLayout {
    multipliers: Vec<i64>,
    sizes: Vec<u64>,
    offsets: Vec<u64>,
    total_rows: u64,
}

impl NgramLayout {
    /// 从 checkpoint 自带的三块 buffer 构造(推荐:装载期直接读权重,
    /// 不重新算 prime;重算只用于合成/测试)。
    pub fn from_checkpoint(
        multipliers: &[i64],
        sizes: &[i64],
        offsets: &[i64],
        ngram_size: usize,
    ) -> Result<Self, ModelError> {
        if multipliers.len() != ngram_size {
            return Err(ModelError::Msg(format!(
                "PLE layout: multipliers 长度 {} ≠ ngram_size {ngram_size}",
                multipliers.len()
            )));
        }
        if multipliers.iter().any(|&m| m <= 0) {
            return Err(ModelError::Msg(
                "PLE layout: multipliers 必须全为正奇数".into(),
            ));
        }
        if sizes.is_empty() || sizes.len() != offsets.len() {
            return Err(ModelError::Msg(format!(
                "PLE layout: sizes/offsets 长度不一致或为空({} vs {})",
                sizes.len(),
                offsets.len()
            )));
        }
        if offsets[0] != 0 {
            return Err(ModelError::Msg(format!(
                "PLE layout: offsets[0] 必须为 0,得到 {}",
                offsets[0]
            )));
        }
        let mut cursor = 0u64;
        for i in 0..sizes.len() {
            if sizes[i] <= 0 {
                return Err(ModelError::Msg(format!("PLE layout: sizes[{i}] 必须 > 0")));
            }
            if offsets[i] as u64 != cursor {
                return Err(ModelError::Msg(format!(
                    "PLE layout: offsets[{i}]={} 不连续(应为 {cursor})",
                    offsets[i]
                )));
            }
            cursor = cursor
                .checked_add(sizes[i] as u64)
                .ok_or_else(|| ModelError::Msg("PLE layout: 总行数溢出 u64".into()))?;
        }
        Ok(Self {
            multipliers: multipliers.to_vec(),
            sizes: sizes.iter().map(|&s| s as u64).collect(),
            offsets: offsets.iter().map(|&o| o as u64).collect(),
            total_rows: cursor,
        })
    }

    /// 从配置重算(splitmix64 + prime 分桶)。合成权重 / 黄金门用。
    pub fn synthesize(cfg: &PleCfg) -> Result<Self, ModelError> {
        cfg.validate()?;
        let multipliers = make_layer_multipliers(
            cfg.ngram_size,
            cfg.unigram_vocab_size,
            cfg.seed,
            cfg.dense_layer_id,
        )?;
        let (sizes, offsets, total_rows) = make_vocab_layout(
            cfg.ngram_vocab_size_base,
            cfg.ngram_heads(),
            cfg.dense_layer_id,
        )?;
        Ok(Self {
            multipliers,
            sizes,
            offsets,
            total_rows,
        })
    }

    pub fn multipliers(&self) -> &[i64] {
        &self.multipliers
    }

    pub fn sizes(&self) -> &[u64] {
        &self.sizes
    }

    pub fn offsets(&self) -> &[u64] {
        &self.offsets
    }

    pub fn total_rows(&self) -> u64 {
        self.total_rows
    }

    pub fn ngram_heads(&self) -> usize {
        self.sizes.len()
    }

    /// 按 checkpoint 的 `make_ngram_vocab_size_divisible_by` 向上取整。
    pub fn padded_rows(&self, divisor: usize) -> Result<u64, ModelError> {
        if divisor == 0 {
            return Err(ModelError::Msg("PLE layout: divisor 必须 > 0".into()));
        }
        let d = divisor as u64;
        self.total_rows
            .checked_add(d - 1)
            .map(|v| v / d * d)
            .ok_or_else(|| ModelError::Msg("PLE layout: padded rows 溢出 u64".into()))
    }
}

/// 生成每个 token 的 n-gram id(`[tokens × ngram_heads]`,行优先)。
///
/// - `tokens`:本步所有请求的 token,按 `qsl` 连续拼接;
/// - `qsl`:`[num_reqs + 1]`,首项 0、末项 = tokens.len(),单调不减;
/// - `context`:`[num_reqs × context_len]`,每请求在本步之前的
///   `ngram_size - 1` 个 token(初始化时填 eos)。
pub fn ngram_ids(
    cfg: &PleCfg,
    layout: &NgramLayout,
    tokens: &[u32],
    qsl: &[u32],
    context: &[u32],
) -> Result<Vec<u64>, ModelError> {
    cfg.validate()?;
    if layout.ngram_heads() != cfg.ngram_heads() {
        return Err(ModelError::Msg(format!(
            "PLE ids: layout heads={} ≠ cfg heads={}",
            layout.ngram_heads(),
            cfg.ngram_heads()
        )));
    }
    if qsl.len() < 2 {
        return Err(ModelError::Msg("PLE ids: qsl 至少 [0, n]".into()));
    }
    if qsl[0] != 0 {
        return Err(ModelError::Msg(format!(
            "PLE ids: qsl[0] 必须为 0,得到 {}",
            qsl[0]
        )));
    }
    if qsl[qsl.len() - 1] as usize != tokens.len() {
        return Err(ModelError::Msg(format!(
            "PLE ids: qsl 末项 {} ≠ tokens.len() {}",
            qsl[qsl.len() - 1],
            tokens.len()
        )));
    }
    if qsl.windows(2).any(|w| w[0] > w[1]) {
        return Err(ModelError::Msg("PLE ids: qsl 必须单调不减".into()));
    }
    let num_reqs = qsl.len() - 1;
    let ctx_len = cfg.context_len();
    if context.len() != num_reqs * ctx_len {
        return Err(ModelError::Msg(format!(
            "PLE ids: context 长度 {} ≠ num_reqs({num_reqs}) × ctx_len({ctx_len})",
            context.len()
        )));
    }

    let heads = cfg.ngram_heads();
    let hpn = cfg.heads_per_ngram;
    let eos = cfg.eos_token_id as i64;
    let mut out = Vec::with_capacity(tokens.len() * heads);

    for (pos, &token) in tokens.iter().enumerate() {
        // 本 token 所属请求(空请求的边界会自然跳过)。
        let req = qsl
            .partition_point(|&x| (x as usize) <= pos)
            .checked_sub(1)
            .ok_or_else(|| ModelError::Msg("PLE ids: qsl 无法定位请求(内部错)".into()))?;
        if req >= num_reqs {
            return Err(ModelError::Msg(format!(
                "PLE ids: 位置 {pos} 落到请求外(qsl={qsl:?})"
            )));
        }
        let start = qsl[req] as usize;
        let col = pos - start;
        let ctx = &context[req * ctx_len..(req + 1) * ctx_len];

        // `source(s)` = 当前 token 往回第 s 个前驱;超出本步 chunk 时读 context。
        let source = |s: usize| -> u32 {
            if s <= col {
                tokens[pos - s]
            } else {
                // s <= ngram_size-1 = ctx_len;索引必在 [0, ctx_len)。
                ctx[ctx_len + col - s]
            }
        };

        // vLLM 的 previous_eos 不含当前 token:当前 token 本身是 EOS
        // 时,它的前驱仍然有效;只有**前驱**出现 EOS 才截断更老的位置。
        let mut boundary = false;
        for ngram in 2..=cfg.ngram_size {
            let mut mixed = (token as i64).wrapping_mul(layout.multipliers[0]);
            for s in 1..ngram {
                let value = if boundary {
                    eos
                } else {
                    let v = source(s) as i64;
                    if v == eos {
                        boundary = true;
                    }
                    v
                };
                mixed ^= value.wrapping_mul(layout.multipliers[s]);
            }
            let head_start = (ngram - 2) * hpn;
            for h in head_start..head_start + hpn {
                let size = layout.sizes[h] as i64;
                let id = mixed.rem_euclid(size) as u64 + layout.offsets[h];
                out.push(id);
            }
        }
    }
    Ok(out)
}

fn splitmix64(value: u64) -> u64 {
    let mut v = value.wrapping_add(SPLITMIX_GAMMA);
    v = (v ^ (v >> 30)).wrapping_mul(SPLITMIX_M1);
    v = (v ^ (v >> 27)).wrapping_mul(SPLITMIX_M2);
    v ^ (v >> 31)
}

fn mul_mod(a: u64, b: u64, m: u64) -> u64 {
    ((a as u128 * b as u128) % m as u128) as u64
}

fn mod_pow(mut base: u64, mut exp: u64, m: u64) -> u64 {
    let mut acc = 1u64;
    base %= m;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = mul_mod(acc, base, m);
        }
        base = mul_mod(base, base, m);
        exp >>= 1;
    }
    acc
}

/// Miller–Rabin(确定性基集,覆盖 u64 全域)。
fn is_prime_u64(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    for &p in &[2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37] {
        if n.is_multiple_of(p) {
            return n == p;
        }
    }
    let mut d = n - 1;
    let mut s = 0u32;
    while d.is_multiple_of(2) {
        d /= 2;
        s += 1;
    }
    for &a in &[2u64, 325, 9_375, 28_178, 450_775, 9_780_504, 1_795_265_022] {
        if a.is_multiple_of(n) {
            continue;
        }
        let mut x = mod_pow(a, d, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        let mut composite = true;
        for _ in 0..s.saturating_sub(1) {
            x = mul_mod(x, x, n);
            if x == n - 1 {
                composite = false;
                break;
            }
        }
        if composite {
            return false;
        }
    }
    true
}

/// 严格大于 `start` 的第 `count` 个素数。
fn nth_prime_after(start: u64, count: usize) -> Result<u64, ModelError> {
    if count == 0 {
        return Err(ModelError::Msg("PLE prime: count 必须 > 0".into()));
    }
    if count > 4096 {
        return Err(ModelError::Msg(format!(
            "PLE prime: count={count} 过大(>4096)"
        )));
    }
    let mut prime = start;
    for _ in 0..count {
        let mut candidate = prime
            .checked_add(1)
            .ok_or_else(|| ModelError::Msg("PLE prime: 候选溢出 u64".into()))?;
        if candidate <= 2 {
            prime = 2;
            continue;
        }
        if candidate % 2 == 0 {
            candidate += 1;
        }
        while !is_prime_u64(candidate) {
            candidate = candidate
                .checked_add(2)
                .ok_or_else(|| ModelError::Msg("PLE prime: 候选溢出 u64".into()))?;
        }
        prime = candidate;
    }
    Ok(prime)
}

fn make_layer_multipliers(
    ngram_size: usize,
    unigram_vocab_size: u64,
    seed: u64,
    dense_layer_id: usize,
) -> Result<Vec<i64>, ModelError> {
    if unigram_vocab_size == 0 {
        return Err(ModelError::Msg(
            "PLE hash: unigram_vocab_size 必须 > 0".into(),
        ));
    }
    let max_multiplier = ((1u64 << 63) - 1) / unigram_vocab_size;
    if max_multiplier == 0 {
        return Err(ModelError::Msg(
            "PLE hash: unigram_vocab_size 过大,乘子上界为 0".into(),
        ));
    }
    let half_bound = (max_multiplier / 2).max(1);
    let base_seed = seed.wrapping_add(PLE_LAYER_PRIME.wrapping_mul(dense_layer_id as u64));
    let mut out = Vec::with_capacity(ngram_size);
    for index in 0..ngram_size {
        let value = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul((index + 1) as u64));
        let m = 2 * (splitmix64(value) % half_bound) + 1;
        out.push(m as i64);
    }
    Ok(out)
}

fn make_vocab_layout(
    ngram_vocab_size_base: u64,
    ngram_heads: usize,
    dense_layer_id: usize,
) -> Result<(Vec<u64>, Vec<u64>, u64), ModelError> {
    if ngram_vocab_size_base == 0 {
        return Err(ModelError::Msg(
            "PLE layout: ngram_vocab_size_base 必须 > 0".into(),
        ));
    }
    let mut sizes = Vec::with_capacity(ngram_heads);
    let mut offsets = Vec::with_capacity(ngram_heads);
    let mut offset = 0u64;
    for local_head in 0..ngram_heads {
        let global_head = dense_layer_id
            .checked_mul(ngram_heads)
            .and_then(|v| v.checked_add(local_head))
            .ok_or_else(|| ModelError::Msg("PLE layout: global head 溢出".into()))?;
        let size = nth_prime_after(ngram_vocab_size_base - 1, global_head + 1)?;
        sizes.push(size);
        offsets.push(offset);
        offset = offset
            .checked_add(size)
            .ok_or_else(|| ModelError::Msg("PLE layout: 总行数溢出 u64".into()))?;
    }
    Ok((sizes, offsets, offset))
}

#[cfg(test)]
mod tests {
    /// 临时探针（2026-12-05）：官方 Qwen4 布局 vs checkpoint buffer。
    #[test]
    fn probe_official_layout_matches_checkpoint_if_env() {
        let Ok(path) = std::env::var("OWL_QWEN4_CONFIG") else {
            return;
        };
        let dir = std::path::Path::new(&path).parent().unwrap();
        let cfg = crate::formats::qwen4::Qwen4Cfg::from_path(std::path::Path::new(&path)).unwrap();
        let ple = cfg.text.ple.as_ref().expect("ple");
        let syn = super::NgramLayout::synthesize(ple).unwrap();
        let t0 = std::time::Instant::now();
        let ck = crate::formats::qwen4::load::load_ple_layout(dir, &cfg).unwrap();
        eprintln!(
            "[ple-layout] load_ple_layout {:.2}s",
            t0.elapsed().as_secs_f32()
        );
        eprintln!("syn sizes {:?}", &syn.sizes()[..4]);
        eprintln!("ck  sizes {:?}", &ck.sizes()[..4]);
        eprintln!("syn mult {:?}", syn.multipliers());
        eprintln!("ck  mult {:?}", ck.multipliers());
        assert_eq!(syn.sizes(), ck.sizes(), "sizes 不一致");
        assert_eq!(syn.offsets(), ck.offsets(), "offsets 不一致");
        assert_eq!(syn.multipliers(), ck.multipliers(), "multipliers 不一致");
    }

    use super::*;
    use serde_json::Value;

    fn golden() -> Value {
        serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/ple_golden.json"
        )))
        .expect("golden json")
    }

    fn golden_cfg(v: &Value) -> PleCfg {
        let c = &v["config"];
        let heads = (c["ngram_size"].as_u64().unwrap() as usize - 1)
            * c["heads_per_ngram"].as_u64().unwrap() as usize;
        PleCfg {
            layer_index: 1,
            dense_layer_id: c["ple_layer_id"].as_u64().unwrap() as usize,
            ngram_size: c["ngram_size"].as_u64().unwrap() as usize,
            heads_per_ngram: c["heads_per_ngram"].as_u64().unwrap() as usize,
            ngram_vocab_size_base: c["ngram_vocab_size_base"].as_u64().unwrap(),
            unigram_vocab_size: c["unigram_vocab_size"].as_u64().unwrap(),
            seed: c["seed"].as_u64().unwrap(),
            ple_embed_dim: c["head_dim"].as_u64().unwrap() as usize * heads,
            hc_count: 1,
            hidden_size: 4,
            conv_kernel_size: 1,
            eos_token_id: c["eos_token_id"].as_u64().unwrap() as u32,
            split_ngram_parts: 1,
            vocab_pad_divisor: 1,
        }
    }

    fn u32s(v: &Value) -> Vec<u32> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect()
    }

    #[test]
    fn synthesized_layout_matches_golden() {
        let g = golden();
        let cfg = golden_cfg(&g);
        let layout = NgramLayout::synthesize(&cfg).unwrap();
        let want = &g["layout"];
        let mult: Vec<i64> = want["multipliers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_i64().unwrap())
            .collect();
        let sizes: Vec<u64> = want["head_sizes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap())
            .collect();
        let offsets: Vec<u64> = want["head_offsets"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap())
            .collect();
        assert_eq!(layout.multipliers(), &mult[..]);
        assert_eq!(layout.sizes(), &sizes[..]);
        assert_eq!(layout.offsets(), &offsets[..]);
        assert_eq!(layout.total_rows(), want["total_rows"].as_u64().unwrap());
    }

    #[test]
    fn flash_next_layout_pads_to_checkpoint_shard_rows() {
        // 官方 config: ng=3, hpn=8, base=20M, pad divisor=128;
        // 128 个 shard × 2,500,012 行 = 320,001,536。
        let text: Value = serde_json::from_str(
            r#"{
                "ple_layer_ids":[2], "ngram_size":3, "heads_per_ngram":8,
                "ngram_vocab_size_base":20000000, "vocab_size":248320,
                "ple_embed_dim":2560, "hc_count":4, "hidden_size":2560,
                "ple_conv_kernel_size":4, "eos_token_id":248044,
                "split_ngram_parts":128,
                "make_ngram_vocab_size_divisible_by":128
            }"#,
        )
        .unwrap();
        let cfg = PleCfg::from_text_config(&text, 2, 0).unwrap();
        let layout = NgramLayout::synthesize(&cfg).unwrap();
        assert_eq!(layout.total_rows(), 320_001_446);
        assert_eq!(layout.padded_rows(128).unwrap(), 320_001_536);
        assert_eq!(layout.padded_rows(128).unwrap() / 128, 2_500_012);
    }

    /// 官方 Qwen3.8-Flash-Next checkpoint 自带的三块 hash buffer
    /// (HTTP Range 拉取,`ple_flash_next_hash.json`)必须与合成结果逐值一致。
    #[test]
    fn flash_next_checkpoint_buffers_match_synthesis() {
        let text: Value = serde_json::from_str(
            r#"{
                "ple_layer_ids":[2], "ngram_size":3, "heads_per_ngram":8,
                "ngram_vocab_size_base":20000000, "vocab_size":248320,
                "ple_embed_dim":2560, "hc_count":4, "hidden_size":2560,
                "ple_conv_kernel_size":4, "eos_token_id":248044,
                "split_ngram_parts":128,
                "make_ngram_vocab_size_divisible_by":128
            }"#,
        )
        .unwrap();
        let cfg = PleCfg::from_text_config(&text, 2, 0).unwrap();
        let layout = NgramLayout::synthesize(&cfg).unwrap();
        let f: Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/ple_flash_next_hash.json"
        )))
        .unwrap();
        let i64s = |v: &Value| -> Vec<i64> {
            v.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_i64().unwrap())
                .collect()
        };
        let mult = i64s(&f["multipliers"]);
        let sizes = i64s(&f["head_sizes"]);
        let offsets = i64s(&f["head_offsets"]);
        assert_eq!(layout.multipliers(), &mult[..]);
        assert_eq!(
            layout.sizes(),
            &sizes.iter().map(|&x| x as u64).collect::<Vec<_>>()[..]
        );
        assert_eq!(
            layout.offsets(),
            &offsets.iter().map(|&x| x as u64).collect::<Vec<_>>()[..]
        );
        assert_eq!(layout.total_rows(), f["total_rows"].as_u64().unwrap());
        // checkpoint 原样三块 buffer 也必须被 `from_checkpoint` 接受。
        let again = NgramLayout::from_checkpoint(&mult, &sizes, &offsets, cfg.ngram_size).unwrap();
        assert_eq!(again, layout);
    }

    #[test]
    fn ngram_ids_match_vllm_golden() {
        let g = golden();
        let cfg = golden_cfg(&g);
        let layout = NgramLayout::synthesize(&cfg).unwrap();
        for case in g["id_cases"].as_array().unwrap() {
            let mut tokens = Vec::new();
            for row in case["tokens"].as_array().unwrap() {
                tokens.extend(u32s(row));
            }
            let qsl = u32s(&case["qsl"]);
            let mut context = Vec::new();
            for row in case["context"].as_array().unwrap() {
                context.extend(u32s(row));
            }
            let got = ngram_ids(&cfg, &layout, &tokens, &qsl, &context)
                .unwrap_or_else(|e| panic!("{}: {e}", case["name"]));
            let want: Vec<u64> = case["expected"]
                .as_array()
                .unwrap()
                .iter()
                .flat_map(|row| row.as_array().unwrap())
                .map(|x| x.as_u64().unwrap())
                .collect();
            assert_eq!(
                got, want,
                "case {} tokens={tokens:?} qsl={qsl:?} context={context:?}",
                case["name"]
            );
        }
    }

    #[test]
    fn checkpoint_layout_roundtrip() {
        let g = golden();
        let cfg = golden_cfg(&g);
        let layout = NgramLayout::synthesize(&cfg).unwrap();
        let mult = layout.multipliers().to_vec();
        let sizes: Vec<i64> = layout.sizes().iter().map(|&x| x as i64).collect();
        let offsets: Vec<i64> = layout.offsets().iter().map(|&x| x as i64).collect();
        let again = NgramLayout::from_checkpoint(&mult, &sizes, &offsets, cfg.ngram_size).unwrap();
        assert_eq!(again, layout);
    }

    #[test]
    fn rejects_bad_layout_and_qsl() {
        let g = golden();
        let cfg = golden_cfg(&g);
        let layout = NgramLayout::synthesize(&cfg).unwrap();
        let mut offsets: Vec<i64> = layout.offsets().iter().map(|&x| x as i64).collect();
        offsets[1] += 1;
        let sizes: Vec<i64> = layout.sizes().iter().map(|&x| x as i64).collect();
        assert!(NgramLayout::from_checkpoint(
            layout.multipliers(),
            &sizes,
            &offsets,
            cfg.ngram_size
        )
        .is_err());

        let tokens = [1u32, 2, 3];
        let layout = NgramLayout::synthesize(&cfg).unwrap();
        assert!(ngram_ids(&cfg, &layout, &tokens, &[0, 2], &[0, 0]).is_err());
        assert!(ngram_ids(&cfg, &layout, &tokens, &[0, 3], &[0]).is_err());
    }
}
