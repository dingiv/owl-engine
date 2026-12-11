//! **NaN 首现定位探针**（`OWL_QWEN4_NANPROBE`；2026-12-06 L4 落地）。
//!
//! 为什么单独成模块（而不是散在 `prefill_chunk` 里）：这套面只在诊断时开，
//! 但包含「句柄重建 / 有限性账 / tap 层号」三件独立逻辑 —— 塞进 chunk 主流程
//! 会让那个本来就长的函数再长 60 行（违反"不要写大长段函数"）。
//!
//! # 用法（三档，互斥）
//!
//! | 值 | 行为 |
//! |---|---|
//! | `1` | 只读回**已物化**的生产 hidden（零额外核，不掩病） |
//! | `taps` | 再把层间 tap 挂进**同一次 eval**（多核；已实测会掩住竞态） |
//! | `ple` | chunk 起点读回 PLE conv 状态 + 前两个 GDN 层的常驻状态 |
//!
//! # 两个铁律（都踩过）
//!
//! 1. **探针一律 `eprintln!`**：`log_*!` 宏在未开 `owl-shared/log` feature 的
//!    测试构建里是编译期整块剔除的（`if false`）—— 曾让 `[pf-ple]` 探针
//!    "三次一次没打"，白查一轮；
//! 2. **回读要自己重建句柄**：`TensorOps::of_block` 只带 `id`，句柄 `len = 0`
//!    （`eval_ops` 出来的 `Bytes` 长度是 0）⇒ 元素数必须取自**声明 shape**。

use owl_iface::contract::{Bytes, DeviceClient, Dtype, ModelError};
use owl_models::TensorOps;

/// 探针档位（每次读 env 一次；诊断面不计较这点开销）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Hidden,
    Taps,
    Ple,
}

impl Mode {
    pub(crate) fn get() -> Self {
        match owl_shared::env_reader::str("OWL_QWEN4_NANPROBE").as_deref() {
            None => Mode::Off,
            Some("") => Mode::Off,
            Some("taps") => Mode::Taps,
            Some("ple") => Mode::Ple,
            Some(_) => Mode::Hidden,
        }
    }

    pub(crate) fn on(self) -> bool {
        self != Mode::Off
    }
}

/// 一段 buffer 的有限性账：**非有限单独计数**，不许用 `min/max/min()` 把它们
/// 静默吞掉（NaN 会让 `f32::min` 直接跳过 —— 这正是 logit_dump 当年 `k=0` 的根）。
pub(crate) struct FiniteStats {
    pub n: usize,
    pub nonfinite: usize,
    pub min: f32,
    pub max: f32,
    pub fnv: u64,
}

pub(crate) fn stats(raw: &[u8], dt: Dtype) -> FiniteStats {
    let esz = dt.size_bytes();
    let mut s = FiniteStats {
        n: if esz == 0 { 0 } else { raw.len() / esz },
        nonfinite: 0,
        min: f32::INFINITY,
        max: f32::NEG_INFINITY,
        fnv: fnv1a64(raw),
    };
    for c in raw.chunks_exact(esz.max(1)) {
        let v = match dt {
            Dtype::F16 => half::f16::from_le_bytes([c[0], c[1]]).to_f32(),
            Dtype::BF16 => half::bf16::from_le_bytes([c[0], c[1]]).to_f32(),
            Dtype::F32 => f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
            // 只给有限性账用的 dtype 面：其它宽度不猜，响亮拒（不静默算错）。
            other => panic!("nanprobe: 未处理 dtype {other:?}"),
        };
        if v.is_finite() {
            s.min = s.min.min(v);
            s.max = s.max.max(v);
        } else {
            s.nonfinite += 1;
        }
    }
    if s.nonfinite == s.n {
        s.min = 0.0;
        s.max = 0.0;
    }
    s
}

/// 声明叶子 → 可回读的块句柄（元素数取**声明 shape**，不信句柄）。
pub(crate) fn block_of(t: &TensorOps, dt: Dtype) -> Option<Bytes> {
    let n: usize = t.shape().iter().product();
    let id = match owl_models::ops::PlanNode::op(t) {
        owl_models::ops::Op::Block { id } => *id,
        _ => return None,
    };
    Some(Bytes::new(id, n, dt, t.shape().len().max(1) as u8))
}

/// 读回一组块并拼成一行的账（`name=非有限/总数[min,max]`）。
///
/// 失败**上抛**（诊断面坏掉必须让人知道，不许静默缺行）。
pub(crate) async fn readback_line<D: DeviceClient>(
    face: &mut D,
    tag: &str,
    parts: &[(String, Bytes, Dtype)],
) -> Result<String, ModelError> {
    let mut line = format!("[nanprobe] {tag}");
    for (name, b, dt) in parts {
        let n = b.len;
        if n == 0 {
            line.push_str(&format!(" · {name}=空"));
            continue;
        }
        let mut buf = vec![0u8; n * dt.size_bytes()];
        face.dtoh(b, &mut buf).await?;
        let s = stats(&buf, *dt);
        // `@fnv` = 跨进程对指纹（当年就是靠它把"emb 逐位一致"钉死的）。
        line.push_str(&format!(
            " · {name}={}/{}[{:.2e},{:.2e}]@{:016x}",
            s.nonfinite, s.n, s.min, s.max, s.fnv
        ));
    }
    Ok(line)
}

/// **tap 范围**（诊断面）：`all`（缺省）/`mid`（只在中间块挂 tap）/`last`（只在末块）。
///
/// 存在理由：末块挂 tap 会给**同一次求值**多一个根（多一层竞技场别名），
/// 已实测能把 NaN 掩住；分块单侧挂 tap 是“把探针从嫌疑段上拿开”的最小手段。
pub(crate) fn taps_mid_on() -> bool {
    !matches!(
        owl_shared::env_reader::str("OWL_QWEN4_NANPROBE_TAPS_SCOPE").as_deref(),
        Some("last")
    )
}

pub(crate) fn taps_last_on() -> bool {
    !matches!(
        owl_shared::env_reader::str("OWL_QWEN4_NANPROBE_TAPS_SCOPE").as_deref(),
        Some("mid")
    )
}

/// tap 段名（顺序 = 生产根的 concat 顺序：`[final, tap…]`）。
///
/// `100+li` = **注入前**的四流之和（用来区分"层产出脏"与"注入本身脏"）。
pub(crate) fn tap_names(taps: Option<&[usize]>) -> Vec<String> {
    match taps {
        None => vec!["hidden".to_string()],
        Some(tid) => std::iter::once("final".to_string())
            .chain(tid.iter().map(|v| {
                if *v >= 100 {
                    format!("pre-l{}", v - 100)
                } else {
                    format!("l{v}")
                }
            }))
            .collect(),
    }
}

/// **tap 层号**（诊断面）：缺省 = 前 3 层 + 各自的注入前哨所（`[1,101,2,102,3,103]`）。
///
/// `OWL_QWEN4_NANPROBE_TAP_IDS=0,8,16,24,32,39` 可改（只认逗号分隔的非负整数；
/// 解析失败**响亮退缺省**并打印 —— 静默改层号会把归因带偏）。
/// 40 层的模型 tap id 必须 **< 层数**（40 ⇒ 最大 39）。
pub(crate) fn tap_ids() -> Vec<usize> {
    const DEFAULT: [usize; 6] = [1, 101, 2, 102, 3, 103];
    let Some(raw) = owl_shared::env_reader::str("OWL_QWEN4_NANPROBE_TAP_IDS") else {
        return DEFAULT.to_vec();
    };
    let mut out = Vec::new();
    for part in raw.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        match part.parse::<usize>() {
            Ok(v) => out.push(v),
            Err(e) => {
                eprintln!("[nanprobe] OWL_QWEN4_NANPROBE_TAP_IDS 解析失败({part}: {e})，退缺省");
                return DEFAULT.to_vec();
            }
        }
    }
    if out.is_empty() {
        return DEFAULT.to_vec();
    }
    out
}

/// 非有限分类计数 `(nan, inf)`。
fn nan_inf(raw: &[u8], dt: Dtype) -> (usize, usize) {
    let esz = dt.size_bytes().max(1);
    let (mut nan, mut inf) = (0usize, 0usize);
    for c in raw.chunks_exact(esz) {
        let (is_nan, is_inf) = match dt {
            Dtype::F16 => {
                let v = half::f16::from_le_bytes([c[0], c[1]]).to_f32();
                (v.is_nan(), v.is_infinite())
            }
            Dtype::BF16 => {
                let v = half::bf16::from_le_bytes([c[0], c[1]]).to_f32();
                (v.is_nan(), v.is_infinite())
            }
            Dtype::F32 => {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                (v.is_nan(), v.is_infinite())
            }
            other => panic!("nanprobe: 未处理 dtype {other:?}"),
        };
        if is_nan {
            nan += 1;
        } else if is_inf {
            inf += 1;
        }
    }
    (nan, inf)
}

/// **逐行 NaN 账**（诊断面；2026-12-16）：一块 `[R, row_elems]` 的输出
/// ⇒ 「坏行数 / 首个坏行 / 坏行连续段 / 非有限位型直方图」。
///
/// 为什么要位型：`0xFFFF`（0xFF 填充的 f16）与算术产出的 quiet NaN
/// (`0x7E00`±符号) 是两类完全不同的病 —— 前者 = "这块没写满"，
/// 后者 = "算出来就是 NaN"。没有这一列就分不开这两条路。
pub(crate) fn rows_line(tag: &str, raw: &[u8], dt: Dtype, row_elems: usize) -> String {
    let esz = dt.size_bytes().max(1);
    let row_bytes = row_elems * esz;
    if row_bytes == 0 || raw.is_empty() {
        return format!("[nanprobe] {tag} 空块");
    }
    let rows = raw.len() / row_bytes;
    let mut bad = vec![false; rows];
    let mut bits: std::collections::BTreeMap<u64, usize> = std::collections::BTreeMap::new();
    for (r, row) in raw.chunks_exact(row_bytes).enumerate() {
        let (n, i) = nan_inf(row, dt);
        if n + i > 0 {
            bad[r] = true;
        }
        // 位型直方图（只对非有限元素计；NaN 与 ±Inf 分开看靠 bit 值本身）
        for c in row.chunks_exact(esz) {
            let (is_bad, key) = match dt {
                Dtype::F16 | Dtype::BF16 => {
                    let v = if dt == Dtype::F16 {
                        half::f16::from_le_bytes([c[0], c[1]]).to_f32()
                    } else {
                        half::bf16::from_le_bytes([c[0], c[1]]).to_f32()
                    };
                    (
                        !v.is_finite(),
                        u64::from(u16::from_le_bytes([c[0], c[1]])),
                    )
                }
                _ => (
                    !f32::from_le_bytes([c[0], c[1], c[2], c[3]]).is_finite(),
                    u64::from(u32::from_le_bytes([c[0], c[1], c[2], c[3]])),
                ),
            };
            if is_bad {
                *bits.entry(key).or_insert(0) += 1;
            }
        }
    }
    let n_bad = bad.iter().filter(|b| **b).count();
    let (mut nan, mut inf) = (0usize, 0usize);
    for (k, c) in bits.iter() {
        // f16/bf16: 尾数非 0 ⇒ NaN;f32 同理（用判断代替再解一遍）
        let mant_mask = if dt.size_bytes() == 2 { 0x3ffu64 } else { 0x7f_ffff };
        if k & mant_mask != 0 {
            nan += c;
        } else {
            inf += c;
        }
    }
    let mut line = format!("[nanprobe] {tag} rows={rows} 坏={n_bad} nan={nan} inf={inf}");
    if n_bad == 0 {
        return line;
    }
    let first = bad.iter().position(|b| *b).unwrap_or(0);
    line.push_str(&format!(" 首个坏行={first}"));
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut r = 0usize;
    while r < rows {
        if bad[r] {
            let s = r;
            while r < rows && bad[r] {
                r += 1;
            }
            runs.push((s, r));
        } else {
            r += 1;
        }
    }
    let show = runs.len().min(6);
    line.push_str(" 段=");
    for (i, (a, b)) in runs.iter().take(show).enumerate() {
        if i > 0 {
            line.push(',');
        }
        line.push_str(&format!("{a}..{b}"));
    }
    if runs.len() > show {
        line.push_str(&format!("…(+{}段)", runs.len() - show));
    }
    // 位型 top-4（十六进制；先按计数降序）
    let mut v: Vec<(u64, usize)> = bits.into_iter().collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    line.push_str(" 位型=");
    for (i, (k, c)) in v.iter().take(4).enumerate() {
        if i > 0 {
            line.push(',');
        }
        line.push_str(&format!("{k:#x}×{c}"));
    }
    if v.len() > 4 {
        line.push_str(&format!("+{}种", v.len() - 4));
    }
    line
}

/// **分段逐行扫描一个根块**（诊断面）：`seg_rows` 行一段、每行 `row_elems`。
///
/// 段名由调用方给（tap 根 ⇒ `[final, l1, l2, …]`），段数取 `names.len()`。
/// 失败**上抛**（诊断面坏掉必须响亮）。
pub(crate) async fn scan_block<D: DeviceClient>(
    face: &mut D,
    tag: &str,
    blk: &Bytes,
    seg_rows: usize,
    row_elems: usize,
    names: &[String],
    dt: Dtype,
) -> Result<(), ModelError> {
    if blk.len == 0 || seg_rows == 0 || row_elems == 0 {
        eprintln!("[nanprobe] {tag} 空块/零几何，跳过");
        return Ok(());
    }
    let esz = dt.size_bytes();
    let mut buf = vec![0u8; blk.len * esz];
    face.dtoh(blk, &mut buf).await?;
    let seg_elems = seg_rows * row_elems;
    let seg_bytes = seg_elems * esz;
    let n_seg = names.len().max(1).min(buf.len() / seg_bytes.max(1));
    for (i, name) in names.iter().take(n_seg).enumerate() {
        let b0 = i * seg_bytes;
        let b1 = (b0 + seg_bytes).min(buf.len());
        eprintln!(
            "{}",
            rows_line(&format!("{tag}#{name}"), &buf[b0..b1], dt, row_elems)
        );
    }
    Ok(())
}

/// **一次读回的根块 → 按段统计**（段 = `(名字, 元素偏移, 元素数)`）。
///
/// 为什么不逐段 `dtoh`：块句柄不带偏移（`Bytes` 只有 id+len），逐段读会退化成
/// "整块重复读 N 次" —— 诊断面也不该这么贵。
pub(crate) fn line_from_slices(
    tag: &str,
    buf: &[u8],
    dt: Dtype,
    segs: &[(String, usize, usize)],
) -> String {
    let esz = dt.size_bytes().max(1);
    let mut line = format!("[nanprobe] {tag}");
    for (name, off, n) in segs {
        let (b0, b1) = (off * esz, (off + n) * esz);
        if b1 > buf.len() {
            line.push_str(&format!(" · {name}=越界({b0}..{b1}/{})", buf.len()));
            continue;
        }
        let st = stats(&buf[b0..b1], dt);
        line.push_str(&format!(
            " · {name}={}/{}[{:.2e},{:.2e}]",
            st.nonfinite, st.n, st.min, st.max
        ));
    }
    line
}

/// FNV-1a 64（与全仓同一套散列，便于跨日志对指纹）。
fn fnv1a64(raw: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in raw {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x1_0000_01b3);
    }
    h
}
