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

/// tap 段名（顺序 = 生产根的 concat 顺序：`[final, tap…]`）。
///
/// `100+li` = **注入前**的四流之和（用来区分"层产出脏"与"注入本身脏"）。
pub(crate) fn tap_names(taps: Option<&[usize; 6]>) -> Vec<String> {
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
