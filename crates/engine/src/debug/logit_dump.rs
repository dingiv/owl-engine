//! **逐步 logits top-K 落盘**（`[probes] logit_dump = "<path>"`；JSONL）。
//!
//! 为什么单独开一个口而不用 `[probes] debug` 的 `logits-dump`：后者只有
//! **piece 文本 + 2 位小数** —— 同形 piece（带前导空格与否）会撞车，0.1 量级
//! 的差异被四舍五入抹平，跨实现对拍**只能看不能算**（Spark SWA 分区重叠案
//! 就是这么绕了一圈）。本口落 **id + f32 值**，与 HF `output_scores` 直接对齐。
//!
//! 纪律：
//! - 纯诊断面 —— 关档（空串）时调用方先问 [`LogitDump::off`]，热路径零成本；
//! - 写失败**不许静默**：返回 `Err` 由调用方 `?` 上抛（诊断面坏掉要让人知道，
//!   否则一整轮证据是残缺的却看不出来）；
//! - 只做**追加**：`create + append`，一次一行，不持有文件句柄跨相位
//!   （引擎可能被 `--check`/多 rank 复用，长持句柄 = 隐式全局状态）。
//!
//! 每行 schema（消费端 = `tools/fixture/hf_oracle/`）：
//!
//! ```json
//! {"phase":"prefill|decode","boot":12,"turn":9,"step":3,"pos":648,"k":32,
//!  "top":[[1046,-0.53712],…]}
//! ```
//!
//! - `top` 已按值降序；`pos` = 产出这份 logits 的行在序列里的 token 下界
//!   （prefill 末行 = `base+t-1`；decode 给 `-1`，由 `step` + prompt 长度推）。
//! - `boot` = 引擎实例序号（`boot.seq`）：**TP2 两 rank 各自追加同一文件**，
//!   靠它区分是谁写的（比 `turn` 更稳：peer 侧无 turn 语义）。
//! - ⚠️ 词表切档（TP `head_split`）下，**prefill 行是本 rank 半表的局部 id**；
//!   decode 路走 host 拼接全表 ⇒ 全局 id。要 TP 首 token 的对拍，请用 decode 路口径。

use owl_iface::contract::ModelError;

/// 每行落多少个候选（覆盖 near-tie + 尾候选 rank 对照）。
pub(crate) const LOGIT_DUMP_TOPK: usize = 32;

/// 落盘口（boot 期定形，运行期只读）。
pub(crate) struct LogitDump {
    path: Option<String>,
}

impl LogitDump {
    /// 空串 = 关（与 `[probes] q_dump` 同律）。
    pub(crate) fn from_cfg(path: &str) -> Self {
        Self {
            path: (!path.is_empty()).then(|| path.to_string()),
        }
    }

    /// 关档 = 调用方跳过（含**不读 logits 槽**，那份 D2H 是真税）
    pub(crate) fn off(&self) -> bool {
        self.path.is_none()
    }

    /// f32 全表 → top-K（值降序；非有限值不进 top，但**计入账**）。
    pub(crate) fn topk_f32(logits: &[f32]) -> (Vec<(u32, f32)>, Scan) {
        let scan = Scan::of_f32(logits);
        let mut v: Vec<(f32, u32)> = logits
            .iter()
            .enumerate()
            .filter(|(_, x)| x.is_finite())
            .map(|(i, &x)| (x, i as u32))
            .collect();
        take_top(&mut v);
        (v.into_iter().map(|(x, i)| (i, x)).collect(), scan)
    }

    /// f16 小端字节（prefill 末块的 logits 根）→ top-K。
    ///
    /// **非有限值不许静默丢**（2026-12-06 L4）：`k=0` 的现场就是"整行 NaN
    /// 被 filter 干净 ⇒ top 为空"，而落盘里看不出任何异常 —— 账必须随行走。
    pub(crate) fn topk_f16(bytes: &[u8]) -> (Vec<(u32, f32)>, Scan) {
        let vals: Vec<f32> = bytes
            .chunks_exact(2)
            .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect();
        let scan = Scan::of_f32(&vals);
        let mut v: Vec<(f32, u32)> = vals
            .iter()
            .enumerate()
            .filter(|(_, x)| x.is_finite())
            .map(|(i, &x)| (x, i as u32))
            .collect();
        take_top(&mut v);
        (v.into_iter().map(|(x, i)| (i, x)).collect(), scan)
    }

    /// 追加一行。`top` 必须已按值降序（由本模块的 topk_* 产出）。
    #[allow(clippy::too_many_arguments)] // 显式参数按契约展开
    pub(crate) fn record(
        &self,
        phase: &str,
        boot: u64,
        turn: i64,
        step: i64,
        pos: i64,
        top: &[(u32, f32)],
        scan: Scan,
    ) -> Result<(), ModelError> {
        let Some(path) = self.path.as_deref() else {
            return Err(ModelError::Msg(format!(
                "logit_dump::record 在关档被调用(phase={phase}) —— 调用方漏了 off() 门"
            )));
        };
        let mut line = format!(
            "{{\"phase\":\"{phase}\",\"boot\":{boot},\"turn\":{turn},\"step\":{step},\
             \"pos\":{pos},\"k\":{},\"n\":{},\"nan\":{},\"pinf\":{},\"ninf\":{},\
             \"min\":{},\"max\":{},\"top\":[",
            top.len(),
            scan.n,
            scan.nan,
            scan.pinf,
            scan.ninf,
            scan.min,
            scan.max,
        );
        for (i, (id, v)) in top.iter().enumerate() {
            if i > 0 {
                line.push(',');
            }
            line.push_str(&format!("[{id},{v:.5}]"));
        }
        line.push_str("]}\n");
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .map_err(|e| ModelError::Msg(format!("logit_dump 打开 {path} 失败: {e}")))?;
        f.write_all(line.as_bytes())
            .map_err(|e| ModelError::Msg(format!("logit_dump 写 {path} 失败: {e}")))?;
        Ok(())
    }
}

/// **一行 logits 的有限性账**（随 `top` 一起落盘）。
///
/// `min/max` 只统计有限值；全非有限时给 NaN（字面量 `NaN` 不是 JSON ⇒
/// 用 `null` 字段更稳，这里落 `"%.5"` 前先换成 `0` 并靠 `n` 判别）。
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Scan {
    /// 元素总数
    pub(crate) n: usize,
    pub(crate) nan: usize,
    pub(crate) pinf: usize,
    pub(crate) ninf: usize,
    /// 有限值的最小/最大（无非有限值时是真实界）
    pub(crate) min: f32,
    pub(crate) max: f32,
}

impl Scan {
    pub(crate) fn nonfinite(&self) -> usize {
        self.nan + self.pinf + self.ninf
    }

    pub(crate) fn of_f32(v: &[f32]) -> Self {
        let mut s = Scan {
            n: v.len(),
            min: f32::INFINITY,
            max: f32::NEG_INFINITY,
            ..Default::default()
        };
        for x in v {
            match x.classify() {
                std::num::FpCategory::Nan => s.nan += 1,
                std::num::FpCategory::Infinite => {
                    if *x > 0.0 {
                        s.pinf += 1
                    } else {
                        s.ninf += 1
                    }
                }
                _ => {
                    s.min = s.min.min(*x);
                    s.max = s.max.max(*x);
                }
            }
        }
        if s.nonfinite() == s.n {
            s.min = 0.0;
            s.max = 0.0;
        }
        s
    }
}

/// 就地取前 `LOGIT_DUMP_TOPK` 个（值降序）。
/// 不 panic 判据：空表跳过 `select_nth_unstable_by`（索引会越界）。
fn take_top(v: &mut Vec<(f32, u32)>) {
    if v.is_empty() {
        return;
    }
    let k = v.len().saturating_sub(1).min(LOGIT_DUMP_TOPK - 1);
    v.select_nth_unstable_by(k, |a, b| b.0.total_cmp(&a.0));
    v.truncate(k + 1);
    v.sort_by(|a, b| b.0.total_cmp(&a.0));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn off_when_empty_and_on_when_path() {
        assert!(LogitDump::from_cfg("").off());
        assert!(!LogitDump::from_cfg("/tmp/x.jsonl").off());
    }

    #[test]
    fn topk_desc_and_finite_only() {
        let mut logits = vec![0f32; 300];
        logits[7] = 1.5;
        logits[8] = 9.25;
        logits[9] = f32::NAN;
        logits[10] = -2.0;
        let (top, scan) = LogitDump::topk_f32(&logits);
        assert_eq!(top[0], (8u32, 9.25f32));
        assert_eq!(top[1], (7u32, 1.5f32));
        assert!(!top.iter().any(|(id, _)| *id == 9), "NaN 必须被剔出候选");
        assert_eq!(scan.nan, 1, "但必须计入账（此前被静默吞掉）");
        assert_eq!(scan.n, 300);
        assert_eq!(scan.max, 9.25);
        assert_eq!(top.len(), LOGIT_DUMP_TOPK);
        // 降序不变式
        assert!(top.windows(2).all(|w| w[0].1 >= w[1].1));
    }

    #[test]
    fn topk_f16_matches_f32() {
        let vals: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.25).collect();
        let bytes: Vec<u8> = vals
            .iter()
            .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
            .collect();
        let a = LogitDump::topk_f16(&bytes);
        let b = LogitDump::topk_f32(&vals);
        assert_eq!(a.0[0].0, b.0[0].0);
        assert!((a.0[0].1 - b.0[0].1).abs() < 1e-3);
        assert_eq!(a.1.nonfinite(), 0);
        assert_eq!(b.1.nonfinite(), 0);
    }

    #[test]
    fn record_off_is_loud() {
        let d = LogitDump::from_cfg("");
        let e = d.record("decode", 0, 1, 1, -1, &[(0, 0.0)], Scan::default());
        assert!(e.is_err(), "关档调用必须响亮失败,不许静默托管");
    }
}
