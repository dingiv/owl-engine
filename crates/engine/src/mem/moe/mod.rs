//! **MoE 专家的分布账（哪个人在哪层）+ 换入换出策略**（2026-12-11）。
//!
//! 边界（AGENTS：owl-store = 账本 + 策略状态机，**零 I/O**）：
//! - 本模块只回答：**现在谁在显存、谁在 host**（boot 放置 + 计数账）；
//!   换页策略/搬运由 model 内核与 engine 负责，store 不再保留第二套 plan/commit 分支。
//!
//! 为什么账要在 store 而不是 engine：换页策略是**跨组件**的（它和 KV 池抢同一张卡、
//! 和快照池抢同一个宿主预算），只有和它们住在一个账房里，"换进来之后还装得下吗"
//! 才问得出口；engine 只该知道"怎么搬"。
//!
//! 与 model 侧 `PagedState` 的关系：那份是**设备态**（内核直接读的 `res_slot` /
//! `res_expert` / `lastuse`），本模块是**账本态**（host 侧、可审计、可在没有设备时
//! 推演）。两者必须由 `commit_step` 对齐 —— 账说"搬完了"，设备态就得真搬完；
//! 反过来设备态不许绕过账自己改（`[store.moe]` 的 `enabled=false` 档没有换页，
//! 账只有"全在显存"一行）。

pub(crate) mod audit;

use owl_iface::contract::DeviceClient;
use owl_store::{StoreError, StoreResult};

use crate::engine::Engine;

/// **MoE 运行态账**（归 engine：专家分布账 + 换页审计）。
#[derive(Clone, Debug, Default)]
pub(crate) struct MoeState {
    residency: Option<MoeResidency>,
    audit: Option<audit::MoeAudit>,
}

impl MoeState {
    /// boot 初始化专家分布账（engine 建完 bank 后如实上报）。
    pub(crate) fn init(
        &mut self,
        layers: usize,
        experts: usize,
        slots: usize,
        expert_bytes: usize,
        placement: &[Vec<u32>],
    ) -> StoreResult<MoeCensus> {
        let geom = MoeGeom {
            layers,
            experts,
            slots,
            expert_bytes,
        };
        let mut m = MoeResidency::new(geom)?;
        if placement.len() != geom.layers {
            return Err(StoreError::Invariant(format!(
                "MoE 账: 放置表 {} 层 ≠ 几何 {} 层",
                placement.len(),
                geom.layers
            )));
        }
        for (l, row) in placement.iter().enumerate() {
            m.admit(l, row)?;
        }
        let c = m.census();
        self.residency = Some(m);
        Ok(c)
    }

    pub(crate) fn open_audit(&mut self, cap: usize) {
        let Some(m) = self.residency.as_ref() else { return };
        self.audit = Some(audit::MoeAudit::new(m.geom(), cap));
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record(
        &mut self,
        turn: u64,
        step: u64,
        layer: usize,
        miss: u32,
        hot: &[u32],
        evict_total: u32,
        evict_ring: &[(u32, u32, u32, u32, u32)],
    ) {
        let Some(a) = self.audit.as_mut() else {
            return;
        };
        let ring = evict_ring
            .iter()
            .map(|&(step, in_expert, out_expert, out_lastuse, word)| audit::MoeMove {
                step,
                in_expert,
                out_expert,
                out_lastuse,
                kind: audit::MoeMoveKind::from_word(word),
            })
            .collect();
        a.record(audit::MoeAuditSample {
            turn,
            step,
            layer,
            miss,
            hot: hot.to_vec(),
            evict_total,
            evict_ring: ring,
        });
    }

    pub(crate) fn report(&self) -> Option<String> {
        let a = self.audit.as_ref()?;
        let c = self.residency.as_ref()?.census();
        let v = a.verdict(&c);
        Some(format!(
            "{} ‖ 判定: 账在显存 {} 个 / 槽占用 {} 个 ⇒ {} ; 越界 {} ; 换页异常 {} ; 热度面 {}",
            a.summary(),
            v.ledger_device,
            v.ledger_slots_used,
            if v.ledger_consistent { "自洽" } else { "**不自洽**" },
            v.out_of_range,
            v.malformed,
            if v.hotspots_seen {
                "有"
            } else {
                "无（本档 plan 核不下发，不追热度）"
            },
        ))
    }

    pub(crate) fn hot(&self, n: usize) -> Option<String> {
        self.audit.as_ref().map(|a| a.hottest_text(n))
    }

    pub(crate) fn recent(&self, n: usize) -> Vec<String> {
        self.audit
            .as_ref()
            .map(|a| a.recent_moves_text(n))
            .unwrap_or_default()
    }
}

// 兼容旧调用面：Engine 上的 MoE 审计方法（薄转发到 MoeState，语义不变）。
impl<D: DeviceClient> Engine<D> {
    pub(crate) fn moe_audit_record(
        &mut self,
        turn: u64,
        step: u64,
        layer: usize,
        miss: u32,
        hot: &[u32],
        evict_total: u32,
        evict_ring: &[(u32, u32, u32, u32, u32)],
    ) {
        self.moe_state
            .record(turn, step, layer, miss, hot, evict_total, evict_ring);
    }

    pub(crate) fn moe_audit_report(&self) -> Option<String> {
        self.moe_state.report()
    }

    pub(crate) fn moe_audit_hot(&self, n: usize) -> Option<String> {
        self.moe_state.hot(n)
    }

    pub(crate) fn moe_audit_recent(&self, n: usize) -> Vec<String> {
        self.moe_state.recent(n)
    }
}

/// 几何（一层一套槽；E = 该层专家总数，K = 显存槽数）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MoeGeom {
    /// decoder 层数（只数**有 MoE 的**层，与 engine 建 bank 的层区间一致）。
    pub layers: usize,
    /// 每层 routed experts 数（E）。
    pub experts: usize,
    /// 每层显存槽数（K；`K == E` = 全驻留）。
    pub slots: usize,
    /// 单个专家在三投影上占的字节（device 与 host 同值；K=E 时 host 无副本）。
    pub expert_bytes: usize,
}

impl MoeGeom {
    fn validate(&self) -> StoreResult<()> {
        if self.layers == 0 || self.experts == 0 {
            return Err(StoreError::Invariant(
                "MoE 账: layers/experts 必须 > 0".into(),
            ));
        }
        if self.slots == 0 || self.slots > self.experts {
            return Err(StoreError::Invariant(format!(
                "MoE 账: slots={} 必须在 1..=experts({}) 之间",
                self.slots, self.experts
            )));
        }
        Ok(())
    }
}

/// 一个专家此刻在哪。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeTier {
    /// 显存槽（层内槽号）。
    Device(u16),
    /// 只在 host 侧（GGUF 档 = 文件 page cache；AWQ 分页档 = pinned host store）。
    Host,
}

/// 账本快照（boot 日志 / `/debug/vram` 用）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MoeCensus {
    pub device_experts: usize,
    pub host_experts: usize,
    pub device_bytes: usize,
    pub host_bytes: usize,
    pub slots_used: usize,
    pub slots_total: usize,
}

/// **MoE 分布账 + 换页策略**（store 侧唯一产地）。
#[derive(Clone, Debug)]
pub struct MoeResidency {
    geom: MoeGeom,
    /// `[layer][expert]` 当前落点。
    tier: Vec<Vec<MoeTier>>,
    /// `[layer][slot]` 槽主（None = 空槽）。
    slot_expert: Vec<Vec<Option<u32>>>,
}

impl MoeResidency {
    /// 装配：初始**全部在 host**（engine 随后 `admit` 报告实际放置）。
    pub(crate) fn new(geom: MoeGeom) -> StoreResult<Self> {
        geom.validate()?;
        Ok(Self {
            geom,
            tier: vec![vec![MoeTier::Host; geom.experts]; geom.layers],
            slot_expert: vec![vec![None; geom.slots]; geom.layers],
        })
    }

    pub(crate) fn geom(&self) -> MoeGeom {
        self.geom
    }

    /// **boot 放置**（engine 建完 bank 后如实上报）：`experts[i]` = 落在槽 i 的专家。
    ///
    /// 语义 = 覆盖式（先清空该层槽表，再按序落座）；不合法（重复/越界/超 K）响亮拒。
    pub fn admit(&mut self, layer: usize, experts: &[u32]) -> StoreResult<()> {
        if layer >= self.geom.layers {
            return Err(StoreError::Invariant(format!(
                "MoE 账: admit 层 {layer} 越界（{} 层）",
                self.geom.layers
            )));
        }
        if experts.len() > self.geom.slots {
            return Err(StoreError::Invariant(format!(
                "MoE 账: admit 给了 {} 个槽位 > slots {}",
                experts.len(),
                self.geom.slots
            )));
        }
        let mut seen = std::collections::BTreeSet::new();
        for &e in experts {
            if e as usize >= self.geom.experts {
                return Err(StoreError::Invariant(format!(
                    "MoE 账: admit 专家 {e} 越界（E={}）",
                    self.geom.experts
                )));
            }
            if !seen.insert(e) {
                return Err(StoreError::Invariant(format!(
                    "MoE 账: admit 层 {layer} 专家 {e} 重复"
                )));
            }
        }
        // 覆盖式落座：该层先全回 host。
        for t in self.tier[layer].iter_mut() {
            *t = MoeTier::Host;
        }
        for s in self.slot_expert[layer].iter_mut() {
            *s = None;
        }
        for (slot, &e) in experts.iter().enumerate() {
            self.tier[layer][e as usize] = MoeTier::Device(slot as u16);
            self.slot_expert[layer][slot] = Some(e);
        }
        Ok(())
    }

    /// 账本快照（device/host 专家数与字节）。
    pub fn census(&self) -> MoeCensus {
        let mut c = MoeCensus {
            slots_total: self.geom.layers * self.geom.slots,
            ..MoeCensus::default()
        };
        for layer in 0..self.geom.layers {
            for (e, t) in self.tier[layer].iter().enumerate() {
                let _ = e;
                match t {
                    MoeTier::Device(_) => {
                        c.device_experts += 1;
                        c.device_bytes += self.geom.expert_bytes;
                    }
                    MoeTier::Host => {
                        c.host_experts += 1;
                        c.host_bytes += self.geom.expert_bytes;
                    }
                }
            }
            c.slots_used += self.slot_expert[layer]
                .iter()
                .filter(|s| s.is_some())
                .count();
        }
        c
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geom(e: usize, k: usize) -> MoeGeom {
        MoeGeom {
            layers: 2,
            experts: e,
            slots: k,
            expert_bytes: 1000,
        }
    }

    /// boot 放置 → 账上 K 个在显存、E−K 个在 host（字节同源）。
    #[test]
    fn admit_splits_device_and_host() {
        let mut m = MoeResidency::new(geom(8, 3)).expect("账");
        m.admit(0, &[5, 1, 7]).expect("放置");
        let c = m.census();
        // 第 0 层 3 个在显存；第 1 层还没放（全 host）
        assert_eq!(c.device_experts, 3);
        assert_eq!(c.host_experts, 2 * 8 - 3);
        assert_eq!(c.device_bytes, 3 * 1000);
        assert_eq!(c.slots_used, 3);
        assert_eq!(m.tier[0][5], MoeTier::Device(0));
        assert_eq!(m.tier[0][2], MoeTier::Host);
    }
}
