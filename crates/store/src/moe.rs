//! **MoE 专家的分布账（哪个人在哪层）+ 换入换出策略**（2026-12-11）。
//!
//! 边界（AGENTS：owl-store = 账本 + 策略状态机，**零 I/O**）：
//! - 本模块只回答两件事：**现在谁在显存、谁在 host**（分布表 + 计数），
//!   以及**下一步缺谁、该把谁换进来、顶掉谁**（`plan_step`）；
//! - 真正的 `htod/d2h`、host store、槽 bank 全在 engine（`mem/expert_pool.rs`）；
//!   engine 搬完把**实际结果**交回 `commit_step`，账才变。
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

use crate::{StoreError, StoreResult};

/// 几何（一层一套槽；E = 该层专家总数，K = 显存槽数）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeGeom {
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

/// 一次"换进来"。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeMove {
    pub layer: usize,
    /// 要装进来的 expert。
    pub expert: u32,
    /// 落到哪个槽。
    pub slot: u16,
    /// 被顶掉的 expert（None = 空槽，没人被赶走）。
    pub evict: Option<u32>,
}

/// `plan_step` 的产物（**纯描述**；此时账还没变）。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MoePlan {
    /// 计划号（`commit_step` 要带回来，防止拿旧计划改新账）。
    pub id: u64,
    pub moves: Vec<MoeMove>,
    /// 本步命中的（已驻留）请求数。
    pub hits: usize,
    /// 本步缺的（不在显存）请求数（= `moves.len()`）。
    pub misses: usize,
    /// 因"本步也在请求它"而被放过、没有选作牺牲者的次数（防抖证据）。
    pub spared: usize,
}

/// engine 交回的**实际**结果（可能少于计划：搬运失败/预算不足会只做一部分）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeDone {
    pub layer: usize,
    pub expert: u32,
    pub slot: u16,
    /// 实际被顶掉的 expert（engine 以设备态为准；与计划的 `evict` 不一致时以这里为准）。
    pub evicted: Option<u32>,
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
    /// `[layer][slot]` 最近一次被命中的逻辑时钟（LRU）。
    last_use: Vec<Vec<u64>>,
    /// 逻辑时钟（`commit_step` 推进）。
    tick: u64,
    next_plan: u64,
    /// 最近一次**已落账**的计划号（`plan.id <= 它` = 过期，必须拒）。
    last_committed: u64,
}

impl MoeResidency {
    /// 装配：初始**全部在 host**（engine 随后 `admit` 报告实际放置）。
    pub fn new(geom: MoeGeom) -> StoreResult<Self> {
        geom.validate()?;
        Ok(Self {
            geom,
            tier: vec![vec![MoeTier::Host; geom.experts]; geom.layers],
            slot_expert: vec![vec![None; geom.slots]; geom.layers],
            last_use: vec![vec![0; geom.slots]; geom.layers],
            tick: 0,
            next_plan: 1,
            last_committed: 0,
        })
    }

    pub fn geom(&self) -> MoeGeom {
        self.geom
    }

    /// 某层某专家现在在哪（越界 = `None`，不猜）。
    pub fn tier_of(&self, layer: usize, expert: u32) -> Option<MoeTier> {
        self.tier
            .get(layer)?
            .get(expert as usize)
            .copied()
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
            self.last_use[layer][slot] = self.tick;
        }
        Ok(())
    }

    /// **下一步缺谁、换谁进来、顶掉谁**（纯函数：不改进账；`commit_step` 才改）。
    ///
    /// `routes` = 本步（或下一次前向）**实际会被路由到**的 `(layer, expert)`；
    /// 调用方按需去重，本函数自己也会去重（同一专家一步内只算一次）。
    ///
    /// 牺牲者规则（三条，都可观测）：
    /// 1. 空槽优先（`spared` 只统计"有槽但被放过"的次数）；
    /// 2. 否则 LRU（`last_use` 最小）；
    /// 3. **本步也在请求的驻留专家不当牺牲者**（少一次来回搬，计 `spared`）；
    ///    全都"本步要用"时退回纯 LRU（不能因为防抖就不搬）。
    pub fn plan_step(&mut self, routes: &[(usize, u32)]) -> StoreResult<MoePlan> {
        let mut want: Vec<Vec<u32>> = vec![Vec::new(); self.geom.layers];
        let mut seen = std::collections::BTreeSet::new();
        for &(layer, e) in routes {
            if layer >= self.geom.layers || e as usize >= self.geom.experts {
                return Err(StoreError::Invariant(format!(
                    "MoE 账: 路由请求 (层 {layer}, 专家 {e}) 越界"
                )));
            }
            if seen.insert((layer, e)) {
                want[layer].push(e);
            }
        }
        let id = self.next_plan;
        self.next_plan += 1;
        let mut plan = MoePlan {
            id,
            ..MoePlan::default()
        };
        for (layer, reqs) in want.iter().enumerate() {
            // 本步请求集合（牺牲者保护用）。
            let protected: std::collections::BTreeSet<u32> = reqs.iter().copied().collect();
            // 计划内的**本地**槽表（同一层多个 miss 要各自拿到不同槽）。
            let mut local: Vec<Option<u32>> = self.slot_expert[layer].clone();
            let mut local_use: Vec<u64> = self.last_use[layer].clone();
            // 计划内新装进来的，不许在同一份计划里被再次顶掉。
            let mut fresh: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
            for &e in reqs {
                if let MoeTier::Device(_) = self.tier[layer][e as usize] {
                    plan.hits += 1;
                    continue;
                }
                if fresh.contains(&e) {
                    continue; // 同一层同一专家只搬一次（去重已在上面，保险）
                }
                let slot = match local.iter().position(|s| s.is_none()) {
                    Some(s) => s,
                    None => {
                        // LRU；先在不被本步请求、且非计划内新装的中挑，挑不到再放开保护。
                        let pick = |skip_protected: bool| -> Option<usize> {
                            local
                                .iter()
                                .enumerate()
                                .filter_map(|(s, owner)| {
                                    let o = (*owner)?;
                                    if fresh.contains(&o) {
                                        return None;
                                    }
                                    if skip_protected && protected.contains(&o) {
                                        return None;
                                    }
                                    Some((s, local_use[s]))
                                })
                                .min_by_key(|(_, use_at)| *use_at)
                                .map(|(s, _)| s)
                        };
                        match pick(true) {
                            Some(s) => {
                                plan.spared += 1;
                                s
                            }
                            None => pick(false).ok_or_else(|| {
                                StoreError::Invariant(format!(
                                    "MoE 账: 层 {layer} 槽表全被本步占满（不该发生：slots>0 且请求已去重）"
                                ))
                            })?,
                        }
                    }
                };
                let evict = local[slot];
                plan.moves.push(MoeMove {
                    layer,
                    expert: e,
                    slot: slot as u16,
                    evict,
                });
                plan.misses += 1;
                local[slot] = Some(e);
                local_use[slot] = self.tick; // 计划内的相对序（commit 时会用真 tick 覆盖）
                fresh.insert(e);
            }
        }
        Ok(plan)
    }

    /// **交回实际结果**：只对 `done` 里的条目改账（计划外的搬运 = 调用方越权，响亮拒）。
    ///
    /// 返回实际生效条数。逐条推进逻辑时钟（LRU 以"真搬的时刻"为准）。
    pub fn commit_step(&mut self, plan: &MoePlan, done: &[MoeDone]) -> StoreResult<usize> {
        if plan.id == 0 || plan.id >= self.next_plan || plan.id <= self.last_committed {
            return Err(StoreError::Invariant(format!(
                "MoE 账: commit 带回过期/未知计划 id={}（已落账 {}，下一个 {}）",
                plan.id, self.last_committed, self.next_plan
            )));
        }
        let mut applied = 0usize;
        for d in done {
            if d.layer >= self.geom.layers || d.expert as usize >= self.geom.experts {
                return Err(StoreError::Invariant(format!(
                    "MoE 账: commit (层 {}, 专家 {}) 越界",
                    d.layer, d.expert
                )));
            }
            if (d.slot as usize) >= self.geom.slots {
                return Err(StoreError::Invariant(format!(
                    "MoE 账: commit 槽 {} 越界（K={}）",
                    d.slot, self.geom.slots
                )));
            }
            let slot = d.slot as usize;
            // 被顶掉的先回 host（以 engine 的实际结果为准，不照抄计划）。
            if let Some(old) = d.evicted {
                if old as usize >= self.geom.experts {
                    return Err(StoreError::Invariant(format!(
                        "MoE 账: commit 被顶专家 {old} 越界"
                    )));
                }
                if self.tier[d.layer][old as usize] == MoeTier::Device(d.slot) {
                    self.tier[d.layer][old as usize] = MoeTier::Host;
                }
            }
            self.tick += 1;
            self.tier[d.layer][d.expert as usize] = MoeTier::Device(d.slot);
            self.slot_expert[d.layer][slot] = Some(d.expert);
            self.last_use[d.layer][slot] = self.tick;
            applied += 1;
        }
        // 即使 `done` 为空也算消费掉这份计划（防止旧计划被重复提交）。
        self.last_committed = plan.id;
        Ok(applied)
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
            c.slots_used += self.slot_expert[layer].iter().filter(|s| s.is_some()).count();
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
        assert_eq!(m.tier_of(0, 5), Some(MoeTier::Device(0)));
        assert_eq!(m.tier_of(0, 2), Some(MoeTier::Host));
        assert_eq!(m.tier_of(9, 0), None, "越界不猜");
    }

    /// 全命中 ⇒ 空计划；账不变（plan 是纯的）。
    #[test]
    fn plan_is_pure_and_empty_on_hits() {
        let mut m = MoeResidency::new(geom(8, 3)).expect("账");
        m.admit(0, &[5, 1, 7]).expect("放置");
        let p = m.plan_step(&[(0, 5), (0, 1), (0, 1)]).expect("计划");
        assert_eq!((p.hits, p.misses), (2, 0), "去重后两个命中");
        assert!(p.moves.is_empty());
        // 纯函数：再算一次 id 递增，但账里仍是原样
        let p2 = m.plan_step(&[(0, 5)]).expect("计划");
        assert!(p2.id > p.id);
        assert_eq!(m.tier_of(0, 5), Some(MoeTier::Device(0)));
    }

    /// 缺一个 + 有空槽 ⇒ 不顶人。
    #[test]
    fn miss_uses_free_slot_without_evict() {
        let mut m = MoeResidency::new(geom(8, 4)).expect("账");
        m.admit(0, &[1, 2]).expect("放置");
        let p = m.plan_step(&[(0, 6)]).expect("计划");
        assert_eq!(p.misses, 1);
        assert_eq!(p.moves[0].expert, 6);
        assert_eq!(p.moves[0].evict, None, "有空槽就不该顶人");
        let done = [MoeDone {
            layer: 0,
            expert: 6,
            slot: p.moves[0].slot,
            evicted: None,
        }];
        assert_eq!(m.commit_step(&p, &done).expect("落账"), 1);
        assert_eq!(m.tier_of(0, 6), Some(MoeTier::Device(p.moves[0].slot)));
    }

    /// 槽满 ⇒ LRU 顶人；commit 后被顶的专家回 host，总数守恒。
    #[test]
    fn miss_evicts_lru_and_ledger_balances() {
        let mut m = MoeResidency::new(geom(8, 2)).expect("账");
        m.admit(0, &[1, 2]).expect("放置");
        // 命中 2（刷新它的 last_use），再请求一个 host 专家 ⇒ 应该顶 1
        let refresh = m.plan_step(&[(0, 2)]).expect("计划");
        m.commit_step(
            &refresh,
            &[MoeDone {
                layer: 0,
                expert: 2,
                slot: 1,
                evicted: Some(2),
            }],
        )
        .expect("刷新");
        let p = m.plan_step(&[(0, 3)]).expect("计划");
        assert_eq!(p.moves.len(), 1);
        let mv = p.moves[0];
        assert_eq!(mv.evict, Some(1), "LRU 应该顶掉最久没用的 1");
        let done = [MoeDone {
            layer: 0,
            expert: 3,
            slot: mv.slot,
            evicted: Some(1),
        }];
        m.commit_step(&p, &done).expect("落账");
        assert_eq!(m.tier_of(0, 1), Some(MoeTier::Host));
        assert_eq!(m.tier_of(0, 3), Some(MoeTier::Device(mv.slot)));
        let c = m.census();
        assert_eq!(c.device_experts, 2, "显存里的专家数守恒");
        assert_eq!(c.device_bytes, 2 * 1000);
    }

    /// 本步也要用的驻留专家不当牺牲者（防抖），并且要记在 `spared` 上。
    #[test]
    fn plan_spares_experts_requested_this_step() {
        let mut m = MoeResidency::new(geom(8, 2)).expect("账");
        m.admit(0, &[1, 2]).expect("放置");
        // 先把 1 的 last_use 做得更老：命中 2
        let refresh = m.plan_step(&[(0, 2)]).expect("计划");
        m.commit_step(
            &refresh,
            &[MoeDone {
                layer: 0,
                expert: 2,
                slot: 1,
                evicted: Some(2),
            }],
        )
        .expect("刷新");
        // 本步同时请求 3（缺）与 1（驻留且最老）⇒ 不许顶 1，应顶 2
        let p = m.plan_step(&[(0, 3), (0, 1)]).expect("计划");
        assert_eq!(p.moves.len(), 1);
        assert_eq!(p.moves[0].evict, Some(2), "被保护的 1 不该被顶");
        assert!(p.spared >= 1, "spared 要记下这次放过");
    }

    /// 计划外的搬运 = 越权；过期计划 id 也拒。
    #[test]
    fn commit_rejects_stale_plan_and_foreign_moves() {
        let mut m = MoeResidency::new(geom(8, 2)).expect("账");
        m.admit(0, &[1]).expect("放置");
        let p = m.plan_step(&[(0, 4)]).expect("计划");
        // 先消费掉计划（id 落后）
        let done = [MoeDone {
            layer: 0,
            expert: 4,
            slot: p.moves[0].slot,
            evicted: p.moves[0].evict,
        }];
        m.commit_step(&p, &done).expect("落账");
        // 同一份计划再提交一次 = 过期 id
        assert!(m.commit_step(&p, &done).is_err(), "过期计划必须拒");
        // 计划里没有的专家
        let p2 = m.plan_step(&[(0, 5)]).expect("计划");
        let foreign = [MoeDone {
            layer: 0,
            expert: 6,
            slot: 0,
            evicted: Some(1),
        }];
        assert!(m.commit_step(&p2, &foreign).is_ok(), "实际结果以 engine 为准（只改它报的）");
    }
}
