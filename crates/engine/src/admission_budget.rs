//! **整卡 VRAM 预算与准入判据**（Phase 1.4：自 Store `policy/budget.rs` 迁回 engine）。
//!
//! Store 只保留存储容量账与 `Admission` 活跃占用账；整卡预算分解、准入判决
//! 在 engine 侧完成。

use owl_store::{StoreError, StoreResult};
use owl_store::protocol::{AdmissionVerdict, TurnFloor};

/// 预算输入（全部为实测字节数；整卡运行预算）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BudgetInputs {
    pub v_card_bytes: usize,
    pub weights_bytes: usize,
    pub runtime_floor_bytes: usize,
    pub draft_pool_bytes: usize,
    pub gdn_row_bytes: usize,
    pub kv_bytes_per_token: usize,
    pub page_tokens: usize,
    pub host_bytes: usize,
    pub disk_bytes: usize,
    pub kv_face_bytes: usize,
}

/// 卡级预算分解结果。
#[derive(Clone, Copy, Debug)]
pub(crate) struct VramBudget {
    inputs: BudgetInputs,
    /// 本档允许的活跃 turn 上限(boot 旋钮;硬天花板)。
    gdn_slots: usize,
}

impl VramBudget {
    /// 分解(唯一入口)。
    pub(crate) fn decompose(inputs: BudgetInputs, gdn_slots: usize) -> StoreResult<Self> {
        if inputs.kv_bytes_per_token == 0 {
            return Err(StoreError::Budget("每 token KV 字节为 0".into()));
        }
        if inputs.page_tokens == 0 {
            return Err(StoreError::Budget(
                "页宽(page_tokens)为 0(地板/池下限无从按页对齐)".into(),
            ));
        }
        if gdn_slots == 0 {
            return Err(StoreError::Budget(
                "gdn_slots = 0(没有任何 turn 能跑)".into(),
            ));
        }
        let fixed_pool = inputs.kv_face_bytes > 0;
        let card_measured = inputs.weights_bytes > 0 && inputs.runtime_floor_bytes > 0;
        if !card_measured && !fixed_pool {
            let miss = if inputs.weights_bytes == 0 {
                "权重字节"
            } else {
                "运行底价"
            };
            return Err(StoreError::Budget(format!(
                "{miss}为 0(缺实测数字,禁进预算式;动态池档无池面兜底)"
            )));
        }
        let rows = inputs
            .gdn_row_bytes
            .checked_mul(gdn_slots)
            .ok_or_else(|| StoreError::Budget("GDN 行预算溢出".into()))?;
        let fixed = inputs
            .weights_bytes
            .checked_add(inputs.runtime_floor_bytes)
            .and_then(|v| v.checked_add(rows))
            .and_then(|v| v.checked_add(inputs.draft_pool_bytes))
            .ok_or_else(|| StoreError::Budget("固定面预算溢出".into()))?;
        if card_measured && fixed >= inputs.v_card_bytes {
            return Err(StoreError::Budget(format!(
                "固定面 {fixed} ≥ 卡可用 {}:装不下权重+底价+{}×{}MB 行+草稿",
                inputs.v_card_bytes,
                gdn_slots,
                inputs.gdn_row_bytes / (1 << 20)
            )));
        }
        Ok(Self { inputs, gdn_slots })
    }

    /// 卡级三项是否实测。
    #[allow(dead_code)]
    pub(crate) fn card_measured(&self) -> bool {
        self.inputs.weights_bytes > 0 && self.inputs.runtime_floor_bytes > 0
    }

    /// **准入判据面**：固定池档 = 预分配池；动态池档 = 卡级余量。
    pub(crate) fn face_bytes(&self) -> usize {
        if self.inputs.kv_face_bytes > 0 {
            self.inputs.kv_face_bytes
        } else {
            self.v_avail_bytes()
        }
    }

    /// 满编活跃 turn 时留给 KV 的字节。
    pub(crate) fn v_avail_bytes(&self) -> usize {
        self.inputs
            .v_card_bytes
            .saturating_sub(self.inputs.weights_bytes)
            .saturating_sub(self.inputs.runtime_floor_bytes)
            .saturating_sub(self.inputs.gdn_row_bytes.saturating_mul(self.gdn_slots))
            .saturating_sub(self.inputs.draft_pool_bytes)
    }

    #[allow(dead_code)]
    pub(crate) fn kv_tokens_capacity(&self) -> usize {
        self.v_avail_bytes() / self.inputs.kv_bytes_per_token.max(1)
    }

    pub(crate) fn inputs(&self) -> BudgetInputs {
        self.inputs
    }

    pub(crate) fn gdn_slots(&self) -> usize {
        self.gdn_slots
    }
}

/// Store 活跃占用账的只读快照（engine 计算准入判决用）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct AdmissionUsage {
    pub(crate) active_turns: usize,
    pub(crate) reserved_bytes: usize,
    pub(crate) session_held_bytes: usize,
    pub(crate) elastic_bytes: usize,
    pub(crate) cache_bytes: usize,
}

impl AdmissionUsage {
    pub(crate) fn committed(&self) -> usize {
        self.reserved_bytes
            .saturating_add(self.session_held_bytes)
            .saturating_add(self.elastic_bytes)
            .saturating_add(self.cache_bytes)
    }

    pub(crate) fn evictable_bytes(&self) -> usize {
        self.cache_bytes.saturating_add(self.elastic_bytes)
    }
}

/// 准入判据（设计卷 §2.4 准入式）。
pub(crate) fn check_admission(
    budget: &VramBudget,
    usage: &AdmissionUsage,
    floor: TurnFloor,
    ctx_tokens: usize,
    evictable_bytes: usize,
) -> AdmissionVerdict {
    let inp = budget.inputs();
    if usage.active_turns >= budget.gdn_slots() {
        let reason = format!(
            "活跃 turn 已达天花板({}/{})",
            usage.active_turns,
            budget.gdn_slots()
        );
        return AdmissionVerdict::Reject { reason };
    }
    let floor_bytes = floor.floor_bytes(ctx_tokens, inp.page_tokens, inp.kv_bytes_per_token);
    let ctx_pages = ctx_tokens.div_ceil(inp.page_tokens.max(1));
    let committed = usage.committed();
    let face = budget.face_bytes();
    if committed.saturating_add(floor_bytes) <= face {
        return AdmissionVerdict::Admit { floor_bytes };
    }
    let short = (committed + floor_bytes).saturating_sub(face);
    if evictable_bytes >= short {
        return AdmissionVerdict::EvictThen {
            floor_bytes,
            need_bytes: short,
        };
    }
    let pages = floor.floor_pages(ctx_tokens, inp.page_tokens);
    let reason = if floor.is_strict() {
        format!(
            "Strict turn(零耐受)显存不足:需 {pages} 页(={floor_bytes} 字节,ctx {ctx_tokens} tok = {ctx_pages} 页,欠 {short}),可驱逐面仅 {evictable_bytes}"
        )
    } else {
        format!(
            "显存不足:需 {pages} 页(={floor_bytes} 字节,ctx {ctx_tokens} tok,欠 {short}),可驱逐面仅 {evictable_bytes}"
        )
    };
    if floor.is_strict() {
        AdmissionVerdict::Reject { reason }
    } else {
        let grantable = face.saturating_sub(committed);
        if grantable == 0 {
            return AdmissionVerdict::Reject { reason };
        }
        AdmissionVerdict::Admit {
            floor_bytes: grantable,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn budget(max_turns: usize) -> VramBudget {
        let inp = BudgetInputs {
            v_card_bytes: 25_000_000_000,
            weights_bytes: 17_500_000_000,
            runtime_floor_bytes: 2_000_000_000,
            draft_pool_bytes: 0,
            gdn_row_bytes: 162_000_000,
            kv_bytes_per_token: 32 * 1024,
            page_tokens: 32,
            host_bytes: 16 << 30,
            disk_bytes: 0,
            kv_face_bytes: 0,
        };
        VramBudget::decompose(inp, max_turns).expect("分解")
    }

    fn pool_budget(max_turns: usize, face: usize) -> VramBudget {
        let inp = BudgetInputs {
            v_card_bytes: 0,
            weights_bytes: 0,
            runtime_floor_bytes: 0,
            draft_pool_bytes: 0,
            gdn_row_bytes: 1,
            kv_bytes_per_token: 32 * 1024,
            page_tokens: 32,
            host_bytes: 0,
            disk_bytes: 0,
            kv_face_bytes: face,
        };
        VramBudget::decompose(inp, max_turns).expect("固定池档装配")
    }

    #[test]
    fn decompose_rejects_missing_measurements() {
        let inp = BudgetInputs {
            v_card_bytes: 25_000_000_000,
            weights_bytes: 0,
            runtime_floor_bytes: 1,
            draft_pool_bytes: 0,
            gdn_row_bytes: 1,
            kv_bytes_per_token: 1,
            page_tokens: 32,
            host_bytes: 0,
            disk_bytes: 0,
            kv_face_bytes: 0,
        };
        assert!(matches!(
            VramBudget::decompose(inp, 1),
            Err(StoreError::Budget(_))
        ));
    }

    #[test]
    fn fixed_pool_absorbs_unmeasured_card_but_says_so() {
        let b = pool_budget(1, 1 << 20);
        assert!(!b.card_measured());
        assert_eq!(b.face_bytes(), 1 << 20);
        assert_eq!(b.v_avail_bytes(), 0);
    }

    #[test]
    fn pool_face_is_the_admission_wall() {
        let b = pool_budget(2, 4 << 20);
        let a = AdmissionUsage::default();
        assert!(matches!(
            check_admission(&b, &a, TurnFloor::Strict, 128, 0),
            AdmissionVerdict::Admit { .. }
        ));
        match check_admission(&b, &a, TurnFloor::Strict, 129, 0) {
            AdmissionVerdict::Reject { reason } => assert!(reason.contains("Strict"), "{reason}"),
            other => panic!("应拒，得 {other:?}"),
        }
        let a2 = AdmissionUsage {
            cache_bytes: 4 << 20,
            ..Default::default()
        };
        let v = check_admission(&b, &a2, TurnFloor::Strict, 128, 4 << 20);
        match v {
            AdmissionVerdict::EvictThen { need_bytes, .. } => assert_eq!(need_bytes, 4 << 20),
            other => panic!("应先腾后进，得 {other:?}"),
        }
    }

    #[test]
    fn committed_is_exactly_pool_occupancy() {
        let b = pool_budget(2, 8 << 20);
        let a = AdmissionUsage {
            active_turns: 1,
            reserved_bytes: 2 << 20,
            cache_bytes: 3 << 20,
            ..Default::default()
        };
        assert!(matches!(
            check_admission(&b, &a, TurnFloor::Strict, 96, 0),
            AdmissionVerdict::Admit { .. }
        ));
        assert!(matches!(
            check_admission(&b, &a, TurnFloor::Strict, 97, 0),
            AdmissionVerdict::Reject { .. }
        ));
    }

    #[test]
    fn v_avail_and_capacity_match_hand_math() {
        let b = budget(2);
        assert_eq!(
            b.v_avail_bytes(),
            25_000_000_000 - 17_500_000_000 - 2_000_000_000 - 324_000_000
        );
        let n_star = b.kv_tokens_capacity();
        assert!((150_000..165_000).contains(&n_star), "N* = {n_star}");
    }

    #[test]
    fn decompose_rejects_zero_page_width() {
        let mut inp = pool_budget(1, 1 << 20).inputs();
        inp.page_tokens = 0;
        assert!(matches!(
            VramBudget::decompose(inp, 1),
            Err(StoreError::Budget(_))
        ));
    }

    #[test]
    fn strict_turn_beyond_capacity_is_rejected_loudly() {
        let b = budget(1);
        let a = AdmissionUsage::default();
        let v = check_admission(&b, &a, TurnFloor::Strict, 262_144, 0);
        match v {
            AdmissionVerdict::Reject { reason } => assert!(reason.contains("Strict"), "{reason}"),
            other => panic!("应拒,得 {other:?}"),
        }
    }

    #[test]
    fn tolerant_turn_gets_grantable_floor() {
        let b = budget(1);
        let a = AdmissionUsage::default();
        let floor = TurnFloor::Pages(64);
        let v = check_admission(&b, &a, floor, 262_144, 0);
        assert!(matches!(v, AdmissionVerdict::Admit { .. }), "得 {v:?}");
    }

    #[test]
    fn tolerant_turn_is_squeezed_when_tight_but_never_below_available() {
        let b = budget(2);
        let a = AdmissionUsage {
            active_turns: 1,
            reserved_bytes: b.v_avail_bytes(),
            ..Default::default()
        };
        let v = check_admission(&b, &a, TurnFloor::Pages(1), 4096, 0);
        assert!(matches!(v, AdmissionVerdict::Reject { .. }), "得 {v:?}");
    }

    #[test]
    fn evictable_face_can_cover_the_gap() {
        let b = budget(1);
        let a = AdmissionUsage {
            cache_bytes: b.v_avail_bytes() - (1 << 20),
            ..Default::default()
        };
        let v = check_admission(&b, &a, TurnFloor::Pages(4), 8192, 8 << 20);
        assert!(matches!(v, AdmissionVerdict::EvictThen { .. }), "得 {v:?}");
    }

    #[test]
    fn concurrency_ceiling_is_hard() {
        let b = budget(1);
        let a = AdmissionUsage {
            active_turns: 1,
            reserved_bytes: 1 << 20,
            ..Default::default()
        };
        let v = check_admission(&b, &a, TurnFloor::Pages(1), 32, 1 << 30);
        match v {
            AdmissionVerdict::Reject { reason } => assert!(reason.contains("天花板"), "{reason}"),
            other => panic!("应拒,得 {other:?}"),
        }
    }
}
