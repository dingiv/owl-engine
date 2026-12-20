//! **boot 缩容计划**：在内容 adopt 之前，按树形前缀做部分删。
//!
//! store 只算账/出计划：返回要删的 KV / 快照键；真正的文件删除归 engine。
//! 本模块零 I/O、零设备句柄。
//!
//! # 树形前缀
//!
//! 每条 [`ChainIndex`] 是一条 root → leaf 路径。多条路径共用前缀形成树：
//! - 只有**叶**（末尾没有被更长索引续写）参与尾部淘汰；
//! - 叶向根走，遇到**分叉**（父节点有 ≥2 个不同 child）立即停手；
//! - 单 child 的前缀不是分叉，可以沿同一条枝继续删（这就是部分删）。
//!
//! 多分叉不需要单独的 fork 对象：叶按 index stamp 全局升序，从叶向根走，
//! 第一个多 child 节点就是该叶的停手线。先处理最老叶，但不把某个分叉
//! 整条抽干再碰下一个——同一分叉下的新叶仍按自己的 age 参与全局排序，
//! 避免破坏 LRU。

use std::collections::{BTreeMap, BTreeSet};

use crate::tier::disk::index::ChainIndex;
use crate::utils::error::{StoreError, StoreResult};
use crate::utils::id::{ChainHash, SnapKey};

/// 一条盘上驻留内容（KV 或快照）的只读描述。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiskResident<K> {
    /// 内容身份。
    pub key: K,
    /// 冷热排序戳：**越小越老**（engine 由 mtime 转成纳秒）。
    ///
    /// 单块字节不在这里传：由 store 的盘层几何（KV / 快照）统一给出。
    pub stamp: u64,
}

/// 构造一条盘上驻留描述（公开入口；engine 只报 key + mtime 戳）。
pub fn disk_resident<K>(key: K, stamp: u64) -> DiskResident<K> {
    DiskResident { key, stamp }
}

/// boot 缩容所需的盘层几何与预算（由 store 的盘层给出）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BootDiskGeometry {
    /// KV 页宽（token/块）；页宽不符的 ChainIndex 不参与 ref_count。
    pub page_tokens: usize,
    /// KV 单块字节。
    pub kv_block_bytes: usize,
    /// 快照单块字节。
    pub snap_block_bytes: usize,
    /// 磁盘总预算字节。
    pub budget_bytes: usize,
}

/// boot 缩容计划（纯 host 描述；engine 按 key 找路径并删文件）。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BootDiskTrimPlan {
    /// 要删除的 KV 块。
    pub drop_kv: BTreeSet<ChainHash>,
    /// 要删除的快照。
    pub drop_snap: BTreeSet<SnapKey>,
    /// 扫描到的总字节（KV + 快照）。
    pub total_bytes: usize,
    /// 本次计划使用的磁盘总预算。
    pub budget_bytes: usize,
    /// 计划执行后账上剩余字节。
    pub remaining_bytes: usize,
    /// 仍超预算的字节；0 = 计划后已装下。
    pub deficit_bytes: usize,
    /// 其中由“链尾部分删”删掉的 KV 块数。
    pub tail_kv_blocks: usize,
    /// 其中随 KV 边界一起删掉的快照数。
    pub tail_snapshots: usize,
    /// 因遇到分叉点停手的次数（单 child 前缀不算）。
    pub fork_stops: usize,
}

/// **规划 boot 缩容**：孤儿 → 链尾部分删 → 剩余快照。
///
/// `index_stamps` 与 `indices` 一一对应，越小越老。`kv` / `snaps` 是盘上
/// 已有内容 identity + mtime 戳；单块字节由调用方从 store 盘层几何传入，
/// 不按文件逐个猜。函数不读文件、不改账本。
///
/// 失败：
/// - `indices` 与 `index_stamps` 长度不一致；
/// - `block_tokens == 0`；
/// - 同一 KV/快照键重复出现。
pub fn plan_boot_disk_trim(
    indices: &[ChainIndex],
    index_stamps: &[u64],
    kv: &[DiskResident<ChainHash>],
    snaps: &[DiskResident<SnapKey>],
    geometry: BootDiskGeometry,
) -> StoreResult<BootDiskTrimPlan> {
    let BootDiskGeometry {
        page_tokens,
        kv_block_bytes,
        snap_block_bytes,
        budget_bytes,
    } = geometry;
    if indices.len() != index_stamps.len() {
        return Err(StoreError::Invariant(format!(
            "boot 缩容:索引 {} 条 ≠ stamp {} 条",
            indices.len(),
            index_stamps.len()
        )));
    }
    if page_tokens == 0 || kv_block_bytes == 0 || snap_block_bytes == 0 {
        return Err(StoreError::Invariant(format!(
            "boot 缩容:几何为 0（页 {page_tokens} / KV {kv_block_bytes} / 快照 {snap_block_bytes}）"
        )));
    }
    let mut kv_keys: BTreeSet<ChainHash> = BTreeSet::new();
    for r in kv {
        if !kv_keys.insert(r.key) {
            return Err(StoreError::Invariant(format!(
                "boot 缩容:KV 键重复 {:?}",
                r.key
            )));
        }
    }
    let mut snap_keys: BTreeSet<SnapKey> = BTreeSet::new();
    for r in snaps {
        if !snap_keys.insert(r.key) {
            return Err(StoreError::Invariant(format!(
                "boot 缩容:快照键重复 {:?}",
                r.key
            )));
        }
    }
    let total = kv
        .len()
        .saturating_mul(kv_block_bytes)
        .saturating_add(snaps.len().saturating_mul(snap_block_bytes));
    let mut plan = BootDiskTrimPlan {
        total_bytes: total,
        budget_bytes,
        remaining_bytes: total,
        ..BootDiskTrimPlan::default()
    };
    if total <= budget_bytes {
        return Ok(plan);
    }
    let mut used = total;

    // 每条**页宽匹配**的索引的 root→leaf 身份序列，以及每个块被多少条叶路径引用。
    // 页宽不符的索引会被 `adopt_disk_chains` 跳过，不能让它在这里参与
    // ref_count，否则会制造假的“共享前缀”，把可删的尾部保护住。
    let mut chain_keys: Vec<Vec<ChainHash>> = Vec::new();
    let mut chain_stamps: Vec<u64> = Vec::new();
    let mut ref_count: BTreeMap<ChainHash, usize> = BTreeMap::new();
    // parent -> 第一个 child；同一个 parent 出现第二个不同 child 即分叉。
    let mut first_child: BTreeMap<ChainHash, ChainHash> = BTreeMap::new();
    let mut forks: BTreeSet<ChainHash> = BTreeSet::new();
    // 尾哈希唯一标识一条完整路径（父链已进哈希）。同一内容的多次落盘
    // （相同 prompt 的重复会话/重复 run）只能算**一片叶**；否则 ref_count
    // 会把整条路径误判成共享前缀，导致一块都删不动。
    let mut tail_at: BTreeMap<ChainHash, usize> = BTreeMap::new();
    for (idx, stamp) in indices.iter().zip(index_stamps) {
        if idx.block_tokens != page_tokens {
            continue;
        }
        let mut parent = ChainHash::new(0);
        let mut keys = Vec::with_capacity(idx.blocks());
        for (bi, block) in idx.tokens.chunks(idx.block_tokens).enumerate() {
            let tag = idx.tags.get(bi).copied().unwrap_or(0);
            parent = crate::kv::hash_block(parent, block, tag);
            keys.push(parent);
        }
        for pair in keys.windows(2) {
            match first_child.get(&pair[0]) {
                None => {
                    first_child.insert(pair[0], pair[1]);
                }
                Some(child) if *child != pair[1] => {
                    forks.insert(pair[0]);
                }
                Some(_) => {}
            }
        }
        let Some(tail) = keys.last().copied() else {
            continue;
        };
        if let Some(&at) = tail_at.get(&tail) {
            // 同内容重复链：保留最新 stamp（最近一次落盘），不重复计入叶。
            chain_stamps[at] = chain_stamps[at].max(*stamp);
            continue;
        }
        for key in &keys {
            *ref_count.entry(*key).or_insert(0) += 1;
        }
        tail_at.insert(tail, chain_keys.len());
        chain_keys.push(keys);
        chain_stamps.push(*stamp);
    }

    // 快照按边界聚合：删 KV 边界时必须把边界上的快照一起删。
    let mut snap_by_boundary: BTreeMap<ChainHash, Vec<SnapKey>> = BTreeMap::new();
    for snap in snaps {
        snap_by_boundary
            .entry(snap.key.boundary())
            .or_default()
            .push(snap.key);
    }

    // ① 无索引引用的孤儿 KV：最老先删，不涉及树节点。
    let mut orphan_kv: Vec<&DiskResident<ChainHash>> = kv
        .iter()
        .filter(|r| !ref_count.contains_key(&r.key))
        .collect();
    orphan_kv.sort_by_key(|r| (r.stamp, r.key));
    for r in orphan_kv {
        if used <= budget_bytes {
            break;
        }
        if plan.drop_kv.insert(r.key) {
            used = used.saturating_sub(kv_block_bytes);
        }
    }

    // ② 无索引边界的孤儿快照：最老先删。
    let mut orphan_snaps: Vec<&DiskResident<SnapKey>> = snaps
        .iter()
        .filter(|r| !ref_count.contains_key(&r.key.boundary()))
        .collect();
    orphan_snaps.sort_by_key(|r| (r.stamp, r.key));
    for r in orphan_snaps {
        if used <= budget_bytes {
            break;
        }
        if plan.drop_snap.insert(r.key) {
            used = used.saturating_sub(snap_block_bytes);
        }
    }

    // ②b 已删（2026-12-03）：快照总量不再用"占比配额"硬切。数量由
    // 密度布局（`snap_density_pages` + 锚点）与 `snap_session_cap` 管；
    // 盘装不下时仍先削快照、后削 KV 链尾（②→③ 顺序不变）。

    // ③ 链尾部分删：全局叶 age 升序，走到第一个共享/分叉节点停手。
    // 只处理叶：tail 仍是某个更长索引的 parent 的链是历史 checkpoint，
    // 不是独立支线；让它参与淘汰会把同一枝的公共尾部重复算成叶。
    let mut chain_order: Vec<usize> = (0..chain_keys.len())
        .filter(|ci| {
            chain_keys[*ci]
                .last()
                .is_some_and(|tail| !first_child.contains_key(tail))
        })
        .collect();
    chain_order.sort_by_key(|ci| (chain_stamps[*ci], *ci));
    for ci in chain_order {
        if used <= budget_bytes {
            break;
        }
        for key in chain_keys[ci].iter().rev() {
            if used <= budget_bytes {
                break;
            }
            if plan.drop_kv.contains(key) {
                continue;
            }
            if forks.contains(key) {
                owl_shared::log_debug!(
                    "store",
                    "boot-trim 分叉停手 chain={ci} key={key:?} \
                     (该节点有多个 child，不能再往链头删)"
                );
                plan.fork_stops += 1;
                break;
            }
            if !kv_keys.contains(key) {
                continue;
            }
            if plan.drop_kv.insert(*key) {
                used = used.saturating_sub(kv_block_bytes);
                plan.tail_kv_blocks += 1;
            }
            // 边界块被删后，边界快照已不可 restore；即使预算刚够也一起删。
            if let Some(boundary_snaps) = snap_by_boundary.get(key) {
                for snap in boundary_snaps {
                    if plan.drop_snap.insert(*snap) {
                        used = used.saturating_sub(snap_block_bytes);
                        plan.tail_snapshots += 1;
                    }
                }
            }
        }
    }

    // ④ 仍超预算：剩余快照按最老先删。
    let mut snaps_left: Vec<&DiskResident<SnapKey>> = snaps
        .iter()
        .filter(|r| !plan.drop_snap.contains(&r.key))
        .collect();
    snaps_left.sort_by_key(|r| (r.stamp, r.key));
    for r in snaps_left {
        if used <= budget_bytes {
            break;
        }
        if plan.drop_snap.insert(r.key) {
            used = used.saturating_sub(snap_block_bytes);
        }
    }

    plan.remaining_bytes = used;
    plan.deficit_bytes = used.saturating_sub(budget_bytes);
    Ok(plan)
}

#[cfg(test)]
mod tests {
    use super::*;

    const B: usize = 10;

    fn chain(tokens: &[u32]) -> (ChainIndex, Vec<ChainHash>) {
        let idx = ChainIndex::new(1, tokens.to_vec()).expect("索引");
        let mut parent = ChainHash::new(0);
        let mut keys = Vec::new();
        for t in tokens {
            parent = crate::kv::hash_block(parent, &[*t], 0);
            keys.push(parent);
        }
        (idx, keys)
    }

    fn geom(budget: usize) -> BootDiskGeometry {
        BootDiskGeometry {
            page_tokens: 1,
            kv_block_bytes: B,
            snap_block_bytes: B,
            budget_bytes: budget,
        }
    }

    fn kv(r: &ChainHash, stamp: u64) -> DiskResident<ChainHash> {
        DiskResident { key: *r, stamp }
    }

    fn snap(r: &SnapKey, stamp: u64) -> DiskResident<SnapKey> {
        DiskResident { key: *r, stamp }
    }

    fn chain_with_page(tokens: &[u32], page: usize) -> (ChainIndex, Vec<ChainHash>) {
        let idx = ChainIndex::new(page, tokens.to_vec()).expect("索引");
        let mut parent = ChainHash::new(0);
        let mut keys = Vec::new();
        for block in idx.tokens.chunks(page) {
            parent = crate::kv::hash_block(parent, block, 0);
            keys.push(parent);
        }
        (idx, keys)
    }

    /// 同内容的重复索引只算一片叶：不能把整条路径误判成共享前缀。
    #[test]
    fn duplicate_identical_indices_do_not_fake_shared_prefix() {
        let (a, ka) = chain(&[1, 2, 3]);
        let (b, kb) = chain(&[1, 2, 3]);
        let residents = vec![kv(&ka[0], 1), kv(&ka[1], 2), kv(&ka[2], 3)];
        let p = plan_boot_disk_trim(&[a, b], &[1, 2], &residents, &[], geom(20)).expect("计划");
        assert_eq!(
            p.drop_kv,
            BTreeSet::from([ka[2]]),
            "重复链只算一片叶，应从尾删到预算"
        );
        assert_eq!(p.fork_stops, 0, "重复内容不是分叉");
        assert_eq!(p.remaining_bytes, 20);
        assert_eq!(p.deficit_bytes, 0);
        let _ = kb;
    }

    /// 页宽不符的索引必须被忽略：否则它会伪造共享前缀，保护住可删的块。
    #[test]
    fn ignores_indices_with_wrong_page_width() {
        // 这两条索引页宽 = 2，store 的页宽 = 1；它们共享 [1,2] 和 [3,4]。
        let (a, ka) = chain_with_page(&[1, 2, 3, 4], 2);
        let (b, kb) = chain_with_page(&[1, 2, 3, 4, 5, 6], 2);
        let residents = vec![kv(&ka[0], 1), kv(&ka[1], 2), kv(&kb[2], 3)];
        let p = plan_boot_disk_trim(&[a, b], &[1, 2], &residents, &[], geom(0)).expect("计划");
        assert_eq!(
            p.drop_kv,
            BTreeSet::from([ka[0], ka[1], kb[2]]),
            "页宽不符的索引不参与 ref_count，其块按孤儿全删"
        );
        assert_eq!(p.fork_stops, 0);
        assert_eq!(p.deficit_bytes, 0);
    }

    /// 分叉：共享 1/2，尾 3/4 各自独占；到 2 必须停手。
    #[test]
    fn stops_at_shared_fork() {
        let (a, ka) = chain(&[1, 2, 3]);
        let (b, kb) = chain(&[1, 2, 4]);
        let residents = vec![kv(&ka[0], 1), kv(&ka[1], 2), kv(&ka[2], 3), kv(&kb[2], 4)];
        let p = plan_boot_disk_trim(&[a, b], &[1, 2], &residents, &[], geom(15)).expect("计划");
        assert_eq!(
            p.drop_kv,
            BTreeSet::from([ka[2], kb[2]]),
            "只删各自独占的尾"
        );
        assert!(!p.drop_kv.contains(&ka[0]) && !p.drop_kv.contains(&ka[1]));
        assert_eq!(p.tail_kv_blocks, 2);
        assert_eq!(p.fork_stops, 2);
        assert_eq!(p.remaining_bytes, 20);
        assert_eq!(p.deficit_bytes, 5);
    }

    /// 前缀链：A 是 B 的前缀，A 的尾 3 也被 B 引用，不能当冷尾删。
    #[test]
    fn prefix_chain_is_not_a_fork_and_can_be_partially_trimmed() {
        let (a, ka) = chain(&[1, 2, 3]);
        let (b, kb) = chain(&[1, 2, 3, 4]);
        let residents = vec![kv(&ka[0], 1), kv(&ka[1], 2), kv(&ka[2], 3), kv(&kb[3], 4)];
        let p = plan_boot_disk_trim(&[a, b], &[1, 2], &residents, &[], geom(20)).expect("计划");
        assert_eq!(
            p.drop_kv,
            BTreeSet::from([kb[3], kb[2]]),
            "只处理叶 B；单 child 前缀 3 仍可继续部分删"
        );
        assert_eq!(p.tail_kv_blocks, 2);
        assert_eq!(p.fork_stops, 0, "A 是 B 的前缀，不是分叉");
        assert_eq!(p.remaining_bytes, 20);
    }

    /// 多级分叉：按叶的全局年龄淘汰，而不是先抽干某个分叉。
    #[test]
    fn nested_forks_follow_global_leaf_age() {
        let (a, ka) = chain(&[1, 2, 4]); // 最老
        let (b, kb) = chain(&[1, 3, 6]); // 中间
        let (c, kc) = chain(&[1, 2, 5]); // 最新
        let residents = vec![
            kv(&ka[0], 1),
            kv(&ka[1], 2),
            kv(&ka[2], 3),
            kv(&kb[1], 4),
            kv(&kb[2], 5),
            kv(&kc[2], 6),
        ];
        let p =
            plan_boot_disk_trim(&[a, b, c], &[1, 2, 3], &residents, &[], geom(40)).expect("计划");
        assert_eq!(
            p.drop_kv,
            BTreeSet::from([ka[2], kb[2]]),
            "先删 A 的老叶 4，再删 B 的 6；C 的新叶 5 不能抢先"
        );
        assert!(!p.drop_kv.contains(&ka[0]) && !p.drop_kv.contains(&ka[1]));
        assert_eq!(p.fork_stops, 1, "A 在分叉节点 2 停手；B 删到预算够即停");
        assert_eq!(p.remaining_bytes, 40);
    }

    /// 一条支线停手后必须继续下一条支线，而不是当场失败。
    #[test]
    fn continues_other_branches_after_shared_stop() {
        let (a, ka) = chain(&[1, 2, 3]);
        let (b, kb) = chain(&[1, 2, 4]);
        let (c, kc) = chain(&[5, 6]);
        let residents = vec![
            kv(&ka[0], 1),
            kv(&ka[1], 2),
            kv(&ka[2], 3),
            kv(&kb[2], 4),
            kv(&kc[0], 5),
            kv(&kc[1], 6),
        ];
        let p =
            plan_boot_disk_trim(&[a, b, c], &[1, 2, 3], &residents, &[], geom(30)).expect("计划");
        assert_eq!(
            p.drop_kv,
            BTreeSet::from([ka[2], kb[2], kc[1]]),
            "A 停手后必须继续 B/C；C 只删到预算够"
        );
        assert_eq!(p.tail_kv_blocks, 3);
        assert_eq!(p.remaining_bytes, 30);
    }

    /// 删 KV 尾时，同边界快照必须一起删；否则留下不可 restore 的孤儿。
    #[test]
    fn drops_snapshot_on_deleted_boundary() {
        let (a, ka) = chain(&[1, 2, 3]);
        let s = SnapKey::at_boundary(ka[2]);
        let residents = vec![kv(&ka[0], 1), kv(&ka[1], 2), kv(&ka[2], 3)];
        let p =
            plan_boot_disk_trim(&[a], &[1], &residents, &[snap(&s, 4)], geom(20)).expect("计划");
        assert_eq!(p.drop_kv, BTreeSet::from([ka[2]]));
        assert_eq!(p.drop_snap, BTreeSet::from([s]));
        assert_eq!(p.tail_kv_blocks, 1);
        assert_eq!(p.tail_snapshots, 1);
        assert_eq!(p.remaining_bytes, 20);
    }
}
