use super::*;
use crate::policy::budget::StorageCapacity;
use crate::tier::hooks::{EvictOut, Need, NeedWhy, Sink};
use crate::utils::id::ChainHash;

const BLOCK_BYTES: usize = 1 << 20;

fn inputs() -> StorageCapacity {
    StorageCapacity {
        page_tokens: 32,
        kv_bytes_per_token: 32 * 1024,
        host_bytes: 8 << 20,
        disk_bytes: 0,
        gdn_row_bytes: 162_000_000,
    }
}

/// 测试用账本单元(预算 = 入参的 host/disk 总量 —— 与 boot 同式)
fn cell_for(i: &StorageCapacity) -> crate::tier::SharedLedger {
    crate::tier::shared_ledger(crate::tier::TierBudget {
        host_bytes: i.host_bytes,
        disk_bytes: i.disk_bytes,
    })
}

fn kv_cfg(slots: usize, cache_cap: usize) -> KvBlockConfig {
    KvBlockConfig {
        slots,
        block_tokens: 32,
        block_bytes: BLOCK_BYTES,
        cache: crate::kv::CachePolicy::Cap(cache_cap),
        host_bytes: 8 << 20,
        class: crate::kv::BlockClass::KvPage,
        label: "test",
    }
}

fn core(turns: usize) -> StoreCore {
    let i = inputs();
    let mut r = StoreCore::open(
        i,
        turns,
        kv_cfg(64, 32),
        cell_for(&i),
    )
    .expect("装配");
    // 注册池布局(单片段;测试只跑账/计划,不跑真搬运 —— 搬迁在 store_e2e 覆盖)
    r.kv_blocks
        .attach_pool(crate::kv::PoolLayout {
            class: crate::kv::BlockClass::KvPage,
            epoch: 0,
            pieces: vec![crate::kv::PieceSpec {
                buf: owl_iface::contract::Bytes::new(0, 1, owl_iface::contract::Dtype::F32, 1),
                stride_bytes: BLOCK_BYTES,
            }],
        })
        .expect("布局");
    r
}

/// 无宿主档（`host_enabled = false`）：用于钉“纯 GPU 出序”。
fn core_no_host(turns: usize) -> StoreCore {
    let mut i = inputs();
    i.host_bytes = 0;
    let mut cfg = kv_cfg(64, 32);
    cfg.host_bytes = 0;
    let mut r = StoreCore::open(
        i,
        turns,
        cfg,
        cell_for(&i),
    )
    .expect("装配");
    r.kv_blocks
        .attach_pool(crate::kv::PoolLayout {
            class: crate::kv::BlockClass::KvPage,
            epoch: 0,
            pieces: vec![crate::kv::PieceSpec {
                buf: owl_iface::contract::Bytes::new(0, 1, owl_iface::contract::Dtype::F32, 1),
                stride_bytes: BLOCK_BYTES,
            }],
        })
        .expect("布局");
    r
}

fn toks(n: usize) -> Vec<u32> {
    (0..n as u32).collect()
}

/// 装配带盘层的 StoreCore(测试辅助)。
fn core_with_disk(i: &mut StorageCapacity, kv_bytes: usize, snap_bytes: usize) -> StoreCore {
    // 2026-11-18：盘层 = 一层一个总池；测试把两个账域旧配额合并成总账。
    i.disk_bytes = kv_bytes.saturating_add(snap_bytes);
    let mut r = StoreCore::open(
        *i,
        2,
        kv_cfg(64, 32),
        cell_for(i),
    )
    .expect("装配");
    r.kv_blocks
        .attach_pool(crate::kv::PoolLayout {
            class: crate::kv::BlockClass::KvPage,
            epoch: 0,
            pieces: vec![crate::kv::PieceSpec {
                buf: owl_iface::contract::Bytes::new(0, 1, owl_iface::contract::Dtype::F32, 1),
                stride_bytes: BLOCK_BYTES,
            }],
        })
        .expect("布局");
    r.attach_disk("/tmp/owl-disk-test-adopt").expect("接盘");
    r
}

mod admin;
mod disk;
mod kv;
mod report;
mod state;
