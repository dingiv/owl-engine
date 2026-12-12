//! **PLE P2 门** —— pinned host FP8 表 + UVA 查表核(2026-11-15)。
//!
//! 判据(与 `docs/devlog/models/qwen4-ngram-ple.md` §2.5 / §3 的 P2 行对齐):
//! - **G1 逐行对拍**:GPU(`owl_ple_lookup_fp8`,table 走 host-mapped 设备别名)
//!   与 CPU 参考(`models::ple::PleTable::lookup_into` → f16 RNE)**逐位一致**;
//! - **G2 账**:`host_mapped_bytes` == 表字节数;释放后归零;
//! - **G3 零设备占用**:host 段不进 `vram.live`(表在 host,不占显存);
//! - **G4 大表(opt-in)**:官方形状 320,001,536 × 160 = 51.2 GB 单段
//!   host-mapped 分配成功 + 账精确 + 首尾行可写(`OWL_PLE_BIG=1`);
//! - **G5 双卡共享(opt-in)**:rank0 `alloc` + rank1 `attach` 同一段,
//!   两卡各自查表结果与 CPU 参考逐位一致(`OWL_PLE_DEV_A/B`,两条 BDF)。
//!
//! 运行(GPU 必须串行):
//! ```bash
//! OWL_TEST_DEVICE=01:00.0 \
//!   cargo test -p owl-engine --test ple_lookup_gate -- --test-threads=1 --nocapture
//! # 大表臂(分配 ~30 s + 释放)
//! OWL_PLE_BIG=1 ... 同上
//! # 双卡臂(两条 BDF;两张卡都不许被占用)
//! OWL_PLE_DEV_A=01:00.0 OWL_PLE_DEV_B=C1:00.0 ...
//! ```
//!
//! 不装载模型 —— 这是**纯算子/内存面**的门(0.8B 权重与 PLE 无关)。

use half::f16;
use owl_cuda::{Command, DeviceClient as _, DeviceSelector, GpuClient, GpuServer};
use owl_engine::PleHostTable;
use owl_iface::contract::{Bytes, Dtype, Shape};
use owl_kernels::client::ple::PleLookupCall;
use owl_models::ple::PleTable;

/// 最小 GpuClient 装配(与 `backends/cuda/tests/host_relay_gate.rs` 同款)。
fn assemble(ordinal: usize) -> GpuClient {
    let (tx, rx) = std::sync::mpsc::channel::<Command>();
    // 低层门只测 PLE 面;当前默认构建未带 nvfp4 家族,而 wildcard 激活会触发
    // 「孤儿声明」注册门 ⇒ 显式 tag 集排除 nvfp4(不改生产语义)。
    let ids: Vec<&str> = owl_kernels::spec::KERNEL_TAGS
        .iter()
        .map(|t| t.id)
        .filter(|id| *id != "quant.nvfp4")
        .collect();
    let tag_filter = owl_kernels::tag_filter::TagFilter::from_ids(&ids)
        .expect("tag filter")
        .with_prod_kv_layouts();
    let diag = owl_cuda::DiagOpts {
        tag_filter,
        ..Default::default()
    };
    let server = GpuServer::with_diag(rx, DeviceSelector::Ordinal(ordinal), None, diag, false);
    let client = GpuClient::new(tx);
    std::thread::Builder::new()
        .name(format!("owl-ple-gate-{ordinal}"))
        .spawn(move || server.run().expect("server run 异常退出"))
        .expect("起 server 线程失败");
    client
}

/// 单卡门(`OWL_TEST_DEVICE`,BDF)。
fn dev() -> Option<usize> {
    owl_cuda::test_device_ordinal_opt()
}

/// 双卡门(`OWL_PLE_DEV_A/B`,两条 BDF)。
fn two_devs() -> Option<(usize, usize)> {
    let a = std::env::var("OWL_PLE_DEV_A").ok()?;
    let b = std::env::var("OWL_PLE_DEV_B").ok()?;
    let oa =
        owl_cuda::resolve_ordinal_by_bdf(&a).unwrap_or_else(|e| panic!("OWL_PLE_DEV_A={a}: {e}"));
    let ob =
        owl_cuda::resolve_ordinal_by_bdf(&b).unwrap_or_else(|e| panic!("OWL_PLE_DEV_B={b}: {e}"));
    Some((oa, ob))
}

/// 从 `ledger_json()` 里读 host 段的 `(bytes, mappings)`。
fn host_ledger(json: &str) -> (u64, u64) {
    let seg = json
        .split("\"host\":")
        .nth(1)
        .unwrap_or_else(|| panic!("ledger_json 无 host 段: {json}"));
    let bytes = seg
        .split("\"bytes\":")
        .nth(1)
        .and_then(|s| s.split([',', '}']).next())
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or_else(|| panic!("host 段无 bytes: {seg}"));
    let mappings = seg
        .split("\"mappings\":")
        .nth(1)
        .and_then(|s| s.split([',', '}']).next())
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or_else(|| panic!("host 段无 mappings: {seg}"));
    (bytes, mappings)
}

/// 确定性伪随机 f32 值(覆盖正负/大/小 —— FP8 量化边界)。
fn lcg_values(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = (s >> 40) as f32 / (1u64 << 24) as f32; // [0,1)
            (u * 2.0 - 1.0) * 1000.0
        })
        .collect()
}

/// 一次完整查表:ids → `PleLookupCall` → 与 CPU 参考逐位对拍。
///
/// `host_block` 可以是本端 owner 段,也可以是对端 attach 的同一段 ——
/// 这使 G1(单卡)与 G5(双卡)共用同一条判据。
async fn lookup_matches_cpu(
    c: &mut GpuClient,
    table: &PleTable,
    host_block: Bytes,
    ids: &[u64],
    label: &str,
) -> Result<(), String> {
    let dim = table.dim();
    let ids_u32: Vec<u32> = ids.iter().map(|&v| v as u32).collect();
    let ids_bytes: Vec<u8> = ids_u32.iter().flat_map(|v| v.to_le_bytes()).collect();
    let ids_blk = c
        .htod_async(
            Dtype::U32,
            &Shape::from(vec![ids.len()]),
            &ids_bytes,
            "ple.gate.ids",
        )
        .await
        .map_err(|e| format!("{label}: htod ids: {e}"))?;
    let out = c
        .alloc(Dtype::F16, ids.len() * dim, "ple.gate.out")
        .await
        .map_err(|e| format!("{label}: alloc out: {e}"))?
        .view(Dtype::F16, 2);

    let call = PleLookupCall::new(
        ids_blk.clone(),
        host_block,
        out.clone(),
        ids.len() as u64,
        dim as u64,
        table.scale(),
    )
    .map_err(|e| format!("{label}: builder: {e}"))?;
    c.launch(call.to_launch())
        .await
        .map_err(|e| format!("{label}: launch: {e}"))?;

    let mut got = vec![0u8; ids.len() * dim * 2];
    c.dtoh(&out, &mut got)
        .await
        .map_err(|e| format!("{label}: dtoh: {e}"))?;

    // CPU 参考:f32 逐元素 → f16 RNE(与核内 `__float2half_rn` 同序)
    let mut want_f32 = vec![0f32; ids.len() * dim];
    table
        .lookup_into(ids, &mut want_f32)
        .map_err(|e| format!("{label}: CPU lookup: {e}"))?;
    let mut mismatches = 0usize;
    for (i, &v) in want_f32.iter().enumerate() {
        let want = f16::from_f32(v).to_bits();
        let got_bits = u16::from_le_bytes([got[i * 2], got[i * 2 + 1]]);
        if want != got_bits {
            mismatches += 1;
            if mismatches <= 5 {
                eprintln!(
                    "{label}: 差异 i={i}(id={} col={}): want {want:#06x}({}) got {got_bits:#06x}({}) f32={v}",
                    ids[i / dim],
                    i % dim,
                    f16::from_bits(want),
                    f16::from_bits(got_bits)
                );
            }
        }
    }
    c.free(&[ids_blk.id, out.id])
        .await
        .map_err(|e| format!("{label}: free: {e}"))?;
    if mismatches != 0 {
        return Err(format!("{label}: {mismatches} 个元素与 CPU 参考不一致"));
    }
    Ok(())
}

#[tokio::test]
async fn ple_host_table_lookup_parity_and_ledger() {
    let Some(ord) = dev() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let mut c = assemble(ord);

    // ── 造表(小表:512 行 × 160 维 = 官方 head_dim)──────────────────
    let (rows, dim) = (512u64, 160usize);
    let values = lcg_values((rows as usize) * dim, 0xC0FF_EE12);
    let table = PleTable::from_f32_quantized(rows, dim, &values).expect("量化表");
    eprintln!(
        "[ple-G1] 表 {}×{} = {}B;scale = {:.6e}",
        rows,
        dim,
        table.data().len(),
        table.scale()
    );

    let vram_before = c.vram_snapshot().live;

    // ── 分配 host-mapped 段并灌表 ───────────────────────────────────
    let mut host = PleHostTable::alloc(&mut c, rows, dim, table.scale(), "ple.gate.table")
        .await
        .expect("host_alloc");
    host.upload(&table).expect("upload");
    assert_eq!(host.host_addr() & 0x3F, 0, "host 段应按 64B 对齐");

    // ── G2:host 账精确(只此一段)──────────────────────────────────
    let json = c.ledger_json().await.expect("ledger_json");
    let (hb, hm) = host_ledger(&json);
    assert_eq!(
        hb,
        table.data().len() as u64,
        "host_mapped_bytes 应等于表字节数"
    );
    assert_eq!(hm, 1, "应只有 1 条 host 映射");
    eprintln!("[ple-G2] host 账 = {hb}B / {hm} 映射 ✓");

    // ── G3:host 段不进设备显存 ─────────────────────────────────────
    let vram_after = c.vram_snapshot().live;
    assert_eq!(
        vram_after, vram_before,
        "host-mapped 表不应改变 vram.live({vram_before} → {vram_after})"
    );
    eprintln!("[ple-G3] vram.live 不变 = {vram_before}B ✓");

    // ── G1:GPU 查表 ≡ CPU 参考(逐位)────────────────────────────────
    // 覆盖:首行 / 末行 / 伪随机行 / 重复行(同 id 两处)。
    let ids: Vec<u64> = vec![0, 1, rows - 1, 17, 300, 42, 511, 300];
    lookup_matches_cpu(&mut c, &table, host.block(), &ids, "[ple-G1]")
        .await
        .unwrap_or_else(|e| panic!("{e}"));
    eprintln!(
        "[ple-G1] {} ids × {dim} 维逐位一致 ✓(含重复 id 与末行)",
        ids.len()
    );

    // ── 释放:host 账归零 ───────────────────────────────────────────
    host.release(&mut c).await.expect("host_release");
    let json = c.ledger_json().await.expect("ledger_json");
    let (hb, hm) = host_ledger(&json);
    assert_eq!((hb, hm), (0, 0), "释放后 host 账应归零");
    eprintln!("[ple-G2] 释放后 host 账归零 ✓");
}

/// **G5:一段 host 表,两卡共享**(TP 形态的机制门;`OWL_PLE_DEV_A/B`)。
///
/// 只验"rank1 能 attach 同一段并查出与 CPU 一致的结果" —— TP 的行切分
/// (rank0 左半 / rank1 右半 + all-reduce)属于 P3 接线,不在这道门里。
#[tokio::test]
async fn ple_host_table_two_gpu_attach() {
    let Some((oa, ob)) = two_devs() else {
        owl_shared::testkit::report::skip(
            "需 OWL_PLE_DEV_A / OWL_PLE_DEV_B(两条空闲卡 BDF,如 01:00.0 / C1:00.0)",
        );
        return;
    };
    assert_ne!(oa, ob, "A/B 必须是两张不同卡");
    let mut fa = assemble(oa);
    let mut fb = assemble(ob);

    let (rows, dim) = (512u64, 160usize);
    let table =
        PleTable::from_f32_quantized(rows, dim, &lcg_values((rows as usize) * dim, 0x5EED_5EED))
            .expect("量化表");
    let mut host = PleHostTable::alloc(&mut fa, rows, dim, table.scale(), "ple.gate.tp.table")
        .await
        .expect("rank0 host_alloc");
    host.upload(&table).expect("upload");

    // rank1 attach 同一段(不拥有 host 内存)
    let peer = PleHostTable::attach(
        &mut fb,
        host.host_addr(),
        rows,
        dim,
        table.scale(),
        "ple.gate.tp.attach",
    )
    .await
    .expect("rank1 host_attach");

    let ids: Vec<u64> = vec![0, 7, 255, rows - 1, 300, 300];
    lookup_matches_cpu(&mut fa, &table, host.block(), &ids, "[ple-G5 rank0]")
        .await
        .unwrap_or_else(|e| panic!("{e}"));
    lookup_matches_cpu(&mut fb, &table, peer.block(), &ids, "[ple-G5 rank1]")
        .await
        .unwrap_or_else(|e| panic!("{e}"));
    eprintln!("[ple-G5] 双卡 UVA 直读同一 host 段:两 rank 与 CPU 逐位一致 ✓");

    // 释放次序:先 detach(rank1)再 owner(rank0)
    peer.release(&mut fb).await.expect("rank1 host_release");
    host.release(&mut fa).await.expect("rank0 host_release");
    for (name, face) in [("rank0", &fa), ("rank1", &fb)] {
        let json = face.ledger_json().await.expect("ledger_json");
        let (hb, hm) = host_ledger(&json);
        assert_eq!((hb, hm), (0, 0), "{name} 释放后 host 账应归零");
    }
    eprintln!("[ple-G5] 两 rank host 账归零 ✓");
}

/// **G4:官方形状 51.2 GB 单段**(opt-in;`OWL_PLE_BIG=1`)。
///
/// 只验"分配得下 + 账精确 + 首尾行可写 + 能释放";不灌整表(那需要
/// 51.2 GB 源数据,属 P4 装载面的门)。
#[tokio::test]
async fn ple_host_table_official_size_big_arm() {
    if std::env::var_os("OWL_PLE_BIG").is_none() {
        owl_shared::testkit::report::skip("OWL_PLE_BIG 未设(51.2 GB host 段分配,按需开)");
        return;
    }
    let Some(ord) = dev() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let mut c = assemble(ord);
    // 官方 checkpoint 形状(config.json:320001536 行,head_dim 160)
    let (rows, dim) = (320_001_536u64, 160usize);
    let want_bytes = rows as usize * dim;
    let t0 = std::time::Instant::now();
    let mut host = PleHostTable::alloc(&mut c, rows, dim, 1.0, "ple.gate.table.big")
        .await
        .expect("51.2 GB host_alloc");
    eprintln!(
        "[ple-G4] 分配 {:.2} GiB 用时 {:.1}s",
        want_bytes as f64 / (1u64 << 30) as f64,
        t0.elapsed().as_secs_f64()
    );
    assert_eq!(host.bytes(), want_bytes);

    // 首行 / 末行各写一次(覆盖整段两端;中间不动 —— 分配本身已锁页)
    let first = vec![0x3Cu8; dim]; // 1.0
    let last = vec![0xC0u8; dim]; // -2.0
    host.write_rows(0, &first).expect("write first row");
    host.write_rows(rows - 1, &last).expect("write last row");

    let json = c.ledger_json().await.expect("ledger_json");
    let (hb, hm) = host_ledger(&json);
    assert_eq!(hb, want_bytes as u64, "host 账必须等于 51.2 GB");
    assert_eq!(hm, 1, "应只有 1 条 host 映射");
    eprintln!(
        "[ple-G4] host 账 = {:.2} GiB / {hm} 映射 ✓",
        hb as f64 / (1u64 << 30) as f64
    );

    host.release(&mut c).await.expect("host_release");
    let json = c.ledger_json().await.expect("ledger_json");
    let (hb, hm) = host_ledger(&json);
    assert_eq!((hb, hm), (0, 0), "释放后 host 账应归零");
    eprintln!("[ple-G4] 释放后归零 ✓");
}
