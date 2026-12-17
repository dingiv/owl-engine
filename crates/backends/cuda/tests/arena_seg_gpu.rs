//! **arena 段门（真卡）**（2026-12-17）：`alloc_layout` → `write_seg` → 发射。
//!
//! 为什么单独一门：`Op::Seg` / `Arg::Segment` / `write_seg` 三件的契约只能在
//! **真 server** 上验 —— 段偏移由服务端账房算，客户端拿不到块 id。CPU 面对拍门
//! （`owl-models --test arena_seg_gate`）已覆盖语义面，这里补**真搬运 + 真发射**。
//!
//! 断言：
//! 1. `write_seg` 写进去的字节，被核按 `Arg::Segment` 解析后**逐位读到**；
//! 2. 段内偏移（`off_bytes`）落点正确（两张表写进同一 arena 的不同段）；
//! 3. 段内越界 / dtype 不符 **响亮拒**（服务端权威，不静默落邻段）。
//!
//! 运行：`OWL_TEST_DEVICE=41:00.0 cargo test -p owl-cuda --test arena_seg_gpu`

use owl_cuda::{
    test_device_ordinal_opt, Arg, Bytes, Command, DeviceClient as _, DeviceSelector, Dtype,
    GpuClient, GpuServer, KernelSource, LaunchMsg,
};
use owl_iface::contract_vocab::{layout_manifest, SegDecl, SegKind};

const ADD_KERNEL: &str = "owl_add_f32";

fn assemble() -> Option<GpuClient> {
    let ordinal = test_device_ordinal_opt()?;
    let (tx, rx) = std::sync::mpsc::channel::<Command>();
    let server = GpuServer::new(rx, DeviceSelector::Ordinal(ordinal), None);
    let client = GpuClient::new(tx);
    std::thread::Builder::new()
        .name("owl-arena-seg".into())
        .spawn(move || {
            if let Err(e) = server.run() {
                eprintln!("[arena_seg_gpu] server 退出(Err): {e}");
            }
        })
        .expect("起 server 线程失败");
    Some(client)
}

fn le_f32(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

fn le_to_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[tokio::test]
async fn seg_args_read_what_write_seg_wrote() {
    let Some(mut face) = assemble() else {
        eprintln!("OWL_TEST_DEVICE 未设 = skip（不隐式选卡）");
        return;
    };
    const N: usize = 1000; // 非 256 对齐：顺带验尾块
    let decls = [
        SegDecl::new(Dtype::F32, N, 16, SegKind::RowTable),
        SegDecl::new(Dtype::F32, N, 16, SegKind::RowTable),
        SegDecl::new(Dtype::F32, N, 16, SegKind::Generic),
    ];
    let (arena, m) = face
        .alloc_layout(&decls, 0, "arena-seg-gpu")
        .await
        .expect("alloc_layout");
    assert_eq!(m.segs.len(), 3);
    let a: Vec<f32> = (0..N).map(|i| (i as f32) * 0.5 - 7.0).collect();
    let b: Vec<f32> = (0..N).map(|i| 1.25 * (i as f32) + 3.0).collect();
    face.write_seg_queued(arena, 0, 0, Dtype::F32, le_f32(&a))
        .await
        .expect("写段 0");
    face.write_seg_queued(arena, 1, 0, Dtype::F32, le_f32(&b))
        .await
        .expect("写段 1");
    face.settle_pending_writes().await.expect("收写回执");

    // 输出块（普通 alloc；段也可当输出,这里只验入参面）
    let out = face
        .alloc(Dtype::F32, N, "arena-seg-out")
        .await
        .expect("out");
    let msg = LaunchMsg {
        kernel: KernelSource {
            name: ADD_KERNEL.into(),
            source: owl_kernels::ops::source(ADD_KERNEL).to_string(),
        },
        args: vec![
            // **段实参**：只有 (arena, seg)，没有偏移
            Arg::Segment {
                arena,
                seg: 0,
                dtype: Dtype::F32,
                rank: 1,
            },
            Arg::Segment {
                arena,
                seg: 1,
                dtype: Dtype::F32,
                rank: 1,
            },
            Arg::block(out.id, Dtype::F32, 1),
            Arg::U64(N as u64),
        ],
        grid: ((N as u32).div_ceil(256), 1, 1),
        block: (256, 1, 1),
        shared_mem: 0,
        out_elems: N,
    };
    face.launch(msg).await.expect("launch(add)");

    let mut buf = vec![0u8; N * 4];
    face.dtoh(&out, &mut buf).await.expect("dtoh");
    let got = le_to_f32(&buf);
    for i in 0..N {
        let want = a[i] + b[i];
        assert!(
            (got[i] - want).abs() <= 1e-4 * want.abs().max(1.0),
            "i={i} 实得 {} 期望 {want}（段写/解析错位？）",
            got[i]
        );
    }

    // **错用法全拒**（服务端权威）：段内越界 / dtype 不符 / 未知 arena。
    assert!(face
        .write_seg(arena, 0, 8, Dtype::F32, le_f32(&[0.0; N]))
        .await
        .is_err());
    assert!(face
        .write_seg(arena, 0, 0, Dtype::F16, vec![0u8; 8])
        .await
        .is_err());
    assert!(face
        .write_seg(arena + 999, 0, 0, Dtype::F32, le_f32(&[0.0; 4]))
        .await
        .is_err());

    face.free_layout(arena).await.expect("free_layout");
    face.free(&[out.id]).await.expect("free out");
    let _ = (
        layout_manifest(0, &decls).expect("布局"),
        Bytes::new(0, 0, Dtype::F32, 0),
    );
}
