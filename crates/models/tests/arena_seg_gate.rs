//! **arena 段叶门**(2026-12-17):`Op::Seg` → `Arg::Segment` → 段解析,零 GPU。
//!
//! 为什么放在 owl-models:被验的是**模型层的声明面**(`TensorOps::seg` 与解释器
//! 的实参合成),而 CPU face 是同一套 `DeviceClient` 契约的对拍后端 —— 段身份
//! 在节点创建时定死、偏移由服务端账解析,这两件事都能在进程内证明。
//!
//! 三条断言:
//! 1. `TensorOps::seg` 产出的节点**没有父**、op = `Op::Seg{arena, seg}`（身份
//!    随节点走,不随求值顺序变）；
//! 2. 解释器把该叶当父时**合成 `Arg::Segment`**（不是 `Arg::Block`，也不是
//!    按 offset 0 读整块) —— 数值上等于写进该段的字节；
//! 3. `write_seg` 的段内越界/错 dtype **响亮拒**（错表在协议上不可表达）。

use owl_cpu::CpuFace;
use owl_iface::contract::{DeviceClient, Dtype};
use owl_iface::contract_vocab::SegDecl;
use owl_models::env::EnvProvider;
use owl_models::interpreters::eval_ops_env;
use owl_models::ops::{Op, PlanNode};
use owl_models::tensor::TensorOps;

fn le_f32(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

fn le_to_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// **段叶身份 + 数值往返**：arena 里的表就是核读到的表。
#[tokio::test]
async fn seg_leaf_reads_what_write_seg_wrote() {
    let mut face = CpuFace::new();
    const N: usize = 37;
    // 两段：`bias`（f32 行表）+ `rhs`（f32 行表）—— 声明顺序 = 段号顺序。
    let segs = [
        SegDecl::new(
            Dtype::F32,
            N,
            16,
            owl_iface::contract_vocab::SegKind::RowTable,
        ),
        SegDecl::new(
            Dtype::F32,
            N,
            16,
            owl_iface::contract_vocab::SegKind::RowTable,
        ),
    ];
    let (arena, m) = face
        .alloc_layout(&segs, 0, "seg-gate")
        .await
        .expect("申请 arena");
    assert_eq!(m.segs.len(), 2, "两段都该在 manifest 里");
    // 段 1 的偏移由服务端算（客户端只拿段号）
    assert!(m.segs[1].off_bytes >= m.segs[0].len_bytes, "段不重叠");
    assert_eq!(m.segs[0].off_bytes % 16, 0);
    assert_eq!(m.segs[1].off_bytes % 16, 0);

    let bias: Vec<f32> = (0..N).map(|i| (i as f32) * 0.25 - 2.0).collect();
    let rhs: Vec<f32> = (0..N).map(|i| 1.5 * (i as f32) + 0.5).collect();
    face.write_seg_queued(arena, 0, 0, Dtype::F32, le_f32(&bias))
        .await
        .expect("写段 0");
    face.write_seg_queued(arena, 1, 0, Dtype::F32, le_f32(&rhs))
        .await
        .expect("写段 1");
    face.settle_pending_writes().await.expect("收写回执");

    // 叶：身份 = (arena, seg)，**没有父**（偏移不由父链合成）
    let b = TensorOps::seg(arena, 0, Dtype::F32, vec![N]);
    let r = TensorOps::seg(arena, 1, Dtype::F32, vec![N]);
    assert!(b.operands().is_empty(), "段叶不该有父（身份不是继承来的）");
    assert!(
        matches!(b.op(), Op::Seg { arena: a, seg: 0 } if *a == arena),
        "op 必须是 Op::Seg{{arena, seg}}"
    );

    let root = b.add(&r);
    let out = eval_ops_env(&root, &mut face, EnvProvider::default(), None)
        .await
        .expect("解释器求值（Arg::Segment 解析）");
    let mut buf = vec![0u8; N * 4];
    face.dtoh(&out, &mut buf).await.expect("dtoh");
    let got = le_to_f32(&buf);
    for i in 0..N {
        let want = bias[i] + rhs[i];
        assert!(
            (got[i] - want).abs() <= 1e-5 * want.abs().max(1.0),
            "i={i} 实得 {} 期望 {want}",
            got[i]
        );
    }
}

/// **错表在协议上不可表达**：段内越界 / dtype 不符 / 段号越界都是响亮 Err。
#[tokio::test]
async fn write_seg_rejects_wrong_segment() {
    let mut face = CpuFace::new();
    let segs = [SegDecl::new(
        Dtype::F32,
        8,
        16,
        owl_iface::contract_vocab::SegKind::PosTable,
    )];
    let (arena, _) = face.alloc_layout(&segs, 0, "seg-bad").await.expect("申请");

    // 段内越界：8 元素 = 32B；在 8B 处写 32B ⇒ 超段长
    let e = face
        .write_seg(arena, 0, 8, Dtype::F32, le_f32(&[0.0; 8]))
        .await
        .expect_err("段内越界必须拒");
    assert!(e.to_string().contains("段内越界"), "错误要能行动：{e}");

    // dtype 不符：声明 F32，实写 F16
    let e = face
        .write_seg(arena, 0, 0, Dtype::F16, vec![0u8; 8])
        .await
        .expect_err("dtype 不符必须拒");
    assert!(e.to_string().contains("dtype"), "错误要能行动：{e}");

    // 段号越界
    assert!(face
        .write_seg(arena, 9, 0, Dtype::F32, le_f32(&[0.0; 8]))
        .await
        .is_err());

    // 正常写仍然通（拒的是错用法，不是功能）
    face.write_seg(arena, 0, 0, Dtype::F32, le_f32(&[1.0; 8]))
        .await
        .expect("合法写");
}
