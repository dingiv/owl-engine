//! **PLE P3 门** —— gate / short-conv GPU 核 与 CPU 参考对拍(2026-11-15)。
//!
//! 判据(与 `docs/devlog/models/qwen4-ngram-ple.md` §3 的 P3 行对齐):
//! - **G1 gate 对拍**:`owl_ple_gate_f16` vs `models::ple::math::ple_gate`,
//!   覆盖 hc = 1 与 hc = 4(HC 主干的数值面;层接线留 P4);
//! - **G2 conv prefill 对拍**:输出 + **推进后的状态** 与
//!   `DilatedConvState` 逐元素一致;
//! - **G3 prefill == stepwise**:一次 chunk 吃 T 个 token ≡ 逐步 step T 次
//!   (状态初值非零;同序求和 ⇒ 期望逐位);
//! - **G4 确定性**:同输入两次发射逐字节一致。
//!
//! 运行(GPU 串行):
//! ```bash
//! OWL_TEST_DEVICE=01:00.0 cargo test -p owl-engine --test ple_p3_gate -- --test-threads=1 --nocapture
//! ```

use half::f16;
use owl_cuda::{Command, DeviceClient as _, DeviceSelector, GpuClient, GpuServer};
use owl_iface::contract::{Bytes, Dtype, Shape};
use owl_kernels::client::ple::{PleConvCall, PleGateCall};
use owl_models::ple::math::{ple_gate, DilatedConvState};

fn assemble(ordinal: usize) -> GpuClient {
    let (tx, rx) = std::sync::mpsc::channel::<Command>();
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
        .name("owl-ple-p3".into())
        .spawn(move || server.run().expect("server run 异常退出"))
        .expect("起 server 线程失败");
    client
}

fn dev() -> Option<usize> {
    owl_cuda::test_device_ordinal_opt()
}

/// 确定性伪随机 f32(非零;覆盖正负)
fn lcg(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = (s >> 40) as f32 / (1u64 << 24) as f32;
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn f16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|x| f16::from_f32(*x).to_bits().to_le_bytes())
        .collect()
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn f16_values(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|b| f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
        .collect()
}

fn f32_values(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

async fn upload_f16(c: &mut GpuClient, shape: Vec<usize>, v: &[f32], name: &str) -> Bytes {
    c.htod_async(Dtype::F16, &Shape::from(shape), &f16_bytes(v), name)
        .await
        .unwrap_or_else(|e| panic!("{name}: {e}"))
}

async fn upload_f32(c: &mut GpuClient, shape: Vec<usize>, v: &[f32], name: &str) -> Bytes {
    c.htod_async(Dtype::F32, &Shape::from(shape), &f32_bytes(v), name)
        .await
        .unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// **G1:gate 核 vs `ple::math::ple_gate`**(hc = 1 / 4)
#[tokio::test]
async fn ple_gate_matches_reference() {
    let Some(ord) = dev() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let mut c = assemble(ord);
    let (t, h) = (5usize, 8usize);
    for hc in [1usize, 4usize] {
        let ch = h * hc;
        let key = lcg(t * ch, 0x11_0000 + hc as u64, 1.0);
        let value = lcg(t * h, 0x22_0000 + hc as u64, 1.0);
        let hidden = lcg(t * ch, 0x33_0000 + hc as u64, 1.0);
        let nk = lcg(ch, 0x44_0000 + hc as u64, 0.5);
        let nq = lcg(ch, 0x55_0000 + hc as u64, 0.5);
        let ncw = lcg(ch, 0x66_0000 + hc as u64, 0.5);
        let eps = 1e-6f32;

        let k_blk = upload_f16(&mut c, vec![t, ch], &key, "ple.key").await;
        let v_blk = upload_f16(&mut c, vec![t, h], &value, "ple.value").await;
        let h_blk = upload_f16(&mut c, vec![t, ch], &hidden, "ple.hidden").await;
        let nk_blk = upload_f16(&mut c, vec![ch], &nk, "ple.nk").await;
        let nq_blk = upload_f16(&mut c, vec![ch], &nq, "ple.nq").await;
        let ncw_blk = upload_f16(&mut c, vec![ch], &ncw, "ple.ncw").await;
        let out = c
            .alloc(Dtype::F16, t * 2 * ch, "ple.gate.out")
            .await
            .expect("alloc")
            .view(Dtype::F16, 2);

        let call = PleGateCall::new(
            k_blk.clone(),
            v_blk.clone(),
            h_blk.clone(),
            nk_blk.clone(),
            nq_blk.clone(),
            ncw_blk.clone(),
            out.clone(),
            t,
            h,
            hc,
            eps,
        )
        .expect("builder");
        c.launch(call.to_launch()).await.expect("launch gate");

        let mut got = vec![0u8; t * 2 * ch * 2];
        c.dtoh(&out, &mut got).await.expect("dtoh");
        let got = f16_values(&got);

        // CPU 参考:f16 输入转 f32(与核读到的值一致)
        let f = |v: &[f32]| -> Vec<f32> { v.iter().map(|x| f16::from_f32(*x).to_f32()).collect() };
        let want = ple_gate(
            &f(&key),
            &f(&value),
            &f(&hidden),
            &f(&nk),
            &f(&nq),
            &f(&ncw),
            hc,
            h,
            eps,
        )
        .expect("参考 gate");

        let mut worst = 0.0f32;
        for (name, got_part, want_part) in [
            ("gated", &got[..t * ch], &want.gated[..]),
            ("conv", &got[t * ch..], &want.conv_input[..]),
        ] {
            let maxd = got_part
                .iter()
                .zip(want_part)
                .map(|(a, b)| (a - b).abs() / (1.0 + b.abs()))
                .fold(0.0f32, f32::max);
            worst = worst.max(maxd);
            assert!(maxd <= 3e-3, "hc={hc} {name}: 最大相对差 {maxd:.3e}");
        }
        eprintln!("[ple-G1 hc={hc}] gate 输出与 CPU 参考一致(worst 相对差 {worst:.2e})✓");
        c.free(&[
            k_blk.id, v_blk.id, h_blk.id, nk_blk.id, nq_blk.id, ncw_blk.id, out.id,
        ])
        .await
        .expect("free");
    }
}

/// **G2 + G3 + G4**:conv prefill 对拍(含状态推进)、prefill ≡ stepwise、确定性
#[tokio::test]
async fn ple_conv_matches_reference_and_stepwise() {
    let Some(ord) = dev() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let mut c = assemble(ord);
    let (t_n, ch, k, d) = (6usize, 64usize, 4usize, 3usize);
    let state_len = (k - 1) * d;
    // 核读到的值是 f16(x)/f16(w) ⇒ 参考链也必须用同一批取整值(否则比的是
    // 两条不同的输入,不是核的正确性)
    let round =
        |v: Vec<f32>| -> Vec<f32> { v.iter().map(|x| f16::from_f32(*x).to_f32()).collect() };
    let x = round(lcg(t_n * ch, 0xA1_0001, 1.0));
    let w = round(lcg(ch * k, 0xA2_0002, 0.5));
    // 非零初态(否则"状态推进"无意义);f32 直传,不过 f16
    let s0 = lcg(ch * state_len, 0xA3_0003, 0.5);

    let x_blk = upload_f16(&mut c, vec![t_n, ch], &x, "ple.conv.x").await;
    let w_blk = upload_f16(&mut c, vec![ch, k], &w, "ple.conv.w").await;
    let st_blk = upload_f32(&mut c, vec![1, ch, state_len], &s0, "ple.conv.state").await;
    let slots = upload_f32(&mut c, vec![1], &[0.0], "ple.conv.slots").await;
    let out = c
        .alloc(Dtype::F16, t_n * ch, "ple.conv.out")
        .await
        .expect("alloc")
        .view(Dtype::F16, 2);

    // ── G2:prefill 输出 + 推进后的状态 ──────────────────────────────
    let call = PleConvCall::new(
        x_blk.clone(),
        w_blk.clone(),
        st_blk.clone(),
        slots.clone(),
        out.clone(),
        t_n,
        ch,
        k,
        d,
        state_len,
        false,
    )
    .expect("builder");
    c.launch(call.to_launch()).await.expect("launch prefill");
    let mut got_out = vec![0u8; t_n * ch * 2];
    c.dtoh(&out, &mut got_out).await.expect("dtoh out");
    let got_out = f16_values(&got_out);
    let mut got_state = vec![0u8; ch * state_len * 4];
    c.dtoh(&st_blk, &mut got_state).await.expect("dtoh state");
    let got_state = f32_values(&got_state);

    let mut conv = DilatedConvState::with_state(ch, k, d, s0.clone()).expect("参考状态");
    let want_out = conv.prefill(&x, t_n, &w).expect("参考 prefill");
    let maxd = got_out
        .iter()
        .zip(&want_out)
        .map(|(a, b)| (a - b).abs() / (1.0 + b.abs()))
        .fold(0.0f32, f32::max);
    assert!(maxd <= 3e-3, "prefill 输出最大相对差 {maxd:.3e}");
    for (i, (a, b)) in got_state.iter().zip(conv.state()).enumerate() {
        assert!(
            (a - b).abs() <= 1e-5 * (1.0 + b.abs()),
            "state[{i}] {a} vs {b}"
        );
    }
    eprintln!("[ple-G2] prefill 输出 + 状态推进与 CPU 参考一致(worst {maxd:.2e})✓");

    // ── G3:prefill ≡ stepwise(同初态;逐 token step)──────────────────
    let st3 = upload_f32(&mut c, vec![1, ch, state_len], &s0, "ple.conv.state3").await;
    let mut step_rows: Vec<f32> = Vec::with_capacity(t_n * ch);
    for t in 0..t_n {
        let xt = upload_f16(&mut c, vec![1, ch], &x[t * ch..(t + 1) * ch], "ple.conv.xt").await;
        let out1 = c
            .alloc(Dtype::F16, ch, "ple.conv.out1")
            .await
            .expect("alloc")
            .view(Dtype::F16, 2);
        let call = PleConvCall::new(
            xt.clone(),
            w_blk.clone(),
            st3.clone(),
            slots.clone(),
            out1.clone(),
            1,
            ch,
            k,
            d,
            state_len,
            true,
        )
        .expect("step builder");
        c.launch(call.to_launch()).await.expect("launch step");
        let mut row = vec![0u8; ch * 2];
        c.dtoh(&out1, &mut row).await.expect("dtoh row");
        step_rows.extend(f16_values(&row));
        c.free(&[xt.id, out1.id]).await.expect("free step");
    }
    assert_eq!(step_rows.len(), got_out.len());
    for (i, (a, b)) in step_rows.iter().zip(&got_out).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "prefill vs stepwise i={i}: {a} vs {b}"
        );
    }
    let mut got_state3 = vec![0u8; ch * state_len * 4];
    c.dtoh(&st3, &mut got_state3).await.expect("dtoh st3");
    let got_state3 = f32_values(&got_state3);
    for (i, (a, b)) in got_state3.iter().zip(&got_state).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "终态 prefill vs stepwise i={i}: {a} vs {b}"
        );
    }
    eprintln!("[ple-G3] prefill ≡ stepwise({t_n} 步)逐位一致(输出 + 终态)✓");

    // ── G4:确定性(同输入再发一次)───────────────────────────────────
    let st4 = upload_f32(&mut c, vec![1, ch, state_len], &s0, "ple.conv.state4").await;
    let out4 = c
        .alloc(Dtype::F16, t_n * ch, "ple.conv.out4")
        .await
        .expect("alloc")
        .view(Dtype::F16, 2);
    let call = PleConvCall::new(
        x_blk.clone(),
        w_blk.clone(),
        st4.clone(),
        slots.clone(),
        out4.clone(),
        t_n,
        ch,
        k,
        d,
        state_len,
        false,
    )
    .expect("builder");
    c.launch(call.to_launch()).await.expect("launch prefill 2");
    let mut got2 = vec![0u8; t_n * ch * 2];
    c.dtoh(&out4, &mut got2).await.expect("dtoh 2");
    assert_eq!(got2, f16_bytes(&got_out), "两次发射必须逐字节一致");
    eprintln!("[ple-G4] 同输入两次发射逐字节一致 ✓");

    c.free(&[
        x_blk.id, w_blk.id, st_blk.id, slots.id, out.id, st3.id, st4.id, out4.id,
    ])
    .await
    .expect("free");
}
