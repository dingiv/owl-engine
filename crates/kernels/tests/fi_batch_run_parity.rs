//! **FI 批 run 数值恒等门**(M2b Step 1;2026-11-27)。
//!
//! 问题:spec 回合合批(M2)要把两路 verify 行拼成**一次** FI 调用
//! (`qo_indptr=[0,8,16]`、`kv_indptr=[0,na,na+nb]`、`last_len=[la,lb]`、
//! `batch_size=2`)。上游核本来就支持 B>1,但 owl 侧过去恒传 `batch=1`
//! —— 这条门回答的是:**批跑的输出与两路各自单跑逐行一致吗?**
//!
//! ## 判据
//!
//! 两条 KV 内容**完全不同**的序列(不同 ctx、不同页链、不同数据),
//! 分别单跑一次,再合批跑一次,逐行对拍:
//! - 合批第 `[0, R)` 行 == 序列 A 单跑;
//! - 合批第 `[R, 2R)` 行 == 序列 B 单跑。
//!
//! 掩码/页链/`last_len` 任何一处口径错 ⇒ 差 O(1)(注意力读到别家的 KV);
//! 只有 split-kv 归约顺序差异时 ⇒ 差 ~1e-3 量级(f16 输出)。故门线 = 5e-3。
//!
//! ## 为什么要在"伪捕获窗"下跑(与生产同姿态)
//!
//! `run` 侧拿不到设备上的逐序列页数(它们在图输入槽里)⇒ `run` 自己建的那张
//! plan 只能按**均分上界**算(形状档)。生产档 `[kernel] fi_plan = "baked"`
//! ⇒ `plan_restore=false` ⇒ **图不烘表**,当步真表由引擎在图外
//! `flashinfer_fi_plan_sync` 刷入。本门照抄这三步:
//! 1. 先 eager 跑一次(让均分上界的 plan 入缓存 —— 对应生产 warmup);
//! 2. 置 `capture_flag`(让 `run` 的 `activate` 走"窗内不自携"分支);
//! 3. 刷**真页数**的 plan,再跑 —— 核读到的就是引擎刷的那张表。
//!
//! 单序列腿(b=1)的 plan 恒为真值,不需要这层包装。
//!
//! 用法:
//! ```text
//! CUDA_VISIBLE_DEVICES=<UUID> OWL_TEST_DEVICE=0 \
//!   cargo test --release -p owl-kernels --features device,flashinfer \
//!   --test fi_batch_run_parity -- --test-threads=1 --nocapture
//! ```
#![cfg(feature = "device")]

mod fi_support;
use fi_support::{f16_to_f32, TestRes, H, HD, HKV, PAGE};
use owl_macros::owl_test;

use owl_kernels::contract::{Arg, Dtype, KernelSource, LaunchMsg};
use owl_kernels::device::Exec;

/// verify 深度 7 ⇒ 每序列 8 行(与生产 M2 同形)
const ROWS: usize = 8;

/// 一条序列的**批跑几何**:(ctx token 数, 页链起点)
#[derive(Clone, Copy)]
struct SeqCase {
    ctx: usize,
    page0: usize,
}

impl SeqCase {
    fn pages(&self) -> usize {
        self.ctx.div_ceil(PAGE)
    }
    /// 末页有效 token 数(1..=PAGE)
    fn last_len(&self) -> u32 {
        let nb = self.pages();
        (self.ctx - (nb - 1) * PAGE) as u32
    }
}

fn u32s(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn f16s(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn lcg_f16(n: usize, seed: u32) -> Vec<u16> {
    (0..n)
        .map(|i| {
            let x = seed
                .wrapping_mul(0x9E37_79B9)
                .wrapping_add((i as u32).wrapping_mul(0x85EB_CA6B));
            half::f16::from_f32(((x & 0xFFFF) as f32 / 65535.0 - 0.5) * 4.0).to_bits()
        })
        .collect()
}

/// 池元素偏移(kNHD `[nb, page, hkv, hd]`)
fn knhd(page_id: usize, tok: usize, h: usize, d: usize) -> usize {
    ((page_id * PAGE + tok) * HKV + h) * HD + d
}

/// 一条 `PREFILL_FI`(f16 臂)发射消息 —— 槽序与 `PREFILL_FI_SLOTS` 逐字对位。
#[allow(clippy::too_many_arguments)]
fn fi_msg(
    q: u64,
    kc: u64,
    vc: u64,
    q_cu: u64,
    indices: u64,
    indptr: u64,
    last_len: u64,
    wr: u64,
    out: u64,
    total_rows: usize,
    ctx_total: usize,
    out_elems: usize,
) -> LaunchMsg {
    let hd = HD as f32;
    LaunchMsg {
        kernel: KernelSource {
            name: owl_kernels::client::flashinfer::PREFILL_FI.to_string(),
            source: String::new(),
        },
        args: vec![
            Arg::block(q, Dtype::F16, 2),
            Arg::block(kc, Dtype::F16, 1),
            Arg::block(vc, Dtype::F16, 1),
            Arg::block(q_cu, Dtype::U32, 1),
            Arg::block(indices, Dtype::U32, 1),
            Arg::block(indptr, Dtype::U32, 1),
            Arg::block(last_len, Dtype::U32, 1),
            Arg::block(wr, Dtype::F16, 1),
            Arg::block(out, Dtype::F16, 2),
            Arg::U64(total_rows as u64),
            Arg::U64(ctx_total as u64),
            Arg::U64(total_rows as u64),
            Arg::U64(H as u64),
            Arg::U64(HKV as u64),
            Arg::U64(HD as u64),
            Arg::U64(PAGE as u64),
            Arg::U64(((1.0f32 / hd.sqrt()).to_bits()) as u64),
            Arg::I32(-1), // window_left(−1 = 关;探针族显式,勿缺槽)
        ],
        grid: (0, 0, 0),
        block: (0, 0, 0),
        shared_mem: 0,
        out_elems,
    }
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max)
}

#[owl_test(gpu)]
fn fi_batch_run_matches_serial() {
    // 族装配参数:图档(形状对 ctx 切分恒定)+ **宿主权威表**(生产 `fi_plan="baked"`)
    owl_kernels::family::flashinfer::configure(owl_kernels::family::flashinfer::FlashinferCfg {
        cuda_graph: true,
        plan_restore: false,
        ..Default::default()
    })
    .expect("族装配参数");

    let mut res = TestRes::new(owl_cuda::test_device_ordinal());
    let mut exec = Exec::new();
    let active: &[&str] = &[
        owl_kernels::client::flashinfer::PREFILL_FI,
        "vllm_reshape_and_cache_f16_knhd",
    ];
    let mut reg = owl_kernels::registry::OpRegistry::init_all_with(
        owl_kernels::server::family_factories(),
        &mut res,
        &mut exec,
        Some(active),
    )
    .expect("注册表装配");

    // ── 两条序列:ctx 不同 + 末页半满 + 数据不同 ──
    let cases = [
        // 4 页,last_len=4(半满)
        SeqCase { ctx: 100, page0: 0 },
        // 6 页,last_len=5(半满)
        SeqCase { ctx: 165, page0: 4 },
    ];
    let nb_total: usize = cases.iter().map(|c| c.pages()).sum();

    // 池:k/v 各 nb_total 页;逐序列按**自己的**页链灌数据(两条内容互不相同)
    let pool = nb_total * PAGE * HKV * HD;
    let mut k_host = vec![0u16; pool];
    let mut v_host = vec![0u16; pool];
    for (si, c) in cases.iter().enumerate() {
        let kd = lcg_f16(c.ctx * HKV * HD, 101 + si as u32);
        let vd = lcg_f16(c.ctx * HKV * HD, 201 + si as u32);
        for t in 0..c.ctx {
            let page_id = c.page0 + t / PAGE;
            let slot = t % PAGE;
            for h in 0..HKV {
                for d in 0..HD {
                    let src = (t * HKV + h) * HD + d;
                    let dst = knhd(page_id, slot, h, d);
                    k_host[dst] = kd[src];
                    v_host[dst] = vd[src];
                }
            }
        }
    }
    let k_b = res.upload(&f16s(&k_host));
    let v_b = res.upload(&f16s(&v_host));
    let wr_b = res.zeros(8);

    // 真页表(逐序列链)与批页表(两链拼接 —— 本布局下即恒等)
    let chain: Vec<u32> = cases
        .iter()
        .flat_map(|c| (c.page0..c.page0 + c.pages()).map(|p| p as u32))
        .collect();
    assert_eq!(chain.len(), nb_total);
    let idx_b = res.upload(&u32s(&chain));
    // 逐序列页链表(单跑腿专用:只含本序列的页)
    let idx_seq: Vec<u64> = cases
        .iter()
        .map(|c| {
            res.upload(&u32s(
                &(c.page0..c.page0 + c.pages())
                    .map(|p| p as u32)
                    .collect::<Vec<_>>(),
            ))
            .id
        })
        .collect();

    // q:每序列 ROWS 行,各自独立数据
    let mut q_host = Vec::with_capacity(ROWS * cases.len() * H * HD);
    for (si, _) in cases.iter().enumerate() {
        q_host.extend(lcg_f16(ROWS * H * HD, 301 + si as u32));
    }
    let q_batch_b = res.upload(&f16s(&q_host));
    let q_a_b = res.upload(&f16s(&q_host[..ROWS * H * HD]));
    let q_b_b = res.upload(&f16s(&q_host[ROWS * H * HD..]));

    // ── 腿 1/2:逐序列单跑(b=1,plan 恒为真值)──
    let mut serial: Vec<Vec<f32>> = Vec::new();
    for (i, c) in cases.iter().enumerate() {
        let nb = c.pages();
        let q_cu = res.upload(&u32s(&[0, ROWS as u32]));
        let indptr = res.upload(&u32s(&[0, nb as u32]));
        let ll = res.upload(&u32s(&[c.last_len()]));
        let out = res.zeros(ROWS * H * HD * 2);
        let msg = fi_msg(
            if i == 0 { q_a_b.id } else { q_b_b.id },
            k_b.id,
            v_b.id,
            q_cu.id,
            idx_seq[i],
            indptr.id,
            ll.id,
            wr_b.id,
            out.id,
            ROWS,
            c.ctx,
            ROWS * H * HD,
        );
        reg.execute(&msg, &mut res, &mut exec).expect("FI 单跑");
        res.stream.synchronize().expect("sync");
        serial.push(
            res.take_u16(out.id)
                .iter()
                .map(|&h| f16_to_f32(h))
                .collect(),
        );
    }

    // ── 腿 3:合批(B=2)──
    let rows_total = ROWS * cases.len();
    let q_cu_b = res.upload(&u32s(&[0, ROWS as u32, rows_total as u32]));
    let mut kv_indptr_host = vec![0u32];
    for c in &cases {
        kv_indptr_host.push(kv_indptr_host.last().copied().unwrap() + c.pages() as u32);
    }
    let indptr_b = res.upload(&u32s(&kv_indptr_host));
    let ll_b = res.upload(&u32s(
        &cases.iter().map(|c| c.last_len()).collect::<Vec<_>>(),
    ));
    let out_b = res.zeros(rows_total * H * HD * 2);
    let ctx_max = cases.iter().map(|c| c.ctx).max().unwrap();
    let msg_batch = fi_msg(
        q_batch_b.id,
        k_b.id,
        v_b.id,
        q_cu_b.id,
        idx_b.id,
        indptr_b.id,
        ll_b.id,
        wr_b.id,
        out_b.id,
        rows_total,
        ctx_max,
        rows_total * H * HD,
    );

    // ① 生产 warmup:窗外的"均分上界"plan 入缓存(输出不作为判据)
    reg.execute(&msg_batch, &mut res, &mut exec)
        .expect("FI 批跑 warmup");
    res.stream.synchronize().expect("sync");

    // ② 引擎角色:把**真页数**的 plan 刷进 int_ws(窗外 —— plan 内含 H2D,
    //    捕获窗内会被结构化拒)
    let mut seqs: Vec<(u32, u32)> = Vec::new();
    for c in &cases {
        seqs.push((ROWS as u32, c.pages() as u32));
    }
    let dummy = res.zeros(2);
    let dummy_id = dummy.id;
    let sync_msg = owl_kernels::family::flashinfer::plan_sync_msg(
        dummy, rows_total, ctx_max, H, HKV, HD, PAGE, -1, &seqs,
    );
    let got = reg
        .execute(&sync_msg, &mut res, &mut exec)
        .expect("FI plan 刷表");
    assert_eq!(got.id, dummy_id, "plan 刷表回执块必须原样奉还");

    // ③ 进"伪捕获窗":run 的 activate 走"图不自携表"分支(生产 baked 档)
    res.capture_flag = true;

    // ④ 回放(真实例是图 replay;本门用同一条发射腿)
    reg.execute(&msg_batch, &mut res, &mut exec)
        .expect("FI 批跑");
    res.stream.synchronize().expect("sync");
    res.capture_flag = false;

    let batch: Vec<f32> = res
        .take_u16(out_b.id)
        .iter()
        .map(|&h| f16_to_f32(h))
        .collect();

    // ── 判据 ──
    let mut worst = 0f32;
    for (i, s) in serial.iter().enumerate() {
        let lo = i * ROWS * H * HD;
        let hi = lo + ROWS * H * HD;
        let d = max_abs(s, &batch[lo..hi]);
        worst = worst.max(d);
        println!(
            "[fi-batch] seq{i}(ctx={} pages={}) 行 max|批−单| = {d:.3e}",
            cases[i].ctx,
            cases[i].pages()
        );
    }
    // 交叉判据:两路数据不同 ⇒ 合批若把某路的行读成另一路,差必然 O(1)
    let cross = max_abs(&serial[0], &batch[ROWS * H * HD..2 * ROWS * H * HD]);
    println!("[fi-batch] 交叉对照 max|A单 − B行| = {cross:.3e}(应远大于门线)");
    assert!(
        cross > 1e-2,
        "两条序列的 KV/q 内容太像,本门失去判别力(cross={cross:.3e})"
    );
    assert!(
        worst <= 5e-3,
        "FI 批跑与单跑不一致:max|差| = {worst:.3e} > 5e-3"
    );
}

/// **二分腿**:两序列 ctx 相同 ⇒ `run` 侧"均分上界"恰好等于真页数(无需刷表),
/// 用来把"核的批语义"与"plan 刷表通路"分开归因。
#[owl_test(gpu)]
fn fi_batch_run_equal_pages_matches_serial() {
    owl_kernels::family::flashinfer::configure(owl_kernels::family::flashinfer::FlashinferCfg {
        cuda_graph: true,
        plan_restore: false,
        ..Default::default()
    })
    .expect("族装配参数");
    let mut res = TestRes::new(owl_cuda::test_device_ordinal());
    let mut exec = Exec::new();
    let active: &[&str] = &[
        owl_kernels::client::flashinfer::PREFILL_FI,
        "vllm_reshape_and_cache_f16_knhd",
    ];
    let mut reg = owl_kernels::registry::OpRegistry::init_all_with(
        owl_kernels::server::family_factories(),
        &mut res,
        &mut exec,
        Some(active),
    )
    .expect("注册表装配");

    let cases = [
        SeqCase { ctx: 100, page0: 0 },
        SeqCase { ctx: 100, page0: 4 },
    ];
    let nb_total: usize = cases.iter().map(|c| c.pages()).sum();
    let pool = nb_total * PAGE * HKV * HD;
    let mut k_host = vec![0u16; pool];
    let mut v_host = vec![0u16; pool];
    for (si, c) in cases.iter().enumerate() {
        let kd = lcg_f16(c.ctx * HKV * HD, 101 + si as u32);
        let vd = lcg_f16(c.ctx * HKV * HD, 201 + si as u32);
        for t in 0..c.ctx {
            let (page_id, slot) = (c.page0 + t / PAGE, t % PAGE);
            for h in 0..HKV {
                for d in 0..HD {
                    let src = (t * HKV + h) * HD + d;
                    let dst = knhd(page_id, slot, h, d);
                    k_host[dst] = kd[src];
                    v_host[dst] = vd[src];
                }
            }
        }
    }
    let k_b = res.upload(&f16s(&k_host));
    let v_b = res.upload(&f16s(&v_host));
    let wr_b = res.zeros(8);
    let chain: Vec<u32> = cases
        .iter()
        .flat_map(|c| (c.page0..c.page0 + c.pages()).map(|p| p as u32))
        .collect();
    let idx_b = res.upload(&u32s(&chain));
    let idx_seq: Vec<u64> = cases
        .iter()
        .map(|c| {
            res.upload(&u32s(
                &(c.page0..c.page0 + c.pages())
                    .map(|p| p as u32)
                    .collect::<Vec<_>>(),
            ))
            .id
        })
        .collect();
    let mut q_host = Vec::new();
    for (si, _) in cases.iter().enumerate() {
        q_host.extend(lcg_f16(ROWS * H * HD, 301 + si as u32));
    }
    let q_batch_b = res.upload(&f16s(&q_host));
    let q_a_b = res.upload(&f16s(&q_host[..ROWS * H * HD]));
    let q_b_b = res.upload(&f16s(&q_host[ROWS * H * HD..]));

    let mut serial = Vec::new();
    for (i, c) in cases.iter().enumerate() {
        let nb = c.pages();
        let q_cu = res.upload(&u32s(&[0, ROWS as u32]));
        let indptr = res.upload(&u32s(&[0, nb as u32]));
        let ll = res.upload(&u32s(&[c.last_len()]));
        let out = res.zeros(ROWS * H * HD * 2);
        let msg = fi_msg(
            if i == 0 { q_a_b.id } else { q_b_b.id },
            k_b.id,
            v_b.id,
            q_cu.id,
            idx_seq[i],
            indptr.id,
            ll.id,
            wr_b.id,
            out.id,
            ROWS,
            c.ctx,
            ROWS * H * HD,
        );
        reg.execute(&msg, &mut res, &mut exec).expect("FI 单跑");
        res.stream.synchronize().expect("sync");
        serial.push(
            res.take_u16(out.id)
                .iter()
                .map(|&h| f16_to_f32(h))
                .collect::<Vec<f32>>(),
        );
    }

    let rows_total = ROWS * cases.len();
    let q_cu_b = res.upload(&u32s(&[0, ROWS as u32, rows_total as u32]));
    let indptr_b = res.upload(&u32s(&[0, 4, 8]));
    let ll_b = res.upload(&u32s(&[cases[0].last_len(), cases[1].last_len()]));
    let out_b = res.zeros(rows_total * H * HD * 2);
    // ctx_total 取 256 tokens(= 8 页)⇒ run 侧均分 = 4 页/序列 = 真值
    let msg = fi_msg(
        q_batch_b.id,
        k_b.id,
        v_b.id,
        q_cu_b.id,
        idx_b.id,
        indptr_b.id,
        ll_b.id,
        wr_b.id,
        out_b.id,
        rows_total,
        256,
        rows_total * H * HD,
    );
    reg.execute(&msg, &mut res, &mut exec).expect("FI 批跑");
    res.stream.synchronize().expect("sync");
    let batch: Vec<f32> = res
        .take_u16(out_b.id)
        .iter()
        .map(|&h| f16_to_f32(h))
        .collect();
    for (i, s) in serial.iter().enumerate() {
        let lo = i * ROWS * H * HD;
        let d = max_abs(s, &batch[lo..lo + ROWS * H * HD]);
        println!("[fi-batch-eq] seq{i} max|批−单| = {d:.3e}");
        assert!(d <= 5e-3, "等页数批跑不一致:seq{i} max|差| = {d:.3e}");
    }
}

/// **归因腿**(诊断用):合批第 2 路的行到底读了谁的 q / 谁的 KV?
///
/// 四种串跑 = (q0|q1) × (KV0|KV1);把合批的 `[R,2R)` 行与四者逐一比对,
/// 取最小差者即真相:
/// - 匹配 (q1,KV1) ⇒ 批语义正确;
/// - 匹配 (q0,KV1) ⇒ q 行寻址错(第 2 路用了第 1 路的 q);
/// - 匹配 (q1,KV0) ⇒ KV 页链寻址错(`indptr[request]` 没生效);
/// - 匹配 (q0,KV0) ⇒ 两路被折叠成一路。
#[owl_test(gpu)]
fn fi_batch_run_attribution() {
    owl_kernels::family::flashinfer::configure(owl_kernels::family::flashinfer::FlashinferCfg {
        cuda_graph: true,
        plan_restore: false,
        ..Default::default()
    })
    .expect("族装配参数");
    let mut res = TestRes::new(owl_cuda::test_device_ordinal());
    let mut exec = Exec::new();
    let active: &[&str] = &[
        owl_kernels::client::flashinfer::PREFILL_FI,
        "vllm_reshape_and_cache_f16_knhd",
    ];
    let mut reg = owl_kernels::registry::OpRegistry::init_all_with(
        owl_kernels::server::family_factories(),
        &mut res,
        &mut exec,
        Some(active),
    )
    .expect("注册表装配");

    // 两条序列同页数(ctx 相同)⇒ run 侧均分上界 = 真值,排除 plan 干扰
    let cases = [
        SeqCase { ctx: 100, page0: 0 },
        SeqCase { ctx: 100, page0: 4 },
    ];
    let nb_total: usize = cases.iter().map(|c| c.pages()).sum();
    let pool = nb_total * PAGE * HKV * HD;
    let mut k_host = vec![0u16; pool];
    let mut v_host = vec![0u16; pool];
    for (si, c) in cases.iter().enumerate() {
        let kd = lcg_f16(c.ctx * HKV * HD, 101 + si as u32);
        let vd = lcg_f16(c.ctx * HKV * HD, 201 + si as u32);
        for t in 0..c.ctx {
            let (page_id, slot) = (c.page0 + t / PAGE, t % PAGE);
            for h in 0..HKV {
                for d in 0..HD {
                    let src = (t * HKV + h) * HD + d;
                    let dst = knhd(page_id, slot, h, d);
                    k_host[dst] = kd[src];
                    v_host[dst] = vd[src];
                }
            }
        }
    }
    let k_b = res.upload(&f16s(&k_host));
    let v_b = res.upload(&f16s(&v_host));
    let wr_b = res.zeros(8);
    let q0: Vec<u16> = lcg_f16(ROWS * H * HD, 301);
    let q1: Vec<u16> = lcg_f16(ROWS * H * HD, 302);
    let q0_b = res.upload(&f16s(&q0));
    let q1_b = res.upload(&f16s(&q1));
    let mut qb = q0.clone();
    qb.extend(q1.clone());
    let qb_b = res.upload(&f16s(&qb));
    let idx0 = res.upload(&u32s(&[0, 1, 2, 3]));
    let idx1 = res.upload(&u32s(&[4, 5, 6, 7]));
    let idx_all = res.upload(&u32s(&[0, 1, 2, 3, 4, 5, 6, 7]));

    // 四腿串跑
    let mut name = Vec::new();
    let mut outs: Vec<Vec<f32>> = Vec::new();
    for (qn, q) in [("q0", q0_b.id), ("q1", q1_b.id)] {
        for (kn, idx) in [("KV0", idx0.id), ("KV1", idx1.id)] {
            let q_cu = res.upload(&u32s(&[0, ROWS as u32]));
            let indptr = res.upload(&u32s(&[0, 4]));
            let ll = res.upload(&u32s(&[cases[0].last_len()]));
            let out = res.zeros(ROWS * H * HD * 2);
            let msg = fi_msg(
                q,
                k_b.id,
                v_b.id,
                q_cu.id,
                idx,
                indptr.id,
                ll.id,
                wr_b.id,
                out.id,
                ROWS,
                100,
                ROWS * H * HD,
            );
            reg.execute(&msg, &mut res, &mut exec).expect("FI 串跑");
            res.stream.synchronize().expect("sync");
            name.push(format!("({qn},{kn})"));
            outs.push(
                res.take_u16(out.id)
                    .iter()
                    .map(|&h| f16_to_f32(h))
                    .collect::<Vec<f32>>(),
            );
        }
    }

    // 合批
    let q_cu_b = res.upload(&u32s(&[0, ROWS as u32, (2 * ROWS) as u32]));
    let indptr_b = res.upload(&u32s(&[0, 4, 8]));
    let ll_b = res.upload(&u32s(&[4, 4]));
    let out_b = res.zeros(2 * ROWS * H * HD * 2);
    let msg = fi_msg(
        qb_b.id,
        k_b.id,
        v_b.id,
        q_cu_b.id,
        idx_all.id,
        indptr_b.id,
        ll_b.id,
        wr_b.id,
        out_b.id,
        2 * ROWS,
        256,
        2 * ROWS * H * HD,
    );
    reg.execute(&msg, &mut res, &mut exec).expect("FI 批跑");
    res.stream.synchronize().expect("sync");
    let batch: Vec<f32> = res
        .take_u16(out_b.id)
        .iter()
        .map(|&h| f16_to_f32(h))
        .collect();
    let b0 = &batch[..ROWS * H * HD];
    let b1 = &batch[ROWS * H * HD..];
    println!("[fi-batch-attr] 行 [0,R) 与四腿之差:");
    for (n, o) in name.iter().zip(outs.iter()) {
        println!("   {n}: {:.3e}", max_abs(o, b0));
    }
    println!("[fi-batch-attr] 行 [R,2R) 与四腿之差:");
    for (n, o) in name.iter().zip(outs.iter()) {
        println!("   {n}: {:.3e}", max_abs(o, b1));
    }
}
