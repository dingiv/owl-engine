//! **QSA indexer：selection 行必须被本核写满（A1 回归门，2026-12-15）**
//!
//! 背景（A1 定谳）：`qsa_indexer_select_paged_body` 的展开段原来用
//! `for (i = o; i < W; i += blockDim)` 填 -1，而 `o` 是**每线程**寄存器
//! （d≠0 的线程 o == dense）⇒ 每个线程都从 `dense` 起步 ⇒
//! `[dense+1, dense+blockDim)` 除一个 blockDim 步长的稀疏点外**无人写**。
//! 生产档（chunk 512 / W=515，dense=0..512）实测 `[4,515)` 全漏；decode
//! （W=2051，dense=512）漏 `[516,2051)` ⇒ attention 把上一任池里的 u32 当
//! token 下标读 ⇒ **同一 prompt 跨 turn 静默漂移**（池绕回后才显形）。
//!
//! 为什么既有门没抓到：所有既有用例（HF fixture / big-compare）都跑
//! `vis == gb` 的"满预算"档 ⇒ `dense == fill_to` ⇒ tail 段刚好补到 W，
//! 洞为空。本门专门跑 **`vis < gb`（序列开头）**，并且先把 selection 整块
//! **毒化**（0x7FFF_FFFF：既不是 -1、又远大于任何合法下标）⇒ 任何漏写槽
//! 都会当场现形，而不是"读到旧值但看起来像合法下标"。
//!
//! 判据三条（逐 token）：
//!   1. 没有毒值残留（= 本核把整行写完）；
//!   2. 每个槽 ∈ {-1} ∪ [0, pos]（written-by-this-kernel 的指纹）；
//!   3. `valid[t] == pos+1`（= 有效下标个数；本档 pos ≤ budget·compress-1）；
//!   4. small vs big 两核 selection/valid **逐位一致**（big 是 tid==0 串行写，
//!      不存在漏写）。
//!
//! 跑法：
//! `CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=0 cargo test --release \
//!    -p owl-kernels --features device,arch-sm86 \
//!    --test qsa_indexer_row_fullness -- --nocapture`
//! （`OWL_TEST_DEVICE` 走 CUDA 序号；本机 3080 = 0）

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

const T: usize = 8;
const HQ: usize = 4;
const D: usize = 128;
const COMPRESS: usize = 4;
const BUDGET: usize = 32;
const GB: usize = BUDGET / COMPRESS;
const W: usize = BUDGET + COMPRESS - 1;
const STATES: usize = 4;
const BLOCKS: usize = 16;
const GMAX: usize = BLOCKS * STATES; // 64
/// 毒化值：`!= -1` 且 `> 任何合法下标`。
const POISON: i32 = 0x7FFF_FFFF;
const POISON_VALID: i32 = -12345;

fn compile(ctx: &Arc<CudaContext>) -> (CudaFunction, CudaFunction) {
    let src = include_str!("../cu/attn/qsa_indexer.cu");
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        src,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .expect("nvrtc(qsa_indexer)");
    let module = ctx.load_module(ptx).expect("module");
    (
        module
            .load_function("owl_qsa_indexer_select_paged_f16")
            .expect("small"),
        module
            .load_function("owl_qsa_indexer_select_paged_big_f16")
            .expect("big"),
    )
}

#[allow(clippy::too_many_arguments)]
fn launch(
    stream: &Arc<cudarc::driver::CudaStream>,
    f: &CudaFunction,
    q: &cudarc::driver::CudaSlice<u16>,
    k: &cudarc::driver::CudaSlice<u16>,
    bt: &cudarc::driver::CudaSlice<i32>,
    t2r: &cudarc::driver::CudaSlice<i32>,
    vis: &cudarc::driver::CudaSlice<i32>,
    pos: &cudarc::driver::CudaSlice<i32>,
    sel: &mut cudarc::driver::CudaSlice<i32>,
    val: &mut cudarc::driver::CudaSlice<i32>,
    smem: u32,
) {
    let (qp, _) = q.device_ptr(stream);
    let (kp, _) = k.device_ptr(stream);
    let (btp, _) = bt.device_ptr(stream);
    let (t2rp, _) = t2r.device_ptr(stream);
    let (visp, _) = vis.device_ptr(stream);
    let (posp, _) = pos.device_ptr(stream);
    let (selp, _) = sel.device_ptr(stream);
    let (valp, _) = val.device_ptr(stream);
    unsafe {
        stream
            .launch_builder(f)
            .arg(&qp)
            .arg(&kp)
            .arg(&btp)
            .arg(&t2rp)
            .arg(&visp)
            .arg(&posp)
            .arg(&(T as i32))
            .arg(&(GMAX as i32))
            .arg(&(HQ as i32))
            .arg(&(D as i32))
            .arg(&(BUDGET as i32))
            .arg(&(COMPRESS as i32))
            .arg(&(W as i32))
            .arg(&(STATES as i32))
            .arg(&(BLOCKS as i32))
            .arg(&selp)
            .arg(&valp)
            .launch(LaunchConfig {
                grid_dim: (T as u32, 1, 1),
                block_dim: (1024, 1, 1),
                shared_mem_bytes: smem,
            })
            .expect("launch qsa indexer");
    }
}

#[test]
fn qsa_indexer_selection_row_written_full() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let (f_small, f_big) = compile(&ctx);

    // 确定性数据（值本身无关紧要：本门只看 selection 的**覆盖与夹取**）。
    let qh: Vec<u16> = (0..T * HQ * D)
        .map(|i| half::f16::from_f32(((i % 97) as f32 / 97.0 - 0.5) * 0.2).to_bits())
        .collect();
    let kh: Vec<u16> = (0..GMAX * D)
        .map(|i| half::f16::from_f32(((i % 89) as f32 / 89.0 - 0.5) * 0.3).to_bits())
        .collect();
    let bt: Vec<i32> = (0..BLOCKS as i32).collect();
    let t2r = vec![0i32; T];
    // **关键**：序列开头 ⇒ `vis < gb`（旧实现的洞就出现在这里）。
    let pos_v: Vec<i32> = (0..T).map(|t| t as i32).collect();
    let vis: Vec<i32> = pos_v
        .iter()
        .map(|&p| ((p + 1) as usize / COMPRESS) as i32)
        .collect();
    assert!(
        vis.iter().all(|&v| (v as usize) < GB),
        "本门要求 vis < gb（否则 dense 满格、洞为空，测不到）：{vis:?}"
    );

    let mut dq = unsafe { stream.alloc::<u16>(qh.len()) }.unwrap();
    let mut dk = unsafe { stream.alloc::<u16>(kh.len()) }.unwrap();
    let mut dbt = unsafe { stream.alloc::<i32>(bt.len()) }.unwrap();
    let mut dt2r = unsafe { stream.alloc::<i32>(T) }.unwrap();
    let mut dvis = unsafe { stream.alloc::<i32>(T) }.unwrap();
    let mut dpos = unsafe { stream.alloc::<i32>(T) }.unwrap();
    stream.memcpy_htod(&qh, &mut dq).unwrap();
    stream.memcpy_htod(&kh, &mut dk).unwrap();
    stream.memcpy_htod(&bt, &mut dbt).unwrap();
    stream.memcpy_htod(&t2r, &mut dt2r).unwrap();
    stream.memcpy_htod(&vis, &mut dvis).unwrap();
    stream.memcpy_htod(&pos_v, &mut dpos).unwrap();

    let mut out_s = unsafe { stream.alloc::<i32>(T * W) }.unwrap();
    let mut out_b = unsafe { stream.alloc::<i32>(T * W) }.unwrap();
    let mut val_s = unsafe { stream.alloc::<i32>(T) }.unwrap();
    let mut val_b = unsafe { stream.alloc::<i32>(T) }.unwrap();
    // 毒化：漏写槽 = 毒值（既不是 -1 也不是合法下标）⇒ 立刻可判。
    let poison_sel = vec![POISON; T * W];
    let poison_val = vec![POISON_VALID; T];
    stream.memcpy_htod(&poison_sel, &mut out_s).unwrap();
    stream.memcpy_htod(&poison_sel, &mut out_b).unwrap();
    stream.memcpy_htod(&poison_val, &mut val_s).unwrap();
    stream.memcpy_htod(&poison_val, &mut val_b).unwrap();

    let smem_small = (4 * (2 * GMAX + D + GB)) as u32;
    let smem_big = ((2 * 4096 + 2048) * 4 + 16) as u32;
    launch(
        &stream, &f_small, &dq, &dk, &dbt, &dt2r, &dvis, &dpos, &mut out_s, &mut val_s, smem_small,
    );
    launch(
        &stream, &f_big, &dq, &dk, &dbt, &dt2r, &dvis, &dpos, &mut out_b, &mut val_b, smem_big,
    );
    stream.synchronize().unwrap();

    let mut s = vec![0i32; T * W];
    let mut b = vec![0i32; T * W];
    let mut vs = vec![0i32; T];
    let mut vb = vec![0i32; T];
    stream.memcpy_dtoh(&out_s, &mut s).unwrap();
    stream.memcpy_dtoh(&out_b, &mut b).unwrap();
    stream.memcpy_dtoh(&val_s, &mut vs).unwrap();
    stream.memcpy_dtoh(&val_b, &mut vb).unwrap();

    for t in 0..T {
        let row = &s[t * W..(t + 1) * W];
        let pos = pos_v[t];
        let stale: Vec<usize> = row
            .iter()
            .enumerate()
            .filter(|(_, &v)| v != -1 && (v < 0 || v > pos))
            .map(|(i, &v)| {
                eprintln!("  t={t} slot={i} value={v}");
                i
            })
            .collect();
        assert!(
            stale.is_empty(),
            "t={t}（pos={pos}, vis={}, dense={}）行内有 {} 个槽不是本核写的\
             ⇒ 漏写/被覆盖（A1 回归）：首 8 个 = {:?}",
            vis[t],
            4 * (vis[t] as usize),
            stale.len(),
            &stale[..stale.len().min(8)]
        );
        let expect_valid = (pos + 1) as i32;
        assert_eq!(
            vs[t], expect_valid,
            "t={t} valid 应为 pos+1={expect_valid}（整行 = -1 ∪ [0,pos]）"
        );
    }
    assert_eq!(vs, vb, "small/big valid 不同");
    // **布局 vs 语义**：三个核的 tail 位置不同（small/split = 紧跟有效前缀；big = 行尾
    // `fill_to..W`），`valid < gb` 时才显形。attention 侧对整行扫 -1 跳过 ⇒ **顺序
    // 不是契约**，契约是"非负下标集合"。故这里判集合相等，不判逐位。
    for t in 0..T {
        let mut got: Vec<i32> = s[t * W..(t + 1) * W]
            .iter()
            .copied()
            .filter(|&v| v >= 0)
            .collect();
        let mut want: Vec<i32> = b[t * W..(t + 1) * W]
            .iter()
            .copied()
            .filter(|&v| v >= 0)
            .collect();
        got.sort_unstable();
        want.sort_unstable();
        assert_eq!(
            got, want,
            "t={t} small/big 的下标集合不同（顺序允许不同：tail 位置不同）"
        );
    }
    eprintln!("✓ 行写满：T={T} W={W} vis={vis:?} valid={vs:?}（毒化块无残留）");
}
