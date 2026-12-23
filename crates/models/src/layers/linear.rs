//! Linear:仿射层(容器 + LoaderOps 装载 + Matmul;无 bias —— Qwen3.5
//! 全系 attention/mlp 权重无 bias)。
//!
//! 权重槽 = **原生布局直读**(2026-09-26 F5-2:检查点 [out, in] 行主序
//! 原样装载,forward matmul_nt —— cuBLAS OP_T 免费转置,host 转置路径
//! 全删;旧"装载期转置"是 naive-matmul 时代产物)。

use crate::contract::Dtype;
use crate::formats::gguf::GgmlTy;
use crate::formats::util::marlin_n_pack;
use crate::layers::narrow_strided;
use crate::module::{ForwardCtx, Loadable, LoaderCtx, LoaderOps, Module, QuantPlan, Weight};
use crate::ops::SemanticKernel;
use crate::TensorOps;

/// **GGUF 块型 GEMM**(两发、零解量化中间态;设计 §四 L5 calltree)
///
/// ① `GgufQuantAct{_F16,_Bf16}`(激活 → q8_1 块:块内 warp 归约出 scale+sum);
/// ② `GgufGemm`(权重块字节原样读,`vec_dot` 在核内解量化)。
/// 权重**压缩驻留**(18G 的 27B Q4_K_M 可上单卡,而 f16 需 54G)。
///
/// **唯一实现 · 两个消费者**:[`Linear::forward_inner`](普通权重)与
/// [`Embedding::lm_head_matmul`](tied 量化表兼输出头 —— 同一张 `[vocab, hidden]`
/// 表既查表又做头 GEMM,设计 §11.5 ②)。两份实现 = 接口不唯一 ⇒ 这里只有一个。
///
/// 槽序/几何见 `ops/gguf.rs` 与 `family/gguf.rs::gemm_geom`;
/// 激活 dtype 分档(输出恒 `U8`,`dt` 载不了输入档 ⇒ 两个 op_id 各一档)。
/// **prefill 复用臂的最小 token 数**(W-2;`m ≥ 本值` 才切调度)。
///
/// 为什么是 8:decode(m = 1)与投机 verify(m = 2..7)都留在 MMVQ —— 那条路径是
/// 带宽下限(读一遍权重),复用臂的小窗只会多几条 guard;prefill 的 chunk
/// (128/512/1024)才谈得上复用。
pub(crate) const GGUF_TILE_MIN_M: usize = 8;

/// `true` = **小张量 + 未用满 token 窗** ⇒ 让 MMVQ 赢。
///
/// 判据两条(缺一不切):
/// 1. `m ≤ TILE_MT` —— 否则 tile 的权重复用是真的省带宽(MMVQ 要重读 `m` 遍);
/// 2. 整张量 `n·k·(块字节/块元素)` ≤ 配置的 L2 上限 —— 重读落在 L2 上。
fn gguf_prefers_mmvq_small_n(ty: GgmlTy, m: usize, n: usize, k: usize, l2_mib: usize) -> bool {
    use owl_kernels::family::gguf::TILE_MT;
    if l2_mib == 0 || m > TILE_MT {
        return false;
    }
    let (blk_elems, blk_bytes) = ty.block();
    if blk_elems == 0 {
        return false;
    }
    n.saturating_mul(k) / blk_elems * blk_bytes <= (l2_mib << 20)
}

/// **复用臂开关**(`[kernel] gguf_tile`;缺省开)。
///
/// 关 ⇒ 全档回 MMVQ(与 W-2 之前逐位相同)—— A/B 测 prefill
/// 收益、以及"怀疑复用臂"时的一键回退。**不影响图形态之外的任何语义**:
/// 两臂位级相同(门:`kernel_gate::gpu_gguf_tile_gemm_matches_mmvq_bitwise`)。
/// 2026-10-21:原 `OWL_GGUF_TILE` env 收编入配置,`env.gguf.tile`。
/// **dequant+cuBLAS 臂的最小 token 数**(W-2d)。上游按 `ne11 ≥ 64` 分流
/// (`ggml_cuda_should_use_mmq` 的 NVIDIA 条件)⇒ 本仓同门槛。
pub(crate) const GGUF_CUBLAS_MIN_M: usize = 64;

// dequant+cuBLAS 臂开关(`[dispatch] gguf_cublas`;缺省开)。
// 原 `OWL_GGUF_CUBLAS` env(2026-10-21 收编⇒`env.gguf.cublas`)。

/// **head 版 int8-MMA MMQ 的最小 token 数**(W-2f;2026-10-21 重定)。
///
/// 原 = 64(J=64 打底,只服务 prefill)。实测(27B UD-IQ4_XS,29 MB IQ4_XS 张量):
/// MMVQ 的权重流量 = `m × 字节数` ⇒ m=8 时 238 µs,而复用臂 153 µs、
/// **MMQ2 81 µs(m=8..64 近乎恒定)**;m=2 时 MMVQ 66 µs 仍胜 ⇒ 交叉点 ≈ 4。
/// 详见 `family::gguf::MMQ2_SMALL_M` 的实测表。decode(m=1)不变。
pub(crate) const GGUF_MMQ2_MIN_M: usize = owl_kernels::family::gguf::MMQ2_SMALL_M;
/// 大权重档（≥ 64 M 元素）在 m ≥ 2 就走 mmq2（判据见 `mmq2_ok_any_m` 注）。
pub(crate) const GGUF_MMQ2_BIG_ELEMS: usize = 64 << 20;
/// **mmq2 的“饥饿 CTA”下限**（2026-12-13 W27，实测立案）。
///
/// 单发 mmq2 的 CTA 数 = `n / mmq2_i(m)`（m ≤ 8 时 `i = 64`）。CTA 数少时
/// **每发就那几个 SM 在抽字节**，实测吞吐几乎正比于 warp 数（≈5 GB/s/warp）：
///
/// | 形状（q8_0, m=4） | mmq2 CTA | mmq2 | MMVQ（warp/行） | 差 |
/// |---|---:|---:|---:|---:|
/// | **256×8192**（hc_*_down_inject，生产 80 发/轮） | **4** | **42.8 µs / 78 GB/s** | **16.4 µs** | **−62%** |
/// | 512×2048（k/v） | 8 | 16.5 µs | 10.4 µs | −37% |
/// | 2048×4096（ssm_out/attn_output） | 32 | 40.9 µs | 34.0 µs | −17% |
/// | 4096×2048（shexp gate\\|up） | 64 | 28.6 µs | 33.7 µs | **+18%** |
///
/// ⇒ 交叉点在 **16 CTA**（表 = 台子 `gguf_mmq2_starved_n_ab`，冷 L2 单发）。
/// 低于它的形状改走 MMVQ（权重按 token 重读 m 遍，但 78 GB/s 的基座离带宽
/// 墙还差 ~9 倍，换 CTA 数明显划算）。**组批臂不受此门限**（`gguf_group_*`
/// 有自己的资格门；k/v 的 8 CTA 由组批抬到 16+）。
pub(crate) const GGUF_MMQ2_MIN_CTAS: usize = 16;

/// 单发 mmq2 在这个形状上会**饥饿**吗（判据见 [`GGUF_MMQ2_MIN_CTAS`]）。
///
/// ⚠️ 只在 **verify 档（`m ≤ 8`，J=8）** 上成立：m 大时一个 CTA 覆盖整
/// 列窗，单发 1~2 个 CTA 是**权重复用**的收益（prefill 的正路），不是饥饿。
/// 2026-12-13 实测：`m=64, n=128` 的预填档一旦被本门踢去 cuBLAS，
/// `gguf_臂集随配置切换` 直接红。
pub(crate) fn gguf_mmq2_cta_starved(m: usize, n: usize) -> bool {
    m <= 8 && n.div_ceil(owl_kernels::family::gguf::mmq2_i(m)) < GGUF_MMQ2_MIN_CTAS
}

// int8-MMA MMQ 开关(`[dispatch] gguf_mmq2`;缺省开)。
// 原 `OWL_GGUF_MMQ2` env(2026-10-21 收编⇒`env.gguf.mmq2`)。

/// **官方 MMQ 的最小 token 数**(W-2c)。
///
/// 上游的批分界:MMVQ 用于小批、MMQ 用于大批(`MMVQ_MAX_BATCH_SIZE = 8`)。
/// 本仓取 32:tile 是 `x=4, y=32`(每 CTA 4 个 token),`m = 32` 时 m 方向 8 个
/// CTA、每 CTA 打满 4 token —— 再小就退化成"小批走大 tile",不如 MMVQ。
pub(crate) const GGUF_MMQ_MIN_M: usize = 32;

// MMQ 臂开关(`[dispatch] gguf_mmq`;缺省开)。
// 原 `OWL_GGUF_MMQ` env(2026-10-21 收编⇒`env.gguf.mmq`)。

/// **smem 复用臂的最小 token 数**(W-2b)。窗 = `MT = 64`,故 `m ≥ 64` 才吃满;
/// 8..63 仍是 vec_dot 复用臂(1.65×),decode/verify 仍 MMVQ。
pub(crate) const GGUF_SMEM_MIN_M: usize = 64;

/// smem 臂开关(`[dispatch] gguf_smem`;缺省开)。
/// 原 `OWL_GGUF_SMEM` env(2026-10-21 收编⇒`env.gguf.smem`)。
///
/// ⚠️ 两臂**不位级相同**(smem 臂喂原始 f16 激活,MMVQ/复用臂喂 q8_1)⇒
/// 切换只影响数值末位;门 = `kernel_gate::gpu_gguf_smem_gemm_matches_mmvq`。
#[allow(clippy::too_many_arguments)]
pub(crate) fn gguf_quant_gemm(
    w: &Weight,
    ty: GgmlTy,
    xs: &TensorOps,
    out_dim: usize,
    in_dim: usize,
    col_index: Option<&Weight>,
    arms: &crate::env::GgufEnv,
    // **激活量化缓存的宿主**（`None` = 本调用点不参与复用，例如 lm_head 单发）。
    act_ctx: Option<&crate::module::ForwardCtx<'_>>,
    // GGUF 臂的 `scale·silu` epilogue（HC down；只接 Q8_0 MMVQ）
    scale_silu: Option<f32>,
) -> TensorOps {
    // 形状律:xs = [.., in](空形状 = 声明失守 ⇒ **毒化**,不 panic)
    if xs.shape().is_empty() {
        return TensorOps::poisoned(
            Dtype::F16,
            vec![out_dim],
            "GGUF GEMM: xs 形状为空(需 [.., in])",
        );
    }
    let m: usize = xs.shape()[..xs.shape().len() - 1].iter().product();
    let k = in_dim;
    // **内维列序 gather**(W-2e;`ssm_out` tiled → grouped)
    //
    // `ssm_out` 的内维(v-head 轴)是 ggml **tiled** 序。此前这条置换折进
    // 激活量化核(`GgufQuantActTiled*`),但那只覆盖 MMVQ/tile 两臂 ——
    // cuBLAS/MMQ 臂直吃 f16/q8_1 激活 ⇒ `ssm_out` 只能退到自研 tile 臂
    // (实测 2.67 ms/次、占 prefill 19%;设计 §19.5 定位 ①)。
    // 现在改成:在 f16 激活上做**一次块级 gather**(m×k×2B 拷贝 ≈ 20 µs),
    // 置换后与普通层**完全同路** ⇒ 臂集不再分叉(各臂的门原样适用)。
    // bf16 档仍走既有 tiled 量化折叠(不新增 bf16 gather 臂)。
    // **m ≤ 8 verify GEMM 已试并撤回**（2026-12-13 W17 负结果）：
    // 自写"一个 warp 一行权重 × m 行"的 MMVQ 扩展档（`gguf_gemm_m8.cu`）在
    // **台子上**比"逐行 MMVQ × m"省 25~57%，但台子的对照基座本身是错的
    // （grid.y 该是 m 却给了 1 ⇒ 只读一遍权重），真机一挂就现形：
    // `spec.verify.step` **15.65 → 17.80 ms**、e2e 投机档 104/110 → 98/109 t/s。
    // ⇒ int8-MMA 的 `mmq2_*_j8` 在本机 verify 形状上仍是**最快档**（它读一遍
    // 权重走张量核，自写 MMVQ 扩展只有 ~443 GB/s）。别再写第二版 MMVQ 扩展。
    // **head 版 int8-MMA MMQ**(W-2f;§21 之后的唯一大杠杆):权重块字节直读 +
    // 激活量化成 `block_q8_1_mmq` ⇒ `mma.sync.m16n8k16.s8`。
    //
    // 为什么排在 cuBLAS 臂之前:同机同形状实测本臂 **103 TFLOPS 等效**
    // (llama.cpp)对 cuBLAS 的 66,而且**省掉"权重→f16 解量化"那 10.4%**
    // (设计 §21.2)。`OWL_GGUF_MMQ2=0` 一键回退。
    // **大权重档把 mmq2 的 m 门槛降到 2**（2026-12-13 W21）：depth=1 的 verify
    // 是 m=2，落在 `MMQ2_SMALL_M(3)` 以下 ⇒ MMVQ 按 `grid.y=m` **每 token 各读
    // 一遍权重**。对 `output.weight`（Q6_K 508 M 元素 = 340 MB）这一遍就是
    // 0.46 ms ⇒ m=2 白读 340 MB。而 `hc_*_up`（2 M 元素、grid 仅 32 列 CTA）
    // 是**延迟受限**，降门槛更慢（实测 12.21→12.98 ms）⇒ 只放"够大"的权重。
    let mmq2_ready = if out_dim.saturating_mul(k) >= GGUF_MMQ2_BIG_ELEMS && m >= 2 {
        owl_kernels::family::gguf::mmq2_ok_any_m(ty, m, out_dim, k)
    } else {
        owl_kernels::family::gguf::mmq2_ok(ty, m, out_dim, k)
    };
    let col_tiled_ok = col_index.is_some()
        && xs.dtype == Dtype::F16
        && matches!(
            owl_kernels::family::gguf::mmq2_quant_entry_for_act(ty, false),
            Some(owl_kernels::family::gguf::MMQ2_QUANT_D4)
        );
    if m >= GGUF_MMQ2_MIN_M.min(if mmq2_ready && out_dim * k >= GGUF_MMQ2_BIG_ELEMS { 2 } else { GGUF_MMQ2_MIN_M })
        // 激活 ∈ {F16, BF16}(BF16 = DFlash2 草稿域;量化手有 `*_bf16` 变体)
        && matches!(xs.dtype, Dtype::F16 | Dtype::BF16)
        && (col_index.is_none() || col_tiled_ok)
        && arms.mmq2
        && mmq2_ready
        // **反饥饿闸**（W27，2026-12-13）：CTA 数 < 16 的形状一颗 CTA 只能抽
        // ~5 GB/s，实测 n=256 的 80 发/轮在 78 GB/s 上躺着（总账 §1.4：
        // 2.371 ms = 19.8%、ncu DRAM 9.9% / waves 0.03）⇒ 让给 MMVQ。
        && !gguf_mmq2_cta_starved(m, out_dim)
    {
        use owl_kernels::family::gguf as famg;
        let bf16 = xs.dtype == Dtype::BF16;
        let (quant, arm_id) = match famg::mmq2_quant_entry_for_act(ty, bf16) {
            Some(famg::MMQ2_QUANT_DS4) => (SemanticKernel::GgufMmq2QuantDs4, 2u8),
            Some(famg::MMQ2_QUANT_DS4_BF16) => (SemanticKernel::GgufMmq2QuantDs4Bf16, 3u8),
            Some(famg::MMQ2_QUANT_D4_BF16) => (SemanticKernel::GgufMmq2QuantD4Bf16, 4u8),
            _ => (SemanticKernel::GgufMmq2QuantD4, 5u8),
        };
        let quant = if col_index.is_some() {
            SemanticKernel::GgufMmq2QuantD4Tiled
        } else {
            quant
        };
        // 激活 → q8_1_mmq([k/128][token] × 144B;展平成 U8 二秩)
        // 行向 = **m_pad**(ceil(m/J)·J;尾行由量化核写 0)——
        // 见 `family::gguf::mmq2_xq_tokens`:核每 tile 无条件读 J 行,
        // 按 m 铺缓冲会让最后一个 k 块的尾 tile 越界读。
        let m_pad = famg::mmq2_xq_tokens(m);
        let build_xq = || {
            let call = TensorOps::call(quant).arg(xs);
            let call = match col_index {
                Some(t) => call.arg(&t.decl()),
                None => call,
            };
            call.arg_i32(m_pad as i32)
                .arg_i32(m as i32)
                .arg_i32(k as i32)
                .aux(&[m, k])
                .with_shape(
                    Dtype::U8,
                    vec![k / famg::MMQ2_QK, m_pad * famg::MMQ2_Q8_1_BLOCK_BYTES],
                )
        };
        // **mmq2 布局的跨投影复用**：同一 `xs`（典型 = GDN `in_proj_qkv` 与
        // `in_proj_z`，均为 Q5_K/DS4）只需量化一次。旧代码只缓存 MMVQ 的 q8_1，
        // 这两发各量化一次（每层白付 1 发 + 一次 ABI 缓冲）。arm_id 用 2..5
        // 与 MMVQ 的 0/1 隔离，避免两种布局混用。
        let cacheable = col_index.is_none() && m <= 16;
        let xq = match act_ctx.filter(|_| cacheable) {
            Some(c) => match c.gguf_q8_get(xs, m, k, arm_id) {
                Some(hit) => hit,
                None => {
                    let q = build_xq();
                    c.gguf_q8_put(xs, m, k, arm_id, &q);
                    q
                }
            },
            None => build_xq(),
        };
        let kernel = if famg::mmq2_q8_0_dual_ok(ty, m, out_dim, k) {
            SemanticKernel::GgufMmq2Q8_0J8Dual
        } else {
            SemanticKernel::GgufMmq2
        };
        return TensorOps::call(kernel)
            .arg(&w.decl())
            .arg(&xq)
            .arg_i32(out_dim as i32)
            .arg_i32(m as i32)
            .arg_i32(k as i32)
            .aux(&[ty.code() as usize, m, out_dim])
            .with_shape(Dtype::F16, vec![m, out_dim]);
    }
    let permuted;
    let (xs, col_index) = match col_index {
        Some(t) if xs.dtype == Dtype::F16 => {
            permuted = TensorOps::call(SemanticKernel::GgufGatherCols)
                .arg(xs)
                .arg(&t.decl())
                .arg_i32(m as i32)
                .arg_i32(k as i32)
                .aux(&[m, k])
                .with_shape(Dtype::F16, xs.shape().to_vec());
            (&permuted, None)
        }
        other => (xs, other),
    };
    // **dequant + cuBLAS 臂**(W-2d;llama.cpp 的 prefill 正路 —— 见设计 §十九)
    //
    // 形态(与上游同构):把权重按**行窗**反量化成 f16 scratch,再逐窗 cuBLAS
    // 写进 `y[:, n0..]`(`ldc` = y 行宽)。适用门(缺一回退下一臂):
    // 1. `m ≥ GGUF_CUBLAS_MIN_M`(上游对 `ne11 ≥ 64` 才走这条路);
    // 2. 激活 = F16(本臂直吃 f16,不做量化);
    // 3. 型有行窗解量化入口且 `k % 256 == 0`(解量化组的几何判据);
    // 4. 列序表已在上面 gather 掉(`col_index` 已归零;bf16 档除外)。
    if m >= GGUF_CUBLAS_MIN_M
        && xs.dtype == Dtype::F16
        && col_index.is_none()
        && arms.cublas
        && owl_kernels::family::gguf::range_ok(ty, k)
    {
        // 行窗预算(W-2e 加宽):cuBLAS 的 CTA 数 = `ceil(rows/128) × ceil(m/128)`
        // —— 每个窗独立一发 cuBLAS(同流串行),故窗小于一波就会白丢 SM。
        // 旧档 32 MiB ⇒ 27B 的 17408 行张量被切成 19 块、每次只 30-67 CTA
        // ⇒ 实测 26 TFLOPS(cuBLAS 同形状可达 55-65;见设计 §19.5 定位 ③)。
        // 现档 96 MiB ⇒ 大张量 1-2 块(每发几百 CTA);峰值 = 单块 scratch
        // (2·rows·k 字节,不进双缓冲 —— 发射序串行),27B 最大 96 MiB。
        // 行窗 = 96 MiB 预算档(原 `gguf_cublas_tile` 诊断覆盖已退役,2026-10-27)
        let budget_rows = (96usize << 20) / (k.max(1) * 2);
        let tile = (budget_rows.clamp(128, 8 * 1024) / 64 * 64)
            .min(out_dim)
            .max(64);
        // 首 tile 用**普通 Call**(由 eval 分配并 `track_new` 整块 y —— 账本上
        // "这个块是新分配的"必须只说一次);后续 tile 用 `CallDst` 写同一块
        // (同块别名,链式)。若首 tile 也用 CallDst,块从未被 `track_new`,
        // 其"使用者计数"起不来 ⇒ 早期释放/复用(实测 27B chunk=512 出垃圾 token)。
        let mut last: Option<TensorOps> = None;
        let mut n0 = 0usize;
        while n0 < out_dim {
            let r = tile.min(out_dim - n0);
            // ① 行窗解量化 → scratch(dest = scratch,`CallDst`)
            let s = TensorOps::uninit(Dtype::F16, vec![r, k]);
            let dq = TensorOps::call_dst(&s, SemanticKernel::GgufCvtRange)
                .arg(&w.decl())
                .arg_i32(n0 as i32)
                .arg_i32(r as i32)
                .arg_i32(k as i32)
                .aux(&[ty.code() as usize, r, k])
                .with_shape(Dtype::F16, vec![r, k]);
            // ② cuBLAS 写列窗(dest = **上一 tile 的节点值** —— 同块别名;
            //    `eval` 是树形求值,同一节点**只能有一个消费者** ⇒ 用链式既保
            //    "写进同一个 y" 的语义,又给出显式顺序边)
            let node = match last.as_ref() {
                None => TensorOps::call(SemanticKernel::GgufCublasDst),
                Some(prev) => TensorOps::call_dst(prev, SemanticKernel::GgufCublasDst),
            };
            last = Some(
                node.arg(xs)
                    .arg(&dq)
                    .arg_usize(r)
                    .arg_usize(k)
                    .arg_usize(m)
                    .arg_usize(1)
                    .arg_usize(out_dim)
                    .arg_usize(n0)
                    .with_shape(Dtype::F16, vec![m, out_dim]),
            );
            n0 += r;
        }
        return last.expect("out_dim > 0 ⇒ 至少一个 tile");
    }
    // **官方 MMQ**(W-2c;tensor-core prefill):llama.cpp 的 `mul_mat_q`。
    // 适用门(缺一即回退到下一臂,不静默):
    // 1. `m ≥ GGUF_MMQ_MIN_M`(小批让位给 MMVQ —— 上游同款分界思想);
    // 2. `k % 32 == 0`(q8_1 块轴;GGUF 计划面已保证);
    // 3. 列序表已在上面 gather 掉(MMQ 不做 tiled 置换)。
    if m >= GGUF_MMQ_MIN_M
        && k.is_multiple_of(32)
        && col_index.is_none()
        && arms.mmq
        && owl_kernels::family::gguf::mmq_entry_for(ty).is_some()
    {
        let m_us = m;
        let xq_row = k / 32 * crate::formats::gguf::Q8_1_BLOCK_BYTES;
        let act = match xs.dtype {
            Dtype::F16 => SemanticKernel::GgufQuantActF16,
            Dtype::BF16 => SemanticKernel::GgufQuantActBf16,
            other => {
                return TensorOps::poisoned(
                    Dtype::F16,
                    vec![m, out_dim],
                    format!("GGUF MMQ: 激活 dtype {other:?} 无对应量化臂(需 F16/BF16)"),
                )
            }
        };
        let xq = TensorOps::call(act)
            .arg(xs)
            .arg_i32(k as i32)
            .arg_i32(k as i32)
            .aux(&[m, k])
            .with_shape(Dtype::U8, vec![m_us, xq_row]);
        return TensorOps::call(SemanticKernel::GgufMmq)
            .arg(&w.decl())
            .arg(&xq)
            .arg_i32(k as i32)
            .arg_i32(out_dim as i32)
            .arg_i32(m_us as i32)
            .aux(&[ty.code() as usize, m_us, out_dim])
            .with_shape(Dtype::F16, vec![m_us, out_dim]);
    }
    // **smem 复用臂**(W-2b;prefill 的算术杠杆):权重窗解量化进 smem **每窗一次**,
    // 激活直吃 f16(不再 q8_1),寄存器 4×4 分块点积 —— 少一发核且更准。
    //
    // 三条适用门(缺一即回退,不静默):
    // 1. `k % SMEM_KC == 0`(窗 = 整个超块;尾块处理留到需要时再加);
    // 2. 激活 = **F16**(本臂不做 bf16 臂;bf16 档回退 vec_dot 复用臂);
    // 3. **无内维列序表**(A2 表是单卡 `ssm_out` 的 tiled 列序;本臂的 x 暂存
    //    不做置换 ⇒ 有表就回退,别静默算错)。
    if m >= GGUF_SMEM_MIN_M
        && k.is_multiple_of(owl_kernels::family::gguf::SMEM_KC)
        && xs.dtype == Dtype::F16
        && col_index.is_none()
        && arms.smem
        // **能力表门**(2026-10-20):smem 臂只对 `smem_entry_for` 已移植的型成立;
        // 不查表 = IQ 族走到这里必 `panic!("未移植")`(实测 IQ4_XS 0.8B 起机即崩)
        && owl_kernels::family::gguf::smem_entry_for(ty).is_some()
    {
        return TensorOps::call(SemanticKernel::GgufGemmSmem)
            .arg(&w.decl())
            .arg(xs)
            .arg_i32(m as i32)
            .arg_i32(out_dim as i32)
            .arg_i32(k as i32)
            .arg_i32(0)
            .arg_i32(out_dim as i32)
            .aux(&[ty.code() as usize, m, out_dim])
            .with_shape(Dtype::F16, vec![m, out_dim]);
    }
    if !k.is_multiple_of(32) {
        return TensorOps::poisoned(
            Dtype::F16,
            vec![m, out_dim],
            format!("GGUF GEMM: in_dim {k} 不是 q8_1 块(32)的整数倍"),
        );
    }
    // 激活量化核:按 **(激活 dtype, 是否有列序表)** 四选一
    // (列序表 = 本层权重的**内维**处于 ggml tiled 序 ⇒ 激活必须按 32 元素块
    // 置换着喂;置换折进量化核本身 —— 零额外发射,与“先 gather 再量化”逐位等)
    let act = match (xs.dtype, col_index.is_some()) {
        (Dtype::F16, false) => SemanticKernel::GgufQuantActF16,
        (Dtype::BF16, false) => SemanticKernel::GgufQuantActBf16,
        (Dtype::F16, true) => SemanticKernel::GgufQuantActTiledF16,
        (Dtype::BF16, true) => SemanticKernel::GgufQuantActTiledBf16,
        (other, _) => {
            return TensorOps::poisoned(
                Dtype::F16,
                vec![m, out_dim],
                format!("GGUF GEMM: 激活 dtype {other:?} 无对应量化臂(需 F16/BF16)"),
            )
        }
    };
    let xq_row = k / 32 * crate::formats::gguf::Q8_1_BLOCK_BYTES; // q8_1 块 = half2 ds(2+2) + qs(32) = 36B
                                                                  // **跨投影复用量化像**（2026-12-13；抄 Strata `hy4flash_gguf/mat.cu:79`）：
                                                                  // decode 里 q/k/v 读同一份激活、gate/up 读同一份 —— 逐投影各量化一次是纯
                                                                  // launch 税（实测 488 发/步 × 1.05 µs）。命中就不发射量化核，直接把同一个
                                                                  // `xq` 节点挂给第二个消费者（DAG 多消费者 = 该块寿命被撑住）。
                                                                  //
                                                                  // 口径：只缓存 `m ≤ 16` 且 **无列序表**（tiled 臂的量化核带置换表，
                                                                  // 键里没有表身份 ⇒ 不缓存；prefill 宽度大且一次性 ⇒ 不缓存）。
    let build_xq = || {
        let act_call = match col_index {
            // 槽序对位 `.cu`:tiled 变体把表插在 x 与输出之间
            Some(t) => TensorOps::call(act).arg(xs).arg(&t.decl()),
            None => TensorOps::call(act).arg(xs),
        };
        act_call
            .arg_i32(k as i32)
            .arg_i32(k as i32)
            .aux(&[m, k])
            .with_shape(Dtype::U8, vec![m, xq_row])
    };
    let arm_id: u8 = match xs.dtype {
        Dtype::BF16 => 1,
        _ => 0,
    };
    let cacheable = col_index.is_none() && m <= 16;
    let xq = match act_ctx.filter(|_| cacheable) {
        Some(c) => match c.gguf_q8_get(xs, m, k, arm_id) {
            Some(hit) => hit,
            None => {
                let q = build_xq();
                c.gguf_q8_put(xs, m, k, arm_id, &q);
                q
            }
        },
        None => build_xq(),
    };
    // **调度分派**(W-2,设计 §十六):prefill(m ≥ 8)走**权重复用臂** ——
    // 一行权重算一窗 token,权重流量 ÷ `TILE_MT`;decode 仍 MMVQ(本来就只该
    // 读一遍权重)。两臂**位级相同**(同一 `vec_dot` 序 + 同一 warp reduce;
    // 门 = `kernel_gate::tile_gemm_matches_mmvq_bitwise`)⇒ 切换零数值风险。
    let gemm = if m >= GGUF_TILE_MIN_M
        // 小张量 + 未用满窗 ⇒ MMVQ(实测快 6.7×)
        && !gguf_prefers_mmvq_small_n(ty, m, out_dim, k, arms.mmvq_l2_mib)
        && arms.tile
        // 同上:复用臂的能力集是独立的(`tile_entry_for`),不查 = IQ 族崩
        && owl_kernels::family::gguf::tile_entry_for(ty).is_some()
    {
        SemanticKernel::GgufGemmTile
    } else {
        SemanticKernel::GgufGemm
    };
    let fuse_ss = matches!(gemm, SemanticKernel::GgufGemm)
        && ty == GgmlTy::Q8_0
        && scale_silu.is_some();
    let call = if fuse_ss {
        TensorOps::call(SemanticKernel::GgufGemmScaleSilu)
    } else {
        TensorOps::call(gemm)
    }
    .arg(&w.decl())
    .arg(&xq)
    .arg_i32(m as i32)
    .arg_i32(out_dim as i32)
    .arg_i32(k as i32)
    .arg_i32(k as i32)
    .arg_i32(0)
    .arg_i32(out_dim as i32);
    let call = if fuse_ss {
        call.arg_f32(scale_silu.unwrap_or(1.0))
    } else {
        call
    };
    call.aux(&[ty.code() as usize, m, out_dim])
        .with_shape(Dtype::F16, vec![m, out_dim])
}

/// **GGUF 同输入组批 GEMM**（2026-12-13 W24）：N ∈ {2,4} 张同 (型, n, k)
/// 且**读同一份激活**的层并成一发（`owl_mmq2_grp{2,4}_*_j8`）。
///
/// 为什么只有 k/v 与 gate/up 能合：`attn_k`/`attn_v` 吃同一个 attn 输入、
/// `ffn_gate_shexp`/`ffn_up_shexp` 吃同一个 MLP 输入 —— 两组各 2 张；
/// **四张一发不可能**（k/v 的结果喂 attention，gate/up 的输入是 attention
/// 之后的残差流：同发要么早算 MLP（输入不存在），要么晚算 k/v（attention 等它））。
/// 所以本口只服务 2 张（N=4 的入口留着给将来同输入的 4 张形状，当前无调用者）。
///
/// 资格（缺一即 `None` ⇒ 调用方逐条走原路，**不静默改语义**）：
/// ① 每层过**单发 mmq2 臂的同一道门**（`gguf_group_shape` = 型/形状/m 门槛）；
/// ② 同型同形（核把 `n`/`k` 当均匀量）；
/// ③ 无列序表（`ssm_out` 的 tiled 列序）
/// 、无 `out_dt`（DFlash2 的成对缩放只对单发成立）；
/// ④ 型 ∈ J=8 三型 且 `n % I == 0`、`k % 128 == 0`（`mmq2_grp_ok`）；
/// ⑤ `[kernel] gguf_mmq2` 与 `gguf_group` 都开。
///
/// 数值口径：组批核的每张矩阵走**同一个** `mul_mat_q` tile 分支（`has_x_ptrs=false`，
/// 与单发档逐指令同），差别只在 `blockIdx.z` 选权重 + 输出段偏移 ⇒
/// 门 = `gguf_mmq2_group_matches_single`（台子，逐位）。
pub(crate) fn gguf_group_gemm(
    ls: &[&Linear],
    xs: &TensorOps,
    arms: &crate::env::GgufEnv,
) -> Option<Vec<TensorOps>> {
    if !arms.mmq2 || !arms.group || !(2..=4).contains(&ls.len()) {
        return None;
    }
    if !matches!(xs.dtype, Dtype::F16 | Dtype::BF16) {
        return None;
    }
    let sh = xs.shape();
    let m: usize = sh[..sh.len().checked_sub(1)?]
        .iter()
        .product::<usize>()
        .max(1);
    let first = *ls.first()?;
    let (ty, n, k) = first.gguf_group_shape(m)?;
    if !owl_kernels::family::gguf::mmq2_grp_ok(ty, m, n, k, ls.len()) {
        return None;
    }
    if ls.iter().any(|l| l.gguf_group_shape(m) != Some((ty, n, k))) {
        return None;
    }
    use owl_kernels::family::gguf as famg;
    let n_mats = ls.len();
    // **PAIR MMVQ（Strata native_mmvq_pair 照抄）**：Q8_0、N=2、m=4、F16 激活，
    // 走 MMVQ q8_1 布局（36B/32 值，按 token 行）。
    if xs.dtype == Dtype::F16 && famg::mmq2_grp2_pair_ok(ty, m, n, k, n_mats) {
        let xq_row = k / 32 * crate::formats::gguf::Q8_1_BLOCK_BYTES;
        let xq = TensorOps::call(SemanticKernel::GgufQuantActF16)
            .arg(xs)
            .arg_i32(k as i32)
            .arg_i32(k as i32)
            .aux(&[m, k])
            .with_shape(Dtype::U8, vec![m, xq_row]);
        let mut call = TensorOps::call(SemanticKernel::GgufMmq2GroupPair);
        for l in ls {
            call = call.arg(&l.w.decl());
        }
        let out = call
            .arg(&xq)
            .arg_i32(n as i32)
            .arg_i32(m as i32)
            .arg_i32(k as i32)
            .arg_i32(n as i32)
            .aux(&[ty.code() as usize, m, n, n_mats])
            .with_shape(Dtype::F16, vec![n_mats * m, n]);
        return Some(
            (0..n_mats)
                .map(|z| out.slice_view(z * m * n, vec![m, n]))
                .collect(),
        );
    }
    // **Q8_0 组2 + CTA 内双组 split-K**（verify 的 shared gate|up：grid 16→32）
    if ty == GgmlTy::Q8_0
        && n_mats == 2
        && famg::mmq2_q8_0_dual_ok(GgmlTy::Q8_0, m, n, k)
        && matches!(xs.dtype, Dtype::F16 | Dtype::BF16)
    {
        let bf16 = xs.dtype == Dtype::BF16;
        let quant = match famg::mmq2_quant_entry_for_act(ty, bf16)? {
            famg::MMQ2_QUANT_D4 => SemanticKernel::GgufMmq2QuantD4,
            famg::MMQ2_QUANT_D4_BF16 => SemanticKernel::GgufMmq2QuantD4Bf16,
            _ => return None,
        };
        let m_pad = famg::mmq2_xq_tokens(m);
        let xq = TensorOps::call(quant)
            .arg(xs)
            .arg_i32(m_pad as i32)
            .arg_i32(m as i32)
            .arg_i32(k as i32)
            .aux(&[m, k])
            .with_shape(
                Dtype::U8,
                vec![k / famg::MMQ2_QK, m_pad * famg::MMQ2_Q8_1_BLOCK_BYTES],
            );
        let out = TensorOps::call(SemanticKernel::GgufMmq2Grp2Q8_0J8Dual)
            .arg(&ls[0].w.decl())
            .arg(&ls[1].w.decl())
            .arg(&xq)
            .arg_i32(n as i32)
            .arg_i32(m as i32)
            .arg_i32(k as i32)
            .arg_i32(n as i32)
            .aux(&[ty.code() as usize, m, n, n_mats])
            .with_shape(Dtype::F16, vec![n_mats * m, n]);
        return Some(
            (0..n_mats)
                .map(|z| out.slice_view(z * m * n, vec![m, n]))
                .collect(),
        );
    }
    // 激活 → q8_1_mmq：**组内只做一次**（这正是组批的另一半收益）。
    let bf16 = xs.dtype == Dtype::BF16;
    let quant = famg::mmq2_quant_entry_for_act(ty, bf16)?;
    let quant = match quant {
        famg::MMQ2_QUANT_DS4 => SemanticKernel::GgufMmq2QuantDs4,
        famg::MMQ2_QUANT_DS4_BF16 => SemanticKernel::GgufMmq2QuantDs4Bf16,
        famg::MMQ2_QUANT_D4_BF16 => SemanticKernel::GgufMmq2QuantD4Bf16,
        _ => SemanticKernel::GgufMmq2QuantD4,
    };
    let m_pad = famg::mmq2_xq_tokens(m);
    let xq = TensorOps::call(quant)
        .arg(xs)
        .arg_i32(m_pad as i32)
        .arg_i32(m as i32)
        .arg_i32(k as i32)
        .aux(&[m, k])
        .with_shape(
            Dtype::U8,
            vec![k / famg::MMQ2_QK, m_pad * famg::MMQ2_Q8_1_BLOCK_BYTES],
        );
    // 输出 arena：`[N·m, n]`，第 z 段 = 第 z 张（核内按 `zt·m·n` 偏移）。
    // **不把 arena 当 `.arg` 传**：输出块由装配器按 `O` 槽追加（`t_out`），
    // 传成第 4 个父依赖会让 lower 的 T 槽数对不上（2026-12-13 实测：
    // `签名 T 槽 3 != 父依赖 4`，boot 捕获期当场 panic）。
    let mut call = TensorOps::call(SemanticKernel::GgufMmq2Group);
    for l in ls {
        call = call.arg(&l.w.decl());
    }
    let out = call
        .arg(&xq)
        // ⚠️ 标量槽序 = **PARAMS 声明序**（`n, m, k, ld_dst`），不是调用语义序；
        // 2026-12-13 实测：写成 (m, n, …) ⇒ 核里 n=4/m=512，warmup 越界
        // ILLEGAL_ADDRESS（台子逐位绿也照样炸 —— 台子是位置传参，引擎按表装配）。
        .arg_i32(n as i32)
        .arg_i32(m as i32)
        .arg_i32(k as i32)
        .arg_i32(n as i32) // ld_dst = arena 行宽
        .aux(&[ty.code() as usize, m, n, n_mats])
        .with_shape(Dtype::F16, vec![n_mats * m, n]);
    Some(
        (0..n_mats)
            .map(|z| out.slice_view(z * m * n, vec![m, n]))
            .collect(),
    )
}

/// **Q5_K 双矩阵单发（同激活，打包行输出）**：GDN `in_proj_qkv` + `in_proj_z`
/// 专用。两张矩阵均满足单发 mmq2 资格（Q5_K / 同 k / 无列序与 epilogue）时，
/// 用一发 `owl_mmq2_q5k_pair_ld_f16` 算完，输出 `[m, n1+n2]`（前 n1 列=qkv、
/// 后 n2 列=z）；调用方按 Merged 臂同款从尾段 narrow 出 z。
/// 每个 CTA 与单发 `owl_mmq2_q5k_j8` 逐指令同（仅多 CTA 级选矩阵分支）⇒ 逐位同。
pub(crate) fn gguf_q5k_pair_ld_gemm(
    a: &Linear,
    b: &Linear,
    xs: &TensorOps,
    arms: &crate::env::GgufEnv,
) -> Option<TensorOps> {
    use owl_kernels::family::gguf as famg;
    if !arms.mmq2 || a.gguf_ty != Some(GgmlTy::Q5K) || b.gguf_ty != Some(GgmlTy::Q5K) {
        return None;
    }
    if a.in_dim != b.in_dim
        || a.gguf_col_index.is_some()
        || b.gguf_col_index.is_some()
        || a.quant_group.is_some()
        || b.quant_group.is_some()
        || a.out_dt.is_some()
        || b.out_dt.is_some()
    {
        return None;
    }
    if !matches!(xs.dtype, Dtype::F16 | Dtype::BF16) {
        return None;
    }
    let sh = xs.shape();
    let k = *sh.last()?;
    if a.in_dim != k || sh.is_empty() {
        return None;
    }
    let m: usize = sh[..sh.len() - 1].iter().product::<usize>().max(1);
    let (n1, n2) = (a.out_dim, b.out_dim);
    let single_ok = |n: usize| -> bool {
        let big = n.saturating_mul(k) >= GGUF_MMQ2_BIG_ELEMS;
        let ready = if big && m >= 2 {
            famg::mmq2_ok_any_m(GgmlTy::Q5K, m, n, k)
        } else {
            famg::mmq2_ok(GgmlTy::Q5K, m, n, k)
        };
        let floor = GGUF_MMQ2_MIN_M.min(if ready && big { 2 } else { GGUF_MMQ2_MIN_M });
        m >= floor && ready && !gguf_mmq2_cta_starved(m, n)
    };
    if !single_ok(n1)
        || !single_ok(n2)
        || !famg::mmq2_q5k_pair_ok(GgmlTy::Q5K, m, n1, n2, k)
    {
        return None;
    }
    let bf16 = xs.dtype == Dtype::BF16;
    let quant = match famg::mmq2_quant_entry_for_act(GgmlTy::Q5K, bf16)? {
        famg::MMQ2_QUANT_DS4 => SemanticKernel::GgufMmq2QuantDs4,
        famg::MMQ2_QUANT_DS4_BF16 => SemanticKernel::GgufMmq2QuantDs4Bf16,
        _ => return None,
    };
    let m_pad = famg::mmq2_xq_tokens(m);
    let xq = TensorOps::call(quant)
        .arg(xs)
        .arg_i32(m_pad as i32)
        .arg_i32(m as i32)
        .arg_i32(k as i32)
        .aux(&[m, k])
        .with_shape(
            Dtype::U8,
            vec![k / famg::MMQ2_QK, m_pad * famg::MMQ2_Q8_1_BLOCK_BYTES],
        );
    Some(
        TensorOps::call(SemanticKernel::GgufMmq2Q5KPairLd)
            .arg(&a.w.decl())
            .arg(&b.w.decl())
            .arg(&xq)
            .arg_i32(n1 as i32)
            .arg_i32(n2 as i32)
            .arg_i32(m as i32)
            .arg_i32(k as i32)
            .aux(&[GgmlTy::Q5K.code() as usize, m, n1, n2])
            .with_shape(Dtype::F16, vec![m, n1 + n2]),
    )
}

/// **dense g32 bank 的三件**（与自研 W4A16 核一一对应）。
///
/// 键族（**行主序、无 marlin 置换**——与 `.scales`/`.zeros` 的 marlin 布局不通用）：
/// - `{base}.packed_raw`：U32 `[out, in/8]`（ct 词 = 同行 8 个 k；LSB = 偶 k）。
///   与 marlin 设备重排臂**同一源键**（字节零重排），只是布局走 `Direct`；
/// - `{base}.w4_g32_scale`：F16 `[out, in/32]`（身份序，`pack_scales_rows_f16`）；
/// - `{base}.w4_g32_zp`：U32 `[out/8, in/32]`（ct-native nibble 打包，`pack_zp_g32`）。
struct G32Bank {
    q: Weight,
    s: Weight,
    z: Weight,
}

impl G32Bank {
    fn new(key: &'static str, out_dim: usize, in_dim: usize) -> Self {
        Self {
            q: Weight::new_typed(key, vec![out_dim, in_dim / 8], Dtype::U32),
            // 装载面（`pack_scales_into` / `pack_scales_rows_f16`）**恒写 f16 字节**
            // ⇒ 槽 dtype 钉死 F16（不跟 `LoaderCtx.dtype` 漂 —— 那会让 bf16
            // 整模档声明 BF16 而内容是 f16，静默 15× 量级错）。
            s: Weight::new_typed(key, vec![out_dim, in_dim / 32], Dtype::F16),
            z: Weight::new_typed(key, vec![out_dim / 8, in_dim / 32], Dtype::U32),
        }
    }
}

/// **dense W4 decode 分派档** —— 每层**只允许一个核**（2026-12-12 收口）。
/// 与 `[kernel] decode_arm`（注意力臂）是两个概念，故用 `DenseDecodeArm`。
///
/// **为什么只剩三档**：历史上按 m 分了 6 档（`GemvOnly` / `GemvKsplit` /
/// `GemvOrGemm` / `DeriveAll` / `Gemm8` / `AllM`），m=1 走 GEMV、2..8 走
/// split-K GEMM、>8 走 marlin —— **同一条权重有三个算术实现，k 累加序各不相同**
/// ⇒ 同一个位置用不同 m 算出来低几位不同。投机解码的提交 token 取自 verify 行
/// （`spec_accept_greedy`），于是「本轮走没走 m=1 回退」会改输出：同一 prompt
/// 连发结果不一致（2026-12-12 定谳）。**数值正确性要求「一个权重一种 k 序」**，
/// 所以按 m 分档这条路整体删掉。
///
/// 判决依据（`dense_w4_gemv_bench`，01:00/3080，m=1..8 同台子同计时法）：
///
/// | 形状（发/步） | m=1 GEMV | marlin | g32 GEMM | 结论 |
/// |---|---:|---:|---:|---|
/// | qkv_proj (10) | 23.95 | **17.94** | 22.81 | marlin 全 m 赢 ⇒ `None` |
/// | shared gate_up (40) | **5.46** | 6.52 | 7.01 | m=1 输 1.06 µs（×40=42 µs/步）⇒ `None` |
/// | hc down (80) | 8.61 | 9.19 | 22.41 | m=1 输 0.58 µs（×80=46 µs/步），m≥2 大赢 ⇒ `None` |
/// | shared down (40) | 4.37 | 4.86 | **3.33** | g32 全 m 赢 ⇒ `Gemm8` |
/// | hc up | — | — | g32 全 m 赢（3090 台子） | `AllM` |
///
/// 净账（m=1 每步）：qkv −60 µs、gate_up +42、hc down +46 ⇒ **±30 µs 噪声级**，
/// 换来「每层一个核 + m-不变 + 少 4 个档 + 省掉这些层的 g32 镜像 bank」。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DenseDecodeArm {
    /// 不分派（始终 marlin）
    None,
    /// m≤8 走 g32 GEMM、m>8 marlin（**双 bank**；shared down 全 m 赢）
    Gemm8,
    /// 全 m 走 g32 GEMM（hc up / 装载期派生档：没有 marlin bank ⇒ 只能 g32）
    AllM,
}

/// 键 → decode 档（构造期一次定形；白名单与分派同源）。
fn dense_decode_arm_of(key: &str) -> DenseDecodeArm {
    if key.ends_with("input_mix_weight_up") {
        // hc up：n 向宽、k 小；g32 在 m=1/prefill 都赢 ⇒ 只留 g32
        return DenseDecodeArm::AllM;
    }
    // **只有两个 key 值得多一个 g32 bank**（判据见 `DenseDecodeArm` 文档的台子表）：
    //   - shared down（`down_proj`）：g32 GEMM 在 m=1..8 **全赢** marlin；
    //   - hc up（`input_mix_weight_up`）：g32 全 m 赢（n 向宽、k 小）。
    // 其余（qkv_proj / gate_up_proj / hc down / k/v）**一律 marlin**：
    // 它们 m=1 的 GEMV 只赚 0.5~1 µs、m≥2 全输，而 GEMV 那条路径正是
    // 「同一权重两套 k 序」的来源（见枚举文档）。
    if key.ends_with("down_proj") {
        return DenseDecodeArm::Gemm8;
    }
    DenseDecodeArm::None
}

/// **dense g32 bank 的白名单**（构造期一次定形；`QuantPlan::W4A16Awq` 专用）。
///
/// 判据 = **decode 分派档**（[`dense_decode_arm_of`]）+ 自研 v2 核的形状前提
/// (`rows % 32 == 0`、`cols % 256 == 0`、`groups % 8 == 0`)。
///
/// 历史（别弄反）：最早只给 `hc up`（n 向宽、k 小）留 g32 —— 因为 `hc down`
/// (256×8192) 只有 8 个输出 tile，22.8 µs vs marlin 16.1 反而更慢。
/// 2026-12-10 的 `dense_w4_gemv_bench` 把判据细化成**按 m 分档**（`DenseDecodeArm`）
/// ⇒ 白名单扩成“分派档不是 `None` 的全都要”，因为那些档在 **m=1** 上确实赢
/// marlin，m>8 时由 `use_g32` 的 m 门回落 marlin（双 bank）。
/// 新增消费者仍须先上单元台量（本函数是全仓唯一入口）。
/// **装载期 W4 g32 的形状门**（`QuantPlan::W4G32Derive`；2026-12-14）。
///
/// 与 `g32_bank_eligible` 的**形状半边**逐项一致（那半边是核的本征要求：
/// GEMV 一行一 warp、zp 按 8 行打包、组轴 k/32 每 8 组对齐）；白名单半边不适用
/// —— 派生档只服务**指定**的层（MTP 稠密件），调用点就是白名单。
fn g32_derive_eligible(out_dim: usize, in_dim: usize) -> bool {
    out_dim.is_multiple_of(32) && in_dim.is_multiple_of(256) && (in_dim / 32).is_multiple_of(8)
}

fn g32_bank_eligible(key: &str, out_dim: usize, in_dim: usize) -> bool {
    let shapes_ok =
        out_dim.is_multiple_of(32) && in_dim.is_multiple_of(256) && (in_dim / 32).is_multiple_of(8);
    if !shapes_ok {
        return false;
    }
    // HC 低秩 up：n 向宽、k = lowrank
    //
    // ⚠️ **两线判决不同（硬件不同，都留档）**：
    //  - 3090 Ti(41:00，本线)：hc up [8192,256] g32 **4.0–4.5 µs** vs marlin 9.0 ⇒ 赢；
    //    进一步引入 decode 分派后端到端 decode **104.29 t/s（+8.6%）**；
    //  - 4080(81:00，另一线 2026-12-10 实测)：hc up [2048,256] marlin 3.7–3.9 vs
    //    g32 4.68 ⇒ **输 ~0.8 µs/发**（80 发/步 ≈ 0.06 ms/步），故那线把白名单撤空。
    // ⇒ 本树按本线硬件保留白名单；若在 4080 上量到反向，把本函数改回 `false` 即可（单点）。
    if key.ends_with("input_mix_weight_up") {
        return true;
    }
    // **decode 分派档**（`dense_w4_gemv_bench` 实测判决；3080 复测见
    // `2026-12-10-decode-算子链-ncu审计-3080.md`）：
    //   - m=1 GEMV 赢 marlin：hc down(256×8192)、k/v(512×2048)、
    //     shared gate_up(1024×2048)；
    //   - m=5 g32 GEMM 只对 k/v 与 shared down 赢；hc down / shared gate_up
    //     m=5 输给 marlin ⇒ 用 `GemvOnly` 在 m>1 回 marlin。
    // 宽 n（in_proj_qkv/in_z/qkv/o）marlin 仍最快或持平 ⇒ 不入白名单。
    !matches!(dense_decode_arm_of(key), DenseDecodeArm::None)
}

pub struct Linear {
    /// 权重槽 [out, in](检查点原生布局,零转置)
    w: Weight,
    /// E3 量化臂尺寸(声明期常量)
    out_dim: usize,
    in_dim: usize,
    /// 量化组大小(Some = 已启用;None = f16 直读;构造期定形)
    quant_group: Option<usize>,
    /// 量化四件套(qweight marlin-packed / scales / zeros(仅 AWQ) /
    /// workspace;键 = `{w.key}.qweight/.scales/.zeros/.ws`)
    qw: Option<Weight>,
    sc: Option<Weight>,
    zs: Option<Weight>,
    ws: Option<Weight>,
    ctmp: Option<Weight>,
    /// **W8A16 两件套**(per-row int8 权重;`Some` = 本层走 int8 臂)。
    /// 键族 = `{w.key}.i8q`(I8 [out,in]) / `{w.key}.i8s`(F32 [out]);
    /// 源侧由 bf16 `{base}.weight` 现算（AWQ/Qwen 同一条派生器）。
    i8q: Option<Weight>,
    i8s: Option<Weight>,
    /// **W8A8 臂**（`QuantPlan::I8W8`）：权重同 `I8W`（per-row int8），
    /// 只在 **m > 16** 时把激活按 token 量化成 int8 走 `gemm_i8w_a8_tc_mt`
    /// （int8 张量核，峰值是 f16 的 2×）；m ≤ 16 仍走 W8A16 —— decode 不受影响。
    w8a8: bool,
    /// **W4A8 全局因子**(f32[1];装载期由该层权重尺度算出 ——
    /// `pack_marlin_s_a8` 第二返回值 `max/4096`)。`Some` = 本层走 a8 臂
    /// (**单一事实源**:因子在则 a8 在)。
    a8_factor: Option<Weight>,
    /// **GGUF 块型**(2026-10-19):`Some` = 本层权重以 GGUF 块字节驻留
    /// (槽 dtype=U8、形状 [out, row_bytes]);forward 走 quant_act + gemm 两发
    gguf_ty: Option<crate::formats::gguf::GgmlTy>,
    /// **NVFP4 五条臂之一**(2026-10-28):`Some` = 本层权重以 **e2m1 + e4m3/16
    /// 块缩放**驻留(`q` = `[out, in/2]` 字节、`sf` = CUTLASS 交错布局)。
    /// 与 GGUF 同族(库内按 `m ≤ 8` 选 decode GEMV / CUTLASS 主循环;
    /// 层侧不分流、槽序不变)。
    nv_q: Option<Weight>,
    nv_sf: Option<Weight>,
    /// 权重 per-tensor 全局缩放(`gb`;装载期由 `pack` 算出后经
    /// [`crate::module::ScalarSink`] 回填)。
    ///
    /// 为什么是**共享单元**而不是普通字段:装载器只见 `Weight`/`Want`(不认
    /// `Linear`),它拿到的是从层上抛出去的句柄 ⇒ 夹具必须是可共享的内部可变
    /// 单元(`Arc<AtomicU32>`;顺带满足 `Model: Sync`)。语义上它仍是**装载期
    /// 常量**:写入晚于构造,之后只读。
    nv_gb: crate::module::ScalarSink,
    /// **GGUF 内维列序表**(设计 §11.4 落点 A2):`Some` = 本层权重的**内维**
    /// 处于 ggml **tiled** 序(`ssm_out` 的 v-head 反重排)⇒ 喂它的激活须按
    /// 32 元素块置换 —— 折进激活量化核(零额外发射)。表 = `U32[in_dim/32]`,
    /// 由源侧**虚拟键**生成并常驻显存(见 `GgufSource::virtual_perm`)。
    gguf_col_index: Option<Weight>,
    /// **TP 角色标记**(S4 ③';构造期从规则表算一次 —— **纯标注,零决策**:
    /// 层不构造通信节点,只把它透传到图节点上,解释器统一追加 allreduce)
    tp_role: crate::plan::rules::WeightRule,
    /// **输出 dtype 钉定**(`Some` = 本层产出恒铸到该 dtype;2026-10-20)。
    ///
    /// 唯一动机:GGUF 块型臂的 GEMM 核写 `half*`(F16),而 BF16 执行域
    /// (DFlash2 草稿)下游一律按 BF16 读 —— 不铸就是**静默错值**。
    /// HF 臂(`matmul` 声明随激活)本就不错,`cast_16` 同 dtype 直通 ⇒
    /// 统一挂上无成本。缺省 `None` = 既有一切档位逐字节不变。
    out_dt: Option<Dtype>,
    /// **dense g32 bank**(2026-12-08):装载期把 AWQ g32 的三件
    /// (nibble / 行主序 f16 scale / ct-native zp) **原样留一份**，供自研
    /// `owl_dense_gemm_w4a16_g32_f16` 直吃 —— 免 marlin 的
    /// 置换/转置/持久发射几何。
    ///
    /// 只有**白名单小矩阵**有（见 [`g32_bank_eligible`]）：marlin 在这些
    /// 形状上只有 4 个输出 tile（每 SM 4 warp）⇒ 我们 1.4~2.4× 更快；
    /// 大矩阵继续 marlin（它的 auto 配置已是实例表顶点）。
    /// 生效事实记在 `g32_live`（`shard > 1` 档回落 marlin —— zp 的行数
    /// 与 out 不成比例，行切会错位；生产 g32 档 = 单卡）。
    g32_bank: Option<G32Bank>,
    /// **装载期量化档**（`QuantPlan::W4G32Derive`）：三槽由 host 变换一次产出
    /// （源 = 全精度权重键本身），`layout_arm` 据此选臂。与 `g32_bank` 正交：
    /// 白名单档（源已有 packed）与派生档（源是全精度）都落到同一个 bank 口径。
    g32_derive: bool,
    /// **block-FP8 稠密臂**（`QuantPlan::Fp8Block`；2026-12-19）：`Some` =
    /// 主槽 `w` 是 F8E4M3、本槽是 F32 `[ceil(out/128), in/128]` 块缩放。
    /// 走既有 `GemmF8wA16TcMt*` / `GemvF8wF16` 核族（sm86 核内反量化）。
    fp8_s: Option<Weight>,
    /// `g32_bank` **本次装载实际生效**（layout 期按 `ctx.shard` 钉；forward 读）
    g32_live: std::sync::atomic::AtomicBool,
    /// **dense W4 decode 分派档**（构造期按键定形；见 [`DenseDecodeArm`]）
    dense_decode_arm: DenseDecodeArm,
    /// **Marlin 最终 C 写回 scale_silu epilogue**（HC down；`Some(scale)`）。
    /// 只对 AWQ Marlin 臂生效；m=1 的 g32 GEMV 仍走外部 scale_silu。
    marlin_scale_silu: Option<f32>,
}

impl Linear {
    /// **g32 bank 三件套**（`q/s/zp`）—— 仅当本层 g32 生效时可用。
    pub(crate) fn g32_bank_tensors(&self) -> Option<(TensorOps, TensorOps, TensorOps)> {
        if !self.g32_live.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }
        self.g32_bank
            .as_ref()
            .map(|b| (b.q.decl(), b.s.decl(), b.z.decl()))
    }

    /// **scale·silu epilogue 版 GEMV / split-K GEMM**（2026-12-10/11，HC down）。
    /// m=1 走一行一 warp GEMV；2≤m≤8 走 g32 split-K + reduce（reduce 核内
    /// 复现旧链三次 f16 舍入）；其余返回 `None` 让调用方回落 marlin。
    pub(crate) fn forward_g32_silu(
        &self,
        xs: &TensorOps,
        _ctx: &ForwardCtx,
        escale: f32,
    ) -> Option<TensorOps> {
        let (q, s, z) = self.g32_bank_tensors()?;
        let sh = xs.shape();
        if sh.len() != 2 || sh[1] != self.in_dim || xs.dtype != Dtype::F16 {
            return None;
        }
        if sh[0] == 1 {
            return Some(
                TensorOps::call(SemanticKernel::DenseGemvW4a16G32GSiluF16)
                    .arg(&q)
                    .arg(&s)
                    .arg(&z)
                    .arg(xs)
                    .arg_i32(self.out_dim as i32)
                    .arg_i32(self.in_dim as i32)
                    .arg_f32(escale)
                    .aux(&[self.out_dim, self.in_dim])
                    .with_shape(Dtype::F16, vec![1, self.out_dim]),
            );
        }
        self.forward_g32_ksplit_banked(&q, &s, &z, xs, sh[0], 1, escale)
    }

    /// **add_shared_gated epilogue 版 dense g32 GEMM**（F2b，2026-12-10；MoE
    /// shared-down 专用）。
    ///
    /// 语义 = `add_shared(cast_16(g32_gemm(xs)), routed, sg)` —— 核内复现旧
    /// 四节点链的三次 f16 舍入（`gud_epi`）⇒ **逐位**等价，省 1 发 + 一次
    /// `[T,H]` 往返。适用：g32 生效 + 本 m 档本来就该走 g32 **GEMM**
    /// （`GEMV` 档不接 epilogue，回 `None` 走旧链）+ 三个张量形状/dtype 吻合；
    /// 否则返回 `None` 让调用方原路回落（不静默改语义）。
    pub(crate) fn forward_g32_add_shared(
        &self,
        xs: &TensorOps,
        routed: &TensorOps,
        sg: &TensorOps,
        sg_stride: usize,
        sg_col: usize,
    ) -> Option<TensorOps> {
        let (q, s, z) = self.g32_bank_tensors()?;
        let sh = xs.shape();
        if sh.len() != 2 || sh[1] != self.in_dim || xs.dtype != Dtype::F16 {
            return None;
        }
        let m = sh[0];
        // 本 m 档是否落在 g32 **GEMM**（而不是 GEMV / marlin）——与
        // `forward_inner` 的 `use_g32` + GEMV 分支同源判据。
        let gemm = match self.dense_decode_arm {
            DenseDecodeArm::AllM => true,
            DenseDecodeArm::Gemm8 => m <= 8,
            DenseDecodeArm::None => false,
        };
        let rs = routed.shape();
        let gs = sg.shape();
        if !gemm
            || rs.len() != 2
            || rs[0] != m
            || rs[1] != self.out_dim
            || routed.dtype != Dtype::F16
            || gs.len() != 2
            || gs[0] != m
            || gs[1] != sg_stride
            || sg_col >= sg_stride
            || sg.dtype != Dtype::F32
        {
            return None;
        }
        let groups = self.in_dim / 32;
        Some(
            TensorOps::call(SemanticKernel::DenseGemmW4a16G32AddSharedF16)
                .arg(xs)
                .arg(&q)
                .arg(&s)
                .arg(&z)
                .arg_i32(m as i32)
                .arg_i32(self.out_dim as i32)
                .arg_i32(self.in_dim as i32)
                .arg_i32(groups as i32)
                .arg(routed)
                .arg(sg)
                .arg_i32(sg_stride as i32)
                .arg_i32(sg_col as i32)
                .aux(&[m, self.out_dim, self.in_dim, groups])
                .with_shape(Dtype::F16, vec![m, self.out_dim]),
        )
    }

    /// 同 [`Self::forward_g32_add_shared`]，但参数序 routed-first（图求值顺序：
    /// routed 分支先于 `xs`，供 K64 CPU-bridge 重叠把 shared gate_up 插在
    /// routed hit 与 combine wait 之间；同一 tile body/逐位同）。
    pub(crate) fn forward_g32_add_shared_rev(
        &self,
        xs: &TensorOps,
        routed: &TensorOps,
        sg: &TensorOps,
        sg_stride: usize,
        sg_col: usize,
    ) -> Option<TensorOps> {
        let (q, s, z) = self.g32_bank_tensors()?;
        let sh = xs.shape();
        if sh.len() != 2 || sh[1] != self.in_dim || xs.dtype != Dtype::F16 {
            return None;
        }
        let m = sh[0];
        let gemm = match self.dense_decode_arm {
            DenseDecodeArm::AllM => true,
            DenseDecodeArm::Gemm8 => m <= 8,
            DenseDecodeArm::None => false,
        };
        let rs = routed.shape();
        let gs = sg.shape();
        if !gemm
            || rs.len() != 2
            || rs[0] != m
            || rs[1] != self.out_dim
            || routed.dtype != Dtype::F16
            || gs.len() != 2
            || gs[0] != m
            || gs[1] != sg_stride
            || sg_col >= sg_stride
            || sg.dtype != Dtype::F32
        {
            return None;
        }
        let groups = self.in_dim / 32;
        Some(
            TensorOps::call(SemanticKernel::DenseGemmW4a16G32AddSharedRevF16)
                .arg(routed)
                .arg(xs)
                .arg(&q)
                .arg(&s)
                .arg(&z)
                .arg_i32(m as i32)
                .arg_i32(self.out_dim as i32)
                .arg_i32(self.in_dim as i32)
                .arg_i32(groups as i32)
                .arg(sg)
                .arg_i32(sg_stride as i32)
                .arg_i32(sg_col as i32)
                .aux(&[m, self.out_dim, self.in_dim, groups])
                .with_shape(Dtype::F16, vec![m, self.out_dim]),
        )
    }

    /// **A 现算 silu 档**（2026-12-15）：`xs` = gate_up 的**打包输出** `[m, 2·in_dim]`
    /// （gate 半区在前、up 半区在后），down GEMM 的 A staging 现算
    /// `f16(silu(g)·u)` ⇒ 省掉 `silu_and_mul_merged` 一发（每层 −1 节点）。
    /// 结果与 `forward_down(合并臂) → forward_g32_add_shared` 旧链**逐位相同**。
    pub(crate) fn forward_g32_add_shared_silu(
        &self,
        packed: &TensorOps,
        routed: &TensorOps,
        sg: &TensorOps,
        sg_stride: usize,
        sg_col: usize,
    ) -> Option<TensorOps> {
        let (q, s, z) = self.g32_bank_tensors()?;
        let sh = packed.shape();
        if sh.len() != 2 || sh[1] != 2 * self.in_dim || packed.dtype != Dtype::F16 {
            return None;
        }
        let m = sh[0];
        if !self.g32_add_shared_arm(m) {
            return None;
        }
        let rs = routed.shape();
        let gs = sg.shape();
        if rs.len() != 2
            || rs[0] != m
            || rs[1] != self.out_dim
            || routed.dtype != Dtype::F16
            || gs.len() != 2
            || gs[0] != m
            || gs[1] != sg_stride
            || sg_col >= sg_stride
            || sg.dtype != Dtype::F32
        {
            return None;
        }
        let groups = self.in_dim / 32;
        Some(
            TensorOps::call(SemanticKernel::DenseGemmW4a16G32AddSharedSiluF16)
                .arg(packed)
                .arg(&q)
                .arg(&s)
                .arg(&z)
                .arg_i32(m as i32)
                .arg_i32(self.out_dim as i32)
                .arg_i32(self.in_dim as i32)
                .arg_i32(groups as i32)
                .arg(routed)
                .arg(sg)
                .arg_i32(sg_stride as i32)
                .arg_i32(sg_col as i32)
                .aux(&[m, self.out_dim, self.in_dim, groups])
                .with_shape(Dtype::F16, vec![m, self.out_dim]),
        )
    }

    /// `add_shared` 族的**臂判据**（不发射）：本 m 档落 g32 **GEMM**（非 GEMV/marlin）。
    /// 供调用方在**算 GEMM 之前**判资格（避免白算一次 gate_up）。
    pub(crate) fn g32_add_shared_arm(&self, m: usize) -> bool {
        match self.dense_decode_arm {
            DenseDecodeArm::AllM => true,
            DenseDecodeArm::Gemm8 => m <= 8,
            DenseDecodeArm::None => false,
        }
    }

    /// **家族 gu2 资格口**（S1'，2026-12-13）：`AllM` 档 + g32 bank + 形状可 K 切分。
    /// 返回 `(q, s, z)`（合并 bank `[2I, H]`：gate 行 [0,I)、up 行 [I,2I)）。
    /// 合并 bank 的两维（`2I` 与 `k`）：gu2 快路要用，故显式暴露。
    ///
    /// **不要求 AllM**（2026-12-13 修）：shared `gate_up_proj` 的分派档是 `GemvOnly`
    /// （m=1 走 GEMV、m>1 走 marlin），但它的 **g32 bank 是有的**（白名单命中）；
    /// gu2 本身就是「m≤16 的 g32 GEMM」，只要 bank 在场就该能走 ⇒ 资格判据留在
    /// `gu2_eligible()` 的 `g32_bank_tensors()` 上。
    pub(crate) fn gu2_dims(&self) -> Option<(usize, usize)> {
        if !self.in_dim.is_multiple_of(128) || !self.out_dim.is_multiple_of(64) {
            return None;
        }
        Some((self.out_dim, self.in_dim))
    }

    pub(crate) fn gu2_eligible(&self) -> Option<(TensorOps, TensorOps, TensorOps)> {
        if self.dense_decode_arm != DenseDecodeArm::AllM {
            return None;
        }
        if !self.in_dim.is_multiple_of(128) || !self.out_dim.is_multiple_of(64) {
            return None;
        }
        self.g32_bank_tensors()
    }

    /// **HC up + mix 单核**（F3，2026-12-10）：`out[t,d] = (1/4)·Σ_c xn[c,t,d]·σ(up)`
    /// 其中 `up = xs · W^T` 在本核内算、**不落盘**。逐位等价旧链
    /// `dense_gemm_w4a16_g32(up) → hc_mix_gate_inject`（门 `hc_up_mix_matches_chain`）。
    ///
    /// 适用：g32 生效 + 本层是 `AllM` 档（hc up 白名单）+ `hc == 4` +
    /// `in_dim == 256`（hc_lowrank）+ `out_dim == hc·h` + `m ≤ 16` + 两个张量
    /// 形状/dtype 吻合；否则 `None` 让调用方走旧链。
    pub(crate) fn forward_g32_up_mix(
        &self,
        xs: &TensorOps,
        xn: &TensorOps,
        winj: &TensorOps,
        hidden: usize,
    ) -> Option<(TensorOps, TensorOps)> {
        const HC: usize = 4;
        if self.dense_decode_arm != DenseDecodeArm::AllM || self.in_dim != 256 {
            return None;
        }
        let (q, s, z) = self.g32_bank_tensors()?;
        let sh = xs.shape();
        let nh = xn.shape();
        if sh.len() != 2
            || sh[1] != self.in_dim
            || sh[0] < 1
            || sh[0] > 16
            || xs.dtype != Dtype::F16
            || self.out_dim != HC * hidden
            || nh != [sh[0], HC * hidden]
            || xn.dtype != Dtype::F16
        {
            return None;
        }
        let m = sh[0];
        let nj = winj.shape();
        if nj != [HC, HC * hidden] || winj.dtype != Dtype::F16 {
            return None;
        }
        let inj = TensorOps::uninit(Dtype::F16, vec![HC, m]);
        let out = TensorOps::call(SemanticKernel::HcUpMix)
            .arg(xs)
            .arg(&q)
            .arg(&s)
            .arg(&z)
            .arg(xn)
            .arg(winj)
            .arg_i32(m as i32)
            .arg_i32(hidden as i32)
            .arg(&inj)
            .aux(&[m, hidden])
            .with_shape(Dtype::F16, vec![m, hidden]);
        Some((out, inj))
    }

    /// split-K 的 **F32 部分和**（不归约）。HC down 的 F3 会直接吃它。
    fn g32_ksplit_part(
        &self,
        q: &TensorOps,
        s: &TensorOps,
        z: &TensorOps,
        xs: &TensorOps,
        m: usize,
    ) -> Option<(TensorOps, usize)> {
        if !(2..=8).contains(&m)
            || !self.out_dim.is_multiple_of(32)
            || !self.in_dim.is_multiple_of(256)
            || !(self.in_dim / 32).is_multiple_of(8)
        {
            return None;
        }
        let sh = xs.shape();
        if sh.len() != 2 || sh[0] != m || sh[1] != self.in_dim || xs.dtype != Dtype::F16 {
            return None;
        }
        let ksplit = if self.in_dim >= 8192 { 16 } else { 8 };
        if !self.in_dim.is_multiple_of(ksplit * 256) {
            return None;
        }
        let groups = self.in_dim / 32;
        let part = TensorOps::call(SemanticKernel::DenseGemmW4a16G32KsplitF16)
            .arg(xs)
            .arg(q)
            .arg(s)
            .arg(z)
            .arg_i32(m as i32)
            .arg_i32(self.out_dim as i32)
            .arg_i32(self.in_dim as i32)
            .arg_i32(groups as i32)
            .arg_i32(ksplit as i32)
            .aux(&[m, self.out_dim, self.in_dim, groups, ksplit])
            .with_shape(Dtype::F32, vec![ksplit, m, self.out_dim]);
        Some((part, ksplit))
    }

    /// **g32 split-K GEMM + reduce**（2026-12-11，小形状 Marlin 替代）。
    #[allow(clippy::too_many_arguments)] // 显式参数按契约展开
    fn forward_g32_ksplit_banked(
        &self,
        q: &TensorOps,
        s: &TensorOps,
        z: &TensorOps,
        xs: &TensorOps,
        m: usize,
        mode: i32,
        escale: f32,
    ) -> Option<TensorOps> {
        let (part, ksplit) = self.g32_ksplit_part(q, s, z, xs, m)?;
        Some(
            TensorOps::call(SemanticKernel::DenseGemmW4a16G32KsplitReduceF16)
                .arg(&part)
                .arg_i32(m as i32)
                .arg_i32(self.out_dim as i32)
                .arg_i32(ksplit as i32)
                .arg_i32(mode)
                .arg_f32(escale)
                .aux(&[m, self.out_dim, ksplit])
                .with_shape(Dtype::F16, vec![m, self.out_dim]),
        )
    }

    /// 权重槽叶子声明(刀3a':gdn b/a 直发自研 gemv 需绕过 Linear::forward
    /// 的 cublas 臂;仅 f16 直读态合法 —— 量化态调用方须走 forward)
    /// 本层是否走 **GGUF 量化块臂**(计划面 `QuantPlan::Gguf(_)` ⇒ 槽 = 块字节)。
    /// 消费者:MTP 的 `fc` 融合路径要按块臂走 `forward`(而非裸 `matmul_nt`)。
    pub fn is_gguf(&self) -> bool {
        self.gguf_ty.is_some()
    }

    /// 本层的 GGUF 块型（`None` = 非块槽）。**只给需要"绕过 Linear 直接读块"的
    /// 消费者**（例：MTP 草稿子集头要按行拷块字节建小表）。
    pub fn gguf_ty(&self) -> Option<crate::formats::gguf::GgmlTy> {
        self.gguf_ty
    }

    /// 装载态判据（HC 等「组合件」的 is_loaded 用）—— **按臂回答**。
    ///
    /// 各臂声明的槽不同：f16 臂只有 `w`；W4 marlin 臂是 `qw/sc/(zs)/ws/ctmp`；
    /// g32 臂是 `g32_bank.{q,s,z}`（+双 bank 档的 marlin 三件）；W8A16 臂是
    /// `i8q/i8s`（**`w` 不声明**，见 `layout_arm` 的“f16 备份退役”）。
    /// 旧实现只看 `self.w.is_loaded()` ⇒ 量化层（g32 / i8 / marlin）恒报 false
    /// （2026-12-14 评审：接口失真，一旦有人拿它当“层在不在”判据就静默走空）。
    pub fn is_loaded(&self) -> bool {
        if let Some(s) = &self.fp8_s {
            return self.w.is_loaded() && s.is_loaded();
        }
        if let (Some(q), Some(s)) = (&self.i8q, &self.i8s) {
            return q.is_loaded() && s.is_loaded();
        }
        if let Some(g) = &self.g32_bank {
            if self.g32_live.load(std::sync::atomic::Ordering::Relaxed) {
                return g.q.is_loaded() && g.s.is_loaded() && g.z.is_loaded();
            }
        }
        if let Some(qw) = &self.qw {
            return qw.is_loaded() && self.sc.as_ref().is_some_and(|s| s.is_loaded());
        }
        self.w.is_loaded()
    }

    /// **主权重**声明（f16 臂的真身）。
    ///
    /// ⚠️ 量化臂（g32 / W8A16 / W4 marlin）**不声明 `w`** ⇒ 本函数只对 f16 臂
    /// 有意义，量化层调它只能拿到未声明槽（毒化）。需要“本层权重在不在”
    /// **GGUF Q8_0 down 的预量化激活快路**：判据与 `gguf_quant_gemm` 的 mmq2 臂逐条同源
    /// （仅当它确实会选 `GgufMmq2Q8_0J8Dual` 且权重母输入可由调用方直接给出 xq）。
    pub(crate) fn gguf_q8_0_dual_prequant_eligible(
        &self,
        m: usize,
        k: usize,
        arms: &crate::env::GgufEnv,
    ) -> bool {
        use owl_kernels::family::gguf as famg;
        if self.gguf_ty != Some(GgmlTy::Q8_0)
            || self.in_dim != k
            || self.gguf_col_index.is_some()
            || !arms.mmq2
        {
            return false;
        }
        let ty = GgmlTy::Q8_0;
        let mmq2_ready = if self.out_dim.saturating_mul(k) >= GGUF_MMQ2_BIG_ELEMS && m >= 2 {
            famg::mmq2_ok_any_m(ty, m, self.out_dim, k)
        } else {
            famg::mmq2_ok(ty, m, self.out_dim, k)
        };
        let min_m = GGUF_MMQ2_MIN_M.min(
            if mmq2_ready && self.out_dim * k >= GGUF_MMQ2_BIG_ELEMS {
                2
            } else {
                GGUF_MMQ2_MIN_M
            },
        );
        m >= min_m
            && mmq2_ready
            && !gguf_mmq2_cta_starved(m, self.out_dim)
            && famg::mmq2_q8_0_dual_ok(ty, m, self.out_dim, k)
    }

    /// **GGUF Q8_0 MMVQ + scale_silu 的预量化激活资格**：与 `gguf_quant_gemm`
    /// 的 MMVQ 臂（m<8、无列序表、Q8_0、epilogue 已挂）逐条同源。
    pub(crate) fn gguf_q8_0_scale_silu_prequant_eligible(
        &self,
        m: usize,
        k: usize,
        arms: &crate::env::GgufEnv,
    ) -> bool {
        let _ = arms;
        self.gguf_ty == Some(GgmlTy::Q8_0)
            && self.in_dim == k
            && self.gguf_col_index.is_none()
            && (1..GGUF_TILE_MIN_M).contains(&m)
            && self.marlin_scale_silu_applies(m)
            && gguf_mmq2_cta_starved(m, self.out_dim)
    }

    /// 用**已经量化的 MMVQ q8_1 xq**（`[m, k/32×36B]`）直接发 `GgufGemmScaleSilu`。
    pub(crate) fn forward_gguf_q8_0_scale_silu_xq(
        &self,
        xq: &TensorOps,
        m: usize,
        k: usize,
        arms: &crate::env::GgufEnv,
    ) -> Option<TensorOps> {
        if !self.gguf_q8_0_scale_silu_prequant_eligible(m, k, arms) {
            return None;
        }
        let scale = self.marlin_scale_silu?;
        let want = vec![m, k / 32 * 36];
        if xq.shape() != want.as_slice() || xq.dtype != Dtype::U8 {
            return None;
        }
        Some(
            TensorOps::call(SemanticKernel::GgufGemmScaleSilu)
                .arg(&self.w.decl())
                .arg(xq)
                .arg_i32(m as i32)
                .arg_i32(self.out_dim as i32)
                .arg_i32(k as i32)
                .arg_i32(k as i32)
                .arg_i32(0)
                .arg_i32(self.out_dim as i32)
                .arg_f32(scale)
                .aux(&[GgmlTy::Q8_0.code() as usize, m, self.out_dim])
                .with_shape(Dtype::F16, vec![m, self.out_dim]),
        )
    }

    /// 用**已经量化的 MMQ2 D4 xq**（`[k/128][m_pad]×144B`）直接发 `GgufMmq2Q8_0J8Dual`。
    pub(crate) fn forward_gguf_q8_0_dual_xq(
        &self,
        xq: &TensorOps,
        m: usize,
        k: usize,
        arms: &crate::env::GgufEnv,
    ) -> Option<TensorOps> {
        use owl_kernels::family::gguf as famg;
        if !self.gguf_q8_0_dual_prequant_eligible(m, k, arms) {
            return None;
        }
        let m_pad = famg::mmq2_xq_tokens(m);
        let want = vec![
            k / famg::MMQ2_QK,
            m_pad * famg::MMQ2_Q8_1_BLOCK_BYTES,
        ];
        if xq.shape() != want.as_slice() || xq.dtype != Dtype::U8 {
            return None;
        }
        Some(
            TensorOps::call(SemanticKernel::GgufMmq2Q8_0J8Dual)
                .arg(&self.w.decl())
                .arg(xq)
                .arg_i32(self.out_dim as i32)
                .arg_i32(m as i32)
                .arg_i32(k as i32)
                .aux(&[GgmlTy::Q8_0.code() as usize, m, self.out_dim])
                .with_shape(Dtype::F16, vec![m, self.out_dim]),
        )
    }

    /// **GGUF Q6_K HC up+mix 单核资格**（2026-12-23）：只接 Q6_K、k=256、
    /// `out_dim == 4h`、m≤8 的 HC 低秩 up；其它形状回落旧链。
    pub(crate) fn gguf_hc_up_mix_q6k_eligible(
        &self,
        m: usize,
        h: usize,
        k: usize,
        arms: &crate::env::GgufEnv,
    ) -> bool {
        self.gguf_ty == Some(GgmlTy::Q6K)
            && arms.mmq2
            && self.in_dim == k
            && self.out_dim == 4 * h
            && k == 256
            && h > 0
            && h.is_multiple_of(32)
            && (1..=8).contains(&m)
            && self.gguf_col_index.is_none()
            && self.out_dt.is_none()
            && self.quant_group.is_none()
    }

    /// **HC up(Q6_K)+mix+inject+xq 单核**（2026-12-23）。返回 `None` = 资格不符，
    /// 调用方回落旧链（不静默改语义）。
    pub(crate) fn forward_gguf_hc_up_mix_q6k(
        &self,
        low: &TensorOps,
        normed: &TensorOps,
        winj: &TensorOps,
        inj: &TensorOps,
        xq: &TensorOps,
        m: usize,
        h: usize,
        k: usize,
        arms: &crate::env::GgufEnv,
    ) -> Option<TensorOps> {
        if !self.gguf_hc_up_mix_q6k_eligible(m, h, k, arms) {
            return None;
        }
        let want_low = vec![m, k];
        let want_xn = vec![m, 4 * h];
        let want_winj = vec![4, 4 * h];
        let want_inj = vec![4, m];
        let want_xq = vec![m, h / 32 * 36];
        if low.dtype != Dtype::F16
            || normed.dtype != Dtype::F16
            || winj.dtype != Dtype::F16
            || inj.dtype != Dtype::F16
            || xq.dtype != Dtype::U8
            || low.shape() != want_low.as_slice()
            || normed.shape() != want_xn.as_slice()
            || winj.shape() != want_winj.as_slice()
            || inj.shape() != want_inj.as_slice()
            || xq.shape() != want_xq.as_slice()
        {
            return None;
        }
        Some(
            TensorOps::call(SemanticKernel::GgufHcUpMixQ6K)
                // 先 normed（其生产者写 normed_xq）再 low（down 读 normed_xq）：
                // 解释器按参数顺序求值，顺序反了会读未写 xq。
                .arg(normed)
                .arg(low)
                .arg(&self.w.decl())
                .arg(winj)
                .arg(inj)
                .arg(xq)
                .arg_i32(m as i32)
                .arg_i32(h as i32)
                .arg_i32(k as i32)
                .aux(&[m, h])
                .with_shape(Dtype::F16, vec![m, h]),
        )
    }

    /// **GGUF 块权重的行前缀打分**（`[spec] mtp_head_rows` 的 GGUF 臂；2026-12-14）。
    ///
    /// 只把 `out_dim` 换成 `rows_prefix`（行序 = token id 序 ⇒ 输出下标直接是真 id）；
    /// 权重块字节不切片、不改布局 —— 各臂（mmq2 / cublas 行窗 / mmvq）的 `n` 都是
    /// 标量参数，读少几行就是少读几行。
    ///
    /// `None` = 本层不是 GGUF 块权重（或前缀越界）⇒ **调用方必须响亮拒**，
    /// 不许静默回全表（那会让 `[spec] mtp_head_rows` 变成配置说谎）。
    pub(crate) fn gguf_rows_prefix(
        &self,
        xs: &TensorOps,
        rows_prefix: usize,
        arms: &crate::env::GgufEnv,
    ) -> Option<TensorOps> {
        let ty = self.gguf_ty?;
        if rows_prefix == 0 || rows_prefix > self.out_dim {
            return None;
        }
        Some(gguf_quant_gemm(
            &self.w,
            ty,
            xs,
            rows_prefix,
            self.in_dim,
            self.gguf_col_index.as_ref(),
            arms,
            None,
            None,
        ))
    }

    /// 用 [`Self::is_loaded`]；需要块型用 [`Self::gguf_ty`]。
    pub fn weight_decl(&self) -> TensorOps {
        self.w.decl()
    }

    /// 准备容器(`key` = 数据源槽键;`plan` = 量化计划构造期注入 ——
    /// 零数据零副作用,零突变面)。量化计划下按尺寸门控当场定形:
    /// marlin tile 约束(n%256==0 且 k%128==0,与装载源同源)不满足的
    /// 小线性保持 f16 直读 —— 装载源侧对同款判定输出反量化 `.weight`。
    pub fn new(key: &'static str, out_dim: usize, in_dim: usize, plan: QuantPlan) -> Linear {
        let mut lin = Linear {
            w: Weight::new(key, vec![out_dim, in_dim]),
            out_dim,
            in_dim,
            quant_group: None,
            qw: None,
            sc: None,
            zs: None,
            ws: None,
            ctmp: None,
            i8q: None,
            i8s: None,
            w8a8: false,
            a8_factor: None,
            nv_q: None,
            nv_sf: None,
            nv_gb: crate::module::ScalarSink::new(1.0),
            gguf_ty: None,
            gguf_col_index: None,
            tp_role: crate::plan::rules::rule_of(key),
            out_dt: None,
            g32_bank: None,
            g32_derive: false,
            fp8_s: None,
            g32_live: std::sync::atomic::AtomicBool::new(false),
            dense_decode_arm: dense_decode_arm_of(key),
            marlin_scale_silu: None,
        };
        let eligible = crate::formats::util::marlin_eligible(out_dim, in_dim);
        match plan {
            QuantPlan::Gguf(ty) => lin.shape_gguf(ty),
            QuantPlan::W4A16 if eligible => lin.quantize_g128(),
            QuantPlan::W4A16Awq if eligible => lin.quantize_awq32(),
            QuantPlan::W4A8Awq if eligible => lin.quantize_awq_a8(),
            QuantPlan::NvFp4 => lin.quantize_nvfp4(),
            // W8A16（per-row int8）:仅当形状满足 int8 核族（K 16 对齐、
            // out 32 对齐 ⇒ m>1 的 mt 核可覆盖）；否则保持 f16（源侧同谓词）。
            QuantPlan::I8W if crate::formats::util::i8w_eligible(out_dim, in_dim) => {
                lin.quantize_i8w()
            }
            QuantPlan::I8W8 if crate::formats::util::i8w_eligible(out_dim, in_dim) => {
                lin.quantize_i8w();
                lin.w8a8 = true; // 权重布局与 I8W 相同，只多一条大 m 的 int8 激活腿
            }
            // **装载期 W4 g32**（2026-12-14；只服务 MTP 稠密件）：
            // 形状不满足 g32 bank 时**保持 f16**（并响亮记一条），不静默半量化。
            QuantPlan::W4G32Derive if g32_derive_eligible(out_dim, in_dim) => lin.use_g32_derive(),
            QuantPlan::W4G32Derive => {
                owl_shared::log_warn!(
                    "load",
                    "W4G32Derive 形状 {out_dim}x{in_dim} 不满足 g32 bank 门（out%32、in%256、(in/32)%8）⇒ 保持 f16"
                );
            }
            QuantPlan::Fp8Block if crate::formats::util::fp8_block_eligible(out_dim, in_dim) => {
                lin.quantize_fp8_block()
            }
            QuantPlan::Fp8Block => {
                owl_shared::log_warn!(
                    "load",
                    "Fp8Block 形状 {out_dim}x{in_dim} 不满足 block-FP8 门（rows>0 且 cols%128==0）⇒ 保持 f16"
                );
            }
            _ => {}
        }
        lin
    }

    /// 权重�@ f16 直读态(**逐层旁路的合法性判据**):未量化且非 GGUF 块型
    /// ⇒ 槽里真的是 f16 位型。
    ///
    /// 为什么要有这个门:自研 GEMV 旁路(`weight_decl()` + `GemvDual`)
    /// 只吃 f16 位型 —— 量化档若误走旁路,核会把块字节当 f16 读(静默错值)。
    /// 旧世界量化档的 `b`/`a`(out 极小)因尺寸门控总落 f16 ⇒ 雷未爆;
    /// **GGUF 是第一个 b/a 也量化的档位**(`ssm_alpha`/`ssm_beta`)。
    pub fn is_f16_direct(&self) -> bool {
        self.quant_group.is_none()
            && self.gguf_ty.is_none()
            // W8A16 臂的 `w` 槽**不装载**（int8 才是真源）⇒ 绝不可走 f16 旁路
            && self.i8q.is_none()
            // 装载期 W4 g32 臂同理：`w` 槽不装载（g32 bank 才是真源）。
            // 少了这一条 ⇒ forward 的 f16 旁路读未装载的 `w` 槽（毒值落地）。
            && !self.g32_derive
            // block-FP8 的 `w` 是 F8E4M3（不是 f16 位型），也不能走 f16 旁路。
            && self.fp8_s.is_none()
    }

    /// 输出行数(= 本 rank 的 logits 宽度;词表切档 = `vocab / world`)
    pub fn out_dim(&self) -> usize {
        self.out_dim
    }

    /// **组批准入指纹**（2026-12-13 W24；`None` = 本层不能参与同输入组批）。
    ///
    /// 判据与**单发 `gguf_quant_gemm` 的 mmq2 臂逐条同源**（大权重档 m≥2、
    /// 其余 m≥4；型/形状门），外加三条组批专属排除：
    /// * `gguf_col_index`（`ssm_out` 的 tiled 列序门是逐层的，激活量化核不同）；
    /// * `out_dt`（DFlash2 的 `×1/64 → 铸 → ×64` 成对缩放不可跨层共享）；
    /// * `quant_group`（W4A16 臂与 GGUF 互斥，但显式列出以防将来旁路）。
    ///
    /// 返回 `(ggml 型, out_dim, in_dim)` —— 三件必须组内全等（核把 n/k 当均匀量）。
    pub(crate) fn gguf_group_shape(&self, m: usize) -> Option<(GgmlTy, usize, usize)> {
        if m == 0 {
            return None;
        }
        let ty = self.gguf_ty?;
        if self.gguf_col_index.is_some() || self.out_dt.is_some() || self.quant_group.is_some() {
            return None;
        }
        let (n, k) = (self.out_dim, self.in_dim);
        let big = n.saturating_mul(k) >= GGUF_MMQ2_BIG_ELEMS;
        let ready = if big && m >= 2 {
            owl_kernels::family::gguf::mmq2_ok_any_m(ty, m, n, k)
        } else {
            owl_kernels::family::gguf::mmq2_ok(ty, m, n, k)
        };
        // 与单发档同一道 m 门槛（大权重档降到 2，其余 4）
        let floor = GGUF_MMQ2_MIN_M.min(if ready && big { 2 } else { GGUF_MMQ2_MIN_M });
        if m < floor || !ready {
            return None;
        }
        Some((ty, n, k))
    }

    /// 本层是否走 **marlin 量化臂**（`quant_group` 在场 = 构造期真的定形为
    /// W4A16/W4A16Awq/W4A8 之一；几何不 eligible 的会静默退 f16 直读）。
    ///
    /// 消费者:组合层在**装载期**判“合并臂是否真生效”（如 Qwen4 QSA 的
    /// q|k|v 合并 —— f16 档不要合并键，源侧不供给）。
    pub fn is_quantized(&self) -> bool {
        self.quant_group.is_some()
    }

    /// 本层的 TP 规则(**只读**;判据/门用 —— 决策仍只在构造期做一次)
    pub fn tp_rule(&self) -> crate::plan::rules::WeightRule {
        self.tp_role
    }

    /// **TP 规则覆盖**(2026-10-19;唯一消费者 = lm_head 的**词表切**)
    ///
    /// 默认规则来自键表([`crate::plan::rules::rule_of`];`lm_head` = `Replicate`)。
    /// 词表切要 `UniformCol`(切 out 维 = 词表行)。**层不猜**:调用方
    /// ([`crate::layers::embedding::Embedding::new_untied_head`])按
    /// "分片行数 < 全量行数"这一个判据决定 —— 单源 = `ModelSpec::head_vocab`。
    pub fn with_tp_rule(mut self, rule: crate::plan::rules::WeightRule) -> Self {
        self.tp_role = rule;
        self
    }

    /// **输出 dtype 钉定**(唯一消费者 = DFlash2 草稿的 GGUF 块型臂;
    /// 见字段 `out_dt` 的判据)。同 dtype 直通 ⇒ 挂上零成本。
    pub fn with_out_dtype(mut self, dt: Dtype) -> Self {
        self.out_dt = Some(dt);
        self
    }

    /// 取出权重槽(单权重基本函数 `load_weight` 的入口;消费层容器)
    pub fn into_weight(self) -> Weight {
        self.w
    }

    /// **挂内维列序表**(GGUF `ssm_out` 的 v-head 反重排;设计 §11.4 落点 A2)。
    ///
    /// 两条不变式(**响亮**,不静默):
    /// 1. 只在 **GGUF 量化臂**下合法 —— f16 直读臂没有激活量化这一步,
    ///    表会被静默忽略 ⇒ 那种场景必须由**源侧装载期**把列序扭回来
    ///    (native 件的列置换,`GgufSource::read_elements`);
    /// 2. 表长必须 = `in_dim / 32`(与激活量化核的块数同口径;不等 = 静默错值)。
    pub fn set_gguf_col_index(&mut self, t: Weight) {
        assert!(
            self.gguf_ty.is_some(),
            "Linear::set_gguf_col_index: 本层不是 GGUF 量化臂(gguf_ty = None)—— \
             f16 臂没有激活量化,列序表会被静默忽略(native 件请走源侧装载期列置换)"
        );
        let want = self.in_dim / 32;
        let got = t.shape().first().copied().unwrap_or(0);
        assert_eq!(
            got, want,
            "Linear::set_gguf_col_index: 表长 {got} ≠ in_dim/32 = {want}(与激活量化核的块数不同口径)"
        );
        self.gguf_col_index = Some(t);
    }

    /// **GGUF 块型定形**(2026-10-19;构造期私有):权重槽 = 原始块字节
    /// (`U8`、形状 `[out, 块行字节]`),不转不复排 —— 块布局 = 内核读序。
    ///
    /// 形态门:最内维必须被块元素数整除(不满足 = 块布局无定义 ⇒ **响亮拒**);
    /// 未移植型由 `entry_for` 在 forward 期拒(此处只管槽形态 —— 声明面不该
    /// 因“内核还没写”而无法构造,否则装载测试也跑不了)。
    fn shape_gguf(&mut self, ty: crate::formats::gguf::GgmlTy) {
        let (be, bb) = ty.block();
        assert!(
            self.in_dim.is_multiple_of(be),
            "GGUF {}: 最内维 {} 不是块大小 {} 的整数倍(块布局无定义)",
            ty.name(),
            self.in_dim,
            be
        );
        let row_bytes = self.in_dim / be * bb;
        // **零拷贝直读**:同名键、同形状(行主序),只是行宽单位从元素变成字节
        self.w = Weight::new_typed(self.w.key(), vec![self.out_dim, row_bytes], Dtype::U8);
        self.gguf_ty = Some(ty);
    }

    /// W4A16 定形(E3;REQ-PRE-01,构造期私有):forward 换 marlin GEMM
    /// (foreign 通道),装载换三件套(qweight marlin-packed i32 / scales
    /// f16 / workspace 零初始化)。
    /// **NVFP4 块缩放臂**(2026-10-28):声明两个 u8 槽 —— `q`(e2m1 数据)
    /// 与 `sf`(e4m3/16 块缩放,CUTLASS 交错布局);`gb` 由装载期打包时回填。
    ///
    /// 形态学门(不满足就不建臂 ⇒ 该层回落 f16 直读,响亮而非静默):
    /// - `in % 16 == 0`(每 16 个 k 一个缩放)
    /// - `out % 128 == 0`(SF 行按 128 pad;`out % 8 == 0` 是 epilogue 向量化前提)
    fn quantize_nvfp4(&mut self) {
        if !self.in_dim.is_multiple_of(16) || !self.out_dim.is_multiple_of(128) {
            // **不静默**:回落到 f16 是这个档位允许的(小头/异形层),但“哪些层没走`
            // fp4”必须可查 —— 否则“算得慢/显存没降”只能靠反推。首次一条 info
            // (说明总体事实),逐层 debug(排查时开 level=debug 看全量)。
            static FALLBACK_LOGGED: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !FALLBACK_LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                owl_shared::log_info!(
                    "boot",
                    "NVFP4: 形状不达标的 Linear 回落 f16(in%16 / out%128;例 {} {}x{};\
                     逐层名单开 --log-level debug)",
                    self.w.key(),
                    self.out_dim,
                    self.in_dim
                );
            }
            owl_shared::log_debug!(
                "boot",
                "NVFP4 回落 f16:{} {}x{}(in%16={} out%128={})",
                self.w.key(),
                self.out_dim,
                self.in_dim,
                self.in_dim % 16,
                self.out_dim % 128
            );
            return;
        }
        let key: &'static str = self.w.key();
        // 数据槽:每字节两个 e2m1(k 偶数在低 nibble)
        self.nv_q = Some(Weight::new_typed(
            key,
            vec![self.out_dim, self.in_dim / 2],
            Dtype::U8,
        ));
        // 缩放槽:`out*in/16` 字节(out 已 128 对齐 ⇒ 与 cosize 同口径)
        self.nv_sf = Some(Weight::new_typed(
            key,
            vec![self.out_dim * self.in_dim / 16],
            Dtype::U8,
        ));
    }

    /// 本层当前的权重全局缩放(发射面读)
    fn nvfp4_gb(&self) -> f32 {
        self.nv_gb.load()
    }

    fn quantize_g128(&mut self) {
        // 构造期前置(**响亮**,release 也拦 —— 2026-10-17 审查 §五轮-C2):
        // 唯一调用点(`new` 的 match)已用同一谓词门控,这里是私有函数自己的
        // 不变式;原先 `debug_assert` ⇒ release 静默放行(将来新增调用点漏门 =
        // 按非法形态建 plan)。
        assert!(
            crate::formats::util::marlin_eligible(self.out_dim, self.in_dim),
            "g128: marlin 形态不满足(out {}, in {}),构造点漏了 eligible 门",
            self.out_dim,
            self.in_dim
        );
        let g = 128usize;
        let n_pack = marlin_n_pack(self.out_dim); // 直通(eligible 保证 n%256==0)
        let key: &'static str = self.w.key();
        self.qw = Some(Weight::new_typed_u32(
            key,
            vec![self.in_dim / 16, n_pack * 16 / 8],
        ));
        self.sc = Some(Weight::new_typed_scales(key, vec![self.in_dim / g, n_pack]));
        self.ws = Some(Weight::new_typed_u32(
            key,
            vec![crate::ops::marlin_ws_elems(n_pack)],
        ));
        // c_tmp 独立小块(use_fp32_reduce=false 不触碰,但槽位契约要求
        // 独立指针 —— 不可与 ws alias)
        self.ctmp = Some(Weight::new_typed_u32(key, vec![1]));
        self.quant_group = Some(g);
    }

    /// AWQ g32-asym 定形(2026-10-01;构造期私有):与 g128 同 B 打包,
    /// 增 zeros 槽(pack_marlin_z 产物 [in/g, out/8] U32),GEMM 换
    /// kU4(has_zp)内核;组大小 32(group_blocks = 32/16 = 2 幂次合法)。
    /// **W8A16 定形**:`i8q` I8 [out,in] + `i8s` F32 [out]（per-row 对称）。
    /// 键 = `{w.key}.i8q/.i8s`（装载源按同款派生键供给）。
    ///
    /// **不再声明 f16 `w` 槽**（2026-12-04,MT 核落地后）——大 m 由
    /// `GemmI8wA16TcMt*` 直接吃 int8 权重，f16 备份的 0.75GB 随之取消。
    fn quantize_i8w(&mut self) {
        assert!(
            crate::formats::util::i8w_eligible(self.out_dim, self.in_dim),
            "W8A16: 形状不满足 int8 核族(out {}, in {}),构造点漏了 eligible 门",
            self.out_dim,
            self.in_dim
        );
        // 线键由 `layout_as("{base}.i8q"/".i8s")` 显式给出（与头同款）；
        // 这里的局部名只作槽标识（TP 规则仍走 `self.w.key()`）。
        self.i8q = Some(Weight::new_typed(
            "i8q",
            vec![self.out_dim, self.in_dim],
            Dtype::I8,
        ));
        self.i8s = Some(Weight::new_typed("i8s", vec![self.out_dim], Dtype::F32));
    }

    /// **装载期 W4 g32 定形**（2026-12-14）：只建 g32 bank 三槽（**不**建 marlin
    /// 四件套 —— 源是全精度，没有 ct packed 可重排），decode 分派钉 `GemvKsplit`
    /// （m=1 走 GEMV、2..8 走 split-K GEMM，两者都吃同一个 bank）。
    ///
    /// 键面 = 源权重键本身（`{base}`）：三槽由 `layout_as_w4g32_from_f16` 一次声明
    /// 三件（装载期 host 量化），不再有 `.packed_raw` 那种"源侧同名键"。
    fn use_g32_derive(&mut self) {
        assert!(
            g32_derive_eligible(self.out_dim, self.in_dim),
            "W4G32Derive: 形状不满足 g32 bank 门（out {}, in {}），构造点漏了 eligible 门",
            self.out_dim,
            self.in_dim
        );
        self.g32_bank = Some(G32Bank::new(self.w.key(), self.out_dim, self.in_dim));
        // 派生档没有 marlin 备用 bank ⇒ 只能全 m 走 g32（= `AllM` 语义）
        self.dense_decode_arm = DenseDecodeArm::AllM;
        self.g32_derive = true;
    }

    fn quantize_awq32(&mut self) {
        // 构造期前置(**响亮**,release 也拦 —— 2026-10-17 审查 §五轮-C2):
        // 唯一调用点(`new` 的 match)已用同一谓词门控,这里是私有函数自己的
        // 不变式;原先 `debug_assert` ⇒ release 静默放行(将来新增调用点漏门 =
        // 按非法形态建 plan)。
        assert!(
            crate::formats::util::marlin_eligible(self.out_dim, self.in_dim),
            "awq-g32: marlin 形态不满足(out {}, in {}),构造点漏了 eligible 门",
            self.out_dim,
            self.in_dim
        );
        let g = 32usize;
        let n_pack = marlin_n_pack(self.out_dim);
        let key: &'static str = self.w.key();
        self.qw = Some(Weight::new_typed_u32(
            key,
            vec![self.in_dim / 16, n_pack * 16 / 8],
        ));
        self.sc = Some(Weight::new_typed_scales(key, vec![self.in_dim / g, n_pack]));
        // zeros:pack_marlin_z 产出 (groups, n/8) i32 —— 与 scales 同组轴
        self.zs = Some(Weight::new_typed_u32(
            key,
            vec![self.in_dim / g, n_pack / 8],
        ));
        self.ws = Some(Weight::new_typed_u32(
            key,
            vec![crate::ops::marlin_ws_elems(n_pack)],
        ));
        self.ctmp = Some(Weight::new_typed_u32(key, vec![1]));
        self.quant_group = Some(g);
        // dense 小矩阵额外留一份 **g32 bank**（行主序原样，自研 W4A16 核直吃）；
        // 白名单外零变化（marlin 四件套照旧）
        if g32_bank_eligible(key, self.out_dim, self.in_dim) {
            self.g32_bank = Some(G32Bank::new(key, self.out_dim, self.in_dim));
        }
    }

    /// **block-FP8 稠密定形**（2026-12-19；构造期私有）：主槽 `w` 仍按
    /// `[out_dim, in_dim]`（layout 期钉成 F8E4M3），另加 `fp8_s` F32 块缩放
    /// `[ceil(out/128), in/128]`。`w` 的 dtype 在 **layout 期**才写入（本函数
    /// 只挂槽；`Weight::layout_as_fp8_block` 统一写 dtype/slot 名）。
    fn quantize_fp8_block(&mut self) {
        assert!(
            crate::formats::util::fp8_block_eligible(self.out_dim, self.in_dim),
            "block-FP8: 形状不满足门(out {}, in {}),构造点漏了 eligible 门",
            self.out_dim,
            self.in_dim
        );
        let key: &'static str = self.w.key();
        self.fp8_s = Some(Weight::new_typed(
            key,
            vec![self.out_dim.div_ceil(128), self.in_dim / 128],
            Dtype::F32,
        ));
    }

    /// **W4A8 × AWQ 定形**(S2;构造期私有):与 `quantize_awq32` **同尺寸**
    /// (B/scales/zp 都在同一套 tile 尺寸下换布局 —— 字节数不变),另加
    /// `a8_factor` f32[1]。
    ///
    /// 容量说明:`a_scales`(per-token 尺度)**不在这里** —— 它是**每轮
    /// 按调用形状**的瞬态(`TensorOps::zeros(F32, [m,1])`,引擎按形状分配),
    /// 故层里零容量常量、零预留(装 8192 行也只是一次 32KB memset)。
    fn quantize_awq_a8(&mut self) {
        // 构造期前置(**响亮**,release 也拦 —— 2026-10-17 审查 §五轮-C2):
        // 唯一调用点(`new` 的 match)已用同一谓词门控,这里是私有函数自己的
        // 不变式;原先 `debug_assert` ⇒ release 静默放行(将来新增调用点漏门 =
        // 按非法形态建 plan)。
        assert!(
            crate::formats::util::marlin_eligible(self.out_dim, self.in_dim),
            "w4a8: marlin 形态不满足(out {}, in {}),构造点漏了 eligible 门",
            self.out_dim,
            self.in_dim
        );
        let g = 32usize;
        let n_pack = marlin_n_pack(self.out_dim);
        let key: &'static str = self.w.key();
        self.qw = Some(Weight::new_typed_u32(
            key,
            vec![self.in_dim / 16, n_pack * 16 / 8],
        ));
        // scales_a8 线 dtype = F16 槽(int16 归一位型;与 a16 同尺寸)
        self.sc = Some(Weight::new_typed_scales(key, vec![self.in_dim / g, n_pack]));
        self.zs = Some(Weight::new_typed_u32(
            key,
            vec![self.in_dim / g, n_pack / 8],
        ));
        self.ws = Some(Weight::new_typed_u32(
            key,
            vec![crate::ops::marlin_ws_elems(n_pack)],
        ));
        self.ctmp = Some(Weight::new_typed_u32(key, vec![1]));
        // 全局因子(装载器填;核侧设备标量块)
        self.a8_factor = Some(Weight::new_typed(key, vec![1], Dtype::F32));
        self.quant_group = Some(g);
    }
}

impl Module for Linear {
    /// f16 臂:y = x @ W^T([.., in] → [.., out];W 原生 [out, in],nt 直读;
    /// 未装载 → 毒值声明)。
    /// W4A16 臂(E3):foreign GEMM_W4A16(6 Block + 4 sz;out 槽 2 ——
    /// sig 逃生舱 O 槽表达),ws 同块双槽(ws + c_tmp,use_fp32_reduce=false
    /// 不触碰 c_tmp)。
    /// AWQ 臂(2026-10-01):同构但换 GEMM_W4A16_AWQ(7 Block = scales 后
    /// 插 zeros 槽;kU4 has_zp 内核,组大小 32)。
    fn forward(&self, xs: &TensorOps, ctx: &ForwardCtx) -> TensorOps {
        let _ = ctx; // 层**不读 ctx 的 TP 面**(S4 ③':决策在解释器)
                     // **输出 dtype 钉定 + GGUF 动态范围护栏**(仅显式声明者)
                     //
                     // GGUF 块型 GEMM 的输出核写 `half*`(F16 上限 65504),而 BF16 执行域
                     // (DFlash2 草稿)的层输出实测可达 ~6e4 ⇒ 直接落 F16 会饱和成 inf。
                     // 成对移位:`x·2⁻⁶ →(GEMM)→ f16→bf16 → ·2⁶`。2 的幂在 f16/bf16 上
                     // **精确**,相对精度仍由 F16 尾数决定 ⇒ 与"BF16 输出 GEMM"等价。
                     // `2⁶` = 64× 上限余量(1.7e7 以下不饱和);F16 次正规临界 6e-8·2⁶
                     // 远低于 bf16 自身粒度 ⇒ 无可见损失。
        const GEMM_SCALE: f32 = 64.0;
        let (xs, out_dt) = match self.out_dt {
            Some(dt) if self.gguf_ty.is_some() && dt != Dtype::F16 => {
                (crate::layers::scale16(xs, 1.0 / GEMM_SCALE), Some(dt))
            }
            other => (xs.clone(), other),
        };
        // 小 n 判据的阈值走**配置**(`[kernel] gguf_mmvq_l2_mib`;ctx 里带)
        let y = self.forward_inner_cached(&xs, &ctx.env.gguf, Some(ctx));
        let y = match out_dt {
            Some(dt) if self.gguf_ty.is_some() => {
                let b = crate::layers::cast_16(&y, dt);
                crate::layers::scale16(&b, GEMM_SCALE)
            }
            Some(dt) if y.dtype() != dt => crate::layers::cast_16(&y, dt),
            _ => y,
        };
        // ★ **S4 ③':TP 只给标记** —— 构造期已由规则表算好([`Self::tp_role`]),
        //   这里**纯透传**到图节点;解释器在求值尾部按标记统一追加 allreduce。
        //   (用户裁决 2026-10-17:感知下沉到解释器层,原子 layer 只留标记。)
        y.with_tp_role(self.tp_role)
    }
}

impl Linear {
    /// 给 HC down 挂隔离版 Marlin scale_silu epilogue。
    pub(crate) fn set_marlin_scale_silu(&mut self, scale: f32) {
        self.marlin_scale_silu = Some(scale);
    }

    /// 本层该次调用是否由 Marlin epilogue 完成 scale_silu：
    /// 仅 AWQ Marlin 臂（zs 在场）。
    ///
    /// 2026-12-12：旧实现还要排除「m=1 的 g32 GEMV 档」（那条臂的 silu 折在
    /// GEMV epilogue 里）。GEMV 档已按「一个权重一个核」删掉 ⇒ HC down 现在
    /// **任何 m 都走 marlin** ⇒ epilogue 恒适用（`_t` 保留形参供调用方口径）。
    pub(crate) fn marlin_scale_silu_applies(&self, t: usize) -> bool {
        (self.marlin_scale_silu.is_some() && self.quant_group.is_some() && self.zs.is_some())
            || (self.marlin_scale_silu.is_some()
                && matches!(self.gguf_ty, Some(GgmlTy::Q8_0))
                && self.gguf_col_index.is_none()
                && t < GGUF_TILE_MIN_M)
    }

    /// ctx 无关前向(Embedding::lm_head_matmul 复用;臂集由调用方显式传入)。
    /// **不参与激活量化复用**（无 ctx）—— 生产 `Linear::forward` 走
    /// [`Self::forward_inner_cached`]。
    pub(crate) fn forward_inner(&self, xs: &TensorOps, arms: &crate::env::GgufEnv) -> TensorOps {
        self.forward_inner_cached(xs, arms, None)
    }

    /// 同上 + **GGUF 激活量化复用宿主**（`Some(ctx)` ⇒ 命中缓存时省一发
    /// `owl_gguf_quant_act_f16`；见 `ForwardCtx::gguf_q8` 字段注）。
    pub(crate) fn forward_inner_cached(
        &self,
        xs: &TensorOps,
        arms: &crate::env::GgufEnv,
        act_ctx: Option<&crate::module::ForwardCtx<'_>>,
    ) -> TensorOps {
        // ---- **block-FP8 稠密臂**（2026-12-19；Qwen4 AWQ 长上下文修复）----
        //
        // 权重 = dense 线性正规 FP8 码（Fp8BlockPack）+ 128×128 `scale_inv`；
        // dense 专用线性核族：m==1 走 gemv_f8w_lin_f16，m2..8 走 smallm
        //（按形状分档），m>8/prefill 走 gemm_f8w_lin_a16_tc_mt_*。
        if let Some(s) = &self.fp8_s {
            let sh = xs.shape();
            let out_dt = xs.dtype;
            let bad = |detail: String| {
                TensorOps::poisoned(out_dt, vec![sh.first().copied().unwrap_or(0), self.out_dim], detail)
            };
            if sh.len() != 2 || sh[1] != self.in_dim {
                return bad(format!(
                    "block-FP8 Linear: 激活 {:?} ≠ [m,{}]",
                    sh, self.in_dim
                ));
            }
            let m = sh[0];
            if m == 0 {
                return bad("block-FP8 Linear: m 必须 >= 1".into());
            }
            if !matches!(out_dt, Dtype::F16 | Dtype::BF16) {
                return bad(format!(
                    "block-FP8 Linear: 激活只接 F16/BF16，得到 {out_dt:?}"
                ));
            }
            let nkb = self.in_dim / 128;
            let w = self.w.decl();
            let scale = s.decl();
            if m == 1 && out_dt == Dtype::F16 {
                let qsplit = owl_kernels::driver::elems::gemv_f8w_qsplit(self.in_dim);
                return TensorOps::call(SemanticKernel::GemvF8wLinF16)
                    .arg(&w)
                    .arg(&scale)
                    .arg(xs)
                    .arg_i32(self.out_dim as i32)
                    .arg_i32(self.in_dim as i32)
                    .arg_i32(m as i32)
                    .arg_i32(nkb as i32)
                    .arg_i32(qsplit as i32)
                    .aux(&[self.out_dim, self.in_dim, m])
                    .with_shape(out_dt, vec![m, self.out_dim]);
            }
            // **小 m（2..=8）改走按行铺开的 GEMV-multi**（2026-12-19 性能修复）：
            // MT GEMM 在该档 grid=(rows/128, 1)（[256,8192] 仅 2 CTA）→ 16 行/CTA
            // 利用率 ~5%，330 个稠密矩阵 ~40ms/轮；GEMV-multi grid=rows/4 且权重只读
            // 一遍。m>8（prefill）仍走 MT GEMM（tile 利用率足够）。
            if (2..=8).contains(&m) && out_dt == Dtype::F16 && self.in_dim % 256 == 0 {
                return TensorOps::call(SemanticKernel::GemmF8wA16TcSmallmF16)
                    .arg(&w)
                    .arg(&scale)
                    .arg(xs)
                    .arg_i32(self.out_dim as i32)
                    .arg_i32(self.in_dim as i32)
                    .arg_i32(m as i32)
                    .arg_i32(nkb as i32)
                    .aux(&[self.out_dim, self.in_dim, m])
                    .with_shape(out_dt, vec![m, self.out_dim]);
            }
            if (2..=8).contains(&m) && out_dt == Dtype::F16 {
                return TensorOps::call(SemanticKernel::GemvF8wF16Multi)
                    .arg(&w)
                    .arg(&scale)
                    .arg(xs)
                    .arg_i32(self.out_dim as i32)
                    .arg_i32(self.in_dim as i32)
                    .arg_i32(m as i32)
                    .arg_i32(nkb as i32)
                    .aux(&[self.out_dim, self.in_dim, m])
                    .with_shape(out_dt, vec![m, self.out_dim]);
            }
            let kern = match out_dt {
                Dtype::F16 => SemanticKernel::GemmF8wLinA16TcMtF16,
                Dtype::BF16 => SemanticKernel::GemmF8wLinA16TcMtBf16,
                other => unreachable!("block-FP8 激活 dtype 已校验，得 {other:?}"),
            };
            return TensorOps::call(kern)
                .arg(&w)
                .arg(&scale)
                .arg(xs)
                .arg_i32(self.out_dim as i32)
                .arg_i32(self.in_dim as i32)
                .arg_i32(m as i32)
                .arg_i32(nkb as i32)
                .aux(&[self.out_dim, self.in_dim, m])
                .with_shape(out_dt, vec![m, self.out_dim]);
        }
        // ---- **dense g32 bank 臂**（2026-12-08；与 v2 专家核同 tile body）----
        //
        // 形状律：A 必须是 2 维 `[m, in]`（HC 低秩件的调用形状）。m 任意
        // （核内按 8 行分块循环）；激活必须 F16（核写 half*）。
        // **decode 分派**（2026-12-10）：g32 生效且本档该用 g32 时才走；
        // 否则落回下面的 marlin 臂（双 bank 档的 m>8 = prefill/verify 大块）。
        let m_any: usize = xs.shape()[..xs.shape().len().saturating_sub(1)]
            .iter()
            .product::<usize>()
            .max(1);
        // **激活面事实进判据**（2026-12-14 评审）：g32 核只吃 2 维 F16 激活。
        // 旧实现把它放在核选择**之后**当毒化门 ⇒ BF16 草稿域 / 3 维激活会
        // **整层毒化**，而不是回落下面本来就在场的 marlin 臂。
        let g32_act_ok = xs.dtype() == Dtype::F16 && xs.shape().len() == 2;
        let use_g32 = g32_act_ok
            && self.g32_live.load(std::sync::atomic::Ordering::Relaxed)
            && match self.dense_decode_arm {
                DenseDecodeArm::AllM => true,
                DenseDecodeArm::Gemm8 => m_any <= 8,
                DenseDecodeArm::None => false,
            };
        if use_g32 {
            let g = self
                .g32_bank
                .as_ref()
                .expect("g32_live=true 但 g32_bank 不在（构造/装载面失守）");
            let sh = xs.shape();
            if sh.len() != 2 {
                return TensorOps::poisoned(
                    Dtype::F16,
                    vec![self.out_dim],
                    format!("g32 dense GEMM: 激活形状必须 2 维 [m, in]，实得 {sh:?}"),
                );
            }
            if xs.dtype != Dtype::F16 {
                return TensorOps::poisoned(
                    Dtype::F16,
                    vec![sh[0], self.out_dim],
                    format!(
                        "g32 dense GEMM: 激活 dtype 只支持 F16（核写 half*），实得 {:?}",
                        xs.dtype
                    ),
                );
            }
            let m = sh[0];
            let groups = self.in_dim / 32;
            // **一个权重一个核**（2026-12-12）：这里不再有 m=1 的 GEMV 快路，
            // 也不再按 m 切 split-K —— 两者都会让「同一位置的 k 累加序」随 m 变，
            // 而投机 verify 的提交 token 取自不同 m 的前向 ⇒ 同 prompt 漂。
            return TensorOps::call(SemanticKernel::DenseGemmW4a16G32F16)
                .arg(xs)
                .arg(&g.q.decl())
                .arg(&g.s.decl())
                .arg(&g.z.decl())
                .arg_i32(m as i32)
                .arg_i32(self.out_dim as i32)
                .arg_i32(self.in_dim as i32)
                .arg_i32(groups as i32)
                .aux(&[m, self.out_dim, self.in_dim, groups])
                .with_shape(Dtype::F16, vec![m, self.out_dim]);
        }
        // ---- **W8A16 臂**(per-row int8 权重;f16 激活)----
        //
        // 核选择与 int8 头同一套（driver 资格门是唯一判据）。
        if let (Some(q), Some(s)) = (&self.i8q, &self.i8s) {
            // **三档（2026-12-04 MT 核落地）**：
            //   m == 1                ⇒ `GemvI8w{...}`（单 token GEMV）
            //   2 <= m <= 16          ⇒ `GemmI8wA16Tc{...}`（M=16 单块）
            //   m > 16                ⇒ `GemmI8wA16TcMt{...}`（BM=64，权重 tile
            //                            服务 64 行 token ⇒ 权重读量 m/64 遍）
            // 三档**同一套算术**（int8 权重在 shared、寄存器里展开成 f16/bf16、
            // 激活不量化）⇒ 与旧 f16 备份等价，剩的只有 int8 权的舍入差。
            let sh = xs.shape();
            let m: usize = sh[..sh.len().saturating_sub(1)]
                .iter()
                .product::<usize>()
                .max(1);
            let a16tc =
                owl_kernels::driver::elems::gemm_i8w_a16_tc_eligible(self.out_dim, self.in_dim, m);
            let tc32 = a16tc
                && owl_kernels::driver::elems::gemm_i8w_a16_tc32_eligible(
                    self.out_dim,
                    self.in_dim,
                    m,
                );
            let tc_mt = !a16tc
                && owl_kernels::driver::elems::gemm_i8w_a16_tc_mt_eligible(
                    self.out_dim,
                    self.in_dim,
                    m,
                );
            // ---- **W8A8 腿**（m > 16；int8 激活 × int8 权重）----
            //
            // int8 张量核在 sm89 上是 f16 的 **2×** 峰值（单算子台实测
            // m=1024：182 vs 80 TFLOPS）。代价是两发激活量化（per-token
            // 对称，~10 µs/层）—— 在 prefill 的 m 上完全摊得开。
            // **m ≤ 16 不走这条**：decode 的 m=1 量化开销摊不回来。
            if self.w8a8
                && m > 16
                && owl_kernels::driver::elems::gemm_i8w_a8_tc_mt_eligible(
                    self.out_dim,
                    self.in_dim,
                    m,
                )
            {
                let (ks, kq, kg) = match xs.dtype {
                    Dtype::BF16 => (
                        SemanticKernel::QuantI8ActScaleBf16,
                        SemanticKernel::QuantI8ActQBf16,
                        SemanticKernel::GemmI8wA8TcMtBf16,
                    ),
                    Dtype::F16 => (
                        SemanticKernel::QuantI8ActScaleF16,
                        SemanticKernel::QuantI8ActQF16,
                        SemanticKernel::GemmI8wA8TcMtF16,
                    ),
                    other => {
                        return TensorOps::poisoned(
                            Dtype::F16,
                            vec![m, self.out_dim],
                            format!("W8A8 Linear: 激活 dtype 只可能是 f16/bf16,实得 {other:?}"),
                        );
                    }
                };
                let sx = TensorOps::call(ks)
                    .arg(xs)
                    .arg_i32(m as i32)
                    .arg_i32(self.in_dim as i32)
                    .aux(&[m, self.in_dim])
                    .with_shape(Dtype::F32, vec![m]);
                let qx = TensorOps::call(kq)
                    .arg(xs)
                    .arg(&sx)
                    .arg_i32(m as i32)
                    .arg_i32(self.in_dim as i32)
                    .aux(&[m, self.in_dim])
                    .with_shape(Dtype::I8, vec![m, self.in_dim]);
                return TensorOps::call(kg)
                    .arg(&q.decl())
                    .arg(&s.decl())
                    .arg(&qx)
                    .arg(&sx)
                    .arg_i32(self.out_dim as i32)
                    .arg_i32(self.in_dim as i32)
                    .arg_i32(m as i32)
                    .aux(&[self.out_dim, self.in_dim, m])
                    .with_shape(xs.dtype, vec![m, self.out_dim]);
            }
            let kern = match (xs.dtype, a16tc, tc32, tc_mt) {
                (Dtype::BF16, true, _, _) => SemanticKernel::GemmI8wA16TcBf16,
                (Dtype::F16, true, true, _) => SemanticKernel::GemmI8wA16Tc32F16,
                (Dtype::F16, true, false, _) => SemanticKernel::GemmI8wA16TcF16,
                (Dtype::BF16, false, _, true) => SemanticKernel::GemmI8wA16TcMtBf16,
                (Dtype::F16, false, _, true) => SemanticKernel::GemmI8wA16TcMtF16,
                (Dtype::BF16, false, _, false) => SemanticKernel::GemvI8wBf16,
                (Dtype::F16, false, _, false) => SemanticKernel::GemvI8wF16,
                (other, _, _, _) => {
                    return TensorOps::poisoned(
                        Dtype::F16,
                        vec![m, self.out_dim],
                        format!("W8A16 Linear: 激活 dtype 只可能是 f16/bf16,实得 {other:?}"),
                    );
                }
            };
            let gemv_mt = !a16tc
                && !tc_mt
                && owl_kernels::driver::elems::gemv_i8w_needs_tokens(self.out_dim, self.in_dim, m);
            let call = TensorOps::call(kern)
                .arg(&q.decl())
                .arg(&s.decl())
                .arg(xs)
                .arg_i32(self.out_dim as i32)
                .arg_i32(self.in_dim as i32);
            let call = if gemv_mt || a16tc || tc_mt {
                call.arg_i32(m as i32)
            } else {
                call
            };
            return call
                .aux(&[self.out_dim, self.in_dim, m])
                .with_shape(xs.dtype, vec![m, self.out_dim]);
        }
        // ---- **NVFP4 臂**(2026-10-28):设备侧激活量化 + CUTLASS 块缩放 GEMM ----
        //
        // 一次 `NvFp4Gemm` 里做完:激活 e2m1+e4m3/16 量化 → 设备侧算
        // `alpha = g·gb` → 块缩放 MMA。`aq/asf/dg` 是**本轮瞬态**(`uninit` ⇒
        // 零 memset 节点;`dg` 由家族内核自己清,之后又当 `alpha_ptr` 用)。
        //
        // **可捕获**(2026-10-28):整条链零 host 工作 —— `gb` 作为 kernel 标量参数
        // 烘进图(装载期常量),激活全局缩放与 alpha 全在设备算。
        //
        // **`asf` 按 128 行 pad 口径**（实测:`sfa_bytes = ceil(M/128)·128 · K/16`）——
        // 激活侧的 SF 布局是**按 128 行块**排的(M=1 也要一整个块 128·K/16),
        // 与权重侧不同(`sfb_bytes = N·K/16`,不含 M)。旧注释本来就对;
        // 2026-10-28 review 一度把它改成 `m·in/16`,起机当场被家族账长门抓住
        // （`asf ≥ 20480 实得 160`）—— 反证正确的口径就是这个 pad。
        if let (Some(qw), Some(sf)) = (&self.nv_q, &self.nv_sf) {
            if xs.shape().is_empty() {
                return TensorOps::poisoned(
                    Dtype::F16,
                    vec![self.out_dim],
                    "NVFP4 GEMM: xs 形状为空(需 [.., in])",
                );
            }
            let m: usize = xs.shape()[..xs.shape().len() - 1].iter().product();
            let padded_m = m.div_ceil(128).max(1) * 128;
            let aq = TensorOps::uninit(Dtype::U8, vec![m, self.in_dim / 2]);
            let asf = TensorOps::uninit(Dtype::U8, vec![padded_m * self.in_dim / 16]);
            let dg = TensorOps::uninit(Dtype::F32, vec![2]);
            // 槽序见 `ops::nvfp4::PARAMS`(O 槽由装配器按声明位插入)
            return TensorOps::call(SemanticKernel::NvFp4Gemm)
                .arg(xs)
                .arg(&qw.decl())
                .arg(&sf.decl())
                .arg(&aq)
                .arg(&asf)
                .arg(&dg)
                .arg_usize(m)
                .arg_usize(self.in_dim)
                .arg_usize(self.out_dim)
                .arg_f32(self.nvfp4_gb())
                .with_shape(Dtype::F16, vec![m, self.out_dim]);
        }
        // ---- **GGUF 块型臂**(2026-10-19):激活 → q8_1 → dequant-in-kernel GEMM ----
        if let Some(ty) = self.gguf_ty {
            return gguf_quant_gemm(
                &self.w,
                ty,
                xs,
                self.out_dim,
                self.in_dim,
                self.gguf_col_index.as_ref(),
                arms,
                act_ctx,
                self.marlin_scale_silu,
            );
        }
        // ---- W4A8 × AWQ 臂(S2):激活量化 → a8 GEMM ----
        //
        // 与 a16 臂**同源不同布局**;两处本仓特有的形态:
        // ① `a_scales` = **每轮瞬态**(`TensorOps::zeros`)—— 引擎按调用形状
        //    分配(m 行 ⇒ m 个 f32),故无容量常量/无预留、无跨调用竞争;
        // ② 全局因子 = **设备标量块**(`a8_factor`,装载器填)—— 量化核直接读它,
        //    零 host 回路零额外发射。
        if let (Some(g), Some(qw), Some(sc), Some(zs), Some(ws), Some(ctmp), Some(fac)) = (
            self.quant_group,
            &self.qw,
            &self.sc,
            &self.zs,
            &self.ws,
            &self.ctmp,
            &self.a8_factor,
        ) {
            let m: usize = xs.shape()[..xs.shape().len() - 1].iter().product();
            let n_pack = marlin_n_pack(self.out_dim);
            // **`uninit` 而非 `zeros`（2026-10-27 刀A-1）**:`a_scales` 由紧随的
            // 量化核**逐行全量写**(`scales[row]` for all row < m)⇒ 预清零是纯浪费。
            // 而 `Op::Zeros` 在图里 = 一个 **memset 节点**(每条 a8 Linear 一个,
            // 实测 104 发/rank/轮)⇒ W4A8 的 verify 图节点数 1575→1991 里有一半
            // 是它。图节点派发 ~4-8µs/个 ⇒ 这一行白吃 0.5~1ms/轮。
            let a_scales = TensorOps::uninit(Dtype::F32, vec![m, 1]);
            let q = crate::ops::quant_int8_row(xs, &fac.decl(), &a_scales, m, self.in_dim);
            // 槽序(w4a8 表)= a, b, out, scales, zeros, a_scales, ws, c_tmp,
            // m, k, n, groupsize(out 由装配器按 O 槽插入 —— 声明驱动)
            let gemm = TensorOps::call(SemanticKernel::MarlinW4A8Awq)
                .arg(&q)
                .arg(&qw.decl())
                .arg(&sc.decl())
                .arg(&zs.decl())
                .arg(&a_scales)
                .arg(&ws.decl())
                .arg(&ctmp.decl())
                .arg_usize(m)
                .arg_usize(self.in_dim)
                .arg_usize(n_pack)
                .arg_usize(g)
                .with_shape(Dtype::F16, vec![m, n_pack]);
            // **恒等拷贝消掉**（C 线刀2 移植）：`marlin_n_pack` 是直通（"打包档 =
            // out_dim；pad 路线废案"）⇒ `n_pack == out_dim` 时这条 `narrow_strided`
            // 只是把同一块按同样 stride 复制一遍 = **纯多余的图节点**。
            // 只有未来真出现 `n_pack > out_dim`（pad 档）才需要切片。
            if n_pack == self.out_dim {
                return gemm;
            }
            return narrow_strided(&gemm, m, n_pack, 0, self.out_dim, vec![m, self.out_dim]);
        }
        if let (Some(g), Some(qw), Some(sc), Some(ws), Some(ctmp)) =
            (self.quant_group, &self.qw, &self.sc, &self.ws, &self.ctmp)
        {
            let m: usize = xs.shape()[..xs.shape().len() - 1].iter().product();
            // n_pack = 打包档(= out_dim;pad 路线废案)
            let n_pack = marlin_n_pack(self.out_dim);
            // 激活 dtype 决定臂:F16 → GEMM_W4A16;BF16 → GEMM_W4A16_BF16
            // (E5-DF3 同日十二:草稿路径 BF16 化,scales 保持 F16 装载,
            // a/c=BF16 的 marlin 实例;s_type = F16 两族一致)
            // **臂由装载事实决定**(2026-10-16 定谳):尺度槽的声明 dtype = 装载期
            // 按模型 dtype 钉的(bf16 模型 ⇒ BF16,见 `Weight::new_typed_scales`)。
            // 激活若与它不符(f16 探针 / 混合臂),**显式铸**过去 —— 绝不能落进
            // “另一条臂”按错口径读尺度:C 侧 `s_type = c_type`,实测 bf16 尺度被
            // f16 臂按 f16 读 ⇒ 单块幅度 ~15×、端到端残留 7%(立案 §P)。
            let sc_dt = sc.dtype();
            let xs_aligned = if xs.dtype == sc_dt {
                None
            } else {
                Some(crate::layers::dflash2::ensure_dt(xs, sc_dt))
            };
            let xs: &TensorOps = xs_aligned.as_ref().unwrap_or(xs);
            let bf16_act = xs.dtype == Dtype::BF16;
            // **epilogue 只在本次调用确实走 Marlin 时挂**：m=1 且 g32 GEMV
            // 档可用时上面已返回；若 g32 因故不可用而回落 Marlin，则这里
            // 必须与 `HyperConnection` 的同一判据一致地**不挂** epilogue，
            // 由外层补 `scale_silu`，避免双重 scale/silu。
            let epi = self.marlin_scale_silu_applies(m);
            // marlin 臂(2026-10-12 三形态归一 Call):语义动作声明,
            // 名字路由归 driver(zs 在场 = AWQ 7 父;dt = BF16 → bf16 臂)
            let marlin = match self.zs.as_ref() {
                Some(z) => {
                    let call = if epi {
                        TensorOps::call(SemanticKernel::MarlinW4A16ScaleSilu)
                    } else {
                        TensorOps::call(SemanticKernel::MarlinW4A16)
                    };
                    call.arg(xs)
                        .arg(&qw.decl())
                        .arg(&sc.decl())
                        .arg(&z.decl())
                        .arg(&ws.decl())
                        .arg(&ctmp.decl())
                }
                None => TensorOps::call(SemanticKernel::MarlinW4A16)
                    .arg(xs)
                    .arg(&qw.decl())
                    .arg(&sc.decl())
                    .arg(&ws.decl())
                    .arg(&ctmp.decl()),
            };
            let marlin = marlin
                .arg_usize(m)
                .arg_usize(self.in_dim)
                .arg_usize(n_pack)
                .arg_usize(g);
            let marlin = if epi {
                marlin.arg_f32(
                    self.marlin_scale_silu
                        .expect("epi=true 蕴含 marlin_scale_silu=Some"),
                )
            } else {
                marlin
            };
            let marlin = marlin.with_shape(
                if bf16_act { Dtype::BF16 } else { Dtype::F16 },
                vec![m, n_pack],
            );
            // 同上：`n_pack == out_dim` 时切片是恒等拷贝（省一发派发税）。
            if n_pack == self.out_dim {
                return marlin;
            }
            return narrow_strided(&marlin, m, n_pack, 0, self.out_dim, vec![m, self.out_dim]);
        }
        // ---- F16 小 m（1..=8）张量核快路（2026-12-20）----
        // vLLM Qwen4Exp 对 GDN in_proj_qkv（BF16/F16 skinny GEMM）的思路：
        // 避开 cuBLAS 通用 GEMM 在大 N、极小 M 上的低效。仅收 2D F16 激活、
        // k%256==0、主要大矩阵（GDN qkv 等）；其余仍走 cuBLAS。
        let f16_sh = xs.shape();
        if xs.dtype == Dtype::F16
            && f16_sh.len() == 2
            && self.out_dim >= 1024
            && self.in_dim >= 1024
            && self.in_dim % 256 == 0
            && (1..=8).contains(&f16_sh[0])
        {
            let m = f16_sh[0];
            return TensorOps::call(SemanticKernel::GemmF16SmallmF16)
                .arg(xs)
                .arg(&self.w.decl())
                .arg_i32(m as i32)
                .arg_i32(self.in_dim as i32)
                .arg_i32(self.out_dim as i32)
                .aux(&[m, self.out_dim, self.in_dim])
                .with_shape(Dtype::F16, vec![m, self.out_dim]);
        }
        xs.matmul_nt(&self.w.decl())
    }
}

impl Loadable for Linear {
    /// f16 臂:单 Want(w)。W4A16 臂:三 Want(qweight U32 / scales F16 /
    /// ws U32 零初始化)—— 键 = `{w.key}.qweight/.scales/.ws`,装载源
    /// (w4a16.rs)按同款谓词供给。AWQ 臂增 zeros Want(`{w.key}.zeros`,
    /// pack_marlin_z 产物;源 awq.rs 供给)。
    fn layout(&self, ctx: &LoaderCtx) -> LoaderOps {
        let ops = self.layout_arm(ctx);
        // **层声明的规则覆盖**(P1.1,2026-10-19):规则单源 = 构造期 `tp_role`
        // (`Linear::with_tp_rule` 是唯一覆盖口;唯一消费者 = 词表切的 lm_head)。
        // 只在**真覆盖**(≠ 键表默认)时打标 ⇒ 其余键零行为变化;
        // 默认规则仍归键表(`rule_of`),段长降级(`rule_of_want`)不受影响
        // —— 覆盖只在"构造者显式声明"时发生(判据见 `Embedding::new_untied_head`)。
        if self.tp_role != crate::plan::rules::rule_of(self.w.key()) {
            ops.with_rule(self.tp_role)
        } else {
            ops
        }
    }
}

impl Linear {
    /// **装载分支臂**(f16 / W4A16 / W4A8 三族;`layout` 的唯一产出点)
    fn layout_arm(&self, ctx: &LoaderCtx) -> LoaderOps {
        // ---- **block-FP8 稠密臂**（2026-12-19）：源 = 全精度权重键本身 ----
        if let Some(s) = &self.fp8_s {
            return self.w.layout_as_fp8_block(
                self.w.key(),
                self.out_dim,
                self.in_dim,
                s,
                ctx,
            );
        }
        // ---- **装载期 W4 g32 臂**（2026-12-14）：源 = 全精度权重键本身 ----
        //
        // 与下面 g32 白名单档的区别：那一档的源是 packed（`{base}.packed_raw` 等
        // 由 AWQ 构建供给）；本档的源是 **bf16/f16 权重本体**，三件套在装载期由
        // `formats::transform::W4G32Pack` 一次量化产出（host）。
        if self.g32_derive {
            let g = self
                .g32_bank
                .as_ref()
                .expect("g32_derive=true 但 g32_bank 不在（构造面失守）");
            // `ctx.shard > 1` ⇒ zp 的行轴（out/8）与行切不同尺，派生路不接分片。
            // 生产只有单卡 MTP 会打开它（boot 门在 spec 侧），这里显式断言。
            assert!(
                ctx.shard == 1,
                "W4G32Derive 只接单卡（shard={}）：zp 行轴按 out/8 打包，行切会错位",
                ctx.shard
            );
            self.g32_live
                .store(true, std::sync::atomic::Ordering::Relaxed);
            return g.q.layout_as_w4g32_from_f16(
                self.w.key(),
                self.out_dim,
                self.in_dim,
                &g.s,
                &g.z,
            );
        }
        // ---- W8A16 臂(per-row int8):两件套派生键(源从 bf16 现算)----
        if let (Some(q), Some(s)) = (&self.i8q, &self.i8s) {
            // **只装 int8**(2026-12-04 MT 核落地):`w` 不再声明 —— 小 m
            // 走 GEMV/单块 TC,大 m 走 `GemmI8wA16TcMt*`,f16 备份退役。
            let base = self.w.key();
            return q
                .layout_as(format!("{base}.i8q"), ctx)
                .chain(s.layout_as(format!("{base}.i8s"), ctx));
        }
        // ---- NVFP4 打包臂(2026-10-28):一源二槽 + host 标量 ----
        //
        // 与下面三族的**根本不同**:那几族的源**已经是打包字节**(ct packed /
        // GGUF 块 / AWQ aut)⇒ 装载只搬不转;本臂的源是**全精度权重**,
        // 装载期现算 fp4 + 块缩放 ⇒ 走 `Layout::NvFp4Weight`(host 变换)。
        // `gb`(per-tensor 全局缩放)也是装载期产物 ⇒ 经 `ScalarSink` 回填。
        if let (Some(qw), Some(sf)) = (&self.nv_q, &self.nv_sf) {
            return qw.layout_as_nvfp4(self.w.key(), self.out_dim, self.in_dim, sf, &self.nv_gb);
        }
        // ---- W4A8 键族(S2):与 a16 键族**并列**,同源不同布局 ----
        if let (Some(_g), Some(qw), Some(sc), Some(zs), Some(ws), Some(ctmp), Some(fac)) = (
            self.quant_group,
            &self.qw,
            &self.sc,
            &self.zs,
            &self.ws,
            &self.ctmp,
            &self.a8_factor,
        ) {
            let base = self.w.key();
            let device = ctx.device_repack;
            let ops = if device {
                // 设备重排(生产默认):源 packed 直拷上卡 → `owl_ct_repack_a8_u32`
                // 出 a8 布局 B(与 a16 共用 `load_direct_device_rearrange` 快路)
                qw.layout_as_device_rearrange(
                    format!("{base}.packed_raw"),
                    crate::ops::SemanticKernel::CtRepackA8,
                    self.out_dim,
                    self.in_dim / 8,
                    ctx,
                )
            } else {
                // CPU 懒物化(a8 键族;含因子)
                qw.layout_as(format!("{base}.qweight_a8"), ctx)
            };
            return ops
                .chain(sc.layout_as(format!("{base}.scales_a8"), ctx))
                .chain(zs.layout_as(format!("{base}.zeros_a8"), ctx))
                .chain(ws.layout_as(format!("{base}.marlin_ws"), ctx))
                .chain(ctmp.layout_as(format!("{base}.marlin_ctmp"), ctx))
                .chain(fac.layout_as(format!("{base}.a8_factor"), ctx));
        }
        // ---- **dense g32 bank 臂**（2026-12-08；白名单小矩阵）----
        //
        // 三件都是**行主序原样**：nibble 直接复用 marlin 臂的同一源键
        // `{base}.packed_raw`（Layout::Direct = 字节零重排，设备/CPU 两面通吃），
        // 只把想要键改成 `w4_g32_scale` / `w4_g32_zp`（源侧行主序产出）。
        // ⇒ 免 marlin 那份（同字节、同大小），且**无重排核**。
        //
        // `shard > 1` 回落 marlin：zp 的行数是 `out/8`（与 out 不成比例），
        // 行切会错位 —— 生产 g32 档 = 单卡；TP2 保持既有 marlin 路径不变。
        if let Some(g) = &self.g32_bank {
            if ctx.shard == 1 {
                self.g32_live
                    .store(true, std::sync::atomic::Ordering::Relaxed);
                let base = self.w.key();
                let g32 =
                    g.q.layout_as(format!("{base}.packed_raw"), ctx)
                        .chain(g.s.layout_as(format!("{base}.w4_g32_scale"), ctx))
                        .chain(g.z.layout_as(format!("{base}.w4_g32_zp"), ctx));
                // **双 bank**（2026-12-10）：`AllM` 档只留 g32；其余档 m>8 还要 marlin
                // ⇒ 再把 marlin 三件（CtRepack B / scales / zeros）也声明上。
                // 两处都读同一个源键 `{base}.packed_raw`（一个 Direct 一个 CtRepack），
                // 装载器按"同键全 Want 原子成组"逐 want 处理 ⇒ 源只多读一遍。
                if self.dense_decode_arm == DenseDecodeArm::AllM {
                    return g32;
                }
                let (Some(qw), Some(sc), Some(ws), Some(ctmp)) =
                    (&self.qw, &self.sc, &self.ws, &self.ctmp)
                else {
                    return g32;
                };
                let marlin = qw
                    .layout_as_device_rearrange(
                        format!("{base}.packed_raw"),
                        crate::ops::SemanticKernel::CtRepack,
                        self.out_dim,
                        self.in_dim / 8,
                        ctx,
                    )
                    .chain(sc.layout_as(format!("{base}.scales"), ctx));
                let marlin = match &self.zs {
                    Some(zs) => marlin.chain(zs.layout_as(format!("{base}.zeros"), ctx)),
                    None => marlin,
                };
                return g32
                    .chain(marlin)
                    .chain(ws.layout_as(format!("{base}.marlin_ws"), ctx))
                    .chain(ctmp.layout_as(format!("{base}.marlin_ctmp"), ctx));
            }
            owl_shared::log_info!(
                "boot",
                "g32 bank 不生效（shard={}）：{} 回落 marlin",
                ctx.shard,
                self.w.key()
            );
        }
        match (self.quant_group, (&self.qw, &self.sc, &self.ws, &self.ctmp)) {
            (Some(_g), (Some(qw), Some(sc), Some(ws), Some(ctmp))) => {
                let base = self.w.key();
                // qweight 键:设备重排 → 原始 packed,DMA 上卡后 GPU 重排到
                // marlin 布局(AWQ kU4 与 W4A16 对称共用同核同 B 字节布局;
                // 2026-10-13 放开 zs 限制 —— W4A16 无 zeros want,原条件
                // `zs.is_some()` 把草稿钉在 CPU 两步重排 ≈24.6s);否则
                // 经典键(CPU 懒物化)。
                let device = ctx.device_repack;
                let ops = if device {
                    // 设备重排:want 键 = 原始 packed 源键(源零重排直拷),
                    // 布局带核名与原始形状;DMA 上卡后 GPU 重排到 marlin 布局
                    qw.layout_as_device_rearrange(
                        format!("{base}.packed_raw"),
                        crate::ops::SemanticKernel::CtRepack,
                        self.out_dim,
                        self.in_dim / 8,
                        ctx,
                    )
                } else {
                    qw.layout_as(format!("{base}.qweight"), ctx)
                };
                let ops = ops.chain(sc.layout_as(format!("{base}.scales"), ctx));
                let ops = match (&self.zs, device) {
                    (Some(zs), true) => {
                        // 设备重排:scales/zeros 暂留 CPU 懒物化(数据小;
                        // 浮出为瓶颈再上 gather 核)
                        ops.chain(zs.layout_as(format!("{base}.zeros"), ctx))
                    }
                    (Some(zs), false) => ops.chain(zs.layout_as(format!("{base}.zeros"), ctx)),
                    (None, _) => ops,
                };
                ops.chain(ws.layout_as(format!("{base}.marlin_ws"), ctx))
                    .chain(ctmp.layout_as(format!("{base}.marlin_ctmp"), ctx))
            }
            _ => {
                let ops = self.w.layout(ctx);
                // GGUF 内维列序表:与权重**同层声明**(键 = `blk.N.ssm_out.perm`
                // 虚拟键,源侧合成字节;见 `GgufSource::virtual_perm`)
                match &self.gguf_col_index {
                    Some(t) => ops.chain(t.layout(ctx)),
                    None => ops,
                }
            }
        }
    }
}

#[cfg(test)]
mod tp_marking_tests {
    //! S4 ③':TP **标记**面(纯逻辑;插入动作在解释器 —— 真机数值由 G8 验)。
    use super::*;
    use crate::plan::rules::WeightRule;

    /// 构造期标记:行并行(down_proj/o_proj/out_proj)⇒ `UniformRow`;
    /// 列并行(gate_proj/up_proj)⇒ `UniformCol`;小权重 ⇒ `Replicate`
    #[test]
    fn new_marks_tp_role_from_rule_table() {
        let cases: &[(&'static str, WeightRule)] = &[
            ("down_proj", WeightRule::UniformRow),
            ("o_proj", WeightRule::UniformRow),
            ("out_proj", WeightRule::UniformRow),
            ("gate_proj", WeightRule::UniformCol),
            ("up_proj", WeightRule::UniformCol),
            ("q_proj", WeightRule::UniformCol),
            (
                "in_proj_qkvz",
                WeightRule::SegmentedCol(crate::plan::rules::SegKind::QKVZ),
            ),
            ("in_proj_a", WeightRule::PerHead),
        ];
        for (key, want) in cases {
            let lin = Linear::new(key, 8, 16, QuantPlan::F16);
            assert_eq!(lin.tp_role, *want, "{key}: 构造期标记");
        }
    }

    /// **forward 纯透传**:图节点的 tp_role == 构造期标记(层零决策)
    #[test]
    fn forward_passes_mark_through() {
        use crate::module::ForwardCtx;
        let row = Linear::new("down_proj", 8, 16, QuantPlan::F16);
        let x = TensorOps::zeros(Dtype::F16, vec![1, 16]);
        let y = row.forward(&x, &ForwardCtx::minimal(1));
        assert_eq!(y.tp_role(), WeightRule::UniformRow, "标记应透传到图节点");
        assert_eq!(y.shape(), &[1, 8], "输出形状不被标记改变");
        let col = Linear::new("gate_proj", 8, 16, QuantPlan::F16);
        let y2 = col.forward(&x, &ForwardCtx::minimal(1));
        assert_eq!(y2.tp_role(), WeightRule::UniformCol);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::Dtype;
    use crate::testkit::{
        assert_close, f32b, harvest, hf_python, parity_enabled, skip_note, st_read, st_write,
        tmp_path, Src,
    };
    use std::collections::HashMap;

    /// **dense decode 分派表**（2026-12-10；2026-12-12 收口成三档）：key × 臂
    /// 必须显式钉死，防止新增层键静默落 `None`；只剩两个 key 配 g32 镜像 bank
    /// （判据见 `DenseDecodeArm` 文档的台子表），其余一律 marlin ⇒ 每层一个核。
    #[test]
    fn dense_decode_arm_table_is_explicit() {
        let cases = [
            (
                "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up",
                DenseDecodeArm::AllM,
            ),
            (
                "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down",
                DenseDecodeArm::None,
            ),
            (
                "model.language_model.layers.0.mlp.gate_up_proj",
                DenseDecodeArm::None,
            ),
            (
                "model.language_model.layers.0.self_attn.qkv_proj",
                DenseDecodeArm::None,
            ),
            (
                "model.language_model.layers.0.self_attn.k_proj",
                DenseDecodeArm::None,
            ),
            (
                "model.language_model.layers.0.self_attn.v_proj",
                DenseDecodeArm::None,
            ),
            (
                "model.language_model.layers.0.mlp.down_proj",
                DenseDecodeArm::Gemm8,
            ),
            (
                "model.language_model.layers.0.self_attn.q_proj",
                DenseDecodeArm::None,
            ),
            (
                "model.language_model.layers.0.self_attn.o_proj",
                DenseDecodeArm::None,
            ),
            (
                "model.language_model.layers.0.linear_attn.in_proj_qkv",
                DenseDecodeArm::None,
            ),
        ];
        for (key, want) in cases {
            assert_eq!(dense_decode_arm_of(key), want, "key={key}");
        }
    }

    /// g32 bank 只给 decode 档留；宽 n 的 q/o/qkv 不得静默开户。
    #[test]
    fn dense_g32_bank_is_scoped_to_decode_arms() {
        assert!(g32_bank_eligible("x.input_mix_weight_up", 8192, 256));
        assert!(g32_bank_eligible("x.input_mix_weight_down", 256, 8192));
        assert!(g32_bank_eligible("x.gate_up_proj", 1024, 2048));
        assert!(g32_bank_eligible("x.qkv_proj", 9216, 2048));
        assert!(g32_bank_eligible("x.k_proj", 512, 2048));
        assert!(g32_bank_eligible("x.down_proj", 2048, 512));
        assert!(!g32_bank_eligible("x.q_proj", 8192, 2048));
        assert!(!g32_bank_eligible("x.o_proj", 2048, 8192));
        assert!(!g32_bank_eligible("x.in_proj_qkv", 6144, 2048));
    }

    /// **W4A8 验收门(S2;GPU + 真检查点)**:同一条真实 AWQ 层,两条 plan
    /// (`W4A16Awq` ↔ `W4A8Awq`)**同输入对拍** —— 走全链:装载(a8 键族 /
    /// 设备重排 a8 核)→ `Linear::forward`(激活 int8 量化 + kS8×kU4 GEMM)→ 回读。
    ///
    /// 判据 = **噪声/信号 RMS**(a8 是另一档量化:per-token int8 激活 + int16
    /// 权重尺度 ⇒ 不逐位;a16 是 f16 激活 + f16 尺度)。阈值 1e-2 远超理论
    /// 偏差(激活 1/(2·127) ≈ 4e-3 + 尺度 1.2e-4),但足以抓住**布局/接线级**
    /// 错误(拿错 B 表、a_scales 没接上、因子没折——量级都在 10⁻¹ 以上)。
    ///
    /// 跑法:`OWL_TEST_DEVICE=1 ckpt:27b-awq=<cyankiwi 27B> cargo test -p owl-models
    ///       --lib gpu_w4a8_matches_w4a16_on_real_layer -- --nocapture`
    #[tokio::test]
    async fn gpu_w4a8_matches_w4a16_on_real_layer() {
        use crate::module::QuantPlan;
        use crate::testkit::{gpu_client, gpu_enabled};
        if !gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        let Some(dir) = owl_shared::testkit::resource("ckpt:27b-awq") else {
            owl_shared::testkit::report::skip("ckpt:27b-awq 未设(cyankiwi 27B 检查点目录)");
            return;
        };
        // 真层:layer0.mlp.gate_proj(17408×5120)——两档都 marlin_eligible。
        // 局部键 = "gate_proj"(层内惯例);全键由 `map_keys` 在**声明期**改写
        // (与整模路同一条 `KeyConvention` 语义 —— 这里手写前缀即可)。
        let (local, prefix) = ("gate_proj", "model.language_model.layers.0.mlp.");
        let (out_dim, in_dim) = (17408usize, 5120usize);
        // m=8: 单切片(旧门);m=2048: 触发 M-split(2×1024)—— 回归 2026-10-31
        // `a_s_ptr` 未随切片推进的 bug(第 2 段用错 per-token 尺度)。
        let ms = [8usize, 2048usize];
        struct Prefixed<'a>(&'a Linear, &'a str);
        impl crate::module::Loadable for Prefixed<'_> {
            fn layout(&self, ctx: &LoaderCtx) -> crate::module::LoaderOps {
                let p = self.1.to_string();
                self.0.layout(ctx).map_keys(move |k| format!("{p}{k}"))
            }
        }
        // 确定性输入(r16 对齐:进 f16 域前先舍入,免"装载域 vs 输入域"两套口径)
        let r16 = |x: f32| half::f16::from_f32(x).to_f32();

        let mut got: Vec<Vec<Vec<f32>>> = vec![Vec::new(), Vec::new()]; // [plan][m]
        for (pi, plan) in [QuantPlan::W4A16Awq, QuantPlan::W4A8Awq]
            .into_iter()
            .enumerate()
        {
            let lin = Linear::new(local, out_dim, in_dim, plan);
            let comp = Prefixed(&lin, prefix);
            let mut gpu = gpu_client().await;
            let opts = crate::formats::load::LoadOpts::new(&gpu, Dtype::F16);
            let manifest = crate::formats::load::load_from_dir(
                std::path::Path::new(&dir),
                &mut gpu,
                &comp,
                opts,
            )
            .await
            .unwrap_or_else(|e| panic!("{plan:?} 装载失败: {e}"));
            let keys: Vec<String> = manifest.entries().iter().map(|e| e.key.clone()).collect();
            eprintln!("[{plan:?}] 装载 {} 键", keys.len());
            if matches!(plan, QuantPlan::W4A8Awq) {
                for suf in [".scales_a8", ".zeros_a8", ".a8_factor"] {
                    assert!(
                        keys.iter().any(|k| k.ends_with(suf)),
                        "a8 档缺键 {suf};实得 {keys:?}"
                    );
                }
            }
            for &m in &ms {
                let xs: Vec<f32> = (0..m * in_dim)
                    .map(|i| r16(((i as f32) * 0.013).sin() * 0.8))
                    .collect();
                let xb: Vec<u8> = xs
                    .iter()
                    .flat_map(|f| half::f16::from_f32(*f).to_le_bytes())
                    .collect();
                let x = TensorOps::from_host(Dtype::F16, vec![m, in_dim], &xb);
                let decl = lin.forward(&x, &crate::module::ForwardCtx::minimal(m));
                let out = crate::testkit::harvest_f16(&mut gpu, &decl).await;
                got[pi].push(out);
            }
            gpu.close().await.expect("关机");
        }
        // ---- 判据:噪声/信号 RMS(a8 vs a16),每个 m 单独判 ----
        for (mi, &m) in ms.iter().enumerate() {
            let (a16, a8) = (&got[0][mi], &got[1][mi]);
            assert_eq!(a16.len(), a8.len());
            let n = a16.len();
            let rms =
                (a16.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / n as f64).sqrt();
            let d: f64 = a16
                .iter()
                .zip(a8)
                .map(|(x, y)| ((x - y) as f64).abs())
                .sum::<f64>()
                / n as f64;
            let noise = d / rms.max(1e-9);
            let nan = a8.iter().filter(|v| !v.is_finite()).count();
            eprintln!(
            "[w4a8-ab] 真实层 {prefix}{local} m={m}: 噪声/信号 RMS = {noise:.5}(a16 信号 RMS={rms:.4});a8 非有限 {nan}"
        );
            assert_eq!(nan, 0, "a8 输出含非有限值");
            assert!(
                noise < 1e-2,
                "a8 与 a16 偏差过大(m={m}, {noise:.5})—— 布局/接线级错误距此量级 ≫ 10⁻¹"
            );
        }
    }

    /// **dense g32 bank 验收门（GPU + 真检查点）**：同一条真实 HC `up` 层，
    /// 两条**同源同字节**的路径对拍 ——
    /// A：`g32 bank`（装载面留行主序 nibble/scale/zp，forward 走
    /// `owl_dense_gemm_w4a16_g32_f16`）；
    /// B：marlin（设备重排 + `MarlinW4A16` —— 仓库既有路径）。
    ///
    /// 两臂读**同一份** checkpoint 张量（B 臂用 `map_keys` 把局部键
    /// `ref_up` 改写成 A 臂的真键），所以差值只剩「布局 + 累加顺序」。
    /// 判据 = 噪声/信号 RMS（两臂都是 W4A16 g32 ⇒ 只差求和次序，理论上
    /// ~1e-6；布局级错误量级 ≥ 10⁻¹）。
    ///
    /// 跑法：`OWL_TEST_DEVICE=41:00.0 OWL_QWEN4_AWQ=<Qwen4-35B-A3B-AWQ-INT4> \
    ///        cargo test -p owl-models --lib gpu_g32_bank_matches_marlin -- --nocapture`
    #[tokio::test]
    async fn gpu_g32_bank_matches_marlin_on_real_hc_up() {
        use crate::module::QuantPlan;
        use crate::testkit::gpu_client;
        if !crate::testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        let Some(dir) = std::env::var_os("OWL_QWEN4_AWQ") else {
            owl_shared::testkit::report::skip("OWL_QWEN4_AWQ 未设（AWQ-INT4 目录）");
            return;
        };
        let dir = dir.to_string_lossy().to_string();
        // 生产形状：hc lowrank up = [width=hc·H=8192, lowrank=256]（n 向宽、k 小）
        let (out_dim, in_dim) = (8192usize, 256usize);
        let prefix = "model.language_model.layers.0.";
        struct Prefixed<'a>(&'a Linear, String, Option<&'static str>);
        impl crate::module::Loadable for Prefixed<'_> {
            fn layout(&self, ctx: &LoaderCtx) -> crate::module::LoaderOps {
                let p = self.1.clone();
                // B 臂：本地假键 `ref_up` → 真键（**同一份源字节**，只换布局）
                let real = self.2;
                self.0.layout(ctx).map_keys(move |k| match real {
                    Some(r) => format!("{p}{}", k.replace("ref_up", r)),
                    None => format!("{p}{k}"),
                })
            }
        }
        // A = g32（白名单键）；B = marlin（非白名单键 + 键改写）
        let lin_a = Linear::new(
            "attn_hyper_connection.input_mix_weight_up",
            out_dim,
            in_dim,
            QuantPlan::W4A16Awq,
        );
        let lin_b = Linear::new("ref_up", out_dim, in_dim, QuantPlan::W4A16Awq);
        assert!(
            lin_a.g32_bank.is_some() && lin_b.g32_bank.is_none(),
            "构造面：A 必须有 g32 bank、B 不得有（白名单判据）"
        );
        let ms = [1usize, 5, 8];
        let mut got: Vec<Vec<Vec<f32>>> = vec![Vec::new(), Vec::new()];
        for (pi, (lin, is_ref)) in [(&lin_a, false), (&lin_b, true)].into_iter().enumerate() {
            let comp = Prefixed(
                lin,
                prefix.to_string(),
                if is_ref {
                    Some("attn_hyper_connection.input_mix_weight_up")
                } else {
                    None
                },
            );
            let mut gpu = gpu_client().await;
            let opts = crate::formats::load::LoadOpts::new(&gpu, Dtype::F16);
            let manifest = crate::formats::load::load_from_dir(
                std::path::Path::new(&dir),
                &mut gpu,
                &comp,
                opts,
            )
            .await
            .unwrap_or_else(|e| panic!("臂 {pi} 装载失败: {e}"));
            let keys: Vec<String> = manifest.entries().iter().map(|e| e.key.clone()).collect();
            eprintln!(
                "[g32-ab] 臂{pi}(ref={is_ref}) 装载 {} 键: {keys:?}",
                keys.len()
            );
            if !is_ref {
                for suf in [".w4_g32_scale", ".w4_g32_zp"] {
                    assert!(keys.iter().any(|k| k.ends_with(suf)), "g32 臂缺键 {suf}");
                }
                assert!(
                    !keys.iter().any(|k| k.ends_with(".marlin_ws")),
                    "g32 臂不应该再要 marlin 四件套（白跑一分显存/CPU）"
                );
            }
            for &m in &ms {
                let xs: Vec<f32> = (0..m * in_dim)
                    .map(|i| half::f16::from_f32(((i as f32) * 0.017).sin() * 0.7).to_f32())
                    .collect();
                let xb: Vec<u8> = xs
                    .iter()
                    .flat_map(|f| half::f16::from_f32(*f).to_le_bytes())
                    .collect();
                let x = TensorOps::from_host(Dtype::F16, vec![m, in_dim], &xb);
                let decl = lin.forward(&x, &crate::module::ForwardCtx::minimal(m));
                let out = crate::testkit::harvest_f16(&mut gpu, &decl).await;
                got[pi].push(out);
            }
            gpu.close().await.expect("关机");
        }
        for (mi, &m) in ms.iter().enumerate() {
            let (ga, ma) = (&got[0][mi], &got[1][mi]);
            assert_eq!(ga.len(), ma.len());
            let n = ga.len();
            let rms = (ga.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / n as f64).sqrt();
            let maxd = ga
                .iter()
                .zip(ma)
                .map(|(x, y)| ((x - y) as f64).abs())
                .fold(0.0f64, f64::max);
            let d: f64 = ga
                .iter()
                .zip(ma)
                .map(|(x, y)| ((x - y) as f64).abs())
                .sum::<f64>()
                / n as f64;
            let noise = d / rms.max(1e-9);
            let nan = ga.iter().filter(|v| !v.is_finite()).count();
            eprintln!(
                "[g32-ab] 真实 hc up m={m}: 噪声/信号 RMS = {noise:.6} | max|Δ| = {maxd:.3e} | 信号 RMS = {rms:.4} | 非有限 {nan}"
            );
            assert_eq!(nan, 0, "g32 输出含非有限值");
            assert!(
                noise < 1e-3,
                "g32 vs marlin 偏差过大（m={m}, {noise:.6}）—— 布局/接线级错误量级 ≫ 10⁻¹"
            );
        }
    }

    /// **F3 金标（GPU + 真检查点）**：同一份真实 HC `up` bank / 同一份
    /// `low`+`normed`+`winj`，两条路径**逐字节**对拍 ——
    ///   A（旧链）：`forward(low)` → `up [T,4H]` → `HcMixGateInject` → mixed + inj
    ///   B（新核）：`forward_g32_up_mix(low, normed, winj)` → 单发
    /// 判据 = **0 差异**（不是噪声比）：两路都应当复现同一套 f16 舍入与同序累加。
    ///
    /// 跑法：
    /// `OWL_TEST_DEVICE=41:00.0 OWL_QWEN4_AWQ=<Qwen4-35B-A3B-AWQ-INT4> \
    ///  cargo test -p owl-models --lib gpu_hc_up_mix_matches_chain -- --nocapture`
    #[tokio::test]
    async fn gpu_hc_up_mix_matches_chain() {
        use crate::module::QuantPlan;
        use crate::testkit::gpu_client;
        if !crate::testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        let Some(dir) = std::env::var_os("OWL_QWEN4_AWQ") else {
            owl_shared::testkit::report::skip("OWL_QWEN4_AWQ 未设（AWQ-INT4 目录）");
            return;
        };
        let dir = dir.to_string_lossy().to_string();
        const H: usize = 2048;
        const HC: usize = 4;
        const K: usize = 256; // hc_lowrank
        let (out_dim, in_dim) = (HC * H, K);
        let prefix = "model.language_model.layers.0.";
        struct Prefixed<'a>(&'a Linear, String);
        impl crate::module::Loadable for Prefixed<'_> {
            fn layout(&self, ctx: &LoaderCtx) -> crate::module::LoaderOps {
                let p = self.1.clone();
                self.0.layout(ctx).map_keys(move |k| format!("{p}{k}"))
            }
        }
        let lin = Linear::new(
            "attn_hyper_connection.input_mix_weight_up",
            out_dim,
            in_dim,
            QuantPlan::W4A16Awq,
        );
        assert!(lin.g32_bank.is_some(), "构造面：up 必须有 g32 bank");
        let comp = Prefixed(&lin, prefix.to_string());
        let mut gpu = gpu_client().await;
        let opts = crate::formats::load::LoadOpts::new(&gpu, Dtype::F16);
        crate::formats::load::load_from_dir(std::path::Path::new(&dir), &mut gpu, &comp, opts)
            .await
            .unwrap_or_else(|e| panic!("装载失败: {e}"));

        for &m in &[1usize, 5, 8] {
            let r16 = |x: f32| half::f16::from_f32(x).to_f32();
            let low: Vec<u8> = (0..m * K)
                .flat_map(|i| {
                    half::f16::from_f32(r16(((i as f32) * 0.013).sin() * 0.7)).to_le_bytes()
                })
                .collect();
            let xn: Vec<u8> = (0..m * HC * H)
                .flat_map(|i| {
                    half::f16::from_f32(r16(((i as f32) * 0.007).cos() * 0.9)).to_le_bytes()
                })
                .collect();
            let wj: Vec<u8> = (0..HC * HC * H)
                .flat_map(|i| {
                    half::f16::from_f32(r16(((i as f32) * 0.003).sin() * 0.02)).to_le_bytes()
                })
                .collect();
            let x = TensorOps::from_host(Dtype::F16, vec![m, K], &low);
            let normed = TensorOps::from_host(Dtype::F16, vec![m, HC * H], &xn);
            let winj = TensorOps::from_host(Dtype::F16, vec![HC, HC * H], &wj);

            // A：旧链两发
            let ctx = crate::module::ForwardCtx::minimal(m);
            let up = lin.forward(&x, &ctx);
            let inj_a = TensorOps::uninit(Dtype::F16, vec![HC, m]);
            let mix_a = TensorOps::call(SemanticKernel::HcMixGateInject)
                .arg(&normed)
                .arg(&up)
                .arg(&winj)
                .arg(&inj_a)
                .arg_usize(m)
                .arg_usize(H)
                .arg_usize(HC)
                .aux(&[m, H, HC])
                .with_shape(Dtype::F16, vec![m, H]);
            let a_mix = crate::testkit::harvest_f16(&mut gpu, &mix_a).await;
            let a_inj = crate::testkit::harvest_f16(&mut gpu, &inj_a).await;

            // B：新核单发
            let pick = owl_kernels::driver::elems::hc_up_mix_f16(m, H);
            eprintln!(
                "[f3-golden] pick {} grid={:?} block={:?} smem={}",
                pick.name, pick.shape.grid, pick.shape.block, pick.shape.smem
            );
            let (mix_b, inj_b) = lin
                .forward_g32_up_mix(&x, &normed, &winj, H)
                .expect("F3 快路应当适用（g32 + AllM + k=256 + hc=4）");
            let b_mix = crate::testkit::harvest_f16(&mut gpu, &mix_b).await;
            let b_inj = crate::testkit::harvest_f16(&mut gpu, &inj_b).await;

            let bad_mix = a_mix
                .iter()
                .zip(&b_mix)
                .filter(|(p, q)| p.to_bits() != q.to_bits())
                .count();
            let bad_inj = a_inj
                .iter()
                .zip(&b_inj)
                .filter(|(p, q)| p.to_bits() != q.to_bits())
                .count();
            let maxd = a_mix
                .iter()
                .zip(&b_mix)
                .map(|(p, q)| ((p - q) as f64).abs())
                .fold(0.0f64, f64::max);
            eprintln!(
                "[f3-golden] m={m}: mixed 不同 {bad_mix}/{} max|Δ|={maxd:.3e} · inj 不同 {bad_inj}/{}",
                m * H,
                HC * m
            );
            // **落盘给 HF 金标**（python 侧用同一套输入公式重算参考值）
            {
                use std::io::Write;
                let dir = std::path::Path::new("/tmp/f3golden");
                std::fs::create_dir_all(dir).expect("mkdir /tmp/f3golden");
                let wf = |name: &str, vals: &[half::f16]| {
                    let mut f = std::fs::File::create(dir.join(name)).expect("create");
                    for v in vals {
                        f.write_all(&v.to_le_bytes()).expect("write");
                    }
                };
                let hv = |vals: &[f32]| -> Vec<half::f16> {
                    vals.iter().map(|x| half::f16::from_f32(*x)).collect()
                };
                let lo: Vec<f32> = (0..m * K)
                    .map(|i| r16(((i as f32) * 0.013).sin() * 0.7))
                    .collect();
                let xn_f: Vec<f32> = (0..m * HC * H)
                    .map(|i| r16(((i as f32) * 0.007).cos() * 0.9))
                    .collect();
                let wj_f: Vec<f32> = (0..HC * HC * H)
                    .map(|i| r16(((i as f32) * 0.003).sin() * 0.02))
                    .collect();
                wf(&format!("low_m{m}.f16"), &hv(&lo));
                wf(&format!("xn_m{m}.f16"), &hv(&xn_f));
                wf(&format!("wj_m{m}.f16"), &hv(&wj_f));
                let b_mix_h: Vec<half::f16> =
                    b_mix.iter().map(|x| half::f16::from_f32(*x)).collect();
                let b_inj_h: Vec<half::f16> =
                    b_inj.iter().map(|x| half::f16::from_f32(*x)).collect();
                wf(&format!("mixed_new_m{m}.f16"), &b_mix_h);
                wf(&format!("inj_new_m{m}.f16"), &b_inj_h);
                let a_mix_h: Vec<half::f16> =
                    a_mix.iter().map(|x| half::f16::from_f32(*x)).collect();
                wf(&format!("mixed_old_m{m}.f16"), &a_mix_h);
                eprintln!("[f3-golden] m={m} 已落盘 /tmp/f3golden");
            }
            assert_eq!(bad_mix, 0, "F3 mixed 与旧链不逐字节同（m={m}）");
            assert_eq!(bad_inj, 0, "F3 inj 与旧链不逐字节同（m={m}）");
        }
        gpu.close().await.expect("关机");
    }

    /// **W4A8 接线门(零 GPU)**:plan → 声明面(a8 键族 want)→ 前向面
    /// (量化 → a8 GEMM 的节点链)。这条门锁的是"层把 a8 档接对了",
    /// 数值正确性在 kernels 侧已有(§S1d 对拍 + a8 repack 逐位门)。
    #[test]
    fn w4a8_plan_declares_a8_keys_and_emits_quant_then_gemm() {
        use crate::module::{Loadable, LoaderCtx, QuantPlan};
        // marlin_eligible:out%256==0 && k%128==0
        let lin = Linear::new("l.w", 256, 256, QuantPlan::W4A8Awq);

        // ---- ① 声明面:键族与 dtype(设备重排档 = 生产默认) ----
        let ctx = LoaderCtx {
            mtp: false,
            device_repack: true,
            ..Default::default()
        };
        let ops = lin.layout(&ctx);
        let wants: Vec<(String, Dtype)> = ops
            .wants()
            .iter()
            .map(|w| (w.key.clone(), w.dtype))
            .collect();
        let has = |suf: &str, dt: Dtype| wants.iter().any(|(k, d)| k.ends_with(suf) && *d == dt);
        assert!(
            has(".packed_raw", Dtype::U32),
            "设备重排档:B 走原始 packed 源键(U32 位型;经 a8 repack 核);实得 {wants:?}"
        );
        assert!(
            has(".scales_a8", Dtype::F16),
            "scales_a8 = int16 位型塞 F16 槽"
        );
        assert!(has(".zeros_a8", Dtype::U32), "zeros_a8");
        assert!(has(".a8_factor", Dtype::F32), "全局因子(设备标量块)");
        assert!(
            !has(".qweight_a8", Dtype::U32),
            "设备档不得同时要 CPU 版 B(白跑全模重排)"
        );
        // CPU 档换键
        let ctx_cpu = LoaderCtx {
            mtp: false,
            device_repack: false,
            ..Default::default()
        };
        let cpu_keys: Vec<String> = lin
            .layout(&ctx_cpu)
            .wants()
            .iter()
            .map(|w| w.key.clone())
            .collect();
        assert!(
            cpu_keys.iter().any(|k| k.ends_with(".qweight_a8")),
            "CPU 档要 qweight_a8"
        );

        // ---- ② 前向面:量化(quant_int8_row) → a8 GEMM,7 父 ----
        let xs = TensorOps::zeros(Dtype::F16, vec![8, 256]);
        let out = lin.forward_inner(&xs, &crate::env::GgufEnv::default());
        // 外层是窄视图(与 a16 臂同款的 out_dim 裁切)
        let gemm = out.parents.first().expect("窄视图的父 = GEMM").clone();
        match &gemm.op {
            crate::ops::Op::Call { op, .. } => {
                assert_eq!(op.op_id().0, "marlin.w4a8_awq", "a8 臂必须发 w4a8 语义动作")
            }
            other => panic!("期望 Call(MarlinW4A8Awq),实得 {other:?}"),
        }
        assert_eq!(
            gemm.parents.len(),
            7,
            "a8 槽 7 父:q/b/scales/zeros/a_scales/ws/c_tmp"
        );
        // 第一父 = 量化输出(其 op 必须是量化动作)
        let q = gemm.parents[0].clone();
        match &q.op {
            crate::ops::Op::Call { op, .. } => assert_eq!(op.op_id().0, "elems.quant_int8_row_f16"),
            other => panic!("期望量化 Call,实得 {other:?}"),
        }
        assert_eq!(q.dtype, Dtype::I8, "量化出 int8(有符号)");
        // 量化 3 父:x(f16 激活) / mul(设备标量因子) / scales(每轮瞬态)
        assert_eq!(q.parents.len(), 3, "量化槽 3 父:x / mul / scales");
        // 2026-10-26 A-1:`a_scales` 改 `Op::Uninit`(量化核逐 token 全写 ⇒ 不需要
        // memset 零化;省图里一个 memset 节点)。**这条门随实现更新**,别再钉 Zeros。
        assert!(
            matches!(q.parents[2].op, crate::ops::Op::Uninit),
            "a_scales = 引擎按形状分配的瞬态(Op::Uninit,无 memset 节点);实得 {:?}",
            q.parents[2].op
        );
    }

    #[tokio::test]
    async fn native_nt_matmul_matches_host() {
        let w = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // 原生 [2,3] 行主序(out=2, in=3)
        let x = vec![0.5, -1.0, 2.0];
        let mut want = vec![0.0f32; 2];
        for (o, wo) in want.iter_mut().enumerate() {
            *wo = (0..3).map(|i| x[i] * w[o * 3 + i]).sum();
        }

        let mut face = owl_cpu::CpuFace::new();
        let lin = Linear::new("w", 2, 3, QuantPlan::F16);
        let src = HashMap::from([("w".to_string(), w)]);
        crate::interpreters::eval_load(&lin, &mut face, &src, &Default::default())
            .await
            .expect("eval_load");

        let xs = TensorOps::from_host(Dtype::F32, vec![1, 3], &f32b(&x));
        let got = harvest(&mut face, &lin.forward(&xs, &ForwardCtx::minimal(1))).await;
        assert_eq!(got.len(), 2);
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-6, "{g} vs {w}");
        }
    }

    #[tokio::test]
    async fn unloaded_slot_becomes_poison_at_boundary() {
        let mut face = owl_cpu::CpuFace::new();
        let lin = Linear::new("w", 2, 3, QuantPlan::F16);
        let xs = TensorOps::from_host(Dtype::F32, vec![1, 3], &f32b(&[1.0, 2.0, 3.0]));

        let out = lin.forward(&xs, &ForwardCtx::minimal(1));
        assert!(out.is_poisoned(), "未装载槽的声明应立即带毒(随链流动)");
        let err = crate::interpreters::eval_ops(out.step(), &mut face)
            .await
            .unwrap_err();
        assert!(format!("{err:?}").contains("未装载"), "{err:?}");

        let empty: Src = HashMap::new();
        let err = crate::interpreters::eval_load(&lin, &mut face, &empty, &Default::default())
            .await
            .unwrap_err();
        assert!(format!("{err:?}").contains("缺键"), "{err:?}");

        let lin3 = Linear::new("w", 2, 3, QuantPlan::F16);
        let bad_len = HashMap::from([("w".to_string(), vec![1.0; 5])]);
        let err = crate::interpreters::eval_load(&lin3, &mut face, &bad_len, &Default::default())
            .await
            .unwrap_err();
        assert!(format!("{err:?}").contains("元素"), "{err:?}");
    }

    /// HF parity(F.linear = x@W^T;多行 tokens=2;门控 OWL_HF_PARITY=1)
    #[tokio::test]
    async fn parity_matches_hf() {
        if !parity_enabled() {
            skip_note();
            return;
        }
        let (tokens, out_dim, in_dim) = (2usize, 2usize, 3usize);
        let x: Vec<f32> = (0..tokens * in_dim)
            .map(|i| ((i as f32 * 0.53) - 1.2).cos())
            .collect();
        let w: Vec<f32> = (0..out_dim * in_dim)
            .map(|i| (i as f32 * 0.29) - 0.5)
            .collect();
        let xs = TensorOps::from_host(Dtype::F32, vec![tokens, in_dim], &f32b(&x));
        let ctx = ForwardCtx::minimal(tokens);

        let inp = tmp_path("linear_in");
        let outp = tmp_path("linear_out");
        st_write(
            &inp,
            &[
                ("x", &x, vec![tokens, in_dim]),
                ("w", &w, vec![out_dim, in_dim]),
            ],
        );
        let manifest = hf_python(
            "linear.py",
            &[
                inp.to_str().unwrap(),
                outp.to_str().unwrap(),
                &format!(r#"{{"out": {out_dim}, "in": {in_dim}}}"#),
            ],
        );
        eprintln!("[hf manifest] linear: {manifest}");
        let want = st_read(&outp, "y");

        for (face_tag, make) in [("cpu", None), ("gpu", Some(()))] {
            let (_, out) = if make.is_none() {
                let mut face = owl_cpu::CpuFace::new();
                let lin = Linear::new("w", out_dim, in_dim, QuantPlan::F16);
                let src = HashMap::from([("w".to_string(), w.clone())]);
                crate::interpreters::eval_load(&lin, &mut face, &src, &Default::default())
                    .await
                    .expect("eval_load");
                ("cpu", harvest(&mut face, &lin.forward(&xs, &ctx)).await)
            } else {
                let mut gpu = crate::testkit::gpu_client().await;
                let lin = Linear::new("w", out_dim, in_dim, QuantPlan::F16);
                let src = HashMap::from([("w".to_string(), w.clone())]);
                crate::interpreters::eval_load(&lin, &mut gpu, &src, &Default::default())
                    .await
                    .expect("eval_load");
                let o = harvest(&mut gpu, &lin.forward(&xs, &ctx)).await;
                gpu.close().await.expect("server 关机");
                ("gpu", o)
            };
            assert_close(&out, &want, 1e-5, &format!("linear-{face_tag}"));
        }
        owl_shared::file_loader::remove_file(&inp).ok();
        owl_shared::file_loader::remove_file(&outp).ok();
    }

    /// **臂集门**(2026-10-21 env→配置收编):`GgufEnv` 的每一条开关都要
    /// **真的**改变分派 —— 关掉一条 = 落到下一条(纯 host 建树,零设备)。
    ///
    /// 为什么要这条:五个臂原来经 `OWL_GGUF_*` env 读,分布在 five 个
    /// `fn *_arm_enabled()` 里;收编到 `ForwardCtx.env.gguf` 后,若某条
    /// 条件忘了改成新字段,行为会**静默恒开**(A/B 旋钮失效)。
    #[test]
    fn gguf_臂集随配置切换() {
        // 尾核名(DFS 找第一个 Call 节点 —— 根可能是窄视图/包装)
        fn first_call(t: &TensorOps) -> String {
            if let crate::ops::Op::Call { op, .. } = &t.op {
                return op.op_id().0.to_string();
            }
            for p in &t.parents {
                let n = first_call(p);
                if !n.is_empty() {
                    return n;
                }
            }
            String::new()
        }
        let (out_dim, in_dim) = (128usize, 256usize); // Q4_K 块 256 ⇒ 行字节对齐
        let lin = Linear::new("gate_proj", out_dim, in_dim, QuantPlan::Gguf(GgmlTy::Q4K));
        let xs = TensorOps::zeros(Dtype::F16, vec![GGUF_CUBLAS_MIN_M, in_dim]);

        let all = crate::env::GgufEnv::default();
        assert_eq!(
            first_call(&lin.forward_inner(&xs, &all)),
            "gguf.mmq2",
            "缺省第一臂"
        );

        let mut a = all;
        a.mmq2 = false;
        assert_eq!(
            first_call(&lin.forward_inner(&xs, &a)),
            "cublas.gemm_f16_dst",
            "关 mmq2 ⇒ cuBLAS 臂(解量化 + cuBLAS)"
        );

        a.cublas = false;
        assert_eq!(
            first_call(&lin.forward_inner(&xs, &a)),
            "gguf.mmq",
            "关 cuBLAS ⇒ MMQ"
        );

        a.mmq = false;
        assert_eq!(
            first_call(&lin.forward_inner(&xs, &a)),
            "gguf.gemm_smem",
            "关 MMQ ⇒ smem"
        );

        a.smem = false;
        assert_eq!(
            first_call(&lin.forward_inner(&xs, &a)),
            "gguf.gemm_tile",
            "关 smem ⇒ 复用臂"
        );

        a.tile = false;
        assert_eq!(
            first_call(&lin.forward_inner(&xs, &a)),
            "gguf.gemm",
            "全关 ⇒ MMVQ 路(纯 gguf.gemm)"
        );
    }
}

#[cfg(test)]
mod gguf_grp_tests {
    use super::*;

    /// **反饥饿门限**（2026-12-13 W27）：`m ≤ 8` 时 `mmq2_i = 64`，所以
    /// `n < 16×64 = 1024` 的形状单发 CTA 数不足 16 个 ⇒ 让给 MMVQ。
    /// 生产里被这条门踢出 mmq2 的只有 `hc_*_down_inject`（n=256）那一族
    /// （80 发/轮，实测 29.6 → 5.4 µs/发），k/v（n=512）落在组批臂自己的门上。
    #[test]
    fn mmq2_cta_starved_threshold() {
        assert!(gguf_mmq2_cta_starved(4, 256), "hc_down_inject 必须判饥饿");
        assert!(gguf_mmq2_cta_starved(4, 512), "512/64 = 8 CTA 也饥饿");
        assert!(
            !gguf_mmq2_cta_starved(4, 1024),
            "1024/64 = 16 CTA 恰好不饥饿"
        );
        assert!(!gguf_mmq2_cta_starved(4, 2048));
        assert!(gguf_mmq2_cta_starved(1, 512), "m=1 也走同一条门(同一 I)");
        // m ≥ 16 走大 J、I=128，且是**权重复用**的预填档 ⇒ 不判饥饿
        // （2026-12-13：`m=64,n=128` 被误判会让 `gguf_臂集随配置切换` 变红）。
        assert!(!gguf_mmq2_cta_starved(16, 512));
        assert!(!gguf_mmq2_cta_starved(64, 128));
        assert!(!gguf_mmq2_cta_starved(32, 2048));
    }

    /// 同层两个 GGUF Linear 吃同一 xs（b/a、k/v）时，公共 xq 缓存应只留一发
    /// `gguf.quant_act_f16`（否则 `grid.y=m` 每次重读权重 + 每次重量化）。
    #[test]
    fn gguf_xq_cache_hits_within_layer() {
        use crate::module::ForwardCtx;
        fn collect_quant(t: &TensorOps, seen: &mut std::collections::HashSet<u64>, n: &mut usize) {
            if !seen.insert(t.id) { return; }
            if let crate::ops::Op::Call { op, .. } = &t.op {
                if op.op_id().0.to_string() == "gguf.quant_act_f16" { *n += 1; }
            }
            for p in &t.parents { collect_quant(p, seen, n); }
        }
        let b = Linear::new("in_proj_b", 32, 2048, QuantPlan::Gguf(GgmlTy::Q8_0));
        let a = Linear::new("in_proj_a", 32, 2048, QuantPlan::Gguf(GgmlTy::Q8_0));
        let xs = TensorOps::zeros(Dtype::F16, vec![4, 2048]);
        let ctx = ForwardCtx::minimal(4);
        let env = crate::env::GgufEnv::default();
        let yb = b.forward_inner_cached(&xs, &env, Some(&ctx));
        let ya = a.forward_inner_cached(&xs, &env, Some(&ctx));
        let mut seen = std::collections::HashSet::new();
        let mut n = 0usize;
        collect_quant(&yb, &mut seen, &mut n);
        collect_quant(&ya, &mut seen, &mut n);
        assert_eq!(n, 1, "同 xs 的 b/a 应命中同一发 quant_act（实得 {n}）");
    }

    /// 同层两个 **mmq2** Linear 吃同一 xs（GDN `in_proj_qkv` + `in_proj_z`，
    /// 都是 Q5_K）时，DS4 激活量化缓存应只留一发 `gguf.mmq2_quant_ds4`。
    #[test]
    fn gguf_mmq2_xq_cache_hits_within_layer() {
        use crate::module::ForwardCtx;
        fn collect_quant(t: &TensorOps, seen: &mut std::collections::HashSet<u64>, n: &mut usize) {
            if !seen.insert(t.id) { return; }
            if let crate::ops::Op::Call { op, .. } = &t.op {
                if op.op_id().0.to_string() == "gguf.mmq2_quant_ds4" { *n += 1; }
            }
            for p in &t.parents { collect_quant(p, seen, n); }
        }
        let qkv = Linear::new("in_proj_qkv", 8192, 2048, QuantPlan::Gguf(GgmlTy::Q5K));
        let z = Linear::new("in_proj_z", 4096, 2048, QuantPlan::Gguf(GgmlTy::Q5K));
        let xs = TensorOps::zeros(Dtype::F16, vec![4, 2048]);
        let ctx = ForwardCtx::minimal(4);
        let env = crate::env::GgufEnv::default();
        let yq = qkv.forward_inner_cached(&xs, &env, Some(&ctx));
        let yz = z.forward_inner_cached(&xs, &env, Some(&ctx));
        let mut seen = std::collections::HashSet::new();
        let mut n = 0usize;
        collect_quant(&yq, &mut seen, &mut n);
        collect_quant(&yz, &mut seen, &mut n);
        assert_eq!(n, 1, "同 xs 的 qkv/z 应命中同一发 mmq2 ds4 量化（实得 {n}）");
    }

    /// **k/v 组资格**（2026-12-13 W24）：512×2048 Q8_0、m=4 必须过门。
    /// 生产 verify（MTP d3）的 k/v 就是这两个形状 —— 若这段红了，
    /// QSA 层的 k/v 组批会静默回落到逐条（census 里 `grp2` 少 10 发）。
    #[test]
    fn kv_pair_is_group_eligible() {
        let k = Linear::new("k_proj", 512, 2048, QuantPlan::Gguf(GgmlTy::Q8_0));
        let v = Linear::new("v_proj", 512, 2048, QuantPlan::Gguf(GgmlTy::Q8_0));
        assert_eq!(
            k.gguf_group_shape(4),
            Some((GgmlTy::Q8_0, 512, 2048)),
            "k_proj 512×2048 Q8_0 m=4 必须组批可用"
        );
        assert_eq!(v.gguf_group_shape(4), k.gguf_group_shape(4));
        assert!(owl_kernels::family::gguf::mmq2_grp_ok(
            GgmlTy::Q8_0,
            4,
            512,
            2048,
            2
        ));
    }
}
