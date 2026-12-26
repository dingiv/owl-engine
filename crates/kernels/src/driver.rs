//! driver —— 硬件感知算子拾取(REQ-HW-01「算子层 arch 分发表」落地点;
//! 2026-10-01 立项,用户设计:上层描述「要什么算子」,driver 决定
//! 「用哪个、怎么发射」,解释器拿到 pick 后要求 server 发射)。
//!
//! # 职责三件
//!
//! ① **名字单源**:核名的 dtype 后缀、变体选择(bs16/bs32 之类)只住
//!    本模块 —— 上层(models)不得拼写核名字符串、不得 `Box::leak` 拼名
//!    (gname/leak_name 由此绝迹);
//! ② **拾取**:按 (硬件档, dtype, 形状) 产出 [`KernelPick`]——名 +
//!    grid/block/smem;上层描述语义,参数推导住这里;
//! ③ **代际准入**:按 (ISA 族 × 代际 × spec 形状) 判"这核该不该在本卡跑"
//!    —— 规则表 `crate::admit`,出口 [`KernelPick::admit`](判据不散在调用点);
//! ④ **参数推导**:契约公式进代码(paged v1 的 smem 契约、delta_dec 的
//!    kd 项……)——硬编码参数事故面(smem 手抄越界、页配对错配,三次
//!    立案)在此结构性封死:调用点传形状,pick 出参数,错配 = 单测红,
//!    不再有「难以察觉」。
//!
//! # 渐进纪律(不一口吃成胖子)
//!
//! - 登记表(models `kernel::REGISTRY`,名字→源+签名,执行面验证)暂留
//!   models;models 侧耦合测试保证本模块产出的每个名字 ∈ 登记表 ——
//!   漂移在 CI 红灯,不在 GPU 上胡言;
//! - 硬件感知:arch 由引擎 boot 经 iface `device_arch()`(CC 属性查询)取得,
//!   经 [`OpEnv`] 必传参进入;代际表 = `crate::arch`(与 `build.rs` 同一份源),
//! - 迁移按族推进(gdn → attention → rope/embedding),每族对拍锚 +
//!   `OWL_GPU_PROF` 分账验收(算子集合不变,只换拾取方式)。
//!
//! # 被动律(charter 级,2026-10-01 用户立规)
//!
//! **kernels 无 I/O、无探测、无环境自取** —— 硬件感知发生在引擎侧
//! (boot 时一次),经 [`OpEnv`] 必传参进入;driver 收到「三零系」就按
//! 三零系选。`Hw::detect()` 之类探测入口永不进入本 crate:上层必须
//! 叫得动、决定得了。环境类型随 iface `DeviceClient::op_env` 下发。
//!
//! # 依赖立场
//!
//! 本模块零依赖(models 引 `sources` 不拖链接的同律):`DType` 是本模块
//! 自有最小枚举,与 owl-iface `contract::Dtype` 的转换在 models 侧完成
//! —— 契约类型不过 kernels,零依赖纪律不破。
//!
//! `Arch` 复用 crate 根的 REQ-HW-01 枚举(单一分发表键,不另立)。

// ============================================================================
// §1 硬件档
// ============================================================================

// 硬件画像(拾取的全部依据;随感知手段升级扩充字段)。
// `Arch` 复用 crate 根枚举(REQ-HW-01 单一分发表键)。
// 构造权在引擎侧(boot 感知;kernels 零探测 —— 被动律)。
// ============================================================================
// §2 值类型
// ============================================================================

/// dtype(driver 自有最小集;按需加臂)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F16,
    F32,
    /// BF16(E5-DF3 同日十四;DFlash2 草稿路径 BF16 化分派臂)
    BF16,
    /// 装载域 ct packed(U32;owl_ct_repack_u32)
    U32,
    /// **FP8 · e4m3**(1B;与 e5m2 并列 —— 不是"FP8"一个东西)
    F8E4M3,
    /// **FP8 · e5m2**(1B)
    F8E5M2,
    /// **INT8**(1B;有符号 —— 与 fp8 不同族)
    I8,
    /// **字节承载**(**仅限真正不透明**的字节块;2026-10-16 收窄:
    /// fp8/int8 必须点名 `F8E4M3`/`I8`,不许用 U8 兜)
    U8,
}

/// pick 三件的中间形态(const 构造友好)
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub grid: (u32, u32, u32),
    pub block: (u32, u32, u32),
    pub smem: u32,
}

/// 语义算子身份证(model 层语义词表的值类型;内容 = 语义名空间,
/// 非 kernel 实现名 —— 实现名由 [`resolve`] 按环境推导)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OpId(pub &'static str);

/// **执行环境词汇**(2026-10-29 反置:定义已搬 `owl_iface::contract_vocab`)。
pub use owl_iface::contract_vocab::{Hw, OpEnv};

/// 一次拾取请求(解释器 → driver;全部只读引用,零 I/O)
pub struct OpReq<'a> {
    pub op: OpId,
    pub env: &'a OpEnv,
    pub dt: DType,
    /// 输入张量形状(按 args 序;部分 op 的 grid/smem 从形状推导)
    pub shapes: &'a [Vec<usize>],
    /// 拾取推导常数(层语义几何:kd/vd/batch…;**非核参数**,不进签名,
    /// 序 = 各族函数文档)
    pub aux: &'a [usize],
    /// 标量参数槽(含于核签名的那些;U64/I32 折 i64)
    pub scalars: &'a [i64],
}

/// 拾取唯一入口(解释器的算子服务;纯函数,被动律)
///
/// 内部 = 实现分派表:新算子 = 新臂(+ 族函数 + 登记表条目),解释器
/// 与 model 层零改动。未知 OpId = 编程错误,panic 带词表提示
/// (与登记表 `source()` 同纪律)。
pub fn resolve(req: OpReq) -> KernelPick {
    let dt = req.dt;
    let ax = |i: usize| -> usize {
        *req.aux.get(i).unwrap_or_else(|| {
            panic!(
                "driver::resolve(\"{}\"): aux[{i}] 越界(aux len = {})",
                req.op.0,
                req.aux.len()
            )
        })
    };
    let pick = match req.op.0 {
        "gdn.gating_g" => gdn::gating_g(dt),
        "gdn.gates" => gdn::gates(dt),
        "gdn.gates_packed" => gdn::gates_packed(dt),
        "gdn.l2norm" => gdn::l2norm(dt, ax(0)),
        "gdn.conv_upd" => gdn::conv_upd(dt),
        "gdn.conv_upd_dual" => gdn::conv_upd_dual(dt),
        "gdn.delta_dec" => gdn::delta_dec(dt, ax(3), ax(0), ax(1), ax(2)), // aux = [batch, nv, kd, vd]
        "gdn.decode_step" => gdn::decode_step(dt, ax(0), ax(1), ax(2), ax(3)), // aux = [batch, nv, kd, vd]
        "gdn.decode_step_v2" => gdn::decode_step_v2(dt, ax(0), ax(1), ax(2), ax(3)),
        "gdn.conv_replay3" => gdn::conv_replay3(req.scalars),
        "gdn.conv_l2" => gdn::conv_l2(req.scalars),
        "gdn.conv3" => gdn::conv3(req.scalars),
        "gdn.conv_fwd" => gdn::conv_fwd(
            dt,
            ax(0),
            // N1(2026-10-14):t 维并行 ⇒ picker 需要 tokens(x 实到行数 = shapes[0][0])
            // 与 batch(标量槽 0);旧版只吃 d ⇒ 核内对 t 顺序扫描、批 1 时仅 8/8/24 CTA。
            req.shapes.first().map(|s| s.first().copied().unwrap_or(0)).unwrap_or(0),
            req.scalars.first().map(|b| (*b).max(0) as usize).unwrap_or(1),
        ),
        // aux = [nv, kd, vd, batch]；tokens 取 x 实到行数（挑「lane=列」体用，2026-12-13）
        "gdn.recurrence_varlen_gqa" => gdn::recurrence_varlen_gqa(
            dt,
            ax(2),
            ax(0),
            ax(1),
            ax(3),
            req.shapes.first().map(|s| s.first().copied().unwrap_or(0)).unwrap_or(0),
        ),
        // aux = [vd, nv, batch, kd]；tokens 同上（fold 的 m1）
        "gdn.recurrence4" => gdn::recurrence4(
            dt,
            ax(0),
            ax(1),
            ax(2),
            ax(3),
            req.shapes.first().map(|s| s.first().copied().unwrap_or(0)).unwrap_or(0),
        ),
        "gdn.norm_act" => gdn::norm_act(dt, ax(0), ax(1), ax(2)), // aux = [rows, value_dim, group_size]
        // foreign 家族臂(2026-10-12 用户律:gdn 两臂入词表,与 native 同一
        // Call 通道;名字 = family 单源,发射配置 = FOREIGN 哨兵直通)
        "gguf.gemm" => gguf::gemm(
            crate::family::gguf::GgmlTy::from_code(ax(0) as u32)
                .unwrap_or_else(|| panic!("driver::resolve(\"gguf.gemm\"): 未知 ggml 型码 {}", ax(0))),
            ax(1),
            ax(2),
        ),
        // Q8_0 MMVQ + scale_silu epilogue（HC down）：同 aux = [ty, m, n]
        "gguf.gemm_scale_silu" => gguf::gemm_scale_silu(
            crate::family::gguf::GgmlTy::from_code(ax(0) as u32)
                .unwrap_or_else(|| panic!("driver::resolve(\"gguf.gemm_scale_silu\"): 未知 ggml 型码 {}", ax(0))),
            ax(1),
            ax(2),
        ),
        // 同上：CTA 内双 K 半段（verify HC down）
        "gguf.gemm_scale_silu_ks2" => gguf::gemm_scale_silu_ks2(
            crate::family::gguf::GgmlTy::from_code(ax(0) as u32)
                .unwrap_or_else(|| panic!("driver::resolve(\"gguf.gemm_scale_silu_ks2\"): 未知 ggml 型码 {}", ax(0))),
            ax(1),
            ax(2),
        ),
        // **prefill 复用臂**(W-2):同 aux = [ty, m, n];网格按 `TILE_MT` 切 token 窗
        "gguf.gemm_tile" => gguf::gemm_tile(
            crate::family::gguf::GgmlTy::from_code(ax(0) as u32)
                .unwrap_or_else(|| panic!("driver::resolve(\"gguf.gemm_tile\"): 未知 ggml 型码 {}", ax(0))),
            ax(1),
            ax(2),
        ),
        // **行窗解量化**(W-2d):aux = [ty, rows, k]
        "gguf.dequant_range" => gguf::dequant_range(
            crate::family::gguf::GgmlTy::from_code(ax(0) as u32)
                .unwrap_or_else(|| panic!("driver::resolve(\"gguf.dequant_range\"): 未知 ggml 型码 {}", ax(0))),
            ax(1),
            ax(2),
        ),
        // **内维列序 gather**(W-2e):aux = [rows](k 走标量槽;几何只吃 rows)
        "gguf.gather_cols" => gguf::gather_cols(ax(0)),
        // **激活量化 → q8_1_mmq**(W-2f):aux = [m, k](几何只吃这两个)
        "gguf.mmq2_quant_ds4" => gguf::mmq2_quant(true, false, ax(0), ax(1)),
        "gguf.mmq2_quant_d4" => gguf::mmq2_quant(false, false, ax(0), ax(1)),
        "gguf.mmq2_quant_d4_tiled" => gguf::mmq2_quant_d4_tiled(ax(0), ax(1)),
        "gguf.mmq2_quant_ds4_bf16" => gguf::mmq2_quant(true, true, ax(0), ax(1)),
        "gguf.mmq2_quant_d4_bf16" => gguf::mmq2_quant(false, true, ax(0), ax(1)),
        "gguf.silu_mul_quant_mmq2_d4" => gguf::silu_mul_quant_mmq2_d4(ax(0), ax(1)),
        // **head 版 int8-MMA MMQ**(W-2f):aux = [ty, m, n](J 由 m 定)
        "gguf.mmq2" => gguf::mmq2(
            crate::family::gguf::GgmlTy::from_code(ax(0) as u32)
                .unwrap_or_else(|| panic!("driver::resolve(\"gguf.mmq2\"): 未知 ggml 型码 {}", ax(0))),
            ax(1),
            ax(2),
        ),
        // Q8_0 J=8 双组 split-K：同 aux = [ty, m, n]
        "gguf.mmq2_q8_0_j8_dual" => gguf::mmq2_q8_0_j8_dual(
            crate::family::gguf::GgmlTy::from_code(ax(0) as u32).unwrap_or_else(|| {
                panic!(
                    "driver::resolve(\"gguf.mmq2_q8_0_j8_dual\"): 未知 ggml 型码 {}",
                    ax(0)
                )
            }),
            ax(1),
            ax(2),
        ),
        // Q8_0 J=8 组2 + split-K：aux = [ty, m, n, n_mats]（n_mats=2）
        "gguf.group_q8_0_dual" => gguf::group_q8_0_dual(
            crate::family::gguf::GgmlTy::from_code(ax(0) as u32).unwrap_or_else(|| {
                panic!(
                    "driver::resolve(\"gguf.group_q8_0_dual\"): 未知 ggml 型码 {}",
                    ax(0)
                )
            }),
            ax(1),
            ax(2),
        ),
        // Q5_K J=8 双矩阵单发：aux = [ty, m, n1, n2]
        "gguf.mmq2_q5k_pair_ld" => gguf::mmq2_q5k_pair_ld(
            crate::family::gguf::GgmlTy::from_code(ax(0) as u32).unwrap_or_else(|| {
                panic!(
                    "driver::resolve(\"gguf.mmq2_q5k_pair_ld\"): 未知 ggml 型码 {}",
                    ax(0)
                )
            }),
            ax(1),
            ax(2),
            ax(3),
        ),
        // **HC up(Q6_K)+mix+inject+xq 单核**（2026-12-23）：aux = [t, h]
        "gguf.hc_up_mix_q6k_f16" => gguf::hc_up_mix_q6k_f16(ax(0), ax(1)),
        // **异构组批**（W26）：aux = [ty, m, k, max_n, n_mats]
        "gguf.group_hetero" => gguf::group_hetero(
            crate::family::gguf::GgmlTy::from_code(ax(0) as u32).unwrap_or_else(|| {
                panic!(
                    "driver::resolve(\"gguf.group_hetero\"): 未知 ggml 型码 {}",
                    ax(0)
                )
            }),
            ax(1),
            ax(2),
            ax(3),
            ax(4),
        ),
        // **同输入组批一发**（W24）：aux = [ty, m, n, n_mats]
        "gguf.group_gemm" => gguf::group_gemm(
            crate::family::gguf::GgmlTy::from_code(ax(0) as u32).unwrap_or_else(|| {
                panic!(
                    "driver::resolve(\"gguf.group_gemm\"): 未知 ggml 型码 {}",
                    ax(0)
                )
            }),
            ax(1),
            ax(2),
            ax(3),
        ),
        // **PAIR MMVQ**（Strata 照抄）：aux = [ty, m, n, n_mats]
        "gguf.group_pair_q8_0" => gguf::group_pair_q8_0(
            crate::family::gguf::GgmlTy::from_code(ax(0) as u32).unwrap_or_else(|| {
                panic!(
                    "driver::resolve(\"gguf.group_pair_q8_0\"): 未知 ggml 型码 {}",
                    ax(0)
                )
            }),
            ax(1),
            ax(2),
            ax(3),
        ),
        // cuBLAS 写列窗(foreign;形状 = FOREIGN 哨兵,server 家族 runtime 自管)
        "cublas.gemm_f16_dst" => KernelPick {
            name: crate::family::cublas::GEMM_F16_DST,
            shape: FOREIGN,
        },
        // **smem 复用臂**(W-2b):同 aux = [ty, m, n];几何按 MT/NT 切窗 + 大 smem
        "gguf.gemm_smem" => gguf::gemm_smem(
            crate::family::gguf::GgmlTy::from_code(ax(0) as u32)
                .unwrap_or_else(|| panic!("driver::resolve(\"gguf.gemm_smem\"): 未知 ggml 型码 {}", ax(0))),
            ax(1),
            ax(2),
        ),
        // **官方 MMQ**(W-2c):同 aux = [ty, m, n];几何 = {x=4,y=32,nwarps=4}
        "gguf.mmq" => gguf::mmq(
            crate::family::gguf::GgmlTy::from_code(ax(0) as u32)
                .unwrap_or_else(|| panic!("driver::resolve(\"gguf.mmq\"): 未知 ggml 型码 {}", ax(0))),
            ax(1),
            ax(2),
        ),
        // aux = [rows, k_padded](网格从它们算;与 gemm 的 aux = [ty, m, n] 区分)
        // 两个 op_id 各一档:输出恒 U8 ⇒ `dt` 载不了输入档(与 QuantInt8Row* 同律)
        "gguf.quant_act_f16" => gguf::quant_act(DType::F16, ax(0), ax(1)),
        "gguf.quant_act_bf16" => gguf::quant_act(DType::BF16, ax(0), ax(1)),
        // **专家 MMA 列内循环版**（P7）:aux = [ty, rows, m_pad, slots, j]
        "gguf.expert_mmq_jt" => gguf::expert_mmq_jt(
            crate::family::gguf::GgmlTy::from_code(ax(0) as u32).unwrap_or_else(|| {
                panic!("driver::resolve(\"gguf.expert_mmq_jt\"): 未知 ggml 型码 {}", ax(0))
            }),
            ax(1),
            ax(2),
            ax(3),
            ax(4),
        ),
        // **专家 MMA 多 J 分档档**（2026-12-13 W14）:aux = [ty, rows, m_pad, slots]
        "gguf.expert_mmq_jtb" => gguf::expert_mmq_jtb(
            crate::family::gguf::GgmlTy::from_code(ax(0) as u32).unwrap_or_else(|| {
                panic!("driver::resolve(\"gguf.expert_mmq_jtb\"): 未知 ggml 型码 {}", ax(0))
            }),
            ax(1),
            ax(3),
        ),
        // **专家 MMA 档**（2026-12-13 W3）:aux = [ty, rows, m_pad, slots, j]
        "gguf.expert_mmq" => gguf::expert_mmq(
            crate::family::gguf::GgmlTy::from_code(ax(0) as u32).unwrap_or_else(|| {
                panic!("driver::resolve(\"gguf.expert_mmq\"): 未知 ggml 型码 {}", ax(0))
            }),
            ax(1),
            ax(2),
            ax(3),
            ax(4),
        ),
        // **专家 GEMM（per-entry 档，decode）**:aux = [ty, entries, rows]
        "gguf.expert_gemm_entry" => gguf::expert_gemm_entry(
            crate::family::gguf::GgmlTy::from_code(ax(0) as u32).unwrap_or_else(|| {
                panic!("driver::resolve(\"gguf.expert_gemm_entry\"): 未知 ggml 型码 {}", ax(0))
            }),
            ax(1),
            ax(2),
        ),
        // **专家 GEMM（dispatch 序 per-entry 档）**:aux = [ty, entries, rows]
        // 槽号由核内 `upper_bound(off, entry)` 得出 ⇒ 与 grouped 档**同 aux 编码**。
        "gguf.expert_gemm_disp" => gguf::expert_gemm_disp(
            crate::family::gguf::GgmlTy::from_code(ax(0) as u32).unwrap_or_else(|| {
                panic!("driver::resolve(\"gguf.expert_gemm_disp\"): 未知 ggml 型码 {}", ax(0))
            }),
            ax(1),
            ax(2),
        ),
        // **gate|up 一发（silu + 量化烘在内）**（2026-12-13 W23）：aux = [ty, entries, rows]
        "gguf.expert_gemm_gu_entry" => gguf::expert_gemm_gu_entry(
            crate::family::gguf::GgmlTy::from_code(ax(0) as u32).unwrap_or_else(|| {
                panic!(
                    "driver::resolve(\"gguf.expert_gemm_gu_entry\"): 未知 ggml 型码 {}",
                    ax(0)
                )
            }),
            ax(1),
            ax(2),
        ),
        "gguf.expert_gemm_gu_disp" => gguf::expert_gemm_gu_disp(
            crate::family::gguf::GgmlTy::from_code(ax(0) as u32).unwrap_or_else(|| {
                panic!(
                    "driver::resolve(\"gguf.expert_gemm_gu_disp\"): 未知 ggml 型码 {}",
                    ax(0)
                )
            }),
            ax(1),
            ax(2),
        ),
        // **专家 GEMM**（2026-12-13；槽间接 MMVQ）:aux = [ty, entries, rows]
        "gguf.expert_gemm" => gguf::expert_gemm(
            crate::family::gguf::GgmlTy::from_code(ax(0) as u32).unwrap_or_else(|| {
                panic!("driver::resolve(\"gguf.expert_gemm\"): 未知 ggml 型码 {}", ax(0))
            }),
            ax(1),
            ax(2),
        ),
        // tiled 变体(v-head 列序;表 = `blk.N.ssm_out.perm` 虚拟键)
        "gguf.quant_act_f16_tiled" => gguf::quant_act_tiled(DType::F16, ax(0), ax(1)),
        "gguf.quant_act_bf16_tiled" => gguf::quant_act_tiled(DType::BF16, ax(0), ax(1)),
        "gguf.dequant_rows" => gguf::dequant_rows(
            crate::family::gguf::GgmlTy::from_code(ax(0) as u32)
                .unwrap_or_else(|| panic!("driver::resolve(\"gguf.dequant_rows\"): 未知 ggml 型码 {}", ax(0))),
            ax(1),
            ax(2),
        ),
        "gdn.chunked_delta" => gdn::chunked_delta(),
        "gdn.scalar_delta" => gdn::scalar_delta(),
        // PLE(n-gram embedding 侧通道;host FP8 表 UVA 查表 + gate/conv)
        "ple.gate" => ple::gate(dt, ax(0), ax(1)),          // aux = [T, hc]
        "ple.conv_prefill" => ple::conv_prefill(dt, ax(0)), // aux = [C]
        "ple.conv_prefill_spec" => ple::conv_prefill_spec(dt, ax(0)),
        "ple.conv_step" => ple::conv_step(dt, ax(0), ax(1)), // aux = [C, B]
        "spec.accept_greedy" => spec::accept_greedy(),
        // NVFP4 块缩放 GEMM(foreign:家族 runtime 直发 FFI;FOREIGN 哨兵)
        // — 选不选它 = **调用方(层)** 按 `caps.fp4_blockscale && m ≥ 128` 决定,
        //   本处只做"语义名 → 核名"的解析(与 comm/gdn 同形)。
        "nvfp4.gemm" => KernelPick {
            name: crate::family::nvfp4::GEMM,
            shape: FOREIGN,
        },
        // NVFP4 **装载期权重打包**(2026-10-28 M7;与 `ct_repack` 同律:
        // 装载域的重排/量化也要按名选核;FOREIGN 哨兵 ⇒ 族 runtime 自持几何)
        "nvfp4.pack_weight" => KernelPick {
            name: crate::family::nvfp4::PACK_WEIGHT,
            shape: FOREIGN,
        },
        // 通信族(TP2 S4;dtype ⇒ 三实例之一;族 runtime 自持单 block 几何 —— FOREIGN 哨兵)
        "comm.ar_stage" => KernelPick { name: crate::family::comm::stage_entry(dt), shape: FOREIGN },
        "comm.ar_reduce" => KernelPick { name: crate::family::comm::reduce_entry(dt), shape: FOREIGN },
        "ops.sigmoid" => ops::sigmoid(dt),
        "ops.add" => ops::add(dt),
        "ops.mul" => ops::mul(dt),
        "ops.silu" => ops::silu(dt),
        "ops.rmsnorm" => ops::rmsnorm(dt, req.shapes),
        "ops.rmsnorm_strided" => ops::rmsnorm_strided(dt, req.shapes, req.aux),
        // 4 流 rmsnorm 直写拼接(Qwen4 HC;网格 = (rows, 4)、block/smem 与 rmsnorm 同源)
        "ops.rmsnorm_concat4" => ops::rmsnorm_concat4(dt, req.shapes),
        // 视觉塔族(2026-10-15;网格 = 一行一块 ⇒ 需要 x 的行数)
        "vis.add_layernorm" => vis::add_layernorm(
            dt,
            req.shapes.first().map(|s| s.first().copied().unwrap_or(0)).unwrap_or(0),
        ),
        "vis.layernorm" => vis::layernorm(
            dt,
            req.shapes.first().map(|s| s.first().copied().unwrap_or(0)).unwrap_or(0),
        ),
        "vis.gelu_tanh" => vis::gelu(dt, true),
        "vis.gelu_erf" => vis::gelu(dt, false),
        "vis.bias_add" => vis::bias_add(
            dt,
            req.shapes.first().map(|s| s.first().copied().unwrap_or(0)).unwrap_or(0),
        ),
        // 行数取 **idx 张量**(父序 = table, idx, wts)的 shapes[1][0]
        "vis.pos_embed" => vis::pos_embed(
            dt,
            req.shapes.get(1).map(|s| s.first().copied().unwrap_or(0)).unwrap_or(0),
        ),
        // q 的 shapes[0] = [rows, heads, head_dim];标量槽 = [rows, heads, head_dim, n_seq]
        // **分流(2026-10-15 用户裁决:别自写算子;2026-10-23 统一 FA2)**:
        // f16 + hd64/72 → vLLM FA2 varlen;均用 cu_seqlens 支持单图/多图。
        // 其余(f32 锚/小形状)⇒ native 臂。
        // 行数取 h 的 shapes[0] = [L, D](VLM 注入)
        "vis.image_scatter" => vis::image_scatter(
            dt,
            req.shapes.first().map(|s| s.first().copied().unwrap_or(0)).unwrap_or(0),
        ),
        "vis.qkv_split_rope" => vis::qkv_split_rope(
            dt,
            req.shapes.first().map(|s| s.first().copied().unwrap_or(0)).unwrap_or(0),
        ),
        "vis.attn_full" => {
            let q = req.shapes.first().cloned().unwrap_or_default();
            let n_seq = req.scalars.get(3).copied().unwrap_or(1);
            vis::attn_full(
                dt,
                q.first().copied().unwrap_or(0),
                q.get(1).copied().unwrap_or(0),
                q.get(2).copied().unwrap_or(0),
                n_seq,
            )
        }
        "attn.k0_write" => attn::k0_write(dt, ax(0)),
        "attn.k0_write_fp8" => attn::k0_write_fp8(ax(0)), // B6.2:f16 入 → e4m3 池(ax=tokens)
        "attn.k0_write_knhd" => attn::k0_write_knhd(dt, ax(0)),
        "attn.k0_write_fp8_knhd" => attn::k0_write_fp8_knhd(ax(0)),
        "attn.k0_write_fp8_bf16" => attn::k0_write_fp8_bf16(ax(0)), // B6:bf16 入 → e4m3 池
        "attn.k0_write_int8_k_only" => attn::k0_write_int8_k_only(ax(0), ax(1)), // aux=[tokens,hkv]
        "attn.quant_int8_qk" => attn::quant_int8_qk(ax(0)), // aux=[rows=T*Hq]
        "attn.v_pack_int8_prefill" => attn::v_pack_int8_prefill(ax(0), ax(1), ax(2)), // aux=[T,hkv,page]
        "attn.v_append_int8_paged" => attn::v_append_int8_paged(ax(0), ax(1)), // aux=[T,hkv]
        "attn.int8_prefill_paged" => attn::int8_prefill_paged(ax(0), ax(1)), // aux=[T,hq]
        "attn.int8_prefill_paged_f16pv" => attn::int8_prefill_paged_f16pv(ax(0), ax(1)), // aux=[T,hq]
        "attn.int8_prefill_split" => attn::int8_prefill_split(ax(0), ax(1), ax(2)),
        "attn.int8_prefill_reduce" => attn::int8_prefill_reduce(ax(0), ax(1), ax(2)),
        "attn.int8_decode_paged" => attn::int8_decode_paged(ax(0), ax(1)), // aux=[B,hq]
        "attn.int8_decode_split" => attn::int8_decode_split(ax(0), ax(1), ax(2)), // aux=[B,hq,nparts]
        "attn.int8_decode_gqa_tc" => attn::int8_decode_gqa_tc_split(ax(0), ax(2), ax(3)), // aux=[B,hq,hkv,nparts]
        "attn.int8_decode_pth_pc" => attn::int8_decode_pth_pc_split(ax(0), ax(2), ax(3)), // aux=[B,hq,hkv,nparts]
        "attn.int8_decode_pth2_pc" => attn::int8_decode_pth2_pc_split(ax(0), ax(2), ax(3)), // aux=[B,hq,hkv,nparts]
        "attn.int8_decode_pth4_pc" => attn::int8_decode_pth4_pc_split(ax(0), ax(2), ax(3)), // aux=[B,hq,hkv,nparts]
        "attn.int8_decode_reduce" => attn::int8_decode_reduce(ax(0), ax(1)), // aux=[B,hq]
        "attn.paged_decode" => attn::paged_decode_v1(req.env, dt, ax(0), ax(1), ax(2), ax(3)), // aux = [hd, hq, hkv, nb]
        "attn.paged_decode_v2" => {
            // aux = [hd, hq, hkv, nb, nparts];页配对律同 v1(谓词单源)
            attn::paged_decode_v2(req.env, dt, ax(0), ax(1), ax(2), ax(3), ax(4))
        }
        "attn.paged_decode_v2_fp8" => {
            // B6.1:fp8 e4m3 KV 读变体(形状契约同 f16;页配对律同源)
            attn::paged_decode_v2_fp8(req.env, dt, ax(0), ax(1), ax(2), ax(3), ax(4))
        }
        "attn.paged_decode_v2_fp8_seq" => {
            // §三十一:verify 8 伪序列(grid.y = seqs;aux 末位 = seqs)
            attn::paged_decode_v2_fp8_seq(req.env, dt, ax(0), ax(1), ax(2), ax(3), ax(4), ax(5))
        }
        "attn.paged_decode_v2_seq" => {
            // f16 兑底臂(seqs 参数化;同上)
            attn::paged_decode_v2_seq(req.env, dt, ax(0), ax(1), ax(2), ax(3), ax(4), ax(5))
        }
        "attn.paged_decode_v2_knhd" => {
            attn::paged_decode_v2_knhd(req.env, dt, ax(0), ax(1), ax(2), ax(3), ax(4))
        }
        "attn.paged_decode_v2_fp8_knhd" => {
            attn::paged_decode_v2_fp8_knhd(req.env, dt, ax(0), ax(1), ax(2), ax(3), ax(4))
        }
        "attn.paged_decode_v2_fp8_seq_knhd" => {
            attn::paged_decode_v2_fp8_seq_knhd(req.env, dt, ax(0), ax(1), ax(2), ax(3), ax(4), ax(5))
        }
        "attn.paged_decode_v2_seq_knhd" => {
            attn::paged_decode_v2_seq_knhd(req.env, dt, ax(0), ax(1), ax(2), ax(3), ax(4), ax(5))
        }
        "attn.paged_v2_reduce" => {
            // aux = [hd, hq, nparts, seqs](E16:核 seq_idx=blockIdx.y,
            // grid.y = seqs;decode 单序 = 1)
            attn::paged_v2_reduce(dt, ax(0), ax(1), ax(2), ax(3))
        }
        "attn.paged_prefill" => attn::paged_prefill(req.env, dt, ax(0), ax(1), ax(2), ax(3)), // aux = [hd, hkv, hq, tokens]
        "attn.paged_prefill_fp8" => attn::paged_prefill_fp8(req.env, dt, ax(0), ax(1), ax(2), ax(3)), // B6.3 fp8 读变体
        "attn.chunked_prefill_knhd" => attn::paged_prefill_knhd(req.env, dt, ax(0), ax(1), ax(2), ax(3)),
        "attn.chunked_prefill_fp8_knhd" => attn::paged_prefill_fp8_knhd(req.env, dt, ax(0), ax(1), ax(2), ax(3)),
        "attn.prefill_split" => {
            // aux = [hd, hkv, hq, tokens, nparts](ctx_base 走核参数槽,层侧传入)
            let (hd, hkv, hq, tokens, nparts) = (ax(0), ax(1), ax(2), ax(3), ax(4));
            attn::prefill_split(req.env, dt, hd, hkv, hq, tokens, nparts)
        }
        "attn.prefill_split_fp8kv" => {
            // aux 同 prefill_split;fp8 e4m3 KV 直读(2026-10-12 修雷 + 读量减半)
            let (hd, hkv, hq, tokens, nparts) = (ax(0), ax(1), ax(2), ax(3), ax(4));
            attn::prefill_split_fp8kv(req.env, dt, hd, hkv, hq, tokens, nparts)
        }
        "attn.prefill_split_knhd" => {
            let (hd, hkv, hq, tokens, nparts) = (ax(0), ax(1), ax(2), ax(3), ax(4));
            attn::prefill_split_knhd(req.env, dt, hd, hkv, hq, tokens, nparts)
        }
        "attn.prefill_split_fp8_knhd" => {
            let (hd, hkv, hq, tokens, nparts) = (ax(0), ax(1), ax(2), ax(3), ax(4));
            attn::prefill_split_fp8kv_knhd(req.env, dt, hd, hkv, hq, tokens, nparts)
        }
        "attn.prefill_split_reduce" => {
            // aux = [tokens, hq]
            attn::prefill_split_reduce(dt, ax(0), ax(1))
        }
        "attn.naive_decode" => attn::naive_decode(dt),
        "attn.gate_mul" => attn::gate_mul(dt),
        "attn.head_gate_expand" => attn::head_gate_expand(dt),
        // AWQ 装载期反量化：aux = [out_rows, k]（grid = ceil(out_rows*k/8, 256)）
        "elems.awq_dequant_u4_g32_f16" => elems::awq_dequant_u4_g32_f16(ax(0), ax(1)),
        "elems.gemv_dual" => {
            // aux = [rows_b, rows_a, cols, tokens]
            elems::gemv_dual(dt, ax(0), ax(1), ax(2), ax(3))
        }
        // aux = [rows, cols, tokens](P1.5-a:int8 权重 lm_head)
        "elems.gemv_i8w_bf16" => elems::gemv_i8w_bf16(ax(0), ax(1), ax(2)),
        "elems.gemv_i8w_f16" => elems::gemv_i8w(ax(0), ax(1), ax(2)),
        // W8A8 head:aux = [tokens, cols] / [rows, cols, tokens]
        "elems.quant_i8_act_scale_f16" => {
            elems::quant_i8_act_scale_f16(ax(0), ax(1))
        }
        "elems.quant_i8_act_scale_bf16" => {
            elems::quant_i8_act_scale_bf16(ax(0), ax(1))
        }
        "elems.quant_i8_act_q_f16" => elems::quant_i8_act_q_f16(ax(0), ax(1)),
        // 视觉塔 int8:反量化尾巴；aux = [tokens, rows]
        "elems.i8_gemm_deq_f16" => elems::i8_gemm_deq_f16(ax(0), ax(1)),
        // 视觉塔 int8:CUTLASS GEMM(foreign;形状 = FOREIGN 哨兵,家族 runtime 自管)
        "cublas.i8_gemm_c32" => KernelPick {
            name: crate::family::i8_cutlass::I8_GEMM_C32,
            shape: FOREIGN,
        },
        "elems.quant_i8_act_q_bf16" => elems::quant_i8_act_q_bf16(ax(0), ax(1)),
        "elems.gemv_i8w_a8_f16" => elems::gemv_i8w_a8_f16(ax(0), ax(1), ax(2)),
        "elems.gemv_i8w_a8_bf16" => elems::gemv_i8w_a8_bf16(ax(0), ax(1), ax(2)),
        "elems.gemm_i8w_a8_tc_f16" => {
            elems::gemm_i8w_a8_tc_f16(ax(0), ax(1), ax(2))
        }
        "elems.gemm_i8w_a8_tc_bf16" => {
            elems::gemm_i8w_a8_tc_bf16(ax(0), ax(1), ax(2))
        }
        "elems.gemm_i8w_a16_tc_f16" => {
            elems::gemm_i8w_a16_tc_f16(ax(0), ax(1), ax(2))
        }
        "elems.gemm_i8w_a16_tc32_f16" => {
            elems::gemm_i8w_a16_tc32_f16(ax(0), ax(1), ax(2))
        }
        "elems.gemm_i8w_a16_tc_bf16" => {
            elems::gemm_i8w_a16_tc_bf16(ax(0), ax(1), ax(2))
        }
        "elems.gemm_i8w_a16_tc_mt_f16" => {
            elems::gemm_i8w_a16_tc_mt_f16(ax(0), ax(1), ax(2))
        }
        "elems.gemm_i8w_a16_tc_mt_bf16" => {
            elems::gemm_i8w_a16_tc_mt_bf16(ax(0), ax(1), ax(2))
        }
        "elems.gemm_f8w_a16_tc_mt_f16" => {
            elems::gemm_f8w_a16_tc_mt_f16(ax(0), ax(1), ax(2))
        }
        "elems.gemm_f8w_lin_a16_tc_mt_f16" => {
            elems::gemm_f8w_lin_a16_tc_mt_f16(ax(0), ax(1), ax(2))
        }
        "elems.gemm_f8w_lin_a16_tc_mt_bf16" => {
            elems::gemm_f8w_lin_a16_tc_mt_bf16(ax(0), ax(1), ax(2))
        }
        "elems.gemm_f8w_a16_tc_smallm_f16" => {
            elems::gemm_f8w_a16_tc_smallm_f16(ax(0), ax(1), ax(2))
        }
        "elems.gemv_f8w_f16" => elems::gemv_f8w_f16(ax(0), ax(1), ax(2)),
        "elems.gemv_f8w_lin_f16" => elems::gemv_f8w_lin_f16(ax(0), ax(1), ax(2)),
        "elems.gemv_f8w_f16_multi" => {
            elems::gemv_f8w_f16_multi(ax(0), ax(1), ax(2))
        }
        "elems.moe_expert_gemm_f8w_f16" => elems::moe_expert_gemm_f8w_f16(ax(0), ax(1), ax(2), ax(3)),
        "elems.moe_expert_gemm_w4a16_f16" => {
            elems::moe_expert_gemm_w4a16_f16(ax(0), ax(1), ax(2), ax(3), ax(4))
        }
        "elems.moe_expert_gemm_w4a16_v2_f16" => {
            elems::moe_expert_gemm_w4a16_v2_f16(ax(0), ax(1), ax(2), ax(3), ax(4), ax(5))
        }
        "elems.dense_gemm_w4a16_g32_f16" => {
            elems::dense_gemm_w4a16_g32_f16(ax(0), ax(1), ax(2), ax(3))
        }
        "elems.dense_gemm_w4a16_g32_ksplit_f16" => {
            elems::dense_gemm_w4a16_g32_ksplit_f16(ax(0), ax(1), ax(2), ax(3), ax(4))
        }
        "elems.dense_gemm_w4a16_g32_ksplit_reduce_f16" => {
            elems::dense_gemm_w4a16_g32_ksplit_reduce_f16(ax(0), ax(1), ax(2))
        }
        "elems.dense_gemm_w4a16_g32_add_shared_f16" => {
            // 几何同 `_f16`（同 tile body）⇒ 只换入口名
            let mut p = elems::dense_gemm_w4a16_g32_f16(ax(0), ax(1), ax(2), ax(3));
            p.name = "owl_dense_gemm_w4a16_g32_add_shared_f16";
            p
        }
        "elems.dense_gemm_w4a16_g32_add_shared_rev_f16" => {
            let mut p = elems::dense_gemm_w4a16_g32_f16(ax(0), ax(1), ax(2), ax(3));
            p.name = "owl_dense_gemm_w4a16_g32_add_shared_rev_f16";
            p
        }
        "elems.dense_gemm_w4a16_g32_add_shared_silu_f16" => {
            // A 现算 silu 档（2026-12-15）：同 tile body / 同几何，只换入口名
            let mut p = elems::dense_gemm_w4a16_g32_f16(ax(0), ax(1), ax(2), ax(3));
            p.name = "owl_dense_gemm_w4a16_g32_add_shared_silu_f16";
            p
        }
        "elems.dense_gemv_w4a16_g32_f16" => {
            elems::dense_gemv_w4a16_g32_f16(ax(0), ax(1))
        }
        "elems.dense_gemv_w4a16_g32_g_silu_f16" => {
            // 2026-12-12：HC down 走 **WPR × x 直读** 档（抄 Strata `q4_gemv.cu:16`
            // 的 k 切分 + `q4_gemv.cu:34` 的“x 不进 shared”）。旧 `_g_silu` 仍把 x
            // 灌 shared（hc down 16 KB × 32 block = 512 KB/发，权重才 1 MB）。
            let (rows, cols) = (ax(0), ax(1));
            match elems::dense_gemv_w4a16_g32_g_silu_wpr(cols) {
                Some(wpr) => KernelPick::of::<
                    crate::ops::elems::DenseGemvW4a16G32GSiluWprF16,
                >(Shape {
                    grid: (rows.div_ceil(8 / wpr as usize) as u32, 1, 1),
                    block: (256, 1, 1),
                    smem: 0,
                }),
                None => {
                    // 几何同 `_g`，但 x 走 shared staging ⇒ smem = cols*2
                    let mut p = elems::dense_gemv_w4a16_g32_g_f16(rows, cols);
                    p.name = "owl_gemv_w4a16_g32_g_silu_f16";
                    p.shape.smem = (cols * 2) as u32;
                    p
                }
            }
        }
        "elems.dense_gemv_w4a16_g32_g_f16" => {
            elems::dense_gemv_w4a16_g32_g_f16(ax(0), ax(1))
        }

        "elems.moe_expert_gemm_w4a8_f16" => {
            elems::moe_expert_gemm_w4a8(ax(0), ax(1), ax(2), ax(3), ax(4))
        }
        "elems.moe_expert_gemm_w4a8_v2_f16" => {
            elems::moe_expert_gemm_w4a8_v2(ax(0), ax(1), ax(2), ax(3), ax(4))
        }
        "elems.moe_expert_gemm_w4a8_map_f16" => elems::w4a8_map(req.shapes, ax(0), ax(1)),
        "elems.moe_expert_gemm_w4a8_map_kout_f16" => {
            elems::w4a8_map_kout(req.shapes, ax(0), ax(1))
        }
        "elems.moe_quant_i8_row_f16" => elems::moe_quant_i8_row(ax(0)),
        "elems.moe_quant_rowmask_u8" => elems::moe_quant_rowmask(),
        "elems.moe_quant_i8_row_map_f16" => elems::moe_quant_i8_row_map(ax(0)),
        "elems.moe_expert_gate_up_silu_w4a16_f16" => {
            elems::moe_expert_gate_up_silu_w4a16_f16(ax(0), ax(1), ax(2), ax(3), ax(4))
        }
        "elems.moe_expert_gate_up_silu_w4a16_v2_f16" => {
            elems::moe_expert_gate_up_silu_w4a16_v2_f16(ax(0), ax(1), ax(2), ax(3), ax(4))
        }
        "elems.moe_expert_gate_up_silu_w4a16_v2_gsrc_f16" => {
            // 几何同 v2（同 tile body）⇒ 只换入口名
            let mut p =
                elems::moe_expert_gate_up_silu_w4a16_v2_f16(ax(0), ax(1), ax(2), ax(3), ax(4));
            p.name = "owl_moe_expert_gate_up_silu_w4a16_v2_gsrc_f16";
            p
        }
        "elems.moe_expert_gemv_w4a16_gsrc_f16" => {
            elems::moe_expert_gemv_w4a16_gsrc_f16(ax(0), ax(1), ax(2), ax(3), ax(4))
        }
        "elems.moe_expert_gemv_w4a16_gsrc_gu_silu_f16" => {
            elems::moe_expert_gemv_w4a16_gsrc_gu_silu_f16(ax(0), ax(1), ax(2), ax(3), ax(4))
        }
        "elems.moe_expert_gemv_w4a16_f16" => elems::moe_expert_gemv_w4a16_f16(
            ax(0), ax(1), ax(2), ax(3), ax(4),
        ),
        "elems.moe_expert_gemv_w4a16_f16scale_f16" => {
            elems::moe_expert_gemv_w4a16_f16scale_f16(ax(0), ax(1), ax(2), ax(3), ax(4))
        }
        "elems.hc_down_gemv_w4a16_f16scale_f16" => {
            elems::hc_down_gemv_w4a16_f16scale_f16(ax(0), ax(1), ax(2), ax(3))
        }
        "elems.moe_expert_gemv_f8w_f16" => elems::moe_expert_gemv_f8w_f16(ax(0), ax(1), ax(2)),
        "elems.gemm_f8w_a16_tc_mt_bf16" => {
            elems::gemm_f8w_a16_tc_mt_bf16(ax(0), ax(1), ax(2))
        }
        "elems.router_matmul_nt_f32" => {
            elems::router_matmul_nt_f32(ax(0), ax(1), ax(2))
        }
        // **cast f32→u32 / arange u32**（专家 MMA 的两个小适配，2026-12-13 W3）
        "elems.cast_f32_u32" => elems::cast_f32_u32(ax(0)),
        "elems.arange_u32" => elems::arange_u32(ax(0)),
        "elems.moe_router_f32" => elems::moe_router_f32(ax(0), ax(1), ax(2)),
        "elems.moe_router_rank_f32" => elems::moe_router_rank(req.aux),
        // 小 m F16 matvec（2026-12-14 刀 A1）：aux = [m, n, k]
        "elems.gemv_f16" => elems::gemv_f16(req.aux),
        "elems.gemv_f16_multi" => elems::gemv_f16_multi(req.aux),
        "elems.gemm_f16_smallm_f16" => elems::gemm_f16_smallm_f16(req.aux),
        // 4 流 rmsnorm 直写拼接(Qwen4 HC;网格 = (rows, 4)、block/smem 与 rmsnorm 同源)
        // aux = [e, k]；**只接 t == 1**（decode 前奏三合一，2026-12-13 W16）
        "elems.moe_front_f32" => elems::moe_front_f32(ax(0), ax(1)),
        // **entry→槽号 反查**（M5-g）：aux = [entries, slots]
        "gguf.route_from_off" => gguf::route_from_off(ax(0), ax(1)),
        // **两行/流水档**（M5-k）：aux = [ty, entries, rows]
        "gguf.expert_gemm_entry2" => gguf::expert_gemm_entry2(
            crate::family::gguf::GgmlTy::from_code(ax(0) as u32).unwrap_or_else(|| {
                panic!(
                    "driver::resolve(\"gguf.expert_gemm_entry2\"): 未知 ggml 型码 {}",
                    ax(0)
                )
            }),
            ax(1),
            ax(2),
        ),
        // aux = [m, k, e]；只接 m ≤ 8（decode/verify）
        "elems.router_sg_logits_f32" => elems::router_sg_logits_f32(ax(0), ax(1), ax(2)),
        "elems.router_sg_logits_f16" => elems::router_sg_logits_f16(ax(0), ax(1), ax(2)),
        "elems.moe_offsets_f32" => elems::moe_offsets_f32(ax(0)),
        "elems.moe_route_plan_f32" => elems::moe_route_plan_f32(ax(0)),
        "elems.moe_rank_plan_f32" => elems::moe_rank_plan_f32(ax(0), ax(1), ax(2)),
        // aux = [n]；越窗条目写 (w=0, id=0)
        "elems.moe_localize_f32" => elems::moe_localize_f32(ax(0)),
        "elems.moe_dispatch_off_f32" => elems::moe_dispatch_off_f32(ax(0), ax(1), ax(2)),
        "elems.moe_dispatch_f32" => elems::moe_dispatch_f32(ax(0), ax(1), ax(2)),
        "elems.moe_combine_f32" => elems::moe_combine_f32(ax(0), ax(1), ax(2)),
        "elems.moe_combine_f16" => elems::moe_combine_f16(ax(0), ax(1), ax(2)),
        "elems.moe_combine_masked_f16" => elems::moe_combine_masked(ax(0), ax(1)),
        "elems.moe_paged_plan_f32" => elems::moe_paged_plan_f32(ax(0), ax(1), ax(2)),
        "elems.moe_wait_flag_u32" => elems::moe_wait_flag_u32(),
        "elems.moe_cpu_publish_f32" => elems::moe_cpu_publish(),
        "elems.moe_paged_bridge_front_f32" => elems::moe_paged_bridge_front(),
        "elems.moe_cpu_wait_u32" => elems::moe_cpu_wait(),
        "elems.moe_paged_prefill_publish_f32" => elems::moe_paged_prefill_publish(),
        "elems.moe_paged_select_cpu_f32" => elems::moe_paged_select_cpu(),
        "elems.moe_quant_act_i8_row_host_f16" => elems::moe_quant_act_i8_row_host(ax(0), ax(1)),
        "elems.moe_combine_cpu_prefill_f32" => elems::moe_combine_cpu_prefill(ax(0), ax(1), ax(2)),
        "elems.moe_paged_copy" => elems::moe_paged_copy(ax(0), ax(1)),
        "elems.moe_paged_copy_awq" => elems::moe_paged_copy_awq(ax(0), ax(1)),
        "elems.moe_paged_split_page_f32" => elems::moe_paged_split_page(ax(0)),
        "elems.moe_paged_copy_awq_ring" => elems::moe_paged_copy_awq_ring(ax(0), ax(1)),
        "elems.moe_paged_map_from_list" => elems::moe_paged_map_from_list(ax(0)),
        "elems.moe_paged_silu_mul_map_f16" => elems::moe_paged_silu_mul_map(ax(0), ax(1)),
        "elems.moe_paged_slot_ids_f32" => elems::moe_paged_slot_ids_f32(ax(0), ax(1) != 0),
        "elems.moe_paged_slot_ids_f32_awq" => {
            elems::moe_paged_slot_ids_f32_awq(ax(0), ax(1) != 0)
        }
        "elems.moe_paged_cpu_split" => elems::moe_paged_cpu_split(),
        "elems.moe_paged_gather_f16" => elems::moe_paged_gather_f16(ax(0), ax(1)),
        "elems.moe_paged_unpermute_f16" => elems::moe_paged_unpermute_f16(ax(0), ax(1)),
        "elems.moe_paged_combine_f16" => elems::moe_paged_combine_f16(ax(0), ax(1), ax(2)),
        // aux = [t, h, hc]；grid = (t, hc, 1)
        "elems.hc_inject_f16" => elems::hc_inject(dt, ax(0), ax(2)),
        "elems.hc_mix_gate_f16" => elems::hc_mix_gate(dt, ax(0), ax(1)),
        "elems.hc_mix_gate_inject_f16" => elems::hc_mix_gate_inject(dt, ax(0), ax(1)),
        "elems.hc_mix_gate_inject_quant_f16" => elems::hc_mix_gate_inject_quant(dt, ax(0), ax(1)),
        "elems.hc_up_mix_f16" => elems::hc_up_mix_f16(ax(0), ax(1)), // aux = [t, h]
        // 家族 · gate⊕up 两矩阵单发（aux = [m, rows, cols, groups, nz]）
        "elems.w4a16_mm_gu2_f16" => {
            elems::w4a16_mm_gu2_f16(ax(0), ax(1), ax(2), ax(3), ax(4))
        }
        // 家族 · gu2 收尾（aux = [m, rows, nz]）
        "elems.w4a16_mm_gu2_finish_f32" => {
            elems::w4a16_mm_gu2_finish_f32(ax(0), ax(1), ax(2))
        }
        "elems.hc_combine_norm_f16" => elems::hc_combine_norm_f16(ax(0), ax(1), ax(2)),
        "elems.hc_norm_concat_f16" => elems::hc_norm_concat(ax(0), ax(1), ax(2)),
        "elems.hc_norm_concat_quant_f16" => elems::hc_norm_concat_quant(ax(0), ax(1), ax(2)),
        "elems.hc_combine_norm_quant_f16" => {
            elems::hc_combine_norm_quant(ax(0), ax(1), ax(2))
        }
        "elems.hc_combine4_f16" => elems::hc_combine4(ax(0), ax(1), ax(2)),
        "elems.moe_combine_cpu_f16" => elems::moe_combine_cpu(ax(0), ax(1), ax(2)),
        "elems.moe_combine_cpu_f32" => elems::moe_combine_cpu_f32(ax(0), ax(1), ax(2)),
        "elems.gemm_i8w_a8_tc_mt_f16" => {
            elems::gemm_i8w_a8_tc_mt_f16(ax(0), ax(1), ax(2))
        }
        "elems.gemm_i8w_a8_tc_mt_bf16" => {
            elems::gemm_i8w_a8_tc_mt_bf16(ax(0), ax(1), ax(2))
        }
        "ops.narrow" => elems::narrow(dt),
        "ops.ts_stamp" => ops::ts_stamp(),
        "ops.argmax" => ops::argmax(),
        "ops.argmax_val" => ops::argmax_validx(),
        "ops.argmax_rows" => ops::argmax_rows(ax(0)), // aux = [rows]
        "ops.argmax_val_rows" => ops::argmax_validx_rows(ax(0)), // aux = [rows]
        "ops.topk16" => ops::topk16(ax(0)),
        "ops.topk16_split" => ops::topk16_split(ax(0), ax(1)), // aux = [rows, nparts]
        "ops.topk16_merge" => ops::topk16_merge(ax(0)),        // aux = [rows]
        "ops.topk_merge_halves" => ops::topk_merge_halves(ax(0)), // aux = [rows]
        "ops.topk32_split" => ops::topk32_split(ax(0), ax(1)),
        "ops.topk32_merge" => ops::topk32_merge(ax(0)),
        "ops.sigmoid_gate_mul" => attn::gate_mul(dt),
        "elems.scale" => elems::scale(dt),
        "elems.scale_silu" => elems::scale_silu(dt),
        "elems.add_shared_gated" => elems::add_shared_gated(dt),
        "elems.cast_f16_bf16" => elems::cast_dir(false),
        "elems.cast_bf16_f16" => elems::cast_dir(true),
        "elems.cast_fp8_f16" => elems::cast_fp8(),
        "elems.cast_fp8_bf16" => elems::cast_fp8_bf16(),
        "dflash.select" => dflash::select(ax(0) != 0), // aux = [bf16](输入侧;输出恒 f32)
        // aux = [rows];名字出自声明表单源(两档 = 两个 op_id)
        "elems.quant_int8_row_f16" => {
            elems::quant_int8_row(crate::ops::elems::QUANT_INT8_ROW_F16.entry, ax(0))
        }
        "elems.quant_int8_row_bf16" => {
            elems::quant_int8_row(crate::ops::elems::QUANT_INT8_ROW_BF16.entry, ax(0))
        }
        "dflash.conv" => dflash::conv(dt),
        "attn.naive_nc" => attn::naive_nc(dt, false, req.shapes, req.scalars),
        // **块内因果档**（2026-12-14 W2-fix）：`dflash_config.is_causal = true` 的检查点。
        // 只有 v3(tiled)/split 有因果实例；其余几何**响亮拒**（不许静默跑双向）。
        "attn.naive_nc_causal" => attn::naive_nc_causal(dt, false, req.shapes, req.scalars),
        "attn.naive_nc_split_causal" => attn::naive_nc_split_causal(req.shapes, req.scalars),
        "attn.naive_nc_split_fp8kv_causal" => {
            attn::naive_nc_split_fp8kv_causal(req.shapes, req.scalars)
        }
        "attn.naive_nc_split" => attn::naive_nc_split(req.shapes, req.scalars),
        "attn.naive_nc_split_fp8kv" => attn::naive_nc_split_fp8kv(req.shapes, req.scalars),
        "attn.naive_nc_merge" => attn::naive_nc_merge(req.scalars),
        "qsa.sparse_attention" => qsa::sparse_attention(req.shapes),
        "qsa.compress_groups" => qsa::compress_groups(req.shapes),
        "qsa.indexer_select" => qsa::indexer_select(req.scalars),
        "qsa.rope_expand" => qsa::rope_expand(req.scalars),
        "qsa.prepare_raw" => qsa::prepare_raw(req.scalars),
        "qsa.prepare_compress" => qsa::prepare_compress(req.scalars),
        "qsa.prepare_compress_f16out" => qsa::prepare_compress_f16out(req.scalars),
        "qsa.carry_update" => qsa::carry_update(req.scalars),
        "qsa.spec_carry_candidates" => qsa::spec_carry_candidates(req.scalars),
        "qsa.indexer_select_paged" => qsa::indexer_select_paged(req.scalars),
        "qsa.indexer_select_paged_split" => qsa::indexer_select_paged_split(req.scalars),
        "qsa.indexer_select_paged_big" => qsa::indexer_select_paged_big(req.scalars),
        "qsa.sparse_attention_paged" => qsa::sparse_attention_paged(req.scalars),
        "qsa.sparse_attention_paged_int8" => qsa::sparse_attention_paged_int8(req.scalars),
        // prefill 张量核版（同 ABI；模型侧按 Hq/Hkv/D/T 形状门选臂）
        "qsa.prefill_attn_int8_mma" => qsa::prefill_attn_int8_mma(req.scalars),
        "qsa.prefill_attn_int8_mma_s8" => qsa::prefill_attn_int8_mma_s8(req.scalars),
        // fp8 KV 的 prefill 张量核版（同几何：grid=(T,1)、block 256）
        "qsa.prefill_attn_fp8_mma" => qsa::prefill_attn_fp8_mma(req.scalars),
        // Strata i8v3 结构档（grid=(T,Hkv)、block 128）
        "qsa.prefill_attn_strata_i8v3" => qsa::prefill_attn_strata_i8v3(req.scalars),
        "qsa.attn_chunk_int8" => qsa::qsa_attn_chunk_int8(req.scalars),
        "qsa.attn_chunk_fp8" => qsa::qsa_attn_chunk_fp8(req.scalars),
        "qsa.attn_merge_int8" => qsa::qsa_attn_merge_int8(req.scalars),
        "qsa.sparse_attention_paged_int8_split" => {
            // splits 由调用方塞在 scalars 的第 7 位（T,Hq,Hkv,D,W,page,max_pages,splits）
            let splits = req.scalars.get(7).copied().unwrap_or(8).max(1) as usize;
            qsa::sparse_attention_paged_int8_split(req.scalars, splits)
        }
        "qsa.sparse_attention_paged_int8_merge" => {
            qsa::sparse_attention_paged_int8_merge(req.scalars)
        }
        "qsa.sparse_attention_paged_fp8" => qsa::sparse_attention_paged_fp8(req.scalars),
        "attn.naive_nc_fp8kv" => attn::naive_nc(dt, true, req.shapes, req.scalars),
        "marlin.w4a16" => marlin::w4a16(req.shapes, dt),
        "marlin.w4a16_scale_silu" => marlin::w4a16_scale_silu(),
        "marlin.w4a8_awq" => marlin::w4a8_awq(),
        "attn.fi_prefill" => attn::fi_prefill(req.env, false),
        "attn.fi_prefill_fp8kv" => attn::fi_prefill(req.env, true),
        "attn.xqa_verify" => attn::xqa_verify(),
        "attn.xqa_decode" => attn::xqa_decode(),
        "attn.xqa_prefill" => attn::xqa_prefill(),
        "elems.cast_f16_f32" => elems::cast_f16_f32(dt),
        "elems.cast_f32_f16" => elems::cast_f32_f16(dt),
        "ops.concat" => elems::concat(dt),
        "ops.concat_cols" => elems::concat_cols(dt, req.scalars),
        "moe.w4a16_map" => elems::w4a16_map(req.shapes, ax(0), ax(1)),
        "moe.wave_split" => elems::wave_split(ax(0)),
        "ops.rope" => elems::rope(dt, ax(0)),
        "ops.rope_dual" => elems::rope_dual(dt, ax(0)),
        "ops.embed" => elems::embed(dt, ax(0)),
        "elems.embed_i8" => elems::embed_i8(ax(0)),
        "attn.norm_rope" => attn::norm_rope(dt, ax(0), ax(1), ax(2)), // aux = [tokens, heads, hd]
        "attn.norm_rope_q_int8" => attn::norm_rope_q_int8(ax(0), ax(1), ax(2)),
        "attn.norm_rope_k_int8" => attn::norm_rope_k_int8(ax(0), ax(1), ax(2)),
        "attn.qkv_norm_rope_insert" => {
            let (tokens, hq, hkv, hd, half) = (ax(0), ax(1), ax(2), ax(3), ax(4));
            attn::qkv_norm_rope_insert(dt, tokens, hq, hkv, hd, half) // aux = [tokens, hq, hkv, hd, half]
        }
        "attn.qkv_norm_rope_insert_fp8kv" => {
            // B6.3:fp8 主池变体(几何同 f16;池写 e4m3 1B)
            let (tokens, hq, hkv, hd, half) = (ax(0), ax(1), ax(2), ax(3), ax(4));
            attn::qkv_norm_rope_insert_fp8kv(tokens, hq, hkv, hd, half)
        }
        "attn.qkv_norm_rope_insert_knhd" => {
            let (tokens, hq, hkv, hd, half) = (ax(0), ax(1), ax(2), ax(3), ax(4));
            attn::qkv_norm_rope_insert_knhd(dt, tokens, hq, hkv, hd, half)
        }
        "attn.qkv_norm_rope_insert_fp8kv_knhd" => {
            let (tokens, hq, hkv, hd, half) = (ax(0), ax(1), ax(2), ax(3), ax(4));
            attn::qkv_norm_rope_insert_fp8kv_knhd(tokens, hq, hkv, hd, half)
        }
        "attn.rope_kv_insert_knhd" => {
            let (tokens, hq, hkv, hd, half) = (ax(0), ax(1), ax(2), ax(3), ax(4));
            attn::rope_kv_insert_knhd(dt, tokens, hq, hkv, hd, half)
        }
                "ln.fused_add_rmsnorm" => {
            let (rows, n) = (ax(0), ax(1));
            ln::fused_add_rmsnorm(dt, rows, n)
        }
        "mlp.silu_and_mul" => mlp::silu_and_mul(dt, ax(0)),
        "mlp.silu_and_mul_merged" => mlp::silu_and_mul_merged(dt, ax(0), ax(1)), // aux = [rows, inter]
        "load.ct_repack" => {
            let rows = req.shapes.first().map(|s| s[0]).unwrap_or(0);
            let cols = req.shapes.first().map(|s| s.get(1).copied().unwrap_or(0)).unwrap_or(0);
            load::ct_repack(rows, cols)
        }
        // W4A8 的 B 重排(S2 补):同输入/同输出字数,只换 tile 几何与块形
        "load.ct_repack_a8" => {
            let rows = req.shapes.first().map(|s| s[0]).unwrap_or(0);
            let cols = req.shapes.first().map(|s| s.get(1).copied().unwrap_or(0)).unwrap_or(0);
            load::ct_repack_a8(rows, cols)
        }
        // lm_head 逐行 int8 头:源 F16/BF16 直上卡,GPU 两发(scale → q)
        "load.quant_i8_row_w_scale_bf16" => load::quant_i8_row_w_scale(),
        "load.quant_i8_row_w_q_bf16" => load::quant_i8_row_w_q(),
        "load.quant_i8_row_w_scale_f16" => load::quant_i8_row_w_scale_f16(ax(0)),
        "load.quant_i8_row_w_q_f16" => load::quant_i8_row_w_q_f16(ax(0)),
        other => panic!(
            "driver::resolve(\"{other}\"): 未登记的语义算子命名空间 —— 动作词表住 models::ops::SemanticKernel(op_id 落本表),实现住本模块分派表(两侧须同票)"
        ),
    };
    // **几何门**(2026-10-13 P4;拾取即验):已建表算子的 `ShapeFamily`
    // 声明必须接受当前模型几何。错配 = compose 期编程/配置错(与
    // `aux 越界`/`无配对 wrapper` 同类)—— 在 boot warmup 阶段即暴露,
    // 等价于拒启。未建表算子(仅引入)无声明 ⇒ 放行(白名单门管它)。
    if let Some(m) = pick.meta() {
        let q = crate::spec::ShapeQuery {
            head_dim: req.env.head_dim,
            page: req.env.page,
            grp: req.env.grp,
            tile: 0,
        };
        if let Err(why) = m.shape.accepts(&q) {
            panic!(
                "driver::resolve(\"{}\") -> {}: 几何不接受 —— {why}(算子 ShapeFamily 声明;模型几何 hd={} page={} grp={})",
                req.op.0, m.entry, req.env.head_dim, req.env.page, req.env.grp
            );
        }
    }
    pick
}

/// 一次拾取的产物:名字 + 发射配置(与声明面 `KernelMeta` 对应
/// 的发射全部输入;grid 哨兵 (0,0,0) = 解释层按输出元素数自动 1D
/// ceil/256,同登记表约)
///
/// # 准入声明(2026-10-13 P3 立项;**F2 轮 2026-10-13 收口**)
///
/// **名字一律不手写**,两条来源:
/// - native 核 ⇒ [`KernelPick::of::<T>()`]:名字来自算子的 `ENTRY` 关联常量;
/// - foreign 家族臂 ⇒ 家族 face 常量(`family::*::…_FWD` / `client::*::SIG` 同源)。
///
/// **F2 轮前**还有 18 处 `KernelPick { name: "owl_…" }` 字面量(`probe_ts` /
/// `argmax` / `topk16` / `cast` / `qknorm_insert` ×3 / `gemv_dual` /
/// `ct_repack` / `decode_step{,_v2}` / `conv_{upd_dual,fwd}` / `recurrence` /
/// `reshape_and_cache` ×2 / `prefill_split_reduce` / `sigmoid_gate_mul`),
/// 依据是"未建表算子只能字面量构造"—— 而 F 轮把"未声明"清零后该前提消失,
/// 已全部升格为 `of::<T>()` ⇒ **driver 里零核名字符串**。
///
/// 这不是省字:`of::<T>()` 让"名字在 picker、声明面却漏了"这类不一致
/// **物理上写不出来**(F 轮抓到的 `vllm_paged_attention_v2_f16_hd128/hd256`
/// 活路径正是该病)。
///
/// 为什么 `meta` 不做成字段:构造点上百处,加字段 = 大面积机械改写;
/// 改成**按名查表**(`meta()`)后 `of::<T>()` 拿到类型耦合的名字,语义等价而 diff 最小。
#[derive(Clone, Debug)]
pub struct KernelPick {
    pub name: &'static str,
    pub shape: Shape,
}

/// **代际准入表**(由选核唯一出口拥有;规则见 `crate::admit`)。
pub use crate::admit::{Admit, AdmitCtx, OpFamily};

impl KernelPick {
    /// **按 `KernelSpec` 拾取**(生产臂用):名字 = 算子关联常量,
    /// 元数据/槽序/检查函数随之而来(编译期耦合,名字不可能写错)。
    pub const fn of<T: crate::spec::KernelSpec>(shape: Shape) -> Self {
        Self {
            name: T::ENTRY,
            shape,
        }
    }

    /// **本 pick 的 ISA 族**(权重格式侧身份;认不出 = `None` = 不设门)。
    ///
    /// 为什么按**名字**判而不是按执行家族:执行家族是**路由**概念
    /// (`marlin` / `finfer` / `gdn`),而 ISA 族要细到"同一族里哪条臂"
    /// —— GDN chunked(Triton 六核 `cumsum/kkt/merge/wu/h/o`)与标量臂
    /// (`owl_gdn_*`)在**同一执行家族**里,但代际门不同。名字是这里唯一
    /// 能分开它们的稳定标识(族清单见 `crate::family::*`)。
    pub fn isa_family(&self) -> Option<crate::OpFamily> {
        use crate::OpFamily as F;
        let n = self.name;
        // GGUF 块型(MMQ/MMVQ/TILE/SMEM + 激活量化 + 行解量化)
        if n.starts_with("owl_gguf_") || n.starts_with("owl_mmq2_") {
            return Some(F::GgufMmq);
        }
        // Marlin(W4A8 的名字里带 `w4a8`;其余 W4A16)
        if n.contains("marlin") {
            return Some(if n.contains("w4a8") {
                F::MarlinW4A8
            } else {
                F::MarlinW4A16
            });
        }
        if n.starts_with("flashinfer") || n.contains("FlashPrefillWithPagedKVCache") {
            return Some(F::FiPrefill);
        }
        if n.starts_with("owl_xqa_") || n.contains("_xqa_") {
            return Some(F::Xqa);
        }
        // GDN:**臂**只有两个入口 —— chunked(`gdn_chunked_delta_rule_fwd`,内部再发
        // Triton 六核 `cumsum/kkt/merge/wu/h/o`)与标量(`gdn_scalar_delta_rule_fwd`)。
        // `owl_gdn_*`(conv/gating/norm/decode_step 等)是**两臂共用的子核**,
        // 按臂判族会误判 ⇒ 不设门(臂级门在 boot pre-check 那边覆盖)。
        if n.starts_with("gdn_chunked_")
            || matches!(n, "cumsum" | "kkt" | "merge" | "wu" | "h" | "o")
        {
            return Some(F::GdnChunked);
        }
        if n.starts_with("gdn_scalar_") {
            return Some(F::GdnScalar);
        }
        if n.contains("cublas") {
            return Some(F::CublasF16);
        }
        // NVFP4 块缩放 GEMM(arch-specific 指令;准入表按 `Caps::fp4_blockscale` 裁决)
        // —— 打包那把也归同一族:同为 `compute_120a` 指令面 + 同一份 plan
        if n == crate::family::nvfp4::GEMM || n == crate::family::nvfp4::PACK_WEIGHT {
            return Some(F::NvFp4Cutlass);
        }
        None
    }

    /// **代际准入裁决**(`None` = 认不出族 ⇒ 不设门;与 tag filter 同律)。
    ///
    /// 这是「显卡做门」在**选核面**的落点:调用方(解释器的唯一执行入口)拿到
    /// `Some(Deny)` 必须**拒发**,而不是发出去等驱动报 no kernel image。
    pub fn admit(&self, env: &OpEnv, spec_depth: usize) -> Option<crate::Admit> {
        self.isa_family().map(|f| {
            f.admit(crate::AdmitCtx {
                arch: env.hw.arch,
                spec_depth,
            })
        })
    }

    /// 本算子的准入声明(未建表 = `None`,即"仅引入")
    pub fn meta(&self) -> Option<&'static crate::spec::KernelMeta> {
        crate::ops::meta(self.name)
    }
}

/// 哨兵 1D 发射形态(逐元素/批量核的公共形态)
pub const SENTINEL_1D: Shape = Shape {
    grid: (0, 0, 0),
    block: (256, 1, 1),
    smem: 0,
};

/// **行归约族的块内和 smem 契约**(2026-10-19 §58 刀③):
/// `owl_rmsnorm_*` / `owl_fused_add_rmsnorm_*` 用**动态 smem**装"每 warp 一个部分和"
/// (`extern __shared__ float smem[]`,块大小因此不再被静态数组写死)。
/// 本函数 = 那条契约的**单源**:调用方必须传 ≥ 本值,否则核内 `smem[warp]` 越界。
/// 改动此处**必须同步**核内归约结构(`cu/ln/rmsnorm.cu` / `cu/ln/fused_add_rmsnorm.cu`)。
pub const fn row_reduce_smem(block: u32) -> u32 {
    block.div_ceil(32) * 4
}

/// 行归约族块大小(2026-10-19 §58 刀③:256 → **512**)。
/// 为什么是 512:单核实测 5120 宽在 64/128/256/512 线程下 = 30.0/16.2/9.35/4.4µs
/// (旧版逐 `__half` 步进 ⇒ 纯延迟受限);向量化(16B/线程·轮)后每线程仅
/// 5120/(512·8) = 1.25 轮。块上限 = 1024(动态 smem 4KB 内)。
pub const ROW_REDUCE_BLOCK: u32 = 512;

/// foreign 家族臂发射形态(2026-10-12 用户律:具名算子入词表):grid/
/// block 由 server 家族 runtime 单源,发射配置层/解释层零感知 ——
/// (0,0,0) 直通,server 按名分派后自算网格
pub const FOREIGN: Shape = Shape {
    grid: (0, 0, 0),
    block: (0, 0, 0),
    smem: 0,
};

// ============================================================================
// §3 算子族(GDN;F5 批 1-5 核 + 工单 G 批核,2026-09-25 语义)
// ============================================================================

/// **GGUF 族拾取**(2026-10-19;H3:逐型入口由 `family::gguf::entry_for` 单一映射回答)
pub mod ple {
    use super::{DType, KernelPick, Shape};

    fn assert_f16(dt: DType, who: &str) {
        assert!(
            matches!(dt, DType::F16),
            "{who}: PLE 当前只有 f16 变体(得 {dt:?};bf16 权重面在 P4 装载时转换)"
        );
    }

    /// gate:`aux = [T, hc]`;grid = T·hc
    pub fn gate(dt: DType, t: usize, hc: usize) -> KernelPick {
        assert_f16(dt, "ple.gate");
        let blocks = t.saturating_mul(hc);
        KernelPick::of::<crate::ops::ple::PleGateF16>(Shape {
            grid: (blocks as u32, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// conv prefill:`aux = [C]`(C = hc·H)
    pub fn conv_prefill(dt: DType, c: usize) -> KernelPick {
        assert_f16(dt, "ple.conv_prefill");
        KernelPick::of::<crate::ops::ple::PleConvPrefillF16>(Shape {
            grid: (c.div_ceil(32) as u32, 1, 1),
            block: (32, 8, 1),
            smem: 0,
        })
    }

    /// conv prefill spec（投机 verify；写候选 state）:`aux = [C]`
    pub fn conv_prefill_spec(dt: DType, c: usize) -> KernelPick {
        assert_f16(dt, "ple.conv_prefill_spec");
        KernelPick::of::<crate::ops::ple::PleConvPrefillSpecF16>(Shape {
            grid: (c.div_ceil(32) as u32, 1, 1),
            block: (32, 8, 1),
            smem: 0,
        })
    }

    /// conv step:`aux = [C, B]`
    pub fn conv_step(dt: DType, c: usize, b: usize) -> KernelPick {
        assert_f16(dt, "ple.conv_step");
        KernelPick::of::<crate::ops::ple::PleConvStepF16>(Shape {
            grid: (c.div_ceil(32) as u32, b as u32, 1),
            block: (32, 1, 1),
            smem: 0,
        })
    }
}

pub mod spec {
    use super::{KernelPick, Shape};

    /// verify greedy accept：单 CTA 单线程（depth ≤ 8，比较与拷贝都是标量）。
    pub fn accept_greedy() -> KernelPick {
        KernelPick::of::<crate::ops::spec::SpecAcceptGreedy>(Shape {
            grid: (1, 1, 1),
            block: (32, 1, 1),
            smem: 0,
        })
    }
}

pub mod gguf {
    use super::{DType, KernelPick, Shape};
    use crate::family::gguf as fam;
    use crate::family::gguf::GgmlTy;

    /// **激活 → q8_1**(MMVQ 喂料手;几何 = `quant_act_geom`)
    pub fn quant_act(dt: DType, rows: usize, k_padded: usize) -> KernelPick {
        let (grid, block) = fam::quant_act_geom(rows, k_padded);
        let shape = Shape {
            grid,
            block,
            smem: 0,
        };
        match dt {
            DType::F16 => KernelPick::of::<crate::ops::gguf::GgufQuantActF16>(shape),
            DType::BF16 => KernelPick::of::<crate::ops::gguf::GgufQuantActBf16>(shape),
            other => panic!("owl_gguf_quant_act 只有 f16/bf16 变体(dt={other:?})"),
        }
    }

    /// **激活 → q8_1(tiled 变体;v-head 列序)** —— 表为**附加输入槽**,
    /// 几何与普通臂**逐字相同**(置换不改变发射形状)。
    pub fn quant_act_tiled(dt: DType, rows: usize, k_padded: usize) -> KernelPick {
        let (grid, block) = fam::quant_act_geom(rows, k_padded);
        let shape = Shape {
            grid,
            block,
            smem: 0,
        };
        match dt {
            DType::F16 => KernelPick::of::<crate::ops::gguf::GgufQuantActF16Tiled>(shape),
            DType::BF16 => KernelPick::of::<crate::ops::gguf::GgufQuantActBf16Tiled>(shape),
            other => panic!("owl_gguf_quant_act_tiled 只有 f16/bf16 变体(dt={other:?})"),
        }
    }

    /// **专家 GEMM**（2026-12-13；Qwen4 GGUF 点火）：槽间接 MMVQ。
    /// 几何与分组专家族**同一布局**：`grid = (ceil(rows / n_warps), slots)`
    /// （`n` = 槽数），一槽一支流处理自己的 entry 区间。
    ///
    /// 只列**有门**的型（Qwen4 UD-IQ4_XS：gate/up = IQ4_XS、down = Q4_K）。
    /// 其余型 = 未移植 ⇒ 响亮 panic（禁静默回落 f32 参考）。
    pub fn expert_gemm(ty: GgmlTy, n: usize, rows: usize) -> KernelPick {
        let (grid, block) = fam::gemm_geom(n, rows);
        let shape = Shape {
            grid,
            block,
            smem: 0,
        };
        match ty {
            GgmlTy::Iq4Xs => KernelPick::of::<crate::ops::gguf::GgufExpertGemmIq4Xs>(shape),
            GgmlTy::Q4K => KernelPick::of::<crate::ops::gguf::GgufExpertGemmQ4K>(shape),
            GgmlTy::Q5K => KernelPick::of::<crate::ops::gguf::GgufExpertGemmQ5K>(shape),
            GgmlTy::Q6K => KernelPick::of::<crate::ops::gguf::GgufExpertGemmQ6K>(shape),
            other => panic!(
                "owl_gguf_expert_gemm: {} 未移植（已移植 = IQ4_XS/Q4_K/Q5_K；加型 = wrapper + spec + 本行）",
                other.name()
            ),
        }
    }

    /// **per-entry 专家 GEMM**（decode 档）：`grid = (ceil(rows/n_warps), entries)`，
    /// 每条 entry 读自己的槽号 —— 比 grouped 档（grid.y = 槽数 256）省掉两百多列空 CTA。
    pub fn expert_gemm_entry(ty: GgmlTy, entries: usize, rows: usize) -> KernelPick {
        let (grid, block) = fam::gemm_geom(entries, rows);
        let shape = Shape {
            grid,
            block,
            smem: 0,
        };
        match ty {
            GgmlTy::Iq4Xs => KernelPick::of::<crate::ops::gguf::GgufExpertGemmEntryIq4Xs>(shape),
            GgmlTy::Q4K => KernelPick::of::<crate::ops::gguf::GgufExpertGemmEntryQ4K>(shape),
            GgmlTy::Q5K => KernelPick::of::<crate::ops::gguf::GgufExpertGemmEntryQ5K>(shape),
            GgmlTy::Q6K => KernelPick::of::<crate::ops::gguf::GgufExpertGemmEntryQ6K>(shape),
            other => panic!(
                "owl_gguf_expert_gemm_entry: {} 未移植（已移植 = IQ4_XS/Q4_K/Q5_K）",
                other.name()
            ),
        }
    }

    /// **`off[]` → `route[]`**（2026-12-16 M5-g）：一发 1 CTA 的二分，
    /// 把 `disp` 档每 CTA 一次的 8 步依赖 L2 读收成**每层一次**。
    /// `entries` 个线程、block 256 ⇒ grid = ceil(entries/256)。
    pub fn route_from_off(entries: usize, _slots: usize) -> KernelPick {
        let block = 256usize;
        let grid = (entries.max(1).div_ceil(block) as u32, 1, 1);
        KernelPick::of::<crate::ops::gguf::GgufRouteFromOff>(Shape {
            grid,
            block: (block as u32, 1, 1),
            smem: 0,
        })
    }

    /// **两行/流水档**（M5-k）：一个 warp 吃**相邻两行** ⇒ 权重读 2× 连续。
    /// 只对短行净赚（`EXPERT_ENTRY2_MAX_ROW_BYTES`），调用方按行宽选。
    pub fn expert_gemm_entry2(ty: GgmlTy, entries: usize, rows: usize) -> KernelPick {
        let (_, block) = fam::gemm_geom(entries, rows);
        let grid = (
            (rows.div_ceil(2 * fam::N_WARPS as usize)) as u32,
            entries as u32,
            1,
        );
        let shape = Shape {
            grid,
            block,
            smem: 0,
        };
        match ty {
            GgmlTy::Iq4Xs => KernelPick::of::<crate::ops::gguf::GgufExpertGemmEntry2Iq4Xs>(shape),
            GgmlTy::Q4K => KernelPick::of::<crate::ops::gguf::GgufExpertGemmEntry2Q4K>(shape),
            GgmlTy::Q5K => KernelPick::of::<crate::ops::gguf::GgufExpertGemmEntry2Q5K>(shape),
            GgmlTy::Q6K => KernelPick::of::<crate::ops::gguf::GgufExpertGemmEntry2Q6K>(shape),
            other => panic!(
                "owl_gguf_expert_gemm_entry2: {} 未移植（已移植 = IQ4_XS/Q4_K/Q5_K/Q6_K）",
                other.name()
            ),
        }
    }

    /// **dispatch 序 per-entry 专家 GEMM**（2026-12-13 W1）：`grid = (ceil(rows/n_warps), entries)`，
    /// 槽号由核内 `upper_bound(off, entry)` 得出 —— 与 grouped 档**同参数表、同输出序**，
    /// 只把「256 列空 CTA」换成「一 entry 一列」。
    ///
    /// 台子定谳（`gguf_expert_bench`，生产形状 entries=8）：
    /// gate/up 28.4→7.7 µs、down 99.7→10.4 µs（grouped 档的 grid.y = 256 槽，
    /// decode 一步只有 8 条 entry ⇒ 248 列 CTA 立即 return 但照付发射/调度价）。
    pub fn expert_gemm_disp(ty: GgmlTy, entries: usize, rows: usize) -> KernelPick {
        let (grid, block) = fam::gemm_geom(entries, rows);
        let shape = Shape {
            grid,
            block,
            smem: 0,
        };
        match ty {
            GgmlTy::Iq4Xs => KernelPick::of::<crate::ops::gguf::GgufExpertGemmDispIq4Xs>(shape),
            GgmlTy::Q4K => KernelPick::of::<crate::ops::gguf::GgufExpertGemmDispQ4K>(shape),
            GgmlTy::Q5K => KernelPick::of::<crate::ops::gguf::GgufExpertGemmDispQ5K>(shape),
            GgmlTy::Q6K => KernelPick::of::<crate::ops::gguf::GgufExpertGemmDispQ6K>(shape),
            other => panic!(
                "owl_gguf_expert_gemm_disp: {} 未移植（已移植 = IQ4_XS/Q4_K/Q5_K）",
                other.name()
            ),
        }
    }

    /// **gate|up 一发（silu + 激活量化烘在内）**（2026-12-13 W23 = §40.3-B）：
    /// `grid = (rows/32, entries)`、`block = (32, 8)` —— 一个 CTA 覆盖恰好
    /// 32 行（一个 q8_1 块）以完成块内 max/sum 归约。
    ///
    /// 调用方必须先过**型相等 + `rows % 32 == 0` + `k >= 块宽`** 门（模型侧
    /// `expert_gguf_gemm_gu_disp` 里逐项拒）；这里只做分派。
    pub fn expert_gemm_gu_disp(ty: GgmlTy, entries: usize, rows: usize) -> KernelPick {
        let (grid, block) = fam::expert_gu_geom(entries, rows);
        let shape = Shape {
            grid,
            block,
            smem: 0,
        };
        match ty {
            GgmlTy::Iq4Xs => KernelPick::of::<crate::ops::gguf::GgufExpertGemmGuDispIq4Xs>(shape),
            GgmlTy::Q4K => KernelPick::of::<crate::ops::gguf::GgufExpertGemmGuDispQ4K>(shape),
            GgmlTy::Q5K => KernelPick::of::<crate::ops::gguf::GgufExpertGemmGuDispQ5K>(shape),
            GgmlTy::Q6K => KernelPick::of::<crate::ops::gguf::GgufExpertGemmGuDispQ6K>(shape),
            other => panic!(
                "owl_gguf_expert_gemm_gu_disp: {} 未移植（已移植 = IQ4_XS/Q4_K/Q5_K/Q6_K）",
                other.name()
            ),
        }
    }

    /// **gate|up 一发的 route 档**（M5-i）：同几何同门，只换符号
    /// （`off` 位置传 `route[entries]`）。门与 `expert_gemm_gu_disp` 相同。
    pub fn expert_gemm_gu_entry(ty: GgmlTy, entries: usize, rows: usize) -> KernelPick {
        let (grid, block) = fam::expert_gu_geom(entries, rows);
        let shape = Shape {
            grid,
            block,
            smem: 0,
        };
        match ty {
            GgmlTy::Iq4Xs => KernelPick::of::<crate::ops::gguf::GgufExpertGemmGuEntryIq4Xs>(shape),
            GgmlTy::Q4K => KernelPick::of::<crate::ops::gguf::GgufExpertGemmGuEntryQ4K>(shape),
            GgmlTy::Q5K => KernelPick::of::<crate::ops::gguf::GgufExpertGemmGuEntryQ5K>(shape),
            GgmlTy::Q6K => KernelPick::of::<crate::ops::gguf::GgufExpertGemmGuEntryQ6K>(shape),
            other => panic!(
                "owl_gguf_expert_gemm_gu_entry: {} 未移植（已移植 = IQ4_XS/Q4_K/Q5_K/Q6_K）",
                other.name()
            ),
        }
    }

    /// **专家 MMA 多 J 分档版**（P8）：`grid = (rows/I, 1, slots)`，核内按本专家的
    /// 行数选 J（72 / 136 / 208）⇒ 热专家的权重块**只读一遍**。
    /// smem 取三档最大（J=208）；三档占用率本来都是 1 CTA/SM，分档不掉档。
    pub fn expert_mmq_jtb(ty: GgmlTy, rows: usize, slots: usize) -> KernelPick {
        use crate::family::gguf as famg;
        let shape = Shape {
            grid: (
                rows.div_ceil(famg::EXPERT_MMQ_I).max(1) as u32,
                1,
                slots.max(1) as u32,
            ),
            block: (32, 8, 1),
            smem: famg::mmq2_smem_for(ty, famg::EXPERT_MMQ_JTB_J_MAX) as u32,
        };
        match ty {
            GgmlTy::Iq4Xs => KernelPick::of::<crate::ops::gguf::GgufExpertMmqJtbIq4Xs>(shape),
            GgmlTy::Q4K => KernelPick::of::<crate::ops::gguf::GgufExpertMmqJtbQ4K>(shape),
            other => panic!(
                "owl_gguf_expert_mmq_jtb: {} 未实例化（只 IQ4_XS/Q4_K）",
                other.name()
            ),
        }
    }

    /// **专家 MMA 列内循环版**（P7）：`grid = (rows/I, 1, slots)` —— 每 CTA 自己
    /// 循环该专家的所有 m-tile ⇒ **零空 CTA**（见 `gguf_expert_mmq_jt.cu` 头注）。
    pub fn expert_mmq_jt(
        ty: GgmlTy,
        rows: usize,
        m_pad: usize,
        slots: usize,
        j: usize,
    ) -> KernelPick {
        let shape = Shape {
            grid: (
                rows.div_ceil(crate::family::gguf::EXPERT_MMQ_I).max(1) as u32,
                1,
                slots.max(1) as u32,
            ),
            block: (32, 8, 1),
            smem: crate::family::gguf::mmq2_smem_for(ty, j) as u32,
        };
        let _ = m_pad;
        use crate::family::gguf as famg;
        match (ty, j) {
            (GgmlTy::Iq4Xs, famg::EXPERT_MMQ_J_MID) => {
                KernelPick::of::<crate::ops::gguf::GgufExpertMmqJtIq4XsJ72>(shape)
            }
            (GgmlTy::Q4K, famg::EXPERT_MMQ_J_MID) => {
                KernelPick::of::<crate::ops::gguf::GgufExpertMmqJtQ4KJ72>(shape)
            }
            (GgmlTy::Iq4Xs, famg::EXPERT_MMQ_J_XL) => {
                KernelPick::of::<crate::ops::gguf::GgufExpertMmqJtIq4Xs>(shape)
            }
            (GgmlTy::Q4K, famg::EXPERT_MMQ_J_XL) => {
                KernelPick::of::<crate::ops::gguf::GgufExpertMmqJtQ4K>(shape)
            }
            (other, jj) => panic!(
                "owl_gguf_expert_mmq_jt: {} 未实例化（已实例化 = IQ4_XS/Q4_K × J{{72,208}}；得 j={jj}）",
                other.name()
            ),
        }
    }

    /// **专家 MMA 档**（2026-12-13 W3）：`grid = (rows/I, m_pad/J, slots)`。
    /// 走 `vendor2` 的 MoE 分支（P5/P5b：J=48 / 136 档 stream_k=false）。
    /// `j` 由调用方按 `count_est` 选（`family::gguf::expert_mmq_j`）。
    pub fn expert_mmq(ty: GgmlTy, rows: usize, m_pad: usize, slots: usize, j: usize) -> KernelPick {
        let (grid, block) = crate::family::gguf::expert_mmq_geom(rows, m_pad, slots, j);
        let shape = Shape {
            grid,
            block,
            smem: crate::family::gguf::mmq2_smem_for(ty, j) as u32,
        };
        use crate::family::gguf as famg;
        match (ty, j) {
            (GgmlTy::Iq4Xs, famg::EXPERT_MMQ_J) => {
                KernelPick::of::<crate::ops::gguf::GgufExpertMmqIq4Xs>(shape)
            }
            (GgmlTy::Q4K, famg::EXPERT_MMQ_J) => {
                KernelPick::of::<crate::ops::gguf::GgufExpertMmqQ4K>(shape)
            }
            (GgmlTy::Iq4Xs, famg::EXPERT_MMQ_J_MID) => {
                KernelPick::of::<crate::ops::gguf::GgufExpertMmqIq4XsJ72>(shape)
            }
            (GgmlTy::Q4K, famg::EXPERT_MMQ_J_MID) => {
                KernelPick::of::<crate::ops::gguf::GgufExpertMmqQ4KJ72>(shape)
            }
            (GgmlTy::Iq4Xs, famg::EXPERT_MMQ_J_XL) => {
                KernelPick::of::<crate::ops::gguf::GgufExpertMmqIq4XsJ208>(shape)
            }
            (GgmlTy::Q4K, famg::EXPERT_MMQ_J_XL) => {
                KernelPick::of::<crate::ops::gguf::GgufExpertMmqQ4KJ208>(shape)
            }
            (GgmlTy::Iq4Xs, famg::EXPERT_MMQ_J_LARGE) => {
                KernelPick::of::<crate::ops::gguf::GgufExpertMmqIq4XsJ136>(shape)
            }
            (GgmlTy::Q4K, famg::EXPERT_MMQ_J_LARGE) => {
                KernelPick::of::<crate::ops::gguf::GgufExpertMmqQ4KJ136>(shape)
            }
            (other, jj) => panic!(
                "owl_gguf_expert_mmq: {} 未实例化（已实例化 = IQ4_XS/Q4_K × J{{48,72,136}}；得 j={jj}）",
                other.name()
            ),
        }
    }

    /// **GGUF GEMM**(按型选入口;`m`/`n` 定网格)。权重块型 = `GgmlTy`,
    /// 未移植型 **panic 带可读信息**(picker 契约:编程错误当场炸,不许静默兜底)。
    pub fn gemm(ty: GgmlTy, m: usize, n: usize) -> KernelPick {
        let (grid, block) = fam::gemm_geom(m, n);
        let shape = Shape {
            grid,
            block,
            smem: 0,
        };
        match ty {
            GgmlTy::Q8_0 => KernelPick::of::<crate::ops::gguf::GgufGemmQ8_0>(shape),
            GgmlTy::Q4K => KernelPick::of::<crate::ops::gguf::GgufGemmQ4K>(shape),
            GgmlTy::Q5K => KernelPick::of::<crate::ops::gguf::GgufGemmQ5K>(shape),
            GgmlTy::Q6K => KernelPick::of::<crate::ops::gguf::GgufGemmQ6K>(shape),
            // IQ 族(2026-10-20;REQ-GGUF-04):MMVQ 走原生 vec_dot(q8_1 激活)
            GgmlTy::Iq4Nl => KernelPick::of::<crate::ops::gguf::GgufGemmIq4Nl>(shape),
            GgmlTy::Iq4Xs => KernelPick::of::<crate::ops::gguf::GgufGemmIq4Xs>(shape),
            GgmlTy::Iq3Xxs => KernelPick::of::<crate::ops::gguf::GgufGemmIq3Xxs>(shape),
            GgmlTy::Iq3S => KernelPick::of::<crate::ops::gguf::GgufGemmIq3S>(shape),
            GgmlTy::Q2K => KernelPick::of::<crate::ops::gguf::GgufGemmQ2K>(shape),
            GgmlTy::Q3K => KernelPick::of::<crate::ops::gguf::GgufGemmQ3K>(shape),
            GgmlTy::Iq2Xxs => KernelPick::of::<crate::ops::gguf::GgufGemmIq2Xxs>(shape),
            GgmlTy::Iq2Xs => KernelPick::of::<crate::ops::gguf::GgufGemmIq2Xs>(shape),
            GgmlTy::Iq2S => KernelPick::of::<crate::ops::gguf::GgufGemmIq2S>(shape),
            GgmlTy::Iq1S => KernelPick::of::<crate::ops::gguf::GgufGemmIq1S>(shape),

            other => panic!(
                "owl_gguf_gemm: {} 未移植(已移植集 = {:?};设计 REQ-GGUF-04 / R3)",
                other.name(),
                fam::PORTED
            ),
        }
    }

    /// **Q8_0 MMVQ + scale_silu epilogue**（HC down）
    pub fn gemm_scale_silu(ty: GgmlTy, m: usize, n: usize) -> KernelPick {
        assert_eq!(ty, GgmlTy::Q8_0, "gguf.gemm_scale_silu: 只实例化 Q8_0");
        let (grid, block) = fam::gemm_geom(m, n);
        KernelPick::of::<crate::ops::gguf::GgufGemmQ8_0ScaleSilu>(Shape { grid, block, smem: 0 })
    }

    /// **Q8_0 MMVQ + scale_silu epilogue：CTA 内双 K 半段**（HC down verify）
    /// grid 同 `gemm_geom`（(ceil(n/4), m)），block=(32,8)：4 行 × 2 个 K 半段。
    pub fn gemm_scale_silu_ks2(ty: GgmlTy, m: usize, n: usize) -> KernelPick {
        assert_eq!(ty, GgmlTy::Q8_0, "gguf.gemm_scale_silu_ks2: 只实例化 Q8_0");
        let (grid, _) = fam::gemm_geom(m, n);
        KernelPick::of::<crate::ops::gguf::GgufGemmQ8_0ScaleSiluKs2>(Shape {
            grid,
            block: (32, 8, 1),
            smem: 0,
        })
    }

    /// **权重复用 GEMM**(prefill;W-2):`grid = (ceil(n/n_warps), ceil(m/TILE_MT))`
    pub fn gemm_tile(ty: GgmlTy, m: usize, n: usize) -> KernelPick {
        let (grid, block) = fam::gemm_tile_geom(m, n);
        let shape = Shape {
            grid,
            block,
            smem: 0,
        };
        match ty {
            GgmlTy::Q8_0 => KernelPick::of::<crate::ops::gguf::GgufTileQ8_0>(shape),
            GgmlTy::Q4K => KernelPick::of::<crate::ops::gguf::GgufTileQ4K>(shape),
            GgmlTy::Q5K => KernelPick::of::<crate::ops::gguf::GgufTileQ5K>(shape),
            GgmlTy::Q6K => KernelPick::of::<crate::ops::gguf::GgufTileQ6K>(shape),
            GgmlTy::Q2K => KernelPick::of::<crate::ops::gguf::GgufTileQ2K>(shape),
            GgmlTy::Q3K => KernelPick::of::<crate::ops::gguf::GgufTileQ3K>(shape),
            GgmlTy::Iq1S => KernelPick::of::<crate::ops::gguf::GgufTileIQ1S>(shape),
            GgmlTy::Iq2Xxs => KernelPick::of::<crate::ops::gguf::GgufTileIQ2XXS>(shape),
            GgmlTy::Iq2Xs => KernelPick::of::<crate::ops::gguf::GgufTileIQ2XS>(shape),
            GgmlTy::Iq2S => KernelPick::of::<crate::ops::gguf::GgufTileIQ2S>(shape),
            GgmlTy::Iq3Xxs => KernelPick::of::<crate::ops::gguf::GgufTileIQ3XXS>(shape),
            GgmlTy::Iq3S => KernelPick::of::<crate::ops::gguf::GgufTileIQ3S>(shape),
            GgmlTy::Iq4Nl => KernelPick::of::<crate::ops::gguf::GgufTileIQ4NL>(shape),
            GgmlTy::Iq4Xs => KernelPick::of::<crate::ops::gguf::GgufTileIQ4XS>(shape),
            other => panic!(
                "owl_gguf_gemm_tile: {} 未移植(复用臂集 = {:?})",
                other.name(),
                fam::PORTED
            ),
        }
    }

    /// **smem 复用 GEMM**(prefill 的算术杠杆;W-2b):`grid = (ceil(n/NT), ceil(m/MT))` + **动态 smem 66048B**(>48KB ⇒ server 走 opt-in 通道)
    pub fn gemm_smem(ty: GgmlTy, m: usize, n: usize) -> KernelPick {
        let (grid, block) = fam::smem_geom(m, n);
        let shape = Shape {
            grid,
            block,
            smem: fam::smem_bytes() as u32,
        };
        match ty {
            GgmlTy::Q8_0 => KernelPick::of::<crate::ops::gguf::GgufSmemQ8_0>(shape),
            GgmlTy::Q4K => KernelPick::of::<crate::ops::gguf::GgufSmemQ4K>(shape),
            GgmlTy::Q5K => KernelPick::of::<crate::ops::gguf::GgufSmemQ5K>(shape),
            GgmlTy::Q6K => KernelPick::of::<crate::ops::gguf::GgufSmemQ6K>(shape),
            other => panic!(
                "owl_gguf_gemm_smem: {} 未移植(smem 臂集 = {:?})",
                other.name(),
                fam::PORTED
            ),
        }
    }

    /// **官方 MMQ**(W-2c;tensor-core prefill):`grid = (ceil(n/32), ceil(m/4))`,
    /// `block = (32, 4)`,`smem = 0`(tile 为静态 `__shared__`)。
    pub fn mmq(ty: GgmlTy, m: usize, n: usize) -> KernelPick {
        let (grid, block) = fam::mmq_geom(ty, m, n);
        let shape = Shape {
            grid,
            block,
            smem: 0,
        };
        match ty {
            GgmlTy::Q8_0 => KernelPick::of::<crate::ops::gguf::GgufMmqQ8_0>(shape),
            GgmlTy::Q4K => KernelPick::of::<crate::ops::gguf::GgufMmqQ4K>(shape),
            GgmlTy::Q5K => KernelPick::of::<crate::ops::gguf::GgufMmqQ5K>(shape),
            GgmlTy::Q6K => KernelPick::of::<crate::ops::gguf::GgufMmqQ6K>(shape),
            other => panic!(
                "owl_gguf_mmq: {} 未移植(MMQ 集 = Q4_K/Q5_K/Q6_K/Q8_0)",
                other.name()
            ),
        }
    }

    /// **行窗解量化**(W-2d;dequant+cuBLAS 的喂料手)
    pub fn dequant_range(ty: GgmlTy, rows: usize, k: usize) -> KernelPick {
        let (grid, block) = fam::range_geom(ty, rows, k).unwrap_or_else(|| {
            panic!(
                "owl_gguf_dequant_range: {} 未移植或 k={k} 非块整数倍",
                ty.name()
            )
        });
        let shape = Shape {
            grid,
            block,
            smem: 0,
        };
        match ty {
            GgmlTy::Q8_0 => KernelPick::of::<crate::ops::gguf::GgufRangeQ8_0>(shape),
            GgmlTy::Q4K => KernelPick::of::<crate::ops::gguf::GgufRangeQ4K>(shape),
            GgmlTy::Q5K => KernelPick::of::<crate::ops::gguf::GgufRangeQ5K>(shape),
            GgmlTy::Q6K => KernelPick::of::<crate::ops::gguf::GgufRangeQ6K>(shape),
            GgmlTy::Iq4Nl => KernelPick::of::<crate::ops::gguf::GgufRangeIq4Nl>(shape),
            GgmlTy::Iq4Xs => KernelPick::of::<crate::ops::gguf::GgufRangeIq4Xs>(shape),
            GgmlTy::Iq3Xxs => KernelPick::of::<crate::ops::gguf::GgufRangeIq3Xxs>(shape),
            GgmlTy::Iq3S => KernelPick::of::<crate::ops::gguf::GgufRangeIq3S>(shape),
            GgmlTy::Q2K => KernelPick::of::<crate::ops::gguf::GgufRangeQ2K>(shape),
            GgmlTy::Q3K => KernelPick::of::<crate::ops::gguf::GgufRangeQ3K>(shape),
            GgmlTy::Iq2Xxs => KernelPick::of::<crate::ops::gguf::GgufRangeIq2Xxs>(shape),
            GgmlTy::Iq2Xs => KernelPick::of::<crate::ops::gguf::GgufRangeIq2Xs>(shape),
            GgmlTy::Iq2S => KernelPick::of::<crate::ops::gguf::GgufRangeIq2S>(shape),
            GgmlTy::Iq1S => KernelPick::of::<crate::ops::gguf::GgufRangeIq1S>(shape),

            other => panic!("owl_gguf_dequant_range: {} 未移植", other.name()),
        }
    }

    /// **激活量化 → `block_q8_1_mmq`**(W-2f):`grid=(m, ceil(k/512),1)`、`block=(128,1,1)`
    pub fn mmq2_quant(ds4: bool, bf16: bool, m: usize, k: usize) -> KernelPick {
        let (grid, block) = fam::mmq2_quant_geom(m, k);
        let shape = Shape {
            grid,
            block,
            smem: 0,
        };
        match (ds4, bf16) {
            (true, false) => KernelPick::of::<crate::ops::gguf::GgufMmq2QuantDs4>(shape),
            (false, false) => KernelPick::of::<crate::ops::gguf::GgufMmq2QuantD4>(shape),
            (true, true) => KernelPick::of::<crate::ops::gguf::GgufMmq2QuantDs4Bf16>(shape),
            (false, true) => KernelPick::of::<crate::ops::gguf::GgufMmq2QuantD4Bf16>(shape),
        }
    }

    /// **MMQ2 D4 量化 + 内维 32 元素块表 gather 折叠**：几何同 `mmq2_quant`。
    pub fn mmq2_quant_d4_tiled(m: usize, k: usize) -> KernelPick {
        let (grid, block) = fam::mmq2_quant_geom(m, k);
        KernelPick::of::<crate::ops::gguf::GgufMmq2QuantD4Tiled>(Shape {
            grid,
            block,
            smem: 0,
        })
    }

    /// **silu(gate)⊙up + MMQ2 D4 量化单发**：几何同 `mmq2_quant`。
    pub fn silu_mul_quant_mmq2_d4(m: usize, k: usize) -> KernelPick {
        let (grid, block) = fam::mmq2_quant_geom(m, k);
        KernelPick::of::<crate::ops::gguf::GgufSiluMulQuantD4>(Shape {
            grid,
            block,
            smem: 0,
        })
    }

    /// **多矩阵一发 MMQ2**（2026-12-13 W22）：`grid=(max_n/I, 1, n_mats)`。
    ///
    /// 动机 = 单元台子实测「MMQ2 时间与 m 无关、只跟 CTA 数走」：8 CTA 的
    /// `shexp 512×2048` 只有 65 GB/s（9% 峰），而 192 CTA 的 `qkv` 329 GB/s。
    /// verify 一轮 250 发 q8_0 里绝大多数是个位数 CTA 的小形状。
    /// 只挂 J=8 三型（verify/decode 的 m ≤ 8）；其余型/档 **响亮拒**。
    pub fn mmq2_mm(ty: GgmlTy, m: usize, n: usize, n_mats: usize) -> KernelPick {
        let (grid, block) = fam::mmq2_mm_geom(n, m, n_mats);
        let smem = fam::mmq2_smem_for(ty, 8) as u32;
        let shape = Shape { grid, block, smem };
        match ty {
            GgmlTy::Q8_0 => KernelPick::of::<crate::ops::gguf::GgufMmq2MmQ8_0J8>(shape),
            GgmlTy::Q5K => KernelPick::of::<crate::ops::gguf::GgufMmq2MmQ5KJ8>(shape),
            GgmlTy::Q6K => KernelPick::of::<crate::ops::gguf::GgufMmq2MmQ6KJ8>(shape),
            other => panic!(
                "owl_gguf_mmq2_mm: {} 未实例化（已实例化 = Q8_0/Q5K/Q6K × J8）",
                other.name()
            ),
        }
    }

    /// **同输入组批一发**（2026-12-13 W24）：`grid=(ceil(n/I), 1, N)`。
    ///
    /// 与 [`mmq2_mm`] 的区别：那张走 MoE 配方（指针表 + ids/bounds + 分段 xq），
    /// 这张走“N 张读同一份 xq”的 dense 组（无表、按 z 选权重、输出 arena 分段）。
    /// 只挂已实例化的 (型 × N)；其余**响亮拒**（准入判据在
    /// `family::gguf::mmq2_grp_ok`，调用方先过那道门）。
    pub fn group_gemm(ty: GgmlTy, m: usize, n: usize, n_mats: usize) -> KernelPick {
        let (grid, block) = fam::mmq2_grp_geom(n, m, n_mats);
        let smem = fam::mmq2_smem_for(ty, 8) as u32;
        let shape = Shape { grid, block, smem };
        match (ty, n_mats) {
            (GgmlTy::Q8_0, 2) => KernelPick::of::<crate::ops::gguf::GgufMmq2Grp2Q8_0J8>(shape),
            (GgmlTy::Q5K, 2) => KernelPick::of::<crate::ops::gguf::GgufMmq2Grp2Q5KJ8>(shape),
            (GgmlTy::Q6K, 2) => KernelPick::of::<crate::ops::gguf::GgufMmq2Grp2Q6KJ8>(shape),
            (GgmlTy::Q8_0, 4) => KernelPick::of::<crate::ops::gguf::GgufMmq2Grp4Q8_0J8>(shape),
            (GgmlTy::Q5K, 4) => KernelPick::of::<crate::ops::gguf::GgufMmq2Grp4Q5KJ8>(shape),
            (GgmlTy::Q6K, 4) => KernelPick::of::<crate::ops::gguf::GgufMmq2Grp4Q6KJ8>(shape),
            other => panic!(
                "owl_gguf_mmq2_grp: {} × N={} 未实例化（已实例化 = Q8_0/Q5K/Q6K × N∈{{2,4}}）",
                other.0.name(),
                other.1
            ),
        }
    }

    /// **Q8_0 PAIR MMVQ**（Strata `native_mmvq_pair` 照抄）：
    /// `grid=(2·n,1,1)`（前 n 块 w0、后 n 块 w1）、`block=(32,4,1)`、smem=0。
    /// 准入由 `family::gguf::mmq2_grp2_pair_ok` 先判（ty Q8_0 / N=2 / m=4 / k≥1024）。
    pub fn group_pair_q8_0(ty: GgmlTy, m: usize, n: usize, n_mats: usize) -> KernelPick {
        assert!(
            matches!(ty, GgmlTy::Q8_0) && m == 4 && n_mats == 2 && n > 0,
            "owl_gguf_q8_0_pair_m4_f16: 非法形状 ty={} m={} n={} n_mats={}",
            ty.name(),
            m,
            n,
            n_mats
        );
        let shape = Shape {
            grid: ((2 * n) as u32, 1, 1),
            block: (32, 4, 1),
            smem: 0,
        };
        KernelPick::of::<crate::ops::gguf::GgufMmq2Grp2Q8_0J8Mmvq>(shape)
    }

    /// **异构组批**（2026-12-13 W26）：`grid=(ceil(max_n/I), 1, N)`。
    pub fn group_hetero(ty: GgmlTy, m: usize, k: usize, max_n: usize, n_mats: usize) -> KernelPick {
        let (grid, block) = fam::mmq2_grp4h_geom(max_n, m, n_mats);
        let smem = fam::mmq2_smem_for(ty, 8) as u32;
        let shape = Shape { grid, block, smem };
        let _ = k;
        match ty {
            GgmlTy::Q8_0 => KernelPick::of::<crate::ops::gguf::GgufMmq2Grp4hQ8_0J8>(shape),
            GgmlTy::Q5K => KernelPick::of::<crate::ops::gguf::GgufMmq2Grp4hQ5KJ8>(shape),
            GgmlTy::Q6K => KernelPick::of::<crate::ops::gguf::GgufMmq2Grp4hQ6KJ8>(shape),
            other => panic!("owl_mmq2_grp4h: {} 未实例化", other.name()),
        }
    }

    /// **Q8_0 J=8 双组 split-K**（单发，无 scratch）：`grid=(n/32,1,1)`、
    /// `block=(32,4,1)`（4 warp = 2 K 半段 × 2 warp）、smem=23040 B。
    /// 准入由 models 侧 `family::gguf::mmq2_q8_0_dual_ok` 先判（含 `k%512==0`）。
    pub fn mmq2_q8_0_j8_dual(ty: GgmlTy, m: usize, n: usize) -> KernelPick {
        assert!(
            matches!(ty, GgmlTy::Q8_0) && m >= 1 && m <= fam::MMQ2_TINY_J && n.is_multiple_of(32),
            "owl_mmq2_q8_0_j8_dual: 非法形状 ty={} m={} n={}",
            ty.name(),
            m,
            n
        );
        let shape = Shape {
            grid: ((n / 32) as u32, 1, 1),
            block: (32, 4, 1),
            smem: 23040,
        };
        KernelPick::of::<crate::ops::gguf::GgufMmq2Q8_0J8Dual>(shape)
    }

    /// **Q5_K J=8 双矩阵单发**（同激活，打包行输出）：`grid=(n1/64+n2/64,1,1)`、
    /// `block=(32,4,1)`、smem=21024 B。准入由 `mmq2_q5k_pair_ok` 先判。
    pub fn mmq2_q5k_pair_ld(ty: GgmlTy, m: usize, n1: usize, n2: usize) -> KernelPick {
        assert!(
            matches!(ty, GgmlTy::Q5K)
                && m >= 1
                && m <= fam::MMQ2_TINY_J
                && n1.is_multiple_of(64)
                && n2.is_multiple_of(64),
            "owl_mmq2_q5k_pair_ld: 非法形状 ty={} m={} n1={} n2={}",
            ty.name(),
            m,
            n1,
            n2
        );
        let shape = Shape {
            grid: ((n1 / 64 + n2 / 64) as u32, 1, 1),
            block: (32, 4, 1),
            smem: 21024,
        };
        KernelPick::of::<crate::ops::gguf::GgufMmq2Q5KPairLd>(shape)
    }

    /// **Q8_0 组2 + split-K**：`grid=(n/32,1,2)`、`block=(32,4,1)`、smem=23040。
    pub fn group_q8_0_dual(ty: GgmlTy, m: usize, n: usize) -> KernelPick {
        assert!(
            matches!(ty, GgmlTy::Q8_0)
                && m >= 1
                && m <= fam::MMQ2_TINY_J
                && n.is_multiple_of(32)
                && n <= 4096,
            "owl_mmq2_grp2_q8_0_j8_dual: 非法形状 ty={} m={} n={}",
            ty.name(),
            m,
            n
        );
        let shape = Shape {
            grid: ((n / 32) as u32, 1, 2),
            block: (32, 4, 1),
            smem: 23040,
        };
        KernelPick::of::<crate::ops::gguf::GgufMmq2Grp2Q8_0J8Dual>(shape)
    }

    /// **HC up(Q6_K)+mix+inject+xq 单核**（2026-12-23）：`aux = [t, h]`。
    /// grid = `(h/32 + 4·t, 1, 1)`，block = `(32, 8)`（256 线程；前 4 warp 做
    /// Q6_K J=8 I=64 tile，全部 8 warp 做 mix/quant，inject 段 256 线程）。
    pub fn hc_up_mix_q6k_f16(t: usize, h: usize) -> KernelPick {
        assert!(h > 0 && h.is_multiple_of(32), "hc_up_mix_q6k: h % 32 == 0（得 {h}）");
        assert!((1..=8).contains(&t), "hc_up_mix_q6k: 1<=t<=8（得 {t}）");
        let shape = Shape {
            grid: ((h / 32 + 4 * t) as u32, 1, 1),
            block: (32, 8, 1),
            smem: 0,
        };
        KernelPick::of::<crate::ops::gguf::GgufHcUpMixQ6KF16>(shape)
    }

    /// **head 版 int8-MMA MMQ**(W-2f):几何 = `{grid:(n/128, m/J, 1), block:(32,8), smem}`
    pub fn mmq2(ty: GgmlTy, m: usize, n: usize) -> KernelPick {
        let j = fam::mmq2_j_for(ty, m);
        // ⚠️ smem **逐型**(X 面 stride:76 / 84 / 100;见 `mmq2_sram_stride_for`)
        let (grid, block, _) = fam::mmq2_geom(m, n, j);
        let smem = fam::mmq2_smem_for(ty, j) as u32;
        let shape = Shape { grid, block, smem };
        let entry = fam::mmq2_entry_for(ty, m).unwrap_or_else(|| {
            panic!(
                "owl_gguf_mmq2: {} 未移植(已移植集 = {:?})",
                ty.name(),
                fam::PORTED
            )
        });
        let pick = match entry {
            fam::MMQ2_Q8_0_J16 => KernelPick::of::<crate::ops::gguf::GgufMmq2Q8_0J16>(shape),
            fam::MMQ2_Q4K_J16 => KernelPick::of::<crate::ops::gguf::GgufMmq2Q4KJ16>(shape),
            fam::MMQ2_Q5K_J16 => KernelPick::of::<crate::ops::gguf::GgufMmq2Q5KJ16>(shape),
            fam::MMQ2_Q6K_J16 => KernelPick::of::<crate::ops::gguf::GgufMmq2Q6KJ16>(shape),
            fam::MMQ2_IQ4XS_J16 => KernelPick::of::<crate::ops::gguf::GgufMmq2IQ4XSJ16>(shape),
            fam::MMQ2_IQ3S_J16 => KernelPick::of::<crate::ops::gguf::GgufMmq2IQ3SJ16>(shape),
            fam::MMQ2_IQ3XXS_J16 => KernelPick::of::<crate::ops::gguf::GgufMmq2IQ3XXSJ16>(shape),
            fam::MMQ2_Q3K_J16 => KernelPick::of::<crate::ops::gguf::GgufMmq2Q3KJ16>(shape),
            fam::MMQ2_IQ2S_J16 => KernelPick::of::<crate::ops::gguf::GgufMmq2IQ2SJ16>(shape),
            fam::MMQ2_IQ2XS_J16 => KernelPick::of::<crate::ops::gguf::GgufMmq2IQ2XSJ16>(shape),
            fam::MMQ2_Q8_0_J8 => KernelPick::of::<crate::ops::gguf::GgufMmq2Q8_0J8>(shape),
            fam::MMQ2_Q4K_J8 => KernelPick::of::<crate::ops::gguf::GgufMmq2Q4KJ8>(shape),
            fam::MMQ2_Q5K_J8 => KernelPick::of::<crate::ops::gguf::GgufMmq2Q5KJ8>(shape),
            fam::MMQ2_Q6K_J8 => KernelPick::of::<crate::ops::gguf::GgufMmq2Q6KJ8>(shape),
            fam::MMQ2_IQ4XS_J8 => KernelPick::of::<crate::ops::gguf::GgufMmq2IQ4XSJ8>(shape),
            fam::MMQ2_IQ3S_J8 => KernelPick::of::<crate::ops::gguf::GgufMmq2IQ3SJ8>(shape),
            fam::MMQ2_IQ3XXS_J8 => KernelPick::of::<crate::ops::gguf::GgufMmq2IQ3XXSJ8>(shape),
            fam::MMQ2_Q3K_J8 => KernelPick::of::<crate::ops::gguf::GgufMmq2Q3KJ8>(shape),
            fam::MMQ2_IQ2S_J8 => KernelPick::of::<crate::ops::gguf::GgufMmq2IQ2SJ8>(shape),
            fam::MMQ2_IQ2XS_J8 => KernelPick::of::<crate::ops::gguf::GgufMmq2IQ2XSJ8>(shape),
            fam::MMQ2_IQ2XXS_J8 => KernelPick::of::<crate::ops::gguf::GgufMmq2IQ2XXSJ8>(shape),
            fam::MMQ2_Q8_0_J64 => KernelPick::of::<crate::ops::gguf::GgufMmq2Q8_0J64>(shape),
            fam::MMQ2_Q8_0_J128 => KernelPick::of::<crate::ops::gguf::GgufMmq2Q8_0J128>(shape),
            fam::MMQ2_Q4K_J64 => KernelPick::of::<crate::ops::gguf::GgufMmq2Q4KJ64>(shape),
            fam::MMQ2_Q4K_J128 => KernelPick::of::<crate::ops::gguf::GgufMmq2Q4KJ128>(shape),
            fam::MMQ2_Q5K_J64 => KernelPick::of::<crate::ops::gguf::GgufMmq2Q5KJ64>(shape),
            fam::MMQ2_Q5K_J128 => KernelPick::of::<crate::ops::gguf::GgufMmq2Q5KJ128>(shape),
            fam::MMQ2_Q6K_J64 => KernelPick::of::<crate::ops::gguf::GgufMmq2Q6KJ64>(shape),
            fam::MMQ2_Q6K_J128 => KernelPick::of::<crate::ops::gguf::GgufMmq2Q6KJ128>(shape),
            fam::MMQ2_IQ4XS_J64 => KernelPick::of::<crate::ops::gguf::GgufMmq2Iq4XsJ64>(shape),
            fam::MMQ2_IQ4XS_J128 => KernelPick::of::<crate::ops::gguf::GgufMmq2Iq4XsJ128>(shape),
            fam::MMQ2_IQ4XS_J256 => KernelPick::of::<crate::ops::gguf::GgufMmq2Iq4XsJ256>(shape),
            fam::MMQ2_IQ2XS_J256 => KernelPick::of::<crate::ops::gguf::GgufMmq2IQ2XSJ256>(shape),
            fam::MMQ2_IQ2S_J256 => KernelPick::of::<crate::ops::gguf::GgufMmq2IQ2SJ256>(shape),
            fam::MMQ2_Q3K_J256 => KernelPick::of::<crate::ops::gguf::GgufMmq2Q3KJ256>(shape),
            fam::MMQ2_IQ3XXS_J256 => KernelPick::of::<crate::ops::gguf::GgufMmq2Iq3XxsJ256>(shape),
            fam::MMQ2_IQ3S_J256 => KernelPick::of::<crate::ops::gguf::GgufMmq2Iq3SJ256>(shape),
            fam::MMQ2_IQ3S_J64 => KernelPick::of::<crate::ops::gguf::GgufMmq2Iq3SJ64>(shape),
            fam::MMQ2_IQ3S_J128 => KernelPick::of::<crate::ops::gguf::GgufMmq2Iq3SJ128>(shape),
            fam::MMQ2_IQ3XXS_J64 => KernelPick::of::<crate::ops::gguf::GgufMmq2Iq3XxsJ64>(shape),
            fam::MMQ2_IQ3XXS_J128 => KernelPick::of::<crate::ops::gguf::GgufMmq2Iq3XxsJ128>(shape),
            fam::MMQ2_Q3K_J64 => KernelPick::of::<crate::ops::gguf::GgufMmq2Q3KJ64>(shape),
            fam::MMQ2_Q3K_J128 => KernelPick::of::<crate::ops::gguf::GgufMmq2Q3KJ128>(shape),
            fam::MMQ2_IQ2S_J64 => KernelPick::of::<crate::ops::gguf::GgufMmq2IQ2SJ64>(shape),
            fam::MMQ2_IQ2S_J128 => KernelPick::of::<crate::ops::gguf::GgufMmq2IQ2SJ128>(shape),
            fam::MMQ2_IQ2XS_J64 => KernelPick::of::<crate::ops::gguf::GgufMmq2IQ2XSJ64>(shape),
            fam::MMQ2_IQ2XS_J128 => KernelPick::of::<crate::ops::gguf::GgufMmq2IQ2XSJ128>(shape),
            fam::MMQ2_IQ2XXS_J16 => KernelPick::of::<crate::ops::gguf::GgufMmq2IQ2XXSJ16>(shape),
            fam::MMQ2_IQ2XXS_J64 => KernelPick::of::<crate::ops::gguf::GgufMmq2IQ2XXSJ64>(shape),
            fam::MMQ2_IQ2XXS_J128 => KernelPick::of::<crate::ops::gguf::GgufMmq2IQ2XXSJ128>(shape),
            fam::MMQ2_IQ1S_J16 => KernelPick::of::<crate::ops::gguf::GgufMmq2IQ1SJ16>(shape),
            fam::MMQ2_IQ1S_J64 => KernelPick::of::<crate::ops::gguf::GgufMmq2IQ1SJ64>(shape),
            fam::MMQ2_IQ1S_J128 => KernelPick::of::<crate::ops::gguf::GgufMmq2IQ1SJ128>(shape),
            fam::MMQ2_Q2K_J16 => KernelPick::of::<crate::ops::gguf::GgufMmq2Q2KJ16>(shape),
            fam::MMQ2_Q2K_J64 => KernelPick::of::<crate::ops::gguf::GgufMmq2Q2KJ64>(shape),
            fam::MMQ2_Q2K_J128 => KernelPick::of::<crate::ops::gguf::GgufMmq2Q2KJ128>(shape),
            other => panic!("owl_gguf_mmq2: 入口 `{other}` 未声明"),
        };
        pick
    }

    /// **内维列序 gather**(W-2e;`ssm_out` tiled → grouped):
    /// `grid = (rows,1,1)`、`block = (256,1,1)`
    pub fn gather_cols(rows: usize) -> KernelPick {
        let (grid, block) = fam::gather_geom(rows);
        KernelPick::of::<crate::ops::gguf::GgufGatherCols>(Shape {
            grid,
            block,
            smem: 0,
        })
    }

    /// 型 → 入口名(诊断/门用;与 [`gemm`] 同一映射源)
    pub fn gemm_entry(ty: GgmlTy) -> &'static str {
        fam::entry_for(ty).unwrap_or_else(|| panic!("owl_gguf_gemm: {} 未移植", ty.name()))
    }

    /// **量化表行解量化**(`token_embd` 查表臂;`rows_geom` 定几何)。
    /// 未移植型(`ROWS_PORTED` 外)/ `k` 非超块整数倍 ⇒ panic 带可读信息
    /// (picker 契约:编程错误当场炸;构造期已由计划面拦一道)。
    pub fn dequant_rows(ty: GgmlTy, tokens: usize, k: usize) -> KernelPick {
        let (grid, block) = fam::rows_geom(ty, tokens, k).unwrap_or_else(|| {
            panic!(
                "owl_gguf_dequant_rows: {} 未移植(行臂集 = {:?})或 k={k} 非超块整数倍",
                ty.name(),
                fam::ROWS_PORTED
            )
        });
        let shape = Shape {
            grid,
            block,
            smem: 0,
        };
        match ty {
            GgmlTy::Q4K => KernelPick::of::<crate::ops::gguf::GgufRowsQ4K>(shape),
            GgmlTy::Q5K => KernelPick::of::<crate::ops::gguf::GgufRowsQ5K>(shape),
            GgmlTy::Q6K => KernelPick::of::<crate::ops::gguf::GgufRowsQ6K>(shape),
            GgmlTy::Iq4Nl => KernelPick::of::<crate::ops::gguf::GgufRowsIq4Nl>(shape),
            GgmlTy::Iq4Xs => KernelPick::of::<crate::ops::gguf::GgufRowsIq4Xs>(shape),
            GgmlTy::Iq3Xxs => KernelPick::of::<crate::ops::gguf::GgufRowsIq3Xxs>(shape),
            GgmlTy::Iq3S => KernelPick::of::<crate::ops::gguf::GgufRowsIq3S>(shape),
            GgmlTy::Q2K => KernelPick::of::<crate::ops::gguf::GgufRowsQ2K>(shape),
            GgmlTy::Q3K => KernelPick::of::<crate::ops::gguf::GgufRowsQ3K>(shape),
            GgmlTy::Iq2Xxs => KernelPick::of::<crate::ops::gguf::GgufRowsIq2Xxs>(shape),
            GgmlTy::Iq2Xs => KernelPick::of::<crate::ops::gguf::GgufRowsIq2Xs>(shape),
            GgmlTy::Iq2S => KernelPick::of::<crate::ops::gguf::GgufRowsIq2S>(shape),
            GgmlTy::Iq1S => KernelPick::of::<crate::ops::gguf::GgufRowsIq1S>(shape),

            other => panic!("owl_gguf_dequant_rows: {} 未移植", other.name()),
        }
    }
}

pub mod gdn {
    use super::{DType, KernelPick, Shape, FOREIGN, SENTINEL_1D};

    /// gdn_chunked 六核编排(FLA fork-bf16;foreign 家族臂):名字 =
    /// family 单源,发射配置 = FOREIGN 哨兵(server 家族 runtime 自算网格)
    pub fn chunked_delta() -> KernelPick {
        KernelPick {
            name: crate::family::gdn_chunked::GDN_CHUNKED_FWD,
            shape: FOREIGN,
        }
    }

    /// gdn_scalar 单核臂(lmdeploy pre_sm90 port;foreign 家族臂同上)
    pub fn scalar_delta() -> KernelPick {
        KernelPick {
            name: crate::family::gdn_scalar::GDN_SCALAR_FWD,
            shape: FOREIGN,
        }
    }

    /// gdn_gates:g 臂 + beta=sigmoid(b) 合发(2026-12-13;哨兵 1D,同 gating_g)。
    /// 只有 F16 档：调用方须在 F16（Qwen4 sigmoid 臂）才走合发，F32 锚链
    /// 保持 `gating_g` + `Sigmoid` 两发（逐位对拍基准）。
    pub fn gates(dt: DType) -> KernelPick {
        KernelPick {
            name: match dt {
                DType::F16 => "owl_gdn_gates_f16",
                DType::F32
                | DType::BF16
                | DType::U32
                | DType::U8
                | DType::F8E4M3
                | DType::F8E5M2
                | DType::I8 => unimplemented!("gdn.gates 只有 F16 档（Qwen4 sigmoid 臂）"),
            },
            shape: SENTINEL_1D,
        }
    }

    /// `owl_gdn_gates_packed_f16`：同 `gates`，但 b/a 来自 `GemvDual` 的打包
    /// 输出 `[T, 2·heads]`（省两次 narrow ⇒ 每层 3 节点压到 1）。
    pub fn gates_packed(dt: DType) -> KernelPick {
        KernelPick {
            name: match dt {
                DType::F16 => "owl_gdn_gates_packed_f16",
                DType::F32
                | DType::BF16
                | DType::U32
                | DType::U8
                | DType::F8E4M3
                | DType::F8E5M2
                | DType::I8 => unimplemented!("gdn.gates_packed 只有 F16 档"),
            },
            shape: SENTINEL_1D,
        }
    }

    /// gating_g:g = softplus(a_log) + dt_bias 门(批 1;哨兵 1D)
    pub fn gating_g(dt: DType) -> KernelPick {
        KernelPick {
            name: match dt {
                DType::F16 => "owl_gdn_gating_g_f16",
                DType::F32 => "owl_gdn_gating_g_f32",
                DType::BF16
                | DType::U32
                | DType::U8
                | DType::F8E4M3
                | DType::F8E5M2
                | DType::I8 => unimplemented!("GDN 族无 U32 变体"),
            },
            shape: SENTINEL_1D,
        }
    }

    /// l2norm:行末维归一(批 2;一 block 一行,eps 走参数槽)
    pub fn l2norm(dt: DType, rows: usize) -> KernelPick {
        KernelPick {
            name: match dt {
                DType::F16 => "owl_gdn_l2norm_f16",
                DType::F32 => "owl_gdn_l2norm_f32",
                DType::BF16
                | DType::U32
                | DType::U8
                | DType::F8E4M3
                | DType::F8E5M2
                | DType::I8 => unimplemented!("GDN 族无 U32 变体"),
            },
            shape: Shape {
                // **一 warp 一行、一 block 8 行**(2026-10-19):旧形一 block 一行
                // 在 dim=128 时一半线程闲置 + 每行两次 `__syncthreads`;
                // decode 实测 15.5µs/发而工作量只有 128 个元素 ⇒ 块调度绑死。
                grid: (rows.div_ceil(8) as u32, 1, 1),
                ..SENTINEL_1D
            },
        }
    }

    /// conv_upd:decode 槽更新(批 3;state 原地副作用,单流保序;哨兵 1D)
    pub fn conv_upd(dt: DType) -> KernelPick {
        KernelPick {
            name: match dt {
                DType::F16 => "owl_gdn_conv_upd_f16",
                DType::F32 => "owl_gdn_conv_upd_f32",
                DType::BF16
                | DType::U32
                | DType::U8
                | DType::F8E4M3
                | DType::F8E5M2
                | DType::I8 => unimplemented!("GDN 族无 U32 变体"),
            },
            shape: SENTINEL_1D,
        }
    }

    /// 刀3b(2026-10-04):q/k 双段 conv 槽更新单发(哨兵 1D,平面 =
    /// batch·(dq+dk);输出单块 [batch, dq+dk],消费侧列切 = 免费视图)
    pub fn conv_upd_dual(dt: DType) -> KernelPick {
        assert!(matches!(dt, DType::F16), "conv_upd_dual 仅有 f16 变体");
        KernelPick::of::<crate::ops::gdn::ConvUpdDualF16>(SENTINEL_1D)
    }

    /// delta_dec:单步递推(批 4)。shared 契约 = `(2·kd + 2)·4B`(kd 项
    /// 进公式 —— 曾硬编码 128,非 128 kd 即静默越界;收编后公式单源)。
    /// grid = (ceil(vd/64), batch·nv, 1),block (64,1,1)。
    pub fn delta_dec(dt: DType, vd: usize, batch: usize, nv: usize, kd: usize) -> KernelPick {
        KernelPick {
            name: match dt {
                DType::F16 => "owl_gdn_delta_dec_f16",
                DType::F32 => "owl_gdn_delta_dec_f32",
                DType::BF16
                | DType::U32
                | DType::U8
                | DType::F8E4M3
                | DType::F8E5M2
                | DType::I8 => unimplemented!("GDN 族无 U32 变体"),
            },
            shape: Shape {
                grid: (vd.div_ceil(64) as u32, (batch * nv) as u32, 1),
                block: (64, 1, 1),
                smem: ((2 * kd + 2) * 4) as u32,
            },
        }
    }

    /// decode_step:D1 整链融合(**仅 f16 变体**)。aux = [batch, nv, kd, vd];
    /// grid = (batch·nv,1,1),block = (kd,1,1)(kd==vd 守卫),动态 smem = 0
    /// (静态 warp_sums + q/k smem 在核内)。
    pub fn decode_step(dt: DType, batch: usize, nv: usize, kd: usize, vd: usize) -> KernelPick {
        assert!(
            matches!(dt, DType::F16),
            "owl_gdn_decode_step 仅有 f16 变体(dt={dt:?})"
        );
        assert_eq!(kd, vd, "decode_step 融合核要求 kd==vd(头方阵);得 {kd}/{vd}");
        assert!(
            kd <= 128 && kd.is_multiple_of(32),
            "decode_step 融合核要求 kd≤128 且 32 对齐,得 {kd}"
        );
        KernelPick::of::<crate::ops::gdn::GdnDecodeStepF16>(Shape {
            grid: ((batch * nv) as u32, 1, 1),
            block: (kd as u32, 1, 1),
            smem: 0,
        })
    }

    /// D1-v2(2026-10-04 sglang 刺探):delta 相 float4 行组重写(同契约;
    /// 4 warp = 4 行组 × lane float4 列组,跨 warp 部分和经 shared 归并;
    /// sglang 同形实测 7.5µs = 844 GB/s,owl v1 28.4µs → 靶 ≤10µs)
    pub fn decode_step_v2(dt: DType, batch: usize, nv: usize, kd: usize, vd: usize) -> KernelPick {
        assert!(
            matches!(dt, DType::F16),
            "owl_gdn_decode_step_v2 仅有 f16 变体(dt={dt:?})"
        );
        assert_eq!(kd, vd, "decode_step v2 要求 kd==vd(头方阵);得 {kd}/{vd}");
        assert!(
            kd <= 128 && kd.is_multiple_of(32) && vd.is_multiple_of(4),
            "decode_step v2 要求 kd≤128 32 对齐且 vd/4,得 {kd}/{vd}"
        );
        KernelPick::of::<crate::ops::gdn::DecodeStepV2F16>(Shape {
            grid: ((batch * nv) as u32, 1, 1),
            block: (vd as u32, 1, 1),
            smem: 0,
        })
    }

    /// conv_fwd:**prefill 卷前向**(工单 G;**仅 f16 变体**,f32 请求 =
    /// 编程错误,decl 构造期 panic —— 与登记表 `source()` 同纪律)。
    ///
    /// **发射几何(N1,2026-10-14;自 feat/prefill-graph 合入)**:
    /// `grid = (ceil(d/256), tiles, batch)`,`tiles = ceil(tokens / TILE_ROWS)`。
    /// 旧版是 `(1, ceil(d/256), 1)` + 核内对 t **顺序扫描** ⇒ 批 1 时 q/k/v 各只
    /// 8/8/24 个 CTA,延迟绑死(122-170 µs/发;nsys 定谳 = prefill 的 4.6%);
    /// 新核把 t 维切块并行 ⇒ 实测 **17.5 → 2.0 ms/chunk(−88.6%)**,
    /// prefill 相位 **−3.6~3.8%**(两把尺子互证,见
    /// `docs/arch/prefill-graph-施工.md` §13.3)。
    ///
    /// `tokens` 取自 `shapes[0][0]`(x 的实到行数);`batch` 取自标量槽 0
    /// (生产 prefill 恒 1;多层折叠路同)。**TILE_ROWS 只是网格提示** ——
    /// 核内自算 `ts = ceil(len/gridDim.y)`,picker 与核零常量耦合。
    /// **前置律**:`TILE_ROWS >= 3`(保证 tiles>1 ⇒ ts>=3 ⇒ 只有 tile 0 碰 state);
    /// 取 32。
    pub fn conv_fwd(dt: DType, d: usize, tokens: usize, batch: usize) -> KernelPick {
        assert!(
            matches!(dt, DType::F16),
            "owl_gdn_conv_fwd 仅有 f16 变体(dt={dt:?})"
        );
        const TILE_ROWS: usize = 32;
        let tiles = tokens.div_ceil(TILE_ROWS).max(1);
        KernelPick::of::<crate::ops::gdn::ConvFwdF16>(Shape {
            grid: (d.div_ceil(256) as u32, tiles as u32, batch.max(1) as u32),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// conv_l2:q/k 的 causal conv + silu + L2 单发。
    /// scalars = [batch, tokens, nk, kd, silu];grid = (ceil(tokens*nk/8), batch)。
    /// **q|k|v 三段 conv 单发**（F8a）：`scalars = [batch, tokens, nk, kd, nv, vd]`。
    /// grid = (ceil(tokens·max(nk,nv)/8), 3, batch)、block 256（一 warp 一 (token,head)）。
    pub fn conv3(scalars: &[i64]) -> KernelPick {
        let batch = scalars.first().copied().unwrap_or(1).max(1) as u32;
        let tokens = scalars.get(1).copied().unwrap_or(0).max(0) as usize;
        let nk = scalars.get(2).copied().unwrap_or(0).max(0) as usize;
        let nv = scalars.get(4).copied().unwrap_or(0).max(0) as usize;
        let rows = tokens.saturating_mul(nk.max(nv)).max(1);
        KernelPick::of::<crate::ops::gdn::Conv3F16>(Shape {
            grid: (rows.div_ceil(8) as u32, 3, batch),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    pub fn conv_l2(scalars: &[i64]) -> KernelPick {
        let batch = scalars.first().copied().unwrap_or(1).max(1) as u32;
        let tokens = scalars.get(1).copied().unwrap_or(0).max(0) as usize;
        let nk = scalars.get(2).copied().unwrap_or(0).max(0) as usize;
        let rows = tokens.saturating_mul(nk).max(1);
        KernelPick::of::<crate::ops::gdn::ConvL2F16>(Shape {
            grid: (rows.div_ceil(8) as u32, batch, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// conv_replay3:fold 的 q/k/v 三段 conv 单发(输出仅 q 段)。
    /// scalars = [batch, dq, dk, dv, silu];grid = (max(ctas), batch, 3)。
    pub fn conv_replay3(scalars: &[i64]) -> KernelPick {
        let batch = scalars.first().copied().unwrap_or(1).max(1) as u32;
        let dq = scalars.get(1).copied().unwrap_or(0).max(0) as usize;
        let dk = scalars.get(2).copied().unwrap_or(0).max(0) as usize;
        let dv = scalars.get(3).copied().unwrap_or(0).max(0) as usize;
        let ctas = dq
            .div_ceil(256)
            .max(dk.div_ceil(256))
            .max(dv.div_ceil(256))
            .max(1);
        KernelPick::of::<crate::ops::gdn::ConvReplay3F16>(Shape {
            grid: (ctas as u32, batch, 3),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// 快路每 CTA 覆盖的 v 列数 = `.cu` 的 `WARPS_PER_BLOCK · COLS_PER_WARP`。
    /// **改 .cu 宏必须同步这里**（单测 `gdn_rec_geometry_matches_route` 钉住映射）。
    const GDN_REC_FAST_COLS: usize = GDN_REC_WARPS * 4;
    /// 快路 blockDim.y（= `.cu` 的 `OWL_GDN16_WARPS_PER_BLOCK`）。
    const GDN_REC_WARPS: usize = 4;

    /// recurrence_varlen_gqa:批前向递推(工单 G;**仅 f16 变体**)。
    ///
    /// **2026-10-19 布局重写(P1.4)**:核内两条路 ——
    /// · **快路**(`recurrence_varlen_gqa_fast`):一个 warp 管 2 个相邻 v 列、
    ///   g/beta 每 head 只取一次 ⇒ 实测 1.61×(`tools/gdn-rec-probe.cu`,逐位相同);
    ///   grid.x = `ceil(vd/(8·C))`;2026-12-10 夜起状态存取经 smem **CTA 级合并**
    ///   （每块 2 个 barrier；列块必须整块覆盖）;
    /// · **原形**:kd≠128 或 vd 不是 8·C 的整数倍 ⇒ 逐字旧实现;
    ///   grid.x = `ceil(vd/8)`,shared 契约 = `(4·kd + 4)·4B`。
    ///
    /// ⚠️ 两处的步长不同(16 vs 8)⇒ **判据必须与核内 `gdn_rec_fast_shape` 同源**;
    /// 单测 `gdn_rec_geometry_matches_route` 把这条钉住。
    /// 快路形状判据 —— **必须与 `cu/gdn/gdn_recurrence.cu` 的
    /// `gdn_rec_fast_shape` 逐字同源**(device 侧调不到 host fn)。
    /// 不一致不是"性能差一点",而是**覆盖错位**(legacy 的列步长 = 8,快路 = 16)
    /// ⇒ 由单测 `gdn_rec_geometry_matches_route` 钉住。
    pub fn recurrence_varlen_gqa_fast(kd: usize, vd: usize) -> bool {
        // **必须与核内 `gdn_rec_fast_shape` 逐字同源**：kd == 128 且 vd 是
        // 每 CTA 列块（`GDN_REC_FAST_COLS`）的整数倍。
        // 2026-12-10 夜：`vd % 2 == 0` 收紧成 `vd % (8·C) == 0` —— 快路的状态
        // 存取已是 **CTA 级合并**（smem 换手 + `__syncthreads`），列块必须整块
        // 覆盖；不整除回落 legacy（无 barrier，近似列块安全）。
        kd == 128 && vd.is_multiple_of(GDN_REC_FAST_COLS)
    }

    /// **lane = 列体**的列块宽（= warp 宽）与启用上限（2026-12-13）。
    ///
    /// 判据：`gdn_fold_layers_bench`（41:00）30 层 T=3 —— `_cols2` 9.1 µs/层 →
    /// 列体 **7.25 µs/层**（写态档 11.4 → 8.9）。列体每个 token 两次屏障
    /// （sk 装载 + 归约）⇒ **只给短 T**；长 T（prefill）仍走 `_cols2`（其屏障与 T 无关）。
    pub const GDN_REC_COLS_W: usize = 32;
    pub const GDN_REC_COLS_MAX_T: usize = 8;

    /// **总开关**（2026-12-13）：`false` = 两条链都回 `_cols2`（A/B 用；生产 `true`）。
    /// A/B 只翻这一个常量（同 build 同请求数），因为体选择在 driver 内部按 t 档决定。
    pub const GDN_REC_COLS_ENABLED: bool = true;

    /// **4 层一组提交**（fold；2026-12-13）：`gdn.recurrence4`。
    /// aux = `[vd, nv, batch, kd]`；只接快路（kd==128、vd 是 32 的倍数）。
    /// `tokens`（= fold 的 m1）≤ `GDN_REC_COLS_MAX_T` 且 `vd % 32 == 0` ⇒ lane=列体。
    pub fn recurrence4(
        dt: DType,
        vd: usize,
        nv: usize,
        batch: usize,
        kd: usize,
        tokens: usize,
    ) -> KernelPick {
        assert!(
            matches!(dt, DType::F16),
            "owl_gdn_recurrence_varlen_gqa4 仅有 f16 变体(dt={dt:?})"
        );
        assert!(
            kd == 128 && vd.is_multiple_of(GDN_REC_FAST_COLS),
            "gdn.recurrence4 只支持快路（kd=128、vd%{GDN_REC_FAST_COLS}==0；得 kd={kd} vd={vd}）—— 非快路模型应回退逐层"
        );
        let cols = GDN_REC_COLS_ENABLED
            && tokens <= GDN_REC_COLS_MAX_T
            && vd.is_multiple_of(GDN_REC_COLS_W);
        if cols {
            // lane=列体：块 = (32, RG=4)，静态 smem（sk/red）⇒ 不占动态 smem
            return KernelPick::of::<crate::ops::gdn::RecurrenceVarlenGqa4ColsF16>(Shape {
                grid: ((vd / GDN_REC_COLS_W) as u32, (nv * batch.max(1)) as u32, 4),
                block: (32, 4, 1),
                smem: 0,
            });
        }
        KernelPick::of::<crate::ops::gdn::RecurrenceVarlenGqa4F16>(Shape {
            grid: (
                (vd / GDN_REC_FAST_COLS) as u32,
                (nv * batch.max(1)) as u32,
                4,
            ),
            block: (32, GDN_REC_WARPS as u32, 1),
            smem: ((4 * kd + 4) * 4) as u32,
        })
    }

    pub fn recurrence_varlen_gqa(
        dt: DType,
        vd: usize,
        nv: usize,
        kd: usize,
        batch: usize,
        tokens: usize,
    ) -> KernelPick {
        assert!(
            matches!(dt, DType::F16),
            "owl_gdn_recurrence_varlen_gqa 仅有 f16 变体(dt={dt:?})"
        );
        let fast = recurrence_varlen_gqa_fast(kd, vd);
        // 短 T + 列块整除 ⇒ lane=列体（判据见 `RecurrenceVarlenGqaColsF16`）
        if GDN_REC_COLS_ENABLED
            && fast
            && tokens <= GDN_REC_COLS_MAX_T
            && vd.is_multiple_of(GDN_REC_COLS_W)
        {
            return KernelPick::of::<crate::ops::gdn::RecurrenceVarlenGqaColsF16>(Shape {
                grid: ((vd / GDN_REC_COLS_W) as u32, (nv * batch.max(1)) as u32, 1),
                block: (32, 4, 1),
                smem: 0,
            });
        }
        KernelPick::of::<crate::ops::gdn::RecurrenceVarlenGqaF16>(Shape {
            // grid.y = batch × nv(核内 seq_head = blockIdx.y,按 seq_idx = seq_head/nv
            // 取 slots[seq_idx];单序列时与旧形逐位一致)
            grid: (
                vd.div_ceil(if fast { GDN_REC_FAST_COLS } else { 8 }) as u32,
                (nv * batch.max(1)) as u32,
                1,
            ),
            // 快路 block.y = FAST_WARPS；legacy 一 warp 一列 ⇒ 保持 8
            block: (32, if fast { GDN_REC_WARPS } else { 8 } as u32, 1),
            smem: ((4 * kd + 4) * 4) as u32,
        })
    }

    /// norm_act:×w(非零中心)+ silu(批 5;一 block 一 (row, group))。
    /// grid = (rows·value_dim/group_size, 1, 1)。
    pub fn norm_act(dt: DType, rows: usize, value_dim: usize, group_size: usize) -> KernelPick {
        KernelPick {
            name: match dt {
                DType::F16 => "owl_gdn_norm_act_f16",
                DType::F32 => "owl_gdn_norm_act_f32",
                DType::BF16
                | DType::U32
                | DType::U8
                | DType::F8E4M3
                | DType::F8E5M2
                | DType::I8 => unimplemented!("GDN 族无 U32 变体"),
            },
            shape: Shape {
                // **一 warp 一单元、一 block 8 个 warp**(2026-10-19):旧形一 block 一单元
                // 在 group_size=128 时一半线程闲置 + 每单元两次 `__syncthreads`;
                // 27B prefill chunk 1024 ⇒ 49152 块/发(实测只跑到带宽 1/4,块调度绑死)。
                // 块数 = ceil(单元数 / 8);blockDim 仍 256(SENTINEL_1D)。
                grid: ((rows * value_dim / group_size).div_ceil(8) as u32, 1, 1),
                ..SENTINEL_1D
            },
        }
    }
}

// ============================================================================
// §4 逐元素共用族(跨算子消费;beta 臂 = sigmoid(b) 同款律)
// ============================================================================

pub mod ops {
    use super::{DType, KernelPick, Shape, SENTINEL_1D};

    /// sigmoid:逐元素(beta 臂 = sigmoid(b);M-b 同款律;哨兵 1D)
    pub fn sigmoid(dt: DType) -> KernelPick {
        KernelPick {
            name: match dt {
                DType::F16 => "owl_sigmoid_f16",
                DType::F32 => "owl_sigmoid_f32",
                DType::BF16
                | DType::U32
                | DType::U8
                | DType::F8E4M3
                | DType::F8E5M2
                | DType::I8 => unimplemented!("sigmoid 无 BF16/U32 变体"),
            },
            shape: SENTINEL_1D,
        }
    }

    /// add:同形逐元素加(残差;哨兵 1D)
    pub fn add(dt: DType) -> KernelPick {
        KernelPick {
            name: match dt {
                DType::F32 => "owl_add_f32",
                DType::F16 => "owl_add_f16",
                DType::BF16 => "owl_add_bf16",
                DType::U32 | DType::U8 | DType::F8E4M3 | DType::F8E5M2 | DType::I8 => {
                    unimplemented!("add 无 U32 变体")
                }
            },
            shape: SENTINEL_1D,
        }
    }

    /// mul:同形逐元素乘(门控;哨兵 1D)
    pub fn mul(dt: DType) -> KernelPick {
        KernelPick {
            name: match dt {
                DType::F32 => "owl_mul_f32",
                DType::F16 => "owl_mul_f16",
                DType::BF16 => "owl_mul_bf16",
                DType::U32 | DType::U8 | DType::F8E4M3 | DType::F8E5M2 | DType::I8 => {
                    unimplemented!("mul 无 U32 变体")
                }
            },
            shape: SENTINEL_1D,
        }
    }

    /// silu:一元激活(哨兵 1D;BF16 无独立变体 —— MLP 走 silu_and_mul 融合)
    pub fn silu(dt: DType) -> KernelPick {
        KernelPick {
            name: match dt {
                DType::F32 => "owl_silu_f32",
                DType::F16 => "owl_silu_f16",
                DType::BF16
                | DType::U32
                | DType::U8
                | DType::F8E4M3
                | DType::F8E5M2
                | DType::I8 => unimplemented!("silu 无 BF16/U32 变体(MLP 走 silu_and_mul)"),
            },
            shape: SENTINEL_1D,
        }
    }

    /// 刀D 层间时间戳探针(链式拷贝 + clock64;哨兵 1D)
    pub fn ts_stamp() -> KernelPick {
        KernelPick::of::<crate::ops::elems::ProbeTsF16>(SENTINEL_1D)
    }

    /// 设备侧贪心 argmax(单块两段规约;fixed (1,1,1) × 256)
    pub fn argmax() -> KernelPick {
        KernelPick::of::<crate::ops::elems::ArgmaxF32IdxF16>(Shape {
            grid: (1, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// **逐行 argmax**(一行一块:grid.y = rows ⇒ rows 发压成 1 发)
    pub fn argmax_rows(rows: usize) -> KernelPick {
        KernelPick::of::<crate::ops::elems::ArgmaxRowsF32IdxF16>(Shape {
            grid: (1, rows.max(1) as u32, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// (max 值, 索引) 双输出(分布式 argmax;grid/block 与索引版同参)
    pub fn argmax_validx() -> KernelPick {
        KernelPick::of::<crate::ops::elems::ArgmaxValIdxF16>(Shape {
            grid: (1, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// **逐行 (max 值, 索引)**(2026-11-27;一行一块,grid.y = rows)
    pub fn argmax_validx_rows(rows: usize) -> KernelPick {
        KernelPick::of::<crate::ops::elems::ArgmaxValIdxRowsF16>(Shape {
            grid: (1, rows.max(1) as u32, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// 逐行 top-16(单缓冲 [rows, 32]:值半区降序 + 索引半区;aux = [rows])
    pub fn topk16(rows: usize) -> KernelPick {
        KernelPick::of::<crate::ops::elems::Topk16F16>(Shape {
            grid: (rows as u32, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// split-K 段一(2026-10-14 D2;grid = rows×nparts,dyn 0)
    pub fn topk16_split(rows: usize, nparts: usize) -> KernelPick {
        KernelPick::of::<crate::ops::elems::Topk16SplitF16>(Shape {
            grid: ((rows * nparts) as u32, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// split-K 段二(一行一 warp;grid = rows,block = 32)
    pub fn topk16_merge(rows: usize) -> KernelPick {
        KernelPick::of::<crate::ops::elems::Topk16MergeF16>(Shape {
            grid: (rows as u32, 1, 1),
            block: (32, 1, 1),
            smem: 0,
        })
    }

    /// 两半表候选合并(一行一线程;2K 候选插入选取 —— 不进关键路径)
    pub fn topk_merge_halves(rows: usize) -> KernelPick {
        KernelPick::of::<crate::ops::elems::TopkMergeHalvesF32>(Shape {
            grid: (rows as u32, 1, 1),
            block: (32, 1, 1),
            smem: 0,
        })
    }

    /// 逐行 top-32 split-K 段一(K=32 twin;grid = rows×nparts)
    pub fn topk32_split(rows: usize, nparts: usize) -> KernelPick {
        KernelPick::of::<crate::ops::elems::Topk32SplitF16>(Shape {
            grid: ((rows * nparts) as u32, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// 逐行 top-32 split-K 段二(一行一 warp)
    pub fn topk32_merge(rows: usize) -> KernelPick {
        KernelPick::of::<crate::ops::elems::Topk32MergeF16>(Shape {
            grid: (rows as u32, 1, 1),
            block: (32, 1, 1),
            smem: 0,
        })
    }

    /// **4 流 rmsnorm 直写拼接**(Qwen4 HC):grid = (rows, 4);block/smem 与
    /// [`Self::rmsnorm`] **同源**(逐位一致的前提就在这)。
    pub fn rmsnorm_concat4(dt: DType, shapes: &[Vec<usize>]) -> KernelPick {
        assert!(
            matches!(dt, DType::F16),
            "rmsnorm_concat4 仅有 f16 变体(dt={dt:?})"
        );
        // ⚠️ `req.shapes` 按**实参序**给(本核前 8 个实参都是张量)⇒ 行数只能从
        // `shapes[0]`（x0 [T,H]）直接读，不能像 rmsnorm 那样用 `total/shapes[1]`
        //（那是 alpha；这里 shapes[1] 是 x1，`total/5*H` 会算成 rows=1）。
        let rows = shapes.first().and_then(|s| s.first().copied()).unwrap_or(0);
        let cols = shapes.first().and_then(|s| s.get(1).copied()).unwrap_or(0);
        assert!(
            rows >= 1 && cols >= 1,
            "rmsnorm_concat4: rows/cols 非法（{rows}/{cols}）"
        );
        KernelPick::of::<crate::ops::ln::RmsnormConcat4F16>(Shape {
            grid: (rows as u32, 4, 1),
            block: (super::ROW_REDUCE_BLOCK, 1, 1),
            smem: super::row_reduce_smem(super::ROW_REDUCE_BLOCK),
        })
    }

    /// rmsnorm:一 block 一行(×(1+w) 同核,w_off 入参;rows 从形状推导:
    /// x_total / cols,alpha 末维 = cols)
    pub fn rmsnorm(dt: DType, shapes: &[Vec<usize>]) -> KernelPick {
        let name = match dt {
            DType::F32 => "owl_rmsnorm_f32",
            DType::F16 => "owl_rmsnorm_f16",
            DType::BF16 => "owl_rmsnorm_bf16",
            DType::U32 | DType::U8 | DType::F8E4M3 | DType::F8E5M2 | DType::I8 => {
                unimplemented!("rmsnorm 无 U32 变体")
            }
        };
        let x_total: usize = shapes.first().map(|s| s.iter().product()).unwrap_or(0);
        let cols: usize = shapes.get(1).map(|s| s.iter().product()).unwrap_or(1);
        let rows = x_total.checked_div(cols).unwrap_or(0);
        KernelPick {
            name,
            shape: Shape {
                grid: (rows as u32, 1, 1),
                block: (super::ROW_REDUCE_BLOCK, 1, 1),
                smem: super::row_reduce_smem(super::ROW_REDUCE_BLOCK),
            },
        }
    }

    pub fn rmsnorm_strided(dt: DType, shapes: &[Vec<usize>], aux: &[usize]) -> KernelPick {
        assert!(dt == DType::F16, "rmsnorm_strided 仅有 f16 变体(dt={dt:?})");
        let cols: usize = shapes.get(1).map(|s| s.iter().product()).unwrap_or(0);
        let rows = aux.first().copied().unwrap_or(0);
        assert!(
            rows > 0 && cols > 0,
            "rmsnorm_strided: rows/cols 非法({rows}/{cols};rows 必须由 aux[0] 给)"
        );
        KernelPick {
            name: "owl_rmsnorm_strided_f16",
            shape: Shape {
                grid: (rows as u32, 1, 1),
                block: (super::ROW_REDUCE_BLOCK, 1, 1),
                smem: super::row_reduce_smem(super::ROW_REDUCE_BLOCK),
            },
        }
    }
}

// ============================================================================
// §3.x DFlash2 草稿族(E5-DF1;语义锚 = sglang dflash.py)
// ============================================================================

pub mod dflash {
    use super::{DType, KernelPick, Shape, SENTINEL_1D};

    /// 格打分 + 贪心 walk 融合(单块;fixed (1,1,1) × 256)。
    /// ⚠️ 输入侧 f16/bf16(aux = [bf16]),输出恒 f32 —— 节点 dt 是输出,
    /// 路由不吃 req.dt
    pub fn select(bf16: bool) -> KernelPick {
        KernelPick {
            name: if bf16 {
                "owl_dflash_select_bf16"
            } else {
                "owl_dflash_select_f16"
            },
            shape: Shape {
                grid: (1, 1, 1),
                block: (256, 1, 1),
                smem: 0,
            },
        }
    }

    /// 分组动态深度 2-tap 卷积(哨兵 1D)
    pub fn conv(dt: DType) -> KernelPick {
        KernelPick {
            name: match dt {
                DType::F16 => "owl_dflash_conv_f16",
                DType::BF16 => "owl_dflash_conv_bf16",
                DType::F32 | DType::U32 | DType::U8 | DType::F8E4M3 | DType::F8E5M2 | DType::I8 => {
                    unimplemented!("dflash_conv 仅 f16/bf16")
                }
            },
            shape: SENTINEL_1D,
        }
    }
}

// ============================================================================
// §4.1 attention 族(vLLM port 家族;页配对律的 env 侧宿主)
// ============================================================================

/// Qwen4 QSA（sparse GQA）拾取。
pub mod qsa {
    use super::*;

    /// `q [T,Hq,D]` / `k [T,Hkv,D]` / `selection [T,W]`；grid=(T,Hq)，block=D。
    /// Qwen4 固定 D=256；其它几何显式拒绝（核内同为 256 上界）。
    pub fn sparse_attention(shapes: &[Vec<usize>]) -> KernelPick {
        let q = shapes.first().cloned().unwrap_or_default();
        let t = q.first().copied().unwrap_or(0) as u32;
        let hq = q.get(1).copied().unwrap_or(0) as u32;
        let d = q.get(2).copied().unwrap_or(0) as u32;
        assert!(
            d == 256,
            "qsa.sparse_attention: Qwen4 QSA 只接 D=256，得到 {d}"
        );
        assert!(t > 0 && hq > 0, "qsa.sparse_attention: T/Hq 必须 > 0");
        KernelPick::of::<crate::ops::qsa::QsaSparseAttentionF16>(Shape {
            grid: (t, hq, 1),
            block: (d, 1, 1),
            smem: 0,
        })
    }

    /// group 压缩：grid=G，block=D；输出 [G,D] f32。
    pub fn compress_groups(shapes: &[Vec<usize>]) -> KernelPick {
        let k = shapes.first().cloned().unwrap_or_default();
        let t = k.first().copied().unwrap_or(0);
        let d = k.get(1).copied().unwrap_or(0) as u32;
        assert!(t >= 4 && d > 0, "qsa.compress_groups: T>=4/D>0 必须成立");
        KernelPick::of::<crate::ops::qsa::QsaCompressGroupsF16>(Shape {
            grid: ((t / 4) as u32, 1, 1),
            block: (d, 1, 1),
            smem: 0,
        })
    }

    /// QSA top-k 的 dynamic smem 上限（2026-12-07：48KiB → 92KiB）。
    ///
    /// 核内 `scores/used` 是 dynamic smem，48KiB 是**旧的自限**（未用 opt-in）；
    /// `Exec::launch` 在 `shared_mem > 49152` 时会 `cuFuncSetAttribute` 到实际需求，
    /// sm_70+ 全系每 block 的 dynamic smem 上限 ≥ 96KiB ⇒ 92KiB 安全。
    /// 这把 ctx 上限从 ~23k 推到 ~45k；再长要换 radix/bitonic top-k。
    pub const QSA_TOPK_SMEM_CAP: u64 = 92 * 1024;

    /// indexer top-k：grid=T，block=D；dynamic smem = 4·(2G + D + gb)。
    ///
    /// 上限 = [`QSA_TOPK_SMEM_CAP`]（>48K 由 `Exec::launch` 按函数 opt-in；
    /// 92KiB 在 sm_70+ 全系设备的 dynamic smem 上限内）。再长需 radix/bitonic。
    pub fn indexer_select(scalars: &[i64]) -> KernelPick {
        let (t, g, _hq, d, budget, compress, _w) = (
            scalars.first().copied().unwrap_or(0).max(0) as u32,
            scalars.get(1).copied().unwrap_or(0).max(0) as usize,
            scalars.get(2).copied().unwrap_or(0).max(0) as usize,
            scalars.get(3).copied().unwrap_or(0).max(0) as u32,
            scalars.get(4).copied().unwrap_or(0).max(0) as usize,
            scalars.get(5).copied().unwrap_or(0).max(1) as usize,
            scalars.get(6).copied().unwrap_or(0).max(0) as usize,
        );
        assert!(
            t > 0 && g > 0 && d > 0,
            "qsa.indexer_select: T/G/D 必须 > 0"
        );
        assert!(
            budget % compress == 0,
            "qsa.indexer_select: budget {budget} 不能被 compress {compress} 整除"
        );
        let gb = budget / compress;
        let smem = 4u64 * (2 * g as u64 + d as u64 + gb as u64);
        assert!(
            smem <= QSA_TOPK_SMEM_CAP,
            "qsa.indexer_select: dynamic smem {smem}B > {QSA_TOPK_SMEM_CAP}B（G={g}, D={d}, gb={gb}）——长上下文需换 top-k 实现"
        );
        KernelPick::of::<crate::ops::qsa::QsaIndexerSelectF16>(Shape {
            grid: (t, 1, 1),
            block: (d, 1, 1),
            smem: smem as u32,
        })
    }

    /// rope 半表展开：grid=T，block=R。
    pub fn rope_expand(scalars: &[i64]) -> KernelPick {
        let t = scalars.first().copied().unwrap_or(0).max(0) as u32;
        let half = scalars.get(1).copied().unwrap_or(0).max(0) as u32;
        let r = scalars.get(2).copied().unwrap_or(0).max(0) as u32;
        assert!(
            t > 0 && half > 0 && r == 2 * half,
            "qsa.rope_expand: T/half/R 非法"
        );
        KernelPick::of::<crate::ops::qsa::QsaRopeExpandF16>(Shape {
            grid: (t, 1, 1),
            block: (r, 1, 1),
            smem: 0,
        })
    }

    /// raw store：grid=T，block=D。
    pub fn prepare_raw(scalars: &[i64]) -> KernelPick {
        let t = scalars.first().copied().unwrap_or(0).max(0) as u32;
        let d = scalars.get(1).copied().unwrap_or(0).max(0) as u32;
        assert!(t > 0 && d > 0 && d <= 256, "qsa.prepare_raw: T/D 非法");
        KernelPick::of::<crate::ops::qsa::QsaPrepareRawF16>(Shape {
            grid: (t, 1, 1),
            block: (d, 1, 1),
            smem: 0,
        })
    }

    /// group compress：grid=W，block=D。输出 dtype（f32/f16）由 op id 区分，
    /// 网格/参数相同。
    pub fn prepare_compress(scalars: &[i64]) -> KernelPick {
        KernelPick::of::<crate::ops::qsa::QsaPrepareCompressF16>(prepare_compress_shape(scalars))
    }

    /// 同上的 f16 输出变体（生产 compressed cache）。
    pub fn prepare_compress_f16out(scalars: &[i64]) -> KernelPick {
        KernelPick::of::<crate::ops::qsa::QsaPrepareCompressF16Out>(prepare_compress_shape(scalars))
    }

    fn prepare_compress_shape(scalars: &[i64]) -> Shape {
        let (t, d, r, w) = (
            scalars.first().copied().unwrap_or(0).max(0) as u32,
            scalars.get(1).copied().unwrap_or(0).max(0) as u32,
            scalars.get(2).copied().unwrap_or(0).max(0) as u32,
            scalars.get(3).copied().unwrap_or(0).max(0) as u32,
        );
        assert!(
            t > 0 && d > 0 && d <= 256 && r > 0 && r <= d && r % 2 == 0 && w > 0,
            "qsa.prepare_compress: T/D/R/W 非法"
        );
        Shape {
            grid: (w, 1, 1),
            block: (d, 1, 1),
            smem: 0,
        }
    }

    /// 投机 verify carry 候选：grid=(T,S)，block=D。
    pub fn spec_carry_candidates(scalars: &[i64]) -> KernelPick {
        let (s, d, t) = (
            scalars.first().copied().unwrap_or(0).max(0) as u32,
            scalars.get(1).copied().unwrap_or(0).max(0) as u32,
            scalars.get(2).copied().unwrap_or(0).max(0) as u32,
        );
        assert!(
            s > 0 && d > 0 && d <= 256 && t > 0,
            "qsa.spec_carry_candidates: S/D/T 非法"
        );
        KernelPick::of::<crate::ops::qsa::QsaSpecCarryCandidatesF16>(Shape {
            grid: (t, s, 1),
            block: (d, 1, 1),
            smem: 0,
        })
    }

    /// carry 更新：grid=S，block=D。
    pub fn carry_update(scalars: &[i64]) -> KernelPick {
        let (s, d, t) = (
            scalars.first().copied().unwrap_or(0).max(0) as u32,
            scalars.get(1).copied().unwrap_or(0).max(0) as u32,
            scalars.get(2).copied().unwrap_or(0).max(0) as u32,
        );
        assert!(
            s > 0 && d > 0 && d <= 256 && t > 0,
            "qsa.carry_update: S/D/T 非法"
        );
        KernelPick::of::<crate::ops::qsa::QsaCarryUpdateF16>(Shape {
            grid: (s, 1, 1),
            block: (d, 1, 1),
            smem: 0,
        })
    }

    /// paged top-k：grid=T，block=512，dynamic smem = 4·(2G_max + D + gb + Hq·D)。
    pub fn indexer_select_paged(scalars: &[i64]) -> KernelPick {
        let (t, gmax, hq, d, budget, compress) = (
            scalars.first().copied().unwrap_or(0).max(0) as u32,
            scalars.get(1).copied().unwrap_or(0).max(0) as usize,
            scalars.get(2).copied().unwrap_or(0).max(0) as usize,
            scalars.get(3).copied().unwrap_or(0).max(0) as u32,
            scalars.get(4).copied().unwrap_or(0).max(0) as usize,
            scalars.get(5).copied().unwrap_or(0).max(1) as usize,
        );
        assert!(
            t > 0 && gmax > 0 && d > 0 && budget % compress == 0,
            "qsa.indexer_select_paged: T/G_max/D/budget 非法"
        );
        // **G_max 不要求 2 的幂**（2026-12-07 更正）：现行核是「并行名次」
        // O(vis²)，不是位序排序 —— 旧的 2 的幂门是位序方案的残留（核内也没有
        // `__trap` 佐证）。保留 smem 门即可；任意 ctx 都能用（`gmax` 精确取
        // `ceil(ctx/compress)`，不做向上取整 ⇒ 不压缩可用的上下文上限）。
        // **D 必须 ≥ 32**（2026-12-07 定谳）：打分段是「一 warp 干 g = warp,
        // warp+nwarp, …」，`nwarp = blockDim.x >> 5`，而核契约 blockDim == D。
        // D < 32 ⇒ nwarp = 0 ⇒ `g += 0` **核内死循环**（安培上表现为 100% 占用
        // 永不返回；qsa paged_e2e 用 D=16 的合成几何当场挂死 11 分钟）。
        // 生产 indexer D = 128；这里把非法几何挡在发射前（响亮，不落死循环）。
        assert!(
            d >= 32,
            "qsa.indexer_select_paged: D={d} 必须 >= 32（一 warp 打分；D<32 会核内死循环）"
        );
        let gb = budget / compress;
        // 2026-12-12：score 段的 Q 一次搬入 f32 smem（旧码每 group 重读）；
        // 8k 生产几何 20.5KB，仍远低于 92KB 上限。
        let smem = 4u64 * (2 * gmax as u64 + d as u64 + gb as u64 + hq as u64 * d as u64);
        assert!(
            smem <= QSA_TOPK_SMEM_CAP,
            "qsa.indexer_select_paged: smem {smem}B > {QSA_TOPK_SMEM_CAP}B（G_max={gmax}, D={d}, gb={gb}）"
        );
        KernelPick::of::<crate::ops::qsa::QsaIndexerSelectPagedF16>(Shape {
            grid: (t, 1, 1),
            block: (512, 1, 1),
            smem: smem as u32,
        })
    }

    /// **T≤8 的 group 维 split top-k**（2026-12-13 长档化）：
    /// `grid=(T,S)`，block=1024，smem=Hq·D·4 B；全局 scores + split0 radix，
    /// G_max 可到 262K。只接 T≤8、S≤12（T×S≤64 CTA）。模型侧分配
    /// `scores[T,G_max]` / `sel[T,gb]` / `ctr[T]`。
    pub fn indexer_select_paged_split(scalars: &[i64]) -> KernelPick {
        let (t, gmax) = (
            scalars.first().copied().unwrap_or(0).max(0) as u32,
            scalars.get(1).copied().unwrap_or(0).max(0) as usize,
        );
        assert!(
            t > 0 && t <= 8 && gmax > 0,
            "qsa.indexer_select_paged_split: 只接 T∈[1,8]（T={t}, G={gmax}）"
        );
        // 网格波数驱动（2026-12-10 NCU，随 B 卷 QSA S12 薅入）：vis=2048/T=5 原来
        // S=8 ⇒ 40 CTA（0.59 wave）；按 gmax 分档后长窗 S=12、短窗 S=10。
        // selection 逐位不变（只是多切几段）。
        let mut cap = if gmax >= 2048 { 12 } else { 10 };
        // decode T=1 只有 1×S 个 CTA：旧 cap=12 只占 12/84 SM（score 段
        // 11µs）；T=1 放到 64 CTA（仍过 T×S≤64 常驻栅栏），台子 64K ctx
        // splits 12→64 约 −7µs/发。T≥2 保持旧 cap。
        if t == 1 {
            cap = 64;
        }
        let splits = ((64 / t as usize).min(cap)).max(1) as u32;
        assert!(
            t as u64 * splits as u64 <= 64,
            "qsa.indexer_select_paged_split: T×S={} 超过 64 CTA（软件栅栏需全驻留）",
            t as u64 * splits as u64
        );
        // smem = q_s[Hq*D] f32（一次搬入）；rank 已改 radix，不再缓存 sv_all[G_max]
        let hq = scalars.get(2).copied().unwrap_or(0).max(0) as usize;
        let d = scalars.get(3).copied().unwrap_or(0).max(0) as usize;
        let budget = scalars.get(4).copied().unwrap_or(0).max(0) as usize;
        let compress = scalars.get(5).copied().unwrap_or(0).max(1) as usize;
        let gb = budget / compress;
        assert!(
            gb <= 1024,
            "qsa.indexer_select_paged_split: gb={gb} > 1024（split shared sel/tmp 上限）"
        );
        let smem = hq * d * 4;
        KernelPick::of::<crate::ops::qsa::QsaIndexerSelectPagedSplitF16>(Shape {
            grid: (t, splits, 1),
            block: (1024, 1, 1),
            smem: smem as u32,
        })
    }

    /// **长上下文 paged top-k**：grid=T，block=D。
    ///
    /// smem = O(候选窗口)（`2·CAP + TILE` 个 f32 + 计数器），**与 G_max 无关**；
    /// ctx 262k（G=65536）走这一支。语义与 `indexer_select_paged` 逐字一致
    /// （流式候选 + bitonic 全序，CPU 参考对拍见 models 的 paged 门）。
    pub fn indexer_select_paged_big(scalars: &[i64]) -> KernelPick {
        let (t, gmax, _hq, d, budget, compress) = (
            scalars.first().copied().unwrap_or(0).max(0) as u32,
            scalars.get(1).copied().unwrap_or(0).max(0) as usize,
            scalars.get(2).copied().unwrap_or(0).max(0) as usize,
            scalars.get(3).copied().unwrap_or(0).max(0) as u32,
            scalars.get(4).copied().unwrap_or(0).max(0) as usize,
            scalars.get(5).copied().unwrap_or(0).max(1) as usize,
        );
        assert!(
            t > 0 && gmax > 0 && d >= 32 && budget % compress == 0,
            "qsa.indexer_select_paged_big: T/G_max/D/budget 非法（T={t}, G={gmax}, D={d}）"
        );
        // smem 布局 = cs[CAP] + ci[CAP] + ts[TILE] + tmp_s/tmp_i[CAP] + ncnt[1]
        // （2026-12-12：bitonic 全域排序 → radix top-k，多 2·CAP 临时槽）
        const CAP: u64 = 4096;
        const TILE: u64 = 2048;
        let smem = (4 * CAP + TILE) * 4 + 16;
        KernelPick::of::<crate::ops::qsa::QsaIndexerSelectPagedBigF16>(Shape {
            grid: (t, 1, 1),
            block: (1024, 1, 1),
            smem: smem as u32,
        })
    }

    /// paged sparse attention：grid=(T,Hq)，block=D。
    pub fn sparse_attention_paged(scalars: &[i64]) -> KernelPick {
        let (t, hq, _hkv, d, _w, _budget, page, _max_pages) = (
            scalars.first().copied().unwrap_or(0).max(0) as u32,
            scalars.get(1).copied().unwrap_or(0).max(0) as u32,
            scalars.get(2).copied().unwrap_or(0).max(0) as u32,
            scalars.get(3).copied().unwrap_or(0).max(0) as u32,
            scalars.get(4).copied().unwrap_or(0).max(0) as u32,
            scalars.get(5).copied().unwrap_or(0).max(0) as u32,
            scalars.get(6).copied().unwrap_or(0).max(0) as u32,
            scalars.get(7).copied().unwrap_or(0).max(0) as u32,
        );
        assert!(
            t > 0 && hq > 0 && d == 256 && page > 0,
            "qsa.sparse_attention_paged: T/Hq/D/page 非法"
        );
        // 2026-12-05 nsys 定谳：旧档（一 block 一 (t,h)，每 key 9 次 block 同步）
        // 在 T=1024 chunk 上 24.0 ms/层 = 整模 prefill GPU 30.1%。
        // **decode 也走 warp-per-head 档**（2026-12-05 二次定谳：旧 decode
        // 单层 382 µs @ ctx512、随 ctx 线性涨；这是纯 decode 40 tok/s 的
        // 结构性主因）。grid=(T, ceil(Hq/8))、block 256；不再保留 T=1 旧档。
        //
        // T ≥ 8（prefill）切 token-per-warp 档（2026-12-07）：8 warp 各管一个
        // token，相邻 token 的 K/V 行走同一 SM 的 L1；QSA 15.5 ms/层（3.0
        // TFLOPS）的主因就是「每条查询行把 K/V 重读一遍」。decode 保持
        // 下方 warp-split 档作**图锦**（token 数不够 8，且图内形状不得变）。
        // 选档实测（2026-12-07，单卡 3080 / Qwen4 AWQ）：合成生产几何
        // (T=1687,Hq=16,W=1691) tok8 6.03 ms vs warp 6.38 ms（+6%）、
        // 同窗口端到端 prose 2278→2377 t/s（+4.3%）、std 三点 avg
        // 2243→2280（+1.6%）。**是噪声之上的小胜**，但远不是 2.5×：
        // 逐条 K/V 行被 8 warp 共享的理论收益被「每 entry 的串行链
        // （exp/softmax rescale + 5 shfl）」吃掉 —— 核是延迟界，不是
        // L2 带宽界。真正的下一刀 = per-token 扫描端点（见 §16.1）。
        // 仅 prefill chunk（T ≥ 64）用 token-per-warp 档：8 warp 各管一个
        // token，K/V 行走同一 SM 的 L1。**verify T=8 不能选**（实测 decode
        // 96.8/89.4/67.4 → 须保持 block-per-head warp-split；tok8 在 T=8 时
        // 只有 Hq 个 block，占用不足，反慢）。短 ctx 的 W < budget 旧 bug
        // 已在核内夹到 W。
        if t >= 64 {
            KernelPick::of::<crate::ops::qsa::QsaSparseAttentionPagedTok8F16>(Shape {
                grid: (t.div_ceil(8), hq, 1),
                block: (256, 1, 1),
                smem: 0,
            })
        } else {
            KernelPick::of::<crate::ops::qsa::QsaSparseAttentionPagedWarpF16>(Shape {
                // block-per-head：每 head 一个 256-thread block，8 warp 各吃 1/8 key。
                grid: (t, hq, 1),
                block: (256, 1, 1),
                smem: 0,
            })
        }
    }

    /// **INT8 KV 档**（2026-12-06；30 系主档）：与 f16 的 warp 档同形 ——
    /// grid=(T, ceil(Hq/8))、block=256，一 warp 一 head。decode（T=1）与
    /// prefill 同核：INT8 档没有历史图锚/bitexact 门要保。
    /// prefill 张量核 **s8 档**：同几何（`grid = (T, 1)`、block 256）。
    pub fn prefill_attn_int8_mma_s8(scalars: &[i64]) -> KernelPick {
        let t = scalars.first().copied().unwrap_or(0).max(0) as u32;
        assert!(t > 0, "qsa.prefill_attn_int8_mma_s8: T 必须 ≥ 1");
        KernelPick::of::<crate::ops::qsa::QsaPrefillAttnInt8MmaS8>(Shape {
            grid: (t, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// **fp8 KV 的 prefill 张量核版**：几何与 int8 mma 档相同（`grid=(T,1)`、block 256）。
    pub fn prefill_attn_fp8_mma(scalars: &[i64]) -> KernelPick {
        let t = scalars.first().copied().unwrap_or(0).max(0) as u32;
        assert!(t > 0, "qsa.prefill_attn_fp8_mma: T 必须 ≥ 1");
        KernelPick::of::<crate::ops::qsa::QsaPrefillAttnFp8MmaF16>(Shape {
            grid: (t, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// prefill 张量核 **Strata i8v3 结构档**：`grid = (T, Hkv)`、block 128
    /// （一 CTA 一 token × 一个 KV 头；每 warp 独占 64 维 + cp.async 双缓冲）。
    pub fn prefill_attn_strata_i8v3(scalars: &[i64]) -> KernelPick {
        let t = scalars.first().copied().unwrap_or(0).max(0) as u32;
        assert!(t > 0, "qsa.prefill_attn_strata_i8v3: T 必须 ≥ 1");
        KernelPick::of::<crate::ops::qsa::QsaPrefillAttnStrataI8V3>(Shape {
            grid: (t, 2, 1),
            block: (128, 1, 1),
            smem: 0,
        })
    }

    /// prefill 张量核版：`grid = (T, 1)`、block 256（一 CTA 一 token）。
    pub fn prefill_attn_int8_mma(scalars: &[i64]) -> KernelPick {
        let t = scalars.first().copied().unwrap_or(0).max(0) as u32;
        assert!(t > 0, "qsa.prefill_attn_int8_mma: T 必须 ≥ 1");
        KernelPick::of::<crate::ops::qsa::QsaPrefillAttnInt8MmaF16>(Shape {
            grid: (t, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    pub fn sparse_attention_paged_int8(scalars: &[i64]) -> KernelPick {
        let (t, hq, d, page) = (
            scalars.first().copied().unwrap_or(0).max(0) as u32,
            scalars.get(1).copied().unwrap_or(0).max(0) as u32,
            scalars.get(3).copied().unwrap_or(0).max(0) as u32,
            scalars.get(5).copied().unwrap_or(0).max(0) as u32,
        );
        assert!(
            t > 0 && hq > 0 && d == 256 && page > 0,
            "qsa.sparse_attention_paged_int8: T/Hq/D/page 非法"
        );
        KernelPick::of::<crate::ops::qsa::QsaSparseAttentionPagedWarpInt8>(Shape {
            grid: if t <= 8 {
                (t, hq, 1)
            } else {
                (t, hq.div_ceil(8), 1)
            },
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// **按 cell 分块**（2026-12-08 自写）：grid=(ceil(W/64), Hkv, T)，block=D，
    /// smem = 4·(G·D + G·64) + 8·64（sq / sp / srow）。
    /// T 行各自一 CTA（同 chunk 的 K/V 不跨行共享 —— 第二期再合并）。
    pub fn qsa_attn_chunk_int8(scalars: &[i64]) -> KernelPick {
        let t = scalars.first().copied().unwrap_or(0).max(0) as u32;
        let hq = scalars.get(1).copied().unwrap_or(0).max(0) as u32;
        let hkv = scalars.get(2).copied().unwrap_or(0).max(0) as u32;
        let d = scalars.get(3).copied().unwrap_or(0).max(0) as u32;
        let w = scalars.get(4).copied().unwrap_or(0).max(0) as u32;
        let n_chunks = w.div_ceil(64);
        let g = hq / hkv.max(1);
        let smem = 4 * (g * d + g * 64) + 8 * 64;
        assert!(
            t > 0 && hkv > 0 && d == 256 && w > 0,
            "qsa.attn_chunk_int8 几何非法"
        );
        assert!(
            smem <= 48 * 1024,
            "qsa.attn_chunk_int8 smem {smem}B > 48KiB"
        );
        KernelPick::of::<crate::ops::qsa::QsaAttnChunkInt8>(Shape {
            grid: (n_chunks, hkv, t),
            block: (d, 1, 1),
            smem,
        })
    }

    /// **FP8 KV：按 cell 分块**（T=1）：grid=(ceil(W/64), Hkv)，block=D，
    /// smem = 4·(G·D + G·64) + 8·64。
    pub fn qsa_attn_chunk_fp8(scalars: &[i64]) -> KernelPick {
        let t = scalars.first().copied().unwrap_or(0).max(0) as u32;
        let hq = scalars.get(1).copied().unwrap_or(0).max(0) as u32;
        let hkv = scalars.get(2).copied().unwrap_or(0).max(0) as u32;
        let d = scalars.get(3).copied().unwrap_or(0).max(0) as u32;
        let w = scalars.get(4).copied().unwrap_or(0).max(0) as u32;
        let n_chunks = w.div_ceil(64);
        let g = hq / hkv.max(1);
        let smem = 4 * (g * d + g * 64) + 8 * 64;
        assert!(
            t > 0 && hkv > 0 && d == 256 && w > 0,
            "qsa.attn_chunk_fp8 几何非法"
        );
        assert!(smem <= 48 * 1024, "qsa.attn_chunk_fp8 smem {smem}B > 48KiB");
        KernelPick::of::<crate::ops::qsa::QsaAttnChunkFp8>(Shape {
            grid: (n_chunks, hkv, t),
            block: (d, 1, 1),
            smem,
        })
    }

    /// 分块核的归并半：grid=(T,Hq)，block=D。
    pub fn qsa_attn_merge_int8(scalars: &[i64]) -> KernelPick {
        let t = scalars.first().copied().unwrap_or(0).max(0) as u32;
        let hq = scalars.get(1).copied().unwrap_or(0).max(0) as u32;
        let d = scalars.get(3).copied().unwrap_or(0).max(0) as u32;
        assert!(t > 0 && hq > 0 && d == 256, "qsa.attn_merge_int8 几何非法");
        KernelPick::of::<crate::ops::qsa::QsaAttnMergeInt8>(Shape {
            grid: (t, hq, 1),
            block: (d, 1, 1),
            smem: 0,
        })
    }

    /// INT8 decode split-K 打分半：grid=(T,Hkv,splits)，smem 按 W/splits。
    pub fn sparse_attention_paged_int8_split(scalars: &[i64], splits: usize) -> KernelPick {
        let (t, hq, hkv, d, w) = (
            scalars.first().copied().unwrap_or(0).max(0) as u32,
            scalars.get(1).copied().unwrap_or(0).max(0) as u32,
            scalars.get(2).copied().unwrap_or(0).max(0) as u32,
            scalars.get(3).copied().unwrap_or(0).max(0) as u32,
            scalars.get(4).copied().unwrap_or(0).max(0) as u32,
        );
        let g = (hq / hkv.max(1)) as u64;
        let chunk = (w as usize).div_ceil(splits) as u64;
        let smem = 4 * (g * chunk + 2 * g * d as u64 + g * 8 + g);
        assert!(
            t > 0 && hkv > 0 && d == 256 && splits >= 1,
            "int8 split 几何非法"
        );
        assert!(smem <= 48 * 1024, "int8 split smem {smem}B > 48KiB");
        KernelPick::of::<crate::ops::qsa::QsaSparseAttentionPagedInt8Split>(Shape {
            grid: (t, hkv, splits as u32),
            block: (256, 1, 1),
            smem: smem as u32,
        })
    }

    /// INT8 decode split-K 合并半：grid=(T,Hkv)。
    pub fn sparse_attention_paged_int8_merge(scalars: &[i64]) -> KernelPick {
        let (t, hkv) = (
            scalars.first().copied().unwrap_or(0).max(0) as u32,
            scalars.get(2).copied().unwrap_or(0).max(0) as u32,
        );
        assert!(t > 0 && hkv > 0, "int8 merge 几何非法");
        KernelPick::of::<crate::ops::qsa::QsaSparseAttentionPagedInt8Merge>(Shape {
            grid: (t, hkv, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// **FP8 KV 档**（2026-12-06；40 系主档）：与 int8/f16 warp 档同形。
    pub fn sparse_attention_paged_fp8(scalars: &[i64]) -> KernelPick {
        let (t, hq, d, page) = (
            scalars.first().copied().unwrap_or(0).max(0) as u32,
            scalars.get(1).copied().unwrap_or(0).max(0) as u32,
            scalars.get(3).copied().unwrap_or(0).max(0) as u32,
            scalars.get(5).copied().unwrap_or(0).max(0) as u32,
        );
        assert!(
            t > 0 && hq > 0 && d == 256 && page > 0,
            "qsa.sparse_attention_paged_fp8: T/Hq/D/page 非法"
        );
        KernelPick::of::<crate::ops::qsa::QsaSparseAttentionPagedWarpFp8>(Shape {
            grid: (t, hq.div_ceil(8), 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }
}

pub mod attn {
    use super::{DType, Hw, KernelPick, OpEnv, Shape, FOREIGN, SENTINEL_1D};

    /// K0 批量写池(reshape_and_cache;grid (tokens,1,1),block 256)。
    /// dt 分派(E5-DF3 同日十四):F16 → f16 核;BF16 → bf16 核(草稿池)。
    pub fn k0_write(dt: DType, tokens: usize) -> KernelPick {
        KernelPick {
            name: match dt {
                DType::F16 => "vllm_reshape_and_cache_f16",
                DType::BF16 => "vllm_reshape_and_cache_bf16",
                other => unimplemented!("k0_write 无 {other:?} 变体"),
            },
            shape: Shape {
                grid: (tokens as u32, 1, 1),
                block: (256, 1, 1),
                smem: 0,
            },
        }
    }

    /// B6.2:K0 写池 fp8 变体(f16/bf16 输入 → e4m3 池;形状无关单核)
    pub fn k0_write_fp8(tokens: usize) -> KernelPick {
        KernelPick::of::<crate::ops::attn::K0WriteFp8Classic>(Shape {
            grid: (tokens as u32, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// B6:K0 写池 fp8 变体(bf16 输入;草稿侧)
    pub fn k0_write_fp8_bf16(tokens: usize) -> KernelPick {
        KernelPick::of::<crate::ops::attn::ReshapeAndCacheFp8KvBf16>(Shape {
            grid: (tokens as u32, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// B6.1:decode v2 fp8 e4m3 KV 读(形状契约同 f16;页配对律同源)
    pub fn paged_decode_v2_fp8(
        env: &OpEnv,
        _dt: DType,
        hd: usize,
        hq: usize,
        hkv: usize,
        nb: usize,
        nparts: usize,
    ) -> KernelPick {
        paged_decode_v2_fp8_seq(env, _dt, hd, hq, hkv, nb, nparts, 1)
    }

    /// §三十一:伪序列变体(grid.y = seqs;decode = 1,verify = depth1)
    #[allow(clippy::too_many_arguments)]
    pub fn paged_decode_v2_fp8_seq(
        env: &OpEnv,
        _dt: DType,
        hd: usize,
        hq: usize,
        _hkv: usize,
        _nb: usize,
        nparts: usize,
        seqs: usize,
    ) -> KernelPick {
        let page = env.page;
        let name = match (hd, page) {
            (128, 32) => "vllm_paged_attention_v2_fp8_hd128bs32",
            (256, 32) => "vllm_paged_attention_v2_fp8_hd256bs32",
            (128, 16) => "vllm_paged_attention_v2_fp8_hd128",
            (256, 16) => "vllm_paged_attention_v2_fp8_hd256",
            other => panic!("paged v2 fp8: (hd,page) {other:?} 无配对 wrapper"),
        };
        let floor = (128u32 / 32 / 2) * hd as u32 * 4;
        KernelPick {
            name,
            shape: Shape {
                grid: (hq as u32, seqs as u32, nparts as u32),
                block: (128, 1, 1),
                smem: 2048u32.max(floor),
            },
        }
    }

    /// B6.3:chunked prefill fp8 e4m3 KV 读(形状/网格契约同 f16)
    pub fn paged_prefill_fp8(
        env: &OpEnv,
        _dt: DType,
        hd: usize,
        hkv: usize,
        hq: usize,
        tokens: usize,
    ) -> KernelPick {
        assert!(
            env.page == 32,
            "chunked prefill bs32 契约:页 {} 非法",
            env.page
        );
        // TG=4 变体(2026-10-10 性能刀):hd256 走 64-token×4 线程组分摊核
        // (原核 acc[256]/线程 = 寄存器 spill,~2% 峰值);hd128 走旧核
        let (name, tokens_per_block) = match hd {
            128 => ("vllm_chunked_prefill_paged_attn_opt_fp8_hd128", 256usize),
            256 => ("vllm_chunked_prefill_paged_attn_opt_fp8_hd256", 256usize),
            other => panic!("chunked prefill fp8 仅 hd∈{{128,256}},得 {other}"),
        };
        KernelPick {
            name,
            shape: Shape {
                grid: (
                    (hq / hkv) as u32,
                    hkv as u32,
                    tokens.div_ceil(tokens_per_block) as u32,
                ),
                block: (256, 1, 1),
                smem: (64 + 2 * hd * env.page * 2) as u32,
            },
        }
    }

    /// kNHD 变体(统一契约 P2;签名/网格同 classic,kernel 名 _knhd)
    pub fn paged_prefill_knhd(
        env: &OpEnv,
        dt: DType,
        hd: usize,
        hkv: usize,
        hq: usize,
        tokens: usize,
    ) -> KernelPick {
        let mut p = paged_prefill(env, dt, hd, hkv, hq, tokens);
        p.name = match hd {
            128 => "vllm_chunked_prefill_paged_attn_opt_f16_knhd_hd128",
            256 => "vllm_chunked_prefill_paged_attn_opt_f16_knhd_hd256",
            other => panic!("chunked knhd 仅 hd∈{{128,256}},得 {other}"),
        };
        p
    }

    pub fn paged_prefill_fp8_knhd(
        env: &OpEnv,
        dt: DType,
        hd: usize,
        hkv: usize,
        hq: usize,
        tokens: usize,
    ) -> KernelPick {
        let mut p = paged_prefill(env, dt, hd, hkv, hq, tokens);
        p.name = match hd {
            128 => "vllm_chunked_prefill_paged_attn_opt_fp8_knhd_hd128",
            256 => "vllm_chunked_prefill_paged_attn_opt_fp8_knhd_hd256",
            other => panic!("chunked fp8 knhd 仅 hd∈{{128,256}},得 {other}"),
        };
        p
    }

    /// 页配对谓词(decode;声明期门控用 —— 执行期 resolve 同律 panic,
    /// 谓词与分派单源于此,调用点不可能配错页)。**(hd,page) 联合裁决**
    /// —— legacy 小头测试(hd∉{128,256})由 None 回退 naive 的历史行为
    /// 由此保持(v1_name 时代同款)
    pub fn paged_decode_ok(hd: usize, page: usize) -> bool {
        matches!((hd, page), (128, 16) | (128, 32) | (256, 16) | (256, 32))
    }

    /// 页配对谓词(prefill;bs32 契约 = vendor BLOCK∈{32,64} × hd∈{128,256})
    pub fn paged_prefill_ok(hd: usize, page: usize) -> bool {
        matches!(hd, 128 | 256) && page == 32
    }

    /// v1 分页打分:**页配对律在此单源**(wrapper 按 (hd,page) 选择;
    /// 2026-10-01 三轮立案的终结 —— 调用点再也拿不到「页不配对的核」)。
    /// smem 契约公式 = `max(nb·page·4B, (NUM_WARPS/2)·HD·4B)`(原
    /// models::paged_v1_smem 收编);grid (hq,1,1),block (128,1,1)。
    pub fn paged_decode_v1(
        env: &OpEnv,
        dt: DType,
        hd: usize,
        hq: usize,
        _hkv: usize,
        nb: usize,
    ) -> KernelPick {
        assert!(
            matches!(dt, DType::F16),
            "paged v1 仅有 f16 变体(dt={dt:?})"
        );
        let page = env.page;
        let name = match (hd, page) {
            (128, 32) => "vllm_paged_attention_v1_f16_hd128bs32",
            (256, 32) => "vllm_paged_attention_v1_f16_hd256bs32",
            (128, 16) => "vllm_paged_attention_v1_f16_hd128",
            (256, 16) => "vllm_paged_attention_v1_f16_hd256",
            other => panic!(
                "paged v1: (hd,page) {other:?} 无配对 wrapper(谓词 paged_decode_ok 应已拦截)"
            ),
        };
        let floor = (128u32 / 32 / 2) * hd as u32 * 4; // (NUM_WARPS/2)·HD·4B
        KernelPick {
            name,
            shape: Shape {
                grid: (hq as u32, 1, 1),
                block: (128, 1, 1),
                smem: ((nb * page * 4) as u32).max(floor),
            },
        }
    }

    /// v2 分页打分(在线 softmax 分块;E-decode 长 ctx 衰减主修
    /// 2026-10-04)。PARTITION=512:每 CTA ≤512 token,logits smem 恒
    /// 2KB(与 out_smem 复用同块,公式 = max(512·4B, floor));grid
    /// (hq, 1, nparts) z = nparts = ceil(nb·page/512)(核从 gridDim.z 读
    /// max_num_partitions;设备侧 seq_len 守卫早退,图安全)。页配对律
    /// 同 v1 单源(bs32 wrapper = <hd,32,128,512>)。输出 = 未归一化
    /// partials,归并交 reduce(两发;ctx ≤512 时归并退化为直拷)。
    pub fn paged_decode_v2(
        env: &OpEnv,
        dt: DType,
        hd: usize,
        hq: usize,
        hkv: usize,
        nb: usize,
        nparts: usize,
    ) -> KernelPick {
        paged_decode_v2_seq(env, dt, hd, hq, hkv, nb, nparts, 1)
    }

    /// §三十一:伪序列变体(grid.y = seqs)
    #[allow(clippy::too_many_arguments)]
    pub fn paged_decode_v2_seq(
        env: &OpEnv,
        dt: DType,
        hd: usize,
        hq: usize,
        _hkv: usize,
        _nb: usize,
        nparts: usize,
        seqs: usize,
    ) -> KernelPick {
        assert!(
            matches!(dt, DType::F16),
            "paged v2 仅有 f16 变体(dt={dt:?})"
        );
        let page = env.page;
        let name = match (hd, page) {
            (128, 32) => "vllm_paged_attention_v2_f16_hd128bs32",
            (256, 32) => "vllm_paged_attention_v2_f16_hd256bs32",
            (128, 16) => "vllm_paged_attention_v2_f16_hd128",
            (256, 16) => "vllm_paged_attention_v2_f16_hd256",
            other => panic!(
                "paged v2: (hd,page) {other:?} 无配对 wrapper(谓词 paged_decode_ok 应已拦截)"
            ),
        };
        let floor = (128u32 / 32 / 2) * hd as u32 * 4; // (NUM_WARPS/2)·HD·4B
        KernelPick {
            name,
            shape: Shape {
                grid: (hq as u32, seqs as u32, nparts as u32),
                block: (128, 1, 1),
                smem: 2048u32.max(floor), // PARTITION_SIZE·4B vs out_smem floor
            },
        }
    }

    /// kNHD 变体(统一契约 P2;签名同 classic,kernel 名 _knhd)
    pub fn paged_decode_v2_knhd(
        env: &OpEnv,
        dt: DType,
        hd: usize,
        hq: usize,
        hkv: usize,
        nb: usize,
        nparts: usize,
    ) -> KernelPick {
        paged_decode_v2_seq_knhd(env, dt, hd, hq, hkv, nb, nparts, 1)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn paged_decode_v2_seq_knhd(
        env: &OpEnv,
        dt: DType,
        hd: usize,
        hq: usize,
        _hkv: usize,
        _nb: usize,
        nparts: usize,
        seqs: usize,
    ) -> KernelPick {
        assert!(
            matches!(dt, DType::F16),
            "paged v2 knhd 仅有 f16 变体(dt={dt:?})"
        );
        let page = env.page;
        let name = match (hd, page) {
            (128, 32) => "vllm_paged_attention_v2_f16_knhd_hd128bs32",
            (256, 32) => "vllm_paged_attention_v2_f16_knhd_hd256bs32",
            (128, 16) => "vllm_paged_attention_v2_f16_knhd_hd128",
            (256, 16) => "vllm_paged_attention_v2_f16_knhd_hd256",
            other => panic!("paged v2 knhd: (hd,page) {other:?} 无配对 wrapper"),
        };
        let floor = (128u32 / 32 / 2) * hd as u32 * 4;
        KernelPick {
            name,
            shape: Shape {
                grid: (hq as u32, seqs as u32, nparts as u32),
                block: (128, 1, 1),
                smem: 2048u32.max(floor),
            },
        }
    }

    pub fn paged_decode_v2_fp8_knhd(
        env: &OpEnv,
        dt: DType,
        hd: usize,
        hq: usize,
        hkv: usize,
        nb: usize,
        nparts: usize,
    ) -> KernelPick {
        paged_decode_v2_fp8_seq_knhd(env, dt, hd, hq, hkv, nb, nparts, 1)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn paged_decode_v2_fp8_seq_knhd(
        env: &OpEnv,
        _dt: DType,
        hd: usize,
        hq: usize,
        _hkv: usize,
        _nb: usize,
        nparts: usize,
        seqs: usize,
    ) -> KernelPick {
        let page = env.page;
        let name = match (hd, page) {
            (128, 32) => "vllm_paged_attention_v2_fp8_knhd_hd128bs32",
            (256, 32) => "vllm_paged_attention_v2_fp8_knhd_hd256bs32",
            (128, 16) => "vllm_paged_attention_v2_fp8_knhd_hd128",
            (256, 16) => "vllm_paged_attention_v2_fp8_knhd_hd256",
            other => panic!("paged v2 fp8 knhd: (hd,page) {other:?} 无配对 wrapper"),
        };
        let floor = (128u32 / 32 / 2) * hd as u32 * 4;
        KernelPick {
            name,
            shape: Shape {
                grid: (hq as u32, seqs as u32, nparts as u32),
                block: (128, 1, 1),
                smem: 2048u32.max(floor),
            },
        }
    }

    /// v2 LSE 归并(模板无 BLOCK/页参数 —— 单 wrapper 通用两页;reduce
    /// smem = 2·nparts·4B(shared_max_logits + shared_exp_sums);
    /// **grid (hq, seqs, 1)**(E16 根治:核 seq_idx=blockIdx.y —— 原硬发
    /// y=1 只归并 seq0,verify 多序行 1.. 从未写出;ctx ≤512 时核内退化
    /// 为 tmp_out 直拷)。
    pub fn paged_v2_reduce(
        dt: DType,
        hd: usize,
        hq: usize,
        nparts: usize,
        seqs: usize,
    ) -> KernelPick {
        assert!(matches!(dt, DType::F16), "paged v2 reduce 仅有 f16 变体");
        let name = match hd {
            128 => "vllm_paged_attention_v2_reduce_f16_hd128",
            256 => "vllm_paged_attention_v2_reduce_f16_hd256",
            other => panic!("paged v2 reduce 仅 hd∈{{128,256}},得 {other}"),
        };
        KernelPick {
            name,
            shape: Shape {
                grid: (hq as u32, seqs as u32, 1),
                block: (128, 1, 1),
                smem: (2 * nparts * 4) as u32,
            },
        }
    }

    /// chunked prefill 批核(**bs32 契约** = vendor BLOCK∈{32,64})。
    /// smem = 64 + 2·HD·BLOCK·2B;grid (Hq/Hkv, Hkv, ceil(tokens/256))。
    pub fn paged_prefill(
        env: &OpEnv,
        dt: DType,
        hd: usize,
        hkv: usize,
        hq: usize,
        tokens: usize,
    ) -> KernelPick {
        assert!(
            matches!(dt, DType::F16),
            "chunked prefill 仅有 f16 变体(dt={dt:?})"
        );
        assert!(
            env.page == 32,
            "chunked prefill bs32 契约:页 {} 非法(谓词 paged_prefill_ok 应已拦截)",
            env.page
        );
        let name = match hd {
            128 => "vllm_chunked_prefill_paged_attn_opt_f16_hd128",
            256 => "vllm_chunked_prefill_paged_attn_opt_f16_hd256",
            other => panic!("chunked prefill 仅 hd∈{{128,256}},得 {other}"),
        };
        KernelPick {
            name,
            shape: Shape {
                grid: ((hq / hkv) as u32, hkv as u32, tokens.div_ceil(256) as u32),
                block: (256, 1, 1),
                smem: (64 + 2 * hd * env.page * 2) as u32,
            },
        }
    }

    /// prefill split(flash-decoding;长 ctx 主案 2026-10-02):
    /// grid (Hq/Hkv, Hkv, qchunks × nparts),qchunks = ceil(tokens/64);
    /// block 256(TG=4,64 query/block);smem = 64 tok × hd × 2B × 2(K+V)
    /// = 64KB(hd256;>48KB 走发射器 opt-in 通道)。nparts 由层侧
    /// max_ctx = ctx_base + tokens 推得(≥4 才走 split)。
    pub fn prefill_split(
        env: &OpEnv,
        dt: DType,
        hd: usize,
        hkv: usize,
        hq: usize,
        tokens: usize,
        nparts: usize,
    ) -> KernelPick {
        assert!(
            matches!(dt, DType::F16),
            "prefill split 仅有 f16 变体(dt={dt:?})"
        );
        assert!(env.page == 32, "prefill split 页 32 契约,得 {}", env.page);
        // 变体由 models ops 层按 KV 池档位分派(fp8 池必须走 fp8kv 直读:
        // f16 核读 e4m3 字节池 = 字节错位,§二十八埋雷实录);此处名字由
        // 调用点 op 字符串决定(见 resolve 分支,chunked 同款)
        let name = match hd {
            256 => "owl_prefill_split_f16_hd256",
            other => panic!("prefill split 仅 hd256,得 {other}"),
        };
        let qchunks = tokens.div_ceil(64);
        KernelPick {
            name,
            shape: Shape {
                grid: ((hq / hkv) as u32, hkv as u32, (qchunks * nparts) as u32),
                block: (256, 1, 1),
                smem: (64 * hd * 2 * 2) as u32,
            },
        }
    }

    /// fp8 KV 直读变体(e4m3 字节池;pick 名 = owl_prefill_split_fp8kv_hd256;
    /// 几何与 f16 完全同式 —— stride index 同数学,单位 1B)
    pub fn prefill_split_fp8kv(
        env: &OpEnv,
        dt: DType,
        hd: usize,
        hkv: usize,
        hq: usize,
        tokens: usize,
        nparts: usize,
    ) -> KernelPick {
        let mut p = prefill_split(env, dt, hd, hkv, hq, tokens, nparts);
        p.name = "owl_prefill_split_fp8kv_hd256";
        p
    }

    /// kNHD 变体(统一契约 P2;签名/class 同,kernel 名 _knhd;
    /// host stride = page·hkv·hd / hd 由调用侧 op-env 投影,res 元数据不变)
    pub fn prefill_split_knhd(
        env: &OpEnv,
        dt: DType,
        hd: usize,
        hkv: usize,
        hq: usize,
        tokens: usize,
        nparts: usize,
    ) -> KernelPick {
        assert!(matches!(dt, DType::F16), "prefill split knhd 仅有 f16 变体");
        assert!(env.page == 32, "prefill split 页 32 契约,得 {}", env.page);
        let name = match hd {
            256 => "owl_prefill_split_f16_knhd_hd256",
            other => panic!("prefill split knhd 仅 hd256,得 {other}"),
        };
        let qchunks = tokens.div_ceil(64);
        KernelPick {
            name,
            shape: Shape {
                grid: ((hq / hkv) as u32, hkv as u32, (qchunks * nparts) as u32),
                block: (256, 1, 1),
                smem: (64 * hd * 2 * 2) as u32,
            },
        }
    }

    pub fn prefill_split_fp8kv_knhd(
        env: &OpEnv,
        dt: DType,
        hd: usize,
        hkv: usize,
        hq: usize,
        tokens: usize,
        nparts: usize,
    ) -> KernelPick {
        assert!(
            matches!(dt, DType::F16),
            "prefill split fp8 knhd 输入 f16(dt={dt:?})"
        );
        assert!(env.page == 32, "prefill split 页 32 契约,得 {}", env.page);
        let name = match hd {
            256 => "owl_prefill_split_fp8kv_knhd_hd256",
            other => panic!("prefill split fp8 knhd 仅 hd256,得 {other}"),
        };
        let qchunks = tokens.div_ceil(64);
        KernelPick {
            name,
            shape: Shape {
                grid: ((hq / hkv) as u32, hkv as u32, (qchunks * nparts) as u32),
                block: (256, 1, 1),
                smem: (64 * hd * 2 * 2) as u32,
            },
        }
    }

    /// prefill split reduce(每 thread 一 (token, head) 合并 nparts;
    /// hd 仅 hd256 核名 —— hd 校验由核名/登记表承担)
    pub fn prefill_split_reduce(dt: DType, tokens: usize, hq: usize) -> KernelPick {
        assert!(
            matches!(dt, DType::F16),
            "prefill split reduce 仅有 f16 变体"
        );
        KernelPick::of::<crate::ops::attn::PrefillSplitReduceF16Hd256>(Shape {
            grid: ((tokens * hq).div_ceil(256) as u32, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// naive 逐 token 解码(回退/对照臂;dt 双变体;哨兵 1D)
    pub fn naive_decode(dt: DType) -> KernelPick {
        KernelPick {
            name: match dt {
                DType::F16 => "owl_naive_decode_attn_f16",
                DType::F32 => "owl_naive_decode_attn_f32",
                DType::BF16
                | DType::U32
                | DType::U8
                | DType::F8E4M3
                | DType::F8E5M2
                | DType::I8 => unimplemented!("naive attn 无 U32 变体"),
            },
            shape: SENTINEL_1D,
        }
    }

    /// 输出门融合(out × sigmoid(gate);**仅 f16**;哨兵 1D)
    pub fn gate_mul(dt: DType) -> KernelPick {
        assert!(
            matches!(dt, DType::F16),
            "owl_sigmoid_gate_mul 仅有 f16 变体"
        );
        KernelPick::of::<crate::ops::elems::SigmoidGateMulF16>(SENTINEL_1D)
    }

    /// per-head 标量门广播（[T,hq] → [T,hq*hd]；仅 f16，哨兵 1D）。
    pub fn head_gate_expand(dt: DType) -> KernelPick {
        assert!(
            matches!(dt, DType::F16),
            "owl_head_gate_expand 仅有 f16 变体"
        );
        KernelPick::of::<crate::ops::elems::HeadGateExpandF16>(SENTINEL_1D)
    }

    /// 非因果块 attention(DFlash2 草稿;自块直读 + 前缀池)。
    ///
    /// **grid 两档**(2026-10-18 propose 立案):v2 核 = **GQA 感知** ⇒
    /// `(T, Hkv)`(一个 CTA 覆盖一个 kv-head 的全部 q-head;同组 warp 走 L1 共享
    /// 同一批 K/V 行 ⇒ 流量 ÷ group);旧核 = `(T, Hq)`。block = `(hd)` 恒定。
    /// 标量槽序:`0 = q_heads, 1 = kv_heads, 2 = d_dim, 3 = page, 4 = x`。
    pub fn naive_nc(dt: DType, fp8kv: bool, shapes: &[Vec<usize>], scalars: &[i64]) -> KernelPick {
        let t = shapes.first().and_then(|s| s.first().copied()).unwrap_or(1) as u32;
        let hq = scalars.first().copied().unwrap_or(1) as u32;
        let hkv = scalars.get(1).copied().unwrap_or(1) as u32;
        let hd = scalars.get(2).copied().unwrap_or(128) as u32;
        let page = scalars.get(3).copied().unwrap_or(32).max(1) as u32;
        // v2 臂(2026-10-13 ③):dpl = hd/32 ∈ {4,8} 时走重写核(1.86×);其余旧核。
        // fp8kv 面 v2 未做 ⇒ 一律旧核。
        // **几何门(2026-10-18)**:v2 核要求 CTA 内 warp 能覆盖一个 GQA 组
        // (`nwarp ≥ group` 且 `nwarp % group == 0`)—— 不满足回落旧核(慢但正确),
        // 核内另有 `__trap()` 兜底(双保险,不静默)。
        let group = hq.checked_div(hkv).unwrap_or(0);
        let nwarp = (hd / 32).max(1);
        let v2 = !fp8kv
            && matches!(dt, DType::BF16)
            && matches!(hd, 128 | 256)
            && hkv > 0
            && hq.is_multiple_of(hkv)
            && group > 0
            && nwarp >= group
            && nwarp.is_multiple_of(group);
        // **v3 臂(2026-10-26 propose 刀1)**:页粒度把 K/V 整页搬进 shared
        // (池里一页的 K 块/V 块都是连续 8KB ⇒ 16B 整块搬),键内零同步;
        // v2 的标量 V 散读(单 key 128 个 32B 扇区)与 nsub 段切分是主凶。
        // 几何门:hd=128(草稿)、page ≤ 64、动态 smem ≤ 48KB(图捕获期免 opt-in)、
        // group 能被 CTA 内 warp 覆盖。不满足 ⇒ 回落 v2 / 旧核(慢但正确)。
        // ⚠️ 只接 **bf16**(= DFlash2 草稿的生产 dtype,探针已对拍):f16 臂
        // (MTP 链)与 fp8kv 池臂暂不接 —— 探针尚未覆盖,保持旧核不冒险。
        let v3_nwarp = ((hd / 32) * 4).max(1);
        let v3_esz = if fp8kv { 1u64 } else { 2u64 };
        let v3_smem = 2 * page as u64 * hd as u64 * v3_esz + v3_nwarp as u64 * (hd as u64 + 2) * 4;
        let v3 = !fp8kv
            && matches!(dt, DType::BF16)
            && hd == 128
            && (16..=64).contains(&page)
            && hkv > 0
            && hq.is_multiple_of(hkv)
            && group > 0
            && v3_nwarp >= group
            && v3_nwarp.is_multiple_of(group)
            && v3_smem <= 48 * 1024;

        let name = match (dt, fp8kv) {
            (DType::F16, false) if v3 => "owl_naive_attn_nc_tiled_f16",
            (DType::BF16, false) if v3 => "owl_naive_attn_nc_tiled_bf16",
            (DType::F16, false) => "owl_naive_attn_nc_f16",
            (DType::BF16, false) if v2 => "owl_naive_attn_nc_bf16_v2",
            (DType::BF16, false) => "owl_naive_attn_nc_bf16",
            (DType::F16, true) => "owl_naive_attn_nc_fp8kv_f16",
            (DType::BF16, true) => "owl_naive_attn_nc_fp8kv_bf16",
            (DType::F32, _)
            | (DType::U32, _)
            | (DType::U8, _)
            | (DType::F8E4M3, _)
            | (DType::F8E5M2, _)
            | (DType::I8, _) => {
                unimplemented!("naive_nc 仅 f16/bf16")
            }
        };
        // **block 宽度 = 4·hd(v2)**:CTA 内 = GQA 组(4 warp)+ **4 路行切片**
        // (nsub = 4)⇒ 并行 warp 数与旧核 (T,Hq)×hd 持平,而同一批 K/V 行在
        // CTA 内被 4 个 q-head 共享(L1)⇒ 只砍冗余 HBM 流量,不动占用
        // (2026-10-18 实测:只改 grid 不补并行度 ⇒ 11.3 vs 9.3 ms,更慢)。
        // v2 的**动态 smem** = `nwarp*(d_dim+2)*4`(归并 acc + m + l;见 .cu 注释)
        let v2_nwarp = nwarp * 4; // block = 4·hd ⇒ warp = 4·(hd/32)
        let smem = if v3 {
            v3_smem as u32
        } else if v2 {
            (v2_nwarp as u64 * (hd as u64 + 2) * 4) as u32
        } else {
            0
        };
        KernelPick {
            name,
            shape: Shape {
                grid: if v2 || v3 {
                    (t, hkv.max(1), 1)
                } else {
                    (t, hq, 1)
                },
                block: if v2 || v3 {
                    (hd.max(1) * 4, 1, 1)
                } else {
                    (hd.max(1), 1, 1)
                },
                smem,
            },
        }
    }

    /// **NC attention context split-K 段一**(2026-12-08):grid `(T,Hkv,nsplit)`,
    /// block `4·hd`(16 warp),每 CTA 只扫自己那段前缀页。
    /// **块内因果档**（`dflash_config.is_causal = true`；2026-12-14 W2-fix）。
    ///
    /// 双向档 (`naive_nc`) 的自块是「全 T 行互见」；causal 检查点必须只看 `<= t`，
    /// 否则 query 行会看到自己**后面**的 MASK 行（实测 AL 随 depth 下降）。
    /// 因果实例**只做了 v3(tiled) 与 split 两族** ⇒ 几何不满足 v3 时这里**响亮拒**，
    /// 绝不静默回落到双向核（那会把配错档变成静默的质量损失）。
    pub fn naive_nc_causal(
        dt: DType,
        fp8kv: bool,
        shapes: &[Vec<usize>],
        scalars: &[i64],
    ) -> KernelPick {
        let mut pick = naive_nc(dt, fp8kv, shapes, scalars);
        let causal_name = match pick.name {
            "owl_naive_attn_nc_tiled_bf16" => "owl_naive_attn_nc_tiled_bf16_causal",
            "owl_naive_attn_nc_tiled_f16" => "owl_naive_attn_nc_tiled_f16_causal",
            "owl_naive_attn_nc_tiled_fp8kv_bf16" => "owl_naive_attn_nc_tiled_fp8kv_bf16_causal",
            "owl_naive_attn_nc_tiled_fp8kv_f16" => "owl_naive_attn_nc_tiled_fp8kv_f16_causal",
            other => {
                // v1/v2 没有因果实例（它们只服务历史几何）。
                panic!(
                    "naive_nc_causal: 几何落到 {other}（无因果实例）—— 因果档只接了 \
                     v3(tiled) BF16/F16；请检查 hd=128 / page 16..64 / GQA 组覆盖"
                );
            }
        };
        pick.name = causal_name;
        pick
    }

    /// 同上，**split 档**（Qwen4 草稿的活臂：`nsplit=4`）。
    pub fn naive_nc_split_causal(shapes: &[Vec<usize>], scalars: &[i64]) -> KernelPick {
        let mut pick = naive_nc_split(shapes, scalars);
        pick.name = "owl_naive_attn_nc_split_bf16_causal";
        pick
    }

    /// 同上，**fp8 前缀池**的 split 因果档。
    pub fn naive_nc_split_fp8kv_causal(shapes: &[Vec<usize>], scalars: &[i64]) -> KernelPick {
        let mut pick = naive_nc_split_fp8kv(shapes, scalars);
        pick.name = "owl_naive_attn_nc_split_fp8kv_bf16_causal";
        pick
    }

    pub fn naive_nc_split(shapes: &[Vec<usize>], scalars: &[i64]) -> KernelPick {
        let t = shapes.first().and_then(|s| s.first().copied()).unwrap_or(1) as u32;
        let hq = scalars.first().copied().unwrap_or(1) as u32;
        let hkv = scalars.get(1).copied().unwrap_or(1).max(1) as u32;
        let hd = scalars.get(2).copied().unwrap_or(128).max(1) as u32;
        let page = scalars.get(3).copied().unwrap_or(32).max(1) as u32;
        let nsplit = scalars.get(6).copied().unwrap_or(1).max(1) as u32;
        let nwarp = ((hd / 32) * 4).max(1) as u64;
        let smem = 2 * page as u64 * hd as u64 * 2 + nwarp * (hd as u64 + 2) * 4;
        assert!(
            hq > 0 && hkv > 0 && hq.is_multiple_of(hkv),
            "naive_nc_split 几何非法"
        );
        KernelPick {
            name: "owl_naive_attn_nc_split_bf16",
            shape: Shape {
                grid: (t, hkv, nsplit),
                block: (hd * 4, 1, 1),
                smem: smem as u32,
            },
        }
    }

    /// 同上，**fp8 前缀池**档：几何/网格与 bf16 档相同，只有池元素 1 B
    /// ⇒ K/V 页 staging 的 shared 减半（`2·page·hd·1`）。
    pub fn naive_nc_split_fp8kv(shapes: &[Vec<usize>], scalars: &[i64]) -> KernelPick {
        let t = shapes.first().and_then(|s| s.first().copied()).unwrap_or(1) as u32;
        let hq = scalars.first().copied().unwrap_or(1) as u32;
        let hkv = scalars.get(1).copied().unwrap_or(1).max(1) as u32;
        let hd = scalars.get(2).copied().unwrap_or(128).max(1) as u32;
        let page = scalars.get(3).copied().unwrap_or(32).max(1) as u32;
        let nsplit = scalars.get(6).copied().unwrap_or(1).max(1) as u32;
        let nwarp = ((hd / 32) * 4).max(1) as u64;
        // 池页 staging（e4m3 1B）+ merge 区 + **self 的 bf16 直存区**（K/V 各 t·hd）
        let smem = 2 * page as u64 * hd as u64
            + nwarp * (hd as u64 + 2) * 4
            + 2 * 2 * t as u64 * hd as u64;
        assert!(
            hq > 0 && hkv > 0 && hq.is_multiple_of(hkv),
            "naive_nc_split_fp8kv 几何非法"
        );
        KernelPick {
            name: "owl_naive_attn_nc_split_fp8kv_bf16",
            shape: Shape {
                grid: (t, hkv, nsplit),
                block: (hd * 4, 1, 1),
                smem: smem as u32,
            },
        }
    }

    /// **NC attention context split-K 段二**：每 `(t,hq)` 一个 CTA，
    /// block = hd，合并 nsplit 份 (m,l,acc)。
    pub fn naive_nc_merge(scalars: &[i64]) -> KernelPick {
        let nsplit = scalars.first().copied().unwrap_or(1).max(1) as u32;
        let slots = scalars.get(1).copied().unwrap_or(1).max(1) as u32;
        let hq = scalars.get(2).copied().unwrap_or(1).max(1) as u32;
        let hd = scalars.get(3).copied().unwrap_or(128).max(1) as u32;
        let _ = nsplit;
        KernelPick {
            name: "owl_naive_attn_nc_merge_bf16",
            shape: Shape {
                grid: (slots * hq, 1, 1),
                block: (hd, 1, 1),
                smem: 0,
            },
        }
    }

    /// XQA verify 注意力(foreign 家族臂;host 函数发射,workspace 在 runtime)
    pub fn xqa_verify() -> KernelPick {
        KernelPick::of::<crate::ops::xqa::XqaVerify>(FOREIGN)
    }

    /// XQA 裸 decode 注意力(q=1;foreign 家族臂;第二份实例化 `M_TILESIZE=16`)
    pub fn xqa_decode() -> KernelPick {
        KernelPick::of::<crate::ops::xqa::XqaDecode>(FOREIGN)
    }
    /// XQA prefill 臂(与 verify 同资产;几何 = 单块,住 server emit)
    pub fn xqa_prefill() -> KernelPick {
        KernelPick::of::<crate::ops::xqa::XqaPrefill>(FOREIGN)
    }

    /// FlashInfer paged prefill(foreign 家族臂;plan 缓存 + run 在家族 runtime)
    ///
    /// **40/50 系走原生 FP8 MMA**(e4m3 Q×KV);其他代际仍走旧 dequant 臂。
    /// 这是选核唯一出口 —— 家族 runtime 不再自行按编译 feature 猜。
    pub fn fi_prefill(env: &OpEnv, fp8kv: bool) -> KernelPick {
        let native_fp8 = fp8kv && matches!(env.hw.arch, crate::Arch::Sm89 | crate::Arch::Sm120);
        KernelPick {
            name: if native_fp8 {
                crate::family::flashinfer::PREFILL_FI_FP8MMA
            } else if fp8kv {
                crate::family::flashinfer::PREFILL_FI_FP8KV
            } else {
                crate::family::flashinfer::PREFILL_FI
            },
            shape: FOREIGN,
        }
    }

    /// norm_rope 融合:qk-norm(×(1+w)^{w_off})+ rotate-half partial rope
    /// (narrow+norm+rope 三发合一;strided 读 q_raw 的 per-head 半段)。
    /// grid (tokens, heads, 1);block (hd,1,1);smem = hd·4B(行内归约)。
    /// aux = [tokens, heads, hd];w_off/eps/stride/half 走核参数槽(层语义)。
    /// BF16 臂(E5-DF3 同日十四):x/w/out bf16,cos/sin 表 f16 共享。
    pub fn norm_rope(dt: DType, tokens: usize, heads: usize, hd: usize) -> KernelPick {
        let name = match dt {
            DType::F16 => "owl_norm_rope_f16",
            DType::BF16 => "owl_norm_rope_bf16",
            other => panic!("owl_norm_rope 无 {other:?} 变体"),
        };
        KernelPick {
            name,
            shape: Shape {
                grid: (tokens as u32, heads as u32, 1),
                block: (hd as u32, 1, 1),
                smem: (hd * 4) as u32,
            },
        }
    }

    /// INT8 Q:norm+rope 后直接量化;grid (tokens,hq),block hd,smem hd*4。
    pub fn norm_rope_q_int8(tokens: usize, hq: usize, hd: usize) -> KernelPick {
        KernelPick::of::<crate::ops::attn::NormRopeQInt8F16>(Shape {
            grid: (tokens as u32, hq as u32, 1),
            block: (hd as u32, 1, 1),
            smem: (hd * 4) as u32,
        })
    }

    /// INT8 K:norm+rope 后直接写 paged K 池;grid (tokens,hkv),block hd。
    pub fn norm_rope_k_int8(tokens: usize, hkv: usize, hd: usize) -> KernelPick {
        KernelPick::of::<crate::ops::attn::NormRopeKInt8WriteF16>(Shape {
            grid: (tokens as u32, hkv as u32, 1),
            block: (hd as u32, 1, 1),
            smem: (hd * 4) as u32,
        })
    }

    /// qkv norm+rope+KV 插入(Wave-2 头号;minimax_m3 (token,head-slot)
    /// 结构 port,适配 gated 布局与 classic cache 寻址):
    /// q 头 → q_out(norm+rope);k 头 → norm+rope → key_cache 散写;
    /// 同块捎带 v → value_cache。替 norm_rope×2 + K0 三发。
    /// grid (T, Hq+Hkv, 1);block (hd,1,1);smem = hd·4B。
    /// aux = [tokens, hq, hkv, hd, half];page/hkv/half 为核运行参数(寻址)。
    pub fn qkv_norm_rope_insert(
        dt: DType,
        tokens: usize,
        hq: usize,
        hkv: usize,
        hd: usize,
        _half: usize,
    ) -> KernelPick {
        assert!(
            matches!(dt, DType::F16),
            "owl_qknorm_rope_kv_insert 仅有 f16 变体"
        );
        KernelPick::of::<crate::ops::fused::QknormRopeKvInsertF16>(Shape {
            grid: (tokens as u32, (hq + hkv) as u32, 1),
            block: (hd as u32, 1, 1),
            smem: (hd * 4) as u32,
        })
    }

    /// kNHD 变体(统一契约 P1):q 出/w 写面与 classic 版逐式一致
    pub fn qkv_norm_rope_insert_knhd(
        dt: DType,
        tokens: usize,
        hq: usize,
        hkv: usize,
        hd: usize,
        _half: usize,
    ) -> KernelPick {
        assert!(
            matches!(dt, DType::F16),
            "owl_qknorm_rope_kv_insert_knhd 仅有 f16 变体"
        );
        KernelPick::of::<crate::ops::fused::QknormRopeKvInsertF16Knhd>(Shape {
            grid: (tokens as u32, (hq + hkv) as u32, 1),
            block: (hd as u32, 1, 1),
            smem: (hd * 4) as u32,
        })
    }

    pub fn qkv_norm_rope_insert_fp8kv_knhd(
        tokens: usize,
        hq: usize,
        hkv: usize,
        hd: usize,
        _half: usize,
    ) -> KernelPick {
        KernelPick::of::<crate::ops::fused::QknormRopeKvInsertF16Fp8Knhd>(Shape {
            grid: (tokens as u32, (hq + hkv) as u32, 1),
            block: (hd as u32, 1, 1),
            smem: (hd * 4) as u32,
        })
    }

    /// Spark-X2.6：无 qk-norm 的 rope + KV 插池（q_raw 紧凑 [T,Hq·hd]）。
    pub fn rope_kv_insert_knhd(
        dt: DType,
        tokens: usize,
        hq: usize,
        hkv: usize,
        hd: usize,
        _half: usize,
    ) -> KernelPick {
        assert!(
            matches!(dt, DType::F16),
            "owl_rope_kv_insert_knhd 仅有 f16 变体"
        );
        KernelPick::of::<crate::ops::fused::RopeKvInsertF16Knhd>(Shape {
            grid: (tokens as u32, (hq + hkv) as u32, 1),
            block: (hd as u32, 1, 1),
            smem: 0,
        })
    }

    /// B6.3:fp8 e4m3 主池变体(几何逐字同 f16;cache 形参 u8 寻址)
    pub fn qkv_norm_rope_insert_fp8kv(
        tokens: usize,
        hq: usize,
        hkv: usize,
        hd: usize,
        _half: usize,
    ) -> KernelPick {
        KernelPick::of::<crate::ops::fused::QknormRopeKvInsertF16Fp8>(Shape {
            grid: (tokens as u32, (hq + hkv) as u32, 1),
            block: (hd as u32, 1, 1),
            smem: (hd * 4) as u32,
        })
    }

    /// kNHD 变体(kv布局统一契约 P1):K/V 同构 [nb,page,hkv,hd],x 形参占位不参与寻址
    pub fn k0_write_knhd(dt: DType, tokens: usize) -> KernelPick {
        KernelPick {
            name: match dt {
                DType::F16 => "vllm_reshape_and_cache_f16_knhd",
                DType::BF16 => "vllm_reshape_and_cache_bf16_knhd",
                other => unimplemented!("k0_write_knhd 无 {other:?} 变体"),
            },
            shape: Shape {
                grid: (tokens as u32, 1, 1),
                block: (256, 1, 1),
                smem: 0,
            },
        }
    }

    pub fn k0_write_fp8_knhd(tokens: usize) -> KernelPick {
        KernelPick::of::<crate::ops::attn::K0WriteFp8Knhd>(Shape {
            grid: (tokens as u32, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// K-only int8 writer:一个 warp 一个 (token, kv_head),4 warps/block。
    pub fn k0_write_int8_k_only(tokens: usize, hkv: usize) -> KernelPick {
        let warps = tokens.saturating_mul(hkv);
        KernelPick::of::<crate::ops::attn::K0WriteInt8KOnlyKnhd>(Shape {
            grid: (warps.div_ceil(4) as u32, 1, 1),
            block: (128, 1, 1),
            smem: 0,
        })
    }

    /// Q per-(token,q_head) int8 量化(rows = T*Hq,D=256)。
    pub fn quant_int8_qk(rows: usize) -> KernelPick {
        KernelPick::of::<crate::ops::attn::QuantInt8QkF16>(Shape {
            grid: (rows.div_ceil(8) as u32, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// prefill 整页 V scale + pack;grid = (ceil(T/page), Hkv, 4)。
    pub fn v_pack_int8_prefill(tokens: usize, hkv: usize, page: usize) -> KernelPick {
        let pages = tokens.div_ceil(page.max(1));
        KernelPick::of::<crate::ops::attn::VPackInt8Prefill>(Shape {
            grid: (pages as u32, hkv as u32, 4),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// decode/verify 追加 V;grid = (T, Hkv, 1),block = 32。
    ///
    /// token-major 布局下每个 (token, kv_head) 是独立目标，无 b16 RMW；
    /// z=4 / block=64 是旧打包路径的冗余维度（核只读 blockIdx.x/y、
    /// 且只用前 32 线程），2816 次 launch 时白付 4× block。
    pub fn v_append_int8_paged(tokens: usize, hkv: usize) -> KernelPick {
        KernelPick::of::<crate::ops::attn::VAppendInt8Paged>(Shape {
            grid: (tokens as u32, hkv as u32, 1),
            block: (32, 1, 1),
            smem: 0,
        })
    }

    /// int8 paged prefill:4 warp / Br=64 / Bc=32。
    pub fn int8_prefill_paged(tokens: usize, hq: usize) -> KernelPick {
        KernelPick::of::<crate::ops::attn::Int8PrefillPaged>(Shape {
            grid: (tokens.div_ceil(64) as u32, hq as u32, 1),
            block: (128, 1, 1),
            // Q 16K + K 8K + V(dim-major b16) 8K + P32 8K + Kscale 1K
            // + Vscale 128B + token-major V staging 8K
            smem: (16384 + 8192 + 8192 + 2048 + 1024 + 128 + 8192) as u32,
        })
    }

    /// int8 prefill split-KV:每个 q tile × head × KV 分片一个 CTA。
    /// Br=64 / 4 warp / smem 43.1KB + 255 regs ⇒ 2 CTA/SM(8 warps);两 CTA
    /// 相位独立可互相遮 barrier/stall,且 T=320 的波尾从 3 波降为 2 波。
    pub fn int8_prefill_split(tokens: usize, hq: usize, nparts: usize) -> KernelPick {
        KernelPick::of::<crate::ops::attn::Int8PrefillSplit>(Shape {
            grid: (tokens.div_ceil(64) as u32, hq as u32, nparts as u32),
            block: (128, 1, 1),
            smem: (16384 + 8192 + 8192 + 2048 + 1024 + 128 + 8192) as u32,
        })
    }

    pub fn int8_prefill_reduce(tokens: usize, hq: usize, nparts: usize) -> KernelPick {
        let _ = nparts;
        KernelPick::of::<crate::ops::attn::Int8PrefillReduce>(Shape {
            grid: ((tokens * hq) as u32, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    pub fn int8_prefill_paged_f16pv(tokens: usize, hq: usize) -> KernelPick {
        KernelPick::of::<crate::ops::attn::Int8PrefillPagedF16Pv>(Shape {
            grid: (tokens.div_ceil(64) as u32, hq as u32, 1),
            block: (128, 1, 1),
            // Q 16K + K 8K + V f16 16K + P f16 4K + Kscale 1K
            smem: (16384 + 8192 + 16384 + 4096 + 1024) as u32,
        })
    }

    /// int8 decode:一 block 一 (batch, q_head)。
    pub fn int8_decode_paged(batch: usize, hq: usize) -> KernelPick {
        KernelPick::of::<crate::ops::attn::Int8DecodePaged>(Shape {
            grid: (hq as u32, batch as u32, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// int8 decode split:每头 nparts 个 block 并行。
    pub fn int8_decode_split(batch: usize, hq: usize, nparts: usize) -> KernelPick {
        KernelPick::of::<crate::ops::attn::Int8DecodeSplit>(Shape {
            grid: (hq as u32, batch as u32, nparts as u32),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// int8 decode GQA+tensor-core split:每 kv_head nparts 个 block 并行。
    pub fn int8_decode_gqa_tc_split(batch: usize, hkv: usize, nparts: usize) -> KernelPick {
        KernelPick::of::<crate::ops::attn::Int8DecodeGqaTcSplit>(Shape {
            grid: (hkv as u32, batch as u32, nparts as u32),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// int8 decode PTH producer/consumer 臂:4 compute + 4 producer warps,
    /// 2-stage 64-token tile,1 CTA/SM;smem = 78944B(>48K,生产 launch 走 opt-in)。
    pub fn int8_decode_pth_pc_split(batch: usize, hkv: usize, nparts: usize) -> KernelPick {
        KernelPick::of::<crate::ops::attn::Int8DecodePthPcSplit>(Shape {
            grid: (hkv as u32, batch as u32, nparts as u32),
            block: (256, 1, 1),
            smem: 78944,
        })
    }

    /// int8 verify PTH 两行 pack:grid.y = ceil(B/2);其余几何同 PTH。
    pub fn int8_decode_pth2_pc_split(batch: usize, hkv: usize, nparts: usize) -> KernelPick {
        KernelPick::of::<crate::ops::attn::Int8DecodePth2PcSplit>(Shape {
            grid: (hkv as u32, batch.div_ceil(2) as u32, nparts as u32),
            block: (384, 1, 1),
            smem: 81344,
        })
    }

    /// int8 verify PTH 四行 pack:grid.y = ceil(B/4);K/V 四行共享一遍。
    pub fn int8_decode_pth4_pc_split(batch: usize, hkv: usize, nparts: usize) -> KernelPick {
        KernelPick::of::<crate::ops::attn::Int8DecodePth4PcSplit>(Shape {
            grid: (hkv as u32, batch.div_ceil(4) as u32, nparts as u32),
            block: (384, 1, 1),
            smem: 92544,
        })
    }

    /// int8 decode split 合并。
    pub fn int8_decode_reduce(batch: usize, hq: usize) -> KernelPick {
        KernelPick::of::<crate::ops::attn::Int8DecodeReduce>(Shape {
            grid: (hq as u32, batch as u32, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// paged prefill 的 Hw 占位(谓词用;env 之外不可得时)
    pub fn hw_placeholder() -> Hw {
        Hw {
            arch: crate::Arch::Sm86,
        }
    }
}

// ============================================================================
// §4.4 layernorm 融合族(C1;vLLM fused_add_rms_norm port)
// ============================================================================

pub mod ln {
    use super::{DType, KernelPick, Shape};

    /// fused_add_rmsnorm:residual 原地 += mixed;out = rmsnorm(residual)·w。
    /// grid (rows,1,1);block = [`ROW_REDUCE_BLOCK`](super::ROW_REDUCE_BLOCK);
    /// 动态 smem = [`row_reduce_smem`](super::row_reduce_smem)(每 warp 一槽)。
    /// aux = [rows, n]。**副作用律**:residual 块原地写(conv_upd 同款)。
    /// BF16 臂(E5-DF3 同日十四;DFlash2 草稿层残差流)。
    pub fn fused_add_rmsnorm(dt: DType, rows: usize, _n: usize) -> KernelPick {
        let name = match dt {
            DType::F16 => "owl_fused_add_rmsnorm_f16",
            DType::BF16 => "owl_fused_add_rmsnorm_bf16",
            other => panic!("owl_fused_add_rmsnorm 无 {other:?} 变体"),
        };
        KernelPick {
            name,
            shape: Shape {
                grid: (rows as u32, 1, 1),
                block: (super::ROW_REDUCE_BLOCK, 1, 1),
                smem: super::row_reduce_smem(super::ROW_REDUCE_BLOCK),
            },
        }
    }
}

// ============================================================================
// §4.5 MLP 门控族(C1)
// ============================================================================

pub mod mlp {
    use super::{DType, KernelPick, Shape};

    /// silu_and_mul:out = silu(g) ⊙ u(双输入单输出;f16 half2 向量化,
    /// bf16 标量)。aux = [n](g/u 同形 [·, n])。
    pub fn silu_and_mul_merged(dt: DType, rows: usize, inter: usize) -> KernelPick {
        let n = rows.saturating_mul(inter);
        KernelPick {
            name: match dt {
                DType::F16 => "owl_silu_and_mul_merged_f16",
                DType::BF16 => "owl_silu_and_mul_merged_bf16",
                other => panic!("owl_silu_and_mul_merged 无 {other:?} 变体(dt={dt:?})"),
            },
            shape: Shape {
                grid: (n.div_ceil(256) as u32, 1, 1),
                block: (256, 1, 1),
                smem: 0,
            },
        }
    }

    pub fn silu_and_mul(dt: DType, n: usize) -> KernelPick {
        let name = match dt {
            DType::F16 => "owl_silu_and_mul_f16",
            DType::BF16 => "owl_silu_and_mul_bf16",
            other => panic!("owl_silu_and_mul 无 {other:?} 变体(dt={dt:?})"),
        };
        KernelPick {
            name,
            shape: Shape {
                grid: if matches!(dt, DType::F16) {
                    (n.div_ceil(2).div_ceil(256) as u32, 1, 1)
                } else {
                    (n.div_ceil(256) as u32, 1, 1)
                },
                block: (256, 1, 1),
                smem: 0,
            },
        }
    }
}

// ============================================================================
// §4.6 视觉塔族(Qwen3.5-VL ViT;2026-10-15 vision-tower 立项)
// ============================================================================

pub mod vis {
    use super::{DType, KernelPick, Shape, SENTINEL_1D};

    /// `layernorm`:x [rows, n] / weight [n] / bias [n] → out [rows, n]。
    /// grid (rows,1,1);block 256;smem 256·4B(行内**两趟**归约:mean → var;
    /// 与 torch.nn.LayerNorm 同序,不做 E[x²]−mean²)。
    /// 标量槽序 = n(i32) / eps(f32)。
    /// 设计:docs/arch/vision-tower-设计与CPU对拍.md §1.2 #5。
    /// `add_layernorm`（残差加 + LN 融合；布局与 `layernorm` 同：grid=rows，
    /// block 256，smem = blockDim·4）
    pub fn add_layernorm(dt: DType, rows: usize) -> KernelPick {
        let name = match dt {
            DType::F16 => "owl_add_layernorm_f16",
            other => panic!("owl_add_layernorm 无 {other:?} 变体（只接 F16）"),
        };
        KernelPick {
            name,
            shape: Shape {
                grid: (rows as u32, 1, 1),
                block: (256, 1, 1),
                smem: (256 * 4) as u32,
            },
        }
    }

    pub fn layernorm(dt: DType, rows: usize) -> KernelPick {
        let name = match dt {
            DType::F32 => "owl_layernorm_f32",
            DType::F16 => "owl_layernorm_f16",
            DType::BF16 => "owl_layernorm_bf16",
            other => panic!("owl_layernorm 无 {other:?} 变体"),
        };
        KernelPick {
            name,
            shape: Shape {
                grid: (rows as u32, 1, 1),
                block: (256, 1, 1),
                smem: (256 * 4) as u32,
            },
        }
    }

    /// `gelu`:逐元素一元(tanh 近似 / 精确 erf 两变体;哨兵 1D)
    pub fn gelu(dt: DType, tanh: bool) -> KernelPick {
        let name = match (tanh, dt) {
            (true, DType::F32) => "owl_gelu_tanh_f32",
            (true, DType::F16) => "owl_gelu_tanh_f16",
            (true, DType::BF16) => "owl_gelu_tanh_bf16",
            (false, DType::F32) => "owl_gelu_erf_f32",
            (false, DType::F16) => "owl_gelu_erf_f16",
            (false, DType::BF16) => "owl_gelu_erf_bf16",
            (_, other) => panic!("owl_gelu 无 {other:?} 变体"),
        };
        KernelPick {
            name,
            shape: SENTINEL_1D,
        }
    }

    /// `bias_add`:x [rows, cols] + bias [cols]。grid (rows,1,1);block 256。
    pub fn bias_add(dt: DType, rows: usize) -> KernelPick {
        let name = match dt {
            DType::F32 => "owl_bias_add_f32",
            DType::F16 => "owl_bias_add_f16",
            DType::BF16 => "owl_bias_add_bf16",
            other => panic!("owl_bias_add 无 {other:?} 变体"),
        };
        KernelPick {
            name,
            shape: Shape {
                grid: (rows as u32, 1, 1),
                block: (256, 1, 1),
                smem: 0,
            },
        }
    }

    /// `pos_embed`:4-tap 重采样 [n, dim]。grid (n,1,1);block 256。
    pub fn pos_embed(dt: DType, rows: usize) -> KernelPick {
        let name = match dt {
            DType::F32 => "owl_pos_embed_bilinear_f32",
            DType::F16 => "owl_pos_embed_bilinear_f16",
            other => panic!("owl_pos_embed_bilinear 无 {other:?} 变体(F32/F16 两臂)"),
        };
        KernelPick {
            name,
            shape: Shape {
                grid: (rows as u32, 1, 1),
                block: (256, 1, 1),
                smem: 0,
            },
        }
    }

    /// `qkv_split_rope`:视觉塔 qkv 分段 + rope 融合（见 `cu/vis/vision_ops.cu`）。
    /// grid=(tokens,1,1);block 256;只接 F16（F32 CPU/对拍路径保持旧两段）。
    pub fn qkv_split_rope(dt: DType, tokens: usize) -> KernelPick {
        if dt != DType::F16 {
            panic!("owl_vis_qkv_split_rope 只有 F16 变体，得 {dt:?}");
        }
        KernelPick {
            name: "owl_vis_qkv_split_rope_f16",
            shape: Shape {
                grid: (tokens.max(1) as u32, 1, 1),
                block: (256, 1, 1),
                smem: 0,
            },
        }
    }

    /// `image_scatter`:VLM 图像 token 注入(out[t] = idx[t] ≥ 0 ? merged[idx[t]] : h[t])。
    /// grid (rows,1,1);block 256(rows 取 **h** 的行数)。
    pub fn image_scatter(dt: DType, rows: usize) -> KernelPick {
        let name = match dt {
            DType::F32 => "owl_image_scatter_f32",
            DType::F16 => "owl_image_scatter_f16",
            other => panic!("owl_image_scatter 无 {other:?} 变体(F32/F16 两臂)"),
        };
        KernelPick {
            name,
            shape: Shape {
                grid: (rows as u32, 1, 1),
                block: (256, 1, 1),
                smem: 0,
            },
        }
    }

    /// `attn_full`:非因果 varlen(视觉塔)。
    ///
    /// **三臂(按 dtype + head_dim 分流;单图/多图同一 varlen 核)**:
    /// - f16 + hd64 ⇒ **FlashInfer ragged 非因果 prefill**(单图/多图 varlen;
    ///   foreign 家族臂;grid/smem 由家族 runtime 自算 ⇒ `FOREIGN` 哨兵);
    /// - f16 + hd72 ⇒ **vLLM FA2 varlen**(单图/多图;kHeadDim=96);
    /// - 其余 ⇒ native(一 block **32 行** × 一头 = 8 warp × 4 行;
    ///   块内共享 smem K/V tile,每 warp 把同一 K/V 行复用于 4 个 q 行;
    ///   grid = (ceil(rows/32), heads),smem = 2·TILE(64)·head_dim·sizeof(T))。
    pub fn attn_full(
        dt: DType,
        rows: usize,
        heads: usize,
        head_dim: usize,
        _n_seq: i64,
    ) -> KernelPick {
        // FI ragged 适配器只实例化 hd=64 ⇒ 条件里必须带上(否则静默按 64 维算)。
        //
        // **`rows >= 64` 也是硬条件(2026-10-21 实测)**:FI 的**规划器**按
        // 形状自选 `cta_tile_q`,而适配器只实例化 {64,128,256} ⇒ 规划器给出
        // 更小的 tile(小图/少 patch)时 run 直接 `return -205`
        // (`[owl-fi][ragged run] 未实例化的 cta_tile_q=…`),错误从模型深处冒上来
        // 且信息量极低。小形状走 **native 臂**是等价且更省事的路
        // (一 block 32 行 × 一头,块内共享 smem tile)。
        // **vLLM 原版 FA2 varlen（2026-10-23）**：视觉塔统一走 FA2：
        // hd=64 -> hdim64；hd=72 -> hdim96（params.d=72，零填充在核内）；
        // 单图/多图都用 varlen cu_seqlens。FI ragged 暂留但不再被本分派选中。
        #[cfg(feature = "flashinfer")]
        if dt == DType::F16 && (head_dim == 64 || head_dim == 72) && rows >= 64 {
            return KernelPick::of::<crate::ops::flashinfer::Fa2VarlenF16>(super::FOREIGN);
        }
        let elem = match dt {
            DType::F32 => 4usize,
            DType::F16 => 2usize,
            other => panic!("owl_vis_attn_full 无 {other:?} 变体(F32/F16 两臂)"),
        };
        let name = match dt {
            DType::F32 => "owl_vis_attn_full_f32",
            DType::F16 => "owl_vis_attn_full_f16",
            _ => unreachable!("上面已拒"),
        };
        const TILE: usize = 64;
        // 与 `cu/vis/vision_ops.cu` 的 `WARPS(8) × RPW(4)` 同步:32 行/block。
        const ROWS_PER_BLOCK: usize = 32;
        let smem = (2 * TILE * head_dim.max(1) * elem) as u32;
        let row_blocks = rows.div_ceil(ROWS_PER_BLOCK).max(1) as u32;
        KernelPick {
            name,
            shape: Shape {
                grid: (row_blocks, heads.max(1) as u32, 1),
                block: (256, 1, 1),
                smem,
            },
        }
    }
}

// ============================================================================
// §4.2 共享逐元素/行核族(narrow/concat/rope/embed;dt 双变体)
// ============================================================================

pub mod elems {
    /// f16→f32 设备 cast(GDN chunked 编排配套;哨兵 1D;节点 dtype = F32 出)
    /// f16↔bf16 铸边界(哨兵 1D;to_bf16 = false → f16→bf16)
    pub fn cast_dir(to_f16: bool) -> KernelPick {
        KernelPick {
            name: if to_f16 {
                "owl_cast_bf16_f16"
            } else {
                "owl_cast_f16_bf16"
            },
            shape: SENTINEL_1D,
        }
    }

    /// **f16 → fp8 e4m3 量化铸**（视觉塔 fp8 档；`cu/elems/cast_fp8.cu`）
    pub fn cast_fp8() -> KernelPick {
        KernelPick::of::<crate::ops::elems::CastFp8F16>(SENTINEL_1D)
    }

    /// **bf16 → fp8 e4m3 量化铸**（装载期设备铸臂；BF16 权重源）
    pub fn cast_fp8_bf16() -> KernelPick {
        KernelPick::of::<crate::ops::elems::CastFp8Bf16>(SENTINEL_1D)
    }

    /// 逐元素乘常数(F16 / BF16;成对指数移位,见 `cu/elems/scale.cu`)
    pub fn scale(dt: DType) -> KernelPick {
        match dt {
            DType::F16 => KernelPick::of::<crate::ops::elems::ScaleF16>(SENTINEL_1D),
            DType::BF16 => KernelPick::of::<crate::ops::elems::ScaleBf16>(SENTINEL_1D),
            other => panic!("owl_scale 只有 f16/bf16 变体(dt={other:?})"),
        }
    }

    /// MoE shared-expert 收尾：`routed + shared·σ(f16(sg))`（四节点链合一）
    pub fn add_shared_gated(dt: DType) -> KernelPick {
        match dt {
            DType::F16 => KernelPick::of::<crate::ops::elems::AddSharedGatedF16>(SENTINEL_1D),
            other => panic!("owl_add_shared_gated 只有 f16 变体(dt={other:?})"),
        }
    }

    /// 逐元素 `silu(x * scale)`（scale 按 f16 落盘一次，逐位等价于
    /// `scale` 核后接 `silu` 核；HC 链专用）
    pub fn scale_silu(dt: DType) -> KernelPick {
        match dt {
            DType::F16 => KernelPick::of::<crate::ops::elems::ScaleSiluF16>(SENTINEL_1D),
            other => panic!("owl_scale_silu 只有 f16 变体(dt={other:?})"),
        }
    }

    pub fn cast_f16_f32(dt: DType) -> KernelPick {
        assert!(matches!(dt, DType::F32), "cast_f16_f32 出 f32,得 {dt:?}");
        KernelPick::of::<crate::ops::elems::CastF16F32>(SENTINEL_1D)
    }

    pub fn cast_f32_f16(dt: DType) -> KernelPick {
        assert!(matches!(dt, DType::F16), "cast_f32_f16 出 f16,得 {dt:?}");
        KernelPick::of::<crate::ops::elems::CastF32F16>(SENTINEL_1D)
    }

    use super::{DType, KernelPick, Shape, SENTINEL_1D};

    fn dt_name(base: &str, dt: DType) -> &'static str {
        match dt {
            DType::F16 => match base {
                "narrow" => "owl_narrow_strided_f16",
                "concat" => "owl_concat_rows_f16",
                "rope" => "owl_rope_half_partial_f16",
                "embed" => "owl_embed_f16",
                _ => unimplemented!(),
            },
            DType::F32 => match base {
                "narrow" => "owl_narrow_strided_f32",
                "concat" => "owl_concat_rows_f32",
                "rope" => "owl_rope_half_partial_f32",
                "embed" => "owl_embed_f32",
                _ => unimplemented!(),
            },
            _ => unimplemented!(),
        }
    }

    /// 跨步窄切视图(q/gate 切分等;哨兵 1D)
    pub fn narrow(dt: DType) -> KernelPick {
        KernelPick {
            name: dt_name("narrow", dt),
            shape: SENTINEL_1D,
        }
    }

    /// 刀3a'(2026-10-04):双权 GEMV 单发(b/a 投影;warp-per-row,
    /// half2 主路 + fp32 累加;decode m=1 专用)。grid (ceil(rows/4), m)
    /// × block 128(4 warp/块 = 4 行/块)。
    /// **AWQ 装载期反量化**（2026-12-19）：`packed u32[out,k/8] + scales f32[out,k/32]
    /// + zp u32[out/8,k/32] → f16[out,k]`。一个线程解一个 u32 词（8 元素）。
    pub fn awq_dequant_u4_g32_f16(rows: usize, k: usize) -> KernelPick {
        assert!(
            k.is_multiple_of(32),
            "awq_dequant: k 必须是 32 的倍数（g32），得 {k}"
        );
        let words = (rows * (k / 8)) as u64;
        KernelPick::of::<crate::ops::elems::AwqDequantU4G32F16>(Shape {
            grid: (words.div_ceil(256) as u32, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    pub fn gemv_dual(
        dt: DType,
        rows_b: usize,
        rows_a: usize,
        _cols: usize,
        tokens: usize,
    ) -> KernelPick {
        assert!(matches!(dt, DType::F16), "gemv_dual 仅有 f16 变体");
        let rows = (rows_b + rows_a) as u32;
        KernelPick::of::<crate::ops::elems::GemvDualF16>(Shape {
            grid: (rows.div_ceil(4), tokens as u32, 1),
            block: (128, 1, 1),
            smem: 0,
        })
    }

    /// **gemv_i8w:int8 权重 × f16 激活的 GEMV**(m=1 decode;P1.5-a)。
    ///
    /// 一 warp 一行、**8 warp/块**(块内共用一份 x 行缓存,`smem = cols·2 B`);
    /// 每 lane 一次读 16 B(16 个 int8)⇒ 要求 `cols % 16 == 0`。
    /// **bf16 激活**变体(生产 lm_head 用;几何与 f16 版逐字相同)
    ///
    /// `tokens > 1` 走多 token 快路(2026-10-22):权重只读一遍,一次算
    /// 7/8 个 spec 行;`tokens == 1` 保持上面的线性核(prefill 末行)。
    pub fn gemv_i8w_bf16(rows: usize, cols: usize, tokens: usize) -> KernelPick {
        assert!(
            cols.is_multiple_of(16),
            "gemv_i8w 要求 cols % 16 == 0(每 lane 16 B 对齐),得 {cols}"
        );
        assert!(tokens > 0, "gemv_i8w 的 tokens 必须 > 0");
        if gemv_i8w_mt_eligible(rows, tokens) {
            return if tokens == GEMV_I8W_MT7_TOK_TILE {
                gemv_i8w_mt7_bf16(rows, cols, tokens)
            } else {
                gemv_i8w_mt_bf16(rows, cols, tokens)
            };
        }
        KernelPick::of::<crate::ops::elems::GemvI8wBf16>(Shape {
            grid: (rows.div_ceil(8) as u32, 1, 1),
            block: (256, 1, 1),
            smem: (cols * 2) as u32,
        })
    }

    pub fn gemv_i8w(rows: usize, cols: usize, tokens: usize) -> KernelPick {
        assert!(
            cols.is_multiple_of(16),
            "gemv_i8w 要求 cols % 16 == 0(每 lane 16 B 对齐),得 {cols}"
        );
        assert!(tokens > 0, "gemv_i8w 的 tokens 必须 > 0");
        // **k 切分档整族已删**（2026-12-14）：`.cu` 里从来没有
        // `owl_gemv_i8w_split_w*_nt*` 这 8 个入口（spec 是 phantom ⇒ 真机发射
        // 必失败）。判据 = `cu/**` 全仓 0 命中。
        if gemv_i8w_mt_eligible(rows, tokens) {
            return if tokens == GEMV_I8W_MT7_TOK_TILE {
                gemv_i8w_mt7(rows, cols, tokens)
            } else {
                gemv_i8w_mt(rows, cols, tokens)
            };
        }
        KernelPick::of::<crate::ops::elems::GemvI8wF16>(Shape {
            grid: (rows.div_ceil(8) as u32, 1, 1),
            block: (256, 1, 1),
            smem: (cols * 2) as u32,
        })
    }

    /// **本次 int8 GEMV 是否带 `tokens` 槽**(模型侧唯一判据 —— 不许再另立规则)。
    ///
    /// m=1 也要带:split 档的签名统一有 `tokens`(`grid.y` 按 token tile 分)。
    /// 三者必须同步 = `gemv_i8w{,_bf16}` 的选核 + 本谓词 + `.cu` 签名。
    pub fn gemv_i8w_needs_tokens(rows: usize, _cols: usize, tokens: usize) -> bool {
        gemv_i8w_mt_eligible(rows, tokens)
    }

    /// 多 token int8 GEMV 的 cu 侧几何镜像(改 `.cu` 头注常量必须同步)。
    const GEMV_I8W_MT_TOK_TILE: usize = 8;
    /// DFlash2 propose 固定 7 行:专用实例少算 1 行。
    const GEMV_I8W_MT7_TOK_TILE: usize = 7;
    const GEMV_I8W_MT_ROWS_PER_WARP: usize = 4;
    const GEMV_I8W_MT_WARPS: usize = 8;
    const GEMV_I8W_MT_K_TILE: usize = 512;
    const GEMV_I8W_MT_XSTRIDE: usize = GEMV_I8W_MT_K_TILE + 32;

    /// 多 token 快路是否可用(行数必须被 32 行/块整除;否则回退 m=1 核,
    /// 由 m=1 核按 token 逐发——慢但正确)。模型侧也用它决定是否传 tokens。
    pub fn gemv_i8w_mt_eligible(rows: usize, tokens: usize) -> bool {
        tokens > 1 && rows.is_multiple_of(GEMV_I8W_MT_WARPS * GEMV_I8W_MT_ROWS_PER_WARP)
    }

    fn gemv_i8w_mt_shape(rows: usize, _cols: usize, tokens: usize, tok_tile: usize) -> Shape {
        // _cols 只决定 cu 侧 kt,不改变 CTA 几何。
        Shape {
            grid: (
                rows.div_ceil(GEMV_I8W_MT_WARPS * GEMV_I8W_MT_ROWS_PER_WARP) as u32,
                tokens.div_ceil(tok_tile) as u32,
                1,
            ),
            block: (256, 1, 1),
            // 核固定装 tok_tile 行(nt<tok_tile 补 0)⇒ smem 必须按 tok_tile 算;
            // 按 nt 算会让最后一行写穿动态 shared(tokens=7 capture 炸过)。
            smem: (tok_tile * GEMV_I8W_MT_XSTRIDE * 4) as u32,
        }
    }

    fn gemv_i8w_mt_bf16(rows: usize, cols: usize, tokens: usize) -> KernelPick {
        KernelPick::of::<crate::ops::elems::GemvI8wMtBf16>(gemv_i8w_mt_shape(
            rows,
            cols,
            tokens,
            GEMV_I8W_MT_TOK_TILE,
        ))
    }

    fn gemv_i8w_mt(rows: usize, cols: usize, tokens: usize) -> KernelPick {
        KernelPick::of::<crate::ops::elems::GemvI8wMtF16>(gemv_i8w_mt_shape(
            rows,
            cols,
            tokens,
            GEMV_I8W_MT_TOK_TILE,
        ))
    }

    fn gemv_i8w_mt7_bf16(rows: usize, cols: usize, tokens: usize) -> KernelPick {
        KernelPick::of::<crate::ops::elems::GemvI8wMt7Bf16>(gemv_i8w_mt_shape(
            rows,
            cols,
            tokens,
            GEMV_I8W_MT7_TOK_TILE,
        ))
    }

    fn gemv_i8w_mt7(rows: usize, cols: usize, tokens: usize) -> KernelPick {
        KernelPick::of::<crate::ops::elems::GemvI8wMt7F16>(gemv_i8w_mt_shape(
            rows,
            cols,
            tokens,
            GEMV_I8W_MT7_TOK_TILE,
        ))
    }

    // ---- W8A8 head（2026-10-22）----
    const GEMV_I8W_A8_K_TILE: usize = 512;
    // K_TILE/4 个 group + K_TILE/16 的 swizzle 余量 + 1
    const GEMV_I8W_A8_XSTRIDE: usize = GEMV_I8W_A8_K_TILE / 4 + GEMV_I8W_A8_K_TILE / 16 + 1;

    pub fn quant_i8_act_scale_f16(rows: usize, _cols: usize) -> KernelPick {
        KernelPick::of::<crate::ops::elems::QuantI8ActScaleF16>(Shape {
            grid: (rows.max(1) as u32, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    pub fn quant_i8_act_scale_bf16(rows: usize, _cols: usize) -> KernelPick {
        KernelPick::of::<crate::ops::elems::QuantI8ActScaleBf16>(Shape {
            grid: (rows.max(1) as u32, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// **视觉塔 int8 反量化尾巴**:`grid=(ceil(ceil(rows/4)/256), 8)`,
    /// block 256;`blockIdx.y` 在 8 路间摊 tokens(核内 stride 循环)。
    pub fn i8_gemm_deq_f16(tokens: usize, rows: usize) -> KernelPick {
        // 一线程一元素:`grid = ceil(tokens*rows / 256)`
        let total = tokens.saturating_mul(rows).max(1);
        KernelPick::of::<crate::ops::elems::I8GemmDeqF16>(Shape {
            grid: (total.div_ceil(256).max(1) as u32, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    pub fn quant_i8_act_q_f16(rows: usize, _cols: usize) -> KernelPick {
        KernelPick::of::<crate::ops::elems::QuantI8ActQF16>(Shape {
            grid: (rows.max(1) as u32, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    pub fn quant_i8_act_q_bf16(rows: usize, _cols: usize) -> KernelPick {
        KernelPick::of::<crate::ops::elems::QuantI8ActQBf16>(Shape {
            grid: (rows.max(1) as u32, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    fn gemv_i8w_a8_mt_shape(rows: usize, tokens: usize, tok_tile: usize) -> Shape {
        Shape {
            grid: (
                rows.div_ceil(GEMV_I8W_MT_WARPS * GEMV_I8W_MT_ROWS_PER_WARP) as u32,
                tokens.div_ceil(tok_tile) as u32,
                1,
            ),
            block: (256, 1, 1),
            smem: (tok_tile * GEMV_I8W_A8_XSTRIDE * 4) as u32,
        }
    }

    pub fn gemv_i8w_a8_f16(rows: usize, cols: usize, tokens: usize) -> KernelPick {
        assert!(
            cols.is_multiple_of(16),
            "gemv_i8w_a8 要求 cols % 16 == 0,得 {cols}"
        );
        assert!(tokens > 1, "W8A8 只接 tokens>1(spec 头)");
        assert!(
            gemv_i8w_mt_eligible(rows, tokens),
            "W8A8 只接 rows % 32 == 0 的 spec 头"
        );
        if tokens == GEMV_I8W_MT7_TOK_TILE {
            KernelPick::of::<crate::ops::elems::GemvI8wA8Mt7F16>(gemv_i8w_a8_mt_shape(
                rows,
                tokens,
                GEMV_I8W_MT7_TOK_TILE,
            ))
        } else {
            KernelPick::of::<crate::ops::elems::GemvI8wA8MtF16>(gemv_i8w_a8_mt_shape(
                rows,
                tokens,
                GEMV_I8W_MT_TOK_TILE,
            ))
        }
    }

    pub fn gemv_i8w_a8_bf16(rows: usize, cols: usize, tokens: usize) -> KernelPick {
        assert!(
            cols.is_multiple_of(16),
            "gemv_i8w_a8 要求 cols % 16 == 0,得 {cols}"
        );
        assert!(tokens > 1, "W8A8 只接 tokens>1(spec 头)");
        assert!(
            gemv_i8w_mt_eligible(rows, tokens),
            "W8A8 只接 rows % 32 == 0 的 spec 头"
        );
        if tokens == GEMV_I8W_MT7_TOK_TILE {
            KernelPick::of::<crate::ops::elems::GemvI8wA8Mt7Bf16>(gemv_i8w_a8_mt_shape(
                rows,
                tokens,
                GEMV_I8W_MT7_TOK_TILE,
            ))
        } else {
            KernelPick::of::<crate::ops::elems::GemvI8wA8MtBf16>(gemv_i8w_a8_mt_shape(
                rows,
                tokens,
                GEMV_I8W_MT_TOK_TILE,
            ))
        }
    }

    // ---- W8A8 int8 Tensor Core（2026-10-22）----
    /// `mma.m16n8k32.s8s8s32`：一个 CTA 覆盖 64 个权重行，B 先经
    /// shared 暂存（16B/row 连续），8 warp 各取 8 行。
    ///
    /// `smem` = A(16×528) + B(64×528) + out(8×64×2) = **43264 B**；
    /// 43KB < 48KB 默认顶，且 2 block/SM（86KB）仍可驻留。
    const GEMM_I8W_A8_TC_ROWS_PER_BLOCK: usize = 64;

    /// TC 头快路是否可用：int8 IMMA 要求 K 32 对齐；M=16 只接 2..=8 token。
    pub fn gemm_i8w_a8_tc_eligible(_rows: usize, cols: usize, tokens: usize) -> bool {
        cols.is_multiple_of(32) && (2..=8).contains(&tokens)
    }

    pub fn gemm_i8w_a8_tc_f16(rows: usize, cols: usize, tokens: usize) -> KernelPick {
        assert!(
            gemm_i8w_a8_tc_eligible(rows, cols, tokens),
            "W8A8 TC 要求 cols % 32 == 0 且 2 <= tokens <= 8（得 cols={cols}, tokens={tokens}）"
        );
        KernelPick::of::<crate::ops::elems::GemmI8wA8TcF16>(Shape {
            grid: (rows.div_ceil(GEMM_I8W_A8_TC_ROWS_PER_BLOCK) as u32, 1, 1),
            block: (256, 1, 1),
            // 核内是 **static shared**(A/B/out 共 43264 B < 48KB 默认顶);
            // 这里不能再报一次 dynamic smem,否则 static+dynamic 双算会越界。
            smem: 0,
        })
    }

    pub fn gemm_i8w_a8_tc_bf16(rows: usize, cols: usize, tokens: usize) -> KernelPick {
        assert!(
            gemm_i8w_a8_tc_eligible(rows, cols, tokens),
            "W8A8 TC 要求 cols % 32 == 0 且 2 <= tokens <= 8（得 cols={cols}, tokens={tokens}）"
        );
        KernelPick::of::<crate::ops::elems::GemmI8wA8TcBf16>(Shape {
            grid: (rows.div_ceil(GEMM_I8W_A8_TC_ROWS_PER_BLOCK) as u32, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    // ---- W8A16 f16/bf16 Tensor Core（2026-10-22 深夜）----
    /// 权重 HBM 读 int8;B shared 仍 int8;MMA fragment 在寄存器里
    /// `int8 → half/bf16`。M=16(7/8 token 补零),N=8 行/warp,CTA 64 行,
    /// K_TILE=128 + 双缓冲 cp.async。
    ///
    /// 静态 shared = A(2×16×136×2) + B(2×64×144) + out(16×64×2) ≈ 29 KB
    /// ⇒ 3 block/SM;`smem=0`(核内 static,不能再报 dynamic)。
    const GEMM_I8W_A16_TC_ROWS_PER_BLOCK: usize = 64;

    pub fn gemm_i8w_a16_tc_eligible(_rows: usize, cols: usize, tokens: usize) -> bool {
        // **2..=16**:MMA 是 m16n8k16,M 的 16 行全在累加器里(核已落 row 8..15)。
        // 上限原来是 8(旧核只落 row 0..7)⇒ 批 verify 的 T=16 掉到 GEMV 多头臂
        // (6.0ms/发 vs 本核 1.5ms),把双流合批的收益全吃掉(2026-11-27 CUPTI 定谳)。
        cols.is_multiple_of(16) && (2..=16).contains(&tokens)
    }

    pub fn gemm_i8w_a16_tc_f16(rows: usize, cols: usize, tokens: usize) -> KernelPick {
        assert!(
            gemm_i8w_a16_tc_eligible(rows, cols, tokens),
            "W8A16 TC 要求 cols % 16 == 0 且 2 <= tokens <= 16（得 cols={cols}, tokens={tokens}）"
        );
        KernelPick::of::<crate::ops::elems::GemmI8wA16TcF16>(Shape {
            grid: (rows.div_ceil(GEMM_I8W_A16_TC_ROWS_PER_BLOCK) as u32, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// **小 N 并行档**：8-warp 版每 CTA 64 行 ⇒ rows=512 只有 8 个 CTA，
    /// 4080 的 76 SM 大半空转。本档 4 warp/CTA（32 行），同算术、同 K 序，
    /// 输出逐位一致；只用于 rows ≤ 2048 的 decode/verify。
    pub fn gemm_i8w_a16_tc32_eligible(rows: usize, cols: usize, tokens: usize) -> bool {
        rows <= 2048 && cols.is_multiple_of(16) && (2..=16).contains(&tokens)
    }

    pub fn gemm_i8w_a16_tc32_f16(rows: usize, cols: usize, tokens: usize) -> KernelPick {
        assert!(
            gemm_i8w_a16_tc32_eligible(rows, cols, tokens),
            "W8A16 TC32 要求 rows <= 2048、cols % 16 == 0 且 2 <= tokens <= 16（得 rows={rows}, cols={cols}, tokens={tokens}）"
        );
        KernelPick::of::<crate::ops::elems::GemmI8wA16Tc32F16>(Shape {
            grid: (rows.div_ceil(32) as u32, 1, 1),
            block: (128, 1, 1),
            smem: 0,
        })
    }

    pub fn gemm_i8w_a16_tc_bf16(rows: usize, cols: usize, tokens: usize) -> KernelPick {
        assert!(
            gemm_i8w_a16_tc_eligible(rows, cols, tokens),
            "W8A16 TC 要求 cols % 16 == 0 且 2 <= tokens <= 16（得 cols={cols}, tokens={tokens}）"
        );
        KernelPick::of::<crate::ops::elems::GemmI8wA16TcBf16>(Shape {
            grid: (rows.div_ceil(GEMM_I8W_A16_TC_ROWS_PER_BLOCK) as u32, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    // ---- W8A16 M 分块（prefill 大 m）----
    /// 与上面**同算术**（int8 权重 → shared → 寄存器展开 → f16 MMA），
    /// 只把 M 从 16 扩到 **BM=64**：一个 CTA 吃 64 行 token，权重 tile 服务
    /// 这 64 行 ⇒ 权重读量从 `m/16` 遍降到 `m/64` 遍。
    ///
    /// 静态 shared：A 2×64×72×2 + B 2×64×80 + out 64×64×2 ≈ **36 KB**
    /// ⇒ 2 block/SM（sm86 静态顶 48KB）。`smem=0`（核内 static）。
    const GEMM_I8W_A16_TC_MT_BM: usize = 64;
    /// N 方向/CTA（**128**：每 warp 2 个 n8 段，A fragment 复用 2×）。
    /// 基线 64 时单算子台 61 TFLOPS（峰值 30%，非带宽墙）⇒ 瓶颈是 A 的
    /// shared 读，与 MMA 速率不匹配。
    const GEMM_I8W_A16_TC_MT_BN: usize = 128;

    /// MT 档入口：`cols % 16 == 0` 且 `tokens >= 2`。小 m 仍走单块版
    /// （M=16 那版补零浪费更小、occupancy 更高），模型侧按 `tokens` 分流。
    pub fn gemm_i8w_a16_tc_mt_eligible(_rows: usize, cols: usize, tokens: usize) -> bool {
        cols.is_multiple_of(16) && tokens >= 2
    }

    pub fn gemm_i8w_a16_tc_mt_f16(rows: usize, cols: usize, tokens: usize) -> KernelPick {
        assert!(
            gemm_i8w_a16_tc_mt_eligible(rows, cols, tokens),
            "W8A16 MT 要求 cols % 16 == 0 且 tokens >= 2（得 cols={cols}, tokens={tokens}）"
        );
        KernelPick::of::<crate::ops::elems::GemmI8wA16TcMtF16>(Shape {
            grid: (
                rows.div_ceil(GEMM_I8W_A16_TC_MT_BN) as u32,
                tokens.div_ceil(GEMM_I8W_A16_TC_MT_BM) as u32,
                1,
            ),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    pub fn gemm_i8w_a16_tc_mt_bf16(rows: usize, cols: usize, tokens: usize) -> KernelPick {
        assert!(
            gemm_i8w_a16_tc_mt_eligible(rows, cols, tokens),
            "W8A16 MT 要求 cols % 16 == 0 且 tokens >= 2（得 cols={cols}, tokens={tokens}）"
        );
        KernelPick::of::<crate::ops::elems::GemmI8wA16TcMtBf16>(Shape {
            grid: (
                rows.div_ceil(GEMM_I8W_A16_TC_MT_BN) as u32,
                tokens.div_ceil(GEMM_I8W_A16_TC_MT_BM) as u32,
                1,
            ),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    // ---- FP8(e4m3) 块缩放 W8A16（Qwen4 expert；2026-12-04）----
    /// 与 MT 档同分块（BM=64 / BN=128 / BK=64），区别只在权重：
    /// e4m3 位模式 + **128×128 块缩放**（`weight_scale_inv`），不是 int8
    /// + per-row。sm86 无 fp8 MMA ⇒ 块内反量化到 f16 后走 f16 Tensor Core。
    ///
    /// 约束与核内同源：`cols % 128 == 0`（BK=64 必须整除 scale 块，否则一个
    /// k-tile 会跨两个 scale 块）、`tokens >= 1`。
    pub const F8W_SCALE_BLOCK: usize = 128;
    /// FP8 GEMV 每行的 K 分片数（= warp 数；**一行一个 CTA**，128 线程）。
    /// [1024,2048] m=1 ⇒ 1024 CTA ≈ 8 CTA/SM（32 warp 在飞）——这是本核
    /// 从 ~180 GB/s 提到带宽附近的关键；见 `.cu` 头注的三种形态实测。
    pub const OWL_F8G_WARPS: usize = 4;

    pub fn gemm_f8w_a16_tc_mt_eligible(_rows: usize, cols: usize, tokens: usize) -> bool {
        cols.is_multiple_of(F8W_SCALE_BLOCK) && tokens >= 1
    }

    fn f8w_mt_pick<T: crate::spec::KernelSpec>(
        rows: usize,
        cols: usize,
        tokens: usize,
        who: &str,
    ) -> KernelPick {
        assert!(
            gemm_f8w_a16_tc_mt_eligible(rows, cols, tokens),
            "{who} 要求 cols % {F8W_SCALE_BLOCK} == 0 且 tokens >= 1（得 cols={cols}, tokens={tokens}）"
        );
        KernelPick::of::<T>(Shape {
            grid: (
                rows.div_ceil(GEMM_I8W_A16_TC_MT_BN) as u32,
                tokens.div_ceil(GEMM_I8W_A16_TC_MT_BM) as u32,
                1,
            ),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// **FP8 小 m 多 token**：4 warp/CTA 各管 1 行（grid=rows/4），权重只读一次，
    /// x 按 K=512 分块进 shared；2<=tokens<=8（m=1 仍用 gemv 单 token 专用形状）。
    pub fn gemv_f8w_f16_multi(rows: usize, cols: usize, tokens: usize) -> KernelPick {
        assert!(
            cols.is_multiple_of(F8W_SCALE_BLOCK),
            "FP8 GEMV-multi 要求 cols % {F8W_SCALE_BLOCK} == 0（得 {cols}）"
        );
        assert!(
            rows > 0 && (2..=8).contains(&tokens),
            "FP8 GEMV-multi 要求 rows>0, tokens∈2..=8（得 rows={rows}, tokens={tokens}）"
        );
        KernelPick::of::<crate::ops::elems::GemvF8wF16Multi>(Shape {
            grid: (rows.div_ceil(4) as u32, 1, 1),
            block: (128, 1, 1),
            smem: (tokens * 576 * 2) as u32,
        })
    }

    /// **decode 形态**：一 warp 一行、`rows/8` 个 CTA、x 行落 shared。
    /// 与 MT GEMM 同算术同约束（`cols % 128 == 0`），动态 shared = `cols×2 B`。
    pub fn gemv_f8w_f16(rows: usize, cols: usize, tokens: usize) -> KernelPick {
        assert!(
            cols.is_multiple_of(F8W_SCALE_BLOCK),
            "FP8 GEMV 要求 cols % {F8W_SCALE_BLOCK} == 0（得 {cols}）"
        );
        assert!(rows > 0 && tokens >= 1, "FP8 GEMV 要求 rows>0, tokens>=1");
        let qsplit = gemv_f8w_qsplit(cols);
        let rows_per_cta = OWL_F8G_WARPS / qsplit;
        KernelPick::of::<crate::ops::elems::GemvF8wF16>(Shape {
            grid: (rows.div_ceil(rows_per_cta) as u32, tokens as u32, 1),
            block: ((OWL_F8G_WARPS * 32) as u32, 1, 1),
            // pad 2/32（half2 成对读需要 4 B 对齐）
            smem: ((cols + 2 * (cols / 32) + 2) * 2) as u32,
        })
    }

    /// 同 `gemv_f8w_f16`，但 dense block-FP8 线性正规编码（dense Linear m=1 用）。
    pub fn gemv_f8w_lin_f16(rows: usize, cols: usize, tokens: usize) -> KernelPick {
        assert!(
            cols.is_multiple_of(F8W_SCALE_BLOCK),
            "FP8 GEMV 要求 cols % {F8W_SCALE_BLOCK} == 0（得 {cols}）"
        );
        assert!(rows > 0 && tokens >= 1, "FP8 GEMV 要求 rows>0, tokens>=1");
        let qsplit = gemv_f8w_qsplit(cols);
        let rows_per_cta = OWL_F8G_WARPS / qsplit;
        KernelPick::of::<crate::ops::elems::GemvF8wLinF16>(Shape {
            grid: (rows.div_ceil(rows_per_cta) as u32, tokens as u32, 1),
            block: ((OWL_F8G_WARPS * 32) as u32, 1, 1),
            smem: ((cols + 2 * (cols / 32) + 2) * 2) as u32,
        })
    }

    /// MoE grouped expert GEMM：`aux = [n, rows, cols, E]`（rows = 单 expert 行数）。
    /// `grid = (ceil(rows/128), E)`；空 expert 的 block 读一次 `off[]` 即退出。
    pub fn moe_expert_gemm_f8w_f16(
        n: usize,
        rows: usize,
        cols: usize,
        experts: usize,
    ) -> KernelPick {
        assert!(
            cols.is_multiple_of(F8W_SCALE_BLOCK),
            "MoE expert GEMM 要求 cols % {F8W_SCALE_BLOCK} == 0（得 {cols}）"
        );
        assert!(
            rows.is_multiple_of(F8W_SCALE_BLOCK),
            "MoE expert GEMM 要求 rows % {F8W_SCALE_BLOCK} == 0（得 {rows}）"
        );
        assert!(n >= 1 && experts >= 1, "MoE expert GEMM 要求 n>=1, E>=1");
        KernelPick::of::<crate::ops::elems::MoeExpertGemmF8wF16>(Shape {
            grid: (
                rows.div_ceil(GEMM_I8W_A16_TC_MT_BN) as u32,
                experts as u32,
                1,
            ),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// MoE grouped expert W4A16：`aux = [n, rows, cols, groups, E]`。
    /// `grid = (ceil(rows/128), E)`；B 侧 nibble + g32 scale/zp。
    pub fn moe_expert_gemm_w4a16_f16(
        n: usize,
        rows: usize,
        cols: usize,
        groups: usize,
        experts: usize,
    ) -> KernelPick {
        assert!(
            cols.is_multiple_of(2 * 32),
            "MoE W4A16 GEMM 要求 cols % 64 == 0（得 {cols}）"
        );
        assert!(
            groups == cols / 32,
            "MoE W4A16 GEMM: groups {groups} ≠ cols/32 = {}",
            cols / 32
        );
        assert!(
            rows.is_multiple_of(8),
            "MoE W4A16 GEMM 要求 rows % 8 == 0（zp 沿 out 打包；得 {rows}）"
        );
        assert!(n >= 1 && experts >= 1, "MoE W4A16 GEMM 要求 n>=1, E>=1");
        KernelPick::of::<crate::ops::elems::MoeExpertGemmW4a16F16>(Shape {
            grid: (
                rows.div_ceil(GEMM_I8W_A16_TC_MT_BN) as u32,
                experts as u32,
                1,
            ),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// **两波 W4A16 GEMM**（刀 B）：几何同 grouped GEMM，但 grid.y = 波内行数
    /// （`waves`），寻址走 bounds/slot_map。
    pub fn w4a16_map(shapes: &[Vec<usize>], waves: usize, rows: usize) -> KernelPick {
        assert!(waves >= 1 && rows >= 8, "w4a16_map: waves/rows 非法");
        let _ = shapes;
        KernelPick::of::<crate::ops::elems::MoeExpertGemmW4a16MapF16>(Shape {
            grid: (rows.div_ceil(GEMM_I8W_A16_TC_MT_BN) as u32, waves as u32, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// **MoE expert W4A8 GEMM**（A = per-token int8；几何与 W4A16 同）。
    /// **W4A8 grouped v2 几何**（2026-12-09）：`grid = (rows/32, E)`、block 128。
    /// 前提由调用方保证：`cols % 256 == 0`。
    pub fn moe_expert_gemm_w4a8_v2(
        n: usize,
        rows: usize,
        cols: usize,
        groups: usize,
        experts: usize,
    ) -> KernelPick {
        assert!(
            cols.is_multiple_of(256),
            "W4A8 v2 要求 cols % 256 == 0（得 {cols}）"
        );
        assert!(
            groups == cols / 32 && groups.is_multiple_of(8),
            "W4A8 v2: groups {groups} ≠ cols/32 或不是 8 的倍数"
        );
        assert!(n >= 1 && experts >= 1, "W4A8 v2 要求 n>=1, E>=1");
        KernelPick::of::<crate::ops::elems::MoeExpertGemmW4A8V2F16>(Shape {
            grid: (rows.div_ceil(32) as u32, experts as u32, 1),
            block: (128, 1, 1),
            smem: 0,
        })
    }

    pub fn moe_expert_gemm_w4a8(
        n: usize,
        rows: usize,
        cols: usize,
        groups: usize,
        experts: usize,
    ) -> KernelPick {
        assert!(
            cols.is_multiple_of(2 * 32) && groups == cols / 32 && rows.is_multiple_of(8),
            "MoE W4A8 GEMM: cols%64 / groups=cols/32 / rows%8 必须成立（得 {cols}/{groups}/{rows}）"
        );
        assert!(n >= 1 && experts >= 1, "MoE W4A8 GEMM 要求 n>=1, E>=1");
        KernelPick::of::<crate::ops::elems::MoeExpertGemmW4a8F16>(Shape {
            grid: (
                rows.div_ceil(GEMM_I8W_A16_TC_MT_BN) as u32,
                experts as u32,
                1,
            ),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// **MoE expert W4A8 两波 GEMM**：grid.y = 波内行数（`waves`）。
    /// 几何 = v2（BM32/BN32/block128），与 grouped v2 同 body。
    pub fn w4a8_map(shapes: &[Vec<usize>], waves: usize, rows: usize) -> KernelPick {
        assert!(waves >= 1 && rows >= 8, "w4a8_map: waves/rows 非法");
        let _ = shapes;
        KernelPick::of::<crate::ops::elems::MoeExpertGemmW4a8MapF16>(Shape {
            grid: (rows.div_ceil(32) as u32, waves as u32, 1),
            block: (128, 1, 1),
            smem: 0,
        })
    }

    /// **MoE expert W4A8 map GEMM 的 k-outer 版**：grid/block 同 `w4a8_map`
    /// （grid.x 覆盖 rows/32 个 N 块、grid.y=waves；BM 分组在 CTA 内做）。
    pub fn w4a8_map_kout(shapes: &[Vec<usize>], waves: usize, rows: usize) -> KernelPick {
        assert!(waves >= 1 && rows >= 8, "w4a8_map_kout: waves/rows 非法");
        let _ = shapes;
        KernelPick::of::<crate::ops::elems::MoeExpertGemmW4A8MapKoutF16>(Shape {
            grid: (rows.div_ceil(32) as u32, waves as u32, 1),
            block: (128, 1, 1),
            smem: 0,
        })
    }

    /// MoE 激活 per-token int8 量化：grid = (rows,1,1)，block 256（无 mul）。
    pub fn moe_quant_i8_row(rows: usize) -> KernelPick {
        KernelPick::of::<crate::ops::elems::MoeQuantI8RowF16>(Shape {
            grid: (rows.max(1) as u32, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// `owl_moe_quant_rowmask_u8`：单 CTA 256 线程扫 slots 的 bounds 写 mask。
    pub fn moe_quant_rowmask() -> KernelPick {
        KernelPick::of::<crate::ops::elems::MoeQuantRowMaskU8>(Shape {
            grid: (1, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// `owl_moe_quant_i8_row_map_f16`：grid = (rows,1,1)，block 256（mask 早退）。
    pub fn moe_quant_i8_row_map(rows: usize) -> KernelPick {
        KernelPick::of::<crate::ops::elems::MoeQuantI8RowMapF16>(Shape {
            grid: (rows.max(1) as u32, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// MoE gate+up+SiLU 融合：`grid = (ceil(rows/64), E)`，block 128。
    pub fn moe_expert_gate_up_silu_w4a16_f16(
        n: usize,
        rows: usize,
        cols: usize,
        groups: usize,
        experts: usize,
    ) -> KernelPick {
        assert!(cols.is_multiple_of(64), "MoE GU W4A16 要求 cols % 64 == 0");
        assert!(
            groups == cols / 32,
            "MoE GU W4A16: groups {groups} ≠ cols/32 = {}",
            cols / 32
        );
        assert!(rows.is_multiple_of(8), "MoE GU W4A16 要求 rows % 8 == 0");
        assert!(n >= 1 && experts >= 1, "MoE GU W4A16 要求 n>=1, E>=1");
        KernelPick::of::<crate::ops::elems::MoeExpertGateUpSiluW4a16F16>(Shape {
            grid: (rows.div_ceil(32) as u32, experts as u32, 1),
            block: (128, 1, 1),
            smem: 0,
        })
    }

    /// MoE grouped expert W4A16 GEMM **v2**（down 投影）：`grid = (rows/32, E)`、block 128。
    /// 前提由调用方保证：`cols % 256 == 0 && (cols/32) % 8 == 0 && rows % 32 == 0`。
    pub fn moe_expert_gemm_w4a16_v2_f16(
        n: usize,
        rows: usize,
        cols: usize,
        groups: usize,
        experts: usize,
        use_ids: usize,
    ) -> KernelPick {
        assert!(
            cols.is_multiple_of(256),
            "MoE down v2 要求 cols % 256 == 0（得 {cols}）"
        );
        assert!(
            groups == cols / 32 && groups.is_multiple_of(8),
            "MoE down v2: groups {groups} ≠ cols/32 或不是 8 的倍数"
        );
        assert!(
            rows.is_multiple_of(32),
            "MoE down v2 要求 rows % 32 == 0（得 {rows}）"
        );
        assert!(n >= 1 && experts >= 1, "MoE down v2 要求 n>=1, E>=1");
        let gy = if use_ids != 0 && n < experts {
            n
        } else {
            experts
        };
        KernelPick::of::<crate::ops::elems::MoeExpertGemmW4a16V2F16>(Shape {
            grid: ((rows / 32) as u32, gy as u32, 1),
            block: (128, 1, 1),
            smem: 0,
        })
    }

    /// **dense 单矩阵 W4A16 g32 bank**（`owl_dense_gemm_w4a16_g32_f16`）：
    /// `grid = (rows/32, 1)`、block 128（与专家 v2 同 tile 几何）。
    /// 前提：`cols % 256 == 0 && (cols/32) % 8 == 0 && rows % 32 == 0 && n ≥ 1`。
    pub fn dense_gemm_w4a16_g32_f16(
        n: usize,
        rows: usize,
        cols: usize,
        groups: usize,
    ) -> KernelPick {
        assert!(n >= 1, "dense g32: n 必须 ≥ 1");
        assert!(
            cols.is_multiple_of(256),
            "dense g32 要求 cols % 256 == 0（得 {cols}）"
        );
        assert!(
            groups == cols / 32 && groups.is_multiple_of(8),
            "dense g32: groups {groups} ≠ cols/32 或不是 8 的倍数"
        );
        assert!(
            rows.is_multiple_of(32),
            "dense g32 要求 rows % 32 == 0（得 {rows}）"
        );
        KernelPick::of::<crate::ops::elems::DenseGemmW4a16G32F16>(Shape {
            grid: ((rows / 32) as u32, 1, 1),
            block: (128, 1, 1),
            smem: 0,
        })
    }

    /// **dense g32 GEMM 的 split-K 档**：`aux=[n,rows,cols,groups,ksplit]`。
    /// `grid=(rows/32, ksplit)`、block 128；部分和写 `[ksplit,n,rows]` F32。
    pub fn dense_gemm_w4a16_g32_ksplit_f16(
        n: usize,
        rows: usize,
        cols: usize,
        groups: usize,
        ksplit: usize,
    ) -> KernelPick {
        assert!(n >= 1, "dense g32 ksplit: n 必须 ≥ 1");
        assert!(ksplit >= 1, "dense g32 ksplit: ksplit 必须 ≥ 1");
        assert!(
            rows.is_multiple_of(32),
            "dense g32 ksplit 要求 rows % 32 == 0"
        );
        assert!(
            cols.is_multiple_of(256),
            "dense g32 ksplit 要求 cols % 256 == 0"
        );
        assert_eq!(groups, cols / 32, "dense g32 ksplit: groups = cols/32");
        assert!(
            cols.is_multiple_of(ksplit * 256),
            "dense g32 ksplit: cols({cols}) 必须是 ksplit*256({}) 的倍数",
            ksplit * 256
        );
        KernelPick::of::<crate::ops::elems::DenseGemmW4a16G32KsplitF16>(Shape {
            grid: ((rows / 32) as u32, ksplit as u32, 1),
            block: (128, 1, 1),
            smem: 0,
        })
    }

    /// split-K 部分和归约：`aux=[n,rows,ksplit]`、block 256。
    pub fn dense_gemm_w4a16_g32_ksplit_reduce_f16(
        n: usize,
        rows: usize,
        ksplit: usize,
    ) -> KernelPick {
        assert!(n >= 1 && rows >= 1 && ksplit >= 1);
        let total = n * rows;
        KernelPick::of::<crate::ops::elems::DenseGemmW4a16G32KsplitReduceF16>(Shape {
            grid: (total.div_ceil(256) as u32, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// **shared down + add_shared 融合**（F2 第一片）：`aux=[n,rows,cols,groups]`。    /// **shared down + add_shared 融合**（F2 第一片）：`aux=[n,rows,cols,groups]`。
    /// 只接 `cols != 256` 的通用 body（生产 shared down 2048×512）。
    pub fn dense_gemm_w4a16_g32_add_shared_f16(
        n: usize,
        rows: usize,
        cols: usize,
        groups: usize,
    ) -> KernelPick {
        assert!(n >= 1, "dense g32 add_shared: n 必须 ≥ 1");
        assert!(
            cols != 256,
            "dense g32 add_shared: 只接 cols != 256（得 {cols}）"
        );
        assert!(
            cols.is_multiple_of(256),
            "dense g32 add_shared 要求 cols % 256 == 0"
        );
        assert!(groups == cols / 32 && groups.is_multiple_of(8));
        assert!(
            rows.is_multiple_of(32),
            "dense g32 add_shared 要求 rows % 32 == 0"
        );
        KernelPick::of::<crate::ops::elems::DenseGemmW4a16G32AddSharedF16>(Shape {
            grid: ((rows / 32) as u32, 1, 1),
            block: (128, 1, 1),
            smem: 0,
        })
    }

    /// **dense W4A16 g32 的 m=1 GEMV**（`owl_gemv_w4a16_g32_f16`）：
    /// `grid = (ceil(rows/8), 1)`、block 256、`smem = cols × 2 B`（x 一行）。
    /// 前提：`cols % 1024 == 0`（warp-step 1024 k，尾块靠 lane 界判；
    /// 生产 2048/8192 满足）、`cols % 32 == 0`、`rows ≥ 1`。
    pub fn dense_gemv_w4a16_g32_f16(rows: usize, cols: usize) -> KernelPick {
        assert!(rows >= 1, "dense gemv: rows 必须 ≥ 1");
        assert!(
            cols.is_multiple_of(32),
            "dense gemv 要求 cols % 32 == 0（得 {cols}）"
        );
        assert!(
            cols * 2 <= 48 * 1024,
            "dense gemv: cols {cols} 的 x 行（{} B）超过 48KB smem",
            cols * 2
        );
        KernelPick::of::<crate::ops::elems::DenseGemvW4a16G32F16>(Shape {
            grid: (rows.div_ceil(8) as u32, 1, 1),
            block: (256, 1, 1),
            smem: (cols * 2) as u32,
        })
    }

    /// **dense g32 GEMV(silu) 的 WPR 档选型**（2026-12-12；抄 Strata `q4_gemv.cu:16`
    /// 的 k 切分 + `q4_gemv.cu:34` 的"x 不进 shared"）。
    ///
    /// 返回 `Some(wpr)` ⇒ 用 `owl_gemv_w4a16_g32_g_silu_wpr_f16`（wpr 在核内同式定档）;
    /// `None` ⇒ 留 `_g_silu_f16`（x staging 版）。
    ///
    /// 判据全来自台子 `tests/gemv_w4a16_g32_gwpr_gate.rs`（同 harness A/B，µs/发）:
    /// `hc down 256×8192` 9.13→**4.85** · `512×2048` 4.72→**3.66** ·
    /// `1024×2048` 5.93→**4.47** · `2048×4096` 13.66→**9.21** ·
    /// `8192×2048` 21.63→**17.69** · `2048×512` 4.87→5.82（**更慢** ⇒ cols<1024 不给）。
    pub fn dense_gemv_w4a16_g32_g_silu_wpr(cols: usize) -> Option<u32> {
        if cols < 1024 || !cols.is_multiple_of(32) {
            return None;
        }
        // 与 `.cu::owl_w4g_gwpr_from_cols` 同式（改一处必须改另一处）
        let wpr = if cols >= 8192 { 4u32 } else { 2 };
        cols.is_multiple_of(wpr as usize * 32).then_some(wpr)
    }

    /// **dense W4A16 g32 GEMV（x 直读 global 版）**：`grid=(ceil(rows/8),1)`、
    /// block 256、无 smem（x 走 L2；实测全面不劣于 staging 版）。
    pub fn dense_gemv_w4a16_g32_g_f16(rows: usize, cols: usize) -> KernelPick {
        assert!(rows >= 1, "dense gemv(g): rows 必须 ≥ 1");
        assert!(
            cols.is_multiple_of(32),
            "dense gemv(g) 要求 cols % 32 == 0（得 {cols}）"
        );
        KernelPick::of::<crate::ops::elems::DenseGemvW4a16G32GF16>(Shape {
            grid: (rows.div_ceil(8) as u32, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// MoE gate+up+SiLU 融合 **v2**：`grid = (rows/32, E)`、block 128（同 v1 的 tile）。
    /// 前提由调用方保证：`cols % 256 == 0 && (cols/32) % 8 == 0`。
    pub fn moe_expert_gate_up_silu_w4a16_v2_f16(
        n: usize,
        rows: usize,
        cols: usize,
        groups: usize,
        experts: usize,
    ) -> KernelPick {
        assert!(
            cols.is_multiple_of(256),
            "MoE GU v2 要求 cols % 256 == 0（得 {cols}）"
        );
        assert!(
            groups == cols / 32 && groups.is_multiple_of(8),
            "MoE GU v2: groups {groups} ≠ cols/32 或不是 8 的倍数"
        );
        assert!(
            rows.is_multiple_of(32),
            "MoE GU v2 要求 rows % 32 == 0（得 {rows}）"
        );
        assert!(n >= 1 && experts >= 1, "MoE GU v2 要求 n>=1, E>=1");
        KernelPick::of::<crate::ops::elems::MoeExpertGateUpSiluW4a16V2F16>(Shape {
            grid: ((rows / 32) as u32, experts as u32, 1),
            block: (128, 1, 1),
            smem: 0,
        })
    }

    /// **波划分**（刀 B）：一 block（K ≤ 1024），smem = K 字节的 miss 标记。
    pub fn wave_split(k: usize) -> KernelPick {
        assert!((1..=1024).contains(&k), "wave_split: K 必须在 [1,1024]");
        KernelPick::of::<crate::ops::elems::MoeWaveSplit>(Shape {
            grid: (1, 1, 1),
            block: (256, 1, 1),
            smem: k as u32,
        })
    }

    /// AWQ GEMV 每 CTA 的 warp 行组数（blockDim.y）；qsplit=1 时每组 4 行。
    /// 4 ⇒ 每 CTA 16 行，CTA 数 /4、xe 行重复搬 /4（T=1 decode 小批量）。
    pub const GEMV_W4A16_ROWS_Y: usize = 4;

    /// 每 warp 串行处理的行数（**qsplit=1 档**：每行一个 warp，rpw 行共享
    /// 一次 x staging 与一次权重流水）。
    ///
    /// **2026-12-11 tqLLM R×T 复盘后的重扫**（台子
    /// `crates/kernels/tests/moe_gemv_rxt_probe.rs`，变体**逐字节相同**）：
    /// 每 CTA 行数 R = 4·blockDim.y·rpw，R 越大 x staging 越摊薄、权重流水越深；
    /// 但 R 过大则波数掉到 <1（n=8 档）反而掉速。
    ///   gate|up（cols=2048，权重 41.9 MB/发 n=40）：R=32 68.28 µs →
    ///   **R=64 63.86**（−6.5%）；n=8：20.49 → 19.87。
    ///   down（cols=512，21.0 MB/发 n=40）：R=32 53.33 → **R=128 38.77**
    ///   （**−27%**）；n=8：13.49 → 11.45（−15%）。
    pub const GEMV_W4A16_RPW_WIDE: usize = 4; // R = 4·4·4 = 64
    /// **decode T=1 的宽列档**（2026-12-21 NCU 定谳）：gate/up 生产几何
    /// rows=512/cols=2048/n=8 下 rpw=4 只发 8×8=64 CTA（occupancy 33%、
    /// 0.31 波）；rpw=2 发 16×8=128 CTA（occupancy 57%）NCU 17.28→15.71 µs/发
    /// （−9.1%，逐位不变）。verify n>8 仍走 WIDE=4（旧台子 R=64 更优）。
    pub const GEMV_W4A16_RPW_WIDE_DECODE: usize = 2;
    pub const GEMV_W4A16_RPW_NARROW: usize = 8; // R = 4·4·8 = 128
    /// `rows` = out 维（决定 grid.x）。两条保守守卫（台子只量了 Qwen4 两档）：
    /// · **n<8**（非 Qwen4 拓扑）⇒ 回落旧值 2；
    /// · **grid.x = ceil(rows/R) < 8** ⇒ rpw 逐半回退（R 越大 CTA 越稀，
    ///   小 rows 的模型如 MoE rows=256 用 R=64 会只剩 4 个 x 块）。
    pub fn gemv_w4a16_rpw(cols: usize, n: usize, rows: usize) -> usize {
        if n < 8 {
            return 2;
        }
        let tuned = if cols <= 512 {
            GEMV_W4A16_RPW_NARROW
        } else if n <= 8 {
            GEMV_W4A16_RPW_WIDE_DECODE
        } else {
            GEMV_W4A16_RPW_WIDE
        };
        let mut rpw = tuned;
        while rpw > 2 && rows / (4 * GEMV_W4A16_ROWS_Y * rpw) < 8 {
            rpw /= 2;
        }
        rpw
    }

    /// qsplit=4 档（f16scale GEMV）的 rpw：核内跨 warp reduce 用
    /// `red[OWL_W4G_WARPS*8]`（32 槽），索引 = rows_per_cta·qsplit = 4·Y·rpw
    /// ⇒ **rows_per_cta·qsplit ≤ 32** 是硬上界（rpw=2、Y=4 时正好 32，压线）。
    /// 与 qsplit=1 档的 rpw 分开，别混用（混用 = 共享内存越界读）。
    pub const GEMV_W4A16_RPW_QSPLIT4: usize = 2;

    /// AWQ GEMV 的 qsplit（每 warp 至少铺满 32×32 nibble = 1024 列）。
    pub fn gemv_w4a16_qsplit(cols: usize) -> usize {
        // A/B（2026-12-08）：qsplit>1 把一次 CTA 的 out 行摊薄，但每个 CTA
        // 都要**重搬一次 xe 行**（cols×2 B）并多一次 cross-warp reduce。
        // decode（n=8 行）实测：qsplit=1 时 CTA 数 /4、x 重搬 /4。
        let _ = cols;
        1
    }

    /// MoE expert W4A16 GEMV：`aux = [n, rows, cols, groups, E]`。
    pub fn moe_expert_gemv_w4a16_f16(
        n: usize,
        rows: usize,
        cols: usize,
        groups: usize,
        experts: usize,
    ) -> KernelPick {
        assert!(
            cols.is_multiple_of(64) && groups == cols / 32,
            "MoE W4A16 GEMV: cols % 64 与 groups=cols/32 必须成立（得 {cols}/{groups}）"
        );
        assert!(rows > 0 && n >= 1 && experts >= 1);
        let qsplit = gemv_w4a16_qsplit(cols);
        let rpw = gemv_w4a16_rpw(cols, n, rows);
        let rows_per_cta = (4 / qsplit) * GEMV_W4A16_ROWS_Y * rpw;
        KernelPick::of::<crate::ops::elems::MoeExpertGemvW4a16F16>(Shape {
            grid: (rows.div_ceil(rows_per_cta) as u32, n as u32, 1),
            block: (128, GEMV_W4A16_ROWS_Y as u32, 1),
            // pad 2/32（half2 成对读需要 4 B 对齐）
            smem: ((cols + 2 * (cols / 32) + 2) * 2) as u32,
        })
    }

    /// HC down 专用 f16-scale GEMV：`aux = [n, rows, cols, groups]`。
    pub fn hc_down_gemv_w4a16_f16scale_f16(
        n: usize,
        rows: usize,
        cols: usize,
        groups: usize,
    ) -> KernelPick {
        assert!(
            cols.is_multiple_of(64) && groups == cols / 32,
            "HC down f16scale GEMV: cols % 64 与 groups=cols/32 必须成立（得 {cols}/{groups}）"
        );
        let qsplit = 4usize;
        // qsplit=4 时 rpw 必须为 1：核内 reduce 按 row 一一对应。
        let rpw = 1usize;
        let rows_per_cta = (4 / qsplit) * GEMV_W4A16_ROWS_Y * rpw;
        KernelPick::of::<crate::ops::elems::HcDownGemvW4a16F16Scale>(Shape {
            grid: (rows.div_ceil(rows_per_cta) as u32, n as u32, 1),
            block: (128, GEMV_W4A16_ROWS_Y as u32, 1),
            smem: ((cols + 2 * (cols / 32) + 2) * 2) as u32,
        })
    }

    /// f16-scale g32 GEMV（HC down 小矩阵）：`aux = [n, rows, cols, groups, E]`。
    /// qsplit 固定 4（每 row 4 warp + CTA 内 reduce）；生产 HC down 用。
    pub fn moe_expert_gemv_w4a16_f16scale_f16(
        n: usize,
        rows: usize,
        cols: usize,
        groups: usize,
        _experts: usize,
    ) -> KernelPick {
        assert!(
            cols.is_multiple_of(64) && groups == cols / 32,
            "W4A16 f16scale GEMV: cols % 64 与 groups=cols/32 必须成立（得 {cols}/{groups}）"
        );
        let qsplit = 4usize;
        // qsplit=4 ⇒ rpw 必须走 qsplit4 档（red[32] 容量约束，见常量注释）
        let rpw = GEMV_W4A16_RPW_QSPLIT4;
        let rows_per_cta = (4 / qsplit) * GEMV_W4A16_ROWS_Y * rpw;
        KernelPick::of::<crate::ops::elems::MoeExpertGemvW4a16F16Scale>(Shape {
            grid: (rows.div_ceil(rows_per_cta) as u32, n as u32, 1),
            block: (128, GEMV_W4A16_ROWS_Y as u32, 1),
            smem: ((cols + 2 * (cols / 32) + 2) * 2) as u32,
        })
    }

    /// MoE expert W4A16 GEMV 的 A 行映射版（gather 折进；src_row 线格式 F32）。
    pub fn moe_expert_gemv_w4a16_gsrc_f16(
        n: usize,
        rows: usize,
        cols: usize,
        _groups: usize,
        _experts: usize,
    ) -> KernelPick {
        let qsplit = 1usize;
        let rpw = gemv_w4a16_rpw(cols, n, rows);
        let rows_per_cta = (4 / qsplit) * GEMV_W4A16_ROWS_Y * rpw;
        KernelPick::of::<crate::ops::elems::MoeExpertGemvW4a16GsrcF16>(Shape {
            grid: (rows.div_ceil(rows_per_cta) as u32, n as u32, 1),
            block: (128, GEMV_W4A16_ROWS_Y as u32, 1),
            smem: ((cols + 2 * (cols / 32) + 2) * 2) as u32,
        })
    }

    /// **decode T=1 的 gate|up|SiLU 单发 GEMV**（与 gsrc×2+silu_mul 逐位同）。
    /// 几何/block/smem 同 `moe_expert_gemv_w4a16_gsrc_f16`；`rows` = inter，`cols` = hidden。
    pub fn moe_expert_gemv_w4a16_gsrc_gu_silu_f16(
        n: usize,
        rows: usize,
        cols: usize,
        _groups: usize,
        _experts: usize,
    ) -> KernelPick {
        let qsplit = 1usize;
        let rpw = gemv_w4a16_rpw(cols, n, rows);
        let rows_per_cta = (4 / qsplit) * GEMV_W4A16_ROWS_Y * rpw;
        KernelPick::of::<crate::ops::elems::MoeExpertGemvW4a16GsrcGuSiluF16>(Shape {
            grid: (rows.div_ceil(rows_per_cta) as u32, n as u32, 1),
            block: (128, GEMV_W4A16_ROWS_Y as u32, 1),
            smem: ((cols + 2 * (cols / 32) + 2) * 2) as u32,
        })
    }

    /// **HC combine4 + norm_concat 单核**（F1a）：`aux = [t, h, hc]`。
    /// `grid = (t, hc)`、block 256（归约树与 `hc_norm_concat` 同 blockDim）。
    pub fn hc_combine_norm_f16(t: usize, h: usize, hc: usize) -> KernelPick {
        assert!(hc == 4, "hc combine+norm 只接 hc == 4（得 {hc}）");
        assert!(t >= 1 && h.is_multiple_of(8), "几何不成立 t={t} h={h}");
        KernelPick::of::<crate::ops::elems::HcCombineNormF16>(Shape {
            grid: (t as u32, hc as u32, 1),
            block: (256, 1, 1),
            smem: 32, // (256/32) 个 warp 槽 × 4 B
        })
    }

    /// 同上 + q8_1 侧输出（MMVQ normed 预量化）。
    pub fn hc_combine_norm_quant(t: usize, h: usize, hc: usize) -> KernelPick {
        assert!(hc == 4, "hc combine+norm quant 只接 hc == 4（得 {hc}）");
        assert!(t >= 1 && h.is_multiple_of(8), "几何不成立 t={t} h={h}");
        KernelPick::of::<crate::ops::elems::HcCombineNormQuantF16>(Shape {
            grid: (t as u32, hc as u32, 1),
            block: (256, 1, 1),
            smem: 32,
        })
    }

    /// **HC up + mix 单核**（F3，2026-12-10；**v4 形态 2026-12-13**）：`aux = [t, h]`。
    /// `grid = (h/32 + 4·t, 1)`、block 512（16 warp）：
    ///   - CTA `i < h/32`  = 32 列段（16 warp = 4 stream × 4 个 8 列组，dequant/mma）；
    ///   - CTA `i ≥ h/32`   = inject 任务 `(c, token)`（128 线程的 8 槽归约树）。
    ///     t=5 时 64+20 = 84 CTA，正好铺满 84 SM。台子账：v1 8.5~9.0µs → 5.6~5.9µs（1.45~1.6×）。
    pub fn hc_up_mix_f16(t: usize, h: usize) -> KernelPick {
        assert!(h.is_multiple_of(32), "hc up+mix 要求 h % 32 == 0（得 {h}）");
        assert!((1..=16).contains(&t), "hc up+mix 只接 t ≤ 16（得 {t}）");
        KernelPick::of::<crate::ops::elems::HcUpMixF16>(Shape {
            grid: ((h / 32 + 4 * t) as u32, 1, 1),
            block: (512, 1, 1), // 16 warp：GEMM 段 4 stream × 4 列组；inject CTA 用 warps 0–3
            smem: 0,
        })
    }

    /// **W4A16 家族 · gate⊕up 两矩阵单发**：`aux = [m, rows, cols, groups, nz]`。
    ///
    /// 一个 CTA 同时算 gate/up（共用 A staging）+ cp.async 2×2 级 + K 切分 `nz`；
    /// partial 落 f32 `[2][nz][m][rows]`，由 `w4a16_mm_gu2_finish_f32` 收尾。
    /// `nz` 由调用方按 `clamp(ceil(512 / (rows/32)), 1, 8)` 给（rows/BM ≥ 16 时用 1，
    /// 那时**逐字节**同旧链；nz>1 只差 f32 求和序）。
    pub fn w4a16_mm_gu2_f16(
        m: usize,
        rows: usize,
        cols: usize,
        groups: usize,
        nz: usize,
    ) -> KernelPick {
        assert!(
            rows.is_multiple_of(64),
            "w4a16_mm_gu2: rows(合并 bank 2I) % 64 == 0（得 {rows}）"
        );
        assert!(
            cols.is_multiple_of(128),
            "w4a16_mm_gu2: cols % 128 == 0（得 {cols}）"
        );
        assert!((1..=16).contains(&m), "w4a16_mm_gu2: 1 ≤ m ≤ 16（得 {m}）");
        assert!(groups == cols / 32, "w4a16_mm_gu2: groups 必须是 cols/32");
        assert!((1..=8).contains(&nz), "w4a16_mm_gu2: 1 ≤ nz ≤ 8（得 {nz}）");
        let nchunk = cols / 128;
        assert!(
            nchunk.is_multiple_of(nz),
            "w4a16_mm_gu2: (cols/128) % nz == 0（{nchunk} % {nz}）"
        );
        KernelPick::of::<crate::ops::elems::W4a16MmGu2F16>(Shape {
            // 合并 bank：每 CTA 管 gate 的 32 列（up 由核内 half 偏移取）⇒ rows/2/32
            grid: ((rows / 64) as u32, 1, nz as u32),
            block: (128, 1, 1),
            smem: 0,
        })
    }

    /// **W4A16 家族 · gu2 收尾**：`aux = [m, rows, nz]`。
    pub fn w4a16_mm_gu2_finish_f32(m: usize, rows: usize, nz: usize) -> KernelPick {
        assert!(
            m >= 1 && rows >= 1 && nz >= 1,
            "w4a16_mm_gu2_finish 形状越界"
        );
        KernelPick::of::<crate::ops::elems::W4a16MmGu2FinishF32>(Shape {
            grid: (((m * rows) as u32).div_ceil(256), 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// MoE combine（f16 生产臂）：`aux = [tokens, top_k, hidden]`。
    pub fn moe_combine_f16(tokens: usize, top_k: usize, hidden: usize) -> KernelPick {
        assert!(
            tokens >= 1 && top_k >= 1 && hidden >= 1,
            "MoE combine 几何必须 > 0"
        );
        KernelPick::of::<crate::ops::elems::MoeCombineF16>(Shape {
            // 8 值/线程（uint4）：每 CTA 装 256×8 列（2026-12-09；核内同改）
            grid: (tokens as u32, hidden.div_ceil(256 * 8) as u32, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    // ---- Paged Experts（2026-12-05）----
    /// `owl_moe_wait_flag_u32`：单 warp，thread 0 自旋 host-mapped flag。
    pub fn moe_wait_flag_u32() -> KernelPick {
        KernelPick::of::<crate::ops::elems::MoeWaitFlagU32>(Shape {
            grid: (1, 1, 1),
            block: (32, 1, 1),
            smem: 0,
        })
    }

    /// `owl_moe_cpu_publish_f32`：单 CTA（host 数组 + req 单写者）。
    pub fn moe_cpu_publish() -> KernelPick {
        KernelPick::of::<crate::ops::elems::MoeCpuPublish>(Shape {
            grid: (1, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// `owl_moe_paged_bridge_front_f32`：单 CTA（256 线程；plan+publish+slot_ids 三合一）。
    pub fn moe_paged_bridge_front() -> KernelPick {
        KernelPick::of::<crate::ops::elems::MoePagedBridgeFrontF32>(Shape {
            grid: (1, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// `owl_moe_cpu_wait_u32`：单 warp，thread 0 等 done >= req。
    pub fn moe_cpu_wait() -> KernelPick {
        KernelPick::of::<crate::ops::elems::MoeCpuWaitU32>(Shape {
            grid: (1, 1, 1),
            block: (32, 1, 1),
            smem: 0,
        })
    }

    /// `owl_moe_paged_select_cpu_f32`：单 CTA 256 线程（bitonic 排序 256 项）。
    pub fn moe_paged_select_cpu() -> KernelPick {
        KernelPick::of::<crate::ops::elems::MoePagedSelectCpuF32>(Shape {
            grid: (1, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// `owl_moe_paged_prefill_publish_f32`：单 CTA（256 线程扫 n，写 host 账+req）。
    pub fn moe_paged_prefill_publish() -> KernelPick {
        KernelPick::of::<crate::ops::elems::MoePagedPrefillPublish>(Shape {
            grid: (1, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// `owl_moe_quant_act_i8_row_host_f16`：1 block = 1 token 行（256 线程 = 8
    /// warp 轮转 32 列组），动态 smem = x 行(h) + scale/sum 各行(groups*4*2)。
    pub fn moe_quant_act_i8_row_host(t: usize, h: usize) -> KernelPick {
        assert!(
            t > 0 && h > 0 && h.is_multiple_of(32),
            "moe_quant_act_host: t/h 非法（{t}/{h}）"
        );
        let groups = h / 32;
        let smem = h + groups * 8;
        KernelPick::of::<crate::ops::elems::MoeQuantActI8RowHostF16>(Shape {
            grid: (t as u32, 1, 1),
            block: (256, 1, 1),
            smem: smem as u32,
        })
    }

    /// `owl_moe_combine_cpu_prefill_f32`：grid=(t, ceil(h/256))，block 256。
    pub fn moe_combine_cpu_prefill(t: usize, k: usize, h: usize) -> KernelPick {
        assert!(
            t > 0 && (1..=32).contains(&k) && h > 0,
            "moe_combine_cpu_prefill: t/k/h 非法（{t}/{k}/{h}）"
        );
        KernelPick::of::<crate::ops::elems::MoeCombineCpuPrefillF32>(Shape {
            grid: (t as u32, h.div_ceil(256) as u32, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// `owl_moe_paged_plan_f32`：单 block（1024 线程；thread 0 串行落户）。
    pub const MOE_PAGED_MAX_E: usize = 1024;
    pub const MOE_PAGED_MAX_K: usize = 1024;

    pub fn moe_paged_plan_f32(n: usize, experts: usize, slots: usize) -> KernelPick {
        assert!(
            n >= 1 && (1..=MOE_PAGED_MAX_E).contains(&experts),
            "MoE paged plan 要求 n>=1、E ∈ [1,{MOE_PAGED_MAX_E}]（得 n={n}, E={experts}）"
        );
        assert!(
            (1..=MOE_PAGED_MAX_K).contains(&slots),
            "MoE paged plan 要求 K ∈ [1,{MOE_PAGED_MAX_K}]（得 {slots}）"
        );
        // 单 block 串行落户：T=1 decode（n=top_k=8）128 线程的 barrier/发射
        // 成本最低（实测 all-hit 10.7 vs 12.1µs、1-miss 10.4 vs 13.6µs，
        // 台子 `moe_paged_plan_bench`）；verify/prefill 的 n>8 仍用 1024。
        let block = if n <= 8 { 128 } else { 1024 };
        KernelPick::of::<crate::ops::elems::MoePagedPlanF32>(Shape {
            grid: (1, 1, 1),
            block: (block, 1, 1),
            smem: 0,
        })
    }

    /// `owl_moe_paged_copy`：grid = (E × SPLIT, 6)
    /// （6 = 三段权重 + 三段 scale；SPLIT = 行内 4 段，抬在途 load）。
    /// ⚠️ 必须与 `cu/elems/moe_paged.cu` 的 `OWL_PAGED_COPY_SPLIT` 同值：
    /// grid.x 用它算，核内用它算 part；只改一边会静默只搬一部分槽。
    pub const MOE_PAGED_COPY_SPLIT: usize = 16;

    pub fn moe_paged_copy(experts: usize, max_miss: usize) -> KernelPick {
        assert!(
            (1..=MOE_PAGED_MAX_E).contains(&experts),
            "MoE paged copy 要求 E ∈ [1,{MOE_PAGED_MAX_E}]（得 {experts}）"
        );
        let slots = max_miss.clamp(1, experts);
        KernelPick::of::<crate::ops::elems::MoePagedCopy>(Shape {
            grid: ((slots * MOE_PAGED_COPY_SPLIT) as u32, 6, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// `owl_moe_paged_copy_awq`：grid = (E × SPLIT, 9)（AWQ 三件套 × 3 投影）。
    pub fn moe_paged_copy_awq(experts: usize, max_miss: usize) -> KernelPick {
        assert!(
            (1..=MOE_PAGED_MAX_E).contains(&experts),
            "MoE paged copy(awq) 要求 E ∈ [1,{MOE_PAGED_MAX_E}]（得 {experts}）"
        );
        let slots = max_miss.clamp(1, experts);
        KernelPick::of::<crate::ops::elems::MoePagedCopyAwq>(Shape {
            grid: ((slots * MOE_PAGED_COPY_SPLIT) as u32, 9, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// `owl_moe_paged_map_from_list`：128 thread/block，grid = ceil(s/128)。
    pub fn moe_paged_map_from_list(slots: usize) -> KernelPick {
        assert!(
            (1..=MOE_PAGED_MAX_K).contains(&slots),
            "MoE paged map 要求 s ∈ [1,{MOE_PAGED_MAX_K}]（得 {slots}）"
        );
        KernelPick::of::<crate::ops::elems::MoePagedMapFromList>(Shape {
            grid: (slots.div_ceil(128) as u32, 1, 1),
            block: (128, 1, 1),
            smem: 0,
        })
    }

    /// `owl_moe_paged_silu_mul_map_f16`：grid=(ceil(rows/512), slots)，block 256。
    pub fn moe_paged_silu_mul_map(rows: usize, slots: usize) -> KernelPick {
        assert!(rows > 0 && slots > 0, "silu_mul_map: rows/slots 非法");
        KernelPick::of::<crate::ops::elems::MoePagedSiluMulMapF16>(Shape {
            grid: (rows.div_ceil(512) as u32, slots as u32, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// `owl_moe_paged_copy_awq_ring`：**persistent 小 grid**（≤96 blocks，
    /// 2026-12-20；旧形 R×16×9 个 block 会饿死同层 compute 流）。
    pub fn moe_paged_copy_awq_ring(ring_slots: usize, count: usize) -> KernelPick {
        assert!(
            (1..=MOE_PAGED_MAX_K).contains(&ring_slots),
            "MoE paged copy(awq ring) 要求 R ∈ [1,{MOE_PAGED_MAX_K}]（得 {ring_slots}）"
        );
        assert!(count >= 1, "MoE paged copy(awq ring): count 必须 ≥ 1");
        let total = count * MOE_PAGED_COPY_SPLIT * 9;
        let blocks = total.clamp(1, 8);
        KernelPick::of::<crate::ops::elems::MoePagedCopyAwqRing>(Shape {
            grid: (blocks as u32, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// `owl_moe_paged_cpu_split`：一 block 串行扫 E（≤1024）。
    pub fn moe_paged_cpu_split() -> KernelPick {
        KernelPick::of::<crate::ops::elems::MoePagedCpuSplit>(Shape {
            grid: (1, 1, 1),
            block: (32, 1, 1),
            smem: 0,
        })
    }

    /// `owl_moe_paged_slot_ids_f32`：`single` ⇒ 一个 1024 线程 block
    /// （收口 slot_ids + offsets；n ≤ K ≤ 1024），否则一维 grid（n / 256）。
    pub fn moe_paged_slot_ids_f32_awq(n: usize, single: bool) -> KernelPick {
        assert!(n >= 1, "MoE paged slot_ids(awq) 要求 n>=1");
        if single {
            assert!(
                n <= MOE_PAGED_MAX_K,
                "MoE paged slot_ids 单波 n ≤ K ≤ {MOE_PAGED_MAX_K}"
            );
            KernelPick::of::<crate::ops::elems::MoePagedSlotIdsF32Awq>(Shape {
                grid: (1, 1, 1),
                block: (1024, 1, 1),
                smem: 0,
            })
        } else {
            KernelPick::of::<crate::ops::elems::MoePagedSlotIdsF32Awq>(Shape {
                grid: (n.div_ceil(256) as u32, 1, 1),
                block: (256, 1, 1),
                smem: 0,
            })
        }
    }

    pub fn moe_paged_slot_ids_f32(n: usize, single: bool) -> KernelPick {
        assert!(n >= 1, "MoE paged slot_ids 要求 n>=1");
        if single {
            assert!(n <= 1024, "单波 slot_ids 要求 n ≤ 1024（得 {n}）");
        }
        KernelPick::of::<crate::ops::elems::MoePagedSlotIdsF32>(Shape {
            grid: (if single { 1 } else { n.div_ceil(256) as u32 }, 1, 1),
            block: (if single { 1024 } else { 256 }, 1, 1),
            smem: 0,
        })
    }

    /// `owl_moe_paged_gather_f16`：一维 grid（n·H / 256）。
    pub fn moe_paged_gather_f16(n: usize, hidden: usize) -> KernelPick {
        let total = n
            .checked_mul(hidden)
            .filter(|t| *t >= 1)
            .expect("MoE paged gather 要求 n·H >= 1（且不溢出）");
        KernelPick::of::<crate::ops::elems::MoePagedGatherF16>(Shape {
            grid: (total.div_ceil(256) as u32, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// `owl_moe_paged_unpermute_f16`：一维 grid（n·H / 256）。
    pub fn moe_paged_unpermute_f16(n: usize, hidden: usize) -> KernelPick {
        let total = n
            .checked_mul(hidden)
            .filter(|t| *t >= 1)
            .expect("MoE paged unpermute 要求 n·H >= 1（且不溢出）");
        KernelPick::of::<crate::ops::elems::MoePagedUnpermuteF16>(Shape {
            grid: (total.div_ceil(256) as u32, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// `owl_moe_paged_combine_f16`：一行 token 一个 block。
    pub fn moe_paged_combine_f16(tokens: usize, top_k: usize, hidden: usize) -> KernelPick {
        assert!(
            tokens >= 1 && top_k >= 1 && hidden >= 1,
            "MoE paged combine 几何必须 > 0"
        );
        KernelPick::of::<crate::ops::elems::MoePagedCombineF16>(Shape {
            grid: (tokens as u32, hidden.div_ceil(256) as u32, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// Qwen4 HC injection 融合：`aux = [t, h, hc]`，grid = `(t)`，
    /// block 256。见 `cu/elems/hc_inject_f16.cu` 头注（溯源 Strata gr.hpp）。
    pub fn hc_inject(dt: DType, t: usize, hc: usize) -> KernelPick {
        assert!(matches!(dt, DType::F16), "owl_hc_inject 仅有 f16 变体");
        assert!(
            hc == 4,
            "hc_inject 融合核是 hc==4 专用（4 个累加器编译期展开）"
        );
        KernelPick::of::<crate::ops::elems::HcInjectF16>(Shape {
            grid: (t as u32, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// Qwen4 HC mix_gate+inject 合流：`aux=[t,h,hc]`，grid=`(t, ceil(h/col))`，
    /// block **256**（inject 段的归约把 blockDim 写进公式 ⇒ 必须与旧 inject 一致）。
    /// decode/verify T≤16：col=256、一列一线程（旧 512×8 只有 64 活跃线程/CTA）；
    /// prefill T>16：col=512、保留旧 8 列/线程向量路。
    pub fn hc_mix_gate_inject(dt: DType, t: usize, h: usize) -> KernelPick {
        assert!(matches!(dt, DType::F16), "hc_mix_gate_inject 仅有 f16 变体");
        assert!(t >= 1 && h >= 1, "hc_mix_gate_inject 要求 t,h >= 1");
        // ⚠ **列段宽必须与核内 `HC_MIX_INJ_COL` 的分档一致**：核里
        // `col = (t > 16) ? 512 : 128`（decode/verify 档一列一线程；prefill 档
        // 8 列/线程）。**2026-12-13 修**：此前 grid.y 一律按 512 算 ⇒ t ≤ 16 时
        // 只覆盖前 h/2 列，另一半 `mixed` 从未写过（uninit）；台子 5120/10240、
        // F3 金标 1024/2048、TP2 上 `up_mix` 即此（整段乱码）。
        let col = if t > 16 { 512usize } else { 128usize };
        KernelPick::of::<crate::ops::elems::HcMixGateInjectF16>(Shape {
            // mix 段 `n_mix` 个 y + inject 独立 4 段（HC=4，核内 `hc != 4` trap）。
            grid: (t as u32, (h.div_ceil(col) + 4) as u32, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// `hc_mix_gate_inject` + q8_1 侧输出（MoE 输入量化折叠；仅 t≤16 / h%128==0）。
    pub fn hc_mix_gate_inject_quant(dt: DType, t: usize, h: usize) -> KernelPick {
        assert!(matches!(dt, DType::F16), "hc_mix_gate_inject_quant 仅有 f16 变体");
        assert!(t >= 1 && h >= 1, "hc_mix_gate_inject_quant 要求 t,h >= 1");
        assert!(t <= 16 && h % 128 == 0, "hc_mix_gate_inject_quant: 需 t≤16 且 h%128==0");
        let col = 128usize;
        KernelPick::of::<crate::ops::elems::HcMixGateInjectQuantF16>(Shape {
            grid: (t as u32, (h.div_ceil(col) + 4) as u32, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// Qwen4 HC mix gate/mean：`aux = [t]`，grid = `(t)`，block 256。
    pub fn hc_mix_gate(dt: DType, t: usize, h: usize) -> KernelPick {
        assert!(matches!(dt, DType::F16), "owl_hc_mix_gate 仅有 f16 变体");
        assert!(t >= 1 && h >= 1, "hc_mix_gate 要求 t,h >= 1");
        // 列段切分（2026-12-08）：HC_MIX_COL = 512 ⇒ Qwen4（H=2048）每 token 4 个 CTA。
        // 纯 elementwise（每个 d 只跨 c 求和，序不变）⇒ 与一 CTA 版逐位一致。
        let col = 512usize;
        KernelPick::of::<crate::ops::elems::HcMixGateF16>(Shape {
            grid: (t as u32, h.div_ceil(col) as u32, 1),
            block: (128, 1, 1),
            smem: 0,
        })
    }

    /// 单波 paged 的 CPU-miss 掩码 combine：`aux=[T,H]`，grid=(T, ceil(H/256))。
    pub fn moe_combine_masked(t: usize, h: usize) -> KernelPick {
        assert!(t > 0 && h > 0, "moe_combine_masked: T/H 必须 > 0");
        KernelPick::of::<crate::ops::elems::MoePagedCombineMaskedF16>(Shape {
            // 8 值/线程（uint4）：与 moe_combine_f16 同几何
            grid: (t as u32, h.div_ceil(256 * 8) as u32, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// CPU 专家行归约：`aux=[n,H,T]`，grid=(T, ceil(H/256))。
    pub fn moe_combine_cpu(n: usize, h: usize, t: usize) -> KernelPick {
        assert!(n >= 1 && h > 0 && t > 0, "moe_combine_cpu: n/h/t 必须 > 0");
        KernelPick::of::<crate::ops::elems::MoeCombineCpuF16>(Shape {
            grid: (t as u32, h.div_ceil(256) as u32, 1),
            block: (256, 1, 1),
            // row[n] U32 + weight[n] F32 的 CTA 级缓存
            smem: (n * 8) as u32,
        })
    }

    /// `owl_moe_paged_split_page_f32`：n 个 entry 的 hit/miss 分流。
    pub fn moe_paged_split_page(entries: usize) -> KernelPick {
        KernelPick::of::<crate::ops::elems::MoePagedSplitPageF32>(Shape {
            grid: (entries.div_ceil(256) as u32, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// CPU 专家行归约 f32 版：`cpu` 是 `[n,H]` F32。
    pub fn moe_combine_cpu_f32(n: usize, h: usize, t: usize) -> KernelPick {
        assert!(
            n >= 1 && h > 0 && t > 0,
            "moe_combine_cpu_f32: n/h/t 必须 > 0"
        );
        // 每线程 4 列；**512 线程 = 2048 列/块** ⇒ H=2048 时每 token 单块，
        // 自旋等 CPU 的 host-mapped polling 块数减半（10→5），少 PCIe 读争用。
        // H 非 4 倍数仍走核内标量兜底。
        KernelPick::of::<crate::ops::elems::MoeCombineCpuF32>(Shape {
            grid: (t as u32, h.div_ceil(512 * 4) as u32, 1),
            block: (512, 1, 1),
            smem: (n * 8) as u32,
        })
    }

    /// Qwen4 4-stream group RMSNorm：`aux=[T,H,hc]`，grid=(T,hc)，smem=32B。
    pub fn hc_norm_concat(t: usize, h: usize, hc: usize) -> KernelPick {
        assert!(t > 0 && h > 0 && hc == 4, "hc_norm_concat: T/H>0 且 hc==4");
        KernelPick::of::<crate::ops::elems::HcNormConcatF16>(Shape {
            grid: (t as u32, hc as u32, 1),
            block: (256, 1, 1),
            smem: (256 / 32 * 4) as u32,
        })
    }

    /// 同上 + q8_1 侧输出（MMVQ normed 预量化）。
    pub fn hc_norm_concat_quant(t: usize, h: usize, hc: usize) -> KernelPick {
        assert!(t > 0 && h > 0 && hc == 4, "hc_norm_concat_quant: T/H>0 且 hc==4");
        KernelPick::of::<crate::ops::elems::HcNormConcatQuantF16>(Shape {
            grid: (t as u32, hc as u32, 1),
            block: (256, 1, 1),
            smem: (256 / 32 * 4) as u32,
        })
    }

    /// Qwen4 4-stream combine：`aux=[T,H,hc]`，grid=(ceil(T*H/512),hc)。
    pub fn hc_combine4(t: usize, h: usize, hc: usize) -> KernelPick {
        assert!(t > 0 && h > 0 && hc == 4, "hc_combine4: T/H>0 且 hc==4");
        KernelPick::of::<crate::ops::elems::HcCombineF16>(Shape {
            grid: ((t * h).div_ceil(512) as u32, hc as u32, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// MoE expert GEMV：`aux = [n, rows, cols]`；`grid = (行块, n)`。
    pub fn moe_expert_gemv_f8w_f16(n: usize, rows: usize, cols: usize) -> KernelPick {
        assert!(
            cols.is_multiple_of(F8W_SCALE_BLOCK),
            "MoE expert GEMV 要求 cols % {F8W_SCALE_BLOCK} == 0（得 {cols}）"
        );
        let qsplit = gemv_f8w_qsplit(cols);
        let rows_per_cta = OWL_F8G_WARPS / qsplit;
        KernelPick::of::<crate::ops::elems::MoeExpertGemvF8wF16>(Shape {
            grid: (rows.div_ceil(rows_per_cta) as u32, n as u32, 1),
            block: ((OWL_F8G_WARPS * 32) as u32, 1, 1),
            // pad 2/32（half2 成对读需要 4 B 对齐）
            smem: ((cols + 2 * (cols / 32) + 2) * 2) as u32,
        })
    }

    /// FP8 GEMV 的 K 分片数（**唯一真源**：driver 定几何、模型侧传同值给核）。
    /// 每 warp 至少铺满 32×16 = 512 元素 ⇒ `min(4, cols/512)`。
    pub fn gemv_f8w_qsplit(cols: usize) -> usize {
        (cols / 512).clamp(1, OWL_F8G_WARPS)
    }

    pub fn gemm_f8w_a16_tc_mt_f16(rows: usize, cols: usize, tokens: usize) -> KernelPick {
        f8w_mt_pick::<crate::ops::elems::GemmF8wA16TcMtF16>(rows, cols, tokens, "FP8 W8A16 MT(f16)")
    }

    pub fn gemm_f8w_lin_a16_tc_mt_f16(rows: usize, cols: usize, tokens: usize) -> KernelPick {
        f8w_mt_pick::<crate::ops::elems::GemmF8wLinA16TcMtF16>(
            rows, cols, tokens, "FP8 linear W8A16 MT(f16)")
    }

    /// **FP8 小 m 张量核**：tokens 1..=8、cols%256==0；dense block-FP8 线性编码。
    /// 几何按形状分档：小 rows 用 BN=8（128 线程），中 rows 用 BN=32/K8（1024
    /// 线程，动态 smem），大 rows 用 BN=32/K4（512 线程）。
    pub fn gemm_f8w_a16_tc_smallm_f16(rows: usize, cols: usize, tokens: usize) -> KernelPick {
        assert!(
            rows > 0 && cols % 256 == 0 && (1..=8).contains(&tokens),
            "FP8 smallm GEMM 要求 rows>0, cols%256==0, tokens∈1..=8（得 rows={rows}, cols={cols}, tokens={tokens}）"
        );
        if rows <= 1024 && cols >= 1024 {
            KernelPick::of::<crate::ops::elems::GemmF8wA16TcSmallmF16B8>(Shape {
                grid: (rows.div_ceil(8) as u32, 1, 1),
                block: (128, 1, 1),
                smem: 0,
            })
        } else if rows <= 2048 && cols >= 1024 && cols.is_multiple_of(512) {
            KernelPick::of::<crate::ops::elems::GemmF8wA16TcSmallmF16G8>(Shape {
                grid: (rows.div_ceil(32) as u32, 1, 1),
                block: (1024, 1, 1),
                smem: 67584,
            })
        } else {
            KernelPick::of::<crate::ops::elems::GemmF8wA16TcSmallmF16>(Shape {
                grid: (rows.div_ceil(32) as u32, 1, 1),
                block: (512, 1, 1),
                smem: 0,
            })
        }
    }

    pub fn gemm_f8w_a16_tc_mt_bf16(rows: usize, cols: usize, tokens: usize) -> KernelPick {
        f8w_mt_pick::<crate::ops::elems::GemmF8wA16TcMtBf16>(
            rows,
            cols,
            tokens,
            "FP8 W8A16 MT(bf16)",
        )
    }

    pub fn gemm_f8w_lin_a16_tc_mt_bf16(rows: usize, cols: usize, tokens: usize) -> KernelPick {
        f8w_mt_pick::<crate::ops::elems::GemmF8wLinA16TcMtBf16>(
            rows,
            cols,
            tokens,
            "FP8 linear W8A16 MT(bf16)",
        )
    }

    // ---- MoE router（2026-12-04）----
    /// 一行 token 一个 block；`aux = [tokens, experts, top_k]`。
    /// E ≤ 1024、K ≤ 32、block = 256（与核内 shared 账同源）。
    pub const MOE_ROUTER_MAX_E: usize = 1024;
    pub const MOE_ROUTER_MAX_K: usize = 32;
    pub const MOE_ROUTER_BLOCK: u32 = 256;

    pub fn moe_router_eligible(experts: usize, top_k: usize) -> bool {
        (1..=MOE_ROUTER_MAX_E).contains(&experts) && (1..=MOE_ROUTER_MAX_K).contains(&top_k)
    }

    /// MoE router logits：`aux = [m, k, n]`；64×64 tile，shared 8.5 KiB。
    pub fn router_matmul_nt_f32(m: usize, k: usize, n: usize) -> KernelPick {
        assert!(m >= 1 && k >= 1 && n >= 1, "router matmul 几何必须 > 0");
        let smem = (64 * (16 + 1) * 2 * 4) as u32;
        KernelPick::of::<crate::ops::elems::RouterMatmulNtF32>(Shape {
            grid: (m.div_ceil(64) as u32, n.div_ceil(64) as u32, 1),
            block: (256, 1, 1),
            smem,
        })
    }

    /// `owl_cast_f32_u32` / `owl_arange_u32`：**一维逐元**（`i = blockIdx.x·256 + tid`）
    /// ⇒ grid 必须按 **256** 铺，不是 1024（写错只会盖住前 1/4，且在小用例里
    /// 看不出来 —— 实测把 `ids` 尾部留成垃圾后，prefill 直接 CUDA 700）。
    pub fn cast_f32_u32(n: usize) -> KernelPick {
        KernelPick::of::<crate::ops::elems::CastF32U32>(Shape {
            grid: (n.div_ceil(256).max(1) as u32, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }
    pub fn arange_u32(n: usize) -> KernelPick {
        KernelPick::of::<crate::ops::elems::ArangeU32>(Shape {
            grid: (n.div_ceil(256).max(1) as u32, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    pub fn moe_router_f32(tokens: usize, experts: usize, top_k: usize) -> KernelPick {
        assert!(
            moe_router_eligible(experts, top_k),
            "MoE router 要求 E ∈ [1, {MOE_ROUTER_MAX_E}]、K ∈ [1, {MOE_ROUTER_MAX_K}]（得 E={experts}, K={top_k}）"
        );
        assert!(tokens >= 1, "MoE router 要求 tokens >= 1");
        KernelPick::of::<crate::ops::elems::MoeRouterF32>(Shape {
            grid: (tokens as u32, 1, 1),
            block: (MOE_ROUTER_BLOCK, 1, 1),
            smem: 0,
        })
    }

    /// `owl_moe_front_f32`：**MoE 前奏三合一**（route + offsets + dispatch，
    /// 2026-12-13 W16）。grid = (1,1,1) —— 单 CTA 串行做完整个前奏，直方图
    /// 天然是全局的（t == 1 才有意义，见 `.cu` 头注）。
    pub fn moe_front_f32(experts: usize, top_k: usize) -> KernelPick {
        assert!(
            moe_router_eligible(experts, top_k),
            "MoE front 要求 E ∈ [1, {MOE_ROUTER_MAX_E}]、K ∈ [1, {MOE_ROUTER_MAX_K}]（得 E={experts}, K={top_k}）"
        );
        // 单 CTA、8 warp（per-warp 窗口 ⇒ 热路径无 `__syncthreads`；
        // 单 warp 版实测更慢：延迟无处隐藏）。
        KernelPick::of::<crate::ops::elems::MoeFrontF32>(Shape {
            grid: (1, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// `owl_moe_router_sg_f16`：**一 CTA 一输出列、CTA 内 m 个 warp 各一 token**
    /// （同列权重在 SM L1 共享；逐位同旧几何）。grid = (e+1, 1)、block = m*32。
    pub fn router_sg_logits_f16(m: usize, k: usize, e: usize) -> KernelPick {
        assert!(
            (1..=8).contains(&m) && k >= 1 && e >= 1,
            "router+sg(f16) 要求 m ∈ [1,8]、k/e >= 1（得 m={m}, k={k}, e={e}）"
        );
        KernelPick::of::<crate::ops::elems::RouterSgLogitsF16>(Shape {
            grid: ((e + 1) as u32, 1, 1),
            block: ((m * 32) as u32, 1, 1),
            smem: 0,
        })
    }

    /// `owl_moe_router_sg_f32`：`aux = [m, k, e]`；**只接 m ≤ 8**
    /// （decode/verify 档；prefill 才走 tiled router + 单独 sg 两发）。
    /// 8 warp/块，`blockIdx.y` = token ⇒ grid = (ceil((e+1)/8), m)。
    pub fn router_sg_logits_f32(m: usize, k: usize, e: usize) -> KernelPick {
        assert!(
            (1..=8).contains(&m) && k >= 1 && e >= 1,
            "router+sg 合流核要求 m ∈ [1, 8]、k >= 1、e >= 1（得 m={m}, k={k}, e={e}）"
        );
        KernelPick::of::<crate::ops::elems::RouterSgLogitsF32>(Shape {
            grid: ((e + 1).div_ceil(8) as u32, m as u32, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    // ---- MoE dispatch / combine（2026-12-04）----
    /// `aux = [experts, slots]`（slots = tokens·top_k）；单 block，block = 1024。
    /// shared 计数表 = `E × 4B` ⇒ E ≤ 1024。
    pub fn moe_offsets_f32(experts: usize) -> KernelPick {
        assert!(
            (1..=MOE_ROUTER_MAX_E).contains(&experts),
            "MoE offsets 要求 E ∈ [1, {MOE_ROUTER_MAX_E}]（得 {experts}）"
        );
        KernelPick::of::<crate::ops::elems::MoeOffsetsF32>(Shape {
            grid: (1, 1, 1),
            block: (1024, 1, 1),
            smem: 0,
        })
    }

    /// rank 版 plan（2026-12-13）：grid=(1,1,1)、block 256；n≤64、e≤blockDim。
    ///
    /// `e` 的真实上限是 **blockDim=256**（核里 `if (tid < e) off[tid]=…`，
    /// 超出部分永远不会写）—— 2026-12-17 复核把断言从 1024 改成 256：
    /// PagedSpec 允许 E≤1024，E∈[257,1024] 会静默少写 `off[e]`。
    pub fn moe_rank_plan_f32(n: usize, e: usize, k: usize) -> KernelPick {
        assert!(
            (1..=64).contains(&n) && k >= 1 && e <= 256,
            "moe_rank_plan 形状越界（n≤64、e≤256、k≥1）"
        );
        KernelPick::of::<crate::ops::elems::MoeRankPlanF32>(Shape {
            grid: (1, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// 专家窗口本地化（EP）：grid = ceil(n/256)、block 256（纯逐元素）。
    pub fn moe_localize_f32(n: usize) -> KernelPick {
        assert!(n >= 1, "moe_localize: n 必须 >= 1");
        KernelPick::of::<crate::ops::elems::MoeLocalizeF32>(Shape {
            grid: (n.div_ceil(256) as u32, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }
    /// 控制面融合（2026-12-13）：grid=(T,1,1)、block 256。
    pub fn moe_route_plan_f32(tokens: usize) -> KernelPick {
        assert!(tokens >= 1, "moe_route_plan: tokens 必须 >= 1");
        KernelPick::of::<crate::ops::elems::MoeRoutePlanF32>(Shape {
            grid: (tokens as u32, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }
    /// 单 CTA dispatch+off 融合（2026-12-13）：grid=(1,1,1)、block 256。
    pub fn moe_dispatch_off_f32(slots: usize, _experts: usize, k: usize) -> KernelPick {
        assert!(slots >= 1 && k >= 1, "moe_dispatch_off: slots/k 必须 >= 1");
        KernelPick::of::<crate::ops::elems::MoeDispatchOffF32>(Shape {
            grid: (1, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// `aux = [experts, slots, top_k]`；grid = E，block = 256（warp 整数）。
    pub fn moe_dispatch_f32(experts: usize, slots: usize, top_k: usize) -> KernelPick {
        assert!(
            (1..=MOE_ROUTER_MAX_E).contains(&experts),
            "MoE dispatch 要求 E ∈ [1, {MOE_ROUTER_MAX_E}]（得 {experts}）"
        );
        assert!(slots >= 1 && top_k >= 1, "MoE dispatch 要求 slots>=1, K>=1");
        KernelPick::of::<crate::ops::elems::MoeDispatchF32>(Shape {
            grid: (experts as u32, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// `aux = [tokens, top_k, hidden]`；一行 token 一个 block。
    pub fn moe_combine_f32(tokens: usize, top_k: usize, hidden: usize) -> KernelPick {
        assert!(
            tokens >= 1 && top_k >= 1 && hidden >= 1,
            "MoE combine 几何必须 > 0"
        );
        KernelPick::of::<crate::ops::elems::MoeCombineF32>(Shape {
            grid: (tokens as u32, hidden.div_ceil(256) as u32, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    // ---- W8A8 M 分块（prefill 大 m；int8 张量核 2×）----
    /// 与 W8A16 MT 版同一套 tile（BM=64 / BN=128 / BK=64），只是 B/A 都走
    /// int8 MMA（`mma.s16n8k32.s8.s8.s32`）。**要求 `cols % 32 == 0`**。
    const GEMM_I8W_A8_TC_MT_BM: usize = 64;
    const GEMM_I8W_A8_TC_MT_BN: usize = 128;

    pub fn gemm_i8w_a8_tc_mt_eligible(_rows: usize, cols: usize, tokens: usize) -> bool {
        cols.is_multiple_of(32) && tokens >= 2
    }

    pub fn gemm_i8w_a8_tc_mt_f16(rows: usize, cols: usize, tokens: usize) -> KernelPick {
        assert!(
            gemm_i8w_a8_tc_mt_eligible(rows, cols, tokens),
            "W8A8 MT 要求 cols % 32 == 0 且 tokens >= 2（得 cols={cols}, tokens={tokens}）"
        );
        KernelPick::of::<crate::ops::elems::GemmI8wA8TcMtF16>(Shape {
            grid: (
                rows.div_ceil(GEMM_I8W_A8_TC_MT_BN) as u32,
                tokens.div_ceil(GEMM_I8W_A8_TC_MT_BM) as u32,
                1,
            ),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    pub fn gemm_i8w_a8_tc_mt_bf16(rows: usize, cols: usize, tokens: usize) -> KernelPick {
        assert!(
            gemm_i8w_a8_tc_mt_eligible(rows, cols, tokens),
            "W8A8 MT 要求 cols % 32 == 0 且 tokens >= 2（得 cols={cols}, tokens={tokens}）"
        );
        KernelPick::of::<crate::ops::elems::GemmI8wA8TcMtBf16>(Shape {
            grid: (
                rows.div_ceil(GEMM_I8W_A8_TC_MT_BN) as u32,
                tokens.div_ceil(GEMM_I8W_A8_TC_MT_BM) as u32,
                1,
            ),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// **装载期 lm_head 逐行 int8 量化**(两发:scale → q;P1.5-a)。
    /// 几何 = **一 block 一行**(grid = rows,block 256,零动态 smem)。
    pub fn quant_i8_row_w_scale() -> KernelPick {
        KernelPick::of::<crate::ops::load::QuantI8RowWScaleBf16>(Shape {
            grid: (1, 1, 1), // 调用方按 rows 覆盖(见 quant_i8_row_w_grid)
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// 同上的第二步(q);几何同 [`quant_i8_row_w_scale`]
    pub fn quant_i8_row_w_q() -> KernelPick {
        KernelPick::of::<crate::ops::load::QuantI8RowWQBf16>(Shape {
            grid: (1, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// 两步共用的真实几何(grid.x = rows)
    pub fn quant_i8_row_w_grid(rows: usize) -> Shape {
        Shape {
            grid: (rows.max(1) as u32, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        }
    }

    /// 行栈 concat(arity ≤ 8;哨兵 1D)
    pub fn concat(dt: DType) -> KernelPick {
        KernelPick {
            name: dt_name("concat", dt),
            shape: SENTINEL_1D,
        }
    }

    /// **列栈**（n 份 `[T,d]` → `[T, n·d]`；PLE 的 4 条 HC 流拼接）。
    /// 当前只有 f16（生产域）；f32 走同一份语义锚在 CPU 解释器里。
    ///
    /// **两档**（2026-12-05）：`d % 8 == 0` 走 16 B 向量档（`owl_concat_cols_v8_f16`，
    /// grid 按 16 B 单元铺）；否则保持单元素哨兵档。d=2048 ⇒ 生产恒走向量档。
    /// 标量序 = 核签名 `n, r, d`（缺省/非 8 倍数 ⇒ 单元素档，不静默改语义）。
    pub fn concat_cols(dt: DType, scalars: &[i64]) -> KernelPick {
        assert!(
            matches!(dt, DType::F16),
            "owl_concat_cols 只有 f16 变体（得 {dt:?}）"
        );
        let (n, r, d) = (
            scalars.first().copied().unwrap_or(0),
            scalars.get(1).copied().unwrap_or(0),
            scalars.get(2).copied().unwrap_or(0),
        );
        if n > 0 && r > 0 && d > 0 && d % 8 == 0 {
            let units = (n as u128) * (r as u128) * (d as u128 / 8);
            let grid = units.div_ceil(256).min(u32::MAX as u128) as u32;
            KernelPick::of::<crate::ops::elems::ConcatColsV8F16>(Shape {
                grid: (grid.max(1), 1, 1),
                block: (256, 1, 1),
                smem: 0,
            })
        } else {
            KernelPick {
                name: "owl_concat_cols_f16",
                shape: SENTINEL_1D,
            }
        }
    }

    /// q/k 双路 rope（2026-12-13；grid=tokens、block 128）
    pub fn rope_dual(dt: DType, tokens: usize) -> KernelPick {
        assert!(
            matches!(dt, DType::F16),
            "rope_dual 只有 f16 档（得 {dt:?}）"
        );
        KernelPick::of::<crate::ops::elems::RopeHalfPartialDualF16>(Shape {
            grid: (tokens as u32, 1, 1),
            block: (128, 1, 1),
            smem: 0,
        })
    }
    /// half 部分旋转(rope;一 token 一 block,block 128)
    pub fn rope(dt: DType, tokens: usize) -> KernelPick {
        // **decode 小 t 的 head 切分档**（2026-12-13 W15）：基线核 `grid=(tokens,1)`
        // ⇒ decode（t≤8）只有 8 个 CTA、6.5 µs 里几乎全是延迟。`tokens ≤ 8` 时
        // 换 `..._split` 档并把 head 铺到 `gridDim.y`（核侧自分段、同 ABI、逐位同值）。
        if tokens <= 8 {
            let name = match dt {
                DType::F16 => "owl_rope_half_partial_f16_split",
                DType::F32 => "owl_rope_half_partial_f32_split",
                _ => dt_name("rope", dt),
            };
            return KernelPick {
                name,
                shape: Shape {
                    grid: (tokens as u32, 8, 1),
                    block: (128, 1, 1),
                    smem: 0,
                },
            };
        }
        KernelPick {
            name: dt_name("rope", dt),
            shape: Shape {
                grid: (tokens as u32, 1, 1),
                block: (128, 1, 1),
                smem: 0,
            },
        }
    }

    /// 激活 per-token int8 量化(W4A8 喂料手;S1c)。
    ///
    /// 几何 = **一 token 一 block**(grid = rows,block = 256 —— 上游同款:
    /// 行内 absmax 要块内归约);`cols` 走核内 strided 循环兜底。
    ///
    /// ⚠️ **两档变体走两个 op_id**(`elems.quant_int8_row_{f16,bf16}`),不靠
    /// `dt` 分流:本算子的**输出恒 U8**(字节承载),`dt` 载的是输出域,
    /// 输入档由层自己知道 ⇒ 名字由 op_id 定,名字字面量出自声明表
    /// (`ops::elems::QUANT_INT8_ROW_*`,单源)。与 cast 对同律。
    pub fn quant_int8_row(name: &'static str, rows: usize) -> KernelPick {
        KernelPick {
            name,
            shape: Shape {
                grid: (rows as u32, 1, 1),
                block: (256, 1, 1),
                smem: 0,
            },
        }
    }

    /// embedding 查表(一 token 一 block;block = **512**))
    ///
    /// ⚠️ **2026-10-19 §58 刀④**:旧值是 `block (1,1,1)` = 一 token **一线程** ⇒
    /// decode 单线程串行拷 5120 个 half,单核实测 **264µs**(生产 nsys 288µs/步)。
    /// 核内同时加了 16B 向量拷贝(逐位等价:纯查表)。实测(单卡 3080,
    /// `tests/ln_elems_bench.rs`):1/64/128/256/512/1024 线程 = 264/13.1/7.2/4.5/3.1/2.6µs。
    /// 取 512:与核内"每线程 1.25 轮 16B"匹配,且 block 1024 的边际收益 < 0.5µs。
    pub fn embed(dt: DType, tokens: usize) -> KernelPick {
        KernelPick {
            name: dt_name("embed", dt),
            shape: Shape {
                grid: (tokens as u32, 1, 1),
                block: (512, 1, 1),
                smem: 0,
            },
        }
    }

    /// int8 表查表 + per-row 反量化(2026-10-22;输出恒 f16,与 embed_f16 同几何)。
    pub fn embed_i8(tokens: usize) -> KernelPick {
        KernelPick {
            name: "owl_embed_i8_f16",
            shape: Shape {
                grid: (tokens as u32, 1, 1),
                block: (512, 1, 1),
                smem: 0,
            },
        }
    }

    pub fn moe_router_rank(aux: &[usize]) -> KernelPick {
        let tokens = aux.first().copied().unwrap_or(0);
        assert!(
            tokens >= 1,
            "moe_router_rank: aux[0] 必须是 tokens（得 {tokens}）"
        );
        assert!(
            tokens <= 8,
            "moe_router_rank: T·K <= 64 的档位要求 tokens <= 8"
        );
        KernelPick::of::<crate::ops::elems::MoeRouterRankF32>(Shape {
            grid: (tokens as u32, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// F16 小 m 张量核 GEMM：`aux = [m, n, k]`（n=输出行，k=内维）。
    /// 约束：1<=m<=8、n>=1、k%256==0。
    pub fn gemm_f16_smallm_f16(aux: &[usize]) -> KernelPick {
        let m = aux.first().copied().unwrap_or(0);
        let n = aux.get(1).copied().unwrap_or(0);
        let k = aux.get(2).copied().unwrap_or(0);
        assert!(
            (1..=8).contains(&m) && n >= 1 && k >= 256 && k.is_multiple_of(256),
            "gemm_f16_smallm_f16 几何非法：m={m} n={n} k={k}（要求 1<=m<=8、k%256==0）"
        );
        KernelPick::of::<crate::ops::elems::GemmF16SmallmF16>(Shape {
            grid: (n.div_ceil(32) as u32, 1, 1),
            block: (512, 1, 1),
            smem: 0,
        })
    }

    pub fn gemv_f16_multi(aux: &[usize]) -> KernelPick {
        let m = aux.first().copied().unwrap_or(0);
        let n = aux.get(1).copied().unwrap_or(0);
        let k = aux.get(2).copied().unwrap_or(0);
        assert!(
            (2..=8).contains(&m) && n >= 1 && k >= 16 && k.is_multiple_of(16),
            "gemv_f16_multi 几何非法：m={m} n={n} k={k}（要求 2..=8、k%16==0）"
        );
        KernelPick::of::<crate::ops::elems::GemvF16Multi>(Shape {
            grid: (n.div_ceil(16) as u32, 1, 1),
            block: (128, 1, 1),
            smem: (m * 576 * 2) as u32,
        })
    }

    pub fn gemv_f16(aux: &[usize]) -> KernelPick {
        let m = aux.first().copied().unwrap_or(0);
        let n = aux.get(1).copied().unwrap_or(0);
        let k = aux.get(2).copied().unwrap_or(0);
        assert!(
            (1..=8).contains(&m) && n >= 1 && k >= 8 && k.is_multiple_of(8),
            "gemv_f16 几何非法：m={m} n={n} k={k}（要求 m≤8、k%8==0）"
        );
        KernelPick::of::<crate::ops::elems::GemvF16>(Shape {
            grid: (n.div_ceil(8) as u32, m as u32, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }
}

// ============================================================================
// §4.3 装载域(ct packed → marlin B 设备重排)
// ============================================================================

pub mod load {
    use super::{KernelPick, Shape};

    /// ct packed → marlin B 重排(U32;**核签名形参即 rows/cols**,无 aux)。
    /// grid = (out/64, (k/8)/2),block 32(契约见 .cu 头注)。
    pub fn ct_repack(rows: usize, cols: usize) -> KernelPick {
        KernelPick::of::<crate::ops::load::CtRepackU32>(Shape {
            grid: ((rows / 64) as u32, (cols / 2) as u32, 1),
            block: (32, 1, 1),
            smem: 0,
        })
    }

    /// W4A8 的 B 重排(**同输入契约、同输出字数**,tile 几何不同)
    pub fn ct_repack_a8(rows: usize, cols: usize) -> KernelPick {
        KernelPick::of::<crate::ops::load::CtRepackA8U32>(Shape {
            grid: ((rows / 32) as u32, (cols / 4) as u32, 1),
            block: (128, 1, 1),
            smem: 0,
        })
    }

    /// **装载期 lm_head 逐行 int8 量化**(两发:scale → q;P1.5-a)。
    /// 几何 = **一 block 一行**(grid = rows,block 256,零动态 smem)。
    pub fn quant_i8_row_w_scale() -> KernelPick {
        KernelPick::of::<crate::ops::load::QuantI8RowWScaleBf16>(Shape {
            grid: (1, 1, 1), // 调用方按 rows 覆盖(见 quant_i8_row_w_grid)
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// 同上的第二步(q);几何同 [`quant_i8_row_w_scale`]
    pub fn quant_i8_row_w_q() -> KernelPick {
        KernelPick::of::<crate::ops::load::QuantI8RowWQBf16>(Shape {
            grid: (1, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        })
    }

    /// F16 源版(同几何;Hemmingway cyankiwi 头是 F16)。
    pub fn quant_i8_row_w_scale_f16(rows: usize) -> KernelPick {
        KernelPick::of::<crate::ops::load::QuantI8RowWScaleF16>(Shape {
            block: (256, 1, 1),
            smem: 0,
            ..quant_i8_row_w_grid(rows)
        })
    }

    /// F16 源版 q 步。
    pub fn quant_i8_row_w_q_f16(rows: usize) -> KernelPick {
        KernelPick::of::<crate::ops::load::QuantI8RowWQF16>(Shape {
            block: (256, 1, 1),
            smem: 0,
            ..quant_i8_row_w_grid(rows)
        })
    }

    /// 两步共用的真实几何(grid.x = rows)
    pub fn quant_i8_row_w_grid(rows: usize) -> Shape {
        Shape {
            grid: (rows.max(1) as u32, 1, 1),
            block: (256, 1, 1),
            smem: 0,
        }
    }

    pub const CT_REPACK: super::OpId = super::OpId("load.ct_repack"); // OpId 全路径引用,免 import
    pub const CT_REPACK_A8: super::OpId = super::OpId("load.ct_repack_a8");
}

// ============================================================================
// §5 单测:pick 形状契约(公式逐项对账)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// **视觉塔非因果注意力的分流**(2026-10-21 `fix/vlm`;2026-10-23 多图):
    /// `rows < 64` 必须走 native —— FI ragged 的规划器会给出 {64,128,256}
    /// 之外的 `cta_tile_q`,适配器当场 `-205`(小图实测)。
    #[test]
    fn vis_attn_full_arm_split_is_shape_driven() {
        // 大形状 + f16 + hd64/72 ⇒ FA2(单图/多图同一 varlen)
        #[cfg(feature = "flashinfer")]
        {
            let fa2 = crate::family::flashinfer::FA2_VARLEN_F16;
            assert_eq!(vis::attn_full(DType::F16, 256, 12, 64, 1).name, fa2);
            assert_eq!(
                vis::attn_full(DType::F16, 64, 12, 64, 1).name,
                fa2,
                "边界 64"
            );
            assert_eq!(vis::attn_full(DType::F16, 256, 16, 72, 1).name, fa2, "hd72");
            assert_eq!(
                vis::attn_full(DType::F16, 256, 12, 64, 2).name,
                fa2,
                "多图 hd64"
            );
            assert_eq!(
                vis::attn_full(DType::F16, 512, 16, 72, 2).name,
                fa2,
                "多图 hd72"
            );
        }
        #[cfg(not(feature = "flashinfer"))]
        {
            assert_eq!(
                vis::attn_full(DType::F16, 256, 12, 64, 1).name,
                "owl_vis_attn_full_f16"
            );
            assert_eq!(
                vis::attn_full(DType::F16, 256, 16, 72, 1).name,
                "owl_vis_attn_full_f16"
            );
        }
        // 小形状 ⇒ native(FI/FA2 的 cta/hdim 约束不划算)
        let p = vis::attn_full(DType::F16, 16, 12, 64, 1);
        assert_eq!(p.name, "owl_vis_attn_full_f16", "rows < 64 必须退 native");
        assert_eq!(p.shape.grid, (1, 12, 1), "native:ceil(16/32) 行块");
        assert_eq!(
            vis::attn_full(DType::F32, 256, 12, 64, 1).name,
            "owl_vis_attn_full_f32"
        );
    }

    #[test]
    fn delta_dec_smem_contract() {
        // kd=128 现役档 = 1032B(旧手抄字面量逐位);kd 变档公式跟随
        let p = gdn::delta_dec(DType::F16, 128, 2, 16, 128);
        assert_eq!(p.name, "owl_gdn_delta_dec_f16");
        assert_eq!(p.shape.grid, (2, 32, 1));
        assert_eq!(p.shape.block, (64, 1, 1));
        assert_eq!(p.shape.smem, 1032);
        assert_eq!(
            gdn::delta_dec(DType::F32, 64, 1, 8, 96).shape.smem,
            (2 * 96 + 2) * 4
        );
    }

    #[test]
    fn recurrence_smem_contract() {
        // kd=128 ⇒ **快路**(2 列/warp ⇒ x 步长 16);smem 契约保持原值(快路不用,
        // legacy 回落时才是真契约 —— 同一个入口,故仍按 (4·kd+4)·4 传)
        // 长 T（prefill 档）恒走 `_cols2`（屏障与 T 无关）
        let p = gdn::recurrence_varlen_gqa(DType::F16, 128, 16, 128, 1, 512);
        assert_eq!(p.name, "owl_gdn_recurrence_varlen_gqa_f16");
        assert_eq!(p.shape.grid, (8, 16, 1), "快路:ceil(128/16)");
        assert_eq!(p.shape.block, (32, 4, 1));
        assert_eq!(p.shape.smem, (4 * 128 + 4) * 4);
        // 短 T（decode/verify 档 ⇒ lane=列体；2026-12-13）
        let c = gdn::recurrence_varlen_gqa(DType::F16, 128, 16, 128, 1, 3);
        assert_eq!(c.name, "owl_gdn_recurrence_cols_f16");
        assert_eq!(c.shape.grid, (4, 16, 1), "列体:vd/32");
        assert_eq!(c.shape.block, (32, 4, 1));
        assert_eq!(c.shape.smem, 0);
    }

    /// **路由一致性门**(2026-10-19 P1.4):host 的 grid 步长必须与核内
    /// `gdn_rec_fast_shape` 判据同源 —— 不一致 ⇒ 列覆盖错位(缺一半或越界),
    /// 而两种错都**不会当场报错**。这条单测把"判据 → 步长"的映射拍死。
    #[test]
    fn gdn_rec_geometry_matches_route() {
        // 表 = (kd, vd, 快路?, 期望 grid.x):覆盖 0.8B / 27B / TP 两档 / 非 128 头维
        let cases = [
            (128usize, 128usize, true, 8u32), // 27B TP2 每 rank nv=24 · 4 行/线
            (128, 64, true, 4),               // 假设的窄 v 维(vd 偶数)
            (128, 1, false, 1),               // vd 奇 ⇒ 回落 legacy
            (128, 8, false, 1),               // 2026-12-10:非 8·C 整块 ⇒ legacy
            (128, 48, true, 3),               // 8·C 整块(48 = 16·3)
            (64, 128, false, 16),             // kd≠128 ⇒ 回落 legacy
            (128, 256, true, 16),
        ];
        for (kd, vd, fast, gx) in cases {
            assert_eq!(
                gdn::recurrence_varlen_gqa_fast(kd, vd),
                fast,
                "判据 kd={kd} vd={vd}"
            );
            // 长 T 档 = `_cols2` 几何（本表的判据面）
            let p = gdn::recurrence_varlen_gqa(DType::F16, vd, 16, kd, 1, 512);
            assert_eq!(p.shape.grid.0, gx, "grid.x kd={kd} vd={vd}");
            // 覆盖性:快路须 ≥ vd/2 组(每组 2 列),legacy 须 ≥ vd 列
            let covered = if gdn::recurrence_varlen_gqa_fast(kd, vd) {
                gx as usize * 8 * 2
            } else {
                gx as usize * 8
            };
            assert!(covered >= vd, "kd={kd} vd={vd} 覆盖 {covered} < {vd}");
        }
    }

    #[test]
    fn row_shapes_and_suffixes() {
        assert_eq!(gdn::l2norm(DType::F32, 7).name, "owl_gdn_l2norm_f32");
        assert_eq!(gdn::l2norm(DType::F32, 7).shape.grid, (1, 1, 1));
        // l2norm 同 norm_act:一 warp 一行(8 行/块)⇒ 块数 = ceil(rows/8)
        assert_eq!(gdn::l2norm(DType::F16, 8).shape.grid, (1, 1, 1));
        assert_eq!(gdn::l2norm(DType::F16, 9).shape.grid, (2, 1, 1));
        assert_eq!(gdn::l2norm(DType::F16, 128).shape.grid, (16, 1, 1));
        // **2026-10-19 norm_act 改一 warp 一单元(8 单元/块)** ⇒ 块数 = ceil(单元数/8)
        // (单元 = rows·value_dim/group_size;旧形块数 = 单元数,一 block 一单元)
        assert_eq!(
            gdn::norm_act(DType::F16, 4, 2048, 128).shape.grid,
            (8, 1, 1)
        );
        // 向上取整律(单元数不整除 8 时不得漏算末尾单元)
        assert_eq!(gdn::norm_act(DType::F16, 1, 128, 128).shape.grid, (1, 1, 1));
        assert_eq!(gdn::norm_act(DType::F16, 9, 128, 128).shape.grid, (2, 1, 1));
        assert_eq!(
            gdn::norm_act(DType::F16, 1024, 6144, 128).shape.grid,
            (6144, 1, 1)
        );
        // N1(2026-10-14):grid = (ceil(d/256), tiles=ceil(tokens/32), batch);
        // tiles 只由 tokens 决定 ⇒ 几何自证(含 0/32/33 边界与 batch 维)
        assert_eq!(gdn::conv_fwd(DType::F16, 6144, 0, 1).shape.grid, (24, 1, 1));
        assert_eq!(
            gdn::conv_fwd(DType::F16, 6144, 32, 1).shape.grid,
            (24, 1, 1)
        );
        assert_eq!(
            gdn::conv_fwd(DType::F16, 6144, 33, 1).shape.grid,
            (24, 2, 1)
        );
        assert_eq!(
            gdn::conv_fwd(DType::F16, 2048, 461, 1).shape.grid,
            (8, 15, 1)
        );
        assert_eq!(
            gdn::conv_fwd(DType::F16, 6144, 461, 3).shape.grid,
            (24, 15, 3)
        );
        assert_eq!(ops::sigmoid(DType::F16).name, "owl_sigmoid_f16");
        assert_eq!(ops::sigmoid(DType::F32).name, "owl_sigmoid_f32");
    }

    #[test]
    #[should_panic(expected = "仅有 f16 变体")]
    fn f16_only_kernels_reject_f32() {
        let _ = gdn::conv_fwd(DType::F32, 6144, 128, 1);
    }

    #[test]
    fn attn_paged_decode_pairing_and_smem() {
        use super::attn;
        let env32 = OpEnv {
            hw: Hw {
                arch: crate::Arch::Sm86,
            },
            page: 32,
            head_dim: 256,
            grp: 6,
        };
        let env16 = OpEnv {
            hw: Hw {
                arch: crate::Arch::Sm86,
            },
            page: 16,
            head_dim: 256,
            grp: 6,
        };
        // 页配对律:wrapper 随页(32→bs32/TG1,16→bs16/TG2)
        assert_eq!(
            attn::paged_decode_v1(&env32, DType::F16, 256, 24, 4, 2).name,
            "vllm_paged_attention_v1_f16_hd256bs32"
        );
        assert_eq!(
            attn::paged_decode_v1(&env16, DType::F16, 256, 24, 4, 2).name,
            "vllm_paged_attention_v1_f16_hd256"
        );
        // smem 契约:上下文项 vs 地板(nb·page·4B vs 2·HD·4B)
        let p = attn::paged_decode_v1(&env32, DType::F16, 256, 24, 4, 2);
        assert_eq!(p.shape.smem, (128 / 32 / 2) * 256 * 4);
        assert_eq!(p.shape.grid, (24, 1, 1));
        assert_eq!(p.shape.block, (128, 1, 1));
    }

    #[test]
    fn attn_predicates_and_prefill_contract() {
        use super::attn;
        assert!(attn::paged_decode_ok(128, 32) && attn::paged_decode_ok(256, 16));
        assert!(!attn::paged_decode_ok(4, 32)); // legacy 小头回退 naive(v1_name 时代行为)
        assert!(!attn::paged_decode_ok(256, 8));
        assert!(attn::paged_prefill_ok(256, 32) && !attn::paged_prefill_ok(256, 16));
        assert!(!attn::paged_prefill_ok(64, 32));
        let env = OpEnv {
            hw: Hw {
                arch: crate::Arch::Sm86,
            },
            page: 32,
            head_dim: 256,
            grp: 6,
        };
        let p = attn::paged_prefill(&env, DType::F16, 256, 4, 24, 300);
        assert_eq!(p.name, "vllm_chunked_prefill_paged_attn_opt_f16_hd256");
        assert_eq!(p.shape.grid, (6, 4, 2)); // ceil(300/256)=2
        assert_eq!(p.shape.smem, (64 + 2 * 256 * 32 * 2) as u32);
    }

    #[test]
    fn fused_norm_rope_and_silu_contract() {
        use super::{attn, mlp};
        // q 链(27B 档):grid (1, 24, 1) × block 256,smem 1KB
        let p = attn::norm_rope(DType::F16, 1, 24, 256);
        assert_eq!(p.name, "owl_norm_rope_f16");
        assert_eq!(p.shape.grid, (1, 24, 1));
        assert_eq!(p.shape.block, (256, 1, 1));
        assert_eq!(p.shape.smem, 1024);
        // silu_and_mul:inter 17408 → 34 对 block
        let p = mlp::silu_and_mul(DType::F16, 17408);
        assert_eq!(p.name, "owl_silu_and_mul_f16");
        assert_eq!(p.shape.grid, ((((17408 + 1) / 2 + 255) / 256) as u32, 1, 1));
        assert_eq!(p.shape.block, (256, 1, 1));
    }

    #[test]
    fn elems_and_load_picks() {
        use super::{elems, load};
        assert_eq!(elems::narrow(DType::F16).name, "owl_narrow_strided_f16");
        assert_eq!(elems::concat(DType::F32).name, "owl_concat_rows_f32");
        assert_eq!(elems::rope(DType::F16, 40).shape.grid, (40, 1, 1));
        assert_eq!(elems::rope(DType::F16, 40).shape.block, (128, 1, 1));
        // embed(§58 刀④:block 1 → 512;一 token 一 block 不变)
        assert_eq!(elems::embed(DType::F32, 5).shape.grid, (5, 1, 1));
        assert_eq!(elems::embed(DType::F32, 5).shape.block, (512, 1, 1));
        // 行归约族的 smem 契约(§58 刀③):动态 smem ≥ ceil(block/32)·4
        let p = ops::rmsnorm(DType::F16, &[vec![4, 5120], vec![5120]]);
        assert_eq!(p.shape.block, (ROW_REDUCE_BLOCK, 1, 1));
        assert_eq!(p.shape.smem, row_reduce_smem(ROW_REDUCE_BLOCK));
        assert!(p.shape.smem >= p.shape.block.0.div_ceil(32) * 4);
        let p = ln::fused_add_rmsnorm(DType::F16, 4, 5120);
        assert_eq!(p.shape.block, (ROW_REDUCE_BLOCK, 1, 1));
        assert_eq!(p.shape.smem, row_reduce_smem(ROW_REDUCE_BLOCK));
        let p = load::ct_repack(5120 / 8 * 4, 64);
        assert_eq!(p.name, "owl_ct_repack_u32");
        assert_eq!(p.shape.grid, (5120 / 8 * 4 / 64, 32, 1));
        assert_eq!(p.shape.block, (32, 1, 1));
        assert_eq!(load::CT_REPACK.0, "load.ct_repack");
    }
}

// ============================================================================
// §6 marlin 家族臂(foreign;2026-10-12 Kernel 节点消灭收编)
// ============================================================================

pub mod marlin {
    use super::{DType, KernelPick, FOREIGN};

    /// W4A16 GEMM(四名同 runtime;shapes.len = **父数(out 不算)**:
    /// AWQ 6 父(xs,qw,sc,zs,ws,c_tmp)/ f16·bf16 5 父;bf16 由 dt 路由)
    pub fn w4a16(shapes: &[Vec<usize>], dt: DType) -> KernelPick {
        let name = if shapes.len() == 6 {
            crate::family::marlin::GEMM_W4A16_AWQ
        } else if dt == DType::BF16 {
            crate::family::marlin::GEMM_W4A16_BF16
        } else {
            crate::family::marlin::GEMM_W4A16
        };
        KernelPick {
            name,
            shape: FOREIGN,
        }
    }

    /// AWQ + 最终 C 写回 scale_silu epilogue（HC down；feat/marlin-epi）。
    pub fn w4a16_scale_silu() -> KernelPick {
        KernelPick {
            name: crate::family::marlin::GEMM_W4A16_AWQ_SCALE_SILU,
            shape: FOREIGN,
        }
    }

    /// W4A8 × AWQ GEMM(int8 激活 × kU4 零偏;W4A8 线 2026-10-16)。
    ///
    /// 与 [`w4a16`] 的区别**不在 dtype/父数**而在**语义**(激活已量化 +
    /// per-token 尺度)⇒ 由层侧显式声明新动作(`marlin.w4a8_awq`),
    /// 不在此按形状猜(猜测 = 两臂静默互换面)。
    pub fn w4a8_awq() -> KernelPick {
        KernelPick {
            name: crate::family::marlin::GEMM_W4A8_AWQ,
            shape: FOREIGN,
        }
    }
}
