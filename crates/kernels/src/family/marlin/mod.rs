//! Marlin W4A16(f16 激活 × u4 权重 × f16 scales)—— foreign-kernel 通道。
//!
//! 溯源:kernel/发射器 vendor 自 xinfer `crates/kernels/cuda/csrc/marlin`
//! (vLLM 增强版 Marlin 零 torch 解包;上游 IST-DASLab/marlin + Neural Magic,
//! Apache-2.0;SM86 调优,99KB 动态 smem)。移植裁决见
//! roadmap.local/f16-cublas-campaign.md §七 与 porting-workorders.md 工单 M。
//!
//! **布局契约**(upstream `marlin/__init__.py` Layer.pack 语义):
//! - A:row-major f16,`(m, k)`
//! - B:marlin-packed i32,`(k/16, n*16/8)`(tile-perm 打包,`repack::pack_marlin_b`)
//! - C:row-major f16,`(m, n)`
//! - scales:f16,`(k/groupsize, n)`(scale_perm 重排,`repack::pack_marlin_s`)
//! - workspace:零初始化 i32,长度 ≥ [`v2_workspace_len(n)`]
//! - c_tmp:f32 reduce 缓冲(本固化路径 use_fp32_reduce=false,不触碰;
//!   传空指针即可,长度公式 [`c_tmp_float_len_v2`] 留作升级用)
//! - groupsize:`-1`(per-channel)或 `128`
//!
//! **发射通道**:server foreign-kernel(虚拟核名 [`GEMM_W4A16`]/
//! [`GEMM_W4A16_AWQ`],槽序契约见下方常量文档)——与 cublas_gemm_f16
//! 同款,Launch 即唯一执行命令。
//!
//! 固化范围:no act-order / no bias / use_atomic_add=false /
//! use_fp32_reduce=false(g128 暗雷根治定谳,f16 全局 reduce 直写 C)。
//! W4A8(s8 族)变体在 .a 内保留,封装未引(需要时照 gemm_v2_raw 模式加);
//! AWQ(kU4 非对称,zp)已接([`gemm_v2_awq_raw`],2026-10-01 cyankiwi
//! Qwen3.8-27B-AWQ-INT4 装载线)。

use std::ffi::c_void;

/// foreign-kernel 虚拟核名(**字面量住址 = 本模块**;声明面 ops/ 与
/// client face/server runtime 一律经此 re-export 引用)
pub const GEMM_W4A16: &str = "marlin_gemm_w4a16";

/// foreign-kernel 虚拟核名(AWQ kU4 非对称臂;槽序 = GEMM_W4A16 的
/// scales 之后插 zeros,共 7 Block + 4 sz)
pub const GEMM_W4A16_AWQ: &str = "marlin_gemm_w4a16_awq";
/// AWQ + 最终 C 写回 scale_silu epilogue（隔离版 `libmarlin_epi.a`；HC down）。
pub const GEMM_W4A16_AWQ_SCALE_SILU: &str = "marlin_gemm_w4a16_awq_scale_silu";

/// foreign-kernel 虚拟核名(BF16 激活/输出 W4A16 臂;E5-DF3 同日十二:
/// 草稿路径 BF16 化,对齐 sglang 的 BF16 激活跑法。槽序与 GEMM_W4A16 一致,
/// is_bf16=true 走 kBFloat16 三族实例)
pub const GEMM_W4A16_BF16: &str = "marlin_gemm_w4a16_bf16";

/// 槽序契约(LaunchMsg.args;与 cublas.rs 文档同构):
/// `[T a, T b, T out, T scales, T workspace, T c_tmp, sz m, sz k, sz n, sz groupsize]`
/// workspace 须零初始化(≥ [`v2_workspace_len(n)] i32);c_tmp 可传零容量块
/// (本固化路径不触碰)。
pub const GEMM_W4A16_SLOTS: &str =
    "[T a, T b, T out, T scales, T ws, T c_tmp, sz m, sz k, sz n, sz groupsize]";

/// foreign-kernel 虚拟核名(**W4A8 × AWQ 非对称**:int8 激活 × kU4 零偏权重;
/// 槽序 = GEMM_W4A16_AWQ 的 zeros 之后插 a_scales,共 8 Block + 4 sz)
pub const GEMM_W4A8_AWQ: &str = "marlin_gemm_w4a8_awq";

/// W4A8 × AWQ 槽序契约(`a_scales` = per-token fp32 `[M,1]`;由激活量化核产出)
pub const GEMM_W4A8_AWQ_SLOTS: &str =
    "[T a, T b, T out, T scales, T zeros, T a_scales, T ws, T c_tmp, sz m, sz k, sz n, sz groupsize]";

/// foreign 分派谓词(server handle_launch 前置检查;cublas 同款)
pub fn is_foreign(name: &str) -> bool {
    name == GEMM_W4A16
        || name == GEMM_W4A16_AWQ
        || name == GEMM_W4A16_AWQ_SCALE_SILU
        || name == GEMM_W4A16_BF16
        || name == GEMM_W4A8_AWQ
}

pub const V2_ERR_NO_CONFIG: i32 = 3;
pub const V2_ERR_BAD_SHAPE: i32 = 4;
pub const V2_ERR_UNSUPPORTED_DEVICE: i32 = 5;

/// v2 workspace 长度(i32 个数):覆盖 host max_par=128 上限(n/64 列锁)。
pub fn v2_workspace_len(n: usize) -> usize {
    (n / 64) * 128
}

/// c_tmp 缓冲长度(f32 个数;use_fp32_reduce=true 路径才需要)。
pub fn c_tmp_float_len_v2(m: usize, sms: usize) -> usize {
    let m_block = (m.div_ceil(16) * 16).min(64);
    sms * m_block * 256
}

// ============================================================================
// F2 入参尺寸自证(家族面自证,不靠 FFI 越界才现形)
// ============================================================================

/// workspace **字节**下限(= `v2_workspace_len(n)` 个 i32)。
///
/// 门与内核同一公式(公式住本模块 = 唯一真源;server 侧不复制算式)。
pub fn v2_workspace_bytes(n: usize) -> usize {
    v2_workspace_len(n) * 4
}

/// c_tmp 槽位**字节**下限。
///
/// 固化路径 `use_fp32_reduce=false` **不触碰** c_tmp,而精确公式
/// [`c_tmp_float_len_v2`] 依赖运行时 m/sms(装载期不可知,故生产块只有
/// 1 个 word)⇒ 这里只守「槽位有实体」(≥ 1 word),防零容量块/空 alias;
/// 将来真启用 fp32-reduce 时,本函数与装载侧一起升到精确公式。
pub const C_TMP_MIN_BYTES: usize = 4;

/// F2 判决(纯):workspace 尺寸(`have` = 块账长)。
pub fn ws_size_check(n: usize, have: usize) -> Result<(), String> {
    let need = v2_workspace_bytes(n);
    if have < need {
        return Err(format!(
            "ws 块账长 {have} B < 需要 {need} B(v2_workspace_len({n})={} 个 i32)",
            v2_workspace_len(n)
        ));
    }
    Ok(())
}

/// F2 判决(纯):c_tmp 尺寸(`have` = 块账长;下限语义见 [`C_TMP_MIN_BYTES`])。
pub fn c_tmp_size_check(have: usize) -> Result<(), String> {
    if have < C_TMP_MIN_BYTES {
        return Err(format!(
            "c_tmp 块账长 {have} B < {C_TMP_MIN_BYTES} B(槽位须有实体;固化路径不触碰但不可为零容量)"
        ));
    }
    Ok(())
}

pub fn v2_err_str(err: i32) -> &'static str {
    match err {
        V2_ERR_NO_CONFIG => "no kernel config for this shape/dtype",
        V2_ERR_BAD_SHAPE => "invalid m/n/k/groupsize",
        V2_ERR_UNSUPPORTED_DEVICE => "device capability < 7.5 or query failed",
        _ => "see cudaGetErrorString(经 server 映射)",
    }
}

/// vLLM 增强 kernel 的 GEMM(裸指针;`stream` = cudaStream_t as usize,
/// `dev` = SM 数查询用 ordinal)。与 upstream 差异:vLLM 修正过的大 m
/// 发射循环、thread 配置自动搜索、sm_86 99KB 动态 smem。
///
/// # Safety
/// 指针须指向合法且长度匹配布局契约的设备内存;workspace 须零初始化
/// 且长度 ≥ [`v2_workspace_len(n)`]。
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_v2_raw(
    a: *const u16,
    b: *const i32,
    c: *mut u16,
    scales: *const u16,
    c_tmp: *const c_void,
    m: i32,
    n: i32,
    k: i32,
    workspace: *mut i32,
    groupsize: i32,
    dev: i32,
    stream: usize,
) -> Result<(), i32> {
    let err = marlin_gemm_v2_ffi(
        a as *const c_void,
        b as *const c_void,
        c as *mut c_void,
        c_tmp as *mut c_void,
        scales as *const c_void,
        m,
        n,
        k,
        workspace as *mut c_void,
        groupsize,
        dev,
        stream,
    );
    if err == 0 {
        Ok(())
    } else {
        Err(err)
    }
}

/// BF16 激活/输出变体(同 [`gemm_v2_raw`],is_bf16=true;E5-DF3 同日十二:
/// 草稿路径 BF16 化,对齐 sglang 的 BF16 激活跑法)。
///
/// # Safety
/// 同 [`gemm_v2_raw`]。
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_v2_raw_bf16(
    a: *const u16,
    b: *const i32,
    c: *mut u16,
    scales: *const u16,
    c_tmp: *const c_void,
    m: i32,
    n: i32,
    k: i32,
    workspace: *mut i32,
    groupsize: i32,
    dev: i32,
    stream: usize,
) -> Result<(), i32> {
    let err = marlin_gemm_v2_bf16_ffi(
        a as *const c_void,
        b as *const c_void,
        c as *mut c_void,
        c_tmp as *mut c_void,
        scales as *const c_void,
        m,
        n,
        k,
        workspace as *mut c_void,
        groupsize,
        dev,
        stream,
    );
    if err == 0 {
        Ok(())
    } else {
        Err(err)
    }
}

extern "C" {
    // csrc/marlin/marlin_host.cu(裸指针发射器;C ABI,零 torch)
    fn marlin_gemm_v2_ffi(
        a: *const c_void,
        b: *const c_void,
        c: *mut c_void,
        c_tmp: *mut c_void,
        b_scales: *const c_void,
        prob_m: i32,
        prob_n: i32,
        prob_k: i32,
        workspace: *mut c_void,
        group_size: i32,
        dev: i32,
        stream: usize,
    ) -> i32;

    // BF16 激活/输出臂(同 gemm_v2_ffi,is_bf16=true;E5-DF3 同日十二)
    fn marlin_gemm_v2_bf16_ffi(
        a: *const c_void,
        b: *const c_void,
        c: *mut c_void,
        c_tmp: *mut c_void,
        b_scales: *const c_void,
        prob_m: i32,
        prob_n: i32,
        prob_k: i32,
        workspace: *mut c_void,
        group_size: i32,
        dev: i32,
        stream: usize,
    ) -> i32;

    // AWQ(kU4 非对称)臂:b_zeros = pack_marlin_z 产物((k/g, n/8) i32,
    // scale_perm + n-interleave 已烘焙);其余契约与 gemm_v2_ffi 一致。
    fn marlin_gemm_v2_awq_cfg_ffi(
        a: *const c_void,
        b: *const c_void,
        c: *mut c_void,
        scales: *const c_void,
        zeros: *const c_void,
        m: i32,
        n: i32,
        k: i32,
        workspace: *mut c_void,
        groupsize: i32,
        dev: i32,
        stream: usize,
        thread_k: i32,
        thread_n: i32,
    ) -> i32;

    fn marlin_gemm_v2_awq_ffi(
        a: *const c_void,
        b: *const c_void,
        c: *mut c_void,
        c_tmp: *mut c_void,
        b_scales: *const c_void,
        b_zeros: *const c_void,
        prob_m: i32,
        prob_n: i32,
        prob_k: i32,
        workspace: *mut c_void,
        group_size: i32,
        dev: i32,
        stream: usize,
    ) -> i32;

    // W4A8 × AWQ **tile 可注**(只为台子:auto 之外扫实例化档;生产不用)
    fn marlin_gemm_v2_awq_w4a8_cfg_ffi(
        a: *const c_void,
        b: *const c_void,
        c: *mut c_void,
        b_scales: *const c_void,
        b_zeros: *const c_void,
        a_scales: *const c_void,
        prob_m: i32,
        prob_n: i32,
        prob_k: i32,
        workspace: *mut c_void,
        group_size: i32,
        dev: i32,
        stream: usize,
        thread_k: i32,
        thread_n: i32,
    ) -> i32;

    // 隔离版 Marlin（HC down）：最终 C 写回 f16(silu(f16(C*scale)))。
    // 独立 `libmarlin_epi.a` / `marlin_epi` 命名空间；原 AWQ 臂不变。
    fn marlin_epi_gemm_w4a16_awq_scale_silu_ffi(
        a: *const c_void,
        b: *const c_void,
        c: *mut c_void,
        c_tmp: *mut c_void,
        b_scales: *const c_void,
        b_zeros: *const c_void,
        prob_m: i32,
        prob_n: i32,
        prob_k: i32,
        workspace: *mut c_void,
        group_size: i32,
        dev: i32,
        stream: usize,
        scale: f32,
    ) -> i32;

    // W4A8 × AWQ(int8 激活 × kU4 零偏):A 已量化 + a_scales fp32[M,1];
    // c_tmp 由 host 自管(传空指针即可)
    fn marlin_gemm_v2_awq_w4a8_ffi(
        a: *const c_void,
        b: *const c_void,
        c: *mut c_void,
        c_tmp: *mut c_void,
        b_scales: *const c_void,
        b_zeros: *const c_void,
        a_scales: *const c_void,
        prob_m: i32,
        prob_n: i32,
        prob_k: i32,
        workspace: *mut c_void,
        group_size: i32,
        dev: i32,
        stream: usize,
        is_bf16: i32,
        w4a8_m8: i32,
    ) -> i32;
}

/// AWQ(kU4 非对称)GEMM(裸指针)。b_zeros 布局契约见
/// [`crate::family::marlin::repack::pack_marlin_z`];其余同 [`gemm_v2_raw`]。
///
/// # Safety
/// 指针须指向合法且长度匹配布局契约的设备内存;workspace 须零初始化
/// 且长度 ≥ [`v2_workspace_len(n)`];b_zeros 须 [`gemm_v2_awq_raw`] 契约
/// 布局(kU4 模板 has_zp=true 无条件解引用 zp 指针,nullptr = 非法地址)。
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_v2_awq_raw(
    a: *const u16,
    b: *const i32,
    c: *mut u16,
    scales: *const u16,
    zeros: *const i32,
    c_tmp: *const c_void,
    m: i32,
    n: i32,
    k: i32,
    workspace: *mut i32,
    groupsize: i32,
    dev: i32,
    stream: usize,
) -> Result<(), i32> {
    let err = marlin_gemm_v2_awq_ffi(
        a as *const c_void,
        b as *const c_void,
        c as *mut c_void,
        c_tmp as *mut c_void,
        scales as *const c_void,
        zeros as *const c_void,
        m,
        n,
        k,
        workspace as *mut c_void,
        groupsize,
        dev,
        stream,
    );
    if err == 0 {
        Ok(())
    } else {
        Err(err)
    }
}

/// **HC down scale_silu epilogue**（2026-12-10，隔离版）：与
/// [`gemm_v2_awq_raw`] 同契约，多一个 host `scale`；独立库/命名空间里的
/// kernel 在最终 C 写回做 `f16(silu(f16(C*scale)))`。
///
/// # Safety
/// 指针须指向合法且长度匹配布局契约的设备内存；workspace 须零初始化且长度
/// ≥ [`v2_workspace_len(n)`]；`scale` 仅影响最终 epilogue 数值。
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_v2_awq_scale_silu_raw(
    a: *const u16,
    b: *const i32,
    c: *mut u16,
    scales: *const u16,
    zeros: *const i32,
    c_tmp: *const c_void,
    m: i32,
    n: i32,
    k: i32,
    workspace: *mut i32,
    groupsize: i32,
    dev: i32,
    stream: usize,
    scale: f32,
) -> Result<(), i32> {
    let err = marlin_epi_gemm_w4a16_awq_scale_silu_ffi(
        a as *const c_void,
        b as *const c_void,
        c as *mut c_void,
        c_tmp as *mut c_void,
        scales as *const c_void,
        zeros as *const c_void,
        m,
        n,
        k,
        workspace as *mut c_void,
        groupsize,
        dev,
        stream,
        scale,
    );
    if err == 0 {
        Ok(())
    } else {
        Err(err)
    }
}

/// **配置可注**的 AWQ GEMM(2026-10-19;只为**台子**)—— 与 [`gemm_v2_awq_raw`]
/// 同路同契约,多两个 tile 旋钮(`thread_k`/`thread_n`;`-1` 等价 auto)。
///
/// 存在理由:auto 选择器只在 `small_batch_thread_configs` 里按优先级挑一档,
/// 而"m=1 的 4-bit GEMV"是否还有更肥的实例化档只能**实测**;
/// 生产**不用**这个口(避免两套规范)。
///
/// # Safety
/// 同 [`gemm_v2_awq_raw`]。
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_v2_awq_raw_cfg(
    a: *const u16,
    b: *const i32,
    c: *mut u16,
    scales: *const u16,
    zeros: *const i32,
    m: i32,
    n: i32,
    k: i32,
    workspace: *mut i32,
    groupsize: i32,
    dev: i32,
    stream: usize,
    thread_k: i32,
    thread_n: i32,
) -> Result<(), i32> {
    let err = marlin_gemm_v2_awq_cfg_ffi(
        a as *const c_void,
        b as *const c_void,
        c as *mut c_void,
        scales as *const c_void,
        zeros as *const c_void,
        m,
        n,
        k,
        workspace as *mut c_void,
        groupsize,
        dev,
        stream,
        thread_k,
        thread_n,
    );
    if err == 0 {
        Ok(())
    } else {
        Err(err)
    }
}

/// **配置可注**的 W4A8×AWQ GEMM(2026-11-01;只为**台子**)—— 与
/// [`gemm_v2_awq_w4a8_raw`] 同路同契约,多两个 tile 旋钮(`thread_k`/`thread_n`;
/// `-1` 等价 auto)。生产**不用**这个口(与 [`gemm_v2_awq_raw_cfg`] 同纪律:
/// auto 之外只允许实测台子扫档,避免两套规范)。
///
/// # Safety
/// 同 [`gemm_v2_awq_w4a8_raw`]。
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_v2_awq_w4a8_cfg_raw(
    a: *const i8,
    b: *const i32,
    c: *mut u16,
    scales: *const u16,
    zeros: *const i32,
    a_scales: *const f32,
    m: i32,
    n: i32,
    k: i32,
    workspace: *mut i32,
    groupsize: i32,
    dev: i32,
    stream: usize,
    thread_k: i32,
    thread_n: i32,
) -> Result<(), i32> {
    let err = marlin_gemm_v2_awq_w4a8_cfg_ffi(
        a as *const c_void,
        b as *const c_void,
        c as *mut c_void,
        scales as *const c_void,
        zeros as *const c_void,
        a_scales as *const c_void,
        m,
        n,
        k,
        workspace as *mut c_void,
        groupsize,
        dev,
        stream,
        thread_k,
        thread_n,
    );
    if err == 0 {
        Ok(())
    } else {
        Err(err)
    }
}

/// W4A8 × AWQ GEMM(裸指针):`a` = **int8 已量化激活**,`a_scales` = per-token
/// fp32 `[M,1]`(全局因子已折入);其余契约同 [`gemm_v2_awq_raw`]。
///
/// # Safety
/// 同 [`gemm_v2_awq_raw`];`a_scales` 须长度 ≥ m。
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_v2_awq_w4a8_raw(
    a: *const i8,
    b: *const i32,
    c: *mut u16,
    scales: *const u16,
    zeros: *const i32,
    a_scales: *const f32,
    c_tmp: *const c_void,
    m: i32,
    n: i32,
    k: i32,
    workspace: *mut i32,
    groupsize: i32,
    dev: i32,
    stream: usize,
    w4a8_m8: bool,
) -> Result<(), i32> {
    let err = marlin_gemm_v2_awq_w4a8_ffi(
        a as *const c_void,
        b as *const c_void,
        c as *mut c_void,
        c_tmp as *mut c_void,
        scales as *const c_void,
        zeros as *const c_void,
        a_scales as *const c_void,
        m,
        n,
        k,
        workspace as *mut c_void,
        groupsize,
        dev,
        stream,
        0, // is_bf16 = false(f16 档;bf16 档待接)
        if w4a8_m8 { 1 } else { 0 },
    );
    if err == 0 {
        Ok(())
    } else {
        Err(err)
    }
}

#[cfg(feature = "marlin")]
pub mod repack;

#[cfg(test)]
mod size_checks {
    //! F2 尺寸判决单测(纯;门/公式同源 —— 公式住本模块,server 侧不复制算式)
    use super::*;

    /// 够长放行 / 短一截拒(1040 的 workspace 实为 1040*4 B;少 1 B 即红)
    #[test]
    fn ws_need_is_the_kernel_formula() {
        let n = 4096usize;
        assert_eq!(v2_workspace_len(n), (n / 64) * 128);
        let need = v2_workspace_bytes(n);
        assert_eq!(need, v2_workspace_len(n) * 4);
        assert!(ws_size_check(n, need).is_ok());
        let e = ws_size_check(n, need - 1).unwrap_err();
        assert!(e.contains("ws 块账长"), "拒语须指名槽位与两边尺寸: {e}");
        assert!(ws_size_check(n, 0).is_err(), "零容量块应拒");
    }

    /// c_tmp 下限 = 1 word(生产块恰为 1 个 U32)
    #[test]
    fn c_tmp_floor_is_one_word() {
        assert_eq!(C_TMP_MIN_BYTES, 4);
        assert!(c_tmp_size_check(C_TMP_MIN_BYTES).is_ok());
        let e = c_tmp_size_check(0).unwrap_err();
        assert!(e.contains("c_tmp 块账长"), "拒语须指名槽位: {e}");
    }
}

// ============================================================================
// 后端能力面(W4A8 线,2026-10-16;C④-1)
// ============================================================================

/// **marlin 后端**(`QuantGemm` 契约的首个实现体)。
///
/// 能力真值 = 架构真值:Marlin 的设备码用 Ampere 原语(`cp.async` + `ldmatrix` + `mma.sync`),**消费级四代**里 sm86 / sm89 / sm120 答"支持",sm75(RTX 20 系)
/// 答"不支持";表外代际(数据中心卡等)按 `caps()` 的硬件事实回答。
/// **支持 ≠ 该卡已验证**:验证状态归试验台账,装错代际由装配期架构门拦截。
/// ⚠️ 三处 `match` **故意不写通配臂**:未来新增 `Arch` 变体时,
/// 编译器会在**这里**逼着作者明确表态(信条:响亮拒绝)。
pub struct MarlinBackend;

impl crate::QuantGemm for MarlinBackend {
    fn w4a16(&self, arch: crate::Arch) -> bool {
        match arch {
            crate::Arch::Sm75 => false,
            crate::Arch::Sm86 | crate::Arch::Sm89 | crate::Arch::Sm120 => true,
            // 表外代际:按硬件事实回答(能力 ≠ 已验证;装配期架构门兜底)
            crate::Arch::Other { .. } => arch.caps().cp_async,
        }
    }
    /// W4A8 = int8 激活 × int4 权重(需 int8 张量核,sm80+)
    fn w4a8(&self, arch: crate::Arch) -> bool {
        match arch {
            crate::Arch::Sm75 => false,
            crate::Arch::Sm86 | crate::Arch::Sm89 | crate::Arch::Sm120 => true,
            crate::Arch::Other { .. } => arch.caps().cp_async && arch.caps().int8_mma,
        }
    }
    fn moe_wna16(&self, arch: crate::Arch) -> bool {
        match arch {
            crate::Arch::Sm75 => false,
            crate::Arch::Sm86 | crate::Arch::Sm89 | crate::Arch::Sm120 => true,
            crate::Arch::Other { .. } => arch.caps().cp_async,
        }
    }
}

#[cfg(test)]
mod capability_tests {
    use super::*;
    use crate::{Arch, QuantGemm};

    /// 能力真值门:两档架构全支持;`dispatch` 指向 marlin 后端
    #[test]
    fn marlin_backend_capabilities() {
        let b = MarlinBackend;
        for a in [Arch::Sm86, Arch::Sm89] {
            assert!(b.w4a16(a), "w4a16 {a:?}");
            assert!(b.w4a8(a), "w4a8 {a:?}(int8 IMMA 需 sm80+)");
            assert!(b.moe_wna16(a), "moe_wna16 {a:?}");
        }
        assert!(
            crate::dispatch(Arch::Sm86).contains("marlin"),
            "dispatch 指向 marlin 后端"
        );
    }
}
