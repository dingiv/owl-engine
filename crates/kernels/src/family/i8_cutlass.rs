//! **视觉塔 int8 GEMM** 宿主面(CUTLASS 预编 `.a`;feature `cutlass-i8`)。
//!
//! 语义:`c[m,n] = x[m,k] · w[n,k]^T`,int8 入 / **int32** 出(反量化尾巴见
//! `owl_i8_gemm_deq_f16`)。A/B 角色:X 是 A(RowMajor)、W 是 B(ColumnMajor,
//! ld=k);写反会算出 `[n,m]` 转置,尾部 `m%128` 行恒 0 —— 已在台子上踩过。
//!
//! 符号来自 `crates/kernels/build.rs::build_i8_cutlass()` 预编的
//! `libowl_i8_cutlass.a`(**只**给该 TU 加 `$OWL_CUTLASS_INCLUDE`)。
//! feature 关闭时本模块仍存在,但 `gemm_c32` 响亮返回错误(不静默跳过)。

/// 外部算子名(foreign-kernel 通道;与 `.cu` 的 `extern "C"` 名逐字一致)。
pub const I8_GEMM_C32: &str = "owl_i8_gemm_c32";

#[cfg(feature = "cutlass-i8")]
extern "C" {
    /// 见 `cu/elems/i8_gemm_cutlass.cu`;返回 0 = 成功。
    fn owl_i8_gemm_c32(
        x: u64,
        w: u64,
        c: u64,
        m: i32,
        n: i32,
        k: i32,
        stream: u64,
    ) -> i32;
}

/// 发射 int8 GEMM(设备指针 + 当前流)。
///
/// `x`/`w`/`c` 是设备地址(`DeviceRes::resolve` 的结果),`stream` 是
/// `cudaStream_t` 的裸值。返回 `Err` = 构建期没开 `cutlass-i8` 或运行期
/// CUDA 报错(错误向上传播,不吞)。
#[cfg(feature = "cutlass-i8")]
pub fn gemm_c32(
    x: u64,
    w: u64,
    c: u64,
    m: usize,
    n: usize,
    k: usize,
    stream: u64,
) -> Result<(), String> {
    if m == 0 || n == 0 || k == 0 {
        return Err(format!("i8 gemm: 形状必须 > 0(得 m={m} n={n} k={k})"));
    }
    let (m32, n32, k32) = (m as i32, n as i32, k as i32);
    if m32 as usize != m || n32 as usize != n || k32 as usize != k {
        return Err(format!("i8 gemm: 形状超出 i32(m={m} n={n} k={k})"));
    }
    // SAFETY:三个指针由调用方从 DeviceRes 解析(设备地址),stream 是当前流;
    // 本函数不做任何设备生命周期决策(块由调用方持有)。
    let rc = unsafe { owl_i8_gemm_c32(x, w, c, m32, n32, k32, stream) };
    if rc != 0 {
        return Err(format!("i8 gemm: CUDA 错误码 {rc}(m={m} n={n} k={k})"));
    }
    Ok(())
}

/// feature 关闭时的响亮拒绝(调用方不该走到;走到了就是构建档错)。
/// 本二进制是否构建了 `cutlass-i8`（测试/预检用；false ⇒ 运行期响亮拒）。
pub const fn available() -> bool {
    cfg!(feature = "cutlass-i8")
}

#[cfg(not(feature = "cutlass-i8"))]
pub fn gemm_c32(
    _x: u64,
    _w: u64,
    _c: u64,
    m: usize,
    n: usize,
    k: usize,
    _stream: u64,
) -> Result<(), String> {
    Err(format!(
        "i8 gemm: 本二进制未构建 `cutlass-i8` feature(m={m} n={n} k={k});\
         构建时加 `--features cutlass-i8` 并设 OWL_CUTLASS_INCLUDE"
    ))
}
