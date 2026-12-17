//! cuBLAS 封装(f16 基线 F1;2026-09-26 自 backends/cuda 下沉至此)。
//!
//! 算子之家统一口径:外部算子库(cuBLAS/将来 cublasLt/FlashInfer)的
//! 封装住本 crate,server(backends/cuda)退回纯传输 —— 命令面
//! (`Command::Gemm`)不变,执行策略归算子层。
//!
//! 定盘:
//! - **f16 入出 + `CUBLAS_COMPUTE_32F` 累计**(f16 累计精度不够,禁用);
//! - 行主序映射(owl Linear 惯例 B [m,k] 行主序权重):
//!   `C_rm[T,n] = A[T,k] × W[n,k]^T` ⇔ 列主序 `gemm_ex(opA=T on W,
//!   lda=k)`;
//! - 懒初始化交调用方(第一次 gemm 前建句柄);句柄绑 COMPUTE 流,
//!   与 kernel 发射同流保序;
//! - **账外显存已知项**:workspace 池热稳态 ≈ 50 MiB(实测,见
//!   backends/cuda/README.md 显存记账;接 capture 前必须 warmup)。
//!
//! 层级纪律:本模块不依赖 owl-iface(错误 = String,server 侧映射
//! ModelError);裸指针入参(u64 设备地址),零 cudarc driver 泛型面。

#[cfg(feature = "cublas")]
use cudarc::cublas::{result as cb, sys, CudaBlas};
#[cfg(feature = "cublas")]
use cudarc::cublaslt::sys as lt;
#[cfg(feature = "cublas")]
use std::sync::Arc;

/// 外部算子名(foreign-kernel 通道):Launch 的核名以此标识外部库执行,
/// server 按名分派到本模块;不进 nvrtc 注册表,无 .cu 源。
///
/// **槽序契约**(LaunchMsg.args,与 .cu 核同构 —— 输出块固定末参前的
/// Block 序 + 类型化标量):
/// `[T a, T b, T out, sz m, sz k, sz n, sz nt]`(nt: 1 = owl Linear nt 形)。
pub const GEMM_F16: &str = "cublas_gemm_f16";

/// BF16 GEMM 外来核名(E5-DF3 同日十四;DFlash2 草稿非量化投影
/// kernel_projection/hidden_projection 消费;槽序契约同 GEMM_F16)
pub const GEMM_BF16: &str = "cublas_gemm_bf16";

/// **写列窗的 f16 GEMM**(W-2d;GGUF prefill 的 dequant+cuBLAS 臂):
/// 槽序 = `GEMM_F16` + `ldc` + `off` —— 把 tile 写进 `out` 的列窗
/// (`C = out + off·2B`,`ldc = out 行宽`)。计算用 **`CUBLAS_COMPUTE_16F` +
/// `TENSOR_OP`**(照 llama.cpp `ggml_cuda_op_mul_mat_cublas` 同代实现;
/// 见设计 §19.2)。
pub const GEMM_F16_DST: &str = "cublas_gemm_f16_dst";

/// **bias 进 epilogue 的 f16 GEMM**（2026-12-07；视觉塔 111 发 bias_add 的
/// 替代）。槽序 = `GEMM_F16` 在 `b` 后插 `bias`：
/// `[T a, T b, T bias, T out, sz m, sz k, sz n, sz nt]`。
///
/// 语义：`out[m,n] = a·b + bias[m]`（bias 沿 **n** 广播；与 row-major
/// 视图 `out[T,m] += bias[m]` 逐元素同 —— cuBLASLt `EPILOGUE_BIAS` 按 D 行
/// 广播）。`bias` = `[m]` F16（per-output-column）。
pub const GEMM_F16_BIAS: &str = "cublas_gemm_f16_bias";

/// **bias + GELU 进 epilogue 的 f16 GEMM**（2026-12-07；塔 MLP fc1 / merger fc1）。
/// 槽序同 [`GEMM_F16_BIAS`]；语义 = `gelu(a·b + bias[m])`。
/// ⚠️ cuBLASLt 的 GELU = **erf 精确式**（Qwen4 塔 MLP 配置是 tanh 近似；
/// 两者差 ≤3e-4，f16 舍入量级；merger 本来就是 erf ⇒ 逐语义精确）。
pub const GEMM_F16_GELU_BIAS: &str = "cublas_gemm_f16_gelu_bias";

/// **FP8(e4m3) GEMM + bias epilogue**（2026-12-11；视觉塔 fp8 档）。
///
/// 槽序 = `GEMM_F16_BIAS` + 末位 `alpha`（f32）：
/// `[T a(e4m3), T b(e4m3), T bias(f16), T out(f16), sz m, sz k, sz n, f32 alpha]`。
/// 语义：`out[m,n] = alpha · a·b + bias[m]`；`alpha = sA·sW`（两个固定量程的
/// 乘积，host 标量）—— **不设 A/B scale 指针**（e4m3 是浮点格式，量程只影响
/// 钳位/次正规，不影响正常数的相对精度）。
pub const GEMM_FP8_BIAS: &str = "cublas_gemm_fp8_bias";

/// **FP8(e4m3) GEMM + bias + GELU(erf) epilogue**（槽序同 [`GEMM_FP8_BIAS`]）。
pub const GEMM_FP8_GELU_BIAS: &str = "cublas_gemm_fp8_gelu_bias";

/// foreign 分派谓词(server handle_launch 前置检查)
pub fn is_foreign(name: &str) -> bool {
    name == GEMM_F16
        || name == GEMM_BF16
        || name == GEMM_F16_DST
        || name == GEMM_F16_BIAS
        || name == GEMM_F16_GELU_BIAS
}

#[cfg(feature = "cublas")]
pub struct OwlCublas {
    blas: CudaBlas,
}

#[cfg(feature = "cublas")]
impl OwlCublas {
    /// 私有工作区预绑(C1 刀1.5 律:捕获期 gemv splitK 不走池分配,
    /// 免 MEM_ALLOC/FREE 节点;调用方保证 ws 生命周期 ≥ 句柄)
    pub fn set_workspace(&self, ptr: u64, bytes: usize) -> Result<(), String> {
        let r = unsafe { sys::cublasSetWorkspace_v2(*self.sys_handle(), ptr as *mut _, bytes) };
        if r != sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            return Err(format!("SetWorkspace r={r:?}"));
        }
        Ok(())
    }

    /// 裸句柄(刀1.5:server 侧 cublasSetWorkspace 预绑用)
    pub fn sys_handle(&self) -> &sys::cublasHandle_t {
        self.blas.handle()
    }

    /// 句柄创建并绑流(cublasSetStream;GEMM 与该流上 kernel 同序)
    pub fn new(stream: Arc<cudarc::driver::CudaStream>) -> Result<Self, String> {
        CudaBlas::new(stream)
            .map(|blas| Self { blas })
            .map_err(|e| format!("cublas init: {e:?}"))
    }

    /// f16 GEMM:nt=true(owl Linear)C[T,n] = A[T,k]×W[m,k]^T;
    /// nt=false:C[T,n] = A[T,k]×B[k,n]。A/B/out = 设备地址(u64)。
    /// 参数口径:m = n_out(权重行)/ n = T(token 数;cm 映射的 C 列)。
    /// fire-and-forget(排队即返回;COMPUTE 流保序)。
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f16(
        &self,
        a: u64,
        b: u64,
        out: u64,
        m: usize,
        k: usize,
        n: usize,
        nt: bool,
    ) -> Result<(), String> {
        // 行主序 → 列主序映射:out_cm[m, n] = op(b) · op(a)
        // nt=true(owl Linear):B=W [m,k] rm = cm [k,m],transa=T(lda=k)→ [m,k];
        // nt=false:B [k,n] rm = cm [n,k],transa=N(**lda=m = 特征数**——
        //   2026-09-26 二修:原 lda=n(token)=1 < cm 行数 → INVALID_VALUE;
        //   前版误用 T/ld=k → ILLEGAL_ADDRESS。两次都是非 nt 分支,B 操作数
        //   的列主序重解释 cm [m,k] 的前导维 = m,不是 k 也不是 token 数)
        let (transa, lda) = if nt {
            (sys::cublasOperation_t::CUBLAS_OP_T, k as i32)
        } else {
            (sys::cublasOperation_t::CUBLAS_OP_N, m as i32)
        };
        let b_ptr = b; // cublas A 操作数 = 权重(nt)/B 矩阵
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        let r = unsafe {
            cb::gemm_ex(
                *self.blas.handle(),
                transa,
                sys::cublasOperation_t::CUBLAS_OP_N,
                m as i32,
                n as i32,
                k as i32,
                &alpha as *const f32 as *const _,
                b_ptr as *const _,
                sys::cudaDataType::CUDA_R_16F,
                lda,
                a as *const _,
                sys::cudaDataType::CUDA_R_16F,
                k as i32,
                &beta as *const f32 as *const _,
                out as *mut _,
                sys::cudaDataType::CUDA_R_16F,
                m as i32,
                sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
        };
        r.map_err(|e| format!("gemm_ex: {e:?}"))
    }

    /// **写列窗 f16 GEMM**(W-2d;GGUF prefill 的 dequant+cuBLAS 臂)。
    ///
    /// 与 [`Self::gemm_f16`] 同式,差别两处:
    /// ① `out_ptr = out + off_elems·2B`、`ldc = ldc` ⇒ 写进 `y[:, off..]`
    ///    (一个输出由多个分块核拼出来,`Op::CallDst` 提供 dest);
    /// ② 计算档 **`CUBLAS_COMPUTE_16F` + `CUBLAS_GEMM_DEFAULT_TENSOR_OP`**
    ///    —— 照上游同代 `ggml_cuda_op_mul_mat_cublas`(设计 §19.2),精度换速度。
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f16_dst(
        &self,
        a: u64,
        b: u64,
        out: u64,
        m: usize,
        k: usize,
        n: usize,
        nt: bool,
        ldc: usize,
        off_elems: usize,
    ) -> Result<(), String> {
        let (transa, lda) = if nt {
            (sys::cublasOperation_t::CUBLAS_OP_T, k as i32)
        } else {
            (sys::cublasOperation_t::CUBLAS_OP_N, m as i32)
        };
        let b_ptr = b; // cublas A 操作数 = 权重(nt)
        let c_ptr = (out as usize + off_elems * 2) as u64;
        // ⚠️ **f32 累加**(上游同代用 `CUBLAS_COMPUTE_16F`;本仓实测该档在真实
        // 激活量级下会溢出/失真 —— 27B chunk=512 首 token 变垃圾,而 m=128 正常;
        // 门内温和激活测不出)。f16 输入 × f32 累加仍是张量核路径,先保正确。
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        let r = unsafe {
            cb::gemm_ex(
                *self.blas.handle(),
                transa,
                sys::cublasOperation_t::CUBLAS_OP_N,
                m as i32,
                n as i32,
                k as i32,
                &alpha as *const f32 as *const _,
                b_ptr as *const _,
                sys::cudaDataType::CUDA_R_16F,
                lda,
                a as *const _,
                sys::cudaDataType::CUDA_R_16F,
                k as i32,
                &beta as *const f32 as *const _,
                c_ptr as *mut _,
                sys::cudaDataType::CUDA_R_16F,
                ldc as i32,
                sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        };
        r.map_err(|e| format!("gemm_ex(dst): {e:?}"))
    }

    /// BF16 GEMM(E5-DF3 同日十四):与 gemm_f16 同式,A/B/out =
    /// CUDA_R_16BF,累计 CUBLAS_COMPUTE_32F(sglang bf16 同款口径)。
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16(
        &self,
        a: u64,
        b: u64,
        out: u64,
        m: usize,
        k: usize,
        n: usize,
        nt: bool,
    ) -> Result<(), String> {
        let (transa, lda) = if nt {
            (sys::cublasOperation_t::CUBLAS_OP_T, k as i32)
        } else {
            (sys::cublasOperation_t::CUBLAS_OP_N, m as i32)
        };
        let b_ptr = b;
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        let r = unsafe {
            cb::gemm_ex(
                *self.blas.handle(),
                transa,
                sys::cublasOperation_t::CUBLAS_OP_N,
                m as i32,
                n as i32,
                k as i32,
                &alpha as *const f32 as *const _,
                b_ptr as *const _,
                sys::cudaDataType::CUDA_R_16BF,
                lda,
                a as *const _,
                sys::cudaDataType::CUDA_R_16BF,
                k as i32,
                &beta as *const f32 as *const _,
                out as *mut _,
                sys::cudaDataType::CUDA_R_16BF,
                m as i32,
                sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
        };
        r.map_err(|e| format!("gemm_ex bf16: {e:?}"))
    }
}

// ============================================================================
// cuBLASLt（bias epilogue；2026-12-07）
// ============================================================================

/// **cuBLASLt 计划**（每 `(m,k,n,nt)` 一份）：矩阵布局/操作描述符 + 启发式 algo。
///
/// 为什么要缓存：`cublasLtMatmulAlgoGetHeuristic` 是 **host 侧搜索**
/// （~0.1–1 ms），逐发调用会吃掉融合省下的全部收益；描述符创建也是 host
/// malloc。同一张图里只有 ~5 种形状 ⇒ 按形状缓存，bias 指针逐发 set。
#[cfg(feature = "cublas")]
struct LtPlan {
    op: lt::cublasLtMatmulDesc_t,
    a: lt::cublasLtMatrixLayout_t,
    b: lt::cublasLtMatrixLayout_t,
    c: lt::cublasLtMatrixLayout_t,
    algo: lt::cublasLtMatmulAlgo_t,
    /// 该 algo 需要的 workspace（≤ 构造期上限；实际传入 runtime 的 4 MiB 槽）
    ws: usize,
}

#[cfg(feature = "cublas")]
impl Drop for LtPlan {
    fn drop(&mut self) {
        unsafe {
            let _ = lt::cublasLtMatmulDescDestroy(self.op);
            let _ = lt::cublasLtMatrixLayoutDestroy(self.a);
            let _ = lt::cublasLtMatrixLayoutDestroy(self.b);
            let _ = lt::cublasLtMatrixLayoutDestroy(self.c);
        }
    }
}

/// cuBLASLt 句柄 + 形状计划缓存（**server 线程独占**；见 `unsafe impl Send`）。
#[cfg(feature = "cublas")]
pub struct CublasLt {
    handle: lt::cublasLtHandle_t,
    stream: lt::cudaStream_t,
    /// 键含 **epilogue** 与 **A/B 数据类型**（f16/fp8 是两套布局；
    /// BIAS / GELU_BIAS 是两张不同计划）
    plans: std::collections::HashMap<(usize, usize, usize, bool, u32, u8), LtPlan>,
    /// FIFO 驱逐序（形状数 = O(不同 token 数)；上限防描述符泄漏）
    order: std::collections::VecDeque<(usize, usize, usize, bool, u32, u8)>,
}

/// SAFETY：句柄/描述符只在 `CublasRuntime`（server 单线程 actor）内使用；
/// cudarc 的 raw handle 类型不带 Send，但运行时整体是单线程独占的。
#[cfg(feature = "cublas")]
unsafe impl Send for CublasLt {}

#[cfg(feature = "cublas")]
impl CublasLt {
    /// 计划缓存上限（每项 4 个描述符；远大于单图形状数）
    const MAX_PLANS: usize = 64;

    /// `stream` = CUstream 的裸地址（cudarc driver 与本 crate 的 cublasLt
    /// 绑定各有一套 `CUstream_st` 别名，故收 u64 由本函数转）。
    pub fn new(stream: u64) -> Result<Self, String> {
        let stream = stream as usize as lt::cudaStream_t;
        Self::new_raw(stream)
    }

    fn new_raw(stream: lt::cudaStream_t) -> Result<Self, String> {
        let mut h: lt::cublasLtHandle_t = std::ptr::null_mut();
        let st = unsafe { lt::cublasLtCreate(&mut h) };
        if st != lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            return Err(format!("cublasLtCreate: {st:?}"));
        }
        Ok(Self {
            handle: h,
            stream,
            plans: std::collections::HashMap::new(),
            order: std::collections::VecDeque::new(),
        })
    }

    fn set_u32(
        op: lt::cublasLtMatmulDesc_t,
        attr: lt::cublasLtMatmulDescAttributes_t,
        v: u32,
    ) -> Result<(), String> {
        let st = unsafe {
            lt::cublasLtMatmulDescSetAttribute(
                op,
                attr,
                &v as *const u32 as *const core::ffi::c_void,
                std::mem::size_of::<u32>(),
            )
        };
        if st != lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            return Err(format!("MatmulDescSetAttribute({attr:?}): {st:?}"));
        }
        Ok(())
    }

    /// 形状计划（缓存）；`nt` 语义与 `gemm_f16` 同（1 = owl Linear nt）。
    #[allow(clippy::too_many_arguments)] // cuBLASLt 计划键 + 工作区大小均需显式传入
    fn plan(
        &mut self,
        m: usize,
        k: usize,
        n: usize,
        nt: bool,
        epilogue: u32,
        dt: u8,
        ws_bytes: usize,
    ) -> Result<&LtPlan, String> {
        let key = (m, k, n, nt, epilogue, dt);
        if !self.plans.contains_key(&key) {
            if self.order.len() >= Self::MAX_PLANS {
                if let Some(old) = self.order.pop_front() {
                    self.plans.remove(&old); // Drop ⇒ 销毁描述符
                }
            }
            let p = self.make_plan(m, k, n, nt, epilogue, dt, ws_bytes)?;
            self.plans.insert(key, p);
            self.order.push_back(key);
        }
        self.plans
            .get(&key)
            .ok_or_else(|| "cublasLt plan 缓存未命中（内部不变量失守）".to_string())
    }

    /// 与 `OwlCublas::gemm_f16` **逐位同构**的布局映射（cm 重解释）：
    /// - `A` = 权重（nt：内存 `[k, m]`、transa=T、ld=k；非 nt：`[m, k]`、ld=m）；
    /// - `B` = 激活 `a [T, k]` rm = cm `[k, T]`（transb=N、ld=k）；
    /// - `C/D` = out `[T, m]` rm = cm `[m, T]`（ld=m）。
    ///   唯一的语义增量 = `EPILOGUE_BIAS`（bias 沿 D 的 **行** 广播 = 输出列）。
    #[allow(clippy::too_many_arguments)] // 与 plan 缓存键及工作区契约一一对应
    fn make_plan(
        &self,
        m: usize,
        k: usize,
        n: usize,
        nt: bool,
        epilogue: u32,
        dt: u8,
        ws_bytes: usize,
    ) -> Result<LtPlan, String> {
        use lt::cublasLtMatmulDescAttributes_t as A;
        unsafe {
            let mut op: lt::cublasLtMatmulDesc_t = std::ptr::null_mut();
            let st = lt::cublasLtMatmulDescCreate(
                &mut op,
                lt::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                lt::cudaDataType_t::CUDA_R_32F,
            );
            if st != lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                return Err(format!("MatmulDescCreate: {st:?}"));
            }
            // transa/transb：cublasOperation_t 值（N=0，T=1）
            let ta: u32 = u32::from(nt);
            let tb: u32 = 0;
            let epi: u32 = epilogue;
            for (attr, v) in [
                (A::CUBLASLT_MATMUL_DESC_TRANSA, ta),
                (A::CUBLASLT_MATMUL_DESC_TRANSB, tb),
                (A::CUBLASLT_MATMUL_DESC_EPILOGUE, epi),
            ] {
                if let Err(e) = Self::set_u32(op, attr, v) {
                    let _ = lt::cublasLtMatmulDescDestroy(op);
                    return Err(e);
                }
            }
            // dt：0 = f16（A/B 同宽 2B）；1 = fp8 e4m3（1B，仅 A/B；C/D 仍 f16）
            let ab_dt = if dt == 1 {
                lt::cudaDataType_t::CUDA_R_8F_E4M3
            } else {
                lt::cudaDataType_t::CUDA_R_16F
            };
            // A/B 用 `ab_dt`（f16 或 fp8）；**C/D 恒 f16**（fp8 只进不出）。
            let mk = |dtype: lt::cudaDataType_t,
                      rows: u64,
                      cols: u64,
                      ld: i64|
             -> Result<lt::cublasLtMatrixLayout_t, String> {
                let mut d: lt::cublasLtMatrixLayout_t = std::ptr::null_mut();
                let st = lt::cublasLtMatrixLayoutCreate(&mut d, dtype, rows, cols, ld);
                if st != lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                    return Err(format!("MatrixLayoutCreate({rows}x{cols},ld={ld}): {st:?}"));
                }
                Ok(d)
            };
            let (a_rows, a_cols, a_ld) = if nt {
                (k as u64, m as u64, k as i64)
            } else {
                (m as u64, k as u64, m as i64)
            };
            let (a_desc, b_desc, c_desc) = match (
                mk(ab_dt, a_rows, a_cols, a_ld),
                mk(ab_dt, k as u64, n as u64, k as i64),
                mk(lt::cudaDataType_t::CUDA_R_16F, m as u64, n as u64, m as i64),
            ) {
                (Ok(a), Ok(b), Ok(c)) => (a, b, c),
                (a, b, c) => {
                    let _ = (
                        a.map(|x| lt::cublasLtMatrixLayoutDestroy(x)),
                        b.map(|x| lt::cublasLtMatrixLayoutDestroy(x)),
                        c.map(|x| lt::cublasLtMatrixLayoutDestroy(x)),
                    );
                    let _ = lt::cublasLtMatmulDescDestroy(op);
                    return Err("cublasLt MatrixLayoutCreate 失败".into());
                }
            };
            let mut pref: lt::cublasLtMatmulPreference_t = std::ptr::null_mut();
            let st = lt::cublasLtMatmulPreferenceCreate(&mut pref);
            if st != lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                let _ = lt::cublasLtMatmulDescDestroy(op);
                for d in [a_desc, b_desc, c_desc] {
                    let _ = lt::cublasLtMatrixLayoutDestroy(d);
                }
                return Err(format!("MatmulPreferenceCreate: {st:?}"));
            }
            let ws_limit = ws_bytes as u64;
            let st = lt::cublasLtMatmulPreferenceSetAttribute(
                pref,
                lt::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                &ws_limit as *const u64 as *const core::ffi::c_void,
                std::mem::size_of::<u64>(),
            );
            if st != lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                let _ = lt::cublasLtMatmulPreferenceDestroy(pref);
                let _ = lt::cublasLtMatmulDescDestroy(op);
                for d in [a_desc, b_desc, c_desc] {
                    let _ = lt::cublasLtMatrixLayoutDestroy(d);
                }
                return Err(format!("PreferenceSetAttribute: {st:?}"));
            }
            let mut res: lt::cublasLtMatmulHeuristicResult_t = std::mem::zeroed();
            let mut got: core::ffi::c_int = 0;
            let st = lt::cublasLtMatmulAlgoGetHeuristic(
                self.handle,
                op,
                a_desc,
                b_desc,
                c_desc,
                c_desc,
                pref,
                1,
                &mut res,
                &mut got,
            );
            let _ = lt::cublasLtMatmulPreferenceDestroy(pref);
            if st != lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS
                || got < 1
                || res.state != lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS
            {
                let _ = lt::cublasLtMatmulDescDestroy(op);
                for d in [a_desc, b_desc, c_desc] {
                    let _ = lt::cublasLtMatrixLayoutDestroy(d);
                }
                return Err(format!(
                    "AlgoGetHeuristic: status={st:?} got={got} algo_state={:?}",
                    res.state
                ));
            }
            Ok(LtPlan {
                op,
                a: a_desc,
                b: b_desc,
                c: c_desc,
                algo: res.algo,
                ws: res.workspaceSize,
            })
        }
    }

    /// `out[m,n] = a·b + bias[m]`（bias 逐发 set；algo/布局走形状缓存）。
    ///
    /// `ws`/`ws_bytes` = runtime 预钉的私有工作区（与 cublas 句柄共用 4 MiB）。
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f16_bias(
        &mut self,
        a: u64,
        b: u64,
        bias: u64,
        out: u64,
        m: usize,
        k: usize,
        n: usize,
        nt: bool,
        gelu: bool,
        ws: u64,
        ws_bytes: usize,
    ) -> Result<(), String> {
        let handle = self.handle;
        let stream = self.stream;
        let epilogue: u32 = if gelu {
            lt::cublasLtEpilogue_t::CUBLASLT_EPILOGUE_GELU_BIAS as u32
        } else {
            lt::cublasLtEpilogue_t::CUBLASLT_EPILOGUE_BIAS as u32
        };
        let p = self.plan(m, k, n, nt, epilogue, 0, ws_bytes)?;
        if p.ws > ws_bytes {
            return Err(format!(
                "cublasLt algo 需要 {} B workspace > 预钉 {ws_bytes} B",
                p.ws
            ));
        }
        unsafe {
            let st = lt::cublasLtMatmulDescSetAttribute(
                p.op,
                lt::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                &bias as *const u64 as *const core::ffi::c_void,
                std::mem::size_of::<u64>(),
            );
            if st != lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                return Err(format!("BIAS_POINTER: {st:?}"));
            }
            let alpha: f32 = 1.0;
            let beta: f32 = 0.0;
            let ws_ptr = if ws == 0 {
                std::ptr::null_mut()
            } else {
                ws as *mut core::ffi::c_void
            };
            // ⚠️ 操作数序与 `gemm_ex` 对齐：**A = 权重**（`b` 形参，transa=T），
            // **B = 激活**（`a` 形参，transb=N）。反了不会报错 —— 会拿权重当
            // 激活算出同形状垃圾（2026-12-07 数值门抓到）。
            let st = lt::cublasLtMatmul(
                handle,
                p.op,
                &alpha as *const f32 as *const core::ffi::c_void,
                b as *const core::ffi::c_void,
                p.a,
                a as *const core::ffi::c_void,
                p.b,
                &beta as *const f32 as *const core::ffi::c_void,
                out as *const core::ffi::c_void,
                p.c,
                out as *mut core::ffi::c_void,
                p.c,
                &p.algo,
                ws_ptr,
                ws_bytes,
                stream,
            );
            if st != lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                return Err(format!("cublasLtMatmul: {st:?}"));
            }
        }
        Ok(())
    }

    /// **FP8(e4m3) GEMM + bias[+gelu] epilogue**（2026-12-11；视觉塔 fp8 档）。
    ///
    /// 布局同 [`Self::gemm_f16_bias`]（A = 权重 `[m,k]`、B = 激活 `[n,k]`、
    /// C/D = `[m,n]`），A/B 换成 e4m3（1B）；`alpha` = 两个固定量程的乘积
    /// （host 标量），**不设 A/B scale 指针**。
    ///
    /// # Safety 语义
    /// 越界值由 .cu 侧 SATFINITE 钳到 ±448（广播前），量化乘数由调用方给；
    /// 本函数不做数值校验（与 f16 臂同律：错误只可能是形状/句柄）。
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_fp8_bias(
        &mut self,
        a: u64,
        b: u64,
        bias: u64,
        out: u64,
        m: usize,
        k: usize,
        n: usize,
        alpha: f32,
        gelu: bool,
        ws: u64,
        ws_bytes: usize,
    ) -> Result<(), String> {
        let handle = self.handle;
        let stream = self.stream;
        let epilogue: u32 = if gelu {
            lt::cublasLtEpilogue_t::CUBLASLT_EPILOGUE_GELU_BIAS as u32
        } else {
            lt::cublasLtEpilogue_t::CUBLASLT_EPILOGUE_BIAS as u32
        };
        let p = self.plan(m, k, n, true, epilogue, 1, ws_bytes)?;
        if p.ws > ws_bytes {
            return Err(format!(
                "cublasLt(fp8) algo 需要 {} B workspace > 预钉 {ws_bytes} B",
                p.ws
            ));
        }
        unsafe {
            let st = lt::cublasLtMatmulDescSetAttribute(
                p.op,
                lt::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                &bias as *const u64 as *const core::ffi::c_void,
                std::mem::size_of::<u64>(),
            );
            if st != lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                return Err(format!("BIAS_POINTER(fp8): {st:?}"));
            }
            let beta: f32 = 0.0;
            let ws_ptr = if ws == 0 {
                std::ptr::null_mut()
            } else {
                ws as *mut core::ffi::c_void
            };
            // 操作数序同 f16 臂：**A = 权重**（`b` 形参）、**B = 激活**（`a`）。
            let st = lt::cublasLtMatmul(
                handle,
                p.op,
                &alpha as *const f32 as *const core::ffi::c_void,
                b as *const core::ffi::c_void,
                p.a,
                a as *const core::ffi::c_void,
                p.b,
                &beta as *const f32 as *const core::ffi::c_void,
                out as *const core::ffi::c_void,
                p.c,
                out as *mut core::ffi::c_void,
                p.c,
                &p.algo,
                ws_ptr,
                ws_bytes,
                stream,
            );
            if st != lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                return Err(format!("cublasLtMatmul(fp8): {st:?}"));
            }
        }
        Ok(())
    }
}

#[cfg(feature = "cublas")]
impl Drop for CublasLt {
    fn drop(&mut self) {
        unsafe {
            let _ = lt::cublasLtDestroy(self.handle);
        }
    }
}
