//! **冷专家的 CPU 计算档**（2026-12-07；对标 Strata 的 CPU share）。
//!
//! ## 为什么要有它（这是"20G 卡为什么能跑赢 PCIe"的答案）
//!
//! Strata 的 `include/strata/prefill/share_rules.hpp` 写得很直白：
//!
//! > "The share hands the idle CPU pool experts the GPU would otherwise stream over PCIe.
//! >  … a chunk of 1-3K tokens routes to nearly every expert of every layer, so with half the
//!  experts resident **one pass over the rest at the link's speed is its floor** … and the
//!  **CPU share takes part of that pass**: prompt speed **+151% at 1K**, +45% at 2K (TTFT
//!  1.07 → 0.74 s) … "
//!
//! 也就是说：同样 20G 卡、同样缺一半专家，Strata 把"本层缺的那批专家里、每个只被
//! 1~32 个 token 命中的那些"**交给空闲的 CPU 核去算**（权重就在锁页 host 里，CPU 读
//! 内存，零 PCIe），GPU 同时继续算它手上的活；**CPU 不是摆设，它参与前填**。
//!
//! owl 之前没有这条路径 —— 缺的专家只能搬（PCIe 读 + VRAM 写 + GEMM 再读），
//! 冷档的那 61% 全在这里。本文件就是那条路径的第一块：**单个 AWQ-INT4 专家的 CPU 前向**
//! （gate/up → silu·mul → down），语义与 GPU 核同（反量化口径逐字照 `cu/elems/moe_expert_w4a16.cu`）。
//!
//! ## 数值口径
//!
//! GPU 用 `f16` 张量核 + `f32` 累加；这里用 `f32` 反量化 + `f32` 累加 ⇒ **不是逐位一致**
//! （差异 ~1e-3 量级，与 fp16 舍入同阶）。所以冷专家的结果要和 GPU 结果**按容差合并**，
//! 且这条路径只对"少量 token 命中的尾巴专家"启用（Strata 的 32-token 门）。
//!
//! ## 线程
//!
//! 按**输出行**切 rayon（行间无依赖；同一行的列归约是串行 f32 累加 ⇒ 结果与线程数无关、
//! 可复现）。
//!
//! ## 落位（临时）
//!
//! AVX2 f32/int8 核最终搬到 `crates/backends/cpu/src/moe/`；当前开发阶段先留在
//! models，接口保持“raw slice 输入、零 models 类型依赖”，搬迁时只换模块路径。

use rayon::prelude::*;

#[cfg(target_arch = "x86_64")]
unsafe extern "C" {
    /// C AVX2/FMA kernel: `m` 激活行共享**一次权重读**（`cpu_avx2.c`）；
    /// `y[a*y_stride + (r-r0)]`。0 = ok, -1 = bad geometry。
    fn owl_awq_gemv_i8_rows_m(
        w: *const u8,
        scale: *const u16,
        zp: *const u32,
        rows: i32,
        cols: i32,
        qx: *const *const i8,
        xs: *const *const f32,
        xsum: *const *const i32,
        m: i32,
        r0: i32,
        r1: i32,
        y: *const *mut f32,
    ) -> i32;

    /// C AVX2/FMA row-range kernel (`cpu_avx2.c`); 0 = ok, -1 = bad geometry.
    fn owl_awq_gemv_i8_range(
        w: *const u8,
        scale: *const u16,
        zp: *const u32,
        rows: i32,
        cols: i32,
        qx: *const i8,
        xs: *const f32,
        xsum: *const i32,
        r0: i32,
        r1: i32,
        y: *mut f32,
    ) -> i32;
}

/// 一段 pinned host 内存（`host_alloc` 的返回地址）。
///
/// `ptr` 用 `usize` 而不是裸指针：`CpuJob` 要跨线程发送，裸指针不实现
/// `Send`；生命周期由 owner（`PagedExpertLayer`）保证，view 只在 owner
/// 存活期间构造。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostRegion {
    pub ptr: usize,
    pub bytes: usize,
}

impl HostRegion {
    fn bytes_at(&self, off: usize, len: usize, what: &str) -> Result<&[u8], String> {
        if self.ptr == 0 {
            return Err(format!("AwqHostPtrs: {what} 段地址为空"));
        }
        let end = off
            .checked_add(len)
            .ok_or_else(|| format!("AwqHostPtrs: {what} 偏移溢出"))?;
        if end > self.bytes {
            return Err(format!(
                "AwqHostPtrs: {what} 越界（off={off} len={len} bytes={}）",
                self.bytes
            ));
        }
        let p = self
            .ptr
            .checked_add(off)
            .ok_or_else(|| format!("AwqHostPtrs: {what} 指针偏移溢出"))?;
        // SAFETY: owner 在进程生命周期内常驻；区间已按 `bytes` 校验；
        // `ptr` 来自 cudaHostAlloc，读端只读。
        Ok(unsafe { std::slice::from_raw_parts(p as *const u8, len) })
    }
}

/// **AWQ host bank 的 CPU 视图**（P0；2026-12-08）。
///
/// 每层一份，九个段都指向 `build_awq` 的 pinned host store；按 expert 切片
/// 后直接构造 [`AwqExpert`]，CPU 不需要再拷一份权重。
///
/// 只支持 AWQ-g32（Qwen4 的 4080 档）；FP8 的 CPU 腿以后再补。
#[derive(Clone, Copy, Debug)]
pub struct AwqHostPtrs {
    pub gate: HostRegion,
    pub up: HostRegion,
    pub down: HostRegion,
    pub gate_scale: HostRegion,
    pub up_scale: HostRegion,
    pub down_scale: HostRegion,
    pub gate_zp: HostRegion,
    pub up_zp: HostRegion,
    pub down_zp: HostRegion,
    pub experts: usize,
    pub hidden: usize,
    pub intermediate: usize,
}

impl AwqHostPtrs {
    /// 单 expert 的三件套切片视图（gate/up/down）。
    ///
    /// 布局权威 = `engine::mem::expert_pool::build_awq`（与 GPU bank 同形，
    /// 每 expert 连续）。`e` 越界、段不足、对齐错误都**响亮拒绝**，不返回
    /// 空 view。
    fn expert_all(
        &self,
        e: usize,
    ) -> Result<(AwqExpert<'_>, AwqExpert<'_>, AwqExpert<'_>), String> {
        if e >= self.experts {
            return Err(format!(
                "AwqHostPtrs::expert: e={e} 越界（experts={}）",
                self.experts
            ));
        }
        let (h, i) = (self.hidden, self.intermediate);
        if h == 0 || i == 0 || !h.is_multiple_of(32) || !i.is_multiple_of(32) {
            return Err(format!(
                "AwqHostPtrs: hidden/inter 非法（h={h} i={i}，必须为 32 的整倍）"
            ));
        }
        let gw = i * h / 2;
        let gs = i * (h / 32) * 2;
        let gz = (i / 8) * (h / 32) * 4;
        let dw = h * i / 2;
        let ds = h * (i / 32) * 2;
        let dz = (h / 8) * (i / 32) * 4;

        let (gw_off, gs_off, gz_off) = (e * gw, e * gs, e * gz);
        let (dw_off, ds_off, dz_off) = (e * dw, e * ds, e * dz);
        let gate = self.gate.bytes_at(gw_off, gw, "gate.weight")?;
        let up = self.up.bytes_at(gw_off, gw, "up.weight")?;
        let down = self.down.bytes_at(dw_off, dw, "down.weight")?;
        let gate_scale = self.gate_scale.bytes_at(gs_off, gs, "gate.scale")?;
        let up_scale = self.up_scale.bytes_at(gs_off, gs, "up.scale")?;
        let down_scale = self.down_scale.bytes_at(ds_off, ds, "down.scale")?;
        let gate_zp = self.gate_zp.bytes_at(gz_off, gz, "gate.zp")?;
        let up_zp = self.up_zp.bytes_at(gz_off, gz, "up.zp")?;
        let down_zp = self.down_zp.bytes_at(dz_off, dz, "down.zp")?;

        // 对齐：host_alloc 至少 256B 对齐；段内偏移是元素大小的整数倍。
        let scale_slice = |b: &[u8], what: &str| -> Result<&[u16], String> {
            let p = b.as_ptr() as usize;
            if !p.is_multiple_of(std::mem::align_of::<u16>()) {
                return Err(format!("AwqHostPtrs: {what} 未按 u16 对齐"));
            }
            // SAFETY: 长度 = 字节数/2；对齐已校验；区间只读。
            Ok(unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u16, b.len() / 2) })
        };
        let zp_slice = |b: &[u8], what: &str| -> Result<&[u32], String> {
            let p = b.as_ptr() as usize;
            if !p.is_multiple_of(std::mem::align_of::<u32>()) {
                return Err(format!("AwqHostPtrs: {what} 未按 u32 对齐"));
            }
            // SAFETY: 同上；zp 段长度是 4 的整倍（构造式保证）。
            Ok(unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u32, b.len() / 4) })
        };
        let gate = AwqExpert {
            w: gate,
            scale: scale_slice(gate_scale, "gate.scale")?,
            zp: zp_slice(gate_zp, "gate.zp")?,
            rows: i,
            cols: h,
        };
        let up = AwqExpert {
            w: up,
            scale: scale_slice(up_scale, "up.scale")?,
            zp: zp_slice(up_zp, "up.zp")?,
            rows: i,
            cols: h,
        };
        let down = AwqExpert {
            w: down,
            scale: scale_slice(down_scale, "down.scale")?,
            zp: zp_slice(down_zp, "down.zp")?,
            rows: h,
            cols: i,
        };
        Ok((gate, up, down))
    }

    /// 九段按 expert 的字节切片（顺序 = `AwqBankTensors`：gate/up/down、
    /// gate/up/down_scale、gate/up/down_zp）。供 H2D DMA 直搬（不经 copy 核）。
    pub fn expert_segments(&self, e: usize) -> Result<[&[u8]; 9], String> {
        if e >= self.experts {
            return Err(format!(
                "AwqHostPtrs::expert_segments: e={e} 越界（experts={}）",
                self.experts
            ));
        }
        let (h, i) = (self.hidden, self.intermediate);
        if h == 0 || i == 0 || !h.is_multiple_of(32) || !i.is_multiple_of(32) {
            return Err(format!(
                "AwqHostPtrs: hidden/inter 非法（h={h} i={i}，必须为 32 的整倍）"
            ));
        }
        let gw = i * h / 2;
        let gs = i * (h / 32) * 2;
        let gz = (i / 8) * (h / 32) * 4;
        let dw = h * i / 2;
        let ds = h * (i / 32) * 2;
        let dz = (h / 8) * (i / 32) * 4;
        let (gw_off, gs_off, gz_off) = (e * gw, e * gs, e * gz);
        let (dw_off, ds_off, dz_off) = (e * dw, e * ds, e * dz);
        Ok([
            self.gate.bytes_at(gw_off, gw, "gate.weight")?,
            self.up.bytes_at(gw_off, gw, "up.weight")?,
            self.down.bytes_at(dw_off, dw, "down.weight")?,
            self.gate_scale.bytes_at(gs_off, gs, "gate.scale")?,
            self.up_scale.bytes_at(gs_off, gs, "up.scale")?,
            self.down_scale.bytes_at(ds_off, ds, "down.scale")?,
            self.gate_zp.bytes_at(gz_off, gz, "gate.zp")?,
            self.up_zp.bytes_at(gz_off, gz, "up.zp")?,
            self.down_zp.bytes_at(dz_off, dz, "down.zp")?,
        ])
    }

    /// 单 expert 的 gate 视图（P1 只需 gate 时用；三件套请用 [`Self::expert_mlp`]）。
    pub fn expert(&self, e: usize) -> Result<AwqExpert<'_>, String> {
        self.expert_all(e).map(|(gate, _, _)| gate)
    }

    /// 三件套一次返回（避免调用方重复切片 + 重复校验）。
    pub fn expert_mlp(
        &self,
        e: usize,
    ) -> Result<(AwqExpert<'_>, AwqExpert<'_>, AwqExpert<'_>), String> {
        self.expert_all(e)
    }
}

/// **per-group int8 激活**（P3；CPU 腿专用，比 GPU per-token 更细）。
///
/// `q[t,g,c] = round(x[t,g,c] / s[t,g])`，`s[t,g] = max(absmax_tg/127, 1e-6)`。
/// 每组 32 列额外存 `Σq`：int8 权重核用 `Σ(q_w·q_x) − z·Σq_x` 还原
/// AWQ 的 `(q_w − z)`，不需要每列展开零值。
pub struct QuantAct {
    x: Vec<i8>,
    scale: Vec<f32>,
    group_sum: Vec<i32>,
    rows: usize,
    cols: usize,
}

impl QuantAct {
    pub fn quantize(xs: &[&[f32]], cols: usize) -> Result<Self, String> {
        if cols == 0 || !cols.is_multiple_of(32) {
            return Err(format!("QuantAct: cols={cols} 必须是 32 的整倍"));
        }
        if xs.is_empty() {
            return Err("QuantAct: 至少需要一行激活".into());
        }
        let rows = xs.len();
        let groups = cols / 32;
        let mut out = Self {
            x: vec![0i8; rows * cols],
            scale: vec![1.0f32; rows * groups],
            group_sum: vec![0i32; rows * groups],
            rows,
            cols,
        };
        out.fill_from(xs)?;
        Ok(out)
    }

    /// **重新量化进已有缓冲**（第 5 刀①，2026-12-18）：层内 `xq` 每轮复用，
    /// 旧形每层现分配 3 个 Vec。尺寸不符时重新分配；算式与 [`Self::quantize`]
    /// 逐字相同（同一个 `fill_from`）。
    /// ⚠️ 台子入口（`examples/cpu_row_pool_bench quant`）也调它 ⇒ `pub`；生产唯一
    /// 调用者是 `CpuBridgeLayer::consume`（xq 相位），不要在外面另起旁路。
    pub fn requantize(&mut self, xs: &[&[f32]], cols: usize) -> Result<(), String> {
        if cols == 0 || !cols.is_multiple_of(32) {
            return Err(format!("QuantAct: cols={cols} 必须是 32 的整倍"));
        }
        if xs.is_empty() {
            return Err("QuantAct: 至少需要一行激活".into());
        }
        if self.cols != cols {
            *self = Self::quantize(xs, cols)?;
            return Ok(());
        }
        if self.rows != xs.len() {
            // 行数随本轮 CPU 命中的 token 行数变化（2026-12-22）：只 resize 到
            // rows×cols 并复用容量（旧形重建三个 Vec，每层都会 malloc/free）。
            let rows = xs.len();
            let groups = cols / 32;
            self.x.resize(rows * cols, 0i8);
            self.scale.resize(rows * groups, 0.0f32);
            self.group_sum.resize(rows * groups, 0i32);
            self.rows = rows;
        }
        self.fill_from(xs)
    }

    /// 量化算式本体（`quantize` / `requantize` 共用，保证逐位一致）。
    ///
    /// **AVX2 档（2026-12-20）**：CPU 桥上 `[cpu-bridge] xq=` 每层 22~24 µs = t 行 ×
    /// hidden 的这条路，是 CPU lane 串行链上第三大项（p0 70 / p1 45 之后）。
    /// 算式完全相同（amax → scale=max(amax/127,1e-6) → inv=127/amax →
    /// `trunc(y + copysign(0.5,y))` → clamp → 组内求和），逐位一致：
    /// amax 用 max 归约（结合律精确）；`v*inv` 是同一个 f32 乘；`+copysign(0.5,y)`
    /// 同样是 f32 加；截断用 `cvttps`（向零）；组内和是整数加（顺序无关）。
    /// 只有 NaN 时 `maxps` 的语义与 `f32::max` 不同 —— 激活出现 NaN 时整条腿已经
    /// 不可用（不是本函数要兜的事），单测里用有限值覆盖。
    fn fill_from(&mut self, xs: &[&[f32]]) -> Result<(), String> {
        let cols = self.cols;
        for (r, row) in xs.iter().enumerate() {
            if row.len() != cols {
                return Err(format!("QuantAct: 第 {r} 行宽 {} ≠ cols {cols}", row.len()));
            }
        }
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: 行宽已校验；`x/scale/group_sum` 的长度是构造期不变式
            // （rows*cols / rows*groups），本函数不 resize。
            let done = unsafe {
                fill_from_avx2(&mut self.x, &mut self.scale, &mut self.group_sum, xs, cols)
            };
            if done {
                return Ok(());
            }
            // 非有限输入：整批退回标量档（部分写入会被覆盖）
        }
        fill_from_scalar(&mut self.x, &mut self.scale, &mut self.group_sum, xs, cols);
        Ok(())
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    /// **空缓冲 + 裸指针三件套**（2026-12-18 行并行量化用）。
    ///
    /// Strata 把「激活量化」折进 gate/up 相（`--stats` 里 quantize 恒 0.000），
    /// 我们是 host 串行做 —— 8 miss 时 25.6 µs/层（= 1.02 ms/token）。这里把
    /// 缓冲先备好，让 phase 0 的 worker 顺手算自己那 32 个元素的 silu+量化。
    ///
    /// 不变式：每个 32 列组只被一个任务写（任务行段按 32 对齐），故无竞态。
    pub fn zeroed(cols: usize) -> Result<Self, String> {
        if cols == 0 || !cols.is_multiple_of(32) {
            return Err(format!("QuantAct: cols={cols} 必须是 32 的整倍"));
        }
        let groups = cols / 32;
        Ok(Self {
            x: vec![0i8; cols],
            scale: vec![0.0f32; groups],
            group_sum: vec![0i32; groups],
            rows: 1,
            cols,
        })
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    /// 借用视图（worker 侧只读；不移动缓冲）。
    pub fn view(&self) -> QuantActView<'_> {
        QuantActView {
            x: &self.x,
            scale: &self.scale,
            group_sum: &self.group_sum,
            rows: self.rows,
            cols: self.cols,
        }
    }

    /// 第 `r` 行的裸描述（多行 `xq` 里每行一份，行并行 worker 各取一行）。
    pub fn row_desc(&self, r: usize) -> Result<QaDesc, String> {
        if r >= self.rows {
            return Err(format!(
                "QuantAct::row_desc: r={r} 越界（rows={}）",
                self.rows
            ));
        }
        let groups = self.cols / 32;
        Ok(QaDesc {
            x: self.x.as_ptr() as usize + r * self.cols,
            scale: self.scale.as_ptr() as usize + r * groups * std::mem::size_of::<f32>(),
            group_sum: self.group_sum.as_ptr() as usize + r * groups * std::mem::size_of::<i32>(),
            cols: self.cols,
        })
    }

    /// 裸三件套描述（跨线程传地址，不移动缓冲；见 [`QaDesc`]）。
    pub fn desc(&self) -> QaDesc {
        QaDesc {
            x: self.x.as_ptr() as usize,
            scale: self.scale.as_ptr() as usize,
            group_sum: self.group_sum.as_ptr() as usize,
            cols: self.cols,
        }
    }
}

/// 标量档量化本体（无 AVX2 时；也是 AVX2 档的逐位参照）。
fn fill_from_scalar(
    x: &mut [i8],
    scale: &mut [f32],
    group_sum: &mut [i32],
    xs: &[&[f32]],
    cols: usize,
) {
    let groups = cols / 32;
    for (r, row) in xs.iter().enumerate() {
        let base = r * cols;
        for g in 0..groups {
            let chunk = &row[g * 32..(g + 1) * 32];
            // **8 条独立 amax 链**（2026-12-18）：单链 `amax.max(v.abs())` 是
            // 32 级串行依赖（4 cycle/元素 ≈ 128 cycle/组，512 行 × 8 专家即
            // 数千 cycle）；拆成 8 条链后 ILP 填满，与 `_mm256_max_ps` 同构。
            // **8 个标量累加器 + `chunks_exact(8)`**：写成 `a[i & 7]` 是
            // 运行期下标的 scatter，LLVM 不向量化（实测 2048 元素 6.8 µs ≈ 10 cycle/元素）。
            let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let (mut a4, mut a5, mut a6, mut a7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for c in chunk.chunks_exact(8) {
                a0 = a0.max(c[0].abs());
                a1 = a1.max(c[1].abs());
                a2 = a2.max(c[2].abs());
                a3 = a3.max(c[3].abs());
                a4 = a4.max(c[4].abs());
                a5 = a5.max(c[5].abs());
                a6 = a6.max(c[6].abs());
                a7 = a7.max(c[7].abs());
            }
            let amax = a0.max(a1).max(a2.max(a3)).max(a4.max(a5).max(a6.max(a7)));
            let s = (amax / 127.0).max(1e-6);
            scale[r * groups + g] = s;
            let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            let mut sum = 0i32;
            for (j, &v) in chunk.iter().enumerate() {
                // **无 libm `roundf` 的舍入**：`trunc(x + copysign(0.5, x))`
                // 与 `f32::round` 同为「半值远离零」；旧式 `.round()` 在基线
                // x86-64 上被编成 32 次库函数调用 / 组。
                let y = v * inv;
                let rr = (y + 0.5f32.copysign(y)) as i32;
                let q = rr.clamp(-127, 127) as i8;
                x[base + g * 32 + j] = q;
                sum += q as i32;
            }
            group_sum[r * groups + g] = sum;
        }
    }
}

/// AVX2 档（2026-12-20）：与 [`fill_from_scalar`] **逐位一致**。
///
/// 返回 `false` 表示本批激活里出现了非有限值（inf/NaN）—— `maxps` 与 `f32::max`
/// 对 NaN 的语义不同、`cvttps` 对越界给 intmin 而 Rust 的 `as i32` 饱和，
/// 这两处分岔只在非有限输入上出现，所以遇到就整批退回标量档（由调用方决定）。
///
/// SAFETY: `x.len() == xs.len()*cols`、`scale.len() == group_sum.len() ==
/// xs.len()*cols/32`，每行长度 == cols（`QuantAct::fill_from` 已校验）。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fill_from_avx2(
    x: &mut [i8],
    scale: &mut [f32],
    group_sum: &mut [i32],
    xs: &[&[f32]],
    cols: usize,
) -> bool {
    use std::arch::x86_64::*;
    let groups = cols / 32;
    let sign = _mm256_set1_ps(-0.0);
    let half = _mm256_set1_ps(0.5);
    let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let vhi = _mm256_set1_epi32(127);
    let vlo = _mm256_set1_epi32(-127);
    for (r, row) in xs.iter().enumerate() {
        let base = r * cols;
        for g in 0..groups {
            let p = unsafe { row.as_ptr().add(g * 32) };
            // **单趟载入**：4 条 ymm 一次读入寄存器，amax 与量化共用。
            // 旧形 amax 读一遍、量化再读一遍（同 32 个 f32 两次 L1 载入）。
            let v = [
                unsafe { _mm256_loadu_ps(p) },
                unsafe { _mm256_loadu_ps(p.add(8)) },
                unsafe { _mm256_loadu_ps(p.add(16)) },
                unsafe { _mm256_loadu_ps(p.add(24)) },
            ];
            let acc = _mm256_max_ps(
                _mm256_max_ps(_mm256_andnot_ps(sign, v[0]), _mm256_andnot_ps(sign, v[1])),
                _mm256_max_ps(_mm256_andnot_ps(sign, v[2]), _mm256_andnot_ps(sign, v[3])),
            );
            // 纯寄存器水平归约（旧形 store 8 个 f32 到栈再标量 max ⇒ 每组
            // 一次 store/load 往返；64 组/行累成 ~数 µs）。
            let lo = _mm256_castps256_ps128(acc);
            let hi = _mm256_extractf128_ps(acc, 1);
            let m128 = _mm_max_ps(lo, hi);
            let mut rv = _mm_max_ps(m128, _mm_shuffle_ps(m128, m128, 0x4e));
            rv = _mm_max_ps(rv, _mm_shuffle_ps(rv, rv, 0xb1));
            let amax = _mm_cvtss_f32(rv);
            if !amax.is_finite() {
                return false; // 非有限输入 ⇒ 退回标量档（见函数注）
            }
            scale[r * groups + g] = (amax / 127.0).max(1e-6);
            let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            let vinv = _mm256_set1_ps(inv);
            let mut iv = [_mm256_setzero_si256(); 4];
            let mut acc_sum = _mm256_setzero_si256();
            for (k, slot) in iv.iter_mut().enumerate() {
                let y = _mm256_mul_ps(v[k], vinv);
                // copysign(0.5, y)：符号位取自 y，量值取 0.5
                let cs = _mm256_or_ps(_mm256_and_ps(y, sign), half);
                let t = _mm256_add_ps(y, cs);
                // 截断向零（= Rust 的 `as i32`），再 clamp；饱和打包后仍落在 [-127,127]
                let i = _mm256_cvttps_epi32(t);
                let i = _mm256_min_epi32(_mm256_max_epi32(i, vlo), vhi);
                acc_sum = _mm256_add_epi32(acc_sum, i);
                *slot = i;
            }
            // 32×i32 → 32×i8（打包顺序 + 一次 32 位 lane 置换还原 0..31）
            let p01 = _mm256_packs_epi32(iv[0], iv[1]);
            let p23 = _mm256_packs_epi32(iv[2], iv[3]);
            let q8 = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm);
            unsafe {
                _mm256_storeu_si256(x.as_mut_ptr().add(base + g * 32) as *mut __m256i, q8);
            }
            let lo = _mm256_castsi256_si128(acc_sum);
            let hi = _mm256_extracti128_si256(acc_sum, 1);
            let mut sv = _mm_add_epi32(lo, hi);
            sv = _mm_add_epi32(sv, _mm_shuffle_epi32(sv, 0x4e));
            sv = _mm_add_epi32(sv, _mm_shuffle_epi32(sv, 0xb1));
            group_sum[r * groups + g] = _mm_cvtsi128_si32(sv);
        }
    }
    true
}

/// 一行 int8 激活的**裸三件套**（跨线程/跨相传递用，`Copy`）。
///
/// 为什么不用 `&QuantAct`：缓冲由 `CpuBridgeLayer` **持有并在层内复用**（旧形
/// 每次 consume 现分配 8×3 个 Vec = 1.7 µs/层，还把「Vec move 进 batch 不
/// realloc」这条隐性不变式藏在裸指针里）；worker 只需要地址，生命周期由 owner
/// 保证覆盖整个 [`super::cpu_row_pool::CpuRowPool::run`]。
#[derive(Clone, Copy, Debug)]
pub struct QaDesc {
    pub x: usize,
    pub scale: usize,
    pub group_sum: usize,
    pub cols: usize,
}

impl QaDesc {
    /// # Safety
    /// `x/scale/group_sum` 指向的缓冲必须在返回视图的整个使用期内存活，
    /// 且 `cols` 与分配时一致（owner 不得 resize/重新分配）。
    pub unsafe fn view<'a>(&self) -> QuantActView<'a> {
        let groups = self.cols / 32;
        QuantActView {
            // SAFETY: 由调用方保证（见上）。
            x: unsafe { std::slice::from_raw_parts(self.x as *const i8, self.cols) },
            scale: unsafe { std::slice::from_raw_parts(self.scale as *const f32, groups) },
            group_sum: unsafe { std::slice::from_raw_parts(self.group_sum as *const i32, groups) },
            rows: 1,
            cols: self.cols,
        }
    }
}

/// **借用的** int8 激活视图（不可变，零拷贝）。
#[derive(Clone, Copy)]
pub struct QuantActView<'a> {
    x: &'a [i8],
    scale: &'a [f32],
    group_sum: &'a [i32],
    rows: usize,
    cols: usize,
}

impl<'a> QuantActView<'a> {
    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn row(&self, r: usize) -> (&'a [i8], &'a [f32], &'a [i32]) {
        let groups = self.cols / 32;
        (
            &self.x[r * self.cols..(r + 1) * self.cols],
            &self.scale[r * groups..(r + 1) * groups],
            &self.group_sum[r * groups..(r + 1) * groups],
        )
    }
}

/// 一个专家的 AWQ 权重视图（**单专家**切片，长度由 `rows`/`cols` 决定）。
///
/// 布局与 GPU bank 同（`cu/elems/moe_expert_w4a16.cu` 头注）：
/// - `w`：`[rows, cols/2]` nibble，**LSB = 偶数列**；
/// - `scale`：`[rows, cols/32]` **bf16**（存 `u16`）；
/// - `zp`：`[rows/8, cols/32]` `u32`，每 word 沿 out 维压 8 个 4-bit 零值（LSB 先）。
#[derive(Clone, Copy)]
pub struct AwqExpert<'a> {
    pub w: &'a [u8],
    pub scale: &'a [u16],
    pub zp: &'a [u32],
    pub rows: usize,
    pub cols: usize,
}

/// `check_i8*` 返回的激活三切片：`(x, scale, group_sum)`。
type AwqPrefix<'b> = (&'b [i8], &'b [f32], &'b [i32]);

impl<'a> AwqExpert<'a> {
    /// 形状自检（响亮拒：冷专家路径出错只会表现为"文本变差"，必须当场拦）。
    pub fn check(&self) -> Result<(), String> {
        let groups = self.cols / 32;
        if self.rows == 0 || self.cols == 0 || !self.cols.is_multiple_of(32) || !self.rows.is_multiple_of(8) {
            return Err(format!(
                "AwqExpert: rows={} cols={} 非法（rows%8==0、cols%32==0）",
                self.rows, self.cols
            ));
        }
        let (nw, ns, nz) = (
            self.rows * (self.cols / 2),
            self.rows * groups,
            (self.rows / 8) * groups,
        );
        if self.w.len() < nw || self.scale.len() < ns || self.zp.len() < nz {
            return Err(format!(
                "AwqExpert: 缓冲区不足（w {}/{nw} s {}/{ns} zp {}/{nz}）",
                self.w.len(),
                self.scale.len(),
                self.zp.len()
            ));
        }
        Ok(())
    }

    /// 一行权重反量化成 `out[0..cols]`（f32）。**口径与 GPU 核逐字同**：
    /// `w = (q - z) * scale`，`q` 取 nibble（LSB 偶列），`z` 取 zp word 的对应 4 bit。
    pub fn dequant_row(&self, row: usize, out: &mut [f32]) {
        let groups = self.cols / 32;
        debug_assert!(out.len() >= self.cols && row < self.rows);
        let wrow = &self.w[row * (self.cols / 2)..];
        let srow = &self.scale[row * groups..];
        let zrow = &self.zp[(row / 8) * groups..];
        let shift = 4 * (row % 8);
        for g in 0..groups {
            let s = bf16_to_f32(srow[g]);
            let z = ((zrow[g] >> shift) & 0xF) as i32;
            for j in 0..16 {
                let byte = wrow[g * 16 + j];
                let q0 = (byte & 0xF) as i32;
                let q1 = (byte >> 4) as i32;
                let c = g * 32 + j * 2;
                out[c] = (q0 - z) as f32 * s;
                out[c + 1] = (q1 - z) as f32 * s;
            }
        }
    }

    /// `y[row] = W[row, :] · x`（f32 累加，**按列升序** ⇒ 逐位可复现）。
    pub fn dot(&self, row: usize, x: &[f32], y: &mut [f32], scratch: &mut [f32]) {
        self.dequant_row(row, scratch);
        let mut acc = 0.0f32;
        for c in 0..self.cols {
            acc = f32::mul_add(scratch[c], x[c], acc);
        }
        y[row] = acc;
    }

    /// 全部行：`y[rows] = expert · x`（rayon 按行切）。
    ///
    /// x86 有 AVX2+FMA 时走 `dot_row_avx2`（反量化 + 点积一趟，零 f32 scratch）；
    /// 否则回退标量实现。CPU share 只要求 f16 舍入级一致，不要求逐位。
    ///
    /// **不要在一个 pool worker 里调用它**：内部会铺满 Rayon 全局池，多个
    /// expert 并发时互相抢核；pool 用 [`Self::gemv_serial`]。
    pub fn gemv(&self, x: &[f32], y: &mut [f32]) {
        debug_assert_eq!(x.len(), self.cols);
        debug_assert_eq!(y.len(), self.rows);
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            y.par_iter_mut().enumerate().for_each(|(row, slot)| {
                *slot = unsafe { self.dot_row_avx2(row, x) };
            });
            return;
        }
        self.gemv_scalar(x, y);
    }

    /// **单线程 GEMV**（pool worker 专用；AVX2 路径逐行串行）。
    ///
    /// 输出只依赖输入和权重，不依赖线程数；同一 expert 的多行由 worker
    /// 串行算，pool 的并行度在 **expert** 维度。
    pub fn gemv_serial(&self, x: &[f32], y: &mut [f32]) {
        debug_assert_eq!(x.len(), self.cols);
        debug_assert_eq!(y.len(), self.rows);
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            for (row, slot) in y.iter_mut().enumerate() {
                *slot = unsafe { self.dot_row_avx2(row, x) };
            }
            return;
        }
        self.gemv_scalar_serial(x, y);
    }

    /// 标量路径（逐列升序；与独立参考逐位一致，保留作口径门）。
    pub fn gemv_scalar(&self, x: &[f32], y: &mut [f32]) {
        debug_assert_eq!(x.len(), self.cols);
        debug_assert_eq!(y.len(), self.rows);
        y.par_iter_mut().enumerate().for_each_init(
            || vec![0.0f32; self.cols],
            |scratch, (row, slot)| {
                self.dequant_row(row, scratch);
                let mut acc = 0.0f32;
                for c in 0..self.cols {
                    acc = f32::mul_add(scratch[c], x[c], acc);
                }
                *slot = acc;
            },
        );
    }

    /// 标量串行路径（无 AVX2 的 CPU / 口径对照）。
    pub fn gemv_scalar_serial(&self, x: &[f32], y: &mut [f32]) {
        debug_assert_eq!(x.len(), self.cols);
        debug_assert_eq!(y.len(), self.rows);
        let mut scratch = vec![0.0f32; self.cols];
        for (row, slot) in y.iter_mut().enumerate() {
            self.dequant_row(row, &mut scratch);
            let mut acc = 0.0f32;
            for c in 0..self.cols {
                acc = f32::mul_add(scratch[c], x[c], acc);
            }
            *slot = acc;
        }
    }

    /// **AVX2 int8 权重 × int8 激活 GEMV**（P3；pool worker 用 `_serial`）。
    ///
    /// 数学：
    /// `Σ_c (q_w(c)-z_g)·q_x(c)·s_w(g)·s_x`
    /// `= (Σ q_w·q_x − z_g·Σq_x)·s_w·s_x`。
    /// `q_w` 是 0..15 的无符号 nibble，`q_x` 是 [-127,127]；`maddubs` 的
    /// 操作数顺序就是 `u8 × i8`，正好零展开。
    pub fn gemv_i8(&self, act: &QuantAct, act_row: usize, y: &mut [f32]) -> Result<(), String> {
        self.gemv_i8_view(&act.view(), act_row, y)
    }

    pub(crate) fn gemv_i8_view(
        &self,
        act: &QuantActView<'_>,
        act_row: usize,
        y: &mut [f32],
    ) -> Result<(), String> {
        let (x, scales, sums) = self.check_i8(act, act_row, y)?;
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            y.par_iter_mut().enumerate().for_each(|(row, slot)| {
                *slot = unsafe { self.dot_row_i8_avx2(row, x, scales, sums) };
            });
            return Ok(());
        }
        self.gemv_i8_scalar_with(y, x, scales, sums);
        Ok(())
    }

    /// **单线程 int8 GEMV**（pool worker 专用）。
    pub fn gemv_i8_serial(
        &self,
        act: &QuantAct,
        act_row: usize,
        y: &mut [f32],
    ) -> Result<(), String> {
        self.gemv_i8_range_serial(act, act_row, 0, self.rows, y)
    }

    /// **C AVX2 行区间 GEMV**（2026-12-13）：`y[r0..r1]`，其余行不动。
    ///
    /// AMD EPYC（Zen 3）只有 AVX2/FMA（无 AVX-512/VNNI）；C 核按 4 个输出行共享
    /// 一份 qx，权重预取，行区间可交给多个 pool worker 并行。C 不可用/几何
    /// 不合法时回退到 Rust AVX2/标量路径，不静默跳过。
    pub fn gemv_i8_range_serial(
        &self,
        act: &QuantAct,
        act_row: usize,
        r0: usize,
        r1: usize,
        y: &mut [f32],
    ) -> Result<(), String> {
        if r0 > r1 || r1 > self.rows {
            return Err(format!(
                "AwqExpert::gemv_i8_range: [{r0},{r1}) 越界（rows={}）",
                self.rows
            ));
        }
        self.gemv_i8_rows_into(act, act_row, r0, r1, &mut y[r0..r1])
    }

    /// **C AVX2 行区间 GEMV，输出写成局部 `[0, r1-r0)`**。
    ///
    /// `y` 只覆盖本区间（行并行时每个 worker 拿一段 `par_chunks_mut`），
    /// 不要求调用方持有完整 `[rows]` 缓冲。权重行仍按全局 `[r0,r1)` 寻址。
    pub fn gemv_i8_rows_into(
        &self,
        act: &QuantAct,
        act_row: usize,
        r0: usize,
        r1: usize,
        y: &mut [f32],
    ) -> Result<(), String> {
        self.gemv_i8_rows_view_into(&act.view(), act_row, r0, r1, y)
    }

    /// **m 行共享一次权重读**的行区间 GEMV（投机 verify 用；2026-12-18）。
    ///
    /// `acts` 是本任务要算的激活行（m ≤ 8），`y[a]` 是第 a 行的输出段
    /// （局部 `[0, r1-r0)`）。无 AVX2/FMA 时回退到逐行单行核（同阶，慢 m 倍）。
    /// ⚠️ 台子入口（`examples/cpu_row_pool_bench micro`）也用它 ⇒ `pub`；
    /// 生产唯一调用者是 `run_rows`，不要在外面另起旁路。
    ///
    /// # Safety
    /// `acts` 中视图必须在调用期间有效且 `cols` 与权重一致；`y` 的每个指针须指向
    /// 至少 `r1 - r0` 个可写 f32，且各输出段互不重叠。
    pub unsafe fn gemv_i8_rows_m(
        &self,
        acts: &[QuantActView<'_>],
        r0: usize,
        r1: usize,
        y: &[*mut f32],
    ) -> Result<(), String> {
        let m = acts.len();
        if m == 0 || m > 8 {
            return Err(format!("AwqExpert::gemv_i8_rows_m: m={m} 必须在 [1,8]"));
        }
        if r0 > r1 || r1 > self.rows {
            return Err(format!(
                "AwqExpert::gemv_i8_rows_m: [{r0},{r1}) 越界（rows={}）",
                self.rows
            ));
        }
        let span = r1 - r0;
        if y.len() != m {
            return Err(format!(
                "AwqExpert::gemv_i8_rows_m: y.len()={} ≠ m={m}",
                y.len()
            ));
        }
        let mut qx = [std::ptr::null(); 8];
        let mut xs = [std::ptr::null(); 8];
        let mut xsum = [std::ptr::null(); 8];
        let mut yp = [std::ptr::null_mut(); 8];
        yp[..m].copy_from_slice(y);
        for (a, v) in acts.iter().enumerate() {
            let (x, sc, sm) = v.row(0);
            if v.cols() != self.cols {
                return Err(format!(
                    "AwqExpert::gemv_i8_rows_m: 激活 cols {} ≠ 权重 cols {}",
                    v.cols(),
                    self.cols
                ));
            }
            qx[a] = x.as_ptr();
            xs[a] = sc.as_ptr();
            xsum[a] = sm.as_ptr();
        }
        self.check()?;
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            let rc = owl_awq_gemv_i8_rows_m(
                self.w.as_ptr(),
                self.scale.as_ptr(),
                self.zp.as_ptr(),
                self.rows as i32,
                self.cols as i32,
                qx.as_ptr(),
                xs.as_ptr(),
                xsum.as_ptr(),
                m as i32,
                r0 as i32,
                r1 as i32,
                yp.as_ptr(),
            );
            if rc != 0 {
                return Err(format!(
                    "AwqExpert::gemv_i8_rows_m: C 核拒绝几何 rows={} cols={} m={m} [{r0},{r1})",
                    self.rows, self.cols
                ));
            }
            return Ok(());
        }
        // 回退：逐行单行核（每行一段输出）。
        for (a, v) in acts.iter().enumerate() {
            let dst = std::slice::from_raw_parts_mut(y[a], span);
            self.gemv_i8_rows_view_into(v, 0, r0, r1, dst)?;
        }
        Ok(())
    }

    /// 视图版行区间 GEMV（行并行 worker 的唯一入口；缓冲地址来自 [`QaDesc`]）。
    pub(crate) fn gemv_i8_rows_view_into(
        &self,
        act: &QuantActView<'_>,
        act_row: usize,
        r0: usize,
        r1: usize,
        y: &mut [f32],
    ) -> Result<(), String> {
        if r0 > r1 || r1 > self.rows || y.len() != r1 - r0 {
            return Err(format!(
                "AwqExpert::gemv_i8_rows_into: 区间 [{r0},{r1}) / y.len()={} / rows={} 不合法",
                y.len(),
                self.rows
            ));
        }
        let (x, scales, sums) = self.check_i8_act(act, act_row)?;
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            let rc = unsafe {
                owl_awq_gemv_i8_range(
                    self.w.as_ptr(),
                    self.scale.as_ptr(),
                    self.zp.as_ptr(),
                    self.rows as i32,
                    self.cols as i32,
                    x.as_ptr(),
                    scales.as_ptr(),
                    sums.as_ptr(),
                    r0 as i32,
                    r1 as i32,
                    y.as_mut_ptr(),
                )
            };
            if rc == 0 {
                return Ok(());
            }
            return Err(format!(
                "AwqExpert::gemv_i8_rows_into: C 核拒绝几何 rows={} cols={} [{r0},{r1})",
                self.rows, self.cols
            ));
        }
        for (j, row) in (r0..r1).enumerate() {
            y[j] = unsafe { self.dot_row_i8_avx2(row, x, scales, sums) };
        }
        Ok(())
    }

    fn check_i8<'b>(
        &self,
        act: &QuantActView<'b>,
        act_row: usize,
        y: &[f32],
    ) -> Result<AwqPrefix<'b>, String> {
        if y.len() != self.rows {
            return Err(format!(
                "AwqExpert::gemv_i8: y.len()={} ≠ rows {}",
                y.len(),
                self.rows
            ));
        }
        self.check_i8_act(act, act_row)
    }

    fn check_i8_act<'b>(
        &self,
        act: &QuantActView<'b>,
        act_row: usize,
    ) -> Result<AwqPrefix<'b>, String> {
        if act.cols() != self.cols {
            return Err(format!(
                "AwqExpert::gemv_i8: 激活 cols {} ≠ 权重 cols {}",
                act.cols(),
                self.cols
            ));
        }
        if act_row >= act.rows() {
            return Err(format!(
                "AwqExpert::gemv_i8: act_row {act_row} 越界（rows={}）",
                act.rows()
            ));
        }
        self.check()?;
        Ok(act.row(act_row))
    }

    fn gemv_i8_scalar_with(&self, y: &mut [f32], x: &[i8], scales: &[f32], sums: &[i32]) {
        let groups = self.cols / 32;
        for (row, slot) in y.iter_mut().enumerate() {
            let wrow = &self.w[row * (self.cols / 2)..];
            let srow = &self.scale[row * groups..];
            let zrow = &self.zp[(row / 8) * groups..];
            let shift = 4 * (row % 8);
            let mut acc = 0.0f32;
            for g in 0..groups {
                let s = bf16_to_f32(srow[g]);
                let z = ((zrow[g] >> shift) & 0xF) as i32;
                let mut dot = 0i32;
                for j in 0..32 {
                    let byte = wrow[g * 16 + j / 2];
                    let q = if j % 2 == 0 { byte & 0xF } else { byte >> 4 } as i32;
                    dot += q * x[g * 32 + j] as i32;
                }
                acc += (dot - z * sums[g]) as f32 * s * scales[g];
            }
            *slot = acc;
        }
    }

    /// **AVX2 int8 dot**：每组 32 列，nibble→u8 32 路，`maddubs` + `madd`
    /// 得到 8 个 i32 部分和，水平归约后减 `z·Σq_x`，最后乘组 scale。
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn dot_row_i8_avx2(&self, row: usize, x: &[i8], scales: &[f32], sums: &[i32]) -> f32 {
        use std::arch::x86_64::*;
        let groups = self.cols / 32;
        let wrow = self.w.as_ptr().add(row * (self.cols / 2));
        let srow = self.scale.as_ptr().add(row * groups);
        let zrow = self.zp.as_ptr().add((row / 8) * groups);
        let shift = 4 * (row % 8);
        let ones = _mm256_set1_epi16(1);
        let mask = _mm_set1_epi8(0x0f);
        // 每组只做「i32 向量 → f32 向量」，水平归约留到循环外；
        // 这样 64 个组只付一次 shuffle，不付 64 次。
        let mut acc = _mm256_setzero_ps();
        let mut corr_acc = 0.0f32;
        for g in 0..groups {
            let bytes = _mm_loadu_si128(wrow.add(g * 16) as *const __m128i);
            let lo = _mm_and_si128(bytes, mask);
            let hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask);
            let i0 = _mm_unpacklo_epi8(lo, hi); // 16 列
            let i1 = _mm_unpackhi_epi8(lo, hi); // 16 列
            let q = _mm256_set_m128i(i1, i0); // 32 列，u8
            let xv = _mm256_loadu_si256(x.as_ptr().add(g * 32) as *const __m256i);
            let prod = _mm256_maddubs_epi16(q, xv); // u8 × i8 → 16 个 i16
            let s32 = _mm256_madd_epi16(prod, ones); // 8 个 i32
            let z = ((*zrow.add(g) >> shift) & 0xF) as i32;
            let sw = bf16_to_f32(*srow.add(g));
            let sf = sw * scales[g];
            // 校正项 z·Σq_x 每组只应减一次；先记标量，最后和水平归约一起减，
            // 不能广播到 8 个 i32 lane（否则会减 8 次）。
            corr_acc += (z * sums[g]) as f32 * sf;
            let dotf = _mm256_cvtepi32_ps(s32);
            let val = _mm256_mul_ps(dotf, _mm256_set1_ps(sf));
            acc = _mm256_add_ps(acc, val);
        }
        let lo = _mm256_castps256_ps128(acc);
        let hi = _mm256_extractf128_ps(acc, 1);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
        _mm_cvtss_f32(s) - corr_acc
    }

    /// **AVX2 W4A16 dot**：g32 组内 nibble→int32→f32，`(q-z)*s` 后与 x 做 FMA。
    /// 一次读 16 B nibble = 32 列，四组 8 列完成一个 g32 组。
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_row_avx2(&self, row: usize, x: &[f32]) -> f32 {
        use std::arch::x86_64::*;
        let groups = self.cols / 32;
        let wrow = self.w.as_ptr().add(row * (self.cols / 2));
        let srow = self.scale.as_ptr().add(row * groups);
        let zrow = self.zp.as_ptr().add((row / 8) * groups);
        let shift = 4 * (row % 8);
        let mut acc = _mm256_setzero_ps();
        for g in 0..groups {
            let s = bf16_to_f32(*srow.add(g));
            let z = ((*zrow.add(g) >> shift) & 0xF) as i32;
            let z8 = _mm256_set1_epi32(z);
            let sf = _mm256_set1_ps(s);
            let bytes = _mm_loadu_si128(wrow.add(g * 16) as *const __m128i);
            let mask = _mm_set1_epi8(0x0f);
            let lo = _mm_and_si128(bytes, mask);
            let hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask);
            let i0 = _mm_unpacklo_epi8(lo, hi); // 16 cols
            let i1 = _mm_unpackhi_epi8(lo, hi); // 16 cols
            #[inline(always)]
            unsafe fn dot8(
                chunk: __m128i,
                c: usize,
                x: &[f32],
                z8: __m256i,
                sf: __m256,
                acc: __m256,
            ) -> __m256 {
                use std::arch::x86_64::*;
                let q = _mm256_cvtepu8_epi32(chunk);
                let q = _mm256_sub_epi32(q, z8);
                let w = _mm256_mul_ps(_mm256_cvtepi32_ps(q), sf);
                let xv = _mm256_loadu_ps(x.as_ptr().add(c));
                _mm256_fmadd_ps(w, xv, acc)
            }
            acc = dot8(i0, g * 32, x, z8, sf, acc);
            acc = dot8(_mm_srli_si128(i0, 8), g * 32 + 8, x, z8, sf, acc);
            acc = dot8(i1, g * 32 + 16, x, z8, sf, acc);
            acc = dot8(_mm_srli_si128(i1, 8), g * 32 + 24, x, z8, sf, acc);
        }
        let lo = _mm256_castps256_ps128(acc);
        let hi = _mm256_extractf128_ps(acc, 1);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
        _mm_cvtss_f32(s)
    }
}

#[inline]
fn bf16_to_f32(v: u16) -> f32 {
    f32::from_bits((v as u32) << 16)
}

/// **单个 AWQ 专家的整段前向**（gate/up → silu·mul → down），CPU 版。
///
/// 入参是**一条或多条**激活行（每条 `hidden` 维）；返回 `[n_rows][hidden]`（f32，
/// 调用方负责转 f16 并写回设备/合并）。
///
/// 语义与 GPU 同：`act = silu(gate·x + gb?) * (up·x)`，`y = down·act`（无 bias ——
/// Qwen4 的 routed expert 无 bias，见 `MoeSpec`）。
fn check_mlp(
    gate: AwqExpert<'_>,
    up: AwqExpert<'_>,
    down: AwqExpert<'_>,
) -> Result<(usize, usize), String> {
    gate.check()?;
    up.check()?;
    down.check()?;
    if gate.cols != up.cols || gate.rows != up.rows {
        return Err(format!(
            "awq_expert_forward: gate {:?} 与 up 形状不同",
            (gate.rows, gate.cols)
        ));
    }
    if down.cols != gate.rows || down.rows != gate.cols {
        return Err(format!(
            "awq_expert_forward: down {:?} 与 gate {:?} 不互逆",
            (down.rows, down.cols),
            (gate.rows, gate.cols)
        ));
    }
    Ok((gate.rows, gate.cols))
}

pub fn awq_expert_forward(
    gate: AwqExpert<'_>,
    up: AwqExpert<'_>,
    down: AwqExpert<'_>,
    xs: &[&[f32]],
) -> Result<Vec<Vec<f32>>, String> {
    awq_expert_forward_with(gate, up, down, xs, false)
}

/// **AVX2 int8 版整段前向**（P3；pool worker 用 `_serial`）。
///
/// 激活先 per-token 量化一次，gate/up 共用；`silu(g)·u` 后再量化一次喂 down。
/// 与 f32 版的差异 = 激活 int8 量化误差，权重仍是同一份 AWQ nibble。
pub fn awq_expert_forward_i8_serial(
    gate: AwqExpert<'_>,
    up: AwqExpert<'_>,
    down: AwqExpert<'_>,
    xs: &[&[f32]],
) -> Result<Vec<Vec<f32>>, String> {
    awq_expert_forward_i8_with(gate, up, down, xs, true)
}

/// 并行版（bench/非 pool 场景；内部 Rayon 按输出行切）。
pub fn awq_expert_forward_i8(
    gate: AwqExpert<'_>,
    up: AwqExpert<'_>,
    down: AwqExpert<'_>,
    xs: &[&[f32]],
) -> Result<Vec<Vec<f32>>, String> {
    awq_expert_forward_i8_with(gate, up, down, xs, false)
}

/// **单线程整段前向**（pool worker 专用）。
///
/// 语义与 [`awq_expert_forward`] 完全相同；区别只有 GEMV 不再调用 Rayon
/// 全局池。pool 的并行度在 expert 维度，一个 worker 一次只算一个 expert。
pub fn awq_expert_forward_serial(
    gate: AwqExpert<'_>,
    up: AwqExpert<'_>,
    down: AwqExpert<'_>,
    xs: &[&[f32]],
) -> Result<Vec<Vec<f32>>, String> {
    awq_expert_forward_with(gate, up, down, xs, true)
}

fn awq_expert_forward_with(
    gate: AwqExpert<'_>,
    up: AwqExpert<'_>,
    down: AwqExpert<'_>,
    xs: &[&[f32]],
    serial: bool,
) -> Result<Vec<Vec<f32>>, String> {
    let (inter, hidden) = check_mlp(gate, up, down)?;
    let mut out = Vec::with_capacity(xs.len());
    for x in xs {
        if x.len() != hidden {
            return Err(format!(
                "awq_expert_forward: 激活 {}/hidden {hidden} 不符",
                x.len()
            ));
        }
        let mut g = vec![0.0f32; inter];
        let mut u = vec![0.0f32; inter];
        if serial {
            gate.gemv_serial(x, &mut g);
            up.gemv_serial(x, &mut u);
        } else {
            gate.gemv(x, &mut g);
            up.gemv(x, &mut u);
        }
        // silu(g) * u，再喂 down
        let act: Vec<f32> = g
            .iter()
            .zip(&u)
            .map(|(gi, ui)| {
                let s = gi / (1.0f32 + (-gi).exp());
                s * ui
            })
            .collect();
        let mut y = vec![0.0f32; hidden];
        if serial {
            down.gemv_serial(&act, &mut y);
        } else {
            down.gemv(&act, &mut y);
        }
        out.push(y);
    }
    Ok(out)
}

fn awq_expert_forward_i8_with(
    gate: AwqExpert<'_>,
    up: AwqExpert<'_>,
    down: AwqExpert<'_>,
    xs: &[&[f32]],
    serial: bool,
) -> Result<Vec<Vec<f32>>, String> {
    let (inter, hidden) = check_mlp(gate, up, down)?;
    if xs.is_empty() {
        return Ok(Vec::new());
    }
    let qx = QuantAct::quantize(xs, hidden)?;
    let mut out = Vec::with_capacity(xs.len());
    for r in 0..xs.len() {
        let mut g = vec![0.0f32; inter];
        let mut u = vec![0.0f32; inter];
        if serial {
            gate.gemv_i8_serial(&qx, r, &mut g)?;
            up.gemv_i8_serial(&qx, r, &mut u)?;
        } else {
            gate.gemv_i8(&qx, r, &mut g)?;
            up.gemv_i8(&qx, r, &mut u)?;
        }
        let act: Vec<f32> = g
            .iter()
            .zip(&u)
            .map(|(gi, ui)| {
                let s = gi / (1.0f32 + (-gi).exp());
                s * ui
            })
            .collect();
        let qa = QuantAct::quantize(&[act.as_slice()], inter)?;
        let mut y = vec![0.0f32; hidden];
        if serial {
            down.gemv_i8_serial(&qa, 0, &mut y)?;
        } else {
            down.gemv_i8(&qa, 0, &mut y)?;
        }
        out.push(y);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **AVX2 量化档与标量档逐位一致**（2026-12-20）。
    ///
    /// 覆盖：全零（amax=0 ⇒ inv=0）、极小值、**恰好半值**（inv=1 时 y=±(k+0.5)，
    /// 走 `copysign(0.5)` 的远离零舍入分支）、大值、随机；以及**非有限输入**
    /// （inf/NaN ⇒ AVX2 档必须退回标量，这里比对退回后的逐位结果）。
    #[test]
    fn quant_act_avx2_matches_scalar() {
        let cols = 2048usize;
        let groups = cols / 32;
        let mut rows: Vec<Vec<f32>> = Vec::new();
        rows.push(vec![0.0f32; cols]);
        rows.push(vec![1e-9f32; cols]);
        // 恰好半值：一个元素 = 127（amax ⇒ inv = 1），其余 = ±(k + 0.5)
        let mut half = vec![0.0f32; cols];
        half[0] = 127.0;
        for (i, slot) in half.iter_mut().enumerate().skip(1) {
            let k = (i % 120) as f32;
            *slot = if i % 2 == 0 { k + 0.5 } else { -(k + 0.5) };
        }
        rows.push(half);
        rows.push((0..cols).map(|i| (i as f32) * 1e3 - 5e5).collect());
        // 非有限：inf 与 NaN
        let mut inf = vec![0.25f32; cols];
        inf[7] = f32::INFINITY;
        rows.push(inf);
        let mut nan = vec![0.25f32; cols];
        nan[9] = f32::NAN;
        rows.push(nan);
        // 随机
        let mut seed = 0x1234_5678_9abc_def0u64;
        for _ in 0..4 {
            rows.push(
                (0..cols)
                    .map(|_| {
                        seed = seed
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        ((seed >> 33) as f32 / (1u64 << 30) as f32) * 3.0
                    })
                    .collect(),
            );
        }
        let refs: Vec<&[f32]> = rows.iter().map(|r| r.as_slice()).collect();

        let got = QuantAct::quantize(&refs, cols).expect("avx2 档");
        let mut x = vec![0i8; rows.len() * cols];
        let mut scale = vec![0f32; rows.len() * groups];
        let mut sum = vec![0i32; rows.len() * groups];
        fill_from_scalar(&mut x, &mut scale, &mut sum, &refs, cols);

        assert_eq!(got.x, x, "x 不一致");
        assert_eq!(got.group_sum, sum, "group_sum 不一致");
        for (a, b) in got.scale.iter().zip(scale.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "scale 位不一致 {a} vs {b}");
        }
    }

    /// **requantize 行数可变**（2026-12-22 xq 只量化 CPU 命中的 token 行）：
    /// 行数 1→2→5→1→3 变化时与重新 quantize 逐位一致（复用容量，不换算式）。
    #[test]
    fn requantize_variable_rows_matches_fresh() {
        let cols = 2048usize;
        let mut q = QuantAct::zeroed(cols).expect("zeroed");
        for rows in [1usize, 2, 5, 1, 3] {
            let xs: Vec<Vec<f32>> = (0..rows)
                .map(|r| {
                    (0..cols)
                        .map(|i| (((i + r * 13) as f32) * 0.011).sin())
                        .collect()
                })
                .collect();
            let refs: Vec<&[f32]> = xs.iter().map(|v| v.as_slice()).collect();
            let want = QuantAct::quantize(&refs, cols).expect("fresh quantize");
            q.requantize(&refs, cols).expect("requantize");
            assert_eq!(q.view().rows(), rows);
            for r in 0..rows {
                let (x, sc, sm) = q.view().row(r);
                let (wx, ws, wsm) = want.view().row(r);
                assert_eq!(x, wx, "rows={rows} r={r} x");
                assert_eq!(sc, ws, "rows={rows} r={r} scale");
                assert_eq!(sm, wsm, "rows={rows} r={r} sum");
            }
        }
    }

    fn nibbles(n: usize, seed: usize) -> Vec<u8> {
        (0..n)
            .map(|i| {
                let lo = ((i * 7 + seed * 13) % 16) as u8;
                let hi = ((i * 5 + seed * 3 + 1) % 16) as u8;
                lo | (hi << 4)
            })
            .collect()
    }
    fn bf16s(v: &[f32]) -> Vec<u16> {
        v.iter().map(|x| (x.to_bits() >> 16) as u16).collect()
    }
    fn zpw(rows: usize, groups: usize, seed: usize) -> Vec<u32> {
        let mut out = vec![0u32; (rows / 8) * groups];
        for (w, slot) in out.iter_mut().enumerate() {
            let mut v = 0u32;
            for j in 0..8 {
                v |= (((w * 3 + j * 5 + seed) % 16) as u32) << (4 * j);
            }
            *slot = v;
        }
        out
    }

    /// **口径门**：CPU 反量化/GEMV 与"逐元素标量参考"逐位一致（同 f32 语义）。
    #[test]
    fn cpu_expert_matches_scalar_reference() {
        let (rows, cols) = (16usize, 64usize);
        let groups = cols / 32;
        let w = nibbles(rows * (cols / 2), 3);
        let sv: Vec<f32> = (0..rows * groups)
            .map(|i| 0.01 + (i % 5) as f32 * 0.003)
            .collect();
        let s = bf16s(&sv);
        let z = zpw(rows, groups, 1);
        let ex = AwqExpert {
            w: &w,
            scale: &s,
            zp: &z,
            rows,
            cols,
        };
        ex.check().expect("形状");
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32 + 1.0) * 0.11).sin()).collect();
        let mut got = vec![0.0f32; rows];
        ex.gemv_scalar(&x, &mut got);

        // 逐元素参考（独立实现：不调用被测算子）
        for r in 0..rows {
            let mut want = 0.0f32;
            for c in 0..cols {
                let byte = w[r * (cols / 2) + c / 2];
                let nib = if c % 2 == 0 { byte & 0xF } else { byte >> 4 };
                let word = z[(r / 8) * groups + c / 32];
                let zz = ((word >> (4 * (r % 8))) & 0xF) as i32;
                let sc = f32::from_bits((s[r * groups + c / 32] as u32) << 16);
                want = f32::mul_add((nib as i32 - zz) as f32 * sc, x[c], want);
            }
            assert_eq!(got[r], want, "row {r}: CPU GEMV 与标量参考不逐位一致");
        }
    }

    /// **m 行共享权重门**（2026-12-22 更新）：
    /// - m=1/2 走新的双组打包快核（`cpu_avx2.c::gemv_m1_pair_tile4`）；
    ///   m=1 的 `rows_m` 与单行入口（同落快核）**逐位一致**；
    /// - 全部 m=1..8 与 Rust 标量 int8 参考（`gemv_i8_scalar_with`，独立
    ///   算术序）**相对误差 ≤ 2e-4**（不同 f32 归约序的舍入差，不是错值）。
    /// - 覆盖 cols=64/96（非 64 倍走回退）/512（down 几何）/2048（gate 几何）。
    #[test]
    fn m_row_shared_weight_matches_single_row() {
        for &(rows, cols) in &[(64usize, 64usize), (64, 96), (64, 512), (128, 2048)] {
            let groups = cols / 32;
            let w = nibbles(rows * (cols / 2), 5 + cols);
            let s: Vec<u16> = bf16s(
                &(0..rows * groups)
                    .map(|i| 0.01 + (i % 5) as f32 * 0.003)
                    .collect::<Vec<_>>(),
            );
            let z = zpw(rows, groups, 2 + rows);
            let ex = AwqExpert {
                w: &w,
                scale: &s,
                zp: &z,
                rows,
                cols,
            };
            ex.check().expect("形状");
            for m in 1..=8usize {
                let xs: Vec<Vec<f32>> = (0..m)
                    .map(|r| {
                        (0..cols)
                            .map(|i| (((i + r * 7) as f32) * 0.013).sin())
                            .collect()
                    })
                    .collect();
                let qas: Vec<QuantAct> = xs
                    .iter()
                    .map(|x| QuantAct::quantize(&[x.as_slice()], cols).expect("quantize"))
                    .collect();
                let views: Vec<QuantActView> = qas.iter().map(|q| q.view()).collect();
                let mut got = vec![0.0f32; m * rows];
                let mut yp: Vec<*mut f32> = (0..m)
                    .map(|a| unsafe { got.as_mut_ptr().add(a * rows) })
                    .collect();
                // SAFETY: 每行的输出段互不交叠（第 a 行从 a*rows 起），权重只读。
                unsafe { ex.gemv_i8_rows_m(&views, 0, rows, &yp).expect("m 核") };
                yp.clear();
                // 单行入口：m=1/2 与 m 核同落双组快核 ⇒ 逐位一致。
                if m <= 2 {
                    let mut one = vec![0.0f32; rows];
                    ex.gemv_i8_rows_into(&qas[0], 0, 0, rows, &mut one)
                        .expect("单行核");
                    assert_eq!(&got[..rows], &one[..], "rows={rows} cols={cols} m={m}");
                }
                // 独立标量参考（每激活行分别算）。
                for a in 0..m {
                    let (x, sc, sm) = views[a].row(0);
                    let mut want = vec![0.0f32; rows];
                    ex.gemv_i8_scalar_with(&mut want, x, sc, sm);
                    for r in 0..rows {
                        let g = got[a * rows + r];
                        let wv = want[r];
                        assert!(g.is_finite(), "rows={rows} cols={cols} m={m} r={r} 非有限");
                        let tol = 2e-4 * wv.abs().max(1.0);
                        assert!(
                            (g - wv).abs() <= tol,
                            "rows={rows} cols={cols} m={m} r={r}: got {g} vs scalar {wv}"
                        );
                    }
                }
            }
        }
    }

    /// **吞吐门**（真几何 H=2048 / I=512）：一专家整段前向的 CPU 吞吐，
    /// 用来定"冷专家该不该交给 CPU"（Strata 的 32-token 门就是按它算的）。
    /// 跑法：`cargo test -p owl-models --lib -- --nocapture cpu_expert_bench`
    #[test]
    fn cpu_expert_bench() {
        let (hidden, inter) = (2048usize, 512usize);
        let mk = |rows: usize, cols: usize, seed: usize| {
            let g = cols / 32;
            (
                nibbles(rows * (cols / 2), seed),
                bf16s(
                    &(0..rows * g)
                        .map(|i| 0.004 + (i % 7) as f32 * 0.001)
                        .collect::<Vec<_>>(),
                ),
                zpw(rows, g, seed),
            )
        };
        let (gw, gs, gz) = mk(inter, hidden, 1);
        let (uw, us, uz) = mk(inter, hidden, 2);
        let (dw, ds, dz) = mk(hidden, inter, 3);
        let gate = AwqExpert {
            w: &gw,
            scale: &gs,
            zp: &gz,
            rows: inter,
            cols: hidden,
        };
        let up = AwqExpert {
            w: &uw,
            scale: &us,
            zp: &uz,
            rows: inter,
            cols: hidden,
        };
        let down = AwqExpert {
            w: &dw,
            scale: &ds,
            zp: &dz,
            rows: hidden,
            cols: inter,
        };
        for nrows in [1usize, 8, 32] {
            let xs: Vec<Vec<f32>> = (0..nrows)
                .map(|r| {
                    (0..hidden)
                        .map(|i| ((i + r) as f32 * 0.013).sin())
                        .collect()
                })
                .collect();
            let refs: Vec<&[f32]> = xs.iter().map(|v| v.as_slice()).collect();
            let t = std::time::Instant::now();
            let reps = 3;
            for _ in 0..reps {
                let _ = awq_expert_forward(gate, up, down, &refs).expect("forward");
            }
            let dt = t.elapsed().as_secs_f64() / reps as f64;
            let macs = 3.0 * (hidden * inter) as f64 * nrows as f64;
            eprintln!(
                "[cpu-moe] rows={nrows}: {:.3} ms/专家 → {:.1} GFLOPS（单专家 {:.2} MiB nibble）",
                dt * 1e3,
                macs * 2.0 / dt / 1e9,
                (3 * hidden * inter / 2) as f64 / (1u64 << 20) as f64
            );
        }
    }

    /// **i8/C AVX2 吞吐门**（EPYC 74F3 目标档）：H=2048 / I=512，一行激活。
    /// 跑法：`cargo test -p owl-models --lib -- --nocapture cpu_expert_i8_bench`
    #[test]
    fn cpu_expert_i8_bench() {
        let (hidden, inter) = (2048usize, 512usize);
        let mk = |rows: usize, cols: usize, seed: usize| {
            let g = cols / 32;
            (
                nibbles(rows * (cols / 2), seed),
                bf16s(
                    &(0..rows * g)
                        .map(|i| 0.004 + (i % 7) as f32 * 0.001)
                        .collect::<Vec<_>>(),
                ),
                zpw(rows, g, seed),
            )
        };
        let (gw, gs, gz) = mk(inter, hidden, 1);
        let (uw, us, uz) = mk(inter, hidden, 2);
        let (dw, ds, dz) = mk(hidden, inter, 3);
        let gate = AwqExpert {
            w: &gw,
            scale: &gs,
            zp: &gz,
            rows: inter,
            cols: hidden,
        };
        let up = AwqExpert {
            w: &uw,
            scale: &us,
            zp: &uz,
            rows: inter,
            cols: hidden,
        };
        let down = AwqExpert {
            w: &dw,
            scale: &ds,
            zp: &dz,
            rows: hidden,
            cols: inter,
        };
        let x: Vec<f32> = (0..hidden).map(|i| ((i as f32) * 0.013).sin()).collect();
        let reps = 10;
        let t = std::time::Instant::now();
        for _ in 0..reps {
            let _ = awq_expert_forward_i8_serial(gate, up, down, &[&x]).expect("i8 forward");
        }
        let dt = t.elapsed().as_secs_f64() / reps as f64;
        let macs = 3.0 * (hidden * inter) as f64;
        eprintln!(
            "[cpu-moe-i8] rows=1: {:.3} ms/专家 → {:.1} GFLOPS（C AVX2 path）",
            dt * 1e3,
            macs * 2.0 / dt / 1e9
        );
    }

    /// **整段前向门**：形状互检 + 输出有限（silu/down 链路跑通）。
    #[test]
    fn cpu_expert_forward_runs_and_is_finite() {
        let (hidden, inter) = (64usize, 32usize);
        let mk = |rows: usize, cols: usize, seed: usize| {
            let g = cols / 32;
            (
                nibbles(rows * (cols / 2), seed),
                bf16s(
                    &(0..rows * g)
                        .map(|i| 0.005 + (i % 3) as f32 * 0.002)
                        .collect::<Vec<_>>(),
                ),
                zpw(rows, g, seed),
            )
        };
        let (gw, gs, gz) = mk(inter, hidden, 1);
        let (uw, us, uz) = mk(inter, hidden, 2);
        let (dw, ds, dz) = mk(hidden, inter, 3);
        let gate = AwqExpert {
            w: &gw,
            scale: &gs,
            zp: &gz,
            rows: inter,
            cols: hidden,
        };
        let up = AwqExpert {
            w: &uw,
            scale: &us,
            zp: &uz,
            rows: inter,
            cols: hidden,
        };
        let down = AwqExpert {
            w: &dw,
            scale: &ds,
            zp: &dz,
            rows: hidden,
            cols: inter,
        };
        let x: Vec<f32> = (0..hidden).map(|i| ((i as f32) * 0.07).cos()).collect();
        let out = awq_expert_forward(gate, up, down, &[&x]).expect("forward");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].len(), hidden);
        assert!(out[0].iter().all(|v| v.is_finite()), "输出非有限");
        assert!(out[0].iter().any(|v| *v != 0.0), "输出全零（无区分力）");
    }
    /// **P3 int8 口径门**：同一份 AWQ 权重/激活，int8 路径与 f32 路径的
    /// 差异只能来自 per-token 激活量化。报告 max|Δ|/max|ref|，不要求逐位。
    #[test]
    fn cpu_expert_int8_vs_f32() {
        let (hidden, inter) = (256usize, 128usize);
        let mk = |rows: usize, cols: usize, seed: usize| {
            let g = cols / 32;
            (
                nibbles(rows * (cols / 2), seed),
                bf16s(
                    &(0..rows * g)
                        .map(|i| 0.004 + (i % 7) as f32 * 0.001)
                        .collect::<Vec<_>>(),
                ),
                zpw(rows, g, seed),
            )
        };
        let (gw, gs, gz) = mk(inter, hidden, 1);
        let (uw, us, uz) = mk(inter, hidden, 2);
        let (dw, ds, dz) = mk(hidden, inter, 3);
        let gate = AwqExpert {
            w: &gw,
            scale: &gs,
            zp: &gz,
            rows: inter,
            cols: hidden,
        };
        let up = AwqExpert {
            w: &uw,
            scale: &us,
            zp: &uz,
            rows: inter,
            cols: hidden,
        };
        let down = AwqExpert {
            w: &dw,
            scale: &ds,
            zp: &dz,
            rows: hidden,
            cols: inter,
        };
        let xs: Vec<Vec<f32>> = (0..8)
            .map(|r| {
                (0..hidden)
                    .map(|i| ((i + r * 17) as f32 * 0.013).sin())
                    .collect()
            })
            .collect();
        let refs: Vec<&[f32]> = xs.iter().map(|v| v.as_slice()).collect();
        let f32_out = awq_expert_forward_serial(gate, up, down, &refs).expect("f32");
        let i8_out = awq_expert_forward_i8_serial(gate, up, down, &refs).expect("int8");
        let (mut worst, mut max_ref) = (0.0f32, 0.0f32);
        for (a, b) in f32_out.iter().zip(&i8_out) {
            for (x, y) in a.iter().zip(b) {
                worst = worst.max((x - y).abs());
                max_ref = max_ref.max(x.abs());
                assert!(y.is_finite(), "int8 输出非有限");
            }
        }
        eprintln!(
            "[cpu-moe-i8] H={hidden} I={inter} rows=8 max|Δ|={worst:.4e} / ref {max_ref:.4e} ({:.3}%)",
            worst / max_ref * 100.0
        );
        // int8 的口径与 f32 不同：per-group 量化误差 ~0.6% 相对；绝对门
        // 2e-3 只适用于 f32 CPU 腿。int8 用相对门，且只对冷 expert 启用。
        let rel = worst / max_ref.max(1e-30);
        assert!(rel <= 0.02, "int8 相对误差 {rel:.4e} > 2%");
    }
}
