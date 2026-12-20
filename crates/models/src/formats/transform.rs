//! **目标格式变换面**(`docs/arch/装载管线-源精度x目标格式-设计.md` §3.2/§4)。
//!
//! 装载的三轴正交化之后,这里是第三件:**把「源字节」变成「目标格式的 N 个槽」**。
//! 一个 [`Transform`] 只回答四件事 —— 我是谁([`Transform::id`])、我出几件货
//! ([`Transform::slots`],装载前的暂存账按它求和)、我在哪算([`Transform::place`])、
//! 以及怎么算([`Transform::run`])。
//!
//! **为什么必须有 1:N**:NVFP4 是「一源二槽 + 一个 host 标量」(f16 权重 →
//! `q` + `sf` + `gb`)。旧的 `Layout` 派发是 1:1 模型,表达不了 ⇒ 每加一个
//! 目标格式都要在 `load.rs` 里新开一个"顺手多交付一件"的分支。
//!
//! **范围(今天)**:`Transform` 收的是**真格式变换**(源精度 → 另一种数值格式)。
//! `Direct`/`Transposed`/`DeviceRearrange` 是**搬运/重排**(字节不变或纯换序),
//! 仍走 `load.rs` 的既有三臂 —— 设计 §8 的 P3 才把它们包成同形状
//! (`Copy`/`HostTranspose`/`DeviceOp`),那一步是纯机械收敛,不夹带数值变化。
//!
//! 纪律:**变换只吃 [`decode_to_f32`] 的产物**,不许自己按"源大概是 f16"猜字节;
//! 产物长度/形状由 [`Transform::slots`] 声明,装载面按声明验账(不许句式不一致)。

use crate::contract::{Dtype, ModelError};
use crate::formats::source::{decode_to_f32, SrcDtype};

/// 一个槽的落地声明(**目标侧**形状/dtype 由变换自己算)。
///
/// `name` 是**诊断名**(`q`/`sf`/…),进日志与 manifest;条件语句(账长校验、
/// 显存账)一律按 `dtype × shape` 求,不按名字分支。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotDecl {
    pub name: &'static str,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
}

impl SlotDecl {
    /// 槽字节数(`numel × 元素宽`)
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.shape.iter().product::<usize>() * self.dtype.size_bytes()
    }
}

/// 变换在**哪里**算(装载面据此选臂:Host = 纯主机 + 一次 htod;Device = 走核)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// 主机(源字节本来就在 host;装载期一次性,无需 stream)
    Host,
    /// 设备(已有设备核;数据大到 host 往返不划算)
    Device,
}

/// 变换的执行语境(装载面填;**只有装载面能造**,变换只读/产物写)。
pub struct TransformCtx<'a> {
    /// 源字节(**原始精度**,未解码;`src_dt` 说它是什么)
    pub src_bytes: &'a [u8],
    /// 源精度事实(来自文件元数据,禁止由 plan 反推)
    pub src_dt: SrcDtype,
    /// 源的行数(目标 N 轴)
    pub rows: usize,
    /// 源的列数(目标 K 轴)
    pub cols: usize,
    /// 产物缓冲(与 [`Transform::slots`] **同序同长**;装载面按声明预分配)
    pub outs: &'a mut [Vec<u8>],
    /// host 标量回填(与槽无关的旁路产物,如 NVFP4 的 `gb`;空 = 本变换不用)
    pub scalars: &'a mut [f32],
}

impl TransformCtx<'_> {
    /// 源元素数(声明口径;与 `src_bytes` 实测对齐由变换自检)
    #[must_use]
    pub const fn elems(&self) -> usize {
        self.rows * self.cols
    }
}

/// 目标格式变换(新增一个目标格式 = 新增一个实现 + 一个 `Layout` 变体)
pub trait Transform {
    /// 稳定标识(日志/manifest/错文)
    fn id(&self) -> &'static str;
    /// 产物声明(**装载前**就能算:暂存账、槽分配、账长门都按它)
    fn slots(&self) -> Result<Vec<SlotDecl>, ModelError>;
    /// 在哪算
    fn place(&self) -> Place;
    /// 执行(输入 `src_bytes`+`src_dt`,输出各槽字节 + 可选 host 标量)
    fn run(&self, cx: &mut TransformCtx<'_>) -> Result<(), ModelError>;
}

// ============================================================================
// §0.5 **W4A16 g32 装载期量化**(host;全精度源 → 三件套;2026-12-14)
// ============================================================================

/// **全精度源 → W4A16 g32 三件套**（`[spec] mtp_dense_quant = "w4g32"` 的实现）。
///
/// 为什么需要：Qwen4 的 AWQ 检查点只把**路由专家**打包成 INT4；**MTP 的稠密件**
/// （`fc_embedding/fc_hidden`、attn q/k/v/o、HC mixer、shared expert、indexer）
/// 在检查点里是 **BF16、没有打包伴生件** ⇒ 按 F16 装就是 2 B/参数，每步白读
/// ~110 MB（41:00 实测 0.147 ms/步，见总账 §8.13）。本变换在装载期把 BF16 现量化
/// 成自研 W4A16 核直吃的 g32 bank 三件套（与 AWQ 专家的 g32 三件套**同一口径**）。
///
/// 兼容性：只改**草稿**权重 ⇒ 只影响草稿分布（AL），不影响输出正确性
/// （接受侧 target 仍全精度）。数值口径 = 复用 AWQ 构建的同一套 RTN 助手
/// （`rtn_g32_sym_scales` / `rtn_g32_sym_packed` / `pack_zp_g32`），不另写一份。
///
/// 三件套（与 `Linear::G32Bank::new` 的槽声明逐项一致）：
/// | 槽 | dtype / 形状 | 语义 |
/// |---|---|---|
/// | `q` | U32 `[n, k/8]` | 行主序 nibble，**低 nibble = 偶 k**（核的读法）|
/// | `s` | F16 `[n, k/32]` | 每 g32 组一个对称尺度 |
/// | `z` | U32 `[n/8, k/32]` | 每 u32 = 同组 8 行的 4-bit zp（对称 ⇒ 8）|
pub struct W4G32Pack {
    /// 目标 N（检查点的 out 维）
    pub rows: usize,
    /// 目标 K（检查点的 in 维）
    pub cols: usize,
}

impl Transform for W4G32Pack {
    fn id(&self) -> &'static str {
        "w4a16.g32_from_fp"
    }

    fn slots(&self) -> Result<Vec<SlotDecl>, ModelError> {
        let (n, k) = (self.rows, self.cols);
        // 形态门 = g32 bank 的本征判据（`g32_bank_eligible` 的形状半边）：
        // n%32（GEMV 一行一 warp / zp 8 行打包）、k%256 且 (k/32)%8（组轴对齐）。
        if !(n.is_multiple_of(32) && k.is_multiple_of(256) && (k / 32).is_multiple_of(8)) {
            return Err(ModelError::Msg(format!(
                "W4A16 g32 量化: 形状 {n}x{k} 不合规（需 n%32、k%256、(k/32)%8）"
            )));
        }
        Ok(vec![
            // 槽名与装载声明（`Weight::layout_as_w4g32_from_f16` 的 SlotWant.name）
            // **必须逐字相同** —— `verify_slot_agreement` 按名字+形状+dtype 三面对账。
            SlotDecl {
                name: "q",
                dtype: Dtype::U32,
                shape: vec![n, k / 8],
            },
            SlotDecl {
                name: "w4_g32_scale",
                dtype: Dtype::F16,
                shape: vec![n, k / 32],
            },
            SlotDecl {
                name: "w4_g32_zp",
                dtype: Dtype::U32,
                shape: vec![n / 8, k / 32],
            },
        ])
    }

    fn place(&self) -> Place {
        Place::Host
    }

    fn run(&self, cx: &mut TransformCtx<'_>) -> Result<(), ModelError> {
        use crate::formats::awq_build::{pack_zp_g32, rtn_g32_sym_packed, rtn_g32_sym_scales};
        use crate::formats::util::i32s_le_bytes;

        let (n, k) = (self.rows, self.cols);
        let elems = n * k;
        let src_elems = cx.src_bytes.len() / cx.src_dt.size_bytes().max(1);
        if src_elems != elems {
            return Err(ModelError::Msg(format!(
                "W4A16 g32 量化: 源 {src_elems} 个 {} 元素 != 声明 {n}x{k} = {elems}",
                cx.src_dt.name()
            )));
        }
        let mut w = vec![0f32; elems];
        decode_to_f32(cx.src_bytes, cx.src_dt, &mut w)?;
        if w.iter().any(|v| !v.is_finite()) {
            return Err(ModelError::Msg(
                "W4A16 g32 量化: 源含非有限值（NaN/Inf）—— 拒绝静默产出垃圾草稿".into(),
            ));
        }

        let groups = k / 32;
        // ① nibble（行主序，低 nibble = 偶 k）：8 个一组压进一个 u32
        let nib = rtn_g32_sym_packed(&w, n, k);
        let mut words = vec![0i32; n * k / 8];
        for (idx, &v) in nib.iter().enumerate() {
            words[idx / 8] |= ((v & 0xF) as i32) << (4 * (idx % 8));
        }
        // ② 对称 g32 尺度（f32 → f16 行主序）
        let sc = rtn_g32_sym_scales(&w, n, k);
        let mut s_bytes = Vec::with_capacity(sc.len() * 2);
        for v in &sc {
            s_bytes.extend_from_slice(&half::f16::from_f32(*v).to_le_bytes());
        }
        // ③ zp（对称 ⇒ 8）按 8 行打包
        let zp = vec![8u8; n * groups];
        let z = pack_zp_g32(&zp, n, groups);

        let slots = self.slots()?;
        if cx.outs.len() != slots.len() {
            return Err(ModelError::Msg(format!(
                "W4A16 g32 量化: 产物槽 {} != 声明 {}",
                cx.outs.len(),
                slots.len()
            )));
        }
        let (q_bytes_len, s_bytes_len, z_bytes_len) =
            (slots[0].bytes(), slots[1].bytes(), slots[2].bytes());
        let qb = i32s_le_bytes(&words);
        let zb = i32s_le_bytes(&z);
        if qb.len() != q_bytes_len || s_bytes.len() != s_bytes_len || zb.len() != z_bytes_len {
            return Err(ModelError::Msg(format!(
                "W4A16 g32 量化: 产物字节 {}/{}/{} != 声明 {q_bytes_len}/{s_bytes_len}/{z_bytes_len}",
                qb.len(),
                s_bytes.len(),
                zb.len()
            )));
        }
        cx.outs[0].clear();
        cx.outs[0].extend_from_slice(&qb);
        cx.outs[1].clear();
        cx.outs[1].extend_from_slice(&s_bytes);
        cx.outs[2].clear();
        cx.outs[2].extend_from_slice(&zb);
        Ok(())
    }
}

// ============================================================================
// §0.6 **block-FP8 稠密装载期量化**（host；全精度源 → e4m3 + block scale）
// ============================================================================

/// **全精度源 → block-FP8 两件套**（Qwen4 稠密主干；2026-12-19）。
///
/// 语义与 Qwen4 官方 block-FP8 路由专家同一口径：`w` 为 E4M3 `[rows, cols]`，
/// `fp8_scale` 为 F32 dequant multiplier `[ceil(rows/128), cols/128]`；
/// `value[r,c] = e4m3(w[r,c]) * scale[r/128, c/128]`。
///
/// 为什么在装载期做：Qwen4 AWQ 检查点的稠密件是 BF16 裸权重（没有打包
/// 伴生件）。此前把它们再 RTN 成 W4A16，64K 自然文本 A/B 输出错；block-FP8
/// 保留 8-bit 尾数，代价约 +1 GiB（相对 W4），是 24G 单卡可承受的修复。
///
/// 只接受 F16/BF16/F32 源（拒绝静默按 f16 读 fp8 源）；形状门与
/// `fp8_block_eligible` 同源（`cols % 128 == 0`）。
pub struct Fp8BlockPack {
    pub rows: usize,
    pub cols: usize,
}

impl Transform for Fp8BlockPack {
    fn id(&self) -> &'static str {
        "fp8.block128_from_fp"
    }

    fn slots(&self) -> Result<Vec<SlotDecl>, ModelError> {
        let (n, k) = (self.rows, self.cols);
        if !crate::formats::util::fp8_block_eligible(n, k) {
            return Err(ModelError::Msg(format!(
                "block-FP8 量化: 形状 {n}x{k} 不合规（需 rows>0 且 cols>0 且 cols%128==0）"
            )));
        }
        Ok(vec![
            SlotDecl {
                name: "q",
                dtype: Dtype::F8E4M3,
                shape: vec![n, k],
            },
            SlotDecl {
                name: "fp8_scale",
                dtype: Dtype::F32,
                shape: vec![n.div_ceil(128), k / 128],
            },
        ])
    }

    fn place(&self) -> Place {
        Place::Host
    }

    fn run(&self, cx: &mut TransformCtx<'_>) -> Result<(), ModelError> {
        use std::sync::atomic::{AtomicBool, Ordering};

        let (n, k) = (self.rows, self.cols);
        let slots = self.slots()?;
        if cx.outs.len() != slots.len() {
            return Err(ModelError::Msg(format!(
                "block-FP8 量化: 产物槽 {} != 声明 {}",
                cx.outs.len(),
                slots.len()
            )));
        }
        let elems = n * k;
        let dt = cx.src_dt;
        if cx.src_bytes.len() != elems * dt.size_bytes() {
            return Err(ModelError::Msg(format!(
                "block-FP8 量化: 源字节 {} != {n}x{k}×{}B",
                cx.src_bytes.len(),
                dt.size_bytes()
            )));
        }
        let nbc = k / 128;
        let nbr = n.div_ceil(128);
        let mut scales = vec![0f32; nbr * nbc];
        let bad = AtomicBool::new(false);

        // 源字节 → f32 的读取按 dtype 单态化（不让 per-element match 进热点）。
        trait Read {
            fn get(&self, i: usize) -> f32;
        }
        struct Bf16<'a>(&'a [u8]);
        impl Read for Bf16<'_> {
            #[inline(always)]
            fn get(&self, i: usize) -> f32 {
                let o = i * 2;
                f32::from_bits((u16::from_le_bytes([self.0[o], self.0[o + 1]]) as u32) << 16)
            }
        }
        struct F16<'a>(&'a [u8]);
        impl Read for F16<'_> {
            #[inline(always)]
            fn get(&self, i: usize) -> f32 {
                let o = i * 2;
                half::f16::from_le_bytes([self.0[o], self.0[o + 1]]).to_f32()
            }
        }
        struct F32S<'a>(&'a [u8]);
        impl Read for F32S<'_> {
            #[inline(always)]
            fn get(&self, i: usize) -> f32 {
                let o = i * 4;
                f32::from_le_bytes([self.0[o], self.0[o + 1], self.0[o + 2], self.0[o + 3]])
            }
        }

        fn run_read<R: Read + Sync>(
            xs: &R,
            n: usize,
            k: usize,
            nbc: usize,
            nbr: usize,
            scales: &mut [f32],
            outs: &mut [Vec<u8>],
            bad: &AtomicBool,
        ) {
            use rayon::prelude::*;
            scales.par_iter_mut().enumerate().for_each(|(bi, out_s)| {
                let br = bi / nbc;
                let bc = bi % nbc;
                let r0 = br * 128;
                let r1 = (r0 + 128).min(n);
                let c0 = bc * 128;
                let c1 = c0 + 128;
                let mut amax = 0f32;
                for r in r0..r1 {
                    let base = r * k;
                    for c in c0..c1 {
                        let v = xs.get(base + c);
                        if !v.is_finite() {
                            bad.store(true, Ordering::Relaxed);
                        }
                        let a = v.abs();
                        if a > amax {
                            amax = a;
                        }
                    }
                }
                *out_s = if amax == 0.0 { 0.0 } else { amax / 448.0 };
            });

            let sb = &mut outs[1];
            for (i, s) in scales.iter().enumerate() {
                sb[i * 4..i * 4 + 4].copy_from_slice(&s.to_le_bytes());
            }

            let wb = &mut outs[0];
            wb.par_chunks_mut(k).enumerate().for_each(|(r, row)| {
                let sbase = (r / 128) * nbc;
                let base = r * k;
                for bc in 0..nbc {
                    let scale = scales[sbase + bc];
                    let c0 = bc * 128;
                    for j in 0..128 {
                        let v = xs.get(base + c0 + j) / scale;
                        row[c0 + j] = encode_fp8_linear(v);
                    }
                }
            });
            let _ = nbr;
        }

        match dt {
            crate::formats::source::SrcDtype::BF16 => run_read(
                &Bf16(cx.src_bytes),
                n,
                k,
                nbc,
                nbr,
                &mut scales,
                cx.outs,
                &bad,
            ),
            crate::formats::source::SrcDtype::F16 => run_read(
                &F16(cx.src_bytes),
                n,
                k,
                nbc,
                nbr,
                &mut scales,
                cx.outs,
                &bad,
            ),
            crate::formats::source::SrcDtype::F32 => run_read(
                &F32S(cx.src_bytes),
                n,
                k,
                nbc,
                nbr,
                &mut scales,
                cx.outs,
                &bad,
            ),
            other => {
                return Err(ModelError::Msg(format!(
                    "block-FP8 量化: 源精度 {} 不接（只接 BF16/F16/F32；fp8 源不应再走装载期量化）",
                    other.name()
                )));
            }
        }
        if bad.load(Ordering::Relaxed) {
            return Err(ModelError::Msg(
                "block-FP8 量化: 源含非有限值（NaN/Inf）—— 拒绝静默产出坏稠密权重".into(),
            ));
        }
        Ok(())
    }
}

/// **线性正规 E4M3 形状编码**（block-FP8 稠密权重专用；2026-12-20）
///
/// 语义（与 `gemm_f8w_a16_tc.cu::owl_f8sm_pair_fast` 逐位同源）：
///   code = sign<<7 | e<<3 | m
///   value = sign * (1 + m/8) * 2^(e-7)
/// e 取 0..15 **全部按正规数解释**（没有 subnormal/NaN；0x7F = 480，
/// 打包器把 amax 归一到 448 所以实际最大码 = 0x7E = 448）。
///
/// 为什么偏离标准 E4M3FN：稠密主干的 W8A16 核要在 m≤8 把每个权重字节
/// 转 half 喂 mma。标准编码需要 256 项 SIMD LUT（共享内存随机查表
/// 1.9-way bank conflict + 4 次 LDS/warp-step），线性编码可以只用
/// `prmt + 移位 + 加` 一次处理两个字节且无分支；0.1% 级近零元素的
/// 绝对误差仍是 2^-8·scale（相对 amax 1.7e-5），全零块由 scale=0 精确归零。
#[inline]
fn encode_fp8_linear(v: f32) -> u8 {
    let bits = v.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let abs = f32::from_bits(bits & 0x7fff_ffff);
    if abs == 0.0 || abs.is_nan() || abs < 0.0078125 {
        return sign;
    }
    if abs >= 448.0 {
        return sign | 0x7e;
    }
    let abits = abs.to_bits();
    let exp = ((abits >> 23) & 0xff) as i32 - 127;
    let mant = abits & 0x7f_ffff;
    let mut m3 = (mant + 0x7ffff + ((mant >> 20) & 1)) >> 20;
    let mut ef = exp + 7;
    if m3 >= 8 {
        m3 = 0;
        ef += 1;
    }
    if ef < 0 {
        return sign;
    }
    if ef > 15 {
        return sign | 0x7e;
    }
    sign | ((ef as u8) << 3) | (m3 as u8)
}

/// 线性正规编码 → f32（测试/文档用；与核反量化同式）。
#[cfg(test)]
fn decode_fp8_linear(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = ((b >> 3) & 0xF) as i32;
    let m = (b & 0x7) as f32;
    sign * (1.0 + m / 8.0) * 2f32.powi(e - 7)
}

// ============================================================================
// §1 NVFP4 权重打包(host;`q` + `sf` 两槽 + `gb` 标量)
// ============================================================================

/// **NVFP4 权重打包**(f16 源 → e2m1 数据 + e4m3/16 块缩放)。
///
/// 走 **Host** 的理由(设计 §4):`owl_nvfp4_pack_b` 本就是纯主机函数,而源字节
/// 流式读文件时天然在 host ⇒ 不新增算子(否则量化器还要再走一遍
/// client/server/ops 三件套)。将来要提速就换一个 `Place::Device` 实现,
/// **接口不变**。
///
/// 数值口径**单一来源**:打包与 per-tensor 全局缩放 `gb` 都由
/// [`owl_kernels::nvfp4::pack_weight_b`] 产出(同一个 `quantize` 里的
/// `amax`),装载面把返回值原样回填进层的 `gb` ⇒ 发射时 `alpha = ga·gb`
/// 两侧同源(混用另一份 amax = 静默错值)。
pub struct NvFp4Pack {
    /// 目标 N(检查点里的 out 维)
    pub rows: usize,
    /// 目标 K(检查点里的 in 维)
    pub cols: usize,
}

impl Transform for NvFp4Pack {
    fn id(&self) -> &'static str {
        "nvfp4.pack_b"
    }

    fn slots(&self) -> Result<Vec<SlotDecl>, ModelError> {
        let (n, k) = (self.rows, self.cols);
        // 形态门(与 `Linear::quantize_nvfp4` 同一谓词;此处再拒一次是**廉价自证**:
        // 谁把不合规形状喂进来,要在装载期就响,而不是等 SF 布局写错位。
        //
        // **N 要 128 对齐、不是库的 8 对齐**:库对 N 只要求 `%8`(epilogue 向量化),
        // 但 SFB 的 cute 布局按 **128 行窗口** 排布 ⇒ 未对齐时
        // `cosize(SFB) > N*K/16`。本函数用 `N*K/16` 报字节数(装载面按它分配槽!),
        // 一旦 N 只是 `%8`,槽就**小一号** ⇒ 上卡时静默踩邻块。
        // 取严:装载面只接受 128 对齐的 N(层侧 `quantize_nvfp4` 的本征门也是它)。
        if k % 16 != 0 || n % 128 != 0 {
            return Err(ModelError::Msg(format!(
                "NVFP4: 形状 {n}x{k} 不合规(K 需 16 对齐 = 块缩放粒度,\
                 N 需 128 对齐 = SFB 的 128 行窗口;否则 SF 尺寸不是 N*K/16)"
            )));
        }
        Ok(vec![
            // 数据槽:每字节两个 e2m1(k 偶数在低 nibble)
            SlotDecl {
                name: "q",
                dtype: Dtype::U8,
                shape: vec![n, k / 2],
            },
            // 缩放槽:CUTLASS SFB 交错布局,字节数 = `N*K/16`(cosize 口径)。
            // 尺寸取**库的同一个 const fn**(`pack_weight_b` 也用它验缓冲)——
            // 装载面与库各算一套就是上次“SF 小一号”那类静默踩坑的温床。
            SlotDecl {
                name: "sf",
                dtype: Dtype::U8,
                shape: vec![owl_kernels::nvfp4::sf_bytes(n, k)],
            },
        ])
    }

    fn place(&self) -> Place {
        Place::Host
    }

    fn run(&self, cx: &mut TransformCtx<'_>) -> Result<(), ModelError> {
        let elems = cx.elems();
        let esz = cx.src_dt.size_bytes();
        let src_elems = cx.src_bytes.len() / esz.max(1);
        if src_elems != elems {
            return Err(ModelError::Msg(format!(
                "NVFP4 打包: 源 {} 个 {} 元素 != 声明 {}x{} = {elems}",
                src_elems,
                cx.src_dt.name(),
                self.rows,
                self.cols
            )));
        }
        let slots = self.slots()?;
        let (q_bytes, sf_bytes) = (slots[0].bytes(), slots[1].bytes());

        // 1) 源 → f16 主缓冲(**按行带解码**,把 f32 中间量钉在 ~32MB:
        //    4B 的最大单键 2.5 亿参数级,整键 f32 副本会平白多占数百 MB)
        let mut b16 = vec![0u8; elems * 2];
        let band = (32usize << 20)
            .checked_div(self.cols.max(1))
            .unwrap_or(1)
            .max(1);
        let mut f32_band = vec![0f32; band.min(self.rows) * self.cols];
        let rows_per_band = (f32_band.len() / self.cols.max(1)).max(1);
        for r0 in (0..self.rows).step_by(rows_per_band) {
            let r1 = (r0 + rows_per_band).min(self.rows);
            let n_band = (r1 - r0) * self.cols;
            let (s0, s1) = (r0 * self.cols * esz, r1 * self.cols * esz);
            decode_to_f32(&cx.src_bytes[s0..s1], cx.src_dt, &mut f32_band[..n_band])?;
            crate::f16c::f32_slice_to_f16_bytes(
                &f32_band[..n_band],
                &mut b16[r0 * self.cols * 2..r1 * self.cols * 2],
            );
        }

        // 2) 打包(pack_b 的输入契约 = host `__half[N*K]` 行主序)
        let gb = {
            // 两个产物同时要可变借用 ⇒ 先按位拆(`outs` 声明同序同长,
            // 装载面已按 `slots()` 预分配;这里再验一次长度 = 廉价自证)
            let (head, tail) = cx.outs.split_at_mut(1);
            let (q, sf) = (head[0].as_mut_slice(), tail[0].as_mut_slice());
            if q.len() != q_bytes || sf.len() != sf_bytes {
                return Err(ModelError::Msg(format!(
                    "NVFP4 打包: 产物缓冲 q={}/{} sf={}/{} 与声明不符",
                    q.len(),
                    q_bytes,
                    sf.len(),
                    sf_bytes
                )));
            }
            owl_kernels::nvfp4::pack_weight_b(self.rows, self.cols, &b16, q, sf)
                .map_err(|e| ModelError::Msg(format!("NVFP4 打包失败: {e}")))?
        };

        // 3) host 标量回填(`gb` 由装载面写进层)
        if let Some(s) = cx.scalars.first_mut() {
            *s = gb;
        }
        Ok(())
    }
}

#[cfg(test)]
mod w4g32_tests {
    use super::*;

    /// 合成 BF16 源（±0.7 的正弦 + 一个全零行：absmax=0 的边界）
    fn mk_bf16(n: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
        let w: Vec<f32> = (0..n * k)
            .map(|i| {
                let (o, c) = (i / k, i % k);
                if o == 1 {
                    0.0
                } else {
                    ((c as f32) * 0.37 + o as f32).sin() * 0.7
                }
            })
            .collect();
        let bytes = w
            .iter()
            .flat_map(|v| half::bf16::from_f32(*v).to_le_bytes())
            .collect();
        (bytes, w)
    }

    /// **口径门**（CPU，无设备）：量化产物必须逐 nibble 等于 AWQ 构建的 RTN 口径
    /// （`rtn_g32_sym_packed` / `rtn_g32_sym_scales` / zp=8），且反量化误差在
    /// g32 半格以内 —— 这是"装载期量化与专家 bank 同源"的唯一判据。
    #[test]
    fn w4g32_pack_matches_awq_rtn_convention() {
        use crate::formats::awq_build::{pack_zp_g32, rtn_g32_sym_packed, rtn_g32_sym_scales};

        let (n, k) = (64usize, 256usize);
        let (src, w_orig) = mk_bf16(n, k);
        // 源被 bf16 量化过 ⇒ 参考口径要取**解码后**的同一份 f32（装载面也是这么做的）
        let mut w = vec![0f32; n * k];
        decode_to_f32(&src, SrcDtype::BF16, &mut w).expect("decode");
        let xf = W4G32Pack { rows: n, cols: k };
        let slots = xf.slots().expect("slots");
        assert_eq!(slots.len(), 3);
        let mut outs: Vec<Vec<u8>> = slots.iter().map(|s| vec![0u8; s.bytes()]).collect();
        xf.run(&mut TransformCtx {
            src_bytes: &src,
            src_dt: SrcDtype::BF16,
            rows: n,
            cols: k,
            outs: &mut outs,
            scalars: &mut [],
        })
        .expect("pack");

        // ① nibble：逐元素对上 rtn_g32_sym_packed
        let want_nib = rtn_g32_sym_packed(&w, n, k);
        let words: Vec<i32> = outs[0]
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(words.len(), n * k / 8);
        for (idx, &nib) in want_nib.iter().enumerate() {
            let got = ((words[idx / 8] >> (4 * (idx % 8))) & 0xF) as u8;
            assert_eq!(got, nib, "nibble {idx}（行 {} 列 {}）", idx / k, idx % k);
        }
        // ② 尺度：f16 近似等于 RTN scale（f16 相对误差 < 1e-3）
        let want_sc = rtn_g32_sym_scales(&w, n, k);
        let got_sc: Vec<f32> = outs[1]
            .chunks_exact(2)
            .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect();
        assert_eq!(got_sc.len(), n * (k / 32));
        for (i, (g, wv)) in got_sc.iter().zip(want_sc.iter()).enumerate() {
            let rel = (g - wv).abs() / wv.abs().max(1e-6);
            assert!(rel < 2e-3, "scale {i}: {g} vs {wv}（rel {rel}）");
        }
        // ③ zp：对称 ⇒ 恒 8
        let want_z = pack_zp_g32(&vec![8u8; n * (k / 32)], n, k / 32);
        let got_z: Vec<i32> = outs[2]
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(got_z, want_z, "zp 打包");
        // ④ 反量化误差：|deq − w| ≤ 半格（scale/2）+ f16 舍入
        let mut worst = 0f32;
        for o in 0..n {
            for c in 0..k {
                let idx = o * k + c;
                let nib = ((words[idx / 8] >> (4 * (idx % 8))) & 0xF) as f32;
                let sc = got_sc[o * (k / 32) + c / 32];
                let deq = (nib - 8.0) * sc;
                worst = worst.max((deq - w[idx]).abs() / sc.max(1e-6));
            }
        }
        assert!(worst <= 0.75, "反量化误差 {worst} 格（应 ≤ 0.75 格）");
        let _ = w_orig;
    }

    /// 形状门：不满足 g32 本征形状必须**响亮拒**（不是静默半量化）。
    #[test]
    fn w4g32_pack_shape_gate_is_loud() {
        let xf = W4G32Pack {
            rows: 1,
            cols: 2048,
        };
        assert!(xf.slots().is_err(), "out=1 不该放行");
        let xf = W4G32Pack {
            rows: 512,
            cols: 2048,
        };
        assert!(xf.slots().is_ok(), "k/v 形状应放行");
    }
}


#[cfg(test)]
mod fp8_block_pack_tests {
    use super::*;
    use crate::formats::source::SrcDtype;

    #[test]
    fn fast_fp8_linear_encoder_roundtrip() {
        let mut seeds: Vec<f32> = vec![
            0.0,
            -0.0,
            0.0078125,
            -0.0078125,
            0.015625,
            0.001953125,
            -0.001953125,
            1.0,
            -1.0,
            448.0,
            -448.0,
            449.0,
        ];
        let mut st = 0x1234_5678u32;
        for _ in 0..20_000 {
            st = st.wrapping_mul(1664525).wrapping_add(1013904223);
            let f = (st as f32 / 4294967296.0) * 900.0 - 450.0;
            seeds.push(f);
        }
        for v in seeds {
            let code = encode_fp8_linear(v);
            assert_ne!(code & 0x7f, 0x7f, "编码器不应产 NaN 码: {v}");
            let deq = decode_fp8_linear(code);
            let tol = (v.abs() * 0.08).max(0.008);
            assert!((deq - v).abs() <= tol, "v={v} code={code:#x} deq={deq} tol={tol}");
        }
    }

    #[test]
    fn fp8_block_pack_slots_and_roundtrip() {
        let (n, k) = (130usize, 256usize);
        // 行 1 全零，测试 scale=0 边界；其余确定性值
        let w: Vec<f32> = (0..n * k)
            .map(|i| {
                let (r, c) = (i / k, i % k);
                if r >= 128 && c >= 128 {
                    0.0
                } else {
                    ((c as f32) * 0.37 + (r as f32) * 0.11).sin() * 2.0
                }
            })
            .collect();
        let src: Vec<u8> = w
            .iter()
            .flat_map(|v| half::bf16::from_f32(*v).to_le_bytes())
            .collect();
        let xf = Fp8BlockPack { rows: n, cols: k };
        let slots = xf.slots().unwrap();
        assert_eq!(slots[0].shape, vec![n, k]);
        assert_eq!(slots[0].dtype, Dtype::F8E4M3);
        assert_eq!(slots[1].shape, vec![2, 2]);
        assert_eq!(slots[1].dtype, Dtype::F32);
        let mut outs: Vec<Vec<u8>> = slots.iter().map(|s| vec![0u8; s.bytes()]).collect();
        xf.run(&mut TransformCtx {
            src_bytes: &src,
            src_dt: SrcDtype::BF16,
            rows: n,
            cols: k,
            outs: &mut outs,
            scalars: &mut [],
        })
        .unwrap();
        let scales: Vec<f32> = outs[1]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(scales[3], 0.0, "全零块 scale 必须为 0.0");
        for r in 0..n {
            for c in 0..k {
                let scale = scales[(r / 128) * 2 + c / 128];
                let deq = decode_fp8_linear(outs[0][r * k + c]) * scale;
                let v = half::bf16::from_f32(w[r * k + c]).to_f32();
                let err = (deq - v).abs();
                let tol = (v.abs() * 0.07).max(scale * 0.064);
                assert!(err <= tol, "r={r} c={c} v={v} deq={deq} err={err} tol={tol}");
            }
        }
    }

    #[test]
    fn fp8_block_pack_rejects_bad_shape_and_nonfinite() {
        assert!(Fp8BlockPack { rows: 8, cols: 192 }.slots().is_err());
        let xf = Fp8BlockPack {
            rows: 1,
            cols: 128,
        };
        let src: Vec<u8> = vec![0u8; 128 * 2];
        let outs = || vec![vec![0u8; 128], vec![0u8; 4]];
        let mut o = outs();
        xf.run(&mut TransformCtx {
            src_bytes: &src,
            src_dt: SrcDtype::F16,
            rows: 1,
            cols: 128,
            outs: &mut o,
            scalars: &mut [],
        })
        .unwrap();
        // NaN source
        let mut src_nan = src.clone();
        src_nan[0..2].copy_from_slice(&0x7fc0u16.to_le_bytes());
        let mut o2 = outs();
        assert!(xf
            .run(&mut TransformCtx {
                src_bytes: &src_nan,
                src_dt: SrcDtype::F16,
                rows: 1,
                cols: 128,
                outs: &mut o2,
                scalars: &mut [],
            })
            .is_err());
    }
}
