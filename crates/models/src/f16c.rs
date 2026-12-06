//! f16 装载转换热路径(2026-10-01 自 owl-f16c 独立 crate 收编入 models;
//! 唯一消费者本就是本 crate 的 formats 装载链)。
//!
//! 历史与补偿(原 crate 头注释):std::arch intrinsic 是 `#[inline]`
//! 小包装,debug 档不内联 —— 每 4 元素 5 次调用税,裸循环也只剩
//! ~80MB/s(微基准定谳,2026-09-26);而装载测试跑 debug。原方案 =
//! 独立 crate + workspace `opt-level=3` 覆盖;并入 models 后覆盖失效,
//! 补偿 = 外层入口每 buffer 仅一次调用(无调用税)+ std arch
//! intrinsic 自带 `#[inline(always)]` 在 O0 就地展开,**吞吐由微基准
//! 门验收**(`tests::bench_throughput_note`;若回退 ~80MB/s 则重启
//! 独立 crate 方案再议)。
//!
//! 舍入语义:vcvtps2ph imm=0(RNE)与 `half::f16::from_f32` 一致,
//! checksum 逐位门可证;bf16→f32 为零舍入精确展宽。

/// f16c 运行时探测(OnceLock 缓存)
fn has_f16c() -> bool {
    static DET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DET.get_or_init(|| std::arch::is_x86_feature_detected!("f16c"))
}


/// **并行分段阈值**（元素数；≥ 它就按核数切段并行转换）。
///
/// 2026-12-06 装载性能：`[load] debug_tap` 实测 convert 相在 TP2 冷载里
/// 占 **54%**（单 rank 9.7s / 18.1s），其中 `embed_tokens`（970MiB BF16）
/// 单键 3.26s —— F16C 每轮 4 元素单线程，吞吐只有内存带宽的 ~1/10。
/// 转换是纯数据处理（无状态、无 I/O 顺序），分段并行是零风险加速。
const PAR_MIN_ELEMS: usize = 1 << 20; // 1M 元素（BF16/F16 各 2MiB）

/// 分段并行（`f` 收 (src 段, dst 段)）。段按元素对齐，尾段由 `f` 自己处理。
fn par_chunks(
    src: &[u8],
    dst: &mut [u8],
    elem_bytes_in: usize,
    elem_bytes_out: usize,
    f: impl Fn(&[u8], &mut [u8]) + Sync,
) {
    let n = src.len() / elem_bytes_in;
    let threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1)
        .clamp(1, 16);
    if n < PAR_MIN_ELEMS || threads <= 1 {
        f(src, dst);
        return;
    }
    let per = n.div_ceil(threads).max(1);
    let (si, di) = (per * elem_bytes_in, per * elem_bytes_out);
    let f = &f;
    // 段按元素对齐；每段独立转换（`f` 自带尾部落回标量）。
    std::thread::scope(|sc| {
        let mut s_rest = src;
        let mut d_rest = dst;
        while !s_rest.is_empty() {
            let sn = si.min(s_rest.len());
            let sn = sn - sn % elem_bytes_in; // 元素对齐
            let dn = sn / elem_bytes_in * elem_bytes_out;
            let (s_chunk, s_next) = s_rest.split_at(sn);
            let (d_chunk, d_next) = d_rest.split_at_mut(dn);
            s_rest = s_next;
            d_rest = d_next;
            sc.spawn(move || f(s_chunk, d_chunk));
        }
        // 尾段（元素对齐后通常为空；有则本线程转）
        if !s_rest.is_empty() {
            f(s_rest, d_rest);
        }
    });
}

/// bf16 字节 → f16 字节(4 宽 F16C;非 x86 / 无 f16c 回退标量 half)
#[inline]
pub fn bf16_bytes_to_f16_bytes(src: &[u8], dst: &mut [u8]) {
    debug_assert!(dst.len() >= src.len());
    let one = |s: &[u8], d: &mut [u8]| {
        #[cfg(target_arch = "x86_64")]
        {
            if has_f16c() {
                // SAFETY:运行时已探明 f16c;src/dst 不重叠,按 2 字节配对
                unsafe { bf16_to_f16_f16c(s, d) };
                return;
            }
        }
        for (i, c) in s.chunks_exact(2).enumerate() {
            let f = f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16);
            d[i * 2..i * 2 + 2].copy_from_slice(&half::f16::from_f32(f).to_le_bytes());
        }
    };
    par_chunks(src, dst, 2, 2, one);
}

/// f16 字节 → bf16 字节(E5-DF3 同日十四;装载器 BF16 want 安全网 ——
/// W4A16/BF16 检查点 passthrough 权重原生 BF16,直拷臂为主路径,本
/// 转换只服务 f16 源testdata/小权重)。f16→f32 精确展宽,f32→bf16 =
/// half::bf16 RNE 舍入(尾数 10→7 位截断,与 sglang .to(bf16) 同式)。
#[inline]
pub fn f16_bytes_to_bf16_bytes(src: &[u8], dst: &mut [u8]) {
    debug_assert!(dst.len() >= src.len());
    for (i, c) in src.chunks_exact(2).enumerate() {
        let f = half::f16::from_le_bytes([c[0], c[1]]).to_f32();
        dst[i * 2..i * 2 + 2].copy_from_slice(&half::bf16::from_f32(f).to_le_bytes());
    }
}

/// U4 仿射反量化 → f16 字节(U4B8 语义:w = (q-8) × scale)。
/// 行主序 [out, k];packed i32 [out, k/8](LSB-first 每 i32 8 nibble);
/// scales f32 [out, k/128]。128 % 8 == 0 ⇒ 每个 i32 的 8 个 nibble
/// 必落在同一 group(scale 每 i32 取一次,免逐元素除法)。
/// rayon 按行组并行;吞吐依赖下方 f32_slice_to_f16_bytes 的 SIMD 路径
/// (原 opt 覆盖 crate 时代治本案 2026-09-28 的放置先例)。
#[inline]
pub fn dequant_u4_affine_f16_bytes(
    packed: &[i32],
    scales: &[f32],
    out: usize,
    k: usize,
    dst: &mut [u8],
) {
    use rayon::prelude::*;
    debug_assert_eq!(packed.len(), out * (k / 8));
    debug_assert_eq!(scales.len(), out * (k / 128));
    debug_assert!(dst.len() >= out * k * 2);
    let groups = k / 128;
    let kpr = k / 8;
    const ROWS_PER_TASK: usize = 32;
    dst.par_chunks_mut(k * 2 * ROWS_PER_TASK)
        .enumerate()
        .for_each(|(task, block)| {
            // 行组级一次分配,组内各行复用(免逐行堆分配)
            let mut tmp = vec![0f32; k];
            for (ri, row) in block.chunks_mut(k * 2).enumerate() {
                let r = task * ROWS_PER_TASK + ri;
                let sc_row = &scales[r * groups..(r + 1) * groups];
                let pk_row = &packed[r * kpr..(r + 1) * kpr];
                for (ci, v) in pk_row.iter().enumerate() {
                    let col0 = ci * 8;
                    let sc = sc_row[col0 / 128];
                    let v = *v as u32;
                    for j in 0..8 {
                        let q = ((v >> (4 * j)) & 0xF) as i32 - 8;
                        tmp[col0 + j] = (q as f32) * sc;
                    }
                }
                f32_slice_to_f16_bytes(&tmp, row);
            }
        });
}

/// f32 切片 → f16 字节(4 宽 F16C;回退标量 half)
#[inline]
pub fn f32_slice_to_f16_bytes(src: &[f32], dst: &mut [u8]) {
    debug_assert!(dst.len() >= src.len() * 2);
    #[cfg(target_arch = "x86_64")]
    {
        if has_f16c() {
            // SAFETY:运行时已探明 f16c;src/dst 不重叠
            unsafe { f32_to_f16_f16c(src, dst) };
            return;
        }
    }
    for (i, f) in src.iter().enumerate() {
        dst[i * 2..i * 2 + 2].copy_from_slice(&half::f16::from_f32(*f).to_le_bytes());
    }
}

/// f32 **字节** → f16 字节;源地址对齐**任意**(mmap 条目偏移不保证 4 对齐)。
///
/// 为什么要单开这个口(`f32_slice_to_f16_bytes` 不同):源字节常直接指向 mmap
/// 条目区(`entry.start + i*4`),而构 `&[f32]` **要求 4 字节对齐** —— 官方
/// writer 会把头 padding 到 8,但**规范不保证**(F8/奇数元素 BF16 条目会让
/// 后继条目变成 2 mod 4;非 padding writer 更是任意),强行 `from_raw_parts`
/// 就是 **UB**。病史(2026-10-17 审查):`safetensors::convert_chunk_into_bytes`
/// 的 F32→F16 臂正是这么写的,debug 档触发前置条件检查 = **非捕获性 abort**
/// (由新增的 dtype 矩阵门当场抓出;现存资产恰好全对齐 ⇒ 长期潜伏)。
/// 本口按字节读、用 `_mm_loadu_ps` 载入 ⇒ 与对齐无关,零拷贝零中间缓冲。
#[inline]
pub fn f32_bytes_to_f16_bytes(src: &[u8], dst: &mut [u8]) {
    debug_assert!(dst.len() >= (src.len() / 4) * 2);
    if src.len() / 4 >= PAR_MIN_ELEMS {
        let one = |s: &[u8], d: &mut [u8]| f32_bytes_to_f16_bytes_serial(s, d);
        par_chunks(src, dst, 4, 2, one);
        return;
    }
    f32_bytes_to_f16_bytes_serial(src, dst)
}

/// 单线程 f32 字节 → f16 字节（`f32_bytes_to_f16_bytes` 的串行内核）。
#[inline]
fn f32_bytes_to_f16_bytes_serial(src: &[u8], dst: &mut [u8]) {
    debug_assert!(dst.len() >= (src.len() / 4) * 2);
    #[cfg(target_arch = "x86_64")]
    {
        if has_f16c() {
            // SAFETY:运行时已探明 f16c;只读 4·n 字节、只写 2·n 字节,src/dst 不重叠
            unsafe { f32_bytes_to_f16_f16c(src, dst) };
            return;
        }
    }
    for (i, c) in src.chunks_exact(4).enumerate() {
        let f = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        dst[i * 2..i * 2 + 2].copy_from_slice(&half::f16::from_f32(f).to_le_bytes());
    }
}

// ⚠️ 下方两个 SIMD 环不能 #[inline(always)] —— E0755:inline(always)
// 与 #[target_feature] 互斥。调用税已被「每 buffer 一次调用」摊薄,
// 环体性能 = std arch intrinsic 的 O0 就地展开效果,微基准门验收。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c")]
unsafe fn bf16_to_f16_f16c(src: &[u8], dst: &mut [u8]) {
    use std::arch::x86_64::*;
    let n = src.len() / 2;
    let sp = src.as_ptr() as *const u16;
    let dp = dst.as_mut_ptr();
    let mut i = 0;
    while i + 4 <= n {
        let u = _mm_loadl_epi64(sp.add(i) as *const __m128i); // 4×u16
        let w = _mm_cvtepu16_epi32(u); // 4×i32(零扩展)
        let f = _mm_castsi128_ps(_mm_slli_epi32(w, 16)); // bf16 → f32(精确)
        let h = _mm_cvtps_ph::<0>(f); // 4×f16(imm 0 = RNE)
        _mm_storel_epi64(dp.add(i * 2) as *mut __m128i, h); // 低 64b = 8B
        i += 4;
    }
    for k in i..n {
        let f = f32::from_bits((*sp.add(k) as u32) << 16);
        let b = half::f16::from_f32(f).to_le_bytes();
        std::ptr::copy_nonoverlapping(b.as_ptr(), dp.add(k * 2), 2);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c")]
unsafe fn f32_to_f16_f16c(src: &[f32], dst: &mut [u8]) {
    use std::arch::x86_64::*;
    let n = src.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0;
    while i + 4 <= n {
        let f = _mm_loadu_ps(sp.add(i));
        let h = _mm_cvtps_ph::<0>(f);
        _mm_storel_epi64(dp.add(i * 2) as *mut __m128i, h);
        i += 4;
    }
    for k in i..n {
        let b = half::f16::from_f32(*sp.add(k)).to_le_bytes();
        std::ptr::copy_nonoverlapping(b.as_ptr(), dp.add(k * 2), 2);
    }
}

/// 字节源版(未对齐安全):从头指针按 4 字节载入(`_mm_loadu_ps`)。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c")]
unsafe fn f32_bytes_to_f16_f16c(src: &[u8], dst: &mut [u8]) {
    use std::arch::x86_64::*;
    let n = src.len() / 4;
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0;
    while i + 4 <= n {
        let f = _mm_loadu_ps(sp.add(i * 4) as *const f32);
        let h = _mm_cvtps_ph::<0>(f);
        _mm_storel_epi64(dp.add(i * 2) as *mut __m128i, h);
        i += 4;
    }
    for k in i..n {
        let c = std::slice::from_raw_parts(sp.add(k * 4), 4);
        let f = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        let b = half::f16::from_f32(f).to_le_bytes();
        std::ptr::copy_nonoverlapping(b.as_ptr(), dp.add(k * 2), 2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_matches_half_scalar() {
        // 位型直喂:偶数 u16 当 bf16 高位(f32 = bits << 16)
        let bit_patterns: [u16; 14] = [
            0x0000, // +0
            0x8000, // -0
            0x3f80, // 1.0
            0xbf80, // -1.0
            0x7f80, // +inf
            0xff80, // -inf
            0x7fc0, // NaN
            0x42c8, // 100.0
            0x3e00, // 0.125(可精确表示)
            0x3d8f, // 0.0859…(需 RNE 舍入)
            0x0001, // 最小非规格(bf16)→ f16 下溢路径
            0x0080, // 非规格中段
            0x477f, // 接近 f16 上溢边界(65504 侧)
            0x4780, // bf16 65536 → f16 inf(溢出)
        ];
        let src: Vec<u8> = bit_patterns.iter().flat_map(|b| b.to_le_bytes()).collect();
        let mut got = vec![0u8; src.len()];
        bf16_bytes_to_f16_bytes(&src, &mut got);
        for (i, &b) in bit_patterns.iter().enumerate() {
            let f = f32::from_bits((b as u32) << 16);
            let want = half::f16::from_f32(f).to_le_bytes();
            assert_eq!(&got[i * 2..i * 2 + 2], &want, "elem {i} (bf16 {b:#06x})");
        }
    }

    /// **并行分段与串行逐位一致**（2026-12-06 装载性能收口）。
    ///
    /// 并行只在 ≥ [`PAR_MIN_ELEMS`] 时启用（小张量走原路），所以必须用
    /// **大 buffer** 把并行分支逼出来：2M 元素 = 8MiB(BF16) / 8MiB(F32)。
    /// 判据 = 与 `half::f16::from_f32`（RNE）**逐 u16 相等**，且分段边界
    /// 两侧值都不错位（乱序/越界会立刻炸在这里）。
    #[test]
    fn parallel_matches_serial_bitwise() {
        let n = (PAR_MIN_ELEMS * 2) + 3; // 非整段倍数 ⇒ 覆盖尾段
        let src: Vec<u8> = (0..n)
            .flat_map(|i| {
                let f = (i as f32 * 0.00037).sin() * 1e3;
                half::bf16::from_f32(f).to_le_bytes()
            })
            .collect();
        let mut got = vec![0u8; n * 2];
        bf16_bytes_to_f16_bytes(&src, &mut got);
        for i in 0..n {
            // bf16 位型 → f32 是**左移 16 位**（不是 f16 解释），再 RNE 落 f16。
            let b = u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]);
            let want = half::f16::from_f32(f32::from_bits((b as u32) << 16))
                .to_bits()
                .to_le_bytes();
            assert_eq!(
                got[i * 2..i * 2 + 2].to_vec(),
                want.to_vec(),
                "bf16→f16 idx={i} 并行产物与标量不符"
            );
        }

        let n32 = (PAR_MIN_ELEMS * 2) + 3;
        let src32: Vec<u8> = (0..n32)
            .flat_map(|i| ((i as f32 * 0.00021).cos() * 500.0).to_le_bytes())
            .collect();
        let mut got32 = vec![0u8; n32 * 2];
        f32_bytes_to_f16_bytes(&src32, &mut got32);
        for i in 0..n32 {
            let f = f32::from_le_bytes([
                src32[i * 4],
                src32[i * 4 + 1],
                src32[i * 4 + 2],
                src32[i * 4 + 3],
            ]);
            assert_eq!(
                got32[i * 2..i * 2 + 2].to_vec(),
                half::f16::from_f32(f).to_bits().to_le_bytes().to_vec(),
                "f32→f16 idx={i} 并行产物与标量不符"
            );
        }
    }

    #[test]
    fn f32_matches_half_scalar() {
        let src: Vec<f32> = [
            0.0,
            -0.0,
            1.0,
            -1.5,
            65504.0,
            65520.0,
            1e-8,
            5.9e-8,
            f32::INFINITY,
        ]
        .into_iter()
        .chain((0..1000).map(|i| i as f32 * 0.3717))
        .collect();
        let mut got = vec![0u8; src.len() * 2];
        f32_slice_to_f16_bytes(&src, &mut got);
        for (i, f) in src.iter().enumerate() {
            let want = half::f16::from_f32(*f).to_le_bytes();
            assert_eq!(&got[i * 2..i * 2 + 2], &want, "elem {i} ({f})");
        }
    }

    /// 微基准门(并入 models 的 inline 保速验收;头注释「历史与补偿」):
    /// debug 档下 bf16/f32 转换吞吐须 ≫ 80MB/s 原病线(目标数百 MB/s 级;
    /// 原 opt-3 独立 crate 时代 = GB/s 级,本门是回退线不是冲刺线)。
    /// 恒打印;吞掉断言风险为零(只测吞吐,数值正确性归上两用例)。
    #[test]
    fn bench_throughput_note() {
        let n = 32 << 20; // 32M 元素(f32 128MB / bf16 64MB)
        let src: Vec<f32> = (0..n).map(|i| (i % 65536) as f32).collect();
        let mut dst = vec![0u8; n * 2];

        let t = std::time::Instant::now();
        f32_slice_to_f16_bytes(&src, &mut dst);
        let f32_gbps = (n * 4) as f64 / t.elapsed().as_secs_f64() / 1e9;
        eprintln!("[f16c bench] f32→f16 debug 吞吐 = {f32_gbps:.2} GB/s");

        let src_bf16: Vec<u8> = dst.clone(); // 产物回喂(bf16 位型)
        let t = std::time::Instant::now();
        bf16_bytes_to_f16_bytes(&src_bf16, &mut dst);
        let bf16_gbps = src_bf16.len() as f64 / t.elapsed().as_secs_f64() / 1e9;
        eprintln!("[f16c bench] bf16→f16 debug 吞吐 = {bf16_gbps:.2} GB/s");

        // 门:≥ 0.4 GB/s(原病线 80MB/s 的 5×;原 opt-3 时代 GB/s 级。
        // CI 机差异敏感 → 门放宽到「量级正确」,数值细节看打印趋势)
        assert!(
            f32_gbps > 0.4,
            "f32→f16 debug 吞吐 {f32_gbps:.2} GB/s 过病线"
        );
        assert!(
            bf16_gbps > 0.4,
            "bf16→f16 debug 吞吐 {bf16_gbps:.2} GB/s 过病线"
        );
    }
}
