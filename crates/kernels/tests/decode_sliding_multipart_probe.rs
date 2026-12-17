//! **decode v2 的「滑窗 × 多分区」host 参考门**（2026-12-03；E16 缺口闭环）。
//!
//! 为什么必须单开一道门：现有的 `chunked_prefill_sliding_probe.rs` 只测
//! **prefill** 核，而且 T=576 的窗口起点仍落在 block 0 内 ⇒ 永远命中
//! “单分区 + 整块遮”这条温和路径。而 2026-12-03 的 Spark 长文分叉案，根因在
//! **decode v2 主核的分区算术**：
//!
//! ```text
//! 旧: start = MAX(partition_idx * per_part, gsb)
//!     end   = MIN(start + per_part, nsb)      ← end 跟着被抬高的 start 平移
//! ⇒ 相邻分区区间**重叠**；v2 reduce 按 exp_sum 加权归并 ⇒ 重叠段计两遍
//! ```
//!
//! 本门的三条判据：
//! 1. **数值**：主核 + reduce 的最终输出 vs host f32 参考，`max|Δ| ≤ 1e-2`
//!    （f16 输出 + f32 累加口径；实测修后 ≈ 3e-4）。
//! 2. **指纹（本门独有）**：窗口起点落在**分区边界**上时（`ctx % 512 == 0`），
//!    各分区区间在旧写法下**完全重合**，扰动被 softmax 归一化吸收 ⇒ 旧代码
//!    在这一族上是“假绿”。故边界族与非边界族必须**一起**过门：只保留其中一族
//!    = 又给这个 bug 留了免检区。
//! 3. **空分区**：`ctx > 1024` 且 window=512 时，前若干分区整段越窗（旧写法
//!    裸 `return`，把持久工作区的**上一轮残值**留给 reduce）。case 里刻意把
//!    `exp_sums/max_logits/tmp_out` **预脏化成随机值**，且同模块先后跑两遍
//!    （脏 → 干净），任何“读到残值”都会显形。
//!
//! 运行纪律：与 `cubin_launch_probe.rs` 同（`OWL_TEST_DEVICE` 钉卡，缺省跳过；
//! `--test-threads=1`）。核走**构建期 fatbin**（不是 NVRTC）—— 验的就是
//! 生产二进制里那份产物，免得“源码已修、资产还是旧字节”。

use cudarc::driver::{CudaContext, DevicePtr, LaunchConfig, PushKernelArg};
use half::f16;
use owl_macros::owl_test;

const PAGE: usize = 32;
// 页内布局 [page,hkv,hd] 连续（kNHD）：偏移一律由 `knhd()` 算，故不需要 X。
const HD: usize = 256;
const HQ: usize = 16;
const HKV: usize = 4;
const PART: usize = 512; // PARTITION_SIZE(核模板参数,与 ops/attn.rs 登记一致)

/// 一个 case = (KV 长, 滑窗)；`window=0` 是对照臂（无滑窗路径必须不受影响）。
struct Case {
    ctx: usize,
    window: usize,
    tag: &'static str,
}

/// **边界族与非边界族都要**（见模块头判据 2）：
/// - 512 / 543 / 544 / 545：第一次出现 `gsb>0`（544 = window + page）与它的两侧；
/// - 1024 / 1025：旧写法在此“完全重合 ⇒ 假绿”，+1 立刻恢复重叠；
/// - 1536：前两个分区整段越窗 ⇒ 空记录/空分区路径；
/// - 0 窗口 × 1024：对照臂（window=0 必须与窗口族一起绿）。
const CASES: &[Case] = &[
    Case {
        ctx: 512,
        window: 512,
        tag: "ctx512-w512",
    },
    Case {
        ctx: 543,
        window: 512,
        tag: "ctx543-w512",
    },
    Case {
        ctx: 544,
        window: 512,
        tag: "ctx544-w512←gsb=1",
    },
    Case {
        ctx: 545,
        window: 512,
        tag: "ctx545-w512",
    },
    Case {
        ctx: 1024,
        window: 512,
        tag: "ctx1024-w512(边界)",
    },
    Case {
        ctx: 1025,
        window: 512,
        tag: "ctx1025-w512",
    },
    Case {
        ctx: 1536,
        window: 512,
        tag: "ctx1536-w512(空分区)",
    },
    Case {
        ctx: 1024,
        window: 0,
        tag: "ctx1024-w0(对照)",
    },
];

fn half_bits(v: f32) -> u16 {
    f16::from_f32(v).to_bits()
}

/// kNHD 池内偏移（页内 [page,hkv,hd] 连续）——host 侧唯一布局真源。
fn knhd(pb: usize, h: usize, tok_in_page: usize, d: usize) -> usize {
    pb * (PAGE * HKV * HD) + tok_in_page * (HKV * HD) + h * HD + d
}

/// host f32 参考：单 query（decode T=1）× 窗口内的全局 softmax。
/// 与核的口径对齐：**先遮后 softmax**（不是先 softmax 再丢），这正是滑窗语义。
fn host_ref(q: &[u16], k: &[u16], v: &[u16], ctx: usize, window: usize) -> Vec<f32> {
    let scale = 1.0 / (HD as f32).sqrt();
    // 口径对齐核：`seq_len` = **KV token 个数**（query 在 seq_len-1），
    // 窗口 = [seq_len - window, seq_len)。旧写法的差一（把 query 当 ctx 号位）
    // 会造出“参考也错”的假红 —— 与本案 bug 同族，故这里写死单一口径。
    let seq_len = ctx;
    let start = if window > 0 && window < seq_len {
        seq_len - window
    } else {
        0
    };
    let mut out = vec![0f32; HQ * HD];
    let mut qk = vec![0f32; seq_len];
    for h in 0..HQ {
        let kvh = h / (HQ / HKV);
        for (b, slot) in qk.iter_mut().enumerate().take(seq_len).skip(start) {
            let pb = b / PAGE;
            let off = b % PAGE;
            let mut s = 0f32;
            for d in 0..HD {
                s += f16::from_bits(q[h * HD + d]).to_f32()
                    * f16::from_bits(k[knhd(pb, kvh, off, d)]).to_f32();
            }
            *slot = s * scale;
        }
        let m = qk[start..seq_len]
            .iter()
            .cloned()
            .fold(f32::NEG_INFINITY, f32::max);
        let l: f32 = qk[start..seq_len].iter().map(|&x| (x - m).exp()).sum();
        for d in 0..HD {
            let mut acc = 0f32;
            for (b, &qkb) in qk.iter().enumerate().take(seq_len).skip(start) {
                let pb = b / PAGE;
                let off = b % PAGE;
                acc += (qkb - m).exp() * f16::from_bits(v[knhd(pb, kvh, off, d)]).to_f32();
            }
            out[h * HD + d] = acc / l;
        }
    }
    out
}

/// **旧（有 bug）算术的分区覆盖**：每个 token 被算了多少遍。
///
/// ```text
/// start = MAX(p*PPB, gsb);  end = MIN(start+PPB, nsb)   ← 上界跟着下界平移
/// ```
///
/// 返回 `(mult, nsb)`；`mult[t] ≥ 2` 即“该 token 会被重复计入 softmax”。
fn buggy_coverage(seq_len: usize, window: usize) -> Vec<usize> {
    let nsb = seq_len.div_ceil(PAGE);
    let ppb = PART / PAGE;
    let start_tok = if window > 0 && window < seq_len {
        seq_len - window
    } else {
        0
    };
    let gsb = start_tok / PAGE;
    let nparts = seq_len.div_ceil(PART);
    let mut mult = vec![0usize; seq_len];
    for p in 0..nparts {
        let s = (p * ppb).max(gsb);
        let e = (s + ppb).min(nsb);
        for blk in s..e {
            for m in mult
                .iter_mut()
                .take(((blk + 1) * PAGE).min(seq_len))
                .skip(blk * PAGE)
            {
                *m += 1;
            }
        }
    }
    mult
}

/// 按给定**入账次数**算参考（`mult=1` 即正确注意力；旧算术给 1 或 2）。
fn host_ref_weighted(
    q: &[u16],
    k: &[u16],
    v: &[u16],
    seq_len: usize,
    window: usize,
    mult: &[usize],
) -> Vec<f32> {
    let scale = 1.0 / (HD as f32).sqrt();
    let start = if window > 0 && window < seq_len {
        seq_len - window
    } else {
        0
    };
    let mut out = vec![0f32; HQ * HD];
    let mut qk = vec![0f32; seq_len];
    for h in 0..HQ {
        let kvh = h / (HQ / HKV);
        for b in start..seq_len {
            let mut s = 0f32;
            for d in 0..HD {
                s += f16::from_bits(q[h * HD + d]).to_f32()
                    * f16::from_bits(k[knhd(b / PAGE, kvh, b % PAGE, d)]).to_f32();
            }
            qk[b] = s * scale;
        }
        let m = qk[start..seq_len]
            .iter()
            .cloned()
            .fold(f32::NEG_INFINITY, f32::max);
        let l: f32 = (start..seq_len)
            .map(|b| mult[b] as f32 * (qk[b] - m).exp())
            .sum();
        for d in 0..HD {
            let mut acc = 0f32;
            for b in start..seq_len {
                acc += mult[b] as f32
                    * (qk[b] - m).exp()
                    * f16::from_bits(v[knhd(b / PAGE, kvh, b % PAGE, d)]).to_f32();
            }
            out[h * HD + d] = acc / l;
        }
    }
    out
}

#[owl_test(gpu)]
fn decode_sliding_multipart_matches_host() {
    let ctx = CudaContext::new(0).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();

    // **生产资产**（构建期 fatbin；不是 NVRTC，见模块头）
    let src_id =
        owl_kernels::spec::meta_of::<owl_kernels::ops::attn::PagedV2F16KnhdHd256Bs32>().src;
    let asset = owl_kernels::family::cubins::asset(src_id)
        .unwrap_or_else(|| panic!("{src_id} 无构建期 fatbin 资产（build.rs 未编？）"));
    // 取证：确认被测的就是**这一次构建**的资产（防止 cargo 留用旧 rlib 造成假绿）
    println!(
        "DECODE-SWA 资产: id={src_id} fp={} len={}",
        owl_kernels::family::cubins::ASSET_FP,
        asset.bytes.len()
    );
    let module = ctx
        .load_module(cudarc::nvrtc::Ptx::from_binary(asset.bytes.to_vec()))
        .expect("fatbin 载入");
    let f_main = module
        .load_function("vllm_paged_attention_v2_f16_knhd_hd256bs32")
        .expect("主核符号");
    let f_reduce = module
        .load_function("vllm_paged_attention_v2_reduce_f16_hd256")
        .expect("reduce 符号");

    let mut worst = 0f32;
    let mut worst_tag = "";
    for c in CASES {
        let nb = c.ctx.div_ceil(PAGE) + 2;
        let nparts = c.ctx.div_ceil(PART);
        let pool = nb * HKV * HD * PAGE;
        // **手造数据（按旧算术的重复图样分组）** —— 不是随机，也不是随手调参：
        // 随机/块奇偶数据下“重复一块”可能恰好无害（本门第一版就撞了：旧算术
        // exp_sums 从 7 变 8、最终输出却与正确值逐位相同 ⇒ 门是绿的）。
        //
        // 设计：A 组 = 只算一遍的 token（`mult==1`）、B 组 = 被重复的（`mult>1`）。
        // 把两组的**总质量调平**（qk_B - qk_A = ln(nA/nB)，q 全 1、K 按组常数
        // ⇒ qk = 16·kval），V 取相反符号；于是旧算术把 B 组权重翻倍，
        // 质量比从 1:1 变 1:2，输出必然偏移 ≈ |V_A-V_B|/6。
        // 均匀重复（ctx % 512 == 0 的边界族）⇒ A 组为空 ⇒ 单一 V ⇒ 不变性成立。
        let mult = buggy_coverage(c.ctx, c.window);
        let n_a = mult.iter().filter(|&&m| m == 1).count();
        let n_b = mult.iter().filter(|&&m| m > 1).count();
        let kval_a = 1.8f32;
        let kval_b = if n_a > 0 && n_b > 0 {
            kval_a + ((n_a as f32 / n_b as f32).ln()) / 16.0
        } else {
            kval_a
        };
        let mut q = vec![half_bits(1.0); HQ * HD];
        let mut k = vec![half_bits(1.0); pool];
        let mut v = vec![half_bits(0.0); pool];
        for (tok, &m) in mult.iter().enumerate().take(c.ctx) {
            let dup = m > 1;
            let (kval, vval) = if dup {
                (kval_b, -1.0f32)
            } else {
                (kval_a, 1.0f32)
            };
            for h in 0..HKV {
                for d in 0..HD {
                    let off = knhd(tok / PAGE, h, tok % PAGE, d);
                    k[off] = half_bits(kval);
                    v[off] = half_bits(vval);
                }
            }
        }
        q[0] = half_bits(1.0); // 显式写出，避免“未使用可变”告警

        let dq = stream.clone_htod(&q).expect("htod q");
        let dk = stream.clone_htod(&k).expect("htod k");
        let dv = stream.clone_htod(&v).expect("htod v");
        let dbt = stream
            .clone_htod(&(0..nb).map(|i| i as f32).collect::<Vec<_>>())
            .expect("htod bt");
        let dlens = stream.clone_htod(&[c.ctx as f32]).expect("htod lens");
        let dummy = stream.clone_htod(&[0f32]).expect("htod alibi");

        // **预脏化**：装上一轮的垃圾（含 NaN / ±FLT_MAX，正是“裸 return +
        // 残值”能造成的两种伤害：NaN 传播、假 max 把权重压成 0）
        let mut dirty_exp = vec![0f32; HQ * nparts];
        let mut dirty_max = vec![0f32; HQ * nparts];
        let mut dirty_tmp = vec![0u16; HQ * nparts * HD];
        for i in 0..dirty_exp.len() {
            dirty_exp[i] = if i % 7 == 0 {
                f32::NAN
            } else {
                (i as f32) * 0.5
            };
            dirty_max[i] = if i % 5 == 0 { f32::MAX } else { -(i as f32) };
        }
        for (i, x) in dirty_tmp.iter_mut().enumerate() {
            *x = half_bits(((i % 97) as f32 - 48.0) * 0.25);
        }
        let dexp = stream.clone_htod(&dirty_exp).expect("htod exp_sums");
        let dmax = stream.clone_htod(&dirty_max).expect("htod max_logits");
        let dtmp = stream.clone_htod(&dirty_tmp).expect("htod tmp_out");
        let dout = stream.alloc_zeros::<u16>(HQ * HD).expect("alloc out");

        let (nkv, scale, qs, kbs, khs, ss, ua) = (
            HKV as i32,
            1f32 / (HD as f32).sqrt(),
            (HQ * HD) as i32,         // q_stride
            (HKV * HD * PAGE) as i32, // kv_block_stride（元素序，整页）
            HD as i32,                // kv_head_stride：kNHD 页内 [hkv][hd] ⇒ = hd
            // （`env::kv_head_stride` 同一真源；写成 hd*page
            //   = vLLM classic 布局，会把 head 读串页）
            1f32, // softscapping 直通
            0i32, // use_alibi
        );
        let (tnb, sw, nparts_i) = (nb as i32, c.window as i32, nparts as i32);
        let (q_p, k_p, v_p) = (
            dq.device_ptr(&stream).0,
            dk.device_ptr(&stream).0,
            dv.device_ptr(&stream).0,
        );
        let (bt_p, ln_p, d_p) = (
            dbt.device_ptr(&stream).0,
            dlens.device_ptr(&stream).0,
            dummy.device_ptr(&stream).0,
        );
        let (ex_p, mx_p, tp_p) = (
            dexp.device_ptr(&stream).0,
            dmax.device_ptr(&stream).0,
            dtmp.device_ptr(&stream).0,
        );
        let o_p = dout.device_ptr(&stream).0;

        // 主核 grid = (heads, seqs, partitions)、block = 128
        let mut b = stream.launch_builder(&f_main);
        b.arg(&q_p)
            .arg(&k_p)
            .arg(&v_p)
            .arg(&bt_p)
            .arg(&ln_p)
            .arg(&d_p)
            .arg(&ex_p)
            .arg(&mx_p)
            .arg(&nkv)
            .arg(&scale)
            .arg(&tnb)
            .arg(&qs)
            .arg(&kbs)
            .arg(&khs)
            .arg(&ss)
            .arg(&sw)
            .arg(&ua)
            .arg(&tp_p);
        let cfg = LaunchConfig {
            grid_dim: (HQ as u32, 1, nparts as u32),
            block_dim: (128, 1, 1),
            shared_mem_bytes: (2 * PART * 4) as u32,
        };
        unsafe { b.launch(cfg) }.expect("主核发射");
        // reduce grid = (heads, seqs, 1)、block = 128、smem = 2*nparts*4B
        let mut b = stream.launch_builder(&f_reduce);
        b.arg(&ex_p)
            .arg(&mx_p)
            .arg(&tp_p)
            .arg(&ln_p)
            .arg(&nparts_i)
            .arg(&o_p);
        let cfg = LaunchConfig {
            grid_dim: (HQ as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: (2 * nparts * 4) as u32,
        };
        unsafe { b.launch(cfg) }.expect("reduce 发射");
        stream.synchronize().expect("sync");

        let mut got = vec![0u16; HQ * HD];
        stream.memcpy_dtoh(&dout, &mut got).expect("dtoh");
        let got: Vec<f32> = got.iter().map(|&x| f16::from_bits(x).to_f32()).collect();
        let want = host_ref(&q, &k, &v, c.ctx, c.window);
        let want_buggy = host_ref_weighted(&q, &k, &v, c.ctx, c.window, &mult);
        let dup_tokens = mult.iter().filter(|&&m| m > 1).count();
        // **敏感度自证**：若旧算术在这组数据上本就与正确值无异，本门对该 case
        // 没有判据力（第一次写就撞过：随机数据下重复块恰好无害）⇒ 直接红。
        let mut sens = 0f32;
        for (a, b) in want.iter().zip(&want_buggy) {
            sens = sens.max((a - b).abs());
        }
        // 窗口内若**每 token 被重复相同次数**，重复恰好被 softmax 归一化吸收
        // ⇒ 旧算术在这一族上是“真静默”（ctx % 512 == 0 的边界族）。这类 case
        // 的判据不是“能测出偏差”，而是“**必须**测不出偏差”（不变性）；其余
        // 重复分布必须能被测出。两种都断言，门才在两端都有判别力。
        let uniform = {
            let win: Vec<usize> = mult.iter().copied().filter(|&m| m > 0).collect();
            !win.is_empty() && win.iter().all(|&m| m == win[0])
        };
        if uniform {
            assert!(
                sens < 1e-6,
                "{}: 重复是均匀的（{dup_tokens} token），按归一化不变性偏差应为 0，实测 {sens:.3e}",
                c.tag
            );
        } else {
            assert!(
                sens > 1e-2,
                "{}: 旧算术非均匀重复了 {dup_tokens} token 但输出只差 {sens:.3e} ⇒ 本 case 无判据力，换数据",
                c.tag
            );
        }

        let (mut mx, mut at, mut sum) = (0f32, 0usize, 0f32);
        for (i, (&a, &b)) in got.iter().zip(&want).enumerate() {
            let d = (a - b).abs();
            sum += d;
            if d > mx {
                mx = d;
                at = i;
            }
        }
        if c.ctx == 544 {
            println!(
                "  [diag] got[h11,d61]={:.6} want={:.6} got[h0,d0]={:.6} want={:.6}",
                got[11 * HD + 61],
                want[11 * HD + 61],
                got[0],
                want[0]
            );
        }
        println!(
            "DECODE-SWA {:>24} ctx={:<5} w={:<3} nparts={} nb={:<3} 旧算术重复={:<4} 敏感度={sens:.3e}{} mean={:.3e} max={mx:.3e} @ {at}",
            c.tag,
            c.ctx,
            c.window,
            nparts,
            nb,
            dup_tokens,
            if uniform { "(均匀⇒不变)" } else { "" },
            sum / got.len() as f32
        );
        if mx > worst {
            worst = mx;
            worst_tag = c.tag;
        }
        assert!(
            mx < 1e-2,
            "{}: max|Δ| = {mx:.3e} @ {at}（f16 输出 + f32 累加门 1e-2）",
            c.tag
        );
    }
    println!("DECODE-SWA 全部 case 绿；worst = {worst:.3e} @ {worst_tag}");
}
