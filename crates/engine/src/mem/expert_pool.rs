//! **Paged Experts 的装载与运行时构建**（2026-12-05）。
//!
//! 设计正本：`docs/arch/qwen4-paged-experts-设计.md`。本模块只做三件事：
//!
//! ```text
//! ① host store：每层按格式切段（FP8 六段 / AWQ 九段），pinned host-mapped，
//!    用 `Qwen4BankSource::copy_native_into` 从检查点**直写**（TP 分片由源
//!    自己按 rank 取窗口，不经设备暂存）；
//! ② 槽 bank：每层同形设备块（E → K），`alloc_uninit`（随后 seed）；
//! ③ 驻留状态：res_slot / res_expert / lastuse / step / waves / step_slot /
//!    plan / plan_count（U32 小账），并 seed 前 K 个 expert。
//! ```
//!
//! 格式边界：
//! - `Fp8`：gate/up/down 的 e4m3 字节 + 128×128 f32 scale；
//! - `AwqG32`：gate/up/down 的 **nibble 对**（U8 视图，源是 i32 字）+
//!   per-(out,k32) BF16 scale + int4-packed U32 zero point（沿 out 8 行/字）。
//!
//! 边界（与 store 的分工）：本模块只**执行**装载/分配；布局与容量由
//! `[store.moe] device_slots` 显式声明，不做自动缩容/静默降级。

use std::path::Path;

use owl_iface::contract::{Bytes, DeviceClient, Dtype, ModelError};
use owl_models::formats::qwen4::load::open_qwen4_source_sharded;
use owl_models::formats::qwen4::Qwen4Cfg;
use owl_models::layers::qwen4::moe::expert_gemm::F8_SCALE_BLOCK;
use owl_models::layers::qwen4::moe::paged::{
    AwqBankTensors, AwqHostBank, GgufBankTensors, GgufHostBank, PagedExpertLayer, PagedHost,
    PagedHostBank, PagedQuant, PagedRing, PagedRuntime, PagedSlot, PagedSpec, PagedStat,
    PagedState,
};
use owl_models::layers::qwen4::moe::paged_cpu::{AwqHostPtrs, HostRegion};
use owl_models::layers::qwen4::moe::ExpertBankTensors;
use owl_models::module::WeightSource;
use owl_models::TensorOps;

fn scale_shape(rows: usize, cols: usize) -> (usize, usize) {
    (rows.div_ceil(F8_SCALE_BLOCK), cols.div_ceil(F8_SCALE_BLOCK))
}

/// 检查点里的 bank 键（与 `Qwen4BankSource::parse` 的虚拟键同形）。
fn bank_key(prefix: &str, layer: usize, proj: &str, suffix: &str) -> String {
    format!("{prefix}.layers.{layer}.mlp.experts.{proj}.{suffix}")
}

/// 一段 host store：分配 + 从检查点直写。
///
/// `copy_elems` 是**源侧原生元素数**（AWQ 的 i32 字 / bf16 scale），`bytes`
/// 是 bank 视图的字节数（AWQ 权重以 U8 nibble 视图落 bank，二者字节等长）。
/// host 段 + **装载分相**（`[load-bank]` 一行账的产地）。
///
/// 为什么把两段时长跟着返回值走：`host_alloc`（`cuMemHostAlloc` 页锁定）与
/// `copy_native_into`（mmap → pinned）是两种完全不同的瓶颈（前者受内核页锁定
/// 速度限、后者受页错误/内存带宽限），混成一个数就只能瞎猜。
struct HostSeg {
    block: Bytes,
    addr: u64,
    alloc_s: f64,
    copy_s: f64,
}

async fn host_segment<D: DeviceClient>(
    face: &mut D,
    src: &impl WeightSource,
    key: &str,
    copy_elems: usize,
    bytes: usize,
    name: &str,
) -> Result<HostSeg, ModelError> {
    let t_alloc = std::time::Instant::now();
    let (block, addr) = face.host_alloc(bytes, name.to_string()).await?;
    let alloc_s = t_alloc.elapsed().as_secs_f64();
    if addr == 0 {
        return Err(ModelError::Msg(format!(
            "Paged Experts: {name} host_alloc 返回空地址"
        )));
    }
    // SAFETY:
    // - `addr` 是 `cuMemHostAlloc(MAPPED|PORTABLE)` 的 host 地址，长度 = bytes；
    // - 段在本进程生命周期内常驻（owner 在 face），这里只写一次（装载期单线程）；
    // - 区间 = [0, bytes) 已由 `bytes` 计算保证；
    // - 写入发生在任何 GPU 读取（seed/前向）之前。
    let dst = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, bytes) };
    let t_copy = std::time::Instant::now();
    src.copy_native_into(key, 0, copy_elems, dst)?
        .ok_or_else(|| {
            ModelError::Msg(format!(
                "Paged Experts: 源不支持原始字节通道（键 `{key}`）—— host store 构建失败"
            ))
        })?;
    Ok(HostSeg {
        block,
        addr,
        alloc_s,
        copy_s: t_copy.elapsed().as_secs_f64(),
    })
}

/// **K=E 全驻留直种**：检查点 → 临时 host 缓冲 → 设备槽，不建 pinned host store。
///
/// 为什么需要：K=E 时 host bank 只用于 boot seed，运行期 `all_resident()`
/// 永远走设备槽；仍建 17 GiB pinned host（`cuMemHostAlloc` 一次 + 全量拷贝）
/// 会让 4080 档启动多付 ~30-40s。临时缓冲按 segment 分配（最大 256 MiB），
/// 拷完即释放，峰值不叠加。
async fn seed_direct<D: DeviceClient>(
    face: &mut D,
    src: &impl WeightSource,
    key: &str,
    part_elems: usize,
    part_bytes: usize,
    k: usize,
    dst: &Bytes,
) -> Result<(f64, f64), ModelError> {
    // **CPU 零拷贝直种**（2026-12-08，用户裁决：装载期不许 CPU 拷数据/解码）：
    // 按 expert 借源 mmap 的只读切片，一次 `htod_batch` 交给**拷贝引擎**（DMA）。
    // 旧式"mmap→host Vec→H2D"在 pageable 上只有 ~1 GB/s（15 GiB ⇒ 15 s）。
    let mut n_ok = 0usize;
    {
        let t_sl = std::time::Instant::now();
        let mut batch: Vec<(&Bytes, usize, &[u8])> = Vec::with_capacity(k);
        for e in 0..k {
            match src.raw_slice_at(key, e)? {
                Some(sl) if sl.len() == part_bytes => {
                    batch.push((dst, e * part_bytes, sl));
                    n_ok += 1;
                }
                _ => break,
            }
        }
        // 分相账（2026-12-19）：借切片 vs DMA。判定"直种慢在 DMA 还是源"
        // 靠这两段（此前 resident 档这两格恒 0，6 s 的 seed 是黑盒）。
        let t_slices = t_sl.elapsed().as_secs_f64();
        if n_ok == k {
            let t_dma = std::time::Instant::now();
            // **批量零拷贝**（2026-12-19）：`htod_batch` 会「客户端 to_vec +
            // 服务端 pinned staging 再拷一次」⇒ 19 GiB 源要付 38 GiB CPU
            // memcpy，实测只有 3.2 GiB/s；本口直发 host 指针（8.3 GiB/s 裸测）。
            // 源 = mmap 只读页（进程生命周期有效）⇒ 借用安全；末尾 sync 收口
            // （与旧 `htod_batch` 的"回执即完成"同语义）。
            face.htod_borrowed_batch(&batch)
                .await
                .map_err(|e| ModelError::Msg(format!("Paged Experts: 直种 {key} 失败: {e}")))?;
            face.sync()
                .await
                .map_err(|e| ModelError::Msg(format!("Paged Experts: 直种 {key} 收口失败: {e}")))?;
            return Ok((t_slices, t_dma.elapsed().as_secs_f64()));
        }
    }
    // 回退（派生键/分片档无法借用）：整段一次拷（仅此路径经 CPU）
    let bytes = k * part_bytes;
    let mut buf = vec![0u8; bytes];
    src.copy_native_into(key, 0, part_elems * k, &mut buf)?
        .ok_or_else(|| {
            ModelError::Msg(format!(
                "Paged Experts: 源不支持原始字节通道（键 `{key}`）—— 直种失败"
            ))
        })?;
    let t_dma = std::time::Instant::now();
    face.htod_borrowed_batch(&[(dst, 0, buf.as_slice())])
        .await
        .map_err(|e| ModelError::Msg(format!("Paged Experts: 直种 {key} 失败: {e}")))?;
    face.sync()
        .await
        .map_err(|e| ModelError::Msg(format!("Paged Experts: 直种 {key} 收口失败: {e}")))?;
    Ok((0.0, t_dma.elapsed().as_secs_f64()))
}

/// 设备段：按**字节数** `alloc_uninit`（U8 承载；随后 seed，不浪费 memset）。
async fn device_segment<D: DeviceClient>(
    face: &mut D,
    bytes: usize,
    name: &str,
) -> Result<Bytes, ModelError> {
    face.alloc_uninit(Dtype::U8, bytes, name).await
}

/// U32 状态写入（装载期一次；`data` 长度 = 4·elems）。
async fn upload_u32<D: DeviceClient>(
    face: &mut D,
    dst: &Bytes,
    data: &[u32],
    what: &str,
) -> Result<(), ModelError> {
    let raw = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
    };
    face.htod_batch(&[(dst, 0, raw)])
        .await
        .map_err(|e| ModelError::Msg(format!("Paged Experts: {what} 初始化失败: {e}")))
}

/// **seed + 读回门**：把 host 段前缀（前 K 个 expert）搬进槽，并逐段读回
/// `min(4 KiB, 段长)` 校验。
///
/// 单波命中路径会**直接使用**这些字节（不搬页），所以它必须无条件可信：
/// 抓 host_alloc / 前缀长度 / 异步序的静默错。
async fn seed_and_probe<D: DeviceClient>(
    face: &mut D,
    layer: usize,
    pairs: &[(&Bytes, &[u8], &str)],
) -> Result<(), ModelError> {
    {
        const PROBE_MAX: usize = 4096;
        for (dst, want_all, what) in pairs {
            // 首/中/尾三窗：只查首 4KB 会漏掉 expert 1..K-1 的槽 seed
            // （2026-12-12 K<E real-AWQ 乱码定位：首个 expert 永远是对的）。
            let probe = PROBE_MAX.min(want_all.len());
            let mut offs = vec![0usize];
            if want_all.len() > 2 * probe {
                offs.push((want_all.len() - probe) / 2);
                offs.push(want_all.len() - probe);
            }
            for off in offs {
                let mut got = vec![0u8; probe];
                face.dtoh_at(dst, off, &mut got).await.map_err(|e| {
                    ModelError::Msg(format!(
                        "Paged Experts: 层 {layer} {what} seed 读回失败 @{off}: {e}"
                    ))
                })?;
                let want = &want_all[off..off + probe];
                if got != want {
                    let first = got.iter().zip(want).position(|(a, b)| a != b);
                    return Err(ModelError::Msg(format!(
                        "Paged Experts: 层 {layer} {what} slot seed 与 host store 不一致（off={off} 首个差异 @{first:?}）"
                    )));
                }
            }
        }
    }
    Ok(())
}

/// seed 输入：host 段前缀（`k` 个 expert 的字节）。
fn prefix_bytes(addr: u64, bytes: usize) -> &'static [u8] {
    // SAFETY：host store 常驻且已写完；调用点保证 `bytes` = k·part_bytes。
    unsafe { std::slice::from_raw_parts(addr as *const u8, bytes) }
}

/// **槽 seed 的 host 视图**（2026-12-05 `[store.moe] profile`）：
///
/// - `rank = None`：槽 s ← expert s（旧行为，host 段前缀）；
/// - `rank = Some(r)`：槽 s ← expert `r[s]`（按路由热度放置），在 host 上
///   逐 expert 收集成连续 staging，再一次性 htod（boot 期一次性，~10 MiB/层）。
fn slot_staging(addr: u64, part: usize, k: usize, rank: Option<&[u32]>) -> Vec<u8> {
    match rank {
        None => prefix_bytes(addr, k * part).to_vec(),
        Some(r) => {
            let mut v = Vec::with_capacity(k * part);
            for &slot_ex in r.iter().take(k) {
                let ex = slot_ex as usize;
                // SAFETY：host 段常驻；expert 段 [ex*part, ex*part+part) 在段内。
                let src =
                    unsafe { std::slice::from_raw_parts((addr as *const u8).add(ex * part), part) };
                v.extend_from_slice(src);
            }
            v
        }
    }
}

/// **profile 的层行校验**（2026-12-17 复核）。
///
/// `rank[l]` 是「槽序 = 热度序」的专家号列表：`slot_staging` 按它算 host 偏移
/// （`addr + ex*part`），`build_state` 按它写 `res_slot[ex]` ⇒ 值越界 = **host
/// 越界读 + Rust 越界索引**（不是静默降级）。行短于 K、或前 K 个里有重复
/// （两个槽指向同一专家 ⇒ 另一个 expert 永远无槽）也必须响亮拒。
fn check_rank_row(row: &[u32], e: usize, k: usize, layer: Option<usize>) -> Result<(), ModelError> {
    let at = match layer {
        Some(l) => format!("层 {l} "),
        None => String::new(),
    };
    if row.len() < k {
        return Err(ModelError::Msg(format!(
            "Paged Experts: {at}profile 只给 {} 个专家号 < K={k}",
            row.len()
        )));
    }
    let mut seen = vec![false; e];
    for (s, &ex) in row.iter().take(k).enumerate() {
        if ex as usize >= e {
            return Err(ModelError::Msg(format!(
                "Paged Experts: {at}槽 {s} 的 profile 专家号 {ex} 越界（本 bank E={e}）——\
                 STRP 的专家号必须是**全局 id**；EP 窗口档要在读入时减 expert_base"
            )));
        }
        if seen[ex as usize] {
            return Err(ModelError::Msg(format!(
                "Paged Experts: {at}profile 专家号 {ex} 重复（槽序必须是前 K 个互异专家）"
            )));
        }
        seen[ex as usize] = true;
    }
    Ok(())
}

/// **`profile`(rank) × K=E = 语义矛盾**（2026-12-17 复核）：`rank` 的语义是
/// 「槽 s ← 专家 r[s]」（`slot_staging` 按它播种），而 **K=E 全驻留分支不走
/// plan/slot_ids**（`routed_forward_paged_impl` 的 all_resident 臂）——它把
/// `off` 的 expert bin 直接当槽号寻址 bank ⇒ 槽序被置换 = **读到别人的专家**
/// （静默错值）。`rank` 只对 K<E 搬页档有意义。
fn check_rank_needs_paging(spec: &PagedSpec) -> Result<(), ModelError> {
    if spec.rank.is_some() && spec.slots == spec.experts {
        return Err(ModelError::Msg(format!(
            "Paged Experts: profile(rank) 只在 K<E 搬页档有意义（得 K=E={}：全驻留按 \
             expert id 直接寻址槽 bank，槽序被热度档置换会读错专家）",
            spec.experts
        )));
    }
    Ok(())
}

/// 每层驻留状态（U32；res_slot/res_expert 初始 = 恒等，其余零）。
async fn build_state<D: DeviceClient>(
    face: &mut D,
    tag: &impl Fn(&str) -> String,
    e: usize,
    k: usize,
    rank: Option<&[u32]>,
) -> Result<PagedState, ModelError> {
    if let Some(r) = rank {
        check_rank_row(r, e, k, None)?;
    }
    let res_slot = face.alloc(Dtype::U32, e, &tag("state.res_slot")).await?;
    // expert → slot（u32::MAX = 不在槽里）；expert → 槽的顺序由 rank 决定。
    let mut res_slot_v: Vec<u32> = vec![u32::MAX; e];
    let res_expert_v: Vec<u32> = match rank {
        None => (0..k as u32).collect(),
        Some(r) => r[..k].to_vec(),
    };
    for (s, &ex) in res_expert_v.iter().enumerate() {
        res_slot_v[ex as usize] = s as u32;
    }
    upload_u32(face, &res_slot, &res_slot_v, &tag("state.res_slot")).await?;
    let res_expert = face.alloc(Dtype::U32, k, &tag("state.res_expert")).await?;
    upload_u32(face, &res_expert, &res_expert_v, &tag("state.res_expert")).await?;
    let lastuse = face.alloc(Dtype::U32, k, &tag("state.lastuse")).await?;
    let step = face.alloc(Dtype::U32, 1, &tag("state.step")).await?;
    let waves = face.alloc(Dtype::U32, e, &tag("state.waves")).await?;
    let step_slot = face.alloc(Dtype::U32, e, &tag("state.step_slot")).await?;
    let plan = face.alloc(Dtype::U32, 2 * k, &tag("state.plan")).await?;
    let plan_count = face.alloc(Dtype::U32, 1, &tag("state.plan_count")).await?;
    let hits = face.alloc(Dtype::U32, e, &tag("state.hits")).await?;
    upload_u32(face, &hits, &vec![0u32; e], &tag("state.hits")).await?;
    // `page[E]`：本步需搬页标记（刀 B 第二步；plan 每步整体重写，初值零即可）
    let page = face.alloc(Dtype::U32, e, &tag("state.page")).await?;
    upload_u32(face, &page, &vec![0u32; e], &tag("state.page")).await?;
    // **P0 诊断**：miss 专家行数分布（16 字）+ **专家路由热度直方图**
    // （E 字，跨步累积）+ **换页事件环**（游标/容量/步长 + 64 条×5 字）。
    // host-mapped ⇒ GPU 直接写、host 直接读（不 dtoh、不同步）。
    // 每层 ≈ (16+E+323)×4 B（E=256 ⇒ 2.4 KB），40 层共 ~95 KB。
    let (stat_blk, stat_host) = face
        .host_alloc(PagedStat::host_bytes(e), "state.stat".to_string())
        .await?;
    // 环头（容量/步长）必须由 host 写：内核只认 host 声明的布局（防两侧常量脱钩）。
    PagedStat::init_ring(stat_host as usize, e);
    Ok(PagedState {
        res_slot: TensorOps::of_block(res_slot.id, Dtype::U32, vec![e]),
        res_expert: TensorOps::of_block(res_expert.id, Dtype::U32, vec![k]),
        lastuse: TensorOps::of_block(lastuse.id, Dtype::U32, vec![k]),
        step: TensorOps::of_block(step.id, Dtype::U32, vec![1]),
        waves: TensorOps::of_block(waves.id, Dtype::U32, vec![e]),
        step_slot: TensorOps::of_block(step_slot.id, Dtype::U32, vec![e]),
        plan: TensorOps::of_block(plan.id, Dtype::U32, vec![2 * k]),
        plan_count: TensorOps::of_block(plan_count.id, Dtype::U32, vec![1]),
        hits: TensorOps::of_block(hits.id, Dtype::U32, vec![e]),
        page: TensorOps::of_block(page.id, Dtype::U32, vec![e]),
        stat: PagedStat {
            tensor: TensorOps::of_block(stat_blk.id, Dtype::U32, vec![PagedStat::host_words(e)]),
            host: stat_host as usize,
            experts: e,
        },
    })
}

/// 构建整模 Paged Experts 运行时（host store + 槽 bank + 状态 + seed）。
///
/// `full` = 源侧全量 cfg（`intermediate` 是分片前的宽度）；`local` = 本 rank
/// 的 cfg（`intermediate` 已按 TP 切分）。`slice = (slice_id, shard)`。
pub(crate) async fn build_qwen4_paged<D: DeviceClient>(
    face: &mut D,
    dir: &Path,
    full: &Qwen4Cfg,
    local: &Qwen4Cfg,
    spec: PagedSpec,
    slice: (usize, usize),
) -> Result<PagedRuntime, ModelError> {
    let t = &local.text;
    let e = spec.experts;
    let k = spec.slots;
    if t.moe.num_experts != e {
        return Err(ModelError::Msg(format!(
            "Paged Experts: PagedSpec.experts {e} ≠ cfg.num_experts {}",
            t.moe.num_experts
        )));
    }
    if k > e {
        return Err(ModelError::Msg(format!(
            "Paged Experts: slots {k} > experts {e}"
        )));
    }
    check_rank_needs_paging(&spec)?;
    // **profile 的层数必须与本次装载的层表同尺**（2026-12-17 复核）：
    // `build_*` 用 `spec.rank[l]` 的 **段内局部 l** 取行 —— 层切档（PP）下
    // 会把热度档第 0..n 行贴到末段（绝对层号 20..40）的层上，**静默错位**。
    // 段档的 profile 尚未接线（行号应带 layer_base），这里先响亮拒。
    if let Some(r) = &spec.rank {
        if r.len() != t.num_hidden_layers {
            return Err(ModelError::Msg(format!(
                "Paged Experts: profile 给 {} 层 ≠ 本次装载 {} 层（层切/段档的 profile 未接线：\
                 行号必须按绝对层号取；单卡档请给全 {} 层）",
                r.len(),
                t.num_hidden_layers,
                full.text.num_hidden_layers
            )));
        }
    }
    let src = open_qwen4_source_sharded(dir, full, slice.0, slice.1)?;
    match spec.quant {
        PagedQuant::Fp8 => build_fp8(face, &src, local, spec, slice).await,
        PagedQuant::AwqG32 | PagedQuant::AwqG32A8 => {
            build_awq(
                face,
                &src,
                local,
                spec,
                slice,
                "model.language_model",
                t.num_hidden_layers,
            )
            .await
        }
        PagedQuant::Gguf(_) => Err(ModelError::Msg(
            "Paged Experts: GGUF 档必须走 `build_qwen4_paged_gguf`（源是 Qwen4GgufSource，\
             不是 AWQ 目录）"
                .into(),
        )),
    }
}

/// **GGUF 档的 Paged Experts 构建**（2026-12-13；Qwen4 GGUF 点火）。
///
/// 形态 = **K=E 全驻留**：槽 bank 的每件就是整张 3D 专家张量的原样字节
/// （GGML 专家是最外维 ⇒ `[E·rows, row_bytes]` 逐槽整块，已由源侧
/// `expert_facts` 断言连续性），播种 = 一次 `htod_batch` 的 DMA 搬运，
/// **零解量化、零 CPU 拷贝**。
///
/// 搬页档（K<E）尚未移植：`PagedSpec::new_with_quant` 已在构造期拒。
pub(crate) async fn build_qwen4_paged_gguf<D: DeviceClient>(
    face: &mut D,
    src: &owl_models::formats::qwen4::gguf_source::Qwen4GgufSource,
    local: &Qwen4Cfg,
    spec: PagedSpec,
    // **本段首层的绝对层号**（PP；整模 = 0）—— bank 层号直接是 `blk.{l}`。
    first: usize,
) -> Result<PagedRuntime, ModelError> {
    build_qwen4_paged_gguf_layers(face, src, local, spec, None, first).await
}

/// **MTP 草稿层的专家 bank（第二份 K=E）**（2026-12-13 W20 / W4）。
///
/// 形态与主干**完全同路**（`build_qwen4_paged_gguf` 的单层版）：MTP 的 256 个
/// 路由专家在 GGUF 里就是 `blk.{trunk}.ffn_{gate,up,down}_exps`，行/字节/类型
/// 逐项由 `expert_facts` 给。不建 bank ⇒ 前向**静默缺专家**（施工单 §37.5-5）。
///
/// 只建 1 层（`PagedRuntime.layers.len() == 1`，`Qwen4Mtp::attach_paged` 会验）。
pub(crate) async fn build_qwen4_mtp_bank_gguf<D: DeviceClient>(
    face: &mut D,
    src: &owl_models::formats::qwen4::gguf_source::Qwen4GgufSource,
    local: &Qwen4Cfg,
    spec: PagedSpec,
    mtp_layer: usize,
) -> Result<PagedRuntime, ModelError> {
    build_qwen4_paged_gguf_layers(face, src, local, spec, Some(mtp_layer), 0).await
}

/// 共用体：`mtp_layer = None` ⇒ 主干全部 `num_hidden_layers` 层；
/// `Some(l)` ⇒ **只建那一层**（MTP，GGUF 的 `blk.{trunk}`）。
/// **bank 的绝对层号序列**（PP：`first..first+n`；整模 `first = 0`）。
///
/// 关键点：层号就是 GGUF 的 `blk.{l}`，所以**不能**从 0 起 —— 末段
/// （first = 20）若从 0 起会把首段的专家装进来（静默错值）。
fn gguf_bank_layer_ids(first: usize, n: usize) -> std::ops::Range<usize> {
    first..first + n
}

async fn build_qwen4_paged_gguf_layers<D: DeviceClient>(
    face: &mut D,
    src: &owl_models::formats::qwen4::gguf_source::Qwen4GgufSource,
    local: &Qwen4Cfg,
    spec: PagedSpec,
    mtp_layer: Option<usize>,
    first: usize,
) -> Result<PagedRuntime, ModelError> {
    let t = &local.text;
    let layers_n = t.num_hidden_layers;
    let h = t.hidden_size;
    let i = t.moe.intermediate_size;
    let (e, k) = (spec.experts, spec.slots);
    check_rank_needs_paging(&spec)?;
    // **专家窗口（EP；2026-12-17）**：bank 只装 `[lo, lo+e)` 这一段（GGML 的
    // expert 是最外维 ⇒ 一段连续字节）。`e` = **本地**专家数；`t.moe.num_experts`
    // 仍是文件事实（全局），bank 的槽号 = `全局 id − lo`。
    let (lo, e_full) = (t.moe.expert_base, t.moe.num_experts);
    let PagedQuant::Gguf(_tys) = spec.quant else {
        return Err(ModelError::Msg(
            "build_qwen4_paged_gguf: 本档不是 GGUF".into(),
        ));
    };
    if t.moe.local_experts != e {
        return Err(ModelError::Msg(format!(
            "Paged Experts(gguf): PagedSpec.experts {e} ≠ cfg.local_experts {}（全局 E={}）",
            t.moe.local_experts, t.moe.num_experts
        )));
    }
    if lo.checked_add(e).is_none_or(|end| end > e_full) {
        return Err(ModelError::Msg(format!(
            "Paged Experts(gguf): 专家窗口 [{lo}, +{e}) 越界（全局 E={e_full}）"
        )));
    }
    if k != e {
        return Err(ModelError::Msg(format!(
            "Paged Experts(gguf): 只接 K=E 全驻留（得 slots {k} < experts {e}）"
        )));
    }
    let kv = src.kv();
    // 本次要建的层号：主干 = `[first, first+n)`（绝对；整模 first=0）；
    // MTP = 单层（`blk.{trunk}`）。
    let layer_ids: Vec<usize> = match mtp_layer {
        Some(l) => vec![l],
        None => gguf_bank_layer_ids(first, layers_n).collect(),
    };
    let mut out = Vec::with_capacity(layer_ids.len());
    let mut slot_total = 0usize;
    let (mut t_alloc, mut t_htod, mut t_state, mut t_map) = (0f64, 0f64, 0f64, 0f64);
    // DMA 内部三相：pin（锁页，不拷贝）/ 入队 / 排空。
    let mut t_dma = 0f64;
    let (mut t_pread, mut t_drain) = (0f64, 0f64);
    // 逐块延迟（min/p50/max）—— 判"带宽不够"还是"每发固定开销"。
    let mut dma_pieces: Vec<f64> = Vec::new();
    // **pin 源内存 + 直接 DMA**（2026-12-11 用户裁决：装载期不许 CPU 拷贝）。
    // ① mmap 是 pageable ⇒ 驱动逐页 `get_user_pages` + 内部 staging，实测
    //    16.25 GiB / 14~18 s（~1 GB/s）；`cuMemHostRegister` 只锁页不搬数据
    //    ⇒ 同一发 DMA 同机裸测 6.5 GB/s；
    // ② 每发 `htod_borrowed`（回执前同步流）另有固定成本 ⇒ 改**异步入队**，
    //    每个投影一次排空（源是 mmap，进程生命周期常驻，借用天然安全）。
    const DMA_PIECE: usize = 128 << 20;
    const DMA_BUFS: usize = 4;
    let mut stage: Vec<&mut [u8]> = Vec::with_capacity(DMA_BUFS);
    for i in 0..DMA_BUFS {
        let (blk, addr) = face
            .host_alloc(DMA_PIECE, format!("paged.gguf.dma-stage.{i}"))
            .await?;
        if addr == 0 {
            return Err(ModelError::Msg(format!(
                "Paged Experts(gguf): DMA 暂存 {i} host_alloc 返回空地址"
            )));
        }
        let _ = blk;
        stage.push(unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, DMA_PIECE) });
    }
    for l in layer_ids {
        let tag = |what: &str| format!("paged.gguf.{what}.{l}");
        // 三投影的整张 3D 字节（= 槽 bank 的逐槽整块序列）
        let mut parts: Vec<(Bytes, usize, usize, TensorOps)> = Vec::with_capacity(3);
        for (proj, rows, cols) in [("gate", i, h), ("up", i, h), ("down", h, i)] {
            let tm = std::time::Instant::now();
            let ef = kv.expert_facts(src.set(), l, proj)?;
            if ef.ff != rows || ef.inner != cols || ef.experts != e_full {
                return Err(ModelError::Msg(format!(
                    "Paged Experts(gguf): 层 {l} {proj} 几何 {}×{}×E{} ≠ 期望 {rows}×{cols}×E{e_full}（文件事实）",
                    ef.ff, ef.inner, ef.experts
                )));
            }
            t_map += tm.elapsed().as_secs_f64();
            let all = src.set().tensor_bytes(&ef.phys).ok_or_else(|| {
                ModelError::Msg(format!("Paged Experts(gguf): 层 {l} {proj} 无字节"))
            })?;
            let full_bytes = e_full * ef.expert_bytes;
            if all.len() != full_bytes {
                return Err(ModelError::Msg(format!(
                    "Paged Experts(gguf): 层 {l} {proj} 字节 {} ≠ E{e_full} × {}/专家 = {full_bytes}",
                    all.len(),
                    ef.expert_bytes
                )));
            }
            // **窗口切片**：本 rank 的专家 = `[lo·eb, (lo+e)·eb)` 连续一段。
            let all = &all[lo * ef.expert_bytes..(lo + e) * ef.expert_bytes];
            let want = e * ef.expert_bytes;
            // 文件区间（`pread` 用；片号 + 绝对偏移 + 窗口起点）
            let (shard, off_file, span) = src.set().tensor_span3(&ef.phys).ok_or_else(|| {
                ModelError::Msg(format!("Paged Experts(gguf): 层 {l} {proj} 无文件区间"))
            })?;
            let off_file = off_file + lo * ef.expert_bytes;
            if lo * ef.expert_bytes + want > span {
                return Err(ModelError::Msg(format!(
                    "Paged Experts(gguf): 层 {l} {proj} 窗口越界（{off_file} + {want} > 张量 {span}）"
                )));
            }
            let t0 = std::time::Instant::now();
            let blk = device_segment(face, want, &tag(proj)).await?;
            t_alloc += t0.elapsed().as_secs_f64();
            let t1 = std::time::Instant::now();
            // **零拷贝 DMA**（2026-12-13）：把 mmap 的地址直接交给
            // `memcpyHtoDAsync`（`htod_borrowed`，回执前同步流）。
            // 旧路 `htod_batch` 会「客户端 to_vec + 服务端 pinned staging 拷贝」
            // 各来一次 —— 16 GiB 的 bank 就是 32 GiB 的 CPU memcpy，实测 34 s
            // （0.47 GB/s）；本路只剩磁盘读 + PCIe，CPU 零拷贝。
            // 驱动拒绝 pin file-backed mmap（实测 CUDA_ERROR_INVALID_VALUE）
            // ⇒ 走 `pread` 进 pinned 暂存（**内核拷贝**，我们代码不碰数据）
            // + 异步 DMA。暂存 4 块轮转，每 4 块排空一次。
            let mut off = 0usize;
            let mut piece = 0usize;
            while off < all.len() {
                let n = DMA_PIECE.min(all.len() - off);
                let bi = piece % DMA_BUFS;
                if piece >= DMA_BUFS {
                    let t_s = std::time::Instant::now();
                    face.sync().await?;
                    t_drain += t_s.elapsed().as_secs_f64();
                }
                let tr = std::time::Instant::now();
                src.set()
                    .read_into_at(shard, off_file + off, n, stage[bi])
                    .map_err(|err| {
                        ModelError::Msg(format!(
                            "Paged Experts(gguf): 层 {l} {proj} pread 失败（@{off}）: {err}"
                        ))
                    })?;
                t_pread += tr.elapsed().as_secs_f64();
                let td = std::time::Instant::now();
                face.htod_borrowed_async(&blk, off, &stage[bi][..n])
                    .await
                    .map_err(|err| {
                        ModelError::Msg(format!(
                            "Paged Experts(gguf): 层 {l} {proj} 播种失败（@{off}）: {err}"
                        ))
                    })?;
                let d = td.elapsed().as_secs_f64();
                t_dma += d;
                dma_pieces.push(d);
                off += n;
                piece += 1;
            }
            // 排空（每投影一次；暂存缓冲的借用到此结束）
            let t_s = std::time::Instant::now();
            face.sync().await?;
            t_drain += t_s.elapsed().as_secs_f64();
            t_htod += t1.elapsed().as_secs_f64();
            slot_total += want;
            let t_ops = TensorOps::of_block(blk.id, Dtype::U8, vec![e * rows, ef.row_bytes]);
            parts.push((blk, rows, ef.row_bytes, t_ops));
        }
        let ts = std::time::Instant::now();
        let state = build_state(face, &tag, e, k, None).await?;
        t_state += ts.elapsed().as_secs_f64();
        let [g, u, d] = [&parts[0], &parts[1], &parts[2]];
        out.push(PagedExpertLayer {
            // K=E：host 字段只做形状占位（`all_resident()` 不读 host bank）
            host: PagedHost::Gguf(GgufHostBank {
                gate: g.3.clone(),
                up: u.3.clone(),
                down: d.3.clone(),
            }),
            slot: PagedSlot::Gguf(GgufBankTensors {
                gate: g.3.clone(),
                up: u.3.clone(),
                down: d.3.clone(),
            }),
            state,
            ring: None,
            cpu_bridge: None,
            cpu_share: None,
        });
    }
    // 收尾（每个投影已各自排空；这一次是幂等的兜底）
    let t_sync = std::time::Instant::now();
    face.sync().await?;
    t_drain += t_sync.elapsed().as_secs_f64();
    // 分相账：数值同时进 metrics（`--perf-dump` 可聚合），人读一行走 `log_info!`
    // （2026-12-18 clean-code 轮：原实现以"测试构建没有 log feature"为由直写 stderr，
    //  代价是生产 boot 账绕过级别/tag/落盘）。
    for (name, secs) in [
        ("alloc", t_alloc),
        ("htod", t_htod),
        ("state", t_state),
        ("map", t_map),
    ] {
        crate::utils::mrec(
            &format!("loader.gguf.bank.{name}"),
            std::time::Duration::from_secs_f64(secs),
        );
    }
    // tag 带层身份（`.mtp0` 这类后缀），与历史 `[gguf-bank.mtp0]` 前缀保持一致。
    let bank_tag = format!(
        "gguf-bank{}",
        match mtp_layer {
            Some(l) => format!(".mtp{l}"),
            None => String::new(),
        }
    );
    owl_shared::log_info!(
        &bank_tag,
        "{} 层 × 窗口[{lo},+{e})（全局 E{e_full}）→K{k}：槽 {:.2} GiB · alloc {t_alloc:.2}s · htod {t_htod:.2}s \
         [pread {t_pread:.2}s + dma 入队 {t_dma:.2}s + 排空 {t_drain:.2}s；逐块 min/p50/max {:.1}/{:.1}/{:.1}ms] · state {t_state:.2}s · map {t_map:.2}s",
        out.len(),
        slot_total as f64 / (1u64 << 30) as f64,
        dma_pieces.iter().cloned().fold(f64::INFINITY, f64::min) * 1e3,
        {
            let mut v = dma_pieces.clone();
            v.sort_by(|a, b| a.total_cmp(b));
            v.get(v.len() / 2).copied().unwrap_or(0.0) * 1e3
        },
        dma_pieces.iter().cloned().fold(0.0f64, f64::max) * 1e3
    );
    // **放置**：K=E 档 = 前缀 `0..k`（与 seed 的窗口 `[0,+k)` 逐位一致）；
    // 给了热度 `rank` 的档 = 每层前 k 名（与 `slot_staging` 的槽序一致）。
    let placement: Vec<Vec<u32>> = (0..out.len())
        .map(|l| match spec.rank.as_ref().and_then(|r| r.get(l)) {
            Some(row) => row.iter().take(k).copied().collect(),
            None => (0..k as u32).collect(),
        })
        .collect();
    Ok(PagedRuntime {
        spec,
        layers: out,
        device_bytes: slot_total,
        host_bytes: 0,
        placement,
        cpu_bridge: None,
    })
}

/// **MTP 头的专家 bank**（单层、字面 `mtp` 前缀；K=E 全驻留，施工单 §16）。
///
/// 检查点目录档（C 线）。GGUF 档的 MTP bank 走 `build_qwen4_mtp_bank_gguf`
/// —— 那条路是零解量化的整张 3D 字节，与此处按 `.mtp` 前缀逐张量装不同源。
pub(crate) async fn build_qwen4_mtp_paged<D: DeviceClient>(
    face: &mut D,
    dir: &Path,
    full: &Qwen4Cfg,
    local: &Qwen4Cfg,
    spec: PagedSpec,
    slice: (usize, usize),
) -> Result<PagedRuntime, ModelError> {
    // MTP bank 恒 K=E（一张 3D 张量）：带 rank 的 spec 会按热度序播种槽，
    // 而运行面按 expert id 寻址 ⇒ 静默错专家。构造期就拒。
    check_rank_needs_paging(&spec)?;
    let src = open_qwen4_source_sharded(dir, full, slice.0, slice.1)?;
    match spec.quant {
        PagedQuant::AwqG32 | PagedQuant::AwqG32A8 => {
            build_awq(face, &src, local, spec, slice, "mtp", 1).await
        }
        PagedQuant::Fp8 => Err(ModelError::Msg(
            "Qwen4 MTP: 目前只接 AWQ 专家 bank（FP8 MTP 另案）".into(),
        )),
        // GGUF 的 MTP bank 必须走 `build_qwen4_mtp_bank_gguf`（源是
        // `Qwen4GgufSource`，不是检查点目录）—— 响亮拒。
        PagedQuant::Gguf(_) => Err(ModelError::Msg(
            "Qwen4 MTP: GGUF 档请走 build_qwen4_mtp_bank_gguf".into(),
        )),
    }
}

/// FP8 六段（e4m3 + 128×128 scale）。
async fn build_fp8<D: DeviceClient>(
    face: &mut D,
    src: &impl WeightSource,
    local: &Qwen4Cfg,
    spec: PagedSpec,
    slice: (usize, usize),
) -> Result<PagedRuntime, ModelError> {
    let t = &local.text;
    let layers = t.num_hidden_layers;
    let h = t.hidden_size;
    let i = t.moe.intermediate_size;
    let (e, k) = (spec.experts, spec.slots);
    if !h.is_multiple_of(F8_SCALE_BLOCK) || !i.is_multiple_of(F8_SCALE_BLOCK) {
        return Err(ModelError::Msg(format!(
            "Paged Experts: hidden/inter 必须是 {F8_SCALE_BLOCK} 的整倍（得 {h}/{i}）"
        )));
    }

    let (sr, sc) = scale_shape(i, h); // gate/up scale
    let (dr, dc) = scale_shape(h, i); // down scale
    let g_elems = e * i * h;
    let d_elems = e * h * i;
    let gs_elems = e * sr * sc;
    let ds_elems = e * dr * dc;

    let mut out = Vec::with_capacity(layers);
    let mut host_total = 0usize;
    let mut slot_total = 0usize;
    // **装载分相计时**（2026-12-07）：bank 装载曾是 83 s 的黑盒（单卡）；
    // 分相落日志 ⇒ 每次启动都能回答"时间去哪了"。各相累加即总账。
    let (t_seed, t_probe, t_state) = (0f64, 0f64, 0f64);
    // host 段拆两相（2026-12-11）：`host_alloc` = 页锁定，`host_copy` = mmap→pinned。
    let (mut t_host_alloc, mut t_host_copy) = (0f64, 0f64);

    for l in 0..layers {
        let tag = |what: &str| format!("paged.{what}.{l}");
        // ── host store（6 段；直写检查点，不经设备）──
        let HostSeg {
            block: hg,
            addr: g_addr,
            alloc_s: ha,
            copy_s: hc,
        } = host_segment(
            face,
            src,
            &bank_key("model.language_model", l, "gate_proj", "weight"),
            g_elems,
            g_elems,
            &tag("host.gate"),
        )
        .await?;
        t_host_alloc += ha;
        t_host_copy += hc;
        let HostSeg {
            block: hu,
            addr: u_addr,
            alloc_s: ha,
            copy_s: hc,
        } = host_segment(
            face,
            src,
            &bank_key("model.language_model", l, "up_proj", "weight"),
            g_elems,
            g_elems,
            &tag("host.up"),
        )
        .await?;
        t_host_alloc += ha;
        t_host_copy += hc;
        let HostSeg {
            block: hd,
            addr: d_addr,
            alloc_s: ha,
            copy_s: hc,
        } = host_segment(
            face,
            src,
            &bank_key("model.language_model", l, "down_proj", "weight"),
            d_elems,
            d_elems,
            &tag("host.down"),
        )
        .await?;
        t_host_alloc += ha;
        t_host_copy += hc;
        let HostSeg {
            block: hgs,
            addr: gs_addr,
            alloc_s: ha,
            copy_s: hc,
        } = host_segment(
            face,
            src,
            &bank_key("model.language_model", l, "gate_proj", "weight_scale_inv"),
            gs_elems,
            gs_elems * 4,
            &tag("host.gate_scale"),
        )
        .await?;
        t_host_alloc += ha;
        t_host_copy += hc;
        let HostSeg {
            block: hus,
            addr: us_addr,
            alloc_s: ha,
            copy_s: hc,
        } = host_segment(
            face,
            src,
            &bank_key("model.language_model", l, "up_proj", "weight_scale_inv"),
            gs_elems,
            gs_elems * 4,
            &tag("host.up_scale"),
        )
        .await?;
        t_host_alloc += ha;
        t_host_copy += hc;
        let HostSeg {
            block: hds,
            addr: ds_addr,
            alloc_s: ha,
            copy_s: hc,
        } = host_segment(
            face,
            src,
            &bank_key("model.language_model", l, "down_proj", "weight_scale_inv"),
            ds_elems,
            ds_elems * 4,
            &tag("host.down_scale"),
        )
        .await?;
        t_host_alloc += ha;
        t_host_copy += hc;
        host_total += g_elems * 3 + gs_elems * 2 * 4 + ds_elems * 4;

        // ── 槽 bank（6 段；K 行）──
        let kg = k * i * h;
        let kd = k * h * i;
        let kgs = k * sr * sc;
        let kds = k * dr * dc;
        let sg = device_segment(face, kg, &tag("slot.gate")).await?;
        let su = device_segment(face, kg, &tag("slot.up")).await?;
        let sd = device_segment(face, kd, &tag("slot.down")).await?;
        let sgs = device_segment(face, kgs * 4, &tag("slot.gate_scale")).await?;
        let sus = device_segment(face, kgs * 4, &tag("slot.up_scale")).await?;
        let sds = device_segment(face, kds * 4, &tag("slot.down_scale")).await?;
        slot_total += kg * 3 + kgs * 2 * 4 + kds * 4;

        // ── seed：K 个槽（`profile` ⇒ 按热度；否则前 K 个 expert）──
        let rank_l = spec.rank.as_ref().map(|r| r[l].as_slice());
        if let Some(r) = rank_l {
            check_rank_row(r, e, k, Some(l))?;
        }
        // ⚠️ `slot_staging(.., part, k, ..)` 的 `part` 是**单 expert**字节数
        // （函数内部再乘 k 拼 K 槽）。三个 scale 段此前传了 `kgs*4`/`kds*4`
        // （已含 k）⇒ 暂存长度 = k²·scale，TP1 首次 boot 即 `htod 越界`
        // （2026-12-07 修：块 k×16384，暂存 64×16384）。
        let st = [
            slot_staging(g_addr, i * h, k, rank_l),
            slot_staging(u_addr, i * h, k, rank_l),
            slot_staging(d_addr, h * i, k, rank_l),
            slot_staging(gs_addr, sr * sc * 4, k, rank_l),
            slot_staging(us_addr, sr * sc * 4, k, rank_l),
            slot_staging(ds_addr, dr * dc * 4, k, rank_l),
        ];
        face.htod_batch(&[
            (&sg, 0, &st[0]),
            (&su, 0, &st[1]),
            (&sd, 0, &st[2]),
            (&sgs, 0, &st[3]),
            (&sus, 0, &st[4]),
            (&sds, 0, &st[5]),
        ])
        .await
        .map_err(|e| ModelError::Msg(format!("Paged Experts: 层 {l} seed 失败: {e}")))?;

        seed_and_probe(
            face,
            l,
            &[
                (&sg, &st[0], "gate"),
                (&su, &st[1], "up"),
                (&sd, &st[2], "down"),
                (&sgs, &st[3], "gate_scale"),
                (&sus, &st[4], "up_scale"),
                (&sds, &st[5], "down_scale"),
            ],
        )
        .await?;

        let state = build_state(face, &tag, e, k, rank_l).await?;
        out.push(PagedExpertLayer {
            host: PagedHost::Fp8(PagedHostBank {
                gate: TensorOps::of_block(hg.id, Dtype::F8E4M3, vec![e * i, h]),
                up: TensorOps::of_block(hu.id, Dtype::F8E4M3, vec![e * i, h]),
                down: TensorOps::of_block(hd.id, Dtype::F8E4M3, vec![e * h, i]),
                gate_scale: TensorOps::of_block(hgs.id, Dtype::F32, vec![e * sr, sc]),
                up_scale: TensorOps::of_block(hus.id, Dtype::F32, vec![e * sr, sc]),
                down_scale: TensorOps::of_block(hds.id, Dtype::F32, vec![e * dr, dc]),
            }),
            slot: PagedSlot::Fp8(ExpertBankTensors {
                gate: TensorOps::of_block(sg.id, Dtype::F8E4M3, vec![k * i, h]),
                up: TensorOps::of_block(su.id, Dtype::F8E4M3, vec![k * i, h]),
                down: TensorOps::of_block(sd.id, Dtype::F8E4M3, vec![k * h, i]),
                gate_scale: TensorOps::of_block(sgs.id, Dtype::F32, vec![k * sr, sc]),
                up_scale: TensorOps::of_block(sus.id, Dtype::F32, vec![k * sr, sc]),
                down_scale: TensorOps::of_block(sds.id, Dtype::F32, vec![k * dr, dc]),
            }),
            state,
            ring: None,
            cpu_share: None,
            cpu_bridge: None,
        });
    }

    // **装载分相一行账**（`t_host` = alloc+copy；`t_seed` 含 probe）
    owl_shared::log_info!(
        "load-bank",
        "fp8 分相: host_alloc {t_host_alloc:.2}s + host_copy {t_host_copy:.2}s \
         · seed {t_seed:.2}s（含 probe {t_probe:.2}s）· state {t_state:.2}s \
         · 合计 {:.2}s",
        t_host_alloc + t_host_copy + t_seed + t_state
    );
    owl_shared::log_info!(
        "boot",
        "Paged Experts(fp8): {} 层 × E{}→K{}（host {:.2} GiB / 槽 {:.2} GiB，rank {}/{}）",
        layers,
        e,
        k,
        host_total as f64 / (1u64 << 30) as f64,
        slot_total as f64 / (1u64 << 30) as f64,
        slice.0,
        slice.1
    );
    // **放置**：K=E 档 = 前缀 `0..k`（与 seed 的窗口 `[0,+k)` 逐位一致）；
    // 给了热度 `rank` 的档 = 每层前 k 名（与 `slot_staging` 的槽序一致）。
    let placement: Vec<Vec<u32>> = (0..layers)
        .map(|l| match spec.rank.as_ref().and_then(|r| r.get(l)) {
            Some(row) => row.iter().take(k).copied().collect(),
            None => (0..k as u32).collect(),
        })
        .collect();
    Ok(PagedRuntime {
        spec,
        layers: out,
        device_bytes: slot_total,
        host_bytes: host_total,
        placement,
        cpu_bridge: None,
    })
}

/// AWQ-INT4（g32）九段：nibble 权重 + BF16 scale + int4-packed U32 zp。
async fn build_awq<D: DeviceClient>(
    face: &mut D,
    src: &impl WeightSource,
    local: &Qwen4Cfg,
    spec: PagedSpec,
    slice: (usize, usize),
    prefix: &str,
    layers: usize,
) -> Result<PagedRuntime, ModelError> {
    let t = &local.text;
    let h = t.hidden_size;
    let i = t.moe.intermediate_size;
    let (e, k) = (spec.experts, spec.slots);
    if !h.is_multiple_of(64) || !i.is_multiple_of(64) {
        return Err(ModelError::Msg(format!(
            "Paged Experts(awq): hidden/inter 必须是 64 的整倍（得 {h}/{i}）"
        )));
    }
    if !i.is_multiple_of(8) || !h.is_multiple_of(8) {
        return Err(ModelError::Msg(format!(
            "Paged Experts(awq): hidden/inter 必须是 8 的整倍（zp 沿 out 打包；得 {h}/{i}）"
        )));
    }

    // 每 expert 的段字节数（`(投影, 段)` 行序 = copy 核的 blockIdx.y）。
    let gw = i * h / 2;
    let dw = h * i / 2;
    let gs = i * (h / 32) * 2;
    let ds = h * (i / 32) * 2;
    let gz = (i / 8) * (h / 32) * 4;
    let dz = (h / 8) * (i / 32) * 4;
    let parts: [(&str, &str, Dtype, usize); 9] = [
        ("gate_proj", "weight_packed", Dtype::U32, gw),
        ("up_proj", "weight_packed", Dtype::U32, gw),
        ("down_proj", "weight_packed", Dtype::U32, dw),
        ("gate_proj", "weight_scale", Dtype::BF16, gs),
        ("up_proj", "weight_scale", Dtype::BF16, gs),
        ("down_proj", "weight_scale", Dtype::BF16, ds),
        ("gate_proj", "weight_zero_point", Dtype::U32, gz),
        ("up_proj", "weight_zero_point", Dtype::U32, gz),
        ("down_proj", "weight_zero_point", Dtype::U32, dz),
    ];

    // **全局 ring staging（2026-12-12）**：R 个槽只分配一次，所有层共用；
    // 每层 prefill 前把该层 host expert copy 进同一份 bank，算完覆盖给下一层。
    // 旧实现每层一份 R 槽 ⇒ 40×R×1.8MiB（R=32 时 2.3GiB），纯属重复。
    let ring_r = if spec.ring_slots > 0 && k < e {
        spec.ring_slots.min(k)
    } else {
        0
    };
    let ring_shared: Option<AwqBankTensors> = if ring_r > 0 {
        let mut seg = Vec::with_capacity(9);
        for (proj, _, _, part) in parts {
            seg.push(
                device_segment(face, ring_r * part, &format!("paged.ring.global.{proj}")).await?,
            );
        }
        let mk_ring = |ix: usize, dtype: Dtype, rows: usize, cols: usize| {
            TensorOps::of_block(seg[ix].id, dtype, vec![rows, cols])
        };
        Some(AwqBankTensors {
            gate: mk_ring(0, Dtype::U8, ring_r * i, h / 2),
            up: mk_ring(1, Dtype::U8, ring_r * i, h / 2),
            down: mk_ring(2, Dtype::U8, ring_r * h, i / 2),
            gate_scale: mk_ring(3, Dtype::BF16, ring_r * i, h / 32),
            up_scale: mk_ring(4, Dtype::BF16, ring_r * i, h / 32),
            down_scale: mk_ring(5, Dtype::BF16, ring_r * h, i / 32),
            gate_zp: mk_ring(6, Dtype::U32, ring_r * (i / 8), h / 32),
            up_zp: mk_ring(7, Dtype::U32, ring_r * (i / 8), h / 32),
            down_zp: mk_ring(8, Dtype::U32, ring_r * (h / 8), i / 32),
        })
    } else {
        None
    };

    let mut out = Vec::with_capacity(layers);
    let mut host_total = 0usize;
    let mut slot_total = 0usize;
    // **装载分相计时**（2026-12-07）：bank 装载曾是 83 s 的黑盒（单卡）；
    // 分相落日志 ⇒ 每次启动都能回答"时间去哪了"。各相累加即总账。
    let (mut t_host, mut t_seed, mut t_probe, mut t_state) = (0f64, 0f64, 0f64, 0f64);
    // host 段拆两相（2026-12-11）：页锁定 vs mmap→pinned 是两种瓶颈。
    let (mut t_host_alloc, mut t_host_copy) = (0f64, 0f64);
    // 槽段（`cudaMalloc` 4 相）与 seed 内部（staging 拷贝 / DMA / probe）。
    let (mut t_slot_alloc, mut t_staging, mut t_htod, mut t_gate) = (0f64, 0f64, 0f64, 0f64);
    let mut t_drain = 0f64;

    for l in 0..layers {
        let tag = |what: &str| format!("paged.awq.{what}.{l}");
        let rank_l = spec.rank.as_ref().map(|r| r[l].as_slice());
        if let Some(r) = rank_l {
            check_rank_row(r, e, k, Some(l))?;
        }
        // **K=E 且无热度重排** ⇒ host bank 只用于 seed，直种设备、免 pinned store。
        let resident = k == e && rank_l.is_none() && !spec.cpu_share;
        let mut host: Vec<(Bytes, u64)> = Vec::with_capacity(9);
        if !resident {
            let t0 = std::time::Instant::now();
            for (proj, suffix, dtype, part) in parts {
                let key = bank_key(prefix, l, proj, suffix);
                let copy_elems = e * part / dtype.size_bytes();
                let seg = host_segment(face, src, &key, copy_elems, e * part, &tag(proj)).await?;
                t_host_alloc += seg.alloc_s;
                t_host_copy += seg.copy_s;
                host.push((seg.block, seg.addr));
                host_total += e * part;
            }
            t_host += t0.elapsed().as_secs_f64();
        }
        // **host store 抽样门**（2026-12-12）：K<E 时 expert >K 只在搬页时首次
        // 被读；若整 bank 拷贝的 TP/布局口有暗错，只有长 prompt 才会暴露成
        // “输出与 K=E 分叉”。装载期抽 0 / K / E−1 三个 expert，逐段与源
        // `raw_slice_at` 比对；源不支持借片（shard>1/派生键）则跳过。
        if !resident {
            let tg0 = std::time::Instant::now();
            for (ix, (proj, suffix, _dtype, part)) in parts.iter().enumerate() {
                let key = bank_key(prefix, l, proj, suffix);
                for ex in [0usize, k, e - 1] {
                    if ex >= e {
                        continue;
                    }
                    let Some(srcb) = src.raw_slice_at(&key, ex)? else {
                        continue;
                    };
                    if srcb.len() != *part {
                        continue;
                    }
                    let got = unsafe {
                        std::slice::from_raw_parts((host[ix].1 as *const u8).add(ex * *part), *part)
                    };
                    if got != srcb {
                        let first = got.iter().zip(srcb).position(|(a, b)| a != b);
                        return Err(ModelError::Msg(format!(
                            "Paged Experts(awq): 层 {l} {proj}.{suffix} expert {ex} host store 与源不一致（首个差异 @{first:?}，字节 {part}，源宽 {}）",
                            srcb.len()
                        )));
                    }
                }
            }
            t_gate += tg0.elapsed().as_secs_f64();
        }
        let t_sa0 = std::time::Instant::now();
        let mut slot: Vec<Bytes> = Vec::with_capacity(9);
        for (proj, _, _, part) in parts {
            slot.push(device_segment(face, k * part, &tag(proj)).await?);
            slot_total += k * part;
        }
        t_slot_alloc += t_sa0.elapsed().as_secs_f64();
        let t_seed0 = std::time::Instant::now();
        if resident {
            for (ix, (proj, suffix, dtype, part)) in parts.iter().enumerate() {
                let key = bank_key(prefix, l, proj, suffix);
                let part_elems = part / dtype.size_bytes();
                let (t_sl, t_dm) =
                    seed_direct(face, src, &key, part_elems, *part, k, &slot[ix]).await?;
                t_staging += t_sl;
                t_htod += t_dm;
            }
        } else if rank_l.is_none() {
            // **零 CPU 拷贝直种**（2026-12-11，用户裁：启动要快）：K<E 档的槽内容
            // = host store 的**前缀**（同一段 pinned host-mapped 内存，连续）⇒
            // 直接把这段地址交给 `htod_borrowed`（`memcpyHtoDAsync` 从 pinned
            // 出发 ≈ 20 GB/s）。
            //
            // 旧路 = `slot_staging().to_vec()`（pageable 12 GiB）+ `htod_batch`
            // （客户端 `to_vec` + 服务端 pinned staging 各再拷一次）⇒ 实测
            // **21.84 s（0.55 GB/s）**：三遢 CPU 拷贝 + pageable DMA。
            for (ix, (_, _, _, part)) in parts.iter().enumerate() {
                let srcb = prefix_bytes(host[ix].1, k * *part);
                let t1 = std::time::Instant::now();
                // **不排空**：源 = pinned host store（进程生命周期常驻）⇒ 9 段
                // 全入队后**一次** sync。旧路每段一次流同步，每发固定成本 ~100 ms。
                face.htod_borrowed_async(&slot[ix], 0, srcb)
                    .await
                    .map_err(|e| {
                        ModelError::Msg(format!("Paged Experts(awq): 层 {l} seed 失败: {e}"))
                    })?;
                t_htod += t1.elapsed().as_secs_f64();
            }
            // 读回门要求字节已落定 ⇒ 这里排空（每层一次，不是每段一次）。
            let t_dr = std::time::Instant::now();
            face.sync().await?;
            t_drain += t_dr.elapsed().as_secs_f64();
            let probes: Vec<(&Bytes, &[u8], &str)> = (0..slot.len())
                .map(|ix| {
                    (
                        &slot[ix],
                        prefix_bytes(host[ix].1, k * parts[ix].3),
                        parts[ix].0,
                    )
                })
                .collect();
            let t_p0 = std::time::Instant::now();
            seed_and_probe(face, l, &probes).await?;
            t_probe += t_p0.elapsed().as_secs_f64();
        } else {
            // seed：K 个槽的原始字节（nibble/scale/zp 都是纯字节搬运）；
            // `profile` 在场时槽序 = 路由热度序（`[store.moe] profile`）。
            let t_st = std::time::Instant::now();
            let st: Vec<Vec<u8>> = host
                .iter()
                .zip(parts.iter())
                .map(|((_, addr), (_, _, _, part))| slot_staging(*addr, *part, k, rank_l))
                .collect();
            t_staging += t_st.elapsed().as_secs_f64();
            let t_ht = std::time::Instant::now();
            let batch: Vec<(&Bytes, usize, &[u8])> = slot
                .iter()
                .zip(st.iter())
                .map(|(s, bytes)| (s, 0, bytes.as_slice()))
                .collect();
            face.htod_batch(&batch).await.map_err(|e| {
                ModelError::Msg(format!("Paged Experts(awq): 层 {l} seed 失败: {e}"))
            })?;
            t_htod += t_ht.elapsed().as_secs_f64();

            let probes: Vec<(&Bytes, &[u8], &str)> = (0..slot.len())
                .map(|ix| (&slot[ix], st[ix].as_slice(), parts[ix].0))
                .collect();
            let t_p0 = std::time::Instant::now();
            seed_and_probe(face, l, &probes).await?;
            t_probe += t_p0.elapsed().as_secs_f64();
        }
        t_seed += t_seed0.elapsed().as_secs_f64();

        let t_st0 = std::time::Instant::now();
        let state = build_state(face, &tag, e, k, rank_l).await?;
        // **驻留表 vs 档 对拍**（2026-12-19）：装载期打一行，确认设备侧
        // `res_expert` 真的是"按热度档前 k 名"而不是 id 前缀 `0..k`。
        if l < 2 {
            let head: Vec<u32> = rank_l
                .map(|r| r[..r.len().min(4)].to_vec())
                .unwrap_or_else(|| (0..4).collect());
            owl_shared::log_info!(
                "paged",
                "[seed-check] 层 {l}: rank={} res_expert 期望前4 = {:?}",
                rank_l.is_some(),
                head
            );
        }
        t_state += t_st0.elapsed().as_secs_f64();
        let mk = |ix: usize, dtype: Dtype, rows: usize, cols: usize| {
            TensorOps::of_block(slot[ix].id, dtype, vec![rows, cols])
        };
        let mk_host = |ix: usize, dtype: Dtype, rows: usize, cols: usize| {
            TensorOps::of_block(host[ix].0.id, dtype, vec![rows, cols])
        };
        // K=E 档：host 字段只做形状占位（`all_resident()` 不读 host bank），
        // 直接别名设备槽，避免再持有一份 17 GiB host 账。非 K=E 档仍用真实
        // pinned host bank（copy/evict 路径需要）。
        //
        // CPU 腿（2026-12-08 P0）：只有非 resident 档才有独立 host bank；把
        // 九段 host 地址一并交给 `AwqHostPtrs`，pool 的 worker 直接按 expert
        // 切片，零额外拷贝。K=E 档目前没有 CPU 腿（后续 cpu_share 会强制
        // resident=false 再走这里）。
        let cpu = (!resident).then(|| AwqHostPtrs {
            gate: HostRegion {
                ptr: host[0].1 as usize,
                bytes: e * gw,
            },
            up: HostRegion {
                ptr: host[1].1 as usize,
                bytes: e * gw,
            },
            down: HostRegion {
                ptr: host[2].1 as usize,
                bytes: e * dw,
            },
            gate_scale: HostRegion {
                ptr: host[3].1 as usize,
                bytes: e * gs,
            },
            up_scale: HostRegion {
                ptr: host[4].1 as usize,
                bytes: e * gs,
            },
            down_scale: HostRegion {
                ptr: host[5].1 as usize,
                bytes: e * ds,
            },
            gate_zp: HostRegion {
                ptr: host[6].1 as usize,
                bytes: e * gz,
            },
            up_zp: HostRegion {
                ptr: host[7].1 as usize,
                bytes: e * gz,
            },
            down_zp: HostRegion {
                ptr: host[8].1 as usize,
                bytes: e * dz,
            },
            experts: e,
            hidden: h,
            intermediate: i,
        });
        let host_bank = if resident {
            AwqHostBank {
                gate: mk(0, Dtype::U8, e * i, h / 2),
                up: mk(1, Dtype::U8, e * i, h / 2),
                down: mk(2, Dtype::U8, e * h, i / 2),
                gate_scale: mk(3, Dtype::BF16, e * i, h / 32),
                up_scale: mk(4, Dtype::BF16, e * i, h / 32),
                down_scale: mk(5, Dtype::BF16, e * h, i / 32),
                gate_zp: mk(6, Dtype::U32, e * (i / 8), h / 32),
                up_zp: mk(7, Dtype::U32, e * (i / 8), h / 32),
                down_zp: mk(8, Dtype::U32, e * (h / 8), i / 32),
                cpu: None,
            }
        } else {
            AwqHostBank {
                gate: mk_host(0, Dtype::U8, e * i, h / 2),
                up: mk_host(1, Dtype::U8, e * i, h / 2),
                down: mk_host(2, Dtype::U8, e * h, i / 2),
                gate_scale: mk_host(3, Dtype::BF16, e * i, h / 32),
                up_scale: mk_host(4, Dtype::BF16, e * i, h / 32),
                down_scale: mk_host(5, Dtype::BF16, e * h, i / 32),
                gate_zp: mk_host(6, Dtype::U32, e * (i / 8), h / 32),
                up_zp: mk_host(7, Dtype::U32, e * (i / 8), h / 32),
                down_zp: mk_host(8, Dtype::U32, e * (h / 8), i / 32),
                cpu,
            }
        };
        // **第二刀 ring**：只分配 R 个槽的九段；host expert 列表 = rank 的
        // 后半段（无 rank = K..E）。内容由 `copy_ring_awq` 按批写入。
        let ring = if !resident && ring_r > 0 {
            let host_ids: Vec<u32> = match rank_l {
                Some(rank) => rank[k..e].to_vec(),
                None => (k..e).map(|x| x as u32).collect(),
            };
            let hb = face
                .alloc(Dtype::U32, host_ids.len(), &tag("ring.host_experts"))
                .await?;
            upload_u32(face, &hb, &host_ids, &tag("ring.host_experts")).await?;
            // **prefill CPU share**（2026-12-20，动态挑选）：cpu_n 只是目标份额
            // （G = host_n − cpu_n 个非驻留专家留 GPU ring）；实际每层由 GPU
            // `select_cpu` 按本轮路由行数把「最重的 G 个」写进 stream_list、
            // 其余进 cpu_flag（同时天然处理 adaptive 换槽后的驻留表漂移）。
            let host_n = host_ids.len();
            let cpu_n = if spec.prefill_share > 0.0 {

                ((host_n as f64 * spec.prefill_share as f64).floor() as usize)
                    .min(host_n.saturating_sub(1))
            } else {
                0
            };
            let g_gpu = host_n - cpu_n;
            let (cpu_flag, stream_list) = if cpu_n > 0 {
                let fb = face.alloc(Dtype::U32, e, &tag("ring.cpu_flag")).await?;
                let sb = face
                    .alloc(Dtype::U32, g_gpu, &tag("ring.stream_list"))
                    .await?;
                (
                    Some(TensorOps::of_block(fb.id, Dtype::U32, vec![e])),
                    Some(TensorOps::of_block(sb.id, Dtype::U32, vec![g_gpu])),
                )
            } else {
                (None, None)
            };
            Some(PagedRing {
                // 同块 clone：所有层共用这一份 staging bank。
                awq: ring_shared.clone().expect("ring bank"),
                host_experts: TensorOps::of_block(hb.id, Dtype::U32, vec![host_ids.len()]),
                slots: ring_r,
                cpu_experts: cpu_n,
                cpu_flag,
                stream_list,
            })
        } else {
            None
        };
        out.push(PagedExpertLayer {
            host: PagedHost::Awq(host_bank),
            slot: PagedSlot::Awq(AwqBankTensors {
                gate: mk(0, Dtype::U8, k * i, h / 2),
                up: mk(1, Dtype::U8, k * i, h / 2),
                down: mk(2, Dtype::U8, k * h, i / 2),
                gate_scale: mk(3, Dtype::BF16, k * i, h / 32),
                up_scale: mk(4, Dtype::BF16, k * i, h / 32),
                down_scale: mk(5, Dtype::BF16, k * h, i / 32),
                gate_zp: mk(6, Dtype::U32, k * (i / 8), h / 32),
                up_zp: mk(7, Dtype::U32, k * (i / 8), h / 32),
                down_zp: mk(8, Dtype::U32, k * (h / 8), i / 32),
            }),
            state,
            ring,
            cpu_share: None,
            cpu_bridge: None,
        });
    }

    owl_shared::log_info!(
        "load-bank",
        "awq-g32 分相: host_alloc {t_host_alloc:.2}s + host_copy {t_host_copy:.2}s (= {t_host:.2}s)\
         · host_gate {t_gate:.2}s · slot_alloc {t_slot_alloc:.2}s\
         · seed {t_seed:.2}s [staging {t_staging:.2}s + htod 入队 {t_htod:.2}s + 排空 {t_drain:.2}s + probe {t_probe:.2}s]\
         · state {t_state:.2}s · 合计 {:.2}s",
        t_host_alloc + t_host_copy + t_gate + t_slot_alloc + t_seed + t_state
    );
    owl_shared::log_info!(
        "boot",
        "Paged Experts(awq-g32): {} 层 × E{}→K{}（host {:.2} GiB / 槽 {:.2} GiB，rank {}/{}）",
        layers,
        e,
        k,
        host_total as f64 / (1u64 << 30) as f64,
        slot_total as f64 / (1u64 << 30) as f64,
        slice.0,
        slice.1
    );
    // **放置**：K=E 档 = 前缀 `0..k`（与 seed 的窗口 `[0,+k)` 逐位一致）；
    // 给了热度 `rank` 的档 = 每层前 k 名（与 `slot_staging` 的槽序一致）。
    let placement: Vec<Vec<u32>> = (0..layers)
        .map(|l| match spec.rank.as_ref().and_then(|r| r.get(l)) {
            Some(row) => row.iter().take(k).copied().collect(),
            None => (0..k as u32).collect(),
        })
        .collect();
    Ok(PagedRuntime {
        spec,
        layers: out,
        device_bytes: slot_total,
        host_bytes: host_total,
        placement,
        cpu_bridge: None,
    })
}

#[cfg(test)]
mod pp_bank_tests {
    use super::{check_rank_row, gguf_bank_layer_ids};

    /// **profile 行校验**（2026-12-17 复核）：行短 / 值越界 / 重复都必须响亮拒
    /// —— 三者都会在 `slot_staging` 或 `build_state` 里变成越界访问。
    #[test]
    fn profile_rows_are_validated() {
        assert!(check_rank_row(&[3, 1, 2, 0], 4, 2, Some(0)).is_ok());
        let err = |row: &[u32], k: usize| {
            check_rank_row(row, 4, k, Some(9))
                .expect_err("非法 profile 行必须被拒")
                .to_string()
        };
        for (row, needle) in [
            (&[0u32][..], "只给 1 个"),
            (&[0u32, 4][..], "越界"),
            (&[2u32, 2][..], "重复"),
        ] {
            let msg = err(row, 2);
            assert!(msg.contains(needle), "{needle} 不在 {msg}");
        }
    }

    /// **rank × K=E 互斥**（2026-12-17 复核）：K=E 全驻留按 expert id 寻址，
    /// profile 的「槽 s ← 专家 r[s]」会把它变成错位读。
    #[test]
    fn rank_is_rejected_on_all_resident() {
        use owl_models::layers::qwen4::moe::paged::PagedSpec;
        let rank = vec![vec![3u32, 1, 2, 0]];
        let all = PagedSpec::new(4, 4).unwrap().with_rank(rank.clone());
        assert!(super::check_rank_needs_paging(&all).is_err());
        let paged = PagedSpec::new(4, 2).unwrap().with_rank(rank);
        assert!(super::check_rank_needs_paging(&paged).is_ok());
        assert!(super::check_rank_needs_paging(&PagedSpec::new(4, 4).unwrap()).is_ok());
    }

    /// **bank 层号必须是绝对区间**（PP M1）：末段从 20 起，不能从 0 起。
    #[test]
    fn bank_layer_ids_are_absolute() {
        assert_eq!(
            gguf_bank_layer_ids(0, 40).collect::<Vec<_>>(),
            (0..40).collect::<Vec<_>>()
        );
        assert_eq!(
            gguf_bank_layer_ids(20, 20).collect::<Vec<_>>(),
            (20..40).collect::<Vec<_>>()
        );
        assert_eq!(gguf_bank_layer_ids(20, 20).len(), 20);
    }
}
