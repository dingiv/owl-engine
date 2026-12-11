//! kernel 发射装配:LaunchMsg 参数槽 → 设备指针/类型化标量 → builder.arg。
//!
//! server 是哑执行器:本模块不做任何算子语义判断,只按类型化槽序对位。

use crate::ffi::{CudaStream, LaunchConfig, PushKernelArg};
use crate::state::{GpuCtx, KernelCache};
use owl_iface::contract::ModelError;
use owl_iface::contract::{Arg, LaunchMsg};
use std::sync::Arc;

/// 参数槽(发射前装配;与 kernel 形参宽度严格对位 —— 坑 I)
enum Slot {
    Ptr(u64),
    U(u64),
    I(i32),
    F(f32),
}

/// 发射一单(非阻塞;发射即返回,完成由事件跟踪)。
/// 返回输出块句柄(槽序契约:输出块 = 最后一个 Block 参数)。
pub(super) fn issue_launch(
    ctx: &GpuCtx,
    stream: &Arc<CudaStream>,
    kernels: &mut KernelCache,
    msg: &LaunchMsg,
    debug: bool,
    sink: owl_shared::log::LogSink,
) -> Result<u64, ModelError> {
    // 分相秒表(注入口):prep = 装配 + 取核 + smem 守卫;issue = 发射调用。
    // 与客户端 `interp.host.seg.launch` 对账 ⇒ 差值 = 管道(actor 队列往返)。
    let t_prep = std::time::Instant::now();
    // 1. 参数槽装配:Block → 设备指针;BlockSlice → 块首 + 字节偏移;
    //    标量按类型入槽
    let mut slots: Vec<Slot> = Vec::with_capacity(msg.args.len());
    for a in &msg.args {
        match a {
            Arg::Block { id, .. } => {
                let (p, _len) = ctx.block_ptr(*id, stream).map_err(|e| {
                    // 原生 launch 实参解析失败 —— 带核名与槽序(DeadBlock 定位)
                    ModelError::Msg(format!(
                        "[launch-arg] kernel={} arg_idx={} id={id} :: {e}",
                        msg.kernel.name,
                        slots.len()
                    ))
                })?;
                slots.push(Slot::Ptr(p));
            }
            Arg::BlockSlice {
                id, byte_offset, ..
            } => {
                let (p, _len) = ctx.block_ptr(*id, stream).map_err(|e| {
                    ModelError::Msg(format!(
                        "[launch-arg] kernel={} arg_idx={} id={id}(slice) :: {e}",
                        msg.kernel.name,
                        slots.len()
                    ))
                })?;
                // **切片偏移越界门(2026-10-15 审查补)**:`p + byte_offset` 一旦超尾,
                // 核内访存即落**邻块**(设备内无保护)。此处只抓粗错(对齐另需
                // 声明面加 `Param.offset_align`)。
                let blen = ctx.block_len(*id).map_err(|e| {
                    ModelError::Msg(format!(
                        "[launch-arg] kernel={} slice id={id} :: {e}",
                        msg.kernel.name
                    ))
                })?;
                if *byte_offset > blen as u64 {
                    return Err(ModelError::Msg(format!(
                        "[launch-arg] kernel={} slice id={id} 越界:byte_offset={} > block_len={blen}",
                        msg.kernel.name, byte_offset
                    )));
                }
                slots.push(Slot::Ptr(p + byte_offset));
            }
            // **arena 段**（2026-12-17）：身份 = (arena, seg)，偏移由服务端账房解析
            // —— 客户端**从不持有偏移**（2026-12-16 "读成隔壁表"案的结构性根治）。
            Arg::Segment {
                arena,
                seg,
                dtype,
                ..
            } => {
                let (bid, off) = ctx.arena_resolve(*arena, *seg, *dtype).map_err(|e| {
                    ModelError::Msg(format!(
                        "[launch-arg] kernel={} arg_idx={} arena={arena} seg={seg} :: {e}",
                        msg.kernel.name,
                        slots.len()
                    ))
                })?;
                if std::env::var_os("OWL_ARENA_TRACE").is_some() {
                    eprintln!(
                        "[arena-arg] kernel={} arena={arena} seg={seg} block={bid} off={off}",
                        msg.kernel.name
                    );
                }
                let (p, _len) = ctx.block_ptr(bid, stream).map_err(|e| {
                    ModelError::Msg(format!(
                        "[launch-arg] kernel={} arg_idx={} arena={arena} seg={seg} block={bid} :: {e}",
                        msg.kernel.name,
                        slots.len()
                    ))
                })?;
                slots.push(Slot::Ptr(p + off));
            }
            Arg::U64(v) => slots.push(Slot::U(*v)),
            Arg::I32(v) => slots.push(Slot::I(*v)),
            Arg::F32(v) => slots.push(Slot::F(*v)),
        }
    }

    if debug {
        let addrs: Vec<String> = slots
            .iter()
            .map(|s| match s {
                Slot::Ptr(v) => format!("ptr {v:#x}"),
                Slot::U(v) => format!("u64 {v}"),
                Slot::I(v) => format!("i32 {v}"),
                Slot::F(v) => format!("f32 {v}"),
            })
            .collect();
        sink.logf(
            owl_shared::log::LVL_DEBUG,
            "dbg",
            format_args!("launch-ptr {} = {addrs:?}", msg.kernel.name),
        );
        sink.logf(
            owl_shared::log::LVL_DEBUG,
            "dbg",
            format_args!(
                "launch {} slots = {:?}",
                msg.kernel.name,
                msg.args
                    .iter()
                    .map(|a| match a {
                        Arg::Block { id, .. } => format!("Block({id})"),
                        Arg::BlockSlice {
                            id,
                            byte_offset,
                            elems,
                            ..
                        } => {
                            format!("Slice({id}+{byte_offset}B,{elems}e)")
                        }
                        Arg::Segment { arena, seg, .. } => {
                            format!("Seg(arena {arena}#{seg})")
                        }
                        Arg::U64(v) => format!("U64({v})"),
                        Arg::I32(v) => format!("I32({v})"),
                        Arg::F32(v) => format!("F32({v})"),
                    })
                    .collect::<Vec<_>>()
            ),
        );
    }

    // 2. 懒编译(缓存命中直返)
    let func = kernels.ensure_kernel(&ctx.ctx, &msg.kernel.name, &msg.kernel.source, sink)?;

    // 2.4 硬顶守卫:动态 smem 超设备 opt-in 上限 → 结构化拒绝(提前到
    // 发射前,而非驱动层泛化 INVALID_VALUE)。开销 = 一次字段比较
    // (~ns;boot 时查一次设备属性缓存,不逐发射调 CUDA)。decode 热路径
    // 走图回放不经此处;捕获期发射会被本守卫覆盖一次。
    if msg.shared_mem as usize > ctx.smem_optin() {
        return Err(ModelError::Msg(format!(
            "launch({}): 动态 smem {}B 超设备 opt-in 上限 {}B —— \
             检查 smem 契约推导(长 ctx 候选:v2 分块核,vLLM 同款弃 v1)",
            msg.kernel.name,
            msg.shared_mem,
            ctx.smem_optin()
        )));
    }

    // 2.45 **QSA indexer 的 shared carveout**（2026-12-11）：
    // 该核动态 smem ~23KB，默认 32KB carveout ⇒ 1 CTA/SM；block=1024 的
    // 32 warp 全挤在一个 barrier 上（ncu：69% barrier stall）。把 carveout
    // 提到 100%，block=512 时可 2 CTA/SM（仍 32 warp/SM），barrier 只等
    // 16 warp。属性按函数持久，重复 set 幂等。
    if msg.kernel.name == "owl_qsa_indexer_select_paged_f16" {
        use cudarc::driver::sys::CUfunction_attribute_enum as Attr;
        func.set_attribute(
            Attr::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
            100,
        )
        .map_err(|e| {
            ModelError::Msg(format!(
                "launch({}): set PREFERRED_SHARED_MEMORY_CARVEOUT=100 失败: {e:?}",
                msg.kernel.name
            ))
        })?;
    }

    // 2.5 opt-in 通道(2026-10-02 接通,原挂账):动态 smem > 默认顶 48KB
    // 时设 MAX_DYNAMIC_SHARED_SIZE_BYTES(守卫已保证 ≤ 设备 opt-in 上限)。
    // 长 ctx paged v1 的 logits smem 契约(8B/token)在 ctx > 6k 后即越
    // 48KB;属性按函数持久,重复 set 幂等(仅非热路径发射经过此处,
    // 图回放不经)
    if msg.shared_mem as usize > 49152 {
        use cudarc::driver::sys::CUfunction_attribute_enum as Attr;
        let r = func.set_attribute(
            Attr::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            msg.shared_mem as i32,
        );
        sink.logf(
            owl_shared::log::LVL_DEBUG,
            "dbg",
            format_args!(
                "optin {} smem={} set_attr={r:?} max_dyn_attr={:?}",
                msg.kernel.name,
                msg.shared_mem,
                func.get_attribute(Attr::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES)
            ),
        );
        r.map_err(|e| {
            ModelError::Msg(format!(
                "launch({}): cudaFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE, {}) 失败: {e:?}",
                msg.kernel.name, msg.shared_mem
            ))
        })?;
    }

    // 3. 发射(非阻塞:提交进流即返回)
    sink.timer("srv.seg.prep", t_prep.elapsed());
    let t_issue = std::time::Instant::now();
    unsafe {
        let mut builder = stream.launch_builder(&func);
        for slot in &slots {
            match slot {
                Slot::Ptr(v) => builder.arg(v),
                Slot::U(v) => builder.arg(v),
                Slot::I(v) => builder.arg(v),
                Slot::F(v) => builder.arg(v),
            };
        }
        builder
            .launch(LaunchConfig {
                grid_dim: msg.grid,
                block_dim: msg.block,
                shared_mem_bytes: msg.shared_mem,
            })
            .map_err(|e| ModelError::Msg(format!("launch({}): {e}", msg.kernel.name)))?;
    }
    sink.timer("srv.seg.issue", t_issue.elapsed());

    // 4. 输出块句柄(槽序契约:最后一个 Block;BlockSlice 仅入参不参与)
    let out_id = msg
        .args
        .iter()
        .rev()
        .find_map(|a| match a {
            Arg::Block { id, .. } => Some(*id),
            Arg::BlockSlice { .. }
            | Arg::Segment { .. }
            | Arg::U64(_)
            | Arg::I32(_)
            | Arg::F32(_) => None,
        })
        .ok_or_else(|| ModelError::Msg("launch: args 中无输出块".to_string()))?;
    Ok(out_id)
}
