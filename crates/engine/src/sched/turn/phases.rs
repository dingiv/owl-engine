//! 调度三相位执行(begin/prefill/decode)+ 采样收口 + GDN 画像
use crate::utils::f32b;
use super::*;
use owl_iface::contract::{ModelError, Shape};

mod begin;
mod emit;

/// **GDN 快照节奏**(2026-10-20):prefill 每 N 个 chunk 留一个**锚点**快照
/// (末边界另保)。链推进 / 增量登记 / 索引采集**每边界照走**;只有
/// "拍快照 + 槽满 DtoH 下沉(159 MB ≈ 31 ms)"按节奏做。
///
/// 为什么是 4:分叉前缀的复用面按 `4 × chunk` 对齐(1024 档 = 4096 tok,
/// 与 agent 会话压缩/编辑的粒度同量级);冷长 prefill 的快照开销降 4×,
/// 而 append 场景所需的**末边界快照**永远在。
const SNAP_EVERY: usize = 4;

/// **锚点间距（按边界序号计）**：`ceil(本次 chunk 数 / 快照槽数)`，上限 `SNAP_EVERY`。
///
/// 2026-12-03：间距原先恒为 `SNAP_EVERY`，而 chunk 是吞吐旋钮 ⇒ 复用粒度被
/// 偷偷绑成 `4×chunk`（2048 档 = 8192 tok）。后果：4K 级 prompt 在末边界之前
/// **一张锚点都没有**，回缩/分叉请求的命中面被裁到 0（`A=a1+a2` → `A'=a1`
/// 实测 cached=0）；20K 级只能退回 8192。
///
/// 正确口径 = **槽够密就密拍**：用槽数覆盖全程的最小间距；长上下文才回落
/// 到 `SNAP_EVERY`（维持原来的 DtoH 成本）。
pub(crate) fn anchor_every(total_chunks: usize, snap_slots: usize) -> usize {
    total_chunks
        .div_ceil(snap_slots.max(1))
        .clamp(1, SNAP_EVERY)
}

/// **生成段第一个页边界** = 下一轮 follow-up 的尾快照。
pub(crate) fn first_generation_boundary(fed: usize, prompt_len: usize, page: usize) -> bool {
    fed > prompt_len && fed <= prompt_len.saturating_add(page)
}

/// **一段媒体（图像或视频）在 prompt 里的位置 + 像素来源**。
///
/// 为什么需要它（2026-12-15）:`rope_index` 对图像/视频各自消费自己的 grid 列表
/// （两个游标），但塔输出的 `merged` 行序 = **整条 prompt 的视觉 token 序** ⇒
/// 两类媒体必须按 token 序交错处理，不能"先所有图再所有视频"。
#[derive(Clone, Copy)]
enum MediaSeg<'a> {
    Image {
        st: usize,
        end: usize,
        image: &'a owl_models::vlm::VlmImage,
    },
    Video {
        st: usize,
        end: usize,
        video: &'a owl_models::vlm::VlmVideo,
    },
}

impl MediaSeg<'_> {
    fn run(&self) -> (usize, usize) {
        match self {
            MediaSeg::Image { st, end, .. } | MediaSeg::Video { st, end, .. } => (*st, *end),
        }
    }

    /// `(grid, pixel_values, 是否视频)`
    fn parts(&self) -> ((usize, usize, usize), &[f32], bool) {
        match self {
            MediaSeg::Image { image, .. } => (image.grid, &image.pixel_values, false),
            MediaSeg::Video { video, .. } => (video.grid, &video.pixel_values, true),
        }
    }

    fn key(&self) -> crate::vision::VlmImageKey {
        match self {
            MediaSeg::Image { image, .. } => crate::vision::VlmImageKey::of(image),
            MediaSeg::Video { video, .. } => crate::vision::VlmImageKey::of_video(video),
        }
    }
}

/// **按 token 序把图像/视频段排出来**：返回 `(是否视频, 起, 止, 该类型的第几个)`。
///
/// 少/多段 = 提交面违约（`image_pad_law` / `video_pad_law` 已先校验，这里兜底
/// 响亮拒，绝不静默错位）。
fn media_segments(
    ids: &[u32],
    image_token: u32,
    video_token: Option<u32>,
) -> Vec<(bool, usize, usize, usize)> {
    let mut out: Vec<(bool, usize, usize, usize)> = Vec::new();
    let (mut n_img, mut n_vid) = (0usize, 0usize);
    let mut i = 0usize;
    while i < ids.len() {
        let tok = ids[i];
        let is_video = Some(tok) == video_token && tok != image_token;
        if tok != image_token && !is_video {
            i += 1;
            continue;
        }
        let st = i;
        while i < ids.len() && ids[i] == tok {
            i += 1;
        }
        if is_video {
            out.push((true, st, i, n_vid));
            n_vid += 1;
        } else {
            out.push((false, st, i, n_img));
            n_img += 1;
        }
    }
    out
}

/// **单 rank VLM 备料**(V2/V3;2026-10-26 逐图塔输出缓存)。
///
/// 视觉塔输出只依赖「像素 + grid + 塔权重」,与文本 position 无关 ⇒
/// 按图片内容指纹缓存 `merged [N,D]`,跨 turn 复用。命中时不再跑塔;
/// 未命中只对本 turn **新增/变化**的图跑塔。最后把逐图块组合成本 turn
/// 连续的 `[N,D]`(组合块归 turn,缓存块只作输入,故 LRU 可安全出清)。
#[allow(clippy::too_many_arguments)] // 显式参数按契约展开
pub(crate) async fn prepare_vlm_rank<D: DeviceClient>(
    dev: &mut crate::engine::RankDev<D>,
    cache: &mut crate::vision::VlmMergedCache,
    ids: &[u32],
    images: &[crate::sched::turn::TurnImage],
    videos: &[crate::sched::turn::TurnVideo],
    positions: &[[i32; 3]],
    cached_start: usize,
    dbg: bool,
    vision_graph: bool,
) -> Result<crate::vision::VlmPrepared> {
    let t_total = std::time::Instant::now();
    let vlm = dev
        .boot
        .vlm
        .clone()
        .ok_or_else(|| ModelError::Msg("prefill: 图像输入但本 rank 无视觉塔".into()))?;
    let grids: Vec<owl_models::layers::vision::GridThw> =
        images.iter().map(|i| i.image.grid).collect();
    // **视频网格**（`grid.0` = temporal patch 数）留给 `rope_index` 的 T 轴推进
    let video_grids: Vec<owl_models::layers::vision::GridThw> =
        videos.iter().map(|v| v.video.grid).collect();
    // `inputs_with_positions` 只依赖 ids/grids/positions，与塔权重无关；
    // 放到阻塞线程与塔的 GPU 求值重叠。70k 时这份 host 表 ~14ms，旧实现
    // 串行在塔前，白占 TTFT。
    let host_handle = {
        let vlm_host = vlm.clone();
        let ids_host = ids.to_vec();
        let grids_host = grids.clone();
        let vgrids_host = video_grids.clone();
        let positions_host = positions.to_vec();
        tokio::task::spawn_blocking(move || {
            let t = std::time::Instant::now();
            let r = vlm_host.inputs_with_positions(
                &ids_host,
                &grids_host,
                &vgrids_host,
                owl_models::contract::Dtype::F16,
                &positions_host,
            );
            (r, t.elapsed())
        })
    };
    // **媒体段（内容序）**：图像与视频各自按 token 类型独立消费 grid（`rope_index`
    // 两个游标），但 `merged` 的行序 = **整条 prompt 的视觉 token 序** ⇒ 这里把
    // 两种 run 合并成一条段表，逐段取像素/塔输出。
    let media: Vec<MediaSeg<'_>> =
        media_segments(ids, vlm.cfg().image_token, vlm.cfg().video_token)
            .into_iter()
            .map(|(is_video, st, end, idx)| {
                if is_video {
                    MediaSeg::Video {
                        st,
                        end,
                        video: &videos[idx].video,
                    }
                } else {
                    MediaSeg::Image {
                        st,
                        end,
                        image: &images[idx].image,
                    }
                }
            })
            .collect();
    // 逐图取缓存 / 只对未命中图跑塔。缓存键 = 像素内容 + grid;同图重复出现
    // 在第二轮循环里会自然命中刚插入的条目。
    let merge = vlm.cfg().vision.merge;
    let hidden = vlm.hidden();
    // **只拼新图**（2026-11-26）：prefix 已覆盖的图片不再每轮 scatter。
    // 组合张量仍保持全图总行数（`vlm_idx` 的绝对行号不变），但已缓存的
    // 图段留零、不发射；只有跨过 `cached_start` 的图段需要重拼。
    // 本 turn 真正需要注入的**行区间**（不是整段媒体）：prefix 命中面只覆盖
    // 尾部若干 token 时，旧实现仍把整段拼进 merged（70k 实测两张图
    // 1704 行 → zeros+scatter 120ms）。这里按 `[cached_start, prompt_end)`
    // 与**每个媒体段**的交集截取；未命中的段整段跳过。
    //
    // 图像段与视频段共用一条段表（见上 `media_segments`）：`merged` 的行序 =
    // prompt 里的视觉 token 序，所以两者必须按 token 序交错。
    let needed: Vec<Option<(usize, usize)>> = media
        .iter()
        .map(|m| {
            let (st, end) = m.run();
            let lo = st.max(cached_start);
            let hi = end.min(ids.len());
            Some(if lo < hi { (lo - st, hi - lo) } else { (0, 0) })
        })
        .collect();
    let mut leaves: Vec<(
        owl_models::TensorOps,
        owl_iface::contract::Bytes,
        usize,
        usize,
        usize,
    )> = Vec::with_capacity(media.len());
    let mut tower_ms = 0f32;
    let (hit0, miss0) = (cache.hits, cache.misses);
    for m in &media {
        let (m_grid, m_pixels, m_is_video) = m.parts();
        let rows = crate::vision::merged_rows(m_grid, merge)?;
        let key = m.key();
        let (leaf, block) = if let Some((leaf, block, cached_rows)) = cache.get(key) {
            if cached_rows != rows {
                return Err(ModelError::Msg(format!(
                    "VLM 缓存行数失配:key={key:?} cached={cached_rows} now={rows}"
                )));
            }
            owl_shared::metrics::with_metrics_store(|m| {
                m.counter_add("vlm.cache.hit", 1, file!(), line!());
            });
            (leaf, block)
        } else {
            owl_shared::metrics::with_metrics_store(|m| {
                m.counter_add("vlm.cache.miss", 1, file!(), line!());
            });
            let t_tower = std::time::Instant::now();
            let dtype = owl_models::contract::Dtype::F16;
            let shape = vec![rows, hidden];
            let grid3 = m_grid;
            let patches = grid3.0 * grid3.1 * grid3.2;
            // **图档资格**：复制档塔（无 AR）+ 小网格（slab 预算可控）+ 开关。
            // **视频不进取档**（2026-12-15）：图档按 grid 捕获，视频的 grid 随
            // 帧数变（组合爆炸）；视频塔实测 8 帧×512² ≈ 数十 ms，先走 eager。
            let graphable =
                vision_graph && !m_is_video && vlm.tower().tp_world() == 1 && patches <= 1024;
            // ① 图档命中：htod 像素 → 回放（host 固定成本 → ~1-2ms）
            let replay = if graphable {
                match dev.tower_graphs.map.get(&grid3) {
                    Some(Some(g)) => Some((g.graph, g.px.clone(), g.out.clone())),
                    _ => None,
                }
            } else {
                None
            };
            // `graph_root` = `b` 是**图内 slab 的根块**（回放产物）⇒ 下游
            // 拷进缓存后**不可 free**（既非账上块，free 还会毁掉后续回放）。
            let (b, _arena, graph_root) = if let Some((gid, px_leaf, out)) = replay {
                let pxb = owl_models::layers::vision::pack_pixels(
                    m_pixels,
                    owl_models::contract::Dtype::F16,
                );
                let face = dev.graphs.session.face_mut();
                face.htod_batch(&[(&px_leaf, 0, &pxb)]).await?;
                face.graph_launch(gid).await?;
                (out, Vec::new(), true)
            } else {
                let tables = vlm.tower_tables(&[grid3])?;
                let tb = vlm.tower_inputs(&[grid3], m_pixels, owl_models::contract::Dtype::F16)?;
                let m = vlm.tower_forward(&tb);
                let want = [rows, hidden];
                if m.shape() != want {
                    return Err(ModelError::Msg(format!(
                        "VLM 塔输出形状 {:?} ≠ {want:?}(单图 grid={:?})",
                        m.shape(),
                        grid3
                    )));
                }
                let measure = graphable && !dev.tower_graphs.map.contains_key(&grid3);
                if measure {
                    // 捕获用 **plain 归约**（窗内零 free ⇒ 无"幽灵归还"）⇒
                    // slab 需求 = **分配总和**（不是峰值）⇒ 用 meter 而非 probe。
                    let _ = owl_shared::slab_hint::meter_take();
                }
                let res = {
                    // 缓存块归 `Owner::Cache`,不随 turn 回收;塔中间块立即归还。
                    let env = dev.env();
                    // **塔的 AR 面按塔自己的 TP world 定**（不是主干的）：
                    // - Qwen4 塔 = 每 rank 完整复制（`tp_world = 1`）⇒ `tp = None`：
                    //   TP 切塔的代价是每层 3 次 AR（proj/fc2/merger，8 MB 级），
                    //   3520 patch 实测 AR ≈ 50ms > "头/MLP 减半"省下的算力；
                    // - 27B/Holo 塔仍是 TP 切分（`tp_world = 2`）⇒ 必须注入 `tp`
                    //   做行并行 allreduce（否则半份 reduce 被当成结果）。
                    let tower_tp = if vlm.tower().tp_world() > 1 {
                        dev.boot.tp.as_ref()
                    } else {
                        None
                    };
                    let face = dev.graphs.session.face_mut();
                    let _scope = face.scoped_ctx(
                        owl_iface::handle::Owner::Cache,
                        owl_iface::handle::AssetClass::Unclassified,
                    );
                    owl_models::interpreters::eval_ops_scoped_env(m.step(), face, env, tower_tp)
                        .await
                };
                let metered = if measure {
                    owl_shared::slab_hint::meter_take() as usize
                } else {
                    0
                };
                let (b, arena) = res?;
                // 中间块只服务本次塔求值;根块进缓存。free 在作用域外也正确:
                // owner 只影响分配记账,归还按块 id 结算。
                dev.graphs.session.face_mut().free(&arena).await?;
                // ③ 首图 eager 之后按量到的峰值捕获（后续同 grid 走①）
                if measure {
                    let raw = tables.leaf_bytes(m_pixels, dtype)?;
                    match capture_tower_graph(dev, &vlm, &tables, &raw, rows, hidden, metered).await
                    {
                        Ok(g) => {
                            owl_shared::log_info!(
                                "vlm-graph",
                                "塔图已捕获 grid={grid3:?} patches={patches} slab={}MiB（后续同 grid 走回放）",
                                metered.saturating_add(2 << 20) >> 20
                            );
                            dev.tower_graphs.map.insert(grid3, Some(g));
                        }
                        Err(e) => {
                            owl_shared::log_warn!(
                                "vlm-graph",
                                "塔图捕获失败（回落 eager，不再重试）grid={grid3:?}: {e}"
                            );
                            dev.tower_graphs.map.insert(grid3, None);
                        }
                    }
                }
                (b, arena, false)
            };
            let t_tower_dt = t_tower.elapsed();
            tower_ms += t_tower_dt.as_secs_f32() * 1e3;
            // 性能框架：塔 = 逐图**新图**的设备求值墙钟（缓存命中不计）。
            owl_shared::metrics::with_metrics_store(|m| {
                m.timer_record_tag("vlm.tower", t_tower_dt, file!(), line!());
            });
            // **缓存块精确尺寸化（2026-12-01）**：塔求值的根块可能来自
            // Interp BlockPool 的 best-fit 复用（例如 23.2MiB 的容量装
            // 8.6MiB 的图），而 `VlmMergedCache` 只按逻辑 `b.len` 计费 ⇒
            // 256MiB 上限实际能占 ~683MiB。缓存前复制到 exact-size 块并
            // 释放根块：缓存账面/物理容量从此同尺，TP 两 rank 各 ~256MiB。
            let bytes = rows
                .checked_mul(hidden)
                .and_then(|n| n.checked_mul(dtype.size_bytes()))
                .ok_or_else(|| ModelError::Msg("VLM 缓存精确块:字节数溢出".into()))?;
            let exact = {
                let face = dev.graphs.session.face_mut();
                // 缓存块必须归 Cache：若继承当前 Turn，turn 收尾的 N4
                // 会释放它，而 `VlmMergedCache` 仍保存旧 id ⇒ 下一轮同图
                // 命中把死块交给 `image_scatter`（槽 1 不在账本）。
                let _scope = face.scoped_ctx(
                    owl_iface::handle::Owner::Cache,
                    owl_iface::handle::AssetClass::Unclassified,
                );
                let dst = face.alloc(dtype, rows * hidden, "vlm.cache.exact").await?;
                face.copy_block_at(&b, 0, &dst, 0, bytes).await?;
                if !graph_root {
                    // 图档根块归图的 slab（非账上块）⇒ 不能 free；它会在
                    // 下一次回放被内核原地重写。
                    face.free(&[b.id]).await?;
                }
                dst
            };
            let leaf = owl_models::TensorOps::of_block(exact.id, dtype, shape);
            let block = exact.clone();
            if let Some(old) = cache.insert(key, rows, exact, leaf.clone()) {
                // 同键旧条目是异常调用;不静默泄漏。
                dev.graphs.session.face_mut().free(&[old]).await?;
            }
            (leaf, block)
        };
        let (row_lo, row_n) = needed[leaves.len()].unwrap_or((0, rows));
        let use_leaf = if row_n == 0 || row_n == rows {
            leaf
        } else {
            leaf.slice_view(row_lo * hidden, vec![row_n, hidden])
        };
        leaves.push((use_leaf, block, rows, row_lo, row_n));
    }
    let (ins_res, host_elapsed) = host_handle
        .await
        .map_err(|e| ModelError::Msg(format!("VLM host 表任务失败: {e}")))?;
    let ins = ins_res?;
    let vlm_host_ms = host_elapsed.as_secs_f32() * 1e3;
    // **诊断(probes.debug)**:每 turn 的 VLM 位置面 —— 多图 × 前缀复用 × 删除的
    // 定位点(2026-10-24 尾查:2 次删除后 27B 出 `< 0.000…`)。
    // 打印 = 全 prompt 长度、视觉 token 数、delta、每段视觉占位游程与**前几个
    // 位置号**(rope_index 的 m-RoPE 行号;图像位是 2D 网格 ⇒ 与标量 S 的关系要对).
    if dbg {
        let (n_vis, runs, pos_head, pos_img) = {
            let tt = owl_models::layers::mrope::token_types(
                ids,
                vlm.cfg().image_token,
                vlm.cfg().video_token,
            );
            let n_vis = tt.iter().filter(|t| **t != 0).count();
            let mut runs: Vec<(usize, usize)> = Vec::new();
            let mut i = 0usize;
            while i < tt.len() {
                if tt[i] != 0 {
                    let st = i;
                    while i < tt.len() && tt[i] != 0 {
                        i += 1;
                    }
                    runs.push((st, i));
                } else {
                    i += 1;
                }
            }
            let pos_all = ins.idx_host.len();
            let head: Vec<f32> = ins.idx_host.iter().take(8).copied().collect();
            let imgs: Vec<f32> = runs
                .iter()
                .take(4)
                .map(|(st, _)| ins.idx_host.get(*st).copied().unwrap_or(-1.0))
                .collect();
            (n_vis, (runs, pos_all), head, imgs)
        };
        let (runs, pos_all) = runs;
        owl_shared::log_info!(
            "vlm-dbg",
            "prompt={} 视觉 token={} 段={:?} delta={} ins.tokens={} idx_head={:?} 段首行号={:?}",
            ids.len(),
            n_vis,
            runs,
            ins.delta,
            pos_all,
            pos_head,
            pos_img
        );
    }
    // **紧凑组合**（2026-11-26）：只把未被 prefix 覆盖的图拼进 merged，
    // 已缓存的图段不 zero/scatter；`merged_row_map` 把全局行号映射到紧凑行。
    let total_rows: usize = leaves.iter().map(|(_, _, full, _, _)| *full).sum();
    let mut row_map = vec![-1i32; total_rows];
    let mut compact: Vec<(
        owl_models::TensorOps,
        owl_iface::contract::Bytes,
        usize,
        usize,
    )> = Vec::new();
    let mut full_off = 0usize;
    let mut compact_off = 0usize;
    for (leaf, block, full_rows, row_lo, row_n) in &leaves {
        if *row_n == 0 {
            full_off += *full_rows;
            continue;
        }
        for r in 0..*row_n {
            if let Some(slot) = row_map.get_mut(full_off + row_lo + r) {
                *slot = (compact_off + r) as i32;
            }
        }
        compact.push((leaf.clone(), block.clone(), *row_lo, *row_n));
        full_off += *full_rows;
        compact_off += *row_n;
    }
    let t_cat = std::time::Instant::now();
    // **单图直通（2026-11-26）**：GUI agent 每轮只新增 1 张图；旧实现即使
    // 只有一张也要 zeros+image_scatter 复制 `[rows,hidden]`，70k 实测
    // merge_eval ≈120ms/rank。单图直接用 D2D copy 进 turn 域块（缓存块
    // 不能借给 turn 跨 chunk 用 —— 下轮缓存出清会提前 free）。
    let (combined, direct, merged_row_map) = if compact.is_empty() {
        (None, None, None)
    } else if compact.len() == 1 {
        let (leaf, block, row_lo, rows) = &compact[0];
        let want = [*rows, hidden];
        if leaf.dtype() != Dtype::F16 || leaf.shape() != want {
            return Err(ModelError::Msg(format!(
                "VLM 单图直通:缓存块 dtype/shape {:?}/{:?} ≠ F16/{want:?}",
                leaf.dtype(),
                leaf.shape()
            )));
        }
        let bytes = rows
            .checked_mul(hidden)
            .and_then(|n| n.checked_mul(Dtype::F16.size_bytes()))
            .ok_or_else(|| ModelError::Msg("VLM 单图直通:字节数溢出".into()))?;
        let face = dev.graphs.session.face_mut();
        let dst = face.alloc(Dtype::F16, bytes / 2, "vlm.merged.copy").await?;
        let src_off = row_lo
            .checked_mul(hidden)
            .and_then(|n| n.checked_mul(Dtype::F16.size_bytes()))
            .ok_or_else(|| ModelError::Msg("VLM 单图直通:源偏移溢出".into()))?;
        face.copy_block_at(block, src_off, &dst, 0, bytes).await?;
        let dst_leaf = owl_models::TensorOps::of_block(dst.id, Dtype::F16, want.to_vec());
        let map = if compact_off == total_rows {
            None
        } else {
            Some(row_map)
        };
        (None, Some((dst, dst_leaf)), map)
    } else {
        let combine_input: Vec<(owl_models::TensorOps, usize)> = compact
            .iter()
            .map(|(leaf, _, _, rows)| (leaf.clone(), *rows))
            .collect();
        let c = crate::vision::combine_merged(&combine_input, hidden)?;
        let map = if compact_off == total_rows {
            None
        } else {
            Some(row_map)
        };
        (Some(c), None, map)
    };
    let _ = (hit0, miss0);
    if dbg {
        owl_shared::log_info!(
            "vlm-cache",
            "images={} hit={} miss={} entries={} used={}KiB evicted={}",
            images.len(),
            cache.hits,
            cache.misses,
            cache.len(),
            cache.used_bytes() / 1024,
            cache.evictions
        );
    }
    let t_merge_eval = std::time::Instant::now();
    let merged = if let Some((block, leaf)) = direct {
        Some((block, Vec::new(), leaf))
    } else {
        match combined {
            Some(combined) => {
                let dtype = combined.dtype();
                let shape = combined.shape().to_vec();
                let (b, arena) = {
                    let env = dev.env();
                    let face = dev.graphs.session.face_mut();
                    owl_models::interpreters::eval_ops_scoped_env(
                        combined.step(),
                        face,
                        env,
                        dev.boot.tp.as_ref(),
                    )
                    .await?
                };
                let leaf = owl_models::TensorOps::of_block(b.id, dtype, shape);
                Some((b, arena, leaf))
            }
            None => None,
        }
    };
    // 组合求值 / 单图直通复制**完成后**才能出清缓存；`combined` 图仍
    // 引用缓存块，提前 free 会让 eval 踩死块（旧注释写反了调用时序）。
    let evicted = cache.evict_to_cap();
    if !evicted.is_empty() {
        owl_shared::metrics::with_metrics_store(|m| {
            m.counter_add("vlm.cache.evict", evicted.len() as u64, file!(), line!());
        });
        dev.graphs.session.face_mut().free(&evicted).await?;
    }
    owl_shared::log_info!(
        "vlm-cost",
        "images={} 新图={} | host={:.1}ms tower={:.1}ms combine={:.1}ms merge_eval={:.1}ms total={:.1}ms | prompt={} tok",
        images.len(),
        cache.misses - miss0,
        vlm_host_ms,
        tower_ms,
        t_cat.elapsed().as_secs_f32() * 1e3,
        t_merge_eval.elapsed().as_secs_f32() * 1e3,
        t_total.elapsed().as_secs_f32() * 1e3,
        ids.len()
    );
    Ok(crate::vision::VlmPrepared {
        ins,
        merged,
        merged_row_map,
    })
}

/// **把 peer rank 的 VLM 备料广播到本 rank**（2026-11-26）。
///
/// 视觉塔是**复制**的（无 TP），两 rank 的 merged 内容逐位一致；单线程
/// `join2` 下 rank0 的 tower 是墙钟关键路径（实测 rank0 192ms / rank1 83ms）。
/// 现在只让 peer 跑塔，dev 只 D2H→H2D 拷 merged；host 表用 peer 的 host
/// 副本 clone（`VlmInputs` 的 TensorOps 只作占位，prefill 只读 host 副本）。
pub(crate) async fn broadcast_vlm_from_peer<D: DeviceClient>(
    dev: &mut crate::engine::RankDev<D>,
    peer: &mut crate::engine::RankDev<D>,
    peer_prep: &crate::vision::VlmPrepared,
) -> Result<crate::vision::VlmPrepared> {
    let ins = peer_prep.ins.clone();
    let merged = if let Some((src, _arena, leaf)) = peer_prep.merged.as_ref() {
        let dtype = leaf.dtype();
        let shape = leaf.shape().to_vec();
        let bytes = src
            .len
            .checked_mul(dtype.size_bytes())
            .ok_or_else(|| ModelError::Msg("VLM peer merged 字节数溢出".into()))?;
        let mut host = vec![0u8; bytes];
        peer.graphs.session.face_mut().dtoh(src, &mut host).await?;
        let dst = dev
            .graphs
            .session
            .face_mut()
            .htod_async(dtype, &Shape::from(shape.clone()), &host, "vlm.merged.peer")
            .await?;
        let dst_leaf = owl_models::TensorOps::of_block(dst.id, dtype, shape);
        Some((dst, Vec::new(), dst_leaf))
    } else {
        None
    };
    Ok(crate::vision::VlmPrepared {
        ins,
        merged,
        merged_row_map: peer_prep.merged_row_map.clone(),
    })
}

impl<D: DeviceClient> crate::engine::RankDev<D> {
    /// **begin 设备半**(S4 ⑤-K3):GDN 重置 / 快照恢复 / 块表重写 ——
    /// 现役字段 = 当前 rank 束(peer 镜像时已换装)。零读数(TP 镜像块契约)。
    ///
    /// `restore_slot` = 快照**已就位**的槽号(host 侧 `snap_ensure_resident` 先做过
    /// store 层账/必要时回灌 —— 设备半只做 D2D 恢复,不碰 host 账)。
    // 结构性豁免：参数就是 begin_dev 的调用面，拆结构体会在热路径多一层装箱。
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn begin_dev(
        &mut self,
        reset_gdn: bool,
        restore_key: Option<owl_store::SnapKey>,
        restore_slot: Option<u32>,
        gdn_slot: usize,
        table: &[u32],
        write_bt: bool,
        // **本 turn 能否沿用 ring 里上一轮留下的草稿 KV**（§10.18；host 侧
        // `DraftRingLedger::claim` 的判定）。false ⇒ 清零（安全默认）。
        keep_draft_ring: bool,
    ) -> Result<()> {
        if reset_gdn {
            let face = self.graphs.session.face_mut();
            self.pool.reset_gdn(face, gdn_slot).await?;
            // **QSA carry 也要按 seq 清零**（2026-12-17）：`carry/carry_len` 是
            // open-group 的 raw-K 尾巴，**不进快照、也不在 `reset_gdn` 的四段里**
            // （conv_q/k/v + rec）。而它的初值是零（`mem/state.rs` 分配处
            // “零初始化 = 首 chunk 无 tail”）—— 新序列必须恢复这条不变量。
            //
            // 不清的后果：上一轮该 seq 的尾 K 还在，`carry_len` 也是旧值 ⇒
            // 本轮**第一个压缩组**把上一轮的尾 K 一起压进去 ⇒ 目标 hidden 微变
            // ⇒ 首个 decode token 漂移。前缀命中分支本来就在清，漏的是这条。
            self.pool
                .reset_qsa_carry(self.graphs.session.face_mut(), gdn_slot)
                .await?;
            // **compressed 也要清**（2026-12-17 立案）：它按**主 KV 块**索引，
            // 而一轮序列的最后一块常是不完整组 ⇒ 那些行本轮没写、读取侧却按
            // 块号取 ⇒ 吃到上一轮同一个物理块的值（首轮池子是零 ⇒ 看上去没事）。
            if let Some(q) = self.pool.qsa.as_ref() {
                q.zero_qsa_compressed(self.graphs.session.face_mut())
                    .await?;
            }
        } else if let (Some(key), Some(slot)) = (restore_key, restore_slot) {
            // 前缀命中:恢复边界快照到会话格(免重灌;GDN 态对齐)
            let face = self.graphs.session.face_mut();
            self.pool.restore_snap(face, gdn_slot, key, slot).await?;
            // **QSA carry 按 seq 清零**（2026-12-13）：`carry/carry_len` 是
            // open-group 的 raw-K 尾巴，**不进快照**；而前缀命中按整块(32)命中、
            // `compress | page` ⇒ 命中点必是 group 边界 ⇒ 正确值就是空。
            // 不清 = 复用轮第一个压缩组吃到上一轮/上一任序列的尾 K ⇒
            // 同 prompt 两次输出不逐位（`prefix_cache` + 快照池档实测）。
            self.pool.reset_qsa_carry(face, gdn_slot).await?;
            // ★ **草稿池：沿用或清零**（§10.5 定谳 + §10.18 沿用判定）。
            //
            // 前缀命中的 turn 只 prefill `[cached, prompt)` ⇒ 草稿 KV 的
            // `[0, cached)` 本轮**没有 encode**。不清 = 可能读到上一轮脏页
            // （实测含非有限值 ⇒ 草稿 logits 全 NaN ⇒ 恒哨兵 248320 ⇒ AL=1.00）。
            //
            // 但「无条件清零」会白扔掉**仍然逐位有效**的那份草稿 KV：上一轮
            // 收尾时 ring 已经连续覆盖到某个边界快照，本轮恢复的**正是那个键**
            // ⇒ 内容同源、位置同源 ⇒ 草稿 KV 可直接沿用（复制类 workload 实测
            // AL 6.85 vs 清零 4.48）。`keep_draft_ring` 由 host 侧
            // `DraftRingLedger::claim` 判（键相等 + 该行期间没被别的 turn 写过）。
            if !keep_draft_ring {
                self.pool.zero_draft_ring(face, gdn_slot).await?;
            }
        }
        let face = self.graphs.session.face_mut();
        // **懒回灌( W3)**：命中面可以带洞(只回灌 sink + recent 窗)。
        // 设备持久块表**不允许**写占位符(u32::MAX 当页号 = ILLEGAL_ADDRESS)；
        // 洞只能由**视图页表**表达 ⇒ 调用方(有配置面)判定本档没有"直读持久
        // 块表"的臂之后，用 `write_bt = false` 跳过重写。
        if !write_bt {
            return Ok(());
        }
        self.pool.write_bt(face, table).await
    }

    /// **eager verify 设备半**(P2.1-c,2026-10-19):旧 `Engine::verify_forward`
    /// 的**逐字搬运**(仅 `self.device.dev.` → `self.`,宿主 `bt_chain` 改由调用方传入)
    /// —— 抽到 `RankDev` 才能**双 rank 镜像**(eager 前向含 AR,单 rank 跑必失步)。
    /// `pos_delta` = VLM m-RoPE 偏移(只加 rope pos;slots/lens/FI 用 `base`)。
    pub(crate) async fn verify_forward_dev(
        &mut self,
        block: &[u32],
        base: usize,
        gdn_slot: usize,
        want_logits: bool,
        bt_chain: &[u32],
        pos_delta: i64,
    ) -> Result<(Vec<u32>, owl_iface::contract::Bytes, Option<Vec<f32>>)> {
        let t = block.len();
        let kv_caches = self.pool.kv_caches();
        let kvs_step: Vec<KvBuffers> = {
            let page = self.pool.geom.page;
            let phys: Vec<f32> = (base..base + t)
                .map(|p| {
                    let b = bt_chain[p / page];
                    (b * page as u32 + (p % page) as u32) as f32
                })
                .collect();
            let has_swa = self.pool.kv_has_swa();
            let swa_limit = self.pool.swa_slot_limit().max(1);
            let phys_swa: Vec<f32> = if has_swa {
                (base..base + t)
                    .map(|pos| (pos % swa_limit) as f32)
                    .collect()
            } else {
                phys.clone()
            };
            let bt_swa = self
                .pool
                .bt_swa_leaf()
                .unwrap_or_else(|| self.pool.bt_leaf_flat());
            kv_caches
                .iter()
                .enumerate()
                .map(|(i, (k, v))| KvBuffers {
                    k_cache: k.clone(),
                    v_cache: v.clone(),
                    slots: TensorOps::from_host(
                        Dtype::F32,
                        vec![t],
                        &f32b(if self.pool.kv_is_swa(i) {
                            &phys_swa
                        } else {
                            &phys
                        }),
                    ),
                    kv_lens: TensorOps::from_host(
                        Dtype::F32,
                        vec![t],
                        &f32b(&((base + 1..=base + t).map(|v| v as f32).collect::<Vec<_>>())),
                    ),
                    block_tables: if self.pool.kv_is_swa(i) {
                        bt_swa.clone()
                    } else {
                        self.pool.bt_leaf_flat()
                    },
                    int8: self.pool.kv_int8_planes(i),
                })
                .collect()
        };
        let gdns_step: Vec<GdnBuffers> = {
            let gdn_caches = self.pool.gdn_caches();
            gdn_caches
                .iter()
                .map(|g| GdnBuffers {
                    conv_q: g.conv_q.clone(),
                    conv_k: g.conv_k.clone(),
                    conv_v: g.conv_v.clone(),
                    rec: g.rec.clone(),
                    slots: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[gdn_slot as f32])),
                })
                .collect()
        };
        let ids_t = TensorOps::from_host(
            Dtype::F32,
            vec![t],
            &block
                .iter()
                .flat_map(|v| (*v as f32).to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        // **VLM m-RoPE delta**(V5):只加到 rope 位置;KV slot/lens/FI ctx
        // 仍是真实 token 位置(与 decode 的 `pos_rope` 同律)。
        let rope_base = usize::try_from(base as i64 + pos_delta).map_err(|_| {
            owl_iface::contract::ModelError::Msg(format!(
                "verify eager: VLM 位置为负(base={base}, delta={pos_delta})"
            ))
        })?;
        let pos_t = TensorOps::from_host(
            Dtype::F32,
            vec![t],
            &f32b(
                &(rope_base..rope_base + t)
                    .map(|v| v as f32)
                    .collect::<Vec<_>>(),
            ),
        );
        let slots_t = TensorOps::from_host(
            Dtype::F32,
            vec![t],
            &f32b(&{
                let page = self.pool.geom.page;
                (base..base + t)
                    .map(|p| {
                        let b = bt_chain[p / page];
                        (b * page as u32 + (p % page) as u32) as f32
                    })
                    .collect::<Vec<_>>()
            }),
        );
        let lens_t = TensorOps::from_host(
            Dtype::F32,
            vec![t],
            &f32b(&((base + 1..=base + t).map(|v| v as f32).collect::<Vec<_>>())),
        );
        let gdn_slot_t = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[gdn_slot as f32]));

        // FI 表四件套(与 prefill_chunk 同款;ctx_total = base + t)
        let i32le = |v: &[i32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let fi_tensors;
        // SWA 环页表叶子(boot 期写死的位型块;滑窗层 prefill 用它替 `indices`)
        let fi_ring;
        let fi = if self.pool.geom.fi_face {
            let page = self.pool.geom.page;
            let ctx_total = base + t;
            let nb = bt_chain.len();
            let k_fi_leaf = self.pool.kv_fi_leaves();
            let face = self.graphs.session.face_mut();
            let q_cu_b = owl_models::interpreters::eval_ops(
                TensorOps::from_host(Dtype::U32, vec![2], &i32le(&[0, t as i32])).step(),
                face,
            )
            .await?;
            let idx_b = owl_models::interpreters::eval_ops(
                TensorOps::from_host(
                    Dtype::U32,
                    vec![nb],
                    &i32le(&bt_chain.iter().map(|&b| b as i32).collect::<Vec<_>>()),
                )
                .step(),
                face,
            )
            .await?;
            let ind_b = owl_models::interpreters::eval_ops(
                TensorOps::from_host(Dtype::U32, vec![2], &i32le(&[0, nb as i32])).step(),
                face,
            )
            .await?;
            let ll_b = owl_models::interpreters::eval_ops(
                TensorOps::from_host(
                    Dtype::U32,
                    vec![1],
                    &i32le(&[(ctx_total - nb * page + page) as i32]),
                )
                .step(),
                face,
            )
            .await?;
            let q_cu = TensorOps::of_block(q_cu_b.id, Dtype::U32, vec![2]);
            let indices = TensorOps::of_block(idx_b.id, Dtype::U32, vec![nb]);
            let indptr = TensorOps::of_block(ind_b.id, Dtype::U32, vec![2]);
            let last_len = TensorOps::of_block(ll_b.id, Dtype::U32, vec![1]);
            let (kcs, vcs): (Vec<TensorOps>, Vec<TensorOps>) = k_fi_leaf
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .unzip();
            fi_tensors = (kcs, vcs, q_cu, indices, indptr, last_len);
            fi_ring = self.pool.fi_ring_leaf();
            Some(FiPrefillCtx {
                kcs: &fi_tensors.0,
                vcs: &fi_tensors.1,
                q_cu: &fi_tensors.2,
                indices: &fi_tensors.3,
                indices_swa: fi_ring.as_ref(),
                indptr: &fi_tensors.4,
                last_len: &fi_tensors.5,
            })
        } else {
            None
        };

        // P1′(2026-10-14):同 prefill_chunk —— cu_seqlens 每轮一次(替代
        // 逐层 from_host 兜底;48 次 8B H2D × ~3.5ms 往返)
        let seq_cu = TensorOps::from_host(Dtype::F32, vec![2], &f32b(&[0.0, t as f32]));
        let mut ctx = owl_models::module::ForwardCtx::model_prefill(
            t,
            &pos_t,
            &kvs_step,
            &self.boot.rope,
            &gdns_step,
            &slots_t,
            &lens_t,
            &gdn_slot_t,
            Some(gdn_slot), // A13:host 槽真值(verify T≤16 不走 chunked 臂;注入即真值)
            base,
            fi,
        );
        ctx.seq_cu = Some(&seq_cu);
        // ── QSA（Qwen4）：verify/extend 的 paged metadata ──
        // 单请求 T 行；逻辑位 = base..base+t（selection 的 tail 只到当前步的
        // 已接受位置 —— 未接受的草稿行由 `kv_lens` 语义挡住，不进 QSA 可见集）。
        // PLE × spec/extend：拒绝 draft 时的 conv 状态回滚还没做（D6）⇒ T>1 拒。
        if self.ple.is_some() && t > 1 {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "PLE + spec/extend（T={t}）需要 conv 状态回滚（D6 未做）；Qwen4 先关 spec"
                ),
            });
        }
        let qsa_step = match (self.pool.qsa_page_cfg(), self.pool.qsa_gmax()) {
            (Some(qcfg), Some(gmax)) => {
                // spec/extend 的 T>1 行含**未接受**草稿：compressed 行与 carry 的
                // 回滚还没做（交接文档 §9.4-5）⇒ 先响亮拒，不赌"反正会被覆盖"。
                if t > 1 {
                    return Err(ModelError::EngineInvariant {
                        what: format!(
                            "QSA + spec/extend（T={t}）需要草稿回滚（D6 未做）；Qwen4 先关 spec"
                        ),
                    });
                }
                // **页表按池宽补**（2026-12-17 首 token 漂移案）：stride 会被内核当
                // 池页上界门用（`phys >= max_pages` 丢 cell）⇒ 链短时合法页被成批丢。
                let bt_pad = crate::sched::pad_bt_to_pool(bt_chain, self.pool.geom.nb)?;
                Some(crate::sched::QsaStep::build(
                    qcfg,
                    &[base + t],
                    &[0, t],
                    &[bt_pad.as_slice()],
                    gmax,
                )?)
            }
            _ => None,
        };
        let qsa_kvs = if qsa_step.is_some() {
            self.pool.qsa_layer_caches()
        } else {
            None
        };
        if let Some(kv) = qsa_kvs.as_deref() {
            ctx.qsa_kvs = Some(kv);
        }
        let qsa_tables = qsa_step.as_ref().map(|q| q.tables());
        if let Some(qt) = qsa_tables.as_ref() {
            ctx.qsa_tables = Some(qt);
        }
        ctx.env = self.env();
        // env 是值语义(相位已定住);先取出再借 face —— 否则 `env()` 的
        // `&self` 与 `face_mut()` 的可变借冲突。
        let env = self.env();
        let gguf = env.gguf; // 臂集与 env 同源(值语义,避开 face_mut 的借用冲突)
        let face = self.graphs.session.face_mut();
        // P1.1:stride = **本 rank 的 logits 宽度**(词表切档 = 半表;用全量会越界)
        let vocab = self.boot.model.logits_vocab();
        // 树一:hidden 根([t, hidden];E5-M2b:extend 同迭代消费 → 根块
        // 存活返回,中间块即焚)。原单树版的 argmax 根与 _arena 均 drop 未
        // free(每轮泄漏 verify 全部中间块 —— M2a 存量雷,本轮修复)。
        let hidden = self.boot.model.last_hidden(&ids_t, &ctx);
        let hd = hidden.shape()[1];
        let (hb, arena1) = owl_models::interpreters::eval_ops_scoped_env(
            hidden.step(),
            face,
            env,
            self.boot.tp.as_ref(),
        )
        .await?;
        // 树二:lm_head + 逐行 argmax(引用树一根块,不重建整模前向)
        let hview = TensorOps::of_block(hb.id, self.pool.geom.dims.dtype, vec![t, hd]);
        let logits = self.boot.model.embed().lm_head_matmul(&hview, &gguf);
        let rows: Vec<TensorOps> = (0..t)
            .map(|r| owl_models::ops::argmax_f32idx(&logits, vocab, r * vocab))
            .collect();
        if t == 0 || t > owl_models::kernel::CONCAT_ROWS_SLOTS {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "verify: 行数 t={t} 超出 Concat 固定槽数 {}",
                    owl_models::kernel::CONCAT_ROWS_SLOTS
                ),
            });
        }
        let refs: Vec<&TensorOps> = rows.iter().collect();
        let mut root = TensorOps::call(owl_models::ops::SemanticKernel::Concat);
        // Concat 核固定 16 槽；槽序只读前 `t` 行。t < 槽数时显式以第 0 行
        // 补齐（固定槽位协议的确定性 pad，不允许靠越界回退隐式发生）。
        for i in 0..owl_models::kernel::CONCAT_ROWS_SLOTS {
            let row = if i < refs.len() { refs[i] } else { refs[0] };
            root = root.arg(row);
        }
        let root = root
            .arg_usize(t)
            .arg_usize(1)
            .arg_usize(1)
            .with_shape(Dtype::F32, vec![t, 1]);
        let (b, arena2) = owl_models::interpreters::eval_ops_scoped_env(
            root.step(),
            face,
            env,
            self.boot.tp.as_ref(),
        )
        .await?;
        let mut buf = vec![0u8; 4 * t];
        face.dtoh(&b, &mut buf).await?;
        // A11:采样接受需要各行**目标分布**(不只 argmax)⇒ 按需物化
        // [t, vocab] 行 logits(f16 → host f32;仅采样档付这份 D2H)
        let row_logits: Option<Vec<f32>> = if want_logits {
            let (lb, arena3) = owl_models::interpreters::eval_ops_scoped_env(
                logits.step(),
                face,
                env,
                self.boot.tp.as_ref(),
            )
            .await?;
            let mut lbuf = vec![0u8; 2 * t * vocab];
            face.dtoh(&lb, &mut lbuf).await?;
            face.free(&[lb.id]).await?;
            face.free(&arena3).await?;
            Some(
                lbuf.chunks_exact(2)
                    .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                    .collect(),
            )
        } else {
            None
        };
        // 显式归还:argmax 根 + 两树中间块(hidden 根 hb 存活,随返回值)
        face.free(&[b.id]).await?;
        face.free(&arena2).await?;
        face.free(&arena1).await?;
        let ids: Vec<u32> = buf
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32)
            .collect();
        Ok((ids, hb, row_logits))
    }

    /// **fold 设备半**(P2.1-c,2026-10-19):快照恢复 + fold 图入队
    /// —— 与 `spec_fold_to` 旧单 rank 体逐字同物;TP 镜像时两 rank 同跑
    /// (fold 写的是**每 rank 自己的 GDN 池**)。
    // 结构性豁免：参数就是 fold_step_dev 的调用面，拆结构体会在热路径多一层装箱。
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn fold_step_dev(
        &mut self,
        gdn_slot: usize,
        rows: usize,
        depth: usize,
        // **批轮栅栏（M2）**：批路径两路共享同一份单 verify 图输出槽（`stage`
        // 交替覆盖），而 fold 图烘死了这块的指针 ⇒ 本路 fold 必须**真正跑完**
        // 才允许下一路 `stage` 覆盖。M2 off（单流）无第二个 stage ⇒ 传 false，
        // 保持零成本（实测：无条件加会让 M2 off 从 108 掉到 17.9 t/s）。
        fence: bool,
        // **M2：ring（= gdn_slot）**；S3 清理后 per-ring fold 已删（参数保留给
        // 调用点表达语义，fold 图本身与 ring 无关：GDN 行是输入）。
        _ring: usize,
        // **M2 批记录直折**（2026-11-27）：Some((W, lo)) = 折「宽 W」批图 `r{i}`
        // 的第 `lo` 行起的一段（turn t = t·rows_per）；None = 折本 ring 单 verify
        // 图的记录（旧路）。批 verify 已证同一核能吃 varlen 段（`cu=[0,8,16]`）
        // ⇒ 段起点非 0 只是同一语义。
        rec: Option<(usize, usize)>,
        // **fold-split**（2026-11-27）：折图已烘「读 spec 状态缓冲、写主池」⇒
        // 本处不再 restore（省 19MiB/槽 D2D 与等拷贝）；只留一次 session face
        // 排干，保证 prep 的 capture 已落定。
        split: bool,
    ) -> Result<()> {
        owl_shared::log_debug!("spec-round", "fold:快照恢复起 rows={rows} slot={gdn_slot}");
        let t_restore = std::time::Instant::now();
        if !split {
            // eager verify / 旧图语义：主池已被就地推进 ⇒ 先恢复 state@pos。
            // **跨 face 栅栏(2026-11-25 定谳)**：恢复在 session face 的 COMPUTE
            // 流上入队，fold 图有自己的 face/流 —— 不排干就回放 ⇒ fold 读到旧态。
            // verify-split 档没有 restore（主池在 verify 后仍是 state@pos）⇒ 免排干。
            let face = self.graphs.session.face_mut();
            self.pool.restore_spec_snap(face, gdn_slot).await?;
            face.sync().await?;
        }
        crate::utils::mrec("spec.fold.restore", t_restore.elapsed());
        crate::utils::mcnt("spec.fold.split", split as u64);
        owl_shared::log_debug!("spec-round", "fold:图入队起 rows={rows}");
        let t_step = std::time::Instant::now();
        // 批轮且直折图在场 ⇒ 直接折批图的记录（stage 已不必搬 384 条记录）
        let direct = rec.is_some_and(|(w, _)| self.graphs.has_fold_batch(w));
        let fg = if let Some((w, _)) = rec.filter(|_| direct) {
            self.graphs
                .fold_batch_mut(depth, w)
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: format!("批记录直折图缺席（width={w}）"),
                })?
        } else {
            self.graphs.fold_mut(depth, rows)?
        };
        // `cu` 必须每回复写:单图按最大 rows 捕获,核按 `cu=[lo, lo+rows]` 截断。
        let lo = rec.filter(|_| direct).map(|(_, lo)| lo).unwrap_or(0) as f32;
        let t_replay = std::time::Instant::now();
        let r = fg
            .step(&[
                ("slots", &[gdn_slot as f32]),
                ("cu", &[lo, lo + rows as f32]),
            ])
            .await;
        crate::utils::mrec("spec.fold.replay", t_replay.elapsed());
        if fence && r.is_ok() {
            let t_fence = std::time::Instant::now();
            fg.face_mut().sync().await?;
            crate::utils::mrec("spec.fold.fence", t_fence.elapsed());
        }
        crate::utils::mrec("spec.fold.step", t_step.elapsed());
        owl_shared::log_debug!("spec-round", "fold:图入队完 rows={rows} ok={}", r.is_ok());
        r
    }

    /// **批 verify 的 FI 表刷新**(M2b,2026-11-27):与 [`Self::verify_dev`] 的 fi 腿
    /// 同律(同一个虚拟算子 + 同一本哑输出缓存),只换图句柄。
    ///
    /// 为什么必须是独立面:批图与单 turn 图是**两张图两本账**,哑输出块按 face 缓存
    /// (`GraphPlan::fi_plan_out`),拿单 turn 图的块去刷批图 = 跨账本块(实测踩过)。
    pub(crate) async fn batch_verify_plan_sync(
        &mut self,
        spec: owl_iface::contract::FiPlanSpec,
        width: usize,
    ) -> Result<()> {
        let vg = self.graphs.spec_batch_verify_mut(width).ok_or_else(|| {
            ModelError::EngineInvariant {
                what: "spec batch verify 图缺席（FI 表刷新无图可刷）".into(),
            }
        })?;
        // 哑输出块**归属本图**（见 `GraphPlan::fi_plan_out`）
        let out = vg.fi_plan_out().await?;
        let face = vg.face_mut();
        crate::engine::launch_fi_plan_sync(face, out, spec).await
    }

    /// **首段 verify 步**（PP；M5-b 步②）：FI 表同步 + 图入队，**零回读**。
    ///
    /// 为什么不复用 [`Self::verify_dev`]：那边无条件读 `tok`（`:1058`），而首段图
    /// 只出口 `h{i}` + `r{i}`（head/接受/候选/logits 在末段，`plan_verify` 的
    /// `StageRole::First` 臂）⇒ 首段拿 `read_output_f32("tok")` 就是响亮错。
    ///
    /// 零同步面：段间 hand-off 的 D2H 与图回放同流序（`decode_dev` → `link.send`
    /// 已由 M2 逐位门证过），故此处不排干。
    pub(crate) async fn verify_dev_first(
        &mut self,
        ins: &[(&str, &[f32])],
        fi: Option<owl_iface::contract::FiPlanSpec>,
        depth: usize,
    ) -> Result<()> {
        let vg = self.graphs.verify_mut(depth)?;
        if let Some(spec) = fi {
            // 哑输出块归属本图（见 `GraphPlan::fi_plan_out`），不跨图借块
            let out = vg.fi_plan_out().await?;
            crate::engine::launch_fi_plan_sync(vg.face_mut(), out, spec).await?;
        }
        vg.step(ins).await?;
        Ok(())
    }

    /// **verify 设备半**(P2.1-c,2026-10-19):FI plan 表同步 + verify 图入队 + 回读
    /// —— 与 [`Self::decode_dev`] 同律(**零同步面**;TP 镜像时两 rank 同跑)。
    ///
    /// `fi` = 本轮的 FI 表规格(每 rank 各自的图都要刷;`None` = 档位/槽不在场);
    /// `want_logits` = 采样档才付那次 dtoh(peer 侧恒 false —— 读数只由主 rank 消费,
    /// 确定性 ⇒ 两 rank 同值)。
    // 结构性豁免(2026-11-02 clippy 清理):派发/契约 ABI:参数表就是调用面,拆结构体会把每个调用点变成二次装箱
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn verify_dev(
        &mut self,
        ins: &[(&str, &[f32])],
        fi: Option<owl_iface::contract::FiPlanSpec>,
        want_logits: bool,
        depth: usize,
        rank: u8,
        want_tokv: bool,
        want_cand: bool,
        // S3 后 verify 图只有 slot0；`_ring` 保留让调用点显式表达"第几路"。
        _ring: usize,
    ) -> Result<(
        Vec<f32>,
        Option<Vec<f32>>,
        Option<Vec<f32>>,
        Option<Vec<f32>>,
        Option<Vec<f32>>,
    )> {
        // 表同步走**族虚拟算子** `flashinfer_fi_plan_sync`(2026-11-01):
        // 哑输出块必须落在**当前 face 的账本**里(verify 与 session 各一本;
        // 图重捕还会换 face ⇒ 哑输出块由**图自己持有**
        // (`GraphPlan::fi_plan_out`，块 id 跨搬动稳定)。
        let vg = self.graphs.verify_mut(depth)?;
        // **图外分相**(2026-10-26;本轮 CUPTI 账钉出 5.1–5.7ms/轮不在图内):
        // fi=FI 表刷新 / launch=装填+入队回执 / tok=等图完成+回读。
        // 按 rank 分 tag(有界 r0/r1)——两 rank 的差 = 跨 rank 启动偏斜的直接证据。
        let t_fi = std::time::Instant::now();
        if let Some(spec) = fi {
            // 哑输出块**归属本图**（见 `GraphPlan::fi_plan_out`）：不能跨图借块
            let out = vg.fi_plan_out().await?;
            crate::engine::launch_fi_plan_sync(vg.face_mut(), out, spec).await?;
        }
        let t_launch = std::time::Instant::now();
        vg.step(ins).await?;
        let t_tok = std::time::Instant::now();
        let tok = vg.read_output_f32("tok").await?;
        let accept = if vg.has_output("accept") {
            Some(vg.read_output_f32("accept").await?)
        } else {
            None
        };
        let t_logits = std::time::Instant::now();
        let logits = if want_logits {
            Some(vg.read_output_f32("logits").await?)
        } else {
            None
        };
        let t_tokv = std::time::Instant::now();
        // 分布式 argmax:每行 2 float(值,索引) ⇒ 64B/rank,替代 4MB 半表 logits。
        let tokv = if want_tokv {
            Some(vg.read_output_f32("tokv").await?)
        } else {
            None
        };
        let t_tokv_after = std::time::Instant::now();
        // 分布式采样候选:每行 32×(val,idx) = 256B/rank(替代 2MB 半表 logits)。
        let cand = if want_cand {
            Some(vg.read_output_f32("cand").await?)
        } else {
            None
        };
        let t_end = std::time::Instant::now();
        mrec(&format!("spec.verify.pre.fi.r{rank}"), t_launch - t_fi);
        mrec(&format!("spec.verify.pre.launch.r{rank}"), t_tok - t_launch);
        mrec(&format!("spec.verify.pre.tok.r{rank}"), t_logits - t_tok);
        // tokv 计时 = 读 64B 的往返;cand 计时 = 读 256B 的往返(logits 各自独立)
        mrec(
            &format!("spec.verify.pre.tokv.r{rank}"),
            t_tokv_after - t_tokv,
        );
        mrec(
            &format!("spec.verify.pre.cand.r{rank}"),
            t_end - t_tokv_after,
        );
        mrec(&format!("spec.verify.pre.all.r{rank}"), t_end - t_fi);
        Ok((tok, tokv, cand, logits, accept))
    }

    /// **decode 设备半**(S4 ⑤-K3):块表重写(跨页)+ FI plan 表同步 + 会话图入队
    /// —— **零同步**(TP 镜像块契约;读数全在采样面)。
    ///
    /// `fi_bake` = `[dispatch] fi_plan_bake` 档(每 rank 各自的图都要同步表);
    /// `ctx_pos` = 本步位置(表必须与**当步真 ctx** 对应)。
    pub(crate) async fn decode_dev(
        &mut self,
        refs: &[(&str, &[f32])],
        bt: Option<&[u32]>,
        fi_bake: Option<usize>,
        ctx_pos: usize,
        sid_for_log: u64,
        prof: bool,
    ) -> Result<()> {
        if let Some(table) = bt {
            // **跨会话页别名取证**(2026-11-26 立案:并发 + 前缀缓存 ⇒ 第二路崩):
            // 两路会话的链尾若落到**同一物理页**,后写者就会互踩。此探针只在本轮
            // 链增长(跨页)时打一行,带会话 id + 尾 4 页 —— 对照两路即见分晓。
            // 门 = `step_profile`(探针零副作用,见 `spec/round.rs` 同名注)。
            if prof {
                let n = table.len();
                let tail: Vec<u32> = table[n.saturating_sub(4)..].to_vec();
                owl_shared::log_info!(
                    "bt-grow",
                    "sid={:#x} len={} tail={:?}",
                    sid_for_log,
                    n,
                    tail
                );
            }
            let face = self.graphs.session.face_mut();
            self.pool.write_bt(face, table).await?;
        }
        // **FI plan 表同步**:图内 FI 核的回放**不经过宿主处理器** ⇒ 表必须由
        // 图外每步显式刷新(否则读到别的写者留下的表 ⇒ 输出 64 个空 token,实测踩过)。
        // 发射口 = 族虚拟算子 `flashinfer_fi_plan_sync`(2026-11-01 收编)。
        if fi_bake.is_some() && self.graphs.session.has_input("fi_q_cu") {
            let spec = self.pool.fi_plan_spec(1, ctx_pos + 1, -1);
            // 哑输出块**归属本图**（session 图；不能跨图借块 —— 见 `fi_plan_out`）
            let out = self.graphs.session.fi_plan_out().await?;
            crate::engine::launch_fi_plan_sync(self.graphs.session.face_mut(), out, spec).await?;
            // **滑窗 class 第二发**:滑窗层的 plan 表由
            // `effective_kv_len = min(window_left + cta_tile_q, kv_len)` 决定,
            // 与全窗表不同;核读各自 class 的 int_ws ⇒ 同一步两发刷新。
            if self.pool.kv_has_swa() && self.pool.swa_window() > 0 {
                let wl = self.pool.swa_window() as i32 - 1;
                let spec = self.pool.fi_plan_spec(1, ctx_pos + 1, wl);
                let out = self.graphs.session.fi_plan_out().await?;
                crate::engine::launch_fi_plan_sync(self.graphs.session.face_mut(), out, spec)
                    .await?;
            }
        }
        self.graphs.session.step(refs).await
    }
}

/// **捕获一张视觉塔 CUDA 图**（`[vision] graph`；2026-12-07）。
///
/// 前置：同 grid 的 eager 求值已跑过一次（`peak` = 影子 slab 的峰值活集），
/// 像素/表字节已备齐。窗内只做 **launch + slab alloc**（输入叶是预先分配的
/// 设备块 ⇒ 零 Htod；塔树里没有任何 host 工作）。
///
/// 失败语义：**窗已脏不许留尸** —— `graph_abort` 收窗，调用方回落 eager
/// 并把该 grid 标记为"不可捕获"（不重试）。图档根块（`out`）在图的 slab 内，
/// 回放期地址恒定。
#[allow(clippy::too_many_arguments)]
async fn capture_tower_graph<D: DeviceClient>(
    dev: &mut crate::engine::RankDev<D>,
    vlm: &std::sync::Arc<owl_models::vlm::Vlm>,
    tables: &owl_models::layers::vision::VisionTables,
    raw: &owl_models::layers::vision::VisionLeafBytes,
    rows: usize,
    hidden: usize,
    metered: usize,
) -> std::result::Result<crate::engine::VlmTowerGraph, ModelError> {
    use owl_models::contract::Dtype;
    use owl_models::TensorOps;
    let dtype = Dtype::F16;
    // **plain 归约**（窗内无 free）⇒ slab = 分配总和 + 2MiB 余量
    let hint = metered.saturating_add(2 << 20);
    if hint > (256 << 20) {
        return Err(ModelError::Msg(format!(
            "slab 定尺 {} MiB > 256 MiB 上限（大网格不捕获）",
            hint >> 20
        )));
    }
    let elems = |shape: &[usize]| shape.iter().product::<usize>();
    // env/tp 先取值（face 会可变借 dev.graphs）
    let env = dev.env();
    let tower_tp = if vlm.tower().tp_world() > 1 {
        dev.boot.tp.as_ref()
    } else {
        None
    };
    let of = |b: &owl_iface::contract::Bytes, dt: Dtype, shape: &[usize]| -> TensorOps {
        TensorOps::of_block(b.id, dt, shape.to_vec())
    };
    let (px, idx, wts, cos, sin, pos, cu) = {
        let face = dev.graphs.session.face_mut();
        // **System/Graph 归属**（GraphPlan 同款）：叶与图内块不归 turn，
        // turn 收尾不会碰它们（否则被当成 turn 块回收 → 幽灵归还）。
        let _scope = face.scoped_ctx(
            owl_iface::handle::Owner::System,
            owl_iface::handle::AssetClass::Graph,
        );
        let px = face
            .alloc_uninit(dtype, elems(&raw.px_shape), "vlm.g.px")
            .await?;
        let idx = face
            .alloc_uninit(Dtype::F32, elems(&raw.idx_shape), "vlm.g.idx")
            .await?;
        let wts = face
            .alloc_uninit(Dtype::F32, elems(&raw.wts_shape), "vlm.g.wts")
            .await?;
        let cos = face
            .alloc_uninit(dtype, elems(&raw.cos_shape), "vlm.g.cos")
            .await?;
        let sin = face
            .alloc_uninit(dtype, elems(&raw.sin_shape), "vlm.g.sin")
            .await?;
        let pos = face
            .alloc_uninit(Dtype::F32, elems(&raw.pos_shape), "vlm.g.pos")
            .await?;
        let cu = face
            .alloc_uninit(Dtype::F32, elems(&raw.cu_shape), "vlm.g.cu")
            .await?;
        // 表是 grid 常量：一次上传，回放期不再动；px 每图重填。
        face.htod_batch(&[
            (&idx, 0, &raw.idx),
            (&wts, 0, &raw.wts),
            (&cos, 0, &raw.cos),
            (&sin, 0, &raw.sin),
            (&pos, 0, &raw.pos),
            (&cu, 0, &raw.cu),
            (&px, 0, &raw.px),
        ])
        .await?;
        (px, idx, wts, cos, sin, pos, cu)
    };
    let tb = tables.inputs_from_ops(
        of(&px, dtype, &raw.px_shape),
        of(&idx, Dtype::F32, &raw.idx_shape),
        of(&wts, Dtype::F32, &raw.wts_shape),
        of(&cos, dtype, &raw.cos_shape),
        of(&sin, dtype, &raw.sin_shape),
        of(&pos, Dtype::F32, &raw.pos_shape),
        of(&cu, Dtype::F32, &raw.cu_shape),
    );
    let m = vlm.tower_forward(&tb);
    if m.shape() != [rows, hidden] {
        return Err(ModelError::Msg(format!(
            "graph 捕获前形状门: {:?} ≠ [{rows},{hidden}]",
            m.shape()
        )));
    }
    owl_shared::slab_hint::set_hint(hint);
    let face = dev.graphs.session.face_mut();
    let _scope = face.scoped_ctx(
        owl_iface::handle::Owner::System,
        owl_iface::handle::AssetClass::Graph,
    );
    if let Err(e) = face.graph_begin().await {
        owl_shared::slab_hint::clear_hint();
        return Err(e);
    }
    // plain 归约：窗内**不 free**（carved 块不可归还；scoped 归约会打账本）
    let eval = owl_models::interpreters::eval_ops_env(&m, face, env, tower_tp).await;
    let out = match eval {
        Ok(v) => v,
        Err(e) => {
            if let Err(ae) = face.graph_abort().await {
                owl_shared::log_warn!("executor", "graph_abort 失败（原错误仍上抛）: {ae}");
            }
            owl_shared::slab_hint::clear_hint();
            return Err(e);
        }
    };
    let gid = match face.graph_end().await {
        Ok(g) => g,
        Err(e) => {
            if let Err(ae) = face.graph_abort().await {
                owl_shared::log_warn!("executor", "graph_abort 失败（原错误仍上抛）: {ae}");
            }
            owl_shared::slab_hint::clear_hint();
            return Err(e);
        }
    };
    owl_shared::slab_hint::clear_hint();
    if out.len != rows * hidden {
        return Err(ModelError::Msg(format!(
            "graph 捕获根块 {} 元素 ≠ rows·hidden = {}",
            out.len,
            rows * hidden
        )));
    }
    Ok(crate::engine::VlmTowerGraph {
        graph: gid,
        px,
        out,
    })
}

#[cfg(test)]
mod first_generation_boundary_tests {
    use super::first_generation_boundary;

    #[test]
    fn first_generation_boundary_only_first_page_after_prompt() {
        assert!(!first_generation_boundary(128, 128, 32));
        assert!(first_generation_boundary(129, 128, 32));
        assert!(first_generation_boundary(160, 128, 32));
        assert!(!first_generation_boundary(192, 128, 32));
        assert!(!first_generation_boundary(32, 0, 0));
    }
}
