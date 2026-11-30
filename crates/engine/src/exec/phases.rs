//! 调度三相位执行(begin/prefill/decode)+ 采样收口 + GDN 画像
use super::prefill_chunk::ChunkHost;
use super::*;
use owl_iface::contract::{ModelError, Shape};
use owl_models::module::Module; // 合批 eager:整模 `forward`
use owl_models::ops::PlanNode; // ⚙ diag:池叶 → 块 id(写者足迹取证)

/// **GDN 快照节奏**(2026-10-20):prefill 每 N 个 chunk 留一个**锚点**快照
/// (末边界另保)。链推进 / 增量登记 / 索引采集**每边界照走**;只有
/// "拍快照 + 槽满 DtoH 下沉(159 MB ≈ 31 ms)"按节奏做。
///
/// 为什么是 4:分叉前缀的复用面按 `4 × chunk` 对齐(1024 档 = 4096 tok,
/// 与 agent 会话压缩/编辑的粒度同量级);冷长 prefill 的快照开销降 4×,
/// 而 append 场景所需的**末边界快照**永远在。
const SNAP_EVERY: usize = 4;

/// **生成段第一个页边界** = 下一轮 follow-up 的尾快照。
///
/// 生成段的页边界默认是 `Transient`（逐出即丢）：链一往前它就失去价值。
/// 但 prompt 结束后的**第一个**页边界不同 —— 下一轮同一会话的 prompt
/// 必然从它之后继续；如果它被逐出，`reuse_face` 只能退到上一个 Durable
/// 锚点（128k 实测退 4.6k token，TTFT 0.2s → 6.3s）。
/// 因此这一张升为 `Durable + Tail`，只此一张，不是逐页保留。
pub(crate) fn first_generation_boundary(fed: usize, prompt_len: usize, page: usize) -> bool {
    fed > prompt_len && fed <= prompt_len.saturating_add(page)
}

/// **单 rank VLM 备料**(V2/V3;2026-10-26 逐图塔输出缓存)。
///
/// 视觉塔输出只依赖「像素 + grid + 塔权重」,与文本 position 无关 ⇒
/// 按图片内容指纹缓存 `merged [N,D]`,跨 turn 复用。命中时不再跑塔;
/// 未命中只对本 turn **新增/变化**的图跑塔。最后把逐图块组合成本 turn
/// 连续的 `[N,D]`(组合块归 turn,缓存块只作输入,故 LRU 可安全出清)。
async fn prepare_vlm_rank<D: DeviceClient>(
    dev: &mut crate::engine::RankDev<D>,
    cache: &mut crate::vlm::VlmMergedCache,
    ids: &[u32],
    images: &[crate::turn::TurnImage],
    positions: &[[i32; 3]],
    cached_start: usize,
    dbg: bool,
) -> Result<crate::vlm::VlmPrepared> {
    let t_total = std::time::Instant::now();
    let vlm = dev
        .boot
        .vlm
        .clone()
        .ok_or_else(|| ModelError::Msg("prefill: 图像输入但本 rank 无视觉塔".into()))?;
    let grids: Vec<owl_models::layers::vision::GridThw> =
        images.iter().map(|i| i.image.grid).collect();
    // `inputs_with_positions` 只依赖 ids/grids/positions，与塔权重无关；
    // 放到阻塞线程与塔的 GPU 求值重叠。70k 时这份 host 表 ~14ms，旧实现
    // 串行在塔前，白占 TTFT。
    let host_handle = {
        let vlm_host = vlm.clone();
        let ids_host = ids.to_vec();
        let grids_host = grids.clone();
        let positions_host = positions.to_vec();
        tokio::task::spawn_blocking(move || {
            let t = std::time::Instant::now();
            let r = vlm_host.inputs_with_positions(
                &ids_host,
                &grids_host,
                &[],
                owl_models::contract::Dtype::F16,
                &positions_host,
            );
            (r, t.elapsed())
        })
    };
    // 逐图取缓存 / 只对未命中图跑塔。缓存键 = 像素内容 + grid;同图重复出现
    // 在第二轮循环里会自然命中刚插入的条目。
    let merge = vlm.cfg().vision.merge;
    let hidden = vlm.hidden();
    // **只拼新图**（2026-11-26）：prefix 已覆盖的图片不再每轮 scatter。
    // 组合张量仍保持全图总行数（`vlm_idx` 的绝对行号不变），但已缓存的
    // 图段留零、不发射；只有跨过 `cached_start` 的图段需要重拼。
    let image_runs = {
        let tok = vlm.cfg().image_token;
        let mut runs: Vec<(usize, usize)> = Vec::new();
        let mut i = 0usize;
        while i < ids.len() {
            if ids[i] != tok {
                i += 1;
                continue;
            }
            let st = i;
            while i < ids.len() && ids[i] == tok {
                i += 1;
            }
            runs.push((st, i));
        }
        runs
    };
    // 本 turn 真正需要注入的**行区间**（不是整张图）：prefix 命中面只覆盖
    // 图像尾部若干 token 时，旧实现仍把整张图拼进 merged（70k 实测两张图
    // 1704 行 → zeros+scatter 120ms）。这里按 `[cached_start, prompt_end)`
    // 与图像 run 的交集截取；未命中的图整张跳过。
    let mut needed: Vec<Option<(usize, usize)>> = vec![None; images.len()];
    if image_runs.len() == images.len() {
        for (i, (st, end)) in image_runs.iter().enumerate() {
            let lo = (*st).max(cached_start);
            let hi = (*end).min(ids.len());
            needed[i] = Some(if lo < hi { (lo - *st, hi - lo) } else { (0, 0) });
        }
    }
    let mut leaves: Vec<(
        owl_models::TensorOps,
        owl_iface::contract::Bytes,
        usize,
        usize,
        usize,
    )> = Vec::with_capacity(images.len());
    let mut tower_ms = 0f32;
    let (hit0, miss0) = (cache.hits, cache.misses);
    for img in images {
        let rows = crate::vlm::merged_rows(img.image.grid, merge)?;
        let key = crate::vlm::VlmImageKey::of(&img.image);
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
            let tb = vlm.tower_inputs(
                &[img.image.grid],
                &img.image.pixel_values,
                owl_models::contract::Dtype::F16,
            )?;
            let m = vlm.tower_forward(&tb);
            let want = [rows, hidden];
            if m.shape() != want {
                return Err(ModelError::Msg(format!(
                    "VLM 塔输出形状 {:?} ≠ {want:?}(单图 grid={:?})",
                    m.shape(),
                    img.image.grid
                )));
            }
            let dtype = m.dtype();
            let shape = m.shape().to_vec();
            let (b, arena) = {
                // 缓存块归 `Owner::Cache`,不随 turn 回收;塔中间块立即归还。
                let env = dev.env();
                let face = dev.graphs.session.face_mut();
                let _scope = face.scoped_ctx(
                    owl_iface::handle::Owner::Cache,
                    owl_iface::handle::AssetClass::Unclassified,
                );
                owl_models::interpreters::eval_ops_scoped_env(
                    m.step(),
                    face,
                    env,
                    dev.boot.tp.as_ref(),
                )
                .await?
            };
            // 中间块只服务本次塔求值;根块进缓存。free 在作用域外也正确:
            // owner 只影响分配记账,归还按块 id 结算。
            dev.graphs.session.face_mut().free(&arena).await?;
            tower_ms += t_tower.elapsed().as_secs_f32() * 1e3;
            let leaf = owl_models::TensorOps::of_block(b.id, dtype, shape);
            let block = b.clone();
            if let Some(old) = cache.insert(key, rows, b, leaf.clone()) {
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
        let c = crate::vlm::combine_merged(&combine_input, hidden)?;
        let map = if compact_off == total_rows {
            None
        } else {
            Some(row_map)
        };
        (Some(c), None, map)
    };
    // 组合求值已完成 ⇒ 缓存块不再被本 turn 引用,可以安全 LRU 出清。
    let evicted = cache.evict_to_cap();
    if !evicted.is_empty() {
        owl_shared::metrics::with_metrics_store(|m| {
            m.counter_add("vlm.cache.evict", evicted.len() as u64, file!(), line!());
        });
        dev.graphs.session.face_mut().free(&evicted).await?;
    }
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
    Ok(crate::vlm::VlmPrepared {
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
async fn broadcast_vlm_from_peer<D: DeviceClient>(
    dev: &mut crate::engine::RankDev<D>,
    peer: &mut crate::engine::RankDev<D>,
    peer_prep: &crate::vlm::VlmPrepared,
) -> Result<crate::vlm::VlmPrepared> {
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
            .htod(dtype, &Shape::from(shape.clone()), &host, "vlm.merged.peer")
            .await?;
        let dst_leaf = owl_models::TensorOps::of_block(dst.id, dtype, shape);
        Some((dst, Vec::new(), dst_leaf))
    } else {
        None
    };
    Ok(crate::vlm::VlmPrepared {
        ins,
        merged,
        merged_row_map: peer_prep.merged_row_map.clone(),
    })
}

/// **decode 单步的设备输入束**（S6j）：图上各输入槽的当步值。
///
/// 为什么成对象：槽值是**逐槽条件装填**的（xqa / fi / sel 三族各看
/// "图里有没有这个槽"），旧形把 50 行摊在 `execute_decode` 中段，任何
/// 新面（比如下一个 XQA 槽）都要在那个 400 行函数里找位置。现在：
/// 装填归 `decode_step_inputs`，执行函数只拿 `refs()` 去入队。
pub(crate) struct DecodeStepInputs {
    slots: Vec<(&'static str, Vec<f32>)>,
}

impl DecodeStepInputs {
    /// 入队引用面（`graph.step` 吃 `&[(&str, &[f32])]`）。
    pub(crate) fn refs(&self) -> Vec<(&str, &[f32])> {
        self.slots.iter().map(|(n, v)| (*n, v.as_slice())).collect()
    }
}

impl<D: DeviceClient> crate::running::RunningEngine<D> {
    /// turn 启动执行(设备侧照办):GDN 格重置 / 边界快照恢复 + 持久
    /// 块表重写(write_bt;图烘焙 bt 指针,内容重写指针稳定图不重捕)
    pub(crate) async fn execute_begin(&mut self, mut b: BeginPlan) -> Result<()> {
        // schedule 里出账的死文件必须在任何盘上重挂/回灌之前删掉
        // （同名路径可能马上被复用；旧文件残留还会让盘账/物理对不上）。
        self.disk.flush().await;
        // **上一 turn 的池缓存**(§23.9):turn 收尾之后才 free 的大额临时块
        // (`RELEASE_THRESHOLD=∞` 下不主动清就永远占着)在新 turn 起点一并回收。
        // 放在 begin 之前:此时设备已空闲,连同步一起做代价最小(ms 级)。
        let _ = self.trim_pools().await;
        // 性能面:本轮 epoch 起点(/debug/perf?epoch=1 = 只看本轮;不 reset,
        // 历史样本仍可全量查询 —— perf-framework.md §三)
        owl_shared::metrics::mark_epoch();
        // **删后旧身份的盘层快照收尾**(重挂 / 丢弃):必须在**任何快照恢复之前**
        // —— 新链的恢复键可能落在盘层,回灌按新键查文件。
        if let Some(ex) = b.image_exec.as_ref() {
            if !ex.snap_disk.is_empty() {
                self.execute_snap_disk_ops(&ex.snap_disk).await?;
            }
        }
        // **诊断(probes.debug)**:本轮恢复点(键/层/归属/深度)与是否重置 GDN ——
        // 多图 × 删除 × 前缀复用尾查的位置帧证据(2026-10-24)。
        if self.boot.probes.debug {
            match b.restore_key {
                Some(k) => owl_shared::log_info!(
                    "vlm-dbg",
                    "restore key={:?} tier={:?} owner={:?} reset_gdn={}",
                    k,
                    self.bank.state_locate(k),
                    self.bank.snap_session_info(k),
                    b.reset_gdn
                ),
                None => owl_shared::log_info!(
                    "vlm-dbg",
                    "restore 无键(reset_gdn={};prefix 命中 {} tok?)",
                    b.reset_gdn,
                    b.pending_loads.len()
                ),
            }
        }
        // 快照就位(host 侧:store 层账 + 必要时一条 swap 回灌)——
        // **必须在设备半之前**:两 rank 的快照恢复都要用就位后的槽。
        let restore_slot = if !b.reset_gdn {
            match b.restore_key {
                Some(key) => Some(self.snap_ensure_resident(key).await?),
                None => None,
            }
        } else {
            None
        };
        // **S3-3b:待回灌块**(内容在宿主层)在段边界搬到设备,并把新槽写回块表 ——
        // 必须在 `write_bt` 之前(否则写进设备的是占位坏槽)。
        // 搬运/腾槽/账目全在 `StoreHook::Acquire(Load)` 内；这里只交请求。
        if !b.pending_loads.is_empty() {
            let pending_loads = std::mem::take(&mut b.pending_loads);
            let turn = self.turns.active()?.id;
            let outcome = self
                .store_hook(crate::store_hook::StoreHook::load(
                    b.session_id,
                    turn,
                    pending_loads,
                ))
                .await?;
            owl_shared::log_debug!(
                "store",
                "段边界回灌 {} 块(session={};宿主→设备;一条命令;腾槽 {:?})",
                outcome.loaded_blocks,
                b.session_id,
                outcome.applied
            );
        }
        // **leave-gap 旧链尾引用释放**：必须在宿主回灌完成之后 —— 先 drop
        // 会把待回灌的宿主内容一并 evict。这里只 decref 缓存身份，槽真正
        // free 仍由 store/调度器决定。
        if let Some(ex) = b.image_exec.as_ref() {
            let mut released = 0usize;
            for h in &ex.release_chains {
                if self.bank.drop_chain(*h)? {
                    released += 1;
                }
            }
            if released > 0 {
                owl_shared::log_debug!(
                    "img-evict",
                    "旧链尾引用释放 {released} 块(session={};宿主回灌已先完成)",
                    b.session_id
                );
            }
        }
        // **懒回灌（W3）**：起点视图必须在**第一个 chunk 之前**立 ——
        // 命中面只回灌了 sink + recent 窗,其余是占位符;`past_view_of` 在无视图时
        // 会退 dense 链（有洞则读错页）。这里放在回灌**之后**（sink/recent 已在设备）、
        // `begin_dev` 之前（后者只写设备块表,与视图无关）。
        if let Some(seed) = b.lazy_view.clone() {
            let _seeded = self.seed_turn_start_view(b.session_id, seed)?;
        }
        let table = self.bank.session(b.session_id)?.block_table.clone();
        // 设备半(两 rank **并发**推进):GDN 重置/快照恢复 + 持久块表重写
        // (并发理由同 prefill:单边先行 ⇒ 对端 AR 撞 5s 自旋)
        let (reset_gdn, restore_key, gdn_slot) = (b.reset_gdn, b.restore_key, b.gdn_slot);
        // **懒回灌( W3)**：带洞的块表不能写进设备持久块表。能跳过的前提是
        // 本档没有任何"直读持久块表"的臂(`select_partial` ⇒ 配置层已强制
        // `decode_arm = v2`;verify 走 FI/ v2 视图表)。否则响亮拒 —— 绝不
        // 写出"看似稠密"的错页。
        let write_bt = match table
            .iter()
            .position(|x| owl_store::is_host_placeholder(*x))
        {
            None => true,
            Some(i) => {
                let k = &self.boot.cfg.knobs;
                let view_only = matches!(k.env.attn.decode_arm, owl_shared::config::DecodeArm::V2)
                    && matches!(
                        k.env.attn.verify_arm,
                        owl_shared::config::VerifyArm::V2 | owl_shared::config::VerifyArm::Fi
                    );
                if !view_only {
                    return Err(ModelError::EngineInvariant {
                        what: format!(
                            "begin:块表第 {i} 项是宿主占位符,但本档存在直读持久块表的臂 \
                             (decode={:?} / verify={:?}) ⇒ 拒绝写出错页",
                            k.env.attn.decode_arm, k.env.attn.verify_arm
                        ),
                    });
                }
                owl_shared::counter_inc!("kvmem.lazy_prefix.bt_skipped");
                owl_shared::log_info!(
                    "kvmem",
                    "begin:块表含洞(首洞下标 {i} / 共 {} 项) ⇒ 跳过持久块表重写 \
                     (decode=v2 + verify 视图表;洞只由视图页表表达)",
                    table.len()
                );
                false
            }
        };
        // **草稿 ring 的沿用/清零判定**（§10.18，纯 host）：
        // 沿用 = ring 里 `[lo, cached)` 那段 token 与本轮 prompt 同一区间**逐 token
        // 相等**（上一轮收尾时留下的标签），且该行期间没被别的 turn 写过。
        // 判完把本 turn 的覆盖上界初始化成「沿用了多远」，否则从 0 起算。
        let (cached_start, text_prompt, cached_text) = {
            let a = self.turns.active()?;
            let cached_text = a
                .draft_text_prefix
                .get(a.cached_start)
                .copied()
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: format!(
                        "begin: draft_text_prefix 缺 cached_start={}（prefix 长 {}）",
                        a.cached_start,
                        a.draft_text_prefix.len()
                    ),
                })?;
            if a.draft_text_ids.len() != a.prompt_ids.len() {
                owl_shared::log_info!(
                    "spec-diag",
                    "草稿文本影子:prompt={} text={} 剔除={}(图片/pad/vision 边界)",
                    a.prompt_ids.len(),
                    a.draft_text_ids.len(),
                    a.prompt_ids.len() - a.draft_text_ids.len()
                );
            }
            (a.cached_start, a.draft_text_ids.as_slice(), cached_text)
        };
        let reuse = if reset_gdn {
            // 冷 turn：只要写权（顺手作废这一行上的旧标签）
            self.draft_ring.claim_cold(gdn_slot);
            None
        } else {
            self.draft_ring.claim(
                gdn_slot,
                text_prompt,
                cached_text,
                self.boot.probes.step_profile,
            )
        };
        let keep_draft_ring = reuse.is_some();
        // 覆盖区间每 turn **无条件重置**（沿用 ⇒ 从沿用区间起算；清零 ⇒ 空集，
        // 第一个写会把 `lo` 定在自己起点）
        let (lo0, up0) = reuse.unwrap_or((usize::MAX, 0));
        self.dev.draft_ring_lo = lo0;
        self.dev.draft_ring_upto = up0;
        if let Some(p) = self.peer.as_mut() {
            p.draft_ring_lo = lo0;
            p.draft_ring_upto = up0;
        }
        if self.boot.probes.step_profile {
            match reuse {
                Some((lo, upto)) => owl_shared::log_info!(
                    "spec-diag",
                    "草稿 ring 沿用:slot={gdn_slot} cached={cached_start}/text={cached_text} 覆盖=[{lo},{upto})"
                ),
                None if !reset_gdn => owl_shared::log_info!(
                    "spec-diag",
                    "草稿 ring 清零:slot={gdn_slot} cached={cached_start}/text={cached_text}(无同源标签)"
                ),
                None => {}
            }
        }
        {
            let (dev, peer) = (&mut self.dev, self.peer.as_mut());
            crate::exec::mirror2!(dev, peer,
                d => d.begin_dev(reset_gdn, restore_key, restore_slot, gdn_slot, &table, write_bt, keep_draft_ring),
                p => p.begin_dev(reset_gdn, restore_key, restore_slot, gdn_slot, &table, write_bt, keep_draft_ring))?;
        }
        // `begin_dev` 刚把共享持久块表改成**本 turn** 的链；记下归属，
        // 让 W1 decode 在换 turn 时知道要重写（并发档 prefill+decode 交织）。
        let begin_turn = self.turns.active()?.id;
        self.bt_owner = write_bt.then_some(begin_turn);
        Ok(())
    }

    /// **prefill 收割半(主 rank)**:读 token + 记账 + seed 落地(host 写只在主 rank)
    async fn harvest_prefill(
        &mut self,
        tail: Option<crate::exec::prefill_chunk::PrefillTail>,
        boot_seq: u64,
    ) -> Result<Option<u32>> {
        let Some(t) = tail else { return Ok(None) };
        let h = self.dev.prefill_harvest(t, true).await?;
        // P1.1:词表切档的设备 token 只是**半表局部** argmax ⇒ 用发布进会话图槽的
        // 末行半表(两 rank)拼接出全表,host argmax 重算。
        // 未切档 = 设备 token 原值(逐字节等价)。
        let token = if self.head_split_active() {
            let logits = self.read_full_logits("logits").await?;
            logits
                .iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |a, (i, &v)| {
                    if v > a.1 {
                        (i, v)
                    } else {
                        a
                    }
                })
                .0 as u32
        } else {
            h.token
        };
        mfact(boot_seq, "pf.last", token as u64);
        mfact(boot_seq, "pf.eos", self.boot.tok.is_eos(token) as u64);
        if let Some(hb) = h.seed_hidden {
            self.tspec()?.spec_seed_hidden = Some(hb);
        }
        Ok(Some(token))
    }

    /// prefill chunk 执行(设备侧;块已在决策面切好)
    pub(crate) async fn execute_prefill(
        &mut self,
        chunk_ids: Vec<u32>,
        base: usize,
        is_last: bool,
    ) -> Result<TurnEvent> {
        let t_slice = std::time::Instant::now();
        let (turn_id, sid) = {
            let act = self.turns.active()?;
            (act.id, act.session_id)
        };
        // **段边界提前释放(2026-10-20;客户端咽喉 + 提前收回)**:
        // 上一 chunk 的 `Turn(t)` 残块(arena 没盖住的,27B TP 实测 ≈94 MB/chunk,
        // 且只在 peer)在**本 chunk 分配之前**结清 —— 不留到 turn 收尾,
        // 否则长 prefill 会把 12 GB 余量一路吃穿(`vram-hard-budget`)。
        // `base == 0` 不动(turn 起点还有长命块要活过整轮)。
        if base > 0 {
            let (n, bytes) = self.drain_turn_stale(turn_id, "prefill_boundary").await?;
            if n > 0 {
                owl_shared::log_debug!(
                    "store",
                    "段边界提前释放:turn {turn_id} base={base} {n} 块 / {} KiB(上一 chunk 残块)",
                    bytes / 1024
                );
            }
        }
        // ── **VLM 首块备料**(2026-10-20 视觉接线 V2)──
        // 塔只在 prefill 首步跑;`Vlm::prepare` 建 host 表 + 塔图根,这里
        // **eval 成 turn 域设备叶**(merged),之后每个 chunk 只切表/注入。
        let need_vlm = {
            let act = self.turns.active()?;
            act.vlm.is_none() && !act.images.is_empty()
        };
        let t_vlm = std::time::Instant::now();
        if need_vlm {
            let (ids, images, positions, cached_start) = {
                let act = self.turns.active()?;
                (
                    act.prompt_ids.clone(),
                    act.images.clone(),
                    act.positions.clone(),
                    act.cached_start,
                )
            };
            // **TP2:两 rank 各备一份**(host 表同源;merged 各 rank 设备块)。
            // 缓存同样每 rank 一份:塔无 AR,但块 id/设备面各归各的。
            //
            // **2026-11-26 并发**：旧实现 rank0 await 完再 rank1，VLM
            // tower+combine 在 70k 带图 append 上实测 ~539ms；两 rank 的塔
            // 无数据依赖（各自缓存/设备块），必须 join2 重叠。prefill 的
            // `join2` 已是并发形态，VLM 这一半是漏网。
            let dbg = self.boot.probes.debug;
            let (dev, peer) = (&mut self.dev, self.peer.as_mut());
            let [cache0, cache1] = &mut self.vlm_cache;
            let (prep0, prep1) = match peer {
                None => (
                    prepare_vlm_rank(dev, cache0, &ids, &images, &positions, cached_start, dbg)
                        .await?,
                    None,
                ),
                Some(p) => {
                    // **peer 权威塔**：rank1 tower 实测更快（83 vs 192ms），
                    // 且 rank0 是关键路径。peer 备料后 D2H→H2D 广播 merged；
                    // rank0 不再跑塔/不再维护图像缓存。
                    let peer_prep =
                        prepare_vlm_rank(p, cache1, &ids, &images, &positions, cached_start, dbg)
                            .await?;
                    let dev_prep = broadcast_vlm_from_peer(dev, p, &peer_prep).await?;
                    (dev_prep, Some(peer_prep))
                }
            };
            let act = self.turns.active_mut()?;
            act.vlm = Some(prep0);
            act.vlm_peer = prep1;
        }
        // **VLM 备料分相**(2026-10-31 长上下文立案;2026-11-26 改为每 turn):
        // 塔有内容缓存，但 `inputs_with_positions` / merged 拼接仍是
        // O(prompt) 工作，且随图片窗口每轮重做。旧门 `base==0` 只在冷
        // prefill 记账，热追加 turn 的 VLM 成本完全不可见 ⇒ 现在只要本轮
        // 真的备过 VLM 就记一条（无图 turn 的 elapsed≈0，不污染样本）。
        if need_vlm {
            mrec("pf.vlm", t_vlm.elapsed());
        }
        // 调试门:prefill 块粒度(见 owl_shared::stepgate;`--step-gate` 控制)
        owl_shared::step_gate!("engine.prefill").await;
        // **锁①后半:块表按 chunk 增量长**(只在虚拟化档;2026-10-19)。
        //
        // 原行为:turn 起点一次性把块表按**整个 prompt** 长到位
        // (`scheduler.rs` 的 `ensure_for_len(prompt_len)`)—— 池 ≥ ctx 时从不暴露,
        // 但池 < ctx 时那一步就要一次性拿到几千页的槽 ⇒ **必 `Exhausted`**。
        // 虚拟化档改成"**用到哪长到哪**":本 chunk 要写的 `[base, base+t)` 落在
        // 哪几页就把表长到那几页,每步只增量 `chunk/page` 页;
        // 腾位由召回点的驻留调和(A/B 两轴)负责 —— 也正是超卖成立的方式。
        //
        // 幂等(`ensure_for_len` 只增不减)⇒ 非虚拟化档也调不坏(但为不改旧行为,
        // 只在本档执行)。
        if self.boot.cfg.knobs.kvmem_virtualization {
            let need = base + chunk_ids.len();
            // **槽预留前按需收口**(2026-10-27):在飞的下沉块票还占着设备槽,
            // `ensure_for_len` 拿不到足够的槽就会响亮失败。只要池里的自由槽
            // 够本 chunk 用,就把收口留到 **enqueue 之后**(GPU 已开算 —— 真正的
            // 重叠);不够才在这里等。不用一刀切同步:实测 64k 只触发 1~2 次。
            if self.pending_out.is_some() {
                let page = self.dev.pool.geom.page.max(1);
                let grow = chunk_ids.len().div_ceil(page).max(1);
                if self.bank.leg_stats().slots_free < grow {
                    owl_shared::counter_inc!("select.rec.drain_for_slots");
                    self.drain_pending_out().await?;
                }
            }
            let grant = self.grant_of_session(sid)?;
            // **P0-4**：消费本 turn 的准入 Grant（sessions+rel 的复合口在 Store）。
            self.bank.ensure_for_len(sid, grant, need)?;
        }
        // ── 主机侧事实(唯一取值点;两 rank 共用)────────────────────────
        let (bt_chain, gdn_slot) = {
            let act = self.turns.active()?;
            let s = self.bank.session(act.session_id)?;
            (s.block_table.clone(), act.gdn_slot)
        };
        // **KVMem 最终 query replay**:末 chunk 前拍 GDN 快照。最终召回
        // 之后要回到这里，用新视图重跑本 chunk，否则末 token 的 hidden
        // 仍是旧视图算出的（选中块进不了当前 query）。
        let replay_armed = is_last && base > 0 && self.boot.cfg.knobs.query_replay;
        if replay_armed {
            let (pool, graphs) = (&mut self.dev.pool, &mut self.dev.graphs);
            pool.capture_replay_snap(graphs.session.face_mut(), gdn_slot)
                .await?;
        }
        // 部分驻留档的"过去"子集页链(host 面算好;两 rank 同值)
        let past_view = self.past_view_of(base, chunk_ids.len())?;
        let (vlm0, vlm1) = {
            let act = self.turns.active()?;
            (act.vlm.as_ref(), act.vlm_peer.as_ref())
        };
        let positions = self.turns.active()?.positions.clone();
        // **DFlash2 文本影子**：本 chunk 只把文本 run 的 taps 编进草稿 ring。
        let (draft_runs, draft_compact) = {
            let act = self.turns.active()?;
            (
                crate::exec::draft_text::runs(&act.draft_text_prefix, base, chunk_ids.len())?,
                act.draft_text_ids.len() != act.prompt_ids.len(),
            )
        };
        // **廉价边界省 Q**：只有完整召回/诊断边界才需要 query 面。
        // 与 `coverage_analyze` 同一份调度算式（末边界预测 + recall_every）——
        // 不能在两处各写一个数。
        let q_needed = if self.boot.cfg.knobs.select_decode || self.boot.cfg.knobs.coverage_probe {
            let new_fed = base + chunk_ids.len();
            // **本步执行 turn**（`executing`）—— 多活跃时不能取 `active.first()`：
            // 轮转选中的可能是 #2，用别家 prompt 长度/快照点会切错块。
            let (prompt_len, msg_snaps, evict_snaps) = {
                let act = self.turns.active()?;
                (
                    act.prompt_ids.len(),
                    act.msg_snaps.clone(),
                    act.evict_snaps.clone(),
                )
            };
            let next_end = Self::prefill_step_chunk_msg(
                new_fed,
                prompt_len,
                self.boot.cfg.prefill_chunk,
                crate::engine::PREFILL_TAIL_MERGE,
                Self::prefill_align_page(self.boot.cfg.knobs.prefix_cache, self.dev.pool.geom.page),
                msg_snaps.as_slice(),
                evict_snaps.as_slice(),
                crate::engine::SNAP_MSG_MIN_SPAN,
            )
            .map(|n| new_fed + n)
            .unwrap_or(new_fed);
            let last_boundary =
                next_end == new_fed || !next_end.is_multiple_of(self.dev.pool.geom.page);
            self.boot.cfg.knobs.coverage_probe
                || last_boundary
                // `coverage_analyze` 先 `note_boundary()` 再取模；这里预判要
                // 用**下一个**边界序号，否则 k>1 时会在完整召回边界漏采 Q。
                || (self.sel.boundaries() + 1).is_multiple_of(self.boot.cfg.knobs.recall_every.max(1))
        } else {
            false
        };
        let mut host0 = ChunkHost {
            boot_seq: self.boot.seq,
            probes: self.boot.probes,
            knobs: &self.boot.cfg.knobs,
            sid,
            bt_chain: &bt_chain,
            positions: &positions,
            gdn_slot,
            bank: Some(&mut self.bank),
            sel: Some(&mut self.sel),
            past_view: past_view.clone(),
            q_needed,
            vlm: vlm0,
            draft_runs: &draft_runs,
            draft_compact,
        };
        let mut host1 = ChunkHost {
            boot_seq: self.boot.seq,
            probes: self.boot.probes,
            knobs: &self.boot.cfg.knobs,
            sid,
            bt_chain: &bt_chain,
            positions: &positions,
            gdn_slot,
            bank: None, // peer:镜像路不给账房(草稿臂在本路响亮拒)
            sel: None,  // peer:诊断账只在主 rank
            past_view,
            q_needed,
            vlm: vlm1,
            draft_runs: &draft_runs,
            draft_compact,
        };
        // ── ① 两 rank **并发**入队半(同一份设备侧代码,各自 rank 束)──────
        // ⚠️ 必须并发:单边先行 ⇒ 对端 AR 自旋 5s 超时 + 游标永久失步
        // (2026-10-17 G8 定谳;host 在入队半里存在设备等待点,串行必死)
        let boot_seq = host0.boot_seq;
        let t_enq_wall = std::time::Instant::now();
        let tail0 = {
            let (dev, peer) = (&mut self.dev, self.peer.as_mut());
            match peer {
                None => {
                    dev.prefill_chunk_enqueue(&mut host0, &chunk_ids, base, is_last)
                        .await?
                }
                Some(p) => {
                    let (r0, r1) = join2(
                        dev.prefill_chunk_enqueue(&mut host0, &chunk_ids, base, is_last),
                        p.prefill_chunk_enqueue(&mut host1, &chunk_ids, base, is_last),
                    )
                    .await;
                    let tail0 = r0?;
                    let tail1 = r1?;
                    // peer 归块(不读 —— 读数只在主 rank)
                    if let Some(t1) = tail1 {
                        let _ = p.prefill_harvest(t1, false).await?;
                    }
                    tail0
                }
            }
        };
        let enq_wall = t_enq_wall.elapsed();
        mrec("prefill.enq.wall", enq_wall);
        // **在飞下沉收口**(2026-10-27):本 chunk 已入队 ⇒ GPU 已在算。
        // 这里 await 的回执包含 D2H + 宿主拷贝 + 首次 pinned 分配(64k 实测
        // **1.1 s/次**),它与本 chunk 的计算**无数据依赖** —— 让 host 等待和
        // GPU 计算并行,而不是把等待串到下一个边界前。
        //
        // 放 harvest **之前**是关键:harvest 会等 GPU 跑完,那就没有窗口了。
        self.drain_pending_out().await?;
        // 主 rank 收割(**两 rank 都已入队之后**才读;borrow 已释放)
        let t_harv_wall = std::time::Instant::now();
        let mut last_row = self.harvest_prefill(tail0, boot_seq).await?;
        mrec("prefill.harv.wall", t_harv_wall.elapsed());
        let t_bnd = std::time::Instant::now();
        // E2c:块边界跨越 → GDN 快照拍摄(快照身份 = 边界块**内容身份**;
        // 物理块号会被回收复用,不可作键)
        let new_fed = base + chunk_ids.len();
        if self.dev.pool.geom.paged && new_fed.is_multiple_of(self.dev.pool.geom.page) {
            // **末边界预测**(纯 host;必须在拍快照**之前**算 —— 节奏化要用它):
            // 与 `coverage_analyze` 同一份调度算式(接口单源)。
            let (prompt_len, msg_snaps, evict_snaps, img_end_snap) = {
                let act = self.turns.active()?;
                (
                    act.prompt_ids.len(),
                    act.msg_snaps.clone(),
                    act.evict_snaps.clone(),
                    act.img_spans.iter().any(|sp| sp.end == new_fed),
                )
            };
            let next_end = Self::prefill_step_chunk_msg(
                new_fed,
                prompt_len,
                self.boot.cfg.prefill_chunk,
                crate::engine::PREFILL_TAIL_MERGE,
                Self::prefill_align_page(self.boot.cfg.knobs.prefix_cache, self.dev.pool.geom.page),
                msg_snaps.as_slice(),
                evict_snaps.as_slice(),
                crate::engine::SNAP_MSG_MIN_SPAN,
            )
            .map(|n| new_fed + n)
            .unwrap_or(new_fed);
            let last_boundary =
                next_end == new_fed || !next_end.is_multiple_of(self.dev.pool.geom.page);
            let msg_snap = msg_snaps.binary_search(&new_fed).is_ok();
            // **独立 prefill 边界序号**（2026-11-25）：快照/索引节奏不能借用
            // `sel.boundaries()` —— 后者只在 coverage/select 开启时推进，3080
            // 现役档会永远为 0，周期快照从不拍，100K 中途前缀只能退到 32。
            self.sel.note_prefill_boundary();
            let prefill_bnd = self.sel.prefill_boundaries();
            // **可删图锚点**（2026-11-13）：必须无条件拍 —— 删除发生时它是
            // “图前前缀”唯一的 GDN 恢复面（尾快照会落在被删页上被安全拒绝）。
            let evict_snap = evict_snaps.binary_search(&new_fed).is_ok();
            // GDN 快照**节奏化**(2026-10-20):末边界 + 每 `SNAP_EVERY` 个 chunk 一个锚点。
            // 冷 prefill 每边界都拍 = 槽满后每拍一次 DtoH(159 MB ≈ 31 ms);
            // 复用只需要**末边界**(append 场景)与稀疏锚点(分叉场景)。
            // **按边界序号**数锚点,不按 token 位置整除(2026-10-27 定谳):
            // 首块常被页对齐/消息边界切成 32 之类 ⇒ 步长虽然是 chunk,但**起点
            // 不是 chunk 的整数倍** ⇒ `new_fed % (chunk × N)` 永不为 0,
            // 整条锚点节奏失效。实测 48k(边界 = 32, 2080, 4128, …)只拍了
            // 「首块 + 末边界」两张 ⇒ `reuse_face` 只能退到 1 块,
            // **前缀缓存复用率 ≈ 0(等价全量重算)**。
            // 修法与 `index_every` 同源(那里早就用边界序号了,教训同源)。
            let every = SNAP_EVERY.max(1);
            let snap_keep = last_boundary
                || prefill_bnd.is_multiple_of(every)
                || msg_snap
                || evict_snap
                || img_end_snap;
            // **索引采集节奏**：与 `coverage_analyze` 的完整召回同拍 ——
            // 廉价边界只攒身份/页号，不触发 D2H；下次完整召回前一次补齐。
            // `coverage_probe` 诊断档要求每边界都有索引 ⇒ 全采。
            let index_every = self.boot.cfg.knobs.index_cadence();
            let index_now = self.boot.cfg.knobs.coverage_probe
                || last_boundary
                || img_end_snap
                || prefill_bnd.is_multiple_of(index_every);
            // GDN 快照拍摄(**唯一入口** `capture_gdn_snap`:链推进 + 增量登记 +
            // 索引采集 + 快照;内部已 TP 感知 —— peer 在场时两 rank 各拍各自的池,
            // store 的 state 账仍单份)。
            self.capture_gdn_snap(sid, new_fed, snap_keep, index_now)
                .await?;
            // ── B 轴选择层(生产面 + 可选诊断面)──
            // 必须**晚于**边界事件:索引/快照刚登记完,候选块才齐(§8.4)。
            // 两扇门:`select_decode`(生产)= 打分/选择/视图/调和;
            // `coverage_probe`(诊断)= 额外算真实质量与覆盖率读数。
            if self.boot.cfg.knobs.coverage_probe || self.boot.cfg.knobs.select_decode {
                // 末边界/下一边界预测已在**拍快照之前**算好(`last_boundary`)
                self.coverage_analyze(sid, new_fed, last_boundary).await?;
            }
        }
        // ── **KVMem 最终 query replay**(P0;2026-10-23)──────────────
        //
        // 论文 §5.2:最终 recall/视图装配后，在**新视图**上重跑 current
        // query，再 decode。这里 current query = 末个 prefill chunk。
        // GDN 已回到 chunk 起点；KV 槽/链不动（重跑只覆盖同位置 K/V）。
        if replay_armed && is_last {
            if self.peer.is_some() {
                return Err(ModelError::Msg(
                    "query_replay:当前只支持单卡(TP replay 另立刀)".into(),
                ));
            }
            {
                let (pool, graphs) = (&mut self.dev.pool, &mut self.dev.graphs);
                pool.restore_replay_snap(graphs.session.face_mut(), gdn_slot)
                    .await?;
            }
            let replay_bt = self.bank.session(sid)?.block_table.clone();
            let replay_past = self.past_view_of(base, chunk_ids.len())?;
            let (replay_runs, replay_compact) = {
                let act = self.turns.active()?;
                (
                    crate::exec::draft_text::runs(&act.draft_text_prefix, base, chunk_ids.len())?,
                    act.draft_text_ids.len() != act.prompt_ids.len(),
                )
            };
            let mut replay_knobs = self.boot.cfg.knobs.clone();
            replay_knobs.select_decode = false;
            replay_knobs.coverage_probe = false;
            let vlm_replay = self.turns.active()?.vlm.as_ref();
            let positions_replay = self.turns.active()?.positions.clone();
            let tail = {
                let mut host = ChunkHost {
                    boot_seq: self.boot.seq,
                    probes: self.boot.probes,
                    knobs: &replay_knobs,
                    sid,
                    bt_chain: &replay_bt,
                    positions: &positions_replay,
                    gdn_slot,
                    bank: None,
                    sel: None,
                    past_view: replay_past,
                    q_needed: false,
                    vlm: vlm_replay,
                    draft_runs: &replay_runs,
                    draft_compact: replay_compact,
                };
                self.dev
                    .prefill_chunk_enqueue(&mut host, &chunk_ids, base, true)
                    .await?
            };
            let replay_row = self.harvest_prefill(tail, boot_seq).await?;
            if replay_row.is_some() {
                last_row = replay_row;
            }
            owl_shared::log_info!(
                "kvmem-replay",
                "query replay:ctx={} base={} t={} view={} 页(新视图上重跑末 chunk)",
                new_fed,
                base,
                chunk_ids.len(),
                self.sel.view().map(|v| v.pages.len()).unwrap_or(0)
            );
        }
        if is_last && self.boot.probes.dflash_probe {
            let p = self.sel.prof();
            owl_shared::log_info!(
                "kvmem-prof",
                "boundaries={} full={} cheap={} | index={:.1} qface={:.1} mass={:.1} score={:.1} paper={:.1} select={:.1} view={:.1} reconcile={:.1} | total={:.1}ms",
                p.boundaries,
                p.recall_full,
                p.recall_cheap,
                p.index_ms,
                p.q_face_ms,
                p.mass_ms,
                p.score_ms,
                p.paper_ms,
                p.select_ms,
                p.view_ms,
                p.reconcile_ms,
                p.total_ms
            );
            owl_shared::log_info!(
                "kvmem-prof",
                "qface 拆：toh={:.1} dec={:.1} free={:.1} derope={:.1} mass={:.1}",
                p.q_toh_ms,
                p.q_dec_ms - p.q_free_ms,
                p.q_free_ms,
                p.q_derope_ms,
                p.q_mass_ms
            );
        }
        // **边界事件计时 → metrics**(2026-10-18 T1):前向已有 `prefill.chunk`
        // (prefill_chunk.rs 内部记),这里补“边界那一半”(快照 + 召回/打分/调和)
        // ⇒ “每 chunk 随 ctx 变慢”在 `/debug/perf` 里直接分两半,不再靠打印。
        mrec("prefill.bnd", t_bnd.elapsed());
        // **边界后的兜底收口**:上面的重叠点是"下个 chunk 入队后",但**末个 chunk**
        // 没有下一个 chunk —— 留在飞的下沉就是槽泄漏(池会在 decode 阶段凭空少一半)。
        // 重复调是幂等 no-op(已收口就立即返回)。
        self.drain_pending_out().await?;
        // **逐 chunk 显存轨迹**(`OWL_VRAM_DBG=1`;262k 冲刺的取证面):
        // live/free 测在**边界之后** —— 判“中间件是否归还”。计时已改走 metrics。
        self.turns.active_mut()?.fed += chunk_ids.len();
        // **多会话边界屏障（2026-11-24）**：prefill 的非末 chunk 以前不入队回读，
        // GPU 可能仍在跑；调度切到另一 turn 的 decode/verify 时会重用共享
        // scratch / graph 输入槽（session 图 / FI int_ws），造成两个 active turn
        // 的 greedy 结果分叉。prefill 是低频段（chunk=1024），在边界对两个 rank
        // 做一次显式同步，代价 ≪ 一 chunk 的计算。末 chunk 本来就要读 logits
        //（天然同步），这里只覆盖 `!is_last` 的返回路径。
        if !is_last {
            self.dev.graphs.session.face_mut().sync().await?;
            if let Some(p) = self.peer.as_mut() {
                p.graphs.session.face_mut().sync().await?;
            }
            // 块落定,无文本产出 —— 不谎报 Idle
            let act = self.turns.active()?;
            if self.boot.probes.step_profile {
                owl_shared::log_info!(
                    "prefill-prof",
                    "turn={turn_id} base={base} t={} last=false wall={:?}",
                    chunk_ids.len(),
                    t_slice.elapsed()
                );
            }
            return Ok(TurnEvent::Prefill {
                turn: turn_id,
                fed: act.fed,
                total: act.prompt_ids.len(),
            });
        }
        // 末块:末行采样(eos / 预算 / Token)
        let ev = self
            .sample_and_emit(last_row.ok_or_else(|| ModelError::EngineInvariant {
                what: "末块缺 logits(采样面与声明不一致)".into(),
            })?)
            .await?;
        if self.boot.probes.step_profile {
            owl_shared::log_info!(
                "prefill-prof",
                "turn={turn_id} base={base} t={} last=true wall={:?}",
                chunk_ids.len(),
                t_slice.elapsed()
            );
        }
        // **首 token 先返回**（2026-11-26）：DFlash2 草稿 KV encode 只服务
        // 后续 spec propose；旧实现虽然注释说“首 token 已投递”，实际在
        // `execute_prefill` 返回前 drain，服务面要等 encode 完才收到 Token
        // （56-token append 实测白吃 21–26ms）。现在改到下一次 `pump` 的
        // 调度前 drain：Token 事件先出队，TTFT 不再含草稿 encode。
        Ok(ev)
    }

    /// decode 单步执行(设备侧;host 派生量由决策面备齐)
    /// 装填本步的输入束（判据 = **槽在场**，不看宿主旋钮：槽属于图）。
    fn decode_step_inputs(
        &mut self,
        sid: u64,
        token: u32,
        pos: usize,
        pos_rope: usize,
        kv_slot: u32,
        gdn_slot: usize,
    ) -> Result<DecodeStepInputs> {
        let mut step_slots: Vec<(&str, Vec<f32>)> = vec![
            ("frontier", vec![token as f32]),
            ("pos", vec![pos_rope as f32]),
            ("kv_len", vec![(pos + 1) as f32]),
            ("kv_slot", vec![kv_slot as f32]),
            ("gdn_slot", vec![gdn_slot as f32]),
        ];
        // **设备端重复惩罚(2026-10-26)**:固定 256 的 committed history +
        // rep_penalty 都走图输入槽。`rep_penalty<=1` 时写全哨兵 + 1.0,核内
        // 整段跳过 ⇒ 旧路径零行为/零成本变化;槽只在候选词表切档时存在。
        if self.dev.graphs.session.has_input("rep_hist") {
            let (hist_bits, rep) = {
                let act = self.turns.active()?;
                let rep = if act.sampler_on {
                    act.sampler.rep_penalty
                } else {
                    1.0
                };
                let hist = if rep > 1.0 {
                    crate::sampler::penalty_history(&act.prompt_ids, &act.out)
                } else {
                    vec![crate::sampler::REP_HISTORY_SENTINEL; crate::sampler::REP_HISTORY_WINDOW]
                };
                (
                    hist.into_iter().map(f32::from_bits).collect::<Vec<_>>(),
                    rep,
                )
            };
            step_slots.push(("rep_hist", hist_bits));
            step_slots.push(("rep_penalty", vec![rep]));
        }
        if self.dev.graphs.session.has_input("xqa_seq") {
            step_slots.push(("xqa_seq", vec![f32::from_bits((pos + 1) as u32)]));
            let n = self.dev.graphs.session.input_len("xqa_sem").unwrap_or(0);
            step_slots.push(("xqa_sem", vec![0.0; n]));
            // XQA 页表 = 本会话真页链(不喂 = 图里恒等链 = 读到别家 KV;§7.6)
            if self.dev.graphs.session.has_input("xqa_pt") {
                step_slots.push(("xqa_pt", self.xqa_pt_of(sid)));
            }
        }
        // **FI 图内臂每步 ingress**:**表四件套**(位型过线)。图里 `ctx_total`
        // 是**烘死的上界**(调度表形状),当步真值靠**表**(下面 `flashinfer_fi_plan_sync` 刷)。
        // ⚠️ 判据 = **槽在场**(与 xqa_seq 同款纪律):槽属于**图**;曾按"宿主标量
        // cell 在不在"判 ⇒ 单图档四件套一条不写 ⇒ 核读陈旧页表 ⇒ 输出 64 个空
        // token(2026-10-18 实测踩过)。
        if self.dev.graphs.session.has_input("fi_q_cu") {
            let ctx_total = pos + 1;
            // 四件套:真值(与承载无关 —— 图内/窗外都读同一批槽)
            let page = self.dev.pool.geom.page;
            let bt_chain = {
                let s = self.bank.session(sid)?;
                s.block_table.clone()
            };
            // ⚠️ **响亮拒(2026-10-19 审查)**:`.min(bt_chain.len())` 只防"链过长",
            // 链过短时 `nb_used < ceil(ctx/page)` ⇒ `fi_last_len > page`(结构非法)
            // ⇒ 核越界读页链。与 prefill 侧 `fi_tables` 同型,一并改成结构化 Err。
            let need = ctx_total.div_ceil(page.max(1)).max(1);
            if bt_chain.len() < need {
                return Err(ModelError::Msg(format!(
            "decode FI 表失守:块链 {} 页 < 本步需要 {need} 页(pos={pos} page={page} ctx={ctx_total})",
            bt_chain.len()
        )));
            }
            let nb_used = need;
            let mut idx = vec![0f32; self.dev.pool.geom.nb];
            for (i, b) in bt_chain.iter().take(nb_used).enumerate() {
                idx[i] = f32::from_bits(*b);
            }
            step_slots.push(("fi_q_cu", vec![0.0, f32::from_bits(1)]));
            step_slots.push(("fi_indices", idx));
            step_slots.push(("fi_indptr", vec![0.0, f32::from_bits(nb_used as u32)]));
            step_slots.push((
                "fi_last_len",
                vec![f32::from_bits((ctx_total - (nb_used - 1) * page) as u32)],
            ));
        }
        // **B-3d 选择层视图**:`select_decode` 档 ⇒ 页表与上下文长走视图输入槽
        // (视图 = 选中页 ++ 新生成尾部;无视图态 ⇒ 写全量链,与不开时等价)
        if self.dev.graphs.session.has_input("sel_pt") {
            let (pt, len) = self.select_view_step(sid, pos);
            // **页表不变量守卫**(2026-10-21,合并自 feat/gguf 08790fa):视图页表只要有一项是
            // ① 宿主占位符(`u32::MAX` 位型)② ≥ 池页数 —— 核就会把编号当字节偏移去读,
            // 轻则错页、重则 CUDA 700(而且**污染整个上下文**,之后每个 turn 都炸)。
            // 这一条把"静默越界"改成**结构化拒发**:弃置本 turn、点名页号与 pos,不发核。
            {
                let page = self.dev.pool.geom.page.max(1);
                let nb = self.dev.pool.geom.nb;
                let need = len.div_ceil(page).max(1);
                // 表项是**页号的 f32 值**(`page as f32`);唯一例外 = 占位符走
                // `f32::from_bits(u32::MAX)`(= NaN)。判据按**值**比,别按位型比
                // (按 `to_bits()` 比会把页号 1 的位型 0x3F800000 当越界,误伤正常步)。
                let bad = pt
                    .iter()
                    .take(need)
                    .copied()
                    .position(|v| v.is_nan() || v < 0.0 || v.fract() != 0.0 || v >= nb as f32);
                if let Some(i) = bad {
                    let raw = pt[i].to_bits();
                    return Err(ModelError::Msg(format!(
                "decode 视图页表失守:第 {i}/{need} 项 = {raw}(pos={pos} len={len} page={page} nb={nb})                     ⇒ 拒发(占位符/越界页号会被核当字节偏移读 = CUDA 700 上下文毒化)"
            )));
                }
            }
            step_slots.push(("sel_pt", pt));
            step_slots.push(("sel_len", vec![len as f32]));
        }
        Ok(DecodeStepInputs { slots: step_slots })
    }

    pub(crate) async fn execute_decode(
        &mut self,
        token: u32,
        pos: usize,
        kv_slot: u32,
        gdn_slot: usize,
        grew: bool,
    ) -> Result<TurnEvent> {
        let sid = self.turns.active()?.session_id;
        // **leave-gap 位置**:rope 位置 = 本 turn 的位置账(绝对),不再由
        // `token 下标 + VLM delta` 推导;KV 长度/槽仍按 token 数。
        // `next_rope_pos` 是**下一枚**生成 token 的位置;本步喂的
        // `token` 是上一枚已发射 token ⇒ 其位置 = next − 1。
        let pos_rope = usize::try_from(self.turns.active()?.next_rope_pos.saturating_sub(1))
            .map_err(|_| {
                ModelError::Msg(format!(
                    "decode: 绝对 rope 位置为负(token pos={pos}, next_rope_pos={})",
                    self.turns.active().map(|a| a.next_rope_pos).unwrap_or(-1)
                ))
            })?;
        // 草稿文本影子序列的紧凑 position（图片已剔除）。
        let draft_pos = self.turns.active()?.draft_text_pos();
        // 调试门:decode 步粒度
        owl_shared::step_gate!("engine.decode").await;
        let prof = self.boot.probes.step_profile;
        let t0 = prof.then(std::time::Instant::now);
        let t_step = std::time::Instant::now();
        // E2b:块链跨页增长 → 重写持久块表(图烘焙 bt 指针)。
        // **B-3e-2**:视图在场时**不写**(本步页表走 `sel_pt` 输入槽;而链上可能有
        // 洞 = 占位符,写进设备块表就是把 u32::MAX 当页号 —— 守卫会响亮拒且白跑)。
        // 设备半(每 rank 各自写)在 `decode_dev` 里;这里只算出表内容。
        // **共享持久块表必须属于本 turn**（2026-11-28 并发正确性）：
        // `begin_dev`（另一 turn 起跑）或上一 W1 decode 可能刚写过别的会话链；
        // W1 decode 的图读的是持久 `bt_leaf` ⇒ 换 turn 时即使本步跨页未长，
        // 也要把本 turn 的表重写一遍。同 turn 连续步且未跨页 = 零额外写。
        let decode_turn = self.turns.active()?.id;
        let bt_write = !self.sel.has_view() && (grew || self.bt_owner != Some(decode_turn));
        let grow_bt = if bt_write {
            let s = self
                .bank
                .session_opt(sid)
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: format!("decode: 会话 {sid:#x} 不在账"),
                })?;
            Some(s.block_table.clone())
        } else {
            None
        };
        // XQA 裸 decode 臂(2026-10-13 ②):`xqa_seq` = kv_len 的 **u32 位型**
        // (核按 `const uint32_t*` 读;`(pos+1) as f32` 会拿到浮点位型);
        // `xqa_sem` 每轮清零(KV-split 归约计数 —— 参考实现 `sem.zero_()`)。
        // 两槽只在 `decode_xqa` 开时存在于图中(否则 `step` 会报未声明槽)。
        // 图上各输入槽的当步值 → 输入束对象（S6j；见 `DecodeStepInputs`）
        let si = self.decode_step_inputs(sid, token, pos, pos_rope, kv_slot, gdn_slot)?;
        let step_refs: Vec<(&str, &[f32])> = si.refs();
        // ⚙ KV 页字节差分(OWL_KV_DUMP=<pos>,一次):写前/写后各 d2h 一页 ⇒
        // **写者的足迹**直接给出块内元素序(页面连续 vs 8B 小块 strided),
        // 不需要任何参考值(见 docs §11.11「写者 A/B」)。
        let kv_dump_at = self.boot.probes.kv_dump_at;
        if kv_dump_at == Some(pos) {
            self.dump_kv_page(sid, kv_slot, "before").await?;
        }
        // 设备半(两 rank **并发**):块表重写(跨页)+ FI plan 表同步 + 会话图入队
        // —— **零同步**(并发理由同 prefill:单边先行 ⇒ 对端 AR 5s 自旋超时)
        //
        // **FI plan 表同步**(W3;`[dispatch] fi_plan_bake` 档):图内 FI 核的回放
        // **不经过宿主处理器** ⇒ 表(`int_ws`)必须由图外每步显式刷新;否则它读到的
        // 是别的写者(如逐算子 eager 的 prefill 分块)留下的表,而 split 档的表
        // 必须与**当步真 ctx** 对应(实测症状:输出 64 个空 token)。
        // 条件 = 档位在场 + 本图确实带 FI 输入槽(臂身份自证,不猜)。
        let fi_bake = self.boot.cfg.knobs.fi_plan_bake;
        let (dev, peer) = (&mut self.dev, self.peer.as_mut());
        crate::exec::mirror2!(dev, peer,
            d => d.decode_dev(&step_refs, grow_bt.as_deref(), fi_bake, pos, sid, prof),
            p => p.decode_dev(&step_refs, grow_bt.as_deref(), fi_bake, pos, sid, prof))?;
        if bt_write {
            self.bt_owner = Some(decode_turn);
        }
        if kv_dump_at == Some(pos) {
            self.dump_kv_page(sid, kv_slot, "after").await?;
        }
        if prof {
            owl_shared::log_info!(
                "step-prof",
                "pos={pos} fill+launch={:?} wall={}",
                t0.unwrap().elapsed(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_millis()
                    % 100000
            );
        }
        if prof {
            let total = t0.unwrap().elapsed();
            owl_shared::log_info!(
                "step-prof",
                "pos={pos} step-total={total:?} wall2={}",
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_millis()
                    % 100000
            );
        }
        self.turns.active_mut()?.fed += 1;
        // E2c:decode 跨页边界 → 快照拍摄(同流保序,先拍再采样)
        //
        // **档 = Transient**(2026-10-19):生成段边界链一往前就被取代 ⇒ 逐出即丢,
        // 不下沉宿主(下沉一条 159 MiB ≈ 50 ms;生成段每 32 tok 就出一条 ——
        // 旧档(可沉)曾把 prefill 检查点顶出去并制造 PCIe 尖刺,见 §9.1(3))。
        // 链头那条永远最新 ⇒ 永远在设备(LRU)⇒ 复用面无损。
        {
            let (sid, fed, prompt_len, page) = {
                let act = self.turns.active()?;
                (
                    act.session_id,
                    act.fed,
                    act.prompt_ids.len(),
                    self.dev.pool.geom.page,
                )
            };
            if self.dev.pool.geom.paged && page > 0 && fed.is_multiple_of(page) {
                // 同 prefill:唯一入口 `capture_gdn_snap`(内部 TP 感知)。
                // prompt 后的**第一张**页边界升为 Durable/Tail：它是下一轮
                // follow-up 的复用点；其余生成段边界仍 Transient/History。
                let first = first_generation_boundary(fed, prompt_len, page);
                let (durability, role) = if first {
                    (
                        owl_store::SnapDurability::Durable,
                        owl_store::SnapRole::Tail,
                    )
                } else {
                    (
                        owl_store::SnapDurability::Transient,
                        owl_store::SnapRole::History,
                    )
                };
                self.capture_gdn_snap_tail(sid, fed, &[], durability, true, true, role)
                    .await?;
            }
        }
        // D1 取证:GDN 状态格画像(OWL_GDN_DUMP;前 6 步,首末层 conv_v/rec)
        if self.boot.probes.gdn_dump {
            let step = self.turns.active()?.out.len() as u64;
            self.probe_gdn_dump(gdn_slot, step).await?;
        }
        // E3 设备采样:4B token 回读(旧 = 600KB logits dtoh + host argmax)。
        // OWL_HOST_ARGMAX=1 = 对照开关(host argmax 校准设备采样数值)。
        // S3-b 采样(v1 host 侧,sampler.rs):默认开 —— greedy 在
        // instruct 模型上嚌进复读吸引子(2026-10-01 27B 实测);cost =
        // 每步 logits dtoh(~1MB);device 采样核留 E4 靶面。
        let t_dtoh = prof.then(std::time::Instant::now);
        // 采样开/关(AGT-06):**请求带采样参数则以请求为准**
        // (`temperature=0` = 本 turn 贪心);未带 = 引擎 knobs(flavor 语义)。
        // 旧行为不变(GDN 恒等门类测试不带请求参数)。
        let eff_sampler = self.turns.active()?.sampler;
        let sampler_on = self.turns.active()?.sampler_on;
        // 采样 RNG 基元(两条采样路共用):turn/sec + 步数定序
        let (turn_id, step) = {
            let act = self.turns.active()?;
            (act.id, act.out.len() as u64)
        };
        let seed_base = self
            .turns
            .active()?
            .seed
            .unwrap_or_else(|| turn_id.wrapping_mul(0x9E3779B97F4A7C15));
        // **候选采样门**(2026-10-26;2026-10-31 扩到单卡):采样 + **槽在场**
        // + topk 有界 ⇒ 只读 64×2 float,不回读整行 logits。
        // 判据必须是**槽在场**(图捕获时点的事实),不能靠"采样开关"推 ——
        // greedy flavor 下请求级 temp>0 也会 `sampler_on`,但那时图里没 cand 槽
        // (2026-10-31 实测:去掉 `head_split` 门后这里曾直接抛
        // `图无 cand 槽(判据漂移)` 把引擎打死)。槽不在 = 回退整行 logits。
        let use_cand = sampler_on
            && eff_sampler.topk > 0
            && eff_sampler.topk <= 32
            && self.dev.graphs.session.has_output("cand");
        let nt = if sampler_on && use_cand {
            let cs =
                self.read_session_cands()
                    .await?
                    .ok_or_else(|| ModelError::EngineInvariant {
                        what: "候选采样:图无 cand 槽(判据漂移)".into(),
                    })?;
            let mut rng = seed_base ^ step.wrapping_mul(0xBF58476D1CE4E5B9);
            crate::sampler::sample_from_candidates(&cs[0], &eff_sampler, &mut rng)
        } else if sampler_on {
            // P1.1:词表切档 ⇒ 两 rank 半表 host 拼接后的**全表**(未切档逐字节等价)
            let mut logits = self.read_full_logits("logits").await?;
            // 诊断:分布形状(绝对尺度 / top1-top2 gap / 候选词面)——
            // 复读病理定位的仪表盘(OWL_DEBUG 门控,前 16 步)
            // 诊断:KV 池回读(取证图内 K0 写是否落盘)—— 槽 2 = prompt
            // (eager prefill 写);槽 pos = 本步 K0(图内写)。
            // 回读偏移走**布局单源**(`env::knhd_offset`;P6-A 后单布局,
            // 原 classic x 交错分支已删)。头 0 / 维 0..8。
            // B6.3:fp8 池字节域同序(1B/elem,e4m3);A/B 池对拍仪表
            // (f16 boot 半值 vs fp8 boot 字节,host RNE 桥对)
            if self.boot.probes.debug && step < 16 {
                let fp8 = self.dev.pool.geom.is_fp8();
                let esz = if fp8 { 1usize } else { 2usize };
                let kv0 = &self.dev.pool.kvs()[0].k_cache;
                let mut whole = vec![0u8; kv0.1 * esz];
                let face = self.dev.graphs.session.face_mut();
                face.dtoh(&kv0.0, &mut whole).await?;
                let (hkv, hd) = (self.dev.pool.geom.dims.hkv, self.dev.pool.geom.dims.hd);
                let _page = self.dev.pool.geom.page;
                let k_off = |slot: usize, d: usize| -> usize {
                    owl_models::env::knhd_offset(slot, 0, d, hkv, hd)
                };
                let probe = |slot: usize| -> Option<usize> {
                    let win = if fp8 { 8usize } else { 16usize };
                    let base = k_off(slot, 0) * esz;
                    // 守卫:回读面只覆盖 `whole.len()`;长 ctx 下槽号可以远超
                    // 该面(2026-10-24 实测 pos=40352 > 面 25600 槽 ⇒ 越界 panic)。
                    // 诊断面**只报告取不到**,绝不掀翻引擎。
                    if base + win > whole.len() {
                        return None;
                    }
                    if fp8 {
                        Some(whole[base..base + 8].iter().filter(|&&b| b != 0).count())
                    } else {
                        Some(
                            whole[base..base + 16]
                                .chunks_exact(2)
                                .filter(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32() != 0.0)
                                .count(),
                        )
                    }
                };
                let pos_now = pos;
                owl_shared::log_debug!(
                    "kv-dump", "fp8={fp8} pos={pos_now} 槽2非零={:?} 槽{pos_now}非零={:?} 槽{}非零={:?}(回读面 {}B)",
                    probe(2),
                    probe(pos_now),
                    pos_now.saturating_sub(1),
                    probe(pos_now.saturating_sub(1)),
                    whole.len()
                );
                // 取证:当前槽 k 值(f16 半值 / fp8 原始字节,头 0,维 0..8)
                let base_now = k_off(pos_now, 0) * esz;
                let win_now = if fp8 { 8usize } else { 16usize };
                if base_now + win_now > whole.len() {
                    owl_shared::log_debug!(
                        "kv-hex",
                        "槽{pos_now} 越出回读面(base={base_now} win={win_now} 面={}B)⇒ 跳过",
                        whole.len()
                    );
                } else if fp8 {
                    let hex: String = whole[base_now..base_now + 8]
                        .iter()
                        .map(|b| format!("{b:02x}"))
                        .collect();
                    owl_shared::log_debug!("kv-hex", "fp8 槽{pos_now} k[0..8] = {hex}");
                } else {
                    let hex: String = whole[base_now..base_now + 16]
                        .iter()
                        .map(|b| format!("{b:02x}"))
                        .collect();
                    owl_shared::log_debug!("kv-hex", "槽{pos_now} k[0..8] = {hex}");
                }
            }
            if self.boot.probes.debug && step < 16 {
                let mut top: Vec<(f32, u32)> = logits
                    .iter()
                    .enumerate()
                    .filter(|(_, &v)| v.is_finite())
                    .map(|(i, &v)| (v, i as u32))
                    .collect();
                // 诊断面**不许 panic**:全非有限/空 logits(实测 NaN 步)时
                // `select_nth_unstable_by(7)` 会越界崩引擎 —— 先按实际长度夹紧。
                if !top.is_empty() {
                    let k = top.len().saturating_sub(1).min(7);
                    top.select_nth_unstable_by(k, |a, b| b.0.total_cmp(&a.0));
                }
                top.truncate(8);
                top.sort_by(|a, b| b.0.total_cmp(&a.0));
                let pretty: Vec<String> = top
                    .iter()
                    .map(|(v, i)| {
                        format!(
                            "{:.2}:'{}'",
                            v,
                            self.boot.tok.decode(&[*i]).replace('\n', "\\n")
                        )
                    })
                    .collect();
                owl_shared::log_debug!("logits-dump", "t{turn_id} s{step}: {}", pretty.join(" | "));
            }
            let mut rng = seed_base ^ step.wrapping_mul(0xBF58476D1CE4E5B9);
            // 惩罚集 = prompt 尾(64)+ 已生成(反循环;llama.cpp 同语义)
            let history: Vec<u32> = {
                let act = self.turns.active()?;
                let tail = act.prompt_ids.len().saturating_sub(64);
                act.prompt_ids[tail..]
                    .iter()
                    .chain(act.out.iter())
                    .copied()
                    .collect()
            };
            let t_sample = prof.then(std::time::Instant::now);
            let nt = crate::sampler::sample(&mut logits, &eff_sampler, &mut rng, &history);
            if prof {
                owl_shared::log_info!(
                    "step-prof",
                    "pos={pos} host-sample={:?} wall3={}",
                    t_sample.unwrap().elapsed(),
                    std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap()
                        .as_millis()
                        % 100000
                );
            }
            if self.boot.probes.debug {
                owl_shared::log_debug!(
                    "sample-dump",
                    "t{turn_id} s{step}: sampled={nt} hist={} pen={}",
                    history.len(),
                    eff_sampler.rep_penalty
                );
            }
            nt
        } else if self.dev.env().diag.host_argmax {
            // P1.1:全表出口(半表档 = 拼接后)
            let logits = self.read_full_logits("logits").await?;
            logits
                .iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |a, (i, &v)| {
                    if v > a.1 {
                        (i, v)
                    } else {
                        a
                    }
                })
                .0 as u32
        } else {
            // D1 取证:greedy 路径 logits 形状仪表(OWL_DEBUG;前 16 步,与
            // 采样分支同格式 —— 基线/融合 A/B 对比用)
            if self.boot.probes.debug {
                let (turn_id, step) = {
                    let act = self.turns.active()?;
                    (act.id, act.out.len() as u64)
                };
                if step < 16 {
                    // P1.1:诊断面也读全表(半表档拼接;未切档等价)
                    let logits = self.read_full_logits("logits").await?;
                    let mut top: Vec<(f32, u32)> = logits
                        .iter()
                        .enumerate()
                        .filter(|(_, &v)| v.is_finite())
                        .map(|(i, &v)| (v, i as u32))
                        .collect();
                    // 诊断面**不许 panic**:全非有限/空 logits(实测 NaN 步)时
                    // `select_nth_unstable_by(7)` 会越界崩引擎 —— 先按实际长度夹紧。
                    if !top.is_empty() {
                        let k = top.len().saturating_sub(1).min(7);
                        top.select_nth_unstable_by(k, |a, b| b.0.total_cmp(&a.0));
                    }
                    top.truncate(8);
                    top.sort_by(|a, b| b.0.total_cmp(&a.0));
                    let pretty: Vec<String> = top
                        .iter()
                        .map(|(v, i)| {
                            format!(
                                "{:.2}:'{}'",
                                v,
                                self.boot.tok.decode(&[*i]).replace('\n', "\\n")
                            )
                        })
                        .collect();
                    owl_shared::log_debug!(
                        "logits-dump",
                        "t{turn_id} s{step}: {}",
                        pretty.join(" | ")
                    );
                }
            }
            // P1.1:词表切档的**设备 token 是半表局部 argmax**(图内 stride = 本 rank
            // logits 宽)⇒ 不能直接用。greedy 档改走"全表拼接 + host argmax"
            // (详案定的第一步形态;8B 分布式 argmax 是后续优化)。
            // 未切档 = 原路(`token` 槽 4B D2H;逐字节等价)。
            if self.head_split_active() {
                let logits = self.read_full_logits("logits").await?;
                logits
                    .iter()
                    .enumerate()
                    .fold((0usize, f32::NEG_INFINITY), |a, (i, &v)| {
                        if v > a.1 {
                            (i, v)
                        } else {
                            a
                        }
                    })
                    .0 as u32
            } else {
                let tok_f = self.dev.graphs.session.read_output_f32("token").await?;
                tok_f[0] as u32
            }
        };
        if prof {
            owl_shared::log_info!(
                "step-prof",
                "pos={pos} token-dtoh={:?}",
                t_dtoh.unwrap().elapsed()
            );
        }
        mrec("decode.step", t_step.elapsed());
        // P2.2 侦察(2026-10-19):execute_decode 主体(321→此) vs 步间隔 ⇒ 定位
        // "循环尾"是在函数内(321 前的准备/637 后的收尾)还是在 actor/pump 间隙。
        if prof {
            owl_shared::log_info!("step-prof", "pos={pos} exec-main={:?}", t_step.elapsed());
        }
        // B4 降级期草稿同步(§6.24 方案 A):decode 图 taps → 1 行 encode。
        // 毒化带 ≤8 token 即被覆写,探测重入零损;成本 ≈ 0.5ms/tok(2%)
        // 2026-10-17:**播种裸步**走同一臂(两者同构:都要同步草稿池 + 计时进分母)
        let degraded = self.tspec_ref()?.spec_degraded;
        let seeding = self.tspec_ref()?.bare_seed_step;
        // **降级期同步的节流**（2026-11-03 实测：`decode.sync` 1.83 ms/步，
        // 占裸步 18.9 ms 的 **10%** —— 注释里写的"0.5 ms(2%)"是旧口径）。
        // 同步只为"下一次探测能拿到新鲜的草稿上下文"，而探测每
        // `probe_every`（8→32）步才一次 ⇒ **每 8 步同步一次 + 探测前最后一步
        // 必同步**（洞 ≤7 行，在"毒化带 ≤8 token"的既有容忍内）。
        // 播种步（只 2 步）不节流：它们本身就是分母采样。
        let sync_due = if seeding || !degraded {
            true
        } else {
            let a = self.tspec_ref()?;
            crate::exec::degraded_sync_due(a.spec_steps_degraded, a.spec_probe_every)
        };
        if (degraded || seeding) && sync_due && self.dev.spec_rt.dflash_tap_count > 0 {
            // 降级步分相(2026-10-12 探针完善):sync encode 单独计时 ——
            // 9.3 t/s 案的 80ms/步嫌疑犯,一屏定谳
            let t_syn = std::time::Instant::now();
            let dtype = self.dev.pool.geom.dims.dtype;
            let hidden = self.dev.pool.geom.dims.hidden;
            let taps: Vec<TensorOps> = (0..self.dev.spec_rt.dflash_tap_count)
                .filter_map(|i| self.dev.graphs.session.output_block(&format!("tap{i}")))
                .map(|b| TensorOps::of_block(b.id, dtype, vec![1, hidden]))
                .collect();
            if taps.len() == self.dev.spec_rt.dflash_tap_count {
                let ring = self.turns.active()?.gdn_slot;
                self.dev
                    .prefill_dflash_encode(self.boot.probes, &taps, draft_pos, ring)
                    .await?;
            }
            mrec("decode.sync", t_syn.elapsed());
            // 滚动裸步成本 ewma(动态盈亏线分母;α=0.15)
            {
                let bc = t_step.elapsed().as_secs_f32() * 1000.0;
                let spec = self.tspec()?;
                let was_unmeasured = spec.bare_cost_ewma_ms <= 0.0;
                spec.bare_cost_ewma_ms = if was_unmeasured {
                    bc
                } else {
                    spec.bare_cost_ewma_ms * 0.85 + bc * 0.15
                };
                // 采样时的 ctx(换档失效判据;见 SpecDegrade.bare_cost_ctx)
                spec.bare_cost_ctx = pos;
                if was_unmeasured {
                    owl_shared::log_info!("spec-seed", "分母已播种:裸步成本 = {bc:.1}ms(pos={pos})⇒ 盈亏线改用实测比(原兜底常量 2.5)"
                    );
                }
            }
            if seeding {
                mrec("decode.step.seed", t_step.elapsed());
            }
            self.tspec()?.bare_seed_step = false;
        }
        // **降级步进计数器必须每一步自增**（2026-11-12 修）：
        // 同步节流只看它，但推进不能藏在同步分支里 —— 否则第一次同步后
        // 计数恒为 1，`probe_every` 永远到不了，降级态再也不探测/恢复。
        if degraded {
            let t = self.tspec()?;
            t.spec_steps_degraded = t.spec_steps_degraded.saturating_add(1);
            t.spec_degraded_steps = t.spec_degraded_steps.saturating_add(1);
            mrec("decode.step.deg", t_step.elapsed());
        }
        // P2.2 侦察(2026-10-19):`sample_and_emit` = tokenizer 解码差分 + stop 检查
        // + 事件构造 —— "函数外 1.55ms" 的主嫌疑(它在 exec-main 打点之后)。
        let t_emit = prof.then(std::time::Instant::now);
        let ev = self.sample_and_emit(nt).await?;
        if let Some(t) = t_emit {
            owl_shared::log_info!("step-prof", "pos={pos} sample-and-emit={:?}", t.elapsed());
        }
        Ok(ev)
    }

    /// **跨会话合批 decode**(B5.1 M1;spec off / 单卡 / 无视图)。
    ///
    /// 语义:一次 `model_decode(T=B)` 前向 —— 每行一个会话的一步
    /// (KV 槽窗 `slots[]/kv_lens[]` + 页链 `bt[T,nb]` + GDN 行 `slots[b]`),
    /// 然后**逐行**采样/事件。判据入口在调度面(`StepAction::BatchDecode`),
    /// 本函数无决策权;任一行终局走既有 `sample_and_emit`(EOS/stop/预算)。
    ///
    /// 当前 = **eager 臂**(图族 M1b 另立):`eval_ops_env` 整模单树求值。
    pub(crate) async fn execute_batch_decode(
        &mut self,
        rows: Vec<crate::scheduler::RowSpec>,
    ) -> Result<TurnEvent> {
        debug_assert!(rows.len() >= 2, "BatchDecode 至少两行");
        self.hk.note_batch_step();
        let t_rows = rows.len();
        owl_shared::step_gate!("engine.batch").await;
        let t_step = std::time::Instant::now();

        // ── ① 页表:每行 = 会话真链(整表重写;T×nb×4B 极小)──
        let mut tables: Vec<Vec<u32>> = Vec::with_capacity(t_rows);
        for r in &rows {
            tables.push(self.bank.session(r.session_id)?.block_table.clone());
        }
        {
            let face = self.dev.graphs.session.face_mut();
            self.dev.pool.write_bt_batch(face, &tables).await?;
        }
        // TP2: 页表是两 rank 各一份设备副本（槽号相同）；只写 rank0 会让
        // peer 的批注意力读到上一步的旧表 ⇒ 输出分歧。批路必须同写。
        if let Some(p) = self.peer.as_mut() {
            let face = p.graphs.session.face_mut();
            p.pool.write_bt_batch(face, &tables).await?;
        }

        // ── ② 行槽([T];图臂按 max_batch 定形,真行数 = rows.len())──
        let t_pad = self.boot.cfg.knobs.max_batch.max(2);
        if t_rows > t_pad {
            return Err(ModelError::EngineInvariant {
                what: format!("合批行数 {t_rows} > 图定形 {t_pad}(调度面越界)"),
            });
        }
        // 假行 padding:token/pos/kv_len = 0;k slots/gdn slots = -1
        // (K0/GDN 核按负槽跳写;v2 注意力按 kv_len=0 早退)⇒ 不碰真状态。
        let mut ids_v = vec![0f32; t_pad];
        let mut pos = vec![0f32; t_pad];
        let mut slots_v = vec![-1f32; t_pad];
        let mut lens_v = vec![0f32; t_pad];
        let mut gslot_v = vec![-1f32; t_pad];
        for (i, r) in rows.iter().enumerate() {
            ids_v[i] = r.token as f32;
            pos[i] = r.pos as f32;
            slots_v[i] = r.kv_slot as f32;
            lens_v[i] = r.kv_len as f32;
            gslot_v[i] = r.gdn_slot as f32;
        }
        let need_logits = rows.iter().any(|r| {
            self.turns
                .active_by_id(r.turn)
                .map(|a| a.sampler_on)
                .unwrap_or(false)
        });

        // ── ③ 图臂优先(捕获成功时);否则 eager 整模单树 ──
        let (logits_all, tok_dev): (Option<Vec<f32>>, Option<Vec<f32>>) =
            if self.dev.graphs.batch.is_some() {
                let refs: [(&str, &[f32]); 5] = [
                    ("frontier", &ids_v),
                    ("pos", &pos),
                    ("kv_len", &lens_v),
                    ("kv_slot", &slots_v),
                    ("gdn_slot", &gslot_v),
                ];
                let g0 =
                    self.dev
                        .graphs
                        .batch
                        .as_mut()
                        .ok_or_else(|| ModelError::EngineInvariant {
                            what: "合批图缺席(判据漂移)".into(),
                        })?;
                match self.peer.as_mut() {
                    // 单卡：原路。
                    None => {
                        g0.step(&refs).await?;
                    }
                    // TP2：两 rank 的批图必须**同时**推进（图内含 allreduce；
                    // 只跑 rank0 会等 peer 的 AR 信号）。读数只取主 rank。
                    Some(p) => {
                        let g1 =
                            p.graphs
                                .batch
                                .as_mut()
                                .ok_or_else(|| ModelError::EngineInvariant {
                                    what: "TP 合批：peer 批图缺席(调度门失守)".into(),
                                })?;
                        let (r0, r1) = crate::exec::join2(g0.step(&refs), g1.step(&refs)).await;
                        r1?;
                        r0?;
                    }
                }
                let tok = g0.read_output_f32("token").await?;
                let logits = if need_logits {
                    Some(g0.read_output_f32("logits").await?)
                } else {
                    None
                };
                (logits, Some(tok))
            } else {
                // eager 臂(只喂真行;不 pad)
                let ids = TensorOps::from_host(Dtype::F32, vec![t_rows], &f32b(&ids_v[..t_rows]));
                let pos_t =
                    TensorOps::from_host(Dtype::F32, vec![1, t_rows], &f32b(&pos[..t_rows]));
                let slots_t =
                    TensorOps::from_host(Dtype::F32, vec![1, t_rows], &f32b(&slots_v[..t_rows]));
                let lens_t =
                    TensorOps::from_host(Dtype::F32, vec![1, t_rows], &f32b(&lens_v[..t_rows]));
                let gslot_t =
                    TensorOps::from_host(Dtype::F32, vec![t_rows], &f32b(&gslot_v[..t_rows]));
                let bt8 =
                    self.dev
                        .pool
                        .bt_batch_leaf()
                        .ok_or_else(|| ModelError::EngineInvariant {
                            what: "合批页表块未分配(max_batch 档位不一致)".into(),
                        })?;
                let scratch = self.dev.pool.batch_attn_v2_scratch().ok_or_else(|| {
                    ModelError::EngineInvariant {
                        what: "合批注意力 scratch 未分配(max_batch 档位不一致)".into(),
                    }
                })?;
                let kvs_step: Vec<KvBuffers> = self
                    .dev
                    .pool
                    .kv_caches()
                    .iter()
                    .enumerate()
                    .map(|(i, (k, v))| KvBuffers {
                        k_cache: k.clone(),
                        v_cache: v.clone(),
                        slots: slots_t.clone(),
                        kv_lens: lens_t.clone(),
                        block_tables: bt8.clone(),
                        int8: self.dev.pool.kv_int8_planes(i),
                    })
                    .collect();
                let gdns_step: Vec<GdnBuffers> = self
                    .dev
                    .pool
                    .gdn_caches()
                    .iter()
                    .map(|g| GdnBuffers {
                        conv_q: g.conv_q.clone(),
                        conv_k: g.conv_k.clone(),
                        conv_v: g.conv_v.clone(),
                        rec: g.rec.clone(),
                        slots: gslot_t.clone(),
                    })
                    .collect();
                let mut ctx = ForwardCtx::model_decode(
                    t_rows,
                    &pos_t,
                    &kvs_step,
                    &self.dev.boot.rope,
                    &gdns_step,
                );
                ctx.env = self.dev.env();
                ctx.attn_v2 = Some(scratch);
                ctx.v2_bt8 = Some(&bt8);
                let logits = self.dev.boot.model.forward(&ids, &ctx);
                let env = self.dev.env();
                let out = {
                    let face = self.dev.graphs.session.face_mut();
                    owl_models::interpreters::eval_ops_env(&logits, face, env, None).await?
                };
                let vocab = self.dev.boot.model.logits_vocab();
                let dt = logits.dtype();
                let esz = dt.size_bytes();
                let mut buf = vec![0u8; t_rows * vocab * esz];
                {
                    let face = self.dev.graphs.session.face_mut();
                    face.dtoh(&out, &mut buf).await?;
                }
                let v: Vec<f32> = match dt {
                    Dtype::F16 => buf
                        .chunks_exact(2)
                        .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                        .collect(),
                    Dtype::F32 => buf
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect(),
                    other => {
                        return Err(ModelError::Msg(format!(
                            "合批 decode:logits dtype {other:?} 无 host 解码面"
                        )))
                    }
                };
                (Some(v), None)
            };
        let vocab = self.dev.boot.model.logits_vocab();
        mrec("batch.step", t_step.elapsed());

        // ── ④ 逐行:推进账 → 采样 → 事件 ──
        let mut evs: Vec<TurnEvent> = Vec::with_capacity(t_rows);
        for (i, r) in rows.iter().enumerate() {
            self.turns.select(Some(r.turn));
            // 行账推进(与单行 execute_decode 同序:先 fed,再边界快照,再采样)
            self.turns.active_mut()?.fed += 1;
            let fed = self.turns.active()?.fed;
            let prompt_len = self.turns.active()?.prompt_ids.len();
            let page = self.dev.pool.geom.page;
            if self.dev.pool.geom.paged && page > 0 && fed.is_multiple_of(page) {
                let first = first_generation_boundary(fed, prompt_len, page);
                let (durability, role) = if first {
                    (
                        owl_store::SnapDurability::Durable,
                        owl_store::SnapRole::Tail,
                    )
                } else {
                    (
                        owl_store::SnapDurability::Transient,
                        owl_store::SnapRole::History,
                    )
                };
                self.capture_gdn_snap_tail(r.session_id, fed, &[], durability, true, true, role)
                    .await?;
            }
            // 逐行采样(采样档 = per-turn cfg/seed/惩罚历史;贪心 = host argmax)
            let (sampler_on, eff_sampler, seed, turn_id, step, history) = {
                let act = self.turns.active()?;
                let turn_id = act.id;
                let step = act.out.len() as u64;
                let seed = act
                    .seed
                    .unwrap_or_else(|| turn_id.wrapping_mul(0x9E3779B97F4A7C15));
                let tail = act.prompt_ids.len().saturating_sub(64);
                let history: Vec<u32> = act.prompt_ids[tail..]
                    .iter()
                    .chain(act.out.iter())
                    .copied()
                    .collect();
                (act.sampler_on, act.sampler, seed, turn_id, step, history)
            };
            let nt = if sampler_on {
                let all = logits_all
                    .as_ref()
                    .ok_or_else(|| ModelError::EngineInvariant {
                        what: "合批采样档缺 logits 回读(判据漂移)".into(),
                    })?;
                let mut row_logits = all[i * vocab..(i + 1) * vocab].to_vec();
                let mut rng = seed ^ step.wrapping_mul(0xBF58476D1CE4E5B9);
                crate::sampler::sample(&mut row_logits, &eff_sampler, &mut rng, &history)
            } else if let Some(tok) = tok_dev.as_ref() {
                // 图臂:设备逐行 argmax(零额外 D2H 面)
                tok[i] as u32
            } else {
                let all = logits_all
                    .as_ref()
                    .ok_or_else(|| ModelError::EngineInvariant {
                        what: "合批贪心档缺 logits(判据漂移)".into(),
                    })?;
                all[i * vocab..(i + 1) * vocab]
                    .iter()
                    .enumerate()
                    .fold((0usize, f32::NEG_INFINITY), |a, (j, &v)| {
                        if v > a.1 {
                            (j, v)
                        } else {
                            a
                        }
                    })
                    .0 as u32
            };
            owl_shared::log_debug!(
                "batch",
                "行{i} t{turn_id} pos={} slot={} gdn={} ⇒ {nt}",
                r.pos,
                r.kv_slot,
                r.gdn_slot
            );
            evs.push(self.sample_and_emit(nt).await?);
        }
        self.turns.select(None);
        // 事件:首个本步返回,其余入队(每 turn 内序由 push 顺序保持)
        let first = evs.remove(0);
        for e in evs {
            self.turns.pending_events.push_back(e);
        }
        Ok(first)
    }

    // ====================================================================
    // E5-M2:投机轮(哑草稿版;草稿 = 3 × anchor 重复)
    // 轮不变量:轮首 GDN = state@F-1(F = fed = anchor 位;anchor KV 未写
    // —— 由本轮行 0 补写),快照 = state@F-1。部分接受 → restore(不变量
    // 保持,pending 延续);全接受 → 状态直落 state@F+k = 下轮不变量。
    // ====================================================================

    /// GDN 状态格画像(首末层 conv_v/rec;owl_gdn_slot_profile 委托)
    pub(crate) async fn probe_gdn_dump(&mut self, gdn_slot: usize, step: u64) -> Result<()> {
        if step >= 6 {
            return Ok(());
        }
        let lines = {
            let face = self.dev.graphs.session.face_mut();
            self.dev.pool.gdn_slot_profile(face, gdn_slot, step).await?
        };
        for l in lines {
            // GDN 画像行(probes.gdn_dump 门内;行体自含格式,只挂 tag)
            owl_shared::log_debug!("gdn-dump", "{l}");
        }
        Ok(())
    }

    /// 采样 + 事件产出(Greedy;E3 设备 argmax,token id 直入)。
    /// eos 命中或预算尽 → Completed;否则 Token(delta = 解码文本增量)。
    pub(crate) async fn sample_and_emit(&mut self, nt: u32) -> Result<TurnEvent> {
        let turn_id = self.turns.active()?.id;
        {
            // 崩坏排查打点:首 token / EOS 事实(decode 与 spec 两路汇合)
            let bs = self.boot.seq;
            let first = self
                .turns
                .active()
                .map(|a| a.out.is_empty())
                .unwrap_or(false);
            if first {
                mfact(bs, "emit.first", nt as u64);
            }
            if self.boot.tok.is_eos(nt) {
                mfact(bs, "emit.eos", nt as u64);
            }
        }
        // ignore_eos(OpenAI 兼容;测速口径):EOS 只记账不终止
        let ignore_eos = self.turns.active().map(|a| a.ignore_eos).unwrap_or(false);
        if self.boot.tok.is_eos(nt) && !ignore_eos {
            return self.complete(crate::turn::FinishReason::Stop).await;
        }
        let budget_done = {
            let act = self.turns.active_mut()?;
            if act.first_token_ms.is_none() {
                act.first_token_ms = Some(crate::running::now_ms());
            }
            act.out.push(nt);
            // 生成 token 的位置 = `next_rope_pos`(连续,不产生新洞);leave-gap
            // 下它与 token 下标不同。
            act.positions.push([act.next_rope_pos; 3]);
            act.next_rope_pos = act.next_rope_pos.saturating_add(1);
            // `decoded` 由全量重解差分维护(delta 本步统一从 `emitted` 切片取,
            // 以便 stop 尾缓冲能回吐);返回值丢弃是有意的
            let _appended = decode_delta(&self.boot.tok, &act.out, &mut act.decoded);
            act.out.len() >= act.max_new
        };
        // ── stop 串(AGT-06;OpenAI `stop`)──
        // ① 命中:输出截断于停止串起点(prompt 里也不能多一个字节),
        //    本 turn 以 `Stop` 终止;
        // ② 未命中:**尾缓冲上界** —— 发出的文本不得含任一停止串的真前缀
        //    (否则半截停止串已流给客户端,命中时收不回来)。
        // 空 stop 列表 = 零额外开销(`safe_end` 直接返回全长)。
        let (delta, stop_hit) = {
            let act = self.turns.active_mut()?;
            let hit = if act.stop.is_empty() {
                None
            } else {
                act.stop
                    .iter()
                    .filter_map(|s| act.decoded.find(s.as_str()).map(|p| (p, s.clone())))
                    .min_by_key(|(p, _)| *p)
            };
            let start = floor_boundary(&act.decoded, act.emitted);
            let end = match &hit {
                Some((p, _)) => floor_boundary(&act.decoded, *p).max(start),
                None => safe_end(&act.decoded, &act.stop).max(start),
            };
            let out = act.decoded[start..end].to_string();
            act.emitted = end;
            if let Some((p, _)) = &hit {
                // 终了文本也要截断(Completed.text 不含停止串)
                act.trim_text_to = Some(*p);
            }
            (out, hit)
        };
        if let Some((_, s)) = stop_hit {
            // 事件序 = Token(若有回吐) → Completed(Stop);与预算尽同构
            owl_shared::log_debug!("engine", "turn {turn_id} 命中 stop 串 {:?},输出截断", s);
            let done_ev = self.complete(crate::turn::FinishReason::Stop).await?;
            if delta.is_empty() {
                return Ok(done_ev);
            }
            self.turns.pending_events.push_back(done_ev);
            return Ok(TurnEvent::Token {
                turn: turn_id,
                delta,
            });
        }
        if budget_done {
            // 末 token 也要作为 Token 事件发出 —— 否则 (a) usage.completion
            // 少 1(服务端按 Token 事件计数),(b) 流式丢末段文本(2026-10-13
            // 修:实测 max_tokens=64 时 usage 报 63)。事件序 = Token →
            // Completed(pending 队列先出,见 running::pump)
            let done_ev = self.complete(crate::turn::FinishReason::Length).await?;
            self.turns.pending_events.push_back(done_ev);
            return Ok(TurnEvent::Token {
                turn: turn_id,
                delta,
            });
        }
        Ok(TurnEvent::Token {
            turn: turn_id,
            delta,
        })
    }

    /// ⚙ diag:把"当前槽所在页"的 KV 字节 d2h 落盘(层 0 的 k 池;写者足迹取证)。
    /// 落 `/tmp/kv-{tag}.bin` + `/tmp/kv-meta.txt`(blk/off/hkv/hd/page/字节数)。
    async fn dump_kv_page(&mut self, sid: u64, kv_slot: u32, tag: &str) -> Result<()> {
        let d = &self.dev.pool.geom.dims;
        let page = self.dev.pool.geom.page;
        let (hkv, hd) = (d.hkv, d.hd);
        // fp8/int8 池 = 1B/元素(扁平 u8 账;int8 V 是 token-major int8);
        // f16 池 = 2B ✓。旧口径把 int8 当 f16 ⇒ 页字节翻倍、dump 越界。
        let esize = if self.dev.pool.geom.is_fp8() || self.dev.pool.geom.is_int8() {
            1
        } else {
            d.dtype.size_bytes()
        };
        let row_bytes = hkv * hd * esize;
        let blk = {
            let s = self.bank.session(sid)?;
            let p = (kv_slot as usize) / page;
            s.block_table.get(p).copied().unwrap_or(0)
        };
        let pool_leaf = self.dev.pool.kv_caches()[0].0.clone();
        let pool_id = match pool_leaf.op() {
            owl_models::ops::Op::Block { id } => *id,
            _ => return Ok(()),
        };
        let n = row_bytes * page;
        let face = self.dev.graphs.session.face_mut();
        // 记名(全量):KV 页 dump 探针的临时块(按 tag 区分调用点)
        let scratch = face
            .alloc(
                owl_iface::contract::Dtype::U32,
                n / 4,
                &format!("probe.kv_page.{tag}"),
            )
            .await?;
        let src =
            owl_iface::contract::Bytes::new(pool_id, n / 4, owl_iface::contract::Dtype::U32, 0);
        face.copy_block_at(&src, blk as usize * n, &scratch, 0, n)
            .await?;
        let mut buf = vec![0u8; n];
        face.dtoh(&scratch, &mut buf).await?;
        let _ = face.free(&[scratch.id]).await;
        std::fs::write(
            crate::probe_dump::probe_path(&format!("kv-{tag}.bin")),
            &buf,
        )
        .map_err(|e| owl_iface::contract::ModelError::Msg(format!("kv dump 落盘: {e}")))?;
        let meta = format!(
            "tag={tag} slot={kv_slot} blk={blk} off={} hkv={hkv} hd={hd} page={page} row_bytes={row_bytes} page_bytes={n}\n",
            kv_slot as usize % page
        );
        {
            use std::io::Write as _;
            let mut f = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(crate::probe_dump::probe_path("kv-meta.txt"))
                .map_err(|e| owl_iface::contract::ModelError::Msg(format!("kv meta: {e}")))?;
            f.write_all(meta.as_bytes())
                .map_err(|e| owl_iface::contract::ModelError::Msg(format!("kv meta 写: {e}")))?;
        }
        Ok(())
    }
}

impl<D: DeviceClient> crate::engine::RankDev<D> {
    /// **begin 设备半**(S4 ⑤-K3):GDN 重置 / 快照恢复 / 块表重写 ——
    /// 现役字段 = 当前 rank 束(peer 镜像时已换装)。零读数(TP 镜像块契约)。
    ///
    /// `restore_slot` = 快照**已就位**的槽号(host 侧 `snap_ensure_resident` 先做过
    /// store 层账/必要时回灌 —— 设备半只做 D2D 恢复,不碰 host 账)。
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
        } else if let (Some(key), Some(slot)) = (restore_key, restore_slot) {
            // 前缀命中:恢复边界快照到会话格(免重灌;GDN 态对齐)
            let face = self.graphs.session.face_mut();
            self.pool.restore_snap(face, gdn_slot, key, slot).await?;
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

    /// **eager verify 设备半**(P2.1-c,2026-10-19):旧 `RunningEngine::verify_forward`
    /// 的**逐字搬运**(仅 `self.dev.` → `self.`,宿主 `bt_chain` 改由调用方传入)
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
            let f32b = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };
            kv_caches
                .iter()
                .enumerate()
                .map(|(i, (k, v))| KvBuffers {
                    k_cache: k.clone(),
                    v_cache: v.clone(),
                    slots: TensorOps::from_host(Dtype::F32, vec![t], &f32b(&phys)),
                    kv_lens: TensorOps::from_host(
                        Dtype::F32,
                        vec![t],
                        &f32b(&((base + 1..=base + t).map(|v| v as f32).collect::<Vec<_>>())),
                    ),
                    block_tables: self.pool.bt_leaf_flat(),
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
        let f32b = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };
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
            Some(FiPrefillCtx {
                kcs: &fi_tensors.0,
                vcs: &fi_tensors.1,
                q_cu: &fi_tensors.2,
                indices: &fi_tensors.3,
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
        let logits = self.boot.model.embed.lm_head_matmul(&hview, &gguf);
        let rows: Vec<TensorOps> = (0..t)
            .map(|r| owl_models::ops::argmax_f32idx(&logits, vocab, r * vocab))
            .collect();
        let refs: Vec<&TensorOps> = rows.iter().collect();
        let mut root = TensorOps::call(owl_models::ops::SemanticKernel::Concat);
        // FIXME(2026-10-13,律 #1):`refs.get(i).unwrap_or(refs[0])` 在
        // `t < 8` 时**静默用第 0 行补齐** —— 若属"固定 8 行图族"的按设计补齐,
        // 应写成显式的 pad(并断言 t≥1);若属越界,静默回退会生成**错树**
        // 且极难查。当前语义未定谳,故先挂牌不改行为(改动可能误伤 pad 路径)。
        for i in 0..owl_models::kernel::CONCAT_ROWS_SLOTS {
            root = root.arg(refs.get(i).copied().unwrap_or(refs[0]));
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
        crate::exec::mrec("spec.fold.restore", t_restore.elapsed());
        crate::exec::mcnt("spec.fold.split", split as u64);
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
        crate::exec::mrec("spec.fold.replay", t_replay.elapsed());
        if fence && r.is_ok() {
            let t_fence = std::time::Instant::now();
            fg.face_mut().sync().await?;
            crate::exec::mrec("spec.fold.fence", t_fence.elapsed());
        }
        crate::exec::mrec("spec.fold.step", t_step.elapsed());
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
        Ok((tok, tokv, cand, logits))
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
            // 门 = `step_profile`(探针零副作用,见 `exec/spec.rs` 同名注)。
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
            let spec = self.pool.fi_plan_spec(1, ctx_pos + 1);
            // 哑输出块**归属本图**（session 图；不能跨图借块 —— 见 `fi_plan_out`）
            let out = self.graphs.session.fi_plan_out().await?;
            crate::engine::launch_fi_plan_sync(self.graphs.session.face_mut(), out, spec).await?;
        }
        self.graphs.session.step(refs).await
    }
}

#[cfg(test)]
mod first_generation_boundary_tests {
    use super::first_generation_boundary;

    #[test]
    fn first_generation_boundary_only_first_page_after_prompt() {
        // prompt 本身不算生成段；首个页边界才算。
        assert!(!first_generation_boundary(128, 128, 32));
        assert!(first_generation_boundary(129, 128, 32));
        assert!(first_generation_boundary(160, 128, 32));
        // 第二个页边界起不再升级为 Tail。
        assert!(!first_generation_boundary(192, 128, 32));
        // 非法页宽不误判。
        assert!(!first_generation_boundary(32, 0, 0));
    }
}
