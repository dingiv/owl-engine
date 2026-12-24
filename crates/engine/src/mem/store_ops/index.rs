//! **索引采集域**：B-0 块索引的 D2H / GPU Mean-K 采集。
//!
//! 这些方法直接落在 `impl<D> Engine<D>`；状态字段直接挂在 Engine 上。

use super::*;
use owl_models::Dtype;

impl<D: DeviceClient> Engine<D> {
    /// 登记一块扁平索引并把总字节事实报给 Store（容量账/报告面）。
    fn register_index_flat_checked(
        &mut self,
        hash: owl_store::ChainHash,
        flat: Vec<u16>,
    ) -> Result<()> {
        let ix = self.kvmem_index.as_mut().ok_or_else(|| {
            owl_iface::contract::ModelError::Msg(
                "选择层索引未注册(engine 应在 boot 挂接索引)".into(),
            )
        })?;
        ix.register_flat(hash, flat)?;
        let bytes = ix.bytes();
        self.store.report_index_bytes(bytes)?;
        Ok(())
    }

    /// **B-0 索引采集(批版)**(回读形态;§8.1 路 A;2026-10-20 批化+并行):
    /// 块边界新增的 N 块**一次 D2H** + **多线程 host 解码**,再逐块登记。
    ///
    /// 旧实现逐块 `dtoh_batch` + 单线程逐元素解码/逆 RoPE:27B/GGUF chunk1024
    /// 实测 **60 ms/边界**(32 块)—— 占 prefill 的 6%,且随 chunk 线性。
    /// 本版两条都不改语义:每块的 (层,头) 累加顺序与旧版**逐位相同**(线程按块
    /// 切分,块内循环不变);D2H 片序 = (块, 层)。
    ///
    /// - `items` = `(block_hash, logical_block, phys_page)`;
    /// - 幂等:已在索引账的块跳过(重复边界只会是重拍);
    /// - 关(缺省)= 调用方不调(零开销)。
    pub(crate) async fn collect_index_for_blocks(
        &mut self,
        items: &[(owl_store::ChainHash, usize, usize)],
    ) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        let Some(ix_geom) = self.kvmem_index.as_ref().map(|i| i.geometry()) else {
            return Ok(()); // 索引未注册(未开采集)
        };
        let (dim, layers, kv_heads) = ix_geom;
        let page = self.device.dev.pool.geom.page;
        let (hkv, hd) = (self.device.dev.pool.geom.dims.hkv, self.device.dev.pool.geom.dims.hd);
        if hd != dim || hkv != kv_heads {
            return Err(owl_iface::contract::ModelError::Msg(format!(
                "索引几何与池不符:index (dim={dim}, hkv={kv_heads}) ≠ pool (hd={hd}, hkv={hkv})"
            )));
        }
        // **池页格式从池实况取**(单源:`KvPageFormat::of_pool`)。
        // 行解码/scale 槽由 `KvPageCodec` 多态提供；调用点不写格式分支。
        let codec = crate::sched::KvPageFormat::of_pool(self.device.kv_dtype()).codec();
        let k_scale_elems = codec.k_scale_elems(page, hkv);
        let k_scale_bytes = k_scale_elems * std::mem::size_of::<u16>();
        let todo: Vec<&(owl_store::ChainHash, usize, usize)> = items
            .iter()
            .filter(|(h, _, _)| !self.kvmem_index.as_ref().is_some_and(|i| i.contains(*h)))
            .collect();
        if todo.is_empty() {
            return Ok(());
        }
        // INT8 Mean-K 暂无 GPU 块级核；走本函数的 host K+scale 回读路径。
        // （f16/fp8 保持既有 GPU 快路。）
        if self.boot.cfg.knobs.index_gpu && !self.device.is_int8() {
            return self
                .collect_index_gpu(&todo, dim, layers, kv_heads)
                .await;
        }
        let t_index = std::time::Instant::now();
        let page_bytes = codec.page_bytes(page, hkv, hd);
        let per_block_bytes = layers * page_bytes;
        // 一条批命令读完 N 块 × layers 层的 K 页(片序 = 块, 层)
        let mut pieces: Vec<(&owl_iface::contract::Bytes, usize, usize)> =
            Vec::with_capacity(todo.len() * layers);
        // INT8 的 K scale 与 K 页同序取回（普通格式槽数 = 0）。
        let mut scale_pieces: Vec<(&owl_iface::contract::Bytes, usize, usize)> =
            Vec::with_capacity(todo.len() * layers);
        for (_, _, phys) in &todo {
            for kv in self.device.dev.pool.kvs().iter().take(layers) {
                pieces.push((&kv.k_cache.0, *phys * page_bytes, page_bytes));
                if k_scale_bytes > 0 {
                    let Some(int8) = kv.int8.as_ref() else {
                        return Err(owl_iface::contract::ModelError::Msg(
                            "INT8 索引采集缺 K scale 平面".into(),
                        ));
                    };
                    scale_pieces.push((&int8.k_scale.0, *phys * k_scale_bytes, k_scale_bytes));
                }
            }
        }
        let all = {
            let face = self.device.dev.graphs.session.face_mut();
            face.dtoh_batch(&pieces).await?
        };
        let scale_all = if scale_pieces.is_empty() {
            Vec::new()
        } else {
            let face = self.device.dev.graphs.session.face_mut();
            face.dtoh_batch(&scale_pieces).await?
        };
        let scale_f32: Vec<f32> = scale_all
            .chunks_exact(2)
            .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect();
        // **cos/sin 表在主机线程取好**(位置 = 逻辑块;`Rope` 句柄不跨线程共享)
        let ropes: Vec<Vec<(Vec<f32>, Vec<f32>)>> = todo
            .iter()
            .map(|(_, blk, _)| {
                (0..page)
                    .map(|t| {
                        self.device
                            .dev
                            .boot
                            .rope
                            .cos_sin_at(blk * page + t)
                            .map(|(c, s)| (c.to_vec(), s.to_vec()))
                            .unwrap_or_default()
                    })
                    .collect()
            })
            .collect();
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 16)
            .min(todo.len());
        // 原子游标放在 scope **外**:scoped 线程借用它到 scope 结束
        let next = std::sync::atomic::AtomicUsize::new(0);
        let results: Vec<(usize, Vec<u16>)> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for _ in 0..n_threads {
                let (next, todo, all, ropes, scale_f32) = (&next, &todo, &all, &ropes, &scale_f32);
                handles.push(s.spawn(
                    move || -> Result<Vec<(usize, Vec<u16>)>> {
                        let mut local = Vec::new();
                        loop {
                            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if i >= todo.len() {
                                break;
                            }
                            let kbuf = &all[i * per_block_bytes..(i + 1) * per_block_bytes];
                            let mut collector =
                                crate::kvmem::MeanKCollector::new(dim, layers, kv_heads)?;
                            let mut row = vec![0.0f32; hd];
                            for li in 0..layers {
                                let lb = &kbuf[li * page_bytes..(li + 1) * page_bytes];
                                let sb = (i * layers + li) * k_scale_elems;
                                let scale = crate::sched::KvRowScale {
                                    k: &scale_f32[sb..sb + k_scale_elems],
                                    v: &[],
                                };
                                for t in 0..page {
                                    let Some((cos, sin)) = ropes[i].get(t) else {
                                        continue;
                                    };
                                    if cos.is_empty() {
                                        continue; // 位置超 rope 表(与旧版 `continue` 同)
                                    }
                                    for h in 0..hkv {
                                        codec.k_row(lb, &scale, t, h, hkv, hd, &mut row)?;
                                        collector.push_post_rope_halves(li, h, &row, cos, sin)?;
                                    }
                                }
                            }
                            local.push((i, collector.finish_flat()?));
                        }
                        Ok(local)
                    },
                ));
            }
            let mut acc = Vec::new();
            let mut err: Option<owl_iface::contract::ModelError> = None;
            for h in handles {
                match h.join() {
                    Ok(Ok(v)) => acc.extend(v),
                    Ok(Err(e)) => {
                        err.get_or_insert(e);
                    }
                    Err(_) => {
                        err.get_or_insert(owl_iface::contract::ModelError::Msg(
                            "索引采集线程 panic(设计外)".into(),
                        ));
                    }
                }
            }
            match err {
                Some(e) => Err(e),
                None => Ok(acc),
            }
        })?;
        // 顺序登记(身份 → 条目),与旧版同序
        let mut by_idx: Vec<Option<Vec<u16>>> =
            (0..todo.len()).map(|_| None).collect();
        for (i, e) in results {
            by_idx[i] = Some(e);
        }
        for (i, entries) in by_idx.into_iter().enumerate() {
            let (hash, _, _) = todo[i];
            self.register_index_flat_checked(
                *hash,
                entries.ok_or_else(|| {
                    owl_iface::contract::ModelError::Msg(format!("索引采集漏块:第 {i} 块无条目"))
                })?,
            )?;
        }
        let el = t_index.elapsed().as_secs_f64() * 1000.0;
        self.telemetry.sel.note_index(el);
        Ok(())
    }

    /// **B-0 索引采集（GPU 版；2026-10-23）**。
    ///
    /// 池内 K **不回读**：逐块 × 逐层发射 `owl_mean_k_block_{f16,fp8}`，
    /// 核内完成逆 RoPE + page 个 token 的 Mean-K 归约；D2H 只有
    /// `[blocks][layers][hkv][hd]` f16（27B 几何 = 32 KiB/块）。
    ///
    /// 辅助面（物理页号 + cos/sin）打成一个 U8 块一次上传，再用
    /// `BlockSlice` 切给核；输出块最后登记为 `out`（槽序契约 4）。
    pub(crate) async fn collect_index_gpu(
        &mut self,
        todo: &[&(owl_store::ChainHash, usize, usize)],
        dim: usize,
        layers: usize,
        kv_heads: usize,
    ) -> Result<()> {
        let page = self.device.dev.pool.geom.page;
        let (hkv, hd) = (self.device.dev.pool.geom.dims.hkv, self.device.dev.pool.geom.dims.hd);
        let half = self.device.dev.boot.rope.rotary_dim() / 2;
        if half == 0 || 2 * half > hd {
            return Err(ModelError::Msg(format!(
                "Mean-K 索引：rotary half={half} 与 head_dim={hd} 不自洽"
            )));
        }
        let n = todo.len();
        let fp8 = self.device.is_fp8();
        let entry = if fp8 {
            "owl_mean_k_block_fp8"
        } else {
            "owl_mean_k_block_f16"
        };
        // 池格式与索引几何必须同口径（f16 走 `__half`，bf16 尚未建臂）
        let per_block_elems = layers * kv_heads * dim;
        let out_elems = n * per_block_elems;
        let k_dtype = if fp8 { Dtype::U32 } else { Dtype::F16 };
        let k_layers: Vec<(u64, Dtype)> = self.device
            .dev
            .pool
            .kvs()
            .iter()
            .take(layers)
            .map(|kv| {
                let dt = kv.k_cache.0.dtype;
                (kv.k_cache.0.id, dt)
            })
            .collect();
        if k_layers.len() != layers {
            return Err(ModelError::Msg(format!(
                "Mean-K 索引：池层数 {} ≠ 索引层数 {layers}",
                k_layers.len()
            )));
        }
        for (id, dt) in &k_layers {
            if *dt != k_dtype {
                return Err(ModelError::Msg(format!(
                    "Mean-K 索引：层块 id={id} dtype={dt:?}，期望 {k_dtype:?}"
                )));
            }
        }
        let t_index = std::time::Instant::now();
        // 辅助块 = phys[n] u32 + cos[n*page*half] f32 + sin[n*page*half] f32
        let phys_bytes = n * 4;
        let rope_elems = n * page * half;
        let cos_off = phys_bytes;
        let sin_off = cos_off + rope_elems * 4;
        let aux_len = sin_off + rope_elems * 4;
        let mut aux = Vec::with_capacity(aux_len);
        for (_, _, phys) in todo {
            aux.extend_from_slice(&(*phys as u32).to_le_bytes());
        }
        let mut sin = Vec::with_capacity(rope_elems * 4);
        for (_, blk, _) in todo {
            for t in 0..page {
                let pos = blk * page + t;
                let Some((c, s)) = self.device.dev.boot.rope.cos_sin_at(pos) else {
                    return Err(ModelError::Msg(format!(
                        "Mean-K 索引：rope 表不含位置 {pos}（表长 {}）",
                        self.device.dev.boot.rope.max_pos()
                    )));
                };
                for v in c {
                    aux.extend_from_slice(&v.to_le_bytes());
                }
                for v in s {
                    sin.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        aux.extend_from_slice(&sin);
        let face = self.device.dev.graphs.session.face_mut();
        let aux_b = face
            .htod_async(Dtype::U8, &vec![aux_len], &aux, "kvmem.index.aux")
            .await?;
        let out_b = match face
            .alloc_uninit(Dtype::F16, out_elems, "kvmem.index.mean_k")
            .await
        {
            Ok(b) => b,
            Err(e) => {
                if let Err(fe) = face.free(&[aux_b.id]).await {
                    return Err(ModelError::Msg(format!(
                        "Mean-K 索引：输出分配失败 {e}；辅助块释放失败 {fe}"
                    )));
                }
                return Err(e);
            }
        };
        let src = owl_models::kernel::source(entry).to_string();
        let launch_res: Result<()> = async {
            for (layer, (id, dt)) in k_layers.iter().enumerate() {
                let msg = owl_iface::contract::LaunchMsg {
                    kernel: owl_iface::contract::KernelSource {
                        name: entry.to_string(),
                        source: src.clone(),
                    },
                    args: vec![
                        owl_iface::contract::Arg::block(*id, *dt, 1),
                        owl_iface::contract::Arg::block_slice(
                            aux_b.id,
                            cos_off as u64,
                            rope_elems as u64,
                            Dtype::F32,
                            2,
                        ),
                        owl_iface::contract::Arg::block_slice(
                            aux_b.id,
                            sin_off as u64,
                            rope_elems as u64,
                            Dtype::F32,
                            2,
                        ),
                        owl_iface::contract::Arg::block_slice(aux_b.id, 0, n as u64, Dtype::U32, 1),
                        owl_iface::contract::Arg::I32(page as i32),
                        owl_iface::contract::Arg::I32(hkv as i32),
                        owl_iface::contract::Arg::I32(hd as i32),
                        owl_iface::contract::Arg::I32(half as i32),
                        owl_iface::contract::Arg::I32(layer as i32),
                        owl_iface::contract::Arg::I32(layers as i32),
                        owl_iface::contract::Arg::block(out_b.id, Dtype::F16, 2),
                    ],
                    grid: (n as u32, hkv as u32, 1),
                    block: (hd as u32, 1, 1),
                    shared_mem: 0,
                    out_elems,
                };
                let got = face.launch(msg).await?;
                if got.id != out_b.id {
                    return Err(ModelError::Msg(format!(
                        "Mean-K 索引：发射回执输出块 {} ≠ 预期 {}",
                        got.id, out_b.id
                    )));
                }
            }
            Ok(())
        }
        .await;
        let dtoh_res = match launch_res {
            Ok(()) => {
                let mut bytes = vec![0u8; out_elems * 2];
                face.dtoh(&out_b, &mut bytes).await.map(|()| bytes)
            }
            Err(e) => Err(e),
        };
        let free_res = face.free(&[aux_b.id, out_b.id]).await;
        let bytes = match (dtoh_res, free_res) {
            (Ok(b), Ok(())) => b,
            (Ok(_), Err(fe)) => return Err(fe),
            (Err(e), Ok(())) => return Err(e),
            (Err(e), Err(fe)) => {
                return Err(ModelError::Msg(format!(
                    "Mean-K 索引：采集失败 {e}；且 scratch 释放失败 {fe}"
                )))
            }
        };
        if bytes.len() != out_elems * 2 {
            return Err(ModelError::Msg(format!(
                "Mean-K 索引：回读 {}B ≠ {out_elems}×2B",
                bytes.len()
            )));
        }
        let mut off = 0usize;
        for (hash, _, _) in todo {
            let end = off + per_block_elems * 2;
            let flat: Vec<u16> = bytes[off..end]
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            self.register_index_flat_checked(*hash, flat)?;
            off = end;
        }
        let el = t_index.elapsed().as_secs_f64() * 1000.0;
        self.telemetry.sel.note_index(el);
        Ok(())
    }
}
