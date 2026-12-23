//! DMA 收割臂(htod/dtoh/pinned 码头/分块流水)。码头池化(S1)、
//! COMPUTE 排空纪律(塔零案定谳)集中于此。`impl GpuServer` 跨文件
//! (server 巨石拆分 P1.4,2026-10-03)。

use super::*;

/// swap 腿的分相计时出口(唯一;`harvest.rs` 内共用)。
///
/// 为什么要有它:`select.rec.out_swap` 把「D2H 入队 → 流完成 → host `conn.put` →
/// ack」全包在一段里,引擎侧只看到 634ms/次的尖峰,分不清是 PCIe 慢还是宿主拷贝慢。
/// 两个 tag 相加 ≈ 引擎段,可用于判断杠杆该落在哪一侧。
fn swap_phase(tag: &'static str, t0: std::time::Instant) {
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    if !(ms.is_finite() && ms >= 0.0) {
        return;
    }
    owl_shared::metrics::with_metrics_store(|s| {
        s.timer_record_tag(
            tag,
            std::time::Duration::from_secs_f64(ms / 1000.0),
            file!(),
            line!(),
        );
    });
}

impl GpuServer {
    /// **notify 失败留痕**(2026-10-15 审查补):`launch_host_function` 失败 =
    /// 回执断链 —— 旧实现三处 `ack.take().unwrap()` 必 panic(server 线程猝死
    /// ⇒ 引擎死),一处 `let _ = e` 让客户端 future **永挂**。现在统一:失败
    /// 回执走 `Arc<Mutex<Option<Ack>>>` cell(与闭包二选一原子成立),并在此
    /// 留 counter + LVL_ERROR(不再静默)。
    fn notify_failed(&self, what: &str, e: &ModelError) {
        owl_shared::counter_inc!("srv.notify_fail");
        self.sink.logf(
            owl_shared::log::LVL_ERROR,
            "srv",
            format_args!("{what} notify 失败(回执断链): {e:?}"),
        );
    }

    /// srv.seg.htod 分相(与客户端同名段对账;差值 = 管道/等待)
    pub(super) fn handle_htod(
        &mut self,
        data: Vec<u8>,
        name: String,
        stream_id: u8,
        ack: Ack<Result<Bytes, ModelError>>,
    ) {
        let t0 = std::time::Instant::now();
        self.handle_htod_inner_on(data, &name, stream_id, ack);
        self.sink.timer("srv.seg.htod", t0.elapsed());
    }

    /// [`Self::handle_htod_inner`] 的**落点流可选**版(2026-10-17):参数面
    /// (解释器的 `from_host` 叶子)走 COMPUTE ⇒ 与消费它的发射同流 FIFO。
    pub(super) fn handle_htod_inner_on(
        &mut self,
        data: Vec<u8>,
        name: &str,
        stream_id: u8,
        ack: Ack<Result<Bytes, ModelError>>,
    ) {
        let mut ack = Some(ack);
        let n = data.len();
        let stream = match self.ctx().stream(stream_id as u64) {
            Ok(s) => s.clone(),
            Err(e) => return ack.take().unwrap().send(Err(e)),
        };
        // 硬预算(与 alloc 同一条闸;权重/图像上传块也吃设备内存)。
        // `vram_guard_with_reclaim` 在拒绝前会 trim 池缓存 —— 图像上传
        // 60MiB 这类“池里明明有 free 页”的路径不能再直接拒。
        if let Err(e) = self.vram_guard_with_reclaim(n) {
            self.sink.logf(
                owl_shared::log::LVL_WARN,
                "vram-budget",
                format_args!("硬预算拒发 htod {n}B:{e}"),
            );
            return ack
                .take()
                .unwrap_or_else(|| unreachable!("ack 刚取过"))
                .send(Err(e));
        }
        match self.try_htod(&stream, &data, name) {
            Ok((id, buf)) => {
                // **跨流依赖律**（2026-12-18）：H2d 面写入新块 ⇒ 记账，消费方
                // 解析该块指针时自动补事件等待（捕获期拒）。
                if stream_id as u64 == crate::state::STREAM_H2D {
                    if let Err(e) = self.ctx().note_h2d_write(id) {
                        self.notify_failed("htod", &e);
                    }
                }
                // 发射账:上传**落定**记 id + 设备地址(A13 类"跨流 UAF"的钥匙:
                // 该地址的 COMPUTE 读者是否在本次落定**之前**就已发射)
                if let Some(tr) = self.trace.as_ref() {
                    let ptr = self
                        .ctx()
                        .block_ptr(id, &stream)
                        .map(|(p, _)| p)
                        .unwrap_or(0);
                    tr.push(
                        crate::trace::TraceEntry::new("htod_landed", "h2d")
                            .bytes(n)
                            .id(id)
                            .ptrs([ptr]),
                    );
                }
                // 码头随 finish 存活至搬运完成后归还池(派发线程执行)。
                // ack 住 cell:闭包投递与失败回执**二选一**原子成立
                // (旧 `let mut cb_ack = ack.take()` + 错误分支 `ack.take().unwrap()`
                //  = 必 panic;2026-10-15 审查定谳)
                let ack_cell = std::sync::Arc::new(std::sync::Mutex::new(ack.take()));
                let pool = self.pool.clone();
                let cell = ack_cell.clone();
                let finish: Finish = Box::new(move || {
                    pool.put(buf);
                    if let Some(a) = cell.lock().unwrap_or_else(|p| p.into_inner()).take() {
                        // 事实面由客户端按 (dtype, shape) 定形(`htod` 回执后 patch);
                        // 服务端此处只给**句柄**(字节口径 U8 + rank 0 = 未定形)
                        a.send(Ok(Bytes::new(id, n, Dtype::U8, 0)));
                    }
                });
                let t_notify = std::time::Instant::now();
                let r_notify = self.notify(&stream, finish);
                // **谁在等**：`notify` 是流回调 ⇒ ack 落点 = 该流排到本条命令处为止
                // 的**全部前序工作**。COMPUTE 流上排着的核（含跨卡自旋）都算进来。
                self.sink.timer("srv.htodc.notify", t_notify.elapsed());
                if let Err(e) = r_notify {
                    if let Some(a) = ack_cell.lock().unwrap_or_else(|p| p.into_inner()).take() {
                        a.send(Err(e.clone()));
                    }
                    self.notify_failed("htod", &e);
                }
            }
            Err(e) => ack.take().unwrap().send(Err(e)),
        }
    }

    /// htod issue 相(非阻塞):设备块 + pinned 码头 + 异步 memcpy。
    /// 返回 (块 id, 码头) —— 码头随 finish 存活至搬运完成。
    pub(super) fn try_htod(
        &mut self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        data: &[u8],
        name: &str,
    ) -> Result<(u64, Box<dyn owl_iface::contract::PinnedRegion + Send>), ModelError> {
        let n = data.len();
        // 1. 设备块(流序 malloc;未初始化;字节口径)
        let dst = unsafe { stream.alloc::<u8>(n) }
            .map_err(|e| ModelError::Msg(format!("htod alloc: {e:?}")))?;
        let id = self.ctx_mut().new_block(dst, name);
        // **live 音账**(2026-10-28 review M1):`htod` 也是一次块出生 —— 与
        // `handle_alloc` 同律记账。原先只 `new_block` 不记账，而 `free_blocks`
        // 对 Owned 块**无条件**减 ⇒ 这些块被释放时 live 被多减（可致负数），
        // 进而把 `Engine::run` 的“权重字节”算低：NVFP4 档实测少 ~2 GB
        // （源 8.41 GB → 应付 3.3 GB，账上只有 1.25 GB），**而那个数决定 KV
        // 池余量** —— 即显存超分风险。同时它也把 `vram_guard` 的真实占用
        // 报低了一个 htod 量级。
        owl_shared::vram::live_add(n as i64);
        self.vram.live_add(n as i64);
        // 2. pinned 码头 + 异步 memcpy(流序;host 侧必须 pinned 才真异步)。
        //    码头池化(2026-09-26 尾批:原每次 malloc_host 新分配,大权重
        //    锁页分配是装载耗时大头;finish 回调归还池)
        let mut buf: Box<dyn owl_iface::contract::PinnedRegion + Send> = match self.pool.take(n) {
            Some(b) => b,
            None => Box::new(Staging::alloc(n, "try_htod")?),
        };
        buf.slice_bytes_mut()[..n].copy_from_slice(data);
        // **清零序**(2026-10-16):H2D 写入设备块前,先等该块的 `alloc{zero}` memset
        // 落地 —— 两流无序时晚到的 memset 会抹掉刚落地的搬运(实测 A_log 32B)。
        self.ctx_mut().wait_zeroing(id, STREAM_H2D)?;
        let (dptr, _) = self.ctx().block_ptr(id, stream)?;
        // 池块容量 ≥ 请求:DMA 长度必须截到 n(越界写设备块 = INVALID_VALUE)
        unsafe { memcpy_htod_async(dptr, &buf.as_bytes()[..n], stream.cu_stream()) }
            .map_err(|e| ModelError::Msg(format!("htod async: {e:?}")))?;
        // 诊断开关(OWL_LAUNCH_SYNC=1):DMA 后同步归因(H2D 错误平时
        // 无条件 Ok 回执,sticky 晚冒 —— 2026-09-27 排查补)
        if self.diag.sync_at(owl_shared::config::sync_bit::HTOD) {
            stream
                .synchronize()
                .map_err(|e| ModelError::Msg(format!("htod-sync(n={n}): {e:?}")))?;
        }
        Ok((id, buf))
    }

    /// 分配 pinned 租约：池优先，miss 才 cudaHostAlloc。
    /// 不填零（2026-09-26 装载定谳）：租约语义 = 调用方整块覆写后再按
    /// len_bytes DMA，填零纯属 server 单线程上的双倍带宽税。
    pub(super) fn handle_alloc_pinned(
        &mut self,
        bytes: usize,
        name: String,
        ack: Ack<Result<Box<dyn owl_iface::contract::PinnedRegion + Send>, ModelError>>,
    ) {
        // 池取（内部单次加锁；容量 ≥ 请求即命中，逻辑长度由调用方界定）
        if let Some(b) = self.pool.take(bytes) {
            // 容量不可截，整块交出（调用方只用前 bytes）
            owl_shared::counter_inc!("srv.pinned_hit");
            ack.send(Ok(b));
            return;
        }
        // miss 才 cudaHostAlloc（页锁定；大块 ~300ms —— 装载期主要成本之一）
        owl_shared::counter_inc!("srv.pinned_miss");
        owl_shared::counter_add!("srv.pinned_miss_bytes", bytes as u64);
        match owl_shared::timer_scope!("srv.pinned_alloc", Staging::alloc(bytes, &name)) {
            Ok(s) => ack.send(Ok(Box::new(s))),
            Err(e) => ack.send(Err(e)),
        }
    }

    /// **staging 池预热**(2026-10-27):按 `seg` 切桶,补到 `bytes` 总量。
    ///
    /// 已够就跳过 —— 幂等(重复调用零成本)。返回 (新建桶数, 现有桶数)。
    pub(super) fn handle_pinned_prewarm(
        &mut self,
        bytes: usize,
        seg: usize,
        ack: Ack<Result<(usize, usize), ModelError>>,
    ) {
        let seg = if seg == 0 { super::STAGE_SEG } else { seg };
        let want = bytes.div_ceil(seg);
        let t0 = std::time::Instant::now();
        let have = self.pool.count_ge(seg);
        let mut made = 0usize;
        for _ in have..want {
            match Staging::alloc(seg, "prewarm") {
                Ok(s) => {
                    self.pool.put(Box::new(s));
                    made += 1;
                }
                Err(e) => return ack.send(Err(e)),
            }
        }
        owl_shared::counter_add!("srv.pinned_prewarm_buckets", made as u64);
        owl_shared::counter_add!("srv.pinned_prewarm_bytes", (made * seg) as u64);
        let _ = t0;
        ack.send(Ok((made, have)))
    }

    /// 上传租约(命令壳):`enqueue_upload_pinned` + 回执
    pub(super) fn handle_upload_pinned(
        &mut self,
        buf: Box<dyn owl_iface::contract::PinnedRegion + Send>,
        dst: Bytes,
        offset_bytes: usize,
        len_bytes: usize,
        stream_id: u8,
        ack: Ack<Result<(), ModelError>>,
    ) {
        ack.send(self.enqueue_upload_pinned_on(
            stream_id as u64,
            buf,
            dst,
            offset_bytes,
            len_bytes,
        ));
    }

    /// **上传核心**(只入队 DMA + 登记租约归还;不 ack)—— 复合命令
    /// `UploadAndLaunch` 与命令壳共用(mutual: 单机制,无第二套上传路径)。
    /// 落点流由调用方给:`STREAM_COMPUTE` = 参数面(与消费核同流),
    /// `STREAM_H2D` = 大批量装载面。**不设无流包装** —— 单一拼写
    /// (2026-10-17 审查:原 `enqueue_upload_pinned`/`handle_htod_inner` 两个
    /// legacy 包装已无调用者,删;H2D 面在各自调用点显式指名)。
    /// 同上,但**指定流**(复合命令 `UploadAndLaunch` 用:把搬运放在**消费它的
    /// 那条流**上 ⇒ 单流硬件保序,零事件零栅栏 —— 见 server 侧复合处理体)
    pub(super) fn enqueue_upload_pinned_on(
        &mut self,
        stream_id: crate::state::StreamId,
        buf: Box<dyn owl_iface::contract::PinnedRegion + Send>,
        dst: Bytes,
        offset_bytes: usize,
        len_bytes: usize,
    ) -> Result<(), ModelError> {
        let stream = {
            let s = self.ctx().stream(stream_id)?;
            s.clone()
        };
        // **清零序**(同 try_htod 注):目标块可能是 alloc{zero} 刚给的
        self.ctx_mut().wait_zeroing(dst.id, stream_id)?;
        let dptr_base = match self.ctx().block_ptr(dst.id, &stream) {
            Ok((p, _)) => p,
            Err(e) => return Err(e),
        };
        // 边界校验(2026-10-15 补口;装载期流式写权重走本路)
        if let Err(e) = self
            .ctx()
            .check_range(dst.id, offset_bytes, len_bytes, "upload-pinned")
        {
            self.pool.put(buf);
            return Err(e);
        }
        // 计时用 `timer_scope!`(作用域表达式形态):非 perf 档宏展开 = 原表达式
        // ⇒ 不再有"变量只在 debug/perf 被读"的 unused 告警,也不再白读一次时钟
        // (2026-10-17 审查:原 `let t_dma = Instant::now(); … timer_record!` 在
        //  release 档既告警又白付一次 clock_gettime)。
        let dma = owl_shared::timer_scope!("srv.dma_enqueue", unsafe {
            memcpy_htod_async(
                dptr_base + (offset_bytes as u64),
                &buf.as_bytes()[..len_bytes],
                stream.cu_stream(),
            )
        });
        owl_shared::counter_add!("srv.dma_bytes", len_bytes as u64);
        if let Err(e) = dma {
            // 建场失败:未入队任何 DMA,finish 不得投递 —— 租约回池 + 返回错误
            let e = ModelError::Msg(format!("upload_pinned async: {e:?}"));
            self.pool.put(buf);
            return Err(e);
        }
        // **跨流依赖律**（2026-12-18）：记账必须在 **DMA 已入队之后** ——
        // 事件只覆盖"记录当刻之前已入队"的工作，记早了等于没记（消费者等到的
        // 事件不含这次搬运 ⇒ 照样读到未落地内存）。落 COMPUTE 面 = 与消费同流
        // FIFO，无需记账。捕获期记账会被响亮拒（图内表达不了跨流 wait）。
        if stream_id == crate::state::STREAM_H2D {
            if let Err(e) = self.ctx().note_h2d_write(dst.id) {
                self.pool.put(buf);
                return Err(e);
            }
        }
        // 异步语义(F5 尾批,用户裁决):入队即回执 —— DMA 完成由调用方
        // 的显式 sync 栅栏兜底;finish 只归还租约入池(页锁定代价不再
        // 逐块支付,池真正转起来)。
        let cell = std::sync::Arc::new(std::sync::Mutex::new(Some(buf)));
        let cell2 = cell.clone();
        let pool = self.pool.clone();
        let pool_err = self.pool.clone();
        let finish: Finish = Box::new(move || {
            let buf = cell2.lock().unwrap().take().unwrap();
            pool.put(buf);
        });
        if let Err(e) = self.notify(&stream, finish) {
            // notify 失败:finish 未投递,租约回收入池(ack 已回,
            // DMA 未发生 —— 块内容缺失由调用方末端 sync 后自查/重试兜底)
            if let Some(buf) = cell.lock().unwrap().take() {
                pool_err.put(buf);
                self.sink.logf(
                    owl_shared::log::LVL_DEBUG,
                    "srv",
                    format_args!("upload notify 失败: {e:?}"),
                );
            }
        }
        Ok(()) // 入队即返回(DMA 完成由调用方栅栏/事件序兜底)
    }

    /// 分块写入已 alloc 的块(流式装载):pinned 码头 + memcpyAsync
    /// 到 dst+offset;完成回调回执
    /// 批量分块写入(S1):逐写池化码头 + H2D 流序 memcpy,末尾单
    /// notify —— 一命令一往返,保序协议不变(ack = 全部写完)
    pub(super) fn handle_htod_chunks(
        &mut self,
        writes: Vec<(u64, usize, Vec<u8>)>,
        stream_id: u8,
        ack: Ack<Result<(), ModelError>>,
    ) {
        let mut ack = Some(ack);
        let stream = match self.ctx().stream(stream_id as u64) {
            Ok(s) => s.clone(),
            Err(e) => return ack.take().unwrap().send(Err(e)),
        };
        let mut pending: Vec<Box<dyn owl_iface::contract::PinnedRegion + Send>> =
            Vec::with_capacity(writes.len());
        for (block, offset_bytes, data) in &writes {
            // 边界校验(2026-10-15 补口;S1 批量分块写:decode 每步装填)
            if let Err(e) = self
                .ctx()
                .check_range(*block, *offset_bytes, data.len(), "htod-chunks")
            {
                for b in pending {
                    self.pool.put(b);
                }
                return ack.take().unwrap().send(Err(e));
            }
            // **清零序**(2026-10-16):见 try_htod 注(写前等该块 memset;
            // 2026-10-17:等待的**落点流 = 命令自述流** —— 参数面走 COMPUTE)
            if let Err(e) = self.ctx_mut().wait_zeroing(*block, stream_id as u64) {
                for b in pending {
                    self.pool.put(b);
                }
                return ack.take().unwrap().send(Err(e));
            }
            let dptr_base = match self.ctx().block_ptr(*block, &stream) {
                Ok((p, _)) => p,
                Err(e) => {
                    for b in pending {
                        self.pool.put(b);
                    }
                    return ack.take().unwrap().send(Err(e));
                }
            };
            let mut staging: Box<dyn owl_iface::contract::PinnedRegion + Send> =
                match self.pool.take(data.len()) {
                    Some(b) => b,
                    None => match Staging::alloc(data.len(), "htod_chunks") {
                        Ok(s) => Box::new(s),
                        Err(e) => {
                            for b in pending {
                                self.pool.put(b);
                            }
                            return ack.take().unwrap().send(Err(e));
                        }
                    },
                };
            staging.slice_bytes_mut()[..data.len()].copy_from_slice(data);
            if let Err(e) = unsafe {
                memcpy_htod_async(
                    dptr_base + (*offset_bytes as u64),
                    &staging.as_bytes()[..data.len()],
                    stream.cu_stream(),
                )
            }
            .map_err(|e| ModelError::Msg(format!("htod chunks async: {e:?}")))
            {
                pending.push(staging);
                for b in pending {
                    self.pool.put(b);
                }
                return ack.take().unwrap().send(Err(e));
            }
            pending.push(staging);
        }
        // **跨流依赖律**（2026-12-18）：记账必须在**全部 memcpy 入队之后**
        // （事件只覆盖记录当刻之前入队的工作；记早了消费者等不到这次搬运）。
        if stream_id as u64 == crate::state::STREAM_H2D {
            for (block, _, _) in &writes {
                if let Err(e) = self.ctx().note_h2d_write(*block) {
                    return ack.take().unwrap().send(Err(e));
                }
            }
        }
        // **回放档：入队即回执**（2026-12-08 图间气泡定位）。
        // memcpy 已按命令序 enqueue 到 `stream`，紧随其后的 GraphLaunch
        // 同流 FIFO ⇒ 图必读到写完的槽。旧实现把 ack 挂在 copy 完成
        // notify 上，而 copy 排在上一张图后面 ⇒ 每轮 `fill_slots` 强制
        // 排空前一张图（`spec.verify.pre.launch` 2.89ms/轮）。
        //
        // 捕获窗/首建图档保留旧语义：H2D memcpy 节点引用 staging host
        // 缓冲，缓冲生命周期跟图走。用 graph_count=0 作为“尚无已建图
        // （正向捕获）”的闸；回放期 graph_count>0。
        // 只对 COMPUTE 流回放期放开：输入槽与紧随的 GraphLaunch 同流 FIFO。
        // H2D 流/装载面仍保持“写完才回执”的原契约。
        // **判据补第三条**（2026-12-18 多流审计）：早回执的论证是"紧随其后的
        // GraphLaunch **同流** FIFO" —— 图发射跟**路由**走。路由在支流时，
        // 拷贝在 COMPUTE、图在 AUX ⇒ 论证不成立（会读半块），必须回到晚回执。
        let early_ack = !self.ctx().capture_stream()
            && self.ctx().graph_count() > 0
            && stream_id == crate::state::STREAM_COMPUTE as u8
            && self.ctx().route_is_compute();
        if early_ack {
            if let Some(a) = ack.take() {
                a.send(Ok(()));
            }
        }
        let ack_cell = if early_ack {
            None
        } else {
            Some(std::sync::Arc::new(std::sync::Mutex::new(ack.take())))
        };
        let pool = self.pool.clone();
        let finish: Finish = Box::new(move || {
            for b in pending {
                pool.put(b);
            }
            if let Some(cell) = ack_cell {
                if let Some(a) = cell.lock().unwrap_or_else(|p| p.into_inner()).take() {
                    a.send(Ok(()));
                }
            }
        });
        if let Err(e) = self.notify(&stream, finish) {
            self.notify_failed("htod_chunks", &e);
        }
    }

    /// **零拷贝 H2D（借用直发 + 同步回执）**（2026-12-13）。
    ///
    /// 契约：`host_ptr..host_ptr+len` 在**本函数返回前**有效（调用方 await 本命令；
    /// 服务端在 ack 前 `cuStreamSynchronize`，故回执即"已读完"）。
    #[allow(clippy::too_many_arguments)]
    /// **批量零拷贝 H2D**（2026-12-19）：`(block, off, host_ptr, len)` 逐条
    /// `memcpyHtoDAsync`，一次 ack。语义与 [`Self::handle_htod_raw`] 的
    /// `sync=false` 档一致（借用契约转给调用方；装载期源 = mmap 常驻页）。
    ///
    /// 为什么批量：K=E 专家直种每层 9 段 × 256 个 expert 切片 = 2304 发；
    /// 逐发 IPC 往返会把 8.3 GB/s 的裸 DMA 拖到 3 GB/s。
    pub(super) fn handle_htod_raw_chunks(
        &mut self,
        writes: Vec<(u64, usize, usize, usize)>,
        stream_id: u8,
        ack: Ack<Result<(), ModelError>>,
    ) {
        let stream = match self.ctx().stream(stream_id as u64) {
            Ok(s) => s.clone(),
            Err(e) => return ack.send(Err(e)),
        };
        let t_enq = std::time::Instant::now();
        // **同命令内按块去重 + CUDA 13 批量拷贝**（2026-12-23）：专家换槽一次
        // 256 expert ×9 段 = 2304 条，指向 9×touched_layer 个块。旧循环逐条
        // check_range/wait_zeroing/block_ptr，且每条一次 `cuMemcpyHtoDAsync`
        // ——主机侧 ~10µs/发 = 23ms，全落在轮间自适应。这里每块只查一次，
        // 然后用 `cuMemcpyBatchAsync_v2` 一个 API 提交整批（同流 FIFO 不变）。
        let mut cache: std::collections::HashMap<u64, (u64, usize)> =
            std::collections::HashMap::new();
        let mut h2d_blocks: Vec<u64> = Vec::new();
        let mut dsts: Vec<u64> = Vec::with_capacity(writes.len());
        let mut srcs: Vec<u64> = Vec::with_capacity(writes.len());
        let mut sizes: Vec<usize> = Vec::with_capacity(writes.len());
        for (done, (block, offset_bytes, host_ptr, len_bytes)) in writes.iter().enumerate() {
            if *host_ptr == 0 || *len_bytes == 0 {
                return ack.send(Err(ModelError::Msg(format!(
                    "htod_raw_chunks: 第 {done} 条 host_ptr/len 非法（空指针或零长）"
                ))));
            }
            let (dptr, block_bytes) = match cache.get(block).copied() {
                Some(hit) => hit,
                None => {
                    let blen = match self.ctx().block_len(*block) {
                        Ok(n) => n,
                        Err(e) => {
                            return ack.send(Err(ModelError::Msg(format!(
                                "[htod-raw-chunks-arg] id={block} :: {e}"
                            ))))
                        }
                    };
                    // 清零序（与 htod_raw 同律：写前等该块 memset；同块一次够）。
                    if let Err(e) = self.ctx_mut().wait_zeroing(*block, stream_id as u64) {
                        return ack.send(Err(e));
                    }
                    let p = match self.ctx().block_ptr(*block, &stream) {
                        Ok((p, _)) => p,
                        Err(e) => return ack.send(Err(e)),
                    };
                    cache.insert(*block, (p, blen));
                    if stream_id as u64 == crate::state::STREAM_H2D {
                        h2d_blocks.push(*block);
                    }
                    (p, blen)
                }
            };
            if *offset_bytes > block_bytes
                || *len_bytes > block_bytes.saturating_sub(*offset_bytes)
            {
                return ack.send(Err(ModelError::Msg(format!(
                    "[htod-raw-chunks-arg] id={block} 越界:offset={} + len={} > block_len={block_bytes}",
                    *offset_bytes, *len_bytes
                ))));
            }
            dsts.push(dptr + *offset_bytes as u64);
            srcs.push(*host_ptr as u64);
            sizes.push(*len_bytes);
        }
        let count = dsts.len();
        if count > 0 {
            use cudarc::driver::sys::{
                cuMemcpyBatchAsync_v2, CUmemcpyAttributes, CUmemcpySrcAccessOrder,
                CUresult,
            };
            let mut attr: CUmemcpyAttributes = unsafe { std::mem::zeroed() };
            attr.srcAccessOrder = CUmemcpySrcAccessOrder::CU_MEMCPY_SRC_ACCESS_ORDER_STREAM;
            let mut attrs = [attr];
            let mut attrs_idxs = [0usize];
            let r = unsafe {
                cuMemcpyBatchAsync_v2(
                    dsts.as_mut_ptr(),
                    srcs.as_mut_ptr(),
                    sizes.as_mut_ptr(),
                    count,
                    attrs.as_mut_ptr(),
                    attrs_idxs.as_mut_ptr(),
                    1,
                    stream.cu_stream(),
                )
            };
            if r != CUresult::CUDA_SUCCESS {
                return ack.send(Err(ModelError::Msg(format!(
                    "htod raw chunks batch async（count={count}）: {r:?}"
                ))));
            }
        }
        // 同流 FIFO 下，一个块的所有写都排在命令尾部事件之前 ⇒ 每块只记一次。
        if stream_id as u64 == crate::state::STREAM_H2D {
            if let Err(e) = self.ctx().note_h2d_write_batch(&h2d_blocks) {
                return ack.send(Err(e));
            }
        }
        self.sink.timer("srv.htod.raw_chunks_enq", t_enq.elapsed());
        ack.send(Ok(()))
    }

    #[allow(clippy::too_many_arguments)] // 显式参数按契约展开
    pub(super) fn handle_htod_raw(
        &mut self,
        block: u64,
        offset_bytes: usize,
        host_ptr: usize,
        len_bytes: usize,
        stream_id: u8,
        sync: bool,
        ack: Ack<Result<(), ModelError>>,
    ) {
        if host_ptr == 0 || len_bytes == 0 {
            return ack.send(Err(ModelError::Msg(
                "htod_raw: host_ptr/len 非法（空指针或零长）".into(),
            )));
        }
        let stream = match self.ctx().stream(stream_id as u64) {
            Ok(s) => s.clone(),
            Err(e) => return ack.send(Err(e)),
        };
        if let Err(e) = self
            .ctx()
            .check_range(block, offset_bytes, len_bytes, "htod-raw")
        {
            return ack.send(Err(e));
        }
        let t_pre = std::time::Instant::now();
        if let Err(e) = self.ctx_mut().wait_zeroing(block, stream_id as u64) {
            return ack.send(Err(e));
        }
        let dptr = match self.ctx().block_ptr(block, &stream) {
            Ok((p, _)) => p,
            Err(e) => return ack.send(Err(e)),
        };
        self.sink.timer("srv.htod.raw_pre", t_pre.elapsed());
        // SAFETY：借用契约见函数注（调用方 await 到回执）。
        let src = unsafe { std::slice::from_raw_parts(host_ptr as *const u8, len_bytes) };
        let t_enq = std::time::Instant::now();
        let r = unsafe { memcpy_htod_async(dptr + offset_bytes as u64, src, stream.cu_stream()) };
        self.sink.timer("srv.htod.raw_enq", t_enq.elapsed());
        if let Err(e) = r {
            return ack.send(Err(ModelError::Msg(format!("htod raw async: {e:?}"))));
        }
        // **跨流依赖律**（2026-12-18）：记账在 **DMA 入队之后**（事件只覆盖
        // 记录当刻之前入队的工作）。
        if stream_id as u64 == crate::state::STREAM_H2D {
            if let Err(e) = self.ctx().note_h2d_write(block) {
                return ack.send(Err(e));
            }
        }
        // **借用安全**：同步流 ⇒ 回执时驱动/设备已读完 host 缓冲
        //
        // ⚠️ 这是 PP 段间流水唯一可见的"排空 COMPUTE"点（2026-12-16 加计时：
        // 之前它**完全不出现在 metrics 里**，只能靠猜）。PP 档里流上可能排着
        // 跨卡自旋核 ⇒ 这一同步会把对端进度变成 host 等待。
        if !sync {
            // **不排空**：只入队。借用契约转给调用方（"下一次 sync 之前有效"）。
            ack.send(Ok(()));
            return;
        }
        let t_sync = std::time::Instant::now();
        if let Err(e) = stream.synchronize() {
            return ack.send(Err(ModelError::Msg(format!("htod raw sync: {e:?}"))));
        }
        self.sink.timer("srv.htod.drain", t_sync.elapsed());
        ack.send(Ok(()));
    }

    pub(super) fn handle_htod_chunk(
        &mut self,
        block: u64,
        offset_bytes: usize,
        data: Vec<u8>,
        stream_id: u8,
        ack: Ack<Result<(), ModelError>>,
    ) {
        // 边界校验(2026-10-15 补口):write_block 是 decode 每步高频小写路径,
        // 越界会静默落邻块(设备内无保护)
        if let Err(e) = self
            .ctx()
            .check_range(block, offset_bytes, data.len(), "htod-chunk")
        {
            return ack.send(Err(e));
        }
        self.handle_block_write(block, offset_bytes, data, stream_id, ack);
    }

    /// **写 arena 段**（2026-12-17）：`(arena, seg)` → 服务端账上解析成
    /// `块 + 段基址`，再走与 `HtodChunk` **同一条**搬运/回报路径。
    ///
    /// 与 `handle_htod_chunk` 的差别只在“边界校验”的口径：客户端拿不到块 id，
    /// 所以校验的是**段内**范围（服务端权威），而不是块内范围。
    #[allow(clippy::too_many_arguments)] // 显式参数按契约展开
    pub(super) fn handle_write_seg(
        &mut self,
        arena: u64,
        seg: u32,
        off_bytes: usize,
        dtype: owl_iface::contract::Dtype,
        data: Vec<u8>,
        stream_id: u8,
        ack: Ack<Result<(), ModelError>>,
    ) {
        let (block, abs_off) =
            match self
                .ctx()
                .arena_seg_write_range(arena, seg, off_bytes, dtype, data.len())
            {
                Ok(v) => v,
                Err(e) => return ack.send(Err(e)),
            };
        let abs_off = usize::try_from(abs_off)
            .map_err(|_| {
                ModelError::Msg(format!(
                    "[arena] write_seg: 段内绝对偏移 {abs_off} 超出 usize"
                ))
            });
        // **取证探针**（`OWL_ARENA_TRACE=1`，2026-12-17）：段写到哪块/哪个偏移/
        // 头部值。零行为影响（只读 env + 打印），用于"表到底进没进去"的定位。
        if std::env::var_os("OWL_ARENA_TRACE").is_some() {
            let abs_dbg = match &abs_off {
                Ok(v) => format!("{v}"),
                Err(e) => format!("<{e}>"),
            };
            let head: Vec<String> = data
                .chunks_exact(4)
                .take(3)
                .map(|c| format!("{:?}", f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
                .collect();
            eprintln!(
                "[arena-write] arena={arena} seg={seg} dtype={dtype:?} block={block} \
                 abs={abs_dbg} len={} head={head:?}",
                data.len()
            );
        }
        match abs_off {
            Ok(o) => self.handle_block_write(block, o, data, stream_id, ack),
            Err(e) => ack.send(Err(e)),
        }
    }

    /// **批量写段**（2026-12-17）：一条命令 + **一个**流回调。
    ///
    /// 全部先解析+校验（fail fast：一个错整批拒，不做半批），再**一块 staging**
    /// 装全部 payload（一次码头池取租约），逐段 `memcpy_htod_async`，最后**一个**
    /// `notify` 收尾（归还码头 + 回执）。
    ///
    /// 为什么必须合：每个 `notify` = `cuStreamAddCallback`，会让驱动**提前冲刷**
    /// 提交队列 —— 19 张表/ chunk ⇒ 19 个回调 ⇒ 实测 **+9 ms/chunk**（−7% 吞吐）。
    pub(super) fn handle_write_segs(
        &mut self,
        writes: Vec<owl_iface::contract_vocab::SegWrite>,
        stream_id: u8,
        ack: Ack<Result<(), ModelError>>,
    ) {
        let mut items: Vec<(u64, usize, Vec<u8>)> = Vec::with_capacity(writes.len());
        for w in writes {
            if w.bytes.is_empty() {
                continue; // 空表 = 本步不用该段（`max(1)` 占位）
            }
            let (block, abs_off) = match self.ctx().arena_seg_write_range(
                w.arena,
                w.seg,
                w.off_bytes,
                w.dtype,
                w.bytes.len(),
            ) {
                Ok(v) => v,
                Err(e) => return ack.send(Err(e)),
            };
            let abs = match usize::try_from(abs_off) {
                Ok(v) => v,
                Err(_) => {
                    return ack.send(Err(ModelError::Msg(format!(
                        "[arena] write_segs: 段内绝对偏移 {abs_off} 超出 usize"
                    ))))
                }
            };
            items.push((block, abs, w.bytes));
        }
        self.handle_block_writes(items, stream_id, ack);
    }

    /// **单条块内字节写**（`HtodChunk` 的入口；批量体见 `handle_block_writes`）。
    fn handle_block_write(
        &mut self,
        block: u64,
        offset_bytes: usize,
        data: Vec<u8>,
        stream_id: u8,
        ack: Ack<Result<(), ModelError>>,
    ) {
        self.handle_block_writes(vec![(block, offset_bytes, data)], stream_id, ack);
    }

    /// **块内字节写的唯一实现**（`HtodChunk` / `WriteSeg` / `WriteSegs` 共用）。
    ///
    /// 调用方已完成**边界校验**（块内 / 段内），本函数只担保：
    /// 清零序 → 码头池化（**一块装全部**）→ 同流异步拷贝 → **一个**回调收尾。
    fn handle_block_writes(
        &mut self,
        items: Vec<(u64, usize, Vec<u8>)>,
        stream_id: u8,
        ack: Ack<Result<(), ModelError>>,
    ) {
        if items.is_empty() {
            return ack.send(Ok(()));
        }
        let stream = match self.ctx().stream(stream_id as u64) {
            Ok(s) => s.clone(),
            Err(e) => return ack.send(Err(e)),
        };
        let mut ack = Some(ack);
        // **清零序**(2026-10-16):见 try_htod 注(写前等该块 memset;
        // 2026-10-17:等待的**落点流 = 命令自述流**)
        for (block, _, _) in &items {
            if let Err(e) = self.ctx_mut().wait_zeroing(*block, stream_id as u64) {
                return ack.take().unwrap().send(Err(e));
            }
        }
        let total: usize = items.iter().map(|(_, _, d)| d.len()).sum();
        let mut staging: Box<dyn owl_iface::contract::PinnedRegion + Send> =
            match self.pool.take(total) {
                Some(b) => b,
                None => match Staging::alloc(total, "htod_chunk") {
                    Ok(s) => Box::new(s),
                    Err(e) => return ack.take().unwrap().send(Err(e)),
                },
            };
        // 全部 payload 铺进同一块码头（一次租约、一个回调）
        {
            let dst = staging.slice_bytes_mut();
            let mut off = 0usize;
            for (_, _, data) in &items {
                dst[off..off + data.len()].copy_from_slice(data);
                off += data.len();
            }
            debug_assert_eq!(off, total);
        }
        let bytes = staging.as_bytes();
        let mut src_off = 0usize;
        for (block, offset_bytes, data) in &items {
            let dptr_base = match self.ctx().block_ptr(*block, &stream) {
                Ok((p, _)) => p,
                Err(e) => return ack.take().unwrap().send(Err(e)),
            };
            let src = &bytes[src_off..src_off + data.len()];
            src_off += data.len();
            unsafe {
                memcpy_htod_async(dptr_base + (*offset_bytes as u64), src, stream.cu_stream())
            }
            .map_err(|e| ModelError::Msg(format!("htod chunk async: {e:?}")))
            .map(|_| ())
            .map_err(|e| {
                if let Some(a) = ack.take() {
                    a.send(Err(e));
                }
            })
            .err();
        }
        // 码头随 finish 存活至搬运完成后归还池(派发线程执行);ack 住 cell
        let ack_cell = std::sync::Arc::new(std::sync::Mutex::new(ack.take()));
        let pool = self.pool.clone();
        let cell = ack_cell.clone();
        let finish: Finish = Box::new(move || {
            pool.put(staging);
            if let Some(a) = cell.lock().unwrap_or_else(|p| p.into_inner()).take() {
                a.send(Ok(()));
            }
        });
        if let Err(e) = self.notify(&stream, finish) {
            if let Some(a) = ack_cell.lock().unwrap_or_else(|p| p.into_inner()).take() {
                a.send(Err(e.clone()));
            }
            self.notify_failed("htod_chunk", &e);
        }
    }

    /// srv.seg.dtoh 分相(与客户端同名段对账;差值 = 管道/等待)
    pub(super) fn handle_dtoh(
        &mut self,
        id: u64,
        want_bytes: usize,
        ack: Ack<Result<Vec<u8>, ModelError>>,
    ) {
        let t0 = std::time::Instant::now();
        self.handle_dtoh_inner(id, 0, want_bytes, ack);
        self.sink.timer("srv.seg.dtoh", t0.elapsed());
    }

    /// **D2H 序口**(所有 device→host 命令共享的唯一一处)。
    ///
    /// 跨流保序(2026-09-26 塔零案 / 2026-10-14 P1′-laneC 定向化):kernel 在
    /// COMPUTE 流,回读在 D2H 流 —— 跨流无保序,不排空则读块与产出 kernel 竞速
    /// (实测:真模型单步中途 dtoh 读到全零块)。修法 = **事件定向等待**(在 COMPUTE
    /// 当前尾记事件、D2H 流 wait 它):保序强度与整流 `synchronize` 同源,但服务端
    /// **不等**(不钉死命令管道)。`sync_bit::DTOH` = 退回整流 sync(A/B 与回退)。
    pub(super) fn d2h_ordered_stream(
        &mut self,
    ) -> Result<std::sync::Arc<cudarc::driver::CudaStream>, ModelError> {
        let compute = self.ctx().stream(STREAM_COMPUTE)?.clone();
        let stream = self.ctx().stream(STREAM_D2H)?.clone();
        // **要等的流 = COMPUTE ∪ 当前发射路由 ∪ 未合口支流**（2026-12-18 多流审计）。
        //
        // 旧实现只等 COMPUTE：路由态（two-wave 把 copy/GEMM 挪到 AUX）下
        // `Dtoh` 与 AUX 上的写者**没有任何边** ⇒ 读到半成品/上一轮值，且不报错。
        // 三条流都记一个事件、D2H 逐条等 ⇒ "读之前已发射的一切"都覆盖，
        // 与"整流 sync"同强度（但仍零 host 阻塞）。
        let mut targets: Vec<std::sync::Arc<cudarc::driver::CudaStream>> = vec![compute.clone()];
        let push_unique = |t: std::sync::Arc<cudarc::driver::CudaStream>, v: &mut Vec<_>| {
            if !v.iter().any(|p| std::sync::Arc::ptr_eq(p, &t)) {
                v.push(t);
            }
        };
        if let Ok(route) = self.ctx().launch_stream() {
            push_unique(route, &mut targets);
        }
        if let Some(side) = self.ctx().launch_side_stream() {
            push_unique(side, &mut targets);
        }
        if self.diag.sync_at(owl_shared::config::sync_bit::DTOH) {
            for t in &targets {
                t.synchronize()
                    .map_err(|e| ModelError::Msg(format!("sync: {e:?}")))?;
            }
        } else {
            for t in &targets {
                let ev = t
                    .record_event(None)
                    .map_err(|e| ModelError::Msg(format!("dtoh 跨流事件记入: {e:?}")))?;
                stream
                    .wait(&ev)
                    .map_err(|e| ModelError::Msg(format!("dtoh 跨流事件等待: {e:?}")))?;
            }
        }
        Ok(stream)
    }

    /// **批量分块读**(状态存储"整块搬出"):一次命令搬 N 段,回执 = 按序拼接。
    pub(super) fn handle_dtoh_batch(
        &mut self,
        pieces: Vec<(u64, usize, usize)>,
        ack: Ack<Result<Vec<u8>, ModelError>>,
    ) {
        let t0 = std::time::Instant::now();
        let total: usize = pieces.iter().map(|p| p.2).sum();
        let stream = match self.d2h_ordered_stream() {
            Ok(s) => s,
            Err(e) => return ack.send(Err(e)),
        };
        if let Ok((free, _)) = cudarc::driver::result::mem_get_info() {
            owl_shared::vram::free_set(free as u64);
            self.vram.free_set(free as u64);
        }
        let mut ack = Some(ack);
        match self.try_dtoh_batch(&stream, &pieces, total) {
            Ok(staging) => {
                let ack_cell = std::sync::Arc::new(std::sync::Mutex::new(ack.take()));
                let pool = self.pool.clone();
                let cell = ack_cell.clone();
                let finish: Finish = Box::new(move || {
                    let bytes = staging.as_bytes()[..total].to_vec();
                    pool.put(staging);
                    if let Some(a) = cell.lock().unwrap_or_else(|p| p.into_inner()).take() {
                        a.send(Ok(bytes));
                    }
                });
                if let Err(e) = self.notify(&stream, finish) {
                    if let Some(a) = ack_cell.lock().unwrap_or_else(|p| p.into_inner()).take() {
                        a.send(Err(e.clone()));
                    }
                    self.notify_failed("dtoh_batch", &e);
                }
            }
            Err(e) => {
                if let Some(a) = ack.take() {
                    a.send(Err(e));
                }
            }
        }
        self.sink.timer("srv.seg.dtoh_batch", t0.elapsed());
    }

    /// 批读 issue 相:逐段校验 + 顺序 memcpy 进**一块**码头(单 ack 保序)。
    pub(super) fn try_dtoh_batch(
        &mut self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        pieces: &[(u64, usize, usize)],
        total: usize,
    ) -> Result<Box<dyn owl_iface::contract::PinnedRegion + Send>, ModelError> {
        if pieces.is_empty() {
            return Err(ModelError::Msg("dtoh_batch: 空片段表".into()));
        }
        let mut staging: Box<dyn owl_iface::contract::PinnedRegion + Send> =
            match self.pool.take(total) {
                Some(b) => b,
                None => Box::new(Staging::alloc(total, "dtoh_batch")?),
            };
        let mut cursor = 0usize;
        for (i, (id, off, len)) in pieces.iter().enumerate() {
            let n = self.ctx().block_len(*id)?;
            let end = off
                .checked_add(*len)
                .ok_or_else(|| ModelError::Msg(format!("dtoh_batch: 第 {i} 段偏移+长度溢出")))?;
            if end > n {
                return Err(ModelError::Msg(format!(
                    "dtoh_batch: 第 {i} 段块 {id} 字节 {n} < 偏移 {off} + 长 {len}"
                )));
            }
            let (dptr, _) = self.ctx().block_ptr(*id, stream)?;
            // 同 `try_dtoh`：批量读同样把“最后读者”记在 D2H 流上。
            self.ctx_mut().note_d2h_src(*id);
            unsafe {
                memcpy_dtoh_async(
                    &mut staging.slice_bytes_mut()[cursor..cursor + len],
                    dptr + *off as u64,
                    stream.cu_stream(),
                )
            }
            .map_err(|e| ModelError::Msg(format!("dtoh_batch async(第 {i} 段): {e:?}")))?;
            cursor += len;
        }
        Ok(staging)
    }

    /// **swap 一条命令**(设计卷 §15):N 片一次提交、一次 ack。
    ///
    /// - `Out`(设备 → 连接器):D2H 序口逐片 memcpy 到 pinned staging;
    ///   流完成回调里逐片 `conn.put`(**DMA 已完成**;put 是纯 host 拷贝),
    ///   然后回执(原箱奉还)。
    /// - `In`(连接器 → 设备):命令线程逐片 `conn.get` 到 staging(RAM = memcpy;
    ///   **disk 层按 §15.4 另开 I/O 线程**——不在本条同步路),再 H2D 流序
    ///   逐片 memcpy 入设备,末尾单 notify ⇒ **ack = 全部落地**。
    ///
    /// 错误纪律:任一失败 = **整条失败**(未入队 DMA 不得投 finish;
    /// staging 回池;回执必达,不许断链)。
    pub(super) fn handle_swap(
        &mut self,
        dir: owl_iface::contract::SwapDir,
        pieces: Vec<owl_iface::contract::SwapPiece>,
        conn: Box<dyn owl_iface::contract::Connector + Send>,
        ack: Ack<Result<Box<dyn owl_iface::contract::Connector + Send>, ModelError>>,
    ) {
        let t0 = std::time::Instant::now();
        if pieces.is_empty() {
            // 空表 = 上游决策面错误(无意义的命令)⇒ 响亮拒,不入搬运路
            ack.send(Err(ModelError::Msg("swap: 空片段表".into())));
            self.sink.timer("srv.seg.swap", t0.elapsed());
            return;
        }
        match dir {
            owl_iface::contract::SwapDir::Out => self.swap_out(pieces, conn, ack),
            owl_iface::contract::SwapDir::In => self.swap_in(pieces, conn, ack),
        }
        self.sink.timer("srv.seg.swap", t0.elapsed());
    }

    /// pinned staging 段大小(2026-10-27 定谳):一次 stage-out 可能搬 1.8 GiB
    /// (64k 上下文首次越池 = 1881 片 × 1 MiB),而 `PinnedPool` 里不可能预先有
    /// 这个尺寸的桶 ⇒ `Staging::alloc(total)` 落在 **cudaHostAlloc(1.8 GiB)** 上:
    /// 实测 `srv.seg.swap` p99 = **792 ms**,占该次 `swap_out` 的一半以上,且此后
    /// 回池才变快 —— 也就是每个"池尺寸档"的第一次都白付一次。
    ///
    /// 段化成 256 MiB:首段分配后,后续段在池里命中同尺寸桶;D2H 仍**按片序全量
    /// 入队**(同一 d2h 流 FIFO ⇒ 流水线带宽不降),ack 仍只发一次(语义不变)。
    fn swap_out(
        &mut self,
        pieces: Vec<owl_iface::contract::SwapPiece>,
        conn: Box<dyn owl_iface::contract::Connector + Send>,
        ack: Ack<Result<Box<dyn owl_iface::contract::Connector + Send>, ModelError>>,
    ) {
        let stream = match self.d2h_ordered_stream() {
            Ok(s) => s,
            Err(e) => return ack.send(Err(e)),
        };
        if let Ok((free, _)) = cudarc::driver::result::mem_get_info() {
            owl_shared::vram::free_set(free as u64);
            self.vram.free_set(free as u64);
        }
        // ① 段规划(按片序累加;单片 > 段大小时独占一段 —— 不切分单片,
        //    dev 指针与 conn 偏移的成对关系一旦拆开就没人守住)
        let mut segs: Vec<(usize, usize)> = Vec::new();
        {
            let mut lo = 0usize;
            let mut acc = 0usize;
            for (i, p) in pieces.iter().enumerate() {
                if acc > 0 && acc + p.len > super::STAGE_SEG {
                    segs.push((lo, i));
                    lo = i;
                    acc = 0;
                }
                acc += p.len;
            }
            if lo < pieces.len() {
                segs.push((lo, pieces.len()));
            }
        }
        // ② 取段缓冲(任一失败 = 整条失败,已取的段全部回池)
        let mut stags: Vec<Box<dyn owl_iface::contract::PinnedRegion + Send>> =
            Vec::with_capacity(segs.len());
        for (lo, hi) in &segs {
            let n: usize = pieces[*lo..*hi].iter().map(|p| p.len).sum();
            let b = match self.pool.take(n) {
                Some(b) => b,
                None => match Staging::alloc(n, "swap_out") {
                    Ok(s) => Box::new(s),
                    Err(e) => {
                        for s in stags {
                            self.pool.put(s);
                        }
                        return ack.send(Err(e));
                    }
                },
            };
            stags.push(b);
        }
        // ③ 逐段逐片入队(先校验后入队;任一失败 = 整条失败,已入队的 DMA 无回执意义)
        for (si, (lo, hi)) in segs.iter().enumerate() {
            let st = &mut stags[si];
            let mut cursor = 0usize;
            for (i, p) in pieces[*lo..*hi].iter().enumerate() {
                if let Err(e) = self
                    .ctx()
                    .check_range(p.block, p.dev_off, p.len, "swap-out")
                {
                    for s in stags {
                        self.pool.put(s);
                    }
                    return ack.send(Err(e));
                }
                let (dptr, _) = match self.ctx().block_ptr(p.block, &stream) {
                    Ok(x) => x,
                    Err(e) => {
                        for s in stags {
                            self.pool.put(s);
                        }
                        return ack.send(Err(e));
                    }
                };
                let r = unsafe {
                    memcpy_dtoh_async(
                        &mut st.slice_bytes_mut()[cursor..cursor + p.len],
                        dptr + p.dev_off as u64,
                        stream.cu_stream(),
                    )
                };
                if let Err(e) = r {
                    for s in stags {
                        self.pool.put(s);
                    }
                    return ack.send(Err(ModelError::Msg(format!(
                        "swap_out async(第 {} 片): {e:?}",
                        lo + i
                    ))));
                }
                cursor += p.len;
            }
        }
        // ④ 完成回调:逐段逐片 conn.put(DMA 已完成)+ 回池 + 回执
        //
        // **落宿主拷到「宿主拷贝线程」执行**（2026-11-27 §10.19）：
        // 派发线程是**单条**的 —— 宿主分页拷贝慢到秒级时,它会把后续所有
        // finish/回执堵在队头（引擎侧 `face.sync` 6.4 s、`spec.bnd.snap` 13 s
        // 就是这么来的）。这里只做**交接**（便宜），拷贝本身仍串行（同序），
        // 但不再挡设备回执。拷贝线程缺席(关停中)⇒ 就地做,回执绝不丢。
        let cell = std::sync::Arc::new(std::sync::Mutex::new(Some((conn, ack))));
        let cell2 = cell.clone();
        let pool = self.pool.clone();
        let host_copy = self.host_copy.clone();
        // 分相:t_dma 从入队时刻起算(含等待流),t_put 只跑宿主拷贝
        let t_dma = std::sync::Arc::new(std::time::Instant::now());
        let t_dma2 = t_dma.clone();
        let segs2 = segs.clone();
        let finish: Finish = Box::new(move || {
            swap_phase("srv.swap.out.dma", *t_dma2);
            let hand = std::time::Instant::now();
            let (mut conn, ack) = match cell2.lock().unwrap_or_else(|p| p.into_inner()).take() {
                Some(x) => x,
                None => return,
            };
            let job: Finish = Box::new(move || {
                // 拷贝线程排队深度（派发线程交接 → 这里开跑）
                swap_phase("srv.hostcopy.wait", hand);
                let t_put = std::time::Instant::now();
                for (si, (lo, hi)) in segs2.iter().enumerate() {
                    let st = &stags[si];
                    let bytes = st.as_bytes();
                    let mut cursor = 0usize;
                    for p in &pieces[*lo..*hi] {
                        if let Err(e) = conn.put(p.slot, p.conn_off, &bytes[cursor..cursor + p.len])
                        {
                            for s in stags {
                                pool.put(s);
                            }
                            swap_phase("srv.swap.out.put", t_put);
                            ack.send(Err(e));
                            return;
                        }
                        cursor += p.len;
                    }
                }
                for s in stags {
                    pool.put(s);
                }
                swap_phase("srv.swap.out.put", t_put);
                ack.send(Ok(conn));
            });
            match host_copy {
                Some(tx) => match tx.send(job) {
                    Ok(()) => {}
                    // 线程已收摊(关停中):拿回闭包就地做 —— 回执不许丢
                    Err(std::sync::mpsc::SendError(job)) => {
                        owl_shared::log_warn!(
                            "swap-out",
                            "宿主拷贝线程缺席(收摊中)⇒ 落宿主就地执行(回执不丢)"
                        );
                        job();
                    }
                },
                None => {
                    owl_shared::log_warn!(
                        "swap-out",
                        "宿主拷贝线程未装配 ⇒ 落宿主就地执行(派发线程)"
                    );
                    job();
                }
            }
        });
        if let Err(e) = self.notify(&stream, finish) {
            if let Some((_, a)) = cell.lock().unwrap_or_else(|p| p.into_inner()).take() {
                a.send(Err(e.clone()));
            }
            self.notify_failed("swap_out", &e);
        }
    }

    fn swap_in(
        &mut self,
        mut pieces: Vec<owl_iface::contract::SwapPiece>,
        conn: Box<dyn owl_iface::contract::Connector + Send>,
        ack: Ack<Result<Box<dyn owl_iface::contract::Connector + Send>, ModelError>>,
    ) {
        let total: usize = pieces.iter().map(|p| p.len).sum();
        // **按设备块/偏移排序**：同一层的连续页可以合并成一次 H2D。
        // 400k 个 8KiB 小拷贝的命令开销就是 1.4s；合并后按层约 64 发。
        // 连接器侧各片仍按自己的 slot/off 取，排序只改 staging 顺序。
        pieces.sort_by_key(|p| (p.block, p.dev_off));
        // **落 COMPUTE 流**(2026-10-17):写入的内容**就是下一步计算要读的状态**
        // —— 放 H2D 流 = 与消费核无跨流序(回执只证明"主机侧知道已落地",
        // 不证明消费流的核排在它之后)。与参数面同律:同流 FIFO 即结构性有序。
        // (trait 默认实现的 in 腿本就指 Compute —— 此处原为单命令覆写,两套
        // 规范已归位;推导见 common-dev-pitfall §51 同族。)
        let stream = match self.ctx().stream(STREAM_COMPUTE) {
            Ok(s) => s.clone(),
            Err(e) => return ack.send(Err(e)),
        };
        // **分段 staging**(2026-11-01 P1 回灌提速;与 `swap_out` 对称)。
        //
        // 旧实现一次 `Staging::alloc(total)`:整链回灌 2.1 GiB ⇒ 一次
        // `cudaHostAlloc`(~1.3 s/rank,首段必冷),swap 被抬到 4.5 s
        // (实测 0.51 GB/s),而真实 H2D 只 ~6 GB/s。现在按 `STAGE_SEG` 切段:
        // 每段取池(首次才 alloc),本段 DMA 落地后立刻回池 ⇒ 分配只付一次
        // 256 MiB,峰值 pinned 内存也从 GiB 级降下来。
        let t_all = std::time::Instant::now();
        let mut d_dma = std::time::Duration::ZERO;
        {
            let mut lo = 0usize;
            let mut segs: Vec<(usize, usize)> = Vec::new();
            let mut acc = 0usize;
            for (i, p) in pieces.iter().enumerate() {
                if acc > 0 && acc + p.len > super::STAGE_SEG {
                    segs.push((lo, i));
                    lo = i;
                    acc = 0;
                }
                acc += p.len;
            }
            if lo < pieces.len() {
                segs.push((lo, pieces.len()));
            }
            for (lo, hi) in segs {
                let need: usize = pieces[lo..hi].iter().map(|p| p.len).sum();
                let mut staging: Box<dyn owl_iface::contract::PinnedRegion + Send> =
                    match self.pool.take(need) {
                        Some(b) => b,
                        None => match Staging::alloc(need, "swap_in") {
                            Ok(s) => Box::new(s),
                            Err(e) => return ack.send(Err(e)),
                        },
                    };
                // ① 连接器 → staging(本段;host 侧同步拷贝)
                let mut cursor = 0usize;
                for p in &pieces[lo..hi] {
                    if let Err(e) = conn.get(
                        p.slot,
                        p.conn_off,
                        &mut staging.slice_bytes_mut()[cursor..cursor + p.len],
                    ) {
                        self.pool.put(staging);
                        return ack.send(Err(e));
                    }
                    cursor += p.len;
                }
                // ② staging → 设备(本段;COMPUTE 流序按**连续设备 run** 合并)
                let t_dma = std::time::Instant::now();
                let mut cursor = 0usize;
                let mut j = lo;
                while j < hi {
                    let p0 = pieces[j];
                    let run_start = cursor;
                    let mut run_len = 0usize;
                    let mut k = j;
                    while k < hi
                        && pieces[k].block == p0.block
                        && (k == j
                            || pieces[k].dev_off == pieces[k - 1].dev_off + pieces[k - 1].len)
                    {
                        run_len += pieces[k].len;
                        cursor += pieces[k].len;
                        k += 1;
                    }
                    if let Err(e) = self
                        .ctx()
                        .check_range(p0.block, p0.dev_off, run_len, "swap-in")
                    {
                        self.pool.put(staging);
                        return ack.send(Err(e));
                    }
                    if let Err(e) = self.ctx_mut().wait_zeroing(p0.block, STREAM_COMPUTE) {
                        self.pool.put(staging);
                        return ack.send(Err(e));
                    }
                    let (dptr, _) = match self.ctx().block_ptr(p0.block, &stream) {
                        Ok(x) => x,
                        Err(e) => {
                            self.pool.put(staging);
                            return ack.send(Err(e));
                        }
                    };
                    let r = unsafe {
                        memcpy_htod_async(
                            dptr + p0.dev_off as u64,
                            &staging.as_bytes()[run_start..run_start + run_len],
                            stream.cu_stream(),
                        )
                    };
                    if let Err(e) = r {
                        self.pool.put(staging);
                        return ack.send(Err(owl_iface::contract::ModelError::Msg(format!(
                            "swap_in async(段内 run @{j}): {e:?}"
                        ))));
                    }
                    j = k;
                }
                // ③ 本段 DMA 落地后才能把缓冲回池(否则被下一段覆写)。
                if let Err(e) = stream.synchronize() {
                    self.pool.put(staging);
                    return ack.send(Err(owl_iface::contract::ModelError::Msg(format!(
                        "swap_in 段落地同步失败: {e:?}"
                    ))));
                }
                d_dma += t_dma.elapsed();
                self.pool.put(staging);
            }
        }
        let d_all = t_all.elapsed();
        if total >= (64 << 20) {
            self.sink.logf(
                owl_shared::log::LVL_INFO,
                "swap-in",
                format_args!(
                    "{} 片 / {:.0} MiB(分段 {:.0} MiB):copy+DMA 合计 {:.0} ms({:.2} GB/s,其中 DMA {:.0} ms)",
                    pieces.len(),
                    total as f64 / 1048576.0,
                    super::STAGE_SEG as f64 / 1048576.0,
                    d_all.as_secs_f64() * 1e3,
                    total as f64 / d_all.as_secs_f64().max(1e-9) / 1e9,
                    d_dma.as_secs_f64() * 1e3,
                ),
            );
        }
        let cell = std::sync::Arc::new(std::sync::Mutex::new(Some((conn, ack))));
        let cell2 = cell.clone();
        let pool = self.pool.clone();
        let finish: Finish = Box::new(move || {
            // 分段版:staging 已在每段结束时回池(本段 DMA 已落地)⇒ 这里只回执。
            let _ = &pool;
            if let Some((conn, ack)) = cell2.lock().unwrap_or_else(|p| p.into_inner()).take() {
                ack.send(Ok(conn));
            }
        });
        if let Err(e) = self.notify(&stream, finish) {
            if let Some((_, a)) = cell.lock().unwrap_or_else(|p| p.into_inner()).take() {
                a.send(Err(e.clone()));
            }
            self.notify_failed("swap_in", &e);
        }
    }

    /// 带偏移读(状态存储搬出面);**与 `handle_dtoh` 同一条执行路径**。
    pub(super) fn handle_dtoh_at(
        &mut self,
        id: u64,
        off_bytes: usize,
        want_bytes: usize,
        ack: Ack<Result<Vec<u8>, ModelError>>,
    ) {
        let t0 = std::time::Instant::now();
        self.handle_dtoh_inner(id, off_bytes, want_bytes, ack);
        self.sink.timer("srv.seg.dtoh_at", t0.elapsed());
    }

    pub(super) fn handle_dtoh_inner(
        &mut self,
        id: u64,
        off_bytes: usize,
        want_bytes: usize,
        ack: Ack<Result<Vec<u8>, ModelError>>,
    ) {
        // 路由:D2H 流(结果收割维)。
        //
        // **跨流保序(2026-09-26 塔零案 / 2026-10-14 P1′-laneC 定向化)**:kernel
        // 在 COMPUTE 流, 本 memcpy 在 D2H 流 —— 跨流无保序,不排空则读块与产出
        // kernel 竞速(实测:真模型单步中途 dtoh 读到全零块)。
        // 旧修法 = `STREAM_COMPUTE.synchronize()`(整流排空,阻塞**服务端线程**
        // ⇒ 整条命令管道被钉死)。新修法 = **事件定向等待**:在 COMPUTE 当前尾记
        // 一个事件,D2H 流 wait 它 ⇒ 拷贝必然排在“本 dtoh 之前已入队”的全部产出
        // 核之后 —— **保序强度与整流 sync 同源**(事件记在尾上 = 等它 = 等此前全部),
        // 但服务端不等,后续命令照跑。
        // `sync_bit::DTOH`(全同步归因档的 dtoh 半边)= 退回整流 sync(A/B 与回退)。
        // 序:交给共享的 D2H 序口(与 `DtohAt`/`DtohBatch` 同一条实现)
        let stream = match self.d2h_ordered_stream() {
            Ok(s) => s,
            Err(e) => return ack.send(Err(e)),
        };
        let t_d2h = (want_bytes <= 64 && self.probes.d2h_prof).then(std::time::Instant::now);
        // 取证(B6.3 后泄漏案):每次收割刷新设备余量账(engine 侧逐 turn 打印;
        // cuMemGetInfo µs 级,收割频度下零税)
        if let Ok((free, _)) = cudarc::driver::result::mem_get_info() {
            owl_shared::vram::free_set(free as u64);
            self.vram.free_set(free as u64);
        }
        if let Some(t) = t_d2h {
            self.sink.logf(
                owl_shared::log::LVL_DEBUG,
                "d2h-prof",
                format_args!("序={:?} n={want_bytes}", t.elapsed()),
            );
        }
        let t_d2h2 = t_d2h;
        let mut ack = Some(ack);
        match self.try_dtoh(&stream, id, off_bytes, want_bytes) {
            Ok(staging) => {
                if let Some(t) = t_d2h2 {
                    self.sink.logf(
                        owl_shared::log::LVL_DEBUG,
                        "d2h-prof",
                        format_args!("issue={:?}", t.elapsed()),
                    );
                }
                // 完成 → 码头字节直出(传输面字节口径)→ 回执 → 码头归还池;ack 住 cell
                let ack_cell = std::sync::Arc::new(std::sync::Mutex::new(ack.take()));
                let pool = self.pool.clone();
                let cell = ack_cell.clone();
                // 字节口径 = want_bytes(池码头容量 ≥ n,直出整段会超发)
                let finish: Finish = Box::new(move || {
                    let bytes = staging.as_bytes()[..want_bytes].to_vec();
                    pool.put(staging);
                    if let Some(a) = cell.lock().unwrap_or_else(|p| p.into_inner()).take() {
                        a.send(Ok(bytes));
                    }
                });
                if let Err(e) = self.notify(&stream, finish) {
                    if let Some(a) = ack_cell.lock().unwrap_or_else(|p| p.into_inner()).take() {
                        a.send(Err(e.clone()));
                    }
                    self.notify_failed("dtoh", &e);
                }
            }
            Err(e) => ack.take().unwrap().send(Err(e)),
        }
    }

    /// dtoh issue 相(非阻塞):账长校验 + 异步 memcpy 到 pinned 码头。
    /// 返回码头(随 finish 存活至搬运完成后由派发线程释放)。
    /// dtoh issue 相(非阻塞):账长校验 + 异步 memcpy 到 pinned 码头。
    /// **唯一执行路径**:`off_bytes = 0` 即老的整块前缀读(`Command::Dtoh`)。
    /// 返回码头(随 finish 存活至搬运完成后由派发线程释放)。
    pub(super) fn try_dtoh(
        &mut self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        id: u64,
        off_bytes: usize,
        want_bytes: usize,
    ) -> Result<Box<dyn owl_iface::contract::PinnedRegion + Send>, ModelError> {
        let n = self.ctx().block_len(id)?; // 块账本 = 字节(2026-09-26 f16 基线)
                                           // 区间校验:偏移 + 长度 ≤ 块字节(越读 = 真错,响亮拒)
        let end = off_bytes
            .checked_add(want_bytes)
            .ok_or_else(|| ModelError::Msg("dtoh: 偏移 + 长度溢出".into()))?;
        if end > n {
            return Err(ModelError::Msg(format!(
                "dtoh: 块 {id} 字节 {n} < 偏移 {off_bytes} + 收割 {want_bytes}"
            )));
        }
        let (dptr, _) = self.ctx().block_ptr(id, stream)?;
        // **记账：这块的“最后读者”在本流（D2H）**（2026-12-13）。
        // 回收方（`free_blocks_inner`）据此插 D2H 尾栅栏 —— 否则 free_async
        // 落在分配流（COMPUTE），与本次拷贝无先后 ⇒ 池可在拷贝在飞时回收并
        // 原址重发（跳流 UAF）。**只是布尔戳，不产生同步**。
        self.ctx_mut().note_d2h_src(id);
        // **定位打点**（2026-12-13 合并期）：读端点名 —— 谁读、读多少、块的身份。
        // 任务：把「free 与 pending D2H 交叉」的那一对块名钉死（块名可能来自池内
        // 首次分配 ⇒ 与 shape/want 一起看）。
        if let Some(e) = self.ctx().block_entry(id) {
            self.sink.logf(
                owl_shared::log::LVL_DEBUG,
                "d2h-src",
                format_args!(
                    "读块 id={id} name={:?} shape={:?} dtype={:?} off={off_bytes} want={want_bytes}",
                    e.name, e.shape, e.dtype
                ),
            );
        }
        // 码头池化(S1):收割路径同样高频(token 4B/步;logits 大块另计)。
        // 容量按 **want_bytes**(偏移读只要这一段;池 take 以尺寸为键)
        let mut staging: Box<dyn owl_iface::contract::PinnedRegion + Send> =
            match self.pool.take(want_bytes) {
                Some(b) => b,
                None => Box::new(Staging::alloc(want_bytes, "dtoh")?),
            };
        // 拷贝长度钉死 want_bytes(码头容量 ≥ want_bytes,整段拷会越读设备块)
        unsafe {
            memcpy_dtoh_async(
                &mut staging.slice_bytes_mut()[..want_bytes],
                dptr + off_bytes as u64,
                stream.cu_stream(),
            )
        }
        .map_err(|e| ModelError::Msg(format!("dtoh async: {e:?}")))?;
        Ok(staging)
    }
}
