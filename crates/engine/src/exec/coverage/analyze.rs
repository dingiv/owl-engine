//! 覆盖率分析主链。
//!
//! 方法挂在 `Engine`；私有辅助仍在父模块。

use super::*;

impl<D: DeviceClient> crate::running::Engine<D> {
    /// **召回点分析**(Q-2 第三段)。
    ///
    /// 前置:块边界事件已落(索引/快照已登记)⇒ 由 `execute_prefill` 在
    /// `capture_gdn_snap` 之后调用。`ctx_tokens` = 边界位置(页对齐)。
    ///
    /// # 两扇门(2026-10-19 拆分)
    ///
    /// | 面 | 门 | 内容 |
    /// |---|---|---|
    /// | **生产面** | `select_decode` | 打分 → 选择 → 视图页表 → 驻留调和 |
    /// | **诊断面** | `coverage_probe` | 真实质量(K/V 全量回读 + 逐行扫全 ctx)、覆盖率曲线/上界、论文口径对照、方案 A/B 对照、读数报告 |
    ///
    /// 拆之前两者共一门 ⇒ **低显存档想开功能就必须背诊断的账**
    /// (27B/8k 实测诊断 6.3s = 墙钟 32%,生产面只有 6%)。
    pub(in crate::exec) async fn coverage_analyze(
        &mut self,
        sid: u64,
        ctx_tokens: usize,
        last_boundary: bool,
    ) -> Result<()> {
        let t_all = std::time::Instant::now();
        let Some(pid) = self.telemetry.sel.take_cov_pending() else {
            return Ok(());
        };
        self.telemetry.sel.note_boundary();
        // **诊断面总门**:下面所有“重读数/保真对照/报告”都挂它。
        let diag = self.boot.cfg.knobs.coverage_probe;
        // **方案对照档**(`OWL_SCHEME_PROBE=1`):多读一份 V + host 侧算三种方案的
        // 注意力输出(比"接进 decode 跑两遍"便宜得多,且**同一个口径**可比)
        // `OWL_SCHEME_MIN_CTX`(缺省 0 = 每个边界都算):只在这个 ctx 以上才算
        // ⇒ 规模档只跑最后一次(host 数学与 dense 成正比,小边界算了也白算)
        let scheme_min = self.boot.cfg.knobs.coverage_scheme_min_ctx;
        // ⚠️ 方案对照**依附于诊断面**:`k_post`/`v_post` 只在 `analyze_now` 时回读
        // (见下方 read_pool_kv 的 `if analyze_now`)。若这里只看 ctx 不看
        // `analyze_now`,非诊断边界会拿**空 Vec** 去调 `scheme_compare` ⇒
        // `k_post[l]` 越界 panic(2026-10-28 实测:`analyze_at_ctx` 钉住 ctx 时,
        // 前面每个边界都炸)。绑定关系在下面 `analyze_now` 算出后收紧。
        // **重诊断采样**(`OWL_COV_ANALYZE_EVERY`;三档):
        //
        // | 值 | 语义 |
        // |---|---|
        // | 未设(**缺省**) | **只在 prefill 末个边界**(报告读数就取自那一天) |
        // | `=k>0` | 每 k 块一次(曲线/回归需要多采点时用;`=1` = 每边界) |
        // | `=0` | 关了(只用生产面) |
        //
        // 为何缺省不是「每边界」:重诊断是**真重活** —— 单边界要
        // ① K/V 全量回读 + 逐元素解码 ② 逐 query 行 × (层,查询头) 对**全部已缓存
        // token** 做 softmax(`true_block_mass`)⇒ 成本含 `ctx` 因子 ⇒ 全军一遍
        // = **O(ctx²)**(2026-10-19 相位账实测:0.8B/3072 tok 下重诊断 ≈ **250ms/边界**,
        // 占 B 轴 95%)。它产出的 mass/curve/oracle/paper_coverage **全是诊断读数**;
        // 打分/选择/视图/驻留(生产面)一步不省。
        let analyze_every = self.boot.cfg.knobs.coverage_analyze_every;
        // **分析边界目标**(`[kvmem].analyze_at_ctx`;0 = 最后一个边界):
        // 本边界恰好落在该 ctx ⇒ 算诊断(即使它不是最后一个边界)。
        // 为什么:边界位置随 chunk 漂移 ⇒ 钉住 ctx 才能跨 chunk 比读数。
        let at = self.boot.cfg.knobs.coverage_analyze_at;
        let analyze_now = diag
            && if at != 0 {
                // **钉住的边界**:只在这一条 ctx 上算诊断(不再叠加"末边界",
                // 否则末边界会把它冲掉 —— 第一版就是叠加,读数仍随 chunk 漂移)。
                // `OWL_COV_ANALYZE_EVERY=k` 仍可显式要求多采点(调试用)。
                match analyze_every {
                    Some(0) => false,
                    Some(k) => (ctx_tokens / self.device.page1()).is_multiple_of(k),
                    None => ctx_tokens == at,
                }
            } else {
                match analyze_every {
                    Some(0) => false,
                    Some(k) => (ctx_tokens / self.device.page1()).is_multiple_of(k),
                    None => last_boundary,
                }
            };
        // 方案对照 = 诊断面的子集(**必须**与 `analyze_now` 同寿命;见上注)。
        let want_scheme = diag
            && self.boot.cfg.knobs.coverage_scheme_probe
            && ctx_tokens >= scheme_min
            && analyze_now;
        if ctx_tokens != pid.base + pid.t {
            owl_shared::log_debug!(
                "cov-probe",
                "待分析面与边界错配(pend {}..{} vs ctx {ctx_tokens})⇒ 丢弃(下一次边界重采)",
                pid.base,
                pid.base + pid.t
            );
            return Ok(());
        }
        let d = self.device.dev.pool.geom.dims;
        let cheap = pid.cheap;
        let (hq, hkv, hd, layers) = (d.hq, d.hkv, d.hd, pid.layers);
        let page = self.device.page();
        if (hq, hkv, hd) != (pid.hq, pid.hkv, pid.hd) {
            return Err(ModelError::Msg(
                "覆盖率探针:池几何与待分析面不符(档位漂移)".into(),
            ));
        }
        if page == 0
            || !ctx_tokens.is_multiple_of(page)
            || self.device.dev.pool.kvs().len() < layers
        {
            return Err(ModelError::Msg(format!(
                "覆盖率探针:几何非法(ctx={ctx_tokens} page={page} 池层数={} 探针层数={layers})",
                self.device.dev.pool.kvs().len()
            )));
        }
        let n_blocks = ctx_tokens / page;
        let bt: Vec<u32> = self
            .memory
            .bank
            .session_opt(sid)
            .map(|s| s.block_table.clone())
            .unwrap_or_default();
        if bt.len() < n_blocks {
            return Err(ModelError::Msg(format!(
                "覆盖率探针:会话块表不足({} < {n_blocks})",
                bt.len()
            )));
        }

        // ── ① 池内 post-RoPE K 回读(逐层 × 逐逻辑块;会话真页链)——
        // **仅采样档执行**(见 `analyze_now`);采样外:mass/curve 为空,选择面照跑
        let (k_post, v_post) = if analyze_now {
            self.read_pool_kv(
                layers,
                hkv,
                hd,
                page,
                ctx_tokens,
                n_blocks,
                &bt,
                want_scheme,
            )
            .await?
        } else {
            (Vec::new(), Vec::new())
        };

        // ── ② 打分面:q̃(去 RoPE)+ 候选块链哈希 + Mean-K 索引 ──
        // **query 窗**(论文 §4.3:当前 step 的 query;**单 token 的注意力太局
        // 部**,末 token 常只盯前几个字)。取本 chunk **末 W 行**,逐行去 RoPE +
        // 逐行真实质量,再对窗取均值 —— 与论文 Eq.10 的 `Σ_m` 同构。
        // **query 窗**从旋钮取(参照实现默认 512;我们是 64)—— 窗越大越不容易
        // "只盯最后几个字",代价 = 打分线性放慢。
        let w_knob = self.boot.cfg.knobs.select_query_tokens.max(1);
        let w = if cheap { 0 } else { w_knob.min(pid.t) };
        let first = pid.t - w;
        // **口径单源硬断**:待分析面只留了末 `w` 行(`coverage_take_q` 按同一
        // `W_QUERY_TOKENS` 切片)⇒ 两侧不得各写一个数,否则行列错位 = 静默错值。
        if pid.w != w {
            return Err(ModelError::Msg(format!(
                "覆盖率探针:query 窗口径不合(面里 {} 行 ≠ 应有 {w} 行)",
                pid.w
            )));
        }
        let t_qface = std::time::Instant::now();
        let mut face = owl_store::QueryFace::new(hd, layers, hq);
        let mut mass = vec![0.0f32; n_blocks];
        let mut q_post_last: Vec<Vec<f32>> = Vec::new();
        for qi in first..pid.t {
            let pos = pid.base + qi;
            let (cos, sin) = match self.device.dev.boot.rope.cos_sin_at(pos) {
                Some((c, s)) => (c.to_vec(), s.to_vec()),
                None => {
                    return Err(ModelError::Msg(format!(
                        "覆盖率探针:rope 表不含位置 {pos}(表长不足?)"
                    )))
                }
            };
            // 面内行号 = 绝对行号 − 窗口起点(面只存末 w 行)
            let q_off = (qi - first) * hq * hd;
            let mut flat = vec![0.0f32; layers * hq * hd];
            let mut q_post: Vec<Vec<f32>> = Vec::new();
            let mut row = vec![0.0f32; hq * hd];
            let mut qh = vec![0.0f32; hd];
            let t_derope = std::time::Instant::now();
            for l in 0..layers {
                row.copy_from_slice(&pid.q[l][q_off..q_off + hq * hd]);
                for h in 0..hq {
                    qh.copy_from_slice(&row[h * hd..(h + 1) * hd]);
                    owl_store::derope_halves_inplace(&mut qh, &cos, &sin)?;
                    flat[(l * hq + h) * hd..(l * hq + h + 1) * hd].copy_from_slice(&qh);
                }
                // post-RoPE 面**只为真实质量算**(诊断面)⇒ 不在采样档不克隆
                if analyze_now {
                    q_post.push(row.clone());
                }
            }
            self.telemetry
                .sel
                .note_q_derope(t_derope.elapsed().as_secs_f64() * 1000.0);
            face.push_token(flat)?;
            // **真实质量只在采样档算** —— 这是真重诊断:逐 query 行 ×
            // (层,查询头) 对**全部已缓存 token** 做 softmax ⇒ 单边界
            // `W × 层 × 头 × ctx × hd` 次 MAC(0.8B/3072 tok 实测 ≈ 每边界秒级)。
            // 它服务的 mass/curve/oracle/paper_coverage **全是诊断读数**;
            // 分数面(`scores`/选择/视图)不碰它。⇒ 与 KV 回读同门。
            if analyze_now {
                let t_m = std::time::Instant::now();
                let m = true_block_mass(&q_post, &k_post, (layers, hq, hkv, hd), page, pos + 1);
                // ⚠️ **临时取证**(`OWL_COV_DUMP=1`;A2 定谳用,事后删):逐 query 行的
                // 真实质量峰位 —— 报告里的 `mass` 是 W 行均值,掩盖“哪一行退化”。
                for (a, b) in mass.iter_mut().zip(m) {
                    *a += b;
                }
                self.telemetry
                    .sel
                    .note_q_mass(t_m.elapsed().as_secs_f64() * 1000.0);
                q_post_last = std::mem::take(&mut q_post);
            }
        }
        let denom = w as f32;
        if denom > 0.0 {
            for a in mass.iter_mut() {
                *a /= denom;
            }
        }
        self.telemetry
            .sel
            .note_q_face(t_qface.elapsed().as_secs_f64() * 1000.0);
        let pos = ctx_tokens - 1;
        // 候选块身份 = 本会话 token 链的逐块父链哈希(与索引登记同源:
        // `owl_store::hash_block` 是身份的唯一产地)
        let toks = self.ingress.tokens_upto(0, n_blocks * page)?;
        // 身份必须带**逐块图像指纹**(与登记/命中同源);否则含图链的候选身份
        // 永远查不到索引条目(诊断面静默给 0 覆盖)。
        let tags = crate::exec::turn_block_tags(&self.ingress, &self.memory, sid, page);
        let mut parent = owl_store::ChainHash::new(0);
        let mut cands = Vec::with_capacity(n_blocks);
        for b in 0..n_blocks {
            parent = owl_store::hash_block(
                parent,
                &toks[b * page..(b + 1) * page],
                tags.get(b).copied().unwrap_or(0),
            );
            cands.push(parent);
        }
        let Some(index) = self.memory.bank.index_ref() else {
            return Err(ModelError::Msg(
                "覆盖率探针:索引账不在场(index_probe 未开?两枚旋钮需同开)".into(),
            ));
        };
        let indexed = cands.iter().filter(|c| index.contains(**c)).count();
        // ⚠️ **临时取证**(`OWL_COV_DUMP=1`;A2 定谳用,事后删):三面指纹 ——
        // ① Q 面(本边界末 W 行,post-RoPE 原样)**② 池内 K 回读**(定块)
        // **③ 索引账 Mean-K**(同块)—— 三者谁随 chunk 漂,谁就是 A2 的源。
        let gqa = gqa_map(hq, hkv);
        // ── **召回节奏**(`OWL_RECALL_EVERY`;缺省 1 = 每边界都完整召回)──
        //
        // 完整召回 = 打分(线性) + 按分选择;廉价召回 = **不打分的近期选择**
        // (sink+recent+从尾往前填,与参考实现的 prefill 压力路径同构)。
        // 两者**都要**走后面的驻留调和与视图装配 —— 设备侧不会因为跳过一个
        // 边界就跟视图对不上;变的只是“这一边界的**选择名单**要不要重新算”。
        //
        // **末个边界永远是完整召回** —— decode 消费的视图就取自它。
        let recall_every = self.boot.cfg.knobs.recall_every.max(1);
        // 用**边界序号**而不是块号做步进:块号是页宽的整数倍(边界只在页对齐处),
        // 拿它取模会退化 —— 当页宽本身是 k 的倍数时**每个**边界都会命中
        // (chunk 与页对齐时实测 k=4 仍然 15/15 全完整召回)。
        //
        // `analyze_now` **隐含完整召回**:要出诊断读数(mass/curve/oracle/paper)
        // 的那条边界必须有当场的分数与选中集,否则读数无主。
        let recall_now = analyze_now
            || last_boundary
            || self.telemetry.sel.boundaries().is_multiple_of(recall_every);
        self.telemetry.sel.note_recall(recall_now);
        // **廉价边界 = 不重新打分,但仍要调和驻留**(两个反面教材都实测过,已废):
        // ① "近期选择 + 调和":近期名单与上次打分名单**互相覆盖** ⇒ 每次完整召回
        //    都要把上次沉下去的回灌一遍(调和 +92%、下沉/回灌翻倍);
        // ② "什么都不做":`ensure_for_len` **驱逐不了会话自己持有的页**(引用在
        //    会话账上)⇒ 链每 chunk 要新增 `chunk/page` 页,不腾就必然 `Exhausted`
        //    (实测:池 96 页、链要 100 页 ⇒ "KV 块池耗尽")。
        // ⇒ 正解:**冻结上次完整召回的选择 + 收进 sink/新尾部**,下游调和/视图照走。
        // ── **B-1 召回点**:打分(快路口径)+ 选择(预算/sink/recent)+ 实时读数 ──
        // 快路 = `CosineMax` / `CosineMean`(KVMem 产品口径):两层线性折叠
        // (窗 Σ_m + GQA 头 Σ_h)后逐 (层, KV 头) 算余弦,便宜 50×~24×。
        let t_sc = std::time::Instant::now();
        let scores = if recall_now {
            // **scorer 单源**(`[kvmem].score_mode`)—— 参照实现默认 `page-softmax`
            // (= 我们的 `SoftmaxMean`;不可折叠 ⇒ host 侧 72k 下不可用,需 GPU 化)。
            let mode = match self.boot.cfg.knobs.score_mode {
                owl_shared::config::ScoreModeCfg::CosineMax => owl_store::ScoreMode::CosineMax,
                owl_shared::config::ScoreModeCfg::CosineMean => owl_store::ScoreMode::CosineMean,
                owl_shared::config::ScoreModeCfg::SoftmaxMean => owl_store::ScoreMode::SoftmaxMean,
                owl_shared::config::ScoreModeCfg::LogitMean => owl_store::ScoreMode::LogitMean,
            };
            // **softmax 口径走设备三段核**（2026-10-28）:host 逐 token 软最大
            // 在 72k/2240 块 ≈ 4.4 s/边界；设备同口径 ≈ 11 ms（同逐位门:
            // `page_softmax_parity` 误差 3.6e-6）。其它口径仍走 host 折叠热路。
            if matches!(mode, owl_store::ScoreMode::SoftmaxMean) {
                // 索引借 `self.memory.bank`、设备面借 `self.device.dev` —— **不同字段** ⇒ 直接分借。
                Self::kvscore_softmax_gpu(&mut self.device.dev, index, &face, &cands, &gqa).await?
            } else {
                owl_store::score_blocks(
                    index,
                    &face,
                    &cands,
                    &gqa,
                    owl_store::ScoreTuning { scale: 0.0, mode },
                )?
            }
        } else {
            Vec::new()
        };
        let score_ms = t_sc.elapsed().as_secs_f64() * 1000.0;
        self.telemetry.sel.note_score(score_ms);
        let (budget_blocks, sink, recent) = self.recall_budget();
        let t_sel = std::time::Instant::now();
        let scored: Vec<(owl_store::ChainHash, f32)> =
            cands.iter().copied().zip(scores.iter().copied()).collect();
        if self.boot.probes.dflash_probe && recall_now {
            let mut top = scored.clone();
            top.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(b.0.raw().cmp(&a.0.raw()))
            });
            let s: Vec<String> = top
                .iter()
                .take(8)
                .map(|(h, v)| format!("{}:{:.9}", h.raw(), v))
                .collect();
            // query 面指纹(补 P1 取证:同一 ctx 的 top8 不同,先看 q 是否已经不同)
            let qh = face
                .collapsed_sum()
                .map(|q| {
                    let mut h = 0xcbf2_9ce4_8422_2325u64;
                    for x in q {
                        for b in x.to_le_bytes() {
                            h ^= b as u64;
                            h = h.wrapping_mul(0x100_0000_01b3);
                        }
                    }
                    h
                })
                .unwrap_or(0);
            owl_shared::log_info!(
                "view-diag",
                "top8 ctx={} qfnv={:016x} {}",
                ctx_tokens,
                qh,
                s.join(" ")
            );
        }
        // **P1-3**:分层抽样与 sink/recent 同级先占预算(0 = 关,逐位回退)。
        let budget = owl_store::SelectBudget::new(budget_blocks.min(n_blocks), sink, recent)
            .with_stratified(self.boot.cfg.knobs.select_stratified)
            .with_graph_alpha(self.boot.cfg.knobs.select_graph_alpha);
        let set = if recall_now {
            // **选块口径**(`[kvmem].prefill_select`;2026-10-28):
            //
            // - `Topk`(缺省):sink + recent + 按 cosine 补足 ⇒ 选中块**散布全文档**;
            // - `Recency`:sink + **从最新往前填满** ⇒ 可见面 = 头 + 一段**连续**
            //   近期窗(与普通滑动窗口推理同分布)。
            //
            // 为何有这俩:参照实现 `repos/ninfer-kvmem-actkv` 的 **prefill** 走的就是
            // recency(`pick_prefill_ungrouped`),top-k 只用于 decode 重选。
            // 两边都是方案 A(原位置、不改 K),所以这是**纯窗口形状**的对照。
            let s = match self.boot.cfg.knobs.prefill_select {
                owl_shared::config::PrefillSelectMode::Recency => {
                    owl_shared::counter_inc!("select.prefill_select.recency");
                    owl_store::select_recency(&cands, budget)
                }
                owl_shared::config::PrefillSelectMode::Topk => {
                    owl_shared::counter_inc!("select.prefill_select.topk");
                    owl_store::select(&scored, &cands, budget)
                }
            };
            // 冻结名单(供廉价边界复用)+ 记账
            self.telemetry.sel.set_keep(s.blocks.clone());
            s
        } else {
            // **廉价档:冻结上次完整召回的选择 + sink + 新尾部**(不打分)
            let head = self.boot.cfg.knobs.select_sink;
            let tail = self.boot.cfg.knobs.select_recent.max(1);
            let mut keep: Vec<owl_store::ChainHash> =
                Vec::with_capacity(self.telemetry.sel.keep().len() + tail + head);
            for c in cands.iter().take(head.min(cands.len())) {
                if !keep.contains(c) {
                    keep.push(*c);
                }
            }
            for c in cands.iter().skip(cands.len().saturating_sub(tail)) {
                if !keep.contains(c) {
                    keep.push(*c);
                }
            }
            for c in self.telemetry.sel.keep() {
                if !keep.contains(c) {
                    keep.push(*c);
                }
            }
            let all = n_blocks;
            keep.sort_by_key(|c| cands.iter().position(|x| x == c).unwrap_or(usize::MAX));
            owl_store::BlockSet {
                dropped: all.saturating_sub(keep.len()),
                reserved: (head + tail).min(keep.len()),
                blocks: keep,
            }
        };
        let select_ms = t_sel.elapsed().as_secs_f64() * 1000.0;
        self.telemetry.sel.note_select(select_ms);
        // **B-4 召回信号**:把"本步被注意力选中"的块告诉策略面
        // (attention-aware LRFU 的 keep-score;LRU 策略 = 无操作 ⇒ 默认路径零影响)。
        // ⚠️ **只在完整召回档发信号**:廉价档的名单是**纯近期序**推出来的,不含任何
        // 注意力信息 ⇒ 拿它喂 LRFU 等于用"最近"冒充"被注意力用过"(自激回路)。
        if recall_now {
            self.memory.bank.note_recall(&set.blocks)?;
        }
        let picked: Vec<usize> = set
            .blocks
            .iter()
            .filter_map(|b| cands.iter().position(|c| c == b))
            .collect();
        let coverage = coverage_of_set(&mass, &picked);
        let oracle_coverage = oracle_at_budget(&mass, budget_blocks.min(n_blocks));
        // 论文口径(softmax 均值)在同预算下的覆盖 —— **保真对照(诊断面)**。
        //
        // 为什么不每边界都算(2026-10-19 性能修正):这是慢路 —— store 的
        // release 延迟门实测 27B 几何下 **1.45ms/块 = 快路的 53×**(8192 块
        // 11905ms vs 222ms)。而它报的 `paper_coverage` 是**相对于 `mass`(真实
        // 注意力质量)的覆盖** —— `mass` 本身只在 `analyze_now` 采样档才读得到
        // (缺它 => `coverage_of_set` 恒 0)。所以采样外重算它 = **纯白烧**,
        // 且算出来的 0 还会把读数弄脏。⇒ 与 `mass` 同门(这也正是本段上方
        // 「重诊断采样」注释里已经写下的意图)。
        let (paper_coverage, paper_ms) = if analyze_now {
            let t_paper = std::time::Instant::now();
            let paper_scores = owl_store::score_blocks(
                index,
                &face,
                &cands,
                &gqa,
                owl_store::ScoreTuning::default(),
            )?;
            let paper_set = {
                let ps: Vec<(owl_store::ChainHash, f32)> = cands
                    .iter()
                    .copied()
                    .zip(paper_scores.iter().copied())
                    .collect();
                owl_store::select(
                    &ps,
                    &cands,
                    owl_store::SelectBudget::new(budget_blocks.min(n_blocks), sink, recent),
                )
            };
            let paper_picked: Vec<usize> = paper_set
                .blocks
                .iter()
                .filter_map(|b| cands.iter().position(|c| c == b))
                .collect();
            (
                coverage_of_set(&mass, &paper_picked),
                t_paper.elapsed().as_secs_f64() * 1000.0,
            )
        } else {
            // 采样外不重算:沿用上一次采样边界的读数(`mass` 不在场时这个数
            // 本来就不可解释;沿用 > 拿 0 冒充)。
            (
                self.telemetry
                    .sel
                    .cov_last()
                    .map(|r| r.recall.paper_coverage)
                    .unwrap_or(0.0),
                0.0,
            )
        };
        self.telemetry.sel.note_paper(paper_ms);
        // ── B-3e-2 第 2 项:召回点的**下沉 / 回灌**(部分驻留档)──
        // 被踢出工作集的链块 ⇒ `decref`(放开会话引用)+ 逐块下沉 + 表写占位;
        // 选中但内容在宿主的块 ⇒ 回灌 + 写回槽(复用 turn 起点那套 plan/swap/commit)。
        // 先沉后升:沉的这一步**腾出的槽**正是升要用的槽。
        if self.boot.cfg.knobs.select_partial {
            let t_rec = std::time::Instant::now();
            // **廉价边界的索引暂存块**还没采 Mean-K，物理页必须留到下一次
            // 完整召回；把它们并进 keep，调和就不会先沉走。
            let mut reconcile_keep = set.blocks.clone();
            reconcile_keep.extend(self.telemetry.sel.pending_index_hashes());
            let (sunk, staged) = self
                .reconcile_residency(sid, &cands, &reconcile_keep, n_blocks)
                .await?;
            self.telemetry
                .sel
                .note_reconcile(t_rec.elapsed().as_secs_f64() * 1000.0);
            self.telemetry.sel.note_sunk(sunk);
            self.telemetry.sel.note_staged(staged);
            if sunk + staged > 0 {
                owl_shared::log_info!(
                    "cov-probe",
                    "部分驻留:下沉 {sunk} 块 · 回灌 {staged} 块(表 {} 项)",
                    n_blocks
                );
            }
        }
        // ── B-2 视图装配:选中块(时间序)的**物理页** ⇒ 视图块表 ──
        // 位置方案 **A**(原位置稀疏):K 一字不改(池里就是它在原位置算出的
        // post-RoPE K),只换页表 —— 零新核、零数值漂移。方案 B(紧凑 + re-RoPE)
        // 留 B-3 当对照实验(同一套门跑两遍比数字)。
        // 用**调和后**的会话表(回灌已把新槽写回;先装配再回灌 = 页表带占位符 ⇒ 非法地址)
        let bt_after: Vec<u32> = self
            .memory
            .bank
            .session_opt(sid)
            .map(|s| s.block_table.clone())
            .unwrap_or_default();
        let t_view = std::time::Instant::now();
        let mut view_pages: Vec<u32> = set
            .blocks
            .iter()
            .filter_map(|b| cands.iter().position(|c| c == b))
            .filter_map(|i| bt_after.get(i).copied())
            .collect();
        if view_pages
            .iter()
            .any(|p| owl_store::is_host_placeholder(*p))
        {
            return Err(ModelError::Msg(
                "视图装配:选中块仍是宿主占位符(回灌没成功?)⇒ 拒绝写视图页表".into(),
            ));
        }
        let cap = self.device.dev.pool.select_view_capacity();
        if view_pages.len() > cap {
            owl_shared::log_warn!(
                "cov-probe",
                "视图超容量:{}/{} 页 ⇒ 截到容量(预算应 ≤ 池容量;选择层账不平会响亮记)",
                view_pages.len(),
                cap
            );
            view_pages.truncate(cap);
        }
        let view_tokens = view_pages.len() * page;
        self.telemetry
            .sel
            .note_view_assemble(t_view.elapsed().as_secs_f64() * 1000.0);
        let t_write = std::time::Instant::now();
        self.device.write_select_view_all(&view_pages).await?;
        self.telemetry
            .sel
            .note_view_write(t_write.elapsed().as_secs_f64() * 1000.0);
        // B-3d:视图态落引擎(供 decode 每步展开);位置方案 A ⇒ 位置一律原样。
        // ⚠️ **只在 `select_decode` 档落** —— 否则 dense 对照臂也会用上视图,
        // 那就没有对照了(踩过:直觉写法会两臂同视图)。
        if self.boot.cfg.knobs.select_decode {
            self.telemetry.sel.set_view(crate::select::SelectView {
                pages: view_pages.clone(),
                blocks: set.blocks.clone(),
                tokens: view_tokens,
                recall_pos: ctx_tokens,
            });
            if self.boot.probes.dflash_probe {
                let n = set.blocks.len();
                let mut bh: u64 = 0xcbf29ce484222325;
                for b in &set.blocks {
                    bh ^= b.raw();
                    bh = bh.wrapping_mul(0x100000001b3);
                }
                owl_shared::log_info!(
                    "view-diag",
                    "set_view ctx={} pages={} tokens={} blocks={} bhash={:016x} bfirst={:?} blast={:?} first={:?} last={:?}",
                    ctx_tokens,
                    view_pages.len(),
                    view_tokens,
                    n,
                    bh,
                    &set.blocks[..n.min(4)],
                    &set.blocks[n.saturating_sub(4)..],
                    &view_pages[..view_pages.len().min(6)],
                    &view_pages[view_pages.len().saturating_sub(6)..]
                );
                if last_boundary {
                    let bids: Vec<usize> = set
                        .blocks
                        .iter()
                        .filter_map(|b| cands.iter().position(|c| c == b))
                        .collect();
                    owl_shared::log_info!(
                        "view-diag",
                        "bids ctx={} n={} {:?}",
                        ctx_tokens,
                        bids.len(),
                        bids
                    );
                    if let Some(&pg) = view_pages.get(2) {
                        match self.probe_view_page_hash(pg as usize, "idx2").await {
                            Ok(h) => owl_shared::log_info!(
                                "view-diag",
                                "view-page-hash idx=2 page={} hash={:016x}",
                                pg,
                                h
                            ),
                            Err(e) => owl_shared::log_error!(
                                "view-diag",
                                "view-page-hash idx=2 page={pg} 失败: {e}"
                            ),
                        }
                    }
                }
            }
        }
        self.telemetry
            .sel
            .note_view(t_view.elapsed().as_secs_f64() * 1000.0);
        // ── B-3c-pre 方案对照(A vs B,各自与 dense 比;host 单 query)──
        let scheme = if want_scheme {
            let mut picked_tok: Vec<usize> = Vec::new();
            for b in &set.blocks {
                if let Some(i) = cands.iter().position(|c| c == b) {
                    picked_tok.extend(i * page..(i * page + page).min(ctx_tokens));
                }
            }
            let q_row: Vec<Vec<f32>> = (0..layers)
                .map(|l| {
                    let off = (w - 1) * hq * hd;
                    pid.q[l][off..off + hq * hd].to_vec()
                })
                .collect();
            let st = scheme_compare(
                &q_row,
                &k_post,
                &v_post,
                &picked_tok,
                ctx_tokens,
                (layers, hq, hkv, hd),
                &self.device.dev.boot.rope,
            );
            owl_shared::log_info!(
                "cov-probe",
                "方案对照(与 dense 的注意力输出):A(原位置) cos={:.4} relL2={:.3} · B(紧凑+re-RoPE) cos={:.4} relL2={:.3} ‖ 集中度 dense/A/B = {:.3}/{:.3}/{:.3}",
                st.cos_a, st.rel_a, st.cos_b, st.rel_b, st.topw_dense, st.topw_a, st.topw_b
            );
            st
        } else {
            SchemeStats::default()
        };
        let recall = RecallReport {
            budget: budget_blocks.min(n_blocks),
            sink,
            recent,
            selected: set.blocks.len(),
            dropped: set.dropped,
            reserved: set.reserved,
            coverage,
            oracle_coverage,
            paper_coverage,
            score_ms,
            select_ms,
            view_pages: view_pages.len(),
            view_tokens,
            materialize_ratio: if ctx_tokens == 0 {
                0.0
            } else {
                view_tokens as f64 / ctx_tokens as f64
            },
            pos_scheme: POS_SCHEME,
            scheme,
        };
        // 对照:论文口径的逐块分(曲线用;与快路同序 ⇒ 曲线取自 fast)
        // ── ③ 覆盖率(真实质量已在上方按 query 窗累均)──
        let _ = &q_post_last; // 末行 post-RoPE 面(诊断保留;后续 B-1 打分器用于 tile 化)
        let ks: Vec<usize> = [1usize, 2, 4, 8, 16, 32]
            .iter()
            .copied()
            .filter(|k| *k <= n_blocks)
            .collect();
        let curve = owl_store::coverage_curve(&mass, &scores, &ks);
        // 上界(按真实质量自排 = 完美选择器)+ top-8 重合(排序质量的直接读数)
        let oracle = owl_store::coverage_curve(&mass, &mass, &ks);
        let overlap8 = {
            let a = top_k_idx(&scores, 8);
            let b = top_k_idx(&mass, 8);
            a.iter().filter(|i| b.contains(i)).count()
        };
        let rep = CoverageReport {
            ctx_tokens,
            blocks: n_blocks,
            indexed,
            query_pos: pos,
            layers,
            hq,
            hkv,
            hd,
            curve,
            oracle,
            overlap8,
            uniform: 1.0 / n_blocks as f64,
            mass,
            scores,
            recall,
        };
        owl_shared::log_info!("cov-probe", "{}", rep.line());
        if indexed < n_blocks {
            owl_shared::log_warn!(
                "cov-probe",
                "索引缺口:{indexed}/{n_blocks} 块在场 ⇒ 曲线虚低(边界事件与分析的序?)"
            );
        }
        // **只有诊断真跑了的边界才更新报告**(2026-10-19)。
        //
        // 原实现每边界都覆盖 ⇒ 后到的边界会把**目标边界**的报告冲掉 ——
        // 即使那条边界没算诊断(mass 为空/取自别的 ctx),`cov_last` 也会被换成
        // 它的读数,于是"钉住分析边界"失效(实测仍随 chunk 漂移:3072/3584/3840)。
        // 现在语义清楚:`cov_last` = **最后一次真诊断**的读数。
        if analyze_now {
            self.telemetry.sel.set_cov_last(rep);
        }
        self.telemetry
            .sel
            .note_total(t_all.elapsed().as_secs_f64() * 1000.0);
        Ok(())
    }
}
