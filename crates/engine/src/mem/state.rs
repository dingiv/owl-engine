//! 设备状态块池(StatePool;2026-10-01 engine.rs 拆分立)。
//!
//! 引擎全部设备侧状态块的**治理对象**:KV paged 池(kvs)/ GDN 行
//! (gdns)/ GDN 快照池(snaps)/ 持久块表(bt)+ 池几何(page/nb/
//! paged/x/dims)。职责 = 分配([`StatePool::alloc`])+ 叶子句柄发放
//! (kv_caches/gdn_caches/bt_leaf)+ 状态治理(reset_gdn/capture_snap/
//! restore_snap/write_bt)。块账房(host 侧记账)不在此 —— 那是
//! `owl_store` 的块腿(槽池 + 内容身份前缀树);本池只管设备缓冲与池内快照 LRU。
//!
//! 布局策略表驱动(REQ-HW-01):KV 布局由 `kv_paged_policy(dtype)` 分发
//! —— Some = paged classic(kc [nb,Hkv,hd/x,page,x] / vc [nb,Hkv,hd,page];
//! 恒等块表:物理块 = 逻辑块,物理槽 = pos);None = legacy token-major
//! 直排(page = 容量,nb = 1)。
//!
//! dtype 定盘(F5 整模切换):KV cache 随 spec.dtype;GDN state 恒 f32
//! (三方先例 + 旧世界律);slots/kv_lens/bt f32(契约 5)。

use owl_iface::contract::{Bytes, DeviceClient, Dtype, ModelError, VramSnapshot};
use owl_models::interpreters::eval_ops;
use owl_models::module::kv_paged_policy;
use owl_models::TensorOps;
use owl_store::{auto_pool_tokens, PoolFixedInputs, PoolFixedTerms, PoolTokenTerms, SnapKey};

use crate::exec::mtp_ring::MtpRingPlan;

type Result<T> = std::result::Result<T, ModelError>;

pub(crate) type BlockN = (Bytes, usize); // (块句柄, 元素数;重置分块写用)

/// GDN 行容量(**与会话数绑定,与 max_context_length_tokens 解耦**)。
/// 格语义 = 每会话一格(SessionTable 分配/释放);按位分配是历史包袱:
/// s=4096 时 rec(1 MiB/格/层 × 18 层)将达 72 GB,而真实需求 = 格数。
/// 8 = 覆盖需求并发上限(§二 并发 ≤8);会话 close 即释放格号。
/// 槽数 = EngineKnobs.gdn_slots(显式传入;原 OWL_MAX_ACTIVE_TURNS,缺省 8)。
///
/// GDN 快照槽(E2c):key = [`SnapKey`](**边界块的内容身份**;逐块父链哈希,
/// `owl_store::ChainCursor`)。为什么不是物理块号:物理块号是会被回收复用的
/// 槽号 ⇒ 旧键会命中别人的状态(静默错值;store 卷 §9.1)。键类型来自 store
/// ⇒ **物理槽号在类型上就进不了快照键**。
/// bufs = 逐层逐块行宽副本(与 gdns 同序同构,行宽 = elems / MAX_ACTIVE_TURNS)。
/// 池静态预分配,驱逐 = 换 key 覆盖写(零 alloc/free 往返)。
/// **快照池(S2 三层化;§25.2)**:矩阵化 —— 每 (层,quad) **一条**缓冲,
/// 长 = `snap_device_slots × 行宽` ⇒ 一条快照 = 一个"槽"(片 = 逐 (层,quad) 的行宽,
/// 与 KV 腿的 `PoolLayout` 同构 ⇒ 直接套 store 的 swap 机制)。
///
/// **账的真源在 store 的 `StateStore`**(key → 层/字节/新鲜度);本池只做
/// 设备物理与**槽位索引**(槽 → key)。所以 `last_use` 仍在本池(设备槽的
/// 替换序是设备面的事),而"内容还在不在(设备/宿主)"归 store。
/// 槽位选择结果(纯判定;执行在 engine —— store 出账、face 搬运)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SnapSlotPick {
    /// 同一张快照已在设备(原地覆盖/直接恢复)。
    Hit(u32),
    /// 空槽。
    Free(u32),
    /// 需替换:最冷的设备快照(槽, 它的 key)。
    Victim(u32, SnapKey),
}

/// spec 快照缓冲(E5-M2;独立池,**不参与 LRU** —— 恢复后仍有效)。
/// 序 = 层 × 4(conv_q/k/v/rec),与 capture/restore 同构。
pub(crate) struct SpecSnapBuf {
    pub(crate) bufs: Vec<BlockN>,
}

/// 分配一份 spec GDN 状态缓冲（层 × 4；单套多槽矩阵，`[gdn_slots, row]`）。
async fn alloc_spec_snap<D: DeviceClient>(
    face: &mut D,
    dims: &ModelDims,
    n_gdn: usize,
    n_slots: usize,
    tag: &str,
) -> Result<SpecSnapBuf> {
    // **矩阵化**（2026-11-27 verify-split）：每 (层,quad) 一条缓冲，长 = 行宽 ×
    // `n_slots` ⇒ 与 GDN 主池同形（`slots` 可直接索引）。verify 图把它烘成
    // GDN **出态**（读主池、写这里）⇒ 主池在 verify 后仍是 state@pos，
    // fold 原地重放即可，免掉轮首 capture + 部分接受 restore 两次 D2D。
    let n = n_slots.max(1);
    let mut bufs = Vec::with_capacity(n_gdn * 4);
    for li in 0..n_gdn {
        bufs.push(
            zero_block(
                face,
                n * dims.nk * dims.hk * 3,
                &format!("{tag}.{li}.conv_q"),
            )
            .await?,
        );
        bufs.push(
            zero_block(
                face,
                n * dims.nv * dims.hv * 3,
                &format!("{tag}.{li}.conv_k"),
            )
            .await?,
        );
        bufs.push(
            zero_block(
                face,
                n * dims.nv * dims.hv * 3,
                &format!("{tag}.{li}.conv_v"),
            )
            .await?,
        );
        bufs.push(
            zero_block(
                face,
                n * dims.nv * dims.hk * dims.hv,
                &format!("{tag}.{li}.rec"),
            )
            .await?,
        );
    }
    Ok(SpecSnapBuf { bufs })
}

pub(crate) struct GdnSnapPool {
    /// 逐 (层,quad) 的池矩阵(与 `gdns` 同序同构)。
    bufs: Vec<BlockN>,
    /// 槽 → key(`None` = 空槽)。
    keys: Vec<Option<SnapKey>>,
    /// 槽新鲜度(设备槽替换序)。
    last_use: Vec<u64>,
    /// 每槽每片字节(= 行宽;`attach` 后由布局定谳)。
    row_bytes: Vec<usize>,
}

pub(crate) struct KvBlocks {
    pub(crate) k_cache: BlockN,
    pub(crate) v_cache: BlockN,
    /// INT8 档的两张 scale 平面(None = f16/fp8)
    pub(crate) int8: Option<KvInt8Blocks>,
}

pub(crate) struct KvInt8Blocks {
    /// `[nb, page, hkv, 8]` f32(每 token/head 8 个 32-dim group)
    pub(crate) k_scale: BlockN,
    /// `[nb, page, hkv]` f32(per token)
    pub(crate) v_scale: BlockN,
}

/// Qwen4 QSA indexer 侧 cache 几何（**可选户**；不是所有模型都有）。
///
/// - `compressed`：每个完整 group 一行，**复用主 KV 的 block table**；
///   每主块 `states_per_block = page_tokens/compress` 行；
/// - `ring`：每请求固定 `ring_size` 个 raw key 槽（open group + spec），
///   不进 prefix 快照（prefix 按整块 32 token 命中 ⇒ 边界必为 group 边界）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct QsaCachePlan {
    /// QSA 层数（= 主 KV 的 full 层数；Qwen4 = 10）。
    pub(crate) n_layers: usize,
    /// indexer head_dim（Qwen4 = 128）。
    pub(crate) idx_dim: usize,
    /// 每个主块里的压缩行数（page_tokens/compress；Qwen4 = 8）。
    pub(crate) states_per_block: usize,
    /// token/group（Qwen4 = 4；用于校验 ring_size）。
    pub(crate) compress: usize,
    /// raw ring 每请求槽数（Qwen4 = 8）。
    pub(crate) ring_size: usize,
    /// 最大并发请求数（ring 的 seq 维；也是 carry 的 seq 维）。
    pub(crate) max_seqs: usize,
    /// 压缩 cache dtype（当前接 F16）。
    pub(crate) dtype: Dtype,
    /// top-k 的**单请求可见 group 上界**（`ceil(max_ctx/compress)`，并核验
    /// 48 KiB smem 能装下 —— 装不下在派生期就拒，不静默截断）。
    pub(crate) gmax: usize,
}

impl QsaCachePlan {
    fn validate(&self) -> Result<()> {
        if self.n_layers == 0
            || self.idx_dim == 0
            || self.states_per_block == 0
            || self.compress == 0
            || self.ring_size == 0
            || self.max_seqs == 0
            || self.gmax == 0
        {
            return Err(ModelError::Msg("QSA cache: 几何字段必须 > 0".into()));
        }
        if self.ring_size < self.compress {
            return Err(ModelError::Msg(format!(
                "QSA cache: ring_size {} 必须 >= compress {}",
                self.ring_size, self.compress
            )));
        }
        if !matches!(self.dtype, Dtype::F16 | Dtype::BF16) {
            return Err(ModelError::Msg(format!(
                "QSA cache: 当前只接 F16/BF16，得到 {:?}",
                self.dtype
            )));
        }
        Ok(())
    }

    /// 每主块压缩平面字节（所有 QSA 层合计）。
    pub(crate) fn bytes_per_block(&self) -> usize {
        self.n_layers * self.states_per_block * self.idx_dim * elem_bytes(self.dtype)
    }

    /// ring 固定字节（所有 QSA 层合计；不入块账/prefix 快照）。
    pub(crate) fn ring_bytes(&self) -> usize {
        self.n_layers * self.max_seqs * self.ring_size * self.idx_dim * elem_bytes(self.dtype)
    }
}

/// **PLE conv 状态**的几何（Qwen4 的 n-gram 侧通道；P4）。
///
/// 与 QSA 的 ring 同律：**固定小账**、不进 prefix 快照 —— conv 状态是
/// "这条序列自己的进行态"，不是可共享前缀。spec 拒绝 draft 时的回滚
/// 需要另开快照（D6），本结构只管分配与布局。
///
/// 槽数必须等于 `PoolGeom.gdn_slots`：GDN 的 recurrence 与 PLE 的 conv 都是
/// **按活跃序列**的一份运行态，两者的槽表必须同源（引擎按同一个 slot 号
/// 发两边的核）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PleStatePlan {
    /// PLE 层数（Qwen4 = 1）。
    pub(crate) layers: usize,
    /// 通道数 `C = hc·H`（PLE gate/conv 的通道）。
    pub(crate) channels: usize,
    /// 每通道历史长度 `(K-1)·D`。
    pub(crate) state_len: usize,
    /// 并发序列槽数（= `gdn_slots`）。
    pub(crate) slots: usize,
}

impl PleStatePlan {
    fn validate(&self) -> Result<()> {
        if self.layers == 0 || self.channels == 0 || self.state_len == 0 || self.slots == 0 {
            return Err(ModelError::Msg(
                "PLE state: layers/channels/state_len/slots 必须 > 0".into(),
            ));
        }
        Ok(())
    }

    /// 槽表必须与 GDN 同源（同一条序列在两处用同一个 slot 号）。
    pub(crate) fn check_slots(&self, gdn_slots: usize) -> Result<()> {
        if self.slots != gdn_slots {
            return Err(ModelError::Msg(format!(
                "PLE state: slots {} ≠ gdn_slots {}（两端必须同源）",
                self.slots, gdn_slots
            )));
        }
        Ok(())
    }

    /// 固定字节（f32）：`layers × slots × C × state_len × 4`。
    pub(crate) fn bytes(&self) -> usize {
        self.layers * self.slots * self.channels * self.state_len * std::mem::size_of::<f32>()
    }
}

/// PLE conv 状态的实际块句柄（每 PLE 层一条 `[slots, C, state_len]` f32）。
pub(crate) struct PleStateBank {
    plan: PleStatePlan,
    states: Vec<BlockN>,
    /// **快照缓冲**（每层一条 `snap_slots × 行宽`；2026-12-13）。
    ///
    /// 为什么必须有：PLE conv 状态是**逐槽常驻**的序列历史（`[slots, C, K-1]`），
    /// 与 GDN 的 conv/rec 同级 —— 前缀命中时 `restore_snap` 只回灌 GDN 的话，
    /// 复用轮的 PLE gate/conv 会读到**上一任序列**的历史 ⇒ 同 prompt 两次不同文
    /// （实测：`prefix_cache` + `snap_device_slots>0` 时 `cached_tokens>0` 但输出不逐位）。
    /// 槽号与 GDN 同源（`PleStatePlan::check_slots`），所以两边同一个 `idx`。
    snaps: Vec<BlockN>,
    /// 快照槽数（= `snap_device_slots`；0 = 无快照池 ⇒ 快照缓冲不分配）
    snap_slots: usize,
}

impl PleStateBank {
    /// `snap_slots` = 引擎的快照槽数（`[store.gdn] snap_device_slots`）。
    pub(crate) async fn alloc<D: DeviceClient>(
        face: &mut D,
        plan: PleStatePlan,
        snap_slots: usize,
    ) -> Result<Self> {
        plan.validate()?;
        let n = plan.slots * plan.channels * plan.state_len;
        let mut states = Vec::with_capacity(plan.layers);
        for l in 0..plan.layers {
            states.push(zero_block(face, n, &format!("ple.state.{l}")).await?);
        }
        let mut snaps = Vec::with_capacity(plan.layers);
        for l in 0..plan.layers {
            // 空快照池 ⇒ 不分配（0 元素块 = 分配器拒），调用方按 `snap_slots>0` 用
            if snap_slots > 0 {
                snaps.push(
                    zero_block(
                        face,
                        snap_slots * plan.channels * plan.state_len,
                        &format!("ple.snap.{l}"),
                    )
                    .await?,
                );
            }
        }
        Ok(Self {
            plan,
            states,
            snaps,
            snap_slots,
        })
    }

    /// 每槽一行的元素数（`C × (K-1)`）。
    fn row_elems(&self) -> usize {
        self.plan.channels * self.plan.state_len
    }

    /// **快照片规格**（快照池布局的一部分；与 GDN 的片并列）。
    pub(crate) fn snap_pieces(&self) -> Vec<(BlockN, usize)> {
        let row_bytes = self.row_elems() * 4;
        self.snaps.iter().map(|b| (b.clone(), row_bytes)).collect()
    }

    /// 一条快照的 PLE 字节（布局对账用）。
    pub(crate) fn snap_bytes(&self) -> usize {
        self.snaps.len() * self.row_elems() * 4
    }

    /// 拍摄：会话槽 `gdn_slot` 的状态行 → 快照槽 `idx` 的行。
    fn snap_copies(
        &self,
        gdn_slot: usize,
        idx: usize,
        capture: bool,
    ) -> Vec<(Bytes, usize, Bytes, usize, usize)> {
        let row = self.row_elems() * 4;
        self.states
            .iter()
            .zip(&self.snaps)
            .map(|(st, sn)| {
                let (src, so, dst, doff) = if capture {
                    (st.0.clone(), gdn_slot * row, sn.0.clone(), idx * row)
                } else {
                    (sn.0.clone(), idx * row, st.0.clone(), gdn_slot * row)
                };
                (src, so, dst, doff, row)
            })
            .collect()
    }

    pub(crate) fn bytes(&self) -> usize {
        self.plan.bytes()
    }

    /// **清一个槽的 conv 状态**（新会话入场时与 GDN 同律）。
    ///
    /// PLE 的 conv 历史是**跨 token 递推**状态，和 GDN 的 rec 一样属于
    /// "序列私有"。此前只有 `alloc` 时的零初始化、没有逐会话清零 ⇒
    /// 同一槽被下一会话复用时，首 chunk 的 gate/conv 会读到上一会话的历史
    /// （2026-12-05 L4：PLE 开才出现的会话间污染）。槽数由
    /// `PleStatePlan::check_slots` 与 GDN 强制同源，所以这里按同一个 slot 清。
    pub(crate) async fn reset_slot<D: DeviceClient>(
        &self,
        face: &mut D,
        slot: usize,
    ) -> Result<()> {
        if slot >= self.plan.slots {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "PLE state reset: slot {slot} 越界（slots={}）",
                    self.plan.slots
                ),
            });
        }
        let row_elems = self.plan.channels * self.plan.state_len;
        for (l, (bn, _)) in self.states.iter().enumerate() {
            face.memset_zero_at(bn, slot * row_elems * 4, row_elems * 4)
                .await
                .map_err(|e| ModelError::EngineInvariant {
                    what: format!("PLE state reset: 层 {l} 清零失败: {e}"),
                })?;
        }
        Ok(())
    }

    /// 每层的状态叶子：`[slots, C, state_len]` f32（核按 `slot` 索引）。
    pub(crate) fn leaves(&self) -> Vec<TensorOps> {
        self.states
            .iter()
            .map(|b| {
                block_leaf(
                    &b.0,
                    vec![self.plan.slots, self.plan.channels, self.plan.state_len],
                )
            })
            .collect()
    }
}

/// QSA indexer cache 的实际块句柄。
///
/// **compressed** 是 `pool_layout` 的额外 piece ⇒ store 的 prefix 快照/换出
/// 会随主 KV 块一起搬它；**ring** 是固定小张量，不做 prefix 快照。
pub(crate) struct QsaBank {
    plan: QsaCachePlan,
    compressed: Vec<BlockN>,
    ring: Vec<BlockN>,
    /// 跨 chunk raw K tail `[max_seqs, 3, idx_dim]`（每层一块；每步原地更新）
    carry: Vec<BlockN>,
    /// carry 有效行数 `[max_seqs]` U32（每层一块）
    carry_len: Vec<BlockN>,
}

impl QsaBank {
    pub(crate) async fn alloc<D: DeviceClient>(
        face: &mut D,
        nb_kv: usize,
        plan: QsaCachePlan,
    ) -> Result<Self> {
        plan.validate()?;
        if nb_kv == 0 {
            return Err(ModelError::Msg("QSA cache: nb_kv = 0".into()));
        }
        let c_elems = nb_kv * plan.states_per_block * plan.idx_dim;
        let r_elems = plan.max_seqs * plan.ring_size * plan.idx_dim;
        let carry_elems = plan.max_seqs * 3 * plan.idx_dim;
        let mut compressed = Vec::with_capacity(plan.n_layers);
        let mut ring = Vec::with_capacity(plan.n_layers);
        let mut carry = Vec::with_capacity(plan.n_layers);
        let mut carry_len = Vec::with_capacity(plan.n_layers);
        for l in 0..plan.n_layers {
            compressed.push(zero_block_dt(face, c_elems, plan.dtype, &format!("qsa.c.{l}")).await?);
            ring.push(zero_block_dt(face, r_elems, plan.dtype, &format!("qsa.r.{l}")).await?);
            carry.push(zero_block_dt(face, carry_elems, plan.dtype, &format!("qsa.k.{l}")).await?);
            // carry_len = 有效行数；零初始化 = 首 chunk 无 tail。
            // 存储按 F32 分配（4B 同宽；CpuFace 值域只有 f32/f16/bf16），
            // 设备叶按 U32 声明 —— 零块位型两种 dtype 相同（全 0）。
            carry_len
                .push(zero_block_dt(face, plan.max_seqs, Dtype::F32, &format!("qsa.n.{l}")).await?);
        }
        Ok(Self {
            plan,
            compressed,
            ring,
            carry,
            carry_len,
        })
    }

    pub(crate) fn block_bytes(&self) -> usize {
        self.plan.bytes_per_block()
    }

    pub(crate) fn ring_bytes(&self) -> usize {
        self.plan.ring_bytes()
    }

    /// store 的块布局片：每 QSA 层一个压缩平面，步长 = 每主块压缩行字节。
    pub(crate) fn pool_pieces(&self) -> Vec<owl_store::PieceSpec> {
        let stride = self.plan.states_per_block * self.plan.idx_dim * elem_bytes(self.plan.dtype);
        self.compressed
            .iter()
            .map(|c| owl_store::PieceSpec {
                buf: c.0.clone(),
                stride_bytes: stride,
            })
            .collect()
    }

    /// **模型侧每层 cache**（`Qwen4Qsa` 的 `QsaLayerCache`；与 full 层同序）。
    ///
    /// 三件：compressed（随主 KV 块走）、carry / carry_len（固定小账）。
    /// `ring` 暂留未用（owl 用 carry + 主池覆盖 open group 语义）。
    pub(crate) fn layer_caches(
        &self,
        nb_kv: usize,
    ) -> Vec<owl_models::layers::qwen4_qsa::QsaLayerCache> {
        let p = self.plan;
        self.compressed
            .iter()
            .zip(&self.carry)
            .zip(&self.carry_len)
            .map(|((c, k), n)| owl_models::layers::qwen4_qsa::QsaLayerCache {
                compressed: block_leaf_dt(
                    &c.0,
                    vec![nb_kv, p.states_per_block, 1, p.idx_dim],
                    p.dtype,
                ),
                carry: block_leaf_dt(&k.0, vec![p.max_seqs, 3, p.idx_dim], p.dtype),
                carry_len: block_leaf_dt(&n.0, vec![p.max_seqs], Dtype::U32),
            })
            .collect()
    }

    /// 快照/清零面用的计划（只读）。
    pub(crate) fn plan(&self) -> QsaCachePlan {
        self.plan
    }

    /// 逐层 carry 原始块（`[max_seqs,3,idx_dim]`）。
    pub(crate) fn carry_bufs(&self) -> &[BlockN] {
        &self.carry
    }

    /// 逐层 carry_len 原始块（`[max_seqs]` U32）。
    pub(crate) fn carry_len_bufs(&self) -> &[BlockN] {
        &self.carry_len
    }

    /// 模型侧叶子：`(compressed [nb,states,1,dim], ring [max_seqs,ring,1,dim])`。
    pub(crate) fn caches(&self, nb_kv: usize) -> Vec<(TensorOps, TensorOps)> {
        let p = self.plan;
        self.compressed
            .iter()
            .zip(&self.ring)
            .map(|(c, r)| {
                (
                    block_leaf_dt(&c.0, vec![nb_kv, p.states_per_block, 1, p.idx_dim], p.dtype),
                    block_leaf_dt(&r.0, vec![p.max_seqs, p.ring_size, 1, p.idx_dim], p.dtype),
                )
            })
            .collect()
    }
}

struct GdnBlocks {
    conv_q: BlockN,
    conv_k: BlockN,
    conv_v: BlockN,
    rec: BlockN,
}

/// 元素字节宽(账口径唯一产地:坑册 §42 —— 块句柄自述 dtype 是标注,
/// 但**同进程内** GPU 面的 dtype 就是真值;跨 face 的字节真源另见调用方)。
pub(crate) fn elem_bytes(d: Dtype) -> usize {
    match d {
        Dtype::F16 | Dtype::BF16 => 2,
        Dtype::F32 | Dtype::U32 => 4,
        // 8 位族(§S 2026-10-17 dtype 分离):fp8×2 / int8 各自点名,同宽 1
        Dtype::U8 | Dtype::F8E4M3 | Dtype::F8E5M2 | Dtype::I8 => 1,
    }
}

/// prefill 块构造所需维度账(run 期从 spec 提取;Copy 免 Clone 传播)
#[derive(Clone, Copy)]
pub(crate) struct ModelDims {
    pub(crate) hq: usize,
    pub(crate) hkv: usize,
    pub(crate) hd: usize,
    pub(crate) nk: usize,
    pub(crate) hk: usize,
    pub(crate) nv: usize,
    pub(crate) hv: usize,
    pub(crate) hidden: usize,
    pub(crate) dtype: Dtype,
}

/// GDN 状态叶子四件套(slots 由调用方按步注入;见 gdn_caches)
pub(crate) struct GdnLeaf {
    pub(crate) conv_q: TensorOps,
    pub(crate) conv_k: TensorOps,
    pub(crate) conv_v: TensorOps,
    pub(crate) rec: TensorOps,
}

/// **每 token KV 字节**(纯函数;S4 ④ 提取 —— 池容量公式的**测试锚点**)。
///
/// 口径(与 `StatePool::alloc` 同源):主池 = 每层每 token `2(K+V) × hkv × hd`
/// × 元素宽(f16=2 / fp8=1);草稿池按 token 线性。**TP 分片自动生效**:
/// `dims.hkv/hd` 来自 sharded spec ⇒ 每 rank 的 KV 体积按头数切分。
#[cfg(test)] // 只被单测消费(池容量公式的锚点);生产路径另有 alloc 内联算式
pub(crate) fn kv_per_tok_bytes(
    n_full: usize,
    dims: &ModelDims,
    kv_1byte: bool,
    dflash: bool,
) -> usize {
    (n_full * 2 * dims.hkv * dims.hd) * if kv_1byte { 1 } else { 2 }
        + if dflash { 5 * 2 * 8 * 128 * 2 } else { 0 } // 草稿池按 token 线性(页取整后略同)
}

/// 设备状态块池(KV paged 池 / GDN 行 / 快照池 / 持久块表)。
/// 治理对象(charter A1 味):S2 图档与执行器只经方法面触碰状态块,
/// 不直摸块句柄。
/// **prefill 瞬态预算**(代码派生;2048 chunk ⇒ 896MiB)。
///
/// 线性项 = `chunk × 11/32 MiB`(实测 ≈0.344 MiB/tok);192MiB 覆盖图执行
/// 尾差、分配器/碎片。改 chunk 自动跟随,不需要每档手配。
pub(crate) fn prefill_transient_mb(chunk_tokens: usize) -> u64 {
    // 单一产地 = shared（cuda 的 vram-guard 也读同一算式）。
    owl_shared::config::memory::prefill_transient_mb(chunk_tokens)
}

/// 池装配计划(engine run 从 knobs/spec_mode 派生;显式依赖律的
/// 参数对象 —— 原散列布尔/数值参数群收编:量化 = KvQuant 枚举,
/// 投机形态 = SpecMode 枚举,互斥语义由派生保证,调用点零自洽负担)
#[derive(Clone, Debug)]
pub(crate) struct PoolPlan {
    /// 单会话容量(= max_context_length_tokens)
    pub seq_tokens: usize,
    /// 池容量(token;**`pool_auto = true` 时本值被忽略**,按 `seq_tokens` 自动)
    pub pool_tokens: usize,
    /// **池容量自动派生**(`[store].pool_tokens` 未写;2026-10-21 用户令:
    /// "池子一般不需要手动指定 —— 算出来、把最大 ctx 显示出来")。
    ///
    /// 自动档语义:**并发感知** —— 池 = `min(cap − transient, seq_tokens × 并发数)`;
    /// 并发数 = `max_batch`(1 = 单会话语义，逐字节旧行为)。
    /// 显存治理器的 `cap` 退化为**上限校验 + 报告**(`ctx_max = cap − page`);
    /// `seq_tokens > ctx_max` ⇒ 拒启并给出可服务的最大 ctx。
    pub pool_auto: bool,
    /// **自动池的并发份数**（= `[runtime] max_batch`，至少 1）。
    ///
    /// 为什么池要乘并发：`seq_tokens` 是**单请求**上限，不是池上限；
    /// 两个 100k 会话各自 32k 生成需要 264k token，旧实现池 = 262k
    /// ⇒ 第二个请求必然撞墙。`cap` 是显存预算允许的总池，必须用满。
    pub pool_sessions: usize,
    /// **最终 query replay**(KVMem §5.2):需要专用 GDN 回滚缓冲。
    pub query_replay: bool,
    /// **允许池小于上下文**(锁①;`[kvmem].pool_overcommit`)。
    ///
    /// 关着时池有硬下限 `nb ≥ ceil(seq_tokens/page)` ⇒ **选择层只省访问面、
    /// 不省显存**。开着才允许 `pool_tokens` 真的压小,把 KV 挤到宿主。
    /// ⚠️ 只有引擎侧已验过"虚拟化真的开着"才会传 true(engine 侧判据已行;
    /// 本件只执行事实,不做策略)。
    pub pool_overcommit: bool,
    /// 主池 KV 量化
    pub kv: owl_models::env::KvQuant,
    /// FI 直读面启用的池量化(None = 无 FI 面)。
    /// **不是影子池量化** —— 影子池已随统一契约 P3 删除;本字段现在只表示
    /// "FI prefill 面启用",量化恒等于主池 `kv`(名随实)
    pub fi_quant: Option<owl_models::env::KvQuant>,
    /// 草稿池量化
    pub draft_kv: owl_models::env::KvQuant,
    /// **Qwen4 自带 MTP**：草稿层是 QSA ⇒ 需要 compressed/carry 缓存
    /// （`DraftBank::mtp_qsa`）。false = legacy MTP（普通 KV）。
    pub mtp_qsa: bool,
    /// **本引擎的 rank 数**(1 = 单卡;2 = TP2)—— 仅诊断/旧算式用;
    /// 2026-10-24 起池容量读 `vram` 快照(本卡),不再摊全局 LIVE。
    pub tp_ranks: usize,
    /// **池分配前的每卡 live 基线**(TP2:两 rank 共用同一快照)。
    /// `None` = 旧路/测试,回退本设备快照的 live。
    /// 为什么必须固定:池是逐 rank 分配的;rank1 计算时 rank0 池已进
    /// 本 rank 的账(per-device)不会串,但测试/旧路仍留 fallback。
    pub live_baseline_per_card: Option<u64>,
    /// **本 rank 的显存快照**(total/free/live;2026-10-24 per-device 账)。
    /// 池容量决策只读它,不再读 `owl_shared::vram` 全局三元组。
    pub vram: VramSnapshot,
    /// **草稿池几何**(层数, hkv, hd;**分片后**;P2.1-b)。`None` = 非 DFlash2 档
    /// ⇒ 池不分配;`Some` ⇒ 用它替掉写死的 `DRAFT_POOL`(双 rank 下 hkv 减半)
    pub draft_geom: Option<(usize, usize, usize)>,
    /// **DFlash2 草稿 ring 的一轮输出预留 token 数**
    /// （`[spec] draft_ring_output_reserve`）。只参与 ring 固定项与 `ring_cap`；
    /// 0 = 只留窗口 + 自块。
    pub draft_ring_reserve: usize,
    /// 草稿 dtype(与 `spec_runtime::draft_dt` 同源:恒 BF16 —— 单源
    /// `qwen35::draft_exec_dt`)
    pub draft_dt: Dtype,
    /// 投机形态(快照/MTP 链/草稿池三件的唯一事实来源)
    pub spec_mode: crate::spec_runtime::SpecMode,
    /// 投机深度(verify 块 = depth+1;verify v2 scratch 定形用;0 = off)
    pub spec_depth: usize,
    /// MTP 草稿 KV 物理环(T5;None = 线性分配)
    pub mtp_ring: Option<MtpRingPlan>,
    /// XQA verify 臂(SPEC_DEC=1 `M_TILESIZE=32`)
    pub xqa_verify: bool,
    /// XQA 裸 decode 臂(SPEC_DEC=1 `M_TILESIZE=16`)
    pub xqa_decode: bool,
    /// **XQA prefill 臂**(chunked q=T;同一份 `M_TILESIZE=32` 实例化)
    /// GDN 行容量
    pub gdn_slots: usize,
    /// **合批上限**(B5.1;1 = 串行)。>1 ⇒ 分配批页表块 + seqs=N 注意力 scratch
    pub max_batch: usize,
    /// spec 快照池深度
    pub snap_device_slots: usize,
    /// **显存治理占比**(0 = 治理禁用;1.0 = 吃满驱动 free)
    pub vram_budget: f64,
    /// 单值总预留 MiB(图执行/warmup/碎片;prefill 瞬态另算)
    pub vram_activation_reserve: u64,
    /// **prefill 瞬态预算 MiB**(**代码派生，不配置**)。
    ///
    /// 口径 = `chunk × 11/32 + 192`(2048 chunk ⇒ 896MiB)。192 覆盖图执行
    /// 超出 `vram_activation_reserve` 的尾差、分配器/碎片;池 = `cap − 本值/per_tok`。
    /// 不再从配置读取;改 `prefill_chunk` 自动跟随。
    pub prefill_transient_mb: u64,
    /// **选择层视图块表槽**(B-2;`OWL_COVERAGE_PROBE=1` = 召回点探针档)。
    /// true ⇒ 主池多分配一个 `[1, nb]` 的视图页表块(内容 = **选中块**的物理页
    /// 按时间序;每召回点重写),与全量块表 `bt` **并存**(两者都要在场:
    /// 视图给选择层用,全量给 dense 对照与未选中块的回灌)。
    pub select_view: bool,
}

/// **状态池**(2026-10-21 S5 收户):四户组合,字段私有。
///
/// 为什么拆:原结构 31 个字段一袋 —— 几何(不变量)、主 KV 池、GDN 户、
/// 草稿/投机户、诊断旋钮混在一起,新增特性只能继续往袋里塞 `Option`。
/// 现在按**寿命与归属**分开:
///
/// | 户 | 内容 | 可变性 |
/// |---|---|---|
/// | [`PoolGeom`] | 尺寸/页数/dtype/档位旋钮 | **boot 后只读**(`Copy`) |
/// | [`KvBank`] | 主 KV 池 + 页表 + attention scratch + 表槽 | 运行期重写(内容) |
/// | [`GdnBank`] | GDN 格 + 前缀快照池 | 运行期重写(内容) |
/// | [`DraftBank`] | MTP/DFlash2 草稿池 + 草稿块表 + spec 快照 | 运行期重写(内容) |
///
/// 纪律:三户的字段**私有**(只有本模块能摸);对外只给语义方法
/// (`kv_caches()` / `write_bt()` / `snap_place()` …)。
pub(crate) struct StatePool {
    pub(crate) geom: PoolGeom,
    pub(crate) kv: KvBank,
    pub(crate) gdn: GdnBank,
    pub(crate) draft: DraftBank,
    /// Qwen4 QSA indexer 侧 cache（可选；None = 本模型无 QSA）。
    pub(crate) qsa: Option<QsaBank>,
    /// **Qwen4 MTP 草稿层的 QSA indexer cache**（1 层；`None` = 本档无 Qwen4 MTP）。
    ///
    /// 为什么必须**独立一份**：草稿层读写的 KV 是 `draft.mtp_kvs`（草稿池），
    /// 而主池的 `qsa` 是按**主 KV 页**索引的 —— 两者是两套物理页。
    /// 但两者的页号空间同尺（`mtp_pages == geom.nb` 时）⇒ 同一页号又是同一
    /// 压缩行，由 `attach_qsa_mtp` 显式断言（施工单 §37.5-2）。
    pub(crate) qsa_mtp: Option<QsaBank>,
    /// PLE conv 状态（可选；None = 本模型无 PLE）。
    pub(crate) ple: Option<PleStateBank>,
    /// **chunk 流水用的 A/B 槽指针**（0/1 交替；`next_prefill_buf()` 取并翻转）。
    /// 现在管：FI 表四件 + GDN 序列表（每 chunk 覆写的持久槽）。
    prefill_buf: std::cell::Cell<u8>,
}

impl StatePool {
    /// 主 KV 池层视图(外部只读面;写只经本模块方法)。
    pub(crate) fn kvs(&self) -> &[KvBlocks] {
        self.kv.kvs()
    }

    /// 附加 QSA indexer cache（Qwen4 profile 在 `StatePool::alloc` 之后调用）。
    ///
    /// 压缩平面加入主 KV 的 `PoolLayout` pieces ⇒ prefix 快照/换出自动包含；
    /// ring 是固定小账，不入块账。`n_layers` 必须等于主 KV full 层数。
    pub(crate) async fn attach_qsa<D: DeviceClient>(
        &mut self,
        face: &mut D,
        plan: QsaCachePlan,
    ) -> Result<()> {
        if self.qsa.is_some() {
            return Err(ModelError::Msg("QSA cache 已附加（重复 attach）".into()));
        }
        if plan.n_layers != self.kv.kvs.len() {
            return Err(ModelError::Msg(format!(
                "QSA cache: n_layers {} ≠ 主 KV full 层数 {}",
                plan.n_layers,
                self.kv.kvs.len()
            )));
        }
        // top-k 的 gmax 不能超过池压缩行数（否则 select 的门会拒：可见范围被池
        // 本身截断 ⇒ 配置里 max_ctx 与池容量不一致，boot 期就该拒）。
        let pool_rows = self.geom.nb_kv * plan.states_per_block;
        if plan.gmax > pool_rows {
            return Err(ModelError::Msg(format!(
                "QSA cache: gmax {} > 池压缩行数 {pool_rows}（max_ctx 超过池容量？）",
                plan.gmax
            )));
        }
        let bank = QsaBank::alloc(face, self.geom.nb_kv, plan).await?;
        owl_shared::log_info!(
            "boot",
            "QSA indexer cache: {} 层 × {} states × {} dim（块账 +{} KiB/块）, ring {} KiB",
            plan.n_layers,
            plan.states_per_block,
            plan.idx_dim,
            bank.block_bytes() / 1024,
            bank.ring_bytes() / 1024,
        );
        self.qsa = Some(bank);
        Ok(())
    }

    /// **附加 PLE conv 状态**（Qwen4 profile 在 `StatePool::alloc` 之后调用）。
    ///
    /// 槽表必须与 `gdn_slots` 同源（同一条序列两边共用 slot 号）；分配是
    /// 固定小账（`layers × slots × C × state_len × 4`），不进块账/prefix。
    pub(crate) async fn attach_ple_state<D: DeviceClient>(
        &mut self,
        face: &mut D,
        plan: PleStatePlan,
    ) -> Result<()> {
        if self.ple.is_some() {
            return Err(ModelError::Msg("PLE state 已附加（重复 attach）".into()));
        }
        plan.check_slots(self.geom.gdn_slots)?;
        let snap_slots = self.gdn.snaps.keys.len();
        let bank = PleStateBank::alloc(face, plan, snap_slots).await?;
        owl_shared::log_info!(
            "boot",
            "PLE conv 状态: {} 层 × {} 槽 × {} ch × {} 历史（固定 {} KiB）",
            plan.layers,
            plan.slots,
            plan.channels,
            plan.state_len,
            bank.bytes() / 1024,
        );
        self.ple = Some(bank);
        Ok(())
    }

    /// **QSA 跨 chunk raw-K carry 的按 seq 清零**（2026-12-13）。
    ///
    /// 为什么必须做：`carry/carry_len`（`[S,3,idx_dim]`）是**逐 seq 常驻**的
    /// open-group 尾巴，**不进快照**；而前缀复用按整块（page=32）命中，
    /// `compress | page` ⇒ 命中点必定是 group 边界 ⇒ 该处正确值就是**空**。
    /// 不清的话，复用轮的第一个压缩组会吃到**上一轮/上一任序列**的尾 K
    /// ⇒ 目标 hidden 微变（argmax 多数不变 ⇒ 看着"没错"，但文本不逐位）。
    /// 实测：`prefix_cache=true` + `snap_device_slots>0` 时同 prompt 两次不同文，
    /// 修掉快照缺 PLE 后仍复现 ⇒ 就是这个尾巴。
    ///
    /// 只清 `seq` 那一行（`[seq]` 的 carry_len + `[seq,3,d]` 的 carry），
    /// 并发档下不碰别的序列。
    pub(crate) async fn reset_qsa_carry<D: DeviceClient>(
        &self,
        face: &mut D,
        seq: usize,
    ) -> Result<()> {
        let Some(q) = &self.qsa else {
            return Ok(());
        };
        let p = q.plan();
        if seq >= p.max_seqs {
            return Err(ModelError::EngineInvariant {
                what: format!("QSA carry reset: seq {seq} 越界（max_seqs={}）", p.max_seqs),
            });
        }
        let carry_row = 3 * p.idx_dim * p.dtype.size_bytes();
        for (l, carry) in q.carry_bufs().iter().enumerate() {
            face.memset_zero_at(&carry.0, seq * carry_row, carry_row)
                .await
                .map_err(|e| ModelError::EngineInvariant {
                    what: format!("QSA carry reset: 层 {l} carry 清零失败: {e}"),
                })?;
        }
        // `carry_len`：每 seq 一个 U32
        for (l, n) in q.carry_len_bufs().iter().enumerate() {
            face.memset_zero_at(&n.0, seq * 4, 4)
                .await
                .map_err(|e| ModelError::EngineInvariant {
                    what: format!("QSA carry reset: 层 {l} carry_len 清零失败: {e}"),
                })?;
        }
        Ok(())
    }

    /// PLE 状态叶子（None = 本模型无 PLE）；每层 `[slots, C, state_len]` f32。
    pub(crate) fn ple_states(&self) -> Option<Vec<TensorOps>> {
        self.ple.as_ref().map(PleStateBank::leaves)
    }

    /// PLE conv 状态的固定字节账（boot 报告/预算用）。
    pub(crate) fn ple_state_bytes(&self) -> usize {
        self.ple.as_ref().map_or(0, PleStateBank::bytes)
    }

    /// QSA cache 叶子（None = 本模型无 QSA）；每层 `(compressed, ring)`。
    pub(crate) fn qsa_caches(&self) -> Option<Vec<(TensorOps, TensorOps)>> {
        self.qsa.as_ref().map(|q| q.caches(self.geom.nb_kv))
    }

    /// **QSA 每层持久 cache**（模型 `ForwardCtx.qsa_kvs` 的唯一来源）。
    pub(crate) fn qsa_layer_caches(
        &self,
    ) -> Option<Vec<owl_models::layers::qwen4_qsa::QsaLayerCache>> {
        self.qsa.as_ref().map(|q| q.layer_caches(self.geom.nb_kv))
    }

    /// **挂上 Qwen4 MTP 草稿层的 QSA cache（1 层）**（2026-12-13 W20 / W2）。
    ///
    /// 前置：主池已 attach_qsa（同 `idx_dim`/`compress` 语义）、草稿 KV 池在场
    /// （`spec.draft=mtp` ⇒ `DraftBank::mtp_kvs`）。页号空间必须与草稿 KV 池
    /// **逐页同尺**（`mtp_pages == geom.nb_kv`）—— 否则“同一页号 ⇒ 同一压缩行”
    /// 不成立，压缩行长与 KV 行会错位（静默毒化，不崩）。
    pub(crate) async fn attach_qsa_mtp<D: DeviceClient>(
        &mut self,
        face: &mut D,
        plan: QsaCachePlan,
    ) -> Result<()> {
        if self.qsa_mtp.is_some() {
            return Err(ModelError::Msg(
                "QSA(mtp): 已 attach 过（幂等拒）".into(),
            ));
        }
        if plan.n_layers != 1 {
            return Err(ModelError::Msg(format!(
                "QSA(mtp): 草稿层只有 1 层，plan.n_layers = {}",
                plan.n_layers
            )));
        }
        if self.draft.mtp_kvs.is_none() {
            return Err(ModelError::Msg(
                "QSA(mtp): 草稿 KV 池不在场（spec.draft 不是 mtp？）".into(),
            ));
        }
        if self.draft.mtp_pages != self.geom.nb_kv {
            return Err(ModelError::Msg(format!(
                "QSA(mtp): 草稿 KV 页数 {} ≠ 主池页数 {}（压缩行与 KV 行不同尺）",
                self.draft.mtp_pages, self.geom.nb_kv
            )));
        }
        let pool_rows = self.geom.nb_kv * plan.states_per_block;
        if plan.gmax > pool_rows {
            return Err(ModelError::Msg(format!(
                "QSA(mtp): gmax {} > 草稿压缩行数 {pool_rows}",
                plan.gmax
            )));
        }
        let bank = QsaBank::alloc(face, self.draft.mtp_pages, plan).await?;
        owl_shared::log_info!(
            "boot",
            "QSA(mtp) indexer cache: 1 层 × {} states × {} dim（块账 +{} KiB）, ring {} KiB",
            plan.states_per_block,
            plan.idx_dim,
            bank.block_bytes() / 1024,
            bank.ring_bytes() / 1024,
        );
        self.qsa_mtp = Some(bank);
        Ok(())
    }

    /// **草稿层的 QSA cache 叶子**（`ForwardCtx.qsa_cache` 的唯一来源）。
    pub(crate) fn qsa_mtp_cache(&self) -> Option<owl_models::layers::qwen4_qsa::QsaLayerCache> {
        let bank = self.qsa_mtp.as_ref()?;
        bank.layer_caches(self.draft.mtp_pages)
            .into_iter()
            .next()
    }

    /// 草稿层的 QSA 步表几何（`compress`/`ring` 取草稿自己的 indexer 事实）。
    pub(crate) fn qsa_mtp_page_cfg(
        &self,
    ) -> Option<owl_models::layers::qwen4_qsa::paged::QsaPagedCfg> {
        let q = self.qsa_mtp.as_ref()?;
        Some(owl_models::layers::qwen4_qsa::paged::QsaPagedCfg {
            tokens_per_block: q.plan.states_per_block * q.plan.compress,
            compress: q.plan.compress,
            ring_size: q.plan.ring_size,
        })
    }

    /// 草稿层的 QSA top-k `gmax`（派生期已过 smem 门）。
    pub(crate) fn qsa_mtp_gmax(&self) -> Option<usize> {
        self.qsa_mtp.as_ref().map(|q| q.plan.gmax)
    }

    /// **QSA 每步 metadata 的几何**（`None` = 无 QSA）。
    pub(crate) fn qsa_page_cfg(&self) -> Option<owl_models::layers::qwen4_qsa::paged::QsaPagedCfg> {
        self.qsa
            .as_ref()
            .map(|q| owl_models::layers::qwen4_qsa::paged::QsaPagedCfg {
                tokens_per_block: q.plan.states_per_block * q.plan.compress,
                compress: q.plan.compress,
                ring_size: q.plan.ring_size,
            })
    }

    /// **QSA top-k 的 gmax**（`None` = 无 QSA；派生期已过 smem 门）。
    pub(crate) fn qsa_gmax(&self) -> Option<usize> {
        self.qsa.as_ref().map(|q| q.plan.gmax)
    }

    // ── 表件写入的**接口函数**(S6e)──
    // 状态归 `KvBank` 所有 ⇒ 逻辑在 `impl KvBank`;这里只是池的对外接口
    // (引擎拿的是 `StatePool`,不该为写三张表去拆组合)。

    /// **FI plan 表规格**(唯一构造点):`t` 行 × `ctx_total` 列,几何取自池。
    ///
    /// 三个刷表点(桶图 / decode / verify)原本各拼一份 `FiPlanSpec` ——
    /// 任何几何口径变化都要三处同步。
    pub(crate) fn fi_plan_spec(
        &self,
        t: usize,
        ctx_total: usize,
        window_left: i32,
    ) -> owl_iface::contract::FiPlanSpec {
        let d = self.geom.dims;
        owl_iface::contract::FiPlanSpec::single(
            t,
            ctx_total,
            d.hq,
            d.hkv,
            d.hd,
            self.geom.page,
            window_left,
        )
    }

    /// **批化 FI plan 规格**(M2b):`seqs` 逐序列 `(q 行数, KV token 数)`。
    ///
    /// 页数 = `ceil(tokens/page)` —— 与引擎写进 `fi_indptr` 的口径同源
    /// (单源:本函数);`t` / `ctx_total` 进键、日志(后者取最大值:批轮
    /// 没有单一 ctx)。
    pub(crate) fn fi_plan_spec_batch(
        &self,
        seqs: &[(usize, usize)],
        window_left: i32,
    ) -> Result<owl_iface::contract::FiPlanSpec> {
        let d = self.geom.dims;
        let page = self.geom.page.max(1);
        if seqs.is_empty() || seqs.len() > owl_iface::contract::FI_PLAN_MAX_BATCH {
            return Err(owl_iface::contract::ModelError::Msg(format!(
                "批 FI plan 序列数 {} 非法(1..={})",
                seqs.len(),
                owl_iface::contract::FI_PLAN_MAX_BATCH
            )));
        }
        let mut out = [(0u32, 0u32); owl_iface::contract::FI_PLAN_MAX_BATCH];
        for (i, &(rows, ctx)) in seqs.iter().enumerate() {
            if rows == 0 || ctx == 0 {
                return Err(owl_iface::contract::ModelError::Msg(format!(
                    "批 FI plan 第 {i} 序列的 rows/ctx 为 0(rows={rows} ctx={ctx})"
                )));
            }
            out[i] = (rows as u32, ctx.div_ceil(page).max(1) as u32);
        }
        Ok(owl_iface::contract::FiPlanSpec {
            t: seqs.iter().map(|&(r, _)| r).sum(),
            ctx_total: seqs.iter().map(|&(_, c)| c).max().unwrap_or(0),
            hq: d.hq,
            hkv: d.hkv,
            hd: d.hd,
            page: self.geom.page,
            window_left,
            b: seqs.len(),
            seqs: out,
        })
    }

    /// **M4（chunk 流水）**：本 chunk 用哪一份 A/B 持久表槽 —— 取当前值并翻转。
    ///
    /// 为什么需要：FI 表四件与 GDN 序列表都是**每 chunk 覆写的持久槽**。M4 之后
    /// 「处理 chunk c 时 c−1 的末段可能仍在飞」，写同一份就会踩在飞 kernel 的读面上
    /// （隔离实验：删掉 chunk 边界同步后立刻 `末块缺 logits`）。两份交替 ⇒ 写新读旧。
    pub(crate) fn next_prefill_buf(&self) -> usize {
        let b = self.prefill_buf.get() as usize;
        self.prefill_buf.set((b ^ 1) as u8);
        b
    }

    /// **本 eval 的 Htod 场地**（见 [`HtodSlabBlocks`]）；`buf` 与 FI/GDN 表同拍。
    pub(crate) fn htod_slab(&self, buf: usize) -> Option<(Bytes, usize)> {
        self.kv.htod_slab(buf)
    }

    /// FI 表四件写入(见 [`KvBank::write_fi_tables`])。
    /// `buf` = 本轮用哪一份（A/B；调用方每 chunk 交替，见 `StatePool::next_prefill_buf`）。
    pub(crate) async fn write_fi_tables<D: DeviceClient>(
        &self,
        face: &mut D,
        fi: &crate::exec::prefill_chunk::FiTables,
        buf: usize,
    ) -> Result<FiTableLeaves> {
        self.kv.write_fi_tables(face, fi, buf).await
    }

    /// GDN 序列表写入(见 [`KvBank::write_gdn_tables`])。
    pub(crate) async fn write_gdn_tables<D: DeviceClient>(
        &self,
        face: &mut D,
        t_real: usize,
        nt: usize,
        buf: usize,
    ) -> Result<Option<GdnTableSlotOwned>> {
        self.kv.write_gdn_tables(face, t_real, nt, buf).await
    }
}

/// **KV 池别**（模型层事实，不是执行分支）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KvPoolKind {
    /// 全注意力：完整 ctx KV。
    Full,
    /// 滑动窗口：SWA 池（P2 起缩容；P1 仍 = full 页数）。
    Swa,
}

/// **按模型层序的 KV 池计划**（kvi 游标顺序 = full mixer 层序）。
#[derive(Clone, Debug, Default)]
pub(crate) struct KvLayerPlan {
    /// 每个 full mixer 层一项（Qwen 只含 full 层；Spark 含 36 层）。
    pub(crate) kinds: Vec<KvPoolKind>,
    pub(crate) n_full: usize,
    pub(crate) n_swa: usize,
    /// sliding 窗口上限（模型事实；0 = 无 sliding 层）。
    pub(crate) window: usize,
}

impl KvLayerPlan {
    /// 由模型事实派生：`layer_types` = full/GDN；`layer_windows` = 逐层窗口。
    /// 空 `layer_windows` = 旧模型，全部按 Full（行为不变）。
    fn from_spec(layer_types: &[bool], layer_windows: &[usize]) -> Self {
        let mut kinds = Vec::with_capacity(layer_types.iter().filter(|f| **f).count());
        let mut n_full = 0;
        let mut n_swa = 0;
        for (i, &full) in layer_types.iter().enumerate() {
            if !full {
                continue;
            }
            let sliding = layer_windows.get(i).copied().unwrap_or(0) > 0;
            if sliding {
                kinds.push(KvPoolKind::Swa);
                n_swa += 1;
            } else {
                kinds.push(KvPoolKind::Full);
                n_full += 1;
            }
        }
        let window = layer_windows
            .iter()
            .copied()
            .filter(|w| *w > 0)
            .max()
            .unwrap_or(0);
        Self {
            kinds,
            n_full,
            n_swa,
            window,
        }
    }
}

/// **池几何 / 档位**(boot 期定型,运行期只读)。
#[derive(Clone, Copy)]
pub(crate) struct PoolGeom {
    /// 池几何输入(spec 提取;prefill 叶子构造/执行器 dtype 分支用)
    pub(crate) dims: ModelDims,
    /// paged 池几何(页;legacy 模式 page = 容量,nb = 1)
    pub(crate) page: usize,
    /// **管理面**页数(store 块腿/会话块表/FI 页链槽只认这些)
    pub(crate) nb: usize,
    /// **物理**页数(历史字段;prefill 桶退役后恒 = `nb`)
    pub(crate) nb_kv: usize,
    pub(crate) paged: bool,
    /// GDN 行容量(knobs.gdn_slots,boot 定谳;原自由函数 gdn_slots())
    pub(crate) gdn_slots: usize,
    /// FI 直读旗标(统一契约 P3:影子池删除,FI 直读主池 kNHD 叶子)
    pub(crate) fi_face: bool,
    /// **主 KV 池存储 dtype**(单一真源;`F8E4M3` = 池块 U32 字节承载 1B/elem、
    /// 读核走 *_fp8 变体;`I8` = K int8 / V token-major / 两张 scale 平面;
    /// 其余 = f16 元素账)。派生谓词见 `is_fp8()/is_int8()`,不许再存布尔副本。
    pub(crate) kv_dtype: Dtype,
    /// 每页 token 折叠因子(页内行布局;legacy = 1)
    x: usize,
}

impl PoolGeom {
    /// 主池 fp8 e4m3(派生:**唯一**判定入口)。
    #[inline]
    pub(crate) fn is_fp8(&self) -> bool {
        self.kv_dtype == Dtype::F8E4M3
    }
    /// 主池 int8(派生:**唯一**判定入口)。
    #[inline]
    pub(crate) fn is_int8(&self) -> bool {
        self.kv_dtype == Dtype::I8
    }
}

/// **主 KV 池 + 页表 + attention scratch + 表槽**(运行期重写内容,地址恒定)。
/// GDN 序列表"延迟 ack"的 future 类型（boxed；每 chunk 仅一条在飞）。
pub(crate) type GdnWriteAck = std::pin::Pin<
    Box<dyn ::std::future::Future<Output = ::core::result::Result<(), ModelError>> + Send>,
>;

pub(crate) struct KvBank {
    /// **GDN 序列表写入的在飞 ack**（延迟一拍收；`write_gdn_tables` 注）。
    ///
    /// 为什么用 Mutex 而不是 `&mut self`：`write_gdn_tables` 是 `&self`（池是只读
    /// 事实源），而这条 ack 是**顺序义务**，只在这一条路径上单写单读。
    pending_gdn_write: std::sync::Mutex<Option<GdnWriteAck>>,
    /// 每 full-attention 层一对 K/V 池块（kvi 顺序）
    kvs: Vec<KvBlocks>,
    /// full/SWA 池计划（P2 按池别分配/绑定）
    kv_plan: KvLayerPlan,
    /// 会话真链块表(持久块;图烘焙指针 ⇒ 地址必须恒定)
    bt: Bytes,
    /// SWA 环形页表（全链长度，值为 `i % swa_pages`；逻辑页表，P2b）
    bt_swa: Option<Bytes>,
    /// SWA 物理页数
    swa_pages: usize,
    /// 每 full mixer 层的物理页数（kvi 顺序；full/SWA 可不同）
    layer_pages: Vec<usize>,
    /// **选择层视图页表**(B-2;`None` = 本档无视图面)。与 `bt` 并存:
    /// `bt` = 会话真链(dense),本块 = 选中块的物理页按**时间序**。
    bt_view: Option<Bytes>,
    /// **批 decode 页表块**([max_batch, nb] f32;每行一条会话链)
    bt_batch: Option<Bytes>,
    /// v2 分页 decode scratch(E-decode;`None` = legacy/无页策略)
    attn_v2: Option<owl_models::module::AttnV2Scratch>,
    /// verify v2 scratch(seqs=depth1;§三十一)
    verify_attn_v2: Option<owl_models::module::AttnV2Scratch>,
    /// **批 decode v2 scratch**(B5.1;seqs=max_batch)
    batch_attn_v2: Option<owl_models::module::AttnV2Scratch>,
    /// **多路 spec verify v2 scratch**(M2;seqs=max_batch*(depth+1)，各宽取
    /// `prefix(rows)` 视图 ⇒ 一份分配服务全部批宽)
    batch_verify_attn_v2: Option<owl_models::module::AttnV2Scratch>,
    /// **INT8 prefill split-KV scratch**（T≤1024；每层串行复用）
    prefill_split: Option<owl_models::module::PrefillSplitScratch>,
    /// XQA 资源面(verify 与裸 decode **共用**)
    xqa: Option<owl_models::module::XqaVerifyCtx>,
    /// 本档请求 XQA 但面不可用的拒因(未请求/已满足 = `None`)。
    /// 存下来是为了让**启动判定**能引用同一句话(而非重算契约)=臂单源。
    xqa_decline: Option<String>,
    /// **GDN 序列表持久槽**(P-6b):`gdn_chunked` 六核的三张 FLA 表,
    /// 每 chunk 原位写(图烘焙指针 ⇒ 地址必须恒定)
    gdn_tables: Option<GdnTableBlocks>,
    /// **FlashInfer 表件持久槽**(P-3):`q_cu/indices/indptr/last_len` 四件
    fi_tables: Option<FiTableBlocks>,
    /// **每 chunk 小表 Htod 场地**（PP 段间流水，2026-12-16；见
    /// [`HtodSlabBlocks`] 与 `eval::HtodSlab`）。
    htod_slab: Option<HtodSlabBlocks>,
}

/// **每 chunk 小表 Htod 场地**（PP 段间流水，2026-12-16）。
///
/// 病：`Op::Htod` 的 `HtodChunk` ack 落点 = **该流排到该处的全部前序工作**
/// （`notify` 流回调）⇒ 每个 Htod 节点都是**一次主机侧设备排空**。prefill 每
/// chunk 有 20+ 个这类小表（QSA 步表 11 张 × 2 段 + 输入束 + 标量）⇒ 实测
/// `ev.htod` **66 ms/chunk**，主机与设备完全不重叠（墙钟 = host + device）。
///
/// 修法：给这些"每 chunk 重写、只被同流紧随的核读"的小表一块**持久场地**，
/// 用 [`DeviceClient::write_bytes_on_queued`] 记账式写入（同流 FIFO 已结构
/// 性保序，回执交给 chunk 边界的 `settle_pending_writes`）—— 每 chunk 零排空。
///
/// 场地按**字节 bump 分配**（每次 eval 从 0 起算）：后一次 eval 覆写前一次
/// 的字节时，前一次的核早已在同一流上排在这次搬运之前（FIFO）。
#[derive(Clone)]
pub(crate) struct HtodSlabBlocks {
    /// 两份 A/B（同 `GdnTableBlocks`/`FiTableBlocks` 的理由：chunk 流水）。
    pub slab: [Bytes; 2],
    /// 每份字节容量（bump 越界 ⇒ 该节点回落老 Htod 路径，不静默截断）。
    pub cap: usize,
}

/// **v2 分页 attention 的 PARTITION 长**(token;与核契约同源)。
///
/// `nparts = ceil(池 token 数 / 本值)` —— 三档 scratch 与叶子形状的**单源**。
pub(crate) const V2_PARTITION_TOKENS: usize = 512;

impl KvBank {
    /// **本 eval 用哪一份 Htod 场地**（`buf` 与 FI/GDN 表同拍、同 A/B 律）。
    ///
    /// 返回 `(块句柄, 容量字节)`；`None` = 本档未分配（老路径）。
    pub(crate) fn htod_slab(&self, buf: usize) -> Option<(Bytes, usize)> {
        self.htod_slab
            .as_ref()
            .map(|s| (s.slab[buf & 1].clone(), s.cap))
    }

    /// **本拍的 GDN 表写入 ack**（延迟一拍收；见 `write_gdn_tables` 注）。
    ///
    /// 单槽即可：每拍只会有一条在飞（下一拍开头先收掉再发新的）。
    pub(crate) async fn settle_pending_gdn_write(&self) -> Result<()> {
        let fut = {
            let mut g = self
                .pending_gdn_write
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            g.take()
        };
        match fut {
            Some(f) => f.await,
            None => Ok(()),
        }
    }

    fn set_pending_gdn_write(&self, fut: GdnWriteAck) {
        let mut g = self
            .pending_gdn_write
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        *g = Some(fut);
    }

    /// **v2 attention scratch 工厂**(decode / verify / 合批 三档同构)。
    ///
    /// 只差伪序列数 `seqs`(decode=1 / verify=depth+1 / 合批=max_batch)与标签;
    /// 形状/dtype 规则写在这里,三处不再各抄一遍。
    async fn alloc_attn_v2<D: DeviceClient>(
        face: &mut D,
        dims: ModelDims,
        nparts: usize,
        seqs: usize,
        tag: &str,
        tmp_dtype: Dtype,
        tmp_stride: usize,
    ) -> Result<owl_models::module::AttnV2Scratch> {
        // tmp_stride = 每 (seq,head,part) 的 partial 槽宽。普通 v2 = hd；
        // INT8 verify 复用 f32 partial + 交错 (m,l) 统计，槽宽 = hd+2。
        let tmp_elems = seqs * dims.hq * nparts * tmp_stride;
        let es = zero_block_dt(
            face,
            seqs * dims.hq * nparts,
            Dtype::F32,
            &format!("{tag}.exp_sums"),
        )
        .await?;
        let ml = zero_block_dt(
            face,
            seqs * dims.hq * nparts,
            Dtype::F32,
            &format!("{tag}.max_logits"),
        )
        .await?;
        let to = zero_block_dt(face, tmp_elems, tmp_dtype, &format!("{tag}.tmp_out")).await?;
        Ok(owl_models::module::AttnV2Scratch {
            exp_sums: block_leaf(&es.0, vec![seqs, dims.hq * nparts]),
            max_logits: block_leaf(&ml.0, vec![seqs, dims.hq * nparts]),
            tmp_out: block_leaf_dt(&to.0, vec![tmp_elems], tmp_dtype),
            nparts,
            seqs,
        })
    }

    /// 主 KV 池层视图(层数 = full-attention 层数)。
    pub(crate) fn kvs(&self) -> &[KvBlocks] {
        &self.kvs
    }

    /// **FI 表四件写入**(P-3):持久槽 ⇒ 地址恒定(图可直接烘);
    /// 单条批量命令 + 回执即落地(旧实现每 chunk 4 次 `eval_ops(from_host)`
    /// = 4 次往返同步)。
    ///
    /// 返回四件叶子(形状随本 chunk 实际用量;`nb_used` 只影响 indices 声明宽)。
    /// `buf` = 本轮用哪一份 A/B 槽（见 [`StatePool::next_prefill_buf`]）。
    pub(crate) async fn write_fi_tables<D: DeviceClient>(
        &self,
        face: &mut D,
        fi: &crate::exec::prefill_chunk::FiTables,
        buf: usize,
    ) -> Result<FiTableLeaves> {
        let fb = self
            .fi_tables
            .as_ref()
            .ok_or_else(|| ModelError::EngineInvariant {
                what: "FI 表槽未分配(池几何与档位不一致)".into(),
            })?;
        if fi.nb_used > fb.nb_cap {
            return Err(ModelError::Msg(format!(
                "FI 页链超槽容量:nb_used={} > nb_cap={}(池预算/几何不一致)",
                fi.nb_used, fb.nb_cap
            )));
        }
        let (w_q_cu, w_idx) = (
            crate::exec::u32s_as_f32(&fi.q_cu),
            crate::exec::u32s_as_f32(&fi.indices),
        );
        let (w_ind, w_ll) = (
            crate::exec::u32s_as_f32(&fi.indptr),
            crate::exec::u32s_as_f32(&fi.last_len),
        );
        face.write_blocks_f32_on(
            owl_iface::contract::UpStream::Compute,
            &[
                (&fb.q_cu[buf], 0, w_q_cu.as_slice()),
                (&fb.indices[buf], 0, w_idx.as_slice()),
                (&fb.indptr[buf], 0, w_ind.as_slice()),
                (&fb.last_len[buf], 0, w_ll.as_slice()),
            ],
        )
        .await?;
        Ok(FiTableLeaves {
            q_cu: TensorOps::of_block(fb.q_cu[buf].id, Dtype::U32, vec![2]),
            indices: TensorOps::of_block(fb.indices[buf].id, Dtype::U32, vec![fi.nb_used]),
            indptr: TensorOps::of_block(fb.indptr[buf].id, Dtype::U32, vec![2]),
            last_len: TensorOps::of_block(fb.last_len[buf].id, Dtype::U32, vec![1]),
        })
    }

    /// **GDN 序列表写入**(P-6b):三张 FLA 表(`cu|coff|idx`)按**本 chunk
    /// 真行数 t** 铸,写进持久槽(地址恒定 ⇒ 图可烘)。
    ///
    /// 为什么必须按真行数:核的行区间与递推落点全由这三张表定 —— 按桶几何
    /// `t_pad` 生成会把 padding 假行算进序列(递推态污染,`gdn_bucket_pad_probe`
    /// 实测终态 Δ=3.6e-2 → 0)。
    ///
    /// 返回 `(表叶子, nt)`;无 GDN 层 = `None`。
    /// `t_real` = 本块**真行数**(表的 `cu`/内容口径);`nt` = 布局口径的 chunk 数
    /// (eager = `ceil(t_real/BT)`;桶路 = `ceil(t_pad/BT)` —— 图内烘的是它)。
    /// **写入流 = COMPUTE(与消费者同流)**：本表每 chunk 覆写持久槽，
    /// 写 H2D 会与前一 chunk 仍在跑的 GDN 核跨流无序（见下方内联注释）。
    pub(crate) async fn write_gdn_tables<D: DeviceClient>(
        &self,
        face: &mut D,
        t_real: usize,
        nt: usize,
        buf: usize,
    ) -> Result<Option<GdnTableSlotOwned>> {
        let Some(gt) = self.gdn_tables.as_ref() else {
            return Ok(None);
        };
        let nt = nt.max(1);
        if nt > gt.nt_cap {
            return Err(ModelError::Msg(format!(
                "GDN 序列表超槽容量:nt={nt} > nt_cap={}(seq_tokens/chunk 配置不一致)",
                gt.nt_cap
            )));
        }
        // **字节直写**（2026-12-16）：表本体本来就是 u32 字（位置/长度/槽号），
        // 旧路径 `bytes → f32 → bytes` 每 chunk 做了**两次全表转换 + 两次分配**
        // （实测 `pp.gdn_tables` 20 ms/chunk/rank，转换占大头——表本体只有几百 KB）。
        // **延迟 ack**（2026-12-16）：先收**上一拍**的写入 ack（A/B 双缓冲保证
        // 那块槽到本拍才可能被读 ⇒ 这时收才有意义），再发本拍的（不 await）。
        self.settle_pending_gdn_write().await?;
        // **延迟 ack**（2026-12-16）：先收**上一拍**的写入 ack（A/B 双缓冲保证
        // 那块槽要到本拍才可能被读），再发本拍的（不 await）。
        self.settle_pending_gdn_write().await?;
        let bytes = owl_models::kernel::gdn_table_host_bytes(t_real, nt);
        // **必须与消费者同流(COMPUTE)**：本表是**持久槽**，每个 chunk 覆写；
        // 若写在 H2D 流，前一 chunk 仍在 COMPUTE 上跑的 GDN 核会读到被本次
        // 覆写的表（2026-11-04 “INT8 末块丢 `M`” 的真根因：当时用末块前全设备
        // sync 遮住了这条跨流竞态；2026-11-16 改为同流写，删掉 sync）。
        let pending = face.write_bytes_on_deferred(
            owl_iface::contract::UpStream::Compute,
            &gt.table[buf],
            0,
            bytes,
        );
        self.set_pending_gdn_write(pending);
        Ok(Some(GdnTableSlotOwned {
            leaf: TensorOps::of_block(
                gt.table[buf].id,
                Dtype::U32,
                vec![owl_models::kernel::gdn_table_bytes(nt) / 4],
            ),
            nt,
        }))
    }
}

/// FI 表四件叶子(形状随本 chunk 用量;`kcs/vcs` 由池的层视图另取)。
pub(crate) struct FiTableLeaves {
    pub q_cu: TensorOps,
    pub indices: TensorOps,
    pub indptr: TensorOps,
    pub last_len: TensorOps,
}

/// GDN 序列表槽:叶子 + 本 chunk 的 chunk 数(`nt = ceil(t / BT)`)。
pub(crate) struct GdnTableSlotOwned {
    pub leaf: TensorOps,
    pub nt: usize,
}

/// **GDN 户**:格状态 + 前缀快照池(仅非 full 层)。
pub(crate) struct GdnBank {
    gdns: Vec<GdnBlocks>,
    snaps: GdnSnapPool,
    snap_tick: u64,
}

/// **草稿 / 投机户**:MTP、DFlash2 与 spec 回滚缓冲(与主池互斥/伴随 spec 模式)。
/// Qwen4 MTP 草稿层的 QSA 持久 cache（与主模型 `QsaBank` 同语义，单序列）。
pub(crate) struct MtpQsaBank {
    /// compressed group keys `[mtp_pages, page/compress, 1, 128]` F16。
    pub compressed: BlockN,
    /// 跨步 raw K tail `[1, 3, 128]` F16。
    pub carry: BlockN,
    /// carry 有效行数 `[1]` U32。
    pub carry_len: BlockN,
}

pub(crate) struct DraftBank {
    /// spec 快照(E5-M2:投机轮回滚缓冲;`OWL_SPEC_DEPTH>0` 时分配)
    /// **spec 状态缓冲（单套多槽矩阵，2026-11-27 verify-split）**：
    /// 每 (层,quad) 一条 `[gdn_slots, row]`，index = `gdn_slot`。
    ///
    /// - verify 图把它烘成 **GDN 出态**（读主池、写这里）⇒ 主池保持 state@pos；
    /// - eager verify / scalar 回退时它也当**回滚快照**（capture/restore）。
    ///   旧形态是 per-slot 的 `Vec<SpecSnapBuf>`（每槽一份单行），总字节相同。
    spec_snap: Option<SpecSnapBuf>,
    /// **最终 query replay** 的 GDN 回滚缓冲(`[kvmem].query_replay`)。
    replay_snap: Option<SpecSnapBuf>,
    /// MTP 草稿链 KV 池(E5-M2b;独立页池,1 层)
    mtp_kvs: Option<KvBlocks>,
    /// **MTP 草稿层的 QSA cache**（仅 Qwen4 自带 MTP；1 层）。
    mtp_qsa: Option<MtpQsaBank>,
    /// MTP 池物理页数(ring = 固定容量;线性 = `geom.nb`)
    mtp_pages: usize,
    /// DFlash2 草稿 KV 池(E5-DF2;独立页池,5 层草稿几何 8/128)。
    /// 第一维 = 草稿 ring（并发会话），第二维 = 层。**每 ring 独立块**，
    /// 不让同一物理块靠 slice offset 分区 —— eager/graph 两条路都直取本 ring 叶。
    dflash_kvs: Option<Vec<Vec<KvBlocks>>>,
    /// MTP 链持久块表槽(E5-M5 propose 图烘焙;[1, nb] f32)
    bt_mtp: Option<Bytes>,
    /// 草稿池是否 fp8 承载(B6:U32 扁平字节账;叶子注解随此)
    fp8: bool,
    /// 草稿池 elem dtype(非 fp8 时;随检查点事实:量化族 BF16 / 未量化族 F16)
    dt: Dtype,
    /// **DFlash2 ring 槽数**(每会话;0 = 线性全池;>0 = 逻辑位 `% ring_slots`)。
    /// 草稿 config 的 sliding_window=2048 + 自块 16 + 输出预留 2048 ⇒ 4128(页对齐)。
    ring_slots: usize,
    /// **DFlash2 ring 份数**（= 活跃 turn 上限；每会话一份，禁止跨会话共享）。
    /// 由 `PoolPlan::pool_sessions`（= `max_batch`）决定；实际块存于
    /// `dflash_kvs[0..rings][layer]`。
    rings: usize,
    /// **草稿池几何**（(层数, hkv, hd)，**分片后**）—— 池分配与叶子注解的
    /// 唯一真源。2026-11-27 之前叶子注解写死 `(8,128)`，而本档分片后 hkv=4
    /// ⇒ 注解元素数是真块的 2 倍（任何按形状 `dtoh`/`slice_view` 的消费方会
    /// 越界读）。现在两处同源。
    geom: DraftPoolGeom,
}

/// GDN 序列表持久槽(P-6b;见 [`StatePool::gdn_tables`])
pub(crate) struct GdnTableBlocks {
    /// `cu|coff|idx` 三件同块(布局 = `owl_models::layers::gdn::gdn_table_*`,单源在 kernels::family)。
    ///
    /// **两份（A/B 交替）**：本表每 chunk 覆写持久槽；M4 结构（chunk 流水：处理 c 时
    /// c−1 的末段可能仍在飞）要求"写下一份、读上一份"互不踩 —— 见 §M4 的隔离实验
    /// （去掉 chunk 边界同步后只写一份会立刻读到被覆写的表）。
    pub table: [Bytes; 2],
    /// 块数上限(`seq_tokens.div_ceil(BT)`;超界即结构性拒)
    pub nt_cap: usize,
}

/// FlashInfer 表件持久槽(P-3;见 [`StatePool::fi_tables`])。
/// `Clone` = 4 个块句柄的复制(零拷贝;调用方拿去持有时用)
#[derive(Clone)]
pub(crate) struct FiTableBlocks {
    /// `[0, T]`(u32 位型,f32 账)。**两份 A/B**（同 `GdnTableBlocks` 的理由：chunk 流水）
    pub q_cu: [Bytes; 2],
    /// 本会话页链(容量 = 池页数;每 chunk 写前 `nb_used` 项)。**两份**
    pub indices: [Bytes; 2],
    /// `[0, nb_used]`。**两份**
    pub indptr: [Bytes; 2],
    /// 末页有效 token 数。**两份**
    pub last_len: [Bytes; 2],
    /// **SWA 环页表位型块**(`[nb,page]` 容量的下标;值 = `i % swa_pages`)。
    ///
    /// 与 `bt_swa` 同式但**不同编码**:`bt_swa` 是 F32 数值表(native v2 读),
    /// 本块是 U32 位型表(FI `indices` 读)。内容与运行期无关 ⇒ **boot 写一次**,
    /// 不进每步的写入面。
    pub ring: Option<Bytes>,
    /// 容量(池页数,越界即结构性拒 —— 写前由调用方比对)
    pub nb_cap: usize,
}

// ============================================================================
// 显存预算的**具名项**(B1,2026-10-17)
// ============================================================================
//
// 病(原状,首轮审查 §B1):预算 = 一行乘法(`per_tok_bytes`)+ 一锅端
// `(400<<20)`——图 slab 随图族/臂换代变大时**静默失真** ⇒ 池上限偏大 ⇒
// 请求级 OOM(20G 档生产 OOM 正是这类形状)。故:①每项具名;②每项在 boot
// 日志**逐项打印**(可与实测对账);③能用实测的项一律带实测来源(禁裸常数)。

/// **M2 多路 batch verify 开关**（默认开 = 分支缺省档；`false` 需重编）。
/// 图/scratch/快照三件都由此门控，避免关档时为批族预留显存。
pub(crate) const M2_BATCH_VERIFY: bool = true;

/// **Qwen4 内建 MTP 的 spec 深度上限**（`t = depth+1` 的草稿步图桶数同源）。
///
/// 为什么钉上限:一条草稿链每步都要**写一行 KV 到未来位置**，而
/// `prepare_compress` 会把每个压缩组（`compress=4`）写死 ⇒ 链行落在组末位
/// 的那一步必须跳过（`draft_steps` 的压缩组门）。**depth = compress** 是
/// "一整组"的深度（4 步链 + 1 行 extend ⇒ 满载 m=4，verify 5 行）；再深每轮
/// 至少跳过一步、verify 成本继续线性涨。
///
/// 图桶数同源 = `t ∈ 1..=MAX_DEPTH+1`（`fleet_faces` / `assemble` 都读它）。
pub(crate) const QWEN4_MTP_MAX_DEPTH: usize = 4;

/// DFlash2 草稿池几何(**state.rs 内单源**;数值来源 = z-lab 检查点家族定形
/// = 5 层 × 8 KV 头 × hd128)。预算项与分配项都必须从这里派生 ——
/// 原两处各写一遍(`5*2*8*128*2` 逐 token 项 / `(8,128,5)` 分配项)。
/// (挂账:更远的单源是草稿模型实例自己的 hkv/hd/n_layers —— 需 models 侧
/// 开只读访问器 + PoolPlan 携几何;本轮只收同文件内两份。)
#[derive(Debug, Clone, Copy)]
struct DraftPoolGeom {
    layers: usize,
    hkv: usize,
    hd: usize,
}

impl DraftPoolGeom {
    /// **从声明事实构造**(P2.1-b;分片后的 (层数, hkv, hd))
    fn from_geom(layers: usize, hkv: usize, hd: usize) -> Self {
        DraftPoolGeom { layers, hkv, hd }
    }

    /// 逐 token 字节(K+V 两张量 × 层数 × 头 × hd × elem)
    fn per_tok_bytes(self, elem: usize) -> usize {
        self.layers * 2 * self.hkv * self.hd * elem
    }

    /// 单层池元素数(页口径:K/V 同形,dtype 由调用方按池量化定)
    fn layer_elems(self, nb: usize, page: usize) -> usize {
        nb * self.hkv * self.hd * page
    }
}

/// 草稿池几何值(z-lab 家族;与 `DFlash2Draft::new_with_plan_dt` 的
/// hkv/hd/n_layers 同形)
/// ⚠️ **单卡缺省**(z-lab 家族事实;双 rank 走 `PoolPlan::draft_geom` —— 见 P2.1-b)
const DRAFT_POOL: DraftPoolGeom = DraftPoolGeom {
    layers: 5,
    hkv: 8,
    hd: 128,
};

/// **逐 token 线性项**(模型几何 → store 预算项)。
///
/// `draft_elem` = `Some(池 elem 字节)` 当且仅当 DFlash2 档(草稿池按 token 线性;
/// 页取整后略同)。**elem 来自 `KvQuant::size_bytes` 单一映射** —— 原先草稿池
/// 项写死 2B,池改 fp8 时预算不会跟(= 声明没驱动算式)。
#[allow(clippy::too_many_arguments)]
fn per_tok_terms(
    dims: &ModelDims,
    n_full: usize,
    kv_elem: usize,
    draft_elem: Option<usize>,
    draft_geom: Option<(usize, usize, usize)>,
    mtp_kv_elem: Option<usize>,
) -> PoolTokenTerms {
    // 几何单源:配置/声明给的 `draft_geom` 优先(分片后),否则单卡缺省
    let geom = draft_geom
        .map(|(l, h, d)| DraftPoolGeom::from_geom(l, h, d))
        .unwrap_or(DRAFT_POOL);
    PoolTokenTerms::new(
        n_full * 2 * dims.hkv * dims.hd * kv_elem,
        draft_elem.map(|e| geom.per_tok_bytes(e)).unwrap_or(0),
        // MTP 链 = **1 层 × full 几何 × (k+v)**;elem 由 `[spec] draft_kv_fp8` 定
        mtp_kv_elem.map(|e| 2 * dims.hkv * dims.hd * e).unwrap_or(0),
    )
}

/// **图 slab 预算项**(实测校准,2026-10-17):spec-dflash 生产档
/// `slab 总账` = session 32 + verify 165(17 段/16 断点)+ fold 58(7) + dflash 6 = **261MiB**(ctx16k / fp8 池 / FI 双图;实测精确值略高于 261MiB,
/// 故取整到 **262MiB** 上界 —— 日志按 MiB 取整打印,常数不得骑在边界上)。
/// ⚠️ 随图族变(depth / 臂换代 / 桶)⇒ 捕获后由 [`crate::graph_fleet`]
/// 把**实测 Σ** 与本品对账,超了打 ⚠️(池上限可能偏大 ⇒ 请求级 OOM 风险)。
/// ⚠️ **2026-10-21 prefill 桶退役:640 → 320 MiB**。
/// 历史:2026-10-19 为桶族(296.5)+ 尾档 t1024(502.3)把 262 抬到 640;
/// 桶已删除,非桶图族(spec-dflash 实测 261MiB)回到 320 = 262 + 58MiB 余量。
/// **2026-11-16 起 `PoolFixedTerms` 不再扣它**（图执行/warmup 已并入
/// `vram_activation_reserve`）。**2026-12-02 起**它只是 `memory_components`
/// 的捕获前占位；捕获后由实测回填，开池预留/对账改用
/// `engine::planned_graph_slab_mb`（图族计数 × 单图档，随配置变化）。
/// 拿本常数当预算判据会在 DFlash2 d7 等档产生假 WARN（实测 384MiB）。
pub(crate) const GRAPH_SLAB_BUDGET: usize = 320 << 20;

/// **治理器之后的固定分配项**(模型几何 → store 预算项)。
///
/// 对账口径:真分配应等于 store 的 `PoolFixedTerms` 公式(`tests.rs` 用池
/// 访问器逐项对账;访问器见 `StatePool::{gdn_row_bytes,snapshot_pool_bytes,
/// draft_pool_bytes}`)。本预算在池分配之前就要算,故生产面不能读池。
#[allow(clippy::too_many_arguments)]
fn fixed_terms(
    n_gdn: usize,
    gdn_slots: usize,
    gdn_slot_elems: usize,
    snap_device_slots: usize,
    draft_ring: usize,
    spec_snap: bool,
    replay_snap: bool,
) -> PoolFixedTerms {
    PoolFixedTerms::from_inputs(PoolFixedInputs {
        gdn_layers: n_gdn,
        gdn_slots,
        gdn_slot_elems,
        gdn_elem_bytes: std::mem::size_of::<f32>(),
        snap_device_slots,
        draft_ring_bytes: draft_ring,
        spec_snapshot: spec_snap,
        replay_snapshot: replay_snap,
    })
}

/// **`htod_slab` 容量上界**（字节；纯函数，2026-12-16）。
///
/// 覆盖一个 prefill chunk 内全部"每 chunk 重写、只被同流紧随的核读"的小表：
///
/// | 项 | 元素数 |
/// |---|---|
/// | 输入束 pack（`ChunkInputs::build`） | `4t+3` |
/// | QSA 步表 `t2r/lpos/vis` | `3t` |
/// | QSA 步表 `wseq/wgroup/wslot/wpos` | `4t`（`w ≤ t` 保守上界） |
/// | QSA 步表 `base + qstart` | `2s+1` |
/// | QSA 步表**块表两臂**（u32 + f32） | `2·s·stride` |
///
/// `t` = `prefill_chunk + prefill_tail_merge_for(chunk)`（末块合并上限，与
/// `pp::assemble` 的 `cap_rows` 同源）；`s` = 并发份数；`stride` = 池页数。
fn htod_slab_cap(ctx: &AllocCtx<'_>) -> usize {
    let t = ctx
        .prefill_chunk
        .saturating_add(crate::sched::scheduler::prefill_tail_merge_for(ctx.prefill_chunk))
        .max(1);
    let s = ctx.plan.pool_sessions.max(1);
    let stride = ctx.geom.nb.max(1);
    let u32_elems = (4 * t + 3) + 3 * t + 4 * t + (2 * s + 1);
    let bt_bytes = 8 * s * stride;
    (u32_elems * 4 + bt_bytes + 8192).next_multiple_of(64)
}

/// **`alloc_nb` 的两条判据**（纯函数，2026-12-13 B1）。
///
/// - `nb ≤ planned`（本段自算上限，超预算分配必 OOM）；
/// - `nb ≥ floor`（非超卖档 = `ceil(seq_tokens/page)`；两段取 min 后装不下
///   上下文 = 两卡显存差太大，必须响亮拒而不是让首个请求撞墙）。
fn check_nb(nb: usize, planned: usize, floor: usize, seq_tokens: usize) -> Result<()> {
    if nb < floor {
        return Err(ModelError::Msg(format!(
            "流水线池: 两段取 min 后 nb={nb} 页 < 本段上下文下限 {floor} 页\
             （seq_tokens={seq_tokens}）—— 两卡显存差太大装不下 max_context_length；\
             修法：降 [runtime].max_context_length，或让两段层数/量化更均衡"
        )));
    }
    if nb > planned {
        return Err(ModelError::Msg(format!(
            "流水线池: 给定 nb={nb} 页 > 本段预算上限 {planned} 页（不允许超预算分配）"
        )));
    }
    Ok(())
}

impl StatePool {
    /// **单逻辑块(页)的设备字节**(账/搬运长度真源,坑册 §42):Σ 全注意力层
    /// (k+v) 每页实占字节。fp8 池以 U32 承载(1B/elem)⇒ 元素数 ÷4、元素宽 ×4
    /// ⇒ 每页字节 = hkv×hd×page ×1;f16 ⇒ ×2。dump 页不算(**÷ nb_kv**)。
    pub(crate) fn block_bytes(&self) -> usize {
        let total: usize = self
            .kv
            .kvs
            .iter()
            .map(|kv| {
                let mut b = kv.k_cache.1 * elem_bytes(kv.k_cache.0.dtype)
                    + kv.v_cache.1 * elem_bytes(kv.v_cache.0.dtype);
                if let Some(s) = kv.int8.as_ref() {
                    b += s.k_scale.1 * elem_bytes(s.k_scale.0.dtype)
                        + s.v_scale.1 * elem_bytes(s.v_scale.0.dtype);
                }
                b
            })
            .sum();
        total / self.geom.nb_kv.max(1) + self.qsa.as_ref().map_or(0, QsaBank::block_bytes)
    }

    /// **主池布局**(engine 注册给 store 的 id 级描述;设计卷 §10.3 推论 A)。
    /// 每层 k/v 各一项;`stride_bytes` = 每页字节(槽步长)。
    pub(crate) fn pool_layout(&self, epoch: u64) -> owl_store::PoolLayout {
        let mut pieces = Vec::with_capacity(self.kv.kvs.len() * 4);
        for kv in &self.kv.kvs {
            pieces.push(owl_store::PieceSpec {
                buf: kv.k_cache.0.clone(),
                stride_bytes: self.per_page_bytes(kv.k_cache.0.dtype, kv.k_cache.1),
            });
            pieces.push(owl_store::PieceSpec {
                buf: kv.v_cache.0.clone(),
                stride_bytes: self.per_page_bytes(kv.v_cache.0.dtype, kv.v_cache.1),
            });
            if let Some(s) = kv.int8.as_ref() {
                pieces.push(owl_store::PieceSpec {
                    buf: s.k_scale.0.clone(),
                    stride_bytes: self.per_page_bytes(s.k_scale.0.dtype, s.k_scale.1),
                });
                pieces.push(owl_store::PieceSpec {
                    buf: s.v_scale.0.clone(),
                    stride_bytes: self.per_page_bytes(s.v_scale.0.dtype, s.v_scale.1),
                });
            }
        }
        if let Some(q) = &self.qsa {
            pieces.extend(q.pool_pieces());
        }
        owl_store::PoolLayout {
            class: owl_store::BlockClass::KvPage,
            epoch,
            pieces,
        }
    }

    /// **MTP 草稿链池布局**(独立页池;1 层 × k/v)。未开 = None。
    pub(crate) fn mtp_pool_layout(&self, epoch: u64) -> Option<owl_store::PoolLayout> {
        let kv = self.draft.mtp_kvs.as_ref()?;
        Some(owl_store::PoolLayout {
            class: owl_store::BlockClass::KvPage,
            epoch,
            pieces: vec![
                owl_store::PieceSpec {
                    buf: kv.k_cache.0.clone(),
                    stride_bytes: self.mtp_page_bytes(kv.k_cache.0.dtype, kv.k_cache.1),
                },
                owl_store::PieceSpec {
                    buf: kv.v_cache.0.clone(),
                    stride_bytes: self.mtp_page_bytes(kv.v_cache.0.dtype, kv.v_cache.1),
                },
            ],
        })
    }

    /// MTP 池的每页字节(= 那条腿的 `block_bytes`;未开 = 0)。
    pub(crate) fn mtp_block_bytes(&self) -> usize {
        self.draft
            .mtp_kvs
            .as_ref()
            .map(|kv| {
                self.mtp_page_bytes(kv.k_cache.0.dtype, kv.k_cache.1)
                    + self.mtp_page_bytes(kv.v_cache.0.dtype, kv.v_cache.1)
            })
            .unwrap_or(0)
    }

    /// 一个缓冲的每页字节(元素数 × 元素宽 ÷ 管理面页数)。
    fn per_page_bytes(&self, dtype: Dtype, elems: usize) -> usize {
        elems * elem_bytes(dtype) / self.geom.nb_kv.max(1)
    }

    /// MTP 池的每页字节:ring 时页数 = 固定容量,不是主池 `nb_kv`。
    fn mtp_page_bytes(&self, dtype: Dtype, elems: usize) -> usize {
        elems * elem_bytes(dtype) / self.draft.mtp_pages.max(1)
    }

    // ── 下面三件：**测试对账面**（`tests.rs` 用它们把"池真分配"与预算算式对账）。
    // 生产零调用者（预算算式在池分配**之前**就要用 ⇒ 结构上不能读池），
    // 故按 `tests` 模块同款门控 —— 既保住对账能力，也不让 release 面背死代码告警
    // （2026-10-17 审查：先删后补，补的理由见 commit 信息）。
    // ⚠️ **门必须是 `any(test, feature = "e2e")`**（2026-10-18 W5 修）：`tests.rs` 在
    // `feature = "e2e"` 下也会编进 lib（无 cfg(test)）⇒ 只写 `#[cfg(test)]` 会让
    // **e2e 目标整体编不过**（`engine.e2e.rs` 恒 build 失败 = 那条门从未跑起来）。
    /// **GDN 行字节 / 每活跃 turn**(`owl_store::BudgetInputs::gdn_row_bytes` 真源)。
    ///
    /// 口径:每层四件(conv_q/conv_k/conv_v/rec)的分配宽 = `gdn_slots × 单槽宽`
    /// (`StatePool::alloc` 里显式乘过)⇒ **行字节 = 池总字节 ÷ gdn_slots**。
    /// 读真分配,不按公式重算(0.8B 档实测:18 层 × 1.07MiB ≈ 19.3MiB/行)。
    // 调用约束:**池已装配之后**才可读(准入预算组装 `assemble_budget` / 预算探针);
    // 生产热路径不调。原 `#[cfg(any(test, feature = "e2e"))]` 门对前者过严(2026-10-19 合并)。
    pub(crate) fn gdn_row_bytes(&self) -> usize {
        let pool: usize = self
            .gdn
            .gdns
            .iter()
            .map(|g| (g.conv_q.1 + g.conv_k.1 + g.conv_v.1 + g.rec.1) * elem_bytes(g.rec.0.dtype))
            .sum();
        pool / self.geom.gdn_slots.max(1)
    }

    /// **快照池字节**(E2c 静态预分配;固定面的一项,含 spec / replay 快照缓冲)。
    // 调用约束:**池已装配之后**才可读(准入预算组装 `assemble_budget` / 预算探针);
    // 生产热路径不调。原 `#[cfg(any(test, feature = "e2e"))]` 门对前者过严(2026-10-19 合并)。
    /// **快照池字节**(E2c 静态预分配;固定面的一项,含 spec / replay 快照缓冲)。
    // 生产面已由 `memory_components()` 分项读取;本访问器保留给测试对账。
    #[cfg(any(test, feature = "e2e"))]
    pub(crate) fn snapshot_pool_bytes(&self) -> usize {
        self.gdn_snapshot_bytes() + self.spec_snapshot_bytes() + self.replay_snapshot_bytes()
    }

    /// **GDN 前缀快照池字节**(`snap_device_slots` 槽;不含 spec/replay 专用缓冲)。
    pub(crate) fn gdn_snapshot_bytes(&self) -> usize {
        self.gdn
            .snaps
            .bufs
            .iter()
            .map(|b| b.1 * elem_bytes(b.0.dtype))
            .sum()
    }

    /// **投机回滚专用快照字节**(独立于前缀快照池)。按槽位求和。
    pub(crate) fn spec_snapshot_bytes(&self) -> usize {
        self.draft
            .spec_snap
            .as_ref()
            .map(|s| {
                s.bufs
                    .iter()
                    .map(|b| b.1 * elem_bytes(b.0.dtype))
                    .sum::<usize>()
            })
            .unwrap_or(0)
    }

    /// **query replay 回滚缓冲字节**。
    pub(crate) fn replay_snapshot_bytes(&self) -> usize {
        self.draft
            .replay_snap
            .as_ref()
            .map(|s| {
                s.bufs
                    .iter()
                    .map(|b| b.1 * elem_bytes(b.0.dtype))
                    .sum::<usize>()
            })
            .unwrap_or(0)
    }

    /// **主 KV 池字节**(管理面页数 × 单页字节;不含草稿池)。
    pub(crate) fn kv_pool_bytes(&self) -> usize {
        self.geom.nb.saturating_mul(self.block_bytes())
    }

    /// **GDN 格总字节**(行 × 槽;与 `BudgetInputs::gdn_row_bytes × gdn_slots` 同源)。
    pub(crate) fn gdn_grid_bytes(&self) -> usize {
        self.gdn_row_bytes().saturating_mul(self.geom.gdn_slots)
    }

    /// **固定显存项**(boot `MemoryPlan` 的组件面;不含权重与主 KV 池)。
    ///
    /// 来源纪律:
    /// - 池/GDN/快照/草稿 = 分配后实测(读真实缓冲账);
    /// - 图 slab / warmup = 保守预算常数（尚未逐项实测，报告面必须可见）。
    pub(crate) fn memory_components(&self) -> Vec<owl_store::MemComponent> {
        use owl_store::{ComponentId, MemComponent, Owner, PlanSource, Tier};
        vec![
            MemComponent::new(
                ComponentId::GdnGrid,
                self.gdn_grid_bytes(),
                PlanSource::Measured,
                Tier::Gpu,
                Owner::System,
            ),
            MemComponent::new(
                ComponentId::GdnSnapshots,
                self.gdn_snapshot_bytes(),
                PlanSource::Measured,
                Tier::Gpu,
                Owner::Cache,
            ),
            MemComponent::new(
                ComponentId::SpecSnapshots,
                self.spec_snapshot_bytes(),
                PlanSource::Measured,
                Tier::Gpu,
                Owner::Cache,
            ),
            MemComponent::new(
                ComponentId::ReplaySnapshots,
                self.replay_snapshot_bytes(),
                PlanSource::Measured,
                Tier::Gpu,
                Owner::Cache,
            ),
            MemComponent::new(
                ComponentId::GraphSlab,
                GRAPH_SLAB_BUDGET,
                PlanSource::Conservative,
                Tier::Gpu,
                Owner::System,
            ),
            MemComponent::new(
                ComponentId::DraftPool,
                self.draft_pool_bytes(),
                PlanSource::Measured,
                Tier::Gpu,
                Owner::System,
            ),
        ]
    }

    /// **草稿池字节**(MTP 链 / DFlash2 ring;关 = 0)。DFlash2 自 2026-10-22
    /// 起按 **window+block 的 ring** 分配(不再等于第二个主池);MTP 链仍按
    /// `pool_tokens` 线性(`BudgetInputs::draft_pool_bytes`)。
    // 调用约束:**池已装配之后**才可读(准入预算组装 `assemble_budget` / 预算探针);
    // 生产热路径不调。原 `#[cfg(any(test, feature = "e2e"))]` 门对前者过严(2026-10-19 合并)。
    pub(crate) fn draft_pool_bytes(&self) -> usize {
        fn kv_bytes(kv: &KvBlocks) -> usize {
            kv.k_cache.1 * elem_bytes(kv.k_cache.0.dtype)
                + kv.v_cache.1 * elem_bytes(kv.v_cache.0.dtype)
        }
        let mtp = self.draft.mtp_kvs.as_ref().map(kv_bytes).unwrap_or(0);
        let df: usize = self
            .draft
            .dflash_kvs
            .as_ref()
            .map(|rings| rings.iter().flatten().map(kv_bytes).sum())
            .unwrap_or(0);
        mtp + df
    }

    /// 分配全部状态块(零初始化;GDN 段每 turn 开始按格重置)。
    /// `pool_tokens` = 块池 token 口径容量(E2b:默认 2 × 单会话容量,
    /// OWL_POOL_TOKENS 可覆写;调用方读 env,本函数只管取整到页)。
    #[allow(clippy::too_many_arguments)]
    /// **池装配**(S5b 分解):定形/预算 → 三户各自分配。
    ///
    /// 为什么拆:`alloc` 原本 448 行一竿子到底(决策 + 预算 + 8 类资源分配),
    /// 新增一个特性只能往函数尾追加。现在:
    /// - `AllocCtx::build` = **纯 host** 的决策/预算/几何(零设备调用);
    /// - `KvBank::alloc` / `GdnBank::alloc` / `DraftBank::alloc`
    ///   = 各自的"哪档分配哪几个字段"(判据与资源同屋)。
    pub(crate) async fn alloc<D: DeviceClient>(
        face: &mut D,
        dims: ModelDims,
        layer_types: &[bool],
        layer_windows: &[usize],
        plan: &PoolPlan,
        prefill_chunk: usize,
    ) -> Result<StatePool> {
        let ctx = AllocCtx::build(dims, layer_types, layer_windows, plan, prefill_chunk)?;
        Self::alloc_ctx(face, ctx).await
    }

    /// **本段池的 nb 规划**（纯 host，零设备动作；2026-12-13 B1）。
    ///
    /// 单一产地：`alloc` 内部也走 `AllocCtx::build`；流水线 boot 先各段
    /// `plan_nb` → 交换取 `min` → [`Self::alloc_nb`] 按 min 分配（块号可共享）。
    pub(crate) fn plan_nb(
        dims: ModelDims,
        layer_types: &[bool],
        layer_windows: &[usize],
        plan: &PoolPlan,
        prefill_chunk: usize,
    ) -> Result<usize> {
        Ok(AllocCtx::build(dims, layer_types, layer_windows, plan, prefill_chunk)?.geom.nb)
    }

    /// **按外界给的 `nb` 分配**（流水线：两段都按 `min(nb_i)` 分配）。
    ///
    /// 两条判据（响亮拒，不静默夹）：
    /// - `nb ≤ 本段自算上限`（否则必然 OOM）；
    /// - `nb ≥ 本段上下文下限`（非超卖档 = `ceil(seq_tokens/page)`；否则
    ///   两段取 min 后装不下 `max_context_length` —— 这是"两卡不等"的典型失败）。
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn alloc_nb<D: DeviceClient>(
        face: &mut D,
        dims: ModelDims,
        layer_types: &[bool],
        layer_windows: &[usize],
        plan: &PoolPlan,
        prefill_chunk: usize,
        nb: usize,
    ) -> Result<StatePool> {
        let mut ctx = AllocCtx::build(dims, layer_types, layer_windows, plan, prefill_chunk)?;
        let page = ctx.geom.page.max(1);
        let floor = if ctx.plan.pool_overcommit {
            1
        } else {
            ctx.seq_tokens.div_ceil(page)
        };
        check_nb(nb, ctx.geom.nb, floor, ctx.seq_tokens)?;
        ctx.geom.nb = nb;
        ctx.geom.nb_kv = nb;
        Self::alloc_ctx(face, ctx).await
    }

    /// 池分配实体（`alloc` / `alloc_nb` 共用；`ctx.geom.nb` 已定）。
    async fn alloc_ctx<D: DeviceClient>(face: &mut D, ctx: AllocCtx<'_>) -> Result<StatePool> {
        let t = std::time::Instant::now();
        let kv = KvBank::alloc(face, &ctx).await?;
        owl_shared::log_info!(
            "boot",
            "KV 层池计划: full={} / swa={}（SWA 环 {} 页/层 = {} tok；P2b 已缩容）",
            kv.kv_plan.n_full,
            kv.kv_plan.n_swa,
            kv.swa_pages.max(1),
            kv.swa_pages.saturating_mul(ctx.geom.page)
        );
        let gdn = GdnBank::alloc(face, &ctx).await?;
        let draft = DraftBank::alloc(face, &ctx).await?;
        // 池 dtype 标签随实报(原硬写 "kv f16" 在 fp8 档说谎 —— 2026-10-13)
        let kv_label = match ctx.plan.kv {
            owl_models::env::KvQuant::Fp8E4M3 => "kv fp8 e4m3",
            owl_models::env::KvQuant::Fp8E5M2 => "kv fp8 e5m2",
            owl_models::env::KvQuant::Int8 => "kv int8 (K int8 / V token-major / no shadow)",
            owl_models::env::KvQuant::None => "kv f16",
        };
        owl_shared::log_info!("boot", "状态块分配 {:.2}s({kv_label} ×{} / gdn ×{},会话容量 {},池 {nb} 页 × {page} tok,页表 nb = {nb},dflash = {df},XQA sm = {xqa_sm})",
            t.elapsed().as_secs_f32(),
            kv.kvs.len(),
            gdn.gdns.len(),
            ctx.seq_tokens,
            nb = ctx.geom.nb,
            page = ctx.geom.page,
            df = draft.dflash_kvs.is_some(),
            xqa_sm = kv.xqa.as_ref().map(|c| c.sm_count).unwrap_or(0),
        );
        Ok(StatePool {
            geom: ctx.geom,
            kv,
            gdn,
            draft,
            qsa: None,
            qsa_mtp: None,
            ple: None,
            prefill_buf: std::cell::Cell::new(0),
        })
    }

    /// MTP 链块表叶子(propose 图烘焙;None = 未启用)
    pub(crate) fn bt_mtp_leaf(&self) -> Option<TensorOps> {
        self.draft
            .bt_mtp
            .as_ref()
            .map(|b| TensorOps::of_block(b.id, Dtype::F32, vec![1, self.geom.nb]))
    }

    /// MTP 链块表槽重写(每轮 propose 前;内容 = 会话 mtp 链)
    pub(crate) async fn write_bt_mtp<D: DeviceClient>(
        &self,
        face: &mut D,
        table: &[u32],
    ) -> Result<()> {
        let b = self
            .draft
            .bt_mtp
            .as_ref()
            .ok_or_else(|| ModelError::EngineInvariant {
                what: "bt_mtp 未分配(mtp 档位不一致)".into(),
            })?;
        let mut v = vec![0f32; self.geom.nb];
        for (i, x) in table.iter().enumerate() {
            v[i] = *x as f32;
        }
        face.write_block_f32_on(owl_iface::contract::UpStream::Compute, b, 0, &v)
            .await
    }

    /// GDN 层数(fold 记录槽计数用)
    pub(crate) fn gdn_count(&self) -> usize {
        self.gdn.gdns.len()
    }

    // DFlash2 草稿池寻址权威(唯一出口;slot≥1 案配套,2026-10-10)
    // 草稿池 = **逻辑位 → ring 槽**(2026-10-22;0 = 线性):NC 核前缀读
    // 按 `p % ring_slots` 映射;encode 写槽与 propose 自槽同源。写者
    // (exec encode)/读者(propose 图/NC)禁止各自推槽(两套语言曾分叉)。
    // 并发多 turn(B5 batch)共享线性空间会互踩 → B5 需 per-session 分区。

    /// **DFlash2 ring 槽数**(0 = 线性;报告/闭包捕获用)
    pub(crate) fn draft_ring_slots(&self) -> usize {
        self.draft.ring_slots
    }

    /// DFlash2 encode 行 i(基址 base)的 ring 槽
    pub(crate) fn draft_dflash_encode_slot(&self, base: usize, i: usize) -> f32 {
        self.draft.dflash_slot(base + i)
    }

    /// DFlash2 propose 自块行 i 的 ring 槽
    pub(crate) fn draft_dflash_self_slot(&self, pos: usize, i: usize) -> f32 {
        self.draft.dflash_slot(pos + i)
    }

    /// propose 读窗长(fp = 下轮 fed 位)
    #[allow(dead_code)] // 草稿面预测助手(现无读者,保留供 NC v2 路径)
    pub(crate) fn draft_kv_len(fp: usize) -> f32 {
        (fp + 8) as f32
    }

    /// **每会话的 DFlash2 草稿池叶**（`ring` = 活跃 turn 的 GDN 行号）。
    ///
    /// 每 ring 是**独立分配的块**（不是同一大块的 slice 视图）⇒ 内核拿到的
    /// 就是本 ring 的块首指针，eager 与图捕获路径不存在 offset 丢失面。
    /// 内核仍按 `p % ring_slots` 映射槽（ring_cap = 每份槽数）。
    pub(crate) fn dflash_kv_leaves(&self, ring: usize) -> Option<Vec<(TensorOps, TensorOps)>> {
        if ring >= self.draft.rings.max(1) {
            return None;
        }
        let rings = self.draft.dflash_kvs.as_ref()?;
        let ks = rings.get(ring)?;
        // 几何**单源** = 池自己存的那份（`plan.draft_geom`，分片后的 (l,hkv,hd)）；
        // 写死过 (8,128) ⇒ 分片档（hkv=4）注解元素数是真块的 2 倍（2026-11-27 修）。
        let (dkv, dhd) = (self.draft.geom.hkv, self.draft.geom.hd);
        let page = self.geom.page.max(1);
        // ring_slots = 0 = 线性全池（非生产档）；此时视图 = 整池。
        let ring_nb = if self.draft.ring_slots > 0 {
            self.draft.ring_slots.div_ceil(page)
        } else {
            self.geom.nb
        };
        let per_ring = ring_nb * dkv * dhd * page;
        // B6:fp8 草稿池 = U32 扁平字节账(主池同款)
        if self.draft.fp8 {
            let shape = vec![per_ring / 4];
            return Some(
                ks.iter()
                    .map(|kb| {
                        (
                            block_leaf_dt(&kb.k_cache.0, shape.clone(), Dtype::U32),
                            block_leaf_dt(&kb.v_cache.0, shape.clone(), Dtype::U32),
                        )
                    })
                    .collect(),
            );
        }
        Some(
            ks.iter()
                .map(|kb| {
                    (
                        // 草稿池是 **BF16 分配**(见 StatePool::alloc 的 dflash_kvs 段:
                        // "草稿路径 BF16 全程,独立于目标池 dims.dtype")⇒ 叶子注解也必须
                        // 是 BF16。
                        block_leaf_dt(
                            &kb.k_cache.0,
                            vec![ring_nb, dkv, dhd / self.geom.x, page, self.geom.x],
                            self.draft.dt,
                        ),
                        block_leaf_dt(&kb.v_cache.0, vec![ring_nb, dkv, dhd, page], self.draft.dt),
                    )
                })
                .collect(),
        )
    }

    /// MTP 草稿链 KV 叶子对(mtp 模式;None = 未启用)
    ///
    /// fp8 档(`[spec] draft_kv_fp8`)= **U32 扁平字节账**(元素数 = 字节/4;
    /// 与主池/DFlash2 池同一承载律)—— 叶子注解必须跟着走,否则 L3 事实面
    /// 会把"U32 字节账"当成元素账(旧实现恒传 `dims.dtype` = 注解撒谎)。
    /// GDN 层数（0 = 纯 attention 模型 ⇒ 无逐槽状态）。boot 门/预算诊断用。
    pub(crate) fn gdn_layer_count(&self) -> usize {
        self.gdn.gdns.len()
    }

    /// PLE conv 状态是否在场（Qwen4 档）。
    pub(crate) fn has_ple_state(&self) -> bool {
        self.ple.is_some()
    }

    pub(crate) fn mtp_kv_leaf(&self) -> Option<(TensorOps, TensorOps)> {
        let mk = self.draft.mtp_kvs.as_ref()?;
        if self.draft.fp8 {
            let d = &self.geom.dims;
            let shape = vec![self.geom.nb * d.hkv * d.hd * self.geom.page / 4];
            return Some((
                block_leaf_dt(&mk.k_cache.0, shape.clone(), Dtype::U32),
                block_leaf_dt(&mk.v_cache.0, shape, Dtype::U32),
            ));
        }
        Some((
            block_leaf_dt(&mk.k_cache.0, self.k_shape(), self.geom.dims.dtype),
            block_leaf_dt(&mk.v_cache.0, self.v_shape(), self.geom.dims.dtype),
        ))
    }

    /// **Qwen4 MTP 草稿层的 QSA cache 叶子**（None = 非 Qwen4 MTP）。
    pub(crate) fn mtp_qsa_cache(&self) -> Option<owl_models::layers::qwen4_qsa::QsaLayerCache> {
        let b = self.draft.mtp_qsa.as_ref()?;
        Some(owl_models::layers::qwen4_qsa::QsaLayerCache {
            compressed: block_leaf_dt(
                &b.compressed.0,
                vec![self.draft.mtp_pages, self.geom.page / 4, 1, 128],
                Dtype::F16,
            ),
            carry: block_leaf_dt(&b.carry.0, vec![1, 3, 128], Dtype::F16),
            carry_len: block_leaf_dt(&b.carry_len.0, vec![1], Dtype::U32),
        })
    }

    /// **MTP 草稿 QSA 的 gmax**（单请求可见 group 上界，smem 门）。
    pub(crate) fn mtp_qsa_gmax(&self) -> Option<usize> {
        self.draft.mtp_qsa.as_ref()?;
        let rows = self.draft.mtp_pages * (self.geom.page / 4);
        let by_ctx = self.geom.nb * self.geom.page / 4;
        Some(rows.min(by_ctx))
    }

    /// v2 scratch 叶子(None = legacy;引擎按步注入 ctx.attn_v2)
    pub(crate) fn attn_v2_scratch(&self) -> Option<owl_models::module::AttnV2Scratch> {
        self.kv.attn_v2.clone()
    }

    /// INT8 prefill split-KV scratch（None = 非 INT8/未分配）
    pub(crate) fn prefill_split_scratch(&self) -> Option<owl_models::module::PrefillSplitScratch> {
        self.kv.prefill_split.clone()
    }

    /// verify v2 scratch(seqs=depth1;§三十一)
    pub(crate) fn verify_attn_v2_scratch(&self) -> Option<owl_models::module::AttnV2Scratch> {
        self.kv.verify_attn_v2.clone()
    }

    /// 批 decode v2 scratch(seqs=max_batch;None = 串行档)
    pub(crate) fn batch_attn_v2_scratch(&self) -> Option<owl_models::module::AttnV2Scratch> {
        self.kv.batch_attn_v2.clone()
    }

    /// 多路 spec verify v2 scratch(seqs=max_batch*(depth+1);None = 不支持批 verify)
    #[allow(dead_code)] // 批 verify v2 预留面，当前由单路 scratch 消费
    pub(crate) fn batch_verify_attn_v2_scratch(&self) -> Option<owl_models::module::AttnV2Scratch> {
        self.kv.batch_verify_attn_v2.clone()
    }

    /// **按行数取批 verify 注意力 scratch**（多路批宽共用一份最大分配）。
    ///
    /// 模型侧防误配门是 `scratch.seqs == tokens`（精确相等），而各宽图的
    /// tokens 不同 ⇒ 必须取**前缀视图**（同一底层块、零拷贝），不能把最大
    /// scratch 原样递进去。
    pub(crate) fn batch_verify_attn_v2_for(
        &self,
        seqs: usize,
    ) -> Option<owl_models::module::AttnV2Scratch> {
        self.kv.batch_verify_attn_v2.as_ref()?.prefix(seqs)
    }

    /// 批 decode 页表叶子([max_batch, nb] —— seqs 维必须与 scratch 同源)
    pub(crate) fn bt_batch_leaf(&self) -> Option<TensorOps> {
        let seqs = self.kv.batch_attn_v2.as_ref().map(|s| s.seqs)?;
        self.kv
            .bt_batch
            .as_ref()
            .map(|b| TensorOps::of_block(b.id, Dtype::F32, vec![seqs, self.geom.nb]))
    }

    /// **批页表重写**:每行一条会话链(不足 nb 补 0 = padding 行)。
    /// 与 [`Self::write_bt`] 同守占位符门(洞不许进设备表)。
    pub(crate) async fn write_bt_batch<D: DeviceClient>(
        &self,
        face: &mut D,
        rows: &[Vec<u32>],
    ) -> Result<()> {
        let b = self
            .kv
            .bt_batch
            .as_ref()
            .ok_or_else(|| ModelError::EngineInvariant {
                what: "bt_batch 未分配(max_batch 档位不一致)".into(),
            })?;
        for (r, table) in rows.iter().enumerate() {
            if let Some(i) = table
                .iter()
                .position(|x| owl_store::is_host_placeholder(*x))
            {
                return Err(ModelError::Msg(format!(
                    "write_bt_batch:行 {r} 第 {i} 项是宿主占位符 —— 不得写设备块表"
                )));
            }
        }
        let w = self.geom.nb;
        let mut v = vec![0f32; rows.len() * w];
        for (r, table) in rows.iter().enumerate() {
            for (i, x) in table.iter().take(w).enumerate() {
                v[r * w + i] = *x as f32;
            }
        }
        face.write_block_f32_on(owl_iface::contract::UpStream::Compute, b, 0, &v)
            .await
    }

    /// XQA 资源面(常量件;`seq_lens`/`semaphores` 由图输入槽供给,调用方覆盖)
    pub(crate) fn xqa_ctx(&self) -> Option<owl_models::module::XqaVerifyCtx> {
        self.kv.xqa.clone()
    }

    /// XQA 面是否在场(臂可用性门用;`false` = 本档跑不了 XQA 臂)
    pub(crate) fn xqa_face(&self) -> bool {
        self.kv.xqa.is_some()
    }

    /// 本档**请求了** XQA 但面不可用的原因(未请求/已满足 = `None`)
    pub(crate) fn xqa_decline(&self) -> Option<&str> {
        self.kv.xqa_decline.as_deref()
    }

    /// FI 表件是否在场(`fi` 臂硬需：非 fp8 池 / 非分页 = 无面)
    pub(crate) fn fi_face(&self) -> bool {
        self.kv.fi_tables.is_some()
    }

    /// XQA semaphores 元素数(图输入槽写零用;0 = 本档无 XQA 面)
    pub(crate) fn xqa_sem_n(&self) -> usize {
        self.kv
            .xqa
            .as_ref()
            .map(|x| x.semaphores.shape().iter().product::<usize>())
            .unwrap_or(0)
    }

    /// XQA semaphores 块 + 字节数(每轮发射前清零用)
    #[allow(dead_code)] // XQA sem 清零助手(半接入,保留)
    pub(crate) fn xqa_sem_zero(&self) -> Option<(owl_iface::contract::Bytes, usize)> {
        let x = self.kv.xqa.as_ref()?;
        let n = x.semaphores.shape().iter().product::<usize>();
        // 事实面随叶子(位型走私:写 f32 数值、核按 u32 读)
        Some((
            owl_iface::contract::Bytes::new(
                x.semaphores.id(),
                n,
                x.semaphores.dtype(),
                x.semaphores.shape().len() as u8,
            ),
            n * 4,
        ))
    }

    /// KV 池形状(模式相关;与层分派同源策略)
    pub(crate) fn k_shape(&self) -> Vec<usize> {
        let d = &self.geom.dims;
        if self.geom.paged {
            vec![
                self.geom.nb,
                d.hkv,
                d.hd / self.geom.x,
                self.geom.page,
                self.geom.x,
            ]
        } else {
            vec![self.geom.nb, d.hkv, d.hd] // legacy:nb=1,page=容量
        }
    }
    pub(crate) fn v_shape(&self) -> Vec<usize> {
        let d = &self.geom.dims;
        if self.geom.paged {
            vec![self.geom.nb, d.hkv, d.hd, self.geom.page]
        } else {
            vec![self.geom.nb, d.hkv, d.hd]
        }
    }

    /// 主 KV 池 K 叶子形状。**含 padding dump 页**(块尺寸 = 形状元素数;
    /// 盘外页只作 bucket padding 假行的槽落点,永不进页链 ⇒ 绝不被读)。
    /// ⚠️ MTP/草稿池用 [`StatePool::k_shape`](本函数不含 dump 页:那两个池单独分配,没多页)。
    pub(crate) fn k_shape_kv(&self) -> Vec<usize> {
        let d = &self.geom.dims;
        if self.geom.paged {
            vec![
                self.geom.nb_kv,
                d.hkv,
                d.hd / self.geom.x,
                self.geom.page,
                self.geom.x,
            ]
        } else {
            vec![self.geom.nb_kv, d.hkv, d.hd]
        }
    }

    pub(crate) fn v_shape_kv(&self) -> Vec<usize> {
        let d = &self.geom.dims;
        if self.geom.paged {
            vec![self.geom.nb_kv, d.hkv, d.hd, self.geom.page]
        } else {
            vec![self.geom.nb_kv, d.hkv, d.hd]
        }
    }

    /// padding dump 页的 KV 平面槽基址(槽号 = 页号 × page;None = 无桶档)
    /// 逐层 KV cache 叶子句柄((k, v);slots/kv_lens/block_tables 由
    /// 调用方按步注入 —— 图闭包注输入槽,prefill 注 from_host 标量行)
    pub(crate) fn kv_caches(&self) -> Vec<(TensorOps, TensorOps)> {
        // INT8:K int8 张量 + V token-major int8 字节块(两者每页字节数相同)。
        let pages = |i: usize| {
            self.kv
                .layer_pages
                .get(i)
                .copied()
                .unwrap_or(self.geom.nb_kv)
        };
        if self.geom.is_int8() {
            return self
                .kv
                .kvs
                .iter()
                .enumerate()
                .map(|(i, b)| {
                    let n = pages(i) * self.geom.dims.hkv * self.geom.dims.hd * self.geom.page;
                    (
                        block_leaf_dt(&b.k_cache.0, vec![n], Dtype::I8),
                        block_leaf_dt(&b.v_cache.0, vec![n], Dtype::I8),
                    )
                })
                .collect();
        }
        // B6.2:fp8 池 = U32 扁平字节账叶(指针面;读核按元素序自寻址,
        // FI 影子池 fp8 档同款)
        if self.geom.is_fp8() {
            return self
                .kv
                .kvs
                .iter()
                .enumerate()
                .map(|(i, b)| {
                    let shape = vec![
                        pages(i) * self.geom.dims.hkv * self.geom.dims.hd * self.geom.page / 4,
                    ];
                    (
                        block_leaf_dt(&b.k_cache.0, shape.clone(), Dtype::U32),
                        block_leaf_dt(&b.v_cache.0, shape.clone(), Dtype::U32),
                    )
                })
                .collect();
        }
        self.kv
            .kvs
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let n = pages(i);
                let k_shape = vec![
                    n,
                    self.geom.dims.hkv,
                    self.geom.dims.hd / self.geom.x,
                    self.geom.page,
                    self.geom.x,
                ];
                let v_shape = vec![n, self.geom.dims.hkv, self.geom.dims.hd, self.geom.page];
                (
                    block_leaf_dt(&b.k_cache.0, k_shape, self.geom.dims.dtype),
                    block_leaf_dt(&b.v_cache.0, v_shape, self.geom.dims.dtype),
                )
            })
            .collect()
    }

    /// INT8 档的 scale 平面叶(逐层;None = f16/fp8)。
    pub(crate) fn kv_int8_planes(&self, layer: usize) -> Option<owl_models::module::KvInt8Planes> {
        let b = self.kv.kvs.get(layer)?.int8.as_ref()?;
        let d = &self.geom.dims;
        Some(owl_models::module::KvInt8Planes {
            k_scale: block_leaf_dt(
                &b.k_scale.0,
                vec![self.geom.nb_kv * self.geom.page * d.hkv * 8],
                Dtype::F16,
            ),
            v_scale: block_leaf_dt(
                &b.v_scale.0,
                vec![self.geom.nb_kv * self.geom.page * d.hkv],
                Dtype::F16,
            ),
        })
    }

    /// FlashInfer K/V 叶子(统一契约 P3:影子池删除,直读主池 kNHD;
    /// 签名保持 = FI 通道上层零改动;fp8 档 = U32 扁平字节账叶,FI 只吃指针)
    pub(crate) fn kv_fi_leaves(&self) -> Vec<(TensorOps, TensorOps)> {
        self.kv_caches()
    }

    /// D1 取证:会话格 GDN 状态画像(整块回读 → 活跃格行 maxabs/sum/首值。
    /// OWL_GDN_DUMP_ALL=1 → 全层 cv 扫描(定位首个分歧层);否则首末层
    /// cv+rec)。调试仪表,正常路径零调用。27B rec 整块 ~25MB/层,dtoh
    /// 有感 —— 仅取证轮启用。
    pub(crate) async fn gdn_slot_profile<D: DeviceClient>(
        &self,
        face: &mut D,
        gdn_slot: usize,
        step: u64,
    ) -> Result<Vec<String>> {
        let nl = self.gdn.gdns.len();
        let mut out = Vec::new();
        for (li, g) in self.gdn.gdns.iter().enumerate() {
            let last = li + 1 == nl;
            // 首末层 cv+rec(全层扫档 gdn_dump_all 已退役,2026-10-27)
            if li != 0 && !last {
                continue;
            }
            for (name, bn) in [("cv", &g.conv_v), ("rec", &g.rec)] {
                let line = self
                    .profile_block(face, li, name, bn, gdn_slot, step, true)
                    .await?;
                out.push(line);
            }
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    async fn profile_block<D: DeviceClient>(
        &self,
        face: &mut D,
        li: usize,
        name: &str,
        bn: &BlockN,
        gdn_slot: usize,
        step: u64,
        verbose: bool,
    ) -> Result<String> {
        let row = bn.1 / self.geom.gdn_slots;
        let mut buf = vec![0u8; bn.1 * 4];
        face.dtoh(&bn.0, &mut buf).await?;
        let floats: Vec<f32> = buf[gdn_slot * row * 4..(gdn_slot + 1) * row * 4]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let maxabs = floats.iter().fold(0f32, |m, &v| m.max(v.abs()));
        let sum: f32 = floats.iter().take(4096).sum();
        let head: Vec<String> = floats.iter().take(3).map(|v| format!("{v:.4}")).collect();
        Ok(format!(
            "[gdn] s{step} L{li}/{name} n={} max|.|={maxabs:.4e} sum4k={sum:.4}{}",
            floats.len(),
            if verbose {
                format!(" head={}", head.join(","))
            } else {
                String::new()
            },
        ))
    }

    /// 逐层 GDN 状态叶子四件套(conv_q/conv_k/conv_v/rec;slots 由
    /// 调用方按步注入:图闭包注输入槽,prefill 注 from_host)
    pub(crate) fn gdn_caches(&self) -> Vec<GdnLeaf> {
        let d = &self.geom.dims;
        self.gdn
            .gdns
            .iter()
            .map(|g| GdnLeaf {
                conv_q: block_leaf(&g.conv_q.0, vec![self.geom.gdn_slots, d.nk * d.hk, 3]),
                conv_k: block_leaf(&g.conv_k.0, vec![self.geom.gdn_slots, d.nv * d.hv, 3]),
                conv_v: block_leaf(&g.conv_v.0, vec![self.geom.gdn_slots, d.nv * d.hv, 3]),
                rec: block_leaf(&g.rec.0, vec![self.geom.gdn_slots, d.nv, d.hk, d.hv]),
            })
            .collect()
    }

    /// **spec 状态缓冲的 GDN 叶组**（2026-11-27 verify-split）：与
    /// [`Self::gdn_caches`] 同形（`[gdn_slots, ...]`），但指向 spec 缓冲。
    /// verify 图把它烘成 **GDN 出态**（读主池、写缓冲）⇒ 主池在 verify 后仍是
    /// state@pos，fold 原地重放；回卷路径的 capture+restore 两次 D2D 归零。
    pub(crate) fn spec_shadow_caches(&self) -> Option<Vec<GdnLeaf>> {
        let s = self.draft.spec_snap.as_ref()?;
        let d = &self.geom.dims;
        let n = self.geom.gdn_slots;
        let mut out = Vec::with_capacity(self.gdn.gdns.len());
        for li in 0..self.gdn.gdns.len() {
            out.push(GdnLeaf {
                conv_q: block_leaf(&s.bufs[li * 4].0, vec![n, d.nk * d.hk, 3]),
                conv_k: block_leaf(&s.bufs[li * 4 + 1].0, vec![n, d.nv * d.hv, 3]),
                conv_v: block_leaf(&s.bufs[li * 4 + 2].0, vec![n, d.nv * d.hv, 3]),
                rec: block_leaf(&s.bufs[li * 4 + 3].0, vec![n, d.nv, d.hk, d.hv]),
            });
        }
        Some(out)
    }

    /// spec 状态缓冲是否在场（verify-split 的装配门）。
    pub(crate) fn has_spec_shadow(&self) -> bool {
        self.draft.spec_snap.is_some()
    }

    /// 逐层 KV cache K 的**块句柄**(门/诊断:按槽偏移 D2H 读 K 字节)。
    /// 生产路径不读,只服务于机械门与取证工具。
    #[allow(dead_code)]
    pub(crate) fn kv_k_blocks(&self) -> Vec<owl_iface::contract::Bytes> {
        self.kvs().iter().map(|b| b.k_cache.0.clone()).collect()
    }

    /// 块表叶子(模式相关:paged [1,nb] / legacy [1];run 图闭包用)
    pub(crate) fn bt_leaf(&self) -> TensorOps {
        if self.geom.paged {
            TensorOps::of_block(self.kv.bt.id, Dtype::F32, vec![1, self.geom.nb])
        } else {
            TensorOps::of_block(self.kv.bt.id, Dtype::F32, vec![1])
        }
    }

    /// 块表叶子(恒 [1,nb];prefill_chunk 既有形状,legacy nb=1 → [1,1])
    pub(crate) fn bt_leaf_flat(&self) -> TensorOps {
        TensorOps::of_block(self.kv.bt.id, Dtype::F32, vec![1, self.geom.nb])
    }

    /// SWA 页表叶子（None = 本模型无 sliding 层；逻辑页表，P2b）
    pub(crate) fn bt_swa_leaf(&self) -> Option<TensorOps> {
        self.kv
            .bt_swa
            .as_ref()
            .map(|b| TensorOps::of_block(b.id, Dtype::F32, vec![1, self.geom.nb]))
    }

    /// **FI 的 SWA 环页表叶子**(U32 位型 `[nb]`;None = 本档无滑窗层)
    pub(crate) fn fi_ring_leaf(&self) -> Option<TensorOps> {
        self.kv
            .fi_tables
            .as_ref()
            .and_then(|f| f.ring.as_ref())
            .map(|b| TensorOps::of_block(b.id, Dtype::U32, vec![self.geom.nb]))
    }

    /// 本档是否有 sliding 层（= 需要 SWA 图槽/页表）
    pub(crate) fn kv_has_swa(&self) -> bool {
        self.kv.kv_plan.n_swa > 0
    }

    /// sliding 窗口上限（token；0 = 无 sliding 层）。P3 前缀窗口回灌用。
    pub(crate) fn swa_window(&self) -> usize {
        self.kv.kv_plan.window
    }

    /// 本层是否走 SWA 池（kvi 顺序）
    pub(crate) fn kv_is_swa(&self, kvi: usize) -> bool {
        self.kv.kv_plan.kinds.get(kvi).copied() == Some(KvPoolKind::Swa)
    }

    /// SWA 环形 slot 上限（token 数；P2b 缩容后 < full）
    pub(crate) fn swa_slot_limit(&self) -> usize {
        self.kv.swa_pages.saturating_mul(self.geom.page)
    }

    /// 快照存在性(调度面复用边界判定:无快照的边界不可复用,GDN 态
    /// 对不上)
    /// 快照池容量(`snap_device_slots`;0 = 快照面整体关闭 —— 调用方须跳过 capture,
    /// 否则 `capture_snap` 会因池空而报错,见 agent 专项 A2)
    pub(crate) fn snap_capacity(&self) -> usize {
        self.gdn.snaps.keys.len()
    }

    /// 快照池已用槽数(诊断/报告面:设备上在场多少张边界快照)。
    pub(crate) fn snap_used(&self) -> usize {
        self.gdn.snaps.keys.iter().filter(|k| k.is_some()).count()
    }

    /// 快照在设备槽上的位置(`None` = 不在设备层)。
    /// 快照池当前所有设备 key（A5 对账）。
    pub(crate) fn snap_keys(&self) -> Vec<SnapKey> {
        self.gdn.snaps.keys.iter().flatten().copied().collect()
    }

    pub(crate) fn snap_slot_of(&self, key: SnapKey) -> Option<u32> {
        self.gdn
            .snaps
            .keys
            .iter()
            .position(|k| *k == Some(key))
            .map(|i| i as u32)
    }

    /// **槽位选择**(纯;S2 §25.2):同 key 已在设备 ⇒ 原地;否则空槽;
    /// 否则按**store 给的出序**取第一个仍在槽上的快照(§30.6-②)。
    ///
    /// `order` = [`owl_store::Rel::snap_victim_order`] 的结果(该走的先后;
    /// 事实档 + `EvictPolicy`,与容量调度**同一份判据**)。本函数只做
    /// **key→槽的物理映射**——判据不再在池里(旧实现自带 `rank + LRU` = 第二套规范)。
    ///
    /// 兜底:`order` 为空/全是已不在槽的键(判与选之间被别处移走)⇒ 池内 LRU
    /// (只按 `last_use`;这是"物理映射的退化",不是另一套语义档)。
    pub(crate) fn snap_pick_slot(&self, key: SnapKey, order: &[SnapKey]) -> Option<SnapSlotPick> {
        if self.gdn.snaps.keys.is_empty() {
            return None;
        }
        if let Some(i) = self.gdn.snaps.keys.iter().position(|k| *k == Some(key)) {
            return Some(SnapSlotPick::Hit(i as u32));
        }
        if let Some(i) = self.gdn.snaps.keys.iter().position(|k| k.is_none()) {
            return Some(SnapSlotPick::Free(i as u32));
        }
        for want in order {
            if let Some(i) = self.gdn.snaps.keys.iter().position(|k| *k == Some(*want)) {
                return Some(SnapSlotPick::Victim(i as u32, *want));
            }
        }
        let (i, _) = self
            .gdn
            .snaps
            .keys
            .iter()
            .enumerate()
            .filter_map(|(i, k)| k.map(|k| (i, k)))
            .min_by_key(|(i, _)| self.gdn.snaps.last_use[*i])?;
        Some(SnapSlotPick::Victim(i as u32, self.gdn.snaps.keys[i]?))
    }

    /// 片规格(逐 (层,quad);槽内偏移由 store 的 `plan_snap_*` 按
    /// `dev_off = 槽 × 行宽` 算 —— 布局本身与槽无关)。
    pub(crate) fn snap_pieces_at(&self, _slot: u32) -> Vec<owl_store::PieceSpec> {
        let mut pieces: Vec<owl_store::PieceSpec> = self
            .gdn
            .snaps
            .bufs
            .iter()
            .zip(&self.gdn.snaps.row_bytes)
            .map(|(b, rb)| owl_store::PieceSpec {
                buf: b.0.clone(),
                stride_bytes: *rb,
            })
            .collect();
        // PLE conv 状态与 GDN 同槽同源 ⇒ 同一条快照里必须一起搬
        // （缺它 = 前缀复用的输出不逐位，见 `PleStateBank.snaps` 注）。
        if let Some(ple) = &self.ple {
            pieces.extend(ple.snap_pieces().into_iter().map(|(b, rb)| {
                owl_store::PieceSpec {
                    buf: b.0.clone(),
                    stride_bytes: rb,
                }
            }));
        }
        pieces
    }

    /// **状态腿设备布局**(boot 注册给 store;§25.2):快照 = 一种"块"
    /// (槽 × 片),片 = 每 (层,quad) 一行宽。
    pub(crate) fn snap_pool_layout(&self, epoch: u64) -> owl_store::PoolLayout {
        owl_store::PoolLayout {
            class: owl_store::BlockClass::GdnRow,
            epoch,
            pieces: self.snap_pieces_at(0),
        }
    }

    /// 一条快照的字节(Σ 行宽;布局真源)。
    pub(crate) fn snap_bytes(&self) -> usize {
        self.gdn.snaps.row_bytes.iter().sum::<usize>()
            + self.ple.as_ref().map_or(0, PleStateBank::snap_bytes)
    }

    /// 标记槽上放的是哪张快照(拍摄/回灌落位后)。
    pub(crate) fn snap_place(&mut self, slot: u32, key: SnapKey) {
        self.gdn.snap_tick += 1;
        let tick = self.gdn.snap_tick;
        let i = slot as usize;
        if i < self.gdn.snaps.keys.len() {
            self.gdn.snaps.keys[i] = Some(key);
            self.gdn.snaps.last_use[i] = tick;
        }
    }

    /// **快照键重挂**(前缀无感删除;2026-10-23):槽上那条快照换身份。
    ///
    /// 只动账 —— 内容零搬运(删除是"搬运记忆",状态本身不必重算)。
    /// `false` = 槽上没有旧键(账/槽不平;调用方查账已确认,属结构性异常)。
    pub(crate) fn snap_rekey(&mut self, old: SnapKey, new: SnapKey) -> bool {
        match self.gdn.snaps.keys.iter().position(|k| *k == Some(old)) {
            Some(i) => {
                self.gdn.snaps.keys[i] = Some(new);
                true
            }
            None => false,
        }
    }

    /// 清槽(快照下沉到宿主后:设备缓冲空出来了)。
    pub(crate) fn snap_clear_slot(&mut self, slot: u32) {
        let i = slot as usize;
        if i < self.gdn.snaps.keys.len() {
            self.gdn.snaps.keys[i] = None;
            self.gdn.snaps.last_use[i] = 0;
        }
    }

    /// GDN 状态重置(turn-open;新序列零态语义)。按格重置(offset =
    /// 格号 × 行字节)—— 多会话各清各格,其余格的其他会话状态不受扰。
    /// 设备侧 memset(2026-09-26 定谳:host 往返清零 1.2GB = 14s/turn,
    /// 黑洞实测)。KV 不重置:kv_len 窗口 + 先写后打分语义下,本 turn
    /// 打分的槽位全部由本 turn 写过。
    pub(crate) async fn reset_gdn<D: DeviceClient>(
        &self,
        face: &mut D,
        gdn_slot: usize,
    ) -> Result<()> {
        for g in &self.gdn.gdns {
            let blocks = [
                (&g.conv_q.0, g.conv_q.1),
                (&g.conv_k.0, g.conv_k.1),
                (&g.conv_v.0, g.conv_v.1),
                (&g.rec.0, g.rec.1),
            ];
            for (bn, elems) in blocks {
                let row = elems / self.geom.gdn_slots;
                face.memset_zero_at(bn, gdn_slot * row * 4, row * 4).await?;
            }
        }
        // PLE conv 状态与 GDN 同槽同源（`PleStatePlan::check_slots` 强制）：
        // 新会话入场必须一起清零，否则首 chunk 的 gate/conv 读到上一会话历史。
        if let Some(ple) = &self.ple {
            ple.reset_slot(face, gdn_slot).await?;
        }
        face.sync().await?;
        Ok(())
    }

    /// **清零本 ring 的 DFlash2 草稿 KV 池**（2026-11-27 §10.5 定谳的修法）。
    ///
    /// 草稿 KV **不随前缀缓存**：前缀命中的 turn 只 prefill `[cached, prompt)`，
    /// `[0, cached)` 的草稿行**永远没有 encode**。而这些行会被 propose 的
    /// 滑动窗口读到 ⇒ 读到本 ring 上一轮（或池初值）的脏页。实测：脏页里
    /// 有一批非有限值 ⇒ 草稿 logits 行全非有限 ⇒ topk 只出哨兵索引
    /// `vocab`(=248320) ⇒ 草稿恒 248320 ⇒ `AL=1.00` ⇒ 降级裸 decode
    /// （前缀缓存档双流后起那一路 167 t/s 的病根）。
    ///
    /// 语义选择 = **清零**（不是恢复）：命中前缀的草稿 KV 结构上不可得
    /// （要它就得重算整段 target 前向）。清零后草稿看到的是「那里没有信息」
    /// 而不是 NaN；长上下文档这些零行落在 2048 滑动窗口之外，零损。
    ///
    /// 成本 = 整个 ring 的 K/V（10 块 × 2.1 MiB ≈ 21 MiB memset ≈ 20 µs）。
    pub(crate) async fn zero_draft_ring<D: DeviceClient>(
        &self,
        face: &mut D,
        ring: usize,
    ) -> Result<()> {
        let Some(rings) = self.draft.dflash_kvs.as_ref() else {
            return Ok(());
        };
        let Some(ks) = rings.get(ring) else {
            return Ok(());
        };
        for kb in ks {
            for b in [&kb.k_cache.0, &kb.v_cache.0] {
                // 字节数取**块自己的事实账**（`len` 元素 × dtype）——
                // 不能用 `dflash_kv_leaves` 的注解形状（那里 dkv 写死 8，
                // 本档分片后 hkv=4 ⇒ 注解元素数比真块大一倍）。
                face.memset_zero(b, b.len * b.dtype.size_bytes()).await?;
            }
        }
        Ok(())
    }

    /// GDN 快照拍摄(E2c;块边界跨越时调用):会话格状态 → 槽位缓冲
    /// (D2D;每层 4 块按行宽拷贝)。同 key 覆盖写;池满 LRU 换 key。
    /// (key 解析 = 边界覆盖块,由调用方从会话块链取;见 exec.rs)
    /// 泄漏案探针(2026-10-10):指定 slot 的 GDN 状态区逐块 FNV。
    /// turn(slot0) 前后对比 slot1 指纹 —— 变了 = 跨 slot 写实锤。
    #[allow(dead_code)] // 泄漏案探针,仅单测消费
    pub(crate) async fn gdn_slot_fingerprint<D: DeviceClient>(
        &self,
        face: &mut D,
        slot: usize,
    ) -> Result<Vec<u64>> {
        let mut out = Vec::new();
        for g in &self.gdn.gdns {
            for (bn, elems) in [
                (&g.conv_q.0, g.conv_q.1),
                (&g.conv_k.0, g.conv_k.1),
                (&g.conv_v.0, g.conv_v.1),
                (&g.rec.0, g.rec.1),
            ] {
                let row = elems / self.geom.gdn_slots;
                let mut buf = vec![0u8; elems * 4]; // 整块回读(f32)
                face.dtoh(bn, &mut buf).await?;
                let mut h: u64 = 0xcbf2_9ce4_8422_2325;
                for &b in &buf[slot * row * 4..(slot + 1) * row * 4] {
                    h ^= b as u64;
                    h = h.wrapping_mul(0x100_0000_01b3);
                }
                out.push(h);
            }
        }
        Ok(out)
    }

    /// 泄漏案探针第二步:reset_gdn(slot) 后回读该 slot 是否全零。
    /// 返回 slot 区非零字节数(0 = reset 生效)。
    #[allow(dead_code)] // 泄漏案探针,仅单测消费
    pub(crate) async fn gdn_slot_zero_check<D: DeviceClient>(
        &mut self,
        face: &mut D,
        slot: usize,
    ) -> Result<usize> {
        self.reset_gdn(face, slot).await?;
        let mut nonzero = 0usize;
        for g in &self.gdn.gdns {
            for (bn, elems) in [
                (&g.conv_q.0, g.conv_q.1),
                (&g.conv_k.0, g.conv_k.1),
                (&g.conv_v.0, g.conv_v.1),
                (&g.rec.0, g.rec.1),
            ] {
                let row = elems / self.geom.gdn_slots;
                let mut buf = vec![0u8; elems * 4]; // 整块回读(f32)
                face.dtoh(bn, &mut buf).await?;
                nonzero += buf[slot * row * 4..(slot + 1) * row * 4]
                    .iter()
                    .filter(|&&b| b != 0)
                    .count();
            }
        }
        Ok(nonzero)
    }

    /// `slot` = 已选好的设备槽(`None` = 池关 ⇒ 结构性拒);槽由 engine 选
    /// (`snap_pick_slot`:原地 / 空槽 / 最冷下沉)。
    pub(crate) async fn capture_snap<D: DeviceClient>(
        &mut self,
        face: &mut D,
        gdn_slot: usize,
        key: SnapKey,
        slot: Option<u32>,
    ) -> Result<()> {
        // 池空(snap_device_slots = 0)不再是 panic(原 `expect("池非空")` 会炸掉整个
        // owl-engine 线程 → 客户端收 503):退化为**结构化错误** —— 调用方
        // (`capture_gdn_snap`)已按 snap_capacity() 先行跳过,故此处只作兜底
        // (agent 专项 A2,2026-10-14)。
        // 槽位由调用方选好(engine:空槽 / 最冷下沉 / 原地覆盖)—— 见
        // `snap_pick_slot`;此处只认已定的槽(池关 = 结构性拒)。
        let Some(slot) = slot else {
            return Err(ModelError::Msg(
                "GDN 快照池为空(snap_device_slots = 0):调用方应跳过 capture \u{2014}\u{2014} \
                 见 roadmap.local/agent-服务面-剩余工作项 A2"
                    .into(),
            ));
        };
        let idx = slot as usize;
        // **P1(§20-A2)**:一条 `copy_batch` 搬完(逐片 await = 0.8B 72 次 /
        // 27B 192 次 actor 往返 ⇒ 一次命令;与 `capture_spec_snap` 同构)。
        let mut copies: Vec<(
            owl_iface::contract::Bytes,
            usize,
            owl_iface::contract::Bytes,
            usize,
            usize,
        )> = Vec::with_capacity(self.gdn.gdns.len() * 4);
        for (li, g) in self.gdn.gdns.iter().enumerate() {
            let quads = [
                (&g.conv_q.0, g.conv_q.1),
                (&g.conv_k.0, g.conv_k.1),
                (&g.conv_v.0, g.conv_v.1),
                (&g.rec.0, g.rec.1),
            ];
            for (j, (src, elems)) in quads.iter().enumerate() {
                let row = elems / self.geom.gdn_slots;
                let dst = &self.gdn.snaps.bufs[li * 4 + j];
                copies.push((
                    (*src).clone(),
                    gdn_slot * row * 4,
                    dst.0.clone(),
                    idx * row * 4,
                    row * 4,
                ));
            }
        }
        // **PLE conv 状态同拍**（Qwen4）：它与 GDN 同槽同源、同样是序列历史，
        // 只拍 GDN 会让前缀复用轮的 PLE gate/conv 读到上一任序列。
        if let Some(ple) = &self.ple {
            copies.extend(ple.snap_copies(gdn_slot, idx, true));
        }
        face.copy_batch(copies.as_slice()).await?;
        self.snap_place(slot, key);
        Ok(())
    }

    /// GDN 快照恢复(E2c;前缀命中时调用):槽位缓冲 → 会话格(D2D
    /// 反向)。同流保序,后续 prefill 天然在恢复态之后。
    /// `key` = 边界块内容身份(与拍摄侧同类型 ⇒ 槽号进不来)。
    /// `slot` = 快照**已在设备**的槽(engine 先按 store 的层账把宿主层快照
    /// 回灌到设备再调这里 —— §25.2)。
    pub(crate) async fn restore_snap<D: DeviceClient>(
        &mut self,
        face: &mut D,
        gdn_slot: usize,
        key: SnapKey,
        slot: u32,
    ) -> Result<()> {
        let idx = slot as usize;
        if self.gdn.snaps.keys.get(idx).copied().flatten() != Some(key) {
            return Err(ModelError::Msg(format!(
                "快照 {key:?} 不在设备槽 {slot}(先回灌)"
            )));
        }
        // **P1**:一条 `copy_batch` 搬回(与拍摄侧同构)
        let mut copies: Vec<(
            owl_iface::contract::Bytes,
            usize,
            owl_iface::contract::Bytes,
            usize,
            usize,
        )> = Vec::with_capacity(self.gdn.gdns.len() * 4);
        for (li, g) in self.gdn.gdns.iter().enumerate() {
            let quads = [
                (&g.conv_q.0, g.conv_q.1),
                (&g.conv_k.0, g.conv_k.1),
                (&g.conv_v.0, g.conv_v.1),
                (&g.rec.0, g.rec.1),
            ];
            for (j, (dst, elems)) in quads.iter().enumerate() {
                let row = elems / self.geom.gdn_slots;
                let src = &self.gdn.snaps.bufs[li * 4 + j];
                copies.push((
                    src.0.clone(),
                    idx * row * 4,
                    (*dst).clone(),
                    gdn_slot * row * 4,
                    row * 4,
                ));
            }
        }
        // GDN 与 PLE 同一条快照 ⇒ 恢复也必须一起（缺 PLE = 复用轮状态被污染）
        if let Some(ple) = &self.ple {
            copies.extend(ple.snap_copies(gdn_slot, idx, false));
        }
        face.copy_batch(copies.as_slice()).await?;
        self.gdn.snap_tick += 1;
        let tick = self.gdn.snap_tick;
        if idx < self.gdn.snaps.last_use.len() {
            self.gdn.snaps.last_use[idx] = tick;
        }
        Ok(())
    }

    /// spec 快照拍摄(E5-M2;轮首/全接受后):会话格 → 专用缓冲。
    /// 与 E2c 前缀快照分池(spec 缓冲不参与 LRU,恢复后仍有效)。
    pub(crate) async fn capture_spec_snap<D: DeviceClient>(
        &mut self,
        face: &mut D,
        gdn_slot: usize,
    ) -> Result<()> {
        let n = self.gdn.gdns.len();
        let snap = self
            .draft
            .spec_snap
            .as_mut()
            .ok_or_else(|| ModelError::Msg("spec 状态缓冲未分配（spec 未开？）".into()))?;
        if gdn_slot >= self.geom.gdn_slots {
            return Err(ModelError::Msg(format!(
                "spec 快照槽 {gdn_slot} 越界（gdn_slots={}）",
                self.geom.gdn_slots
            )));
        }
        // E5-M4:批量通道(192 次 actor 往返 → 1;单 ack 保序)
        let t_build = std::time::Instant::now();
        let mut copies: Vec<(owl_iface::Bytes, usize, owl_iface::Bytes, usize, usize)> =
            Vec::with_capacity(n * 4);
        for (li, g) in self.gdn.gdns.iter().enumerate() {
            let quads = [
                (&g.conv_q.0, g.conv_q.1),
                (&g.conv_k.0, g.conv_k.1),
                (&g.conv_v.0, g.conv_v.1),
                (&g.rec.0, g.rec.1),
            ];
            for (j, (src, elems)) in quads.iter().enumerate() {
                let row = elems / self.geom.gdn_slots;
                let dst = &snap.bufs[li * 4 + j];
                copies.push((
                    (*src).clone(),
                    gdn_slot * row * 4,
                    dst.0.clone(),
                    gdn_slot * row * 4,
                    row * 4,
                ));
            }
        }
        crate::mem_mrec("spec.snap.build", t_build.elapsed());
        let t_send = std::time::Instant::now();
        face.copy_batch(copies.as_slice()).await?;
        crate::mem_mrec("spec.snap.send", t_send.elapsed());
        let _ = n;
        Ok(())
    }

    /// spec 快照恢复(E5-M2;部分接受后):专用缓冲 → 会话格(反向 D2D)。
    pub(crate) async fn restore_spec_snap<D: DeviceClient>(
        &mut self,
        face: &mut D,
        gdn_slot: usize,
    ) -> Result<()> {
        let n = self.gdn.gdns.len();
        let snap = self
            .draft
            .spec_snap
            .as_ref()
            .ok_or_else(|| ModelError::Msg("spec 状态缓冲未分配（spec 未开？）".into()))?;
        if gdn_slot >= self.geom.gdn_slots {
            return Err(ModelError::Msg(format!(
                "spec 快照槽 {gdn_slot} 越界（gdn_slots={}）",
                self.geom.gdn_slots
            )));
        }
        // E5-M4:批量通道(同 capture)
        let mut copies: Vec<(owl_iface::Bytes, usize, owl_iface::Bytes, usize, usize)> =
            Vec::with_capacity(n * 4);
        for (li, g) in self.gdn.gdns.iter().enumerate() {
            let quads = [
                (&g.conv_q.0, g.conv_q.1),
                (&g.conv_k.0, g.conv_k.1),
                (&g.conv_v.0, g.conv_v.1),
                (&g.rec.0, g.rec.1),
            ];
            for (j, (dst, elems)) in quads.iter().enumerate() {
                let row = elems / self.geom.gdn_slots;
                let src = &snap.bufs[li * 4 + j];
                copies.push((
                    src.0.clone(),
                    gdn_slot * row * 4,
                    (*dst).clone(),
                    gdn_slot * row * 4,
                    row * 4,
                ));
            }
        }
        let t_send = std::time::Instant::now();
        face.copy_batch(copies.as_slice()).await?;
        crate::mem_mrec("spec.restore.send", t_send.elapsed());
        let _ = n;
        Ok(())
    }

    /// **最终 query replay**:会话格 GDN → 专用 replay 缓冲。
    pub(crate) async fn capture_replay_snap<D: DeviceClient>(
        &mut self,
        face: &mut D,
        gdn_slot: usize,
    ) -> Result<()> {
        let n = self.gdn.gdns.len();
        let snap = self.draft.replay_snap.as_mut().ok_or_else(|| {
            ModelError::Msg("replay 快照缓冲未分配([kvmem].query_replay 未开?)".into())
        })?;
        let mut copies: Vec<(owl_iface::Bytes, usize, owl_iface::Bytes, usize, usize)> =
            Vec::with_capacity(n * 4);
        for (li, g) in self.gdn.gdns.iter().enumerate() {
            let quads = [
                (&g.conv_q.0, g.conv_q.1),
                (&g.conv_k.0, g.conv_k.1),
                (&g.conv_v.0, g.conv_v.1),
                (&g.rec.0, g.rec.1),
            ];
            for (j, (src, elems)) in quads.iter().enumerate() {
                let row = elems / self.geom.gdn_slots;
                let dst = &snap.bufs[li * 4 + j];
                copies.push((
                    (*src).clone(),
                    gdn_slot * row * 4,
                    dst.0.clone(),
                    gdn_slot * row * 4,
                    row * 4,
                ));
            }
        }
        face.copy_batch(copies.as_slice()).await?;
        Ok(())
    }

    /// **最终 query replay**:replay 缓冲 → 会话格 GDN(反向 D2D)。
    pub(crate) async fn restore_replay_snap<D: DeviceClient>(
        &mut self,
        face: &mut D,
        gdn_slot: usize,
    ) -> Result<()> {
        let n = self.gdn.gdns.len();
        let snap = self.draft.replay_snap.as_ref().ok_or_else(|| {
            ModelError::Msg("replay 快照缓冲未分配([kvmem].query_replay 未开?)".into())
        })?;
        let mut copies: Vec<(owl_iface::Bytes, usize, owl_iface::Bytes, usize, usize)> =
            Vec::with_capacity(n * 4);
        for (li, g) in self.gdn.gdns.iter().enumerate() {
            let quads = [
                (&g.conv_q.0, g.conv_q.1),
                (&g.conv_k.0, g.conv_k.1),
                (&g.conv_v.0, g.conv_v.1),
                (&g.rec.0, g.rec.1),
            ];
            for (j, (dst, elems)) in quads.iter().enumerate() {
                let row = elems / self.geom.gdn_slots;
                let src = &snap.bufs[li * 4 + j];
                copies.push((
                    src.0.clone(),
                    gdn_slot * row * 4,
                    (*dst).clone(),
                    gdn_slot * row * 4,
                    row * 4,
                ));
            }
        }
        face.copy_batch(copies.as_slice()).await?;
        Ok(())
    }

    /// 活跃会话块表 → 持久 bt 块(设备)。图烘焙的是 bt 指针,内容随
    /// 会话切换/块链增长重写(指针稳定 = 图不重捕);f32 过线(契约 5)
    pub(crate) async fn write_bt<D: DeviceClient>(
        &self,
        face: &mut D,
        table: &[u32],
    ) -> Result<()> {
        // **占位符守卫**(B-3e-2):表里含宿主占位符(u32::MAX)⇒ 写进设备 bt 块
        // 就是把 u32::MAX 当页号喂核 = ILLEGAL_ADDRESS(27B Stage2 实测同类)。
        // 部分驻留下来的洞**只能**由视图页表表达 ⇒ 这里响亮拒(调用方应先在
        // 段边界回灌,或改用视图路径)。
        if let Some(i) = table
            .iter()
            .position(|b| owl_store::is_host_placeholder(*b))
        {
            return Err(ModelError::Msg(format!(
                "write_bt:块表第 {i} 项是宿主占位符(部分驻留的链洞)—— 不得写设备块表;                 请先回灌(段边界)或走视图页表"
            )));
        }
        let mut v = vec![0f32; self.geom.nb];
        for (i, b) in table.iter().enumerate() {
            v[i] = *b as f32;
        }
        face.write_block_f32_on(owl_iface::contract::UpStream::Compute, &self.kv.bt, 0, &v)
            .await?;
        // SWA 页表 = **逻辑页 → 环形物理页**。环槽按逻辑 token 位置写
        // (`pos % swa_cells`)，所以表也必须按逻辑页 (`p % swa_pages`)；
        // 不能用全量池物理页 `bt[p] % swa_pages`——store 的块号带任意基址,
        // 两者在基址非 0 / 链不连续时会错位（P2b 长上下文错值根因）。
        if let Some(bt_swa) = self.kv.bt_swa.as_ref() {
            let swa_pages = self.kv.swa_pages.max(1);
            let mut v_swa = vec![0f32; self.geom.nb];
            for (i, slot) in v_swa.iter_mut().enumerate() {
                *slot = (i % swa_pages) as f32;
            }
            face.write_block_f32_on(owl_iface::contract::UpStream::Compute, bt_swa, 0, &v_swa)
                .await?;
        }
        Ok(())
    }

    // ── B-2 选择层视图面(§8.11)──────────────────────────────────────

    /// 视图页表容量(块数;= 池管理面页数 `nb`)。
    pub(crate) fn select_view_capacity(&self) -> usize {
        self.geom.nb
    }

    /// 写视图页表(**选中块按时间序**的物理页;零填充到 `nb`)。
    ///
    /// 超容量 = **响亮拒**(调用方必须先按预算裁到 `nb` 以内 —— 静默截断 =
    /// 静默漏块,选择层的账就假了)。
    /// **写入流 = COMPUTE**:视图槽会被召回路径逐 chunk 覆写,必须与
    /// attention 消费者同流(否则前一 chunk 的核会读到被覆写的表)。
    pub(crate) async fn write_select_view<D: DeviceClient>(
        &self,
        face: &mut D,
        pages: &[u32],
    ) -> Result<()> {
        let b = self.kv.bt_view.as_ref().ok_or_else(|| {
            ModelError::Msg("选择层视图块表未分配(OWL_COVERAGE_PROBE 未开?)".into())
        })?;
        if pages.len() > self.geom.nb {
            return Err(ModelError::Msg(format!(
                "视图页表超容量:{} 页 > 槽容量 {}(预算须先裁)",
                pages.len(),
                self.geom.nb
            )));
        }
        let mut v = vec![0f32; self.geom.nb];
        for (i, p) in pages.iter().enumerate() {
            v[i] = *p as f32;
        }
        // 持久视图槽逐 chunk 覆写 ⇒ 同流写（与 GDN 表同律；见 `write_gdn_tables`）。
        face.write_block_f32_on(owl_iface::contract::UpStream::Compute, b, 0, &v)
            .await
    }

    /// 视图页表叶子(`[1, nb]` f32;喂 `KvBuffers::block_tables`)。
    pub(crate) fn select_view_leaf(&self) -> Option<TensorOps> {
        self.kv
            .bt_view
            .as_ref()
            .map(|b| TensorOps::of_block(b.id, Dtype::F32, vec![1, self.geom.nb]))
    }
}

/// **池装配上下文**(S5b):决策/预算/几何的产物 —— 纯 host,零设备。
///
/// 每个 bank 的 `alloc` 只从这里读"分多少 / 什么 dtype / 哪档",不再各自推导
/// (原实现里 `nb`/`page`/`paged` 在多处重复推导,新增一档就要同步多处)。
struct AllocCtx<'a> {
    plan: &'a PoolPlan,
    geom: PoolGeom,
    /// KV 池元素 dtype(量化枚举的单一映射)
    kv_dt: Dtype,
    kv_bytes_elem: usize,
    n_full: usize,
    n_gdn: usize,
    /// full/SWA 逐层计划（P2 起用于分配/绑定）
    kv_plan: KvLayerPlan,
    /// SWA 物理页数（P2b 已缩容：窗口 + prefill chunk + 一页余量）
    swa_pages: usize,
    seq_tokens: usize,
    snap_device_slots: usize,
    /// 本档 prefill 单 chunk 行数（`htod_slab` 容量上界的输入）
    prefill_chunk: usize,
}

impl<'a> AllocCtx<'a> {
    /// **决策 + 预算 + 几何**(原 `alloc` 的前半;无任何设备调用)。
    fn build(
        dims: ModelDims,
        layer_types: &[bool],
        layer_windows: &[usize],
        plan: &'a PoolPlan,
        prefill_chunk: usize,
    ) -> Result<Self> {
        let seq_tokens = plan.seq_tokens;
        // 布尔和稀泥废除(2026-10-10):量化 = KvQuant 枚举,投机形态 =
        // SpecMode 枚举(快照/MTP 链/草稿池三件由 mode 派生,互斥不再靠
        // 调用点自洽)
        // 格式从枚举**单一映射**出来(2026-10-16:禁"bool 传格式");
        // 池的**存储**恒为 U32 扁平字节账(元素数 = 字节/4,见下)。
        // 池**元素 dtype** 与清单门同源(E1 2026-10-17:`kv_pool_dtype`:
        // fp8 ⇒ 配置点名的格式;否则 ⇒ 模型 dtype —— 原先此处自己写
        // `if kv_bytes_elem == 1 {…} else { dims.dtype }`,与门各说各话)
        let kv_dt = owl_models::kernel::kv_pool_dtype(plan.kv, dims.dtype);
        let kv_bytes_elem = kv_dt.size_bytes();
        // 未接臂的格式**响亮拒**(e5m2 暂无核臂;不许静默按 e4m3 跑)
        for (tag, q) in [("kv", plan.kv), ("draft_kv", plan.draft_kv)] {
            if q == owl_models::env::KvQuant::Fp8E5M2 {
                return Err(owl_iface::contract::ModelError::Msg(format!(
                    "{tag} = fp8-e5m2:本仓尚无 e5m2 核臂(只有 e4m3);请改 [store.kv] kv_dtype = \"fp8\" 或等臂接入"
                )));
            }
        }
        let dflash = plan.spec_mode == crate::spec_runtime::SpecMode::DFlash2;
        let gdn_slots = plan.gdn_slots;
        let snap_device_slots = plan.snap_device_slots;
        let n_full = layer_types.iter().filter(|&&f| f).count();
        let n_gdn = layer_types.len() - n_full;
        let kv_plan = KvLayerPlan::from_spec(layer_types, layer_windows);

        // 页宽策略只推导一次（固定项的 spec/replay 缓冲与后面的池几何共用）
        let pol = kv_paged_policy(dims.dtype);
        let paged = pol.is_some();
        owl_shared::log_info!(
            "boot",
            "StatePool::alloc 进入(n_full={n_full} kv_dtype={kv_dt:?})"
        );

        // B6.5 显存硬预算治理(2026-10-10):池容量 =
        // min(手工上限, (target×total − live − reserve)/每 token 字节)。
        // target 默认 0.97;reserve 默认 1024MB(盖 CUDA ctx ~430MB + 逐 turn 瞬态 +
        // async 池惰性保留;实测 300MB 在连续 turn 下瞬态 OOM)
        // + 捕获瞬态 + 非追踪惰性保留。OWL_VRAM_TARGET/OWL_VRAM_RESERVE_MB
        // 可调;TOTAL 未落账(=0)或 OWL_VRAM_TARGET=0 → 治理禁用。
        // 口径与项来源见 [`PoolTokenTerms`] / [`PoolFixedTerms`](store 唯一产地)。
        // 实测对账(spec-dflash 生产档,2026-10-17):per_tok = 32768(主池 fp8)
        // + 20480(草稿池 bf16) = **53248B**;fixed_after 里图项实测 **261MiB**、
        // 非追踪实测 = 进程占用 20096MiB − 引擎账 19552MiB = **544MiB**(> reserve 512MB,
        // 即 reserve 量级正确但零余量 ⇒ 见 graph_fleet 的对账行)。
        let mtp_mode = plan.spec_mode == crate::spec_runtime::SpecMode::Mtp;
        let page_for_draft = pol.map(|p| p.page).unwrap_or(32);
        let mut per_tok = per_tok_terms(
            &dims,
            n_full,
            kv_bytes_elem,
            // **DFlash2 草稿池不再按 token 线性**(2026-10-22 ring):
            // 草稿 config 是 sliding_window=2048;池只留窗口+自块,固定项进
            // `PoolFixedTerms.draft_ring`(见下)。MTP 链线性时才进 per_tok;
            // T5 ring 时改走固定项 `mtp_ring_bytes`。
            None,
            plan.draft_geom,
            (mtp_mode && plan.mtp_ring.is_none()).then(|| plan.draft_kv.size_bytes()),
        );
        if kv_dt == owl_iface::contract::Dtype::I8 {
            // Kscale `[nb,page,hkv,8]` 每 token 每层 32·hkv B;Vscale
            // `[nb,page,hkv]` 每 token 4·hkv B。
            per_tok.main_kv += n_full
                * (dims.hkv * 8 * std::mem::size_of::<u16>()
                    + dims.hkv * 32 * std::mem::size_of::<u16>() / 32);
        }
        // 治理器之后的固定分配(GDN 格/快照 f32 同式;图 slab + warmup + 草稿 ring)
        let gdn_slot_elems =
            dims.nk * dims.hk * 3 + dims.nv * dims.hv * 3 + dims.nv * dims.hk * dims.hv;
        let dflash_ring = if dflash {
            let geom = plan
                .draft_geom
                .map(|(l, h, d)| DraftPoolGeom::from_geom(l, h, d))
                .unwrap_or(DRAFT_POOL);
            // 每会话一份 ring（并发档 = max_batch 份）。
            owl_models::layers::dflash2::draft_ring_slots_for(
                page_for_draft,
                plan.draft_ring_reserve,
            ) * geom.per_tok_bytes(plan.draft_kv.size_bytes())
                * plan.pool_sessions.max(1)
        } else {
            0
        };
        let mtp_ring_bytes = plan
            .mtp_ring
            .map(|r| {
                r.capacity_pages()
                    * dims.hkv
                    * dims.hd
                    * page_for_draft
                    * plan.draft_kv.size_bytes()
            })
            .unwrap_or(0);
        let draft_ring = dflash_ring + mtp_ring_bytes;
        let fixed_after = fixed_terms(
            n_gdn,
            gdn_slots,
            gdn_slot_elems,
            snap_device_slots,
            draft_ring,
            paged && plan.spec_mode != crate::spec_runtime::SpecMode::Off,
            paged && plan.query_replay,
        );
        let pool_cap = pool_cap(plan, &per_tok, &fixed_after)?;
        // ── 池容量:**手写值** 或 **自动 = 本档 ctx**(2026-10-21)──
        //
        // 自动档把"池多大"从配置里拿掉:池只为 `max_context_length` 分配(页对齐),
        // 显存治理器的 `cap` 只做两件事 —— ① 兜底:`max_context_length` 超预算即拒启;
        // ② 报告:`ctx_max = cap − 1 页`(Strict 准入 = 整 ctx 常驻)。
        // **对齐余量 = 真页宽**（F-25）：paged 档取布局策略的 page；legacy
        // 档无页概念 ⇒ 0（别拿 32 冒充，也别拿 seq_tokens 当页宽——后者会把
        // 上限算成 cap − ctx，等于要求两倍显存）。
        let page_align = pol.as_ref().map_or(0, |p| p.page);
        let ctx_max = pool_cap.map(|c| c.saturating_sub(page_align));
        // **可服务上限**（报告/告警用）= 预算 cap − **prefill 瞬态** − 1 页。
        // 旧实现只报 `cap − 页` ⇒ 报数比实际能起的大一个瞬态（实测：报
        // 「最大 ctx ≈ 118770」，而 chunk=2048 时 65536 直接被
        // `auto_pool_tokens` 拒启，真实上限 37763）。两套口径并列显示，
        // 规划时以 `servable` 为准。
        let transient_tok_rep = ((plan.prefill_transient_mb.max(1) << 20)
            as usize)
            .saturating_div(per_tok.total().max(1))
            .max(1);
        let ctx_servable = ctx_max.map(|c| c.saturating_sub(transient_tok_rep));
        let pool_tokens = if plan.pool_auto {
            match ctx_max {
                Some(m) => {
                    let (pool, over) = auto_pool_tokens(
                        plan.seq_tokens,
                        plan.pool_sessions,
                        m,
                        per_tok.total(),
                        plan.prefill_transient_mb,
                        plan.pool_overcommit,
                    )
                    .map_err(ModelError::Msg)?;
                    let transient_mb = plan.prefill_transient_mb.max(1);
                    if over {
                        // **超卖档(锁①,2026-10-27 修)**:`[kvmem].pool_overcommit` 开的语义就是
                        // "池 < 上下文" —— 多出的链块靠选择层下沉 host/disk。
                        owl_shared::log_info!(
                            "pool",
                            "**超卖档**:max_context_length={} > ctx_max={} ⇒ 设备池 = cap − 瞬态余量({} MiB) = {} tok(超卖 {:.2}×);\
                             其余链块靠选择层下沉 host/disk",
                            plan.seq_tokens,
                            m,
                            transient_mb,
                            pool,
                            plan.seq_tokens as f64 / pool as f64
                        );
                    } else if plan.pool_sessions > 1 {
                        let transient_tok =
                            (((transient_mb as usize) << 20) / per_tok.total().max(1)).max(1);
                        owl_shared::log_info!(
                            "pool",
                            "**并发自动池**:max_context_length={} × {} = {} tok，\
                             cap={} − 瞬态 {} MiB({} tok) ⇒ 池 {} tok(占预算 {:.0}%)",
                            plan.seq_tokens,
                            plan.pool_sessions,
                            plan.seq_tokens.saturating_mul(plan.pool_sessions),
                            m,
                            transient_mb,
                            transient_tok,
                            pool,
                            100.0 * pool as f64 / m.max(1) as f64
                        );
                    }
                    pool
                }
                None => plan.seq_tokens.saturating_mul(plan.pool_sessions.max(1)),
            }
        } else {
            match pool_cap {
                Some(cap) => plan.pool_tokens.min(cap),
                None => plan.pool_tokens,
            }
        };

        // ── **[ctx-max] 报告**(用户令:最大支持多少要直接显示)──
        //
        // 口径:`cap` = 预算允许的**池 token 数**(治理禁用时 None);
        // `ctx_max` = 可服务的最长「prompt+生成」(Strict 准入 ⇒ 整 ctx 常驻,
        // 扣 1 页对齐余量);`pool` = 本档实际分配的池。
        match (pool_cap, ctx_servable) {
            (Some(cap), Some(m)) => {
                let pool_mib = pool_tokens as u64 * per_tok.total() as u64 / (1 << 20);
                let pct = 100.0 * plan.seq_tokens as f64 / m.max(1) as f64;
                eprintln!(
                    "[ctx-max] per_tok={}B(主池 {} + 草稿 {} + MTP 链 {}) ⇒ 预算 cap={} tok \
                     − 瞬态 {} MiB({} tok) ⇒ **本档可服务 ctx ≈ {} tok**(不含瞬态的纯预算上限 {});\
                     当前 max_context_length={}(占 {:.0}%)⇒ 池 {} tok / {} MiB{}",
                    per_tok.total(),
                    per_tok.main_kv,
                    per_tok.draft_pool,
                    per_tok.mtp_chain,
                    cap,
                    plan.prefill_transient_mb.max(1),
                    transient_tok_rep,
                    m,
                    ctx_max.unwrap_or(cap),
                    plan.seq_tokens,
                    pct,
                    pool_tokens,
                    pool_mib,
                    if plan.pool_auto { "(自动)" } else { "(手写)" }
                );
                if plan.seq_tokens + page_align > m {
                    eprintln!(
                        "[ctx-max] ⚠️ max_context_length 已到算式上限(剩 {} tok;再大要降 per_tok / 降 prefill_chunk(瞬态随之变小) 或加卡)",
                        m.saturating_sub(plan.seq_tokens)
                    );
                }
            }
            _ => eprintln!(
                "[ctx-max] 显存治理禁用(vram_budget=0 或 total 未知)⇒ 池按 max_context_length={} tok 分配(自动档无上限校验)",
                plan.seq_tokens
            ),
        }
        // 单会话容量(页数)= 旧实现的池下限;`pool_overcommit` 关时仍按它钉住
        let seq_blocks = seq_tokens.div_ceil(pol.as_ref().map_or(1, |p| p.page).max(1));
        let (page, x, nb) = match &pol {
            Some(p) => (p.page, p.x, seq_tokens.div_ceil(p.page)),
            None => (seq_tokens, 1usize, 1usize),
        };
        // E2b 块池容量:pool_tokens 向上取整到页。
        //
        // **锁①(2026-10-19)**:原实现是无条件 `.max(nb)` —— 池被钉在
        // **单会话全量上下文**上,所以选择层只省访问面、不省显存。现在按
        // `plan.pool_overcommit` 二选一:
        // - 关(缺省)= 旧行为(`max`),高显存档与现状逐位不变;
        // - 开 = **允许池小于上下文** → 多出的链块必须靠选择层的下沉
        //   (占位符)挤到宿主;容量不足时 store 会 `Exhausted` 响亮拒
        //   (不静默落空槽)。
        // 两侧都保证不低于"本档必须常住的那部分":开档时靠 boot 的
        // "工作集装得下" 硬校验(见 engine 侧 `kvmem_boot_checks`)。
        let nb = if paged {
            pool_tokens.div_ceil(page)
        } else {
            nb
        };
        let nb = if plan.pool_overcommit {
            nb
        } else {
            nb.max(seq_blocks)
        };
        // **非超卖档的硬门**(2026-10-20):池必须装得下整条上下文。cap 是预算
        // 上限;若 cap < seq_tokens,说明本档在治理器预算下不可行 —— 不允许
        // 再靠 `nb.max(seq_blocks)` 静默超预算(旧行为:日志说 cap 小,实际池
        // 仍按 seq_tokens 分配)。显式拒,给出降 context / 开 overcommit 的出路。
        if let Some(cap) = pool_cap {
            let effective = nb.saturating_mul(page);
            if !plan.pool_overcommit && effective > cap.saturating_add(page.saturating_sub(1)) {
                return Err(ModelError::Msg(format!(
                    "非超卖档池预算不足:seq_tokens={seq_tokens}(effective={effective} tok) > \
                     治理器 cap={cap} tok;本档装不下整条上下文。\
                     修法:降 [runtime].max_context_length / 减少 fixed/激活,或显式开 [kvmem] 超卖。"
                )));
            }
        }
        let nb_kv = nb;
        // P2b: SWA 池只留「窗口 + 一个 prefill chunk + 一页余量」。
        // 环内同时写整个 chunk、再逐 query 读窗口；容量不足时 chunk 的
        // 后续写入会在核读之前覆盖 chunk 开头的窗口（P2b 早期边界的教训）。
        // 多会话需要逐会话环基址，当前显式拒绝，不做静默共享。
        let swa_window = layer_windows
            .iter()
            .copied()
            .filter(|w| *w > 0)
            .max()
            .unwrap_or(0);
        let swa_pages = if kv_plan.n_swa > 0 {
            if plan.pool_sessions > 1 {
                return Err(ModelError::Msg(format!(
                    "Spark SWA 环当前只支持单会话(pool_sessions={};请把 max_concurrency 设为 1)",
                    plan.pool_sessions
                )));
            }
            let page = pol.as_ref().map_or(1, |p| p.page);
            let cells = swa_window
                .saturating_add(prefill_chunk.max(1))
                // 尾块可并到 `chunk + PREFILL_TAIL_MERGE`；环必须同时容纳
                // 「本 chunk 已写」与「chunk 开头 query 的窗口」。
                .saturating_add(crate::engine::PREFILL_TAIL_MERGE)
                .saturating_add(page);
            cells.div_ceil(page).max(1).min(nb)
        } else {
            0
        };

        // FI 面启用 = 能力条件(paged + f16 池),不是开关;与 tables 块同源
        let fi_face = plan.fi_quant.is_some();
        Ok(Self {
            plan,
            geom: PoolGeom {
                dims,
                page,
                nb,
                nb_kv,
                paged,
                gdn_slots,
                fi_face,
                kv_dtype: kv_dt,
                x,
            },
            kv_dt,
            kv_bytes_elem,
            n_full,
            n_gdn,
            kv_plan,
            swa_pages,
            seq_tokens,
            snap_device_slots,
            prefill_chunk,
        })
    }
}

// **显存治理**:池 token 上限(None = 治理禁用)。
//
// 口径(2026-10-22 起):`base = min(free, free − total×(1−target))`
// (驱动实测 free;target 只作上限),`cap = (base − reserve − fixed_after)/per_tok`。
// 旧式用引擎账 `live` 近似,漏掉 CUDA ctx / FI ws / allocator 惰性 reserved
// (实测差 ~2-3 GiB)⇒ cap 虚高;`live` 仍打印但仅作参考。

/// **显存治理**：池 token 上限（None = 治理禁用；纯算式在 store）。
///
/// 本函数只负责收集本 rank 的 boot 事实并打印 `[vram-gov]` 取证行;
/// `base/fixed_after/cap` 的口径与计算唯一产地 =
/// [`owl_store::pool_cap_tokens`]。
fn pool_cap(
    plan: &PoolPlan,
    per_tok: &PoolTokenTerms,
    fixed_after: &PoolFixedTerms,
) -> Result<Option<usize>> {
    let vram_reserve = plan.vram_activation_reserve << 20;
    let vram_total = plan.vram.total;
    // ★ **按卡账**(2026-10-24):本 rank 的 total/free/live 全部来自
    // `PoolPlan.vram`(设备 account 快照),不再有进程级 LIVE 摊分。
    let live_per_card = plan.live_baseline_per_card.unwrap_or(plan.vram.live);
    let Some(cap) = owl_store::pool_cap_tokens(owl_store::PoolCapInputs {
        card_total_bytes: vram_total,
        card_free_bytes: plan.vram.free,
        live_baseline_bytes: live_per_card,
        vram_budget: plan.vram_budget,
        reserve_bytes: vram_reserve,
        fixed_after_bytes: fixed_after.total(),
        per_token_bytes: per_tok.total(),
    })?
    else {
        return Ok(None);
    };
    // **A1 取证**(2026-10-19):治理器是"池能多大"的唯一产地;这条打出
    // 它的输入与产出(含主干 `PoolFixedTerms`/`PoolTokenTerms` 的分解),免得再靠猜。
    // 用 `eprintln!`(取证行惯例):`log_*` 在无 `log` feature 的构建里被编译剔除,
    // 而本行必须在探针/测试里可见。
    eprintln!(
            "[vram-gov] total={:.2}G free={:.2}G target={:.0}% reserve={}M fixed_after={:.2}G[{}](+scratch 未计: attn_v2/xqa/fi 表/bt) live={:.2}G(引擎账;仅参考;ranks={}) per_tok={}B[{}] ⇒ budget={:.2}G cap={} tok(manual={})",
            vram_total as f64 / 1073741824.0,
            plan.vram.free as f64 / 1073741824.0,
            plan.vram_budget * 100.0,
            vram_reserve >> 20,
            fixed_after.total() as f64 / 1073741824.0,
            fixed_after.explain(),
            cap.live_baseline_bytes as f64 / 1073741824.0,
            plan.tp_ranks.max(1),
            per_tok.total(),
            per_tok.explain(),
            cap.budget_bytes as f64 / 1073741824.0,
            cap.cap_tokens,
            plan.pool_tokens,
        );
    Ok(Some(cap.cap_tokens))
}

impl KvBank {
    /// 主 KV 池 + 页表 + attention scratch + 表槽。
    ///
    /// 四段各自成函数(S5b):每段 = 一类资源 + 它的分配判据,不再一竿到底。
    async fn alloc<D: DeviceClient>(face: &mut D, ctx: &AllocCtx<'_>) -> Result<Self> {
        let layer_pages: Vec<usize> = ctx
            .kv_plan
            .kinds
            .iter()
            .map(|kind| {
                if *kind == KvPoolKind::Swa {
                    ctx.swa_pages.max(1)
                } else {
                    ctx.geom.nb_kv
                }
            })
            .collect();
        let kvs = Self::alloc_pages(face, ctx, &layer_pages).await?;
        let (bt, bt_swa, bt_view, gdn_tables, fi_tables, htod_slab) =
            Self::alloc_tables(face, ctx).await?;
        let (attn_v2, verify_attn_v2, batch_attn_v2, batch_verify_attn_v2, bt_batch) =
            Self::alloc_scratch(face, ctx).await?;
        let prefill_split = Self::alloc_prefill_split(face, ctx).await?;
        let (xqa, xqa_decline) = Self::alloc_xqa(face, ctx).await?;
        Ok(KvBank {
            pending_gdn_write: std::sync::Mutex::new(None),
            kvs,
            kv_plan: ctx.kv_plan.clone(),
            bt,
            bt_swa,
            swa_pages: ctx.swa_pages,
            layer_pages,
            bt_view,
            bt_batch,
            attn_v2,
            verify_attn_v2,
            batch_attn_v2,
            batch_verify_attn_v2,
            prefill_split,
            xqa,
            xqa_decline,
            gdn_tables,
            fi_tables,
            htod_slab,
        })
    }

    /// 主 KV 池(每 full-attention 层一对 K/V;fp8 档 = U32 字节承载)。
    async fn alloc_pages<D: DeviceClient>(
        face: &mut D,
        ctx: &AllocCtx<'_>,
        layer_pages: &[usize],
    ) -> Result<Vec<KvBlocks>> {
        let dims = ctx.geom.dims;
        let page = ctx.geom.page;
        let n_full = ctx.n_full;
        let kv_dt = ctx.kv_dt;
        let kv_bytes_elem = ctx.kv_bytes_elem;
        let is_int8 = ctx.geom.is_int8();
        let mut kvs: Vec<KvBlocks> = Vec::new();
        for l in 0..n_full {
            let nb_kv = layer_pages.get(l).copied().unwrap_or(ctx.geom.nb_kv);
            // B6.2:fp8 池 = U32 字节承载 1B/elem(元素数不变,块大小减半);
            // 读核 *_fp8 变体读入即转 half,写核 K0 转换写
            // 存储账:fp8 ⇒ U32 扁平字节账(字节数 = 元素数 ×1B,字数 = /4);
            // f16/bf16 ⇒ 元素账(2B/dims.dtype)。**由 KvQuant::size_bytes 单一决定**。
            let kv_elems = nb_kv * dims.hkv * dims.hd * page;
            let (k_elems, k_dt) = if kv_bytes_elem == 1 {
                (kv_elems / 4, Dtype::U32)
            } else {
                (kv_elems, kv_dt)
            };
            let (v_elems, v_dt) = (k_elems, k_dt);
            let k_cache = zero_block_dt(face, k_elems, k_dt, &format!("kv.k.{l}")).await?;
            let v_cache = zero_block_dt(face, v_elems, v_dt, &format!("kv.v.{l}")).await?;
            let int8 = if is_int8 {
                // Kscale/Vscale 均每 token/头。
                let ks = nb_kv * page * dims.hkv * 8;
                let vs = nb_kv * page * dims.hkv;
                Some(KvInt8Blocks {
                    k_scale: zero_block_dt(face, ks, Dtype::F16, &format!("kv.ks.{l}")).await?,
                    v_scale: zero_block_dt(face, vs, Dtype::F16, &format!("kv.vs.{l}")).await?,
                })
            } else {
                None
            };
            kvs.push(KvBlocks {
                k_cache,
                v_cache,
                int8,
            });
        }
        Ok(kvs)
    }

    /// 块表 + 两张表槽(bt / bt_view / gdn_tables / fi_tables)。
    ///
    /// 共同约束:**持久块 ⇒ 地址恒定**(图会把指针烘进去)。
    async fn alloc_tables<D: DeviceClient>(
        face: &mut D,
        ctx: &AllocCtx<'_>,
    ) -> Result<(
        Bytes,
        Option<Bytes>,
        Option<Bytes>,
        Option<GdnTableBlocks>,
        Option<FiTableBlocks>,
        Option<HtodSlabBlocks>,
    )> {
        let plan = ctx.plan;
        let nb = ctx.geom.nb;
        let paged = ctx.geom.paged;
        let n_gdn = ctx.n_gdn;
        let seq_tokens = ctx.seq_tokens;
        // 影子池已删(统一契约 P3:kNHD 单池,FI 直读主池叶子)
        // 块表持久块(E2b):内容 = 活跃会话块链,turn 切换/增长时重写
        // (write_bt;图烘焙 bt 指针,指针稳定图不重捕);legacy = 哑表
        let bt = if paged {
            eval_ops(TensorOps::zeros(Dtype::F32, vec![1, nb]).step(), face).await?
        } else {
            eval_ops(TensorOps::zeros(Dtype::F32, vec![1]).step(), face).await?
        };
        // SWA 页表 = 全链长度、值为 `i % swa_pages`；写入时由 write_bt 填逻辑环。
        let bt_swa = if paged && ctx.kv_plan.n_swa > 0 {
            Some(eval_ops(TensorOps::zeros(Dtype::F32, vec![1, nb]).step(), face).await?)
        } else {
            None
        };
        // **B-2 选择层视图块表槽**:与 bt 同族(持久块 ⇒ 将来图输入槽/烘焙
        // 指针稳定);内容由召回点每步重写(§8.11)
        let bt_view = if paged && plan.select_view {
            Some(eval_ops(TensorOps::zeros(Dtype::F32, vec![1, nb]).step(), face).await?)
        } else {
            None
        };
        // GDN 序列表持久槽(P-6b):有 GDN 层就建(尺寸 ~KB 级)
        let gdn_tables = if n_gdn > 0 {
            let nt_cap = seq_tokens.div_ceil(owl_models::kernel::GDN_BT).max(1);
            let bytes = owl_models::kernel::gdn_table_bytes(nt_cap);
            Some(GdnTableBlocks {
                table: [
                    face.alloc(Dtype::F32, bytes.div_ceil(4), "gdn.table.a").await?,
                    face.alloc(Dtype::F32, bytes.div_ceil(4), "gdn.table.b").await?,
                ],
                nt_cap,
            })
        } else {
            None
        };
        // FI 表件持久槽(P-3):与 bt 同族(paged + FI 档一次分配,内容每 chunk 重写)
        let fi_face = plan.fi_quant.is_some();
        let fi_tables = if paged && fi_face {
            // **SWA 环页表位型块**(仅在滑窗层在场时建):`indices[i] = i % swa_pages`,
            // 与 `write_bt` 里 `bt_swa` 的填充**同一公式**(见 [`KvBank::write_bt`])。
            // 内容与运行期无关 ⇒ boot 一次写死;图/探针都可按地址烘。
            let ring = if ctx.kv_plan.n_swa > 0 {
                let swa_pages = ctx.swa_pages.max(1);
                let bytes: Vec<u8> = (0..nb)
                    .flat_map(|i| ((i % swa_pages) as u32).to_le_bytes())
                    .collect();
                Some(
                    eval_ops(
                        TensorOps::from_host(Dtype::U32, vec![nb], &bytes).step(),
                        face,
                    )
                    .await?,
                )
            } else {
                None
            };
            Some(FiTableBlocks {
                q_cu: [
                    face.alloc(Dtype::F32, 2, "fi.q_cu.a").await?,
                    face.alloc(Dtype::F32, 2, "fi.q_cu.b").await?,
                ],
                indices: [
                    face.alloc(Dtype::F32, nb, "fi.indices.a").await?,
                    face.alloc(Dtype::F32, nb, "fi.indices.b").await?,
                ],
                indptr: [
                    face.alloc(Dtype::F32, 2, "fi.indptr.a").await?,
                    face.alloc(Dtype::F32, 2, "fi.indptr.b").await?,
                ],
                last_len: [
                    face.alloc(Dtype::F32, 1, "fi.last_len.a").await?,
                    face.alloc(Dtype::F32, 1, "fi.last_len.b").await?,
                ],
                ring,
                nb_cap: nb,
            })
        } else {
            None
        };
        // **每 chunk 小表 Htod 场地**（PP 段间流水，2026-12-16）：两块 A/B，
        // 容量 = 一个 chunk 内全部小表（输入束 pack + QSA 步表 11 张 + 标量）的上界。
        let htod_cap = htod_slab_cap(ctx);
        let htod_slab = Some(HtodSlabBlocks {
            slab: [
                face.alloc(Dtype::U32, htod_cap.div_ceil(4), "htod.slab.a")
                    .await?,
                face.alloc(Dtype::U32, htod_cap.div_ceil(4), "htod.slab.b")
                    .await?,
            ],
            cap: htod_cap,
        });
        Ok((bt, bt_swa, bt_view, gdn_tables, fi_tables, htod_slab))
    }

    /// attention scratch 五件(decode / verify / 合批 v2 / 批 verify + 合批块表)。
    async fn alloc_scratch<D: DeviceClient>(
        face: &mut D,
        ctx: &AllocCtx<'_>,
    ) -> Result<(
        Option<owl_models::module::AttnV2Scratch>,
        Option<owl_models::module::AttnV2Scratch>,
        Option<owl_models::module::AttnV2Scratch>,
        Option<owl_models::module::AttnV2Scratch>,
        Option<Bytes>,
    )> {
        let plan = ctx.plan;
        let dims = ctx.geom.dims;
        let page = ctx.geom.page;
        let nb = ctx.geom.nb;
        let paged = ctx.geom.paged;
        // v2 分页 attention scratch 三档(decode/verify/合批):同构,只差伪序列数
        // —— 分配判据归 `KvBank::alloc_attn_v2`(单源,含 PARTITION 常量)。
        let nparts = (nb * page).div_ceil(V2_PARTITION_TOKENS);
        let max_batch = plan.max_batch.max(1);
        let attn_v2 = if paged {
            Some(Self::alloc_attn_v2(face, dims, nparts, 1, "attn2", dims.dtype, dims.hd).await?)
        } else {
            None
        };
        // INT8 verify 复用 decode 的页偶数分片（nparts=256）与 f32 partial，
        // 让 verify 与 no-spec decode 走同一数值/分片路径；普通 FP8 仍走 f16 v2。
        let (vparts, vdt, vstride) = if plan.kv == owl_models::env::KvQuant::Int8 {
            // 生产 verify 固定复用 decode 的 256 片（不是池上界）；
            // 即便 262k 池也只需 256 槽，省 ~50% verify scratch。
            (256, Dtype::F32, dims.hd + 2)
        } else {
            (nparts, dims.dtype, dims.hd)
        };
        let verify_attn_v2 = if paged && plan.spec_depth > 0 {
            Some(
                Self::alloc_attn_v2(
                    face,
                    dims,
                    vparts,
                    plan.spec_depth + 1,
                    "vattn2",
                    vdt,
                    vstride,
                )
                .await?,
            )
        } else {
            None
        };
        let batch_attn_v2 = if paged && max_batch > 1 {
            Some(
                Self::alloc_attn_v2(face, dims, nparts, max_batch, "battn2", dims.dtype, dims.hd)
                    .await?,
            )
        } else {
            None
        };
        // 多路 spec verify：每 turn depth+1 行，最多 max_batch 份伪序列
        // （按**最宽**图分配；各宽图共用同一 scratch，行数更小自然装得下）。
        let batch_verify_attn_v2 =
            if M2_BATCH_VERIFY && paged && max_batch > 1 && plan.spec_depth > 0 {
                Some(
                    Self::alloc_attn_v2(
                        face,
                        dims,
                        vparts,
                        max_batch * (plan.spec_depth + 1),
                        "bvattn2",
                        vdt,
                        vstride,
                    )
                    .await?,
                )
            } else {
                None
            };
        // 批页表块([max_batch, nb] f32;内容 = 各会话链,每步重写)
        let bt_batch = if paged && max_batch > 1 {
            Some(
                eval_ops(
                    TensorOps::zeros(Dtype::F32, vec![max_batch, nb]).step(),
                    face,
                )
                .await?,
            )
        } else {
            None
        };

        Ok((
            attn_v2,
            verify_attn_v2,
            batch_attn_v2,
            batch_verify_attn_v2,
            bt_batch,
        ))
    }

    /// **prefill split-KV scratch**：INT8 档固定 8 片 × 1024 行 × Hq × (D+2)。
    /// 每层注意力串行复用同一块；不参与图捕获（eager 专用）。
    async fn alloc_prefill_split<D: DeviceClient>(
        face: &mut D,
        ctx: &AllocCtx<'_>,
    ) -> Result<Option<owl_models::module::PrefillSplitScratch>> {
        if !ctx.geom.is_int8() {
            return Ok(None);
        }
        const NPARTS: usize = 4;
        const MAX_T: usize = 2048;
        let dims = ctx.geom.dims;
        let n = NPARTS * MAX_T * dims.hq * (dims.hd + 2);
        let b = zero_block_dt(face, n, Dtype::F32, "prefill.split").await?;
        Ok(Some(owl_models::module::PrefillSplitScratch {
            partial: block_leaf_dt(&b.0, vec![n], Dtype::F32),
            nparts: NPARTS,
            max_t: MAX_T,
        }))
    }

    /// XQA 资源面(常量页表/掩码/semaphores/scratch;verify 与裸 decode 共用)。
    async fn alloc_xqa<D: DeviceClient>(
        face: &mut D,
        ctx: &AllocCtx<'_>,
    ) -> Result<(Option<owl_models::module::XqaVerifyCtx>, Option<String>)> {
        let plan = ctx.plan;
        let dims = ctx.geom.dims;
        let page = ctx.geom.page;
        let nb = ctx.geom.nb;
        let paged = ctx.geom.paged;
        // XQA 资源面(2026-10-13 D3 + ②;kNHD fp8 池 + grp6 + hd256 + page32)
        // **verify 与裸 decode 共用同一份**:恒定件(页表/掩码/semaphores/
        // scratch)两图都能用,只有 `seq_lens`/`semaphores` 需按图各挂一个
        // 输入槽(verify 图 vs decode 图各自的 `xqa_seq`/`xqa_sem`)。
        // 掩码:q=1 时只读 index 0,而 index 0 = `(1<<1)-1 = 1` —— 恰好是
        // decode 需要的"bit0 允许自身",**两形状共用同一张量**。
        // XQA 的 SM 数:**取设备真值**(2026-10-17 审查:原硬编码 84 = sm86 双卡,
        // 3080 档 = 68 ⇒ 启发式偏大)。查询不可用 = 回退常量 + 响亮告警(不静默)。
        let xqa_sm_count = match face.sm_count().await {
            Ok(v) => v,
            Err(e) => {
                owl_shared::log_warn!(
                    "boot",
                    "设备 SM 数查询不可用({e})⇒ XQA 取回退常量 {XQA_SM_COUNT_FALLBACK}(切分粒度可能偏大)"
                );
                XQA_SM_COUNT_FALLBACK
            }
        };
        // **XQA 能力契约**(S6h):几何前提集中成表。
        // 2026-12-03 收口：旧实现只 WARN“该面关闭” ⇒ 运行期 `ctx.xqa = None`
        // **静默回落 v2**,而 boot 摘要照旧打印请求值(`decode=xqa`)——于是
        // “我们 A/B 过 XQA”成为假事实(Spark 案踩实)。现在把**拒因带回池**,
        // 由 `boot_arm_check`(engine.rs）升级成**响亮拒启**。
        let xqa_want = plan.xqa_verify || plan.xqa_decode;
        let decline: Option<String> = if !xqa_want {
            None
        } else if !paged {
            Some("本档非分页池 —— XQA 只服务分页形态".to_string())
        } else if let Err(why) = xqa_caps(&dims, page, plan.kv) {
            Some(why)
        } else {
            None
        };
        if let Some(why) = decline.as_deref() {
            owl_shared::log_warn!(
                "boot",
                "XQA 面不可用(本档请求了 XQA,但 {why})—— 该臂无法成立,启动将被拒"
            );
        }
        let xqa = if decline.is_none() {
            let nb_i = nb;
            // 常量页表:单会话恒等链(0..nb)以 **i32 位型走私**进 f32 账叶
            let pt: Vec<f32> = (0..nb_i).map(|i| f32::from_bits(i as u32)).collect();
            let ptb = face.alloc(Dtype::F32, nb_i, "xqa.pt").await?;
            face.write_block_f32(&ptb, 0, &pt).await?;
            // 常量掩码:行 i = 块内第 i 个 token,bit k = 允许看第 k 个 key,
            // 因果 = (1<<(i+1))-1(含自身);q=1 只读 index 0(= 1)
            let seqs = (plan.spec_depth + 1).max(1);
            let mask: Vec<f32> = (0..seqs)
                .map(|i| f32::from_bits((1u32 << (i + 1)) - 1))
                .collect();
            let mkb = face.alloc(Dtype::F32, seqs, "xqa.mask").await?;
            face.write_block_f32(&mkb, 0, &mask).await?;
            // semaphores:u32[round_up(hkv·batch,2)+2+hkv·batch+2](batch=1);
            // **每次发射前必须清零**(KV-split 归约计数)
            let sem_n = dims.hkv.div_ceil(2) * 2 + 2 + dims.hkv + 2;
            let sem = zero_block_dt(face, sem_n, Dtype::F32, "xqa.sem").await?;
            // scratch:持久工作区(参考实现 256MiB)
            // 工作区定档 **32MiB**(2026-10-13 定谳):本形状(batch=1、hkv=4、
            // hd256、q=8、ctx≤16k)的 KV-split 归约 partial 只有 ~0.7MB,32MiB
            // 有 40× 余量;参考实现给 256MiB 是因为它不知道形状。
            // ⚠️ 挂账(未结):≥128MiB 时 **e2e 门那套引擎实例**会报
            // `pump: DeadBlock`(server 路径 256MiB 正常)—— 疑与大额 alloc 撞
            // 引擎的显存治理/捕获 slab(门设 capture_slab_mb=160)。32MiB 下
            // 恒等门绿,故先按需定档;治理交互另案。
            const XQA_SCRATCH_MB: usize = 32;
            let scr_mb = XQA_SCRATCH_MB;
            let scr = zero_block_dt(face, (scr_mb << 20) / 2, Dtype::F16, "xqa.scratch").await?;
            Some(owl_models::module::XqaVerifyCtx {
                // ⚠️ 四件套 = **图输入槽**(每步写 f32 数值;核按 u32 读同一
                // 4 字节 = 位型走私)。故叶子注解与输入槽同 dtype = F32
                // (2026-10-15 事实面审计:声明也必须写 F32,见 ops/xqa.rs 头注)
                page_table: block_leaf(&ptb, vec![nb_i]),
                seq_lens: block_leaf(&ptb, vec![1]), // 占位:图装配时换成输入槽
                mask: block_leaf(&mkb, vec![seqs]),
                // 契约 `XQA_PARAMS` 的 semaphores 是 **r2**(与图路输入槽
                // `xqa_sem` = InputSlot::f32 → [1, n] 同口径);此处旧声明 r1 是
                // 遗留 —— eager 路会因此被准入门拒(2026-10-15 B6 用例暴露)。
                semaphores: block_leaf(&sem.0, vec![1, sem_n]),
                scratch: block_leaf_dt(&scr.0, vec![(scr_mb << 20) / 2], Dtype::F16),
                q_seq_len: seqs,
                max_context_length_len: nb_i * page,
                sm_count: xqa_sm_count,
            })
        } else {
            None
        };
        Ok((xqa, decline))
    }
}

impl GdnBank {
    /// GDN 格状态 + 前缀快照池(仅非 full 层;快照池仅 paged 形态)。
    async fn alloc<D: DeviceClient>(face: &mut D, ctx: &AllocCtx<'_>) -> Result<Self> {
        let dims = ctx.geom.dims;
        let gdn_slots = ctx.geom.gdn_slots;
        let paged = ctx.geom.paged;
        let n_gdn = ctx.n_gdn;
        let snap_device_slots = ctx.snap_device_slots;
        let mut gdns: Vec<GdnBlocks> = Vec::new();
        for _ in 0..n_gdn {
            let conv_q = zero_block(face, gdn_slots * dims.nk * dims.hk * 3, "gdn.conv_q").await?;
            let conv_k = zero_block(face, gdn_slots * dims.nv * dims.hv * 3, "gdn.conv_k").await?;
            let conv_v = zero_block(face, gdn_slots * dims.nv * dims.hv * 3, "gdn.conv_v").await?;
            let rec = zero_block(
                face,
                gdn_slots * dims.nv * dims.hk * dims.hv,
                "gdn.recurrence",
            )
            .await?;
            gdns.push(GdnBlocks {
                conv_q,
                conv_k,
                conv_v,
                rec,
            });
        }
        // GDN 快照池(E2c;S2 矩阵化):每 (层,quad) 一条 `snap_device_slots × 行宽`
        // 缓冲 ⇒ 一条快照 = 一个槽(片 = 行宽)。仅 paged 形态。
        let mut snaps = GdnSnapPool {
            bufs: Vec::new(),
            keys: vec![None; snap_device_slots],
            last_use: vec![0; snap_device_slots],
            row_bytes: Vec::new(),
        };
        if paged {
            for _ in 0..n_gdn {
                for (elems, name) in [
                    (dims.nk * dims.hk * 3, "gdn.slot.conv_q"),
                    (dims.nv * dims.hv * 3, "gdn.slot.conv_k"),
                    (dims.nv * dims.hv * 3, "gdn.slot.conv_v"),
                    (dims.nv * dims.hk * dims.hv, "gdn.slot.rec"),
                ] {
                    let b = zero_block(face, elems * snap_device_slots, name).await?;
                    snaps.row_bytes.push(elems * elem_bytes(b.0.dtype));
                    snaps.bufs.push(b);
                }
            }
        }
        Ok(GdnBank {
            gdns,
            snaps,
            snap_tick: 0,
        })
    }
}

impl DraftBank {
    /// 草稿 / 投机户:各池**仅在对应 spec 模式**分配(互斥由 `SpecMode` 派生)。
    async fn alloc<D: DeviceClient>(face: &mut D, ctx: &AllocCtx<'_>) -> Result<Self> {
        use crate::spec_runtime::SpecMode;
        let plan = ctx.plan;
        let dims = ctx.geom.dims;
        let page = ctx.geom.page;
        let nb = ctx.geom.nb;
        let paged = ctx.geom.paged;
        let n_gdn = ctx.n_gdn;
        let spec = plan.spec_mode != SpecMode::Off;
        let mtp = plan.spec_mode == SpecMode::Mtp;
        let dflash = plan.spec_mode == SpecMode::DFlash2;
        // MTP 草稿链 KV(E5-M2b):独立页池(1 层,几何 = full 层同款,
        // 容量同 pool_tokens);不接前缀缓存 —— mtp KV 依赖 hidden,
        // 不可 token 哈希。仅 paged(链吃块表)。
        //
        // **fp8 承载**(2026-10-21):`[spec] draft_kv_fp8` 此前只对 DFlash2 生效,
        // MTP 池恒 F16(= 64 KiB/token,192k 时白吃 864 MiB)。现按 `plan.draft_kv`
        // 定,存储与主池同款:**U32 扁平字节账**(元素数 = 字节/4,1 B/elem)
        // ⇒ 每 token 4 KiB → 2 KiB。读核由 `draft_env.kv.quant` 同步成 e4m3。
        if plan.mtp_qsa && dims.dtype != Dtype::F16 {
            return Err(owl_iface::contract::ModelError::Msg(format!(
                "Qwen4 MTP × QSA 要求模型 dtype = F16（草稿 K/V 叶 = F16），得到 {:?}",
                dims.dtype
            )));
        }
        let mtp_elem_b = plan.draft_kv.size_bytes();
        let mtp_ring = plan.mtp_ring;
        let mtp_pages = mtp_ring.map(|r| r.capacity_pages()).unwrap_or(nb);
        let mtp_elems = mtp_pages * dims.hkv * dims.hd * page;
        let (mtp_e, mtp_dt) = if mtp_elem_b == 1 {
            (mtp_elems / 4, Dtype::U32)
        } else {
            (mtp_elems, dims.dtype)
        };
        let mtp_kvs = if mtp && paged {
            Some(KvBlocks {
                k_cache: zero_block_dt(face, mtp_e, mtp_dt, "mtp.kv.k").await?,
                v_cache: zero_block_dt(face, mtp_e, mtp_dt, "mtp.kv.v").await?,
                int8: None,
            })
        } else {
            None
        };
        // **Qwen4 MTP 的 QSA cache**（compressed + carry；1 层单序列）。
        // 几何：每页 page/4 个 group 行（compress=4），indexer dim=128。
        let mtp_qsa = if mtp && paged && plan.mtp_qsa {
            const COMPRESS: usize = 4;
            const IDX_DIM: usize = 128;
            let rows = mtp_pages * (page / COMPRESS);
            Some(MtpQsaBank {
                compressed: zero_block_dt(face, rows * IDX_DIM, Dtype::F16, "mtp.qsa.comp").await?,
                carry: zero_block_dt(face, 3 * IDX_DIM, Dtype::F16, "mtp.qsa.carry").await?,
                carry_len: zero_block_dt(face, 1, Dtype::U32, "mtp.qsa.carrylen").await?,
            })
        } else {
            None
        };
        // DFlash2 草稿池(E5-DF2):5 层 × 草稿几何(8 KV 头 × hd128;
        // z-lab 检查点家族定形),容量同 pool_tokens。仅 paged。
        // dtype = BF16(E5-DF3 同日十四;草稿路径 BF16 全程,独立于目标池
        // dims.dtype —— 同 2B/elem,几何 page/x 不变)
        // **DFlash2 ring**(2026-10-22):草稿 NC 核只读最近 2048 行(自块恒全可见),
        // 池按 max_context_length 全长分配 = 10240B/token(184k 白吃 1.8GiB)。ring 只留
        // 窗口+自块+输出预留(页对齐;预留由 `[spec] draft_ring_output_reserve` 定)。
        let ring_slots = if dflash && paged {
            owl_models::layers::dflash2::draft_ring_slots_for(page, ctx.plan.draft_ring_reserve)
        } else {
            0
        };
        let ring_nb = if ring_slots > 0 {
            ring_slots.div_ceil(page)
        } else {
            nb
        };
        // **每会话一份 ring**（并发档；DFlash2 only）。物理池 = ring_nb × rings。
        let rings = if dflash && paged {
            plan.pool_sessions.max(1)
        } else {
            0
        };
        // **草稿几何单源**（分片后的 (层数,hkv,hd)）：池分配、叶子注解、预算
        // 三处都读这一份。非 DFlash2 档没有草稿池（`dflash_kvs=None` ⇒
        // `dflash_kv_leaves` 直接 None），这里的值不参与任何寻址。
        let draft_geom = plan
            .draft_geom
            .map(|(l, h, d)| DraftPoolGeom::from_geom(l, h, d))
            .unwrap_or(DRAFT_POOL);
        let dflash_kvs = if dflash && paged {
            let geom = draft_geom;
            let dlayers = geom.layers;
            // B6 偷显存:草稿池 e4m3(OWL_DFLASH_KV_FP8;1B/elem,U32 字节承载)
            // 分配项与预算项共用 `KvQuant::size_bytes` + 几何单源 ⇒ 两处不会再漂
            let df_bytes_elem = plan.draft_kv.size_bytes();
            // **每 ring 一份独立块**：元素数只含本 ring（不再乘 rings 后切视图）。
            let per_ring_elems = geom.layer_elems(ring_nb, page);
            let (df_elems, df_dt) = if df_bytes_elem == 1 {
                (per_ring_elems / 4, Dtype::U32)
            } else {
                // 池 dtype **随草稿检查点事实**(2026-10-19):量化族 = BF16(旧行为逐字节不变);
                // 未量化族(z-lab)= F16 —— 普通路只有 F16 算子变体(`vllm_reshape_and_cache_f16`
                // 的 key_cache 就要求 F16),池按 BF16 分配会在装配门响亮拒。
                (per_ring_elems, plan.draft_dt)
            };
            let mut all = Vec::with_capacity(rings.max(1));
            for ring in 0..rings.max(1) {
                let mut ks = Vec::with_capacity(dlayers);
                for l in 0..dlayers {
                    ks.push(KvBlocks {
                        k_cache: zero_block_dt(face, df_elems, df_dt, &format!("dfk.k.{ring}.{l}"))
                            .await?,
                        v_cache: zero_block_dt(face, df_elems, df_dt, &format!("dfk.v.{ring}.{l}"))
                            .await?,
                        int8: None,
                    });
                }
                all.push(ks);
            }
            Some(all)
        } else {
            None
        };
        // MTP 链持久块表槽(E5-M5;propose 图烘焙;mtp 模式)
        let bt_mtp = if mtp && paged {
            Some(eval_ops(TensorOps::zeros(Dtype::F32, vec![1, nb]).step(), face).await?)
        } else {
            None
        };
        // spec 状态缓冲(E5-M2 槽位化 / 2026-11-27 verify-split)：
        // 槽位数 = **GDN 行容量**（`gdn_slots` = 并发上限）—— 与
        // `spec_shadow_caches()` 的 `[gdn_slots, ...]` 形状同源；verify 图直接用
        // `gdn_slot` 行号寻址。旧形态按 `max_batch` 开 N 份单行缓冲。
        let n_slots = ctx.geom.gdn_slots.max(1);
        let spec_snap = if spec && paged {
            Some(alloc_spec_snap(face, &dims, n_gdn, n_slots, "spec").await?)
        } else {
            None
        };
        let replay_snap = if plan.query_replay && paged {
            let mut bufs = Vec::new();
            for _ in 0..n_gdn {
                bufs.push(zero_block(face, dims.nk * dims.hk * 3, "gdn.replay.conv_q").await?);
                bufs.push(zero_block(face, dims.nv * dims.hv * 3, "gdn.replay.conv_k").await?);
                bufs.push(zero_block(face, dims.nv * dims.hv * 3, "gdn.replay.conv_v").await?);
                bufs.push(zero_block(face, dims.nv * dims.hk * dims.hv, "gdn.replay.rec").await?);
            }
            Some(SpecSnapBuf { bufs })
        } else {
            None
        };
        Ok(DraftBank {
            spec_snap,
            replay_snap,
            mtp_kvs,
            mtp_qsa,
            mtp_pages,
            dflash_kvs,
            bt_mtp,
            fp8: plan.draft_kv.size_bytes() == 1,
            dt: plan.draft_dt,
            ring_slots,
            rings,
            geom: draft_geom,
        })
    }

    /// DFlash2 逻辑位 → ring 槽(0 = 线性;stdio/编码/propose 三面同源)
    fn dflash_slot(&self, p: usize) -> f32 {
        if self.ring_slots == 0 {
            p as f32
        } else {
            (p % self.ring_slots) as f32
        }
    }
}

/// XQA 的 `multiProcessorCount`(**回退常量**;2026-10-17 审查收口)。
///
/// KV-split 启发式参数,**只影响切分粒度、不影响正确性**。现役取值路径 =
/// 设备真值(`DeviceClient::sm_count` → `cuDeviceGetAttribute(MULTIPROCESSOR_COUNT)`);
/// 本常量只在**查询不可用**时兜底(且回退时**响亮告警** —— 不静默:84 = sm86 双卡,
/// 在 3080(68)上会让启发式系统性偏大)。
const XQA_SM_COUNT_FALLBACK: usize = 84;

/// **XQA 几何契约**(S6h):核只对 (hd=256, page=32, grp=6, fp8 e4m3) 实例化。
///
/// 单源:装配期**一处**判定;不满足返回原因(调用方**响亮告知**,不静默关脸)。
fn xqa_caps(
    dims: &ModelDims,
    page: usize,
    kv: owl_models::env::KvQuant,
) -> std::result::Result<(), String> {
    use owl_models::env::KvQuant;
    // **穷举缺项**(2026-12-03):旧实现首个不满足就 return ⇒ 报了一个原因,
    // 人把它改对了再撞下一个(fp8 池改完才发现 GQA 组也不对)。一次说清。
    let mut miss: Vec<String> = Vec::new();
    if !matches!(kv, KvQuant::Fp8E4M3) {
        miss.push(format!("池量化 = {kv:?}(契约要求 fp8 e4m3)"));
    }
    if dims.hd != 256 {
        miss.push(format!("head_dim = {} (契约要求 256)", dims.hd));
    }
    if page != 32 {
        miss.push(format!("页宽 = {page} tok(契约要求 32)"));
    }
    let grp = dims.hq / dims.hkv.max(1);
    if grp != 6 {
        miss.push(format!(
            "GQA 组 = {grp}(契约要求 6 —— 入库的 fatbin 按 headGrp=6 编)"
        ));
    }
    if miss.is_empty() {
        Ok(())
    } else {
        Err(miss.join(" / "))
    }
}

/// 按 dtype 清零分配(KV/GDN 状态块)。**设备侧 alloc + memset**,不走
/// host 零向量 —— 曾用 `vec![0f32; n]` + to_le_bytes 逐元素造 64MB(rec
/// 单层 16M 元素),debug 循环烧掉 ~90s(F5-4 同款 debug 转换税);池
/// alloc 无零保证,必须显式 memset(F5-4 已去 fill(0),不能省)
async fn zero_block_dt<D: DeviceClient>(
    face: &mut D,
    n: usize,
    dt: Dtype,
    name: &str,
) -> Result<BlockN> {
    // 2B 激活域显式臂(BF16 曾落 else 按 4B 误解释 —— dtype 表驱动律)
    let esz = if matches!(dt, Dtype::F16 | Dtype::BF16) {
        2
    } else {
        4
    };
    let b = face.alloc(dt, n, name).await?;
    face.memset_zero(&b, n * esz).await?;
    Ok((b, n))
}

fn block_leaf_dt(b: &Bytes, shape: Vec<usize>, dt: Dtype) -> TensorOps {
    // 如实传递(2026-10-15 L3 事实面审计):原实现对非 2B 类型一律折叠成
    // `Dtype::F32`(`_ => of_block(F32)`)—— legacy "f32 基线"残留。后果:
    // fp8 KV 池块以 `Dtype::U32`(bytes/4 口径)分配,叶子却注解 F32,
    // 声明面(XQA/FI 的 `k_cache: U8`)与实际喂的视图**三方各说各话**。
    // 折叠去掉后叶子注解 = 分配口径;池的"e4m3 字节语义"由 `PoolAccess`
    // 声明承担(见 ops/xqa.rs 的 `pools::KV_MAIN` 项)。
    TensorOps::of_block(b.id, dt, shape)
}

async fn zero_block<D: DeviceClient>(face: &mut D, n: usize, name: &str) -> Result<BlockN> {
    zero_block_dt(face, n, Dtype::F32, name).await
}

fn block_leaf(b: &Bytes, shape: Vec<usize>) -> TensorOps {
    TensorOps::of_block(b.id, Dtype::F32, shape)
}

#[cfg(test)]
mod tp_shard_tests {
    //! S4 ④:`ModelDims` 派生 + 池公式的**分片感知**(纯逻辑;零设备)。
    use super::*;

    /// 从(可选分片的)27B spec 造 dims —— 与 `EngineBuilder::run` 同式
    fn dims27b(shard: Option<(usize, usize)>) -> ModelDims {
        use owl_models::plan::tp::TpPlan;
        let full = owl_models::formats::qwen35::qwen3_8_27b();
        let spec = match shard {
            Some((id, n)) => full.sharded(TpPlan::new(id, n).unwrap()).unwrap(),
            None => full,
        };
        let (hq, hkv, hd) = spec.full_heads;
        let (nk, hk, nv, hv) = spec.gdn_heads;
        ModelDims {
            hq,
            hkv,
            hd,
            nk,
            hk,
            nv,
            hv,
            hidden: spec.hidden,
            dtype: spec.dtype,
        }
    }

    /// 分片 spec ⇒ dims **自动分片**(头减半;hd/hidden 不变)—— 引擎零改动即得
    #[test]
    fn dims_follow_sharded_spec() {
        let d = dims27b(None);
        let s = dims27b(Some((1, 2)));
        assert_eq!((d.hq, d.hkv, d.hd), (24, 4, 256));
        assert_eq!((s.hq, s.hkv, s.hd), (12, 2, 256), "头切半,hd 不变");
        assert_eq!((d.nk, d.nv), (16, 48));
        assert_eq!((s.nk, s.nv), (8, 24), "GDN 头切半");
        assert_eq!(s.hidden, d.hidden, "hidden 不切");
        // GQA 比例保持(XQA 判据 `hq/hkv == 6` 因此不受分片影响)
        assert_eq!(d.hq / d.hkv, s.hq / s.hkv);
    }

    /// **每 token KV 字节**:TP=2 正好减半(20G 卡的关键账);fp8 再减半;
    /// 草稿池部分不随分片变(固定 8×128 编)
    #[test]
    fn kv_per_tok_halves_under_tp2() {
        let n_full = 40usize; // 27B 的 full 层数(3:1 中 16 层?—— 此处只作线性因子)
        let full = kv_per_tok_bytes(n_full, &dims27b(None), false, false);
        let shard = kv_per_tok_bytes(n_full, &dims27b(Some((0, 2))), false, false);
        assert_eq!(shard * 2, full, "TP=2 ⇒ 每 token KV 减半");
        let full_fp8 = kv_per_tok_bytes(n_full, &dims27b(None), true, false);
        assert_eq!(full_fp8 * 2, full, "fp8 KV ⇒ 减半");
        let dd_shard = kv_per_tok_bytes(n_full, &dims27b(Some((0, 2))), false, true)
            - kv_per_tok_bytes(n_full, &dims27b(Some((0, 2))), false, false);
        assert_eq!(dd_shard, 5 * 2 * 8 * 128 * 2, "草稿池不随分片变");
    }
}

#[cfg(test)]
mod vram_budget_tests {
    use super::*;

    /// 27B 生产档几何(qwen3_8_27b:64 层 = 16 full + 48 GDN;
    /// `full_heads=(24,4,256)` ⇒ hkv·hd = 4·256 = 1024/层档;GDN `(16,128,48,128)`)
    fn dims_27b() -> ModelDims {
        ModelDims {
            hq: 24,
            hkv: 4,
            hd: 256,
            nk: 16,
            hk: 128,
            nv: 48,
            hv: 128,
            hidden: 5120,
            dtype: Dtype::F16,
        }
    }

    fn gdn_slot_elems(d: &ModelDims) -> usize {
        d.nk * d.hk * 3 + d.nv * d.hv * 3 + d.nv * d.hk * d.hv
    }

    /// **prefill 瞬态 = 代码派生**（不再每档手配）：2048 chunk ⇒ 896MiB，
    /// 1024 ⇒ 544MiB；线性项 ≈0.344 MiB/tok + 192MiB 固定余量。
    #[test]
    fn prefill_transient_is_code_derived() {
        assert_eq!(prefill_transient_mb(2048), 896);
        assert_eq!(prefill_transient_mb(1024), 544);
        assert_eq!(prefill_transient_mb(512), 368);
    }

    /// 逐 token 项:**ring 后生产 per_tok = 主池 only**;草稿池几何仍单列
    /// (固定项,不再进 per_tok),且随池量化声明走。
    #[test]
    fn per_tok_matches_production_and_follows_declaration() {
        let d = dims_27b();
        // 生产调用(StatePool::alloc)对 DFlash2 传 `None` ⇒ 主池 only
        let main_only = per_tok_terms(&d, 16, 1, None, None, None);
        assert_eq!(main_only.total(), 32768, "ring 后生产 per_tok(主池 fp8)");
        // 草稿池几何helper:bf16 20480B/token、fp8 10240B/token(ring 固定项用)
        let bf16_draft = per_tok_terms(&d, 16, 1, Some(2), None, None);
        assert_eq!((bf16_draft.main_kv, bf16_draft.draft_pool), (32768, 20480));
        let fp8_draft = per_tok_terms(&d, 16, 1, Some(1), None, None);
        assert_eq!(fp8_draft.draft_pool, 10240, "草稿池 fp8 ⇒ 逐 token 减半");
        // 非投机档 = 纯主池(池 f16 2B/elem)
        assert_eq!(per_tok_terms(&d, 16, 2, None, None, None).total(), 65536);
        // MTP 链项(2026-10-21):fp8 = 2 KiB/token、f16 = 4 KiB/token —— 单列可验
        assert_eq!(
            per_tok_terms(&d, 16, 1, None, None, Some(1)).mtp_chain,
            2 * d.hkv * d.hd
        );
        assert_eq!(
            per_tok_terms(&d, 16, 1, None, None, Some(2)).mtp_chain,
            4 * d.hkv * d.hd
        );
        // ring 固定项(TP2 分片后 hkv=4):4128 slots(129 页 × 32)× 10240B/token = 40.3MiB
        let slots = owl_models::layers::dflash2::draft_ring_slots(32);
        assert_eq!(
            slots, 4128,
            "窗口 2048 + 自块 16 + 默认输出预留 2048，按 32 页对齐"
        );
        let ring = slots * DraftPoolGeom::from_geom(5, 4, 128).per_tok_bytes(2);
        assert_eq!(ring, 4128 * 10240);
        // 显式预留覆盖整档 max_generation_length(32768) 时按页对齐到 34848 slots。
        assert_eq!(
            owl_models::layers::dflash2::draft_ring_slots_for(32, 32768),
            34848
        );
    }

    /// **自动池并发感知**（2026-11-15）：单会话 = 旧行为；并发 = 用满
    /// `cap − transient`，不再被单请求 `max_context_length` 钉死。
    #[test]
    fn auto_pool_uses_budget_and_scales_with_batch() {
        // 27B/3080 档实测账：cap ≈ 380,746（不含 scratch），per_tok 17,536。
        let cap = 380_746usize;
        let per_tok = 17_536usize;
        let (one, over) = auto_pool_tokens(262_144, 1, cap, per_tok, 1024, false).expect("单会话");
        assert_eq!(one, 262_144, "单会话逐字节旧行为");
        assert!(!over);

        let (two, over) = auto_pool_tokens(262_144, 2, cap, per_tok, 1024, false).expect("双并发");
        assert!(!over);
        // 瞬态 1 GiB ≈ 61.2k tok ⇒ 池 ≈ 319k；必须覆盖 2×(100k+32k)=264k。
        assert!(two > 264_000, "并发池 {two} 必须装下 2×132k");
        assert!(two < cap, "并发池必须给 scratch 留余量");
        assert_eq!(
            two,
            cap - (1usize << 30) / per_tok,
            "池 = cap − ceil(瞬态/per_tok)"
        );

        // 非超卖：cap 连单请求都装不下 ⇒ 响亮拒（不许静默缩 ctx）。
        assert!(auto_pool_tokens(262_144, 2, 200_000, per_tok, 1024, false).is_err());
        // 超卖：允许池 < ctx（其余链块下沉）。
        let (small, over) =
            auto_pool_tokens(262_144, 2, 200_000, per_tok, 1024, true).expect("超卖");
        assert!(over);
        assert!(small < 262_144);
    }

    /// 固定项只剩**真实分配**:GDN 格/快照/spec/replay/草稿 ring。
    /// 图执行/warmup 已并入 `vram_activation_reserve`，不再进 `PoolFixedTerms`。
    #[test]
    fn fixed_after_contains_only_real_allocations() {
        let f = fixed_terms(48, 1, gdn_slot_elems(&dims_27b()), 1, 0, false, false);
        assert_eq!(f.gdn_grid, 155_713_536);
        assert_eq!(f.gdn_snap, 155_713_536);
        assert_eq!(f.total(), 311_427_072, "只剩两行 GDN 真实分配");
        // DFlash2 ring:固定项计入 total;4128 slots(129 页)×10240B/token
        let ring = 4128 * 10240;
        let fr = fixed_terms(48, 1, gdn_slot_elems(&dims_27b()), 1, ring, false, false);
        assert_eq!(fr.draft_ring, ring);
        assert_eq!(fr.total(), f.total() + ring);
        // spec/replay 快照各是一整行 GDN 状态
        let fs = fixed_terms(48, 1, gdn_slot_elems(&dims_27b()), 1, 0, true, true);
        assert_eq!(fs.spec_snap, fs.gdn_snap, "spec 快照 = 一行 GDN");
        assert_eq!(fs.replay_snap, fs.gdn_snap, "replay 快照 = 一行 GDN");
        assert_eq!(fs.total(), f.total() + 2 * fs.gdn_snap);
    }

    /// **KV 层池计划**：full/SWA 分类按模型事实（layer_types × layer_windows）派生。
    #[test]
    fn kv_layer_plan_splits_full_and_swa_by_model_facts() {
        let qwen = KvLayerPlan::from_spec(&[false, false, true, false, true], &[]);
        assert_eq!(qwen.n_full, 2);
        assert_eq!(qwen.n_swa, 0);
        assert_eq!(qwen.kinds, vec![KvPoolKind::Full, KvPoolKind::Full]);

        let spark = KvLayerPlan::from_spec(&[true; 4], &[512, 512, 512, 0]);
        assert_eq!(spark.n_full, 1);
        assert_eq!(spark.n_swa, 3);
        assert_eq!(
            spark.kinds,
            vec![
                KvPoolKind::Swa,
                KvPoolKind::Swa,
                KvPoolKind::Swa,
                KvPoolKind::Full
            ]
        );
    }

    /// 草稿池几何单源:逐 token 项与分配项同一来源(原两处各写一遍)
    #[test]
    fn draft_pool_geometry_is_single_sourced() {
        assert_eq!(DRAFT_POOL.per_tok_bytes(1), 10240);
        assert_eq!(DRAFT_POOL.per_tok_bytes(2), 20480);
        // 分配项口径:一页同时装 K/V 的同形切片(16k 档 nb=528 / page=32 实测几何)
        assert_eq!(DRAFT_POOL.layer_elems(528, 32), 528 * 8 * 128 * 32);
        assert_eq!(DRAFT_POOL.layer_elems(528, 32), 17_301_504);
    }
}

// ============================================================================
// Qwen4 的额外状态面（QSA indexer cache + PLE conv 状态）—— **派生真源**
// ============================================================================

/// 派生所需的模型事实（**显式入参**：装载器从 `Qwen4Cfg` 拿，boot 从模型
/// 访问器拿，两边同一份函数；不在本模块里解析 config）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Qwen4StateFacts {
    /// 文本 hidden。
    pub(crate) hidden: usize,
    /// hyper-connection 流数（PLE 的 `C = hc·H`）。
    pub(crate) hc: usize,
    /// QSA（full attention）层数。
    pub(crate) n_qsa_layers: usize,
    /// indexer head_dim（Qwen4 = 128）。
    pub(crate) idx_dim: usize,
    /// indexer 每 group 的 token 数（Qwen4 = 4）。
    pub(crate) compress: usize,
    /// indexer 选中预算（Qwen4 = 2048；仅做合法性检查）。
    pub(crate) budget: usize,
    /// PLE 事实；`None` = 本档无 PLE（或 P0 smoke 关掉）。
    pub(crate) ple: Option<PleStateFacts>,
}

/// PLE 的 conv 事实（来自 `PleCfg`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PleStateFacts {
    /// short conv kernel `K`。
    pub(crate) conv_kernel: usize,
    /// 膨胀 `D`（= ngram_size）。
    pub(crate) dilation: usize,
}

impl Qwen4StateFacts {
    /// **config → facts 的唯一适配点**（官方 `Qwen4Cfg`）。
    ///
    /// `enable_ple = false`（P0 smoke 档）⇒ 不派生 PLE plan（与
    /// `Qwen4Model::new_with_ple` 的开关同源语义）。
    pub(crate) fn from_cfg(cfg: &owl_models::formats::qwen4::Qwen4Cfg, enable_ple: bool) -> Self {
        use owl_models::formats::qwen4::LayerKind;
        let t = &cfg.text;
        Self {
            hidden: t.hidden_size,
            hc: t.hc_count,
            n_qsa_layers: t
                .layer_types
                .iter()
                .filter(|k| **k == LayerKind::IndexedAttention)
                .count(),
            idx_dim: t.qsa.indexer_head_dim,
            compress: t.qsa.indexer_compress_ratio,
            budget: t.qsa.indexer_budget,
            ple: match (&t.ple, enable_ple) {
                (Some(p), true) => Some(PleStateFacts {
                    conv_kernel: p.conv_kernel_size,
                    dilation: p.ngram_size,
                }),
                _ => None,
            },
        }
    }
}

/// 派生结果（boot 装配只认这两个 plan）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Qwen4ExtraState {
    pub(crate) qsa: Option<QsaCachePlan>,
    pub(crate) ple: Option<PleStatePlan>,
}

/// **Qwen4 额外状态面的唯一派生点**。
///
/// - QSA：`n_layers` = full 层数；`states_per_block = page_tokens/compress`；
///   `ring_size = 8`（vLLM 口径，覆盖 open group + spec）；`max_seqs = gdn_slots`；
/// - PLE：`layers = 1`、`channels = hc·hidden`、`state_len = (K-1)·D`、
///   `slots = gdn_slots`（与 GDN 同源，`check_slots` 会再验一次）。
///
/// 任一整除/零值不成立 ⇒ `Err`（不做兜底猜测）。
pub(crate) fn qwen4_extra_state(
    f: &Qwen4StateFacts,
    page_tokens: usize,
    gdn_slots: usize,
    max_ctx: usize,
) -> Result<Qwen4ExtraState> {
    if gdn_slots == 0 {
        return Err(ModelError::Msg(
            "Qwen4 额外状态: gdn_slots 必须 > 0（槽表与 GDN 同源）".into(),
        ));
    }
    if page_tokens == 0 || !page_tokens.is_multiple_of(f.compress) {
        return Err(ModelError::Msg(format!(
            "Qwen4 额外状态: 主块 token 数 {page_tokens} 不是 compress {} 的整倍",
            f.compress
        )));
    }
    if f.n_qsa_layers > 0 && (f.idx_dim == 0 || f.compress == 0 || f.budget == 0) {
        return Err(ModelError::Msg(format!(
            "Qwen4 额外状态: QSA 事实非法（idx_dim={} compress={} budget={}）",
            f.idx_dim, f.compress, f.budget
        )));
    }
    let qsa = match f.n_qsa_layers > 0 {
        true => {
            // gmax 双门：上下文上界（够用）+ 48 KiB smem（装得下）—— 任一不
            // 成立都在 boot 期拒，不留到运行时截断/崩。
            let gmax = owl_models::layers::qwen4_qsa::paged::gmax_for_ctx(
                max_ctx.max(1),
                f.compress,
                f.idx_dim,
                f.budget,
            )
            .map_err(|e| ModelError::Msg(format!("Qwen4 额外状态: {e}")))?;
            Some(QsaCachePlan {
                n_layers: f.n_qsa_layers,
                idx_dim: f.idx_dim,
                states_per_block: page_tokens / f.compress,
                compress: f.compress,
                ring_size: 8,
                max_seqs: gdn_slots,
                dtype: Dtype::F16,
                gmax,
            })
        }
        false => None,
    };
    let ple = match f.ple {
        Some(p) => {
            if p.conv_kernel < 2 || p.dilation == 0 {
                return Err(ModelError::Msg(format!(
                    "Qwen4 额外状态: PLE conv 事实非法（K={} D={}）",
                    p.conv_kernel, p.dilation
                )));
            }
            Some(PleStatePlan {
                layers: 1,
                channels: f.hidden * f.hc,
                state_len: (p.conv_kernel - 1) * p.dilation,
                slots: gdn_slots,
            })
        }
        None => None,
    };
    Ok(Qwen4ExtraState { qsa, ple })
}

/// boot 装配入口：把派生出的额外状态挂到池上（顺序固定：QSA → PLE）。
pub(crate) async fn attach_qwen4_state<D: DeviceClient>(
    pool: &mut StatePool,
    face: &mut D,
    extra: Qwen4ExtraState,
) -> Result<()> {
    if let Some(plan) = extra.qsa {
        pool.attach_qsa(face, plan).await?;
    }
    if let Some(plan) = extra.ple {
        pool.attach_ple_state(face, plan).await?;
    }
    Ok(())
}

#[cfg(test)]
mod qwen4_extra_state_tests {
    use super::*;

    fn facts() -> Qwen4StateFacts {
        Qwen4StateFacts {
            hidden: 2048,
            hc: 4,
            n_qsa_layers: 10,
            idx_dim: 128,
            compress: 4,
            budget: 2048,
            ple: Some(PleStateFacts {
                conv_kernel: 4,
                dilation: 3,
            }),
        }
    }

    #[test]
    fn derives_qwen4_plans_from_facts() {
        let e = qwen4_extra_state(&facts(), 32, 8, 8192).expect("derive");
        let q = e.qsa.expect("qsa");
        assert_eq!(q.n_layers, 10);
        assert_eq!(q.idx_dim, 128);
        // 32 token/块 ÷ 4 = 8 states/块
        assert_eq!(q.states_per_block, 8);
        assert_eq!(q.ring_size, 8);
        assert_eq!(q.max_seqs, 8);
        assert_eq!(q.dtype, Dtype::F16);
        q.validate().expect("QSA plan 自校验");

        let p = e.ple.expect("ple");
        assert_eq!(p.layers, 1);
        assert_eq!(p.channels, 2048 * 4);
        // (K-1)·D = 3·3 = 9
        assert_eq!(p.state_len, 9);
        assert_eq!(p.slots, 8);
        p.check_slots(8).expect("槽同源");
        p.validate().expect("PLE plan 自校验");
    }

    /// 官方 config → facts → plans（`OWL_QWEN4_CONFIG` 门）。
    #[test]
    fn official_config_derives_official_plans_if_env() {
        let Ok(path) = std::env::var("OWL_QWEN4_CONFIG") else {
            return;
        };
        let cfg = owl_models::formats::qwen4::Qwen4Cfg::from_path(std::path::Path::new(&path))
            .expect("official Qwen4 config");
        let f = Qwen4StateFacts::from_cfg(&cfg, true);
        assert_eq!(f.hidden, 2048);
        assert_eq!(f.hc, 4);
        assert_eq!(f.n_qsa_layers, 10, "30 GDN + 10 QSA");
        assert_eq!(f.idx_dim, 128);
        assert_eq!(f.compress, 4);
        assert_eq!(f.budget, 2048);
        assert_eq!(
            f.ple,
            Some(PleStateFacts {
                conv_kernel: 4,
                dilation: 3
            })
        );

        // 32 token/块 ⇒ 8 states/块；8 槽
        let e = qwen4_extra_state(&f, 32, 8, 8192).expect("derive");
        let q = e.qsa.expect("qsa");
        assert_eq!((q.n_layers, q.states_per_block, q.max_seqs), (10, 8, 8));
        let p = e.ple.expect("ple");
        assert_eq!(
            (p.layers, p.channels, p.state_len, p.slots),
            (1, 8192, 9, 8)
        );

        // P0 smoke（关 PLE）⇒ 只派生 QSA
        let f2 = Qwen4StateFacts::from_cfg(&cfg, false);
        assert!(qwen4_extra_state(&f2, 32, 8, 8192)
            .expect("derive")
            .ple
            .is_none());
    }

    #[test]
    fn ple_disabled_yields_no_ple_plan() {
        let mut f = facts();
        f.ple = None;
        let e = qwen4_extra_state(&f, 32, 4, 8192).expect("derive");
        assert!(e.ple.is_none());
        assert!(e.qsa.is_some());
    }

    #[test]
    fn rejects_bad_geometry() {
        // 主块 token 数不整除 compress
        assert!(qwen4_extra_state(&facts(), 30, 8, 8192).is_err());
        // 槽为 0
        assert!(qwen4_extra_state(&facts(), 32, 0, 8192).is_err());
        // PLE kernel < 2
        let mut f = facts();
        f.ple = Some(PleStateFacts {
            conv_kernel: 1,
            dilation: 3,
        });
        assert!(qwen4_extra_state(&f, 32, 8, 8192).is_err());
        // QSA 事实非法
        let mut f = facts();
        f.idx_dim = 0;
        assert!(qwen4_extra_state(&f, 32, 8, 8192).is_err());
    }
}

#[cfg(test)]
mod ple_state_tests {
    use super::*;

    #[tokio::test]
    async fn ple_state_layout_and_bytes() {
        let plan = PleStatePlan {
            layers: 1,
            channels: 8,
            state_len: 9,
            slots: 3,
        };
        let mut face = owl_cpu::CpuFace::new();
        // `snap_slots = 2` ⇒ 每层再一条 `2 × 8 × 9` 的快照缓冲（快照片）
        let bank = PleStateBank::alloc(&mut face, plan, 2).await.expect("alloc");
        // 1 层 × 3 槽 × 8 ch × 9 历史 × 4B = 864B
        assert_eq!(bank.bytes(), 1 * 3 * 8 * 9 * 4);
        let leaves = bank.leaves();
        assert_eq!(leaves.len(), 1);
        assert_eq!(leaves[0].shape().to_vec(), vec![3, 8, 9]);
        assert_eq!(leaves[0].dtype(), Dtype::F32);
        // 快照片：每槽一行（8 × 9 × 4B = 288B）；一条快照 = 288B
        assert_eq!(bank.snap_bytes(), 1 * 8 * 9 * 4);
        let pieces = bank.snap_pieces();
        assert_eq!(pieces.len(), 1);
        assert_eq!(pieces[0].1, 8 * 9 * 4);
    }

    #[test]
    fn ple_state_slots_must_match_gdn() {
        let plan = PleStatePlan {
            layers: 1,
            channels: 4,
            state_len: 6,
            slots: 3,
        };
        assert!(plan.check_slots(3).is_ok());
        let err = plan.check_slots(8).expect_err("槽表不同源必须拒");
        assert!(err.to_string().contains("gdn_slots"), "{err}");
    }

    #[test]
    fn ple_state_rejects_zero_geometry() {
        for plan in [
            PleStatePlan {
                layers: 0,
                channels: 8,
                state_len: 9,
                slots: 2,
            },
            PleStatePlan {
                layers: 1,
                channels: 0,
                state_len: 9,
                slots: 2,
            },
            PleStatePlan {
                layers: 1,
                channels: 8,
                state_len: 0,
                slots: 2,
            },
            PleStatePlan {
                layers: 1,
                channels: 8,
                state_len: 9,
                slots: 0,
            },
        ] {
            assert!(plan.validate().is_err(), "零几何必须拒: {plan:?}");
        }
    }
}

#[cfg(test)]
mod qsa_cache_tests {
    use super::*;

    #[tokio::test]
    async fn qsa_bank_layout_and_bytes() {
        let plan = QsaCachePlan {
            n_layers: 2,
            idx_dim: 8,
            states_per_block: 8,
            compress: 4,
            ring_size: 8,
            max_seqs: 2,
            dtype: Dtype::F16,
            gmax: 4,
        };
        let mut face = owl_cpu::CpuFace::new();
        let bank = QsaBank::alloc(&mut face, 4, plan).await.expect("alloc");
        // 2 层 × 8 states × 8 dim × 2B = 256B/块
        assert_eq!(bank.block_bytes(), 2 * 8 * 8 * 2);
        // 2 层 × 2 seq × 8 ring × 8 dim × 2B = 512B
        assert_eq!(bank.ring_bytes(), 2 * 2 * 8 * 8 * 2);
        let pieces = bank.pool_pieces();
        assert_eq!(pieces.len(), 2);
        assert_eq!(pieces[0].stride_bytes, 8 * 8 * 2);
        let caches = bank.caches(4);
        assert_eq!(caches.len(), 2);
        assert_eq!(caches[0].0.shape().to_vec(), vec![4, 8, 1, 8]);
        assert_eq!(caches[0].1.shape().to_vec(), vec![2, 8, 1, 8]);
    }
}

#[cfg(test)]
mod pp_nb_tests {
    use super::check_nb;

    /// **两段取 min 的两条判据**（2026-12-13 B1）：低于上下文下限 / 高于本段
    /// 预算上限都必须拒；合法区间必须放行。
    #[test]
    fn nb_bounds_are_loud() {
        let planned = 64;
        let floor = 32;
        assert!(check_nb(32, planned, floor, 1024).is_ok(), "下限 = 合法");
        assert!(check_nb(64, planned, floor, 1024).is_ok(), "上限 = 合法");

        let e = check_nb(31, planned, floor, 1024).expect_err("低于下限必须拒");
        assert!(e.to_string().contains("上下文下限"), "{e}");
        let e = check_nb(65, planned, floor, 1024).expect_err("高于上限必须拒");
        assert!(e.to_string().contains("预算上限"), "{e}");
    }
}
