//! **27B MTP 的 prefill 链 extend**（`(h_p, emb(t_{p+1})) @ p`，逐 chunk）—— MTP 自己的代码（M2.5）。
//!
//! 从 `exec/draft.rs` 整块搬入：它既不是草稿塔族的 encode，也不是共享 verify，
//! 是 27B MTP 把提示词灌进草稿链 KV 的接口。判据与调用点语义**逐字未动**。
//!
//! 前 3 段（首轮/轮末/图桶）在 `propose.rs`；链页表在 `chain.rs`。

use owl_iface::contract::{Bytes, Dtype, ModelError};
use owl_models::TensorOps;

use super::chain::table_for_session;
use crate::exec::mrec;
use crate::session::Store;
use crate::spec_runtime::DraftHead as _;
use crate::Result;

/// **本档是否有 27B MTP 头**（族内判据）。
///
/// 为什么由族回答：block prefill 循环只需要知道"要不要跑链 extend / 要不要把
/// 末块 hidden 留成种子"，这两个事实只在 27B MTP 里成立；让调用点直接下探
/// 族类型 = 把族名写进共享循环（M2.5 收口）。
pub(crate) fn present(spec_rt: &crate::spec_runtime::SpecRuntime) -> bool {
    spec_rt
        .drafter
        .as_ref()
        .map(|d| d.as_mtp().is_some())
        .unwrap_or(false)
}

/// prefill 本 chunk 要不要跑链 extend（在场 **且** 有下一行可配对）。
pub(crate) fn needs_extend(spec_rt: &crate::spec_runtime::SpecRuntime, t: usize) -> bool {
    t > 1 && present(spec_rt)
}

impl<D: owl_iface::contract::DeviceClient> crate::engine::RankDev<D> {
    #[allow(clippy::too_many_arguments)] // 显式参数按契约展开
    pub(crate) async fn prefill_extend(
        &mut self,
        bank: &mut Store,
        sid: u64,
        hid: &Bytes,
        hid_width: usize,
        t_rows: usize,
        ids: &[u32],
        base: usize,
    ) -> Result<()> {
        let t_all = std::time::Instant::now();
        // 非本族早退(无链式 extend;草稿塔的 KV 走它自己的 encode 路)
        // —— 门必须先于 blocks_mtp 预留(mtp 账房非 mtp 模式 = 0 块)
        // 判据 = 族内唯一谓词 `present()`（不在本文件重写一份）
        if !present(&self.spec_rt) {
            return Ok(());
        }
        let d = self.pool.geom.dims;
        let page = self.pool.geom.page;
        let bt = table_for_session(bank, self.spec_rt.mtp_ring(), page, sid, base + t_rows)?;
        let (kc, vc) = self
            .pool
            .mtp_kv_leaf()
            .ok_or_else(|| ModelError::EngineInvariant {
                what: "MTP KV 池句柄缺席(draft 档位不一致)".into(),
            })?;
        let f32b = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };
        // **行配对的前置事实**：`ids[1..=t_rows]` 要吃本 chunk 的 1..=t_rows 位
        // ⇒ 至少要 t_rows+1 枚 token。旧实现直接切片（不满足就 panic）；
        // Qwen4 族对同一事实返回 `Result`，这里对齐。
        let tokens: Vec<u32> = ids
            .get(1..=t_rows)
            .ok_or_else(|| ModelError::EngineInvariant {
                what: format!(
                    "27B MTP extend: ids {} 枚不够覆盖 1..={t_rows}（行配对越界）",
                    ids.len()
                ),
            })?
            .to_vec();
        let tok_t = TensorOps::from_host(
            Dtype::F32,
            vec![t_rows],
            &tokens
                .iter()
                .flat_map(|v| (*v as f32).to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        let hid_view = TensorOps::of_block(hid.id, d.dtype, vec![t_rows, hid_width]);
        let pos_t = TensorOps::from_host(
            Dtype::F32,
            vec![t_rows],
            &f32b(&(base..base + t_rows).map(|p| p as f32).collect::<Vec<_>>()),
        );
        let slots_t = TensorOps::from_host(
            Dtype::F32,
            vec![t_rows],
            &f32b(
                &(base..base + t_rows)
                    .map(|p| (bt[p / page] * page as u32 + (p % page) as u32) as f32)
                    .collect::<Vec<_>>(),
            ),
        );
        let lens_t = TensorOps::from_host(
            Dtype::F32,
            vec![t_rows],
            &f32b(
                &((base + 1)..=base + t_rows)
                    .map(|p| p as f32)
                    .collect::<Vec<_>>(),
            ),
        );
        let cu_t = TensorOps::from_host(Dtype::F32, vec![2], &f32b(&[0.0, t_rows as f32]));
        let kv = owl_models::module::KvBuffers {
            k_cache: kc.clone(),
            v_cache: vc.clone(),
            slots: slots_t.clone(),
            kv_lens: lens_t.clone(),
            block_tables: TensorOps::from_host(
                Dtype::F32,
                vec![1, bt.len()],
                &f32b(&bt.iter().map(|&b| b as f32).collect::<Vec<_>>()),
            ),

            int8: None,
        };
        mrec("spec.extend.pre", t_all.elapsed());
        let ts_eval = std::time::Instant::now();
        let Some(mtp) = self.spec_rt.drafter.as_ref().and_then(|d| d.as_mtp()) else {
            return Ok(()); // 非本族无链式 extend(草稿塔走自己的 encode 路)
        };
        // MTP 链池是 F16；主 env 生产是 fp8，必须显式用草稿 env
        // （否则 K0 写核选 fp8 变体，槽 2 的 F16 cache 当场 dtype 拒绝）。
        let env = self.spec_rt.draft_env();
        let root = mtp.extend_block(
            &tok_t,
            &hid_view,
            &pos_t,
            &kv,
            &slots_t,
            &lens_t,
            &cu_t,
            self.boot.model.embed(),
            &self.boot.rope,
            env,
        );
        // 原为 `_b`(弃值)—— 那正是漏点的形状:根块没人读也没人还
        let (b, arena) = {
            let face = self.graphs.session.face_mut();
            owl_models::interpreters::eval_ops_scoped_env(
                root.step(),
                face,
                env,
                self.boot.tp.as_ref(),
            )
            .await?
        };
        mrec("spec.extend.eval", ts_eval.elapsed());
        mrec("spec.extend", t_all.elapsed());
        {
            let face = self.graphs.session.face_mut();
            // **根块一并无条件归还**:本路只在图外扩展草稿池槽,根的值**无人读**
            // (只借它触发执行)—— 单根 scoped 的 root 不在 `arena` 候选里,
            // 不显式还就是每轮一条的漏(turn 列爬坡的第二条指纹)。
            let mut ids = arena;
            ids.push(b.id);
            face.free(&ids).await?;
        }
        Ok(())
    }
}
