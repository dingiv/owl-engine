//! PLE 的 checkpoint 配置面(`text_config` 子集)。
//!
//! 字段名与 HF `Qwen4ExpTextConfig` 一字不差;本模块只读**形状事实**,
//! 不做任何默认猜测(缺键 = 结构化拒)。
//!
//! 关键语义:
//! - `ple_layer_ids` 是 **1-based** 的 decoder layer 下标(vLLM:
//!   `if (self.layer_idx + 1) in ple_layer_ids`);
//! - `ple_dense_layer_id` = 该层在排序去重后的 `ple_layer_ids` 中的序号
//!   (0-based),同时进入 splitmix64 乘子种子与 prime 分桶的全局 head 编号;
//! - `hc_count` 是 hyper-connection 残差流条数;PLE 的 key 宽度 =
//!   `hc_count * hidden_size`。没有 HC 的模型用 1。

use serde_json::Value;

use crate::contract::ModelError;

/// 单层 PLE 的形状事实。
#[derive(Debug, Clone, PartialEq)]
pub struct PleCfg {
    /// decoder layer 绝对下标(1-based;vLLM `ple_layer_ids` 的元素)。
    pub layer_index: usize,
    /// 在排序去重后的 PLE 层表中的序号(0-based)。
    pub dense_layer_id: usize,
    /// n-gram 阶数(`ngram_size=3` ⇒ bigram + trigram)。
    pub ngram_size: usize,
    /// 每个 n-gram 阶的 hash 头数。
    pub heads_per_ngram: usize,
    /// 每个 head 的基础词表槽数(实际 prime 会略大于它)。
    pub ngram_vocab_size_base: u64,
    /// 单 token 词表大小(乘子的上界与 token 值域)。
    pub unigram_vocab_size: u64,
    /// splitmix64 种子。
    pub seed: u64,
    /// PLE embedding 总宽(`ple_embed_dim`);每头宽 = 它 / 总头数。
    pub ple_embed_dim: usize,
    /// hyper-connection 残差流条数。
    pub hc_count: usize,
    /// 主 hidden 宽度(每 branch 一条)。
    pub hidden_size: usize,
    /// dilated short-conv 的 kernel 大小。
    pub conv_kernel_size: usize,
    /// EOS token id(n-gram 段边界)。
    pub eos_token_id: u32,
    /// checkpoint 把大表切成的 shard 数(名义值;装载期以文件为准)。
    pub split_ngram_parts: usize,
    /// 总行数向上取整的倍数。
    pub vocab_pad_divisor: usize,
}

impl PleCfg {
    /// 总 hash 头数 = (ngram_size - 1) * heads_per_ngram。
    pub fn ngram_heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    /// 每头宽度。
    pub fn head_dim(&self) -> usize {
        self.ple_embed_dim / self.ngram_heads()
    }

    /// 当前步之前需要的上下文 token 数。
    pub fn context_len(&self) -> usize {
        self.ngram_size - 1
    }

    /// short-conv 的跨步状态长度(每条通道)。
    pub fn conv_state_len(&self) -> usize {
        (self.conv_kernel_size - 1) * self.ngram_size
    }

    /// 读 `text_config`(或整份 config)并做形状自洽校验。
    ///
    /// `layer_index` / `dense_layer_id` 由调用方从 `ple_layer_ids` 的
    /// 排序表里算出;本函数只复核它们在声明里成立。
    pub fn from_text_config(
        text: &Value,
        layer_index: usize,
        dense_layer_id: usize,
    ) -> Result<PleCfg, ModelError> {
        let layer_ids = ple_layer_ids(text)?;
        let pos = layer_ids
            .iter()
            .position(|&id| id == layer_index)
            .ok_or_else(|| {
                ModelError::Msg(format!(
                    "PLE: layer_index={layer_index} 不在 ple_layer_ids={layer_ids:?} 中"
                ))
            })?;
        if pos != dense_layer_id {
            return Err(ModelError::Msg(format!(
                "PLE: layer_index={layer_index} 的 dense_layer_id 应为 {pos},\
                 调用方给了 {dense_layer_id}"
            )));
        }
        let ngram_size = req_usize(text, "ngram_size")?;
        let heads_per_ngram = req_usize(text, "heads_per_ngram")?;
        let ngram_vocab_size_base = req_u64(text, "ngram_vocab_size_base")?;
        let unigram_vocab_size = req_u64(text, "vocab_size")?;
        let ple_embed_dim = req_usize(text, "ple_embed_dim")?;
        let hc_count = req_usize(text, "hc_count")?;
        let hidden_size = req_usize(text, "hidden_size")?;
        let conv_kernel_size = req_usize(text, "ple_conv_kernel_size")?;
        let eos_token_id = req_u64(text, "eos_token_id")? as u32;
        let split_ngram_parts = req_usize(text, "split_ngram_parts")?;
        let vocab_pad_divisor = req_usize(text, "make_ngram_vocab_size_divisible_by")?;
        // vLLM 的 `getattr(config, "seed", 1234)`;缺省是参考实现的默认值。
        let seed = text.get("seed").and_then(Value::as_u64).unwrap_or(1234);

        let cfg = PleCfg {
            layer_index,
            dense_layer_id,
            ngram_size,
            heads_per_ngram,
            ngram_vocab_size_base,
            unigram_vocab_size,
            seed,
            ple_embed_dim,
            hc_count,
            hidden_size,
            conv_kernel_size,
            eos_token_id,
            split_ngram_parts,
            vocab_pad_divisor,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// 形状自洽门(构造期;所有消费方共用)。
    pub fn validate(&self) -> Result<(), ModelError> {
        if self.layer_index == 0 {
            return Err(ModelError::Msg(
                "PLE: ple_layer_ids 是 1-based,layer_index=0 非法".into(),
            ));
        }
        if self.ngram_size < 2 {
            return Err(ModelError::Msg(format!(
                "PLE: ngram_size 必须 >= 2,得到 {}",
                self.ngram_size
            )));
        }
        if self.heads_per_ngram == 0 {
            return Err(ModelError::Msg("PLE: heads_per_ngram 必须 > 0".into()));
        }
        if self.ngram_heads() > 1024 {
            return Err(ModelError::Msg(format!(
                "PLE: 总 head 数 {} 过大(>1024)",
                self.ngram_heads()
            )));
        }
        if self.ple_embed_dim == 0 || !self.ple_embed_dim.is_multiple_of(self.ngram_heads()) {
            return Err(ModelError::Msg(format!(
                "PLE: ple_embed_dim={} 必须能被总 head 数 {} 整除",
                self.ple_embed_dim,
                self.ngram_heads()
            )));
        }
        if self.hc_count == 0 || self.hidden_size == 0 {
            return Err(ModelError::Msg(format!(
                "PLE: hc_count={} / hidden_size={} 必须 > 0",
                self.hc_count, self.hidden_size
            )));
        }
        if self.conv_kernel_size == 0 {
            return Err(ModelError::Msg(
                "PLE: ple_conv_kernel_size 必须 >= 1".into(),
            ));
        }
        if self.unigram_vocab_size == 0 {
            return Err(ModelError::Msg("PLE: vocab_size 必须 > 0".into()));
        }
        if self.ngram_vocab_size_base == 0 {
            return Err(ModelError::Msg(
                "PLE: ngram_vocab_size_base 必须 > 0".into(),
            ));
        }
        if self.split_ngram_parts == 0 {
            return Err(ModelError::Msg("PLE: split_ngram_parts 必须 > 0".into()));
        }
        if self.vocab_pad_divisor == 0 {
            return Err(ModelError::Msg(
                "PLE: make_ngram_vocab_size_divisible_by 必须 > 0".into(),
            ));
        }
        Ok(())
    }

    /// 本层 key 的宽度(= hc_count * hidden_size)。
    pub fn key_width(&self) -> usize {
        self.hc_count * self.hidden_size
    }
}

/// 读并规范化 `ple_layer_ids`(排序 + 去重;保持 1-based)。
pub fn ple_layer_ids(text: &Value) -> Result<Vec<usize>, ModelError> {
    let arr = text
        .get("ple_layer_ids")
        .and_then(Value::as_array)
        .ok_or_else(|| ModelError::Msg("PLE: text_config 缺 ple_layer_ids".into()))?;
    let mut ids = Vec::with_capacity(arr.len());
    for v in arr {
        let id = v
            .as_u64()
            .ok_or_else(|| ModelError::Msg("PLE: ple_layer_ids 含非整数".into()))?
            as usize;
        if id == 0 {
            return Err(ModelError::Msg(
                "PLE: ple_layer_ids 是 1-based,0 非法".into(),
            ));
        }
        ids.push(id);
    }
    if ids.is_empty() {
        return Err(ModelError::Msg("PLE: ple_layer_ids 为空".into()));
    }
    ids.sort_unstable();
    ids.dedup();
    Ok(ids)
}

fn req_usize(v: &Value, key: &str) -> Result<usize, ModelError> {
    v.get(key)
        .and_then(Value::as_u64)
        .map(|x| x as usize)
        .ok_or_else(|| ModelError::Msg(format!("PLE: text_config 缺 {key}(或非整数)")))
}

fn req_u64(v: &Value, key: &str) -> Result<u64, ModelError> {
    v.get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| ModelError::Msg(format!("PLE: text_config 缺 {key}(或非整数)")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// 与 Qwen/Qwen3.8-Flash-Next 的 `text_config` 关键字段一致。
    fn flash_next_text() -> Value {
        json!({
            "ple_layer_ids": [2],
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "ngram_vocab_size_base": 20_000_000u64,
            "vocab_size": 248_320u64,
            "ple_embed_dim": 2560,
            "hc_count": 4,
            "hidden_size": 2560,
            "ple_conv_kernel_size": 4,
            "eos_token_id": 248_044u64,
            "split_ngram_parts": 128,
            "make_ngram_vocab_size_divisible_by": 128,
            "seed": 1234
        })
    }

    #[test]
    fn parses_flash_next_shape() {
        let cfg = PleCfg::from_text_config(&flash_next_text(), 2, 0).expect("parse");
        assert_eq!(cfg.ngram_heads(), 16);
        assert_eq!(cfg.head_dim(), 160);
        assert_eq!(cfg.context_len(), 2);
        assert_eq!(cfg.conv_state_len(), 9);
        assert_eq!(cfg.key_width(), 10_240);
    }

    #[test]
    fn rejects_missing_or_zero_shapes() {
        let mut v = flash_next_text();
        v.as_object_mut().unwrap().remove("ngram_size");
        assert!(PleCfg::from_text_config(&v, 2, 0).is_err());

        let mut v = flash_next_text();
        v["hc_count"] = json!(0);
        assert!(PleCfg::from_text_config(&v, 2, 0).is_err());

        let mut v = flash_next_text();
        v["ple_embed_dim"] = json!(2559);
        assert!(PleCfg::from_text_config(&v, 2, 0).is_err());
    }

    #[test]
    fn rejects_wrong_dense_id_or_layer() {
        let v = flash_next_text();
        assert!(PleCfg::from_text_config(&v, 3, 0).is_err());
        assert!(PleCfg::from_text_config(&v, 2, 1).is_err());
    }

    #[test]
    fn layer_ids_are_sorted_and_deduped() {
        let v = json!({"ple_layer_ids": [5, 2, 5]});
        assert_eq!(ple_layer_ids(&v).unwrap(), vec![2, 5]);
    }
}
