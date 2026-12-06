#!/usr/bin/env python3
"""HF baseline：Qwen4 MoE **router**（= 我们的 `moe.rs::route`）。

对齐的官方实现（`transformers/models/qwen4_exp/modeling_qwen4_exp.py`
的 `Qwen4ExpTextTopKRouter`）：

    router_logits = x @ W.T                       # (T, E)，W: [E, H]，**F32**
    probs         = softmax(router_logits, dtype=float32)
    value, index  = topk(probs, K, dim=-1)        # 降序
    if norm_topk_prob: value /= value.sum(-1, keepdim=True)

输入张量（f32，行主序）：
    x       [T, H]
    router  [E, H]
契约：{"hidden": H, "experts": E, "top_k": K, "norm_topk": true}
输出张量：
    logits   [T, E]      router logits（路由核的输入，也用来验转置方向）
    scores   [T, K]      top-k 权重（已按 norm_topk 规则处理）
    indices  [T, K]      top-k 专家号（f32 承载，测试侧当整数比）
"""

import torch

from common import hf_import, run


def _manual(t, c):
    """HF 同式的手写版（HF import 失败兜底；也用于交叉校验）。"""
    H, E, K = int(c["hidden"]), int(c["experts"]), int(c["top_k"])
    x = t["x"].to(torch.float64)
    w = t["router"].to(torch.float64)
    logits = x @ w.T
    probs = torch.softmax(logits, dim=-1)
    value, index = torch.topk(probs, K, dim=-1)
    if bool(c.get("norm_topk", True)):
        value = value / value.sum(dim=-1, keepdim=True)
    return logits, value, index


def test(t: dict, c: dict):
    H, E, K = int(c["hidden"]), int(c["experts"]), int(c["top_k"])
    norm_topk = bool(c.get("norm_topk", True))
    x = t["x"]

    want_logits, want_scores, want_index = _manual(t, c)

    cls, prov = hf_import([
        ("transformers.models.qwen4_exp.modeling_qwen4_exp", "Qwen4ExpTextTopKRouter"),
        ("transformers.models.qwen4_moe.modeling_qwen4_moe", "Qwen4MoeTextTopKRouter"),
    ])
    cfg_cls, prov_cfg = hf_import([
        ("transformers.models.qwen4_exp.configuration_qwen4_exp", "Qwen4ExpTextConfig"),
        ("transformers.models.qwen4_moe.configuration_qwen4_moe", "Qwen4MoeTextConfig"),
    ])

    got_logits = got_scores = got_index = None
    if cls is not None and cfg_cls is not None:
        try:
            cfg = cfg_cls(
                hidden_size=H,
                num_experts=E,
                num_experts_per_tok=K,
                norm_topk_prob=norm_topk,
                moe_intermediate_size=2 * H,
                shared_expert_intermediate_size=2 * H,
                num_hidden_layers=1,
                num_attention_heads=1,
                num_key_value_heads=1,
                head_dim=H,
                vocab_size=64,
                intermediate_size=2 * H,
            )
            mod = cls(cfg).to(torch.float32).eval()
            with torch.no_grad():
                mod.weight.copy_(t["router"])
                got_logits, got_scores, got_index = mod(x)
            prov = f"{prov} / {prov_cfg}"
        except Exception as e:
            got_logits = None
            prov += f"+manual(exception:{type(e).__name__})"

    if got_logits is None:
        got_logits, got_scores, got_index = want_logits, want_scores, want_index
        prov = "manual(HF 未命中)"

    d_logits = float((got_logits.float() - want_logits.float()).abs().max())
    d_scores = float((got_scores.float() - want_scores.float()).abs().max())
    same_idx = bool(torch.equal(got_index.long(), want_index.long()))
    if d_logits > 1e-5 or d_scores > 1e-6 or not same_idx:
        raise AssertionError(
            f"moe router golden 自相矛盾：Δlogits {d_logits:.2e} / Δscores {d_scores:.2e} "
            f"/ idx_eq {same_idx}（{prov}）"
        )

    return (
        {
            "logits": got_logits.float().contiguous(),
            "scores": got_scores.float().contiguous(),
            "indices": got_index.float().contiguous(),
        },
        prov,
    )


if __name__ == "__main__":
    run(test)
