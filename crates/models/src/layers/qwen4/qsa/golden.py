#!/usr/bin/env python3
"""Qwen4 QSA tiny-config golden generator（HF 5.26 官方实现）。

用途：用官方 `transformers/models/qwen4_moe` 的
`Qwen4MoeTextQSAIndexer` / `Qwen4MoeTextAttention` 在一个 tiny config 上
生成 golden 向量，喂给 `crates/models/src/layers/qwen4_qsa/reference.rs` 的
`hf_tiny_golden_*` 测试。纯 CPU、无权重文件、无模板。

运行（本机临时面；不污染 awq-forge 的 5.21）：

    cd packages/owl/tools/awq-forge
    uv pip install --target /tmp/tf526 transformers==5.26.0
    PYTHONPATH=/tmp/tf526 .venv/bin/python ../qwen4_qsa_golden.py

tiny config（与 Qwen4-35B-A3B 同构，只缩尺寸）：

    hidden 32; idx_heads 2; idx_kv_heads 1; idx_dim 8; compress 4; budget 8
    rotary_dim 4; attention heads 4 / kv 2 / head_dim 8; T=8

生成物：本目录下的 `qwen4_qsa_golden.json`（**生成物不入库**；
`qsa_ref.rs` 的 golden 测试运行时读它，缺文件则 skip）。
"""

from __future__ import annotations

import json
import math
import types
from pathlib import Path

import torch
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextAttention,
    Qwen4MoeTextQSAIndexer,
    apply_rotary_pos_emb,
    eager_attention_forward,
)

H = 32
T = 8
IDX_HEADS = 2
IDX_KV_HEADS = 1
IDX_DIM = 8
COMPRESS = 4
BUDGET = 8
ROTARY = 4
HEADS = 4
KV_HEADS = 2
HEAD_DIM = 8
THETA = 1e6

OUT = Path(__file__).resolve().parent / "qwen4_qsa_golden.json"


def fill(p: torch.Tensor, mod: int = 23, offset: int = 11, scale: float = 0.01) -> None:
    with torch.no_grad():
        p.copy_(
            torch.arange(p.numel(), dtype=torch.float32)
            .remainder(mod)
            .sub(offset)
            .mul(scale)
            .reshape(p.shape)
        )


def rope_tables(n: int, rotary: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    half = rotary // 2
    cos = torch.zeros(n, rotary)
    sin = torch.zeros(n, rotary)
    for t in range(n):
        for j in range(half):
            angle = t * (theta ** (-2.0 * j / rotary))
            c, s = math.cos(angle), math.sin(angle)
            cos[t, j] = c
            cos[t, j + half] = c
            sin[t, j] = s
            sin[t, j + half] = s
    return cos.unsqueeze(0), sin.unsqueeze(0)


def r(v: torch.Tensor) -> list:
    """f32 → JSON（8 位小数；测试容差 1e-4）。"""
    return [[round(float(x), 8) for x in row] for row in v.reshape(v.shape[0], -1).tolist()]


def nested(v: torch.Tensor) -> list:
    return json.loads(json.dumps(v.tolist(), default=float))


def main() -> int:
    torch.manual_seed(20261204)
    torch.set_grad_enabled(False)

    cfg = types.SimpleNamespace(
        hidden_size=H,
        rms_norm_eps=1e-6,
        indexer_n_heads=IDX_HEADS,
        indexer_kv_heads=IDX_KV_HEADS,
        indexer_head_dim=IDX_DIM,
        indexer_budget=BUDGET,
        indexer_compress_ratio=COMPRESS,
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        attention_bias=False,
        attention_dropout=0.0,
    )

    hidden = (
        torch.arange(T * H, dtype=torch.float32)
        .remainder(29)
        .sub(14)
        .mul(0.05)
        .reshape(1, T, H)
    )
    cos, sin = rope_tables(T, ROTARY, THETA)
    mask = torch.arange(0, T + 1, dtype=torch.long).unsqueeze(0)

    # ---- indexer ----
    idx = Qwen4MoeTextQSAIndexer(cfg, layer_idx=3).eval()
    for p in idx.parameters():
        fill(p)
    selection = idx(hidden, (cos, sin), mask, cache=None)  # [1,T,width]

    qk = idx.index_qk_proj(hidden)
    q, k = torch.split(qk, [IDX_HEADS * IDX_DIM, IDX_KV_HEADS * IDX_DIM], dim=-1)
    q = idx.q_layernorm(q.reshape(1, T, IDX_HEADS, IDX_DIM))
    q = apply_rotary_pos_emb(q, cos=cos, sin=sin, unsqueeze_dim=2)
    k_raw = k.reshape(1, T, IDX_KV_HEADS, IDX_DIM).squeeze(2)

    # group 压缩（与 indexer.forward 内部同序：mean → k_layernorm → group 首 token RoPE）
    from transformers.models.qwen4_moe.modeling_qwen4_moe import prepare_compression_groups

    states = torch.cat((k_raw, cos.expand(1, -1, -1), sin.expand(1, -1, -1)), dim=-1)
    groups, _tail = prepare_compression_groups(states, mask, group_size=COMPRESS, tail=None)
    keys, cos_g, sin_g = groups.split([IDX_DIM, ROTARY, ROTARY], dim=-1)
    group_keys = idx.k_layernorm(keys.float().mean(dim=2))
    group_keys = apply_rotary_pos_emb(
        group_keys.unsqueeze(2),
        cos=cos_g[:, :, 0],
        sin=sin_g[:, :, 0],
        unsqueeze_dim=2,
    ).squeeze(2)

    scores = torch.matmul(q.float(), group_keys.transpose(-1, -2).float().unsqueeze(1))
    scores = scores.relu().sum(dim=-2) / math.sqrt(IDX_DIM)

    # ---- attention ----
    attn = Qwen4MoeTextAttention(cfg, layer_idx=3).eval()
    for p in attn.parameters():
        fill(p, mod=19, offset=9, scale=0.01)

    q_gate = attn.q_proj(hidden).view(1, T, -1, HEAD_DIM * 2)
    q_attn, gate = torch.chunk(q_gate, 2, dim=-1)
    gate = gate.reshape(1, T, -1)
    q_attn = attn.q_norm(q_attn).transpose(1, 2)
    k_attn = attn.k_norm(attn.k_proj(hidden).view(1, T, -1, HEAD_DIM)).transpose(1, 2)
    v_attn = attn.v_proj(hidden).view(1, T, -1, HEAD_DIM).transpose(1, 2)
    q_attn, k_attn = apply_rotary_pos_emb(q_attn, k_attn, cos, sin)

    # additive mask：选中 token 0，其余 -inf（选择本身已 causal）
    additive = torch.full((1, 1, T, T), float("-inf"))
    for t in range(T):
        for idx_t in selection[0, t].tolist():
            if idx_t >= 0:
                additive[0, 0, t, idx_t] = 0.0
    attn_out, _ = eager_attention_forward(
        attn, q_attn, k_attn, v_attn, additive, scaling=HEAD_DIM**-0.5, dropout=0.0
    )
    attn_out = attn_out.reshape(1, T, -1) * torch.sigmoid(gate)

    payload = {
        "generated_by": "qwen4_qsa_golden.py / transformers 5.26.0 Qwen4Moe",
        "cfg": {
            "idx_heads": IDX_HEADS,
            "idx_kv_heads": IDX_KV_HEADS,
            "idx_dim": IDX_DIM,
            "compress": COMPRESS,
            "budget": BUDGET,
            "rotary_dim": ROTARY,
            "rms_eps": 1e-6,
            "n_heads": HEADS,
            "n_kv_heads": KV_HEADS,
            "head_dim": HEAD_DIM,
        },
        "n_tokens": T,
        "q_idx": nested(q[0]),
        "k_idx": nested(k_raw[0]),
        "k_norm_weight": [round(float(x), 8) for x in idx.k_layernorm.weight.tolist()],
        "cos": nested(cos[0]),
        "sin": nested(sin[0]),
        "group_keys": nested(group_keys[0]),
        "scores": nested(scores[0]),
        "selection": selection[0].tolist(),
        "attention": {
            "q": nested(q_attn[0].transpose(0, 1)),
            "k": nested(k_attn[0].transpose(0, 1)),
            "v": nested(v_attn[0].transpose(0, 1)),
            "gate": nested(gate[0]),
            "out": nested(attn_out[0]),
        },
    }
    OUT.write_text(json.dumps(payload, indent=1))
    print(f"[golden] {OUT}  selection width={selection.shape[-1]}")
    print("[golden] valid counts:", (selection[0] >= 0).sum(-1).tolist())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
