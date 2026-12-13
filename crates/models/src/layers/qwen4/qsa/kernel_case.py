#!/usr/bin/env python3
"""Qwen4 QSA CUDA 验收 fixture（真实尺寸，T 缩短；HF 5.26 官方实现）。

与 `qwen4_qsa_golden.py` 的区别：几何用**真机尺寸**（hidden 2048、
indexer 4×128、QSA 16Q/2KV×256、rotary 64），只把 T 压到 32、budget 压到
64（width 67），让 GPU 核在真实 head_dim/GQA 形状上 bring-up，同时 fixture
保持几 MB 级。

输入全部是 **f16 可精确表示** 的值（先 round 到 f16 再落 JSON），这样
GPU f16 路径与 CPU f32 参考可以直接对拍。

运行：

    cd packages/owl/tools/awq-forge
    PYTHONPATH=/tmp/tf526 .venv/bin/python \
      ../../owl-worktrees/qwen4-35b-a3b/crates/models/src/layers/qwen4_qsa/kernel_case.py

输出：本目录下的 `qwen4_qsa_kernel_case.json`（**生成物不入库**，9 MB；
GPU 探针运行时读它，缺文件则 skip）。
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

H = 2048
T = 32
IDX_HEADS = 4
IDX_KV_HEADS = 1
IDX_DIM = 128
COMPRESS = 4
BUDGET = 16  # 4 groups；T=32 时 visible=8 ⇒ 真 top-k 截断 + -1 padding
ROTARY = 64
HEADS = 16
KV_HEADS = 2
HEAD_DIM = 256
THETA = 1e6

OUT = Path(__file__).resolve().parent / "qwen4_qsa_kernel_case.json"


def f16(v: torch.Tensor) -> torch.Tensor:
    return v.to(torch.float16).to(torch.float32)


def fill(p: torch.Tensor, mod: int = 23, offset: int = 11, scale: float = 0.01) -> None:
    with torch.no_grad():
        p.copy_(
            f16(
                torch.arange(p.numel(), dtype=torch.float32)
                .remainder(mod)
                .sub(offset)
                .mul(scale)
                .reshape(p.shape)
            )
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
    return f16(cos.unsqueeze(0)), f16(sin.unsqueeze(0))


def nested(v: torch.Tensor) -> list:
    # 不做十进制舍入：f16 输入的最短 f32 表示可保证 cast 回 f16 仍是原值。
    return json.loads(json.dumps(v.float().tolist()))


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

    hidden = f16(
        torch.arange(T * H, dtype=torch.float32)
        .remainder(59)
        .sub(29)
        .mul(0.02)
        .reshape(1, T, H)
    )
    cos, sin = rope_tables(T, ROTARY, THETA)
    mask = torch.arange(0, T + 1, dtype=torch.long).unsqueeze(0)

    # ---- indexer ----
    idx = Qwen4MoeTextQSAIndexer(cfg, layer_idx=3).eval()
    for p in idx.parameters():
        fill(p)
    selection = idx(hidden, (cos, sin), mask, cache=None)

    qk = idx.index_qk_proj(hidden)
    q, k = torch.split(qk, [IDX_HEADS * IDX_DIM, IDX_KV_HEADS * IDX_DIM], dim=-1)
    q = idx.q_layernorm(q.reshape(1, T, IDX_HEADS, IDX_DIM))
    q = apply_rotary_pos_emb(q, cos=cos, sin=sin, unsqueeze_dim=2)
    k_raw = k.reshape(1, T, IDX_KV_HEADS, IDX_DIM).squeeze(2)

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
        fill(p, mod=19, offset=9, scale=0.005)

    q_gate = attn.q_proj(hidden).view(1, T, -1, HEAD_DIM * 2)
    q_attn, gate = torch.chunk(q_gate, 2, dim=-1)
    gate = gate.reshape(1, T, -1)
    q_attn = attn.q_norm(q_attn).transpose(1, 2)
    k_attn = attn.k_norm(attn.k_proj(hidden).view(1, T, -1, HEAD_DIM)).transpose(1, 2)
    v_attn = attn.v_proj(hidden).view(1, T, -1, HEAD_DIM).transpose(1, 2)
    q_attn, k_attn = apply_rotary_pos_emb(q_attn, k_attn, cos, sin)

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
        "generated_by": "qwen4_qsa_kernel_case.py / transformers 5.26.0 Qwen4Moe",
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
        "k_norm_weight": nested(f16(idx.k_layernorm.weight)),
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
    OUT.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"[kernel-case] {OUT}  {OUT.stat().st_size / 1e6:.2f} MB")
    print("[kernel-case] valid counts:", (selection[0] >= 0).sum(-1).tolist())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
