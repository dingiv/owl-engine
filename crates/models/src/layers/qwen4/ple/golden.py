#!/usr/bin/env python3
"""PLE (Qwen4Exp n-gram embedding) golden vectors.

This is a *faithful* Python port of the CPU path implemented by vLLM:

  vllm/models/qwen4_exp/nvidia/ngram_embedding.py :: Qwen4ExpNGramEmbedding
  vllm/models/qwen4_exp/common/ops/ple.py        :: ple_gate / ple_conv

The port deliberately keeps the exact integer arithmetic (splitmix64,
multiplicative-XOR hashing, floored modulo, EOS segment handling) and uses
float64 for the gate/conv math so that the Rust reference can be checked
against a stable oracle.  Bit-exact BF16/FP16 rounding is a *later* GPU gate.

Run:
    python3 crates/models/src/layers/qwen4/ple/golden.py > crates/models/tests/fixtures/ple_golden.json

The output is checked into the tree; regenerate only when the reference
semantics change (then review the diff by hand).
"""

from __future__ import annotations

import json
import math
import sys

MASK64 = (1 << 64) - 1
SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
SPLITMIX_M1 = 0xBF58476D1CE4E5B9
SPLITMIX_M2 = 0x94D049BB133111EB
PLE_LAYER_PRIME = 10007


def splitmix64(value: int) -> int:
    value = (value + SPLITMIX_GAMMA) & MASK64
    value = ((value ^ (value >> 30)) * SPLITMIX_M1) & MASK64
    value = ((value ^ (value >> 27)) * SPLITMIX_M2) & MASK64
    return (value ^ (value >> 31)) & MASK64


def is_prime_64(value: int) -> bool:
    if value < 2:
        return False
    for prime in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if value % prime == 0:
            return value == prime
    exponent = value - 1
    shifts = 0
    while exponent % 2 == 0:
        exponent //= 2
        shifts += 1
    for base in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if base % value == 0:
            continue
        witness = pow(base, exponent, value)
        if witness in (1, value - 1):
            continue
        for _ in range(shifts - 1):
            witness = pow(witness, 2, value)
            if witness == value - 1:
                break
        else:
            return False
    return True


def nth_prime_after(start: int, count: int) -> int:
    prime = int(start)
    for _ in range(count):
        candidate = prime + 1
        if candidate <= 2:
            prime = 2
            continue
        if candidate % 2 == 0:
            candidate += 1
        while not is_prime_64(candidate):
            candidate += 2
        prime = candidate
    return prime


def make_layer_multipliers(
    *, ngram_size: int, unigram_vocab_size: int, seed: int, ple_layer_id: int
) -> list[int]:
    max_multiplier = ((1 << 63) - 1) // unigram_vocab_size
    half_bound = max(1, max_multiplier // 2)
    base_seed = seed + PLE_LAYER_PRIME * ple_layer_id
    multipliers = []
    for index in range(ngram_size):
        value = base_seed + SPLITMIX_GAMMA * (index + 1)
        multipliers.append(2 * (splitmix64(value) % half_bound) + 1)
    return multipliers


def make_vocab_layout(
    *, ngram_vocab_size_base: int, ngram_heads: int, ple_layer_id: int
) -> tuple[list[int], list[int], int]:
    sizes: list[int] = []
    offsets: list[int] = []
    offset = 0
    for local_head in range(ngram_heads):
        global_head = ple_layer_id * ngram_heads + local_head
        size = nth_prime_after(ngram_vocab_size_base - 1, global_head + 1)
        sizes.append(size)
        offsets.append(offset)
        offset += size
    return sizes, offsets, offset


def shift_precompute(tokens: list[list[int]], eos: int):
    batch = len(tokens)
    seq_len = len(tokens[0])
    positions = list(range(seq_len))
    previous_eos_inclusive = []
    for row in tokens:
        eos_positions = [p if tok == eos else -1 for p, tok in zip(positions, row)]
        acc = []
        best = -1
        for p in eos_positions:
            best = max(best, p)
            acc.append(best)
        previous_eos_inclusive.append(acc)
    previous_eos = [[-1] + row[:-1] for row in previous_eos_inclusive]
    position_in_segment = [
        [positions[c] - previous_eos[r][c] - 1 for c in positions]
        for r in range(batch)
    ]
    return positions, position_in_segment


def shift_apply(tokens, positions, position_in_segment, shift, eos):
    if shift == 0:
        return tokens
    out = []
    for r, row in enumerate(tokens):
        new_row = []
        for c in range(len(row)):
            source = positions[c] - shift
            valid = source >= 0 and position_in_segment[r][c] >= shift
            new_row.append(row[source] if valid else eos)
        out.append(new_row)
    return out


def compute_ngram_ids(tokens, qsl, context, *, ngram_size, heads_per_ngram,
                      multipliers, head_sizes, head_offsets, eos):
    """Port of Qwen4ExpNGramEmbedding.compute_ngram_ids (CPU path)."""
    flat = [tok for row in tokens for tok in row]
    num_reqs = len(qsl) - 1
    num_tokens = len(flat)

    # packed[req][column] = token, eos elsewhere (vLLM uses [R, T_all]).
    packed = [[eos] * num_tokens for _ in range(num_reqs)]
    req_of = []
    col_of = []
    for pos in range(num_tokens):
        req = 0
        while req + 1 < len(qsl) and qsl[req + 1] <= pos:
            req += 1
        col = min(max(pos - qsl[req], 0), num_tokens - 1)
        packed[req][col] = flat[pos]
        req_of.append(req)
        col_of.append(col)

    ctx_len = len(context[0])
    ctx = [list(row[:ctx_len]) for row in context[:num_reqs]]
    rows = [ctx[r] + packed[r] for r in range(num_reqs)]

    positions, position_in_segment = shift_precompute(rows, eos)
    shifted = [rows]
    for shift in range(1, ngram_size):
        shifted.append(shift_apply(rows, positions, position_in_segment, shift, eos))

    adjusted = [c + ngram_size - 1 for c in col_of]
    blocks = []
    for ngram in range(2, ngram_size + 1):
        start = (ngram - 2) * heads_per_ngram
        end = start + heads_per_ngram
        ids = []
        for pos in range(num_tokens):
            r = req_of[pos]
            c = adjusted[pos]
            mixed = shifted[0][r][c] * multipliers[0]
            for index in range(1, ngram):
                mixed ^= shifted[index][r][c] * multipliers[index]
            # Python's % on a negative int is floored -> same as remainders<0
            # fix-up in the Triton kernel.
            row = [mixed % head_sizes[h] + head_offsets[h]
                   for h in range(start, end)]
            ids.append(row)
        blocks.append(ids)

    out = []
    for pos in range(num_tokens):
        out.append([v for block in blocks for v in block[pos]])
    return out


def rms_norm_branch(x, weight, eps):
    mean_sq = sum(v * v for v in x) / len(x)
    inv = 1.0 / math.sqrt(mean_sq + eps)
    return [v * inv * (1.0 + w) for v, w in zip(x, weight)]


def gate_case(H, HC, eps):
    # Deterministic pseudo-random values (no numpy/torch dependency).
    def vals(n, mul, seed):
        return [math.sin((i + 1) * mul + seed) * 0.75 for i in range(n)]

    T = 3
    key = [vals(HC * H, 0.37, r * 0.11) for r in range(T)]
    value = [vals(H, 0.53, r * 0.17 + 0.3) for r in range(T)]
    hidden = [vals(HC * H, 0.71, r * 0.19 + 0.7) for r in range(T)]
    nk = vals(HC * H, 0.23, 0.9)
    nq = vals(HC * H, 0.29, 1.1)
    ncw = vals(HC * H, 0.31, 1.3)

    gated = []
    normed = []
    for t in range(T):
        g_row = []
        n_row = []
        for branch in range(HC):
            off = branch * H
            k = key[t][off:off + H]
            q = hidden[t][off:off + H]
            k_n = rms_norm_branch(k, nk[off:off + H], eps)
            q_n = rms_norm_branch(q, nq[off:off + H], eps)
            dot = sum(a * b for a, b in zip(k_n, q_n))
            d = dot / math.sqrt(H)
            sign = -1.0 if d < 0 else (1.0 if d > 0 else 0.0)
            g = 1.0 / (1.0 + math.exp(-(sign * math.sqrt(max(abs(d), 1e-6)))))
            g_row.extend([g * v for v in value[t]])
            gated_branch = [g * v for v in value[t]]
            mean_sq = sum(v * v for v in gated_branch) / H
            inv = 1.0 / math.sqrt(mean_sq + eps)
            n_row.extend([v * inv * (1.0 + w)
                          for v, w in zip(gated_branch, ncw[off:off + H])])
        gated.append(g_row)
        normed.append(n_row)
    return {
        "H": H, "HC": HC, "eps": eps, "T": T,
        "key": key, "value": value, "hidden": hidden,
        "nk": nk, "nq": nq, "ncw": ncw,
        "expected_gated": gated, "expected_normed": normed,
    }


def conv_case():
    C, K, DIL, STATE = 8, 4, 3, 9
    T = 5
    state = [[math.sin(c * 0.13 + i * 0.29) * 0.5 for i in range(STATE)]
             for c in range(C)]
    x = [[math.cos(c * 0.17 + t * 0.41) * 0.7 for c in range(C)]
         for t in range(T)]
    w = [[0.1 + 0.03 * c + 0.02 * k for k in range(K)] for c in range(C)]
    out = []
    for t in range(T):
        row = []
        for c in range(C):
            acc = 0.0
            for k in range(K):
                h = t + DIL * k
                tap = state[c][h] if h <= STATE - 1 else x[h - STATE][c]
                acc += w[c][k] * tap
            row.append(acc * (1.0 / (1.0 + math.exp(-acc))))  # SiLU
        out.append(row)
    # state after the chunk = per-channel last STATE inputs
    after = []
    for c in range(C):
        seq = [state[c][i] for i in range(STATE)] + [x[t][c] for t in range(T)]
        after.append(seq[-STATE:])
    return {"C": C, "K": K, "DIL": DIL, "STATE": STATE, "T": T,
            "state": state, "x": x, "w": w, "expected": out, "state_after": after}


def main() -> None:
    cfg = {
        "ngram_size": 3,
        "heads_per_ngram": 2,
        "ngram_vocab_size_base": 17,
        "ple_layer_id": 0,
        "unigram_vocab_size": 32,
        "seed": 1234,
        "head_dim": 4,
        "eos_token_id": 0,
    }
    ngram_heads = (cfg["ngram_size"] - 1) * cfg["heads_per_ngram"]
    multipliers = make_layer_multipliers(
        ngram_size=cfg["ngram_size"],
        unigram_vocab_size=cfg["unigram_vocab_size"],
        seed=cfg["seed"],
        ple_layer_id=cfg["ple_layer_id"],
    )
    sizes, offsets, total = make_vocab_layout(
        ngram_vocab_size_base=cfg["ngram_vocab_size_base"],
        ngram_heads=ngram_heads,
        ple_layer_id=cfg["ple_layer_id"],
    )

    cases = [
        ("single_basic", [[5, 6, 7, 8]], [0, 4], [[3, 4]]),
        ("eos_in_current", [[5, 0, 7, 8]], [0, 4], [[3, 4]]),
        ("eos_in_context", [[5, 6, 7, 8]], [0, 4], [[3, 0]]),
        ("two_requests", [[1, 2, 3, 4, 5, 6]], [0, 3, 6],
         [[7, 8], [9, 10]]),
        ("all_eos_context", [[1, 2, 3]], [0, 3], [[0, 0]]),
        ("eos_at_first", [[0, 2, 3]], [0, 3], [[0, 0]]),
    ]
    id_cases = []
    for name, tokens, qsl, context in cases:
        expected = compute_ngram_ids(
            tokens, qsl, context,
            ngram_size=cfg["ngram_size"],
            heads_per_ngram=cfg["heads_per_ngram"],
            multipliers=multipliers,
            head_sizes=sizes,
            head_offsets=offsets,
            eos=cfg["eos_token_id"],
        )
        id_cases.append({
            "name": name,
            "tokens": tokens,
            "qsl": qsl,
            "context": context,
            "expected": expected,
        })

    out = {
        "source": "vllm/models/qwen4_exp/nvidia/ngram_embedding.py + common/ops/ple.py",
        "config": cfg,
        "layout": {
            "ngram_heads": ngram_heads,
            "multipliers": multipliers,
            "head_sizes": sizes,
            "head_offsets": offsets,
            "total_rows": total,
        },
        "id_cases": id_cases,
        "gate": gate_case(H=4, HC=2, eps=1e-6),
        "conv": conv_case(),
    }
    json.dump(out, sys.stdout, indent=2)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
