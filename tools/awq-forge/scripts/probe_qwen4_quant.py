#!/usr/bin/env python3
"""Qwen4 routed-expert 量化方案对照探针（纯权重，不需要参考前向）。

对比的臂：

  rtn_g32 / rtn_g128      当前产物：min-max RTN，g32/g128，asym
  mse_g32 / mse_g128      per-group MSE observer：在 min-max 基础上搜索
                          scale 收缩因子（[1.0 .. 0.5]），取组内 MSE 最小
  sym_g32 / sym_g128      对称量化（q ∈ [-8,7]，无 zp）——仅作误差参照，
                          owl 的 AWQ 臂是 asym

指标：相对 Frobenius、SQNR(dB)。按 projection / layer 聚合。

用法：

  uv run python scripts/probe_qwen4_quant.py \
    --source ../../../../models/Qwen/Qwen4-35B-A3B-FP8 \
    --layers 0,3,20,39 --experts 0,1,64,128,255 \
    --out /tmp/qwen4-quant-probe.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_qwen4_moe_awq import dequant_block_fp8  # noqa: E402

FACTORS = (1.0, 0.97, 0.94, 0.90, 0.86, 0.82, 0.78, 0.74, 0.70, 0.65, 0.60, 0.55, 0.50)


def _stats(w: torch.Tensor, wd: torch.Tensor) -> tuple[float, float]:
    err = (wd - w).norm()
    ref = w.norm()
    rel = (err / ref).item() if ref > 0 else 0.0
    sqnr = (20.0 * math.log10((ref / err).item())) if err > 0 else float("inf")
    return rel, sqnr


def _grouped(w: torch.Tensor, g: int) -> torch.Tensor:
    out_dim, in_dim = w.shape
    if in_dim % g != 0:
        raise ValueError(f"in_dim {in_dim} 不能被 {g} 整除")
    return w.view(out_dim, in_dim // g, g)


def rtn_asym(w: torch.Tensor, g: int) -> torch.Tensor:
    x = _grouped(w, g)
    mn, mx = x.amin(-1), x.amax(-1)
    scale = ((mx - mn) / 15.0).to(torch.bfloat16).to(torch.float32)
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    zp = torch.round(-mn / scale).clamp(0, 15)
    q = torch.round(x / scale.unsqueeze(-1) + zp.unsqueeze(-1)).clamp(0, 15)
    return ((q - zp.unsqueeze(-1)) * scale.unsqueeze(-1)).view_as(w)


def mse_asym(w: torch.Tensor, g: int) -> torch.Tensor:
    x = _grouped(w, g)
    mn, mx = x.amin(-1), x.amax(-1)
    base = (mx - mn) / 15.0
    best_mse = torch.full_like(base, float("inf"))
    best_scale = torch.ones_like(base)
    best_zp = torch.zeros_like(base)
    for f in FACTORS:
        scale = (base * f).to(torch.bfloat16).to(torch.float32)
        scale = torch.where(scale == 0, torch.ones_like(scale), scale)
        zp = torch.round(-mn / scale).clamp(0, 15)
        q = torch.round(x / scale.unsqueeze(-1) + zp.unsqueeze(-1)).clamp(0, 15)
        deq = (q - zp.unsqueeze(-1)) * scale.unsqueeze(-1)
        mse = (deq - x).pow(2).sum(-1)
        better = mse < best_mse
        best_mse = torch.where(better, mse, best_mse)
        best_scale = torch.where(better, scale, best_scale)
        best_zp = torch.where(better, zp, best_zp)
    q = torch.round(x / best_scale.unsqueeze(-1) + best_zp.unsqueeze(-1)).clamp(0, 15)
    return ((q - best_zp.unsqueeze(-1)) * best_scale.unsqueeze(-1)).view_as(w)


def rtn_sym(w: torch.Tensor, g: int) -> torch.Tensor:
    x = _grouped(w, g)
    amax = x.abs().amax(-1)
    scale = (amax / 7.0).to(torch.bfloat16).to(torch.float32)
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    q = torch.round(x / scale.unsqueeze(-1)).clamp(-8, 7)
    return (q * scale.unsqueeze(-1)).view_as(w)


SCHEMES = {
    "rtn_g32": lambda w: rtn_asym(w, 32),
    "mse_g32": lambda w: mse_asym(w, 32),
    "rtn_g128": lambda w: rtn_asym(w, 128),
    "mse_g128": lambda w: mse_asym(w, 128),
    "sym_g32": lambda w: rtn_sym(w, 32),
    "sym_g128": lambda w: rtn_sym(w, 128),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--layers", default="0,3,20,39")
    ap.add_argument("--experts", default="0,1,64,128,255")
    ap.add_argument("--projs", default="gate_proj,up_proj,down_proj")
    ap.add_argument("--schemes", default="rtn_g32,mse_g32,rtn_g128,mse_g128,sym_g32,sym_g128")
    ap.add_argument("--out", default="/tmp/qwen4-quant-probe.json")
    args = ap.parse_args()

    src = Path(args.source).expanduser().resolve()
    idx = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    experts = [int(x) for x in args.experts.split(",") if x.strip()]
    projs = [x for x in args.projs.split(",") if x.strip()]
    schemes = [x for x in args.schemes.split(",") if x.strip()]

    rows: list[dict] = []
    for layer in layers:
        for expert in experts:
            for proj in projs:
                stem = f"model.language_model.layers.{layer}.mlp.experts.{expert}.{proj}"
                wkey, skey = stem + ".weight", stem + ".weight_scale_inv"
                if wkey not in idx:
                    continue
                with safe_open(str(src / idx[wkey]), framework="pt") as st:
                    w8 = st.get_tensor(wkey)
                    s8 = st.get_tensor(skey)
                w = dequant_block_fp8(w8, s8)
                out_dim, in_dim = w.shape
                for name in schemes:
                    fn = SCHEMES[name]
                    wd = fn(w)
                    rel, sqnr = _stats(w, wd)
                    rows.append(
                        {
                            "layer": layer,
                            "expert": expert,
                            "proj": proj,
                            "scheme": name,
                            "out": out_dim,
                            "in": in_dim,
                            "rel": rel,
                            "sqnr": sqnr,
                        }
                    )
                print(
                    f"[{layer:2d}/{expert:3d}/{proj:9s}] "
                    + "  ".join(
                        f"{r['scheme']}={r['rel']:.4f}"
                        for r in rows[-len(schemes) :]
                    ),
                    flush=True,
                )

    def agg(key: str, xs: list[float]) -> dict:
        xs = sorted(xs)
        return {
            "n": len(xs),
            "mean": sum(xs) / len(xs),
            "p50": xs[len(xs) // 2],
            "p90": xs[int(len(xs) * 0.9)],
            "min": xs[0],
            "max": xs[-1],
        }

    report: dict = {"source": str(src), "layers": layers, "experts": experts, "schemes": {}}
    print("\n=== scheme aggregate (relative Frobenius) ===")
    for name in schemes:
        xs = [r["rel"] for r in rows if r["scheme"] == name]
        a = agg("rel", xs)
        report["schemes"][name] = {
            "rel": a,
            "by_proj": {},
            "by_layer": {},
        }
        for proj in projs:
            ys = [r["rel"] for r in rows if r["scheme"] == name and r["proj"] == proj]
            if ys:
                report["schemes"][name]["by_proj"][proj] = agg("rel", ys)
        for layer in layers:
            ys = [r["rel"] for r in rows if r["scheme"] == name and r["layer"] == layer]
            if ys:
                report["schemes"][name]["by_layer"][str(layer)] = agg("rel", ys)
        print(f"  {name:10s} n={a['n']:4d} mean={a['mean']:.4f} p50={a['p50']:.4f} p90={a['p90']:.4f} max={a['max']:.4f}")

    Path(args.out).write_text(json.dumps(report, indent=1))
    print(f"\nreport: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
