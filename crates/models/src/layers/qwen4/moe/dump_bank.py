#!/usr/bin/env python3
"""把 Qwen4 官方 checkpoint 的 routed expert **拼成 bank 原始字节**，喂 GPU 探针。

用途：`crates/kernels/tests/moe_expert_real_bank_probe.rs` 的**真权重**门。
合成数据门（`moe_expert_gemm_probe`）证明算术；本脚本产出的真字节证明
**bank 布局 + 128×128 块缩放网格**与 checkpoint 一致（例如 scale 张量若被
转置，合成数据永远抓不到）。

产出（`--out` 目录）：

```text
meta.json          {layer, experts, hidden, intermediate}
gate.bin           [E*I, H]   u8   (e4m3 位模式，expert 主序)
gate_scale.bin     [E*I/128, H/128] f32
up.bin / up_scale.bin
down.bin           [E*H, I]   u8
down_scale.bin     [E*H/128, I/128] f32
```

跑法（awq-forge 的 venv 带 torch + safetensors）：

```bash
cd packages/owl/tools/awq-forge
PYTHONPATH= .venv/bin/python \
  ../../../owl-worktrees/qwen4-35b-a3b/crates/models/src/layers/qwen4/moe/dump_bank.py \
  --ckpt ../../../../models/Qwen/Qwen4-35B-A3B-FP8 \
  --layer 0 --experts 4 --out /tmp/qwen4_bank
```
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open


def load_cfg(ckpt: Path) -> dict:
    with open(ckpt / "config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    t = cfg.get("text_config") or cfg
    return {
        "hidden": t["hidden_size"],
        "intermediate": t["moe_intermediate_size"],
        "experts": t["num_experts"],
    }


def read_weight_map(ckpt: Path) -> dict:
    idx = ckpt / "model.safetensors.index.json"
    if idx.exists():
        with open(idx, encoding="utf-8") as f:
            return json.load(f)["weight_map"]
    # 单文件 checkpoint
    return {}


def shard_of(ckpt: Path, wmap: dict, key: str) -> Path:
    if key in wmap:
        return ckpt / wmap[key]
    files = sorted(ckpt.glob("*.safetensors"))
    if len(files) == 1:
        return files[0]
    raise SystemExit(f"key {key} 不在 index，且不是单 shard checkpoint")


def read_u8(ckpt: Path, wmap: dict, key: str) -> torch.Tensor:
    path = shard_of(ckpt, wmap, key)
    with safe_open(str(path), framework="pt", device="cpu") as f:
        t = f.get_tensor(key)
    # F8_E4M3 → 原始字节（不解释数值）
    return t.contiguous().view(torch.uint8)


def read_f32(ckpt: Path, wmap: dict, key: str) -> torch.Tensor:
    path = shard_of(ckpt, wmap, key)
    with safe_open(str(path), framework="pt", device="cpu") as f:
        t = f.get_tensor(key)
    return t.to(torch.float32).contiguous()


def dump(out: Path, name: str, t: torch.Tensor) -> None:
    (out / name).write_bytes(t.numpy().tobytes())
    print(f"  {name:18s} {tuple(t.shape)}  {t.numel() * t.element_size() / 1e6:.1f} MB")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--experts", type=int, default=4)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()

    cfg = load_cfg(a.ckpt)
    wmap = read_weight_map(a.ckpt)
    e = min(a.experts, cfg["experts"])
    a.out.mkdir(parents=True, exist_ok=True)
    base = f"model.language_model.layers.{a.layer}.mlp.experts"

    print(f"[dump] layer={a.layer} experts={e} out={a.out}")
    for proj in ("gate_proj", "up_proj", "down_proj"):
        w = torch.cat(
            [read_u8(a.ckpt, wmap, f"{base}.{i}.{proj}.weight") for i in range(e)], dim=0
        )
        s = torch.cat(
            [read_f32(a.ckpt, wmap, f"{base}.{i}.{proj}.weight_scale_inv") for i in range(e)],
            dim=0,
        )
        short = proj.replace("_proj", "")
        dump(a.out, f"{short}.bin", w)
        dump(a.out, f"{short}_scale.bin", s)

    meta = {
        "layer": a.layer,
        "experts": e,
        "hidden": cfg["hidden"],
        "intermediate": cfg["intermediate"],
    }
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"[dump] meta = {meta}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
