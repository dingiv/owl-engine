#!/usr/bin/env python3
"""XHToken/Spark-X2.6-4B-INT4 → owl 可装载布局（**零重算**整形，不做再量化）。

官方 INT4 是 compressed-tensors **mixed-precision**：

```text
group_0  pack-quantized W4 g32 非对称   self_attn.q_k_v_proj（融合 q|k|v）, mlp.*_proj
group_1  int-quantized  W8 channel-sym self_attn.out_proj
lm_head   int-quantized W8（separate_int8_lm_head，与 tied embedding 分开存）
ignore   g_proj / norms / embedding（BF16）
```

owl 现有的 AWQ 装载链吃的是「**分离 q/k/v + 统一 W4 CT**」，且 int8 只有
per-row 头一条路。故本脚本只做三种**逐字节可解释**的整形：

1. `q_k_v_proj` 的 CT 三件套按 out 行切开（q 4096 / k 1024 / v 1024；
   zero_point 的 out 维按 8 打包，三个边界都是 8 的倍数 ⇒ 行切即可，无位运算）；
2. `out_proj` 的 W8(I8 + per-channel f32 scale) 反量化回 BF16；
3. 丢弃独立的 `lm_head`（tied 模型用 `model.embedding`，引擎侧 `head_quant=off`）。

其余张量原样搬运（mlp 的 W4 块、g_proj、embedding、norms）。
**不做任何再量化/再标定**：W4 块与官方逐字节相同；out_proj 的反量化是
`q * s` 的精确还原（W8 只是官方为质量选的档）。

用法：

```bash
/tmp/spark-oracle/bin/python tools/awq-forge/scripts/reshape_spark_int4.py \
  --source models/XHToken/Spark-X2.6-4B-INT4 \
  --output models/XHToken/Spark-X2.6-4B-INT4-owl
```
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

# 融合 qkv 的三段 out 行（head_dim 256：q=16×256，k/v=4×256）
Q_ROWS = 16 * 256
KV_ROWS = 4 * 256
ZP_PACK = 8  # weight_zero_point 的 out 维每 int32 打包 8 行


def split_qkv(name: str, t: torch.Tensor, rows: list[int]) -> list[torch.Tensor]:
    """按 out 行切一段融合张量；zero_point 的 out 维是 /8 的打包行。

    `weight_shape` 是元数据 [out, in]（不是行表）⇒ 每段改写成 [rows_i, in]。
    """
    if name.endswith("weight_shape"):
        assert t.shape[0] == 2, (name, t.shape)
        return [
            torch.tensor([n, int(t[1])], dtype=t.dtype) for n in rows
        ]
    if name.endswith("weight_zero_point"):
        assert t.shape[0] == sum(rows) // ZP_PACK, (name, t.shape)
        bounds = [r // ZP_PACK for r in rows]
    else:
        assert t.shape[0] == sum(rows), (name, t.shape)
        bounds = rows
    out, start = [], 0
    for n in bounds:
        out.append(t[start : start + n].contiguous())
        start += n
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--file", default="model.safetensors")
    ap.add_argument("--head", choices=["tied", "q8"], default="tied",
                    help="tied = 丢弃独立 lm_head 用 tied 表；q8 = 反量化官方 int8 头并保持 untied（引擎 head_quant=rtn-int8-row 再压回 per-row int8）")
    args = ap.parse_args()

    src = Path(args.source).expanduser().resolve()
    out = Path(args.output).expanduser().resolve()
    if out.exists():
        raise SystemExit(f"output already exists: {out}")
    out.mkdir(parents=True)

    w = load_file(src / args.file, device="cpu")
    print(f"[reshape] 读入 {len(w)} 张量", flush=True)

    dst: dict[str, torch.Tensor] = {}
    dropped = 0
    split_n = 0
    kept_i8_n = 0
    for k, v in w.items():
        if k.startswith("lm_head."):
            if args.head == "q8" and k == "lm_head.weight":
                # **官方 int8 原值直译**(2026-12-04):q8 头是 per-channel 对称
                # int8(MSE observer),直接落成引擎的 `i8q/i8s` 两键 —— 反量化成
                # bf16 再让引擎 RTN 压回 int8 = 两次舍入 + 640MiB 中间态,纯亏。
                sc = w["lm_head.weight_scale"]
                assert v.dtype == torch.int8 and sc.dtype == torch.float32
                dst["lm_head.i8q"] = v.contiguous()
                dst["lm_head.i8s"] = sc.to(torch.float32).contiguous()
                kept_i8_n += 1
            else:
                dropped += 1
            continue
        if k.endswith("self_attn.out_proj.weight"):
            # 官方是 W8（I8 × per-channel f32）⇒ **原值直译**成引擎的
            # `i8q/i8s` 两键（引擎 `QuantPlan::I8W` 直读，零重算）。
            s = w[k + "_scale"]
            assert v.dtype == torch.int8 and s.dtype == torch.float32
            dst[k[: -len("weight")] + "i8q"] = v.contiguous()
            dst[k[: -len("weight")] + "i8s"] = s.to(torch.float32).contiguous()
            kept_i8_n += 1
            continue
        if k.endswith("self_attn.out_proj.weight_scale"):
            continue  # 已折进 out_proj.i8s
        # CT 的 scales 在官方档里混用 BF16 / F32（down_proj 是 F32）；owl 的
        # CT 打包器只认 2 字节源（BF16/F16）⇒ 统一成 BF16（纯 dtype 归一，
        # 量化值不动；BF16 相对误差 ≤2^-8，对 W4 的 5~10% 量化误差可忽略）。
        if k.endswith(".weight_scale") and v.dtype == torch.float32:
            dst[k] = v.to(torch.bfloat16)
            continue
        # **不拆 QKV**（2026-12-04）:官方 `q_k_v_proj` 是 q|k|v 三段一个矩阵,
        # 引擎 `Attention` 的 fused arm 一次 GEMM + 切片（decode T=1 零拷贝）。
        # 拆成 q/k/v 三条 Linear 会让每层多两个 1.25MB 的小 GEMM。
        dst[k] = v

    # **不合并 MLP**（2026-12-04 定谳）：Spark 族的 MLP 是 `gate_proj`/`up_proj`
    # 两条 Linear（装载器确实要 `mlp.gate_proj.packed_raw`；`gate_up_proj`
    # 只属于 Qwen3.5 族）。早先版本顺手合并了 `gate_up_proj` 却**没删原键**
    # ⇒ 每层 28.9 MiB × 36 ≈ 1.02 GiB 的磁盘冗余，显存侧零收益（从不装载）。
    # 这里反过来：源若带 `gate_up_proj`（官方包的 targets 里有这个名字）就删掉。
    merged_n = 0
    for i in range(36):
        pre = f"model.layers.{i}.mlp"
        for suf in ("weight_packed", "weight_scale", "weight_zero_point", "weight_shape"):
            dst.pop(f"{pre}.gate_up_proj.{suf}", None)
        if f"{pre}.gate_proj.weight_packed" in dst:
            merged_n += 1

    # **不落 q_norm/k_norm**(2026-12-04):官方 Spark 没有 qk-norm(模型代码与
    # 权重都没有)。早先为了满足 AwqSource 的键面声明落了 `ones`,但 `from_ckpt`
    # 的键面探测会因此把 `qk_norm` 判成 true ⇒ 前向多跑两次 RMSNorm
    # (gamma=1 也不是恒等)。现在 `Attention::layout` 只在 qk_norm 时声明,
    # 这里就什么都不用造。

    save_file(dst, str(out / "model.safetensors"))
    print(
        f"[reshape] 写出 {len(dst)} 张量；qkv 拆分 {split_n} 张、"
        f"int8 原值直译 {kept_i8_n} 张（out_proj + lm_head）、"
        f"MLP 保持 gate/up 双 Linear（{merged_n} 层，删掉未消费的 gate_up_proj）、丢弃 lm_head {dropped} 张",
        flush=True,
    )

    # 其余文件原样复制（配置/分词器/模板等）；不复制官方权重文件
    for p in src.iterdir():
        if p.is_file() and p.name != args.file:
            shutil.copy2(p, out / p.name)

    # **tie 归一**：官方 INT4 的 config 写 `tie_word_embeddings: false`
    # （量化器把 lm_head 独立存成 int8）；本整形丢弃了那份 lm_head、头回到
    # `model.embedding`，所以这里必须写回 true，否则引擎会按 untied 建头 →
    # 向源要 `lm_head.weight`（缺键）。基线 BF16 源本来就是 tied。
    cfg_p = out / "config.json"
    cfg = json.loads(cfg_p.read_text())
    cfg["tie_word_embeddings"] = args.head == "tied"
    cfg_p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n")
    # 记录来源与整形方式（装载报告可追溯）
    (out / "OWL_RESHAPE.json").write_text(
        json.dumps(
            {
                "source": str(src),
                "ops": [
                    "q_k_v_proj -> q_proj/k_proj/v_proj (out rows 4096/1024/1024; zp rows /8)",
                    "out_proj W8 I8*scale -> i8q/i8s (native int8 passthrough, no re-quant)",
                    "keep mlp.gate_proj/up_proj as two Linears (Spark family); drop unused gate_up_proj if present",
                    "keep separate lm_head (official tie_word_embeddings=false)",
                    f"config.tie_word_embeddings = {args.head == 'tied'}",
                    "head: official int8 lm_head -> i8q/i8s (native int8 passthrough)" if args.head == "q8" else "head: tied embedding",
                    "no q_norm/k_norm keys (Spark has no qk-norm; layout declares them only when qk_norm)",
                ],
                "requantized": False,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
