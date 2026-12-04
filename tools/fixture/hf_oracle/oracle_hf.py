#!/usr/bin/env python
"""HF 参考 oracle(双臂对照):同一份 ids,贪心 N 步,逐步落 top-K(id/值/piece)。

臂 = **权重 dtype × residual dtype** 的受控矩阵:

    ref      fp16 权重 + fp32 residual   ← 上游 modeling 原样(`inputs_embeds.float()`)
    fp16res  fp16 权重 + fp16 residual   ← 只改那一行,模拟引擎的 F16 residual 执行
    bf16     bf16 权重 + fp32 residual   ← 发版 dtype

`fp16res` 臂不改 norm/rope/gate/softmax 的 fp32 内部计算,所以它是
**单变量对照**:如果 ref 与 fp16res 逐 token 一致,那么"引擎分叉是 residual
精度造成的"这一归因当场否证(Spark 2026-12-03 案就是这么破的)。

变体目录 = 符号链接原快照 + 打补丁的 `modeling_*.py`(权重零拷贝)。

前置:一个装了 torch + transformers 的环境(工作区惯例 `/tmp/spark-oracle`
或任何带 transformers≥4.57 的 venv),模型快照需含 `auto_map`(remote code)。
"""
import argparse
import json
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from redact import show  # noqa: E402

# 单行补丁锚点(上游 modeling 的 residual 提升处);换模型快照时要同步
PATCH_FROM = "        hidden_states = inputs_embeds.float()"
PATCH_TO = "        hidden_states = inputs_embeds.to(self.embedding.weight.dtype)"


def variant_dir(src: str, fp16_residual: bool) -> str:
    if not fp16_residual:
        return src
    d = "/tmp/hf-oracle-variant-fp16res"
    os.makedirs(d, exist_ok=True)
    for f in os.listdir(src):
        dst = os.path.join(d, f)
        if os.path.lexists(dst):
            os.remove(dst)
        if f.startswith("modeling_") and f.endswith(".py"):
            body = open(os.path.join(src, f), encoding="utf-8").read()
            if PATCH_FROM not in body:
                raise SystemExit(f"补丁锚点不在 {f} —— 该快照不适用 fp16res 臂")
            open(dst, "w", encoding="utf-8").write(body.replace(PATCH_FROM, PATCH_TO))
        else:
            os.symlink(os.path.join(src, f), dst)
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="HF 快照目录(含 config/tokenizer/modeling_*)")
    ap.add_argument("--arm", required=True, choices=["ref", "fp16res", "bf16"])
    ap.add_argument("--tags", required=True, help="逗号分隔;ids=<outdir>/owl-<tag>-ids.json")
    ap.add_argument("--outdir", default="/tmp")
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--topk", type=int, default=16)
    args = ap.parse_args()

    fp16_res = args.arm == "fp16res"
    wdt = torch.bfloat16 if args.arm == "bf16" else torch.float16
    mdir = variant_dir(args.src, fp16_res)
    print(
        f"[oracle] arm={args.arm} dir={mdir} weights={wdt} "
        f"residual={'fp32' if not fp16_res else 'weights-dtype'}",
        flush=True,
    )
    tok = AutoTokenizer.from_pretrained(args.src, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        mdir,
        trust_remote_code=True,
        torch_dtype=wdt,
        attn_implementation="eager",
        device_map="cuda:0",
    )
    model.eval()

    for tag in args.tags.split(","):
        ids = json.load(open(os.path.join(args.outdir, f"owl-{tag}-ids.json")))
        with torch.no_grad():
            out = model.generate(
                torch.tensor([ids], device="cuda:0"),
                max_new_tokens=args.steps,
                do_sample=False,
                output_scores=True,
                return_dict_in_generate=True,
                use_cache=True,
            )
        gen = out.sequences[0, len(ids):].tolist()
        steps = []
        for i, sc in enumerate(out.scores):
            v, idx = torch.topk(sc[0].float(), args.topk)
            steps.append(
                {
                    "step": i,
                    "chosen": int(idx[0]),
                    "chosen_piece": tok.decode([int(idx[0])], skip_special_tokens=False),
                    "top": [
                        [int(t), round(float(x), 5), tok.decode([int(t)], skip_special_tokens=False)]
                        for x, t in zip(v.tolist(), idx.tolist())
                    ],
                }
            )
        path = os.path.join(args.outdir, f"oracle-{tag}-{args.arm}.json")
        json.dump(
            {"arm": args.arm, "n_prompt": len(ids), "gen": gen, "steps": steps},
            open(path, "w"),
            ensure_ascii=False,
            indent=1,
        )
        text = "".join(tok.decode([g], skip_special_tokens=False) for g in gen)
        print(f"  [{tag}] n={len(ids)} -> {show(text)!r}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
