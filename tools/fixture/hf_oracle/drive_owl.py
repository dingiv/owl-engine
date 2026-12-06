#!/usr/bin/env python
"""owl 侧采样器:发一轮请求 → 取 `[probes] prompt_dump` 的渲染件 → 取 owl 真实 ids
→ 从服务日志解析逐步 top-K,落三份可机读文件。

与 `oracle_hf.py` / `diff_steps.py` 配套(跨实现数值对拍三件套)。

服务端开关:
    --log-level debug --set probes.logit_dump=/tmp/ld.jsonl \
    --set probes.debug=true --set probes.dflash_probe=true --set probes.prompt_dump=true

只有 `logit_dump` 能给 **id 级**证据(`--logit-dump` 指同一个路径);
不开则退化成 `logits-dump` 的 piece + 2 位小数(只能看不能算)。

落盘(路径 = `<outdir>/<tag>-*.json`,outdir 缺省 /tmp):
    <tag>-ids.json    owl 实际编码用的 token ids(喂给 HF,消掉分词差异)
    <tag>-steps.json  每步 top-K(带 `ids` = id 级口径;只有 `top` = piece 退化)
    <tag>-resp.json   HTTP 摘要(文本已脱敏)

⚠️ 步号语义:`logits-dump` 的 `sN` = 第 N+1 个生成 token 的 logits
(`s0` 由 prefill 末行给,来自 `pf-probe`;`s1..s15` 来自 decode 图槽)。
"""
import argparse
import glob
import json
import os
import re
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from redact import show  # noqa: E402

DEFAULT_SENT = "The quick brown fox jumps over the lazy dog. "
DEFAULT_QUESTION = "Write a short paragraph about the animal mentioned in the text."


def post(api: str, path: str, payload: dict, timeout: int = 900) -> dict:
    req = urllib.request.Request(
        api + path,
        data=json.dumps(payload).encode(),
        headers={"content-type": "application/json"},
    )
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def parse_probes(log_path: str, offset: int) -> dict:
    """从日志新增部分解析 `pf-probe`(步 0)与 `logits-dump`(步 ≥1)。"""
    with open(log_path, "rb") as f:
        f.seek(offset)
        chunk = f.read().decode("utf-8", "replace")
    steps = {}
    # pf-probe 行格式(逐字对应 exec/prefill_chunk.rs 的 log_debug):
    #   boot{seq} argmax(top2)={id} gap={g} top=({id} {v1}) ({v2})
    m = re.search(
        r"\[pf-probe\].*?boot\d+ argmax\(top2\)=(\d+) gap=([-\d.]+) "
        r"top=\((\d+) ([\d.-]+)\) \(([\d.-]+)\)",
        chunk,
    )
    if m:
        steps["0"] = {
            "source": "pf-probe",
            "chosen": int(m.group(1)),
            # 只有 top-1 带 id;第二个候选只给值(够算 margin,不够做 rank 对照)
            "top": [
                {"id": int(m.group(3)), "value": float(m.group(4))},
                {"id": None, "value": float(m.group(5))},
            ],
        }
    for line in chunk.splitlines():
        dm = re.search(r"\[logits-dump\] t(\d+) s(\d+): (.*)", line)
        if not dm:
            continue
        cands = []
        for piece in dm.group(3).split(" | "):
            pm = re.match(r"([-\d.]+):'(.*)'$", piece, re.S)
            if pm:
                cands.append({"piece": pm.group(2), "value": float(pm.group(1))})
        if cands:
            steps[dm.group(2)] = {"source": "logits-dump", "turn": int(dm.group(1)), "top": cands}
    return steps


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://127.0.0.1:8138")
    ap.add_argument("--model", default="qwen3.8-27b-awq")
    ap.add_argument("--log", required=True, help="服务端日志文件(探针来源)")
    ap.add_argument("--outdir", default="/tmp")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--reps", type=int, default=60, help="填充句重复次数(≈10 tok/次)")
    ap.add_argument("--pad", type=int, default=0, help="填充 newline 数(1 个 = 1 token)")
    ap.add_argument("--sent", default=DEFAULT_SENT)
    ap.add_argument("--question", default=DEFAULT_QUESTION)
    ap.add_argument("--system", default="you are a helpful assistant.")
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument(
        "--logit-dump",
        default=None,
        help="服务端 [probes] logit_dump 的同一个路径(给了就走 **id 级**口径)",
    )
    ap.add_argument("--session", default=None)
    ap.add_argument("--thinking", action="store_true", help="不关思考通道(默认关)")
    args = ap.parse_args()

    out = lambda name: os.path.join(args.outdir, f"owl-{args.tag}{name}")  # noqa: E731
    dumps_before = set(glob.glob("/tmp/owl-prompt-*.txt"))
    log_off = os.path.getsize(args.log)
    ld_off = os.path.getsize(args.logit_dump) if args.logit_dump and os.path.exists(args.logit_dump) else 0

    # 注意:**不要 rstrip** —— pad 的 newline 串是精调 token 数的旋钮
    # (实测 1 个 = 1 token),去掉就把“阈值括号法”的精度弄没了。
    content = (
        "Here is a long text:\n\n" + args.sent * args.reps + "\n" * args.pad
        + "\n\n" + args.question
    )
    body = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": args.system},
            {"role": "user", "content": content},
        ],
        "max_tokens": args.max_tokens,
        "stream": False,
    }
    if not args.thinking:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    if args.session:
        body["session"] = args.session

    t0 = time.time()
    r = post(args.api, "/v1/chat/completions", body)
    dt = time.time() - t0
    msg = r["choices"][0]["message"]
    usage = r.get("usage", {})
    json.dump(
        {
            "text": show(msg.get("content") or ""),
            "reasoning": show(msg.get("reasoning_content") or ""),
            "usage": usage,
            "seconds": round(dt, 2),
            "finish": r["choices"][0].get("finish_reason"),
        },
        open(out("-resp.json"), "w"),
        ensure_ascii=False,
        indent=1,
    )
    print(f"[owl] {usage} wall={dt:.2f}s -> {show((msg.get('content') or '')[:80])!r}")

    new = sorted(set(glob.glob("/tmp/owl-prompt-*.txt")) - dumps_before, key=os.path.getmtime)
    if not new:
        print("[owl] ✗ 没有 prompt-dump:起服务时加 --set probes.prompt_dump=true", file=sys.stderr)
        return 2
    rendered = open(new[-1], encoding="utf-8").read()
    open(out("-prompt.txt"), "w", encoding="utf-8").write(rendered)
    ids = post(args.api, "/tokenize", {"prompt": rendered, "mode": "raw"})["tokens"]
    if usage.get("prompt_tokens") and len(ids) != usage["prompt_tokens"]:
        print(
            f"[owl] ✗ tokenize {len(ids)} != usage.prompt_tokens {usage['prompt_tokens']}"
            " —— 渲染件与引擎实际编码不一致,证据链断裂",
            file=sys.stderr,
        )
        return 3
    json.dump(ids, open(out("-ids.json"), "w"))
    print(f"[owl] prompt_tokens={len(ids)} dump={os.path.basename(new[-1])}")

    steps = parse_probes(args.log, log_off)
    if not steps:
        print(
            "[owl] ✗ 日志里没有探针输出:需要 --log-level debug + "
            "[probes] debug=true(步≥1)与 dflash_probe=true(步 0)",
            file=sys.stderr,
        )
        return 4
    # **id 级出口**(`[probes] logit_dump`):有就用它,piece 只当退化口径
    nids = 0
    if args.logit_dump and os.path.exists(args.logit_dump):
        with open(args.logit_dump, "rb") as f:
            f.seek(ld_off)
            for ln in f.read().decode("utf-8", "replace").splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    rec = json.loads(ln)
                except json.JSONDecodeError as e:
                    print(f"[owl] ✗ logit_dump 行解析失败({e}):{show(ln[:80])}", file=sys.stderr)
                    return 5
                k = str(rec["step"])
                ids = [(int(i), float(v)) for i, v in rec["top"]]
                st = steps.setdefault(k, {"source": "logit_dump", "top": []})
                st["ids"] = ids
                if rec["phase"] == "prefill":
                    st["chosen"] = ids[0][0]
                nids += 1
    json.dump(steps, open(out("-steps.json"), "w"), ensure_ascii=False, indent=1)
    print(
        f"[owl] 探针步数={len(steps)} 口径={'id' if nids else 'piece(未给 --logit-dump)'}"
        f" (步号 {sorted(steps, key=int)}) -> {out('-steps.json')}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
