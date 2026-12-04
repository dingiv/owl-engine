#!/usr/bin/env python
"""owl `*-steps.json` × HF `oracle-*.json` 对齐比较(纯 stdlib,零 GPU)。

两种口径:

    summary  每个 tag 一行:首个分叉步 / 分叉前 maxΔ / 分叉处两侧 margin
             → 看"误差随什么变量跳变"(阈值括号法用它)
    table    一个 tag 逐步一行:双方 top-1 与 margin + 共有候选 maxΔ
             → 看"误差在哪些步、多大"(静默点预言用它)

**口径自动选**：owl 步里带 `ids`(服务端开了 `[probes] logit_dump` 且 `drive_owl.py
--logit-dump` 收过) ⇒ 走 **id 级**严格对照；只有 `top`(piece + 2 位小数) ⇒ 退化
成 piece 匹配，行首 `[口径=piece]` 会明写，别拿它的尾候选值当准。

判据口径(务必记住,否则会误读):
  - **分叉之后的 maxΔ 无意义**：前缀已经不同，共有候选是巧合。
    `summary` 只统计分叉**之前**的 maxΔ；`table` 里 `nsh` 骤降就是这个信号。
  - 首 token(步 0)：`logit_dump` 给的是 id 级 top-32(含 chosen)；
    没开的话只剩 `pf-probe` 的 top-2 值 + top-1 id。
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from redact import show  # noqa: E402


def load(outdir: str, tag: str, arms):
    owl = json.load(open(os.path.join(outdir, f"owl-{tag}-steps.json")))
    n = len(json.load(open(os.path.join(outdir, f"owl-{tag}-ids.json"))))
    data = {a: json.load(open(os.path.join(outdir, f"oracle-{tag}-{a}.json"))) for a in arms}
    return n, owl, data


def owl_row(st):
    """→ (mode, [(key, value)…] 值降序)。mode = "id" | "piece"。

    容忍三种历史形态：`ids`(logit_dump) / `top[{piece,value}]`(logits-dump) /
    `top[{id,value}]`(pf-probe 的步 0，只有 top-1 带 id)。
    """
    if "ids" in st:
        return "id", [(int(i), float(v)) for i, v in st["ids"]]
    out = []
    for c in st.get("top", []):
        if "piece" in c:
            out.append((c["piece"], float(c["value"])))
        elif c.get("id") is not None:
            out.append((f"id{c['id']}", float(c["value"])))
    return "piece", out


def body_mode(rows):
    """口径由 decode 步(i≥1)决定；步 0 形态历史不一，不参与判口径。"""
    body = [m for k, (m, _) in rows.items() if k >= 1]
    return "id" if body and all(m == "id" for m in body) else "piece"


def hf_row(st, mode):
    top = st["top"]  # [[id, val, piece], …]
    if mode == "id":
        return [(int(t), float(v)) for t, v, _ in top]
    return [(p, float(v)) for _, v, p in top]


def pick_of(step, mode):
    """该步的 argmax 键(HF 用 chosen；owl 用候选首位)。"""
    if mode == "id":
        return int(step["chosen"])
    return step["chosen_piece"]


def do_summary(args) -> int:
    print(
        f"{'tag':>8} {'n':>6} {'口径':>6} {'1st_diff':>9} {'pre_maxΔ':>9} {'@s0Δ':>7} | "
        + " | ".join(f"{a}: marg / pick" for a in args.arms)
        + " | owl: marg / top1"
    )
    for tag in args.tags.split(","):
        n, owl, A = load(args.outdir, tag, args.arms)
        ref = A[args.arms[0]]
        rows = {int(k): owl_row(v) for k, v in owl.items()}
        mode = body_mode(rows)
        fd, pre_max = None, 0.0
        for i in sorted(rows):
            if i >= len(ref["steps"]) or i == 0:
                continue
            m, cand = rows[i]
            op = dict(cand)
            hp = dict(hf_row(ref["steps"][i], m))
            shared = set(op) & set(hp)
            if shared:
                pre_max = max(pre_max, max(abs(op[k] - hp[k]) for k in shared))
            if pick_of(ref["steps"][i], m) != list(op)[0]:
                fd = i
                break
        s0 = ""
        if 0 in rows:
            m0, c0 = rows[0]
            if m0 == "id" and c0 and ref["steps"]:
                s0 = f"{c0[0][1] - ref['steps'][0]['top'][0][1]:+.4f}"
            elif ref["steps"]:
                s0 = f"{c0[0][1] - ref['steps'][0]['top'][0][1]:+.3f}" if c0 else ""
        row = f"{tag:>8} {n:>6} {mode:>6} {str(fd):>9} {pre_max:>9.3f} {s0:>7} | "
        for a in args.arms:
            if fd is None:
                row += f"{'match-all':>20} | "
                continue
            st = A[a]["steps"][fd]
            v = [c[1] for c in st["top"]]
            pk = show(str(pick_of(st, mode)))[:10]
            row += f"{v[0]-v[1]:>8.2f}/{pk:<9} | "
        if fd is not None:
            _, cand = rows[fd]
            vals = [val for _, val in cand]
            marg = vals[0] - vals[1] if len(vals) > 1 else float("nan")
            top1 = cand[0][0] if mode == "piece" else f"id{cand[0][0]}"
            row += f"{marg:>8.2f}/{show(str(top1))[:10]!r}"
        print(row)
    return 0


def do_table(args) -> int:
    n, owl, A = load(args.outdir, args.tag, args.arms)
    rows = {int(k): owl_row(v) for k, v in owl.items()}
    mode = body_mode(rows)
    print(f"[table] tag={args.tag} n_prompt={n} 口径={mode} arms={args.arms}")
    hdr = f"{'step':>4} | {'owl top1':>12} {'marg':>6} {'val':>8} |"
    for a in args.arms:
        hdr += f" {a + ' pick':>12} {'marg':>6} {'maxΔ':>7} {'nsh':>4} |"
    print(hdr)
    for i in sorted(rows):
        if i == 0:
            continue
        m, cand = rows[i]
        op = dict(cand)
        vals = [v for _, v in cand]
        omarg = vals[0] - vals[1] if len(vals) > 1 else float("nan")
        top1 = show(str(cand[0][0]))[:10] if m == "piece" else f"id{cand[0][0]}"
        line = f"{i:>4} | {top1:>12} {omarg:>6.2f} {vals[0]:>8.3f} |"
        for a in args.arms:
            st = A[a]["steps"][i]
            hp = dict(hf_row(st, m))
            shared = set(op) & set(hp)
            mx = max((abs(op[k] - hp[k]) for k in shared), default=float("nan"))
            hv = [c[1] for c in st["top"]]
            hm = hv[0] - hv[1] if len(hv) > 1 else float("nan")
            pk = show(str(pick_of(st, m)))[:10] if m == "piece" else f"id{pick_of(st, m)}"
            line += f" {pk:>12} {hm:>6.2f} {mx:>7.4f} {len(shared):>4} |"
        print(line)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="/tmp")
    ap.add_argument("--arms", nargs="+", default=["ref"])
    sub = ap.add_subparsers(dest="mode", required=True)
    s = sub.add_parser("summary")
    s.add_argument("--tags", required=True)
    t = sub.add_parser("table")
    t.add_argument("--tag", required=True)
    args = ap.parse_args()
    return do_table(args) if args.mode == "table" else do_summary(args)


if __name__ == "__main__":
    raise SystemExit(main())
