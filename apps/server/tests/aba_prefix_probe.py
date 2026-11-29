#!/usr/bin/env python3
"""ABA 前缀复用真机探针（2026-11-27）。

场景：
  A1 建立长前缀 → A2 在同一会话追问 → B 用**另一个 session**发一条新的长请求
  → 回到 A 再追问（A3）。

判据：
  - A3 的 `usage.prompt_tokens_details.cached_tokens >= max(1024, prompt/2)`
    = A 的历史没有因为 B/C 的准入被整条丢掉（只命中 32 tok 模板不算）。
  - `--expect-hit` 时，A3 cached == 0 退出 2；默认只打印事实，便于先做 200K
    压力观测（当前 GDN 快照可能被 B 挤掉，KV 单独在也不可复用）。

用法（需先启动 owl server）：
  python3 apps/server/tests/aba_prefix_probe.py \
    --base-url http://127.0.0.1:8135 --model qwen3.8-27b \
    --prompt-words 140000 --max-tokens 8

  # 只要断言：A3 必须命中；abab/abca/rewind 是额外压力分支
  python3 ... --scenario abab --expect-hit
  python3 ... --scenario abca --expect-hit
  python3 ... --scenario rewind --expect-hit

  # 长上下文压测同时校验 T0/T1 树账（新二进制）：
  python3 ... --prompt-words 80000 --max-tokens 32768 \
    --scenario aba --expect-hit --vram-each --require-tree
"""

import argparse
import json
import random
import sys
import time
import urllib.error
import urllib.request

WORDS = (
    "alpha bravo cedar delta ember falcon garnet harbor indigo jasper kestrel lumen "
    "meadow nectar opal pepper quartz raven saffron tundra umber violet willow xenon "
    "yarrow zephyr"
).split()


def post(base: str, model: str, session: str, messages: list, max_tokens: int) -> dict:
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": False,
        "session": session,
    }
    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"content-type": "application/json"},
        method="POST",
    )
    t = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        out = json.loads(r.read())
    u = out.get("usage") or {}
    details = u.get("prompt_tokens_details") or {}
    text = (out["choices"][0]["message"].get("content") or "")
    return {
        "prompt_tokens": u.get("prompt_tokens"),
        "cached_tokens": details.get("cached_tokens", u.get("cached_tokens", 0)),
        "completion_tokens": u.get("completion_tokens"),
        "text": text,
        "wall": time.time() - t,
    }


def turn(base, model, session, history, user_text, max_tokens):
    history.append({"role": "user", "content": user_text})
    r = post(base, model, session, history, max_tokens)
    history.append({"role": "assistant", "content": r["text"]})
    return r


def get_vram(base: str) -> dict:
    """读 `/debug/vram`（只读；失败 = 明确报错，不静默跳过）。"""
    with urllib.request.urlopen(f"{base}/debug/vram", timeout=60) as r:
        return json.loads(r.read())


def tree_line(v: dict) -> str:
    kv = v.get("kv") or {}
    d = v.get("kv_diag") or {}
    f = v.get("faces") or {}
    t = d.get("tree") or {}
    return (
        f"free={kv.get('slots_free')}/{kv.get('slots_total')} "
        f"cache={f.get('cache_bytes', 0)} held={f.get('session_held_bytes', 0)} "
        f"reserved={f.get('reserved_slots', 0)} "
        f"tree.nodes={t.get('nodes')} leaves={t.get('leaves')} shared={t.get('shared_nodes')} "
        f"evict_leaf={t.get('evictable_leaf_bytes')} exec={t.get('executable_bytes')} "
        f"shared_prefix={t.get('shared_prefix_bytes')} | "
        f"chain_unavailable={d.get('chain_unavailable')} busy={d.get('chain_busy')} "
        f"all_host={d.get('chain_all_host')}"
    )


def check_tree(v: dict, *, require_tree: bool) -> tuple[bool, str]:
    """树账不变量（T0/T1）。返回 (ok, 说明)。"""
    d = v.get("kv_diag") or {}
    t = d.get("tree")
    if not isinstance(t, dict):
        return (not require_tree, "kv_diag.tree 缺失（旧二进制或 T0 未接线）")
    kv = v.get("kv") or {}
    nodes = t.get("nodes") or 0
    leaves = t.get("leaves") or 0
    shared = t.get("shared_nodes") or 0
    bound_leaves = t.get("bound_leaves") or 0
    evictable_leaves = t.get("evictable_leaves") or 0
    pinned_leaves = t.get("pinned_leaves") or 0
    evict_leaf = t.get("evictable_leaf_bytes") or 0
    executable = t.get("executable_bytes") or 0
    shared_prefix = t.get("shared_prefix_bytes") or 0
    gpu_bytes = kv.get("gpu_bytes") or 0
    checks = [
        (nodes == leaves + shared, f"nodes({nodes}) != leaves({leaves}) + shared({shared})"),
        (leaves >= bound_leaves, f"leaves({leaves}) < bound_leaves({bound_leaves})"),
        (
            bound_leaves >= evictable_leaves + pinned_leaves,
            f"bound_leaves({bound_leaves}) < evictable({evictable_leaves}) + pinned({pinned_leaves})",
        ),
        (evict_leaf <= executable, f"evictable_leaf({evict_leaf}) > executable({executable})"),
        (evict_leaf <= gpu_bytes, f"evictable_leaf({evict_leaf}) > gpu_bytes({gpu_bytes})"),
        (
            shared_prefix <= gpu_bytes,
            f"shared_prefix({shared_prefix}) > gpu_bytes({gpu_bytes})",
        ),
    ]
    bad = [msg for ok, msg in checks if not ok]
    return (not bad, "；".join(bad) if bad else "tree 不变量 OK")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8135")
    ap.add_argument("--model", default="qwen3.8-27b")
    ap.add_argument("--prompt-words", type=int, default=140000)
    ap.add_argument("--max-tokens", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument(
        "--scenario",
        choices=["aba", "abab", "abca", "rewind"],
        default="aba",
        help="aba=A1,A2,B1,A3; abab=再加 B2; abca=再加 C1; rewind=A3 从 A1 历史分叉",
    )
    ap.add_argument("--expect-hit", action="store_true")
    ap.add_argument(
        "--vram-each",
        action="store_true",
        help="每轮后读 /debug/vram，打印槽/树账并校验 T0/T1 不变量",
    )
    ap.add_argument(
        "--require-tree",
        action="store_true",
        help="要求 /debug/vram 含 kv_diag.tree（新二进制 T0 接线）",
    )
    args = ap.parse_args()
    base = args.base_url.rstrip("/")
    rng = random.Random(args.seed)

    prompt_a = " ".join(rng.choice(WORDS) for _ in range(args.prompt_words))
    prompt_b = " ".join(rng.choice(WORDS) for _ in range(args.prompt_words))
    prompt_c = " ".join(rng.choice(WORDS) for _ in range(args.prompt_words))
    a = [{"role": "user", "content": prompt_a}]
    b = [{"role": "user", "content": prompt_b}]
    c = [{"role": "user", "content": prompt_c}]

    def show(tag, r):
        print(
            f"{tag}: prompt={r['prompt_tokens']} cached={r['cached_tokens']} "
            f"out={r['completion_tokens']} wall={r['wall']:.2f}s",
            flush=True,
        )
        if args.vram_each or args.require_tree:
            v = get_vram(base)
            ok, why = check_tree(v, require_tree=args.require_tree)
            print(f"  vram[{tag}]: {tree_line(v)}  {why}", flush=True)
            if not ok:
                raise SystemExit(f"树账不变量失败 @ {tag}: {why}")

    print(
        f"[ABA] scenario={args.scenario} A/B/C words={args.prompt_words}",
        flush=True,
    )
    a1 = turn(base, args.model, "aba-A", a, "Continue briefly. Reply with one short sentence.", args.max_tokens)
    show("A1", a1)
    a1_history = [dict(m) for m in a]
    a2 = turn(base, args.model, "aba-A", a, "What did you just say? Reply with one short sentence.", args.max_tokens)
    show("A2", a2)

    b1 = turn(base, args.model, "aba-B", b, "Continue briefly. Reply with one short sentence.", args.max_tokens)
    show("B1", b1)
    if args.scenario == "abab":
        b2 = turn(base, args.model, "aba-B", b, "Second B question: one short sentence.", args.max_tokens)
        show("B2", b2)
    if args.scenario == "abca":
        c1 = turn(base, args.model, "aba-C", c, "Continue briefly. Reply with one short sentence.", args.max_tokens)
        show("C1", c1)

    if args.scenario == "rewind":
        a3_msgs = a1_history + [{"role": "user", "content": "Rewind to A1: one short sentence, please."}]
        a3 = post(base, args.model, "aba-A", a3_msgs, args.max_tokens)
    else:
        a3 = turn(base, args.model, "aba-A", a, "Back to A: one short sentence, please.", args.max_tokens)
    show("A3", a3)

    # 只命中 32 tok 模板不算“命中”；长前缀至少要有 prompt/2 的复用。
    cached = a3["cached_tokens"] or 0
    prompt_n = a3["prompt_tokens"] or 0
    hit = cached >= max(1024, prompt_n // 2)
    print(
        f"[ABA] A3 {'HIT' if hit else 'MISS'} "
        f"(cached={cached}/{prompt_n}, 门限={max(1024, prompt_n // 2)})"
    )
    if args.vram_each or args.require_tree:
        v = get_vram(base)
        ok, why = check_tree(v, require_tree=args.require_tree)
        print(f"[ABA] final vram: {tree_line(v)}  {why}", flush=True)
        if not ok:
            return 2
    if args.expect_hit and not hit:
        return 2
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except urllib.error.HTTPError as e:
        print(f"HTTP {e.code}: {e.read().decode(errors='replace')[:500]}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:  # noqa: BLE001
        print(f"FAIL: {e}", file=sys.stderr)
        sys.exit(1)
