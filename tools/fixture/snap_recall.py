#!/usr/bin/env python3
"""快照密度模块 —— 召回正确性 / 召回性能对拍（2026-12-04）。

## 为什么

`snap_density_pages` 决定「GDN 快照钉在树的哪些位置」。两种失效方式：

```text
召回性能   命中面没落在快照点上 ⇒ cached 掉、TTFT 涨
召回正确性 快照里的 GDN 递归态有偏差 ⇒ 命中后输出与冷 prefill 不同（静默错值）
```

⚠️ **冷基线不能靠换 tag**：owl 的前缀缓存是内容寻址（跨会话共享），
只改开头几十个 token 时，正文 12k 仍然命中 —— 那不是冷跑。
冷基线只能由「清盘 + 新进程」给出。

## 三段式

```bash
# 1) 冷基线（要求已清盘并新启服务）
python3 tools/fixture/snap_recall.py cold
# 2) 热路径（清盘并新启服务）
python3 tools/fixture/snap_recall.py hot
# 3) 跨重启（保留盘，仅重启进程）
python3 tools/fixture/snap_recall.py restart
# 4) 对拍
python3 tools/fixture/snap_recall.py compare

# 性能（N 会话轮转；单进程内自比，不需要冷基线）
python3 tools/fixture/snap_recall.py perf --sessions 3 --turns 6 --ctx-tokens 12000
```

## 口径

- `cached` = `usage.prompt_tokens_details.cached_tokens`
- 输出 = `content` + `reasoning_content`（思考段也算；greedy 逐字节比较）
- 测试档 `[sampling] mode="greedy"`、spec/vision 关
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request

OUT = os.environ.get("SNAP_OUT", "/tmp/snap_recall")
BASE = os.environ.get("SNAP_BASE", "http://127.0.0.1:8139")

# ── 确定性长文 ──────────────────────────────────────────────────────────

WORDS = (
    "alpha bravo copper delta ember falcon garnet harbor indigo jacket kelvin "
    "lumen maple nectar onyx pepper quartz raven silver timber umber violet "
    "walnut xenon yarrow zephyr anchor bridge castle domain engine fabric "
    "gantry hollow island jigsaw kernel lattice matrix needle orbit prism "
    "quiver riddle saddle temple unwind vector willow yonder zenith basalt "
    "cinder driftwood estuary fortress glacier heather ivory junction kettle "
    "lantern meadow nitride orchard paddle quill ripple summit thistle upland "
    "valley wreath ypsilon zonal abbey beacon cavern dune field grove haven"
).split()


def gen_text(n_words: int, seed: int) -> str:
    rng = random.Random(seed)
    out = []
    for i in range(n_words):
        out.append(rng.choice(WORDS))
        if (i + 1) % 17 == 0:
            out.append(f"[{i // 17:04d}]")
        if (i + 1) % 120 == 0:
            out.append("\n")
    return " ".join(out)


# ── HTTP ────────────────────────────────────────────────────────────────

def _post(path: str, body: dict, timeout: float = 1800.0) -> dict:
    req = urllib.request.Request(
        BASE.rstrip("/") + path,
        data=json.dumps(body).encode(),
        headers={"content-type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def count_tokens(text: str) -> int:
    return _post("/tokenize", {"prompt": text})["count"]


def chat(messages: list[dict], max_tokens: int = 128) -> dict:
    t0 = time.time()
    rep = _post(
        "/v1/chat/completions",
        {
            "model": "qwen3.8-27b",
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": False,
        },
    )
    dt = time.time() - t0
    msg = rep["choices"][0]["message"]
    text = (msg.get("content") or "") + "\x00" + (msg.get("reasoning_content") or "")
    usage = rep.get("usage") or {}
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    return {
        "text": text,
        "cached": cached,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "elapsed_s": round(dt, 3),
    }


def ask(tag: str, body: str, question: str, max_tokens: int = 128) -> dict:
    return chat(
        [{"role": "user", "content": f"【SNAP-{tag}】\n{body}\n\n{question}"}],
        max_tokens=max_tokens,
    )


# ── 用例材料（各阶段独立进程，必须逐字节可复现） ─────────────────────────

def materials() -> dict:
    doc12 = gen_text(int(12000 / 1.8) + 40, seed=11)
    doc24 = gen_text(int(24000 / 1.8) + 40, seed=12)
    # ~14k token 的切点（字符近似；命中面会自然裁到真实共同前缀）
    cut = doc24
    while count_tokens(cut) > 14000:
        cut = cut[: int(len(cut) * 0.98)]
    tail = gen_text(int(9000 / 1.8) + 30, seed=13)
    return {
        "doc12": doc12,
        "doc24": doc24,
        "cut": cut,
        "tail": tail,
        "q": "请用一句话总结这份资料的主题。",
        "q1": "请列出资料里出现的前三个编号。",
        "q2": "请列出资料里出现的后三个编号。",
    }


# 目标 prompt（冷/热必须相同）：(tag, body, question)
def targets(m: dict) -> dict:
    return {
        "c1": ("c1", m["doc12"], m["q"]),                      # 尾锚点
        "c2": ("c2", m["cut"] + "\n" + m["tail"], m["q"]),      # 中间快照
        "c3": ("c3", m["doc12"], m["q2"]),                      # 分叉第二支
    }


# ── 阶段 ────────────────────────────────────────────────────────────────

def _save(name: str, data: dict) -> None:
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    with open(path, "w") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"→ {path}")


def _load(name: str) -> dict:
    with open(os.path.join(OUT, name)) as f:
        return json.load(f)


def phase_cold(name: str = "cold") -> None:
    m = materials()
    t = targets(m)
    out = {}
    for case in ("c1", "c2", "c3"):
        tag, body, q = t[case]
        r = ask(tag, body, q)
        print(f"[cold] {case}: prompt={r['prompt_tokens']} cached={r['cached']} {r['elapsed_s']}s")
        out[case] = r
    # 冷可复现性：c1 再跑一次（中间插入了 c2/c3 ⇒ 池状态不同）
    r = ask(*t["c1"])
    print(f"[cold] c1b: cached={r['cached']}（同进程第二次 ⇒ 已非冷跑，仅留档）")
    out["c1b"] = r
    _save(f"{name}.json", out)


def phase_hot() -> None:
    m = materials()
    t = targets(m)
    out: dict[str, dict] = {}

    # C1：尾锚点（R0 冷 → R1/R2 命中）
    tag, body, q = t["c1"]
    r0 = ask(tag, body, q)
    r1 = ask(tag, body, q)
    r2 = ask(tag, body, q)
    print(f"[hot] c1: cold_cached={r0['cached']} hit1={r1['cached']} hit2={r2['cached']}")
    out["c1"] = {"r0": r0, "r1": r1, "r2": r2}

    # C2：BIG 建链（24k）→ 目标（14k 切点 + 9k 新尾）命中中间网格点
    ask("c2big", m["doc24"], m["q"], max_tokens=8)
    r = ask(*t["c2"])
    print(f"[hot] c2: cached={r['cached']} prompt={r['prompt_tokens']} {r['elapsed_s']}s")
    out["c2"] = {"r1": r}

    # C3：P 建链 → 分支 1（分叉产生）→ 分支 2（Fork 锚点）
    ask("c3", m["doc12"], m["q"], max_tokens=8)
    b1 = ask("c3", m["doc12"], m["q1"])
    b2 = ask(*t["c3"])
    print(f"[hot] c3: b1_cached={b1['cached']} b2_cached={b2['cached']} "
          f"fork_expected=~{m['doc12'] and ''} ")
    out["c3"] = {"b1": b1, "b2": b2}

    _save("hot.json", out)


def phase_probe() -> None:
    """同进程对照（不依赖跨进程冷基线）。

    四个实验都只用「同进程、同 prompt、不同命中点」自比：
    S1 尾锚点：冷跑 vs 两次热跑
    S2 分叉：  P+Q2 首次（Fork 锚）vs 再次（自身尾锚）
    S3 中间点：BIG 建链后 CUT 首次（中间网格）vs 再次（自身尾锚）
    """
    m = materials()
    out: dict[str, dict] = {}

    # S1 尾锚点
    tag, body, q = ("s1", m["doc12"], m["q"])
    s1 = [ask(tag, body, q) for _ in range(3)]
    print("[probe] S1 cached:", [r["cached"] for r in s1])
    out["s1"] = s1

    # S2 分叉：P 建链 → 分支1/分支2（Fork 锚）→ 分支2 再跑（自身尾锚）
    ask("s2", m["doc12"], m["q"], max_tokens=8)
    b1 = ask("s2", m["doc12"], m["q1"])
    b2 = ask("s2", m["doc12"], m["q2"])
    b2b = ask("s2", m["doc12"], m["q2"])
    print("[probe] S2 cached: b1=%s b2=%s b2b=%s" % (b1["cached"], b2["cached"], b2b["cached"]))
    out["s2"] = {"b1": b1, "b2": b2, "b2b": b2b}

    # S3 中间快照：BIG 建链 → CUT 首次（中间网格点）→ CUT 再次（自身尾锚）
    ask("s3", m["doc24"], m["q"], max_tokens=8)
    m1 = ask("s3", m["cut"], m["q"])
    m2 = ask("s3", m["cut"], m["q"])
    print("[probe] S3 cached: m1=%s m2=%s prompt=%s" % (m1["cached"], m2["cached"], m1["prompt_tokens"]))
    out["s3"] = {"m1": m1, "m2": m2}

    _save("probe.json", out)


def phase_probe_restart() -> None:
    """重启（保留盘）后重放 S1/S3 的 prompt，与重启前输出对照。"""
    m = materials()
    out = {
        "s1": ask("s1", m["doc12"], m["q"]),
        "s3": ask("s3", m["cut"], m["q"]),
    }
    print("[probe-restart] cached s1=%s s3=%s" % (out["s1"]["cached"], out["s3"]["cached"]))
    _save("probe_restart.json", out)


def phase_probe_compare() -> int:
    d = _load("probe.json")
    rows = []

    def add(case: str, a: dict, b: dict) -> None:
        rows.append({
            "case": case,
            "ok": a["text"] == b["text"],
            "a_cached": a["cached"], "b_cached": b["cached"],
            "same_prefix": common_prefix(a["text"], b["text"]),
            "detail": first_diff(a["text"], b["text"]),
        })

    s1 = d["s1"]
    add("S1 冷→热1", s1[0], s1[1])
    add("S1 热1→热2", s1[1], s1[2])
    add("S2 分叉首次→再次", d["s2"]["b2"], d["s2"]["b2b"])
    add("S3 中间点首次→再次", d["s3"]["m1"], d["s3"]["m2"])
    for r in rows:
        mark = "PASS" if r["ok"] else "FAIL"
        print(f"[{mark}] {r['case']} cached {r['a_cached']}→{r['b_cached']} "
              f"公共前缀={r['same_prefix']}")
        if not r["ok"]:
            print(f"       {r['detail']}")
    rst_path = os.path.join(OUT, "probe_restart.json")
    if os.path.exists(rst_path):
        rst = _load("probe_restart.json")
        add("S4 跨重启 s1", s1[2], rst["s1"])
        add("S4 跨重启 s3", d["s3"]["m2"], rst["s3"])
    _save("probe_compare.json", rows)
    return 0 if all(r["ok"] for r in rows) else 1


def common_prefix(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def phase_restart() -> None:
    """进程重启（盘保留）：同 prompt 重放，应命中盘快照并给出相同输出。"""
    m = materials()
    t = targets(m)
    out = {}
    for name in ("c1", "c2"):
        r = ask(*t[name])
        print(f"[restart] {name}: cached={r['cached']} {r['elapsed_s']}s")
        out[name] = r
    _save("restart.json", out)


# ── 对拍 ────────────────────────────────────────────────────────────────

def first_diff(a: str, b: str) -> str:
    if a == b:
        return ""
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            lo = max(0, i - 50)
            return f"首个分歧@{i}: a=…{a[lo:i + 30]!r} b=…{b[lo:i + 30]!r}"
    return f"长度不同: a={len(a)} b={len(b)}"


def compare() -> int:
    cold = _load("cold.json")
    hot = _load("hot.json")
    cold2_path = os.path.join(OUT, "cold2.json")
    cold2 = _load("cold2.json") if os.path.exists(cold2_path) else None
    rows = []

    def add(case: str, ref: dict, got: dict) -> None:
        ok = ref["text"] == got["text"]
        rows.append(
            {
                "case": case,
                "ok": ok,
                "ref_cached": ref["cached"],
                "got_cached": got["cached"],
                "detail": first_diff(ref["text"], got["text"]),
            }
        )

    if cold2:
        add("C0 冷跑可复现(跨进程)", cold["c1"], cold2["c1"])
        add("C0b 冷跑可复现(跨进程)", cold["c2"], cold2["c2"])
    add("C1 尾锚点 R1", cold["c1"], hot["c1"]["r1"])
    add("C1 尾锚点 R2", cold["c1"], hot["c1"]["r2"])
    add("C2 中间网格点", cold["c2"], hot["c2"]["r1"])
    add("C3 分叉 Branch2", cold["c3"], hot["c3"]["b2"])

    if os.path.exists(os.path.join(OUT, "restart.json")):
        restart = _load("restart.json")
        add("C4 跨重启 c1", cold["c1"], restart["c1"])
        add("C4 跨重启 c2", cold["c2"], restart["c2"])

    for r in rows:
        mark = "PASS" if r["ok"] else "FAIL"
        print(f"[{mark}] {r['case']}  ref_cached={r['ref_cached']} got_cached={r['got_cached']}")
        if not r["ok"] and r["detail"]:
            print(f"       {r['detail']}")
    _save("compare.json", rows)
    bad = [r for r in rows if not r["ok"]]
    print(f"\n{len(rows) - len(bad)}/{len(rows)} 通过")
    return 1 if bad else 0


# ── 性能 ────────────────────────────────────────────────────────────────

def perf(sessions: int, turns: int, ctx_tokens: int, max_tokens: int) -> None:
    """N 会话轮转：每会话独立 tag / 独立正文；轮优先执行。"""
    docs = {str(s): gen_text(int(ctx_tokens / 1.8) + 40, seed=700 + s) for s in range(sessions)}
    hist: dict[str, list[dict]] = {str(s): [] for s in range(sessions)}
    rows = []
    for r in range(turns):
        for s in range(sessions):
            key = str(s)
            q = f"第 {r} 轮：资料末尾的编号是多少？只回编号。"
            # 首轮带整份资料；之后每轮只追加问答（agent 真实姿势）
            content = (f"【SNAP-perf{s}】\n{docs[key]}\n\n{q}" if r == 0 else q)
            msgs = hist[key] + [{"role": "user", "content": content}]
            rep = chat(msgs, max_tokens=max_tokens)
            prev = hist[key][-1]["content"] if hist[key] else ""
            rows.append({"round": r, "session": s, "cached": rep["cached"],
                         "prompt": rep["prompt_tokens"], "elapsed_s": rep["elapsed_s"]})
            print(f"  r{r} s{s}: prompt={rep['prompt_tokens']} cached={rep['cached']} "
                  f"elapsed={rep['elapsed_s']}s")
            hist[key] += [
                {"role": "user", "content": content},
                {"role": "assistant", "content": rep["text"].split("\x00")[0]},
            ]
    later = [r for r in rows if r["round"] > 0]
    if later:
        prev_len = {}
        for r in rows:
            prev_len[(r["round"], r["session"])] = r["prompt"]
        rates = sorted(
            r["cached"] / max(prev_len.get((r["round"] - 1, r["session"]), 1), 1)
            for r in later
        )
        el = sorted(r["elapsed_s"] for r in later)
        print(f"\n后续轮 命中(占上一轮 prompt) p50={rates[len(rates) // 2]:.1%} "
              f"min={min(rates):.1%} max={max(rates):.1%} · "
              f"耗时 p50={el[len(el) // 2]:.2f}s max={max(el):.2f}s")
    os.makedirs(OUT, exist_ok=True)
    _save("perf.json", rows)


# ── main ────────────────────────────────────────────────────────────────

def tree(
    sessions: int,
    leaves: int,
    turns: int,
    ctx_tokens: int,
    max_tokens: int,
    pressure: int,
    pressure_tokens: int,
) -> None:
    """**树形端到端**：根 → 分叉叶 → 每个叶轮流追问 → 三池灌满后回问。

    形状（sessions 棵根 × leaves 个叶）：

    ```text
    A_root(12k) ─┬─ A/leaf0  ← 连续追问 turns 轮
                 └─ A/leaf1
    B_root  ...
    C_root  ...
    ```

    轮转顺序 = 叶优先（A0, B0, C0, A1, B1, C1, …），每轮都在**另一片叶**上
    继续 —— 树上 root 末块有 `leaves` 个 child ⇒ Fork 锚，回问时必须命中
    该叶自己的链（而不是退回 root）。

    `pressure > 0`：树建好后灌 `pressure` 个无关长 prompt，把设备/宿主/盘
    推满，再回问叶子 —— 检验"三池满 + 树形召回"。
    """
    roots = {s: gen_text(int(ctx_tokens / 1.8) + 40, seed=900 + s) for s in range(sessions)}
    hist: dict[tuple[int, int], list[dict]] = {
        (s, l): [] for s in range(sessions) for l in range(leaves)
    }
    rows = []

    def ask(s: int, l: int, tag: str, body: str, first: bool = False) -> dict:
        key = (s, l)
        r = len(hist[key]) // 2
        q = f"第 {r} 轮：用一句话总结资料主题。"
        # **只有首轮带正文**：agent 真实姿势是后续只追加问答；
        # 每轮重发正文会让 prompt 线性膨胀（60k+）并撞池。
        content = f"【TREE-{tag}】\n{body}\n\n{q}" if first else q
        msgs = hist[key] + [{"role": "user", "content": content}]
        rep = chat(msgs, max_tokens=max_tokens)
        hist[key] += [
            {"role": "user", "content": content},
            {"role": "assistant", "content": rep["text"].split("\x00")[0]},
        ]
        return rep

    # ── P0 建根（每棵根冷跑一次，只为建链；输出丢弃）─────────────────
    for s in range(sessions):
        # 每片叶各建一条「root + 不同引导问」的链 ⇒ root 末块有 leaves 个 child
        for l in range(leaves):
            rep = ask(s, l, f"r{s}l{l}", roots[s], first=True)
            print(f"  root {s} leaf {l}: prompt={rep['prompt_tokens']} cached={rep['cached']}")

    # ── P1 叶轮转追问 ────────────────────────────────────────────────
    for r in range(turns):
        for l in range(leaves):
            for s in range(sessions):
                rep = ask(s, l, f"{s}-{l}", roots[s])
                prev = rows[-sessions * leaves]["prompt"] if len(rows) >= sessions * leaves else None
                rows.append(
                    {
                        "round": r,
                        "session": s,
                        "leaf": l,
                        "cached": rep["cached"],
                        "prompt": rep["prompt_tokens"],
                        "elapsed_s": rep["elapsed_s"],
                    }
                )
                del prev
                print(
                    f"  r{r} s{s} leaf{l}: prompt={rep['prompt_tokens']} "
                    f"cached={rep['cached']} {rep['elapsed_s']}s"
                )

    # ── P2 三池灌满：无关长 prompt ───────────────────────────────────
    if pressure > 0:
        for i in range(pressure):
            filler = gen_text(int(pressure_tokens / 1.8) + 40, seed=5000 + i)
            rep = chat(
                [{"role": "user", "content": f"【FILL-{i}】\n{filler}\n\n总结。"}],
                max_tokens=8,
            )
            print(f"  fill {i}: prompt={rep['prompt_tokens']} {rep['elapsed_s']}s")

    # ── P3 回问每个叶（压力后召回）──────────────────────────────────
    rows2 = []
    for l in range(leaves):
        for s in range(sessions):
            rep = ask(s, l, f"{s}-{l}", roots[s])
            rows2.append(
                {
                    "session": s,
                    "leaf": l,
                    "cached": rep["cached"],
                    "prompt": rep["prompt_tokens"],
                    "elapsed_s": rep["elapsed_s"],
                }
            )
            print(
                f"  recall s{s} leaf{l}: prompt={rep['prompt_tokens']} "
                f"cached={rep['cached']} {rep['elapsed_s']}s"
            )

    # ── 评分 ────────────────────────────────────────────────────────
    def score(tag: str, rs: list[dict]) -> None:
        if not rs:
            return
        rates = sorted(r["cached"] / max(r["prompt"], 1) for r in rs)
        el = sorted(r["elapsed_s"] for r in rs)
        print(
            f"\n[{tag}] 命中 p50={rates[len(rates) // 2]:.1%} "
            f"min={min(rates):.1%} max={max(rates):.1%} · "
            f"耗时 p50={el[len(el) // 2]:.2f}s max={max(el):.2f}s"
        )

    score("叶轮转（分叉后回问）", rows)
    if pressure > 0:
        score("三池灌满后召回", rows2)
    os.makedirs(OUT, exist_ok=True)
    _save("tree.json", {"turns": rows, "after_pressure": rows2})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["cold", "cold2", "hot", "restart", "compare",
                                      "probe", "probe_compare", "probe_restart", "perf", "tree"])
    ap.add_argument("--sessions", type=int, default=3)
    ap.add_argument("--turns", type=int, default=6)
    ap.add_argument("--ctx-tokens", type=int, default=12000)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--leaves", type=int, default=2)
    ap.add_argument("--pressure", type=int, default=0)
    ap.add_argument("--pressure-tokens", type=int, default=30000)
    args = ap.parse_args()
    {
        "cold": lambda: phase_cold("cold"),
        "cold2": lambda: phase_cold("cold2"),
        "hot": phase_hot,
        "restart": phase_restart,
        "probe": phase_probe,
        "probe_compare": phase_probe_compare,
        "probe_restart": phase_probe_restart,
        "compare": compare,
        "tree": lambda: tree(
            args.sessions,
            args.leaves,
            args.turns,
            args.ctx_tokens,
            args.max_tokens,
            args.pressure,
            args.pressure_tokens,
        ),
    }.get(args.phase, lambda: perf(args.sessions, args.turns, args.ctx_tokens, args.max_tokens))()
    return 0


if __name__ == "__main__":
    sys.exit(main())
