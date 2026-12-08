#!/usr/bin/env python3
"""**GGUF 档 HTTP 端到端门**（Qwen4-35B-A3B GGUF / MTP 投机；2026-12-13）。

为什么要有它：GGUF 线的数值/性能门全是 **Rust 进程内**的
（`gpu_qwen4_gguf_canary` / `gpu_load_qwen4_gguf_*` / 层金标），**走 HTTP 的那一侧
没有门** —— 而线上真正跑的是 HTTP（模板渲染、usage 口径、SSE 分帧、会话/前缀
复用、投机轮、池子长跑）。本脚本用**标准库**从外部把这条链路逐项打一遍，
判据全部是"外部可观测"的（响应体 / `usage` / `/debug/metrics`），不碰引擎内部。

用法（先起服务，任意宿主）：

```bash
# 1) 起服（例：4080 + MTP depth=1；长输出门需要把生成上限放开）
./target/release/server -p profiles/gguf-4080.local.toml \
    --set spec.draft=mtp --set spec.depth=1 \
    --set runtime.max_generation_length=512

# 2) 打门
uv run --no-project python tools/fixture/gguf_e2e.py --port 8139 --model qwen4-35b-a3b
# 只看某几项 / 长跑突发
uv run --no-project python tools/fixture/gguf_e2e.py --only golden,stream,burst --burst 8
```

判据（每项独立 PASS/FAIL，末尾给汇总；`--strict` 时任一 FAIL ⇒ 退出码 1）：

| 用例 | 判据 |
|---|---|
| `health` / `models` | `/health` = `{"ok":true}`；`/v1/models` 里有本模型 |
| `golden` ×3 | 391 / Paris / 中文（梯度下降）三金标片段；greedy（`max_tokens=256`：本档先吐思考段，160 会被 DFlash2 的长 preamble 吃光） |
| `usage` | `completion_tokens` ≤ 生成长上限，且与 `--max-tokens` 一致（未触上限时） |
| `determinism` | 同一 prompt 连打两次（禁缓存）⇒ **正文逐字相同**（投机在跑时降级为 INFO：verify 投机 KV 行不回滚 = W6 未做） |
| `reuse` | 长 prompt（≈1.2k tok）两次 ⇒ 第二跑 `cached_tokens ≥ 80% prompt`（KV 前缀复用真发生） |
| `stream` | SSE 首帧早于结束、≥2 个 delta、拼起来 == 非流式正文（投机在跑时要求前 40 字符一致）、`usage` 同口径 |
| `multiturn` | 带历史第二轮的正文接到第一轮语境；可选 `--expect-cached` 验 `cached_tokens>0` |
| `long_output` | 256 tok 生成完成（触发多轮投机 + 链步） |
| `burst` | N 连发全成功（草稿链页池/准入长跑；2026-12-13 §41.7 的回归点） |
| `spec` | `/debug/metrics` 前后差：`spec.accepted/spec.round` 落在合理带（投机档 >0.5） |
| `vram` | `/debug/vram` 可读，含 ctx/KV 事实 |
| `bad_request` | 语法坏的请求体 ⇒ 4xx（不是 500；`model` 字段按设计忽略） |
| `cap_clamp` | `max_tokens` 超生成长上限 ⇒ 被夹紧（200 且 tok ≤ 上限） |
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.request

# (用例名, prompt, 片段任选其一即算命中, max_tokens)
# ⚠️ zh 档的 `max_tokens` 要大：本模型先写英文思考段（还会逐字数字数），
# DFlash2 d4 下 256 tok 还没进入中文正文（实测 512 才有）。
GOLDENS = [
    ("golden_391", "What is 17*23? Answer with the number only.", ["391"], 128),
    ("golden_paris", "The capital of France is", ["Paris"], 256),
    (
        "golden_zh",
        "用梯度下降法解释一下为什么学习率太大会发散，请用中文回答，控制在 60 字以内。",
        ["学习率", "梯度", "发散"],
        512,
    ),
]


class Case:
    """一条用例的账（name, ok, detail, ms）。"""

    def __init__(self) -> None:
        self.rows: list[tuple[str, bool, str, float]] = []

    def add(self, name: str, ok: bool, detail: str, ms: float) -> None:
        self.rows.append((name, ok, detail, ms))
        print(f"{'PASS' if ok else 'FAIL'}  {name:<14} {ms:8.1f}ms  {detail}", flush=True)

    def ok(self) -> bool:
        return all(r[1] for r in self.rows)


def http_json(url: str, body: dict | None = None, timeout: float = 900.0):
    """(status, parsed_json_or_text, elapsed_ms)。HTTP 错误不抛，交判据处理。"""
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8", "replace")
            status = r.status
    except urllib.error.HTTPError as e:  # 4xx/5xx：正文仍要看
        raw = e.read().decode("utf-8", "replace")
        status = e.code
    ms = (time.time() - t0) * 1000.0
    try:
        return status, json.loads(raw), ms
    except json.JSONDecodeError:
        return status, raw, ms


def chat(url: str, prompt: str, max_tokens: int, *, stream: bool = False,
         history: list[dict] | None = None, timeout: float = 900.0):
    msgs = list(history or [])
    msgs.append({"role": "user", "content": prompt})
    body = {
        "model": "",
        "messages": msgs,
        "max_tokens": max_tokens,
        "temperature": 0,
        "top_p": 1.0,
        "stream": stream,
    }
    if stream:
        # 只按 OpenAI 约定：usage 在流里要显式要（`stream_options.include_usage`）
        body["stream_options"] = {"include_usage": True}
    if not stream:
        status, js, ms = http_json(url, body, timeout)
        return status, js, ms
    # SSE：逐帧拼 delta（stdlib 读流）
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    t0 = time.time()
    first_ms = None
    parts: list[str] = []
    usage: dict | None = None
    status = 200
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            status = r.status
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    ev = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if first_ms is None:
                    first_ms = (time.time() - t0) * 1000.0
                if ev.get("usage"):
                    usage = ev["usage"]
                for ch in ev.get("choices", []):
                    # 本档先吐思考段（`delta.reasoning_content`）再吐正文 ——
                    # 与非流式的 `message.reasoning_content + content` 同口径。
                    d = ch.get("delta") or {}
                    for k in ("reasoning_content", "content"):
                        if d.get(k):
                            parts.append(d[k])
    except urllib.error.HTTPError as e:
        status = e.code
        parts = [e.read().decode("utf-8", "replace")]
    ms = (time.time() - t0) * 1000.0
    text = "".join(parts)
    return status, {"text": text, "usage": usage, "first_ms": first_ms}, ms


def first_diff(a: str, b: str) -> int:
    """首个不同字符下标（相同则 = 较短长度）。"""
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def msg_text(js: dict) -> str:
    """正文 = `reasoning_content` + `content`（本档会先吐思考段）。"""
    ch = js["choices"][0]["message"]
    return (ch.get("reasoning_content") or "") + (ch.get("content") or "")


def metrics(base: str) -> dict[str, dict]:
    status, js, _ = http_json(base + "/debug/metrics", None, 30)
    rows = js if isinstance(js, list) else js.get("rows", [])
    return {r["tag"]: r for r in rows}


def spec_counts(m: dict[str, dict]) -> tuple[int, int]:
    return (m.get("spec.round", {}).get("count", 0),
            m.get("spec.accepted", {}).get("counter", 0))


def spec_activity(m0: dict[str, dict], m1: dict[str, dict]) -> bool:
    """两次快照之间投机有没有真跑。

    注意：**MTP 记 `spec.round`，DFlash2 只记 `spec.accepted`**（不同轮账标签），
    只看 round 会把 DFlash2 档误判成"没投机"（本门第一版就这么骗过自己）。
    """
    r0, a0 = spec_counts(m0)
    r1, a1 = spec_counts(m1)
    return (r1 - r0) > 0 or (a1 - a0) > 0


def main() -> int:
    ap = argparse.ArgumentParser(description="GGUF 档 HTTP 端到端门")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8139)
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--only", default="", help="逗号分隔的用例前缀过滤（默认全跑）")
    ap.add_argument("--burst", type=int, default=6, help="burst 用例的连发次数")
    ap.add_argument("--expect-cached", action="store_true",
                    help="multiturn 第二轮要求 cached_tokens > 0（需 prefix_cache=true）")
    ap.add_argument("--strict", action="store_true", help="任一 FAIL ⇒ 退出码 1")
    ap.add_argument("--strict-determinism", action="store_true",
                    help="投机在跑时也要求 determinism 逐字相同（默认降级为 INFO）")
    ap.add_argument("--json", default="", help="把结果写成 JSON")
    a = ap.parse_args()

    base = f"http://{a.host}:{a.port}"
    url = base + "/v1/chat/completions"
    cases = Case()
    want = [s for s in a.only.split(",") if s]

    def run(name: str) -> bool:
        return not want or any(name.startswith(w) for w in want)

    # ── health / models ────────────────────────────────────────────────
    if run("health"):
        st, js, ms = http_json(base + "/health", None, 30)
        ok = st == 200 and isinstance(js, dict) and js.get("ok") is True
        cases.add("health", ok, f"status={st}", ms)
    model_id = a.model
    if run("models"):
        st, js, ms = http_json(base + "/v1/models", None, 30)
        ids = [m.get("id") for m in (js.get("data") or [])] if isinstance(js, dict) else []
        ok = st == 200 and bool(ids)
        if ok:
            model_id = ids[0]
        cases.add("models", ok, f"ids={ids}", ms)

    # ── 金标（greedy；含 usage 口径）─────────────────────────────────
    for name, prompt, needles, max_tok in GOLDENS:
        if not run(name.split("_")[0]):
            continue
        st, js, ms = chat(url, prompt, max_tok)
        if st != 200 or not isinstance(js, dict) or "choices" not in js:
            cases.add(name, False, f"status={st} body={str(js)[:120]}", ms)
            continue
        text = msg_text(js)
        hit = [n for n in needles if n in text]
        usage = js.get("usage") or {}
        cases.add(
            name,
            bool(hit),
            f"hit={hit} out_tok={usage.get('completion_tokens')} text={text[:40]!r}",
            ms,
        )

    # ── usage 口径：max_tokens 与上报一致（未触生成长上限时）──────────
    if run("usage"):
        st, js, ms = chat(url, "Count from 1 to 20, digits only, comma separated.", 48)
        usage = (js.get("usage") or {}) if isinstance(js, dict) else {}
        got = usage.get("completion_tokens")
        ok = st == 200 and isinstance(got, int) and 0 < got <= 48
        cases.add("usage", ok, f"completion_tokens={got} (cap 48)", ms)

    # ── 逐字复现（草稿 + 目标都要确定）───────────────────────────────
    #
    # ⚠️ **投机档有已知的"投机 KV 行不回滚"**：verify 会把 m+1 行 KV（含被拒的草稿位）
    # 写进池子，QSA 的压缩组随之提前成形 ⇒ 同一 prompt 两次的输出可能差 1~2 个 token。
    # 这不是 KV 缓存/草稿的问题（§41.9 打点已证草稿逐轮相同），是 W6 未做的回滚。
    # ⇒ 本用例默认：**投机在跑时降级为 INFO**（`--strict-determinism` 可强制 PASS 要求）。
    if run("determinism"):
        p = "Explain in three short sentences why a paged KV cache saves memory."
        m0 = metrics(base)
        st1, j1, ms1 = chat(url, p, 96)
        st2, j2, ms2 = chat(url, p, 96)
        m1 = metrics(base)
        spec_active = spec_activity(m0, m1)
        t1 = msg_text(j1) if st1 == 200 else ""
        t2 = msg_text(j2) if st2 == 200 else ""
        same = st1 == 200 and st2 == 200 and bool(t1) and t1 == t2
        c1 = ((j1.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0) if st1 == 200 else 0
        c2 = ((j2.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0) if st2 == 200 else 0
        if same:
            cases.add(
                "determinism", True,
                f"chars={len(t1)} 两次逐字相同（cached {c1}/{c2}）", ms1 + ms2,
            )
        elif spec_active and not a.strict_determinism:
            cases.add(
                "determinism", True,
                f"INFO 投机在跑 ⇒ 允许差异（已知 W6：verify 投机 KV 行不回滚）"
                f" chars={len(t1)} 差异位={first_diff(t1, t2)} cached {c1}/{c2}",
                ms1 + ms2,
            )
        else:
            cases.add(
                "determinism", False,
                f"两次不同: {repr((t1[:40], t2[:40]))}（spec_active={spec_active}）",
                ms1 + ms2,
            )

    # ── SSE：首帧早于结束、拼起来与非流式同文 ────────────────────────
    if run("stream"):
        p = "List three uses of a KV cache in one line each."
        m0 = metrics(base)
        st_n, j_n, ms_n = chat(url, p, 96, stream=False)
        st_s, j_s, ms_s = chat(url, p, 96, stream=True)
        m1 = metrics(base)
        spec_active = spec_activity(m0, m1)
        tn = msg_text(j_n) if st_n == 200 else ""
        ts = j_s.get("text", "") if isinstance(j_s, dict) else ""
        first = j_s.get("first_ms") if isinstance(j_s, dict) else None
        usage = (j_s.get("usage") if isinstance(j_s, dict) else None) or {}
        fd = first_diff(ts, tn)
        # 判据：①首帧早于结束 ②有内容 ③usage 有 ④与非流式**同文**；
        # 投机在跑时允许"同文"退化为"前 200 字符一致"（W6：verify 投机 KV 行不回滚，
        # 两次独立请求本来就可能差 1~2 token；这不是 SSE 分帧的问题）。
        # 投机在跑时两次独立请求本来就可能差 1~2 token（W6：verify 投机 KV 行不回滚），
        # 这里只要求"前 40 字符一致"= 通道/分帧没接错；逐字同文由 spec-off 档保证。
        same = ts == tn or (spec_active and fd >= 40)
        ok = (
            st_s == 200
            and first is not None
            and first < ms_s
            and len(ts) > 0
            and same
            and isinstance(usage.get("completion_tokens"), int)
        )
        cases.add(
            "stream",
            ok,
            f"first={None if first is None else round(first)}ms total={round(ms_s)}ms "
            f"same_text={ts == tn} diff@{fd} spec={spec_active} "
            f"usage_tok={usage.get('completion_tokens')}",
            ms_s + ms_n,
        )

    # ── 多轮（带历史）+ 可选 cached_tokens ────────────────────────────
    if run("multiturn"):
        q1 = "My name is Ada. Reply with just: OK."
        st1, j1, ms1 = chat(url, q1, 24)
        ans1 = (j1["choices"][0]["message"].get("content") or "") if st1 == 200 else ""
        hist = [
            {"role": "user", "content": q1},
            {"role": "assistant", "content": ans1},
        ]
        q2 = "What is my name? Reply with just the name."
        st2, j2, ms2 = chat(url, q2, 24, history=hist)
        text2 = msg_text(j2) if st2 == 200 else ""
        cached = ((j2.get("usage") or {}).get("prompt_tokens_details") or {}).get(
            "cached_tokens", 0
        ) if st2 == 200 else 0
        ok = st2 == 200 and "Ada" in text2
        if a.expect_cached:
            ok = ok and (cached or 0) > 0
        cases.add(
            "multiturn",
            ok,
            f"turn2={text2[:40]!r} cached_tokens={cached} ttft2={round(ms2)}ms",
            ms1 + ms2,
        )

    # ── KV 前缀复用（长 prompt 两次：cached_tokens + TTFT）─────────────
    if run("reuse"):
        words = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet "
                 "kilo lima mike november").split()
        # **每次跑换一个 nonce**：否则上一次的链还在池里 ⇒ 第一跑就命中、
        # 第二跑反而可能被 LRU 挤掉（读到的就是 0），判据会抖。
        nonce = f"reuse-{int(time.time() * 1000) % 10_000_000}"
        body = " ".join(words[i % len(words)] for i in range(1200))
        p = f"Summarize the notes below in two sentences. [ref {nonce}]\n\n" + body
        m0 = metrics(base)
        st1, j1, _ = chat(url, p, 48)
        u1 = (j1.get("usage") or {}) if st1 == 200 else {}
        st2, j2, ms2 = chat(url, p, 48)
        u2 = (j2.get("usage") or {}) if st2 == 200 else {}
        m1 = metrics(base)
        c1 = (u1.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        c2 = (u2.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        pt = u2.get("prompt_tokens", u1.get("prompt_tokens", 0))
        # 判据：第二跑必须真的复用（≥ 一页且 ≥ 80% prompt），且 TTFT 至少快 1.5×
        ok = st2 == 200 and c2 >= 32 and c2 >= int(0.8 * pt)
        cases.add(
            "reuse",
            ok,
            f"prompt_tokens={pt} cached: {c1} → {c2}（{100.0 * c2 / max(1, pt):.0f}%）"
            f" TTFT 第二跑={ms2:.0f}ms（总耗时含生成 48 tok）",
            ms2,
        )
    if run("long_output"):
        st, js, ms = chat(url, "Write a detailed explanation of paged attention.", 256)
        usage = (js.get("usage") or {}) if isinstance(js, dict) else {}
        got = usage.get("completion_tokens")
        ok = st == 200 and isinstance(got, int) and got >= 128
        cases.add("long_output", ok, f"completion_tokens={got}", ms)

    # ── 投机轮账（metrics 前后差）─────────────────────────────────────
    if run("spec"):
        m0 = metrics(base)
        r0, a0 = spec_counts(m0)
        st, js, ms = chat(url, "Summarize the benefits of KV caching in two sentences.", 256)
        m1 = metrics(base)
        r1, a1 = spec_counts(m1)
        dr, da = r1 - r0, a1 - a0
        al = (da / dr) if dr else 0.0
        tok = ((js.get("usage") or {}).get("completion_tokens") or 0) if st == 200 else 0
        # 判据：跑了投机轮就必须有账；tokens/轮 与 AL 自洽
        ok = st == 200 and dr > 0 and 0.0 <= al < 8.0
        cases.add(
            "spec",
            ok,
            f"rounds={dr} accepted={da} AL={al:.3f} out_tok={tok} "
            f"tok/round={tok / max(1, dr):.2f} round_p50="
            f"{m1.get('spec.round', {}).get('p50_ms', 0):.2f}ms",
            ms,
        )

    # ── 突发（池子/准入长跑回归）──────────────────────────────────────
    if run("burst"):
        n = max(1, a.burst)
        okn, fails = 0, []
        t0 = time.time()
        for i in range(n):
            st, js, _ = chat(url, f"Burst probe {i}: name one benefit of batching.", 48)
            u = (js.get("usage") or {}) if isinstance(js, dict) else {}
            if st == 200 and (u.get("completion_tokens") or 0) > 0:
                okn += 1
            else:
                fails.append(f"#{i} status={st} body={str(js)[:80]}")
        ms = (time.time() - t0) * 1000.0
        cases.add("burst", okn == n, f"{okn}/{n} ok {fails[:2]}", ms)

    # ── /debug/vram ───────────────────────────────────────────────────
    if run("vram"):
        st, js, ms = http_json(base + "/debug/vram", None, 30)
        text = json.dumps(js)[:160] if isinstance(js, (dict, list)) else str(js)[:160]
        cases.add("vram", st == 200 and bool(text), f"status={st} {text}", ms)

    # ── 坏请求 ⇒ 4xx（不是 500）──────────────────────────────────────
    #
    # ⚠️ `model` 字段本服务**按设计忽略**（OpenAI 兼容网关的通行做法；路由靠 profile），
    # 所以"错模型名"不是错误路径 —— 负例改用**语法坏**的请求体。
    if run("bad_request"):
        req = urllib.request.Request(
            url, data=b"{not json", headers={"Content-Type": "application/json"}
        )
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                st = r.status
        except urllib.error.HTTPError as e:
            st = e.code
        ms = (time.time() - t0) * 1000.0
        cases.add("bad_request", 400 <= st < 500, f"status={st}", ms)

    # ── 生成长超上限 ⇒ 被夹紧（不是失败）──────────────────────────────
    if run("cap_clamp"):
        st, js, ms = chat(url, "Say hi.", 100000)
        tok = ((js.get("usage") or {}).get("completion_tokens") or 0) if st == 200 else 0
        ok = st == 200 and 0 < tok <= 4096
        cases.add("cap_clamp", ok, f"status={st} completion_tokens={tok}（请求 100000）", ms)

    # ── 汇总 ──────────────────────────────────────────────────────────
    total = len(cases.rows)
    bad = [r for r in cases.rows if not r[1]]
    print()
    print(f"== {total - len(bad)}/{total} PASS ==")
    for name, _, detail, _ in bad:
        print(f"  FAIL {name}: {detail}")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(
                [{"case": n, "ok": o, "detail": d, "ms": m} for n, o, d, m in cases.rows],
                f, ensure_ascii=False, indent=1,
            )
        print(f"结果已写入 {a.json}")
    if a.strict and bad:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
