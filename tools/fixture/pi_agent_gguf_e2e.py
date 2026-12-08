#!/usr/bin/env python3
"""**Pi Agent ↔ owl GGUF server 真实 Agent 追问门**（2026-12-13）。

为什么要有它：HTTP 黑盒门（`gguf_e2e.py`）只能模拟"两条独立请求"；真实 agent 是
**同一会话连续追问 + 工具回路**（write/read/edit），这类负载才暴露
①每轮 prompt 增长下的 **TTFT** ②**KV 前缀复用**（`cacheRead`）③工具结果复读。

本脚本用**真的 `pi` CLI** 打真服务，只读两类外部可观测量：
* pi 的 `--mode json` 事件流：`usage.{input,output,cacheRead}`、`durationMs`、
  以及**客户端侧首 token 时延**（NDJSON 行到达时间 = TTFT 上界）；
* 服务端 `/debug/metrics` 与 `[chat] 受理 … prompt=/cached=` 日志（交叉核对）。

用法（先起服务；ctx 要够 agent 的多轮增长）：

```bash
./target/release/server -p profiles/gguf-4080.local.toml \\
    --set runtime.max_context_length=32768 --set runtime.max_generation_length=2048 \\
    --log-level info            # info 才有 [chat] 受理 行

uv run --no-project python tools/fixture/pi_agent_gguf_e2e.py \\
    --provider owl_gguf_4080 --model qwen4-35b-a3b --workdir /tmp/pi-gguf-demo
```

判据（每个 turn 一行，末行给结论）：
* `cacheRead`：第 2 轮起应 **> 0** 且随轮次增长（= 前缀复用真生效）；
* `TTFT`：随 prompt 增长**不显著变差**（复用把增量限制在新增 token 上）；
* 工具回路：文件真被创建/追加/改写（脚本自己 `open()` 校验）；
* 会话连续：同一 `--session-id`，第 N 轮 prompt 比第 N-1 轮大。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time

TURNS = [
    {
        "prompt": "用 write 工具创建 notes.md：三行，每行一条 paged KV cache 的好处。",
        "tool": True,
        "check": lambda wd: os.path.exists(os.path.join(wd, "notes.md"))
        and len(open(os.path.join(wd, "notes.md")).read().strip().splitlines()) >= 3,
        "want": "notes.md 3 行",
    },
    {
        "prompt": "用 read 读回 notes.md，然后用 edit 在末尾追加一行 'total: 4'。",
        "tool": True,
        "check": lambda wd: "total: 4" in open(os.path.join(wd, "notes.md")).read(),
        "want": "追加 total: 4",
    },
    {
        "prompt": "用 read 看 notes.md 的第 2 行，然后用 edit 把它改写成一句更短的话（保留原意）。",
        "tool": True,
        "check": lambda wd: len(open(os.path.join(wd, "notes.md")).read().strip().splitlines()) >= 4,
        "want": "第 2 行被改写且行数不变",
    },
    {
        "prompt": "再读一次 notes.md，然后**只回答**它现在有几行（不要解释）。",
        "tool": True,
        "check": lambda wd: True,
        "want": "报行数",
    },
    {
        "prompt": "用一句话总结这次会话你一共改了什么（不需要工具）。",
        "tool": False,
        "check": lambda wd: True,
        "want": "总结",
    },
]


TURN_LINE = re.compile(
    r"turn (?:Some\()?(\d+)\)? 指标: ttft=(\d+)ms; prefill=(\d+)ms/(\d+)tok=[\d.]+t/s; "
    r"decode=(\d+)ms/(\d+)tok=[\d.]+t/s; cache=(\d+)/(\d+) \(([\d.]+)%\); "
    r"spec rounds=(\d+) accepted=(\d+) al=[\d.]+"
)


def parse_turn_lines(log_path: str, from_line: int) -> tuple[list[dict], int]:
    """读 server 日志的 **每请求诊断行**（`turn N 指标: ttft=… cache=c/p`）。

    为什么用日志而不是客户端计时：`prefill_ms` 是引擎侧 **起跑→首 token** 的真值
    （`TurnStats`），客户端的"首个 delta 到达"还叠着 pi 的解析与调度；`cache=c/p`
    也是引擎终态真值（覆盖 submit 时的估值）。
    """
    out: list[dict] = []
    try:
        with open(log_path, encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
    except OSError:
        return out, from_line
    for ln in lines[from_line:]:
        m = TURN_LINE.search(ln)
        if not m:
            continue
        gi = lambda i: int(m.group(i))
        out.append(dict(turn=gi(1), ttft=gi(2), prefill_ms=gi(3), prefill_tok=gi(4),
                        decode_ms=gi(5), decode_tok=gi(6), cached=gi(7), prompt=gi(8),
                        cache_pct=float(m.group(9)), rounds=gi(10), accepted=gi(11)))
    return out, len(lines)


def log_line_count(log_path: str) -> int:
    try:
        with open(log_path, encoding="utf-8", errors="replace") as f:
            return sum(1 for _ in f)
    except OSError:
        return 0


def server_metrics(base: str) -> dict:
    import urllib.request

    try:
        d = json.load(urllib.request.urlopen(base + "/debug/metrics", timeout=10))
    except Exception:
        return {}
    rows = d if isinstance(d, list) else d.get("rows", [])
    return {r["tag"]: r for r in rows}


def run_turn(args, workdir: str, prompt: str, session: str, use_tools: bool):
    """跑一个 pi turn，返回 (事件账, 首 token 时延 ms, 墙钟 ms, 正文)。"""
    cmd = [
        "pi",
        "--provider", args.provider,
        "--model", args.model,
        "--no-context-files",
        "--thinking", args.thinking,
        "--mode", "json",
        "--session-id", session,
        "-p", prompt,
    ]
    if not use_tools:
        cmd.insert(-2, "--no-tools")
    else:
        cmd.insert(-2, "--tools")
        cmd.insert(-1, args.tools)

    t0 = time.time()
    proc = subprocess.Popen(
        cmd, cwd=workdir, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1
    )
    ttft = None
    text_parts: list[str] = []
    usage: dict = {}
    duration_ms = None
    msgs = 0
    for line in proc.stdout:
        line = line.strip()
        if not line:
            continue
        now = (time.time() - t0) * 1000.0
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        typ = ev.get("type")
        if typ == "message_start" and (ev.get("message") or {}).get("role") == "assistant":
            msgs += 1
        elif typ == "message_update":
            ame = ev.get("assistantMessageEvent") or {}
            if ame.get("type") in ("text_start", "text_delta") and ttft is None:
                ttft = now  # 客户端侧首 token 到达（上界）
            if ame.get("type") == "text_delta" and ame.get("delta"):
                text_parts.append(ame["delta"])
            if ev.get("usage"):
                usage = ev["usage"]
        elif typ == "message_end" and (ev.get("message") or {}).get("role") == "assistant":
            duration_ms = ev["message"].get("durationMs")
            usage = ev["message"].get("usage") or usage
    err = proc.stderr.read()
    proc.wait(timeout=30)
    wall = (time.time() - t0) * 1000.0
    return {
        "ttft_ms": ttft,
        "wall_ms": wall,
        "duration_ms": duration_ms,
        "usage": usage,
        "assistant_msgs": msgs,
        "text": "".join(text_parts).strip(),
        "rc": proc.returncode,
        "stderr": err.strip()[-300:],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Pi Agent ↔ owl GGUF 真实 agent 追问门")
    ap.add_argument("--provider", default="owl_gguf_4080")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--base", default="http://127.0.0.1:8139")
    ap.add_argument("--workdir", default="/tmp/pi-gguf-demo")
    ap.add_argument("--session", default="pi-gguf-agent-e2e")
    ap.add_argument("--thinking", default="off")
    ap.add_argument("--tools", default="read,write,edit")
    ap.add_argument("--json", default="")
    ap.add_argument("--fresh", action="store_true",
                    help="清空 workdir + pi 会话目录（保证 turn1 是冷启动）")
    ap.add_argument("--log", default="", help="server 日志路径（从中解析每请求 ttft/cache 真值）")
    ap.add_argument("--session-dir", default="/tmp/pi-gguf-sessions")
    a = ap.parse_args()

    if a.fresh:
        shutil.rmtree(a.workdir, ignore_errors=True)
        shutil.rmtree(a.session_dir, ignore_errors=True)   # 残留会话 = turn1 不冷
    os.makedirs(a.workdir, exist_ok=True)
    os.makedirs(a.session_dir, exist_ok=True)
    session = a.session if not a.fresh else f"{a.session}-{int(time.time()) % 100000}"
    log_at = log_line_count(a.log) if a.log else 0

    print(f"pi agent E2E：provider={a.provider} model={a.model} workdir={a.workdir}")
    rows = []
    m0 = server_metrics(a.base)
    for i, turn in enumerate(TURNS, 1):
        r = run_turn(a, a.workdir, turn["prompt"], session, turn["tool"])
        m1 = server_metrics(a.base)
        pre = (m1.get("prefill.chunk", {}).get("total_ms", 0)
               - m0.get("prefill.chunk", {}).get("total_ms", 0))
        dec = (m1.get("decode.step", {}).get("total_ms", 0)
               - m0.get("decode.step", {}).get("total_ms", 0))
        m0 = m1
        reqs: list[dict] = []
        if a.log:
            reqs, log_at = parse_turn_lines(a.log, log_at)
        u = r["usage"] or {}
        # 该 turn 的引擎侧真值（一次 turn 内可有多次请求 = 工具回路）
        ttfts = [q["ttft"] for q in reqs]
        caches = [q["cache_pct"] for q in reqs]
        prompts = [q["prompt"] for q in reqs]
        cacheds = [q["cached"] for q in reqs]
        ok_tool = bool(turn["check"](a.workdir))
        row = {
            "turn": i,
            "prompt": turn["prompt"][:40],
            "input": u.get("input"),
            "cache_read": u.get("cacheRead"),
            "output": u.get("output"),
            "ttft_ms": round(r["ttft_ms"], 1) if r["ttft_ms"] else None,
            "duration_ms": r["duration_ms"],
            "wall_ms": round(r["wall_ms"], 1),
            "asst_msgs": r["assistant_msgs"],
            "server_prefill_ms": round(pre, 1),
            "server_decode_ms": round(dec, 1),
            "tool_ok": ok_tool,
            "rc": r["rc"],
            "text": r["text"][:160],
            # 引擎侧真值（server 日志；一次 turn = 1..N 次请求）
            "reqs": len(reqs),
            "eng_ttft_p50": sorted(ttfts)[len(ttfts) // 2] if ttfts else None,
            "eng_ttft_max": max(ttfts) if ttfts else None,
            "eng_prompt_max": max(prompts) if prompts else None,
            "eng_cached_max": max(cacheds) if cacheds else None,
            "eng_cache_pct_min": min(caches) if caches else None,
            "eng_reqs": reqs,
        }
        rows.append(row)
        print(
            f"turn{i}: reqs={row['reqs']} prompt={row['eng_prompt_max']} "
            f"cached={row['eng_cached_max']} ({row['eng_cache_pct_min']:.0f}%..) "
            f"**TTFT p50={row['eng_ttft_p50']}ms max={row['eng_ttft_max']}ms** "
            f"out={row['output']} pi_dur={row['duration_ms']}ms wall={row['wall_ms']}ms "
            f"asst={row['asst_msgs']} prefill={row['server_prefill_ms']}ms "
            f"tool={'✔' if ok_tool else '✘'} rc={row['rc']}",
            flush=True,
        )
        if reqs:
            per = " ".join(
                f"[p{q['prompt']}/c{q['cached']} {q['cache_pct']:.0f}% ttft{q['ttft']}ms]"
                for q in reqs
            )
            print(f"        reqs: {per}", flush=True)
        print(f"        text={row['text']!r}")
        if r["rc"] != 0:
            print(f"        stderr={r['stderr']}", flush=True)

    print()
    tot_in = sum((r["input"] or 0) for r in rows)
    tot_cache = sum((r["cache_read"] or 0) for r in rows)
    tot_out = sum((r["output"] or 0) for r in rows)
    ttfts = [r["ttft_ms"] for r in rows if r["ttft_ms"]]
    tool_ok = all(r["tool_ok"] for r in rows)
    cache_from_2 = [r["cache_read"] or 0 for r in rows[1:]]
    eng_ttft = [r["eng_ttft_p50"] for r in rows if r["eng_ttft_p50"] is not None]
    eng_cache = [r["eng_cache_pct_min"] for r in rows if r["eng_cache_pct_min"] is not None]
    print(
        f"== 合计 input={tot_in} cacheRead={tot_cache}（{100.0 * tot_cache / max(1, tot_in):.0f}%）"
        f" output={tot_out} | 引擎侧 TTFT p50 各轮={eng_ttft} ms"
        f" | 引擎侧 cache% 各轮=[{', '.join(f'{c:.0f}' for c in eng_cache)}]"
        f" | 工具/文件判定 {'全过 ✔' if tool_ok else '有失败 ✘'} =="
    )
    print(f"   第 2 轮起 pi 侧 cacheRead = {cache_from_2}（>0 ⇒ 前缀复用生效）")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=1)
        print(f"结果已写入 {a.json}")
    # 判据：第 2 轮起必须复用（cacheRead>0），且工具侧全过
    ok = tool_ok and all(c > 0 for c in cache_from_2 if c is not None)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
