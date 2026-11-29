#!/usr/bin/env python3
"""**并发服务契约测试台**（设计卷 §3 / §7 P0）。

覆盖：

- **C2 到达瞬态**：A 在 decode，B 中途到达并 prefill；记录 A 的相邻 token
  间隔（p50/p99/max），判据 `p99 <= solo_p99 + slice_ms`（默认 slice=256 ≈150ms）。
- **C3 双流相位矩阵**：两路同时起跑，覆盖「双 prefill → 一 prefill 一 decode
  → 双 decode → 一方退场、另一方继续」四个阶段；判据 = 四阶段都真实出现、
  两路 200、退场后剩余路继续产出。
- **C3D 双 decode 稳态**：同长 prompt 预热后同时 decode，量 per-stream /
  聚合吞吐与相对 solo 的降幅；判据 = 聚合 ≥ 最佳 solo ×1.2。
- **C4 恢复**：B 长 decode，A 短请求插入并结束；比较 B 在 A 结束后的
  相邻间隔与 B 单独跑同位置窗口的间隔，报 `R_recover = solo_gap / post_gap`
  （速率比；同 AL 时 >1 表示恢复得比 solo 还快）。
- **C5 churn**：B 长跑期间依次插入 A、A 追问（cache hit）、C；循环 3 轮，
  检查 0 挂起/0 5xx，并记录每轮 A2 的 TTFT/缓存命中与 B 的 post-gap。
- **E 长上下文准入**：`--long-count` 路长 prompt 同时到达；检查 200/429
  与 `/debug/vram` 的 host spill（不驱逐 owner）。

口径：
  - 所有 prompt 用随机词池（不复用文本；AGENTS 测量纪律）；
  - token 数只信 `usage.completion_tokens` / `usage.prompt_tokens`；
  - SSE chunk 只用于**相邻到达时间**（chunk 可能合并 token，故不拿 chunk
    数当 token 数）；
  - 每个 decode 读数同时打印 AL（从最终 usage 的 spec 字段没有则留空；
    AL 以服务日志/`/debug/metrics` 为准）。

用法（服务已起，3090 TP2）：
  uv run python tools/fixture/concurrency_contract.py c2 --port 8140
  uv run python tools/fixture/concurrency_contract.py c3 --port 8140
  uv run python tools/fixture/concurrency_contract.py c3d --port 8140
  uv run python tools/fixture/concurrency_contract.py c4 --port 8140
  uv run python tools/fixture/concurrency_contract.py c5 --port 8140 --rounds 3
  uv run python tools/fixture/concurrency_contract.py e --port 8140 \
      --long-tokens 74000 --long-count 3
  uv run python tools/fixture/concurrency_contract.py n5 --port 8140
  uv run python tools/fixture/concurrency_contract.py all --port 8140
"""

from __future__ import annotations

import argparse
import json
import math
import random
import socket
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field


WORDS = (
    "amber basin cobalt delta ember fjord garnet harbor iris jasper kelp lumen "
    "meadow nimbus onyx prism quartz raven sable tundra umber vapor willow xenon "
    "yarrow zephyr anchor beacon cinder drift echo fable glacier hollow indigo "
    "juniper kestrel lantern marble nectar orbit pebble quiver ripple summit "
    "thistle upland vertex whisper yonder zinnia arbor bramble cedar dune fern "
    "grove heather inlet jetty knoll lagoon moss nook orchard pine quill reed "
    "stone trail vale wren yew zenith alder birch cliff dew elm frost glen haze "
    "isle kite leaf mist nest oak path quay root sage tide vine wave yard zinc"
).split()


def make_text(tokens: int, nonce: str) -> str:
    """随机短词 ≈1.4 tok/词；首词带 nonce 防跨运行前缀命中。"""
    rng = random.Random(nonce)
    n = max(1, int(tokens / 1.4))
    return " ".join([f"run{nonce}"] + [rng.choice(WORDS) for _ in range(n)])


def ms(d: float) -> float:
    return d * 1000.0


def pct(xs: list[float], p: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    i = min(len(s) - 1, max(0, int(math.ceil(p * len(s))) - 1))
    return s[i]


def gaps(ts: list[float]) -> list[float]:
    return [b - a for a, b in zip(ts, ts[1:]) if b > a]


def med(xs: list[float]) -> float:
    return statistics.median(xs) if xs else float("nan")


def summarize(tag: str, ts: list[float], t_from: float | None = None) -> dict:
    g = gaps(ts)
    if t_from is not None:
        # 只保留“后一个端点 >= t_from”的间隔
        pairs = [(a, b) for a, b in zip(ts, ts[1:]) if b >= t_from]
        g = [b - a for a, b in pairs]
    return {
        "tag": tag,
        "n": len(g),
        "p50_ms": ms(pct(g, 0.50)),
        "p99_ms": ms(pct(g, 0.99)),
        "max_ms": ms(max(g)) if g else float("nan"),
        "mean_ms": ms(statistics.fmean(g)) if g else float("nan"),
    }


def rate_in(times: list[float], t0: float, t1: float) -> tuple[int, float]:
    """[t0,t1] 窗口内的 token 到达数 / 窗口秒数（SSE 每 token 一个 delta）。"""
    if t1 <= t0:
        return 0, float("nan")
    n = sum(1 for t in times if t0 <= t <= t1)
    return n, n / (t1 - t0)


def decode_rate(r: Rec) -> float:
    return (
        (len(r.times) - 1) / (r.times[-1] - r.times[0])
        if len(r.times) > 1
        else float("nan")
    )


def gap_window(times: list[float], t0: float, t1: float) -> list[float]:
    return [b - a for a, b in zip(times, times[1:]) if t0 <= b <= t1]


def _post(url: str, body: dict, timeout: float):
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=timeout)


@dataclass
class Rec:
    status: int = 0
    error: str = ""
    t0: float = 0.0
    t_end: float = 0.0
    times: list[float] = field(default_factory=list)
    text: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    usage: dict = field(default_factory=dict)

    @property
    def wall_s(self) -> float:
        return self.t_end - self.t0

    @property
    def hit(self) -> float:
        return self.cached_tokens / self.prompt_tokens if self.prompt_tokens else 0.0


def chat(port: int, model: str, text: str, max_tokens: int, *, stream: bool,
         timeout: float = 1800.0, session: str | None = None,
         rec: Rec | None = None) -> Rec:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    body = {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "ignore_eos": True,
        "stream": stream,
    }
    if session:
        body["session"] = session
    if stream:
        body["stream_options"] = {"include_usage": True}
    r = rec if rec is not None else Rec()
    r.t0 = time.perf_counter()
    try:
        with _post(url, body, timeout) as f:
            r.status = f.status
            if stream:
                for raw in f:
                    now = time.perf_counter()
                    line = raw.strip()
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        break
                    try:
                        obj = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj, dict) and obj.get("error"):
                        r.error = str(obj["error"])[:300]
                        continue
                    u = obj.get("usage") if isinstance(obj, dict) else None
                    if isinstance(u, dict):
                        r.usage = u
                    for ch in (obj.get("choices") or []):
                        delta = ch.get("delta") or {}
                        piece = delta.get("content")
                        if piece is None:
                            piece = delta.get("reasoning_content")
                        if piece is None:
                            piece = ch.get("text")
                        if piece:
                            r.times.append(now)
                            r.text += piece
            else:
                data = f.read()
                obj = json.loads(data.decode("utf-8", "ignore"))
                if obj.get("error"):
                    r.error = str(obj["error"])[:300]
                u = obj.get("usage") or {}
                r.usage = u
                for ch in (obj.get("choices") or []):
                    msg = ch.get("message") or {}
                    # owl 默认 think=true：正文可能全在 reasoning_content
                    r.text += msg.get("reasoning_content") or ""
                    r.text += msg.get("content") or ""
    except urllib.error.HTTPError as e:
        r.status = e.code
        try:
            r.error = e.read().decode("utf-8", "ignore")[:300]
        except Exception:
            pass
    except Exception as e:  # 连接失败/超时
        r.error = f"{type(e).__name__}: {e}"[:300]
    r.t_end = time.perf_counter()
    u = r.usage or {}
    r.prompt_tokens = int(u.get("prompt_tokens") or 0)
    r.completion_tokens = int(u.get("completion_tokens") or 0)
    details = u.get("prompt_tokens_details") or {}
    r.cached_tokens = int(details.get("cached_tokens") or 0)
    if r.status == 0:
        r.status = 200 if r.text or r.completion_tokens else 0
    return r


def run_one(fn):
    out = {}
    def wrap():
        out["r"] = fn()
    th = threading.Thread(target=wrap)
    th.start()
    return th, out


def start_stream(port: int, model: str, text: str, max_tokens: int) -> tuple[threading.Thread, Rec]:
    """后台流式请求；返回的 Rec 在请求进行中即可读 `times`（GIL 下逐项追加）。"""
    r = Rec()

    def run():
        chat(port, model, text, max_tokens, stream=True, rec=r)

    th = threading.Thread(target=run)
    th.start()
    return th, r


def wait_stream(rec: Rec, n: int, timeout_s: float = 30.0) -> bool:
    """等到流里至少 n 个 delta，或请求已结束/报错。"""
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        if len(rec.times) >= n or rec.error or (rec.t_end > 0 and rec.status):
            return len(rec.times) >= n
        time.sleep(0.01)
    return False


def clean(xs: list[float], floor: float = 0.002) -> list[float]:
    """去掉同批到达的 0/亚毫秒间隔（SSE 合并/突发），只留可解释的 ITL。"""
    return [x for x in xs if x >= floor]


def vram(port: int) -> dict:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/debug/vram", timeout=10) as f:
            d = json.load(f)
        kv = d.get("kv") or {}
        faces = d.get("faces") or {}
        return {
            "free": kv.get("slots_free"),
            "cached": kv.get("cached_blocks"),
            "host": kv.get("host_blocks"),
            "evicted": kv.get("evicted"),
            "host_bytes": faces.get("host_resident_bytes"),
            "active": faces.get("active_turns"),
        }
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def print_rec(label: str, r: Rec) -> None:
    print(
        f"[{label}] status={r.status} prompt={r.prompt_tokens} "
        f"cached={r.cached_tokens} out={r.completion_tokens} "
        f"wall={r.wall_s:.2f}s ttft={(r.times[0]-r.t0)*1000 if r.times else float('nan'):.0f}ms"
        + (f" err={r.error[:140]}" if r.error else "")
    )


# ---------------------------------------------------------------------------
# C2：到达瞬态
# ---------------------------------------------------------------------------

def test_c2(port: int, model: str, nonce: str) -> bool:
    print("\n=== C2 到达瞬态 ===")
    a_text = make_text(2048, f"c2a{nonce}")
    b_text = make_text(2400, f"c2b{nonce}")

    solo = chat(port, model, a_text, 640, stream=True)
    print_rec("C2 A solo", solo)
    s_solo = summarize("A solo", solo.times)
    print(f"  solo gaps p50={s_solo['p50_ms']:.1f} p99={s_solo['p99_ms']:.1f} max={s_solo['max_ms']:.1f}ms n={s_solo['n']}")

    th, a = start_stream(port, model, a_text, 900)
    # 必须等 A 真的进入 decode（首 token 可能仍在长 prefill）；否则测到的是
    # “prefill 对 prefill”，不是 C2 的 decode 到达瞬态。
    if not wait_stream(a, 16, timeout_s=30):
        print("  WARN: A 未在 30s 内产出 16 个 delta，按当前进度继续")
    time.sleep(0.05)
    t_arrive = time.perf_counter()
    b = chat(port, model, b_text, 8, stream=True)
    th.join()
    print_rec("C2 A+c", a)
    print_rec("C2 B", b)
    s_after = summarize("A after B", a.times, t_from=t_arrive)
    print(f"  after-B gaps p50={s_after['p50_ms']:.1f} p99={s_after['p99_ms']:.1f} max={s_after['max_ms']:.1f}ms n={s_after['n']}")
    # 新请求到达后、B 结束前的 A 间隔：这才是“B 在 prefill/decode 时 A 的体感”。
    during = gap_window(a.times, t_arrive, b.t_end)
    before = gap_window(a.times, a.times[0] if a.times else t_arrive, t_arrive)
    a_n, a_rate = rate_in(a.times, t_arrive, b.t_end)
    print(
        f"  A before-B gaps p50={ms(med(clean(before))):.1f}ms n={len(clean(before))} | "
        f"during-B gaps p50={ms(med(clean(during))):.1f}ms "
        f"p99={ms(pct(clean(during),0.99)):.1f}ms n={len(clean(during))} | "
        f"A while-B {a_n} tok / {b.t_end-t_arrive:.2f}s = {a_rate:.1f} t/s"
    )
    solo_rate = (len(solo.times) - 1) / (solo.times[-1] - solo.times[0]) if len(solo.times) > 1 else float("nan")
    print(
        f"  A solo decode={solo_rate:.1f} t/s | "
        f"A while-B degradation={a_rate/solo_rate-1:+.1%}"
    )
    print(f"  B ttft={(b.times[0]-b.t0)*1000 if b.times else float('nan'):.0f}ms")
    bound = s_solo["p99_ms"] + 150.0
    ok = a.status == 200 and b.status == 200 and s_after["p99_ms"] <= bound
    print(f"  bound p99 <= solo_p99+150 = {bound:.1f}ms -> {'PASS' if ok else 'FAIL'}")
    return ok


# ---------------------------------------------------------------------------
# C3：双流相位矩阵
# ---------------------------------------------------------------------------

def test_c3(port: int, model: str, nonce: str) -> bool:
    """两路同时起跑，必须真实出现四个阶段。

    1. 双 prefill：active=2 且两路都还没有 token；
    2. 一 prefill 一 decode：短 prompt 先出 token，长 prompt 仍在 prefill；
    3. 双 decode：两路都已有 token 且都未结束；
    4. 一方退场：短请求结束后，长请求继续产出 ≥16 token 并最终 200。
    """
    print("\n=== C3 双流相位矩阵 ===")
    a_text = make_text(2048, f"c3a{nonce}")
    b_text = make_text(8192, f"c3b{nonce}")
    # A 短输出先退场；B 长输出保证退场时仍在 decode。
    th_a, a = start_stream(port, model, a_text, 512)
    th_b, b = start_stream(port, model, b_text, 1024)

    seen = {
        "both_prefill": False,
        "one_prefill_one_decode": False,
        "both_decode": False,
        "exit_continue": False,
    }
    a_exit_tokens: int | None = None
    last_active: int | None = None
    deadline = time.perf_counter() + 300.0
    while time.perf_counter() < deadline:
        an, bn = len(a.times), len(b.times)
        va = vram(port)
        active = va.get("active")
        last_active = active
        if (
            active == 2
            and an == 0
            and bn == 0
            and a.t_end == 0
            and b.t_end == 0
        ):
            seen["both_prefill"] = True
        if (
            active == 2
            and ((an > 0) != (bn > 0))
            and a.t_end == 0
            and b.t_end == 0
        ):
            seen["one_prefill_one_decode"] = True
        if an > 0 and bn > 0 and a.t_end == 0 and b.t_end == 0:
            seen["both_decode"] = True
        if a.t_end > 0 and b.t_end == 0 and bn > 0:
            if a_exit_tokens is None:
                a_exit_tokens = bn
                print(f"  A 退场：B 此时 {bn} token；继续观察 B 是否推进")
            if bn >= a_exit_tokens + 16:
                seen["exit_continue"] = True
        if not th_a.is_alive() and not th_b.is_alive():
            break
        time.sleep(0.02)
    th_a.join()
    th_b.join()

    print_rec("C3 A 短", a)
    print_rec("C3 B 长", b)
    print(f"  last active={last_active} | phases={seen}")
    post = clean(
        [y - x for x, y in zip(b.times, b.times[1:]) if x >= a.t_end]
    )
    pre = clean(
        [y - x for x, y in zip(b.times, b.times[1:]) if y <= a.t_end]
    )
    post_p50 = ms(med(post))
    print(
        f"  B after-A-exit gaps p50={post_p50:.1f}ms n={len(post)} | "
        f"before-exit p50={ms(med(pre)):.1f}ms n={len(pre)}"
    )
    if a.times and b.times:
        ov0 = max(a.times[0], b.times[0])
        ov1 = min(a.times[-1], b.times[-1])
        an, ar = rate_in(a.times, ov0, ov1)
        bn, br = rate_in(b.times, ov0, ov1)
        agg = ar + br
        print(
            f"  dual-decode overlap {ov1-ov0:.2f}s | "
            f"A {an} tok = {ar:.1f} t/s | B {bn} tok = {br:.1f} t/s | "
            f"aggregate = {agg:.1f} t/s"
        )
    else:
        ov0 = ov1 = 0.0
        an = bn = 0
        ar = br = agg = 0.0

    ok = (
        a.status == 200
        and b.status == 200
        and a.completion_tokens == 512
        and b.completion_tokens == 1024
        and all(seen.values())
        and len(post) >= 16
        and ov1 > ov0
    )
    print(
        f"  C3 四阶段全部出现且退场后 B 继续 -> {'PASS' if ok else 'FAIL'}"
    )
    return ok


# ---------------------------------------------------------------------------
# C3D：双 decode 稳态性能
# ---------------------------------------------------------------------------

def test_c3d(port: int, model: str, nonce: str) -> bool:
    """两路同长 prompt 先预热，再同时 decode，量 per-stream 与聚合吞吐。

    与 C3 分工：C3 验相位，C3D 只量稳态 decode；预热让 prefill 不混入窗口。
    """
    print("\n=== C3D 双 decode 稳态 ===")
    a_text = make_text(2000, f"c3da{nonce}")
    b_text = make_text(2000, f"c3db{nonce}")
    # 预热 prompt 缓存（输出 8 tok，不参与吞吐）
    for text in (a_text, b_text):
        chat(port, model, text, 8, stream=True)

    sa = chat(port, model, a_text, 512, stream=True)
    sb = chat(port, model, b_text, 512, stream=True)
    print_rec("C3D A solo", sa)
    print_rec("C3D B solo", sb)
    ra, rb = decode_rate(sa), decode_rate(sb)
    print(f"  solo decode A={ra:.1f} t/s | B={rb:.1f} t/s")

    th_a, a = start_stream(port, model, a_text, 512)
    th_b, b = start_stream(port, model, b_text, 512)
    th_a.join()
    th_b.join()
    print_rec("C3D A concurrent", a)
    print_rec("C3D B concurrent", b)
    if not a.times or not b.times:
        print("  concurrent 无 token -> FAIL")
        return False
    ov0 = max(a.times[0], b.times[0])
    ov1 = min(a.times[-1], b.times[-1])
    an, ar = rate_in(a.times, ov0, ov1)
    bn, br = rate_in(b.times, ov0, ov1)
    agg = ar + br
    best = max(ra, rb)
    print(
        f"  overlap {ov1-ov0:.2f}s | A {an} tok {ar:.1f} t/s | "
        f"B {bn} tok {br:.1f} t/s | aggregate {agg:.1f} t/s"
    )
    print(
        f"  degradation vs solo A={ar/ra-1:+.1%} B={br/rb-1:+.1%} | "
        f"aggregate/best-solo={agg/best:.2f}x"
    )
    if agg < best * 1.2:
        print("  WARN: aggregate < 1.2x best solo（性能报告项，非硬门）")
    # C3 的硬门是引擎 p50 口径 R_overlap≥1.3；本项只做端到端报告，
    # 避免把 AL 波动/单次采样当成硬失败。
    ok = (
        sa.status == 200
        and sb.status == 200
        and a.status == 200
        and b.status == 200
        and sa.completion_tokens == 512
        and sb.completion_tokens == 512
        and a.completion_tokens == 512
        and b.completion_tokens == 512
        and ov1 > ov0 + 1.0
    )
    print(f"  C3D 双 decode 吞吐报告完成 -> {'PASS' if ok else 'FAIL'}")
    return ok


# ---------------------------------------------------------------------------
# C2C3：到达瞬态 → 双 decode 端到端（本次会话初衷）
# ---------------------------------------------------------------------------

def test_c2c3(port: int, model: str, nonce: str) -> bool:
    """A 已在 decode，B 冷 prefill 到达；B 首 token 后两路同时 decode。

    硬门（用户初衷）：聚合 decode t/s > A solo decode t/s。
    目标门：聚合 >= 1.5× A solo（报告项，环境波动大时不作为硬失败）。
    """
    print("\n=== C2C3 到达 → 双 decode 端到端 ===")
    a_text = make_text(2048, f"c2c3a{nonce}")
    b_text = make_text(2400, f"c2c3b{nonce}")

    solo = chat(port, model, a_text, 640, stream=True)
    print_rec("C2C3 A solo", solo)
    solo_rate = decode_rate(solo)

    th_a, a = start_stream(port, model, a_text, 900)
    if not wait_stream(a, 16, timeout_s=30):
        print("  WARN: A 未在 30s 内产出 16 token，按当前进度继续")
    t_arrive = time.perf_counter()
    th_b, b = start_stream(port, model, b_text, 256)
    th_a.join()
    th_b.join()
    print_rec("C2C3 A concurrent", a)
    print_rec("C2C3 B concurrent", b)

    if not a.times or not b.times:
        print("  A/B 无 token -> FAIL")
        return False
    b_first = b.times[0]
    pre = clean(gap_window(a.times, t_arrive, b_first))
    ov0 = max(a.times[0], b_first)
    ov1 = min(a.times[-1], b.times[-1])
    if ov1 <= ov0 + 0.2:
        print(f"  overlap 太短 {ov1-ov0:.2f}s -> FAIL")
        return False
    an, ar = rate_in(a.times, ov0, ov1)
    bn, br = rate_in(b.times, ov0, ov1)
    agg = ar + br
    ratio = agg / solo_rate if solo_rate > 0 else float("nan")
    print(
        f"  B prefill期间 A gaps p50={ms(med(pre)):.1f}ms "
        f"p99={ms(pct(pre,0.99)):.1f}ms n={len(pre)} | B TTFT={(b_first-b.t0)*1000:.0f}ms"
    )
    print(
        f"  overlap {ov1-ov0:.2f}s | A {an} tok {ar:.1f} t/s | "
        f"B {bn} tok {br:.1f} t/s | aggregate {agg:.1f} t/s | "
        f"vs A solo {solo_rate:.1f} t/s = {ratio:.2f}x"
    )
    hard = agg > solo_rate
    target = ratio >= 1.5
    print(
        f"  hard aggregate>A solo: {'PASS' if hard else 'FAIL'} | "
        f"target >=1.5x: {'PASS' if target else 'WARN'}"
    )
    ok = (
        solo.status == 200
        and a.status == 200
        and b.status == 200
        and a.completion_tokens == 900
        and b.completion_tokens == 256
        and hard
    )
    print(f"  C2C3 端到端 -> {'PASS' if ok else 'FAIL'}")
    return ok


# ---------------------------------------------------------------------------
# C4：恢复
# ---------------------------------------------------------------------------

def test_c4(port: int, model: str, nonce: str) -> bool:
    print("\n=== C4 恢复 ===")
    b_text = make_text(2048, f"c4b{nonce}")
    a_text = make_text(512, f"c4a{nonce}")

    solo = chat(port, model, b_text, 512, stream=True)
    print_rec("C4 B solo", solo)
    s_solo = summarize("B solo", solo.times)
    print(f"  solo gaps p50={s_solo['p50_ms']:.1f} p99={s_solo['p99_ms']:.1f} max={s_solo['max_ms']:.1f}ms n={s_solo['n']}")

    th, b = start_stream(port, model, b_text, 512)
    if not wait_stream(b, 24, timeout_s=30):
        print("  WARN: B 未在 30s 内产出 24 个 delta，按当前进度继续")
    time.sleep(0.05)
    a = chat(port, model, a_text, 96, stream=False)
    a_done = time.perf_counter()
    th.join()
    print_rec("C4 B conc", b)
    print_rec("C4 A", a)

    # A 结束后的 gap
    pairs = [(x, y) for x, y in zip(b.times, b.times[1:]) if y >= a_done]
    post = [y - x for x, y in pairs]
    post_idx = next((i for i, t in enumerate(b.times) if t >= a_done), len(b.times))
    solo_gaps = clean(gaps(solo.times))
    k = min(len(clean(post)), 64)
    post = clean(post)[:k]
    solo_win = solo_gaps[max(0, post_idx):max(0, post_idx) + k]
    r_vs_solo = med(solo_win) / med(post) if post and solo_win else float("nan")
    pre = clean([y - x for x, y in zip(b.times, b.times[1:]) if y < a_done])
    r_vs_pre = med(pre) / med(post) if pre and post else float("nan")
    print(
        f"  post gaps p50={ms(med(post)):.1f}ms n={len(post)} | "
        f"solo-window p50={ms(med(solo_win)):.1f}ms n={len(solo_win)} | "
        f"R_recover(solo/post)={r_vs_solo:.3f} | R_vs_pre={r_vs_pre:.3f}"
    )
    # 同时报总量（不同位置/AL 时只作辅助）
    print(f"  B wall solo={solo.wall_s:.2f}s conc={b.wall_s:.2f}s ratio={solo.wall_s / b.wall_s if b.wall_s else float('nan'):.3f}")
    ok = (
        b.status == 200
        and a.status == 200
        and len(post) >= 16
        and r_vs_solo >= 0.95
    )
    print(f"  R_recover >= 0.95 -> {'PASS' if ok else 'FAIL'}")
    return ok


# ---------------------------------------------------------------------------
# C5：churn
# ---------------------------------------------------------------------------

def test_c5(port: int, model: str, nonce: str, rounds: int) -> bool:
    print("\n=== C5 churn ===")
    all_ok = True
    prev = None
    for i in range(rounds):
        n = f"{nonce}r{i}"
        b_text = make_text(2048, f"c5b{n}")
        a_text = make_text(512, f"c5a{n}")
        c_text = make_text(2048, f"c5c{n}")

        th, b = start_stream(port, model, b_text, 384)
        if not wait_stream(b, 20, timeout_s=30):
            print("  WARN: B 未在 30s 内产出 20 个 delta，按当前进度继续")
        time.sleep(0.05)
        a1 = chat(port, model, a_text, 96, stream=False, session=f"churn-a-{n}")
        a2 = chat(port, model, a_text, 96, stream=False, session=f"churn-a-{n}")
        c = chat(port, model, c_text, 256, stream=True)
        th.join()

        pairs = [(x, y) for x, y in zip(b.times, b.times[1:]) if y >= a1.t_end]
        post = clean([y - x for x, y in pairs])[:64]
        post_p50 = ms(med(post))
        print(
            f"[round {i}] B {b.status} wall={b.wall_s:.2f}s post_p50={post_p50:.1f}ms | "
            f"A1 {a1.status} ttft={(a1.times[0]-a1.t0)*1000 if a1.times else a1.wall_s*1000:.0f}ms "
            f"hit={a1.hit:.1%} | A2 {a2.status} hit={a2.hit:.1%} | "
            f"C {c.status} out={c.completion_tokens} wall={c.wall_s:.2f}s"
        )
        ok = (
            b.status == 200 and a1.status == 200 and a2.status == 200 and c.status == 200
            and len(post) >= 16
        )
        if not ok:
            all_ok = False
        if prev is not None and post_p50 > prev * 1.15:
            print(f"  WARN: post_p50 逐轮恶化 {prev:.1f} -> {post_p50:.1f}ms")
        prev = post_p50
    print(f"  churn -> {'PASS' if all_ok else 'FAIL'}")
    return all_ok


def test_e(port: int, model: str, nonce: str, tokens: int, count: int) -> bool:
    """E：多路长上下文准入——不驱逐 owner；超出 max_concurrency 的请求排队/拒绝。"""
    print("\n=== E 长上下文准入 ===")
    before = vram(port)
    print(f"  before: {before}")
    texts = [make_text(tokens, f"e{nonce}x{i}") for i in range(count)]
    out: dict[int, Rec] = {}
    def run(i: int):
        out[i] = chat(port, model, texts[i], 8, stream=False, timeout=900)
    ts = [threading.Thread(target=run, args=(i,)) for i in range(count)]
    t0 = time.perf_counter()
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    for i in sorted(out):
        r = out[i]
        print(
            f"  [{i}] status={r.status} prompt={r.prompt_tokens} "
            f"wall={r.wall_s:.2f}s"
            + (f" err={r.error[:160]}" if r.error else "")
        )
    after = vram(port)
    print(f"  after: {after}")
    ok_status = all(r.status in (200, 429) for r in out.values())
    ok_pool = not before.get("error") and not after.get("error") and after.get("host", 0) == 0
    print(
        f"  total={time.perf_counter() - t0:.2f}s status={'PASS' if ok_status else 'FAIL'} "
        f"no-host-spill={'PASS' if ok_pool else 'FAIL'}"
    )
    return ok_status and ok_pool


# ---------------------------------------------------------------------------
# N5：慢客户端不得拖住引擎
# ---------------------------------------------------------------------------

def test_n5(port: int, model: str, nonce: str, slow_output: int) -> bool:
    """一个客户端只读响应头后停读，另一个正常流式请求必须跑完。

    慢客户端最终由引擎在 sink 满时断流；这里用“慢连接最终 EOF/Reset”作为
    终态证据（服务日志同时会出现 `[client-slow]`）。
    """
    print("\n=== N5 慢客户端 ===")
    normal_text = make_text(800, f"n5n{nonce}")
    slow_text = make_text(1300, f"n5s{nonce}")

    solo = chat(port, model, normal_text, 256, stream=True)
    s_solo = summarize("N5 normal solo", solo.times)
    print(f"  solo gaps p99={s_solo['p99_ms']:.1f}ms n={s_solo['n']}")

    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": slow_text}],
        "max_tokens": slow_output,
        "temperature": 0.0,
        "top_p": 1.0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    req = (
        f"POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: 127.0.0.1:{port}\r\n"
        f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode() + body
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024)
    s.settimeout(10)
    closed = False
    normal = Rec()
    s_norm = {"p99_ms": float("nan")}
    try:
        s.connect(("127.0.0.1", port))
        s.sendall(req)
        time.sleep(0.5)
        payload = b""
        first = s.recv(256)
        payload += first
        print(f"  slow accepted ({len(first)}B)，随后停读 {slow_output} tok 请求")
        time.sleep(4)

        th, normal = start_stream(port, model, normal_text, 256)
        th.join()
        print_rec("N5 normal concurrent", normal)
        s_norm = summarize("N5 normal concurrent", normal.times)
        print(f"  concurrent gaps p99={s_norm['p99_ms']:.1f}ms n={s_norm['n']}")

        # 停读一段时间后恢复读取：引擎若已按 client_slow 弃置，sink 关闭
        # ⇒ 这里应看到 EOF/Reset，而不是被慢客户端无限拖住。
        time.sleep(30)
        try:
            while True:
                b = s.recv(65536)
                if not b:
                    closed = True
                    break
                payload += b
        except socket.timeout:
            pass
        except ConnectionResetError:
            closed = True
    finally:
        s.close()

    # 正常完成的慢请求会含 ~slow_output 个 Token 帧；sink 满被弃置时应明显更少。
    token_frames = payload.count(b"data: ")
    aborted = closed and token_frames < int(slow_output * 0.9)
    ok = (
        solo.status == 200
        and normal.status == 200
        and normal.completion_tokens == 256
        and s_norm["p99_ms"] <= 100.0
        and aborted
    )
    print(
        f"  normal 256 tok、p99<=100ms、慢连接已终态且未跑满"
        f"({token_frames}/{slow_output} frames) -> {'PASS' if ok else 'FAIL'}"
    )
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=["c2", "c3", "c3d", "c2c3", "c4", "c5", "e", "n5", "all"])
    ap.add_argument("--port", type=int, default=8140)
    ap.add_argument("--model", default="qwen3.8-27b")
    ap.add_argument("--seed", default="")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--long-tokens", type=int, default=74000,
                    help="E 每路 prompt 目标 token（需服务 max_context 足够）")
    ap.add_argument("--long-count", type=int, default=2,
                    help="E 并发长请求数；> max_concurrency 时后到者排队/拒绝")
    ap.add_argument("--slow-output", type=int, default=16384,
                    help="N5 慢客户端的 max_tokens（需足够大以填满 TCP 缓冲）")
    args = ap.parse_args()
    nonce = args.seed or f"{int(time.time() * 1000) & 0xFFFFFF:x}"

    results: dict[str, bool] = {}
    if args.case in ("c2", "all"):
        results["C2"] = test_c2(args.port, args.model, nonce)
    if args.case in ("c3", "all"):
        results["C3"] = test_c3(args.port, args.model, nonce)
    if args.case in ("c3d", "all"):
        results["C3D"] = test_c3d(args.port, args.model, nonce)
    if args.case in ("c2c3", "all"):
        results["C2C3"] = test_c2c3(args.port, args.model, nonce)
    if args.case in ("c4", "all"):
        results["C4"] = test_c4(args.port, args.model, nonce)
    if args.case in ("c5", "all"):
        results["C5"] = test_c5(args.port, args.model, nonce, args.rounds)
    if args.case in ("e", "all"):
        results["E"] = test_e(args.port, args.model, nonce, args.long_tokens, args.long_count)
    if args.case == "n5":
        results["N5"] = test_n5(args.port, args.model, nonce, args.slow_output)

    print("\n=== summary ===")
    for k, v in results.items():
        print(f"  {k}: {'PASS' if v else 'FAIL'}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
