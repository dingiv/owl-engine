#!/usr/bin/env python3
"""**DFlash2 文本影子 × 双流并发测试**（2026-11-29）。

两个模式：

- `attention`：同图片 prompt / 同 session，warm 8 → W1 solo → W2 B-first+A；
  从服务端日志解析 slot0 `spec-accept`，要求 W1/W2 逐行一致（drafts/ids/m）。
  服务端需 `probes.step_profile=true`。
- `dual`：needle / color 两个图片会话同时起跑，各 200 且输出命中各自答案
  （needle = 暗号；color = 第三张主色）。

用法：
  python3 tools/fixture/concurrency_vision.py attention \
      --base http://127.0.0.1:8136 --log /tmp/owl-shadow.log
  python3 tools/fixture/concurrency_vision.py dual \
      --base http://127.0.0.1:8136 --size 768
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
import urllib.request

from draft_text_shadow_probe import content_for
from draft_text_delete_probe import drop_oldest_image, images_in, png
from concurrency_contract import Rec


def post(base: str, body: dict, *, stream: bool, rec: Rec | None = None,
         timeout: float = 1800.0) -> Rec:
    r = rec if rec is not None else Rec()
    url = base.rstrip("/") + "/v1/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    r.t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as f:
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
                        if piece:
                            r.times.append(now)
                            r.text += piece
            else:
                obj = json.loads(f.read().decode("utf-8", "ignore"))
                if obj.get("error"):
                    r.error = str(obj["error"])[:300]
                u = obj.get("usage") or {}
                r.usage = u
                for ch in (obj.get("choices") or []):
                    msg = ch.get("message") or {}
                    r.text += msg.get("content") or ""
                    r.text += msg.get("reasoning_content") or ""
    except Exception as e:  # noqa: BLE001
        r.error = f"{type(e).__name__}: {e}"[:300]
    r.t_end = time.perf_counter()
    u = r.usage or {}
    r.prompt_tokens = int(u.get("prompt_tokens") or 0)
    r.completion_tokens = int(u.get("completion_tokens") or 0)
    r.cached_tokens = int(
        (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    )
    if r.status == 0:
        r.status = 200 if r.text or r.completion_tokens else 0
    return r


def body(base_model: str, content: list[dict], max_tokens: int, session: str,
         *, stream: bool, think: bool) -> dict:
    return {
        "model": base_model,
        "session": session,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "ignore_eos": True,
        "stream": stream,
        "chat_template_kwargs": {"enable_thinking": think},
        **({"stream_options": {"include_usage": True}} if stream else {}),
    }


def start_async(content: list[dict], **kw) -> tuple[threading.Thread, Rec]:
    rec = Rec()

    def run():
        base = kw.pop("base")
        model = kw.pop("model")
        post(base, body(model, content, **kw), stream=kw["stream"], rec=rec)

    th = threading.Thread(target=run)
    th.start()
    return th, rec


def wait_tokens(rec: Rec, n: int, timeout_s: float = 60.0) -> bool:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        if len(rec.times) >= n or rec.error or (rec.t_end > 0 and rec.status):
            return len(rec.times) >= n
        time.sleep(0.01)
    return False


def parse_slot0_segments(log_path: str) -> list[list[str]]:
    rows: list[str] = []
    with open(log_path, "r", errors="ignore") as f:
        for ln in f:
            if "spec-accept" not in ln or "slot=0" not in ln:
                continue
            m = re.search(
                r"(pos=\d+ batch=\w+ slot=0 live=\d+ m=\d+ drafts=\[[^]]*\] ids=\[[^]]*\])",
                ln,
            )
            if m:
                rows.append(m.group(1))
    segs: list[list[str]] = []
    cur: list[str] = []
    last = None
    for r in rows:
        pos = int(re.search(r"pos=(\d+)", r).group(1))
        if last is not None and pos < last:
            segs.append(cur)
            cur = []
        cur.append(r)
        last = pos
    if cur:
        segs.append(cur)
    return segs


def run_attention(a) -> bool:
    content = content_for("needle", a.nonce, a.size)
    warm = post(
        a.base,
        body(a.model, content, 8, a.session, stream=False, think=False),
        stream=False,
    )
    print(
        f"warm status={warm.status} prompt={warm.prompt_tokens} "
        f"cached={warm.cached_tokens} comp={warm.completion_tokens} err={warm.error!r}"
    )
    time.sleep(0.4)

    w1 = post(
        a.base,
        body(a.model, content, a.max_tokens, a.session, stream=False, think=False),
        stream=False,
    )
    print(
        f"W1 status={w1.status} prompt={w1.prompt_tokens} cached={w1.cached_tokens} "
        f"comp={w1.completion_tokens} wall={w1.wall_s:.2f}"
    )
    time.sleep(0.4)

    text_a = [{"type": "text", "text": "Say OK only."}]
    th_b, b = start_async(
        content, base=a.base, model=a.model, max_tokens=a.max_tokens,
        session=a.session, stream=True, think=False,
    )
    if not wait_tokens(b, 16):
        print("WARN: W2 B 未在 60s 内产出 16 token")
    th_a, av = start_async(
        text_a, base=a.base, model=a.model, max_tokens=128,
        session=a.session + "-a", stream=True, think=False,
    )
    th_b.join()
    th_a.join()
    print(
        f"W2 B status={b.status} prompt={b.prompt_tokens} cached={b.cached_tokens} "
        f"comp={b.completion_tokens} wall={b.wall_s:.2f} err={b.error!r}"
    )
    print(f"W2 A status={av.status} comp={av.completion_tokens} err={av.error!r}")

    segs = parse_slot0_segments(a.log)
    print(f"slot0 segments: {[len(s) for s in segs]}")
    if len(segs) < 3:
        print("FAIL: 需要 warm / W1 / W2 三段 slot0 spec-accept")
        return False
    w1s, w2s = segs[1], segs[2]
    same = w1s == w2s
    print(f"W1 == W2 lines: {same} (W1={len(w1s)} W2={len(w2s)})")
    if not same:
        for i, (x, y) in enumerate(zip(w1s, w2s)):
            if x != y:
                print(f"first diff @{i}\nW1 {x}\nW2 {y}")
                break
    return w1.status == 200 and b.status == 200 and same


def run_dual(a) -> bool:
    needle = content_for("needle", a.nonce, a.size)
    color = content_for("color", a.nonce, a.size)
    th1, r1 = start_async(
        needle, base=a.base, model=a.model, max_tokens=64,
        session=a.session + "-needle", stream=False, think=False,
    )
    th2, r2 = start_async(
        color, base=a.base, model=a.model, max_tokens=64,
        session=a.session + "-color", stream=False, think=False,
    )
    th1.join()
    th2.join()
    print(
        f"needle status={r1.status} prompt={r1.prompt_tokens} "
        f"cached={r1.cached_tokens} comp={r1.completion_tokens} text={r1.text[:120]!r}"
    )
    print(
        f"color  status={r2.status} prompt={r2.prompt_tokens} "
        f"cached={r2.cached_tokens} comp={r2.completion_tokens} text={r2.text[:120]!r}"
    )
    ok1 = r1.status == 200 and "BLUE-FALCON-731" in r1.text
    ok2 = r2.status == 200 and (
        "green" in r2.text.lower() or "绿" in r2.text
    )
    print(f"needle_ok={ok1} color_ok={ok2}")
    return ok1 and ok2



def run_delete_dual(a) -> bool:
    """两个图片会话各 4 轮、keep=2、逐轮删最老图；检查并发不串味。"""
    secrets = ["ALPHA-731", "BRAVO-942"]
    palettes = [
        [(200, 40, 40), (40, 80, 200), (40, 180, 80), (180, 160, 40)],
        [(180, 40, 180), (40, 190, 190), (120, 60, 220), (220, 120, 40)],
    ]
    filler = " ".join(["amber", "basin", "cobalt", "delta", "ember", "fjord"] * 60)

    def one(idx: int, secret: str) -> tuple[bool, list[str]]:
        imgs = [png(256, 256, c, 32) for c in palettes[idx]]
        msgs: list[dict] = []
        texts: list[str] = []
        ok = True
        first_ok = False
        for k in range(4):
            if len(images_in(msgs)) >= 2:
                drop_oldest_image(msgs)
            if k == 0:
                text = f"这是一段操作台账。开头先记下项目代号：{secret}。\n{filler}\n"
            else:
                text = f"第 {k + 1} 步，继续记录。\n"
            content = [
                {"type": "text", "text": text},
                {"type": "image_url", "image_url": {"url": imgs[k]}, "owl_evict": True},
                {"type": "text", "text": "\n问题：台账开头的项目代号是什么？只输出代号。"},
            ]
            msgs.append({"role": "user", "content": content})
            r = post(
                a.base,
                body(a.model, content, 32, f"{a.session}-del{idx}", stream=False, think=False),
                stream=False,
            )
            texts.append(r.text[:80])
            if r.status != 200:
                ok = False
            if k == 0 and secret in r.text:
                first_ok = True
            msgs.append({"role": "assistant", "content": "已记录。"})
        return ok and first_ok, texts

    out = [None, None]

    def w(i):
        out[i] = one(i, secrets[i])

    ts = [threading.Thread(target=w, args=(i,)) for i in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    ok0, t0 = out[0]
    ok1, t1 = out[1]
    cross = secrets[0] in t1[-1] or secrets[1] in t0[-1]
    print(f"session0 ok={ok0} texts={t0}")
    print(f"session1 ok={ok1} texts={t1}")
    print(f"cross_secret={cross}")
    # 文本影子应尽量沿用 ring；清零计数只作报告。
    n_reuse = n_zero = 0
    with open(a.log, errors="ignore") as f:
        for ln in f:
            if "草稿 ring 沿用" in ln:
                n_reuse += 1
            elif "草稿 ring 清零" in ln:
                n_zero += 1
    print(f"ring reuse={n_reuse} zero={n_zero}")
    return ok0 and ok1 and not cross

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["attention", "dual", "delete"])
    ap.add_argument("--base", default="http://127.0.0.1:8136")
    ap.add_argument("--model", default="qwen3.8-27b")
    ap.add_argument("--nonce", default="conc-vision")
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--session", default="b-shadow")
    ap.add_argument("--log", default="/tmp/owl-shadow.log")
    a = ap.parse_args()
    if a.mode == "attention":
        ok = run_attention(a)
    elif a.mode == "dual":
        ok = run_dual(a)
    else:
        ok = run_delete_dual(a)
    print(f"{a.mode.upper()}: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
