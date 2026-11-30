#!/usr/bin/env python3
"""N 图滑窗删除门：窗口大小从实际请求/会话推导，不写死 3。

客户端形态：维护最近 N 张截图；本轮删最老 k 张、补 k 张（1 <= k <= N）。
本探针矩阵默认 N=2..5、k=1..N，验证 image_pad_law / leave-gap 是否吸收，
以及 usage.cached_tokens 是否仍覆盖删除点之前的旧前缀。

用法（27B 3090 TP2）：
  python3 apps/server/tests/image_evict_sliding_window_probe.py \
    --base http://127.0.0.1:8136 --model qwen3.8-27b --windows 2,3,4,5
"""
import argparse, base64, json, struct, sys, time, urllib.request, zlib

COLORS = [(200, 40, 40), (40, 80, 200), (40, 180, 80), (220, 180, 40),
          (160, 60, 200), (40, 190, 190), (240, 120, 40), (120, 120, 240),
          (80, 200, 120), (200, 80, 180), (100, 160, 80), (80, 100, 200)]


def png(size: int, rgb) -> str:
    rows = []
    for y in range(size):
        row = bytearray([0])
        for x in range(size):
            k = 1.0 + 0.25 * (((x // 16) + (y // 16)) % 2)
            row += bytes(min(255, int(c * k)) for c in rgb)
        rows.append(bytes(row))
    raw = b"".join(rows)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    blob = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(blob).decode()


def image_part(url: str) -> dict:
    return {"type": "image_url", "image_url": {"url": url}, "owl_evict": True}


def images_in(msgs):
    out = []
    for i, m in enumerate(msgs):
        c = m.get("content")
        if isinstance(c, list):
            for j, p in enumerate(c):
                if isinstance(p, dict) and p.get("type") == "image_url":
                    out.append((i, j))
    return out


def drop_oldest_images(msgs, k: int):
    loc = images_in(msgs)[:k]
    for i, j in reversed(loc):
        msgs[i]["content"].pop(j)
    return len(loc)


def chat(base, session, messages, model, max_tokens=4):
    body = {
        "model": model,
        "session": session,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        base.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        resp = json.loads(r.read())
    return resp, (time.time() - t0) * 1000.0


def one_scenario(base, model, window: int, delete_k: int, size: int):
    if not (1 <= delete_k <= window):
        raise ValueError("delete_k 必须在 1..=window")
    session = f"slide-n{window}-k{delete_k}-{int(time.time() * 1000)}"
    filler = ("You are a careful GUI agent. The following is a long-lived screen "
              "inspection session. Keep the image-to-action mapping stable. ") * 180
    msgs = [
        {"role": "system", "content": filler},
        {"role": "user", "content": "开始巡检。下面每一步都会附上一张截图。"},
    ]
    imgs = [png(size, COLORS[i % len(COLORS)]) for i in range(window + delete_k + 2)]
    next_img = 0

    # 冷启动：窗口里放 N 张图，图片之间夹 assistant 文本（真实 agent 形态）。
    for i in range(window):
        msgs.append({"role": "user", "content": [
            {"type": "text", "text": f"第 {i + 1} 屏：请记录当前界面。"},
            image_part(imgs[next_img]),
            {"type": "text", "text": "这是当前屏幕截图。"},
        ]})
        next_img += 1
        msgs.append({"role": "assistant", "content": f"已记录第 {i + 1} 屏。"})

    cold, cold_ms = chat(base, session, msgs, model)
    cold_u = cold.get("usage", {})
    cold_cached = (cold_u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    cold_prompt = cold_u.get("prompt_tokens", 0)

    dropped = drop_oldest_images(msgs, delete_k)
    if dropped != delete_k:
        raise RuntimeError(f"N={window} k={delete_k}: 只找到 {dropped} 张可删图")
    new_parts = []
    for i in range(delete_k):
        new_parts.extend([
            {"type": "text", "text": f"新增第 {next_img + 1} 屏。"},
            image_part(imgs[next_img]),
        ])
        next_img += 1
    msgs.append({"role": "user", "content": new_parts})
    hot, hot_ms = chat(base, session, msgs, model)
    hot_u = hot.get("usage", {})
    hot_cached = (hot_u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    hot_prompt = hot_u.get("prompt_tokens", 0)
    print(f"N={window} delete={delete_k}: cold prompt={cold_prompt} cached={cold_cached} "
          f"{cold_ms:.0f}ms | hot prompt={hot_prompt} cached={hot_cached} "
          f"({hot_cached / max(hot_prompt, 1):.1%}) {hot_ms:.0f}ms")
    if hot_prompt > 0 and hot_cached <= 0:
        raise AssertionError(f"N={window} k={delete_k}: 缓存没有吸收删除（cached=0）")
    return window, delete_k, hot_prompt, hot_cached, hot_ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8136")
    ap.add_argument("--model", default="qwen3.8-27b")
    ap.add_argument("--windows", default="2,3,4,5",
                    help="滑窗大小矩阵，逗号分隔；默认 2,3,4,5")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--repeat", type=int, default=1)
    a = ap.parse_args()
    windows = [int(x) for x in a.windows.split(",") if x.strip()]
    rows = []
    for rep in range(a.repeat):
        for window in windows:
            for k in range(1, window + 1):
                rows.append((rep, one_scenario(a.base, a.model, window, k, a.size)))
    print("\nsummary:")
    for rep, (n, k, hp, hc, ms) in rows:
        print(f"  rep={rep} N={n} delete={k}: hot cached={hc}/{hp} "
              f"({hc / max(hp, 1):.1%}) {ms:.0f}ms")
    print("PASS: N 图滑窗（删 1..N）均有非零前缀复用")


if __name__ == "__main__":
    sys.exit(main())
