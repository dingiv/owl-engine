#!/usr/bin/env python3
"""Text-shadow 删图 AL 探针（2026-11-29）。

受控形态：长文本（开头暗号）+ 256² 小图，6 轮、keep=3；turn4/5/6 各删最老
一张图（只摘 image part，保留文本），assistant 固定为“已记录。”，保证新旧
binary 的 prompt 逐字节相同。

用途：
  - 旧全序列 draft：leave-gap 吸收后 prompt token 序列变化 ⇒ `DraftRingTag`
    token 不符/缺窗口头 ⇒ ring 清零 ⇒ AL 掉一档；
  - 新文本影子：删图不改文本 token 顺序 ⇒ ring 沿用 ⇒ AL 不掉。

服务端需 `probes.step_profile=true`，AL 从 `[chat] turn` 指标 / `spec-accept` 读。
"""
from __future__ import annotations

import argparse
import base64
import json
import random
import struct
import time
import urllib.request
import zlib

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


def png(w: int, h: int, rgb: tuple[int, int, int], stripe: int = 32) -> str:
    rows = []
    for y in range(h):
        row = bytearray([0])
        for x in range(w):
            r, g, b = rgb
            k = 1.0 + 0.3 * ((y // stripe) % 2)
            row += bytes(
                (min(int(r * k), 255), min(int(g * k), 255), min(int(b * k), 255))
            )
        rows.append(bytes(row))
    raw = b"".join(rows)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    blob = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(blob).decode()


def images_in(msgs: list[dict]) -> list[tuple[int, int]]:
    out = []
    for i, m in enumerate(msgs):
        content = m.get("content")
        if isinstance(content, list):
            for j, part in enumerate(content):
                if part.get("type") == "image_url":
                    out.append((i, j))
    return out


def drop_oldest_image(msgs: list[dict]) -> None:
    loc = images_in(msgs)
    if loc:
        i, j = loc[0]
        msgs[i]["content"].pop(j)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8136")
    ap.add_argument("--model", default="qwen3.8-27b")
    ap.add_argument("--session", default="text-del-ab")
    ap.add_argument("--turns", type=int, default=6)
    ap.add_argument("--keep", type=int, default=3)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--max-tokens", type=int, default=16)
    a = ap.parse_args()

    rng = random.Random("text-del")
    secret = "PROJECT-ORCHID-42"
    long_text = (
        f"项目台账开始。项目代号是 {secret}。请记住这个代号。\n"
        + " ".join(rng.choice(WORDS) for _ in range(1100))
        + "\n台账结束。"
    )
    colors = [
        (200, 40, 40),
        (40, 80, 200),
        (40, 180, 80),
        (220, 180, 40),
        (160, 60, 200),
        (40, 190, 190),
    ]
    imgs = [png(a.size, a.size, c) for c in colors]
    msgs: list[dict] = []
    for k in range(a.turns):
        if len(images_in(msgs)) >= a.keep:
            drop_oldest_image(msgs)
        if k == 0:
            content = [
                {"type": "text", "text": long_text},
                {"type": "image_url", "image_url": {"url": imgs[k]}, "owl_evict": True},
                {
                    "type": "text",
                    "text": "\n问题：台账开头的项目代号是什么？只输出代号。",
                },
            ]
        else:
            content = [
                {"type": "text", "text": f"第 {k + 1} 步。请继续记住台账。"},
                {"type": "image_url", "image_url": {"url": imgs[k]}, "owl_evict": True},
                {
                    "type": "text",
                    "text": "\n问题：台账开头的项目代号是什么？只输出代号。",
                },
            ]
        msgs.append({"role": "user", "content": content})
        body = {
            "model": a.model,
            "session": a.session,
            "messages": msgs,
            "max_tokens": a.max_tokens,
            "temperature": 0,
            "top_p": 1.0,
            "ignore_eos": True,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = urllib.request.Request(
            a.base.rstrip("/") + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=1800) as f:
            obj = json.loads(f.read())
        u = obj.get("usage", {})
        msg = (obj.get("choices") or [{}])[0].get("message", {})
        out = (msg.get("content") or msg.get("reasoning_content") or "")
        print(
            json.dumps(
                {
                    "turn": k + 1,
                    "wall_s": round(time.time() - t0, 3),
                    "images": len(images_in(msgs)),
                    "prompt": u.get("prompt_tokens"),
                    "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                    "completion": u.get("completion_tokens"),
                    "text": out[:80],
                },
                ensure_ascii=False,
            )
        )
        msgs.append({"role": "assistant", "content": "已记录。"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
