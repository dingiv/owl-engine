#!/usr/bin/env python3
"""DFlash2 文本影子序列探针（2026-11-29）。

三种图片密集形态，用于比较 draft 全序列窗口 vs 文本影子窗口的 AL：

  needle     长文本开头记暗号，后面 3 张图，最后问暗号（文本依赖）
  color      3 张图，后面问第三张主色（图片依赖）
  color-end  问题在前，prompt 以 3 张图结尾（最坏：draft 窗口全是图）

服务端需开 `probes.step_profile=true` 才会打 `spec-accept` / turn AL。
本脚本只发请求并打印 usage/文本；AL 从服务端日志或 `/debug/metrics` 读。

用法：
  python3 tools/fixture/draft_text_shadow_probe.py --base http://127.0.0.1:8139 \
      --model qwen3.8-27b --case color-end --nonce run1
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

COLORS = [(200, 40, 40), (40, 80, 200), (40, 180, 80)]


def png(w: int, h: int, rgb: tuple[int, int, int], stripe: int = 64) -> str:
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


def image_part(rgb: tuple[int, int, int], size: int) -> dict:
    return {
        "type": "image_url",
        "image_url": {"url": png(size, int(size * 0.575), rgb)},
        "owl_evict": True,
    }


def content_for(case: str, nonce: str, size: int) -> list[dict]:
    rng = random.Random(nonce)
    filler = " ".join(rng.choice(WORDS) for _ in range(780))
    if case == "needle":
        secret = "BLUE-FALCON-731"
        text = (
            f"这是一段操作历史。开头先记下暗号：{secret}。"
            f"后面是无关的单词列表：\n{filler}\n"
        )
        out = [{"type": "text", "text": text}]
        out += [image_part(c, size) for c in COLORS]
        out.append(
            {
                "type": "text",
                "text": "\n问题：操作历史开头记录的暗号是什么？请只输出暗号本身，不要解释。",
            }
        )
        return out
    if case == "color":
        out = [image_part(c, size) for c in COLORS]
        out.append(
            {
                "type": "text",
                "text": "\n问题：第三张图的主色是什么？只输出颜色名，不要解释。",
            }
        )
        return out
    if case == "color-end":
        out = [
            {
                "type": "text",
                "text": "下面三张图依次是红色、蓝色、绿色。请记住第三张图的主色，"
                "只输出颜色名，不要解释。",
            }
        ]
        out += [image_part(c, size) for c in COLORS]
        return out
    raise SystemExit(f"unknown case {case}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8139")
    ap.add_argument("--model", default="qwen3.8-27b")
    ap.add_argument("--case", choices=["needle", "color", "color-end"], required=True)
    ap.add_argument("--nonce", default="draft-text-1")
    ap.add_argument("--size", type=int, default=1280)
    ap.add_argument("--max-tokens", type=int, default=64)
    a = ap.parse_args()
    body = {
        "model": a.model,
        "session": f"{a.case}-{a.nonce}",
        "messages": [{"role": "user", "content": content_for(a.case, a.nonce, a.size)}],
        "max_tokens": a.max_tokens,
        "temperature": 0,
        "top_p": 1.0,
        "ignore_eos": True,
        "stream": False,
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
    text = (msg.get("content") or msg.get("reasoning_content") or "")[:300]
    print(
        json.dumps(
            {
                "case": a.case,
                "wall_s": round(time.time() - t0, 3),
                "prompt": u.get("prompt_tokens"),
                "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                "completion": u.get("completion_tokens"),
                "text": text,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
