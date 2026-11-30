#!/usr/bin/env python3
"""GGUF 长上下文冷 prefill A/B：同一 prompt / 同一二进制 / INT8 vs FP8 / CUPTI 分核账。

每次调用起一个独立 server（同 boot、同卡），跑一次 113k 级冷 prefill + 128 tok，
抓 `/debug/perf/epoch/json/gpu.kern`。上下文文件首次生成后复用，保证两臂逐字相同。

例：
  python3 tools/fixture/gguf_prefill_ab.py \
    --kv int8 --ctx 113500 --out /tmp/m1/int8-1 \
    --device GPU-... --port 8140
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from agent_followup_profile import get, make_context, post, wait_health  # noqa: E402

MODEL = "qwen3.8-27b-gguf-iq4"


def gpu_state(uuid: str) -> dict:
    fields = "clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu"
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            uuid,
            f"--query-gpu={fields}",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    vals = [x.strip() for x in out.split(",")]
    keys = ["sm_mhz", "mem_mhz", "temp_c", "power_w", "util_pct"]
    return dict(zip(keys, vals))


def sample_loop(uuid: str, stop: threading.Event, samples: list[dict]) -> None:
    while not stop.is_set():
        try:
            samples.append(gpu_state(uuid))
        except Exception:
            pass
        stop.wait(0.5)


def clock_summary(samples: list[dict]) -> dict:
    def nums(key: str) -> list[float]:
        out = []
        for s in samples:
            try:
                out.append(float(s[key]))
            except (KeyError, TypeError, ValueError):
                pass
        return out

    result = {}
    for key in ["sm_mhz", "mem_mhz", "temp_c", "power_w", "util_pct"]:
        vals = nums(key)
        if vals:
            result[key] = {
                "n": len(vals),
                "min": round(min(vals), 2),
                "p50": round(statistics.median(vals), 2),
                "max": round(max(vals), 2),
            }
    return result


def kernel_summary(rows: list[dict]) -> dict:
    def total(pred) -> tuple[int, float]:
        n = 0
        ms = 0.0
        for r in rows:
            name = r["tag"].removeprefix("gpu.kern.")
            if pred(name):
                n += int(r["count"])
                ms += float(r["total_ms"])
        return n, ms

    out = {}
    out["gpu_total_ms"] = sum(float(r["total_ms"]) for r in rows)
    out["mmq2_n"], out["mmq2_ms"] = total(lambda n: n.startswith("owl_mmq2_"))
    out["attn_int8_n"], out["attn_int8_ms"] = total(
        lambda n: n.startswith("owl_int8_prefill_paged")
    )
    out["quant_n"], out["quant_ms"] = total(lambda n: "quant" in n)
    out["silu_n"], out["silu_ms"] = total(lambda n: "silu" in n)
    out["concat_n"], out["concat_ms"] = total(lambda n: "concat" in n)
    out["top"] = [
        {
            "name": r["tag"].removeprefix("gpu.kern."),
            "count": r["count"],
            "total_ms": round(float(r["total_ms"]), 3),
            "avg_ms": round(float(r["avg_ms"]), 4),
        }
        for r in sorted(rows, key=lambda x: -float(x["total_ms"]))[:15]
    ]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="profiles/qwen38_27b-gguf_3090.toml")
    ap.add_argument("--kv", choices=["int8", "fp8"], required=True)
    ap.add_argument("--ctx", type=int, default=113500)
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--port", type=int, default=8140)
    ap.add_argument("--device", required=True, help="nvidia-smi UUID")
    ap.add_argument("--out", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--context-file", default="")
    ap.add_argument("--server-set", action="append", default=[])
    ap.add_argument("--timeout", type=int, default=1800)
    args = ap.parse_args()

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    log = Path(args.log)
    log.parent.mkdir(parents=True, exist_ok=True)
    ctx_file = Path(args.context_file) if args.context_file else outdir.parent / "context.txt"

    server = ROOT / "target/release/server"
    cmd = [
        str(server),
        "-p",
        args.profile,
        "--log-level",
        "info",
        "--perf-level",
        "gpu",
        "--set",
        f'parallel.device=["{args.device}"]',
        "--set",
        f"server.bind=127.0.0.1:{args.port}",
        "--set",
        f"store.kv.kv_dtype={args.kv}",
    ]
    for kv in args.server_set:
        cmd += ["--set", kv]

    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    proc = None
    lf = open(log, "wb")
    try:
        t_boot = time.time()
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdout=lf,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        print(f"[server] kv={args.kv} pid={proc.pid} log={log}", flush=True)
        boot_s = wait_health(args.port, proc, log) + (time.time() - t_boot)
        print(f"[server] health ok ({boot_s:.1f}s)", flush=True)

        # 小请求热身：权重页缓存 + 时钟，不与长请求同 session。
        post(
            f"http://127.0.0.1:{args.port}/v1/chat/completions",
            {
                "model": MODEL,
                "messages": [{"role": "user", "content": "1+1等于几？只回答数字。"}],
                "max_tokens": 8,
                "stream": False,
                "reasoning_effort": "none",
                "session": f"warmup-{args.kv}-{time.time_ns()}",
            },
            120,
        )
        time.sleep(0.3)

        if ctx_file.exists():
            ctx = ctx_file.read_text()
            ctx_source = "reuse"
        else:
            ctx = make_context(args.ctx, args.port, MODEL)
            ctx_file.write_text(ctx)
            ctx_source = "generated"
        tok = post(
            f"http://127.0.0.1:{args.port}/tokenize",
            {"model": MODEL, "prompt": ctx, "mode": "chat"},
            300,
        )[0]["count"]
        ctx_sha = __import__("hashlib").sha256(ctx.encode()).hexdigest()[:16]
        print(
            f"[ctx] {ctx_source} file={ctx_file} tokens={tok} sha={ctx_sha}",
            flush=True,
        )

        before = gpu_state(args.device)
        samples: list[dict] = []
        stop = threading.Event()
        sampler = threading.Thread(
            target=sample_loop, args=(args.device, stop, samples), daemon=True
        )
        sampler.start()
        t0 = time.time()
        resp, _ = post(
            f"http://127.0.0.1:{args.port}/v1/chat/completions",
            {
                "model": MODEL,
                "messages": [
                    {
                        "role": "system",
                        "content": "你是运维助手。只依据用户提供的巡检记录回答；不确定时明确说不知道。",
                    },
                    {
                        "role": "user",
                        "content": ctx + "\n\n问题：部署代号是什么？只回答代号。",
                    },
                ],
                "max_tokens": args.tokens,
                "ignore_eos": True,
                "stream": False,
                "reasoning_effort": "none",
                "temperature": 0.0,
                "top_p": 1.0,
                "session": f"m1-{args.kv}-{time.time_ns()}",
            },
            args.timeout,
        )
        wall = time.time() - t0
        stop.set()
        sampler.join(timeout=2.0)
        time.sleep(0.2)
        after = gpu_state(args.device)

        ag = get(f"http://127.0.0.1:{args.port}/debug/agent")
        turn = ag["turns"][-1]
        usage = turn.get("usage") or {}
        outcome = turn.get("outcome") or {}

        kern = get(f"http://127.0.0.1:{args.port}/debug/perf/epoch/json/gpu.kern")
        (outdir / "gpu.kern.json").write_text(json.dumps(kern, ensure_ascii=False))
        for name, path in [
            ("gpu.graph", "/debug/perf/epoch/json/gpu.graph"),
            ("engine.phase", "/debug/perf/epoch/json/engine.phase"),
            ("spec", "/debug/perf/epoch/json/spec"),
            ("all", "/debug/perf/epoch/json"),
        ]:
            try:
                d = get(f"http://127.0.0.1:{args.port}{path}")
                (outdir / f"{name}.json").write_text(json.dumps(d, ensure_ascii=False))
            except Exception as e:
                print(f"[perf] {name}: {e}", flush=True)

        row = {
            "kv": args.kv,
            "ctx_tokens": tok,
            "ctx_sha": ctx_sha,
            "tokens": args.tokens,
            "wall_s": round(wall, 3),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "cached_tokens": usage.get("cached_tokens"),
            "ttft_ms": outcome.get("ttft_ms"),
            "prefill_ms": outcome.get("prefill_ms"),
            "prefill_tps": outcome.get("prefill_tps"),
            "decode_ms": outcome.get("decode_ms"),
            "decode_tps": outcome.get("decode_tps"),
            "spec_rounds": outcome.get("spec_rounds"),
            "spec_al": outcome.get("spec_al"),
            "finish_reason": (resp.get("choices") or [{}])[0].get("finish_reason"),
            "content": ((resp.get("choices") or [{}])[0].get("message") or {}).get("content")
            or ((resp.get("choices") or [{}])[0].get("message") or {}).get("reasoning_content"),
            "boot_s": round(boot_s, 2),
            "gpu_before": before,
            "gpu_after": after,
            "gpu_sample": clock_summary(samples),
        }
        (outdir / "gpu_samples.json").write_text(
            json.dumps(samples, ensure_ascii=False, indent=2)
        )
        row.update(kernel_summary(kern["rows"]))
        (outdir / "row.json").write_text(json.dumps(row, ensure_ascii=False, indent=2))
        print(json.dumps(row, ensure_ascii=False), flush=True)
        return 0
    finally:
        lf.close()
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            for _ in range(30):
                if proc.poll() is not None:
                    break
                time.sleep(0.5)
            if proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
        print("[server] stopped", flush=True)


if __name__ == "__main__":
    sys.exit(main())
