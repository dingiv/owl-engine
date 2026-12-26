#!/usr/bin/env python3
"""Qwen4-35B-A3B 检查点 -> AWQ INT4 (g32-asym, CT pack-quantized) 流式转换。

支持两种源布局：
  1. FP8 分散专家：`...experts.E.{gate,up,down}_proj.weight` + `weight_scale_inv`
     （128x128 block）；
  2. BF16 融合专家（Agent-Venus 等 HF 导出）：`...experts.gate_up_proj`
     [E, 2*I, H] + `down_proj` [E, H, I]，按 expert/投影拆开量化。

目标产物 = owl 的 `format=awq` 装载面（与 cyankiwi/Qwen3.8-27B-AWQ-INT4 同布局），
运行期由 profile 选 `quant = "w4a8"`（同一份 INT4 权重 + int8 激活）。

**量化范围**（与官方 FP8 档的取舍对齐）：

  routed experts  FP8 block / BF16  ->  INT4 g32-asym
  MTP experts     FP8 block / BF16  ->  INT4 g32-asym（默认开）
  PLE 表          FP8 原样搬运；BF16 源则单全局 scale 转 F8_E4M3（owl PLE 面）
  dense 主干      BF16               ->  原样搬运
  embed/lm_head    BF16               ->  原样搬运

产物键面（逐 expert，与源检查点一一对应）：

  ...experts.E.{gate,up,down}_proj.weight_packed  I32 [out, in/8]
  ...experts.E.{gate,up,down}_proj.weight_scale   BF16 [out, in/32]
  ...experts.E.{gate,up,down}_proj.weight_zero_point I32 [out/8, in/32]
  ...experts.E.{gate,up,down}_proj.weight_shape   I64 [2] = [out, in]

打包约定逐字节对齐 compressed-tensors `pack_to_int32`：
  q 无符号 [0,15] —— 文件里存 q_signed = q - 8，CT 解码时 +8；
  weight_packed 沿 in（LSB-first，8 nibble / i32）；
  weight_zero_point 沿 out（8 行 / i32，LSB-first）；
  反量化 W = (q_u - zp_u) * scale（双无符号域，与有符号域代数等价）。

本脚本默认 **RTN（round-to-nearest, min-max）**。`--observer mse` 打开
per-group 的 scale 收缩搜索（compressed-tensors observer="mse" 同义，纯权重、
无需激活，实测约 -2.6% 相对误差）。真 AWQ 的 per-channel scale 搜索需要参考
前向的激活幅度；各臂产物布局完全一致，后续换算法不动布局与内核。

用法：

  # 单层冒烟（层 3 = 第一个 QSA 层，expert 0/1）
  uv run python scripts/convert_qwen4_moe_awq.py \
    --source ../../../../models/Qwen/Qwen4-35B-A3B-FP8 \
    --output /tmp/qwen4-awq-smoke --layers 3 --experts 0,1 --no-ple --no-mtp

  # 全量
  uv run python scripts/convert_qwen4_moe_awq.py \
    --source ../../../../models/Qwen/Qwen4-35B-A3B-FP8 \
    --output ../../../../models/Qwen/Qwen4-35B-A3B-AWQ-INT4
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import struct
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
from compressed_tensors.compressors import pack_to_int32, unpack_from_int32
from safetensors import safe_open
from safetensors.torch import save_file

# ---------------------------------------------------------------------------
# 键面分类
# ---------------------------------------------------------------------------

_EXPERT_RE = re.compile(
    r"^(?P<base>model\.language_model\.layers\.(?P<layer>\d+)\.mlp)"
    r"\.experts\.(?P<expert>\d+)\.(?P<proj>gate_proj|up_proj|down_proj)\.weight$"
)
_MTP_EXPERT_RE = re.compile(
    r"^(?P<base>mtp\.layers\.(?P<layer>\d+)\.mlp)"
    r"\.experts\.(?P<expert>\d+)\.(?P<proj>gate_proj|up_proj|down_proj)\.weight$"
)
_SCALE_INV_SUFFIX = ".weight_scale_inv"
_FP8_BLOCK = 128
_FUSED_EXPERT_RE = re.compile(
    r"^(?P<base>(?:model\.language_model\.layers\.(?P<layer>\d+)|"
    r"mtp\.layers\.(?P<mtp_layer>\d+))\.mlp)\.experts\."
    r"(?P<proj>gate_up_proj|down_proj)$"
)
_PLE_SHARD_RE = re.compile(
    r"^(?P<base>.+\.ple\.ple_embedding\.ngram_embedding)\.shard_(?P<idx>\d+)\.weight$"
)


@dataclass
class KeyPlan:
    kind: str  # expert | mtp_expert | other
    stem: str  # key 去掉 .weight（或 .weight_scale_inv）
    layer: int | None = None
    expert: int | None = None
    proj: str | None = None


def plan_key(key: str) -> KeyPlan:
    if key.endswith(_SCALE_INV_SUFFIX):
        stem = key[: -len(_SCALE_INV_SUFFIX)]
        m = _EXPERT_RE.match(stem + ".weight")
        if m:
            return KeyPlan("expert_scale_inv", stem, int(m["layer"]), int(m["expert"]), m["proj"])
        m = _MTP_EXPERT_RE.match(stem + ".weight")
        if m:
            return KeyPlan("mtp_expert_scale_inv", stem, int(m["layer"]), int(m["expert"]), m["proj"])
        return KeyPlan("other", stem)
    if key.endswith(".weight"):
        m = _EXPERT_RE.match(key)
        if m:
            return KeyPlan("expert", key[: -len(".weight")], int(m["layer"]), int(m["expert"]), m["proj"])
        m = _MTP_EXPERT_RE.match(key)
        if m:
            return KeyPlan("mtp_expert", key[: -len(".weight")], int(m["layer"]), int(m["expert"]), m["proj"])
    m = _FUSED_EXPERT_RE.match(key)
    if m:
        mtp = m.group("mtp_layer") is not None
        layer = int(m.group("mtp_layer") if mtp else m.group("layer"))
        return KeyPlan("mtp_fused_expert" if mtp else "fused_expert", m.group("base"), layer, None, m.group("proj"))
    return KeyPlan("other", key)


def is_fp8_ple_shard(dtype: torch.dtype) -> bool:
    return dtype == torch.float8_e4m3fn


def quantize_bf16_ple_to_fp8(w: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """BF16/FP32 PLE 表权重 -> F8_E4M3（单全局 scale，owl PLE 查表面）。"""
    s = scale.to(torch.float32)
    if s.numel() != 1 or float(s) <= 0.0:
        raise ValueError(f"PLE FP8 scale 非法: {s}")
    x = w.to(torch.float32) / s
    if not torch.isfinite(x).all():
        raise ValueError("PLE 表含 NaN/Inf，拒绝量化")
    return x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()


def read_safetensors_header(path: Path) -> dict:
    """只读 safetensors JSON header（不读取张量数据）。"""
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


# ---------------------------------------------------------------------------
# FP8 block 解量化
# ---------------------------------------------------------------------------


def dequant_block_fp8(w8: torch.Tensor, scale_inv: torch.Tensor, block: int = _FP8_BLOCK) -> torch.Tensor:
    """E4M3 + 128x128 block scale -> f32 [out, in]。严格校验形状。"""
    if w8.dim() != 2:
        raise ValueError(f"FP8 权重必须是 2D，得到 {tuple(w8.shape)}")
    out_dim, in_dim = w8.shape
    br, bc = math.ceil(out_dim / block), math.ceil(in_dim / block)
    if tuple(scale_inv.shape) != (br, bc):
        raise ValueError(
            f"scale_inv 形状 {tuple(scale_inv.shape)} ≠ ceil({out_dim}/{block})×ceil({in_dim}/{block})=({br},{bc})"
        )
    w = w8.to(torch.float32)
    s = scale_inv.to(torch.float32)
    if (br * block, bc * block) != (out_dim, in_dim):
        # 官方形状都能整除；不整除时先 pad 再裁，保持“不猜 layout”的显式语义。
        w = torch.nn.functional.pad(w, (0, bc * block - in_dim, 0, br * block - out_dim))
    w = w * s.repeat_interleave(block, dim=0).repeat_interleave(block, dim=1)
    return w[:out_dim, :in_dim].contiguous()


# ---------------------------------------------------------------------------
# INT4 g32-asym 量化 + CT 打包
# ---------------------------------------------------------------------------


@dataclass
class QuantStats:
    name: str
    layer: int | None
    proj: str | None
    mtp: bool
    out_dim: int
    in_dim: int
    rel_fro: float
    sqnr_db: float
    src_bytes: int
    dst_bytes: int


def quantize_awq_g32(
    w: torch.Tensor,
    group_size: int,
    observer: str = "minmax",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
    """f32 [out,in] -> (packed I32, scale BF16, zp_packed I32, shape I64, rel_fro, sqnr)。

    observer:
      minmax = RTN（基线）
      mse    = per-group 在 min-max scale 上搜收缩因子，取组内 MSE 最小
               （compressed-tensors 的 observer="mse" 同义；无需激活）
    """
    if w.dim() != 2:
        raise ValueError(f"权重必须是 2D，得到 {tuple(w.shape)}")
    out_dim, in_dim = w.shape
    if in_dim % group_size != 0:
        raise ValueError(f"in_dim {in_dim} 不能被 group {group_size} 整除")
    if out_dim % 8 != 0:
        raise ValueError(f"out_dim {out_dim} 不能被 8 整除（zp 沿 out 打包）")

    g = group_size
    x = w.view(out_dim, in_dim // g, g)
    mn = x.amin(dim=-1)
    mx = x.amax(dim=-1)

    if observer == "minmax":
        scale = ((mx - mn) / 15.0).to(torch.bfloat16).to(torch.float32)
    elif observer == "mse":
        scale = _mse_scale(x, mn, mx)
    else:
        raise ValueError(f"unknown observer: {observer}")

    # 常量组：scale=0 时给一个能精确表达的退化档（q=15 或 q=0，符号由 zp 承担）。
    zero = scale == 0
    if zero.any():
        const = mn[zero]
        scale[zero] = torch.where(const == 0, torch.ones_like(const), const.abs() / 15.0)
        # 常量负值用 zp=15 / q=0，常量正值用 zp=0 / q=15；零值 q=0。
        zp_const = torch.where(const < 0, torch.full_like(const, 15.0), torch.zeros_like(const))
        q_const = torch.where(const > 0, torch.full_like(const, 15.0), torch.zeros_like(const))
    zp = torch.round(-mn / scale).clamp(0, 15)
    if zero.any():
        zp[zero] = zp_const
    q = torch.round(x / scale.unsqueeze(-1) + zp.unsqueeze(-1)).clamp(0, 15)
    if zero.any():
        q[zero] = q_const.unsqueeze(-1)

    q_u8 = q.to(torch.uint8).view(out_dim, in_dim)
    packed = pack_to_int32((q_u8.to(torch.int32) - 8).to(torch.int8), 4, packed_dim=1)
    zp_packed = pack_to_int32((zp.to(torch.int32) - 8).to(torch.int8), 4, packed_dim=0)
    shape = torch.tensor([out_dim, in_dim], dtype=torch.int64)

    # 回环误差（用文件里的三个键反量化，而不是内存里的中间量）。
    q2 = unpack_from_int32(packed, 4, torch.Size((out_dim, in_dim)), 1).to(torch.int32) + 8
    zp2 = unpack_from_int32(zp_packed, 4, torch.Size((out_dim, in_dim // g)), 0).to(torch.int32) + 8
    w_deq = (q2.to(torch.float32) - zp2.to(torch.float32).repeat_interleave(g, dim=1)) * scale.repeat_interleave(g, dim=1)

    err = (w_deq - w).norm()
    ref = w.norm()
    rel = (err / ref).item() if ref > 0 else 0.0
    sqnr = (20.0 * math.log10((ref / err).item())) if err > 0 else float("inf")
    return packed.contiguous(), scale.to(torch.bfloat16).contiguous(), zp_packed.contiguous(), shape, rel, sqnr


_MSE_FACTORS = (1.0, 0.97, 0.94, 0.90, 0.86, 0.82, 0.78, 0.74, 0.70, 0.65, 0.60, 0.55, 0.50)


def _mse_scale(x: torch.Tensor, mn: torch.Tensor, mx: torch.Tensor) -> torch.Tensor:
    """per-group 网格搜索：返回 [out, groups] 的最优 scale（已 BF16 舍入）。"""
    base = (mx - mn) / 15.0
    factors = torch.tensor(_MSE_FACTORS, dtype=torch.float32).view(-1, 1, 1)
    scales = (base.unsqueeze(0) * factors).to(torch.bfloat16).to(torch.float32)  # [C,out,G]
    scales = torch.where(scales == 0, torch.ones_like(scales), scales)
    zps = torch.round(-mn.unsqueeze(0) / scales).clamp(0, 15)
    q = torch.round(x.unsqueeze(0) / scales.unsqueeze(-1) + zps.unsqueeze(-1)).clamp(0, 15)
    deq = (q - zps.unsqueeze(-1)) * scales.unsqueeze(-1)
    mse = (deq - x.unsqueeze(0)).pow(2).sum(-1)  # [C,out,G]
    best = mse.argmin(dim=0)  # [out,G]
    return scales.gather(0, best.unsqueeze(0)).squeeze(0)


# ---------------------------------------------------------------------------
# 输出分片写入
# ---------------------------------------------------------------------------


@dataclass
class ShardWriter:
    out_dir: Path
    shard_bytes: int
    metadata: dict
    buf: dict[str, torch.Tensor] = field(default_factory=dict)
    buf_bytes: int = 0
    shard_idx: int = 0
    weight_map: dict[str, str] = field(default_factory=dict)

    def add(self, name: str, t: torch.Tensor) -> None:
        t = t.contiguous()
        self.buf[name] = t
        self.buf_bytes += t.numel() * t.element_size()
        if self.buf_bytes >= self.shard_bytes:
            self.flush()

    def flush(self) -> None:
        if not self.buf:
            return
        fn = f"model-{self.shard_idx + 1:05d}.safetensors"
        path = self.out_dir / fn
        save_file(self.buf, str(path), metadata=self.metadata)
        for k in self.buf:
            self.weight_map[k] = fn
        print(
            f"[shard] {fn}  {len(self.buf):6d} tensors  {self.buf_bytes / 1e9:6.2f} GB",
            flush=True,
        )
        self.buf.clear()
        self.buf_bytes = 0
        self.shard_idx += 1

    def finish(self) -> None:
        self.flush()
        index = {
            "metadata": {
                "format": "pack-quantized",
                "source": self.metadata.get("source", ""),
                "tool": "awq-forge/convert_qwen4_moe_awq.py",
            },
            "weight_map": self.weight_map,
        }
        (self.out_dir / "model.safetensors.index.json").write_text(json.dumps(index, indent=1))


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def parse_int_set(s: str | None) -> set[int] | None:
    if not s:
        return None
    return {int(x) for x in s.split(",") if x.strip() != ""}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--group-size", type=int, default=32)
    ap.add_argument("--observer", choices=["minmax", "mse"], default="minmax",
                    help="minmax = RTN 基线；mse = per-group scale 收缩搜索（无需激活）")
    ap.add_argument("--shard-gb", type=float, default=2.0)
    ap.add_argument("--layers", help="只处理这些层号（逗号分隔；调试用）")
    ap.add_argument("--experts", help="只处理这些 expert 号（逗号分隔；调试用）")
    ap.add_argument("--no-mtp", action="store_true", help="MTP experts 原样搬运（不量化）")
    ap.add_argument("--no-ple", action="store_true", help="不搬运 PLE 表（调试用）")
    ap.add_argument("--skip-copy", action="store_true", help="只写量化权重，不拷 config/tokenizer")
    ap.add_argument("--dry-run", action="store_true", help="只算误差，不写产物")
    args = ap.parse_args()

    src = Path(args.source).expanduser().resolve()
    out = Path(args.output).expanduser().resolve()
    if not (src / "model.safetensors.index.json").exists():
        raise SystemExit(f"source 缺 index: {src}")
    if out.exists():
        raise SystemExit(f"output already exists: {out}")

    layers = parse_int_set(args.layers)
    experts = parse_int_set(args.experts)
    quantize_mtp = not args.no_mtp
    copy_ple = not args.no_ple

    idx = json.loads((src / "model.safetensors.index.json").read_text())
    weight_map: dict[str, str] = idx["weight_map"]
    by_file: dict[str, list[str]] = {}
    for k, f in weight_map.items():
        by_file.setdefault(f, []).append(k)

    fused_layout = any(
        plan_key(k).kind in ("fused_expert", "mtp_fused_expert") for k in weight_map
    )

    # PLE 预处理：BF16 源需要先扫全表 max_abs 得到单一全局 scale，
    # 再在主流式循环里转 F8_E4M3（owl PLE 面要求 F8_E4M3 + weight_scale）。
    ple_shards_by_file: dict[str, list[tuple[str, str]]] = {}
    for k, f in weight_map.items():
        m = _PLE_SHARD_RE.match(k)
        if m:
            ple_shards_by_file.setdefault(f, []).append((k, m.group("base")))
    ple_scales: dict[str, torch.Tensor] = {}
    if copy_ple and ple_shards_by_file:
        ple_need_quant: dict[str, bool] = {}
        for f, items in ple_shards_by_file.items():
            hdr = read_safetensors_header(src / f)
            for k, base in items:
                meta = hdr.get(k)
                if meta is None:
                    raise RuntimeError(f"{f}: header 缺 {k}")
                dt = meta["dtype"]
                need = dt != "F8_E4M3"
                if base in ple_need_quant and ple_need_quant[base] != need:
                    raise RuntimeError(f"PLE {base} shard dtype 混杂（{dt}）")
                if need and dt not in ("BF16", "F16", "F32"):
                    raise RuntimeError(f"PLE shard {k} dtype {dt} 不支持转换")
                ple_need_quant[base] = need
        quant_bases = {b for b, need in ple_need_quant.items() if need}
        for base in sorted(ple_need_quant):
            if not ple_need_quant[base] and f"{base}.weight_scale" not in weight_map:
                raise RuntimeError(f"FP8 PLE {base} 缺 weight_scale")
        if quant_bases:
            max_abs: dict[str, float] = {b: 0.0 for b in quant_bases}
            for f, items in ple_shards_by_file.items():
                todo = [(k, b) for k, b in items if b in quant_bases]
                if not todo:
                    continue
                with safe_open(str(src / f), framework="pt") as st:
                    for k, base in todo:
                        t = st.get_tensor(k)
                        mx = float(t.abs().amax().item())
                        if mx > max_abs[base]:
                            max_abs[base] = mx
            for base in quant_bases:
                raw = max_abs[base] / 448.0 if max_abs[base] > 0.0 else 1.0
                ple_scales[base] = torch.tensor(raw, dtype=torch.bfloat16)
            print(f"[ple] BF16->FP8 全局 scale: { {b: float(s) for b, s in ple_scales.items()} }", flush=True)

    if not args.dry_run:
        out.mkdir(parents=True)
    writer = ShardWriter(
        out_dir=out,
        shard_bytes=int(args.shard_gb * (1 << 30)),
        metadata={
            "format": "pack-quantized",
            "group_size": str(args.group_size),
            "symmetric": "false",
            "source": str(src),
            "tool": "awq-forge/convert_qwen4_moe_awq.py",
        },
    )

    stats: list[QuantStats] = []
    n_q, n_copy, n_skip = 0, 0, 0
    n_ple_q = 0
    ple_scale_written: set[str] = set()
    src_bytes_q = dst_bytes_q = 0
    started = time.time()

    def emit_quantized(stem: str, mat: torch.Tensor, layer: int | None, proj_name: str, mtp: bool) -> None:
        nonlocal n_q, src_bytes_q, dst_bytes_q
        w = mat.to(torch.float32).contiguous()
        packed, scale, zp, shape, rel, sqnr = quantize_awq_g32(w, args.group_size, args.observer)
        src_b = mat.numel() * mat.element_size()
        dst_b = packed.numel() * 4 + scale.numel() * 2 + zp.numel() * 4 + shape.numel() * 8
        n_q += 1
        src_bytes_q += src_b
        dst_bytes_q += dst_b
        stats.append(
            QuantStats(
                name=stem,
                layer=layer,
                proj=proj_name,
                mtp=mtp,
                out_dim=int(shape[0]),
                in_dim=int(shape[1]),
                rel_fro=rel,
                sqnr_db=sqnr,
                src_bytes=src_b,
                dst_bytes=dst_b,
            )
        )
        if not args.dry_run:
            writer.add(stem + ".weight_packed", packed)
            writer.add(stem + ".weight_scale", scale)
            writer.add(stem + ".weight_zero_point", zp)
            writer.add(stem + ".weight_shape", shape)
        if n_q % 256 == 0:
            el = time.time() - started
            print(
                f"[q] {n_q:6d} experts  copy {n_copy:6d}  {el:7.1f}s  "
                f"mean rel={sum(s.rel_fro for s in stats) / len(stats):.4f}",
                flush=True,
            )

    def want_quant(plan: KeyPlan) -> bool:
        """是否走量化臂（False = 原样搬运；调试过滤器命中 False 时直接跳过）。"""
        if plan.kind in ("expert", "expert_scale_inv"):
            if layers is not None and plan.layer not in layers:
                return False
            if experts is not None and plan.expert not in experts:
                return False
            return True
        if plan.kind in ("mtp_expert", "mtp_expert_scale_inv"):
            return quantize_mtp
        return True

    def filtered_out(plan: KeyPlan) -> bool:
        """调试过滤器是否把该 expert 整体排除（生产跑不设过滤器）。"""
        if plan.kind in ("expert", "expert_scale_inv"):
            if layers is not None and plan.layer not in layers:
                return True
            if experts is not None and plan.expert not in experts:
                return True
        return False

    for file_name in sorted(by_file):
        keys = by_file[file_name]
        # 同一 source shard 内先把 key 按 stem 分组，避免 scale_inv 单独乱序。
        with safe_open(str(src / file_name), framework="pt") as st:
            available = set(st.keys())
            done_stems: set[str] = set()
            for key in keys:
                plan = plan_key(key)
                if plan.kind in ("fused_expert", "mtp_fused_expert"):
                    is_mtp = plan.kind.startswith("mtp")
                    if not is_mtp and layers is not None and plan.layer not in layers:
                        n_skip += 1
                        continue
                    if is_mtp and not quantize_mtp:
                        t = st.get_tensor(key)
                        n_copy += 1
                        if not args.dry_run:
                            writer.add(key, t)
                        continue
                    t = st.get_tensor(key)
                    if t.dim() != 3:
                        raise RuntimeError(f"{file_name}: 融合专家 {key} 应 3D，得 {tuple(t.shape)}")
                    if plan.proj == "gate_up_proj":
                        n_exp, two_i, _hidden = t.shape
                        if two_i % 2 != 0:
                            raise RuntimeError(f"{file_name}: {key} 第二维 {two_i} 不是偶数")
                        inter = two_i // 2
                        for e in range(n_exp):
                            if experts is not None and e not in experts:
                                continue
                            leaf = f"{plan.stem}.experts.{e}"
                            emit_quantized(f"{leaf}.gate_proj", t[e, :inter], plan.layer, "gate_proj", is_mtp)
                            emit_quantized(f"{leaf}.up_proj", t[e, inter:], plan.layer, "up_proj", is_mtp)
                    else:
                        n_exp = t.shape[0]
                        for e in range(n_exp):
                            if experts is not None and e not in experts:
                                continue
                            leaf = f"{plan.stem}.experts.{e}.down_proj"
                            emit_quantized(leaf, t[e], plan.layer, "down_proj", is_mtp)
                    del t
                    continue
                m_ple = _PLE_SHARD_RE.match(key)
                if m_ple and m_ple.group("base") in ple_scales:
                    if not copy_ple:
                        n_skip += 1
                        continue
                    base = m_ple.group("base")
                    t = st.get_tensor(key)
                    q = quantize_bf16_ple_to_fp8(t, ple_scales[base])
                    n_ple_q += 1
                    if not args.dry_run:
                        writer.add(key, q)
                        if base not in ple_scale_written:
                            writer.add(base + ".weight_scale", ple_scales[base].reshape(1))
                            ple_scale_written.add(base)
                    continue
                if filtered_out(plan):
                    n_skip += 1
                    continue
                if plan.kind in ("expert_scale_inv", "mtp_expert_scale_inv") and want_quant(plan):
                    continue  # 与 weight 同 stem，随 weight 一起消费
                if not want_quant(plan):
                    # 原样搬运（MTP 关量化 / 非量化面）
                    if (not copy_ple) and "ple.ple_embedding.ngram_embedding" in key:
                        n_skip += 1
                        continue
                    t = st.get_tensor(key)
                    n_copy += 1
                    if not args.dry_run:
                        writer.add(key, t)
                    continue
                if plan.kind == "other":
                    if (not copy_ple) and "ple.ple_embedding.ngram_embedding" in key:
                        n_skip += 1
                        continue
                    t = st.get_tensor(key)
                    n_copy += 1
                    if not args.dry_run:
                        writer.add(key, t)
                    continue
                if plan.stem in done_stems:
                    continue
                done_stems.add(plan.stem)
                wkey = plan.stem + ".weight"
                skey = plan.stem + _SCALE_INV_SUFFIX
                if wkey not in available or skey not in available:
                    raise RuntimeError(f"{file_name}: {plan.stem} 缺 weight/weight_scale_inv")
                w8 = st.get_tensor(wkey)
                scale_inv = st.get_tensor(skey)
                w = dequant_block_fp8(w8, scale_inv)
                packed, scale, zp, shape, rel, sqnr = quantize_awq_g32(w, args.group_size, args.observer)
                n_q += 1
                src_bytes_q += w8.numel() * 1 + scale_inv.numel() * 4
                dst_bytes_q += packed.numel() * 4 + scale.numel() * 2 + zp.numel() * 4 + shape.numel() * 8
                stats.append(
                    QuantStats(
                        name=plan.stem,
                        layer=plan.layer,
                        proj=plan.proj,
                        mtp=plan.kind.startswith("mtp"),
                        out_dim=int(shape[0]),
                        in_dim=int(shape[1]),
                        rel_fro=rel,
                        sqnr_db=sqnr,
                        src_bytes=w8.numel() + scale_inv.numel() * 4,
                        dst_bytes=packed.numel() * 4 + scale.numel() * 2 + zp.numel() * 4,
                    )
                )
                if not args.dry_run:
                    writer.add(plan.stem + ".weight_packed", packed)
                    writer.add(plan.stem + ".weight_scale", scale)
                    writer.add(plan.stem + ".weight_zero_point", zp)
                    writer.add(plan.stem + ".weight_shape", shape)
                if n_q % 256 == 0:
                    el = time.time() - started
                    print(
                        f"[q] {n_q:6d} experts  copy {n_copy:6d}  {el:7.1f}s  "
                        f"mean rel={sum(s.rel_fro for s in stats) / len(stats):.4f}",
                        flush=True,
                    )

    if not args.dry_run:
        writer.finish()

    # ---- 报告 ----
    by_proj: dict[str, list[QuantStats]] = {}
    by_layer: dict[int, list[float]] = {}
    by_source: dict[str, list[float]] = {}
    for s in stats:
        by_proj.setdefault(s.proj or "?", []).append(s)
        by_source.setdefault("mtp" if s.mtp else "model", []).append(s.rel_fro)
        if s.layer is not None and not s.mtp:
            by_layer.setdefault(s.layer, []).append(s.rel_fro)

    def agg(xs: list[float]) -> tuple[float, float, float]:
        return (sum(xs) / len(xs), min(xs), max(xs))

    report = {
        "source": str(src),
        "output": str(out),
        "mode": args.observer,
        "source_layout": "bf16_fused" if fused_layout else "fp8_per_expert",
        "group_size": args.group_size,
        "quantized_tensors": n_q,
        "ple_fp8_shards": n_ple_q,
        "copied_tensors": n_copy,
        "skipped_tensors": n_skip,
        "quant_src_bytes": src_bytes_q,
        "quant_dst_bytes": dst_bytes_q,
        "elapsed_s": round(time.time() - started, 2),
        "ple_scales": {b: float(s) for b, s in ple_scales.items()},
        "by_proj": {},
        "by_layer": {},
        "by_source": {},
        "worst_tensors": [],
    }
    for proj, xs in sorted(by_proj.items()):
        mean, lo, hi = agg([s.rel_fro for s in xs])
        report["by_proj"][proj] = {"n": len(xs), "mean_rel": mean, "min_rel": lo, "max_rel": hi}
    for layer, xs in sorted(by_layer.items()):
        mean, lo, hi = agg(xs)
        report["by_layer"][str(layer)] = {"n": len(xs), "mean_rel": mean, "min_rel": lo, "max_rel": hi}
    for source, xs in sorted(by_source.items()):
        mean, lo, hi = agg(xs)
        report["by_source"][source] = {"n": len(xs), "mean_rel": mean, "min_rel": lo, "max_rel": hi}
    report["worst_tensors"] = [
        {"name": s.name, "rel_fro": s.rel_fro, "sqnr_db": s.sqnr_db}
        for s in sorted(stats, key=lambda s: s.rel_fro, reverse=True)[:16]
    ]

    print("\n=== summary ===", flush=True)
    print(
        f"quantized: {n_q}  ple_fp8_shards: {n_ple_q}  copied: {n_copy}  skipped: {n_skip}",
        flush=True,
    )
    print(
        f"expert bytes: {src_bytes_q / 1e9:.2f} GB (source) -> {dst_bytes_q / 1e9:.2f} GB (AWQ INT4)",
        flush=True,
    )
    for proj, d in report["by_proj"].items():
        print(f"  {proj:10s} n={d['n']:5d}  mean_rel={d['mean_rel']:.4f}  max={d['max_rel']:.4f}", flush=True)
    if by_layer:
        worst = sorted(by_layer.items(), key=lambda kv: sum(kv[1]) / len(kv[1]), reverse=True)[:5]
        best = sorted(by_layer.items(), key=lambda kv: sum(kv[1]) / len(kv[1]))[:3]
        print("  worst layers:", [(l, round(sum(v) / len(v), 4)) for l, v in worst], flush=True)
        print("  best  layers:", [(l, round(sum(v) / len(v), 4)) for l, v in best], flush=True)
    print(f"elapsed: {report['elapsed_s']}s", flush=True)

    if not args.dry_run:
        (out / "quant_report.json").write_text(json.dumps(report, indent=1))
        if not args.skip_copy:
            copy_files(src, out)
            write_quant_config(src, out, args.group_size, quantize_mtp, args.observer)
        print(f"output: {out}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# config / tokenizer 搬运
# ---------------------------------------------------------------------------

COPY_FILES = (
    "chat_template.jinja",
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "tiktoken.model",
    "tokenization_qwen4.py",
    "processing_qwen4.py",
    "qwen4_detector.py",
    "encoding_qwen4.py",
    "README-tokenizer.md",
    "README.md",
    "LICENSE",
)
COPY_DIRS = ("tokenizer-compat",)


def copy_files(src: Path, out: Path) -> None:
    for name in COPY_FILES:
        p = src / name
        if p.exists():
            shutil.copy2(p, out / name)
    for name in COPY_DIRS:
        p = src / name
        if p.is_dir():
            shutil.copytree(p, out / name, dirs_exist_ok=True)


def write_quant_config(src: Path, out: Path, group_size: int, quantize_mtp: bool, observer: str = "minmax") -> None:
    cfg = json.loads((src / "config.json").read_text())
    cfg["quantization_config"] = {
        "format": "pack-quantized",
        "config_groups": {
            "group_0": {
                "format": "pack-quantized",
                "targets": ["Linear"],
                "input_activations": None,
                "output_activations": None,
                "weights": {
                    "num_bits": 4,
                    "type": "int",
                    "symmetric": False,
                    "group_size": group_size,
                    "strategy": "group",
                    "observer": "mse" if observer == "mse" else "minmax",
                    "dynamic": False,
                    "zp_dtype": "torch.int8",
                },
            }
        },
        "ignore": [
            "lm_head",
            "model.language_model.embed_tokens",
            "re:.*\\.linear_attn\\..*",
            "re:.*\\.self_attn\\..*",
            "re:.*\\.shared_expert\\..*",
            "re:.*\\.mlp\\.gate$",
            "re:.*\\.hyper_connection.*",
            "re:.*\\.ple\\..*",
            "re:.*visual.*",
        ]
        + ([] if quantize_mtp else ["re:.*mtp.*"]),
        "x-owl": {
            "runtime": "w4a8 (int8 activations)",
            "quantized": "routed experts" + (" + MTP experts" if quantize_mtp else ""),
            "kept": "dense trunk / embed / lm_head / PLE table (FP8) / vision",
            "source": src.name,
            "tool": "awq-forge/scripts/convert_qwen4_moe_awq.py",
            "note": f"{observer} g32-asym in CT pack-quantized layout; AWQ scale search is a later arm",
        },
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2))


if __name__ == "__main__":
    sys.exit(main())
