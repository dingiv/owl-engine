#!/usr/bin/env python3
"""HF baseline：Qwen4 GatedResidual（= 我们的 `hyper.rs::HyperConnection`）。

对齐的官方实现（`transformers/models/qwen4_exp/modeling_qwen4_exp.py`）：

    hyper_input_normed = hc_norm(hyper_input)                 # 分组 RMSNorm(C 组 × H)，×(1+w)
    mix  = silu(down(normed) / hc)                            # [T, lowrank]
    mix  = sigmoid(up(mix))                                   # [T, C*H]
    mixed = (mix.view(T,C,H) * normed.view(T,C,H)).mean(dim=-2)   # [T, H]
    inject = 2 * sigmoid(block(normed) / hc)                  # [T, C]

输入张量（f32，行主序）：
    x      [T, C*H]        4 条 stream 按 stream-major 拼接（= Rust 侧 narrow_strided 的切片序）
    hc_norm[C*H]           零中心 RMSNorm 权重（HF 的 weight 是 delta，作用为 (1+w)）
    down   [R, C*H]        input_mix_weight_down
    up     [C*H, R]        input_mix_weight_up
    block  [C, C*H]        block_inject_weight
契约：{"hidden": H, "hc": C, "lowrank": R, "eps": 1e-6}
输出张量：
    mixed        [T, H]     主 mixer 输出
    injection    [T, C]     每 stream 一个标量的**未广播**形态
    mixed_final  [T, H]     全局 mixer（无 block_inject）的输出
"""

import torch

from common import hf_import, run


def _manual(t, c):
    """HF 同式的手写版（HF import 失败时兜底；也用来交叉验证 import 路径）。"""
    H, C, R = int(c["hidden"]), int(c["hc"]), int(c["lowrank"])
    eps = float(c["eps"])
    x = t["x"].to(torch.float64)
    w = t["hc_norm"].to(torch.float64)
    down = t["down"].to(torch.float64)
    up = t["up"].to(torch.float64)
    block = t["block"].to(torch.float64)
    T = x.shape[0]

    g = x.view(T, C, H)
    var = g.pow(2).mean(-1, keepdim=True)
    normed = (g * torch.rsqrt(var + eps) * (1.0 + w.view(1, C, H))).reshape(T, C * H)

    low = torch.nn.functional.silu(normed @ down.T / C)
    mix = torch.sigmoid(low @ up.T).view(T, C, H)
    mixed = (mix * normed.view(T, C, H)).mean(dim=-2)
    injection = 2.0 * torch.sigmoid((normed @ block.T) / C)
    return mixed, injection


def test(t: dict, c: dict):
    H, C, R = int(c["hidden"]), int(c["hc"]), int(c["lowrank"])
    eps = float(c["eps"])
    x = t["x"]
    T = x.shape[0]

    want_mixed, want_injection = _manual(t, c)

    cls, prov = hf_import([
        ("transformers.models.qwen4_exp.modeling_qwen4_exp", "Qwen4ExpTextGatedResidual"),
        ("transformers.models.qwen4_moe.modeling_qwen4_moe", "Qwen4MoeTextGatedResidual"),
    ])
    cfg_cls, prov_cfg = hf_import([
        ("transformers.models.qwen4_exp.configuration_qwen4_exp", "Qwen4ExpTextConfig"),
        ("transformers.models.qwen4_moe.configuration_qwen4_moe", "Qwen4MoeTextConfig"),
    ])

    got_mixed = got_injection = None
    if cls is not None and cfg_cls is not None:
        try:
            cfg = cfg_cls(
                hidden_size=H,
                hc_count=C,
                hc_lowrank=R,
                rms_norm_eps=eps,
                num_hidden_layers=1,
                num_attention_heads=1,
                num_key_value_heads=1,
                head_dim=H,
                vocab_size=64,
                intermediate_size=2 * H,
            )
            mod = cls(cfg).to(torch.float32).eval()
            with torch.no_grad():
                mod.hc_norm.weight.copy_(t["hc_norm"])
                mod.input_mix_weight_down.weight.copy_(t["down"])
                mod.input_mix_weight_up.weight.copy_(t["up"])
                mod.block_inject_weight.weight.copy_(t["block"])
                out = mod(x)
            if isinstance(out, tuple):
                got_mixed, _streams, got_injection = out
            else:
                got_mixed = out
            prov = f"{prov} / {prov_cfg}"
        except Exception as e:  # 结构漂移 → 退回手写式，provenance 里留痕
            got_mixed = None
            prov += f"+manual(exception:{type(e).__name__})"

    if got_mixed is None:
        got_mixed, got_injection = want_mixed, want_injection
        prov = "manual(HF 未命中)"
    elif got_injection is None:
        got_injection = want_injection

    mixed = got_mixed.float()
    injection = got_injection.float()
    # 交叉校验：HF 路径与手写式必须一致（每组 1e-5），否则 golden 自己不可信
    d_mixed = float((mixed - want_mixed.float()).abs().max())
    d_inj = float((injection - want_injection.float()).abs().max())
    if d_mixed > 1e-5 or d_inj > 1e-5:
        raise AssertionError(f"hyper golden 自相矛盾：mixed Δ{d_mixed:.2e} / inj Δ{d_inj:.2e}({prov})")

    # 全局 mixer（无 block_inject）：HF 返回单个 tensor
    mixed_final = _manual(t, {**c, "block": torch.zeros_like(t["block"])})[0]
    # 无 block 时注入与 mixed 无关 ⇒ 直接用 0 块算 mixed 即等价（mean 与 block 无关）

    return (
        {
            "mixed": mixed.contiguous(),
            "injection": injection.contiguous(),
            "mixed_final": mixed_final.float().contiguous(),
        },
        prov,
    )


if __name__ == "__main__":
    run(test)
