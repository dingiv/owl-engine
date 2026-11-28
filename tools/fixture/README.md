# tools/fixture

从 `tools/` 根收拢的可复现工具。按用途分：

| 类别 | 文件 |
|---|---|
| 金标 / 质量 | `dflash2_golden.py`、`vision_golden.py`、`vlm_e2e_golden.py`、`quality_eval.py`、`needle_eval.py` |
| 性能 / 分账 | `ctxladder.py`、`prefill-account.sh`、`prefill_account.py`、`nsys-decode-account.sh`、`nsys_decode_account.py`、`tp-ab-std.sh`、`vram_timeline.py` |
| KVMem 门 | `kvmem_visibility_gate.py`、`kvmem_ttft_gate.py`、`kvmem_material_gate.py`、`kvmem_repro_sparse_prefill.sh`、`kv_footprint.py` |
| GPU 探针 | `ar-*.cu`、`p2p-*.cu`、`vmm-*.cu`、`gdn-rec-probe.cu`、`nccl-ar-probe.cu`、`nvfp4/`(NVFP4 立项期判定集:算力天花板/布局校准/数值门/手写 GEMM 对照) |
| 双会话并发 | `two_session_concurrency.py`（HTTP 黑盒：P0 冷启/P1 重发/P2 跨会话/P3 增长/P4 召回/P5 终局；主机+磁盘两层下沉与召回）；`run-cli-decode-prefill.sh`（**CLI 黑盒**：一 decode 一 prefill，真并发/队列两种形态，解码侧冻结门）；`concurrency_contract.py`（C2 到达瞬态 / C4 恢复 / C5 churn；SSE 相邻到达间隔 + usage token 口径） |
| 启动 / 跑批 | `serve-w4a16-3090.sh`、`run-agent-workload.sh`、`run-dflash-longctx-probe.sh`、`run-nsys-dflash.sh` |
| 辅助 | `fixedtail_prompt.py`、`trunc_ckpt_layers.py`、`select_fingerprint.py`、`gen_third_party_licenses.py` |

> 这些脚本的 `ROOT` 以 `tools/fixture/` 为基准上移两级；从 owl 根调用时路径不变。

## N5 慢客户端

```bash
uv run --no-project python tools/fixture/concurrency_contract.py n5 --port 8136
```

一个客户端只读响应头后停读 16k-token 流；另一个正常 256-token 请求必须完成。
判据：正常请求 200、p99 ≤100ms；慢连接最终 EOF/Reset 且未跑满（sink 满被
`[client-slow]` 弃置）。

## N7 准入语义

```bash
# 服务端 max_concurrency=2；第三路必须立即 429（reject）或有界 429（queue:<ms>）
# 用任意 3 并发 HTTP 客户端即可复现；关键判据 = 第三路不无限等。
uv run --no-project python tools/fixture/concurrency_contract.py e --port 8136 \
    --long-tokens 1200 --long-count 3
```

`admission_on_full = "reject"` ⇒ 2×200 + 1×429（`no_slot`，毫秒级）；
`"queue:500"` ⇒ 2×200 + 1×429（`queue_timeout`，约 500ms）。服务面
permit 在渲染之前获取；提交后的长 prefill 不再被旧的“未见 Prefill”定时器误杀。
