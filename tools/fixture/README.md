# tools/fixture

从 `tools/` 根收拢的可复现工具。按用途分：

| 类别 | 文件 |
|---|---|
| 金标 / 质量 | `dflash2_golden.py`、`vision_golden.py`、`vlm_e2e_golden.py`、`quality_eval.py`、`needle_eval.py` |
| 性能 / 分账 | `ctxladder.py`、`prefill-account.sh`、`prefill_account.py`、`nsys-decode-account.sh`、`nsys_decode_account.py`、`tp-ab-std.sh`、`vram_timeline.py` |
| KVMem 门 | `kvmem_visibility_gate.py`、`kvmem_ttft_gate.py`、`kvmem_material_gate.py`、`kvmem_repro_sparse_prefill.sh`、`kv_footprint.py` |
| GPU 探针 | `ar-*.cu`、`p2p-*.cu`、`vmm-*.cu`、`gdn-rec-probe.cu`、`nccl-ar-probe.cu`、`nvfp4/`(NVFP4 立项期判定集:算力天花板/布局校准/数值门/手写 GEMM 对照) |
| **真实 Agent 追问** | `pi_agent_gguf_e2e.py`（用**真的 `pi` CLI** 打真服务：5 轮工具回路 write/read/edit + 会话续写；从 `--mode json` 事件流取 `usage.{input,output,cacheRead}`，从 server 日志的 `turn N 指标: ttft=… cache=c/p` 取**引擎侧 TTFT 真值**与命中率） |
| **GGUF 档 HTTP 端到端** | `gguf_e2e.py`（**标准库**黑盒：health/models、三金标、usage 口径、**逐字复现**、SSE 同文、多轮+cached_tokens、长输出、投机轮账、突发、`/debug/vram`、坏请求 4xx、生成上限夹紧；`--expect-cached` 验 KV 前缀复用） |
| 双会话并发 | `two_session_concurrency.py`（HTTP 黑盒：P0 冷启/P1 重发/P2 跨会话/P3 增长/P4 召回/P5 终局；主机+磁盘两层下沉与召回）；`run-cli-decode-prefill.sh`（**CLI 黑盒**：一 decode 一 prefill，真并发/队列两种形态，解码侧冻结门）；`concurrency_contract.py`（C2 到达瞬态 / C3 双流相位矩阵 / C4 恢复 / C5 churn；SSE 相邻到达间隔 + usage token 口径） |
| 启动 / 跑批 | `serve-w4a16-3090.sh`、`run-agent-workload.sh`、`run-dflash-longctx-probe.sh`、`run-nsys-dflash.sh` |
| **跨实现数值对拍** | `hf_oracle/`（owl 逐步 logits × HF 参考三件套：`drive_owl.py` / `oracle_hf.py` / `diff_steps.py` / `redact.py`；含 residual 单变量变体臂与阈值括号法。见其 README 与 `docs/devlog/kernels/swa-decode-分区重叠-立案与修复.md`） |
| 辅助 | `fixedtail_prompt.py`、`trunc_ckpt_layers.py`、`select_fingerprint.py`、`gen_third_party_licenses.py`、`draft_text_shadow_probe.py`（DFlash2 图片密集窗口 AL 探针）、`draft_text_delete_probe.py`（长文本 + 小图删图 AL 探针） |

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


## C2C3 端到端初衷门

```bash
python3 tools/fixture/concurrency_contract.py c2c3 --port 8136
```

A 已在 decode，B 冷 prefill 到达；B 首 token 后两路同时 decode。
硬门 = `A+B` 聚合 t/s > A solo（用户初衷）；目标门 = >=1.5× solo（报告项）。
2026-11-29 新主干三跑：聚合 156.6/177.8/164.1 t/s（1.57/1.31/1.50×），
B prefill 期间 A p50 23.2–23.8ms，B TTFT 2.29–2.32s。

## C3 双流相位矩阵

```bash
uv run --no-project python tools/fixture/concurrency_contract.py c3 --port 8136
```

两路同时起跑（2k / 8k prompt，512 / 1024 tok 输出）。判据：必须真实观察到
「双 prefill 阶段 → 一 prefill 一 decode → 双 decode → A 退场、B 继续」，
两路 200，B 在 A 退场后继续产出 ≥16 token。

口径注意：prefill owner 非抢占，这里的“双 prefill”是两路都处于 prefill
阶段（`active=2`），不是两路同时发射 prefill chunk；后一路等前一路末片。

## C3D 双 decode 稳态性能

```bash
uv run --no-project python tools/fixture/concurrency_contract.py c3d --port 8136
```

同长 2k prompt 预热后两路同时 decode。输出 per-stream / 聚合吞吐、相对
solo 降幅。d7 旧档聚合 **120–135 t/s**（1.18–1.38×）；c2 双 decode 档
`dflash2-27b-d5.toml` 聚合 **152–169 t/s**（**1.58–1.75×**，8k 约 1.53×）。
2026-11-29 外部 3080 服务占用 PCIe 时同 build 复测 1.49–1.57×；
把 ring 预留临时改回 2048 仍 1.31/1.48× ⇒ 环境波动，不是大 ring 回归。
该项是性能报告，不是硬门。

## DFlash2 文本影子序列探针

```bash
python3 tools/fixture/draft_text_shadow_probe.py --base http://127.0.0.1:8139 \
    --model qwen3.8-27b --case color-end --nonce run1
```

三形态：`needle`（长文本开头暗号 + 3 图 + 最后提问，测文本依赖）、
`color`（3 图 + 最后提问，测图片依赖）、`color-end`（问题在前、prompt 以 3 图
结尾，测 draft 窗口被图片占满的最坏形态）。服务端需 `probes.step_profile=true`；
AL 从 `[chat] turn` 指标或 `spec-accept` 读。详见设计卷
§“DFlash2 文本影子序列”。

## DFlash2 删图 AL 探针

```bash
python3 tools/fixture/draft_text_delete_probe.py --base http://127.0.0.1:8136 \
    --model qwen3.8-27b --session text-del
```

长文本（开头暗号）+ 256² 小图，6 轮 keep=3，turn4/5/6 各删最老图；assistant
固定，保证新旧 binary prompt 逐字节同。旧全序列 draft 在删图轮 `草稿 ring 清零`
AL 1.88→1.67→1.50；新文本影子 `ring 沿用` 稳定 1.88。

## DFlash2 文本影子 × 双流并发

```bash
# 服务端需 --set probes.step_profile=true
python3 tools/fixture/concurrency_vision.py attention \
    --base http://127.0.0.1:8136 --log /tmp/owl-shadow.log \
    --nonce conc-vision --size 768 --max-tokens 128

python3 tools/fixture/concurrency_vision.py dual \
    --base http://127.0.0.1:8136 --nonce conc-vision --size 768

python3 tools/fixture/concurrency_vision.py delete \
    --base http://127.0.0.1:8136 --log /tmp/owl-shadow.log \
    --nonce conc-vision
```

- `attention`：同图片 prompt/session，warm 8 → W1 solo → W2 B-first+A；
  解析 slot0 `spec-accept`，要求 drafts/ids/m 逐行一致。
- `dual`：needle（暗号）与 color（第三图主色）两路同时起跑，各 200 且
  答案命中。
- `delete`：两个图片 session 各 4 轮、keep=2、逐轮删最老图；全程 200、
  首轮各含自己的暗号、末轮不含对方暗号，并统计 ring 沿用/清零。

2026-11-29 新主干实测：attention 83/83 轮逐行一致；dual needle/color 均命中；
delete 两 session 完成、cross_secret=false、ring zero=0。
