# Spark-X2.6-4B 接入与 HF 数值对拍（2026-12-02）

> 结论：**短上下文已逐字对齐；长上下文曾"在 near-tie 处分叉"一事已定谳并修复
> —— 根因是 decode v2 核的滑窗**分区重叠**（与 F16 residual 无关），
> 修后 8k（9036 tok）16 步贪心与 HF 逐字一致，逐步 logits 偏差 0.03~0.10；
> 卷宗 `docs/devlog/kernels/swa-decode-分区重叠-立案与修复.md`；
> 8k / 30k / 32k needle 已过；state-free 前缀缓存已打通，
> 32k 满池命中 32736/32752；双 KV P2b 已打开（32k KV 4608 → 1331 MiB）；
> P3 前缀窗口回灌已完成（命中回灌 512 tok）；std 性能基线已采。**

## 1. 接入面

加载路径已收成 **`formats/family` 策略面**（2026-12-02）：

```text
HfFamily trait
  Qwen35Family  (formats/family/qwen35.rs)
  SparkFamily   (formats/family/spark.rs)
```

`HfDirSource` 只持 `Box<dyn HfFamily>`，不再枚举 `HfFamily::Spark` /
`HfFamily::Qwen35`；族的差异（preset、键约定、权重包装、SourceFacts、
rope、装载意图门）各自实现，主装载流程零模型名分支。新增模型族 =
`family/<name>.rs` + 注册表一行。

**未知架构 = 拒绝启动**：`family::from_config` 只接受
`model_type=qwen3_5|spark2_5`（或对应 `architectures`），没有回退；
`HfFacts::open` 在声明期就拒，`--check` 与 boot 同源。


- 新族 `crates/models/src/formats/spark.rs`：
  - 36 层 dense attention（27 sliding 512 + 9 full）；
  - `q_k_v_proj` 融合、`g_proj` 每 head 标量门；
  - 无 q/k norm；norm = `×w`；MLP = GELU-exact；
  - full rope 64/θ5e6，sliding rope 256/θ1e4。
- `SparkSource`：装载期合成虚拟键
  - `q_proj` = 只取融合 qkv 的 q 段（约 20MiB/层）；标量门走独立
    `g_proj`（`hq×hidden`），运行期用 `owl_head_gate_expand_f16`
    广播成 per-dim 门后再 `GateMul`；
  - `k_proj` / `v_proj` 从融合 qkv 拆；
  - `q_norm` / `k_norm` 提供占位权重，但 `qk_norm=false` 时运行期完全跳过。
- `ModelSpec` 新增：`layer_windows` / `mlp_act` / `qk_norm` / `alt_rope`。
- `Attention`：sliding 窗口传入 paged prefill/decode；`qk_norm=false` 走纯 RoPE；
  sliding 层用 Model 自持的 alt rope。
- `HfDirSource`：按 `config.json:model_type == spark2_5` 自动选族。
- 档位：`profiles/spark-x26-4b-4080.local.toml`（4080 / 8138 / 32k / f16 KV）。

## 2. 对拍环境

```bash
/tmp/spark-oracle  # uv venv; torch 2.11.0+cu130 + transformers 4.57.1
CUDA_DEVICE_ORDER=PCI_BUS_ID \
CUDA_VISIBLE_DEVICES=GPU-ac5c5df2-6c5d-61b0-9b38-8026ac87de12 \
/tmp/spark-oracle/bin/python ...
```

owl 侧：`./target/release/server -p profiles/spark-x26-4b-4080.local.toml`
（诊断时 `--log-level debug` + `[probes] debug=true` 打开 `logits-dump`）。

## 3. 结果

### 3.1 词表与模板

- HF `apply_chat_template(enable_thinking=false)` 渲染文本 25 token；
  owl `/tokenize` **25/25 逐 id 相同**。
- owl chat 模板落盘（`[probes] prompt_dump`）与 HF 渲染文本
  **sha256 逐字节相同**（241B）。
- 修复：`Tokenizer::is_chat_rendered` 用本族 `ChatFormat.im_open` 判
  “服务层已渲染”，替换引擎里写死的 `<|im_start|>`；否则 Spark 会被
  `chat_wrap` 二次包装（首 token 全错）。

### 3.2 短上下文

- “What is the capital of Anhui Province?”：
  - HF F16 / owl 32 token **逐字相同**：`The capital of Anhui Province is **Hefei**.`
- “Write a short story about a robot learning to cook.”：
  - HF F16 / owl 32 token **逐字相同**。

### 3.3 长上下文

- 838 token 长文 + 单词问答：
  - 修复前 prefill NaN（`logits-dump` 空）；
  - 修复后 HF/owl 首 token 均为 `fox`，owl 正常 stop。
- 588 token 长文 + 32 token 短文：
  - HF/owl 前 9 token 相同：
    `The animal mentioned in the text is the fox. This`
  - 第 12 token 处分叉：
    HF F16 `brown`(-0.676) vs `and`(-0.760)；
    owl `and`(-0.57) vs `brown`(-0.92)。
  - 属于 near-tie 软分叉，不是首 token/结构错。
- 838 token 长文同样在前 9 token 对齐，随后 near-tie 分叉。
  - **✅ 已结案（2026-12-03）**：上面两处的分叉点（`brown` vs `and`，
    margin 0.04~0.16）由 decode v2 核的**滑窗分区重叠**造成 —— 不是执行精度、
    不是 residual dtype。修复后同一 ids 上 16 步全对齐；
    定位过程（否证双臂 oracle → 括号法定阈值 → 分区算术 → 静默点预言）
    与补丁见 `docs/devlog/kernels/swa-decode-分区重叠-立案与修复.md`。
- **8k / 30k needle**：
  - 首部放 `The secret word is ORANGE.`，尾部提问；
  - 8k（9040 tok）owl 答 `ORANGE`；
  - 30k（30040 tok）owl 答 `ORANGE`，FI 恢复后全程 6.46s；
  - 证明 full 层在长上下文仍能取到首部信息，非“只看滑动窗口”。

### 3.4 内核修复（通用，非 Spark 专属）

1. `prefill_paged_attn_f16.cu`
   - `L` 从 `1.f` 改为 `0.f`：online-softmax 分母从 0 起；
     T=0 首 token 曾直接减半。
   - 全遮块：`alpha_v=1` + `P=0`，避免
     `exp(-INF - -INF)=NaN`（T > sliding_window 时必现）。
2. `pagedattention_f16.cu`
   - masked logits 从 `0.f` 改为 `-FLT_MAX`：否则
     `exp(0 - qk_max)` 会把越窗历史重新混进 softmax。
3. `chunked_prefill_sliding_probe.rs`（新增）
   - host f32 参考，T=576 / window=512 / hq=16 / hkv=4；
   - 修复后 `max=4.892e-4`，PASS。

### 3.5 前缀缓存 / 32k 满池（2026-12-02 续）

- **state-free 复用**：Spark 无 GDN 行（`gdn_row_bytes=0`），`reuse_face`
  不再要求边界快照；`restore_key` 对纯 attention 返回 `None`
  （否则 `cache_asset_missing` 会误判并退回 fresh）。
- 823 token 同 prompt 两轮：`cached_tokens 0 → 800`，输出均为 `OK`。
- 32752 token（1024 页满池）：
  - 冷启动 **7.14s**，答 `ORANGE`；
  - 同 prompt 第二轮 **0.10s**，`cached_tokens=32736`，答 `ORANGE`；
  - 32k 多轮（assistant + 追问）命中 `32288`，输出一致。
- 修复满池命中裁剪：`prefix_hit_needs_cap` —— 只要 `prompt_pages <= cap`
  就不再按 `max_hit = cap - reserve` 裁剪。旧逻辑在 1009 块命中 / target
  1010 / free 1 时裁到 984，反而要 26 个新槽 ⇒ 启动失败。

## 4. 性能基线（llm_speedtest std）

`uv run cli --api-url http://127.0.0.1:8138/v1/chat/completions
--model spark-x2.6-4b --flavor std`（512/1024/2048/4096/8192 × 3 轮，
输出 256，单并发）：

| prompt | prefill t/s | decode t/s | TTFT |
|---:|---:|---:|---:|
| 512 | 5538–6189 | 55.9–56.0 | 91–95 ms |
| 1024 | 5872–6189 | 55.8–56.0 | 167–177 ms |
| 2048 | 5726–5743 | 55.8–55.9 | 359–360 ms |
| 4096 | 5487–5496 | 55.8–55.8 | 747–749 ms |
| 8192 | 5278–5302 | 51.0–51.4 | 1547–1554 ms |

均值：prefill **5639 t/s** / decode **54.9 t/s**。
30k needle（30040 tok）端到端 **6.46s**，答 `ORANGE`。

> FI 恢复后 prefill 均值 4609 → 5639（+22%），8k 3434 → 5297（+54%），
> 30k needle 17.6s → 6.46s。
>
> ⚠️ **口径**：state-free 前缀缓存上线后，std 同 prompt 第 2/3 轮可能命中
> 缓存；上表是缓存未打通前的冷 prefill 基线。要复测冷 prefill，请显式
> `--set store.prefix_cache=false` 或给每轮独立 prompt/session。

## 5. Qwen 回归

同一二进制切 `qwen38_27b-4080.toml`：

- `spec.depth=0`：boot 14s，`What is 2+2?` → `4`；
- 全档 DFlash2 d7：boot 15s，短 smoke 通过；
- 818 token 同 prompt 两轮：`cached_tokens 0 → 768`，输出一致；
- **通用修复**：`ModelSpec::from_ckpt` 的文本基座选择改为
  「非 `mtp.*` + 确有 `layers.0.*` + 最长前缀」。Qwen3.8 检查点同时带
  `mtp.pre_fc_norm_embed_tokens.weight`，旧 `find_map` 会按 HashMap 序
  随机选中 `mtp.pre_fc_norm_`，导致 `from_ckpt` 数出 0 层、启动随机失败。
- 仍未跑 Qwen 长上下文；chunked prefill 的 `L=0` / decode mask 是通用改动，
  长文回归挂账。

## 6. 当前限制

- **FI 只用于 full 层**：`fi_allowed = window == 0 && ...`；sliding 层
  没有 FI 窗口参数，自动落 paged chunked。此前“FI 长 T 偏离”的根因已定谳
  为 prefill `L=1` + decode masked logits 写 0，不是 FI adapter；修复后
  FI hq=16/T=832/ctx=1664 对 host 过门，30k needle 通过。
- **标量门优化已落地**：`q_proj` 不再复制 `hq×hd` 行，只留 q 段；
  `g_proj` 独立装载 + `owl_head_gate_expand_f16` 运行期广播。
  权重账 **8640.4 → 7923.2 MiB（−717.2 MiB）**；32 token 输出与优化前
  逐字一致，823/32k 前缀命中与 ORANGE needle 复验通过。
  新增真机门 `head_gate_expand_probe`（T=3/hq=4/hd=5，逐位）。
- **双 KV P2b 已打开**：27 个 sliding 层共用 53 页/层逻辑环
  （窗口 512 + prefill_chunk 1024 + 1 页余量），full 9 层保留完整 base；
  32k KV 池 **4608 → 1330.9 MiB**，进程 used **13074 → 9838 MiB**。
  两个根因：K0 误用全量池物理槽（改按层 `KvBuffers.slots`）；
  `bt_swa` 误按物理页取模（改逻辑页 `i % swa_pages` + 绝对位置环槽）。
  32k cold / 1.85k / 短上下文 / 40-token decode / Qwen smoke 均过。
  设计/试验记录见 `docs/devlog/memory/spark-dual-kv-pool.md`。
  **P3 前缀窗口回灌已做**：命中时首 chunk 前重算最近 512 tok
  （`[swa-p3]`，指标 `kvmem.swa_recompute_tokens`）；32k cached=32736
  仍答 ORANGE（0.24s）。`select_partial` 视图链带洞时跳过并 WARN；
  VLM 图未覆盖。
- ~~F16 执行 vs HF BF16/F32 residual：长上下文 near-tie 会翻转；
  首 token / 前 9-10 token 作为硬门，全序列作软账。~~
  **已作废（2026-12-03）**：HF 侧改用 f16-residual 变体后与 fp32-residual 臂
  **逐 token 一致**（top-1 只差 0.01~0.02），否证了该归因；真因 = SWA decode
  分区重叠，已修。修后 8k 长文 16 步逐字对齐 HF，长上下文可以按**硬门**记账。
- **前缀缓存已打通（state-free）**：纯 attention 的页边界自洽，
  `reuse_face` 不再按 GDN 快照裁剪；823/800、32752/32736 均已实测。
  当前档仍保留 `snap_device_slots=0`（Spark 没有状态腿）。
- **`qkv_fuse=true` 已接 Spark**：新增无 qk-norm 的
  `owl_rope_kv_insert_f16_knhd`（rope + KV 插池，q_raw 为紧凑
  `[T,Hq·hd]`），per-head scalar gate 仍在 attention 后独立应用。
  25/1.85k/32k/40-token decode 输出与 `qkv_fuse=false` 逐字一致；
  decode 约 62.4→63.5 t/s（单次口径，±方差）。

## 7. 下一步

1. **P3 收尾（仅 VLM）**：VLM 图命中时的窗口回灌（当前未覆盖；Spark 无视觉）。
2. **Spark × KVMem 暂不支持**（2026-12-03 用户裁决）：KVMem 面向大显存压力；
   Spark 是端侧小模型，SWA 层固定环不参与 host swap/选择。
   `select_decode/select_partial` 在 SWA 模型上 **boot 拒启**。
3. ~~8k 通用段落的 near-tie 分叉归因（needle 已过）~~
   **✅ 已结案（2026-12-03）**：根因 = `pagedattention_f16.cu` 滑窗**分区重叠**
   （不是 F16 residual —— 已用 HF 单变量变体臂否证）。修后 8k（9036 tok）16 步
   与 HF **逐字一致**，逐步 maxΔ 0.034~0.098；646 token 原始案例也不再翻转。
   卷宗：`docs/devlog/kernels/swa-decode-分区重叠-立案与修复.md`；
   取证工具：`tools/fixture/hf_oracle/`；台账：`kernel-error-ledger.md` E16。
4. **新挂账（本卷遗留，非 Spark 专属）**：
   - decode v2 核补「窗口 × 多分区」host 参考门（`ctx ∈ {512,543,544,1024,1025,1536}`
     × `window ∈ {0,512}`）——现有 sliding 探针只测 prefill 且落单分区形态，
     **根本触发不了这一支**；接 FlashInfer decode 前必须先拿修后 v2 当 golden 补上。
   - ~~`[kernel] decode_arm = "xqa"` 在 Spark 档**不生效**~~ **已闭（2026-12-03）**：
     真因 = XQA 能力契约（fp8 池 + hd256 + page32 + GQA 组 6）不过，而旧实现
     只 WARN + 运行期静默回落 v2。现在 `boot_arm_check` **装配期拒启**并穷举缺项
     （实测 Spark 档一次报全“池量化 + GQA 组”两项）；`fi` 臂同门。
   - ~~`[probes] logit_dump="<path>"`（JSONL：id + f32 值）~~ **已落（2026-12-03）**：
     prefill 末行 + 每个 decode 步，top-32；id 级复测 8k = 每步 16/16 候选全对，
     maxΔ 0.023~0.133（piece 口径的 0.034~0.098 是分辨率低估）。
   - prefill std 5639 → 5383（−4.5%）**未归因**：旧表采于双 KV/P3 之前，
     跟本补丁无关（只动 decode 核）。要定它需同二进制 A/B。
5. **性能口径重置**：修后 std（5 点 × 3 轮）= prefill 5383 / decode **60.7** /
   TTFT@8k 1512~1525ms；旧基线表（decode 54.9）已作废，新对拍以本数为准。
6. Qwen 长上下文回归（通用内核 `L=0` / masked logits 修复仍未跑长文；
   另 reduce 的 `exp_sum==0` 哨兵虽论证了 window=0 逐字节等价，也只有短 smoke）。
7. 用户明确指示后再 commit / push。


## 8. 参考实现：llama.cpp-spark（2026-12-02）

本地参考路径：`packages/llama.cpp-spark`（Spark2_5 fork；README 只覆盖
1.7B/28 层，4B/36 层没有类型分支，不能当 4B 的完整实现）。

### 8.1 llama.cpp 的结构

`src/models/spark2_5.cpp`：

```text
attn_inp = input_norm(x)
Q,K,V = fused wqkv(attn_inp)        # create_tensor_qkv / build_qkv
Q,K   = rope(Q/K, n_rot_i, freq_base_i)
attn  = attention(Q,K,V)
gate  = sigmoid(attn_gate @ attn_inp)   # [hq, T]
attn *= gate[head]                      # 每 head 一个标量广播到 hd
out   = wo(attn)
mlp   = GEGLU(ffn_gate, ffn_up)          # ggml_geglu_split
```

- 融合 `attn_qkv` 权重 + view 切 Q/K/V；
- `attn_gate` 独立权重，`hidden_act=gelu`；
- 无 qk-norm；
- RoPE 双层事实：full 64/θ5e6，sliding 256/θ1e4；
- sliding mask：`p1 - p0 >= n_swa` 时遮；
- **注意**：`ggml_gelu` 是 tanh 近似，不是 exact erf；owl 的
  `GeluErf` 与 HF 更一致，数值不要照抄。

### 8.2 真正的关键：双 KV cache（ISWA）

`src/llama-kv-cache-iswa.cpp`：

```text
kv_base: filter(!is_swa)  size = kv_size（完整 ctx）
kv_swa : filter(is_swa)   size = min(kv_size,
                                     n_swa * n_seq_max + n_ubatch)
                                  pad 到 256
```

- 9 个 full 层用 base cache（32k）；
- 27 个 sliding 层共用一个 SWA cache（512 + 当前 batch 量级）；
- `build_attn` 按 `is_swa(il)` 选 cache 和 mask；
- 不是 27 个层各自 32k，也不是 27 个各自 512 的独立池。

32k 下按 owl 的每 token 每层 4096B 估算：

```text
full 9 层: 9 * 4096 * 32768 ≈ 1.125 GiB
SWA 27 层（1024 cells）: 27 * 4096 * 1024 ≈ 108 MiB
合计 ≈ 1.23 GiB（当前单池 4.5 GiB）
```

潜在节省约 **3.1–3.3 GiB**。前缀缓存要改成“窗口感知”：full 层可复用
长前缀，SWA 层只保留最近窗口，命中时不能假设旧 SWA KV 还在。

### 8.3 vLLM

本地 vLLM 源码没有 `Spark2_5ForCausalLM`；`Qwen3DSpark` / `Gemma4DSpark`
是投机草稿，不是这个模型。因此双 KV 方案以 llama.cpp-spark 为参考。
