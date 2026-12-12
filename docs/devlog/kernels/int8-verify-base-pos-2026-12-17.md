# INT8 池 × 投机：verify 行只看到 1~6 个 token（`base_pos` 被塞成窗口）+ prefill V 包少一根标量

日期：2026-12-17　机器：2×3080 20G（TP2）/ 单 3090 Ti　模型：Qwen3.8-27B AWQ（W4A8, int8 KV）
入口：`packages/owl`（main 34da6d65 + 本机未提交其它 lane 改动）

## 1. 症状

`[store.kv] kv_dtype = "int8"` + 投机（DFlash2 d1/d5/d7）时，模型**连贯但答非所问**：

| 提问 | 输出（截断） |
|---|---|
| `Compute 9*43+34.` | *"user asks: 1+1=? … 1.25"* |
| `What is the capital of France?` | 反复复述"用户问的是法国首都"但答不到点 |
| `Compute 1234*7.` | *"1000 + 23 = ? … 10+12=1"* |

判据：
- 同档 `spec.depth=0` ⇒ 三条 prompt 全对（421 / Paris / 8638）⇒ **不是装载、不是 int8 池写入、不是我方 MoE/零拷贝改动**；
- 换 `kv_dtype="fp8"` + 同 d5 ⇒ 全对 ⇒ **只在 int8 池命中**；
- 单卡 3090（int8, d7）与 2×3080 TP2（int8, d5）都复现 ⇒ 与 TP2 无关；
- `kernel.int8_verify_pack4=false`（退两行 pack）无改善 ⇒ 与 pth4 无关；
- 草稿接受率 AL 仍有 1.6~2.15（"дрaft 与 target 同病"）⇒ target 自身也是**一致的错**。

## 2. 根因 A（主因）：第 7 根标量是 `base_pos`，不是滑动窗口

`crates/kernels/cu/attn/int8_decode.cu`（pth2 / pth4 两条 verify 分片核）：

```c
// base_pos >= 0 = prefill causal 模式(bt_stride=0,单页链);
// base_pos < 0 = verify 模式(逐行 kv_lens)。
const int len0 = base_pos >= 0 ? base_pos + b0 + 1 : (int)kv_lens[b0];
```

调用点（`crates/models/src/layers/attention.rs::paged_verify_int8_output`）把这根传成
`self.window`：full-attention 层 `window = 0` ⇒ **`base_pos = 0 ≥ 0`** ⇒ 内核切到
prefill causal 口径，第 `r` 行只可见 `r+1` 个 token（d5 ⇒ 1..6）。整段上下文对
verify 行不可见，于是模型只能按"看到 6 个 token"的直觉编，输出因此**流畅但离题**。

历史成因：这根标量是给"int8 prefill 分片"加 `base_pos` 时按同一张参数表铺开的，
verify 侧的旧注释"verify: sliding 窗口；0 = 逐行 kv_lens 全量"把它当成窗口继续传，
而 `0` 恰好落进 causal 模式。

同处还有第二类失配（同一晚实测暴露）：**`pth` / `gqa_tc` 两个臂的签名只有 6 根**
（没有 `base_pos`），旧码对它们也多传一根 ⇒ 走到这两条路会
`lower_kernel(owl_int8_decode_gqa_tc_split): 签名标量槽 6 != 标量参数 7` 组合期 panic
（把 `pth_ok` 强置 false 即可复现）。**即：非 PTH 几何的 int8 verify 一直是死的。**

修法：按臂决定是否追加第 7 根，且 verify 一律传 **`-1`**（算术口径，不是"关窗口"）：

```rust
let split_kernel = /* pth4 | pth2 | pth | gqa_tc */;
let mut split = TensorOps::call(split_kernel)/* T 槽 + 6 根标量 */;
if matches!(split_kernel, Int8DecodePth2PcSplit | Int8DecodePth4PcSplit) {
    split = split.arg_i32(-1);  // verify：逐行 kv_lens
}
```

## 3. 根因 B：`owl_v_pack_int8_prefill` 少一根 `v_stride`

`bacc5ccc`（narrow⑥，12-10）给 V 追加核加了 `v_stride`（decode 侧 + 两个调用点），
但**prefill 包核与它的 spec 漏改** ⇒ 首个 prefill 就：

```
lower_kernel(owl_v_pack_int8_prefill): 签名标量槽 4 != 标量参数 5
→ 引擎退役（503 引擎退役）
```

⇒ 自 12-10 起，int8 池档**根本跑不到第一个 token**，上面 A 也就一直没被 e2e 发现。

修法（与 decode 侧同口径）：
- `cu/attn/pack_v_int8_paged.cu`：签名加 `int v_stride`，`row = (t0+i)*v_stride + h*D`；
- `kernels/src/ops/attn.rs::VPackInt8Prefill`：`PARAMS` 补 `Param::i32("v_stride")`（page 之后）；
- `kernels/tests/int8_pipeline_probe.rs`：探针补 `LaunchVal::I32(HKV*D)`。
- 调用点本来就传 `(hkv*hd)`（紧排），prefill 的 v 由 `narrow_strided` 在 `tokens>1`
  时**物化**，故紧排口径正确，与 decode 的 T=1 快路等价。

## 4. 门（修后实测，4080 不参与，全部在本机 3080/3090）

**文本门（int8 + DFlash2 d5，2×3080 TP2，ctx 262144, c=2，禁前缀缓存）**

```
Compute 9*43+34.                → 9*43=387, +34=421  → 421
What is the capital of France?  → The capital of France is **Paris**.
Write one sentence about the sea → "The sea stretches endlessly to the horizon, …"
prose 200 tok（渔村黎明）        → 三段连贯，无复读（distinct-word 0.82）
```

**std 五点三轮**（`llm_speedtest --flavor std --temperature 0 --ignore-eos`，256 out）：

| prompt | prefill t/s（三轮） | decode t/s（三轮） | TTFT ms |
|---|---|---|---|
| 512 | 2343 / 2381 / 2372 | 120.1 / 126.0 / 104.5 | 218~220 |
| 1024 | 2517 / 2526 / 2522 | 117.3 / 196.0 / 210.1 | 407~409 |
| 2048 | 2549 / 2582 / 2587 | 116.7 / 116.1 / 129.3 | 794~805 |
| 4096 | 2543 / 2541 / 2540 | 140.4 / 117.3 / 124.2 | 1611~1615 |
| 8192 | 2010 / 2494 / 2496 | 109.3 / 137.2 / (55.9 污染) | 3284~4079 |

perf-dump：`round 26.29 ms · verify 20.09 · propose 5.23 · AL 3.40`。

对照历史基线（`docs/devlog/comm/tp2-log.md`：27B/3080 对 生产 std 1475.94 / 42.32~42.51；
4k turn 52.0~52.7）⇒ **prefill +65%、decode（开 d5 后）2.4~2.9×**，无回撤。

## 5. 遗留 / 下一步

1. **探针缺 verify 逐值门**：`int8_pipeline_probe` 里 pth4 只有 timing
   （`int8_verify_b8_147k_timing`），pth2 只对 pth 自比。`base_pos` 这类
   "符号/口径"错不会 panic，必须在核级补一条 **T>1 逐值门**（golden 走宿主参考），
   否则同类回归还会静默。
2. **参数面单一真源**：本轮两处 bug 同型（调用点加一根，spec/核只改一侧）。
   建议在 `KernelSpec` 侧把"按臂分支配参"做成类型化构造（枚举 → 参数元组），
   调用点不再手写标量序列。
3. **档位陈旧（另行立项）**：
   - `profiles/qwen38_27b-3080_tp2.toml` extends `fi-graph` 但池是 int8 ⇒ 被 FI 门
     响亮拒启，需要 `decode_arm/verify_arm="owlv2"` 覆盖（或把档改成 fp8）；
   - `profiles/qwen38_27b-3090.toml` 的 57344 ctx 已装不下（cap 72983 / 瞬态 22752）。
4. 本机 `packages/owl` 工作树里还有另一条 lane 的未提交改动
   （`crates/models/src/layers/linear.rs`：dense W4 分派收口），本轮实测二进制含它。

## 6. 门与档位（同日收尾）

**① 新增核级逐值门 `int8_verify_rows_match_host`（`crates/kernels/tests/int8_pipeline_probe.rs`）**

- 正臂：`pth2`(T=2) / `pth4`(T=4) 在 `base_pos=-1`、**逐行 kv_lens 不同**（928/960/992/1024）
  下与宿主参考逐值对齐 —— 实测 `cos=0.999999976`、`max|d|=2.6e-4`；
- 反证臂：同输入把 `base_pos` 换成 `+32`（causal 口径）必须明显走样 ——
  实测 `cos=0.985100`、`max|d|=0.557`。**有人再往这根塞窗口/正数，反证臂先红。**

**② 修好三处陈旧的探针（都是"核已改、门没跟"）**

| 探针 | 症状 | 真因 |
|---|---|---|
| `v_append_token_major_matches_host` | 字节比对错 | 没跟 `v_stride`（narrow⑥ 12-10 加的） |
| `int8_decode_matches_host` | `cos=NaN` | K/V scale 自 `9fdc9575`(11-03) 起是 **f16**，门仍按 f32 传/读 |
| `fused_qk_writers_match_host` | `kscale[0]=1.8e-18` | 同上（门按 f32 分配/下载 half 缓冲） |

另外把 decode 门的夹具改成**平坦 scale**（旧夹具 scale 沿 slot 涨到 0.13、V 动态范围跨 30×，
逐元素 `max|d|` 被少数大值主导；平坦后 `max|d|=9e-6`，门重新变成严格的量化判据）。

现在 `int8_pipeline_probe` **8/8 全绿**（此前 5/8）。

**③ 档位自洽（不用再靠 `--set` 绕过）**

- `profiles/qwen38_27b-3080_tp2.toml`：显式 `[kernel] decode_arm="owlv2" / verify_arm="owlv2"`
  （本档 extends `fi-graph` 但池是 int8 ⇒ FI 门拒启；要 FI 就换 `parts/pool/fp8.toml`，
  代价是 KV 翻倍、262144 装不下）。起服自证行：
  `现役臂: prefill=int8 | verify=owlv2 | decode=owlv2 | spec=depth5 | kv=int8`，health 15s。
- `profiles/qwen38_27b-3090.toml`：`prefill_chunk 2048 → 1024`（瞬态 22.7k tok 减半，
  否则 57344 ctx 装不下：cap 72983 − 瞬态 22752 < 57344）。
- `paged_verify_int8_output` 补**滑动窗口响亮拒**：`pth/pth2/pth4/gqa_tc` 四臂签名里都没有
  窗口标量 ⇒ `window>0` 的层在 int8 verify 上原本会静默用全量 `kv_lens`。现在直接毒化报错
  （要窗口支撑得先给核加标量）。

**④ 起服二进制**：`target/release/server` 会被别的 lane 用 sm89 覆盖 ⇒ 本轮把 3080 档的
sm86 产物固化到 `/tmp/server-27b-3080-sm86`（`--features arch-sm86`）。
