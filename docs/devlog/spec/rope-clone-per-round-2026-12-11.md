# 草稿步每轮 clone Rope 表 = 134 MB/轮（2026-12-11 定谳与修复）

> 现象：Qwen4-35B-A3B / GGUF / MTP d3 / 单 4080。**decode 只随
> `runtime.max_context_length` 恶化**，与提示词长度无关：
>
> | max_context_length | 512 tok prompt 的 decode | `spec.propose` p50 |
> |---:|---:|---:|
> | 16,384 | 158 t/s | 3.31 ms |
> | 65,536 | — | 4.9 ms |
> | 131,072 | 149 t/s | 6.4 ms |
> | 262,144 | **46.9 t/s** | **33.5 ms** |
>
> 判据链（全部是现成探针/量具，不靠猜）：
> 1. `nvidia-smi` 采样：慢档 GPU util 与快档同为 11% ⇒ **不是核**；
> 2. `spec.verify` 两档都是 11.27 ms ⇒ verify 干净；
> 3. 加细探针后：`qwen4mtp.eval` 0.19 ms、`fill` 0.02 ms、`read` 0.83 ms、
>    `io` 0.00 ms，而 `spec.mtp.pre2`（函数入口 → extend 步之前）= **27.4 ms**；
> 4. `pre2 − io` 窗口里只有 5 行：`of_block / draft_env / rope.clone() /
>    tp.clone() / DraftStep{..}` ⇒ 逐一排除到 **`boot.rope.clone()`**。

## 根因

`crates/models/src/layers/rope.rs` 的 `Rope` 把 host 侧的 `cos_data/sin_data`
存成裸 `Vec<f32>`，长度 = `max_pos × rotary_dim/2`：

- ctx 262,144、rotary_dim 128 ⇒ 每张 262144×64×4 B = **67 MB**，两张 **134 MB**；
- 草稿步为了绕开 `&mut self` 借用冲突，**每轮都 `boot.rope.clone()`**
  （`draft/qwen4_mtp/{propose,forward}.rs` 5 处 + `draft/mtp/propose.rs` 2 处）；
- ⇒ 每轮一次 134 MB memcpy ≈ 27 ms，正好等于 propose 的膨胀量，
  且**只随 `max_context_length` 变化**（ctx 16k 时只有 8 MB，噪声内）。

`#[derive(Clone)]` 让这件事在 review 里完全隐身——修复前没有任何报错，
只是"长上下文档莫名慢"。

## 修复

`cos_data/sin_data` 改 `Arc<Vec<f32>>`（`Rope::clone` 降为两次原子加）：

```diff
-    cos_data: Vec<f32>,
-    sin_data: Vec<f32>,
+    cos_data: Arc<Vec<f32>>,
+    sin_data: Arc<Vec<f32>>,
```

`tables()` 用 `.as_slice()`；`cos_sin_at` / `max_pos` 走 `Deref` 不变。
回归测试 `rope::tests::clone_shares_host_tables`（`Arc::ptr_eq` + 取值一致）
把"深拷贝再长回来"钉成红灯。

## 验证（4080 / GGUF / MTP d3 + lookup，同协议 std）

| 口径 | 修复前 | 修复后 |
|---|---:|---:|
| std decode @max_ctx 16,384 | 195.0 t/s | **194.0**（无回撤） |
| std decode @max_ctx 262,144（五点均值） | 47（512 点 46.9） | **176~183** |
| `spec.propose` p50 @262,144 | 33.5 ms | **3.33 ms** |
| 追问 32k（缓存命中轮） | 25.8 t/s | **132.4** |
| 追问 64k | 25.2 | **134.1** |
| 追问 131k | 25.3 | **101.5** |
| 追问 235k | 4.8~6.1 | **85~108** |

质量门：同一 cfg（ctx 16384）下三条 prompt 的完整输出与 HEAD **逐位相同**
（sha256 相同）；`owl-models` rope 单测 6/6（含 HF parity 与 GPU f16 对拍）。

## 结论与类似面

- **凡是 `#[derive(Clone)]` 的"配置 + 大表"结构体，在每轮调用里 clone 都是地雷**。
  以后打分/草案步的 clone 前先问：这个结构体的表长随什么增长？
- 同类候选（本次未改，留观察）：`Weight`（含设备块句柄，clone 便宜）、
  `boot.spec`（ModelSpec，纯形状）、`TpoolCfg` 类配置。真要放大表就 `Arc`。
