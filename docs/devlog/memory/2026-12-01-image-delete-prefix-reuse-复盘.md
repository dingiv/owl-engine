# 图片无感删除 / 长会话前缀复用 — 结案复盘（2026-12-01）

> **状态：复测回归，未结案。** 首轮图片滑窗删除已稳定；2026-12-01 晚
> 长会话复测又暴露 **store 快照锚点被逐空** 导致的 89–90s 全量重算
> （turn 494/500），以及一次 `身份未登记:块` 的准入计划/执行不一致
> （turn 501）。图片删除逻辑本身不是这两次的主因。
>
> **范围：** `origin/main..HEAD` 的 12 笔提交 + 当前未提交的
> “去客户端文案硬编码”收尾。本文既做提交索引，也做代码 review 和
> 两天两夜排障的根因复盘。
>
> **一句话结论：** 这不是“图片删除识别”单点 bug，而是
> **客户端文本语义 + 模板 `|trim` + 快照锚点 + KV/GDN 生命周期 +
> store 容量/资产保护 + 会话身份** 六层问题叠在一起。
> 任何一层单独修，都会被另一层的“看起来正常”掩盖。

---

## 0. TL;DR

- **首轮稳定行为**：显式 `owl_evict: true` 的图片，滑窗删最老 k 张后，
  旧后缀 KV 仍可复用；删除点之前的文本/图片 token 不再因模板 trim 分叉。
- **晚复测回归**：170k 会话的 GDN 边界快照被 store 逐到只剩 645/768 块，
  `reuse_face` 只能复用 20,640/24,576 tok；随后 149k token 全量 prefill，
  TTFT 89–90s。
- **最终实测**（8136，真实 agent 形态）：

  | 场景 | cached | TTFT |
  |---|---:|---:|
  | 32k 冷启动 | 0/32,259 | 14.8s |
  | 第 2 轮 | 31,360/33,191 = **94.5%** | 1.08s |
  | 第 3 轮 | 33,088/35,175 = **94.1%** | 1.21s |
  | 第 29 轮（长会话） | 129,760/129,861 = **99.9%** | **174ms** |

- **N 图滑窗探针**（N=3）：

  ```text
  delete=1: 97.3%
  delete=2: 94.7%
  delete=3: 92.2%
  ```

- **最终代码面**：服务端不再从
  `Attached image(s) from tool result` / `End of tool result.`
  这类客户端文案推断语义；只认协议字段 `owl_evict: true`。
  user 数组 text part 的尾部空白统一裁掉，不再“渲染前补 `\n`、
  渲染后再补回”。
- **未提交**：当前工作区仍有 6 个文件的收尾改动（见 §2.2），
  未 commit、未 push。

---

## 1. 症状与时间线

### 1.1 用户可见症状

1. GUI agent 每轮维护 N 张截图，删最老 k 张、补 k 张后：
   - `cached_tokens` 从 90%+ 掉到 0/27%/70%；
   - TTFT 从几百毫秒涨到 6–40 秒；
   - 长会话越跑越慢。
2. 有些轮不是慢，而是**直接失败/弃置**：
   - `store: 身份未登记:快照 SnapKey(...)`；
   - `弃置 turn N(engine: store: ...)`；
   - 客户端看到 500/重试。
3. 服务端进程本身在最终 8136 上**没有复现进程级退出**。
   旧日志里的“异常终止”主要是 **turn 被弃置 / 请求失败**，
   不是 server 进程崩溃。若将来再出现进程退出，需要单独收
   `dmesg` / core / 退出码，不能和 turn 失败混为一谈。

### 1.2 关键现场

- 15:06 的旧 binary（`/tmp/owl-clean-8136.log`）里，
  `身份未登记:快照` 出现 **72 次**，turn 37–83 反复弃置。
- 同一条日志里 `protect_chains=4089` 看起来像“4089 个会话泄漏”，
  实际是当前会话 KV 链的页数（130k/32 ≈ 4k）。
  **这是排障时最容易看错的假象之一。**
- 最终 8136 的 29 轮日志：turn 26 87.6% → turn 27 97.8% →
  turn 28 99.7% → turn 29 99.9%。

---

## 2. 提交索引与 review

### 2.1 `origin/main..HEAD` 的 12 笔

| 提交 | 类型 | 做了什么 | Review 备注 |
|---|---|---|---|
| `0de5cc64` | feat | TP2 tensor-parallel vision tower | 视觉塔双 rank；无图片删除语义，但为后续 sliding-window 提供 TP2 基础 |
| `a225e8e4` | fix | N 图滑窗删除识别（任意 N，删最老 k 张） | 核心识别原语；`detect_sliding_images_deleted_tagged` 不写死窗口大小 |
| `702b6138` | merge | 合并 N 图滑窗修复 | merge 本身无逻辑；后续发现 `evict_snap_points` 只留“前一页”会丢首图恢复点 |
| `7d7f1215` | fix | VLM Cache owner 保留精确缓存块 | 防止视觉块在 Cache owner 里被错误合并/替换 |
| `e5e8f5ba` | perf | TP select slab cap + lm_head pipeline | 性能线，和图片删除无直接关系；注意它同时改了 graph/config |
| `cf7096fd` | merge | 合并 TP select / lm_head | 同上 |
| `12327646` | chore（实际含行为修复） | clippy + 图片前缀复用修复 | **提交标签偏轻**：包含 `eviction.rs` 大段生命周期改动，不适合只按 “chore” 回滚/二分 |
| `665207d3` | fix | KV/GDN 生命周期配对，统一 `StoreHook::Recall` | 关键结构修复；`expire_session` 成为唯一过期入口 |
| `e4af6860` | fix | restore 快照不再被 drop 集合误删 | 修 `remap_snap_layout_after_delete` 的 keep/drop 重叠 |
| `378a586a` | chore | cargo clippy | 主要是格式化；夹了 `decode.rs` 的捕获逻辑重排，review 时不要当纯格式 |
| `cfbcfc42` | fix | 重启资产保留、缓存缺失不拒服务、单 turn 准入兜底 | 关键可用性修复；同时把 3080 disk pool 20G→40G |
| `7744eccf` | fix | 图片删除前缀复用最终收口 | 双锚点、删除起点恢复、full session chain hit、文本投影、恢复键跳过重挂 |
| **未提交** | cleanup | 去掉 `Attached image(s)...` / `End of tool result.` 硬编码 | 统一裁 text part 尾部空白；只认 `owl_evict` |

### 2.2 当前未提交改动（review 对象）

```text
 apps/server/src/domain/openai.rs       190 +/-  (净 -~170)
 apps/server/src/infra/config.rs          5 -
 apps/server/src/main.rs                  2 -
 apps/server/src/service/chat.rs        133 +/-  (净 -~110)
 apps/server/src/view/router.rs           3 -
 docs/devlog/serving/agent-surface.md     2 +/-
```

要点：

- 删除 `TOOL_IMAGE_MARKER`。
- 删除 `tool_image_block_suffixes` / `restore_tool_image_block_suffixes`
  整条“渲染后补空白”路径。
- `normalize_multipart_text` 从“按形状补 `\n`”改为
  “统一裁掉 user 数组 text part 的尾部 Unicode 空白”。
- `ChatRequest::images` 只读显式 `owl_evict`，不再按文案自动标。
- 删除服务端 `vision_image_evict` 配置搬运（引擎的
  `[vision] image_evict` 仍然保留）。
- 单元测试 3/3 通过；`cargo fmt --check` / `cargo check -p server` 通过。

### 2.3 Review：做得对的地方

1. **识别层不再写死窗口大小**：`detect_sliding_images_deleted_tagged`
   用 `old_tags[k..] == new_tags[..]` 推导，N=2..5、k=1..N 都有测试。
2. **恢复点保护有明确现场依据**：`e4af6860` 的
   `drop.retain(|k| !keep.contains(k))` 修的是“恢复点同时进 keep 和 drop”
   的真实分叉，不是拍脑袋。
3. **KV/GDN 配对律**：`expire_session` 先尝试成对卸载，失败才成对 drop；
   比“只逐快照”或“只逐 KV”更接近正确性边界。
4. **缓存缺失不再拒绝服务**：`cache_asset_missing → plan_fresh`
   把“资产被逐出”从 500 降级为一次冷重算，符合“资源不足才是拒绝理由”
   的用户裁决。
5. **重启资产优先级**：快照不足时不再逐 KV；KV 是跨重启唯一内容，
   快照是可重算加速面。这个方向是对的。
6. **测试门是真实 HTTP**：`image_evict_sliding_window_probe.py`
   直接打 `/v1/chat/completions`，比纯单测更能抓住 session/账/模板的交互。

### 2.4 Review：需要补的风险点

按优先级排列，不阻塞“当前已稳定”的结论，但建议后续收口。

#### P1-1 `cfbcfc42` 的单 turn 自过期可能打掉正要复用的前缀

`plan_admission_start` 在“无活跃 turn、仍不 admit”时，会强制
`expire_session(当前 session, Whole)` 再重 plan。注释说“当前请求是唯一
服务对象，旧链不是不可动面”，逻辑上能避免 429，但有两个风险：

- 如果本次 prompt 与当前 session 有很长的公共前缀，自过期会把
  **本轮本来要复用的 KV** 先搬走/关掉，随后只能 fresh 冷灌；
- `Whole` 虽然先尝试 offload，但 `close_session` 后会话账不再作为
  L1/Hit 的候选，可能从“快”直接掉到“全量 prefill”。

建议：

- 增加 metric `admit.self_expire` / `admit.self_expire.fresh`；
- 在真实长会话上跑“同一 session 连续 30 轮 + 接近容量”的用例，
  确认不会周期性触发；
- 如果触发，优先只回收到锚点（`Above`）而不是 `Whole`。

文件：`crates/engine/src/sched/scheduler.rs`
（`plan_admission_start` 单 turn 兜底段）。

#### P1-2 `cache_asset_missing` 只有 WARN，没有指标/回归门

```rust
let cache_asset_missing = restore_key
    .is_some_and(|k| self.memory.state_locate(k).is_none())
    || pending_loads.iter().any(|(_, h)| {
        !self.memory.bank.host_contains(*h) && !self.memory.bank.kv_disk_contains(*h)
    });
```

这条路径把 `身份未登记` 从错误变成 fresh 重算，方向正确；但它是
**静默 TTFT 悬崖**：请求成功、输出正确，只是突然从 99% cached 掉到 0%。
目前只有 `log_warn!`，没有 metric，也没有测试钉住“资产缺失必须走 fresh
且不 500”。

建议：

- 加 `sched.cache_asset_missing` counter；
- 加单测/集成测试：故意 drop restore snapshot 或 pending host block，
  断言 turn 成功且 `cached_len == 0`；
- 长会话报告里把该 counter 作为“缓存健康度”指标。

文件：`crates/engine/src/sched/scheduler.rs`。

#### P1-3 `e4af6860` 的恢复点保护依赖 `keep` 集合

```rust
drop.retain(|k| !keep.contains(k));
```

这修了当前现场，但“restore key 一定在 keep 里”仍是由
`layout_multi_delete` 隐式保证的。若未来 layout/PlanMap 改动让
restore key 不在 keep，这里会再次把恢复点删掉，而且现象仍是
`begin` 才爆。

建议：

- 在 `remap_snap_layout_after_delete` 里对
  `restore_key` 做显式 `debug_assert!(keep.contains(&restore_key))`
  或返回 `EngineInvariant`；
- 加一个 layout 回归：删除起点 + 恢复点 = 首图边界，keep/drop 不得重叠。

#### P1-4 去硬编码后，未带 `owl_evict` 的客户端会静默失去 eviction

当前服务端只认显式 `owl_evict: true`。这是正确的协议方向，但行为上：

- 老客户端/其他 harness 不写这个字段 ⇒ 图片永远不进入删除候选；
- 引擎仍开着 `[vision] image_evict = true`，看起来“功能开了”，
  实际没有图被标可删。

建议：

- 在 `vision.image_evict = true` 且请求含图片、但没有一个
  `owl_evict` 时，按 session 打一次 WARN（不要每轮刷）；
- 或加 metric `vision.evict.unmarked_images`；
- 文档明确：**服务端不再猜客户端文案，必须显式标记**。

#### P2-1 `normalize_multipart_text` 的行为面变大了

旧逻辑只处理“带图 / 多 text / tool 截图”，新逻辑对**所有 user 数组
text part** 裁尾部空白。好处是彻底消除“有图/无图两套 token”，
代价是纯文本多段客户端如果故意在段尾留空格，prompt 会变。

建议：

- 在 `agent-surface.md` / `prefix-deletion.md` 明确这条 canonicalization；
- 加一个“非图片多段 user 文本不被误改正文”的回归样例；
- 如果未来发现模型对段尾空格敏感，再考虑只对“含 image 的数组”
  做 canonicalization（但那就回到形状判断，需谨慎）。

#### P2-2 `a225` 的 `start - page` 锚点需要密集图不变量

`evict_snap_points` 现在同时保留 `sp.start` 和 `sp.start - page`。
如果多张可删图间距小于一页，`start - page` 可能落到上一张图的 span 内，
不是合法幸存页。`layout_multi_delete` 会用 `snap_pages`/survivors 过滤，
所以当前不一定出错，但这是一个隐式依赖。

建议：

- 在 `evict_snap_points` 里显式过滤“锚点不得落入任何 image span”；
- 或加注释 + 测试：连续图间距 < page 时只保留合法幸存页。

#### P2-3 日志噪音

`7744` 加了大量 `[img-evict] layout 输入/结果`、`multi 入口`、
`restore 计划` 的 `info` 日志；长会话每轮多段删除会明显放大日志体积。
`[store] 腾位计划` 也是每个 Grow 一拍。

建议：

- 计划/布局细节降到 `debug`；
- 只在“未吸收/恢复键失败/旧链不完整”时保留 `warn/info`；
- `protect_chains` 改名为 `protect_chain_pages`，避免被误读成会话数。

#### P2-4 `chore` 提交里夹行为改动

`12327646` 和 `378a586a` 都标了 `chore`，但前者包含 `eviction.rs`
的生命周期行为改动，后者包含 `decode.rs` 的捕获逻辑重排。
这会让 `git bisect` / revert / review 的语义变脏。

建议：后续把“clippy/format”和“行为修复”分开提交；已经合入的
不强行改写历史，但在 release note 里注明。

---

## 3. 六层根因链

### 3.1 第一层：客户端文本不是协议

最早的服务端实现按自然语言猜：

```rust
const TOOL_IMAGE_MARKER: &str = "Attached image(s) from tool result";
```

以及：

```rust
t.trim() == "End of tool result."
```

这两个字符串只对某一个 harness 成立。换客户端、换语言、换 UI 文案，
识别立刻失效。更糟的是它们把“内容”与“控制语义”混在一起：
模型看到的 prompt 被服务端改写，缓存身份也跟着变。

**定论：协议字段 `owl_evict` 是唯一可删标记；文本内容不参与语义判断。**

### 3.2 第二层：模板 `|trim` 与“补换行”互相打架

Qwen 模板对每条消息 content 做 `|trim`：

- 带图消息：尾部是 image，text 尾部的 `\n` 是内部空白，不会被剪；
- 删图后：text 变成消息尾部，`|trim` 把 `\n` 剪掉；
- 于是同一段文本在删图前后得到两套 token，删点之前就分叉。

旧修法是“渲染前补 `\n`，渲染后再补回”，结果是：

- 补和删两套逻辑同时存在；
- 空白归一化出现来回震荡；
- 某些轮补错位置（全局 `find` 命中历史里同名文本）；
- 最终仍然要靠 marker 判断“哪一段是 tool 截图”。

**定论：不要双向修空白。统一在渲染前裁掉 text part 尾部空白，
让有图/无图两种形态在模板 trim 之前就是同一字符串。**

### 3.3 第三层：删除识别只支持“单段/全删”

旧识别：

- 单段删除；
- 所有旧图全删。

GUI agent 真实形态是 N 图窗口，删最老 k 张、保留后缀。旧逻辑要么
识别不到，要么把“保留的后缀”当成新内容，导致：

- `cached_tokens` 只到第一张图之前；
- 删点之后整段重算；
- 长上下文 TTFT 爆炸。

**修法：`detect_sliding_images_deleted_tagged` 用 image tag 后缀匹配，
窗口大小完全从 `spans` / `new_tags` 推导，不写常量。**

### 3.4 第四层：快照锚点与恢复点

这是最隐蔽的一层。

- `702b6138` 把图前锚点从 `sp.start` 改成 `sp.start - page`，
  本意是“图前最后一个幸存页”；
- 但图片恰好从页边界开始时，`sp.start - page` 可能是 0，
  被 `a > 0` 过滤 ⇒ 整个会话没有恢复点；
- `layout_multi_delete` 又不承认“删除起点”本身是合法恢复点；
- 结果：删除识别成功、layout 也生成了，但 `begin` 没有 GDN 快照可恢复，
  只能退回 fresh 或直接 `身份未登记`。

**修法：**

1. `evict_snap_points` 同时保留 `sp.start` 和 `sp.start - page`；
2. `layout_multi_delete` 接受 `first_changed_page` 作为删除起点恢复点；
3. 恢复点旧键在逐边界重挂时**跳过**，最后单独重挂；
4. `drop.retain(|k| !keep.contains(k))` 防止恢复点被 drop 集合误删。

### 3.5 第五层：KV 与 GDN 生命周期分家

图片删除不是纯 KV 删除：每个前缀边界还有 GDN 快照。旧路径里：

- KV 链被截断/下沉；
- 快照可能单独被逐出；
- 或者快照还在、KV 已经没了；
- `begin` 拿 `restore_key` 去 `state_locate`，得到 `None`，
  报 `身份未登记:快照`，整个 turn 弃置。

**修法：**

- `expire_session` 成为唯一过期入口；
- 先 `offload_session_assets`（快照 + KV 都搬 Host），成功才跳过 drop；
- 失败才成对 drop；
- `StoreHook::Recall` 统一 KV 待回灌块 + GDN 快照召回；
- 起点腾位把 `restore_key` 和 `pending_loads` 放进保护面。

### 3.6 第六层：store 容量 / 重启资产 / 会话身份

- **盘池共享**：旧实现快照缺空间就逐 KV，导致重启时盘上 KV=0，
  只能恢复 42 块；现在快照不足拒绝逐 KV，KV 溢写优先逐快照。
- **缓存资产缺失**：plan 之后资产被逐出，旧路径 500；现在
  `cache_asset_missing → fresh`，请求成功但可能冷灌。
- **会话身份**：GUI agent 每轮换图，图像占位 token 相同、像素不同；
  直接按 token 比较会在图片处“看起来相同”，随后文本失配。
  现在用“去掉图像段后的文本骨架”做会话投影，图像 KV 正确性由
  `img_tag` 守。
- **长文本前缀**：`LONG_IMAGE_PREFIX` 从 32k 降到 16k，
  同系统提示、不同图片的会话有误合并风险；目前靠 `img_tag` 保护
  图像 KV，但会话身份仍可能合并，需要继续观察。

---

## 4. 调试方法论：这次为什么会调两天两夜

### 4.1 四个“看起来正常”的假象

1. **`cached_tokens` 高 ≠ 删除被吸收**
   有时缓存命中了删点之前，但删点之后整段重算；单看一个比例会误判。
2. **`layout 结果` 有恢复点 ≠ 恢复点还在账**
   layout 是纯 host 计划；真正 `begin` 时快照可能已被 store 逐出。
3. **`身份未登记` 不是 store 账坏了**
   多数是“计划引用的资产在计划之后被别的路径 drop 了”，
   不是账本算错。
4. **`protect_chains=4089` 不是 4089 个会话**
   它是当前 KV 链页数；长上下文下 4k 页很正常。

### 4.2 正确的排查顺序

```text
① 删除识别到了吗？
   [img-evict] 删除识别 / 滑窗删除识别
② 识别出的区间是页对齐、前缀一致吗？
   [img-evict] multi 入口 / 前缀不一致
③ layout 给出的恢复点是什么？
   [img-evict] layout 结果 / restore 计划
④ 恢复点在 begin 时还在账吗？
   [img-evict] restore 键重挂失败 / 身份未登记
⑤ KV/GDN 是否成对？
   [store] 配对卸载 / 身份未登记:快照
⑥ 资产是不是在 plan 之后被 store 逐出？
   [store] 腾位计划 / cache_asset_missing
```

### 4.3 复现工具

- `apps/server/tests/image_evict_sliding_window_probe.py`
  - N=2..5，k=1..N；
  - 真实 HTTP，不 mock session/store；
  - 每轮打印 `cached/prompt` 和耗时。
- 真实请求 dump：
  - `server.request_dump_dir` 落原始 JSON；
  - 用同一 transcript 回放，但注意 `max_tokens` 会改变后续 assistant，
    不能完整模拟原会话。
- `[img-evict]` + `[store]` + `usage.cached_tokens` 三线对齐，
  不要只看其中一条。

### 4.4 三条纪律

1. **不要从客户端自然语言猜协议**。
   文案会变、语言会变、harness 会换；显式字段才是契约。
2. **不要双向修空白**。
   补 `\n` + 渲染后补回 = 两套规范互相打架；统一裁一次即可。
3. **活跃 turn 依赖的快照不是可牺牲缓存**。
   `restore_key` / `pending_loads` 必须进保护面；否则“优化”会把
   当前请求自己打崩。

---

## 5. 测试与验收现状

### 5.1 已过

- `owl-store --lib`：239 passed（历史轮次）。
- `vision::img_evict::tests`：17 passed（含 N 图滑窗、锚点、layout）。
- `cargo check -p server` / `cargo fmt --check`：通过。
- `cargo test -p server multipart_text_tests`：3 passed（去硬编码后）。
- N=3 滑窗探针：97.3% / 94.7% / 92.2%，PASS。
- 真实 29 轮：最终 99.9% cached，TTFT 174ms。

### 5.2 还缺

1. **真实 35k/130k 长 transcript 完整回放**：
   现有探针是合成的 N 图窗口；真实 transcript 含工具结果、assistant
   文本、sentinel，需固定 `max_tokens`/assistant 内容后回放。
2. **Disk 路径**：
   `full_session_chain_hit` 把 `Host | Disk` 都作为 pending load；
   当前 profile `disk_cap` 未覆盖，Disk 分支没有真机验收。
3. **`snap_session_cap=30` 压力**：
   双锚点会增加硬快照数量；3 图以上窗口可能挤占预算，需跑 N=5/6。
4. **无 `owl_evict` 客户端**：
   行为已明确为“不 evict”，但没有 WARN/metric，容易误以为功能开了。
5. **进程级异常退出**：
   最终 binary 未见；若再出现，需单独收 core/dmesg，不和 turn 弃置混谈。

---

## 6. 后续建议

1. 把 §2.4 的 P1 风险补成测试/指标，尤其是：
   - `cache_asset_missing` counter + 回归；
   - 单 turn 自过期不触发长前缀会话；
   - restore key 必须在 keep 集合的断言。
2. 降日志：`layout 输入/结果`、`multi 入口`、`restore 计划`
   降到 debug；`protect_chains` 改名。
3. 跑 N=2..5、真实 35k transcript、Disk 路径三组回归。
4. 如果稳定，再考虑把当前未提交的“去硬编码”收尾提交；
   **不要**把 CLI agent / memory 兜底等无关改动混进同一笔。
5. 不 push，等用户确认。

---

## 7. 附：关键文件

- `apps/server/src/domain/openai.rs`
  - `normalize_multipart_text`（统一裁尾部空白）
  - `ChatRequest::images`（只认 `owl_evict`）
- `apps/server/src/service/chat.rs`
  - 渲染前归一，不再渲染后补空白
- `crates/engine/src/vision/img_evict.rs`
  - `detect_sliding_images_deleted_tagged`
  - `evict_snap_points`
  - `layout_multi_delete`
- `crates/engine/src/sched/scheduler.rs`
  - `full_session_chain_hit`
  - `plan_image_leave_gap` / `apply_image_leave_gap`
  - `cache_asset_missing → plan_fresh`
  - `plan_admission_start` 单 turn 兜底
- `crates/engine/src/running/memory/eviction.rs`
  - `expire_session`
  - `offload_session_assets`
  - `evict_session_pair`
- `crates/engine/src/running/store_runtime.rs`
  - `recall_session`
  - `store_state_slot`
- `crates/store/src/session.rs`
  - `visible_prompt_without_images`
  - `match_prefix_text_only`
- `apps/server/tests/image_evict_sliding_window_probe.py`

---

## 8. 复测口径（2026-12-01 晚）

- **功能**：图片滑窗删除后的前缀复用首轮稳定；29 轮 99.9% cached。
- **回归**：长会话 + host 压力下，store 把本会话的 GDN 边界快照逐空，
  只剩很早的 645/768 块；`reuse_face` 正确截断，但代价是 149k token
  全量 prefill（turn 494/500，89–90s）。
- **第二处 store 回归**：turn 501 准入 `need_slots=1027` 出
  `out=36 / out_span=5216` 的过度驱逐计划，apply 时撞
  `身份未登记:块 ChainHash(993531575355677549) 不在账里`，turn 0 被弃置。
- **正确性**：显式 `owl_evict` 才进入删除候选；不再猜客户端文案。
- **可用性**：缓存资产缺失退回 fresh，不再因资产过期直接弃置 turn。
- **结论**：图片删除线可保留；store 的“活跃/排队会话快照保护”和
  “准入计划不得过度驱逐/引用已出账块”必须继续修，不能按已结案处理。

---

## 9. 晚复测现场（store）

### 9.1 turn 494 / 500：快照锚点被逐空

```text
turn 494: prompt=170380 cached=20640 new=149740
          prefill=89293ms (1677 tok/s) ttft=89368ms
turn 500: prompt=171991 cached=24576 new=147415
          prefill=89660ms (1644 tok/s) ttft=90580ms
```

store 日志：

```text
[kvmem] session-local 从 hashes 重建: blocks=4309
[kvmem] 复用面: matched=4309 m_raw=645 池cap=15643 ...
[img-evict] leave-gap 复用: matched=4309 m=645 tail_snap=None
```

`m_raw=645` 不是 token 匹配失败，而是 `reuse_face` 从 4309 块向回找
**第一个仍在 Device/Host/Disk 的 GDN 快照边界**，只找到 645 块。
`/debug/vram` 同时显示：

```text
session 0x95... history_len=180015
msg_snap_keys: 30 个布局点里只有 2 个非 None
tail_snap 存在，但 645 之后的大量边界键已不在账
host_free_bytes=4.3MB / snap_host=34 条 5.4GB
```

结论：**KV 块还在，GDN 边界快照没了**；`reuse_face` 按“快照与 KV 成对”
正确截断，但截到 20k。不是图片删除识别错。

### 9.2 turn 501：准入计划过度驱逐 + 引用已出账块

```text
[store] 腾位计划: why=Admit need_slots=1027 ... protect_chains=5388
        protect_snaps=4 in=0 out=36 out_span=5216 deny=None
[WARN] [store] 整链下沉放大: need=1027 out_span=5216
[WARN] [executor] pump 错误: store: 身份未登记:块 ChainHash(993531575355677549) 不在账里
[INFO] [executor] 弃置 turn 0(engine: store: ...)
```

`need=1027` 却出 `out_span=5216` 的票；执行时某张票引用的块已被同拍
另一张票出账。这是 store 的 **plan/apply 一致性**问题，不是图片线。

### 9.3 直接代码原因（已修两处）

`Ingress::admission_protect` 旧实现只保护 `chains`，`snaps` 恒为空：

```rust
Ok(owl_store::Protected {
    chains,
    snaps: Vec::new(),
})
```

而 `idle_session_snap_anchors` 明确排除 active/queued 会话。结果：
**本请求自己的尾锚点在准入腾位时反而最先被逐**。

已补 ①：active/queued 会话的 `msg_snap_keys` + `tail_snap` 进入
`Protected.snaps`（`crates/engine/src/running/ingress.rs`）。

**真正的第二处根因**是 `665207d3` 把两处“布局外旧键出账”改成了
保留/下沉：

```rust
// 旧代码
self.memory.drop_snap_asset_for_admit(&mut self.device, key)?;
evicted += 1;

// 665207d3 之后
let _ = key;
continue;
```

`reconcile_idle_session_pairs` 只裁 `> anchor`，不会清布局外旧键；
`StateStore.session_live` 被旧键长期占满，`admit_snap` 每次新 Tail
捕获都只能 Replace 当前布局里的 History/Tail，最终把
`msg_snap_keys` 逐空（30 个布局点只剩 2 个）。这直接违背
“尾部固定 N + 前面均匀 History”的设计。

已补 ②：

- `crates/engine/src/running/admission.rs`：恢复旧布局键
  `drop_snap_asset_for_admit` 出账。
- `crates/engine/src/running/memory/snapshot.rs`：`reconcile_active_snap_layout`
  从 `displace_snap_for_admit` 改回真出账；`displace` 只搬层、键仍在账，
  仍会占 `session_live`。

仍未修：turn 501 的 `out_span=5216` 过度驱逐/已出账块引用。
这需要单独修 store 计划器（span 上限、同拍票去重、apply 前账校验），
不能把 `身份未登记` 吞成 skip。

> **2026-12-02 续**：快照生命周期的系统改造清单已移到
> [`store.md §38`](store.md#38-快照生命周期与-holder-引用2026-12-02-施工清单)。
> 本节保留为现场记录；`store.md §38` 的 A2/A3 收口后再回填这里的
> “已修/被替代”。A6 单独承接 turn 501 的 KV plan/apply 过度驱逐。
