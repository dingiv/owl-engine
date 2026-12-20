# owl 包内工作约定(AGENTS.md)

> 本文件是 **owl 包内的操作手册**(不是历史)。
> 架构事实 = `docs/devlog/canon/charter.md`;文档总索引 = `docs/README.md`;
> 依赖地图 = `THIRD_PARTY.md`;逐轮施工台账保存在本地工作区(不入库)。
> 本文件旧版全文(含 2026-09-22 → 10-16 压缩历史)归档在本地台账区。

## 一、本包是什么

owl = **在消费级硬件上跑本地模型的推理引擎**(立项 2026-09-22)。
**对外定位 = 显存与上下文友好**(显存是本地部署的第一道硬限制);
**内部架构裁决 = graph 与 TP 一等公民**(charter A1/A2 —— 是裁决,不是宣传语)。
生产引擎仍是 vLLM;xinfer 冻结存档(判例库)。

**里程碑**:M0 骨架 ✅ → M1 图治理最小闭环 ✅ → M2 TP2 comm ✅(双 3080 生产档)
→ M3 模型 + DFlash2 ✅(27B 数学域 175-177,超冲刺线 165)→ **M4 冲刺线(进行中)**。

## 二、必读(按序,10 分钟)

| 文档 | 讲什么 |
|---|---|
| `docs/README.md` | 文档总索引(10 主题 + 逐篇审阅台账) |
| `docs/devlog/canon/charter.md` | 设计公理 A1 图治理 / A2 通信 / A3 同步隔离 / A4 vendor / A5 严格显存预算 / A6 池契约 |
| `docs/devlog/canon/requirements.md` | 需求基线(xinfer v1.0 全量继承;三大指标三线) |
| `docs/devlog/dev/README.md` | 开发者入口:配置 / 测试 / 调试 / 性能 四件套 + 新工作树开箱 |
| `docs/devlog/graph/graph-model-seam.md` | 图 × 模型层接缝(改执行路径前先看) |
| `docs/devlog/memory/store.md` | store = 账本/策略状态机：三层账 + `plan_*` 描述 + `commit_*` 按实际结果改账（engine 执行 I/O） |
| `crates/backends/README.md` | **第三方 CUDA 准入铁律**:能触 CUDA 的库必须源码审核账外分配;会私自 cudaMalloc 的库不用,或 copy 进来改造 |
| `THIRD_PARTY.md` | **Cargo 未声明的第三方**:树内 vendored(A4 四分类)· 移植派生 · 引用来源 + 维护纪律(Cargo 依赖见 `Cargo.lock`/`deny.toml`) |

## 三、工作纪律(硬约束,违反即返工)

### A. 代码与架构

1. 上层代码只 import `owl-iface`,禁止直接 include 后端内部类型;
1a. **`owl-store` 是账本 + 策略状态机，不是 I/O 层**：它只出 `plan_*` 描述
    （搬哪些块/腾多少/丢谁），engine 执行真正的 swap/文件 I/O，成功后 engine 把
    **实际结果**交回同一生命周期入口，由 store 内部 `commit_*` 改账（engine 不直接
    调用 `commit_*` 修改 store 状态）。store 生产代码禁止 `DeviceClient`、文件 I/O、
    事务对象（open/commit/abort 三态）与回滚日志；`abort_*` 只是失败后的账回滚函数。
    **容量/预算/规划所有权（2026-12-22 用户裁决，硬边界）**：所有容量、预算、分配、
    规划决策（含 boot 池容量、准入 floor/ctx/reserved/alloc、复用面/cap/lazy、快照槽位/
    布局/victim/淘汰/移动量与目标层、磁盘配额/维护）唯一归 store；engine 只报事实、
    提生命周期钩子、执行物理 I/O 并回报实际结果，**不得计算容量/预算/上限/victim/重试
    策略，不得主动修改 store 账本/状态，不得让 engine 自己拼 plan/commit 循环**。
    不得公开裸容量算式/预算拼装件（如 `auto_pool_tokens`/`pool_cap`/`pool_fixed_terms`）
    给 engine；store 必须回答“够不够，不够时移什么、去哪、多少、谁走”。
    完整条款见 `docs/arch/store-收口与统一交互链路-设计.md` §0。
2. **一切设备分配过 `owl-cuda` Governor 账本**(A5.2),且**每个分配点必须报语义名**
   (零未命名是硬不变式,`debug_assert` 拒空名);池外原语(cuBLAS workspace 等)必须预分配并登记;
3. FROZEN 快照(`candle-gb`(外部存档)、`attention.rs`、`cudarc-gb`)只读;
   要改语义 = 走 A4 显式认领,不许顺手 patch;
4. 需求基线 = `canon/requirements.md`;加格式走 `models/new-format-checklist.md`,
   加/换算子走 `kernels/kernel-admission.md` + `kernels/operator-contract.md`;
5. 文件及时拆分:原则上 **≤1000 行**,核心复杂模块 ≤2000 行;
6. **禁全局变量与线程变量**:变量构造写成构造函数导出,由调用者创建与维护;
   依赖不足就写进函数参数,不要嫌麻烦 —— 变量从哪来由调用者负责;
7. 新增配置旋钮 = 结构体加字段 + `from_env` 登记 + 调用点显式传参;
   **生产路径零 env 直读**(唯一合法读取面 = 入口侧构造器族);
8. env / fs 调用一律走 `owl_shared::{env_reader, file_loader}`;
   `owl-kernels` 保持 lib 零依赖(需要日志走 `LogSink` **注入**);
9. **拒启必须响亮**:配置错误 / 资源不足一律结构化 `Err` + 非零退出;
   禁止静默 exit、禁止静默降级(静默拒启 = 运维事故,拒启类错误用裸 eprintln 恒输出);
9a. **跨流依赖律 + 命名律（GPU 后端硬律，用户裁决 2026-12-18）**：
   **流内 = FIFO 保序；流间 = 并发、零隐式依赖**。
   **① 命名律（第一道，比文档硬）**：名字必须写出落点流的序语义 ——
   * **H2D 家族（同内容两落点）是唯一带 `_sync` 的**：`htod_sync` /
     `upload_pinned_sync`（COMPUTE，**新档**）；对应异步档 `htod_async` /
     `upload_pinned_async`（H2d，**= 旧 `htod`/`upload_pinned` 的语义**，
     老调用点全部落这里、行为不变）；
   * 其余走 COMPUTE 的口 **不带后缀**（`write_block_f32` 等）；其余非 COMPUTE
     的口 **带 `_async`**；
   * **不留别名、不留裸名**（用户裁决 2026-12-18）：一模一样的东西不留两个名字；
     后端**只实现** `*_on(stream, …)` 一个实体，两档命名由 trait 默认给出；
   * **改名不改语义**：别名/裸名一律删；要做"同流"必须逐点判断后显式改档。
   **② 序义务**：用 `_async` 的口 ⇒ 消费前 `fence_streams(UpStream::H2d)`。
   **③ 兜底**：server 会为"读 H2d 写入块"的命令自动插事件等待（`GpuCtx::block_ptr`
   是唯一咽喉），**捕获期插不进事件 ⇒ 响亮拒**。
   **④ 判据**：门 = `crates/backends/cuda/tests/stream_order_gate.rs`
   （断言"`_async` 必补序 / `_sync` 零事件 / fence 清账 / 两档内容都对"）。
   ⚠️ 记账必须在 **DMA 入队之后**（事件只覆盖记录当刻之前入队的工作）——
   记早了等于没记，这条踩过（i8 头量化把词表尾部特殊 token 抹成 0，“某些 boot
   模型永远停不下来”）。律文与病历：`contract.rs::UpStream` +
   `docs/devlog/dev/stream-order-law-2026-12-18.md`。

### B. 测试与门

10. 测试用例用 `#[owl_test]` 宏(`crates/macros`);资源清单 `testdata/resources.toml`;
11. **GPU 套件必须 `--test-threads=1`**(并行 = 多 CUDA 上下文捕获竞争 ⇒ 假挂);
12. 跑门前**轮询等空卡**(`memory.used < 500MiB`)。未守护的 e2e 会**伪造"正确性回归"**,
    三签名:①失败断言每次不同 ②伴随 `[vram-ledger] alloc 失败…驱动 free≈0` ③守护空卡复跑即全绿;
13. **恒等 / 真值类门必须 spec-off 跑**(spec 臂 token 级非路径稳定);
    spec 改动的硬门 = greedy spec ≡ no-spec **逐位一致**,任何时候不许豁免;
14. 只在长输出显形的缺陷必须用**真机长回合**做门,短探针会给假绿;
15. **args 档覆盖 profile**:凡"改了 flavor 就生效"的直觉都是错的(深合并只覆盖列出的键);
    参考臂要**显式写全**相关键,否则静默继承(踩过三次);

### C. 设备与卡

16. **UUID / BDF 钉卡,禁 CUDA 序号**(数字序会被重解释成混插对);
    卡位只走 `profiles/*.toml` 的 `[parallel].device`;
17. 杀进程用 `nvidia-smi --query-compute-apps=pid` 列表 + `/proc/pid/exe` 双验;
    **禁用 `pkill -f`**(模式会匹配自身命令行);
18. 本工作区多会话共用卡:起机前查卡、`/proc/vmstat` 看 `oom_kill`、被外部 kill 是常态
    (判定顺序 = oom_kill 计数 → 同序列复跑 → 问人);
19. **owl 启动 <30s**,超过即有故障;不要 sleep 超过 30s 去等启动;
20. 测量口径:`llm_speedtest`(外部存档) 统一尺(`--flavor std` 五点三轮)+ 引擎内 metrics 优先
    (客户端逐帧计时会把 SSE 开销混进单步);**禁裸用 wall ÷ tokens**;±20% 逐次方差警觉。

### D. 协作与流程

21. **git 提交须等用户明确指示**,不自行 commit / push;
22. 新 worktree 一律建在**包外同盘**的 worktree 根下:`<worktree-root>/<名字>/`;移动 / 清理只经 git 原生命令
    (`worktree move` / `remove --force` + `prune`;分支 tip 已并入 main 时 `git branch -d`);
    删前先归档独有物(台账 / 本地配置 → 本地台账区);
23. 近期任务与计划写本地台账(不入库),做完写一句话压缩;
24. 改了接口 / 旋钮 / 端点 / 门控 ⇒ 顺手改 `docs/devlog/dev/` 对应段与 `docs/README.md` 索引。

## 四、常用入口

```bash
# 构建
cargo build --release -p server                  # 生产(release 零计时税)
cargo build --release -p server --features perf  # 基准(计时器保留)
# **FI 半精度累加两档已进缺省**(2026-11-02):fi-fp16acc(QK half)+ fi-fp16pv(PV half)
#   ⇒ 生产二进制开箱即用;长 ctx TTFT −8~11%(质量与基线自噪同级:docs/devlog/kernels/fi-fp16-accum.md §7)
#   要复现基线 / 换代际 / 多代际 fatbin:`--no-default-features --features arch-sm86`(或 arch-sm120)

# 预检 / 生效配置 / 单键解释(不加载权重,~10–20ms)
./target/release/server -p profiles/qwen38_27b-3090.toml --check
./target/release/server -p profiles/qwen38_27b-3090.toml --print-config
./target/release/server -p profiles/qwen38_27b-3090.toml --explain runtime.max_context_length

# 起服务 + 诊断(端口纪律 2026-11-03:**双 3080 = 8135 / 双 3090 = 8136 / 单卡 3090 = 8137 / 4080 = 8138**;
# 单卡"换配置"不换端口 —— 端口 = 硬件形状,配置 = 档文件 / `--set`;
# **全部档 `bind = 0.0.0.0:<port>`** = 局域网直连,客户端用 http://192.168.1.6:<port>/v1)
# ⚠️ 服务无鉴权 ⇒ 只在内网用,别做公网映射
cargo serve -p profiles/qwen38_27b-3090.toml          # 单 3090 满血(= cargo run --release -p server --)
./target/release/server -p profiles/qwen38_27b-3080_tp2.toml --log-level info
# 实验变体一律 `--set`,不新建入口档(入口档面由测试钉死,见 profiles/README.md):
#   --set runtime.max_context_length=81920                     # 冲上下文,接受压力腾槽
#   --set spec.depth=0 --set spec.lookup=false      # 关投机对照臂
curl 192.168.1.6:8137/debug/log          # 在线调级 / 换 tag 过滤
curl 192.168.1.6:8137/debug/metrics/<族> # 引擎内真值(优先用这个)
curl 192.168.1.6:8137/debug/perf/epoch/json
curl 192.168.1.6:8137/debug/vram           # 三层账 + `kv.host_duplicate_landings`(账漂指纹)

# 统一测速(与 Web 前端同内核)
cd llm_speedtest(外部存档) && uv run cli --api-url http://192.168.1.6:8137/v1/chat/completions \
  --model <名> --flavor std

# 测试
cargo test --workspace --lib                          # CPU 面
cargo test -p owl-engine --lib -- --test-threads=1    # GPU 面(必须串行)
```

**新工作树开箱**(三条隐性前置:triton venv / 0.8B 资产软链 / testdata 本地面 + 冷建 ~9 分钟)
= `docs/devlog/dev/README.md` 同名章节,照抄即可。

**配置面**(schema v2,2026-10-21 起):`profiles/full.toml` 是唯一全量档,
新档 `extends = ["full.toml"]` 只写差异;**合并后缺键 = 拒启**;卡位只走 `[parallel]`。
详见 `docs/devlog/dev/config.md` 与 `profiles/README.md`。

## 五、文档地图(devlog 10 主题)

| 主题 | 什么时候看 | 代表卷 |
|---|---|---|
| `canon/` | 定架构 / 评审 | charter · requirements · async-runtime |
| `graph/` | 改执行路径 / 图捕获 | graph-model-seam · prefill-graph · piecewise-graph · fi-single-graph · decode-out-of-graph |
| `comm/` | 动 TP / 通信 | tp-overview · tp2-design · **tp2-log(全账)** · tp2-roadmap |
| `kernels/` | 加 / 换算子 | kernel-admission · operator-contract · w4a8-family · kernel-error-ledger |
| `models/` | 加模型 / 格式 / 装载 | loader-interpreter · gguf-format · new-format-checklist · vision-wiring |
| `spec/` | 投机解码 | dflash2-design · mtp-design · mtp-longctx-* · spec-decode-survey |
| `memory/` | KV / 存储 / 长 ctx | **store（账本/状态机，零 I/O）** · kvmem-selection · longctx-attribution · prefix-deletion |
| `serving/` | 服务面 / 会话 / 配置 | agent-surface · multi-session · cross-session-batch · config-ux · **spec-tailcap-gpu-spin(未修 P0)** |
| `perf/` | **调性能 / 工程纪律 / 看实测数字**(先看这张表) | **optimization-candidates(工作清单)** · perf-framework · decode-cycle · device-command-ledger · stream-ordering · log-framework · pitfalls-general · pitfalls-cuda · qwen38-single-3090 · v1-fi-switch |
| `dev/` | 上手干活 | config · testing · debug-tools · profiling · fixtures |
| `dev/stream-order-law-2026-12-18.md` | **改上传/搬运/多流发射前必读** | 跨流依赖律的施工记录（病历 · 三层收口 · 边界） |

## 六、现状快照(2026-10-22)

**验收线**(xinfer requirements v1.0 继承):prefill 2178 / 7656 / 9k+ ·
decode 133 / 157 / 165 · ctx 131k / 262k / 1M(及格 / 达标 / 冲刺)。

| 面 | 现状 | 出处 |
|---|---|---|
| 单 3090 Ti · 27B AWQ | 裸 decode **48.8**(超 vLLM 46.86);+DFlash2 数学域 **175-177**(超冲刺线 165)/ 竖式 113-118 / 长城 53-54 | `perf/qwen38-single-3090.md` |
| 三段换装(V1) | prefill / verify / decode 全部 FI+split(piecewise);verify −30% / decode −39%,文本逐位一致 | `perf/v1-fi-switch.md` |
| TP2 · 2×3080 | AR 通道提速后 prefill 1.396×;FI 单图 + spec d7 std decode **139.8**;W4A8 档 prefill **2386(+47%)** | `comm/tp2-roadmap.md` · `perf/tp2-decode-fast.md` |
| 上下文 | 132k 单请求过及格线;262k 需三级缓存 / int8 KV | `perf/optimization-candidates.md` |
| 服务面 | agent 面(pi 对接)闭环:前缀复用同会话 88% / 跨会话块级 89% | `serving/agent-surface.md` |
| 性能下一刀 | 32k 墙的非 GPU 空窗 48.5%(GPU 只忙 51.5%) | `perf/optimization-candidates.md` §7 |
| 当前第一优先 | A7 / A8 同源排查(spec 臂 token 级不稳定 + 工具遵循度 1/9) | 本地台账 · A 组 |

## 七、历史与台账在哪(本文件不装历史)

- **逐轮施工 / 战役实录**:本地台账(92 篇,不入库)。重点:
  `优化候选总表-2026-10-14.md`(已摘要收编 `perf/optimization-candidates.md`)、
  `code-review-结构检视.md`(clean-code 十轮实录)、
  `26-10-21-源码公开准备.md`(公开计划与进度)、
  `agent-服务面-剩余工作项-2026-10-14.md`(专项待办)
- **已定谳的判例 / 坑**:`perf/pitfalls-general.md`(通用)· `perf/pitfalls-cuda.md`(CUDA / 图)
  · `kernels/kernel-error-ledger.md`(算子)· `perf/optimization-candidates.md` §5(禁止重挖清单)
- **旧版 AGENTS.md 全文**:本地台账区(2026-10-22 归档)
