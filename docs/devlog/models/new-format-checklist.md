# 新格式接入 —— 改动点清单与检查表

> 立项动因:**GGUF 接入(2026-10-19)收官后复盘** —— "换一个模型格式进来,到底要动哪些代码?"。
> 本文把那一轮的**真实改动面**提炼成可复用的检查表,给下一种格式(safetensors 变体 /
> mxfp4 / 别的量化容器 …)用。
>
> 关系文档:
> - 起点族范式与契约 = `loader-interpreter.md`
> - 算子/格式矩阵 = `operator-matrix.md` §Q4/§七
> - GGUF 的**实证卷** = `gguf-format.md`
>   (§十一 布局变换表 / §十三 刀 7 实录 / §十四 M2 实录)
> - 纪律总纲 = `charter.md`(A1 图治理 / A5 显存预算 / A6 池契约)

---

## 一、一句话结论

> **接入一种新格式 ≈「3 个一次性架构点 + N 个加臂点 + 4 类门」。**

- **一次性架构点**(做完一次,后续格式几乎白拿):`PlanSource/PlanTable`(逐张量计划)、
  `SourceFacts`(源事实)、`KeyConvention::head_key`(第 4 类键)、`Model::new -> Result`;
- **加臂点**(每个格式各做一遍):起点族(容器/超参/词表/键约定/权重源)+ 装载开箱 +
  需要的层臂 + 解码头臂 + 内核族 + 引擎入口 + 服务档位;
- **门**:资源清单 / e2e / 交叉源对拍 / 源码卫生(I-4)/ 白名单两处锁。

**GGUF 的实际成本**(相对 W4A8 基线 `main@ae2f8ae`):

```text
既有文件 34 个:+1575 / −162 行
新增      ≈ 9.1k 行:formats/gguf/ 4393 · cu/gguf/ 2956 · kernels 域表 784 · 门/工具/档 ~1k
门         formats::gguf 29 · engine e2e 3 · op_tables 10 · no_runtime_compile 4 · ops_whitelist 2
```

**三种格式的"改动形状"对照(实测)**:

| 档位 | 起点族 | 是否动量化解码 | 是否动层语义 | 是否动服务面 |
|---|---|---|---|---|
| SafeTensors(F16 基线) | `safetensors/source.rs` | 否 | 否 | 否 |
| AWQ / compressed-tensors(W4A8/W4A16) | `awq/` `w4a16/` + marlin 重排 | 是(解包到 marlin 布局,一次性) | `Linear` 加臂 | 否(档位枚举 +1) |
| **GGUF(k-quant/IQ)** | `gguf/`(11 模块 4.4k 行) | **否**(dequant-in-kernel,压缩驻留) | **是**(六类布局变换 + 逐张量型) | **是**(单文件自给:词表/模板/rope) |

> **判别式**:先把上面三列答清楚,再决定工作量。
> GGUF 之所以最贵,**不是因为容器难解析**,而是后两列都打了勾。

---

## 二、分层改动面(A→G)

每行给「改什么 / 为什么 / GGUF 实证」。

### A. 架构面(**一次性**;若新格式提出新诉求才动)

| # | 落点 | 改什么 | 为什么 | GGUF 实证 |
|---|---|---|---|---|
| A1 | `module.rs` | **`PlanSource` / `PlanTable`**:`Uniform(QuantPlan)` 与 `Keyed{表, 键约定, 层号}` 两臂;`impl From<QuantPlan>` 让既有调用点零改动 | 量化型/精度可能是**逐张量**事实(27B 混 Q4_K 193 + Q8_0 288 + Q6_K 17 + F32 353;4B 同角色跨层不同型)⇒ 全局单值表达不了 | +189 行;40+ 既有调用点逐字未改 |
| A2 | `module.rs` | **`SourceFacts`**:源把什么烘焙进了数值/键面(norm `+1`、融合键可异型、v-head 列序) | 与 plan 正交,但消费者是同一批构造器 ⇒ 走**同一注入通道**,层构造签名不加路 | 3 条事实;GGUF 档 RmsNorm 用 `×w`、GDN 声明两 Linear、out_proj 挂列序表 |
| A3 | `module.rs` | **`KeyConvention::head_key`**(embed/layer/norm 之外的第 4 类键) | untied 头在各格式里名字不同(GGUF `output.weight` / HF `lm_head.weight`)⇒ 命名事实必须由约定答,不能硬编码 | 顺手删掉 `PlanTable::lm_head_key()`(= 同一事实的第二个出口) |
| A4 | `model.rs` | `Model::new -> Result` + 构造期**计划覆盖门** | 缺键/未移植型必须在**构造期**判死:计划定形 ⇒ 槽形状/显存账定形;静默落 F16 会让账在装载后才失真 | +97 行 |

**纪律**:新格式若**不**需要"逐张量精度""源事实""第四类键"中的任何一条 → **不要动 A 层**,
直接走 `QuantPlan` 既有值 + `KeyConvention` 既有三类键。

### B. 起点族(**新目录** `crates/models/src/formats/<fmt>/`)

| # | 模块 | 职责 | 判据/门 |
|---|---|---|---|
| B1 | `reader.rs` | 容器解析(header / 元数据 / 张量表 / 对齐 / mmap),**纯 host、零拷贝** | 与**独立第三源**逐字段对拍(GGUF = `gguf-py`:441/851 张量,名字·型·形状·偏移·字节数全等) |
| B2 | `meta.rs` | 超参 → `ModelSpec`(维度/层型表/tied/eps) | ① 与手写预设**逐字段**;② **超参↔张量形状互证**(不符=文件自相矛盾⇒拒);③ 层型表**以键面为权威**(GGUF 教训:4B 的 `block_count=33` 含 MTP 块,拿 interval 硬推会全判错) |
| B3 | `tokenizer.rs` | 内嵌词表 → `tokenizers::Tokenizer`(+ 特殊 id) | 与官方 tokenizer 工具**逐 token** 对拍;`decode` 往返无损 |
| B4 | `convention.rs` | `KeyConvention`:本地键 ↔ 文件键 | **I-7 键面集合相等**(声明键面 ≡ 索引键面,机器判据);未用键必须能归因(如"MTP 块") |
| B5 | `plan.rs` | `PlanTable`:逐键精度 → `QuantPlan` | 型直方图 × PORTED;★ **构造期一步判死**(缺键/未移植型/形状不符) |
| B6 | `transform.rs`(可选) | **写侧把语义烘进权重**时的读侧逆变换(逐键描述符) | 见 §三纪律 2;必须有**代价分层**表(哪些能字节级、哪些只能激活侧) |
| B7 | `source.rs` | `WeightSource`:键 → **字节**(不含设备/布局知识) | 压缩件**原样交付**(槽 dtype=`U8`,字节数 == 文件 `nbytes`)⇒ I-3 压缩驻留 |
| B8 | `dequant.rs`(可选) | CPU 参考解量化(金标) | 与独立实现**位级**对拍(GGUF:5 型 11 张量 `max|Δ| == 0`) |
| B9 | `*_gate.rs` | 设备链路对拍门(装得对 ≠ 算得对) | 见 §四 |

### C. 层(`crates/models/src/layers/`)

| # | 落点 | 触发条件 | GGUF 实证 |
|---|---|---|---|
| C1 | `linear.rs` | 权重槽形态/forward 路径变了 | U8 块槽 + 两发(quant_act → gemm)+ **可选内维列序表**;+共享 `gguf_quant_gemm`(Linear 与 tied 头**同一实现**);`is_f16_direct()` 门(F16 直读旁路的合法性判据) |
| C2 | `embedding.rs` | 词表是量化块 / tied / untied | **查表自带解量化**算子臂;tied(表兼头)与 untied(独立头)的**表计划**统一 |
| C3 | `gdn.rs` | 融合键在文件里是**分段**且**异型** | `GdnProj::{Merged, Split}` 两臂;out_proj 挂列序表 |
| C4 | `rmsnorm.rs` | 源的 norm 语义不同(零中心 vs 已烘焙) | `new_by_facts`(GGUF `×w`,HF `×(1+w)`) |
| C5 | 其余层 | 仅构造签名 | `QuantPlan` → `impl Into<PlanSource>`(静态分发,零虚表) |

### D. 内核族(`crates/kernels/`)

| # | 落点 | 内容 | 三条硬律 |
|---|---|---|---|
| D1 | `cu/<族>/*.cu` + `family/<族>.rs` + `ops/<族>.rs` | 新解码头(块解量化/点积/查表) | **H1** 零 `cudaMalloc*`(缓冲由池给、拆两发)· **H2** 零运行期 `cudaGetDeviceProperties` · **H3** 逐型命名入口(禁裸 int 路由) |
| D2 | `driver.rs` | 每个 op_id 一条 `resolve` 臂 + picker(几何唯一产地) | picker 是**纯函数**;未移植型 panic 带可读信息 |
| D3 | `ops/mod.rs` | `METAS` 注册 + (生产档)`PROD_*` 实测台账 | 台账必须**从发射账生成**,不手抄(见 §三纪律 4) |

> GGUF 的关键取舍:**dequant-in-kernel(MMVQ)**,权重**压缩驻留**——27B f16 需 54G 装不下,
> 而 Q4_K_M 18G 可上单卡(实测设备账 **17.69 GiB vs 文件 17.67,比 1.001**)。
> 代价:prefill 上限低(R2 挂账,后续 port tile 臂)。

### E. 引擎(`crates/engine/`)

| # | 落点 | 内容 |
|---|---|---|
| E1 | `loader.rs` | 新格式的装载入口:①容器/超参 ②计划源 + 构造(取走未解析键⇒拒)③权重装载(与 HF 路径同一 `eval_load` 面)④词表 ⑤rope ⑥**装载分相上屏**(没有分相就看不见"静默变慢") |
| E2 | `loader.rs` | `quant_plan: Option<QuantPlan>` —— **逐张量计划无法用单值代表**,`None` = 逐张量(禁拿代表值糊) |
| E3 | `lib.rs` / 既有测试 | 模块注册;`Model::new -> Result` 的调用点适配 |

**实测**:GGUF 4B 装载 **2.05s**(容器 0.07 + 权重 0.70 + 词表/rope 1.05);
27B **6.14s**(18G @ ~3 GB/s)。**一坑**:词表构建里逐 token 读 `token_type` 是 **O(n²)**
(248k token ⇒ 67s)—— 分相之后才看见。

### F. 服务面(`apps/server` + `crates/shared`)

| # | 落点 | 内容 |
|---|---|---|
| F1 | `shared/config.rs` | `ModelKind` 加变体(serde `rename` 即档位名) |
| F2 | `server/config.rs` | 实例名回落(GGUF:单文件档 ⇒ **文件名词干**;固定缺省会让 `/health`·`/v1/models`·日志显示别人的名字) |
| F3 | `server/main.rs` | 档位分派 → 对应 loader |
| F4 | `server/chat_tpl.rs` | **模板来源**:文件内嵌 > 快照;`from_str` 单一编译入口(禁第二套渲染) |

### G. 门与工具(缺一条就会有静默错值)

| # | 门 | 判据 |
|---|---|---|
| G1 | 容器对拍 | 与独立第三源逐字段(见 B1) |
| G2 | 词表对拍 | 与官方工具逐 token + decode 往返 |
| G3 | 台面门(I-7) | 声明键面 ≡ 索引键面;零缺键、未用键可归因 |
| G4 | 设备链路门 | 每个解码/GEMM 型 vs CPU 参考(`max|Δ|/max|ref|`);**必须单列记账"算法固有损失"**(如激活量化 2.6e-3),否则会把设计损失当内核错 |
| G5 | **交叉源门** | 同模型两份权重(如 GGUF × HF 快照)同 prompt 贪心:首 token 硬门 + 全序列软账 |
| G6 | **首 token 判据** ★ | 首 token = **整条预填充链**的 logits 顶 ⇒ 一票否决"接错线"类静默错值(见 §三纪律 3) |
| G7 | 源码卫生门(I-4) | `cu/<族>/*` 零 `cudaMalloc*`/`cudaMemset*`/`cudaGetDeviceProperties`(**剥注释**扫,配判据灵敏度反证) |
| G8 | 账本门 | 跑完装载+捕获+decode 后:**零未命名块**;虚拟键也在册 |
| G9 | 白名单两处锁 | flavor 的 `dispatch.allowed_ops` ≡ kernels 侧 `PROD_*` 台账;每项已建表 + 过**池写集穷举审计** |
| G10 | 资源清单自检 | `grep -i "skip:"` 自查(资源缺失会**静默 skip**,表面全绿) |

---

## 三、四条纪律(本轮的学费)

### 纪律 1:先问"这个格式**能不能**表达逐张量精度"

若格式允许混型(GGUF),**必须**走 `PlanSource::Keyed` + 构造期覆盖门;
若格式天然单精度(safetensors F16),直接 `QuantPlan` 值,别为"统一"而统一。

### 纪律 2:**转换器把语义烘进权重**时,先读转换器源码,再定代价分层

GGUF 的写侧(`llama.cpp/conversion/qwen.py`)对 qwen35 做了**六类变换**
(V-head 重排 / `A_log → -exp` / norm `+1` / conv1d V 段 / 合并键拆开 / out_proj 列重排)。
读侧每条都要逆,而**代价不同**:

| 粒度 | 例子 | 做法 | 运行期成本 |
|---|---|---|---|
| 行(外维) | alpha/beta/qkv-V/gate | 装载期**字节级**搬整行(行=内维完整块链) | **0** |
| 逐元素(F32 小件) | `ssm_a`(`ln(-x)`)、dt_bias、conv1d | 装载期 host 变换 | **0** |
| 列(内维) | `ssm_out` | **跨量化块** ⇒ 激活侧等价置换(**折进量化核**) | ≈0 |
| 逐元素(norm) | `attn_norm` 等 | **语义法**(`w_off=false`,零变换) | 0 |

**两条血泪**:
- **不要在 CPU 里硬解排列**(O(n²) python 逐行匹配跑到挂死)—— 读转换器源码才是权威;
- 用 2-3 个 F32 小张量做**廉价实证**交叉验证(我们就是这样把六类变换全部钉死的)。

### 纪律 3:**端到端必须有一条"一票否决"判据**

"输出看起来像话"**不是**判据:27B 首次运行的重复环垃圾
(`-pluginでは导师 Kitset-setsetset…`)**通过了**"字符种类 ≥ 4"的检查。
真正的判据是**首 token**(由整条预填充链决定)+ 与独立 oracle 的同文件贪心对拍。

**为什么量化档不能拿"逐 token 全序列"当硬门**:两条实现路径在 **near-tie** 处必然分叉
(实测 oracle 侧 top-2 间隔 **0.14 nat / 0.013 nat**,且两次分叉**各由不同一侧**命中 argmax)。
⇒ 判据 = **首 token 硬门 + 全序列软账 + 分叉点记 margin**。

⚠️ **“near-tie 必然分叉”不是免责金牌（2026-12-03 校正）**：
Spark-X2.6-4B 案里，同样的“前 9~12 token 对齐、随后 0.04~0.16 margin 处翻转”
最终定谳为 **decode 核滑窗分区重叠**（真 bug），不是两路实现的固有噪声。
区分两者只要三条便宜判据：

1. **跳变 vs 平滑**：只变 prompt 长度。Δ 在某两个长度之间**跳变** = 结构开关；
   随长度平滑增长 = 数值累积；
2. **prefill / decode 分离**：prefill 末行（`pf-probe`）准而 decode 步不准
   ⇒ 锁定 decode 核，与权重/量化无关；
3. **先做单变量否证**：弄一个只改“被怀疑的那一行”的 HF 变体臂
   （本案例 = residual 精度）。变体臂与原版逐 token 一致 ⇒ 归因当场作废。

工具与全链过程：`tools/fixture/hf_oracle/` +
`docs/devlog/kernels/swa-decode-分区重叠-立案与修复.md`。

### 纪律 4:生产白名单**生成,不手抄**

`awq27b` 档曾因白名单漏一条而整档起不来;新档的白名单必须按**发射账并集**生成:
`[cuda] trace_ring` 起机 → 打齐形状 → 每轮 `GET /debug/launches` 取 `cmd=="launch"`
的 `name` **取并集**(⚠️ ring 会绕圈,只 dump 一次实测漏 5 个解码臂)→ 入 `PROD_*` 台账
→ 由 `ops_whitelist.rs` 两处锁。**新 flavor 不加进那两个门 = 白名单没被审计。**

---

## 四、检查表(可直接勾)

```text
[ ] 0. 先填"改动形状"三列:动量化解码?动层语义?动服务面?
[ ] 1. kind::detect 加变体 + 歧义/残缺**响亮拒**(目录/单文件双形态)
[ ] 2. reader:容器解析 + 与独立第三源逐字段对拍
[ ] 3. meta:超参 → ModelSpec;超参↔形状互证;层型表以键面为权威
[ ] 4. tokenizer:内嵌词表 → tokenizers + 逐 token 对拍
[ ] 5. convention:键约定 + I-7 键面集合相等门
[ ] 6. plan(可选):逐键精度表 + 构造期一步判死
[ ] 7. transform(可选):读侧逆变换 + 代价分层表 + F32 小件实证
[ ] 8. source:键 → 字节(压缩件原样;槽 U8;字节 == 文件 nbytes)
[ ] 9. dequant(可选):CPU 参考 + 位级对拍
[ ]10. 层臂:Linear / Embedding / GDN …(只动需要的)
[ ]11. 内核族:cu/ + family/ + ops/ + driver 臂(H1/H2/H3);PORTED 与台账
[ ]12. engine:load_<fmt>(单文件自给四件套 + 装载分相);quant_plan = Option(若逐张量)
[ ]13. 服务:ModelKind + 实例名 + 分派 + 模板来源
[ ]14. 门:e2e 冒烟(**首 token 硬门**)/ 交叉源 / I-4 源码 / 账本零未命名 / 白名单两处锁
[ ]15. 档:flutter 档 + 池口径(pool = max_context_length、对拍档关前缀缓存)+ 资源清单 + `grep -i skip:`
```

---

## 四点五、TP(可选但要想清楚的三件事)

| # | 问题 | 判据 | GGUF 的答案 |
|---|---|---|---|
| T1 | 通用 span 包装器够不够? | 切点在**块边界**上是不是一维连续区间 | 不够(块算术 × v-head 全局置换)⇒ `WeightSource::owns_shard()` 交由**源**交付本 rank 字节 |
| T2 | 目标坐标取什么? | 装载后的张量应等于**逆变换后**(语义序)张量的连续块 | grouped 序 ⇒ 每 rank 拿连续段,激活侧**不需要**任何置换表 |
| T3 | 分片档的源事实变不变? | 层的构造期事实是否依赖"权重是文件序" | 变:TP 档 `vhead_tiled_columns = false`(源侧聚合),虚拟置换键**响亮拒** |

**门的最小集**(零 GPU 的两条先跑,再上真机):① 几何手算钉值;② 几何自洽
(两 rank 交付量之和 == 全量);③ **逐键逐位**(分片读 == grouped 全量窗口);
④ 装载账(分片 spec × 计划表 × `elem_len` 三方一致);⑤ 双卡 e2e 首 token + 两 rank 一致。

---

## 五、反模式清单(每条都真实踩过)

| 反模式 | 后果 | 正解 |
|---|---|---|
| 在 CPU 里"硬解"排列/解量化 | O(n²) 挂死;且与内核算术漂移 | 读转换器源码;解量化只在核内 |
| 拿"字符种类/无重复"当连贯判据 | **静默错值放行**(27B 首跑) | **首 token 判据** |
| 白名单手抄 | 漏一条 ⇒ 整档起不来 | 发射账并集生成 + 两处锁 |
| 拿 `gguf_ty`(表是量化块)当 tied/untied 判据 | untied 模型把头算成 `hidden @ embᵀ`(**静默错值**) | 分支键 = `lm_head.is_none()`;**"表"与"头"正交** |
| 进程内绝对 `live` 账当单模型账 | 同进程 4B+27B 时假红(20.79 GiB) | 按**装载增量**算 |
| `CUDA_VISIBLE_DEVICES=<数字序>` | CUDA 序 ≠ nvidia-smi 序 ⇒ 用错卡(OOM/踩别人的卡) | **UUID 钉卡**(本仓纪律) |
| `pkill -f "<自己的命令行片段>"` | **自杀**(模式匹配到自身) | 按 PID kill |
| `/debug/launches` 只 dump 一次 | ring 绕圈 ⇒ 白名单缺臂 | 逐请求累积取并集 |
| 只跑一个靶位就宣称"格式通了" | tied/untied、单/双卡、K-quant/Q8_0 的**四象限只跑一半** | 至少两个形状不同的靶位 + 交叉源 |
| 让格式正确性与 TP/投机一锅炖 | 排查面爆炸 | **先单卡跑对,再上并行** |
| 拿"与单卡 logits 逐位/逐 token 相同"当 TP 门 | 量化档在 near-tie 处必然分叉 ⇒ 假红 | TP 判据 = **argmax(首 token)+ 两 rank 逐位相同 + max\|Δ\| 与既有档对照** |
| 只对"单卡的姿态"设计分片几何(忘了格式自带置换) | TP 下"文件序的一半"≠"语义序的一半" ⇒ 静默错值 | 先把**逆变换后的 grouped 序**定成目标坐标,再算文件偏移 |

---

## 六、与既有文档的关系

- **契约与分层**:`loader-interpreter.md`(起点族四族、`WeightSource`、"源不懂设备")—— 本文是它的
  "接新格式时逐点怎么落"的补充;
- **算子面**:`operator-matrix.md` §Q4/§七(量化型 × 算子矩阵)—— 新格式的型必须先在这张表里定位;
- **GGUF 全部实证**:`gguf-format.md`
  (§十一 布局变换表 · §十三 刀 7 实录 · §十四 M2 实录与两条静默错值 ·
  **§十五 TP2 分片几何/双卡门/TP2 numerics 定谳**);
- **纪律**:`charter.md`(A1/A5/A6)+ 包根 `AGENTS.md`(显式编程、禁静默失败);
- **坑册**:本文 §五 只收"**接格式时才发现**"的反模式;通用工程坑见
  `pitfalls-general.md`(跨会话反复踩),CUDA/图语义坑见 `pitfalls-cuda.md`;
- **工作流**:`testing.md`(用例 overlay / 资源清单 / `#[owl_test]`)、`dev/README.md`(新工作树开箱三件)。
