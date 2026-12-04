# kernel/算子错误台账 —— 历史错 × 代码级杜绝手段

> 2026-10-12 立档(用户指令:历史已发生的错,必须用代码形式严格杜绝)。
> 每行 = 错误 → 根因 → 现行机器门 → 缺口。缺口全部在本轮 API 治理中闭环
> (OpCall 声明期状态机,见 operator-contract.md §4.1 + 本文 §三)。

## 一、发射参数面(声明→线格式)

| # | 案 | 根因 | 现行门 | 缺口→闭环 |
|---|---|---|---|---|
| E1 | 坑 I:sz 槽用 4 字节喂(arg_i32 顶 sz)| 宽度靠人记 | arg_i32/arg_usize 分方法 | OpCall:.sz()/.i32() 消费对应 token,错法不编译过语义 |
| E2 | 断链案:gdn_chunked 死 scratch(输入从未接线)| 手摆 Vec<Arg> 漏项 | C1 账长断言(eval 期) | OpCall build() 全消费断言(声明期) |
| E3 | 契约腐烂案:GDN_CHUNKED_SLOTS 字符串与真实协议漂移 | 契约字符串手抄两份 | 零(字符串无人消费) | face 类型化(已完成)+ native 登记表 C2 互证(已有) |
| E4 | cublas nt/bf16 混淆案(转置位当变体选择器) | 两个正交位语义混同 | 名路由 + names() 多名(已完成) | face 字段语义注释 + 隔离测试(已有) |
| E5 | AWQ 7 块漏网(parse_gemm 只认 6 块) | 同族多名不同 arity | names() 多名 + parse_gemm_awq(已完成) | 已闭环 |
| E6 | 登记签名 ↔ .cu 实签名漂移 | 手改一处忘另一处 | C2 互证测试(已有) | 已闭环 |

## 二、数值/语义面(发射正确但数学错)

| # | 案 | 根因 | 现行门 | 缺口→闭环 |
|---|---|---|---|---|
| E7 | raw g 语义案(kkt/h/o 吃 raw g,e²⁴ 爆炸)| 编排重绑同名不同物 | GateRaw newtype + 全负律体检(已完成) | 已闭环;坑册 §17 |
| E8 | 同源对拍双错(层 0-2 全绿假象)| 参照系与被测物共享错误 | 金标(fork 权威)+ f64 真值(已完成) | 已闭环;坑册 §18 |
| E9 | 金标 g 域不覆盖极值(−24 才引爆)| 温和域金标 | c5 深谷新金标(已完成) | 已闭环;坑册 §19 |
| E10 | B6.3 融合插池 f16 臂 / K0-DUAL classic 臂 / NC 悬空名 | 池 dtype 改造漏写者 | kv_manifest_gate(boot 逐名,已完成) | 已闭环;pitfall §14 |
| E16 | **SWA decode 分区重叠案**(2026-12-03):Spark 8k 长文与 HF 在 margin 0.04~0.16 的近平局处翻转,逐步 logits 偏 0.5~2.0 | `pagedattention_f16.cu` 为“跳过窗口外的块”把分区**下界**抬高,却把**上界**也跟着平移(`end = start + per_partition`)⇒ 相邻分区区间重叠;v2 reduce 按 `exp_sum` 加权归并 ⇒ 重叠段被计多遍 = **最新 token 被稀释**。另:越窗分区裸 `return` 会把持久工作区的残值当成真分区 | 已修:end 恒由 `partition_idx` 锚定(窗口只收缩下界)+ 越窗/全遮分区写**空记录**(`max=-FLT_MAX/exp_sum=0`)+ reduce 以 `exp_sum==0` 为哨兵跳过(不参与全局 max、不读其 `tmp_out` 以免 `0×NaN`)。取证工具收编 `tools/fixture/hf_oracle/`;卷宗 `devlog/kernels/swa-decode-分区重叠-立案与修复.md` | **门已落(2026-12-03)**:`crates/kernels/tests/decode_sliding_multipart_probe.rs` —— `ctx∈{512,543,544,545,1024,1025,1536} × window∈{512}` + `ctx1024×window0` 对照,生产 fatbin 直发主核+reduce,host f32 参考门 1e-2;**双向变异已验红**:①旧“上界平移”⇒ Δ=3.3e-1 红;②裸 `return`+不跳残值 ⇒ NaN 红。另带**敏感度自证**(手造数据按 `mult` 分组调平质量,非均匀重复必须可测;`ctx%512==0` 的均匀重复必须恰好不变) |
| E17 | **FI 滑窗模板位未编入案**(2026-12-03,M0 探针立项即抓):Spark 滑窗层切 FI 前,探针 `t512 × ctx1024 × window512` 报 `max|Δ|=6.1e-3 / rel_rms=0.12`,而同一份代码 `t1` 全档 1e-5 | `OwlFiAttention = DefaultAttention<false,false,false,false>` —— `use_sliding_window` 写死 false。核内 `kv_start_idx` 读 `variant.window_left`(**与模板位无关**)⇒ chunk 起点右移,T=1 每 tile 单行**恰好在窗口内** ⇒ 假绿;逐行掩码分支被 `if constexpr` 裁掉 ⇒ 同 tile 后排行看窗口外 token | 修:模板位恒开(`<false,true,false,false>`)—— 上游构造器把 `params.window_left<0` 归一成 `kv_len` ⇒ 关窗档掩码条件 `kv_idx >= qo_idx-qo_len` 恒真、**逐值不变**(fp8 档回归同档)。门 = `crates/kernels/tests/fi_window_probe.rs`(环页表 + 逐行窗口 + 边界族,15 例,split on/off/graph 三形态;卷宗 `devlog/kernels/fi-window-滑窗接入-M0-M2.md`) | **门已落**;同族判据:凡是"只有单行才能过"的掩码/窗口改动,必须补多行档 |


## 三、生命周期/布局面

| # | 案 | 根因 | 现行门 | 缺口→闭环 |
|---|---|---|---|---|
| E11 | scalar o_f32 坟场案(捕获回放悬空指针)| 扩容释放旧代 | grave 律(已完成,runtime 内) | 已闭环 |
| E12 | soff 栈临时 htod(捕获回放读死栈)| staging 生命周期 | 不变盒按 T 键(已完成) | 已闭环 |
| E13 | SASS 剪参案(h 核 gk 被剪,14→13)| triton 剪参不可见 | SASS 审计 + 符号门(已完成) | 已闭环 |
| E14 | slot≥1 崩塌案(草稿池双寻址)| 隐式协定两套 | DraftPoolAddr/family 契约(已完成) | 已闭环 |
| E15 | slot 契约字符串腐烂 | 字符串契约零消费 | face 类型化(已完成) | 已闭环 |

## 四、本轮新增代码门(缺口闭环)

1. **OpCall 声明期状态机**(models::ops):`Kernel::slot(name)` 从登记表取
   sig → `.t()`/`.o()`/`.sz()`/`.i32()`/`.f32()` 逐 token 消费,类型错/
   顺序错/缺项溢出 = 声明期 panic(C2 同源,非 eval 期);build() 全消费
   断言。双形式(of(Kernel::new) 链 vs face builder)统一至此。
2. **facedir_lint 扩展**:models 禁触 server 面(已落)。
3. **金标/隔离测试**(已落):gdn 三 case 逐位 + cublas known-matrix
   直调互证。

## 五、仍开放(非声明期可拦)

- FI 家族 parity(engine 套件未覆盖;首次生产启用补冒烟)
- 数值正确性终审 = 金标 + 恒等门(声明期 API 无法替代,持续执行)
- **E16 的 host 参考门未落**：decode 核缺“窗口 × 多分区”对拍矩阵
  (现核 = 修后 v2;接 FI decode 前必须先拿它当 golden,否则换核无法判定“一致 vs 同错”)
- ~~**E16 的方法缺口**：跨实现对拍缺 id 级出口~~ → **已闭(2026-12-03)**：
  `[probes] logit_dump="<path>"` 落 JSONL(id + f32 值,prefill 末行 + 每个 decode 步,
  top-32),`crates/engine/src/perf/logit_dump.rs`(4 单测);消费端 `tools/fixture/hf_oracle/`
  自动切 `口径=id`。8k 重测:每步 16/16 候选全对,maxΔ 0.023~0.133
- **臂面静默回落（同日闭环，已入代码门）**：`[kernel] decode_arm/verify_arm` 请求的臂
  若池面不支持，旧行为是**运行期静默回落 v2** 而 boot 摘要仍打印请求值(XQA 在 Spark
  档踩实:boot 说 xqa、发射仍是 v2、top-8 与 v2 逐值相同 ⇒ "A/B 过 xqa"是假事实)。
  现行门 = `engine.rs::boot_arm_check` **装配期拒启** + `alloc_xqa` 把拒因带回池
  (`xqa_decline`),`xqa_caps` 穷举缺项(FI 臂同门:fp8 池 + FI 表件)
