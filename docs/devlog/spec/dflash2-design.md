# E5-DFlash2 施工方案 —— 语义定谳与 owl 落地设计

> 2026-10-07。上游参考:sglang(外部存档) `srt/models/dflash.py`(1175 行,
> sglang-dflash-patch 分支)+ `kernels/ops/speculative/dflash.py` +
> dflash_worker_v2;检查点:/path/to/models/z-lab/Qwen3.8-27B-DFlash2(BF16 3.85GB,
> 81 张量,1.92B 参数;W4A16/GGUF 备选在库)。
> 前置:M5 管线(verify/accept/fold/restore/桶形图/extend)drafter 无关,
> 全部复用;本文只写 DFlash2 特有件。

## 一、结构定谳(检查点 + sglang 源码双证)

```
DFlash2DraftModel(1.92B bf16):
  fc.weight          [5120, 25600]   memory = hidden_norm(fc(concat 5×target hidden))
  hidden_norm        [5120]          (target_layer_ids = [5,19,33,47,61])
  layers.0..4:                       32H/8KV hd128 GQA + RoPE(theta 1e7)+ q/k_norm
    self_attn        q[4096,5120] k/v[1024,5120] o[5120,4096]
    attention_conv   base[2,2,5120] + proj[1280,5120]   ← 分组动态深度卷积(见 §二)
    mlp              gate/up[17408,5120] down[5120,17408]
    mlp_conv         同 attention_conv
  norm               [5120]          final
  candidate_selector                 ← 草稿头(非 248K lm_head!)
    hidden_projection [256, 5120]
    predecessor_codebook [248320, 256]
    successor_codebook   [248320, 256]
  dflash_config: block_size=8(1锚+7草稿) conv_group_size=16 conv_kernel_size=2
    mask_token_id=248070 selector_rank=256 selector_top_k=16
    target_layer_ids=[5,19,33,47,61]; sliding_window=2048; is_causal=false
```

**架构要点(回应「MTP 头有问题」)**:DFlash2 草稿头 = 256 维码本选择器
(hidden_projection → 码本距离格),**一次前向出 7 草稿、零 248K GEMV**;
对比 MTP 逐步 argmax × 3 = 8ms lm_head 税。propose 图 GPU 地板
14.4ms(MTP)→ 预期 ~5-6ms(DFlash2)。

## 二、特有算子语义(sglang 源码逐式抽取)

### 2.1 DFlashGroupedConv(每子层一对:attention_conv / mlp_conv)
动态分组深度 K-tap 时间卷积(T=2,taps=2,groups=320,group_size=16):

```
coeffs = kernel_projection(x)           # [T, 2, 2, 320](input/output 两侧)
conv(x, c_side):  out[t,g] = Σ_tap c_side[tap,g] · x[t-tap,g] · [pos%8 ≥ tap]
  pos = t & 7(block_size=8;**跨块 tap 被位置掩码清零 → 卷积无跨轮状态** ✓)
层内流:  x → prepare(x)=(conv_in(x), k_out) → 子层(conv_in) → finish(·, k_out)
```
owl 落地:单 nvrtc 核(逐通道组标量系数 × 移位行 + 位置掩码;T 小)或
owl ops 组合(mul + SliceView 移位 + mask);extend 大 T 同核。

### 2.2 层流(pre-norm 残差,Qwen3 式)
```
residual = x; x = input_ln(x)
x_in = attention_conv.prepare(x); attn = self_attn(x_in); attn = conv.finish(attn)
x, residual = post_ln(attn, residual)
x_in = mlp_conv.prepare(x); h = mlp(x_in); h = mlp_conv.finish(h)
return h, residual          # (final norm 后 = 草稿 hidden)
```
self_attn = 标准 GQA(32H/8KV hd128,RoPE,sliding_window 2048,radix KV)
—— **owl Attention 层原生支持(hd128 全家在册)**。

### 2.3 memory 与草稿 KV(draft KV 物化 = sglang「正解」)
- memory = hidden_norm(fc(concat(taps[5,19,33,47,61])))  # [T_ctx, 5120]
- encode(prefill extend 同位):memory 逐行过 5 层 k_proj/v_proj →
  5 × [T_ctx, 2048] 草稿 KV 写链(= 目标 hidden 的层特异性投影);
  conv 无跨块状态(§2.1)✓ 雙 extend(mtp 版/ dflash 版)同管线位。
- propose 的 8 行 noise = embed([anchor, MASK×7]),self-attn 读草稿 KV。

### 2.4 candidate_selector(草稿头)
```
proj = hidden_projection(h[8])                        # [8, 256]
score[b,e,p,c] = unary[b,e,c] + ⟨A[pred]⊙proj, B[c]⟩   # A/B = 前/后继码本
  pred(slot e 的 p 位)= cand[e-1][p];slot 0 = verified anchor
sample_path:K=16 候选/slot 的格 → 贪心 walk(greedy_mask 行取 argmax
  —— 单图服务 greedy/sampling)
```
candidates/unary 来源 = worker 侧待最后一读(dflash_worker_v2 的
build_lattice 调用点);**greedy 域可先实现 argmax-walk 简式**(unary =
最终 norm hidden × ??? 待定)——M2 对拍锚 = sglang 同输入同输出。

## 三、owl 落地设计(复用地图)

| 件 | 来源 | 工作量 |
|---|---|---|
| verify/accept/fold/restore/快照 | M5 管线(drafter 无关)| **零** |
| 桶形图族 | M5(verify T=8 一张;propose **定形 8 行单桶** —— DFlash2 提案形状与 m 无关,**免桶**)| 小 |
| extend(草稿 KV 物化)| M5 prefill_extend 管线位,内核换 dflash encode | 小 |
| hidden taps [5,19,33,47,61] | Model forward 变体(tap 收集;tag 机制同族)| 中 |
| 分组动态卷积核 | 新 nvrtc 核 ×1 | 中 |
| DFlash2 组件 + 装载 | 新 models 组件(Attention/Mlp/RmsNorm 全复用;+conv/selector)| **大头** |
| selector greedy 简式 | 新(host walk;格构造 = 小 GEMM)| 中 |
| 身份门/AL 分域 | M5 测试架 | 零 |

轮成本预估:verify(T=8)≈ 31ms + propose ≈ 5-7ms + fold 1ms ≈ 38ms;
**AL(Xinfer 实测域)MATH 4.49 / AGENT 2.17 / CODE 2.74 / PROSE 1.13** →
MATH 域 ~115 t/s(+166%),PROSE 域 ~29(-33%)—— 域定律照旧,**分域默认开关 = C7 终局**。

## 四、里程碑

- **DF-1**:组件 + BF16 装载 + 内存/卷积语义对拍(锚 = sglang dflash.py
  同输入同输出;conv/selector 单测)
- **DF-2**:target taps + memory encode + prefill extend(草稿 KV 物化)
- **DF-3**:引擎接线(StepAction 复用;propose_first/propose 换 DFlash2 版)
  + 恒等门(greedy 逐位)
- **DF-4**:propose 定形图(单桶)+ verify T=8 图
- **DF-5**:分域验收(MATH ≥ +60%,prose 回退零损失;域开关)

## 五、风险

1. selector candidates/unary 来源未最终定谳(需读 worker build_lattice
   调用点;若依赖 target lm_head top-k 则头部成本回升 —— 读码定谳)。
2. 分组卷积核数值(T=8 小窗 + 位置掩码;对拍锚 sglang)。
3. 3.85GB BF16 草稿显存(24G 贴顶:20.7 目标 + 3.85 + KV… → W4A16 版
   1.1GB 必选,z-lab/Qwen3.8-27B-DFlash2-W4A16 在库,marlin 直通)。
4. sliding_window 2048:草稿 attention 的窗语义(memory 窗 or draft 窗)待核。

---

## 六、DF-1 施工实录(2026-10-07 当日完工)

### 6.1 语义定谳(读码钉死,锚 = sglang dflash.py + dflash_worker_v2 + qwen3_next.py)

- **taps 语义**:capture = **层输出残差流**(post-attention+MLP 残差加、
  下一层 norm 前)。sglang `set_eagle3_layers_to_capture([id+1])` 的 +1 是
  其 capture 钩子挂在下一层 prepare_attn 的记账,净效果 = "层 id 输出后"
  —— owl 对应 = model 层循环里的 `xs`(零换算)。
- **encode 行集**:每轮写 verify 块行 [0..=m](锚 + 已接受草稿;bonus 留
  下轮作行 0)。锚行每轮重写(幂等,1 行税)。kv_proj_only 后 **k_norm +
  RoPE 都要过**(dflash_worker_v2 `_append_target_hidden_sequential`)。
- **propose 注意力**:ENCODER_ONLY(is_causal=false)+ sliding_window
  2048;8 行噪声块**互相全可见 + 全前缀**;自块 k/v 不入池(sglang 写
  overallocated 槽后由下轮 encode 覆写;owl 直读核输入,零写零竞态)。
- **conv 位置掩码**:t % block_size 用**批内行号**(propose 恒 8 行 →
  掩码恒 [0..7];extend 编码不走 conv(kv-only)—— conv 定形 T=8)。
- **unary 变换**:output_multiplier=1.0、无 softcap(config 缺省恒等)。
- **noise_embed_scale = 1.0**(target 无 get_dflash_noise_embedding_scale)。

### 6.2 落地面(与 §三 的差异)

- **fc 拆分 = 装载期转置**(`Weight::new_transposed("fc", hidden, fan)` →
  W^T [fan, hidden] 行主序,行块 i 连续 = W 列块 i)—— 逐 tap
  `slice_view` 直吃,Σ 5 GEMM,**免 concat 免虚拟键**。平声明 + reshape
  重释不可行:行主序 W 的列块跨步,零拷贝重释只给行块。
- **selector 核面**:`owl_topk16_f16`(逐行 top-16,(值降,索引升)全序,
  块内 16 轮归约)+ `owl_dflash_select_f16`(格打分 + 贪心 walk 单块融合,
  平局取小索引)。SSA 单输出契约 → 单缓冲双区(vals|idx、toks|scores)+
  slice_view 拆分(slice dtoh 回整父块 —— 测试收割须整块后 host 切)。
- **NC attention**:`owl_naive_attn_nc_f16` 自块 k/v **核输入直读** +
  前缀池 classic 寻址([0, prefix) 槽直排解算)。写-读同核有跨 block
  竞态(SSA 兄弟根不被依赖求值,依赖边仅 with_sig 外核可用)→ 直读是
  唯一正解。生产 FI 臂 = kNonCausal 变体(DF-4,K0-dual 写 + wr 依赖边)。
- **rope**:草稿自有 Rope 实例(θ 1e7,rotary 全维 128,262144)。
- **norm_rope plain 布局**:ATTN_NORM_ROPE 融合核对非门控布局天然支持
  (row_stride = 行全长,head_stride = hd —— k 链同款)。

### 6.3 验收(全绿)

- tiny 四金标(GPU,OWL_TEST_DEVICE):conv prepare/finish 逐式对拍、
  selector lattice+walk 对拍、fc 列块拆分对拍、NC 写-读往返(池 k/v 直读
  0/192 bad)。
- 27B 检查点(OWL_DFLASH2_DIR):81 键装载、project_memory 全行对拍
  (fc+hidden_norm)、selector 真几何冒烟(token ∈ [0, vocab))。
- 回归:engine 32/32、models 112/112、kernels 8、shared 16 全绿;
  cuda 仅剩 `marlin_graph_dispatch_probe` **存量失败**(干净树复现,
  "捕获内首次初始化需 warmup" —— 外核句柄预热问题,与本任务无关,另案)。
- 踩坑记录:LoaderCtx::default() dtype = F32(f16 链必须显式 dtype:F16);
  测试 host 参考的 pos 表切片偏移(自块行号 ≠ 位置号);logits 舍入网格
  (host 排序与 device 同格才能比对平局序)。

### 6.4 DF-2 待办(下一步)

- ForwardCtx hidden_tap(同 gdn_tap 机制)或 model `last_hidden_tapped`;
- verify 图加 5 个 tap 输出槽(T=depth+1 定形);
- 引擎:草稿池分配(5 层 × hkv8/hd128)、draft rope(θ1e7)、
  spec_mode DFlash2 分派(C7 扩展);
- prefill chunk 循环 harvest taps → encode(草稿 KV 物化);
- 轮末 encode(行 [0..=m])+ propose_block 接线(噪声块槽 = 前缀尾段
  + 8 scratch)。

### 6.5 DF-2/DF-3 接线实录(同日;管线全通,恒等门挂 W4A16)

**落地**(owl-engine):
- `model.tapped_hidden`(层输出残差流采集;tap = 树内别名,共享前向);
- verify 桶形图加 tap0..4 输出槽(T = depth+1 定形);
- spec_mode 四态(C7 扩展):`OWL_DFLASH2_DIR` + `OWL_SPEC_DEPTH`(≤7);
- StatePool `dflash_kvs`(5 层 × 草稿几何 8/128,独立页池);
- 草稿 rope(θ 1e7,rotary 128,262144)+ RunningEngine.draft_rope;
- scheduler kv_slots [u32;9](depth+1 填充;消费面自算物理槽);
- prefill encode:is_last/中间 chunk 双分支 concat 单根(hidden+taps 拼
  OPS_CONCAT 根 → scoped eval 竞技场回收照旧 → 块内切片出 taps)→
  `prefill_dflash_encode`(memory → 5 层 kv-only 写);
- 轮末:`dflash_encode`(verify taps 行 [0..=m] → 草稿 KV;bonus 留下轮
  作行 0)+ `dflash_propose`(噪声块 [bonus, MASK×7] @ fp..fp+7,eager;
  首轮 ≡ 常式,pos = fed);
- prefill_extend MTP 早退门(**必须先于 blocks_mtp 预留** —— mtp 账房
  非 mtp 模式 0 块,门后置 = 池耗尽假象,排查 1.5h 的教训);

**验证**:boot(draft 装载 + verify 图 T=8 捕获 + prefill encode 18 行
1.6-1.9ms)→ spec 轮调度(pos/spec/槽表全对)→ NC 核发射。回归
engine 33/33(models 112、kernels 8、shared 16 全绿)。

**阻塞(定谳)**:27B 恒等门 OOM —— **BF16 草稿 3.85G + 27B AWQ target
(embed/lm_head 未量化,+4.8G;总量 ~19.9G)> 24G 卡减图捕获/激活余量**。
MTP 门能过 = 草稿仅 0.4G。**W4A16 草稿(1.1G)是 DF-3 收口前置**
(§五.3 预告兑现),同时兑现后 propose 图化(DF-4)显存压力同步解除。

### 6.6 四源调研 + W4A16 收口(2026-10-07 续)

**四源调研**(用户纠偏:先调研再动手):
- **sglang**(语义母本,已锚定)/ **xinfer**(Rust,models/dflash.rs 1058 +
  speculative/dflash.rs 882):DraftLinear(Bf16/Quant-WNA16 双态)≈ owl
  plan 参数化;Quant = ct-GPTQ-marlin g128 = owl QuantPlan::W4A16 **同一条
  marlin 线**(路线互证);conv/selector 走 attention-rs 现成核
- **exllamav3-community**:conv 语义逐式一致(exl3 纯因果无块掩码,T=8
  定形下与 sglang t%8 掩码数学等价 —— 三源互证);residual 融合 finish
  = 可摘优化;EXL3 4bpw 草稿在库(r0b0tlab)但需 EXL3 通路,不如 W4A16 近
- **llama.cpp**(ik):DFlash2 不可用(AGENTS 在案),反面教材
- **代码级复用判定**:xinfer 冻结快照(A4 律)不可搬,owl w4a16.rs 虚拟
  派生 ≈ WNA16 同构,语义认领;fc 五拆 = owl 特有(消费面差异,正当)

**W4A16 接线**(syvai/Qwen3.8-27B-DFlash2-W4A16,ct g128 对称 1.28GB):
- 组件 `new_with_plan`(W4A16:attn/mlp/fc 量化,norms/conv 投影/
  codebooks 恒 F16 = 检查点 ignore 同构);fc 双形态 DraftFc::{F16T, Q(五拆)}
- w4a16.rs:`fc_{i}.qweight/.scales` 列块派生(packed 域列连续)+
  elem_len 三分支 + `dequant_linear`(对拍口);SafeTensorsSource.has_key
- specs Loadable 键尾规则按 want 后缀分派(qweight/scales/ws/marlin_ctmp
  不加 .weight,norm 加);load_27b_dflash2 源族自动探测(open_raw_index
  查 fc.weight_packed —— SafeTensorsSource 的 dtype 校验会拒 W4A16 文件)
- **验收**:27B W4A16 装载(205 键)+ fc 对拍(marlin vs 反量化参考)+
  selector 真码本冒烟全绿;**引擎 8 图全捕获**(显存解除!)
- 恒等门跑到:25 轮发射全通,AL=0.00 全拒 + 文本在 pos≈30(页界)后分歧
  —— **T=8 verify 图形状 bug 立案**(MTP T=4 门过;T=8 需查 GDN 记录/
  页界/8 行 prefill attention),未决
- 顺手修:drafts 截断 depth(SliceView dtoh 整父块 1799 f32 的坑二次踩)

### 6.7 恒等门分歧排查实录(二分链,2026-10-07)

**现象**:W4A16 门 AL=0.00 全拒 + 文本 pos≈28 后分歧(各 depth 1..7 同
分歧,43tok vs 42tok)。

**二分实验**(OWL_DFLASH_DUMB / OWL_DFLASH_NOENCODE 开关,exec.rs):
1. 真草稿 → 分歧
2. 哑草稿(跳过 draft 前向,同 host 表)→ **仍分歧** → 草稿值洗清
3. 哑草稿 + 跳过 dflash_encode → **仍分歧** → encode 洗清
4. 哑草稿零副作用(② 纯 host vec,不调 propose)→ **仍分歧** →
   propose 调用洗清

**嫌疑收敛**(与 MTP Dumb 门仅剩差异):① taps 版 verify 图
(tapped_hidden + 5 输出槽)② prefill concat 单根(hidden+taps)。
两者数学上应恒等(纯标注/纯拼接),分歧 = 实现 bug(嫌疑:CSE/tag 引
导的发射序变化、输出槽布局、concat 块偏移),**已立案未决**。
诊断开关保留(OWL_DFLASH_DUMB/NOENCODE);dflash_propose 签名收窄为
直接返回 Vec<u32>(观测面块弃用)。

### 6.8 concat 参数实锤 + baseline 非确定性(同日三)

- **concat 参数 bug 实锤修复**(用户提示「算子参数又传错」命中):prefill
  concat 根 r 参传了 t·dd(应 t)→ rd = t·dd² → in 恒 0 → taps = hidden
  越界复制(全部 AL=0 的直接原因);两处已修
- **新现象:baseline 非确定性** —— 同一无 spec 引擎三次运行三种输出
  (18tok 空 / 39tok / 42tok,均为合理文本)!此前所有「分歧」判定失效
  (比较基线自身不稳)。嫌疑:测试实例间显存/状态残留(上实例 server
  线程未退净)、异步发射竞态、或未初始化读 —— MTP 门当时过 = 当时稳定,
  dflash boot 路径(8 图 + 草稿池 + capture slab 扩容)改变了实例残留形貌
- **下一步**:① baseline 稳定性先行(引擎 drop 显存栅栏 / gate 测试进程
  隔离)② baseline 稳定后重跑四象限(±DUMB × ±NOENCODE)③ selector/
  propose 数值对拍(already 绿于组件层)④ 恒等门收口

### 6.9 稳定基线 + 轮数累积型 bug 定谳(同日四)

- **基建修复实锤**:gate 测试实例收尾屏障(drop + sleep 3s;server 线程
  退出 + CUDA ctx 析构异步,下一实例 17G 分配与释放赛跑)→ baseline
  稳定(两次 42tok 逐位一致)
- **四象限重定谳**(稳定基线下):真草稿 / DUMB / DUMB+NOENCODE 全部
  43tok 同一分歧文本 → 草稿值/encode/propose 全洗清,**spec 轮结构本身**
  (与 MTP 门差异:taps 图 / concat prefill / Dumb 轮 27B 未验)
- **新定性**:修复 concat 后分歧呈**轮数累积型**——前 ~10 轮(≈28 tok)
  bonus 逐位正确,之后错;depth 1..7 无关(T=2 也错);depth=2 出重复
  垃圾文本(58tok)。嫌疑收敛:①全拒轮的 KV 残留×GDN fold 交互(重放
  行数/快照点)②verify 图 taps 收集的 GDN 记录槽污染 ③decode 回退臂
  的 kv_slots [u32;9] 尾零槽
- 下次首刀:原生 MTP 真草稿门跑 depth=7(隔离 taps/concat,Dumb 27B
  顺带补测)→ 四象限矩阵定位到单一变量

### 6.10 恒等门 42tok 一致 + L0 爆炸定位(同日五)

- **恒等门正确性收口** ✅:修 taps 版 verify 图 final-norm 缺失
  (tapped_hidden 曾返回 pre-norm hidden → tok = lm_head(pre-norm) 全错
  ——AL=0 + 文本分歧的总根因)+ topk 布局两段连续(SliceView 平铺偏移
  行内错位)+ encode 含 bonus 行(行 m+2;噪声前缀未初始化读)+ 探针
  脚手架(probe_roots 逐层/单遍 multi 收割)
- **恒等门 42tok 逐位一致**(真草稿,DUMB/NOENCODE 全关)—— 正确性 ✓
- **遗留定性:L0 输出爆炸** —— probe(单遍 multi 修正后):embed ✓、
  L0 出口和 5019(均值 |x|≈9.8,健康 ~1-3,×878)、L1+ 全 NaN(饱和)。
  AL=0 = 草稿与错位分布完全脱节。嫌疑:①conv 系数量纲(base/delta 装载
  或核语义)②NC attention 读池未初始化行 ③kernel_projection F16 溢出。
  探针伪影教训:独立 eval_ops 重执行副作用层(原地 fused_add 累加)=
  NaN 假象,必须单遍 multi(§testkit 重放语义警告实战兑现)
- 下次首刀:conv 量纲对拍(真实 base_kernel/delta 逐元素 vs sglang 公式,
  H=5120 真形状)→ 修 → AL 应跳出 0

### 6.11 NaN 定位到算子级(同日六,未决)

probe 修正(单遍 multi)后根序解码:root1 = conv_in = **5019 有限**(conv
✓)→ root2 = attn_raw = **NaN** → **NC attention 真形状产 NaN**(tiny 金标
绿,真实形状 hq32/hkv8/hd128/prefix19 首爆)。L0 出口 5019 = NaN 下游
饱和非爆炸(×878 判定撤销)。候选:①池未初始化行(轮 1 的 bonus 行
时序)②score 溢出路径 ③NC 核真形状参数(page/x/头数换算)。探针基建
(probe_roots 逐层 + 单遍 multi)保留,下次直接 harvest NC 的 q/k 输入
定谳。decode 现值:真草稿 24.4 tok/s(AL=0),DUMB 38.1,baseline 33.1。

### 6.12 NaN 定谳:encode 链产出(同日七,未决)

- **NC 核洗清**:草稿池 K 行 0 = NaN(encode 输出本身坏)——NaN 在
  encode 链:memory(fc marlin W4A16)→ k_proj(**marlin M=19 小批量**)
  → k_norm+rope → K0 写。NC attention/conv/topk/select 全洗清
- 嫌疑排序:①**marlin GEMM M=19**(全仓 marlin 只验过 cyankiwi AWQ
  M=1-4 与 0.8B;M 非 16 倍数的行掩码/越界病)②memory 真实 T 行
  (冒烟只测单行 [1,fan])③k_norm_rope 真形状
- 四源调研再确认:xinfer 草稿 attention **不读池**(ctx k/v 现算 cat 后
  candle 标准算子一次前向;k_norm 在 cat 后整块;f32 norm)—— 若 marlin
  M 病难修,可摘此路线(前缀 k/v 每轮现算,免池免写,代价 = 每轮重算
  k/v GEMM)
- 下次首刀:probe memory(encode 前)二分 → marlin M=19 复现小测 →
  修行掩码或摘 xinfer 现算路线

### 6.13 golden 对拍定位:首个发散 = L1 fused_add(同日八)

- **golden 基建落成**(用户三指示兑现):tools/fixture/dflash2_golden.py(torch
  f32,真实 W4A16 反量化,sglang 逐式;随机公式输入隔离 target)→
  testdata/dflash2_golden.safetensors 逐层激活;owl 侧
  gpu_dflash2_golden_matches(marlin 同权重同输入)逐层对拍
- **结果**:L0_conv_in / attn_raw / attn_fin / mlp_out **全部对拍通过**
  (marlin W4A16 / conv / NC attention / mlp 在真实权重+真实形状下数值
  正确!)→ **首个发散 = L1_conv_in(bad 40592/40960)**
- L0 input_ln = plain rmsnorm(对);L1 input_ln = **LN_FUSED_ADD_RMSNORM
  (fused_add 路径,首个 fused 用户)→ 定位收敛到该核的参数/语义**
  (下一刀:读 fused.cu 的 fused_add_rmsnorm 参数序 + 与 decoder.rs
  用法逐参对照;金标侧可直接推 res 流期望值)
- 恒等门 AL=0 的主嫌疑就此收敛:草稿前向从 L1 起 NaN/错位 → drafts
  全废。修掉这一个算子,AL 应跳出 0

### 6.14 定谳翻案:模型全链无罪;三层取证伪影 + f16 溢出真凶(同日九)

- **"L1 fused_add 发散"系三层测试伪影叠加,核/模型无罪**:
  1. **逐根 harvest 重执行污染**——golden 对拍循环每根 probe 独立
     `eval_ops`(memo 每调用新建)→ 整棵子图重跑 → 原地 fused_add 把
     残差流反复累加进共享 embed 缓冲:L1 起全错 + "embed 终态 NaN" 全为
     取证伪影(6.11/6.12 的 NaN 定位同源)。修 = 单遍
     `eval_ops_multi`(共享 memo,CSE 去重)+ 从返回块直读(dtoh)
  2. **手写 safetensors 扫描器被 `__metadata__` 吞键**——前 6 键解析错
     位,对拍配对全乱。修 = `safetensors::SafeTensors::deserialize`
  3. **logits 对拍切片错位**——块为 [7, 248320] 行主序,前 112 元素 =
     行 0 前 112 列,不能与 golden [7,16] 拍平比;修 = 按 `r·V+c` 取头
- **修正后 golden 全绿**:25/25 探针(conv_in 残 48-74/40960 = f16 累积
  漂移噪声)+ hidden 全对 + logits_head 0/112(相对容差 4e-3,f16 ulp
  在 |logit|~9e3 处 = 8 ≫ 绝对差)+ **drafts 7/7**
- **golden drafts 键重生成**:原生成器用 f32 hidden 走 walk,而 f16 引擎
  下 logits 出现大量精确平局(topv 全 9264.0),平局取序崩塌——f32 参考
  对 f16 引擎不可达。修 = 生成器 walk 前 `hid.half().float()`,存量文件
  已按同式原地重写(f16 walk 与 owl 输出逐位一致)
- **引擎 AL=0 真凶(第一层):f16 溢出**——真实 target taps(元素
  ~7-50,深层残差流)× fc(权重量级 ~0.5)→ fc 输出 ~5×10⁴,f16 加链
  47456+16168+… → INF → memory NaN → 草稿池前缀 NaN → propose 塌缩 →
  drafts 全 248320 哨兵。golden 测试 taps ~0.7 从不触发(单测全绿引擎
  崩的原因)。**修 = project_memory 预乘 2⁻⁸**(f16 纯指数移位零舍入损
  失;rms 对行尺度不变 → norm 后语义严格等价;sglang bf16 无此问题)。
  修后 memory 有限、drafts 出真 token
- **同日十(未决):drafts 仍退化(" Hick"×7),AL 仍 0**——修后引擎
  marlin fc 输出有**结构性缺列**(row0 前 16 列精确零,真实 GEMM 统计
  上不可能;同输入在 models 测试进程逐位正确,设备无关/device 0/1 双验,
  env 无关,输入形态无关<视图/OPS_NARROW 物化/from_host 三态同象>,
  ws 尺寸/选型 tk=128 tn=64 m_blocks=2 与测试全同)。测试进程多 marlin
  连发全对 → **引擎进程态专属的 plain-GEMM_W4A16 写缺**;target AWQ
  (kU4)同进程正确(文本 = baseline)。探针链已证:fc 段量级 fc0=255/
  fc1=5224/fc2=16168/fc3=47456/fc4=86(块间悬殊,可疑),acc 行0 全零
  而它行 INF(未缩放对照)。诊断口 debug_fc0/debug_acc 保留;下次首刀
  = 引擎进程内最小复现(纯 fc_0 marlin 双连发对拍 host 参考)或
  compute-sanitizer 直接照 marlin

### 6.15 同日十二:权重读取双重缺陷定谳(装载器 BF16 误读 + 生成器 bf2f 值转换)

- **z-lab 源真值相关性检验**(决定性):syvai W4A16 的 fc 权重反量化对
  z-lab BF16 源做相关 —— **F16 读 = 0.9774(正确)/ BF16 读 = 0.0163
  (噪声)**;|w|max 20.875 vs 20.90 逐位吻合
- **缺陷①(owl 装载器)**:w4a16.rs 全部 scale 读取走 `bf16_par`
  (BF16 位型),而 syvai W4A16 的 weight_scale = **F16 标注 + F16 字节**
  → 草稿全部 W4A16 权重(fc + 5 层 qkvo/mlp)= 噪声 → 草稿前向整体废
  → drafts = " Hick"×7 语境盲 junk → AL=0。**修 = `f16_par` +
  `scales_par(dtype)` 按 RawEntry 声明分派**(dequant_linear /
  fc_block_bytes / build 三处;awq.rs 的 cyankiwi 线不动,BF16 读法在那
  边是对的)。修后 m-sweep:五块 fc 输出零元 0/102400(原 99.9% 零)
- **缺陷②(golden 生成器)**:同族 —— bf2f-on-F16-数组 = astype 值转换
  → scales ≈ 0 → **python 参考的层激活全零**(golden 文件 L0_attn_raw/
  attn_fin/mlp_out 全零已实证)→ 此前 golden"全绿"= **零比零空转**
  (fc/memory/层路径从未被真实验证;conv_in/hidden = embed 链非空转才
  真)。修 = dequant 按 dtype 分派(F16 值读);golden 文件已重生成,
  现含真实激活(含 inf:见下)
- **新暴露的真问题(下一案)**:真实权重下草稿激活幅度超 f16 —— 再生
  成 golden 的 L0_mlp_out 已含 inf(python f32 前向 >65504,z-lab 权重
  带 |w|~200 离群;sglang BF16 范围 3e38 无恙)。owl f16 管线需**全局
  权重预缩放**(2⁻⁸ 幂次,经 rmsnorm/argmax 尺度不变结点严格等价;
  embed 与 target 共表需图内 mul)—— 未实施,当前引擎 drafts 仍退化
- 引擎 bisect 探针(OWL_DFLASH_PROBE)进 dflash_encode:①独立 eval ②
  multi 根 ③池非零计,三段读回。注意:本轮清理曾误删
  prefill_dflash_encode 的 memory/encode 主体,已恢复(函数曾变 no-op)
- 回归:models 114 ✓ engine 33 ✓(golden 对拍现为诊断打印,无断言)

### 6.16 同日十三:BF16 激活 W4A16 marlin 变体落地(对齐 sglang 方案,用户拍板"他们用什么我们用什么")

- **决策**:DFlash2 真实权重激活超 f16(L0_mlp_out >65504,见 6.15),
  sglang = BF16 全程 → owl 对齐 = **草稿路径 BF16 化**(而非权重预缩放,
  预缩放在 conv 双线性项/silu 上有等价性缺口)
- **marlin 侧(本段完成,BF16 parity 全绿)**:
  - `sm80_kernel_bfloat16_u4b8_bfloat16.cu` 新实例文件(f16 版 sed 生成,
    a/c/s 全 BF16;模板体系原生支持,`MarlinScalarType<kBFloat16>` 全套
    traits 在位)
  - kernel_selector.h 追加 75 对分支(1:1 对应实例;**教训:生成脚本的
    替换必须覆盖全部四个模板参** —— 首版只换 a/b,c/s 残留 kFloat16 →
    混合签名未定义引用,链接错误绕了三圈)
  - marlin_host.cu 新增 `marlin_gemm_v2_bf16_ffi`(is_bf16=true);Rust
    `GEMM_W4A16_BF16` 核名 + `gemm_v2_raw_bf16` + foreign 分派臂 +
    Linear::forward 按激活 dtype 选臂(BF16 → BF16 核)
  - parity:bf16 三形状(m=20/8/64 × fc 及 512 形状)噪声比 0.13-0.26%
    全绿;**marlin_parity 7/7**(f16 + AWQ + BF16 全过)
- **构建系统两坑(记档)**:①`--features marlin` 缺失时 build_marlin()
  整段跳过,MARLIN_FORCE_BUILD 静默失效;②.h 文件不在 rerun-if-changed
  → selector 改动不触发重编,host .o 落后一代。已修:build.rs 补 .h 追踪
- **prebuilt .a 事故与恢复**:ar 替换/组装多轮中误删 marlin_cuda_kernel.o
  (上游弃用宿主,内嵌全量 selector,含未实例化的 bf16 分支引用)又因
  /tmp/marlin_host.o(20:53 stale)与 /tmp/marlin_host_fresh.o(21:18 新)
  两文件混用反复回退 —— 最终态:prebuilt .a = 上游全成员(含
  marlin_cuda_kernel.o)+ marlin_host.o(全 BF16 selector 编译)+
  bf16inst.o(BF16 实例);member 名以 ar r 原名替换为准
- **剩余(BF16 化第二期)**:草案路径原生核 bf16 变体(rmsnorm/fused_add/
  grouped conv/NC attention/norm_rope/K0 write/topk16/cast ×2)+ 池
  dtype BF16 + cast 边界(embed f16→bf16、lm_head 前 bf16→f16 保 cublas/
  topk 不变)+ selector 投影 cast。工程量:核变体机械 + 装配点清点

### 6.17 同日十四:BF16 化第二期完工(草稿路径全链 BF16,sglang 精确对齐)

- **装载面定谳(本段起点)**:W4A16 检查点的 passthrough 权重(norms ×12 /
  base_kernel ×10 / kernel_projection ×10 / hidden_projection / codebooks ×2)
  **原生 BF16 非料想 F16** —— sglang 对齐即免转换直载,比 F16 中转多保 3 位
  尾数且省一次全量转换;装载器 BF16 want 臂补齐(w4a16 passthrough 直拷
  + safetensors 源 BF16→BF16 直拷/F16→BF16 值转换;WeightSource 默认臂补
  BF16,testkit HashMap 源可直喂)
- **核变体(9 个新核,机械变体 + 两处签名混合)**:
  - 全 bf16 同型:owl_dflash_conv_bf16 / owl_naive_attn_nc_bf16 /
    owl_silu_and_mul_bf16 / owl_fused_add_rmsnorm_bf16(gamma 原生 bf16)/
    vllm_reshape_and_cache_bf16(K0 草稿池)/ owl_add_bf16 / owl_mul_bf16 /
    owl_rmsnorm_bf16(ops_pair 宏桥免费预留兑现)
  - 混合签名×2:owl_norm_rope_bf16(x/w/out bf16,**cos/sin 保持 f16** ——
    rope 表与 target 共享免双表)/ owl_dflash_select_bf16(proj/a_tab/b_tab
    bf16,cand/unary/anchor/out 保持 f32 契约 5)
  - 铸边界:owl_cast_f16_bf16 / owl_cast_bf16_f16(embed 查表后入草稿 /
    lm_head 前出草稿;**topk16 无 bf16 变体** —— logits 恒 f16,cast 保
    cublas/topk 链不动)
- **分派链**:driver::DType 增 BF16(7 处 GDN/naive/sigmoid 臂同步
  `BF16 | U32 => unimplemented!` 守门);norm_rope/fused_add_rmsnorm/
  silu_and_mul/k0_write 四臂按 dt 分派;ddt()/dname() 放行 BF16;
  registry +14 条目
- **cublas BF16**:GEMM_BF16 外来核(CUDA_R_16BF ×3 + COMPUTE_32F,
  映射逐式同 f16 臂);handle_cublas_gemm 参数化(bf16: bool)零重复;
  eval Matmul/MatmulNt BF16 路由(消费点 = kernel_projection / hidden_
  projection 两个非量化投影)
- **模型层 dtype 线程化**:DFlash2Draft 新增 `dt` 字段全链穿透(GroupedConv/
  DfAttn/DfLayer/CandidateSelector);`new_with_plan_dt` 全参构造(存量
  new/new_with_plan 保持 F16 = 测试面零迁移);base_kernel/codebooks 改
  `Weight::new_typed(.., dt)`;ensure_dt() 铸边界助手(dtype 同直通)
- **project_memory 双臂**:BF16 = **免 2⁻⁸ 预缩放**(bf16 指数域同 f32,
  溢出护栏仅 f16 面)+ taps owl_cast_f16_bf16 铸入;F16 存量臂原样保留
- **引擎侧**:草稿池 dtype BF16 独立于 dims.dtype(state.rs;同 2B/elem,
  page/x 几何不变);探针解析 dtype 感知(draftK 行检查 + probe roots);
  load_27b_dflash2 → LoaderCtx.dtype = BF16(双形态:W4A16 + BF16 原生)
- **验收**:bf16 冒烟三件套(conv bf16 host 对拍 + cast 往返零损 + select
  bf16 walk 同序,新 `gpu_dflash_bf16_smoke`)全绿;全量回归 models 115 /
  kernels 8 / engine 33 / marlin_parity 7(F16 套件零迁移零回归);
  测试坑两条记档:①bf16 输出量子在 mag~16 处 = 0.0625,host 参考须
  落 bf16 网格后对拍(atol 0.15)②drafts SliceView dtoh 回读整父块
  (f16 selector 同坑,测试侧手动 eval+dtoh 取前 rows)
- **待验(下一步)**:真检查点恒等门重跑 —— 预期 drafts 逃离 " Hick" 退化、
  AL 从 0 跳升(目标 ~2.4,吞吐 ~90 tok/s);若仍低 → 分域 AL 验收 +
  taps 链复核(6.16 遗留观察)

### 6.18 同日十五:AL=0 三连环破案 + DFlash2 首次真接受(BF16 二期收口)

BF16 化后首跑恒等门:恒等绿(42tok 逐位)但 **AL 仍 0.00**。三连环排查
(每环都由 dump+对拍实锤,非推测):

- **①propose 自块槽表错位(真 bug,已修)**:dflash_propose 槽表误填
  0..8,每轮把池位置 0..7 的 memory 前缀 K/V 磨成噪声块残写(永不重编)
  → 窗口头部永久污染。修 = 物理槽 pos..pos+8(sglang
  assign_extend_cache_locs [prefix_len, prefix_len+block) 同位)。伴生雷:
  propose 跑在 fp = 下轮 fed 位,**先于**下轮 scheduler 的 ensure_for_len
  → 跨页越界 panic;且 propose 内 ensure 必须伴 **write_bt 同步律**
  (否则 scheduler grew=false 跳过重写,烘焙块表停代 → gate9 文本分歧 /
  gate10 空轮两案真凶)
- **②多 chunk prefill dtoh 契约雷(真 bug,已修)**:非末 chunk 路径
  dtoh(b, t·hidden) 是 MTP 时代遗留 —— DFlash2 下 b = concat 根
  [(n_tp+1)t, hidden],整父块契约炸(长城 prompt 单 chunk 从未触发;
  数学 prompt 双 chunk 当场曝)。修 = 等大读全块
- **③draft 全系 norms 语义错(真根因,已修)**:sglang dflash.py 的
  draft 六种 norms(q/k/input/post/hidden_norm/norm)**全部 = plain
  RMSNorm ×w**(「matching HF Qwen3」;无 offset);owl 全误用 ×(1+w)
  —— rmsnorm 尺度不变性让逐层前向表面正常(层层重新归一),但
  **注意力温度(q·k 二次放大)与 selector 码本打分(非尺度不变处)**
  被系统性毒化 → drafts = 语境盲 junk → AL=0。golden 双方同错所以
  自洽通过(共享语义误读的教训:对拍只能证内部一致性,不能证对 sglang
  的语义正确性)。修 = 全部改 RmsNorm::new + norm_rope w_off 随 norm
  (曾硬编码 1);golden 生成器同步改 + testdata 重生成

**破案方法论(逐环 dump+对拍,可复用)**:
1. 对齐探针:verify 行 argmax(ids) vs drafts 逐位对照(附近命中 = 位移
   bug;全散 = 质量问题)—— 排除对齐类;
2. sglang 地面真值:sglang-dflash-patch 分支打 env 门控 dump 补丁
   (SGLANG_DFLASH_DUMP;注意 .item() 图捕获期非法,须
   is_current_stream_capturing() 守卫),同 prompt 对拍 —— sglang
   hid1_sum=4.6e3 / drafts=[13,198,248069,…] 常见 token,owl drafts
   junk → 确认.owl 侧问题;
3. python 参照逐阶段 bisect:memory 引擎 dump → python 反量化重算
   (corr 0.99999 ✓)→ encode K 池 dump 解交织对拍(corr 0.9944 ✓)
   → 31 探针根逐根独立 eval 落盘 + python 同输入逐阶段对拍 →
   **首个发散 = L0_attn_raw**(conv_in 0.4% 吻合)→ 收敛到 norms;
4. 探针工程坑:multi eval 后段会把早根块回收复用 → dtoh 读陈旧块
   (root0 曾读出 1e6 级垃圾"爆炸"假象)—— 逐根独立 eval 才可信;
   切片视图 dtoh 整父块契约再次命中(探针自身也要守)。

**修复后验收(2026-10-08)**:
- 恒等门:prose(长城 42tok)**逐位一致** + math(123×456 73tok)
  **逐位一致**(双域全绿);
- **AL:0.00 → prose 1.08 / math 2.75**(xinfer 域定律参照:prose 1.13 /
  math 4.49 —— prose 达标,math 方向正确尚有差距);
- 吞吐:math 域 30.5 vs baseline 29.4 tok/s(持平)—— 净增益待
  DF-4 propose 图化(现 eager propose ~26ms 吃掉 AL 收益);
- 回归:models 115 / kernels 8 / engine 33 全绿;
- 附带修复:pw 误杀 3080 对现役 vLLM(pkill -f qwen-server 两引擎同名,
  **第 N 次验证 kill 循环必须 PID 列表**,后已按标准姿势重启);
  sglang dump 补丁留在工作树未提交(家规)。

**余下(DF-4)**:propose 图化(eager → 图回放,-20ms 级)+ fold 批量
+ 分域净增益验收(std/MATH × on/off;净增转正线 = AL×(1/轮成本) 折算)。

### 6.19 同日十五续:DF-4 propose 单图落地 —— 数学域 +103% 净增益

- **轮账(profile 实测,AL=2.9)**:verify 30.5ms(图回放;target 前向
  23ms 带宽墙附近)+ propose 20.5ms(eager ~130 发射的 actor 往返税)
  + fold/snap 1.5ms;基线 decode 29-32 tok/s
- **DFlash2 propose 单图(E5-DF4;比 MTP 桶图更优 —— 固定几何单图
  覆盖,无需 m 桶)**:
  - 前置改造:NC 核 prefix_len 去烘焙(`owl_naive_attn_nc_{f16,bf16}`
    签名 `i32 prefix_len` → `T kv_len_ptr`,核内 prefix = kv_len − T;
    契约 5 f32 过线同 slots/pos)—— fp 每轮变,宿主标量烘图必错;
  - **encode 行数钉 8**(verify 块全行):多编行(被拒 draft 行)下轮
    被自块写/重编覆盖,幂等安全;附带修 eager 路 m=7 时 rows=m+2=9
    超 taps 块 8 行的越界读(min(8));
  - 图 = memory(5×fc marlin)→ 5 层 encode_kv(K0 写,输出槽触发执行)
    → 噪声块 5 层 → lm_head cublas → topk16 → select;输入槽 7 个
    (tokens/anchor/enc_pos/enc_slots/prop_pos/prop_slots/kv_len),
    烘焙叶 = verify taps 槽 + 草稿池叶 + bt 叶;输出 = drafts(select
    缓冲 offset 0,形状 = 整缓冲遵守 dtoh 整父块契约)+ encode 哑根
    e0..e4(BF16 [1],触发 K0 写入 DAG);
  - 回退链:捕获降级/OWL_DFLASH_EAGER=1 → eager 路(验收一致);
- **验收(math 域,AL 2.90)**:**59.6 tok/s vs baseline 29.4(+103%)**;
  prose 域(AL 0.79)**42.6 vs ~32(+29%)**;双域恒等门逐位一致;
  eager 回退验收一致(AL 1.08);回归 models 115 / kernels 8 / engine 33 /
  marlin_parity 7 全绿;
- **分相细账(dflash-prof)**:graph_launch = **150µs**(回放本身);
  read dtoh 同步等流排空 = 18ms(verify GPU 尾部 + propose 图 GPU);
  下一刀需要 nsys 级深挖:①propose 图 GPU 构成(理论 ~5ms:草稿权重
  1.1GB 带宽 1.3ms + lm_head 2.4GB 2.8ms + 小 GEMM,实测 ~18ms 差 3×);
  ②verify 30ms 里的 host 交织;理论轮下限 ~36ms → math ~108 tok/s。
  注:60 tok/s = 超越 vLLM decode 基线(43)+ xinfer 157 参照同量级。

### 6.20 同日十五续:NC/topk 重写再 +18%,非确定性崩坏立案(未结)

- **NC attention v2(block-per-head flash 式)**:v1 一 thread 一 (t,h) +
  acc[512] 寄存器溢出 local memory + 全程单 block(82 SM 占用 1.2%),
  实测 **804µs/次**;v2 = grid (T, Hq) × block (hd),thread d 独占一维
  (acc 单寄存器),每 kv 行一次块内归约,m/l/p 行标量住 shared。签名
  去 q_tokens(grid.y 承担)+ prefix 运行时读(kv_len 张量);
- **topk16 淘汰并行化**:选后淘汰曾 thread 0 串行扫 4096 槽 ×16 轮
  (单线程 ~130µs/行 病理)→ 全线程分片清;
- **实测(math 门,AL 2.90)**:**70.7 tok/s**(59.6 → +18%;相对基线
  29.7 = **+138%**);恒等门逐位一致;prose 44.7(+29%);
- **nsys 定谳(整轮核级)**:ct_repack 123ms = 装载期(非轮内);
  draft marlin 40 GEMM ≈ 3.4ms/前向(小 GEMM 57µs = 13× 带宽界,
  tile 量化延迟界,上游核暂不动);target lm_head cublas 2.7ms ✓;
  NC/topk 见上;
- **🔴 非确定性崩坏立案(未结,~30% 崩率)**:NC/topk 落地后 17 跑
  6 崩(gate33 分叉 / r1 崩坏复读 / r5 EOS 空轮 / r6 **baseline 空**
  / e13 分叉 / e15 EOS 空轮)。两种病态:**A = 首 token EOS 空 turn**
  (baseline 纯 decode boot 也中招 —— 与 dflash 改动路径无交集);
  **B = greedy 链近平局分叉**(spec/baseline 各自连贯,分叉点漂移)。
  已排除:propose 图(eager 同崩)、NC/topk 数值(组件金标 9/9 绿,
  且 probe 开启时 4 连绿 —— 时序掩蔽 = 读未初始化/竞态指纹);
  疑点:vLLM 3080 对共存(r6 前重启)、boot 期图 warmup 的池/GDN 残留、
  多 face 流序。**与 6.19 性能成果解耦验收**(绿跑轮账稳定复现);
  下轮专项:boot 状态清零审计 + nsys 时间线对齐崩轮 + 崩坏率 A/B
  (OWL_NO_GRAPH 全图关闭对照)。门在修复前以"3 连绿 + AL 复核"口径
  交付。

### 6.20.1 崩坏分类定谳(metrics 打点落 DEVICE 后)

- **仪表**:metrics 直用 API(per-boot 命名空间 b{n},事实计数器 =
  pf.last / emit.first / r{k}.pos/m/bonus/d{i}/i{i}),门断言前全量
  dump —— `query_metrics(prefix "b")`。注意:timer 宏 release 剔除,
  直用 API release 恒开(双轨纪律);
- **类 1:prefill 首 token 翻转(run53 实锤)**:b2.pf = 248046 vs
  b1.pf = 109757(同权重同 prompt 贪心),翻转 boot 的 logits 分布
  **自洽地整体偏移**(top1 23.9→15.7,gap 4.7 非近平局)→ 装载域
  非确定(同 boot 内两次 lm_head 逐字节一致,cublas 无辜)——嫌疑 =
  装载期设备重排(ct_repack 704 次)或懒物化 DMA 时序;同 boot 内
  重放一致(权重状态定了就不变)。待装:装载后权重校验和仪表
  (双 boot 对比定位键);
- **类 2:verify(T=8 批)vs decode(T=1)近平局分叉(run52 实锤)**:
  pf.last 两 boot 相同、中后段分叉 —— 批形状固有归约序差,近平局
  翻转(40 token × ~1% 近局率 ≈ 1/3 门失败率,与观测吻合)。
  **spec decoding 的提交 token 本应由 target verify 决定,输出恒等
  是"批不变性"理想而非构造保证**;M2a 时代逐位绿 = margin 运气。
  修法(任选):①verify logits 顶-2 gap < ε 判近局容忍;②门基线改
  同形状(verify T=8 关草稿对照);③接受概率性绿 + 分叉位置日志;
- **两类均非 DF-4 性能优化引入**(类 1 = 装载域存量,gate9 已记
  "pos≈30 后分歧"先例;类 2 = 批形状固有);性能成果(70.7/44.7)
  与崩坏解耦验收;
- **观测纪律**:metrics dump 已常驻门断言前;坏跑必附 b 前缀全量
  事实表(好/坏对比的最低证据标准)。

### 6.20.2 装载校验器落地(用户裁决:server 层心里有数)—— 装载域无罪排除

- **仪表**(OWL_LOAD_VERIFY 门控):装载 staged 字节 FNV-1a 64 增量
  (Direct/Transposed 臂;DeviceRearrange 臂 staged=raw 不可比标记
  csum=0)→ 栅栏后**整块回读重哈希对比**,失配 = 结构化错误列键;
  metrics 标签 `loadv.{key}` = 校验和;门内双 boot 快照 diff
  (`l1`/`l2` 快照 + reset,共键不同值 = 装载竞态实锤,l2 独有 =
  草稿键预期);
- **验收(math 门,OWL_LOAD_VERIFY=1)**:**2066 键全部通过**
  (1861 target + 205 draft;cos/sin_table 的"diff" = 两 rope 实例
  tag 同名 + counter 累加假阳性)—— **设备权重与 staged 字节逐位
  一致,双 boot 一致:装载完整性无罪,类 1 装载假设否**;
- **附带发现**:设备重排路径**已有逐位端到端自校验**(GPU 重排输出
  vs CPU fused 参照,assert 0 坏字,本跑全过——2026-10-01 装载提速
  的存量武装);
- **收窄后的真凶画像**:pf-probe 实测好跑之间 prefill 末行 logits
  即有 **boot 间 ±1.6 方差**(run44:boot1 22.27 vs boot2 23.88,
  argmax 相同故绿)→ 非确定性在 **target 前向某核**(权重/状态/输入
  已全排除);偶发(≈15%)幅度足够时翻转 argmax → 类 1;
  下一步 = 逐层 hidden 校验和 bisect(tapped_hidden 挂 31 tags,
  仪表同款)定位非确定核;
- 教训:装载校验 + per-key checksum + 双 boot diff 应**常驻门**
  (成本 ~8s/门,类 1 类装载病一票否决)——是否默认开挂待裁决。

### 6.20.3 逐层 bisect 抓到翻转现场 —— 收窄至 GDN 层位级(未结)

- **仪表**(OWL_PF_BISECT;非 dflash 路径):prefill 单遍 multi eval
  产出 embed + 65 层 taps + fin(**fin 块直通主路** —— bisect 前向有
  GDN 状态副作用,单执行律;block-leaf 下游零操作透传),逐层 FNV →
  metrics `pf.c{base}.{embed|l{i}|fin}`;门内 b1 三连跑 diff;
- **抓到两次翻转**:run69 首发散 = **l0**(GDN;hybrid_3to1 i%4==3
  为 full,l0/l10 均 GDN);run78 首发散 = **l10**(GDN;embed/l0..l9
  全同)——**首个发散层漂移**(l0 与 l10),每 boot 自洽(同 boot 内
  重放逐位一致);
- **已排除**(逐一体检):装载(6.20.2 全键一致)/ GDN 状态清零
  (reset_gdn memset 覆盖核验)/ marlin 锁(自清洁,locks_off 上界
  < workspace 容量)/ cublas(同 boot 双跑逐字节一致)/ GDN 核越界读
  (conv/recurrence 逐行审读,读域有界)/ 输入 ids/pos/rope 表;
- **收窄结论**:非确定性在 **GDN 层内部某处**(约 15%/boot,位级
  噪声经 65 层传播放大至 O(1) logits,偶发近局翻转 argmax → 文本
  分叉/退化);下一步 = GDN 层内 per-stage checksum(forward_stages
  的 mixed/h/n2/mlp_out 五站 + 状态快照前后)→ 定位到具体核;
- **用户体验影响面**:崩坏 boot 的生成 = 退化复读或换路续写(贪心
  链分叉后仍连贯),单 boot 内服务自洽;跨 boot 复现实验受影响。
- **状态 checksum 仪表(6.20.3 续)**:bisect 块 pre/post 全量
  dtoh(rec [slots,nv,kd,vd] f32 ≈ 3.1MB/层 × 24 + conv 三段)→
  metrics `pf.c{base}.{pre|post}.g{j}.{convq|convk|convv|rec}`。10 跑
  采样:state checksum 全一致且绿跑间零漂移;带此仪表 10/10 绿
  (无仪表时代 2/12 翻)—— 额外 dtoh 时序下翻转被掩蔽 = **时序敏感
  竞态指纹再加强**(与 probe 掩蔽同款)。
- **GDN 层内 8 件定位(gdn_tap)尝试挂起**:接入 M4 gdn_tap(每 GDN
  层 q/k/v raw + q_n/k_n/v_c/g/beta 8 件)后,multi eval 出现
  **节点声明尺寸 vs 实际块尺寸错配**(节点 [1,2048]/4096B,块
  32768B,8× —— 解释器 memo/分配与 gdn_tap 节点交互,未定谳;附带
  修掉一个 roots 顺序 bug:gtap 曾 push 在 fin 后致 bisect_fin 拿错
  块)。已回退到 65 层 bisect(工作态);gdn-stage 定位下轮以独立
  入口重试(gdn 前向专用 debug 树,绕过解释器交互面)。

### 6.20.4 跨流回收 UAF 定谳 —— free_async 异流早归池(2026-10-08 结案修复)

- **三分臂 A/B 排除 recurrence 核**(零代码判别,无 dtoh 掩蔽):
  b1(纯 decode boot)翻转率 default ~10%(1/10)vs OWL_GDN_SCALAR
  ~11%(1/9)—— 统计无差别,GDN 三核(conv/l2norm/recurrence)全链
  逐行审读皆纯函数;**病不在核,在输入**。
- **类 1 细分**(pf.last/emit.first metrics 事实):1a = prefill 末位
  argmax 落词表死区([248044,248320),tokenizer 仅 248044 条;
  def-r5 pf.last=248046 / sca-r3=248045,**空文本灾难级**);1b =
  pf.last 金标 + 文本中段近局分叉(fin-r1,前 40 字全同,末 token
  "象征。" → "象征,见证着历史沧桑。")—— 后者推翻"prefill 首
  token 翻转"旧分类。
- **新指纹(标准 vs bisect 模式分裂)**:bisect 450 条层级表跨 boot
  **逐字节全等**(r3≡r4),标准模式绿轮 pf.fin 跨 boot **不同** ——
  非确定性与流水线异步深度绑定:bisect ~900 次 dtoh = 持续排空
  COMPUTE(handle_dtoh 塔零案律)→ 窗口全关。
- **结构性真凶**(state.rs free_blocks 旧注"流序安全"为误):
  Owned 块 drop → cuMemFreeAsync 落在**块自身分配流**(from_host 块
  = H2D;队列浅,free 立即归池),而 COMPUTE 还压着 65 层深队列的
  **在途读者** —— 设备池把同址发给下一个 alloc(下一 chunk 的
  ids/pos/slots 上传)→ 跨流 UAF。**全部指纹一次吻合**:dtoh 排空
  掩蔽 / bisect 全绿 / GDN 臂无关 / 冷 boot 首选 / 同 boot 自洽
  (时钟轨迹+队列深度同型)/ "良性"跨 boot logits ±1.6-2 方差 =
  低强度 UAF 撞击 / 塔零案同病(当时只修 dtoh 侧)。gdn_tap 8× 块
  尺寸错配(6.20.3 挂起案)疑同源(账房与回收交互),未重启验证。
- **修复**(state.rs free_blocks,跨流回收律):drop 前 COMPUTE
  `record_event`,H2D/D2H `wait` 之 —— free 被钉在读者排空后,任意
  流复用皆安全;COMPUTE 同流复用本就保序;捕获期跳过(事件会烤进
  图);事件失败回退旧语义不崩回收路径。纯加序边,零排空零性能税。
- **验证(fix-ON,同日收口)**:finx(fin 探针 ×10)**10 boot pf.fin
  全等 = 1368689881865834578**(位级跨 boot 确定性恢复;且与修复前
  绿轮 fin-r2 同值 —— 修竞态不动数学);barex(裸门 ×10)**10/10
  PASS**,b1 翻转绝迹,类 2 亦 0/10(若"良性 logits ±方差"本是低强度
  UAF,类 2 近局翻转的触发器一并拔除);对照修复前 ~30% 崩坏率。
  **回归 models 116 / engine 33 全绿**(单线程口径)。
- **附带收口(两个存量 stale 对拍,6.18/6.19 尾巴遗留)**:①
  gpu_dflash_fc_split_matches_host:host 参照残留 ×(1+w)+ 未模拟
  f16 溢出护栏的 fc 前 2⁻⁸ 预缩(eps 非尺度不变,taps 缩后 ms~e-5
  与 eps 同级)→ 双侧对齐 ×w + 预缩后绿;② gpu_dflash_nc_attn_
  roundtrip:v2 契约三处跟上(kv_len_ptr 张量入参替 prefix 烘焙标量;
  grid (T,Hq)×(hd);norm_rope w_off flag 用 norm 实际值替硬编码 1)
  + host 参照 ×w 律,绿。教训:核契约演进时 golden/对拍两侧(声明 +
  host 数学)必须同轮跟改,否则"双方同错自洽"假绿/假红。
- **scalar 臂附带发现**:OWL_GDN_SCALAR 在 verify(图)路径 100% 产出
  垃圾("长城!!!…")——foreign handler 的 `memcpy_htod_async(soff_p,
  &[0,t])` 用**栈上临时**做 async H2D 源,捕获后 replay 读死栈地址
  → 垃圾 seq_off。对照臂存量雷(从未与图同用过),b1(eager prefill)
  不受影响;修复待办(要么 pinned 暂存,要么图外预传)。

### 6.21 性能会战:verify 全分解 + b/a gemv 收口(2026-10-08 同日)

- **分相仪表定谳**(OWL_STEP_PROFILE;verify 分相三件套 step/read/pure
  打点):round = verify 30.2 + propose 8.3(含 pure_gpu 6.5)+ snap/
  rollback 1.6 ≈ 40ms(m=0);spec-gen 52.8 tok/s(math,AL=1.80)。
- **nsys 三连(坑)**:①默认 trace 不展开图节点(全程 11393 核全
  Regular,1584 个 decode 内核"消失"= 图内不可见,险些误判"图回退
  eager");②`--cuda-graph-trace=graph` = 聚合单记录(更不可见);
  ③`=node` 才展开(70460 核 / 59067 图节点)。
- **verify 轮 30.2ms 完全分解**(1436 核,图内零空隙 gap=0.02ms):
  marlin ×320 = 16.93(56%)/ cublas lm_head 2.73(9%,地板)/
  **cutlass wmma ×96 = 2.34(GDN b/a 小 GEMM n=48 不满 marlin 资格
  掉 cublas 16×16 小 tile)**/ recurrence ×48 = 2.15 / paged attn
  ×16 = 1.95 / 其余小核 ≈ 3.5。
- **marlin 微基准**(marlin_bw_bench,真实形状 m=1/8 事件墙钟):
  34816×5120 86% / down 82% / qkvz 81% / out_proj 70% 峰值带宽 ——
  **marlin 本体近地板,16.93ms 无大水分**;MARLIN_NO_M8/NO_OVERRIDE
  扫参无增益(override {128,64,128} 反而在帮忙)。GEMM 全家
  (19.7ms)在 83-93% 峰值 = **verify 已贴近该权重足迹的硬件地板**。
- **b/a gemv 收口(已落)**:forward_prefill_batch 的 in_proj_b/a
  T≤16 走 owl_gemv_dual_f16(刀3a' decode 同款;权重 0.5MB×2 全在
  L2,T≤16 读放大无痛)→ **verify pure 30.2 → 27.1ms(−10.3%)**;
  回归 116+33 全绿。
- **图 propose 质量判别**(OWL_DFLASH_EAGER A/B):AL 1.80 vs 1.80
  完全一致,图版快 3.6 tok/s —— m 塌陷(m=7,6 后恒 0-1)是提示词
  动力学(首轮确定性续写好接受,推理段高熵),非图 bug。
- **剩余杠杆地图**(全部小而烦,无 2× 级):
  ① verify ids 槽设备填充(copy_block 替 host write_block)→ 提议
  读回退到 verify 后,省一次 sync 串行 ≈ 2.4ms/轮(6%);
  ② snap/rollback 1.6ms 审计;③ argmax 8 发融 1 发 ≈ 0.3ms;
  ④ lm_head int4 ≈ −2ms(质量风险,恒等门不设防但质量设防);
  ⑤ 自适应 spec-skip(m=0 连击降级裸 decode)—— **草稿 KV 窗口
  数据流未审计,跳过位留 MASK 洞是否随窗老化未定谳,独立立案**;
  ⑥ 装载线 owl_ct_repack_u32 124ms/704 发(s3-load 式收编候选)。

### 6.22 长生成 AL 剖析 + 速率模型定谳(2026-10-08 性能会战Ⅱ)

- **decode 边际差分基准入库**(`gpu_decode_marginal_bench`):同配置双
  boot(16/128 上限),边际 = Δwall/Δtokens —— 固定成本/EOS 点全消。
  实测 21.6-24.8ms/tok ≈ 40-46 tok/s;**确认无历史回退**(4d21122
  24.3 vs HEAD 24.8ms/tok;"当年 45"= 朴素口径 wall÷max_new 虚高)。
  另:gate 加 OWL_GATE_MAX_NEW 旋钮 + max_context_length_tokens 随 max_new 放宽。
- **长生成 AL 剖析**(math 258 tok):裸 decode **40.2 tok/s**(边际
  口径互证);spec **117.0 tok/s(2.91×)**,rounds=51,AL=4.10,
  轮均 43.1ms。恒等门 258 tok 全程逐位一致 ✓。短生成的 AL=1.8 是
  截断伪影(尾段高熵拉低),**真实负载画像 AL≈4**。
- **速率模型定谳**:rate = (AL+1)/(V 27.1 + P 8.3 + O 1.6 + gap
  ~6.5) ≈ (AL+1)/43.1ms。三域对照:math AL=4.1 → 117(2.91×);
  prose AL=0.79 → 50.8(1.56×,EOS 33 tok 自然短)。
- **"接受率 vs verify"定谳**:verify T=8 与 decode T=1 同为全权重
  读取(27.1ms 已地板,T 无关)= **verify 不是额外成本**;每轮真
  额外税 = propose+gap+开销 ≈ 15ms 固定。杠杆表(AL=4.1 基准):
  +1.0 AL → +28 tok/s(草稿权重定,不可训练);V −5ms(极难)→
  +17;**轮间固定税 15ms → 压缩是最大可动杠杆**(gap 6.5(emit/
  scheduler 泵)+ propose 8.3(设备填充消 read 串行 −2.4 / draft
  地板余量 ~1.5));⑤自适应降级(prose AL<1 域保底不输裸 decode)
  仍待草稿 KV 窗口审计。
- **上限推演**:AL=4.1 且固定税全免 → 5.1 tok/28.7ms = 178 tok/s
  理论顶;现实分阶段:117 →(gap 压缩)→ 132 →(propose 减税)→
  143 →(lm_head int4 等激进)→ ~150。低 AL 域(prose)天花板 =
  裸 decode 本身。

### 6.23 m 直方图 + 深度探针 + 下一步立项依据(2026-10-08 性能会战Ⅲ)

- **轮账精确化**(长生成 51 轮,metrics 汇总):round 39.6ms 均值 =
  verify 30.0(75.8%,含 read 同步与 ctx 增长,p50 29.3/max 33.5)+
  propose 8.2 + snap 0.69 + fold 0.83(30/51 轮)+ emit 0.18 ≈ 100%;
  轮间 schedule/pump ≈ 3.5ms(轮外)。**轮内无隐藏 fat,此前"gap
  6.5ms"估计修正为 schedule 3.5ms**。
- **m 直方图**(43 记录轮):**m=7 × 21 轮(49% 满收!)**、m=0 × 8、
  m=1..6 × 14。双峰显著:满收轮 ~178 tok/s,m=0 轮 ~23 tok/s(输裸
  decode)。均值 AL 4.10(4.86 over 记录轮)。
- **深度探针**:SPEC_DEPTH=10 被 `spec_depth_raw.min(7)` 钳制
  (engine.rs;DFlash2 检查点家族 block=8 = 1 锚 + 7 草稿,草稿 NC
  窗口/卷积掩码 8 行原生,加深 = 草稿出分布)→ AL/吞吐与 depth=7
  完全相同(51/209/4.10/117.0)。**朴素加深死路**。
- **两立项**(按 ROI):
  ① **多块链式起草**(block-chaining):满收轮 49% 说明确定性延伸段
  草稿 7/7 全对 → 第二块(以第一块预测为锚再链 7 草稿)在这些段
  大概率续对;verify T=15 权重成本不变,propose 第二块 ≈ +4-5ms。
  AL 4.86 → ~7.4,速率 8.4 tok/49ms ≈ 171(+46%)。工程面:propose
  图内 token 设备反馈(block1 drafts → block2 输入边)、kv_slots
  [u32;9]→[16]、捕获 slab 扩容、fold 记录行数——真项目(1-2 天)。
  ② **自适应降级 + 对齐轮修复**:m=0/低 AL 轮降级裸 decode(23→40
  tok/s 底线保障);草稿 KV 洞可修 = **encode 全行幂等**性质 → 重入
  spec 时用一次对齐轮(enc 窗口回扫洞区 [hole_start, +8))重物化
  memory。前置 = DFlash2 数据流审计(encode memory 源 = verify hid
  taps 的图内路由确认)。半 day 审计 + 半天施工。
- **本日合计**:裸 decode 40.2(差分口径)、spec 117(2.91×)、
  AL=4.10;逐相仪表 + marginal bench + gate 旋钮入库;剩余可动
  (轮内)= schedule 3.5 + propose host 1.7 ≈ 3-5ms(+7%),大头
  在上面两立项。

### 6.24 A3 数据流审计:MASK 洞定谳 + B4 降级设计(2026-10-10)

> A3 工单(roadmap P1):DFlash2 轮级数据流全文走查,产出数据流图 +
> MASK 洞结论(可修/不可修)。exec.rs execute_spec_round/execute_decode/
> dflash_encode/dflash_propose/dflash_graph_round + scheduler.rs 全文过。

**轮级数据流(spec 轮,图态)**

```
轮首 pos=P(=上轮 fed),drafts[0..7](上轮⑦ host 账)
① 快照 GDN state@P-1 → snap buf(仅失效时拍)
② 草稿到位(spec_drafts_host)
③ verify 图 replay:[anchor,d1..d7] @ P..P+8
   → tok / hid / tap0..4(L5,19,33,47,61)/ r0..r383(fold 记录)
④ greedy 接受:m = |{i<7 : drafts[i]==ids[i]}|;bonus = ids[m]
⑥ m<7 → fold 图:快照 + 记录前缀 → GDN state@P+m(restore 回写)
⑥' 提交 fed' = P+m+1;发射 m+1 token
⑦ DFlash2 propose(产下轮草稿):
   encode:verify taps → project_memory → 草稿 5 层 kv-only 写
     图态 = 8 行全编 @ P..P+8 / eager = min(m+2,8) 行 @ P..
   propose:噪声块 [bonus, MASK×7] @ fed'..fed'+7,读窗 [0, fed'+8)
     = 前缀草稿 KV(全历史)+ 自块 8 行
```

**覆盖链与洞定谳**

- 图态每轮 encode 写 `[P, P+8) ⊇ [P, fed'+7]`;读窗 `[0, fed'+8)` 中
  `[fed', fed'+7]` 由本轮 encode 新鲜覆写 → **轮内读窗全鲜,无洞**。
- eager 链式同样无缝(encode 写 `[P, P+m+2)`,下轮读窗 ⊆ 已写 ∪ 本轮)。
- "encode 全 8 行幂等"(§6.19)的机制本质 = **下一轮全编覆盖上一轮
  被拒行的草稿 KV**;多编行不是浪费而是自愈。
- **洞的唯一来源 = 降级期**:裸 decode 不产 taps、不编码 →
  毒化带 `[fed, pos+8)`(图态 8 行全编遗留的被拒草稿 KV)+
  零带 `[pos+8, 重入点)`(从未写)。重入后毒化带在读窗 `[0, fp)` 内
  **永久可见**(草稿出分布上下文 → AL 拖累,幅度未测;目标输出不受
  影响——verify 兜底正确性,纯质量/速度税)。
- 草稿 KV 跨 turn 不存续(每 turn prefill 全量重建)→ 降级语义只需
  turn 内闭合。
- 修复窗口三选一:
  **(A) 降级期逐 token 同步**(decode 图加 taps,1 行 encode/token,
  ~0.3-0.6ms ≈ 40 tok/s 预算的 2%)→ 毒化带 ≤8 token 即被覆写,
  重入零损,探测自由 【采纳,B4 v1】
  (B) 重入自愈:零成本,毒化带永久读,AL 拖累未知(候选 v2 对照)
  (C) 窗口重定位:破坏位置/RoPE 语义,死路。

**B4 施工设计(v1,本节同日落地)**

- 态机(engine 字段):`spec_zero_streak` / `spec_degraded` /
  `spec_steps_degraded` / `spec_probe_every`(退避 ×2,上限 512)。
- 触发:streak ≥ `OWL_SPEC_DEGRADE_AFTER`(默认 6;0 = 禁用)。
- 降级臂:scheduler `spec=0` → 既有 Decode 臂(裸 decode ~40 tok/s);
  execute_decode 逐 token `prefill_dflash_encode`(1 行,taps 来自
  decode 图新输出 tap0..4)同步草稿池。
- 重入:降级每 `probe_every` token 发一轮真 SpecRound 探测;m≥1 →
  解除降级(重置退避);m=0 → 退避翻倍。探测轮即普通 spec 轮
  (恒等路径),毒化已被 (A) 清除 → 重入无损。
- 恒等性:两臂皆恒等路径(decode 臂 = no-spec 同码;spec 轮原样),
  降级/探测不触碰采样 → 恒等门保持。
- 旋钮(StepProbes boot 解析,E3 纪律):`OWL_SPEC_DEGRADE_AFTER` /
  `OWL_SPEC_PROBE_EVERY`。

**B4 实测(同日;server 单 3090,27B AWQ+draft,池 4352/MAX_SEQ 2560)**

| 域 | B4 前 | B4 后 | 判决 |
|---|---:|---:|---|
| std 随机词池(高熵) | 19.8 tok/s | **38.2(36.7-40.2)** | +93%,贴 40 底线 ✓ |
| word-problem math | 27-28 tok/s | **37.0** | +33%(该域 spec 本净亏,降级 = 正确裁决)|
| 恢复分支(DEGRADE_AFTER=1 强制)| — | 探测命中 m=3 → 恢复 spec | E2E ✓(草案同步有效,重入无损)|
| 恒等门 | 绿 | 绿(55.8s)| ✓ |

- 旋钮默认:DEGRADE_AFTER=6 / PROBE_EVERY=64(退避 ×2,封顶 512);
  阈值 1 时健康域可见抖动(降→探测→恢复循环),吞吐仍 37.7 —— 默认阈值
  下抖动被阻尼。
- 教训:探测重入验证需"保证低熵段"的提示词;"随机词+重复"类提示会被
  模型格式漂移搅局(输出本身失控),不能作为高 AL 段的可靠构造。

### 6.25 B6.3 收口:NC f16 核恢复 + 主池 fp8 双 bug 破案交叉录(2026-10-10 深夜)

- **owl_naive_attn_nc_f16 恢复**:fb1e453(草稿池 fp8 轮)把 f16 NC 核直接
  改名为 owl_naive_attn_nc_fp8kv_f16(前缀读语义改 e4m3),未留 f16 体
  → (F16,false) 悬空,spec + f16 草稿池(默认生产档)propose 首轮必炸
  CUDA_ERROR_NOT_FOUND。本节 = pre-fb1e453 原体逐字回植进 dflash2.cu
  (registry 签名门 registry_sig_matches_cu_signatures 与
  gpu_dflash_nc_attn_roundtrip 双测转绿;models 116/116 为该轮后首次可跑)。
  教训:**改名 = 删旧符号,分派表/登记表/测试三处引用必须同轮清点**。
- **主池 fp8 双 bug(B6.3 主案,全文见 roadmap 补录 Ⅲ)**:①chunked fp8
  读核 smem 拷贝 __half 数值截断(修 = __half_as_ushort;探针升 host 参考
  三线硬门);②decode 融合插池核无 fp8 臂(修 = _fp8kv 变体五件套)。
  E2E 终验:spec depth=7 + 主池 fp8 短 6/6 逐字一致、长 4/4 连贯、
  ≈88 tok/s;主池 fp8 红灯摘除(opt-in 不变)。
- **通用教训入 pitfall**:A/B 对拍验不出转换/布局错误(两边同错抵消),
  核正确性门必须 host 参考;池 dtype 改造先穷举池的全部写者。

---

## 七、草稿注意力 **GQA 化**(2026-10-18;propose 立案 → 一刀落地)

### 7.1 立案:propose 相位到底花在哪(判据全实测)

先修测量面:`dflash-prof` 原 `read_extra` 把 **prof 自己的二次回放**算进去了
(18.7 = 首次 9.3 + 二次 9.4)⇒ "propose 相位 21 ms" 是**高估**。加"发射前排水"
探针后三段分明(生产档,ctx 8.5k):`drain` 0.07-1.8 / `step` 0.23 /
**`first_gpu` 9.28** / `pure_gpu`(二次)9.33-9.45 ⇒ 真值 ≈ 9.5-11 ms/轮(轮时 ~25%)。

**CUPTI 逐节点**(`perf_level=gpu`;graph#29 = dflash 图,8.96 ms/轮):

| 核 | 每轮 | 占比 |
|---|---|---|
| **`owl_naive_attn_nc_bf16_v2`**(5 层) | **5.95 ms** | **66%** |
| marlin(5 层 × 10 GEMM) | 2.05 ms | 23%(≈1.2 GB 权重 ÷ 600 GB/s,已在底) |
| embed + select + cublas | ~0.9 ms | 11% |

**为什么慢**(排除两假设):① 同步风暴已修(该核是 v2:lane→连续 dim + warp
butterfly + split-K + 每 block 一次归并);② 滑窗 `OWL_NC_SLIDING_WINDOW 2048`
是 **oracle 声明的语义**(改 512 当场装配期拒启,门工作正常)。剩下的是
**GQA 冗余 + 访问模式**:`kvh = h/(q_heads/kv_heads)` ⇒ 同一 kv-head 的 4 个
q-head 各起一个 CTA,K/V 各读 4 遍;池布局 `[nb,Hkv,hd/x,page,x]` 让每 warp 的
32 lane 散在 16 个相隔 512 B 处。实测 **1.191 ms/发 ≈ 268 MB ⇒ ~225 GB/s**。

### 7.2 三刀(两刀被门/硬件否掉,全部留档)

| # | 改法 | 结果 |
|---|---|---|
| 1 | 只把 grid `(T,Hq)→(T,Hkv)`(GQA 共享) | **更慢**:first_gpu 9.25 → **11.28 ms**。并行度 ÷4 ⇒ 本核是**延迟/占用受限**,不是带宽受限 |
| 2 | 上面 + **block = 4·hd**(组内 4 q-head × 4 路行切片 = 16 warp,并行度回到旧核) | ✅ **first_gpu 9.25 → 6.55 ms(−29%)**;CUPTI 注意力核 **1.191 → 0.672 ms/发(−44%)**;oracle 门绿;接受率 m **3.67 → 3.67(不变)** |
| 3a | block = 8·hd(32 warp) | ✗ `CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES`(1024 线程 × ~70 寄存器 > 64/线程上限) |
| 3b | 行循环 `#pragma unroll 4` | ✗ 装配期 oracle 门(2e-2)红 —— 编译器重排 online-softmax 累加序;**撤** |

配套(第 2 刀同批):`s_acc` 改**动态 smem**(`nwarp*(d_dim+2)*4`,驱动件申报)
—— 静态声明会被 DPL=4/8/0 **三个实例化各占一份** ⇒ 3×16KB 撞 48KB 静态上限;
`qd/acc/ag` 数组按 `DPLN = DPL>0?DPL:MAX` 收窄(寄存器)。

### 7.3 账

**(a) 不带 prof 的干净 A/B(生产档,greedy,ignore_eos,out 256;这是**唯一**可信口径)**

| 场景 | 旧核 | GQA 核 | Δ |
|---|---:|---:|---:|
| 短 ctx(prompt 55,纯解码相位) | 77.4 t/s | **78.1 t/s** | **+1.0%** |
| 长 ctx 8.5k(解码相位) | 71.4 t/s | **73.2 t/s** | **+2.5%** |
| 长 ctx 8.5k(端到端,含 prefill 6.5s) | 25.29 t/s | 25.51 t/s | +0.9% |

**(b) 带 prof 的口径(仅作对照;⚠️ 会把收益重复计入,见下)**


| 项 | 旧核 | 本刀 | Δ |
|---|---:|---:|---:|
| dflash `first_gpu` | 9.25 ms | **6.58** | **−29%** |
| propose 相位(prof 口径) | 21.17 | 15.75 | −26% |
| 轮时(prof) | 74.2 | 68.5 | −7.6% |
| 真轮时(去 prof 双回放) | ~39.4 | **~36.5 ms** | −7.4% |
| 估吞吐 | ~119 | **~128 t/s** | **+7.5%** |
| 接受 m | 3.67 | 3.67 | 0 |

回归门:装配期 oracle 6/6 ✓;shared 68 / engine 40+3 / models 178+2 / kernels 77 ✓。

**⚠️ 测量陷阱(本刀实测定谳)**:带 `step_profile` 的 A/B 报"轮时 74.2 → 68.5 ms(−7.6%)、
吞吐 +7.9%",**高估约 3×** —— prof 自己加的二次回放**也会跟着变快**(dflash 9.3 → 6.5 ms),
于是同一份收益在"真相位"和"prof 的回放"里**各算一次**。**臂间比较必须不带 prof**。

### 7.4 顺带定谳:轮时里 **GPU 只占 ~56%**

同一批实测(8.5k,out 256):真轮时 ≈ **64 ms**,而轮内 GPU 工作 ≈ 36 ms
(verify 25.4 + 草稿图 6.5 + fold/snap ~2 + 排水 ~2)⇒ **每轮约 28 ms(44%)是
host/管线空转**。旁证:带 prof 时每轮多塞 32 ms 的 GPU 工作(verify 二次回放 +
dflash 二次回放),而墙钟只多 ~10 ms ⇒ **那 32 ms 大半填进了原本的 GPU 空档**。
⇒ **下一步最大的单点不在核,在 host 侧**(逐相位 host 账 + pump/emit 路径);
核级优化在当前轮时结构下会被稀释 ~2.5×。

### 7.5 剩余杠杆(按收益/成本)

1. **软件流水(保序)**:手写预取下一行的 K/V(不改归约序 ⇒ 过 oracle),
   把每行的"K 载入 → butterfly → V 载入"依赖链解开 —— 本核是延迟受限,
   这是最直接的下一刀;
2. **寄存器瘦身 → 8·hd 块**:把 V 累加拆到独立 warp 组 / 复用寄存器,
   让 1024 线程块能起(并行度再 ×2);
3. **smem 分块 flash 式**(K/V 按 32 行 tile 落 smem + 双缓冲):访问模式
   从"半扇区散读"变"整块 coalesced",理论上再 ×1.5~2;
4. 语义类(需重做 oracle + AL 红线复测,**不建议先动**):缩滑窗。

---

## 八、降级策略三修(2026-10-18;propose 立案第二批)

### 8.1 立案:降级是"5× 长尾税",而且**判据本身在误降级**

账(无 prof,`/debug/perf/json` 全量 mrec):spec 轮 **36.7 ms / 6.4 token = 5.7 ms/token**,
而降级裸步 **27.5 ms/token**(会话图 replay + 草稿 encode)⇒ 降级期间**每 token 亏 22 ms**。
更糟的是**触发侧**:重复上下文实测一次降级时**窗口 AL ≈ 2.9-3.9 tok/轮**(≈9.4 ms/token,
仍比裸步快 3×)却被"m=0 连击 6"单独触发 ⇒ **一次误降级罚 1.4 s(占该请求解码相位 35%)**。

### 8.2 三处修

| # | 改动 | 理由 |
|---|---|---|
| ① | `[spec] probe_every` 缺省 **64 → 8**(首探窗口) | 降级后首次试水要等 64 token;退避 ×2 让"持久失败"的代价只有对数级 ⇒ **首窗取小严格更优**。探测失败仅贵 ~9 ms/次(36.7 vs 27.5) |
| ② | **连击闸门**:连击只在**窗口 AL 也低于盈亏线**时才降级(已降级态保持,出口 = 探测命中) | 连击只说明"最近 6 轮草稿全灭",**不代表投机亏本**;实测误降级案正在此处 |
| ③ | `BREAK_EVEN_MIN` **2.0 → 1.35** | 旧下限取自 **32k** 单点(轮 77/裸 38.4 = 2.0);实测比随 ctx 下探(**8.5k = 36.7/27.5 = 1.33**,2.9k = 1.86)⇒ 2.0 在 ≤16k 档**钳住真线**,把"投机其实更快"的 AL∈[1.33,2.0] 区间误判亏本 |

### 8.3 账(生产档,同 prompt 各 3 发取中位;解码相位口径 = 墙钟 − prefill 实测)

| 场景 | 修前 | 修后 | Δ |
|---|---:|---:|---:|
| **重复上下文**(BASE×230,8.5k,out 256) | 解码 **70.1 t/s**(降级 1.73 s) | **97.0 t/s**(降级 **0**) | **+38%** |
| **自然 prompt**(8.5k,out 320) | 51 t/s(2 次降级/166 降级步) | **89-94 t/s**(0 降级) | **+75%** |

回归:装配期 oracle 6/6 ✓;`spec_degrade_transition` 单测(含新首窗 8 断言)✓;
engine 40+3 ✓。**质量面**:少降级 = 更贴"纯投机"臂(贪心下两条路的 argmax 同源)。

---

## 九、DFlash2 为什么比 MTP 慢：depth 是纯成本（2026-12-14，4080 单卡复测）

**问题**：Qwen4 上 DFlash2 一直"比 MTP 慢"（2026-12-13 档注释记 d4 123.8 vs MTP d3
145~149 t/s）。本轮把两族拉到**同 build / 同 prompt / 同窗口**下重测，结论是
**慢的不是草稿塔，是 verify 行数**；且 `depth` 只靠 verify 收费，草稿端的边际收益在
Qwen4 检查点上已经饱和。

### 9.1 账本（4080/81:00，512 词 → 256 tok，greedy+ignore_eos，禁前缀缓存，lookup 开，p50）

| 档 | verify 行 | verify | propose | round | AL | 接受/轮 | ms/token | 墙钟 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MTP d3 | 4 | 10.42~10.54 | 2.78~2.93 | 13.24~13.54 | 2.39 | 1.39/3 | 5.55~5.67 | 177~179 |
| DFlash2 d4 | 5 | 11.08~11.18 | 1.66~1.71 | 12.83~12.91 | 2.26 | 1.26/4 | 5.67~5.70 | 177 |
| DFlash2 d7 | 8 | **13.18** | 1.71 | **14.96** | 2.30 | 1.30/7 | **6.50** | 145~162 |

三档都能闭合：`round ≈ verify + propose + 0.05`。**d4 与 MTP d3 打平**；本族自己的
最优档要再低一档（**d3**，见 9.2 的完整曲线），d7 才是真亏。
（本表口径 = 512 词随机词 prompt；9.2 的曲线用 54 tok 的 prose prompt，两种语料的 AL
不同属正常，但“行成本分档”这个结构在两边一致。）

### 9.2 成本模型（⚠️ **行成本是分档的，不是每行线性** —— 2026-12-14 二次复测修正）

```
verify(ms)  = 10.48 @3行 / 10.55 @4行 / 11.13 @5行 / 13.18 @8行
              ⇒ 第 4 行 0.07、第 5 行 0.58、第 6~8 每行 0.70（tile 桶：T≤4 ≈ 同价）
propose_DFlash ≈ 1.70 ms  （对 W 几乎不变：W=5→1.66，W=8→1.71；权重读定界）
propose_MTP    ≈ 0.94 ms × depth         ← 链式，每步重读 1 层 + 207MiB 头
```

⇒ **DFlash 的 propose 比 MTP 便宜 ~1.1 ms**；`verify` 恒跑 `depth+1` 行
（`exec/spec/verify.rs` 的满宽 P0 门），而 `depth` 由配置定，与上一轮实际接受数无关
（`spec/spec_runtime.rs::with_block_size(depth + 1)`）。

**同 prompt 的完整深度曲线**（54 tok 入 / 256 出，greedy，lookup 开，p50）：

| 档 | verify 行 | round | verify | propose | AL | ms/token |
|---|---:|---:|---:|---:|---:|---:|
| d2 | 3 | 12.14 | 10.48 | 1.60 | 1.70 | 7.16 |
| **d3** | **4** | **12.26** | **10.55** | **1.62** | **1.90** | **6.44** |
| d4 | 5 | 12.86 | 11.13 | 1.64 | 1.95 | 6.61 |
| d5 | 6 | 13.51 | 11.82 | 1.64 | 1.95 | 6.94 |
| 4.4k 入 d2 | 3 | 12.82 | 10.87 | 1.88 | 1.84 | 6.97 |
| **4.4k 入 d3** | **4** | **12.84** | **10.91** | **1.88** | **2.57** | **4.99** |

⇒ **d3 是本族的固定最优点**（第 4 行几乎免费，而 AL 在长上下文下涨到 2.57）；
d4 起开始亏。早期把曲线拟成 `7.70 + 0.69×行`（错在小行数段）会得出“d2 与 d3 齐平”的
结论——直接量 d2 就推翻了它。

### 9.3 为什么 depth 白花：接受直方图（`spec.m0..m7` 计数器）

| 档 | m0 | m1 | m2 | m3 | m4 | m5 | m6 | m7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MTP d3（212 轮） | 17% | 43% | 24% | 16% | — | — | — | — |
| DFlash2 d4（224 轮） | 32% | 35% | 18% | 7% | 9%* | — | — | — |
| DFlash2 d7（220 轮） | 32% | 38% | 17% | 3% | 5% | 3% | 0.5% | 2%* |

\* 满接受轮 ≈ lookup 接管轮（d4 的 `spec.lookup.take = 20` ↔ `m4 = 20`）。
两个事实：①**第一枚草稿**接受率 68%（MTP 83%）；②d4→d7 多 3 行只多 0.04 枚/轮
⇒ 边际接受率 1.3%，远低于盈亏线。

**边际判据（通用）**：降一档省的是一轮的行成本，亏的是那几个位置的接受数
⇒ 盈亏线 = `(两档行差 × 行数) / ms_per_token`。**行差必须实测**：DFlash2 (3,2)
是 0.07 ms ⇒ 线 ≈ 1%，而实测 AL 差就有 0.20 ⇒ **该族不该开阶梯**；
MTP 链步是 0.94 ms/步 ⇒ 线 ≈ 15% ⇒ 缺省 3.0 合理。
按此求和：d2 7.16 / **d3 6.44** / d4 6.61 / d5 6.94 / d7 6.50~6.94 ⇒ 固定点 **d3**。

### 9.4 反证：同一份代码在 27B 上 DFlash 反而大胜

| 27B 档（4080，同 build） | round | propose | AL | 接受/轮 | ms/token |
|---|---:|---:|---:|---:|---:|
| DFlash2 d7 | 32.73 | 4.38 | **4.13** | **3.13/7** | **7.92** |
| MTP d3 | 38.08 | 9.93 | 3.10 | 2.10/3 | 12.28 |

同样的 `draft/dflash/*`、同样的 verify/收割面 ⇒ **机制没问题**，是 Qwen4 那份
（RadixArk W4A16，5 层 2048-hidden）块草稿质量弱；AWQ 目标同样 2.32 tok/轮
（`2026-12-14-decode-权威总账.md` §1.4）⇒ 也排除了"GGUF 量化"的解释。

### 9.5 旋钮落点（本轮已落）

1. **Qwen4 的 DFlash 档 depth 7 → 3**（`profiles/qwen4-35b-a3b-{4080,3090_tp2,3080_tp2}.toml`；
   3090 单卡档保持 d4 —— d2..d4 全在噪声内）。
2. **DFlash2 的阶梯：机制验通、生产不开**（`[spec] adaptive_depth`）：`depth_ladder_step`
   对本族的三段行为已有单测
   （`exec::spec::adaptive_tests::dflash_block_family_pins_line_at_2_05`），真机也验过
   切档正常（`spec.ladder.down = 1`、之后稳定 d2、无形状错/无报错）。
   **但实测否掉了它**：DFlash 的 verify 行成本是分档的，第 4 行只 0.07 ms，而它换回的
   AL 是 +0.2（54tok）/ +0.7（4.4k）⇒ 降到 d2 纯亏（6.52 vs 6.44；4.4k 上 6.97 vs 4.99）。
   ⇒ 生产配置 `adaptive_depth = false`；阶梯留给行成本阶梯真实的族（MTP）。
3. **boot 门/注释纠偏**：`spec_runtime` 里"DFlash2 不支持自适应"的 2026-11-03 记录已
   作废并写清三条放行判据（verify/fold 图 per-depth、propose 宽度与 active depth 无关、
   消费点把草稿规范化到 active depth）。
4. `stage_propose_taps` 补了**尾行残留的因果论证**（块内 attention causal +
   `owl_dflash_conv` 前向 2-tap ⇒ 尾行污染不到被验前缀，尾位草稿本来就被丢弃）。

### 9.6 口径告警：**greedy 输出不是 row-count 不变量**

同一 prompt / 同 build / 全 greedy，四配置四个 sha256：
`nospec 371563b4 | MTP d3 f0df43b5 | MTP d4 5bb991ea | DFlash2 d4 4b08e755`
（27B 上两族恰好逐字节相同，属运气）。原因：verify 行数/m 变了，GEMM/attention 的拼块
与归约序就变，尾位差 1 ulp 即可在 argmax 平局处翻脸；再叠加本档
`spec.qwen4mtp.chain.dirty`（~48% 轮压缩组带草稿 K 封口）。

⇒ **逐字节门只能同配置回归**（族/depth/行宽/后端/量化/采样全部钉住）。
同配置**跨 boot 是确定性的**（同一 profile 连开三次：`329f417f91374822` ×3）。
`roadmap.local/scripts/gate.py` 已改成把这三项配置指纹和 hash 打在同一行，
并支持 `--expect` 只做同配置比对。

### 9.7 复现

```bash
# 逐核账（每档一次 boot，脚本来自 roadmap.local/scripts/qwen4gguf）
ROOT=packages/owl-worktrees/qwen4-D PROFILE=profiles/gguf-4080-dflash.local.toml \
  PORT=8139 ./ab_verify.sh dflash_d3 2 256      # 本档 = d3 固定
# 深度扫：gguf-4080-dflash-{d2,d4x,d5}.local.toml；MTP 对照 = gguf-4080.local.toml
# 自适应验证：给 canonical 档加 --set spec.adaptive_depth=true --set spec.adaptive_min_tpr=3.0
# （强降档，看 spec.ladder.down / spec.depth.d2 计数器；已验：切档正常、无形状错）
# 接受直方图：perf-dump 的 .json 伴侣里 spec.m0..m7 的 counter 字段
```

> 未完成：MTP d2/d5 的对称扫描被邻卡抢卡打断（4080 被另一 lane 占用），未取数；
> 27B 的 (7,3) 自适应 A/B 也未做。

### 9.8 判定轨迹（`[probes] ladder_trace`）：图桶真的换，但升档门原本不可达

**图与"接收窗口"的关系**（回答"自适应会不会让图跟图冲突"）：

| 图 | 键 | 宽度 | adaptive 下的行为 |
|---|---|---|---|
| verify | `(depth, slot)` → `depths[].verify` | **每档一套**（boot 各 +206 MiB） | 按本轮 active depth 选桶 |
| fold | `(depth, rows)`，捕获宽 `depth+1`，回放用 `cu=[lo,lo+rows]` 截断 | 每档一套（+192~194 MiB） | 同上 |
| propose（DFlash） | `ring` | **恒 = `spec.depth+1`** | 不随档变（切档不用多捕） |

实测（同一次请求里 7→2→7→2 来回切，`[probes] ladder_trace` 逐轮耗时）：

```
d2（3 行 verify）: n=45  median 10.69 ms (10.52~11.09)
d7（8 行 verify）: n=32  median 13.53 ms (13.16~17.14)   ⇒ Δ2.84 ms（模型预测 2.7）
```

⇒ **桶真的换了**（不是一张图跑不同行数），形状门（`verify.rs` 的"块行数 ≠ 图 depth+1
响亮拒"）全程没触发。唯一跨宽度的接触面是 propose 的 tap 输入槽尾行（宽 8 只填 3 行），
因果安全（9.5 条④）。

**轨迹暴露的两个真缺陷（已修）**：

1. **升档日志撒谎**：打印 `2 → 2`（把 active depth 当成目标档）。改成配置档后正确打印 `2 → 7`。
2. **升档门不可达 = 单向棘轮**：旧条件 `吃满占比 ≥ 0.5 && AL ≥ dmin+0.5`。trace 实测
   浅档（d2）"连续两枚都对"的轮次只占 **14~18%**（prose）⇒ 门永远不开，一次降档就永久。
   **已删 `full_ratio` 门**，只留 `AL ≥ dmin+0.5`（= 浅档回本）；饱和轮计数降级为诊断量。
   单测：`ladder_ups_after_two_profitable_windows` / `shallow_stays_down_when_not_profitable`。

**新增量具**：`[probes] ladder_trace`（`full.toml` 已登记，零 dtoh/sync）。每轮一行：

```
trace pos=261 run_d=7 m=0 down=true win=8轮/24tok sat=0 al=3.00 full_ratio=0.00 low_win=0 full_win=0 act=Moved ms=13.22
```

判读口诀：**零行 = 没接通**（`adaptive()` 假）；**有行但 `al/full_ratio` 不随语料动 = 判据
没接对**；`ms=` 在切档点跳变 = 图桶真的换了。

**遗留**：把判据换成"每档一条 `ms/token` EWMA 比大小"（bandit，带探索）才能同时覆盖
行成本平坦族与阶梯族——现在的"AL 线 + 回本门"仍是两把尺，在线的附近会以 2 窗为周期来回。

---

## 十、草稿打分头的行前缀（W1 落地，2026-12-14）

**动机**：DFlash2 的 `propose_block` 每轮对 W 行算一次打分头，用的是**目标模型的头**
（GGUF 档 = `output.weight` Q6_K 508M 元素 ≈ 340 MiB；AWQ 档 = int8-row 508 MiB）。
propose 1.61 ms 里它占 ~59%，且与 W 无关（W=5→1.66 / W=8→1.71）。

**做法**（行序 = token id 序 ⇒ 前 N 行的 argmax 下标直接是真 id，与 Strata `--mtp-vocab N` 同律）：

| 层 | 改动 |
|---|---|
| `embedding.rs::lm_head_matmul_cap` | 删掉 `tokens != 1` 的毒化（MTP 链每步 m=1，DFlash 块是 W 行）；`rows_cap` 在 int8 头上按 32 行对齐（dp4a 多头核 block 几何） |
| `linear.rs::gguf_rows_prefix` | GGUF 块权重**只换 `out_dim`**（块字节不切片；`n` 是标量参数） |
| `embedding.rs::head_rows_capable` | 能力自述（int8 行 / GGUF tied / GGUF untied Linear），boot 门不再猜头型 |
| `dflash2.rs::propose_block{,_split}` | 加 `head_rows` 形参；4 个调用点（图 ×2 + eager ×2，peer 同值） |

**账**（54tok→256，p50，同 prompt）：

| N | 行占比 | propose | round | AL | ms/token |
|---|---:|---:|---:|---:|---:|
| 0（全表） | 100% | 1.61 | 12.15 | 1.90 | 6.39 |
| 65536 | 26% | 1.16 | 11.69 | 1.79 | 6.54 |
| **131072** | **53%** | **1.29** | 11.81 | 1.88 | **6.28** |
| 196608 | 79% | 1.48 | 11.99 | 1.88 | 6.38 |

⇒ propose 随 N 单调线性（机制确定）；**净只 −1%**：本档 round 的 86% 是 verify（10.47，行数
1..4 免费），propose 本来就只占 1.6 ms，砍掉 0.32 已经是它自己的 20%。
**正确的读法**：W1 是"把 propose 的地板往下压 0.3 ms"，不是"DFlash 提速 5%"；
真正的大头仍在 verify（目标模型）与 AL（草稿质量，见施工单 W2）。
落档 = `[spec] mtp_head_rows = 131072`（id ≥ N 的 token 草不出来，正确性不变）。

---

## 十一、W2：AL 缺口定谳——**块内注意力方向没接 `is_causal`**（2026-12-14）

### 11.1 先排掉的三个嫌疑（同 lane / 同 prompt / d3，前缀头 131072）

| 草稿检查点 | 字节 | fc 臂 | propose | AL |
|---|---:|---|---:|---:|
| `-W4A16-fc16`（现用） | 420M | F16T | 1.35 | **1.88** |
| `-W4A16`（fc 也量化） | 391M | Q | 1.26 | 1.76 |
| `-Dflash2`（BF16 全精度） | 790M | F16T | 1.79 | **1.87** |

⇒ **量化无罪**（全精度与 420M 同分），**fc16 是对的选择**（fc 量化更差 0.12）。
harness 也不悲观：27B 车道 AL **4.13** vs 其 README 的 greedy **3.34~3.65**。

### 11.2 根因（三条独立证据）

1. **内核契约**：`cu/attn/naive_attn_nc.cu` 的 `kv_len_p` 是**标量**「全窗 = 前缀 + T」，
   自块循环 `srow < kv_len` ⇒ 每个 query 行都看得见**整个自块**（无 `j > t` 掩码）。
   `dflash2.rs:27` 也明写「非因果双向块（ENCODER_ONLY, is_causal=false）」。
2. **检查点**：Qwen4 `config.json: is_causal=true`（README：5 **causal** GQA layers），27B 是
   `false`。**`is_causal` 在装载链里根本没读**（`qwen35.rs`/`dflash2.rs` 全无此键）。
3. **数学判据**：causal 草稿的 AL 必须随 depth 单调不减。实测全反——
   d3 **1.88** > d7 **1.85**；首枚接受率 55% > 49%；历史扫描 1.20/1.18/1.12/**1.01**（d3→d6）。
   ⇒ 加宽块把已产出的草稿弄坏，唯一机制 = 后面的 MASK 行被前面的行看见。

绝对水位：prose d7 1.85 vs 其 MT-Bench 3.008；math d7 2.81 vs GSM8K 5.800（≈60%，
其口径为 GB300+NVFP4+40k ctx+并发 64，不可逐位比，但缺口方向一致）。

### 11.3 W2-fix（待施工）：块内 causal 掩码

* 内核：`kv_end = self_causal ? (prefix_len + t + 1) : kv_len`。活臂 = **v3**（bf16/hd128/page≤64），
  另有 v2/v1 回退臂 ⇒ **所有臂都要 honor**，或**回退臂响亮拒**（不许 v3 因果、v2 双向的两套规范）。
* 模型：`is_causal` → `DFlash2Draft::with_causal` → `DfAttn::set_causal`；缺省 false（旧档逐字节不变），
  boot 日志点名模式。
* 验收：①27B 图/输出 hash 逐字节不变；②Qwen4 **AL(d7) ≥ AL(d3)**（因果性的必要条件）；
  ③prose d7 AL ≥ 2.5（预期 2.5~3.0 ⇒ ms/token 6.4 → 4.6~5.0）。
* 附带发现：**slab 需求随 depth 变**——d3 只要 48 MiB，d7 要 192（48 会在
  `owl_mmq2_quant_q8_1_ds4` 上捕爆）。定尺要按 depth 给，不能一刀切。

### 11.4 W2-fix 落地与实测（2026-12-14）

**改动**（同一 ABI，编译期分家 ⇒ 双向档零风险）：

| 层 | 改动 |
|---|---|
| `cu/attn/naive_attn_nc.cu` | `nc_attn_tiled` / `nc_attn_split` 各加模板参数 `CAUSAL`；自块循环上界收口 `shi = min(shi, t+1)`。入口宏生成 `..._tiled_{bf16,f16,fp8kv_*}_causal` 与 `..._split_{bf16,fp8kv_bf16}_causal` |
| `kernels/ops/attn.rs` | 5 条因果 spec（PARAMS/POOL/SHAPE 与双向档一字不差）+ 总表 static |
| `kernels/driver.rs` | `attn.naive_nc_causal` / `.._split_causal` / `.._split_fp8kv_causal`；**几何不满足 ⇒ panic**（绝不静默回双向） |
| `models/ops.rs` | `NaiveAttnNcCausal` / `NaiveAttnNcSplitCausal` |
| `layers/dflash2.rs` | `DfAttn::causal` + `set_causal`；`DFlash2Draft::with_causal`；forward 选臂 |
| `formats/family/qwen35.rs` | `draft_is_causal(config.json)` → `with_causal`；boot 日志点名模式 |

**核级自证**（`crates/kernels/tests/nc_causal_ab.rs`，nvrtc + cudarc，与引擎无关）：

```text
[nc-causal] T=1: 与双向档不同的行 0/16；因果档 l 更大的行 0
[nc-causal] T=4: 与双向档不同的行 48/64；因果档 l 更大的行 0
[nc-causal] 通过：掩码生效，且 T=1 逐位同
```

（T=4 的 16 行相同 = t=3 那行：它本来就看得见全部 4 行 ⇒ 因果=双向。）

**引擎实测**（Qwen4 GGUF，同一 prompt，p50）：

| 档 | AL（双向） | AL（因果） | round | ms/token |
|---|---:|---:|---:|---:|
| d3 | 1.88 | **1.89** | 11.89 | **6.30** |
| d7 | 1.85 | **1.99**（+7.6%） | 14.58 | 7.32 |

⇒ **因果性回归判据（AL(d7) ≥ AL(d3)）现在成立**（1.99 ≥ 1.89）；d3 几乎不变（它的污染面只有 3 行）。
**27B（`is_causal=false`）输出 hash 逐字节不变**（`4a10f1603c851e74`，回归通过）。

**但绝对水位仍 ~2.0 vs 参考 ~3.0** ⇒ 块方向只是**其中**一个缺口（d7 那条 +7.6% 就是它）。
剩余 ~1.0 AL 的候选（下一轮按此顺序查）：
1. **selector 路径**（`kernel_projection` 的 conv 系数 / top-16 候选 / 走格）——它只影响"选哪枚"，
   选差不出垃圾，正好符合"AL 低但草稿看着正常"；
2. **conv 的位置掩码在前缀行上的语义**（`t % block_size >= 1` 是**块内重置**，参考实现是序列级
   2-tap；encode 的前缀行也走同一个 conv）；
3. **taps 顺序/位置**（fc 的 5 个列块 ↔ `target_layer_ids`）——需要 python 对拍才能定。

### 11.5 W2-b：与 sglang/vLLM 的**逐式对拍**（2026-12-14）——没找到第二处公式分歧

把 Qwen4 车道能查的每一项都与参考实现对了一遍（`repos/sglang-main/python/sglang/srt/models/dflash.py`
+ `speculative/dflash_worker_v2.py`、`repos/vllm-latest/.../dflash{2}/speculator.py`）：

| 项 | 参考 | 我们 | 判 |
|---|---|---|---|
| lattice 打分 | `unary[e,c] + Σ_r A[pred(e,p)][r]·proj[e][r]·B[cand(e,c)][r]`，`pred(0)=anchor`、`pred(e>0)=cand[e-1][p]` | `cu/dflash/dflash_select.cu` 逐字同 | ✓ |
| walk | `argmax` over c，`idx_e = maps[e][idx_{e-1}]`（`_follow_maps`） | 同（单线程贪心） | ✓ |
| 打分用的 hidden 行 | `pred_hidden[:, 1:]`（`shift_label` 仅 Domino；我们 `projector_type=null`） | `slice_view(hidden, rows=1..W)` | ✓ |
| unary 变换 | `×output_multiplier`（=1.0）、softcap（=null） | 无（等价） | ✓ |
| 组卷积 | `out[t]=c0·x[t]+Σ_{tap≥1} c_tap·x[t-tap]·[(t % block_size) ≥ tap]` | `dflash_conv.cu` 逐字同（含**块内重置**掩码 —— 参考也是块内重置，W2-b 原第 2 条嫌疑排除） | ✓ |
| selector `top_k/rank` | 16 / 256（config） | 同（config 单一真源） | ✓ |
| 草稿打分头 | 目标 lm_head（我们已有行前缀档） | 同 | ✓ |

**三个新实测**（同 prompt、d3、p50，除非注明）：

| 实验 | 结果 | 判读 |
|---|---|---|
| `nsplit=4 → 1`（绕开 split 核） | AL **1.89 → 1.81** | split 档不是缺口（反而略好）——11.4 提的"fp8 池 split 掉 AL"不适用于 bf16 |
| taps `[19,23,27,31,35] ± 1` | +1 → **1.94**；−1 → **1.74** | 现配置在单调坡上（+1 略好，≈噪声）；不是 off-by-one 级别的错 |
| GSM8K 单题（d7，512 tok 被 profile 夹到 256） | **AL 2.94**（ms/tok 4.94） | 分母对了：这是"短 ctx 小样本"档，参考的 5.80 是 **40k ctx + 并发 64** |

**结论**：能静态对拍的都对上了；剩下的绝对水位差**主要是口径**（AL 强烈依赖上下文长度与语料 ——
我们自己的账：54 tok prose d3 **1.90** → 4.4 k prose d3 **2.57**（+35%）→ GSM8K 单题 d7 **2.94**）。
⇒ 要彻底定谳只能上 **python oracle 对拍**（taps/fc/memory 的逐阶段数值），这是 W2-c，成本高、优先级降到"有新检查点或新证据时再做"。

**车道的现实结论**（4080 / GGUF / 短中 ctx）：DFlash2 d3 在 **6.30 ms/token**，MTP d3 在 **5.55~5.67** ⇒
**MTP 仍是本档默认**，DFlash 只在大 ctx（AL 随 ctx 升高）或换更强检查点时才可能反超。

## 十二、W3：tap 口径纠错（**层输出 4 流均值 → 第 k+1 层 attn_mix**）2026-12-17

§十一 的结论（“能静态对拍的都对上了”）漏了一项：**tap 抓的张量本身**。

**旧实现**（`crates/models/src/layers/qwen4.rs::forward_streams_ple_taps`）：

```
taps[k] = mean(第 k 层输出残差流的 4 条 HC stream)        ← 旧（错）
taps[k] = 第 (k+1) 层 attn_hc.mix(streams).mixed            ← 新
```

依据：参考实现 `repos/qwen4_fast`（Qwen4 + 同一份草稿，README `avg_accept 4.41×`、
`top1_agree 0.972`）在 `k_df_capture_tap_iq` 里抓的是 `d_mixed`（`k_hc_mix_finalize`
的输出 = 本层 attention/GDN 支路的**单流输入**），层号 `{20,24,28,32,36}` = 检查点
`target_layer_ids [19,23,27,31,35] + 1`。旧注释引用的
`qwen38-dflash2-capture.patch`（`mean(dim=-2)`）在本机已不存在，且实测被否。

**A/B**（同 build 只翻常量；p50）：

| 语料 / 档 | 口径 | AL | round | verify | propose | ms/tok | t/s | p1 | p2 | p3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| prose d3 | 4 流均值 | 1.89 | 12.09 | 10.65 | 1.37 | 6.40 | 156 | 0.54 | 0.25 | 0.10 |
| prose d3 | **attn_mix** | **2.07** | 11.88 | 10.48 | 1.31 | **5.75** | 174 | 0.57 | 0.34 | 0.15 |
| math d5 | 4 流均值 | 3.20 | 13.43 | 11.94 | 1.40 | 4.19 | 239 | 0.82 | 0.54 | 0.42 |
| math d5 | **attn_mix** | **4.15** | 13.40 | 11.92 | 1.41 | **3.23** | **310** | 0.87 | 0.70 | 0.66 |

⇒ prose +9%，math **+30% AL / −23% ms·tok**；越深的槽收益越大。同口径重复跑逐位相同
（m 直方图 `[8,10,3,9,6]` 三次一致）⇒ 不是噪声。taps 只喂草稿，**target 侧零改动**。

实现：`Qwen4DecoderLayer::forward_streams_mixed()` 把 `attn.mixed` 作为第二个出口返回
（零额外计算，`attn.mixed` 本来就要算），`forward_streams_ple_taps` 在 **第 k+1 层**取
`taps[k]`（`li >= 1`）；旧口径保留在 `TAP_FROM_ATTN_MIX = false` 分支里作可复现的负结果。

## 十三、按语料分档：**math/code 上 DFlash 反超 MTP 50~75%**（2026-12-17，4080）

> **本条推翻 §九/§十一 的车道结论**（“MTP 仍是本档默认、DFlash 只在大 ctx 才可能反超”）：
> 那个结论建立在错 tap 口径之上。修正后 DFlash d5 在三类语料上都快过 MTP d3。

同窗口、同 prompt、只换草稿（p50，256 out，`prefix_cache=false`，greedy）：

| 语料 | 草稿 | AL | round | verify | propose | ms/tok | t/s | p1 | p2 | p3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| prose | DFlash d3 | 2.07 | 11.88 | 10.48 | 1.31 | 5.75 | 174 | 0.57 | 0.34 | 0.15 |
| prose | **DFlash d5** | **2.50** | 13.25 | 11.79 | 1.37 | **5.31** | **188** | 0.58 | 0.44 | 0.27 |
| prose | MTP d3 | 2.10 | 13.27 | 10.43 | 2.70 | 6.32 | 158 | 0.75 | 0.29 | 0.06 |
| math | DFlash d3 | 3.00 | 11.92 | 10.50 | 1.34 | 3.97 | 252 | 0.83 | 0.65 | 0.51 |
| math | **DFlash d5** | **4.15** | 13.40 | 11.92 | 1.41 | **3.23** | **310** | 0.87 | 0.70 | 0.66 |
| math | DFlash d7 | 3.95 | 14.79 | 13.27 | 1.41 | 3.74 | 267 | 0.86 | 0.67 | 0.47 |
| math | MTP d3 | 2.57 | 13.33 | 10.49 | 2.75 | 5.18 | 193 | 0.85 | 0.50 | 0.22 |
| code | **DFlash d5** | **3.83** | 13.32 | 11.89 | 1.33 | **3.47** | **288** | 0.86 | 0.74 | 0.50 |
| code | DFlash d7 | 3.55 | 15.08 | 13.50 | 1.44 | 4.25 | 235 | 0.69 | 0.61 | 0.49 |
| code | MTP d3 | 2.36 | 13.41 | 10.50 | 2.80 | 5.67 | 176 | 0.77 | 0.40 | 0.20 |

**结论**

1. **MTP 的短板是链式衰减**：p2/p3 = 0.40~0.50 / 0.20~0.22；DFlash 块式并行草稿在同位置
   0.61~0.74 / 0.49~0.66，且 **propose 与宽度无关**（1.31~1.44 ms 全档恒定，MTP 链步
   0.94 ms/步 × 深度）。
2. **prose 上 d5 也赢**（5.31 vs d3 5.75 vs MTP 6.32 ⇒ 比 MTP 快 19%）：p1 仍低
   （0.58 vs 0.75），靠 p2/p3（0.44/0.27 vs 0.29/0.06）补回；进推理内容后 p1 反超到 0.86~0.87。
3. **d5 是三类语料共同的甜点**（prose 5.31｜math 3.23｜code 3.47）；**d7 全面掉档**
   （prose AL 2.15 且 p1 掉到 0.51 —— 8 行块是断崖，不是单调延伸），verify 还贵 1.35 ms/轮。
4. 档位：`profiles/gguf-4080-dflash.local.toml` 默认 **d5 + slab 192**（切档只需
   `--set spec.depth=N`，图按 depth 预捕全部桶）。

**勘误**：§十一 的 taps ±1 实验（+1 → 1.94 / −1 → 1.74）是在**错的张量**上做的层号平移，
与“换张量”不是同一件事，不能作为口径已对的证据。

**测量注意**：跨草稿的输出文本**不是逐字节相同**（prose 约 char 100 处就分叉）——
verify 批的输入行（草稿 token）不同 ⇒ 行内低阶数值不同 ⇒ 近似并列的 argmax 偶发翻转；
同草稿重复跑逐位相同。判据一律用**同草稿** A/B。

## 十四、W4：d7「断崖」不是 bug —— 块宽无关 + 行成本墙（2026-12-17）

### 14.1 块宽无关性（决定性实验）

三档（d3/d5/d7）跑同一批**一次性请求**（`fixed_multiprompt.py`：12 个 prompt 长度互不相同，
`--set probes.step_profile=true` ⇒ 每条 `spec-accept pos=…` 带 `drafts=[…]`），
用 round 1（上下文 = prompt 本身，跨档逐字相同）对拍草稿 token：

```
req00 P=67  d3=[264,2716,57879]  d5=[264,2716,57879,13901]  d7=[264,2716,57879,13901,…]
req01 P=77  d3=[1156,6587,264]   d5=[1156,6587,264,2716,57879]  d7=[1156,6587,264,…]
…
公共前缀一致 11/12（唯一一处是 pos 映射撞到别的轮）
```

⇒ **propose 块逐行与配置宽度无关**（causal 块注意力 + 2-tap 前向 conv 的必然结果）。
聚合账里跨深度的 AL/p1 差异**全部是 token 流不同带来的统计漂移**（不同深度 ⇒ 每轮接受数
不同 ⇒ 后续上下文不同），不是“宽度越大草稿越差”。跨深度比 AL 有 ±0.2 抖动（d6 的 3.78 就是），
判据用 ms/tok + 行成本。

### 14.2 成本墙（d7 真正慢的原因）

| 档 | 行 | verify | AL（math） | ms/tok |
|---|---:|---:|---:|---:|
| d3 | 4 | 11.92 | 3.00 | 3.97 |
| **d5** | 6 | 13.40 | 4.15 | **3.23** |
| d6 | 7 | 13.85 | 3.78 | 3.67 |
| d7 | 8 | 14.79 | 3.95 | 3.74 |

* 行成本 ≈ **0.68 ms/行**（verify 线性段），token 单价 ≈ 3.2 ms ⇒ **盈亏线 = 边际接受率 0.21**。
* math d7 自身的边际接受率链 0.86/0.78/0.70/0.77/0.78/0.61/0.82；分布双峰（`m=7` 9 轮、
  `m=6` 只有 2 轮 = lookup 整块接管的轮次），靠后的行在盈亏线上游走。
* d3 亏在 AL（行 3/4 边际 0.5~0.6，远高于盈亏线，加行很赚）；d7 多出两行只赚 ~0.3 token
  （≈1.0 ms）却花 1.39 ms ⇒ 净亏 ⇒ **d5 = argmin**。
* 复测：`df7_math` 两次 m 直方图 `[9,12,13,7,5,7,2,9]` 逐位相同（运行内确定性）。

### 14.3 顺手排除：conv 掩码模数

`with_block_size(depth+1)` 同时是 ①`owl_dflash_conv` 的 `t % block >= tap` 掩码模数
②propose 槽行宽。改成检查点原生 `BLOCK=8` 后 boot 正常但**首个请求 500**：
`pump 错误: step: 槽 tokens 装填 6 元素 ≠ 容量 8` —— 两者当前必须相等。已回滚；
且 d5(6) 赢 d7(8 原生) 本身已说明掩码模数不是瓶颈。

### 14.4 量具

`scripts/qwen4gguf/{fixed_multiprompt.py（新）, ledger.py, run_case.sh}`；
`--set probes.step_profile=true` 的 `spec-accept` 行 = 每轮 `pos/live/m/drafts/emitted`，
是“同一 context 跨档对拍草稿”的唯一入口。

## 十五、生产档迁移 + 两条负结果（2026-12-17 夜第二批）

### 15.1 lookup 参数：噪声内，保持缺省

d5 档，`spec.lookup.hit` 只有 4~17 轮/次 ⇒ 接管机制几乎没参与，参数差异被 token 流抖动吃掉。
12-prompt 均摊（AWQ 4080，OUT=48，每臂 12 条独立流）：

| 臂 | AL | round | ms·tok |
|---|---:|---:|---:|
| d3 标称（lookup 关） | 2.87 | 10.85 | 3.79 |
| d5 + lookup 缺省（6/12/6） | 3.16 | 11.89 | 3.76 |
| d5 + lookup（nmin8/nmax16/nstrong8） | 3.18 | 11.92 | 3.75 |

⇒ 0.3% 差，**不改任何键**；`nmin4` 反而明显更差（3.83 ms/tok，短后缀不可靠）。

### 15.2 lookup 拉宽（depth_max/widen_min）：被 KV 页链挡住

配置面通过（`adaptive_depth=true, depth_min=4, depth=5, depth_max=7, widen_min=4`，slab 192），
首个请求 500：`spec verify 视图:会话链 14 页 < 本轮回需要的 15 页(pos=441 rows=8 page=32)`。
根因 = 准入按**地板**发页（`地板请求 15 页 / 实得 15 页`），页链只覆盖标称深度 ⇒ 拉宽轮
在尾段越界。修法（未做）：admission 地板按 `depth_max + 2` 行记页，或给拉宽轮单独预占。
现行 `adaptive_depth=false` 不受影响。

### 15.3 capture_slab 定尺（d5）

48 爆 / **0(=64 兜底) 与 64 刚好**（预留 320 MiB、实际捕获 290 MiB）/ 96 留余量（480/418）
⇒ 生产用 **96**；d7 仍需 192。口径 = `engine::planned_graph_slab_mb`：该键是**每张图**的
arena 上限，开机预留 = `n_plain × slab + 批 verify 档`（本档 `n_plain = 5`：session + verify +
fold + propose + select），**不是**全局池常数。三档模式：`None`(键缺)=warmup 动态定尺、
`Some(0)`=每图 64 MiB 兜底（DFlash2 select 例外 4 MiB、见 `plan_dflash_select`）、
`Some(n>0)`=每图 n MiB。

### 15.4 四个 AWQ 生产档统一迁移（d5 + lookup + slab 96）

`profiles/qwen4-35b-a3b-{4080,3090,3090_tp2,3080_tp2}.toml`：`depth → 5`、`lookup = true`、
`[cuda] capture_slab_mb = 96`，注释重写（旧「固定 d3 / d4 起亏」标作废）。

4080 实测（唯一改动的请求侧夹紧 = `runtime.max_generation_length=256`）：

| 档 | AL | round | verify | propose | ms·tok | t/s |
|---|---:|---:|---:|---:|---:|---:|
| AWQ 旧 d3 / lookup 关 | 3.05 | 10.98 | 9.09 | 1.76 | 3.60 | 277 |
| **AWQ 新 d5 + lookup / slab 96** | 3.71 | 12.06 | 10.17 | 1.79 | **3.25** | **307** |
| GGUF 新 d5 / slab 96 | 4.15 | 13.36 | 11.88 | 1.39 | 3.22 | 310 |

3090 / 3090_tp2 / 3080_tp2 未实测（卡被其它 lane 占用），按同族迁移并在档里写依据。

## 十六、fc 臂**自动识别**（2026-12-17）

**先说结论**：代码从来没有"只吃 fc16"——`DraftFc::{F16T, Q, G}` 三臂一直在
（`F16T` = fc 保持 16-bit、`Q` = fc 随层 W4A16、`G` = GGUF 块字节）。
但**判据只有一个**：`config.json::quantization_config.ignore` 里出现同时含 `fc`/`.*` 的项。
也就是"看检查点 config 的措辞"，而**没用权重键这个事实源** —— 换个转换脚本、
写个 `re:.*fc.*` 或干脆没写 ignore 的检查点就会静默走错臂（错臂 = AL 掉 0.12 且不报错）。

**加固（判据改按事实源优先）**

```
draft_tensor_keys(dir)          # 索引 model.safetensors.index.json 的 weight_map，
                                # 否则读单文件的 8B 长度 + JSON 头（只碰头，不碰权重）
  ├─ 有 fc.weight_packed / fc.qweight / fc.packed_raw / fc.scales  ⇒ Q（量化）
  ├─ 只有 fc.weight                                                ⇒ F16T（16-bit）
  ├─ 键里没有 fc.*                                                 ⇒ 退回 config.ignore
  └─ 连键都读不到                                                   ⇒ 保守视为 Q（旧行为）
```

**真机上抓到的坑**：真实检查点是**单文件 + 裸键** `fc.weight`（**没有层前缀**），
而带前缀的老变体是 `model…layers.0.fc.qweight` ⇒ 匹配必须写成
`k == tail || k.ends_with("." + tail)`。第一版只写了后缀匹配，结果真检查点落到
"键里没有 fc.*" 的兜底分支——**正是"静默走兜底"那种病**；现在靠 boot 日志点名依据才看得见。

**可观测**（每次装载一行）：

```
DFlash2 草稿 fc 臂 = F16T（fc 保持 16-bit，层仍量化）（依据：权重键只有 fc.weight（16-bit 单权））
DFlash2 草稿 fc 臂 = Q（随层 W4A16）（依据：权重键 fc.weight_packed）
DFlash2 草稿 fc 臂(分片) = …（同一判据，分片档单列一行）
```

**测试**：`formats::family::qwen35::tests::draft_fc_arm_autodetect`（6 例）
—— 带前缀 `fc.weight` / `fc.weight_packed` / `fc.qweight`、**裸键** `fc.weight` 与
`fc.qweight`、只有 config 的 `re:.*\.fc$` 兜底、以及全无证据时的保守档。

**实测确认（4080，`--set spec.draft_path=` 换检查点）**

| 检查点 | 键 | 自动判定 |
|---|---|---|
| `…-Dflash2-W4A16-fc16`（现用） | 单文件、`fc.weight` | **F16T** ✓ |
| `…-Dflash2-W4A16` | `fc.weight_packed` + `fc.weight_scale` + `fc.weight_shape` | **Q** ✓ |

（`fc.weight_shape` 是元数据键，判定顺序里 Q 先于 F16T、且 `fc.weight` 用的是精确/点前缀匹配，
不会被它误判成 16-bit。）
