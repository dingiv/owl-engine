# Hemmingway 视觉定位 — 编号方块合成图（2026-12-02）

> **状态：首轮通过。**
> 目标：验证 AWQ 主模型 + 外挂 Qwen3.8 SafeTensors 视觉塔的**基本识别**与
> **归一化坐标定位**能力。

---

## 0. 结论

```text
12 / 12 个编号方块：中心点全部落在目标方块内
平均中心误差：5.22 px（1024×1024，归一化 0–1000 口径）
最大误差：14.73 px
计数题：正确回答 12，编号 1..12 全对
```

这是一张**高对比度合成图**，不等于真实 GUI 截图/OCR；但视觉塔与图像链路
已经证明可用，且坐标映射没有整体比例错误。

---

## 1. 图与问题

```text
尺寸      1024×1024
背景      白色
内容      12 个随机颜色/大小方块（72–176px），每块印编号 1..12
GT        每块 bbox + center，见 perf-runs/hemmingway-vision-20261202/gt.json
```

提问：

```text
Find the square numbered N.
Report its CENTER using normalized coordinates:
x,y in [0,1000]; x=0 left, 1000 right; y=0 top, 1000 bottom.
Answer JSON only: {"number":N,"x":...,"y":...}
```

请求参数：

```text
temperature = 0
top_p = 1
enable_thinking = false
max_tokens = 96
```

服务：

```text
AWQ-INT4 + Qwen3.8-27B-Vision-SafeTensors 外挂塔
2×3090 Ti / TP2 / DFlash2 d5 / INT8 KV
```

---

## 2. 结果

| # | 方块尺寸 | GT center | 预测 normalized | 映射回像素 | 误差 px | 命中 |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 93 | (720.5,414.5) | (718,405) | (735.2,414.7) | 14.73 | ✓ |
| 2 | 73 | (833.5,221.5) | (821,215) | (840.7,220.2) | 7.33 | ✓ |
| 3 | 136 | (360,677) | (351,662) | (359.4,677.9) | 1.06 | ✓ |
| 4 | 102 | (109,409) | (108,399) | (110.6,408.6) | 1.65 | ✓ |
| 5 | 132 | (687,152) | (681,147) | (697.3,150.5) | 10.45 | ✓ |
| 6 | 114 | (266,183) | (260,178) | (266.2,182.3) | 0.77 | ✓ |
| 7 | 143 | (189.5,823.5) | (186,805) | (190.5,824.3) | 1.27 | ✓ |
| 8 | 114 | (799,651) | (788,635) | (806.9,650.2) | 7.95 | ✓ |
| 9 | 109 | (540.5,219.5) | (528,213) | (540.7,218.1) | 1.40 | ✓ |
| 10 | 121 | (669.5,798.5) | (667,781) | (683.0,799.7) | 13.57 | ✓ |
| 11 | 154 | (305,484) | (298,472) | (305.2,483.3) | 0.69 | ✓ |
| 12 | 97 | (383.5,902.5) | (375,883) | (384.0,904.2) | 1.76 | ✓ |

统计：

```text
mean error = 5.22 px
max error  = 14.73 px
inside     = 12 / 12
```

偏移结构：`mean dx = +4.73 px`，`mean dy = -0.16 px`；没有明显的纵向比例
错误，横向只有几像素级偏差。归一化网格的量化步长约 1.024 px，5 px 平均误差
相当于约 5 个网格单位。

---

## 3. 基本识别

提问：

```text
How many numbered squares are in this image?
List all numbers in ascending order.
```

回答：

```text
12
1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12
```

计数与编号全对。

### 3.1 自然图基本识别

同一视觉档测 `assets/images` 四张图（单句描述）：

| 文件 | 模型回答 | 实际画面 | 判定 |
|---|---|---|---|
| `bird.png` | A penguin standing on the shore of a body of water. | 企鹅站在水边 | ✓ |
| `cat.png` | A German Shepherd dog sitting down. | 德国牧羊犬坐着 | ✓ |
| `dog.png` | A kitten with a white background. | 小白猫 | ✓ |
| `flower_blue.png` | A pink flower with water droplets on it. | 粉色花带水珠 | ✓ |

**4/4 按实际画面正确。** 注意：`assets/images` 的文件名有误导/错位——
`cat.png` 实际是狗，`dog.png` 实际是猫，`flower_blue.png` 实际是粉色花。
这组结果说明外挂 Qwen3.8 视觉塔的低层语义/物体识别是通的，不能因为
文件名错位误判成模型答错。

---

## 4. 首轮遇到的 500（另案）

第一次连续跑 12 个查询时，turn 78/83–86 出现：

```text
[WARN] [executor] pump 错误:
  store: 身份未登记:快照 SnapKey(ChainHash(14818174666155594485))
[INFO] [executor] 弃置 turn ...
```

表现：HTTP 500，随后重试同一请求成功；最终 12/12 都有结果。
这说明**图像前缀缓存/快照身份**在重复图片请求下存在一个独立的不稳定点，
不是模型坐标能力问题，也不是外挂视觉塔装载问题。

建议另立专项：同图多查询 × 不同 session × 连续 20 轮，抓
`SnapKey(ChainHash(...))` 的注册/淘汰时序。

---

## 5. 复现物

```text
perf-runs/hemmingway-vision-20261202/
  numbered_squares.png
  gt.json
  results.json
  count.json
  probe.py
```

## 6. 判读

```text
视觉塔装载：通过
基本 OCR/计数：通过
归一化坐标定位：首轮通过（均值 5.2 px）
真实截图/小字/遮挡/滚动：未测，不能外推
图像缓存快照身份：有独立 500，需另案
```

---

## 6. 现场 agent 复现：图片被前端省略（2026-12-02 19:53）

用户报告长上下文下“视觉能力下降、点不中、反复点错按钮”。检查 8136 最新
请求 dump（`/tmp/owl_dump_hemmingway_awq/req-1796212384445400658-183395-0.json`）：

```text
msgs = 276
prompt ≈ 167,853（server turn 113）
data:image = 0
image_url = 0
tool 消息里出现 “tool image omitted: model does not support images” 15 次
```

服务端日志：

```text
turn 113 ... images=0/tokens=0 ... prompt=167853
```

也就是说，这条长上下文 agent 请求**根本没有携带任何截图**；模型只拿到
`Coordinates: [0.00, 1000.00] grid` + OCR 文本。它当然无法根据像素判断按钮
位置，只能按 OCR 文本猜坐标，于是：

```text
点击偏 → 没有视觉反馈 → 继续按同一份 OCR 猜 → 反复点同一个错按钮
```

这不是“长上下文视觉退化”，而是**前端没有把图发给模型**。
直接测 8136 的 `image_url` 请求（编号方块、自然图）都正常；说明视觉塔和
图像链路可用，问题在客户端的模型能力声明/`screenshot` 工具输出。

修复动作（前端侧）：

1. 给 `hemmingway-1.5` 的模型配置声明 `input: ["text","image"]`；
2. `screenshot` 工具返回真实 data URL，不要返回
   `tool image omitted: model does not support images`；
3. 确认历史截图也实际进入请求，而不是只在 tool 文本里留 OCR。

### 6.1 新桌面测试（“刷一刷 X”）

最新会话（`session 0xa62ef6c8ad6f5fbc`，请求 dump 85KB / 18 条消息）：

```text
用户: 好，现在你来给我稍微演示一下...刷一刷这个X...
data:image = 0
tool image omitted = 6 次
```

模型工具序列：

```text
screenshot {}
mouse click (300,500)
mouse wheel (300,500) dy=10
mouse wheel (300,500) dy=10
mouse wheel (300,500) dy=10
mouse wheel (300,500) dy=-8
```

每个 screenshot 回执只有：

```text
Coordinates: [0.00, 1000.00] grid
(tool image omitted: model does not support images)
```

模型却说“看到了，左边是 X 的桌面客户端……”，并开始点击/滚动。
实际上它**一张图都没收到**，这是纯文本上下文下的盲操作/幻觉。

服务端在同一会话连续看到：

```text
turn 115 ... images=0 ... prompt=23172
turn 116 ... images=0 ... prompt=23262
turn 117 ... images=0 ... prompt=23488
turn 118 ... images=0 ... prompt=23624
turn 119 ... images=0 ... prompt=23908
[WARN] 跳轮重复(可见态):same_call=3 trailing_same=3 tool=mouse
```

结论：桌面操作“不会玩”不是模型视觉差，而是**前端 screenshot 工具仍按
纯文本模型处理**，只回坐标/OCR，不回图像。必须先修客户端能力声明与工具回执，
否则任何长上下文视觉评测都不成立。
