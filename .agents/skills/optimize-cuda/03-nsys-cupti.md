# 03 · nsys / CUPTI / 自建逐核账

> 用途：**整轮**时间去哪了、图内每发多少、CPU/GPU 是否重叠、D2H/同步是不是大头。
> ncu 回答"核内"，nsys 回答"核间与整轮"。

## 1. 采集（owl 必加 graph node）

```bash
nsys profile \
  --trace=cuda,nvtx,osrt \
  --cuda-graph-trace=node \
  --sample=none --cpuctxsw=none \
  -o /tmp/owl.nsys-rep \
  ./target/release/server -p profiles/xxx.toml ...
```

- **`--cuda-graph-trace=node` 是硬要求**：不加就只看到一张整图，看不到图内逐核。
- `--sample=none` 关 CPU 采样（避免干扰 GPU 计时）；要看 host 阻塞再开 `osrt`/采样。
- 长服务：先在服务里发请求，再 `nsys` 附着不现实（nsys 要启动进程）⇒ 用
  `--perf-dump` 做长窗，nsys 只抓短窗（一次请求/几十轮）。
- 产物：`.nsys-rep` + `.sqlite`（`nsys export --type sqlite` 或 profile 时自动出）。

## 2. 不开 GUI 的三张表

```bash
# 核汇总（总时长排序）
nsys stats --report cuda_gpu_kern_sum /tmp/owl.nsys-rep | head -40

# 按图统计（graphId）
nsys stats --report cuda_gpu_graph_exec_sum /tmp/owl.nsys-rep

# 时间线（API/内核/同步）
nsys stats --report cuda_api_sum,cuda_gpu_mem_time_sum /tmp/owl.nsys-rep
```

## 3. 直接查 sqlite（我们最常用）

schema 关键表：`CUPTI_ACTIVITY_KIND_KERNEL`（`start/end/graphId/demangledName`）、
`StringIds`、`CUPTI_ACTIVITY_KIND_MEMCPY`、`CUPTI_ACTIVITY_KIND_SYNCHRONIZATION`。

```sql
-- 每图总量
SELECT graphId, COUNT(*) n, ROUND((MAX(k.end)-MIN(k.start))/1e6,2) ms
FROM CUPTI_ACTIVITY_KIND_KERNEL k
GROUP BY graphId ORDER BY n DESC;

-- 图内逐核（发数/总时/单发）
SELECT s.value, COUNT(*) n,
       ROUND(SUM(k.end-k.start)/1e6,2) tot_ms,
       ROUND(AVG(k.end-k.start)/1e3,2) us_avg
FROM CUPTI_ACTIVITY_KIND_KERNEL k
JOIN StringIds s ON k.demangledName=s.id
WHERE k.graphId=5
GROUP BY s.value ORDER BY tot_ms DESC;

-- 一轮的每核时间（已知轮数）
-- 每核 ms/轮 = tot_ms / 轮数；发/轮 = n / 轮数
```

**owl 的口径**：
- `graphId=2` 常见是 decode 图（T=1），`=5` 是 verify（T=depth+1），`=11/14/17` 是
  propose（按 depth 桶）；以 boot 日志和 `[capnode]` 对照，不要硬编码。
- 一轮的"固定成本"看 verify 图里与行数无关的核（marlin/head/HC/控制面）。
- `capnode` 普查只覆盖 owl 自己的核（漏 marlin/cutlass/cuBLAS），**逐核账以 nsys 为准**。

## 4. 把 nsys + ncu 合成"时间占用图"

1. nsys sqlite 拉每核 `(name, launches, ms, us/launch, graphId)`；
2. ncu 对每个**有疑点**的核采 `Occupancy`/`SpeedOfLight`，得到 `occupancy%/DRAM%`；
3. 两者 join（按核名），画表：

```
核名                        发/轮   µs/发  ms/轮  累计%   DRAM%  占用%  waves  判决
owl_moe_expert_..._v2       40     30.1   1.204  11.8    49     47.5   0.76   延迟/占用
owl_gdn_recurrence_...      60     10.7   0.642   6.3     23.8   35.5   0.76   延迟(写回)
owl_hc_up_mix_f16           80      8.8   0.701   6.9     14     9.9    —      并行度不足
```

4. 结论行写"这 9.9ms 里 X ms 在等 Y，下一刀是 Z"。

## 5. CUPTI（要自己做时间序列/插桩时）

- `extras/CUPTI` 提供 Activity API（核起止、memcpy）与 **PC Sampling API**（逐 SM 采样）。
- 适合：需要"每 N µs 的占用/停滞"又不想开 ncu 多 pass；或要在服务进程内低开销采集。
- 成本：要写 C/C++ 小工具；CUPTI 版本必须与驱动匹配。
- 我们已有替代：`--perf-dump`（host 相位）+ nsys（短窗）+ ncu（单核）；CUPTI 只在
  前两者都不够时上。

## 6. 坑

1. **不加 `--cuda-graph-trace=node` = 白抓**（图内只有一个 graph 节点）。
2. nsys 会改变时序：看相对占比，不把 nsys 下的绝对 tok/s 当生产数。
3. `--sample=none` 时没有 CPU 栈，host 阻塞只能看 API 时间线。
4. `.sqlite` 可能很大（几 GB）；先 `GROUP BY` 聚合再导出，别 `SELECT *`。
5. 多进程/多 rank：`--trace-fork-before-exec=true` 或按 pid 分文件。
6. 时间单位：CUPTI 是 ns；我们报表统一 ms/µs，换算别错 1000 倍。
