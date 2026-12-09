用 Nsight Systems（nsys） 定位出热点算子或 Host-Device 调度缝隙后，进入单个复杂算子内部做深度诊断和重构，核心思路是从“黑盒看耗时”转向“白盒拆资源与算术强度，再决定改算法、改内存布局还是换算子”。
一、 算子发射后：内部瓶颈拆解方法
算子进入 GPU 发射执行后，用 Nsight Compute（ncu） 按以下顺序定位瓶颈，不要一上来就改代码：
看 SOL（Speed of Light，算力与带宽 roofline 相对百分比）
对比 Compute Throughput 与 Memory Throughput。
若 Memory 远高于 Compute 且接近硬件峰值，属于 Memory-Bound（访存受限）；若 Compute 接近上限或两者都偏低，则可能是 Compute-Bound 或 Latency / Occupancy 受限。
拆 Memory 路径（DRAM vs. L2 vs. Shared Memory）
检查全局显存（DRAM）访存是否非合并（Uncoalesced），L2 命中率是否过低，以及 Shared Memory 是否存在严重 Bank Conflict。
复杂算子常因多路读入（如 Q/K/V、量化权重与 scale/zero-point、残差与激活）导致 DRAM 带宽打满或 L2 抖动。
看 Occupancy（占用率）与资源限制卡点
查看理论占用率与实际活跃 Warp 数量，确认卡点是 Registers per Thread（寄存器溢出/抢占）、Shared Memory per Block 还是 Block Size。
复杂算子内联过多函数或循环展开过度，极易把寄存器顶高，直接拉低并发度。
看 Warp Stall Reasons（Warp 停顿原因）
重点盯 Long Scoreboard（等全局/L2 访存返回）、Short Scoreboard（等 Shared Memory / 依赖指令）、Math Pipe Throttle（计算流水线拥堵）和 Barrier（线程块同步等待）。哪类停顿占比最高，就直奔哪类瓶颈。
二、 看到算子代码却“无从下手”时的破局思路
代码可读但改不动，通常是因为当前抽象层级或数据布局已经把性能上限锁死。可以按以下思路切换视角：
先改“数据布局与访存形态”，而不是先抠指令
很多算子慢不是算得慢，而是读得乱。检查输入/输出张量的内存排布（如 Row-Major vs. 打包/分块布局）、向量化读写（float4 / 128-bit 对齐加载）以及反量化/打包权重与计算 Tile 的对齐关系。
改数据布局往往比改内层循环带来更大收益，也更干净。
做 Operator Fusion（算子融合），消掉中间往返显存
如果该复杂算子前后紧跟 Elementwise、Norm、激活、Type Cast 或 Dequantize，把它们融进同一个 Kernel，省去中间结果写回 HBM 再读回的带宽与发射开销。
反过来，如果一个巨型 Kernel 内部逻辑割裂、寄存器爆炸，有时拆分成两个更专注的 Kernel 反而能提高 Occupancy 和流水线效率。
调 Tile / Block / Warp 划分与流水线重叠
调整 BLOCK_M / BLOCK_N / BLOCK_K、Warp 数量及 cp.async（异步拷贝）多级流水（Pipeline stages），让下一块数据的预取掩盖当前块的计算或访存延迟。
注意观察调大 Tile 带来的寄存器/SMEM 压力与复用收益之间的 trade-off。
审视“算法/数学等价变换”，绕开重计算
问自己：这个步骤是否真的需要逐元素算？能否用在线归约（Online Softmax / 滑窗统计）、预计算常量、查表或低精度中间态（在精度允许范围内）减少 FLOPs 或寄存器驻留？
放弃手写微调，改用成熟原语或换实现路线
矩阵乘/张量核计算尽量交给 CUTLASS / CuTe / cuBLAS / FlashInfer / Triton 等成熟模板或原语，自己只写关键融合逻辑或边界胶水；手写 SIMT 代码在现代 Tensor Core 架构上很难跑赢经过深度调优的 Tile/MMA 抽象。
如果单算子本身受限于架构特性或实现复杂度，评估是否通过模型/计算图层面的替代方案（如更换量化格式、调整块大小/对齐、减少不必要的中间投影或同步点）从根上降低该算子的负载。
三、 实用排查步骤




1.用 ncu 采集核心指标集:命令行 / GUI.
针对 nsys 定位出的目标 Kernel，使用 ncu --set full 或指定 Sections 采集 Speed of Light、Memory Workload Analysis、Occupancy 和 Warp State Statistics。
Verification: 报告中能看到明确的 Compute/Memory 百分比、Limiters（寄存器/SMEM）以及主要 Warp Stall 类别。


2.锁定第一性瓶颈并做单一变量实验:每次只改一处.
根据指标挑出最突出的瓶颈（例如先修非合并访存或降寄存器用量，再调 Tile/Pipeline），每次只修改一个维度并重新 ncu 对比。
Verification: 目标指标（如 DRAM 吞吐、Achieved Occupancy 或对应 Stall 占比）出现可解释的改善，且 Kernel 耗时下降。


3.对比切分/融合与原语替换:架构级验证.
当局部指令级优化边际递减时，测试算子融合、拆分或切换到 CUTLASS/Triton/专用库算子，并核对数值精度误差是否在可接受范围内。
Verification: 端到端或单算子延迟达标，且输出与参考实现的数值偏差符合业务阈值。


---

一、 真正能出“指标占比图 + 分析表”的工具组合Nsight Compute（ncu）—— 看单个 Kernel 的“指标表 + Roofline 图 + 寄存器/带宽/Occupancy”   能出什么图/表：Speed of Light（算力与内存带宽占比表）、Roofline Chart（直观看出当前算子落在内存带宽斜坡还是算力天花板下方）、Occupancy（理论 vs 实际占用率，并指出是 Registers、Shared Memory 还是 Block Size 卡住了并发）、Memory Workload Analysis（DRAM / L2 / Shared Memory 吞吐与 Bank Conflict）以及 Warp Stall 占比表。   PM Sampling（性能监控采样）：在较新的 Nsight Compute 中还支持按时间周期采集 PM 指标的时间线视图，适合看一段窗口内的硬件计数器变化。Nsight Systems（nsys）—— 看一段工作时间内的“时间线（Timeline）与宏观利用率分布”   能出什么图/表：整段运行时间内的 CPU 线程、CUDA Kernel 发射、Memcpy、同步等待与空闲空档时间线，以及算子耗时排行统计表。它解决的是“GPU 整体是不是在空转、调度缝隙大不大、哪几个 Kernel 吃掉了大部分时间”。PyTorch Profiler + TensorBoard / Perfetto / HTA（HolisticTraceAnalysis）—— 看训练/推理循环内的“跨步/跨 Rank 统计表与占比”能出什么图/表：算子耗时汇总表、GPU/CPU 时间占比、内存分配与空闲时间分解（Idle Time Breakdown），适合先从 Python/模型层定位慢算子或同步等待，再下沉到 ncu 抠单算子硬件指标。第三方/开源补充工具（侧重特定维度）DCGM（Data Center GPU Manager） / dcgmi：偏向机房/节点/长时间运行的 GPU 遥测指标聚合（SM 活跃度、显存带宽、功耗、温度、NVLink/PCIe 吞吐统计），适合看持续负载下的宏观健康度与利用率趋势，而不是单 Kernel 寄存器级微调。二、 怎么用这些图表和表格把“硬件利用率”拉高？要让计算单元、显存带宽和并发度达到较高水准，不要盲目追求某一项 100%，而是按瓶颈类型对症下药：看 Roofline 与 Compute / Memory 占比，先定性瓶颈Memory-Bound（显存带宽占比高、算力占比低）：重点看全局访存是否合并（Coalesced）、L2/L1 命中率、是否可通过算子融合（Kernel Fusion）减少中间结果读写 HBM。   Compute-Bound（计算流水线占比高）：重点看是否用对了 Tensor Core / 对应精度指令、计算与访存流水线（如异步拷贝与计算重叠）是否打满。   两者都低（且 GPU 时间线上有大量空档或 Warp 长期 Stall）：多半是 Launch Overhead / 同步阻塞 / 小算子过多 / 寄存器或 Shared Memory 限制了 Occupancy，或者 Thread Block 数量不足以铺满所有 SM（Tail Effect / 波次不满）。   看 Occupancy 与资源表，平衡“寄存器/SMEM”与“隐藏延迟”寄存器用得太多，每个 SM 能驻留的 Warp 就会减少；但如果为了强行压低寄存器而把中间变量塞回 Shared Memory 甚至 Local Memory（溢出到显存），反而会拖慢速度。正确做法是结合 Warp Stall 原因一起看：如果 Long Scoreboard（等访存）高，通常需要足够的活跃 Warp 或更深的流水线去隐藏访存延迟；如果算术强度高、寄存器复用充分，Occupancy 并不一定要硬凑到 100%。看时间线与 Wave 铺满度，消除“半满波次”与空转调整 Grid / Block 划分，尽量让总 Block 数成为 SM 数量的合理倍数，减少最后一个 Wave 只有少数 SM 干活的浪费；同时减少不必要的 Host-Device 同步和零碎小 Kernel 发射。