// marlin_epi_host.cu — 隔离版 Marlin host 发射器（2026-12-10）。
//
// 从 `cu/marlin/marlin_host.cu` 拷贝，只服务 HC down 的
// `marlin_epi_gemm_w4a16_awq_scale_silu`：
//   · 命名空间 = `marlin_epi`（`sm80_kernel_float16_u4_epi.cu`）；
//   · selector = `marlin_epi_selector.h`（只含 f16 × kU4 × group_blocks=2）；
//   · 内核多一个 `float epi_scale`，最终 C 写回做 scale→silu。
// 原 `cu/marlin/**` 源码/模板/实例/库一行未改。

#include <cuda_runtime.h>
// 算子侧唯一日志出口(与 Rust `klog_*!` 共用一条 LogSink)
#include "owl_log.h"
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <chrono>

#define MARLIN_NAMESPACE_NAME marlin_epi
#include "marlin_epi_kernel.h"

using namespace MARLIN_NAMESPACE_NAME;

namespace {

// ---------------------------------------------------------------------------
// **热路径缓存**(2026-10-21):marlin 每次发射原先要打 4 个 CUDA 运行时调用
// (3×cudaDeviceGetAttribute + cudaFuncSetAttribute),实测把单发射宿主成本抬到
// ~95µs(27B prefill 一趟 4096 次 ⇒ 391ms)。这四样对 (dev, kernel, smem) 都是
// **不变量** ⇒ 一次查询、之后走缓存。
//
// 线程面:TP2 = 同一进程里两个 server 线程各自发射 ⇒ 静态表加锁(临界区只有
// 数组扫描,~ns 级;真 CUDA 调用仍在临界区外能做就放外)。
// ---------------------------------------------------------------------------
struct DevAttr {
  int max_smem;   // cudaDevAttrMaxSharedMemoryPerBlockOptin
  int cc;         // compute capability × 10 + minor
  bool valid;
};
constexpr int kDevSlots = 16;             // 远大于本机卡数
DevAttr g_dev_attr[kDevSlots] = {};
std::mutex g_dev_mu;

struct SmemSet {
  int dev;
  const void* kernel;
  int smem;
};
constexpr int kSmemSlots = 64;
SmemSet g_smem[kSmemSlots] = {};
int g_smem_n = 0;
std::mutex g_smem_mu;

/// 设备不变属性(一次查询;越界 dev ⇒ 走未缓存路径,不静默截断)。
static bool dev_attr(int dev, int* max_smem, int* cc) {
  if (dev < 0 || dev >= kDevSlots) {
    int m = 0;
    if (cudaDeviceGetAttribute(&m, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) !=
            cudaSuccess ||
        m <= 0)
      return false;
    int maj = 0, min = 0;
    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev);
    *max_smem = m;
    *cc = maj * 10 + min;
    return true;
  }
  {
    std::lock_guard<std::mutex> lk(g_dev_mu);
    if (g_dev_attr[dev].valid) {
      *max_smem = g_dev_attr[dev].max_smem;
      *cc = g_dev_attr[dev].cc;
      return true;
    }
  }
  int m = 0;
  if (cudaDeviceGetAttribute(&m, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) !=
          cudaSuccess ||
      m <= 0)
    return false;
  int maj = 0, min = 0;
  cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
  cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev);
  {
    std::lock_guard<std::mutex> lk(g_dev_mu);
    g_dev_attr[dev] = DevAttr{m, maj * 10 + min, true};
  }
  *max_smem = m;
  *cc = maj * 10 + min;
  return true;
}

/// 动态 smem 上限:只在"本次要的比已设的更大"时才调 `cudaFuncSetAttribute`
/// (同一 kernel 的常见形状 smem 恒定 ⇒ 装配后只剩一次)。
static void ensure_smem(int dev, const void* kernel, int smem) {
  {
    std::lock_guard<std::mutex> lk(g_smem_mu);
    int i = 0;
    for (; i < g_smem_n; ++i)
      if (g_smem[i].dev == dev && g_smem[i].kernel == kernel) break;
    if (i < g_smem_n) {
      if (g_smem[i].smem >= smem) return;  // 已覆盖本次需求
      g_smem[i].smem = smem;               // 放大:记新值,下面真设一次
    } else if (g_smem_n < kSmemSlots) {
      g_smem[g_smem_n++] = SmemSet{dev, kernel, smem};
    }
    // 表满且未命中 ⇒ 落到下面每次都设(退化但**不静默**少设)
  }
  // CUDA 调用放在锁外(慢调用不挡其他发射)
  cudaFuncSetAttribute((const void*)kernel,
                       cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
}

// --- 临时分相探针(2026-10-21;MARLIN_TIME=1 开启,测完即删)------------------
struct PhaseAcc { double cfg=0, attr=0, launch=0; long n=0; };
// **TP2 是同进程双 rank 线程** ⇒ 文件级 static 会把两 rank 的发射混算(伪“单调上升”);
// thread_local + 每 256 条窗口(2026-10-22,分支 d2b1277 实测修正)。
thread_local PhaseAcc g_phase;
thread_local long g_phase_total = 0;
static inline double now_us() {
  using namespace std::chrono;
  return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count() / 1e3;
}

__global__ void MarlinDefault(MARLIN_EPI_KERNEL_PARAMS){};

using MarlinFuncPtr = void (*)(MARLIN_EPI_KERNEL_PARAMS);

typedef struct {
  int thread_k;
  int thread_n;
  int num_threads;
} thread_config_t;

thread_config_t small_batch_thread_configs[] = {
    // Ordered by priority
    {128, 128, 256},
    {64, 128, 128},
    {128, 64, 128}};

thread_config_t large_batch_thread_configs[] = {
    // Ordered by priority
    {64, 256, 256},
    {64, 128, 128},
    {128, 64, 128}};

// M8 小批专用顺序(2026-10-23 verify 算子优化):3080/3090 实测
// m=1/7/8 的 n=5120/17408 形状,{64,128,128} 比 {128,128,256} 快
// 1~6%(n=5120 约 +5~6%,n=17408 约 +1%)。m8 路径 thread_m_blocks=1,
// 仍保持 {128,128,256}/{128,64,128} 兜底;非 m8 路径顺序不变。
thread_config_t small_batch_m8_thread_configs[] = {
    {64, 128, 128},
    {128, 128, 256},
    {128, 64, 128}};

typedef struct {
  int blocks_per_sm;
  thread_config_t tb_cfg;
} exec_config_t;

int get_scales_cache_size(thread_config_t const& th_config, int prob_m,
                          int prob_n, int prob_k, int num_bits, int group_size,
                          bool has_act_order, bool is_k_full, int stages) {
  bool cache_scales_chunk = has_act_order && !is_k_full;

  int tb_n = th_config.thread_n;
  int tb_k = th_config.thread_k;

  int tb_groups;
  if (group_size == -1) {
    tb_groups = 1;
  } else if (group_size == 0) {
    tb_groups = div_ceil(tb_k, 32);
  } else {
    tb_groups = div_ceil(tb_k, group_size);
  }

  if (cache_scales_chunk) {
    int load_groups = tb_groups * stages * 2;
    load_groups = load_groups > 32 ? load_groups : 32;
    return load_groups * tb_n * 2;
  } else {
    int tb_scales = tb_groups * tb_n * 2;
    return tb_scales * stages;
  }
}

int get_kernel_cache_size(thread_config_t const& th_config,
                          int thread_m_blocks, int prob_m, int prob_n,
                          int prob_k, int num_bits, int group_size,
                          bool has_act_order, bool is_k_full, bool has_zp,
                          bool is_zp_float, bool is_a_8bit, int stages) {
  int pack_factor = 32 / num_bits;

  int tb_k = th_config.thread_k;
  int tb_n = th_config.thread_n;
  int tb_m = thread_m_blocks * 16;
  int sh_a_size = stages * (tb_m * tb_k) * (is_a_8bit ? 1 : 2);
  int sh_b_size = stages * (tb_k * tb_n / pack_factor) * 4;
  int sh_red_size = tb_m * (tb_n + 8) * 2;
  int sh_bias_size = tb_n * 2;
  int tmp_size =
      (sh_b_size > sh_red_size ? sh_red_size : sh_b_size) + sh_bias_size;
  tmp_size = (sh_b_size > tmp_size ? sh_b_size : tmp_size);
  tmp_size = (sh_red_size > tmp_size ? sh_red_size : tmp_size);

  int sh_s_size =
      get_scales_cache_size(th_config, prob_m, prob_n, prob_k, num_bits,
                            group_size, has_act_order, is_k_full, stages);
  int sh_g_idx_size = has_act_order && !is_k_full ? stages * tb_k / 4 : 0;
  int sh_zp_size = 0;
  if (has_zp) {
    if (is_zp_float)
      sh_zp_size = sh_s_size;
    else if (num_bits == 4)
      sh_zp_size = sh_s_size / 4;
    else if (num_bits == 8)
      sh_zp_size = sh_s_size / 2;
  }

  return tmp_size + sh_a_size + sh_s_size + sh_zp_size + sh_g_idx_size;
}

bool is_valid_config(thread_config_t const& th_config, int thread_m_blocks,
                     int prob_m, int prob_n, int prob_k, int num_bits,
                     int group_size, bool has_act_order, bool is_k_full,
                     bool has_zp, bool is_zp_float, bool is_a_8bit, int stages,
                     int max_shared_mem) {
  if (th_config.thread_k == -1 || th_config.thread_n == -1 ||
      th_config.num_threads == -1) {
    return false;
  }
  if (prob_k % th_config.thread_k != 0 || prob_n % th_config.thread_n != 0) {
    return false;
  }
  if (th_config.thread_n < min_thread_n || th_config.thread_k < min_thread_k) {
    return false;
  }
  if (th_config.num_threads < 128) {
    return false;
  }
  int cache_size = get_kernel_cache_size(
      th_config, thread_m_blocks, prob_m, prob_n, prob_k, num_bits, group_size,
      has_act_order, is_k_full, has_zp, is_zp_float, is_a_8bit, stages);
  return cache_size <= max_shared_mem;
}

MarlinFuncPtr get_marlin_kernel(
    const vllm::ScalarType a_type, const vllm::ScalarType b_type,
    const vllm::ScalarType c_type, const vllm::ScalarType s_type,
    int thread_m_blocks, int thread_n_blocks, int thread_k_blocks,
    bool m_block_size_8, bool has_act_order, bool has_zp, int group_blocks,
    int threads, bool is_zp_float, int stages) {
  int num_bits = b_type.size_bits();
  auto kernel = MarlinDefault;

  // clang-format off
  #include "marlin_epi_selector.h"
  // clang-format on

  return kernel;
}

exec_config_t determine_exec_config(
    const vllm::ScalarType& a_type, const vllm::ScalarType& b_type,
    const vllm::ScalarType& c_type, const vllm::ScalarType& s_type, int prob_m,
    int prob_n, int prob_k, int thread_m_blocks, bool m_block_size_8,
    int num_bits, int group_size, bool has_act_order, bool is_k_full,
    bool has_zp, bool is_zp_float, int is_a_8bit, int stages,
    int max_shared_mem, int sms) {
  exec_config_t exec_cfg = exec_config_t{1, thread_config_t{-1, -1, -1}};
  // M8 优先档(2026-10-23):{64,128,128} 在 3080/3090 的 m1/7/8 ×
  // n5120/17408 全形状实测不劣于 auto,且 n5120 快 5~6%。直接用完整
  // max_shared_mem 判一次(不走下面的 −512 保守余量),命中即返回。
  if (m_block_size_8 && thread_m_blocks == 1) {
    thread_config_t m8_cfg = thread_config_t{64, 128, 128};
    if (is_valid_config(m8_cfg, thread_m_blocks, prob_m, prob_n, prob_k,
                        num_bits, group_size, has_act_order, is_k_full,
                        has_zp, is_zp_float, is_a_8bit, stages,
                        max_shared_mem)) {
      exec_cfg = exec_config_t{1, m8_cfg};
      return exec_cfg;
    }
  }
  thread_config_t* thread_configs =
      thread_m_blocks > 1
          ? large_batch_thread_configs
          : (m_block_size_8 ? small_batch_m8_thread_configs
                            : small_batch_thread_configs);
  int thread_configs_size =
      thread_m_blocks > 1
          ? sizeof(large_batch_thread_configs) / sizeof(thread_config_t)
          : (m_block_size_8
                 ? sizeof(small_batch_m8_thread_configs) / sizeof(thread_config_t)
                 : sizeof(small_batch_thread_configs) / sizeof(thread_config_t));

  for (int i = 0; i < thread_configs_size; i++) {
    thread_config_t th_config = thread_configs[i];

    if (!is_valid_config(th_config, thread_m_blocks, prob_m, prob_n, prob_k,
                         num_bits, group_size, has_act_order, is_k_full,
                         has_zp, is_zp_float, is_a_8bit, stages,
                         max_shared_mem - 512)) {
      continue;
    }

    int group_blocks = 0;
    if (!has_act_order) {
      group_blocks = group_size == -1 ? -1 : group_size / 16;
    }

    auto kernel =
        get_marlin_kernel(a_type, b_type, c_type, s_type, thread_m_blocks,
                          th_config.thread_n / 16, th_config.thread_k / 16,
                          m_block_size_8, has_act_order, has_zp, group_blocks,
                          th_config.num_threads, is_zp_float, stages);

    if (kernel == MarlinDefault) continue;

    return {1, th_config};
  }

  return exec_cfg;
}

// port of marlin.cu::marlin_mm(torch 解绑;仅 W4A16 无 act-order/zp 路径)。
// 返回 0 = ok;3 = 无可用 kernel 配置;4 = 形状非法;5 = 设备能力不足。
int marlin_mm(const void* A, const void* B, void* C, void* c_tmp, void* b_s,
              const void* a_s, bool a_is_s8, const void* b_z, bool use_zp,
              int prob_m, int prob_n, int prob_k, int lda, void* workspace,
              int num_groups, int group_size, int dev, cudaStream_t stream,
              int thread_k_init, int thread_n_init, int sms, bool is_bf16,
              bool allow_w4a8_m8, float epi_scale) {
  if (prob_m <= 0 || prob_n <= 0 || prob_k <= 0) return 4;

  constexpr bool has_act_order = false;
  const bool has_zp = use_zp;  // P5-Q1a: kU4(AWQ 非对称,zp int4 打包)路径
  constexpr bool is_zp_float = false;
  constexpr bool is_k_full = false;
  const bool is_a_8bit = a_is_s8;  // A = fp16/bf16(16bit)或 int8(8bit)

  int group_blocks = 0;
  if (group_size == -1) {
    group_blocks = -1;
  } else {
    group_blocks = group_size / 16;
    if (prob_k % group_blocks != 0) return 4;
  }

  int num_bits = 4;
  const int4* A_ptr = (const int4*)A;
  const int4* B_ptr = (const int4*)B;
  int4* C_ptr = (int4*)C;
  const int4* b_s_ptr = (const int4*)b_s;
  int* locks = (int*)workspace;

  // 设备属性(缓存;每 dev 一次)
  int max_shared_mem = 0, cc = 0;
  if (!dev_attr(dev, &max_shared_mem, &cc)) return 5;
  if (cc < 75) return 5;
  int stages = 4;

  // a_type 运行时选择:kS8(W4A8,配 a_scales [M,1] fp32)/ kFloat16(W4A16)
  // is_bf16:激活/输出 bf16 档(selector 三族之一,(kS8,kU4B8,kBFloat16,kBFloat16))
  vllm::ScalarType a_type =
      a_is_s8 ? vllm::kS8 : (is_bf16 ? vllm::kBFloat16 : vllm::kFloat16);
  const float* a_s_ptr = (const float*)a_s;
  // U4B8 = 无符号 4bit + 8 偏置(GPTQ 对称量化语义,零点常量 8 烘进 dequant)。
  // U4(kU4)= AWQ 非对称语义(has_zp=true):dequant 走 q - zp(group),
  // b_z 须为 marlin_zero_points 布局((k/g, n/8) i32,见 repack.rs pack_marlin_z)。
  // 注:kU4 模板 constexpr has_zp=true 会无条件解引用 zp_ptr —— 仅限 use_zp=true
  // 且 b_z 有效时选用(nullptr → 非法地址,compute-sanitizer 定谳)。
  vllm::ScalarType b_type = use_zp ? vllm::kU4 : vllm::kU4B8;
  vllm::ScalarType c_type = is_bf16 ? vllm::kBFloat16 : vllm::kFloat16;
  vllm::ScalarType s_type = c_type;

  // ⚠️ max_par 决定 M 方向拆几段:**每段都会重读一遍完整权重**。
  // 生产 prefill_chunk=512(一次发射,权重 1×);把 chunk 拉到 2048/4096
  // 会变成 2/4 段、权重 ×2/×4。改 chunk 前先看 marlin-v2 日志的 split=。
  int max_par = 16;
  if (prob_n <= 4096) max_par = 16 * 8;
  int max_shared_mem_new = max_shared_mem;
  int rest_m = prob_m;
  int max_thread_m_blocks = 4;
  while (rest_m) {
    int par_count = rest_m / (max_thread_m_blocks * 16);
    if (par_count > max_par) par_count = max_par;
    int prob_m_split =
        par_count > 0 ? (par_count * (max_thread_m_blocks * 16)) : rest_m;

    static int time_on = -1;
    if (time_on < 0) time_on = getenv("MARLIN_TIME") ? 1 : 0;
    double t_phase = time_on ? now_us() : 0;
    int thread_k = thread_k_init;
    int thread_n = thread_n_init;

    int thread_m_blocks = div_ceil(prob_m_split, 16) < max_thread_m_blocks
                              ? div_ceil(prob_m_split, 16)
                              : max_thread_m_blocks;
    // 隔离开关:MARLIN_NO_M8=1 强制走非 m8 路径(定位 m8 相关问题用)。
    // 2026-10-22:famp-marlin 的 int8 m8 路径已移入(4 处 m16n8k32 布局修复;
    // 仅 grouped 路,per-channel int8 m8 未验证)。**默认关**:3080 上
    // W4A8 m=7/8 A/B 与 16-row 持平/略慢(famp 的 m8 是给 16-bit 激活的;
    // int8 m8 在 3080 没赢)。要复验时显式开 `[kernel] marlin_w4a8_m8 = true`。
    // 配置面 `[kernel] marlin_w4a8_m8`(默认 false)显式传入;`MARLIN_NO_M8=1`
    // 仍保留为**诊断**总开关(定位 m8 相关问题用)。
    const bool w4a8_m8 =
        allow_w4a8_m8 && a_type == vllm::kS8 && group_blocks > 0;
    bool m_block_size_8 =
        prob_m_split <= 8 && (a_type.size_bits() == 16 || w4a8_m8) &&
        !getenv("MARLIN_NO_M8");

    exec_config_t exec_cfg;
    thread_config_t thread_tfg;
    if (thread_k != -1 && thread_n != -1) {
      // ⚠️ 仅**显式配置**分支(thread_k/n 都给)读这个 env:用途是把 selector 的
      // 小批档位表扫全(实例化表里 thread_n=64 / thread_k=64 只配 threads=128)。
      // 生产(auto)路径不经过本分支 ⇒ 引擎行为零变化。
      int th = default_threads;
      if (const char* e = getenv("MARLIN_THREADS")) th = atoi(e);
      thread_tfg = thread_config_t{thread_k, thread_n, th};
      exec_cfg = exec_config_t{1, thread_tfg};
      if (prob_n % thread_n != 0 || prob_k % thread_k != 0) return 4;
    } else {
      // Auto config
      exec_cfg = determine_exec_config(
          a_type, b_type, c_type, s_type, prob_m_split, prob_n, prob_k,
          thread_m_blocks, m_block_size_8, num_bits, group_size, has_act_order,
          is_k_full, has_zp, is_zp_float, is_a_8bit, stages, max_shared_mem,
          sms);
      thread_tfg = exec_cfg.tb_cfg;
      if (thread_tfg.thread_n != -1 && !getenv("MARLIN_NO_OVERRIDE")) {
        if (prob_n / thread_tfg.thread_n *
                div_ceil(prob_m_split, thread_m_blocks * 16) * 4 <=
            sms) {
          if (is_valid_config({128, 64, 128}, thread_m_blocks, prob_m_split,
                              prob_n, prob_k, num_bits, group_size,
                              has_act_order, is_k_full, has_zp, is_zp_float,
                              is_a_8bit, stages, max_shared_mem_new)) {
            thread_tfg = {128, 64, 128};
            exec_cfg = {1, thread_tfg};
          }
        }
      }

      if (thread_tfg.thread_k == -1 && max_thread_m_blocks > 1) {
        max_thread_m_blocks--;
        continue;
      }
    }

    int num_threads = thread_tfg.num_threads;
    thread_k = thread_tfg.thread_k;
    thread_n = thread_tfg.thread_n;
    int blocks = sms * exec_cfg.blocks_per_sm;
    // 小 n 形状（HC down n=256 / k/v n=512）不要铺满 SM：n_tiles 很小，
    // blocks=sms 会把 K 切得过碎，全局 reduce/锁开销反超并行收益。
    // 3090/3080 台子：n=256,k=8192,m=5，grid 16 = 10.9 µs vs 68 = 18.2 µs，
    // 读字节相同（1.33 MB），纯粹是切碎后的 reduce 成本。
    if (prob_m <= 16 && prob_n <= 512 && blocks > 16) blocks = 16;
    if (exec_cfg.blocks_per_sm > 1)
      max_shared_mem_new = max_shared_mem / exec_cfg.blocks_per_sm - 1024;

    int thread_k_blocks = thread_k / 16;
    int thread_n_blocks = thread_n / 16;

    // 选核决策面(诊断):可见性=level=debug 或 tag `marlin-cfg` 白名单。
    // 2026-10-21:原 `MARLIN_CONFIG_DEBUG` env(纯打印开关)退役。
    OWL_LOG_DEBUG("marlin-cfg",
                  "m=%d n=%d k=%d -> tk=%d tn=%d threads=%d "
                  "m_blocks=%d m8=%d g_blocks=%d blocks=%d par=%d",
                  prob_m, prob_n, prob_k, thread_k, thread_n, num_threads,
                  thread_m_blocks, (int)m_block_size_8, group_blocks, blocks,
                  max_par);

    if (!is_valid_config(thread_tfg, thread_m_blocks, prob_m_split, prob_n,
                         prob_k, num_bits, group_size, has_act_order,
                         is_k_full, has_zp, is_zp_float, is_a_8bit, stages,
                         max_shared_mem_new))
      return 3;

    auto kernel = get_marlin_kernel(
        a_type, b_type, c_type, s_type, thread_m_blocks, thread_n_blocks,
        thread_k_blocks, m_block_size_8, has_act_order, has_zp, group_blocks,
        num_threads, is_zp_float, stages);

    if (kernel == MarlinDefault) return 3;

    double t_attr = time_on ? now_us() : 0;
    g_phase.cfg += t_attr - t_phase;
    ensure_smem(dev, (const void*)kernel, max_shared_mem_new);
    double t_launch = time_on ? now_us() : 0;
    g_phase.attr += t_launch - t_attr;

    constexpr bool use_atomic_add = false;
    // use_fp32_reduce 按激活位宽分派(S1 暗雷根治定谳,2026-09-30):
    // true 时 slice_count>1 的形状走 global_reduce_fp32 —— 部分和写穿
    // c_tmp,而调用侧 c_tmp 恒 4B 占位 → 越界踩内存(NaN/垃圾/挂死三相,
    // 非 2^k n 暗雷真凶;slice_count 激活依 (n,blocks,par) 组合故呈
    // n 相关假象)。f16 I/O(u4b8/u4)走 fp16 全局 reduce:直接写 C,
    // 零 c_tmp 依赖;kS8(W4A8,未接线)部分和 int32 位型,f16 往返 inf,
    // 届时须 true + 正确尺寸 c_tmp。
    const bool use_fp32_reduce = a_is_s8;
    bool part_use_atomic_add =
        use_atomic_add && div_ceil(prob_m_split, 64) * prob_n <= 2048;

    // 发射参数面(诊断):原 `MARLIN_DEBUG` env 退役,同 marlin-cfg 口径
    OWL_LOG_DEBUG("marlin-v2",
                  "split=%d tmb=%d cfg={k%d,n%d,t%d} m8=%d gb=%d "
                  "blocks=%d smem=%d MNK=(%d,%d,%d) g=%d",
                  prob_m_split, thread_m_blocks, thread_k, thread_n,
                  num_threads, (int)m_block_size_8, group_blocks, blocks,
                  max_shared_mem_new, prob_m, prob_n, prob_k, group_size);

    kernel<<<blocks, num_threads, max_shared_mem_new, stream>>>(
        A_ptr, B_ptr, C_ptr, /*C_tmp*/ (int4*)c_tmp, /*bias*/ nullptr,
        /*a_scales*/ a_s_ptr, b_s_ptr, /*global_scale*/ nullptr,
        /*zp*/ (const int4*)b_z, /*g_idx*/ nullptr, num_groups,
        prob_m_split, prob_n, prob_k, lda, locks, /*has_bias*/ false,
        part_use_atomic_add, use_fp32_reduce, max_shared_mem_new,
        epi_scale);

    cudaError_t launch_err = cudaGetLastError();
    if (time_on) {
      g_phase.launch += now_us() - t_launch;
      g_phase.n += 1;
      g_phase_total += 1;
      if (g_phase.n % 256 == 0) {
        // 窗口均值(每 256 条重算);n = 本线程累计条数
        OWL_LOG_DEBUG("marlin-time", "n=%ld win_us cfg=%.1f attr=%.1f launch=%.1f",
                      g_phase_total, g_phase.cfg / 256.0, g_phase.attr / 256.0,
                      g_phase.launch / 256.0);
        g_phase = PhaseAcc{};
      }
    }
    if (launch_err != cudaSuccess) {
      OWL_LOG_ERROR("marlin-v2", "launch error: %s", cudaGetErrorString(launch_err));
      return 6;
    }

    A_ptr += prob_m_split * (lda / (is_a_8bit ? 16 : 8));
    C_ptr += prob_m_split * (prob_n / 8);
    // **W4A8 M-split 的 per-token 尺度必须随切片推进**(2026-10-31 定谳):
    // a_scales 是 [M,1] 行主序,每个 M-slice 都要用自己那段行尺度;
    // 之前只推进 A/C、不推进 a_s ⇒ 第 2 段起沿用第 1 段尺度,长 prefill
    // (m=2048 被拆成 2×1024)后半段激活按错误尺度反量化 → 后段上下文
    // 乱码/丢针。chunk<=1024(单切片)时恰好无感,故短 prompt 正常。
    if (is_a_8bit) a_s_ptr += prob_m_split;
    rest_m -= prob_m_split;
  }
  return 0;
}

}  // namespace

// ---------------------------------------------------------------------------
// extern "C" 薄壳
// ---------------------------------------------------------------------------

extern "C" {

// HC down 专用：AWQ(kU4, g32) × f16，最终 C 写回
// `f16(silu(f16(C * scale)))`。错误码与原 marlin_mm 一致。
int marlin_epi_gemm_w4a16_awq_scale_silu_ffi(
    const void* A, const void* B, void* C, void* c_tmp,
    const void* b_scales, const void* b_zeros, int prob_m, int prob_n,
    int prob_k, void* workspace, int group_size, int dev, uintptr_t stream,
    float scale) {
  int sms = 0;
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) !=
      cudaSuccess)
    return 5;
  int num_groups = (group_size == -1) ? 1 : prob_k / group_size;
  return marlin_mm(A, B, C, c_tmp, const_cast<void*>(b_scales),
                   /*a_s=*/nullptr, /*a_is_s8=*/false,
                   const_cast<void*>(b_zeros), /*use_zp=*/true,
                   prob_m, prob_n, prob_k, prob_k, workspace, num_groups,
                   group_size, dev, (cudaStream_t)stream, -1, -1, sms,
                   /*is_bf16=*/false, /*allow_w4a8_m8=*/false,
                   /*epi_scale=*/scale);
}

}  // extern "C"
