// owl_spec_accept_greedy —— 投机 verify 的**设备端 greedy 接受**。
//
// 目的：把 `exec/spec/round.rs` 的 host 比较
//   `m = (0..live).take_while(|i| drafts[i] == target[i]).count()`
// 搬进 CUDA graph。此后 verify 的 `m / bonus / emitted` 全在显存里，
// fold 与下一轮 propose 可以直接吃设备值，整轮才能收进一张图。
//
// 输入：
//   target [rows]  = verify 图逐行 argmax（rows = depth+1）
//   drafts [depth] = 本轮草稿
//   live   [1]     = 本次预算内的草稿数（device 标量；尾轮可 < depth）
// 输出（单块 U32，[rows+2]，避免多输出槽）：
//   out[0]     = m          （接受的草稿数，0..=live）
//   out[1]     = bonus      （target[m]，下一轮 anchor）
//   out[2+i]   = emitted[i] （i <= m；i > m 填 0）
//
// 语义与 host 版逐位一致：严格按 drafts 顺序比较，第一个不等即停；
// emitted = target[0..=m]。
#include <cstdint>

extern "C" __global__ void owl_spec_accept_greedy(
    const float* __restrict__ target,
    const float* __restrict__ drafts,
    const float* __restrict__ live,
    int rows,
    int depth,
    float* __restrict__ out) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    int l = (int)live[0];
    if (l < 0) {
        l = 0;
    }
    if (l > depth) {
        l = depth;
    }
    if (l > rows - 1) {
        l = rows - 1;
    }
    int m = 0;
    while (m < l && (uint32_t)target[m] == (uint32_t)drafts[m]) {
        ++m;
    }
    out[0] = (float)m;
    out[1] = target[m];
    for (int i = 0; i <= m; ++i) {
        out[2 + i] = target[i];
    }
    for (int i = m + 1; i < rows; ++i) {
        out[2 + i] = 0.0f;
    }
    // fold 的 cu = [0, m+1]，避免 host 再算 rows。
    out[rows + 2] = 0.0f;
    out[rows + 3] = (float)(m + 1);
}
