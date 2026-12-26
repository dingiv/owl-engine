// ============================================================================
// FlashAttention-2 varlen forward —— **hd72 专用 traits（padded 80）**
//
// 视觉塔 head_dim=72。上游 vLLM FA2 用 HEADDIM_SWITCH(72) ⇒ kHeadDim=96
// （round_multiple(d,32)），核内对 72..95 列做零填充并照算 6 个 MMA K-tile。
// 这里不改 vendor 任何文件：在 owl 适配层定义一份同接口 traits，把
// `kHeadDim` 设为 **80**（72 向上对齐到 16 的 MMA K-step），只多算 8 列而不是
// 24 列，且 `params.d=72` / `Is_even_K=false` 仍由 vendor 核按原逻辑裁剪读写。
//
// 形状完全通用：traits 只决定列宽/分块，不绑定图像分辨率、patch 数或 seqlen；
// 所有 rows/heads/n_seq/max_seqlen 仍由调用方运行时传入。
//
// 为什么 kBlockKSmem=16：vendor traits 的 smem atom 宽度必须整除 kHeadDim。
//   80 % 64 != 0，而 80 % 32 != 0，取最小可除的 16；kSwizzle=1 对应 32B 行宽
//   （Swizzle<1,3,3>）。64/96 仍走 vendor 原 traits，不受影响。
// ============================================================================
#pragma once
#include "kernel_traits.h"

template <int kBlockM_ = 128, int kBlockN_ = 64, int kNWarps_ = 4>
struct OwlFa2Hd72Padded80Traits
    : public Flash_kernel_traits<80, kBlockM_, kBlockN_, kNWarps_, cutlass::half_t> {
  using Base = Flash_kernel_traits<80, kBlockM_, kBlockN_, kNWarps_, cutlass::half_t>;
  using Element = typename Base::Element;
  using ElementAccum = typename Base::ElementAccum;
  using index_t = typename Base::index_t;
  static constexpr bool Has_cp_async = Base::Has_cp_async;
  using SmemCopyAtom = typename Base::SmemCopyAtom;
  using SmemCopyAtomTransposed = typename Base::SmemCopyAtomTransposed;

  static constexpr bool Share_Q_K_smem = false;
  static constexpr bool Is_Q_in_regs = false;
  static constexpr int kNWarps = kNWarps_;
  static constexpr int kNThreads = kNWarps * 32;
  static constexpr int kBlockM = kBlockM_;
  static constexpr int kBlockN = kBlockN_;
  static constexpr int kHeadDim = 80;
  static_assert(kHeadDim % 16 == 0);

  static constexpr int kBlockKSmem = 16;
  static constexpr int kSwizzle = 1;

  using TiledMma = cute::TiledMMA<
      typename Base::MMA_Atom_Arch,
      cute::Layout<cute::Shape<cute::Int<kNWarps>, cute::_1, cute::_1>>,
      cute::Tile<cute::Int<16 * kNWarps>, cute::_16, cute::_16>>;

  using SmemLayoutAtomQ = decltype(cute::composition(
      cute::Swizzle<kSwizzle, 3, 3>{},
      cute::Layout<cute::Shape<cute::_8, cute::Int<kBlockKSmem>>,
                   cute::Stride<cute::Int<kBlockKSmem>, cute::_1>>{}));
  using SmemLayoutQ = decltype(cute::tile_to_shape(
      SmemLayoutAtomQ{}, cute::Shape<cute::Int<kBlockM>, cute::Int<kHeadDim>>{}));
  using SmemLayoutKV = decltype(cute::tile_to_shape(
      SmemLayoutAtomQ{}, cute::Shape<cute::Int<kBlockN>, cute::Int<kHeadDim>>{}));
  using SmemLayoutVtransposed = decltype(cute::composition(
      SmemLayoutKV{},
      cute::make_layout(cute::Shape<cute::Int<kHeadDim>, cute::Int<kBlockN>>{},
                        cute::GenRowMajor{})));
  using SmemLayoutVtransposedNoSwizzle = decltype(
      cute::get_nonswizzle_portion(SmemLayoutVtransposed{}));

  using SmemLayoutAtomO = decltype(cute::composition(
      cute::Swizzle<kSwizzle, 3, 3>{},
      cute::Layout<cute::Shape<cute::Int<8>, cute::Int<kBlockKSmem>>,
                   cute::Stride<cute::Int<kBlockKSmem>, cute::_1>>{}));
  using SmemLayoutO = decltype(cute::tile_to_shape(
      SmemLayoutAtomO{}, cute::Shape<cute::Int<kBlockM>, cute::Int<kHeadDim>>{}));
  using SmemCopyAtomO =
      cute::Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<128>, Element>;
  using SmemCopyAtomOaccum =
      cute::Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<128>, ElementAccum>;

  static constexpr int kSmemQSize = cute::size(SmemLayoutQ{}) * sizeof(Element);
  static constexpr int kSmemKVSize = cute::size(SmemLayoutKV{}) * 2 * sizeof(Element);
  static constexpr int kSmemSize = kSmemQSize + kSmemKVSize;

  static constexpr int kGmemElemsPerLoad = sizeof(cute::uint128_t) / sizeof(Element);
  static_assert(kHeadDim % kGmemElemsPerLoad == 0);
  static constexpr int kGmemThreadsPerRow = kBlockKSmem / kGmemElemsPerLoad;
  static_assert(kNThreads % kGmemThreadsPerRow == 0);
  using GmemLayoutAtom =
      cute::Layout<cute::Shape<cute::Int<kNThreads / kGmemThreadsPerRow>,
                               cute::Int<kGmemThreadsPerRow>>,
                   cute::Stride<cute::Int<kGmemThreadsPerRow>, cute::_1>>;
  using Gmem_copy_struct = std::conditional_t<
      Has_cp_async, cute::SM80_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>,
      cute::AutoVectorizingCopyWithAssumedAlignment<128>>;
  using GmemTiledCopyQKV = decltype(cute::make_tiled_copy(
      cute::Copy_Atom<Gmem_copy_struct, Element>{}, GmemLayoutAtom{},
      cute::Layout<cute::Shape<cute::_1, cute::_8>>{}));
  static constexpr int kGmemRowsPerThread =
      kBlockN / (kNThreads / kGmemThreadsPerRow);
  using GmemTiledCopyQKVPaged = decltype(cute::make_tiled_copy(
      cute::Copy_Atom<Gmem_copy_struct, Element>{}, GmemLayoutAtom{},
      cute::Layout<cute::Shape<cute::Int<kGmemRowsPerThread>, cute::_8>,
                   cute::Stride<cute::_8, cute::_1>>{}));
  using GmemTiledCopyO = decltype(cute::make_tiled_copy(
      cute::Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<128>, Element>{},
      GmemLayoutAtom{}, cute::Layout<cute::Shape<cute::_1, cute::_8>>{}));
  using GmemLayoutAtomOaccum =
      cute::Layout<cute::Shape<cute::_8, cute::_16>,
                   cute::Stride<cute::_16, cute::_1>>;
  using GmemTiledCopyOaccum = decltype(cute::make_tiled_copy(
      cute::Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<128>, ElementAccum>{},
      GmemLayoutAtomOaccum{}, cute::Layout<cute::Shape<cute::_1, cute::_4>>{}));
  using GmemLayoutAtomRotcossin = GmemLayoutAtom;
  using GmemTiledCopyRotcossin = decltype(cute::make_tiled_copy(
      cute::Copy_Atom<cute::UniversalCopy<uint64_t>, Element>{},
      GmemLayoutAtomRotcossin{}, cute::Layout<cute::Shape<cute::_1, cute::_4>>{}));
  using GmemTiledCopyRotcossinCont = decltype(cute::make_tiled_copy(
      cute::Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<128>, Element>{},
      GmemLayoutAtomRotcossin{}, cute::Layout<cute::Shape<cute::_1, cute::_8>>{}));
  using GmemTiledCopyRotcossinPaged = decltype(cute::make_tiled_copy(
      cute::Copy_Atom<cute::UniversalCopy<uint64_t>, Element>{},
      GmemLayoutAtomRotcossin{},
      cute::Layout<cute::Shape<cute::Int<kGmemRowsPerThread>, cute::_4>,
                   cute::Stride<cute::_4, cute::_1>>{}));
  using GmemTiledCopyRotcossinContPaged = decltype(cute::make_tiled_copy(
      cute::Copy_Atom<cute::DefaultCopy, Element>{}, GmemLayoutAtomRotcossin{},
      cute::Layout<cute::Shape<cute::Int<kGmemRowsPerThread>, cute::_8>,
                   cute::Stride<cute::_8, cute::_1>>{}));
};
