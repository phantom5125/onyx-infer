// Affine quantized matrix multiplication on the M5 neural accelerators.
//
// The kernel is MLX's affine_qmm_t_nax with its helpers (MIT, Apple Inc.),
// vendored under ops/metal/mlx_root. MLX dispatches it for FP16 and BF16
// activations when the device has neural accelerators. This file instantiates
// the BF16, group-64, 4-bit variants that Onyx dispatches.
//
// Bindings follow MLX so that the kernels stay interchangeable:
//   0 weights as uint32 words (8 nibbles, low nibble first)
//   1 scales, 2 affine biases, 3 activations, 4 output, all BF16
//   5 K, 6 N, 7 M as int32

#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/steel/gemm/nax.h"
#include "mlx/backend/metal/kernels/steel/gemm/loader.h"
#include "mlx/backend/metal/kernels/quantized_nax.h"

#define instantiate_onyx_qmm_nax(aligned_n, bm, wm, wn)                              \
  instantiate_kernel(                                                                \
      "affine_qmm_t_nax_bfloat16_t_gs_64_b_4_hgs_0_alN_" #aligned_n "_batch_0_bm_" #bm \
      "_bn_64_wm_" #wm "_wn_" #wn,                                                   \
      affine_qmm_t_nax,                                                              \
      bfloat16_t,                                                                    \
      64,                                                                            \
      4,                                                                             \
      false,                                                                         \
      aligned_n,                                                                     \
      false,                                                                         \
      bm,                                                                            \
      64,                                                                            \
      64,                                                                            \
      wm,                                                                            \
      wn)

// The staged 64x64 tile runs one flat threadgroup of four simdgroups.
instantiate_onyx_qmm_nax(1, 64, 4, 1);
// Threadgroup tiles of one or two 32-row blocks per simdgroup.
instantiate_onyx_qmm_nax(1, 32, 2, 2);
instantiate_onyx_qmm_nax(1, 64, 2, 2);
instantiate_onyx_qmm_nax(0, 32, 2, 2);
instantiate_onyx_qmm_nax(0, 64, 2, 2);

// Staged symmetric Q4S64 with the original FP32 model scales.
kernel void onyx_q4_nax_fp32_scale(const device uint32_t* weights [[buffer(0)]],
                                   const device float* scales [[buffer(1)]],
                                   const device bfloat* activations [[buffer(3)]],
                                   device bfloat* output [[buffer(4)]],
                                   constant int& k [[buffer(5)]],
                                   constant int& n [[buffer(6)]],
                                   constant int& m [[buffer(7)]],
                                   uint3 group [[threadgroup_position_in_grid]],
                                   uint simd_group [[simdgroup_index_in_threadgroup]],
                                   uint simd_lane [[thread_index_in_simdgroup]]) {
  constexpr int tile = 64;
  constexpr int rows_per_simdgroup = 16;
  threadgroup bfloat dequantized[2 * tile * (tile + 16 / sizeof(bfloat))];
  qmm_t_nax_staged_impl<bfloat, 64, 4, bfloat, tile, tile, tile, rows_per_simdgroup, float>(
      weights, scales, nullptr, activations, output, dequantized, k, n, m, k, group, simd_group, simd_lane);
}
