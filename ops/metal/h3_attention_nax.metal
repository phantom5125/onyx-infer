#define ONYX_ATTENTION_BLOCK_LIST
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/attn/kernels/steel_attention_nax.h"

instantiate_kernel("onyx_h3_attention_nax_64x32", attention_nax,
                   bfloat, 64, 32, 128, 128, 4, 1, bool, float);

namespace {

float rms_inverse(float sum) {
  return metal::rsqrt(metal::simd_sum(sum) / 128.0f + float(bfloat(1.0e-5f)));
}

float normalize(const device bfloat* source, const device bfloat* weights, uint index, float inverse) {
  // Match the graph's intermediate BF16 boundary between RMSNorm and RoPE.
  return float(bfloat(float(source[index]) * inverse * float(weights[index])));
}

bfloat rotate(const device bfloat* source, const device bfloat* weights,
              const device bfloat* cosine, const device bfloat* sine, uint index, float inverse) {
  const float value = normalize(source, weights, index, inverse);
  if (index >= 96) return bfloat(value);
  const uint other = index < 48 ? index + 48 : index - 48;
  const float rotated = (index < 48 ? -1.0f : 1.0f) * normalize(source, weights, other, inverse);
  return bfloat(value * float(cosine[index]) + rotated * float(sine[index]));
}

} // namespace

[[kernel]] void onyx_h3_prepare_qkv(
    const device bfloat* packed [[buffer(0)]],
    const device bfloat* q_weights [[buffer(1)]],
    const device bfloat* k_weights [[buffer(2)]],
    const device bfloat* cosine [[buffer(3)]],
    const device bfloat* sine [[buffer(4)]],
    device bfloat* q [[buffer(5)]],
    device bfloat* k [[buffer(6)]],
    device bfloat* v [[buffer(7)]],
    constant uint2& range [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint token = group.x * 4 + warp;
  const uint rows = range.x;
  if (token >= rows) return;
  const device bfloat* in_q = packed + (token * 56 + range.y + group.y) * 384;
  const device bfloat* in_k = in_q + 128;
  const device bfloat* in_v = in_k + 128;
  const uint output = (group.y * rows + token) * 128;
  cosine += token * 96;
  sine += token * 96;

  float q_sum = 0.0f, k_sum = 0.0f;
  for (uint index = lane; index < 128; index += 32) {
    const float q_value = float(in_q[index]), k_value = float(in_k[index]);
    q_sum += q_value * q_value;
    k_sum += k_value * k_value;
  }
  const float q_inverse = rms_inverse(q_sum), k_inverse = rms_inverse(k_sum);
  for (uint index = lane; index < 128; index += 32) {
    q[output + index] = rotate(in_q, q_weights, cosine, sine, index, q_inverse);
    k[output + index] = rotate(in_k, k_weights, cosine, sine, index, k_inverse);
    v[output + index] = in_v[index];
  }
}
