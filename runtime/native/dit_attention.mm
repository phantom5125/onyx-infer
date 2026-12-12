#import "native.hpp"

#include "ops/metal/mlx_root/mlx/backend/metal/kernels/steel/attn/params.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace onyx {
namespace {

constexpr int kQueryTile = 64;
constexpr int kKeyTile = 32;
constexpr int kHeads = 56;
constexpr int kHeadWidth = 128;
constexpr int kChannels = kHeads * kHeadWidth;
constexpr int kHeadsPerDispatch = 7;
static_assert(kHeads % kHeadsPerDispatch == 0);

bool nearby(int q_begin, int q_end, int k_begin, int k_end, int width, int radius) {
  for (int q_row = q_begin / width; q_row <= q_end / width; ++q_row) {
    const int q_left = std::max(0, q_begin - q_row * width);
    const int q_right = std::min(width - 1, q_end - q_row * width);
    for (int k_row = k_begin / width; k_row <= k_end / width; ++k_row) {
      if (std::abs(q_row - k_row) > radius) continue;
      const int k_left = std::max(0, k_begin - k_row * width);
      const int k_right = std::min(width - 1, k_end - k_row * width);
      if (q_left <= k_right + radius && k_left <= q_right + radius) return true;
    }
  }
  return false;
}

}  // namespace

DiTAttentionMask spatial_dit_attention_mask(id<MTLDevice> device, int prefix,
                                             int height, int width, int radius) {
  const int image_tokens = height * width;
  const int rows = prefix + image_tokens;
  const int query_blocks = (rows + kQueryTile - 1) / kQueryTile;
  const int key_blocks = (rows + kKeyTile - 1) / kKeyTile;
  std::vector<uint32_t> offsets{0};
  std::vector<uint16_t> indices;
  for (int query = 0; query < query_blocks; ++query) {
    const int q_begin = query * kQueryTile - prefix;
    const int q_end = std::min(image_tokens - 1, q_begin + kQueryTile - 1);
    for (int key = 0; key < key_blocks; ++key) {
      const int k_begin = key * kKeyTile - prefix;
      const int k_end = std::min(image_tokens - 1, k_begin + kKeyTile - 1);
      // Conditioning rows keep full context. Image rows also see a fixed grid
      // of global key tiles in addition to their local rectangle.
      const int anchor = 3 * (k_begin / width) + 5 * ((k_begin % width) / kKeyTile);
      if (q_begin < 0 || k_begin < 0 || key == key_blocks - 1 || anchor % 16 == 0 ||
          nearby(q_begin, q_end, k_begin, k_end, width, radius)) {
        indices.push_back(static_cast<uint16_t>(key));
      }
    }
    offsets.push_back(static_cast<uint32_t>(indices.size()));
  }
  DiTAttentionMask mask;
  mask.block_indices = [device newBufferWithBytes:indices.data() length:indices.size() * sizeof(uint16_t)
                                           options:MTLResourceStorageModeShared];
  mask.block_offsets = [device newBufferWithBytes:offsets.data() length:offsets.size() * sizeof(uint32_t)
                                           options:MTLResourceStorageModeShared];
  if (!mask.block_indices || !mask.block_offsets) throw std::runtime_error("Could not allocate H3 block list");
  mask.density = double(indices.size()) / (query_blocks * key_blocks);
  return mask;
}

id<MTLLibrary> GraphSession::load_dit_attention_library() {
  if (!dit_attention_library_) {
    NSError* error = nil;
    dit_attention_library_ = [queue_.device newLibraryWithURL:[NSURL fileURLWithPath:@ONYX_Q4_METALLIB]
                                                       error:&error];
    if (!dit_attention_library_) {
      throw std::runtime_error(std::string("Could not load the H3 attention library: ") +
                               (error.localizedDescription.UTF8String ?: "unknown error"));
    }
  }
  return dit_attention_library_;
}

std::vector<Tensor> GraphSession::metal_prepare_dit_qkv(const Tensor& qkv, const Tensor& q_weight,
                                                       const Tensor& k_weight, const Tensor& cosine,
                                                       const Tensor& sine, uint32_t head_start,
                                                       uint32_t head_count) {
  if (qkv.shape.size() != 2 || qkv.shape[1] != 3 * kChannels || qkv.shape[0] < 1 || qkv.shape[0] > 32768 ||
      head_count == 0 || head_count > kHeads || head_start > kHeads - head_count) {
    throw std::runtime_error("Expected a packed H3 DiT QKV matrix");
  }
  const auto rows = static_cast<uint32_t>(qkv.shape[0]);
  const std::vector<int64_t> norm_shape{kHeadWidth};
  const std::vector<int64_t> rope_shape{1, 1, rows, 96};
  const std::array<const Tensor*, 5> inputs{&qkv, &q_weight, &k_weight, &cosine, &sine};
  if (q_weight.shape != norm_shape || k_weight.shape != norm_shape || cosine.shape != rope_shape ||
      sine.shape != rope_shape || std::any_of(inputs.begin(), inputs.end(), [](const Tensor* input) {
        return input->dtype != MPSDataTypeBFloat16;
      })) {
    throw std::runtime_error("Metal H3 QKV preparation needs BF16 norms and rotary tables");
  }
  id<MTLDevice> device = queue_.device;
  if (!dit_prepare_pipeline_) {
    NSError* error = nil;
    id<MTLFunction> function = [load_dit_attention_library() newFunctionWithName:@"onyx_h3_prepare_qkv"];
    if (!function) throw std::runtime_error("Could not load the Metal H3 QKV preparation kernel");
    dit_prepare_pipeline_ = [device newComputePipelineStateWithFunction:function error:&error];
    if (!dit_prepare_pipeline_) {
      throw std::runtime_error(std::string("Could not build the H3 QKV preparation pipeline: ") +
                               (error.localizedDescription.UTF8String ?: "unknown error"));
    }
  }
  std::vector<Tensor> outputs(3, Tensor{nil, {1, head_count, rows, kHeadWidth}, MPSDataTypeBFloat16});
  const NSUInteger bytes = outputs.front().byte_size();
  if (graph_batch_) {
    // The prepare and attention encoders use the same tracked resource on one queue.
    // Reuse it across DiT blocks without keeping one full QKV allocation per in-flight block.
    if (!dit_prepared_qkv_ || dit_prepared_qkv_.length != 3 * bytes) {
      dit_prepared_qkv_ = [device newBufferWithLength:3 * bytes
                                             options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeTracked];
      if (!dit_prepared_qkv_) throw std::runtime_error("Could not allocate H3 QKV scratch");
    }
    for (NSUInteger index = 0; index < outputs.size(); ++index) {
      outputs[index].buffer = dit_prepared_qkv_;
      outputs[index].byte_offset = index * bytes;
    }
  } else {
    for (Tensor& output : outputs) {
      output.buffer = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
      if (!output.buffer) throw std::runtime_error("Could not allocate prepared H3 QKV");
    }
  }
  id<MTLCommandBuffer> command = graph_batch_ ? graph_batch_.rootCommandBuffer : [queue_ commandBuffer];
  id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
  if (!encoder) throw std::runtime_error("Could not encode H3 QKV preparation");
  [encoder setComputePipelineState:dit_prepare_pipeline_];
  for (NSUInteger index = 0; index < inputs.size(); ++index) {
    const Tensor& input = *inputs[index];
    [encoder setBuffer:input.buffer offset:input.byte_offset atIndex:index];
  }
  for (NSUInteger index = 0; index < outputs.size(); ++index) {
    [encoder setBuffer:outputs[index].buffer offset:outputs[index].byte_offset atIndex:(inputs.size() + index)];
  }
  const std::array<uint32_t, 2> range{rows, head_start};
  [encoder setBytes:range.data() length:sizeof(range) atIndex:8];
  [encoder dispatchThreadgroups:MTLSizeMake((rows + 3) / 4, head_count, 1)
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  [encoder endEncoding];
  if (!graph_batch_) {
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted) {
      throw std::runtime_error(std::string("H3 QKV preparation failed: ") +
                               (command.error.localizedDescription.UTF8String ?: "unknown error"));
    }
  }
  return outputs;
}

void GraphSession::encode_dit_attention(id<MTLCommandBuffer> command, const std::vector<Tensor>& qkv,
                                        const DiTAttentionMask& mask, const Tensor& output, uint32_t head_start) {
  if (!nax_available() || qkv.size() != 3 || qkv[0].shape.size() != 4) {
    throw std::runtime_error("Tiled H3 attention needs Apple10 and three prepared tensors");
  }
  const int heads = static_cast<int>(qkv[0].shape[1]);
  const int rows = static_cast<int>(qkv[0].shape[2]);
  const std::vector<int64_t> shape{1, heads, rows, kHeadWidth};
  for (const Tensor& input : qkv) {
    if (rows < 1 || input.shape != shape || input.dtype != MPSDataTypeBFloat16) {
      throw std::runtime_error("Expected three BF16 H3 attention tensors with shape [1, heads, tokens, 128]");
    }
  }
  const bool align_q = rows % kQueryTile == 0;
  const bool align_k = rows % kKeyTile == 0;
  const bool boolean_mask = mask.boolean_rows != nil;
  const bool block_list = mask.block_offsets != nil;
  if ((block_list && boolean_mask) || (block_list != (mask.block_indices != nil))) {
    throw std::runtime_error("Tiled H3 attention requires a single mask type");
  }
  const uint32_t key = (align_q ? 1u : 0u) | (align_k ? 2u : 0u) |
                       (boolean_mask ? 4u : 0u) | (block_list ? 8u : 0u);
  id<MTLDevice> device = queue_.device;
  id<MTLComputePipelineState> pipeline = dit_attention_pipelines_[key];
  if (!pipeline) {
    NSError* error = nil;
    id<MTLLibrary> library = load_dit_attention_library();
    MTLFunctionConstantValues* constants = [MTLFunctionConstantValues new];
    [constants setConstantValue:&align_q type:MTLDataTypeBool atIndex:200];
    [constants setConstantValue:&align_k type:MTLDataTypeBool atIndex:201];
    [constants setConstantValue:&boolean_mask type:MTLDataTypeBool atIndex:300];
    const bool disabled = false;
    for (NSUInteger index = 301; index <= 303; ++index) {
      [constants setConstantValue:&disabled type:MTLDataTypeBool atIndex:index];
    }
    const int window = -1;
    [constants setConstantValue:&window type:MTLDataTypeInt atIndex:304];
    [constants setConstantValue:&block_list type:MTLDataTypeBool atIndex:305];
    id<MTLFunction> function = [library newFunctionWithName:@"onyx_h3_attention_nax_64x32"
                                            constantValues:constants error:&error];
    if (!function) {
      throw std::runtime_error(std::string("Could not specialize the H3 attention kernel: ") +
                               (error.localizedDescription.UTF8String ?: "unknown error"));
    }
    pipeline = [device newComputePipelineStateWithFunction:function error:&error];
    if (!pipeline) {
      throw std::runtime_error(std::string("Could not build the H3 attention pipeline: ") +
                               (error.localizedDescription.UTF8String ?: "unknown error"));
    }
    dit_attention_pipelines_[key] = pipeline;
  }

  const int64_t head_stride = rows * kHeadWidth;
  const int64_t elements = heads * head_stride;
  const mlx::steel::AttnParams params{
      1, heads, kHeadWidth, rows, rows, 1, float(1.0 / std::sqrt(double(kHeadWidth))),
      (rows + kQueryTile - 1) / kQueryTile, (rows + kKeyTile - 1) / kKeyTile,
      rows / kQueryTile, rows / kKeyTile, rows % kQueryTile, rows % kKeyTile, 0,
      {elements, head_stride, kHeadWidth}, {elements, head_stride, kHeadWidth}, {elements, head_stride, kHeadWidth},
      {int64_t(rows) * kChannels, kHeadWidth, kChannels}};
  id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
  if (!encoder) throw std::runtime_error("Could not encode tiled H3 attention");
  [encoder setComputePipelineState:pipeline];
  for (NSUInteger index = 0; index < qkv.size(); ++index) {
    [encoder setBuffer:qkv[index].buffer offset:qkv[index].byte_offset atIndex:index];
  }
  [encoder setBuffer:output.buffer offset:output.byte_offset + head_start * kHeadWidth * sizeof(uint16_t) atIndex:3];
  [encoder setBytes:&params length:sizeof(params) atIndex:4];
  if (boolean_mask) {
    const mlx::steel::AttnMaskParams strides{{0, 0, rows}};
    [encoder setBytes:&strides length:sizeof(strides) atIndex:5];
    [encoder setBuffer:mask.boolean_rows offset:0 atIndex:6];
  }
  if (block_list) {
    [encoder setBuffer:mask.block_offsets offset:0 atIndex:9];
    [encoder setBuffer:mask.block_indices offset:0 atIndex:10];
  }
  [encoder dispatchThreadgroups:MTLSizeMake(params.NQ, heads, 1)
           threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
  [encoder endEncoding];
}

Tensor GraphSession::tiled_dit_attention(const std::vector<Tensor>& qkv, const DiTAttentionMask& mask,
                                        double* gpu_ms) {
  if (qkv.size() != 3 || qkv[0].shape.size() != 4 || qkv[0].shape[1] != kHeads || (gpu_ms && graph_batch_)) {
    throw std::runtime_error("Tiled H3 attention needs all heads and standalone GPU timing");
  }
  Tensor output{nil, {qkv[0].shape[2], kChannels}, MPSDataTypeBFloat16};
  output.buffer = [queue_.device newBufferWithLength:output.byte_size() options:MTLResourceStorageModeShared];
  if (!output.buffer) throw std::runtime_error("Could not allocate tiled H3 attention output");
  id<MTLCommandBuffer> command = graph_batch_ ? graph_batch_.rootCommandBuffer : [queue_ commandBuffer];
  encode_dit_attention(command, qkv, mask, output, 0);
  if (!graph_batch_) {
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted) {
      throw std::runtime_error(std::string("Tiled H3 attention failed: ") +
                               (command.error.localizedDescription.UTF8String ?: "unknown error"));
    }
    if (gpu_ms) *gpu_ms = (command.GPUEndTime - command.GPUStartTime) * 1000.0;
  }
  return output;
}

Tensor GraphSession::grouped_dit_attention(const Tensor& qkv, const Tensor& q_weight, const Tensor& k_weight,
                                           const Tensor& cosine, const Tensor& sine, const DiTAttentionMask& mask,
                                           double* gpu_ms) {
  if (qkv.shape.size() != 2 || (gpu_ms && graph_batch_)) {
    throw std::runtime_error("Grouped H3 attention needs packed QKV and standalone GPU timing");
  }
  Tensor output{nil, {qkv.shape[0], kChannels}, MPSDataTypeBFloat16};
  const NSUInteger bytes = output.byte_size();
  if (!dit_attention_output_ || dit_attention_output_.length != bytes) {
    dit_attention_output_ = [queue_.device newBufferWithLength:bytes
                        options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeTracked];
    if (!dit_attention_output_) throw std::runtime_error("Could not allocate H3 attention output scratch");
  }
  output.buffer = dit_attention_output_;
  const bool standalone = !graph_batch_;
  if (standalone) begin_graph_batch();
  id<MTLCommandBuffer> command = graph_batch_.rootCommandBuffer;
  // All groups share one tracked QKV buffer. Each attention encoder reads its group
  // before the next preparation writes that buffer on the same command queue.
  for (uint32_t first = 0; first < kHeads; first += kHeadsPerDispatch) {
    const auto prepared = metal_prepare_dit_qkv(qkv, q_weight, k_weight, cosine, sine, first, kHeadsPerDispatch);
    encode_dit_attention(command, prepared, mask, output, first);
  }
  if (standalone) {
    finish_graph_batch();
    if (gpu_ms) *gpu_ms = (command.GPUEndTime - command.GPUStartTime) * 1000.0;
  }
  return output;
}

}  // namespace onyx
