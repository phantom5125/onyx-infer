#import "native.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <random>
#include <vector>

// Synthetic DiT-block profiler: drives the exact engine op sequence of one
// transformer block at production shapes (m=1024, hidden 5376, ffn 14336,
// 56x128 attention) through GraphSession, and reports the per-op wall-time
// table from session.profile_json(). Perf evidence only: random nibbles.
namespace {

constexpr uint32_t kHidden = 5376;
constexpr uint32_t kFfn = 14336;
constexpr uint32_t kRows = 1024;
constexpr uint32_t kHeadsDim = 128;

struct TensorSpec {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  size_t bytes;
  uint64_t begin;
};

}  // namespace

int main() {
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) { std::fprintf(stderr, "no device\n"); return 1; }
    onyx::GraphSession session(device);
    if (std::getenv("ONYX_PROFILE")) session.enable_profiling(true);

    std::mt19937 rng(3);
    std::vector<TensorSpec> specs;
    size_t data_bytes = 0;
    auto add_q4 = [&](const std::string& name, uint32_t n, uint32_t k) {
      const size_t packed = size_t(n) * k / 2;
      const size_t scales = size_t(n) * (k / 64) * 4;
      specs.push_back({name, "Q4S64", {n, k}, packed + scales, data_bytes});
      data_bytes += packed + scales;
    };
    auto add_f16 = [&](const std::string& name, uint32_t count) {
      specs.push_back({name, "F16", {count}, size_t(count) * 2, data_bytes});
      data_bytes += size_t(count) * 2;
    };
    add_q4("b.attn.qkv_proj.weight", 3 * 56 * kHeadsDim, kHidden);
    add_q4("b.attn.out_proj.weight", kHidden, 56 * kHeadsDim);  // attention output is 7168-wide
    add_q4("b.mlp.fc1.weight", 2 * kFfn, kHidden);
    add_q4("b.mlp.fc2.weight", kHidden, kFfn);
    add_f16("b.attn.q_norm.weight", kHeadsDim);
    add_f16("b.attn.k_norm.weight", kHeadsDim);
    add_f16("b.norm1.weight", kHidden);
    add_f16("b.norm2.weight", kHidden);
    add_f16("mod.scale", kHidden);
    add_f16("mod.shift", kHidden);

    // Assemble the WeightStore file: [8B json length][json][tensor bytes].
    NSMutableDictionary* json_specs = [NSMutableDictionary dictionary];
    std::vector<uint8_t> data(data_bytes, 0);
    std::mt19937 fill(5);
    for (auto& spec : specs) {
      if (spec.dtype == "Q4S64") {
        for (size_t index = 0; index + 1 < spec.bytes; index += 2) {
          data[spec.begin + index] = uint8_t(fill() % 16);
          data[spec.begin + index + 1] = uint8_t(fill() % 16);
        }
        // scales region: positive floats
        const size_t scales_begin = spec.begin + (size_t(spec.shape[0]) * spec.shape[1] / 2);
        float* scale_data = reinterpret_cast<float*>(data.data() + scales_begin);
        for (size_t index = 0; index < size_t(spec.shape[1]) / 64 * spec.shape[0]; ++index) scale_data[index] = 0.01f;
      } else {
        __fp16* values = reinterpret_cast<__fp16*>(data.data() + spec.begin);
        for (size_t index = 0; index < spec.bytes / 2; ++index) values[index] = __fp16(0.5f + 0.01f * float(fill() % 8));
      }
      uint64_t packed_end = spec.begin + spec.bytes;
      uint64_t scale_begin = spec.begin, scale_end = spec.begin;
      if (spec.dtype == "Q4S64") {
        packed_end = spec.begin + size_t(spec.shape[0]) * spec.shape[1] / 2;
        scale_begin = packed_end;
        scale_end = spec.begin + spec.bytes;
      }
      NSMutableDictionary* entry = [NSMutableDictionary dictionary];
      entry[@"name"] = [NSString stringWithUTF8String:spec.name.c_str()];
      entry[@"dtype"] = [NSString stringWithUTF8String:spec.dtype.c_str()];
      entry[@"data_offsets"] = @[@(uint64_t(spec.begin)), @(packed_end)];
      entry[@"scale_offsets"] = @[@(scale_begin), @(scale_end)];
      json_specs[entry[@"name"]] = entry;
    }
    // rewrite shapes with real values (JSON arrays of numbers)
    for (size_t index = 0; index < specs.size(); ++index) {
      NSMutableArray* shape = [NSMutableArray array];
      for (int64_t dim : specs[index].shape) [shape addObject:@(dim)];
      json_specs[[NSString stringWithUTF8String:specs[index].name.c_str()]][@"shape"] = shape;
    }
    NSData* json = [NSJSONSerialization dataWithJSONObject:json_specs options:0 error:nil];
    const std::string store_path = std::string(NSTemporaryDirectory().UTF8String) + "onyx-dit-block-profile.bin";
    {
      std::ofstream out(store_path, std::ios::binary);
      const uint64_t length = json.length;
      out.write(reinterpret_cast<const char*>(&length), 8);
      out.write(static_cast<const char*>(json.bytes), json.length);
      out.write(reinterpret_cast<const char*>(data.data()), data.size());
    }
    onyx::WeightStore store(store_path, getenv("ONYX_RESIDENT") ? true : false);

    // Activations.
    std::vector<uint16_t> activation(size_t(kRows) * kHidden);
    {
      std::normal_distribution<float> normal(0.0f, 0.2f);
      for (auto& value : activation) {
        const __fp16 half = __fp16(normal(rng));
        value = *reinterpret_cast<const uint16_t*>(&half);
      }
    }
    auto activation_buffer = [device newBufferWithBytes:activation.data() length:activation.size() * 2 options:MTLResourceStorageModeShared];
    onyx::Tensor x{activation_buffer, {kRows, kHidden}, MPSDataTypeFloat16};

    // ONYX_DIT_VERIFY=1: same input through the per-op sequence and the fused
    // graph (rope + table-gather modulation active, mixed modalities), report
    // per-block error.
    if (std::getenv("ONYX_DIT_VERIFY")) {
      const size_t mod_count = size_t(kRows) * kHidden;
      // Modulation table [modality][part][hidden], part order
      // shift_msa/scale_msa/gate_msa/shift_mlp/scale_mlp/gate_mlp. Modalities
      // 0 and 1 carry different random values so a wrong gather index shows up.
      std::mt19937_64 local(97);
      std::uniform_real_distribution<float> shift_spread(-0.2f, 0.2f);
      std::uniform_real_distribution<float> scale_spread(-0.2f, 0.2f);
      std::uniform_real_distribution<float> gate_spread(0.9f, 1.1f);
      std::vector<uint16_t> table(size_t(3) * 6 * kHidden);
      for (uint32_t modality = 0; modality < 2; ++modality) {
        for (uint32_t part = 0; part < 6; ++part) {
          // Column-constant per (modality, part): keeps the per-op reference
          // simple while modality values still differ.
          const float fill = (part == 2 || part == 5) ? gate_spread(local)
              : (part == 1 || part == 4) ? scale_spread(local) : shift_spread(local);
          const __fp16 half = __fp16(fill);
          const uint16_t bits = *reinterpret_cast<const uint16_t*>(&half);
          std::fill(table.begin() + (size_t(modality) * 6 + part) * kHidden,
                    table.begin() + (size_t(modality) * 6 + part + 1) * kHidden, bits);
        }
      }
      id<MTLBuffer> table_buffer = [device newBufferWithBytes:table.data() length:table.size() * 2 options:MTLResourceStorageModeShared];
      const onyx::Tensor modulation_table{table_buffer, {3, 6, kHidden}, MPSDataTypeFloat16};
      // Mixed modalities: alternate text/image rows like dit.mm does.
      std::vector<int32_t> modalities(kRows);
      for (uint32_t row = 0; row < kRows; ++row) modalities[row] = row % 2;
      id<MTLBuffer> indices_buffer = [device newBufferWithBytes:modalities.data() length:modalities.size() * 4 options:MTLResourceStorageModeShared];
      const onyx::Tensor indices{indices_buffer, {kRows, 1}, MPSDataTypeInt32};
      // CPU slice of the table for the per-op reference (mirrors modulation_parts).
      auto slice_parts = [&](uint32_t part) {
        std::vector<uint16_t> values(mod_count);
        for (uint32_t row = 0; row < kRows; ++row) {
          const uint16_t source = table[(size_t(modalities[row]) * 6 + part) * kHidden];
          std::fill(values.begin() + size_t(row) * kHidden, values.begin() + size_t(row + 1) * kHidden, source);
        }
        id<MTLBuffer> buffer = [device newBufferWithBytes:values.data() length:values.size() * 2 options:MTLResourceStorageModeShared];
        return onyx::Tensor{buffer, {kRows, kHidden}, MPSDataTypeFloat16};
      };
      const onyx::Tensor shift_msa = slice_parts(0);
      const onyx::Tensor scale_msa = slice_parts(1);
      const onyx::Tensor gate_msa = slice_parts(2);
      const onyx::Tensor shift_mlp = slice_parts(3);
      const onyx::Tensor scale_mlp = slice_parts(4);
      const onyx::Tensor gate_mlp = slice_parts(5);
      // rope angles: arbitrary but deterministic smooth values.
      std::vector<float> cosine_values(size_t(kRows) * 96);
      std::vector<float> sine_values(size_t(kRows) * 96);
      for (uint32_t row = 0; row < kRows; ++row) {
        for (uint32_t index = 0; index < 96; ++index) {
          const double angle = 0.01 * row * std::pow(0.9, index / 12.0);
          cosine_values[size_t(row) * 96 + index] = std::cos(angle);
          sine_values[size_t(row) * 96 + index] = std::sin(angle);
        }
      }
      auto angle_tensor = [&](const std::vector<float>& values) {
        std::vector<uint16_t> half_values(values.size());
        for (size_t index = 0; index < values.size(); ++index) {
          const __fp16 half = __fp16(values[index]);
          half_values[index] = *reinterpret_cast<const uint16_t*>(&half);
        }
        id<MTLBuffer> buffer = [device newBufferWithBytes:half_values.data() length:half_values.size() * 2 options:MTLResourceStorageModeShared];
        return onyx::Tensor{buffer, {1, 1, kRows, 96}, MPSDataTypeFloat16};
      };
      const onyx::Tensor cosine_angle = angle_tensor(cosine_values);
      const onyx::Tensor sine_angle = angle_tensor(sine_values);
      id<MTLBuffer> snapshot = [device newBufferWithBytes:x.buffer.contents length:x.buffer.length options:MTLResourceStorageModeShared];
      const onyx::Tensor x0{snapshot, x.shape, x.dtype};

      onyx::Tensor h1 = session.modulated_rms_norm(x, store.tensor("b.norm1.weight"), scale_msa, shift_msa, 1e-5);
      onyx::Tensor qkv = session.linear(store, "b.attn.qkv_proj", h1);
      onyx::Tensor attended = session.fused_qkv_attention(qkv, store.tensor("b.attn.q_norm.weight"),
                                                          store.tensor("b.attn.k_norm.weight"), &cosine_angle, &sine_angle);
      onyx::Tensor projected = session.linear(store, "b.attn.out_proj", attended);
      onyx::Tensor x1 = session.gated_residual(x, projected, gate_msa);
      onyx::Tensor h2 = session.modulated_rms_norm(x1, store.tensor("b.norm2.weight"), scale_mlp, shift_mlp, 1e-5);
      onyx::Tensor hidden = session.linear(store, "b.mlp.fc1", h2);
      onyx::Tensor mlp_out = session.linear(store, "b.mlp.fc2", session.gated_activation(hidden));
      const onyx::Tensor per_op = session.gated_residual(x1, mlp_out, gate_mlp);

      onyx::Tensor b = session.fused_dit_block(store, "b.", x0,
                                               store.tensor("b.norm1.weight"), store.tensor("b.norm2.weight"),
                                               modulation_table, indices, &cosine_angle, &sine_angle);
      const __fp16* left = static_cast<const __fp16*>(per_op.buffer.contents);
      const __fp16* right = static_cast<const __fp16*>(b.buffer.contents);
      double max_abs = 0.0;
      double max_rel = 0.0;
      double ref_max = 0.0;
      for (size_t index = 0; index < mod_count; ++index) {
        const double left_value = float(left[index]);
        const double right_value = float(right[index]);
        ref_max = std::max(ref_max, std::abs(left_value));
        max_abs = std::max(max_abs, std::abs(left_value - right_value));
        if (std::abs(left_value) > 1e-6) max_rel = std::max(max_rel, std::abs(left_value - right_value) / std::abs(left_value));
      }
      std::printf("VERIFY per_op_vs_fused max_abs=%.6f max_rel=%.6f ref_max=%.4f elements=%zu\n",
                  max_abs, max_rel, ref_max, mod_count);
      return 0;
    }

    // ONYX_DIT_FUSED=1 drives the whole-block MPSGraph (same recipe as the
    // dit.mm fused path): a table with zero shift/scale rows and gate rows of
    // one degenerates modulated_rms_norm to rms_norm and the residual to a
    // plain add.
    const bool fused_block = std::getenv("ONYX_DIT_FUSED") != nullptr;
    onyx::Tensor modulation_table{nil, {3, 6, kHidden}, MPSDataTypeFloat16};
    onyx::Tensor indices{nil, {kRows, 1}, MPSDataTypeInt32};
    if (fused_block) {
      std::vector<uint16_t> table(size_t(3) * 6 * kHidden);
      for (uint32_t modality = 0; modality < 3; ++modality) {
        for (uint32_t part = 0; part < 6; ++part) {
          const bool is_gate = part == 2 || part == 5;
          const __fp16 half = __fp16(is_gate ? 1.0f : 0.0f);
          std::fill(table.begin() + (size_t(modality) * 6 + part) * kHidden,
                    table.begin() + (size_t(modality) * 6 + part + 1) * kHidden,
                    *reinterpret_cast<const uint16_t*>(&half));
        }
      }
      id<MTLBuffer> table_buffer = [device newBufferWithBytes:table.data() length:table.size() * 2 options:MTLResourceStorageModeShared];
      modulation_table.buffer = table_buffer;
      std::vector<int32_t> modalities(kRows, 0);
      id<MTLBuffer> indices_buffer = [device newBufferWithBytes:modalities.data() length:modalities.size() * 4 options:MTLResourceStorageModeShared];
      indices.buffer = indices_buffer;
    }

    // One block, matching dit.mm's sequence exactly (rms_norm + elementwise
    // modulation, qkv_attention, mlp with gated silu).
    auto run_block = [&]() {
      if (fused_block) {
        x = session.fused_dit_block(store, "b.", x,
                                    store.tensor("b.norm1.weight"), store.tensor("b.norm2.weight"),
                                    modulation_table, indices, nullptr, nullptr);
        return;
      }
      onyx::Tensor h = session.rms_norm(x, store.tensor("b.norm1.weight"), 1e-5);
      onyx::Tensor fused = session.linear(store, "b.attn.qkv_proj", h);
      onyx::Tensor attended = session.fused_qkv_attention(fused, store.tensor("b.attn.q_norm.weight"),
                                                          store.tensor("b.attn.k_norm.weight"), nullptr, nullptr);
      onyx::Tensor projected = session.linear(store, "b.attn.out_proj", attended);
      x = session.add(x, projected);
      h = session.rms_norm(x, store.tensor("b.norm2.weight"), 1e-5);
      onyx::Tensor hidden = session.linear(store, "b.mlp.fc1", h);
      onyx::Tensor gate = session.slice(hidden, 1, 0, hidden.shape[1] / 2);
      onyx::Tensor up = session.slice(hidden, 1, hidden.shape[1] / 2, hidden.shape[1] / 2);
      onyx::Tensor mlp_out = session.linear(store, "b.mlp.fc2", session.multiply(session.silu(gate), up));
      x = session.add(x, mlp_out);
    };

    for (int warm = 0; warm < 3; ++warm) run_block();
    const auto began = std::chrono::steady_clock::now();
    for (int iteration = 0; iteration < 10; ++iteration) run_block();
    const double block_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count() / 10.0;
    std::printf("block median-ish: %.2f ms | extrapolated over 50 blocks x 6 steps: %.1f s\n",
        block_ms, block_ms * 50 * 6 / 1000.0);
    std::printf("%s\n", session.profile_json().c_str());
    std::remove(store_path.c_str());
    return 0;
  }
}
