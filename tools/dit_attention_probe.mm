#import "native.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

namespace {

constexpr int kHeads = 56;
constexpr int kWidth = 128;
constexpr int kQueryTile = 64;
constexpr int kKeyTile = 32;
using Clock = std::chrono::steady_clock;

double milliseconds(Clock::time_point began) {
  return std::chrono::duration<double, std::milli>(Clock::now() - began).count();
}

struct Error {
  double maximum = 0.0;
  double squared = 0.0;
  double tolerance_ratio = 0.0;
  uint64_t count = 0;

  void add(double actual, double expected) {
    const double error = std::abs(actual - expected);
    if (!std::isfinite(error)) throw std::runtime_error("Non-finite attention probe result");
    maximum = std::max(maximum, error);
    tolerance_ratio = std::max(tolerance_ratio, error / (0.02 + 0.016 * std::abs(expected)));
    squared += error * error;
    ++count;
  }

  double rmse() const { return std::sqrt(squared / count); }
  bool accepted() const { return tolerance_ratio <= 1.0 && rmse() <= 0.008; }
};

Error compare_tensors(const onyx::Tensor& candidate, const onyx::Tensor& reference) {
  Error error;
  const auto* actual = static_cast<const uint16_t*>(candidate.data());
  const auto* expected = static_cast<const uint16_t*>(reference.data());
  for (uint64_t index = 0; index < candidate.elements(); ++index) {
    error.add(onyx::bf16_to_float(actual[index]), onyx::bf16_to_float(expected[index]));
  }
  return error;
}

struct Blocks {
  std::vector<uint32_t> offsets{0};
  std::vector<uint16_t> indices;
};

Blocks fixed_blocks(int rows, int prefix, int keep_percent) {
  const int query_blocks = (rows + kQueryTile - 1) / kQueryTile;
  const int key_blocks = (rows + kKeyTile - 1) / kKeyTile;
  const int prefix_blocks = (prefix + kKeyTile - 1) / kKeyTile;
  Blocks mask;
  for (int query = 0; query < query_blocks; ++query) {
    for (int key = 0; key < key_blocks; ++key) {
      if (query * kQueryTile < prefix || key < prefix_blocks || key == key_blocks - 1 ||
          (37 * key + 23 * query) % 100 < keep_percent) {
        mask.indices.push_back(key);
      }
    }
    mask.offsets.push_back(static_cast<uint32_t>(mask.indices.size()));
  }
  return mask;
}

Error compare_cpu(const onyx::Tensor& output, const std::vector<onyx::Tensor>& qkv,
                  int rows, int prefix, const Blocks& blocks) {
  Error error;
  const auto* actual = static_cast<const uint16_t*>(output.data());
  const double masked = -std::numeric_limits<double>::infinity();
  for (int head : {0, kHeads / 2, kHeads - 1}) {
    const size_t head_offset = size_t(head) * rows * kWidth;
    const auto* q = static_cast<const uint16_t*>(qkv[0].data()) + head_offset;
    const auto* k = static_cast<const uint16_t*>(qkv[1].data()) + head_offset;
    const auto* v = static_cast<const uint16_t*>(qkv[2].data()) + head_offset;
    for (int token : {0, prefix - 1, prefix, rows / 2, rows - 1}) {
      const int query_block = token / kQueryTile;
      std::vector<double> scores(rows, masked);
      for (uint32_t position = blocks.offsets[query_block]; position < blocks.offsets[query_block + 1]; ++position) {
        const int begin = blocks.indices[position] * kKeyTile;
        for (int key = begin; key < std::min(rows, begin + kKeyTile); ++key) {
          double dot = 0;
          for (int lane = 0; lane < kWidth; ++lane) {
            dot += double(onyx::bf16_to_float(q[token * kWidth + lane])) *
                          onyx::bf16_to_float(k[key * kWidth + lane]);
          }
          scores[key] = dot / std::sqrt(kWidth);
        }
      }
      const double maximum = *std::max_element(scores.begin(), scores.end());
      double denominator = 0.0;
      std::array<double, kWidth> numerator{};
      for (int key = 0; key < rows; ++key) {
        if (scores[key] == masked) continue;
        const double weight = std::exp(scores[key] - maximum);
        denominator += weight;
        for (int lane = 0; lane < kWidth; ++lane) {
          numerator[lane] += weight * onyx::bf16_to_float(v[key * kWidth + lane]);
        }
      }
      for (int lane = 0; lane < kWidth; ++lane) {
        error.add(onyx::bf16_to_float(actual[(size_t(token) * kHeads + head) * kWidth + lane]),
                  numerator[lane] / denominator);
      }
    }
  }
  return error;
}

void print_error(const Error& error) {
  std::printf("{\"max_abs\":%.9g,\"rmse\":%.9g,\"max_tolerance_ratio\":%.9g}",
              error.maximum, error.rmse(), error.tolerance_ratio);
}

void probe(const std::string& path, int prefix, int keep_percent, bool metal_prepare) {
  id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  onyx::GraphSession session(device);
  const onyx::Tensor packed = onyx::load_tensor(path + "/packed.safetensors", "packed");
  const onyx::Tensor q_norm = onyx::load_tensor(path + "/q_norm.safetensors", "q_norm");
  const onyx::Tensor k_norm = onyx::load_tensor(path + "/k_norm.safetensors", "k_norm");
  const onyx::Tensor cosine = onyx::load_tensor(path + "/cosine.safetensors", "cosine");
  const onyx::Tensor sine = onyx::load_tensor(path + "/sine.safetensors", "sine");
  const int rows = static_cast<int>(packed.shape[0]);
  if (rows > 32768 || prefix < 1 || prefix >= rows) throw std::runtime_error("Invalid H3 capture sequence");

  auto began = Clock::now();
  const Blocks plan = fixed_blocks(rows, prefix, keep_percent);
  const double selection_ms = milliseconds(began);
  const size_t blocks_bytes = plan.indices.size() * sizeof(uint16_t);
  const size_t offsets_bytes = plan.offsets.size() * sizeof(uint32_t);
  began = Clock::now();
  onyx::DiTAttentionMask sparse;
  sparse.block_indices = [device newBufferWithBytes:plan.indices.data() length:blocks_bytes
                                           options:MTLResourceStorageModeShared];
  sparse.block_offsets = [device newBufferWithBytes:plan.offsets.data() length:offsets_bytes
                                           options:MTLResourceStorageModeShared];
  const double list_upload_ms = milliseconds(began);
  began = Clock::now();
  onyx::DiTAttentionMask dense;
  dense.boolean_rows = [device newBufferWithLength:size_t(rows) * rows options:MTLResourceStorageModeShared];
  if (!dense.boolean_rows || !sparse.block_indices || !sparse.block_offsets) {
    throw std::runtime_error("Could not allocate attention probe masks");
  }
  auto* matrix = static_cast<uint8_t*>(dense.boolean_rows.contents);
  std::memset(matrix, 0, dense.boolean_rows.length);
  for (int token = 0; token < rows; ++token) {
    const auto query = token / kQueryTile;
    for (uint32_t position = plan.offsets[query]; position < plan.offsets[query + 1]; ++position) {
      const int begin = plan.indices[position] * kKeyTile;
      std::memset(matrix + size_t(token) * rows + begin, 1, std::min(kKeyTile, rows - begin));
    }
  }
  const double dense_mask_ms = milliseconds(began);

  const auto prepare = [&](bool metal) {
    return metal ? session.metal_prepare_dit_qkv(packed, q_norm, k_norm, cosine, sine)
                 : session.prepare_dit_qkv(packed, q_norm, k_norm, &cosine, &sine);
  };
  const onyx::DiTAttentionMask grouped_mask = keep_percent == 100 ? onyx::DiTAttentionMask{} : sparse;
  Error cpu_error, dense_error, incumbent_error, preparation_error, grouped_error;
  @autoreleasepool {
    const auto input = prepare(metal_prepare);
    const auto reference = session.tiled_dit_attention(input, dense);
    const auto candidate = session.tiled_dit_attention(input, sparse);
    cpu_error = compare_cpu(candidate, input, rows, prefix, plan);
    dense_error = compare_tensors(candidate, reference);
    if (metal_prepare) {
      preparation_error = compare_tensors(candidate, session.tiled_dit_attention(prepare(false), sparse));
      grouped_error = compare_tensors(session.grouped_dit_attention(packed, q_norm, k_norm, cosine, sine, grouped_mask),
                                      candidate);
    }
    if (keep_percent == 100) {
      incumbent_error = compare_tensors(candidate, session.fused_qkv_attention(packed, q_norm, k_norm, &cosine, &sine));
    }
  }
  const bool correct = cpu_error.accepted() && dense_error.accepted() &&
                       (!metal_prepare || (preparation_error.accepted() && grouped_error.maximum == 0)) &&
                       (keep_percent != 100 || incumbent_error.accepted());
  const int key_blocks = (rows + kKeyTile - 1) / kKeyTile;
  const double density = double(plan.indices.size()) / ((plan.offsets.size() - 1) * key_blocks);
  std::printf("{\"tokens\":%d,\"prefix_tokens\":%d,\"requested_keep_percent\":%d,\"actual_density\":%.8f,"
              "\"preparation\":\"%s\","
              "\"fixed_selection_ms\":%.6f,\"block_list_upload_ms\":%.6f,\"boolean_mask_prepare_ms\":%.6f,"
              "\"mask_bytes\":%lu,\"list_bytes\":%zu,\"prepared_qkv_bytes\":%llu,\"output_bytes\":%llu,"
              "\"correct\":%s,\"cpu_reference\":",
              rows, prefix, keep_percent, density, metal_prepare ? "metal" : "mpsgraph",
              selection_ms, list_upload_ms, dense_mask_ms,
              static_cast<unsigned long>(dense.boolean_rows.length), blocks_bytes + offsets_bytes,
              packed.byte_size(), packed.byte_size() / 3, correct ? "true" : "false");
  print_error(cpu_error);
  std::printf(",\"dense_mask_comparison\":");
  print_error(dense_error);
  if (keep_percent == 100) {
    std::printf(",\"incumbent_comparison\":");
    print_error(incumbent_error);
  }
  if (metal_prepare) {
    std::printf(",\"preparation_comparison\":");
    print_error(preparation_error);
    std::printf(",\"grouped_comparison\":");
    print_error(grouped_error);
  }
  std::printf(",\"blocks\":[");
  for (int block = 0; block < 3; ++block) {
    std::printf("%s[", block ? "," : "");
    for (int slot = 0; slot < 4; ++slot) {
      @autoreleasepool {
        const bool sparse_arm = (slot == 1 || slot == 2) != (block % 2 != 0);
        began = Clock::now();
        const auto input = prepare(metal_prepare);
        const double preparation_ms = milliseconds(began);
        double gpu_ms = 0;
        session.tiled_dit_attention(input, sparse_arm ? sparse : dense, &gpu_ms);
        const double region_ms = milliseconds(began);
        std::printf("%s{\"arm\":\"%s\",\"prepare_ms\":%.6f,\"gpu_ms\":%.6f,\"region_ms\":%.6f}",
                    slot ? "," : "", sparse_arm ? "block-list" : "boolean-mask", preparation_ms, gpu_ms, region_ms);
      }
    }
    std::printf("]");
  }
  std::printf("],\"incumbent_region_ms\":[");
  @autoreleasepool {
    session.fused_qkv_attention(packed, q_norm, k_norm, &cosine, &sine);
  }
  for (int repeat = 0; repeat < 3; ++repeat) {
    @autoreleasepool {
      began = Clock::now();
      session.fused_qkv_attention(packed, q_norm, k_norm, &cosine, &sine);
      std::printf("%s%.6f", repeat ? "," : "", milliseconds(began));
    }
  }
  std::printf("]");
  if (metal_prepare) {
    for (int warmup = 0; warmup < 2; ++warmup) {
      for (bool metal : {false, true}) {
        @autoreleasepool {
          session.tiled_dit_attention(prepare(metal), sparse);
        }
      }
    }
    std::printf(",\"preparation_abba\":[");
    for (int block = 0; block < 3; ++block) {
      std::printf("%s[", block ? "," : "");
      for (int slot = 0; slot < 4; ++slot) {
        @autoreleasepool {
          const bool metal = (slot == 1 || slot == 2) != (block % 2 != 0);
          began = Clock::now();
          const auto input = prepare(metal);
          const double preparation_ms = milliseconds(began);
          session.tiled_dit_attention(input, sparse);
          std::printf("%s{\"arm\":\"%s\",\"prepare_ms\":%.6f,\"region_ms\":%.6f}",
                      slot ? "," : "", metal ? "metal" : "mpsgraph", preparation_ms, milliseconds(began));
        }
      }
      std::printf("]");
    }
    std::printf("]");
    std::printf(",\"grouping_abba\":[");
    for (int block = 0; block < 3; ++block) {
      std::printf("%s[", block ? "," : "");
      for (int slot = 0; slot < 4; ++slot) {
        @autoreleasepool {
          const bool grouped = (slot == 1 || slot == 2) != (block % 2 != 0);
          began = Clock::now();
          double gpu_ms = 0;
          if (grouped) {
            session.grouped_dit_attention(packed, q_norm, k_norm, cosine, sine, grouped_mask, &gpu_ms);
          } else if (keep_percent == 100) {
            session.fused_qkv_attention(packed, q_norm, k_norm, &cosine, &sine);
          } else {
            session.tiled_dit_attention(prepare(true), sparse);
          }
          const char* arm = grouped ? "groups-of-seven" : keep_percent == 100 ? "mpsgraph-dense" : "all-heads";
          std::printf("%s{\"arm\":\"%s\",\"region_ms\":%.6f",
                      slot ? "," : "", arm, milliseconds(began));
          if (grouped) std::printf(",\"grouped_gpu_ms\":%.6f", gpu_ms);
          std::printf("}");
        }
      }
      std::printf("]");
    }
    std::printf("]");
  }
  std::printf("}\n");
  if (!correct) throw std::runtime_error("Attention probe exceeded its error bounds");
}

}  // namespace

int main(int argc, char** argv) {
  @autoreleasepool {
    try {
      const bool metal_prepare = argc == 5 && std::string_view(argv[4]) == "metal";
      if (argc != 4 && !metal_prepare) {
        throw std::runtime_error("Usage: onyx-dit-attention-probe CAPTURE PREFIX_TOKENS KEEP_PERCENT [metal]");
      }
      const int keep = std::stoi(argv[3]);
      if (keep < 1 || keep > 100) throw std::runtime_error("Keep percent must be in [1, 100]");
      probe(argv[1], std::stoi(argv[2]), keep, metal_prepare);
      return 0;
    } catch (const std::exception& error) {
      std::fprintf(stderr, "%s\n", error.what());
      return 1;
    }
  }
}
