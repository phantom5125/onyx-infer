#import "native.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <string_view>
#include <vector>

// Compare the Q4 linear paths on real packed weights through the engine entry point.
//
//   onyx-q4-path-compare <pack> <layer prefix> [rows] [--exact|--paired-exact|--paired-serial]
//
// --paired-exact compares the staged FP32-scale kernel with MPSGraph in rotating
// blocks and writes JSON. --paired-serial compares streaming MPSGraph reads
// with retained scales against reuse of the serial weight and scale buffers.
// The other modes print a three-way comparison.
// For MPSGraph with the FP32 dequantization, MPSGraph with the transpose moved off the
// weight (ONYX_Q4_GRAPH=f32-t), and the neural-accelerator kernel (ONYX_Q4_LINEAR=nax), it
// prints the median call time, whether the outputs match the first path bit for bit, and
// the error against FP64 reference products on a sample of outputs.
namespace {

struct Config {
  const char* mode;
  const char* graph;
  bool exact = false;
};

double median_milliseconds(std::vector<double> samples) {
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

// Use separate streaming stores so A's cached scales cannot prevent B's
// serial reads. The NAX comparison instead shares a resident projection.
int paired_exact(onyx::GraphSession& session, onyx::WeightStore& store, const std::string& prefix,
                 const onyx::Tensor& x, uint32_t n, uint32_t k, onyx::WeightStore* serial = nullptr) {
  setenv("ONYX_Q4_LINEAR", "mpsgraph", 1);
  unsetenv("ONYX_Q4_GRAPH");
  const auto run = [&](bool candidate) {
    if (serial && candidate) return session.linear(*serial, prefix, x, true);
    session.enable_q4_nax_fp32(candidate);
    return session.linear(store, prefix, x);
  };
  double max_error = 0;
  @autoreleasepool {
    const auto a = run(false);
    const auto b = run(true);
    if (session.q4_nax_fp32_calls() != (serial ? 0u : 1u) || !session.q4_dispatches().contains("q4.mpsgraph.f32")) {
      std::fprintf(stderr, "Unexpected Q4 dispatch in paired comparison\n");
      return 1;
    }
    if (a.dtype != MPSDataTypeBFloat16 || b.dtype != a.dtype || a.shape != b.shape ||
        a.shape != std::vector<int64_t>{x.shape[0], n} || std::memcmp(a.data(), b.data(), a.byte_size())) {
      std::fprintf(stderr, "Candidate output differs from MPSGraph\n");
      return 1;
    }
    const auto weight = store.tensor(prefix + ".weight");
    const auto scales = store.scale(prefix + ".weight");
    const auto* packed = static_cast<const uint8_t*>(weight.data());
    const auto* scale = static_cast<const float*>(scales.data());
    const auto* input = static_cast<const uint16_t*>(x.data());
    const auto* output = static_cast<const uint16_t*>(b.data());
    std::mt19937 rng(42);
    std::uniform_int_distribution<size_t> pick(0, b.elements() - 1);
    for (int sample = 0; sample < 96; ++sample) {
      const size_t index = pick(rng);
      const size_t row = index / n, column = index % n;
      double expected = 0;
      for (size_t j = 0; j < k; ++j) {
        const size_t offset = column * k + j;
        const uint8_t byte = packed[offset / 2];
        const int code = offset % 2 ? byte >> 4 : byte & 15;
        const auto w = onyx::float_to_bf16((code - 8) * scale[offset / 64]);
        expected += double(onyx::bf16_to_float(input[row * k + j])) * onyx::bf16_to_float(w);
      }
      const double error = std::abs(onyx::bf16_to_float(output[index]) - expected);
      if (!std::isfinite(error) || error > 0.05 + 0.005 * std::abs(expected)) {
        std::fprintf(stderr, "CPU reference mismatch at %zu, absolute error %g\n", index, error);
        return 1;
      }
      max_error = std::max(max_error, error);
    }
  }

  const auto reads_before = store.read_calls();
  // Short streamed projections need a longer warmup to stabilize read latency.
  const uint64_t warmups = serial ? 256 : 8;
  for (uint64_t i = 0; i < warmups; ++i) {
    @autoreleasepool { run(i % 2); }
  }
  // After the first call A reads just the weight. B must read both payloads
  // every time. A fallback that cached B's scale would fail this check.
  if (serial && (store.read_calls() - reads_before != warmups / 2 || serial->read_calls() != warmups + 2)) {
    std::fprintf(stderr, "Expected retained scales on A and serial rereads on B\n");
    return 1;
  }
  const auto a_bytes = store.bytes_read();
  const auto b_bytes = serial ? serial->bytes_read() : 0;
  std::printf("{\"rows\":%lld,\"n\":%u,\"k\":%u,\"bitwise_equal\":true,"
              "\"cpu_samples\":96,\"max_abs_error\":%.9g,\"timings_ms\":[",
              static_cast<long long>(x.shape[0]), n, k, max_error);
  bool first = true;
  for (const std::string_view order : {"ABBA", "BAAB", "ABBA"}) {
    std::printf("%s{\"order\":\"%s\",\"samples\":[", first ? "" : ",", order.data());
    first = false;
    for (int rep = 0; rep < 12; ++rep) {
      for (size_t i = 0; i < order.size(); ++i) {
        @autoreleasepool {
          const auto begin = std::chrono::steady_clock::now();
          const auto result = run(order[i] == 'B');
          const auto elapsed = std::chrono::steady_clock::now() - begin;
          std::printf("%s%.6f", rep || i ? "," : "", std::chrono::duration<double, std::milli>(elapsed).count());
        }
      }
    }
    std::printf("]}");
  }
  if (serial) {
    const uint64_t a = store.bytes_read() - a_bytes;
    const uint64_t b = serial->bytes_read() - b_bytes;
    const uint64_t elements = uint64_t(n) * k;
    if (a != 72 * (elements / 2) || b != a + 72 * (elements / 64 * sizeof(float))) {
      std::fprintf(stderr, "Unexpected timed stream byte counts\n");
      return 1;
    }
    std::printf("],\"retained_bytes\":%llu,\"serial_bytes\":%llu}\n",
                static_cast<unsigned long long>(a), static_cast<unsigned long long>(b));
  } else {
    std::printf("],\"nax_calls\":%u}\n", session.q4_nax_fp32_calls());
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  @autoreleasepool {
    const bool exact = argc == 5 && std::string_view(argv[4]) == "--exact";
    const bool serial = argc == 5 && std::string_view(argv[4]) == "--paired-serial";
    const bool paired = serial || (argc == 5 && std::string_view(argv[4]) == "--paired-exact");
    if (argc < 3 || argc > 5 || (argc == 5 && !exact && !paired)) {
      std::fprintf(stderr, "usage: onyx-q4-path-compare <pack> <layer prefix> [rows] [--exact|--paired-exact|--paired-serial]\n");
      return 2;
    }
    const std::string pack = argv[1];
    const std::string prefix = argv[2];
    uint32_t rows = 1093;
    if (argc > 3) {
      const auto end = argv[3] + std::strlen(argv[3]);
      const auto parsed = std::from_chars(argv[3], end, rows);
      if (parsed.ec != std::errc{} || parsed.ptr != end || !rows) return 2;
    }
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    onyx::GraphSession session(device);
    // Cache the selected real projection when isolating exact-kernel latency.
    onyx::WeightStore store(pack, exact || (paired && !serial));
    if (paired && (store.dtype(prefix + ".weight") != "Q4S64" || store.has(prefix + ".bias"))) {
      std::fprintf(stderr, "Paired comparison requires an unbiased Q4S64 weight\n");
      return 2;
    }
    const auto shape = store.shape(prefix + ".weight");
    if (shape.size() != 2 || shape[0] <= 0 || shape[1] <= 0 ||
        shape[0] > INT32_MAX || shape[1] > INT32_MAX || rows > INT32_MAX ||
        size_t(rows) * std::max(shape[0], shape[1]) > device.maxBufferLength / sizeof(uint16_t)) {
      std::fprintf(stderr, "Projection dimensions exceed the supported matrix or buffer size\n");
      return 2;
    }
    const uint32_t n = uint32_t(shape[0]), k = uint32_t(shape[1]);

    std::mt19937 rng(11);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    const size_t count = size_t(rows) * k;
    std::vector<uint16_t> activation(count);
    std::vector<double> activation_value(paired ? 0 : count);
    for (size_t index = 0; index < activation.size(); ++index) {
      activation[index] = onyx::float_to_bf16(normal(rng));
      if (!paired) activation_value[index] = onyx::bf16_to_float(activation[index]);
    }
    auto buffer = [device newBufferWithBytes:activation.data() length:activation.size() * 2 options:MTLResourceStorageModeShared];
    if (!buffer) return 1;
    const onyx::Tensor x{buffer, {rows, k}, MPSDataTypeBFloat16};

    if (serial) {
      onyx::WeightStore candidate(pack);
      return paired_exact(session, store, prefix, x, n, k, &candidate);
    }
    if (paired) return paired_exact(session, store, prefix, x, n, k);

    const Config configs[] = {{"mpsgraph", ""}, {"mpsgraph", "f32-t"}, {exact ? "mpsgraph" : "nax", "", exact}};
    std::vector<std::vector<uint16_t>> outputs;
    std::vector<double> medians;
    const int repetitions = exact ? 61 : 12;
    for (const Config& config : configs) {
      session.enable_q4_nax_fp32(config.exact);
      setenv("ONYX_Q4_LINEAR", config.mode, 1);
      setenv("ONYX_Q4_GRAPH", config.graph, 1);
      outputs.emplace_back(size_t(rows) * n);
      std::copy_n(static_cast<const uint16_t*>(session.linear(store, prefix, x).buffer.contents), size_t(rows) * n, outputs.back().data());
      std::vector<double> samples;
      for (int call = 0; call < repetitions; ++call) {
        const auto begin = std::chrono::steady_clock::now();
        onyx::Tensor again = session.linear(store, prefix, x);
        samples.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count());
      }
      medians.push_back(median_milliseconds(samples));
    }
    unsetenv("ONYX_Q4_GRAPH");

    std::printf("rows %u n %u k %u, median of %d calls through GraphSession::linear\n", rows, n, k, repetitions);
    for (size_t index = 0; index < 3; ++index) {
      std::printf("  %-8s %-5s %8.3f ms\n", configs[index].exact ? "exact" : configs[index].mode, configs[index].graph, medians[index]);
    }
    std::printf("  transpose off the weight versus FP32 dequantization: %s\n",
                outputs[0] == outputs[1] ? "bit-identical" : "DIFFERENT");
    size_t differing = 0;
    double max_absolute = 0.0;
    for (size_t index = 0; index < outputs[0].size(); ++index) {
      if (outputs[0][index] == outputs[2][index]) continue;
      ++differing;
      const double a = onyx::bf16_to_float(outputs[0][index]);
      const double b = onyx::bf16_to_float(outputs[2][index]);
      max_absolute = std::max(max_absolute, std::abs(a - b));
    }
    std::printf("  neural accelerator versus MPSGraph: %zu of %zu outputs differ (%.2f%%), max abs %.4g\n",
                differing, outputs[0].size(), 100.0 * differing / outputs[0].size(), max_absolute);

    // FP64 reference products for a sample of outputs. `exact` uses FP32 scales. `affine`
    // uses the scale rounded to BF16 and the matching bias, before the product is rounded.
    const onyx::Tensor weight = store.tensor(prefix + ".weight");
    const onyx::Tensor scales = store.scale(prefix + ".weight");
    const uint8_t* packed = static_cast<const uint8_t*>(weight.data());
    const float* scale_values = static_cast<const float*>(scales.data());
    std::uniform_int_distribution<size_t> pick(0, size_t(rows) * n - 1);
    // Rounding the weights to the activation type leaves an absolute error of about the
    // same size on every output, so the fair unit is the half-ulp of the BF16 grid at the
    // typical output magnitude rather than at each output's own value.
    double worst[2][2] = {};
    double exact_square_sum = 0.0;
    std::vector<double> exact_values;
    std::vector<std::array<double, 2>> got_values;
    for (int check = 0; check < 96; ++check) {
      const size_t flat = pick(rng);
      const size_t row = flat / n, column = flat % n;
      double exact = 0.0, affine = 0.0;
      for (uint32_t inner = 0; inner < k; ++inner) {
        const uint8_t byte = packed[(size_t(column) * k + inner) / 2];
        const int nibble = inner & 1 ? byte >> 4 : byte & 15;
        const double scale = scale_values[size_t(column) * (k / 64) + inner / 64];
        const double scale_bf16 = onyx::bf16_to_float(onyx::float_to_bf16(float(scale)));
        const double bias_bf16 = onyx::bf16_to_float(onyx::float_to_bf16(float(-8.0 * scale)));
        exact += activation_value[size_t(row) * k + inner] * (nibble - 8) * scale;
        affine += activation_value[size_t(row) * k + inner] * (nibble * scale_bf16 + bias_bf16);
      }
      const double got[2] = {onyx::bf16_to_float(outputs[0][flat]), onyx::bf16_to_float(outputs[2][flat])};
      for (const int path : {0, 1}) {
        worst[path][0] = std::max(worst[path][0], std::abs(got[path] - exact));
        worst[path][1] = std::max(worst[path][1], std::abs(got[path] - affine));
      }
      exact_square_sum += exact * exact;
      exact_values.push_back(exact);
      got_values.push_back({got[0], got[1]});
    }
    const double typical = std::sqrt(exact_square_sum / exact_values.size());
    const double half_ulp = std::pow(2.0, std::floor(std::log2(typical)) - 8);
    double worst_typical[2] = {};
    for (size_t index = 0; index < exact_values.size(); ++index) {
      for (const int path : {0, 1}) {
        worst_typical[path] = std::max(worst_typical[path], std::abs(got_values[index][path] - exact_values[index]) / half_ulp);
      }
    }
    std::printf("max |output - reference| over 96 outputs, before the BF16 rounding of the output:\n");
    std::printf("  against FP32-scale weights:                  MPSGraph %.4g  neural accelerator %.4g\n", worst[0][0], worst[1][0]);
    std::printf("  against BF16 scale and bias, unrounded product: MPSGraph %.4g  neural accelerator %.4g\n", worst[0][1], worst[1][1]);
    std::printf("RMS of the exact outputs %.4g, half-ulp of the BF16 grid there %.4g. Max error in those half-ulps:\n", typical, half_ulp);
    std::printf("  MPSGraph %.3f  neural accelerator %.3f\n", worst_typical[0], worst_typical[1]);
    if (exact) {
      const bool dispatched = session.q4_dispatches().contains("q4.nax.fp32-scale");
      std::printf("FP32-scale NAX dispatch: %s\n", dispatched ? "active" : "fallback");
      if (differing) return 1;
    }
    return 0;
  }
}
