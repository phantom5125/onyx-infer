#import "native.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <unistd.h>

namespace {
void check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

void check_performance_reference_policy() {
  using onyx::performance_reference_policy;
  const std::vector<onyx::ReferenceGrid> one{{32, 32}};
  const std::vector<onyx::ReferenceGrid> pair{{32, 32}, {32, 32}};
  const auto fallback = [](onyx::PerformanceReferencePolicy policy) {
    return !policy.nax && !policy.indexed && !policy.pipeline_long_reference;
  };
  for (const std::string_view status : {"hit", "miss"}) {
    const auto single = performance_reference_policy(one, 1185, status);
    check(onyx::bounded_dit_reference(one, 1185) && !single.pipeline_long_reference,
          "short reference uses the original pipeline bound");
    check(single.nax && single.indexed == (status == "hit"), "single reference indexes only on hit");
    const auto both = performance_reference_policy(pair, 2216, status);
    check(both.nax && both.indexed && !both.pipeline_long_reference, "two references index on hit and successful save");
    check(fallback(performance_reference_policy(one, 1537, status)), "above single-reference NAX limit");
    check(fallback(performance_reference_policy(pair, 2217, status)), "long two-reference prompt");
    check(fallback(performance_reference_policy({}, 69, status)), "text-only request");
    check(fallback(performance_reference_policy({{16, 64}}, 1100, status)), "different grid of equal area");
    check(fallback(performance_reference_policy({{32, 32}, {16, 64}}, 2131, status)), "different second grid");
    check(fallback(performance_reference_policy({{32, 32}, {32, 32}, {32, 32}}, 2131, status)), "third grid");
  }
  for (const auto tokens : {1186, 1229, 1280}) {
    for (const std::string_view status : {"hit", "miss"}) {
      const auto policy = performance_reference_policy(one, tokens, status);
      check(policy.pipeline_long_reference, "long reference pipelines on hit and successful save");
      check(policy.nax && policy.indexed == (status == "hit"), "long reference indexes only on hit");
    }
    check(!onyx::bounded_dit_reference(one, tokens), "long reference exceeds the unconditional pipeline bound");
    const auto lazy = performance_reference_policy(one, tokens, "disabled");
    check(lazy.pipeline_long_reference && lazy.nax && !lazy.indexed, "lazy reference pipelines with NAX and gathers");
    for (const auto* status : {"write_failed", "unavailable"}) {
      check(fallback(performance_reference_policy(one, tokens, status)), "failed caches keep individual submissions");
    }
  }
  for (const auto tokens : {1100, 1142, 1185}) {
    const auto lazy = performance_reference_policy(one, tokens, "disabled");
    check(lazy.nax && !lazy.indexed, "short lazy reference uses NAX and gathers");
    check(onyx::bounded_dit_reference(one, tokens) && !lazy.pipeline_long_reference,
          "short lazy reference keeps the original two-block pipeline");
    for (const auto* status : {"write_failed", "unavailable"}) {
      check(fallback(performance_reference_policy(one, tokens, status)), "short cache failure keeps MPSGraph");
    }
  }
  for (const auto tokens : {1281, 1408, 1536}) {
    const auto lazy = performance_reference_policy(one, tokens, "disabled");
    check(lazy.nax && !lazy.indexed && lazy.pipeline_long_reference &&
              !onyx::bounded_dit_reference(one, tokens),
          "long lazy reference pipelines two blocks with NAX and gathered modulation");
    const auto hit = performance_reference_policy(one, tokens, "hit");
    check(hit.nax && hit.indexed && hit.pipeline_long_reference,
          "long hit pipelines two blocks with NAX and indexed modulation");
    check(fallback(performance_reference_policy({{16, 64}}, tokens, "hit")), "wrong long hit grid");
    const auto fill = performance_reference_policy(one, tokens, "miss");
    check(fill.nax && !fill.indexed && !fill.pipeline_long_reference,
          "long fill uses NAX with gathered modulation and individual submissions");
    check(fallback(performance_reference_policy({{16, 64}}, tokens, "miss")), "wrong long fill grid");
    for (const auto* status : {"unavailable", "write_failed"}) {
      check(fallback(performance_reference_policy(one, tokens, status)), "long cache failures keep MPSGraph");
    }
    check(fallback(performance_reference_policy(pair, tokens, "disabled")), "long lazy reference requires one grid");
    check(fallback(performance_reference_policy({{16, 64}}, tokens, "disabled")), "wrong long lazy grid");
    check(fallback(performance_reference_policy({}, tokens, "disabled")), "text-only long prompt");
  }
  check(fallback(performance_reference_policy(one, 1537, "disabled")), "above lazy NAX limit");
  check(fallback(performance_reference_policy({{16, 64}}, 1186, "disabled")), "different lazy grid");
  check(fallback(performance_reference_policy(pair, 1186, "disabled")), "lazy block requires one grid");
  check(fallback(performance_reference_policy({}, 1186, "disabled")), "lazy text-only request");
  for (const auto* status : {"disabled", "write_failed", "unavailable"}) {
    check(fallback(performance_reference_policy(pair, 2131, status)), "pair requires saved tables");
  }
}

void check_serial_policy() {
  using onyx::allows_serial_dit_reuse;
  using onyx::allows_serial_reference_indexing;
  using onyx::bounded_dit_reference_pair;
  const std::vector<onyx::ReferenceGrid> pair{{32, 32}, {32, 32}};
  check(bounded_dit_reference_pair(pair, 2216), "two references at token limit");
  check(!bounded_dit_reference_pair(pair, 2217), "long two-reference prompt");
  check(!bounded_dit_reference_pair({{32, 32}}, 1100), "single reference is not a pair");
  check(!bounded_dit_reference_pair({{32, 32}, {32, 32}, {32, 32}}, 2131), "third grid");
  check(!bounded_dit_reference_pair({{16, 64}, {32, 32}}, 2131), "wrong first grid");
  check(!bounded_dit_reference_pair({{32, 32}, {64, 16}}, 2131), "wrong second grid");
  check(!onyx::bounded_dit_reference(pair, 1100), "two grids must not pipeline");
  for (const auto* status : {"hit", "miss", "disabled"}) {
    check(allows_serial_dit_reuse({}, 69, status), "text-only reuse");
  }
  for (const auto* status : {"write_failed", "unavailable"}) {
    check(!allows_serial_dit_reuse({}, 69, status), "text cache failure");
  }
  const std::vector<onyx::ReferenceGrid> one{{32, 32}};
  for (const std::string_view status : {"hit", "miss", "disabled"}) {
    for (const auto tokens : {1100, 1185, 1186, 1229, 1280}) {
      check(allows_serial_dit_reuse(one, tokens, status), "single reference reuses serial buffers");
      check(allows_serial_reference_indexing(one, tokens, status),
            "single reference indexes loaded, saved and in-memory tables");
    }
    check(!allows_serial_reference_indexing(one, 1281, status), "above serial indexing limit");
    check(!allows_serial_reference_indexing({}, 69, status), "no reference");
    check(!allows_serial_reference_indexing({{16, 64}}, 1186, status), "different grid");
    check(!allows_serial_reference_indexing(pair, 2131, status), "two references gather");
    check(!allows_serial_dit_reuse(one, 1281, status), "above serial reuse limit");
    check(!allows_serial_dit_reuse({{16, 64}}, 1100, status), "different grid with equal area");
    check(!allows_serial_dit_reuse(pair, 2131, status), "two references");
  }
  for (const auto tokens : {1100, 1185, 1186, 1229, 1280}) {
    for (const auto* status : {"write_failed", "unavailable"}) {
      check(!allows_serial_reference_indexing(one, tokens, status), "cache failure keeps gathered modulation");
      check(!allows_serial_dit_reuse(one, tokens, status), "cache failure keeps retained scales");
    }
  }
}

void check_output(const onyx::Tensor& y, float expected) {
  const auto* values = static_cast<const float*>(y.data());
  for (uint64_t i = 0; i < y.elements(); ++i) check(values[i] == expected, "incorrect projection");
}

void exercise(const char* path, int fd) {
  // A complete projection, one missing its final scale, and a bad declared range.
  const std::string header = R"({
    "a.weight":{"dtype":"Q4S64","scale_dtype":"F32","shape":[64,64],"data_offsets":[0,2048],"scale_offsets":[2048,2304]},
    "b.weight":{"dtype":"Q4S64","scale_dtype":"F32","shape":[64,64],"data_offsets":[2304,4352],"scale_offsets":[4352,4608]},
    "bad.weight":{"dtype":"Q4S64","scale_dtype":"F32","shape":[64,64],"data_offsets":[0,2048],"scale_offsets":[2048,2300]}
  })";
  const uint64_t length = header.size();
  const auto append = [&](const void* data, size_t bytes) {
    check(write(fd, data, bytes) == static_cast<ssize_t>(bytes), "fixture write");
  };
  append(&length, sizeof(length));
  append(header.data(), length);
  append(std::vector<uint8_t>(2048, 0x99).data(), 2048);
  append(std::vector<float>(64, 1.0f).data(), 256);
  append(std::vector<uint8_t>(2048, 0xaa).data(), 2048);
  append(std::vector<float>(63, 2.0f).data(), 252);

  auto device = MTLCreateSystemDefaultDevice();
  onyx::GraphSession graph(device);
  onyx::Tensor x{[device newBufferWithLength:256 options:MTLResourceStorageModeShared], {1, 64}, MPSDataTypeFloat32};
  check(x.buffer != nil, "input allocation");
  std::fill_n(static_cast<float*>(x.data()), 64, 1.0f);
  onyx::WeightStore store(path);
  store.enable_foreground_read_profiling();
  const auto first = graph.linear(store, "a", x, true);
  check_output(first, 64);
  const auto expect_error = [&](const char* name, const char* message) {
    try {
      graph.linear(store, name, x, true);
    } catch (const std::runtime_error& e) {
      if (std::string(e.what()) == message) return;
      throw;
    }
    throw std::runtime_error("accepted incomplete projection");
  };
  expect_error("bad", "Invalid serial projection range: bad.weight");
  expect_error("b", "Unexpected end of model file: b.weight");
  const float last = 2;
  append(&last, sizeof(last));
  check_output(graph.linear(store, "b", x, true), 256);
  check_output(first, 64);
  const auto json = store.foreground_read_profile_json();
  NSDictionary* profile = [NSJSONSerialization JSONObjectWithData:
      [NSData dataWithBytes:json.data() length:json.size()] options:0 error:nil];
  check([profile[@"live_payload_bytes"] unsignedLongLongValue] == 86704128 &&
        [profile[@"peak_payload_bytes"] unsignedLongLongValue] == 86704128, "scratch accounting");

  // Public tensor and scale handles must never expose either mutable destination.
  const auto reads = store.read_calls();
  const auto w = store.tensor("a.weight");
  const auto s = store.scale("a.weight");
  check(store.read_calls() == reads + 2, "scratch leaked into cache");
  store.release_scale("a.weight");
  check_output(graph.linear(store, "b", x, true), 256);
  check(*static_cast<const uint8_t*>(w.data()) == 0x99 &&
        *static_cast<const float*>(s.data()) == 1, "overwritten public handle");

  onyx::WeightStore deferred(path);
  graph.begin_graph_batch();
  const auto a = graph.linear(deferred, "a", x, true);
  const auto b = graph.linear(deferred, "b", x, true);
  graph.finish_graph_batch();
  check_output(a, 64);
  check_output(b, 256);
  deferred.scale("a.weight");
  deferred.scale("b.weight");
  check(deferred.read_calls() == 4, "deferred projections bypassed the scale cache");
}
}  // namespace

int main() {
  @autoreleasepool {
    char path[] = "onyx-serial-XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0) return 1;
    int status = 0;
    try {
      check_serial_policy();
      check_performance_reference_policy();
      exercise(path, fd);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "%s\n", e.what());
      status = 1;
    }
    close(fd);
    unlink(path);
    return status;
  }
}
