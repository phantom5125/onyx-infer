#import "native.hpp"

#include <cstdio>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace {

void check_payload(const onyx::WeightStore& store, uint64_t live, std::optional<uint64_t> peak) {
  const auto json = store.foreground_read_profile_json();
  NSData* data = [NSData dataWithBytes:json.data() length:json.size()];
  NSDictionary* profile = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
  if (![profile[@"live_payload_bytes"] isEqual:@(live)] ||
      (peak && ![profile[@"peak_payload_bytes"] isEqual:@(*peak)])) {
    throw std::runtime_error("Unexpected payload counts: " + json);
  }
}

}  // namespace

int main() {
  @autoreleasepool {
    char path[] = "onyx-prefetch-XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0) return 1;
    int status = 0;
    try {
      // Only the first tensor is initially present. Both names have valid metadata.
      const std::string header = R"({"first":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},
                                     "last":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}})";
      const uint64_t size = header.size();
      const float first = 17.0f;
      const float last = 42.0f;
      if (write(fd, &size, sizeof(size)) != sizeof(size) ||
          write(fd, header.data(), size) != static_cast<ssize_t>(size) ||
          write(fd, &first, sizeof(first)) != sizeof(first)) {
        throw std::runtime_error("Could not write truncated fixture");
      }
      onyx::WeightStore store(path, false, 0);
      store.enable_foreground_read_profiling();
      check_payload(store, 0, 0);
      store.prefetch("", {"first", "last"});
      try {
        store.finish_prefetch();
        throw std::runtime_error("Expected a short read");
      } catch (const std::runtime_error& error) {
        if (std::string(error.what()) != "Unexpected end of model file: last") throw;
      }

      // The failed read has released its allocation. The first result is still queued.
      check_payload(store, 4, std::nullopt);
      if (write(fd, &last, sizeof(last)) != sizeof(last)) throw std::runtime_error("Could not repair fixture");
      store.prefetch("", {"first", "last"});
      store.finish_prefetch();
      check_payload(store, 8, 8);
      if (store.read_calls() != 2) throw std::runtime_error("Expected exactly one successful retry");
      const uint64_t drain = store.prefetch_wait_ns();
      uint64_t before_step = 0;
      @autoreleasepool {
        const float first_value = *static_cast<const float*>(store.tensor("first").data());
        before_step = store.prefetch_wait_ns() - drain;
        store.profile_first_step(true);
        if (first_value != first || *static_cast<const float*>(store.tensor("last").data()) != last ||
            store.read_calls() != 2) {
          throw std::runtime_error("Missing or incorrect prefetched result after retry");
        }
      }
      store.profile_first_step(false);
      check_payload(store, 0, 8);
      // Both results were ready after the drain. Their checks still contribute to total wait.
      const uint64_t step = store.prefetch_wait_ns() - drain - before_step;
      const auto json = store.foreground_read_profile_json({step}, before_step);
      NSDictionary* profile = [NSJSONSerialization JSONObjectWithData:
          [NSData dataWithBytes:json.data() length:json.size()] options:0 error:nil];
      if (![profile[@"prefetch_drain_ns"] isEqual:@(drain)] ||
          ![profile[@"pre_step_prefetch_wait_ns"] isEqual:@(before_step)] ||
          ![profile[@"step_prefetch_wait_ns"] isEqual:@[@(step)]]) {
        throw std::runtime_error("Unexpected phase accounting: " + json);
      }
      uint64_t wait = drain;
      for (NSString* key in @[@"first", @"last"]) {
        NSDictionary* group = profile[@"groups"][key];
        const uint64_t first_step = [key isEqual:@"last"] ? step : 0;
        if (![group[@"first_step_prefetch_wait_ns"] isEqual:@(first_step)] ||
            ![group[@"consumed_prefetch_bytes"] isEqual:@4] ||
            ![group[@"blocked_prefetch_calls"] isEqual:@0] || !group[@"prefetch_wait_ns"]) {
          throw std::runtime_error("Unexpected ready read accounting: " + json);
        }
        wait += [group[@"prefetch_wait_ns"] unsignedLongLongValue];
      }
      if (wait != store.prefetch_wait_ns()) throw std::runtime_error("Prefetch wait mismatch");

      // Consuming the same key again in a later step must leave step one unchanged.
      store.prefetch("", {"last"});
      store.tensor("last");
      const uint64_t later = store.prefetch_wait_ns() - wait;
      const auto repeated = store.foreground_read_profile_json({step, later}, before_step);
      NSDictionary* updated = [NSJSONSerialization JSONObjectWithData:
          [NSData dataWithBytes:repeated.data() length:repeated.size()] options:0 error:nil];
      NSDictionary* group = updated[@"groups"][@"last"];
      if (![group[@"first_step_prefetch_wait_ns"] isEqual:@(step)] ||
          ![group[@"prefetch_wait_ns"] isEqual:@(step + later)] ||
          ![group[@"consumed_prefetch_bytes"] isEqual:@8]) {
        throw std::runtime_error("Unexpected repeated read accounting: " + repeated);
      }

      // Eviction removes the cache entry, but a caller can hold the same Metal
      // buffer until after the store has been destroyed.
      onyx::Tensor retained{};
      {
        onyx::WeightStore lru(path, false, sizeof(first));
        lru.enable_foreground_read_profiling();
        retained = lru.tensor("first");
        lru.tensor("first");
        check_payload(lru, 4, 4);
        lru.tensor("last");
        check_payload(lru, 8, 8);
      }
      if (*static_cast<const float*>(retained.data()) != first)
        throw std::runtime_error("Evicted tensor lost its data");
    } catch (const std::exception& error) {
      std::fprintf(stderr, "%s\n", error.what());
      status = 1;
    }
    close(fd);
    unlink(path);
    return status;
  }
}
