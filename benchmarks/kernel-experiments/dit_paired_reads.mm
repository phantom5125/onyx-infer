// Isolated H3 W4S64 read probe for #80 and #82. No graph dispatch or runtime changes.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <mach/mach.h>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
struct Pair {
  off_t data, scale;
  size_t weight_bytes, scale_bytes;
};
struct Stats {
  size_t calls = 0, bytes = 0, allocations = 0, peak_capacity = 0;
  double allocation = 0, read = 0;
};

void check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

bool adjacent(const Pair& p, bool cached) {
  return !cached && p.data >= 0 && p.scale > p.data && p.scale_bytes > 0 &&
         static_cast<size_t>(p.scale - p.data) == p.weight_bytes;
}

// A short read can finish in either buffer or exactly at the boundary.
template <class Reader>
void fill(iovec* v, int count, off_t offset, Stats& stats, Reader read) {
  while (count) {
    ++stats.calls;
    const ssize_t n = read(v, count, offset);
    if (n < 0 && errno == EINTR) continue;
    if (n < 0) throw std::runtime_error(std::strerror(errno));
    check(n > 0, "unexpected EOF");
    offset += n;
    stats.bytes += n;
    size_t used = n;
    while (count && used >= v->iov_len) {
      used -= v->iov_len;
      ++v;
      --count;
    }
    if (used) {
      check(count > 0, "invalid byte count");
      v->iov_base = static_cast<char*>(v->iov_base) + used;
      v->iov_len -= used;
    }
  }
}

void single(int fd, void* dest, size_t length, off_t start, Stats& stats) {
  iovec v{dest, length};
  fill(&v, 1, start, stats, [fd](iovec* vec, int, off_t offset) {
    return pread(fd, vec->iov_base, vec->iov_len, offset);
  });
}

void test_partial_reads() {
  check(adjacent({5, 13, 8, 4}, false) && !adjacent({5, 13, 8, 4}, true) &&
        !adjacent({5, 14, 8, 4}, false) && !adjacent({5, 12, 8, 4}, false) &&
        !adjacent({5, 3, 8, 4}, false), "range guard");
  for (int limit : {2, 5, 7, 9}) {
    char a[5]{}, b[4]{};
    iovec v[] = {{a, sizeof a}, {b, sizeof b}};
    Stats s;
    fill(v, 2, 17, s, [limit](iovec* vec, int count, off_t offset) -> ssize_t {
      size_t copied = 0;
      for (int i = 0; i < count; ++i) {
        const size_t n = std::min(vec[i].iov_len, size_t(limit) - copied);
        std::memcpy(vec[i].iov_base, &"123456789"[offset - 17 + copied], n);
        copied += n;
      }
      return copied;
    });
    check(s.bytes == 9 && !std::memcmp(a, "12345", 5) && !std::memcmp(b, "6789", 4),
          "short read changed payload");
  }
  char data[8]{};
  iovec v[] = {{data, 4}, {data + 4, 4}};
  Stats s;
  try {
    fill(v, 2, 0, s, [](iovec*, int, off_t off) { return off ? 0 : 6; });
  } catch (const std::runtime_error& e) {
    if (s.calls == 2 && s.bytes == 6 && !std::strcmp(e.what(), "unexpected EOF")) return;
    throw;
  }
  throw std::runtime_error("partial scale accepted");
}

std::vector<Pair> plan(int fd) {
  struct stat info{};
  check(fstat(fd, &info) == 0, "stat pack");
  Stats ignored;
  char magic[8];
  uint64_t length = 0;
  single(fd, magic, sizeof magic, 0, ignored);
  single(fd, &length, sizeof length, 8, ignored);
  check(!std::memcmp(magic, "ONYXPK01", 8) && length > 0 && length <= 16 * 1024 * 1024,
        "expected H3 pack header");
  const off_t base = 16 + length;
  NSMutableData* header = [NSMutableData dataWithLength:length];
  single(fd, header.mutableBytes, length, 16, ignored);
  NSDictionary* root = [NSJSONSerialization JSONObjectWithData:header options:0 error:nil];
  NSMutableDictionary* tensors = [NSMutableDictionary new];
  for (NSDictionary* spec in root[@"tensors"]) tensors[spec[@"name"]] = spec;
  std::vector<Pair> pairs;
  for (int layer = 0; layer < 50; ++layer) {
    for (NSString* suffix in @[@"attn.qkv_proj", @"attn.out_proj", @"mlp.fc1", @"mlp.fc2"]) {
      NSDictionary* t = tensors[[NSString stringWithFormat:@"blocks.%d.%@.weight", layer, suffix]];
      NSArray *w = t[@"data_offsets"], *s = t[@"scale_offsets"], *shape = t[@"shape"];
      check([t[@"dtype"] isEqual:@"Q4S64"] && [t[@"scale_dtype"] isEqual:@"F32"] &&
            w.count == 2 && s.count == 2 && shape.count == 2, "wrong projection");
      const off_t begin = [w[0] longLongValue], end = [w[1] longLongValue];
      const off_t scale = [s[0] longLongValue], stop = [s[1] longLongValue];
      const off_t n = [shape[0] longLongValue], k = [shape[1] longLongValue];
      check(begin >= 0 && begin < end && end <= scale && scale < stop && stop <= info.st_size - base &&
            n > 0 && n <= 28672 && k > 0 && k <= 14336 && k % 64 == 0 &&
            end - begin == n * k / 2 && stop - scale == n * k / 16, "invalid W4S64 range");
      pairs.push_back({base + begin, base + scale, size_t(end - begin), size_t(stop - scale)});
    }
  }
  return pairs;
}

struct Buffers {
  id<MTLBuffer> weight, scale;
};

int task_faults() {
  task_events_info_data_t events{};
  mach_msg_type_number_t count = TASK_EVENTS_INFO_COUNT;
  check(task_info(mach_task_self(), TASK_EVENTS_INFO, reinterpret_cast<task_info_t>(&events),
                  &count) == KERN_SUCCESS, "task events");
  return events.faults;
}

Buffers allocate_pair(id<MTLDevice> device, size_t weights, size_t scales, Stats& stats) {
  const auto allocate = [&](size_t size) {
    const auto start = Clock::now();
    auto buffer = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
    check(buffer != nil, "Metal allocation");
    stats.allocation += std::chrono::duration<double>(Clock::now() - start).count();
    return buffer;
  };
  stats.allocations += 2;
  stats.peak_capacity = std::max(stats.peak_capacity, weights + scales);
  return {allocate(weights), allocate(scales)};
}

Buffers load(int fd, id<MTLDevice> device, const Pair& p, bool paired, Stats& stats,
             const Buffers* reuse = nullptr) {
  const auto [w, s] = reuse ? *reuse : allocate_pair(device, p.weight_bytes, p.scale_bytes, stats);
  check(w.length >= p.weight_bytes && s.length >= p.scale_bytes, "projection exceeds buffer");
  const auto start = Clock::now();
  if (paired && adjacent(p, false)) {
    iovec v[] = {{w.contents, p.weight_bytes}, {s.contents, p.scale_bytes}};
    fill(v, 2, p.data, stats, [fd](iovec* vec, int count, off_t offset) {
      return preadv(fd, vec, count, offset);
    });
  } else {
    single(fd, w.contents, p.weight_bytes, p.data, stats);
    single(fd, s.contents, p.scale_bytes, p.scale, stats);
  }
  stats.read += std::chrono::duration<double>(Clock::now() - start).count();
  return {w, s};
}
}  // namespace

int main(int argc, char** argv) {
  @autoreleasepool {
    try {
      check(argc == 3, "usage: dit-paired-reads PACK verify|verify-reuse|A|B|C");
      const std::string arm = argv[2];
      const bool reuse = arm == "C" || arm == "verify-reuse";
      const bool verify = arm == "verify" || arm == "verify-reuse";
      check(verify || reuse || arm == "A" || arm == "B", "unknown arm");
      test_partial_reads();
      const int fd = open(argv[1], O_RDONLY);
      check(fd >= 0, "open pack");
      const auto pairs = plan(fd);
      auto device = MTLCreateSystemDefaultDevice();
      check(device != nil, "Metal unavailable");
      size_t eligible = 0;
      for (const auto& p : pairs) eligible += adjacent(p, false);
      Stats stats, control;
      const auto faults = task_faults();
      const auto start = Clock::now();
      Buffers scratch{};
      if (reuse) scratch = allocate_pair(device, 77070336, 9633792, stats);
      for (int step = 0; step < (arm == "verify" ? 1 : 6); ++step) {
        for (const auto& p : pairs) {
          @autoreleasepool {
            const auto buffers = load(fd, device, p, arm == "B" || arm == "verify", stats,
                                      reuse ? &scratch : nullptr);
            if (verify) {
              const auto ref = load(fd, device, p, false, control);
              check(!std::memcmp(buffers.weight.contents, ref.weight.contents, p.weight_bytes) &&
                    !std::memcmp(buffers.scale.contents, ref.scale.contents, p.scale_bytes), "payload mismatch");
            }
          }
        }
      }
      scratch = {};
      const double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
      close(fd);
      std::printf("{\"arm\":\"%s\",\"eligible\":%zu,\"bytes\":%zu,\"calls\":%zu,"
                  "\"allocations\":%zu,\"peak_capacity_bytes\":%zu,\"faults\":%d,"
                  "\"allocation_s\":%.9f,\"read_s\":%.9f,\"scan_s\":%.9f}\n",
                  arm.c_str(), eligible, stats.bytes, stats.calls, stats.allocations,
                  stats.peak_capacity, task_faults() - faults, stats.allocation, stats.read, elapsed);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "%s\n", e.what());
      return 1;
    }
    return 0;
  }
}
