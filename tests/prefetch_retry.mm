#import "native.hpp"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <unistd.h>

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
      store.prefetch("", {"first", "last"});
      try {
        store.finish_prefetch();
        throw std::runtime_error("Expected a short read");
      } catch (const std::runtime_error& error) {
        if (std::string(error.what()) != "Unexpected end of model file: last") throw;
      }

      if (write(fd, &last, sizeof(last)) != sizeof(last)) throw std::runtime_error("Could not repair fixture");
      store.prefetch("", {"first", "last"});
      store.finish_prefetch();
      if (store.read_calls() != 2) throw std::runtime_error("Expected exactly one successful retry");
      if (*static_cast<const float*>(store.tensor("first").data()) != first ||
          *static_cast<const float*>(store.tensor("last").data()) != last || store.read_calls() != 2) {
        throw std::runtime_error("Missing or incorrect prefetched result after retry");
      }
    } catch (const std::exception& error) {
      std::fprintf(stderr, "%s\n", error.what());
      status = 1;
    }
    close(fd);
    unlink(path);
    return status;
  }
}
