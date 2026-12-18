#import "native.hpp"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <unistd.h>

int main() {
  @autoreleasepool {
    char path[] = "onyx-scales-XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0) return 1;
    int status = 0;
    try {
      const std::string header = R"({"a":{"dtype":"Q4S64","shape":[1,64],"data_offsets":[0,32],"scale_offsets":[32,36]},
                                     "b":{"dtype":"Q4S64","shape":[1,64],"data_offsets":[36,68],"scale_offsets":[68,72]}})";
      const uint64_t length = header.size();
      float payload[18] = {};
      payload[8] = 0.25f;
      payload[17] = 0.5f;
      if (write(fd, &length, sizeof(length)) != sizeof(length) ||
          write(fd, header.data(), length) != static_cast<ssize_t>(length) ||
          write(fd, payload, sizeof(payload)) != sizeof(payload)) {
        throw std::runtime_error("Could not write scale fixture");
      }
      onyx::WeightStore store(path);
      const auto a = store.scale("a");
      const auto b = store.scale("b");
      store.release_scale("a");
      store.release_scale("a");
      if (*static_cast<const float*>(a.data()) != 0.25f || store.scale("b").buffer != b.buffer ||
          store.read_calls() != 2) {
        throw std::runtime_error("Release invalidated a consumer or unrelated scale");
      }
      const auto again = store.scale("a");
      if (again.buffer == a.buffer || *static_cast<const float*>(again.data()) != 0.25f ||
          store.read_calls() != 3 || store.bytes_read() != 12) {
        throw std::runtime_error("Released scale was not reloaded exactly once");
      }
      // Across six passes a released block scale reloads five times. The
      // retained refiner scale still needs only its original read.
      for (unsigned pass = 1; pass < 6; ++pass) {
        store.release_scale("a");
        const auto reloaded = store.scale("a");
        if (*static_cast<const float*>(reloaded.data()) != 0.25f ||
            store.scale("a").buffer != reloaded.buffer || store.scale("b").buffer != b.buffer ||
            store.read_calls() != 3 + pass || store.bytes_read() != 12 + 4 * pass) {
          throw std::runtime_error("Incorrect scale retention across passes");
        }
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
