#import <Foundation/Foundation.h>
#import <CommonCrypto/CommonDigest.h>

extern "C" {
#include "h3_safetensors.h"
#include "h3_weights.h"
}

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

uint16_t bf16(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return static_cast<uint16_t>((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

}  // namespace

int main(int argc, char** argv) {
  @autoreleasepool {
    try {
      if (argc == 3) {
        char error[512] = {};
        h3_st_header header;
        require(h3_st_read_header(argv[1], &header, error, sizeof(error)), error);
        const h3_st_tensor* tensor = h3_st_find(&header, argv[2]);
        require(tensor != nullptr, "Requested tensor is absent");
        uint16_t* values = h3_weight_read_bf16(&header, tensor, error, sizeof(error));
        require(values != nullptr, error);
        const size_t bytes = h3_st_tensor_elements(tensor) * sizeof(uint16_t);
        unsigned char digest[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256(values, static_cast<CC_LONG>(bytes), digest);
        for (unsigned char byte : digest) std::printf("%02x", byte);
        std::printf("\n");
        free(values);
        h3_st_free_header(&header);
        return 0;
      }
      const auto directory = std::filesystem::current_path() / "onyx-h3-pack-test";
      std::filesystem::remove_all(directory);
      std::filesystem::create_directories(directory);
      const auto path = directory / "component.onxpack";
      const std::string json = R"({"format":"onyx.pack.v1","tensors":[{"name":"raw","dtype":"BF16","shape":[2],"data_offsets":[0,4],"source_dtype":"BF16"},{"name":"q","dtype":"Q4S64","shape":[2,64],"data_offsets":[4,68],"scale_offsets":[68,76],"scale_dtype":"F32","source_dtype":"BF16"}]})";
      std::vector<uint8_t> body(76);
      const uint16_t raw[] = {bf16(1.5f), bf16(-2.25f)};
      std::memcpy(body.data(), raw, sizeof(raw));
      int8_t quantized[128];
      for (int index = 0; index < 128; ++index) quantized[index] = index % 15 - 7;
      for (int index = 0; index < 64; ++index) {
        const uint8_t low = static_cast<uint8_t>(quantized[index * 2] + 8);
        const uint8_t high = static_cast<uint8_t>(quantized[index * 2 + 1] + 8);
        body[4 + index] = low | (high << 4);
      }
      const float scales[] = {0.25f, 0.5f};
      std::memcpy(body.data() + 68, scales, sizeof(scales));
      std::ofstream output(path, std::ios::binary);
      output.write("ONYXPK01", 8);
      const uint64_t header_size = json.size();
      output.write(reinterpret_cast<const char*>(&header_size), sizeof(header_size));
      output.write(json.data(), json.size());
      output.write(reinterpret_cast<const char*>(body.data()), body.size());
      output.close();

      char error[512] = {};
      h3_st_header header;
      require(h3_st_read_header(path.c_str(), &header, error, sizeof(error)), error);
      require(header.onyx_pack && header.tensor_count == 2, "Onyx pack header was not indexed");
      const h3_st_tensor* raw_tensor = h3_st_find(&header, "raw");
      const h3_st_tensor* q_tensor = h3_st_find(&header, "q");
      require(raw_tensor && q_tensor && q_tensor->quantization_group == 64, "Tensor metadata mismatch");
      uint16_t* raw_restored = h3_weight_read_bf16(&header, raw_tensor, error, sizeof(error));
      require(raw_restored != nullptr, error);
      require(!std::memcmp(raw_restored, raw, sizeof(raw)), "Raw BF16 payload changed");
      free(raw_restored);
      uint16_t* restored = h3_weight_read_bf16(&header, q_tensor, error, sizeof(error));
      require(restored != nullptr, error);
      for (int index = 0; index < 128; ++index) {
        const uint16_t expected = bf16(static_cast<float>(quantized[index]) * scales[index / 64]);
        if (restored[index] != expected) {
          std::fprintf(stderr, "Q4 mismatch at %d: %04x != %04x\n", index, restored[index], expected);
          return 1;
        }
      }
      free(restored);
      h3_weight_store* store = h3_weight_store_open(directory.c_str(), error, sizeof(error));
      require(store != nullptr, error);
      const h3_st_header* found_header = nullptr;
      require(h3_weight_find(store, "q", &found_header) != nullptr, "Weight store did not find Q4 tensor");
      h3_weight_store_free(store);
      h3_st_free_header(&header);
      std::filesystem::remove_all(directory);
      std::puts("onyx-h3-onyxpack: raw and Q4S64 reads passed");
      return 0;
    } catch (const std::exception& error) {
      std::fprintf(stderr, "onyx-h3-onyxpack: %s\n", error.what());
      return 1;
    }
  }
}
