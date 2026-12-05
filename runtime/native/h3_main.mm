#import <Foundation/Foundation.h>

#include "h3.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

std::string argument(int argc, char** argv, const std::string& name, bool required = true) {
  for (int index = 1; index < argc; ++index) {
    if (name == argv[index]) {
      if (index + 1 == argc) throw std::runtime_error("Missing value for " + name);
      return argv[index + 1];
    }
  }
  if (required) throw std::runtime_error("Missing required argument: " + name);
  return {};
}

uint64_t integer_argument(int argc, char** argv, const std::string& name, uint64_t fallback) {
  std::string value = argument(argc, argv, name, false);
  return value.empty() ? fallback : std::stoull(value);
}

struct PhaseClock {
  std::vector<std::string> order;
  std::map<std::string, std::chrono::steady_clock::time_point> started;
  std::map<std::string, double> seconds;
};

PhaseClock phases;

int progress(const char* phase, int completed, int total, void*) {
  if (!phase || total < 1) return 0;
  const auto now = std::chrono::steady_clock::now();
  std::string name = phase;
  if (!phases.started.count(name)) {
    phases.started[name] = now;
    phases.order.push_back(name);
  }
  phases.seconds[name] = std::chrono::duration<double>(now - phases.started[name]).count();
  std::fprintf(stderr, "onyx-h3: %s %d/%d\n", phase, completed, total);
  return 0;
}

void print_json(NSDictionary* value) {
  NSError* error = nil;
  NSData* data = [NSJSONSerialization dataWithJSONObject:value options:NSJSONWritingSortedKeys error:&error];
  if (!data) throw std::runtime_error(error.localizedDescription.UTF8String);
  std::fwrite(data.bytes, 1, data.length, stdout);
  std::fputc('\n', stdout);
}

}  // namespace

int main(int argc, char** argv) {
  @autoreleasepool {
    try {
      const std::string models = argument(argc, argv, "--models");
      const std::string weights = argument(argc, argv, "--weights");
      if (weights != "stream") throw std::runtime_error("H3 video requires --weights stream");
      if (argument(argc, argv, "--profile") != "max-quality")
        throw std::runtime_error("H3 video currently supports only --profile max-quality");
      for (const char* relative : {"FL2VA/transformer/transformer.onxpack", "FL2VA/text_encoder/text_encoder.onxpack"}) {
        const std::string path = models + "/" + relative;
        if (access(path.c_str(), R_OK) != 0)
          throw std::runtime_error("H3 video requires the W4 component pack: " + path);
      }
      const std::string ffmpeg = argument(argc, argv, "--ffmpeg", false);
      const std::string ffprobe = argument(argc, argv, "--ffprobe", false);
      if (!ffmpeg.empty()) setenv("H3_FFMPEG", ffmpeg.c_str(), 1);
      if (!ffprobe.empty()) setenv("H3_FFPROBE", ffprobe.c_str(), 1);
      if (chdir(ONYX_H3_SHADER_DIRECTORY) != 0) throw std::runtime_error("Cannot enter the H3 shader directory");

      h3_ctx* context = h3_load_dir(models.c_str());
      if (!context) throw std::runtime_error(h3_last_error(nullptr));
      const auto began = std::chrono::steady_clock::now();
      if (argument(argc, argv, "--info", false) == "1") {
        const h3_model_info* model = h3_model(context);
        const h3_device_info* device = h3_device(context);
        print_json(@{
          @"backend": @"onyx-h3-native-w4-stream",
          @"model_id": @"minimax-h3-fl2va",
          @"device": [NSString stringWithUTF8String:device->name],
          @"text_encoder_files": @(model->text_encoder.files),
          @"transformer_files": @(model->fl2va_transformer.files),
          @"video_vae_files": @(model->video_vae.files),
          @"audio_vae_files": @(model->audio_vae.files),
          @"weights": @"stream",
        });
        h3_free(context);
        return 0;
      }

      const std::string prompt = argument(argc, argv, "--prompt");
      const std::string output = argument(argc, argv, "--output");
      h3_params params = H3_PARAMS_DEFAULT;
      params.width = static_cast<int>(integer_argument(argc, argv, "--width", 1344));
      params.height = static_cast<int>(integer_argument(argc, argv, "--height", 768));
      params.frames = static_cast<int>(integer_argument(argc, argv, "--frames", 107));
      params.steps = static_cast<int>(integer_argument(argc, argv, "--steps", 20));
      params.seed = integer_argument(argc, argv, "--seed", 42);
      params.output_path = output.c_str();
      params.ssd_streaming = 1;
      params.dit_layers = 50;
      params.denoise_reuse = 1;
      params.core_reuse = 1;
      params.token_reduction = 0;
      params.use_slower_bf16_mlp = 1;
      params.use_slower_bf16_qkv = 1;
      params.use_slower_bf16_attention_output = 1;
      params.on_progress = progress;
      setenv("H3_PROFILE", "1", 1);

      h3_result* result = h3_generate(context, prompt.c_str(), &params);
      if (!result) {
        std::string message = h3_last_error(context);
        h3_free(context);
        throw std::runtime_error(message);
      }
      NSMutableDictionary* stage_seconds = [NSMutableDictionary new];
      for (const auto& name : phases.order) stage_seconds[[NSString stringWithUTF8String:name.c_str()]] = @(phases.seconds[name]);
      print_json(@{
        @"backend": @"onyx-h3-native-w4-stream",
        @"model_id": @"minimax-h3-fl2va",
        @"profile": [NSString stringWithUTF8String:argument(argc, argv, "--profile").c_str()],
        @"weights": @"stream",
        @"dit_stream_slots": @2,
        @"dit_layers": @50,
        @"width": @(result->width),
        @"height": @(result->height),
        @"frames": @(result->frames),
        @"fps": @(result->fps),
        @"sample_rate": @(result->sample_rate),
        @"audio_channels": @2,
        @"seed": @(result->seed),
        @"steps": @(params.steps),
        @"stage_seconds": stage_seconds,
        @"total_seconds": @(std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count()),
        @"output": [NSString stringWithUTF8String:output.c_str()],
      });
      h3_result_free(result);
      h3_free(context);
      return 0;
    } catch (const std::exception& error) {
      std::fprintf(stderr, "onyx-h3-native: %s\n", error.what());
      return 1;
    }
  }
}
