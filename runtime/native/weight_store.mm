#import "native.hpp"
#import <objc/runtime.h>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace onyx {
struct WeightReadProfile {
  std::mutex mutex;
  uint64_t live = 0;
  uint64_t peak = 0;
};
}  // namespace onyx

// Attach one charge to the Metal object. Tensor views, graph submissions and
// cache entries can all retain the same buffer, even after its store is gone.
@interface OnyxWeightCharge : NSObject {
 @public
  std::shared_ptr<onyx::WeightReadProfile> profile;
  uint64_t bytes;
}
@end

@implementation OnyxWeightCharge
- (void)dealloc {
  if (profile) {
    const std::lock_guard guard(profile->mutex);
    profile->live -= bytes;
  }
}
@end

namespace onyx {
namespace {

void track_buffer(id<MTLBuffer> buffer, const std::shared_ptr<WeightReadProfile>& profile) {
  static char key;
  OnyxWeightCharge* charge = [OnyxWeightCharge new];
  charge->bytes = buffer.length;
  charge->profile = profile;
  {
    const std::lock_guard guard(profile->mutex);
    profile->live += charge->bytes;
    profile->peak = std::max(profile->peak, profile->live);
  }
  objc_setAssociatedObject(buffer, &key, charge, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
}

// Reader threads per store. Cold model files deliver about 6.4 GiB/s on the M5 Max
// reference machine with any thread count, so a second reader only keeps small tensors
// from waiting behind a large one.
uint64_t reader_threads() {
  static const uint64_t count = [] {
    const char* value = std::getenv("ONYX_PREFETCH_THREADS");
    const long long parsed = value ? std::atoll(value) : 2;
    return parsed > 0 ? static_cast<uint64_t>(parsed) : 1;
  }();
  return count;
}

NSDictionary* json_object(NSData* data) {
  NSError* error = nil;
  id value = [NSJSONSerialization JSONObjectWithData:data options:0 error:&error];
  if (!value || ![value isKindOfClass:[NSDictionary class]]) {
    throw std::runtime_error("Invalid model metadata JSON");
  }
  return value;
}

NSData* read_at(int fd, uint64_t offset, uint64_t length) {
  NSMutableData* data = [NSMutableData dataWithLength:length];
  uint64_t completed = 0;
  while (completed < length) {
    const ssize_t result = pread(fd, static_cast<uint8_t*>(data.mutableBytes) + completed, length - completed, offset + completed);
    if (result < 0) throw std::runtime_error(std::strerror(errno));
    if (result == 0) throw std::runtime_error("Unexpected end of model file");
    completed += result;
  }
  return data;
}

MTLResourceOptions resource_options = MTLResourceStorageModeShared;

}  // namespace

uint64_t Tensor::elements() const {
  uint64_t result = 1;
  for (int64_t dimension : shape) result *= dimension;
  return result;
}

uint64_t Tensor::byte_size() const {
  const uint64_t count = elements();
  if (dtype == MPSDataTypeUInt4 || dtype == MPSDataTypeInt4) return count / 2;
  if (dtype == MPSDataTypeInt8 || dtype == MPSDataTypeUInt8 || dtype == MPSDataTypeBool) return count;
  if (dtype == MPSDataTypeFloat16 || dtype == MPSDataTypeBFloat16 || dtype == MPSDataTypeInt16 || dtype == MPSDataTypeUInt16) return count * 2;
  return count * 4;
}

void* Tensor::data() const {
  return static_cast<uint8_t*>(buffer.contents) + byte_offset;
}

MPSDataType data_type(const std::string& name) {
  if (name == "BF16") return MPSDataTypeBFloat16;
  if (name == "F16") return MPSDataTypeFloat16;
  if (name == "F32") return MPSDataTypeFloat32;
  if (name == "I8") return MPSDataTypeInt8;
  if (name == "U8") return MPSDataTypeUInt8;
  if (name == "I64") return MPSDataTypeInt64;
  if (name == "I32") return MPSDataTypeInt32;
  if (name == "U32") return MPSDataTypeUInt32;
  if (name == "BOOL") return MPSDataTypeBool;
  if (name.starts_with("Q4S")) return MPSDataTypeUInt4;
  throw std::runtime_error("Unsupported dtype: " + name);
}

std::vector<int64_t> shape_of(NSArray* values) {
  std::vector<int64_t> result;
  for (NSNumber* value in values) result.push_back(value.longLongValue);
  return result;
}

StageOptions parse_stage_options(int argc, char** argv) {
  StageOptions options;
  bool have_profile = false;
  bool have_weights = false;
  for (int index = 2; index + 1 < argc; ++index) {
    const std::string name = argv[index];
    if (name == "--profile") {
      options.profile = argv[index + 1];
      have_profile = true;
    }
    if (name == "--weights") {
      options.weights = argv[index + 1];
      have_weights = true;
    }
  }
  if (!have_profile) throw std::runtime_error("Missing required argument: --profile");
  if (!have_weights) throw std::runtime_error("Missing required argument: --weights");
  static const std::string allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-";
  if (options.profile.empty() || options.profile.size() > 64) throw std::runtime_error("Invalid profile id: " + options.profile);
  for (const char character : options.profile) {
    if (allowed.find(character) == std::string::npos) throw std::runtime_error("Invalid profile id: " + options.profile);
  }
  if (options.weights != "resident" && options.weights != "stream") {
    throw std::runtime_error("Invalid weights mode: " + options.weights + " (expected resident|stream)");
  }
  return options;
}

void require_streaming_weights(const StageOptions& options, const char* stage, const char* reason) {
  if (options.weights != "stream") {
    throw std::runtime_error(std::string(stage) + " stage requires --weights stream (" + reason + "); requested " + options.weights);
  }
}

WeightStore::WeightStore(const std::string& path, bool resident, uint64_t cache_budget_bytes)
    : fd_(-1), data_begin_(0), specs_(nil), names_(), device_(MTLCreateSystemDefaultDevice()),
      resident_(resident), cache_budget_(resident ? UINT64_MAX : cache_budget_bytes), cache_() {
  fd_ = open(path.c_str(), O_RDONLY);
  if (fd_ < 0) throw std::runtime_error("Could not open weights: " + path);
  @autoreleasepool {
    NSData* prefix = read_at(fd_, 0, 8);
    uint64_t length = 0;
    std::memcpy(&length, prefix.bytes, 8);
    const bool packed = std::memcmp(prefix.bytes, "ONYXPK01", 8) == 0;
    if (packed) {
      NSData* size_data = read_at(fd_, 8, 8);
      std::memcpy(&length, size_data.bytes, 8);
      data_begin_ = 16 + length;
      NSData* header = read_at(fd_, 16, length);
      NSDictionary* root = json_object(header);
      NSMutableDictionary* specs = [NSMutableDictionary new];
      for (NSDictionary* spec in root[@"tensors"]) specs[spec[@"name"]] = spec;
      specs_ = specs;
    } else {
      data_begin_ = 8 + length;
      specs_ = json_object(read_at(fd_, 8, length));
    }
    for (NSString* key in specs_) names_.push_back(key.UTF8String);
    std::sort(names_.begin(), names_.end());
  }
}

WeightStore::~WeightStore() {
  {
    const std::lock_guard lock(prefetch_mutex_);
    prefetch_stop_ = true;
    prefetch_queue_.clear();
  }
  work_available_.notify_all();
  for (std::thread& reader : prefetch_readers_) reader.join();
  if (fd_ >= 0) close(fd_);
}

void WeightStore::enable_foreground_read_profiling() {
  if (read_profile_) return;
  if (!prefetch_readers_.empty() || read_calls_) {
    throw std::logic_error("Enable weight profiling before the first read");
  }
  read_profile_ = std::make_shared<WeightReadProfile>();
}

std::string WeightStore::foreground_read_profile_json(const std::vector<uint64_t>& step_waits,
                                                       uint64_t pre_step_wait_ns) const {
  // Called after the reader queue drains. Background threads only update the
  // phase counters under the same lock as bytes_read_ and read_calls_.
  const auto phases = [](const ReadPhases& read) {
    return @{@"calls": @(read.calls), @"bytes": @(read.bytes),
             @"allocation_ns": @(read.allocation_ns), @"pread_ns": @(read.pread_ns)};
  };
  NSMutableArray* waits = [NSMutableArray arrayWithCapacity:step_waits.size()];
  for (const auto ns : step_waits) [waits addObject:@(ns)];
  NSMutableDictionary* groups = [NSMutableDictionary dictionary];
  for (const auto& [name, read] : foreground_reads_) {
    groups[[NSString stringWithUTF8String:name.c_str()]] = @{
        @"direct_calls": @(read.direct_calls), @"direct_bytes": @(read.direct_bytes),
        @"direct_ns": @(read.direct_ns), @"prefetch_wait_ns": @(read.prefetch_wait_ns),
        @"first_step_prefetch_wait_ns": @(read.first_step_prefetch_wait_ns),
        @"consumed_prefetch_bytes": @(read.consumed_prefetch_bytes),
        @"blocked_prefetch_calls": @(read.blocked_calls),
        @"blocked_prefetch_ns": @(read.blocked_ns)};
  }
  uint64_t live = 0, peak = 0;
  if (read_profile_) {
    const std::lock_guard guard(read_profile_->mutex);
    live = read_profile_->live;
    peak = read_profile_->peak;
  }
  NSDictionary* profile = @{@"live_payload_bytes": @(live), @"peak_payload_bytes": @(peak),
                            @"groups": groups, @"prefetch_drain_ns": @(prefetch_drain_ns_),
                            @"pre_step_prefetch_wait_ns": @(pre_step_wait_ns),
                            @"step_prefetch_wait_ns": waits, @"synchronous": phases(synchronous_reads_),
                            @"prefetch": phases(prefetched_reads_)};
  NSData* data = [NSJSONSerialization dataWithJSONObject:profile options:NSJSONWritingSortedKeys error:nil];
  if (!data) throw std::runtime_error("Could not encode foreground weight reads");
  return std::string(static_cast<const char*>(data.bytes), data.length);
}

std::string WeightStore::file_identity() const {
  struct stat info {};
  if (fstat(fd_, &info) != 0) return {};
  return std::to_string(info.st_dev) + ":" + std::to_string(info.st_ino) + ":" + std::to_string(info.st_size) +
         ":" + std::to_string(info.st_mtimespec.tv_sec) + ":" + std::to_string(info.st_mtimespec.tv_nsec) +
         ":" + std::to_string(info.st_ctimespec.tv_sec) + ":" + std::to_string(info.st_ctimespec.tv_nsec);
}

bool WeightStore::has(const std::string& name) const {
  return specs_[[NSString stringWithUTF8String:name.c_str()]] != nil;
}

std::string WeightStore::dtype(const std::string& name) const {
  NSDictionary* spec = specs_[[NSString stringWithUTF8String:name.c_str()]];
  if (!spec) throw std::runtime_error("Unknown tensor: " + name);
  return [spec[@"dtype"] UTF8String];
}

std::vector<std::string> WeightStore::names() const {
  return names_;
}

void WeightStore::touch(const std::string& name) {
  auto position = lru_order_.begin();
  // Move an existing block to the MRU end. The list is bounded by the number of cached blocks.
  for (position = lru_order_.begin(); position != lru_order_.end(); ++position) {
    if (*position == name) break;
  }
  if (position != lru_order_.end()) lru_order_.splice(lru_order_.begin(), lru_order_, position);
}

void WeightStore::admit(const std::string& name, const Tensor& value) {
  const uint64_t bytes = value.buffer.length;
  if (bytes > cache_budget_ || cache_.count(name)) return;
  while (cache_bytes_ + bytes > cache_budget_ && !lru_order_.empty()) {
    const std::string victim = lru_order_.back();
    const uint64_t victim_bytes = lru_bytes_[victim];
    cache_bytes_ -= victim_bytes;
    lru_bytes_.erase(victim);
    lru_order_.pop_back();
    cache_.erase(victim);
  }
  cache_[name] = value;
  lru_bytes_[name] = bytes;
  cache_bytes_ += bytes;
  lru_order_.push_front(name);
}

Tensor WeightStore::tensor(const std::string& name) {
  if (!share_text_layer_) return load_tensor(name);
  auto existing = text_layer_.find(name);
  if (existing != text_layer_.end()) return existing->second;
  return text_layer_.emplace(name, load_tensor(name)).first->second;
}

Tensor WeightStore::load_tensor(const std::string& name) {
  if (Tensor value = take_prefetched(name); value.buffer) return value;
  if (std::getenv("ONYX_PREFETCH_TRACE")) {
    std::fprintf(stderr, "prefetch trace: synchronous read of %s\n", name.c_str());
  }
  auto found = cache_.find(name);
  if (found != cache_.end()) {
    if (!resident_) {
      ++cache_hits_;
      touch(name);
    }
    return found->second;
  }
  Tensor result = read(name, "data_offsets", false);
  if (resident_) {
    cache_[name] = result;
  } else if (cache_budget_ > 0) {
    admit(name, result);
  }
  return result;
}

void WeightStore::prefetch(const std::string& prefix, const std::vector<std::string>& suffixes) {
  if (cache_budget_ != 0) throw std::logic_error("Weight prefetch requires streaming weights");
  const std::lock_guard lock(prefetch_mutex_);
  // Only the listed tensors are read. A block prefix also covers weights that another phase
  // owns, and reading those would hold memory and delay the tensors in use.
  for (const std::string& suffix : suffixes) {
    const std::string name = prefix + suffix;
    if (!has(name)) continue;
    const bool quantized = dtype(name).starts_with("Q4");
    for (const bool scales : {false, true}) {
      if (scales && !quantized) continue;
      const std::string key = scales ? name + "/scale" : name;
      if (cache_.count(key) || prefetch_pending_.count(key)) continue;
      prefetch_queue_.push_back({name, scales});
      prefetch_pending_.insert(key);
    }
  }
  if (prefetch_queue_.empty()) return;
  while (prefetch_readers_.size() < reader_threads()) {
    prefetch_readers_.emplace_back([this] { read_loop(); });
  }
  work_available_.notify_all();
}

void WeightStore::finish_prefetch() {
  const auto began = std::chrono::steady_clock::now();
  std::unique_lock lock(prefetch_mutex_);
  result_ready_.wait(lock, [this] { return prefetch_queue_.empty() && prefetch_active_ == 0; });
  const auto wait_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now() - began).count();
  prefetch_wait_ns_ += wait_ns;
  if (read_profile_) prefetch_drain_ns_ += wait_ns;
  if (!prefetch_errors_.empty()) {
    const auto failed = prefetch_errors_.begin();
    std::exception_ptr error = failed->second;
    // Once this error is consumed no reader can satisfy the old pending key.
    prefetch_pending_.erase(failed->first);
    prefetch_errors_.erase(failed);
    std::rethrow_exception(error);
  }
}

Tensor WeightStore::take_prefetched(const std::string& key) {
  std::unique_lock lock(prefetch_mutex_);
  if (!prefetch_pending_.count(key)) return {};
  const auto began = std::chrono::steady_clock::now();
  const auto ready = [&] {
    return prefetch_stop_ || prefetched_.count(key) || prefetch_errors_.count(key);
  };
  const bool blocked = read_profile_ && !ready();
  result_ready_.wait(lock, ready);
  const auto wait_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now() - began).count();
  prefetch_wait_ns_ += wait_ns;
  if (read_profile_) {
    auto& read = foreground_reads_[key];
    read.prefetch_wait_ns += wait_ns;
    if (profiling_first_step_) read.first_step_prefetch_wait_ns += wait_ns;
    if (blocked) {
      ++read.blocked_calls;
      read.blocked_ns += wait_ns;
    }
    // Prefetched buffers are exact-sized. Count only results taken by the consumer.
    if (auto found = prefetched_.find(key); found != prefetched_.end()) {
      read.consumed_prefetch_bytes += found->second.buffer.length;
    }
  }
  prefetch_pending_.erase(key);
  if (auto found = prefetched_.find(key); found != prefetched_.end()) {
    Tensor value = found->second;
    prefetched_.erase(found);
    return value;
  }
  if (auto found = prefetch_errors_.find(key); found != prefetch_errors_.end()) {
    std::exception_ptr error = found->second;
    prefetch_errors_.erase(found);
    std::rethrow_exception(error);
  }
  return {};  // The pipeline stopped with this read unfinished; the caller reads synchronously.
}

void WeightStore::read_loop() {
  for (;;) {
    Request request;
    {
      std::unique_lock lock(prefetch_mutex_);
      work_available_.wait(lock, [this] { return prefetch_stop_ || !prefetch_queue_.empty(); });
      if (prefetch_stop_ && prefetch_queue_.empty()) return;
      request = std::move(prefetch_queue_.front());
      prefetch_queue_.pop_front();
      ++prefetch_active_;
    }
    std::exception_ptr error;
    Tensor value{};
    @autoreleasepool {
      try {
        value = request.scales ? read_scale(request.name, true) : read(request.name, "data_offsets", false, true);
      } catch (...) {
        error = std::current_exception();
      }
    }
    {
      const std::lock_guard lock(prefetch_mutex_);
      --prefetch_active_;
      const std::string key = request.scales ? request.name + "/scale" : request.name;
      if (error) {
        prefetch_errors_[key] = error;
      } else {
        prefetched_[key] = value;
      }
    }
    result_ready_.notify_all();
  }
}

std::vector<int64_t> WeightStore::shape(const std::string& name) const {
  NSDictionary* spec = specs_[[NSString stringWithUTF8String:name.c_str()]];
  if (!spec) throw std::runtime_error("Unknown tensor: " + name);
  return shape_of(spec[@"shape"]);
}

bool WeightStore::read_serial_projection(const std::string& name, Tensor& weight, Tensor& scales) {
  if (cache_budget_ || share_text_layer_ || !prefetch_readers_.empty() ||
      cache_.contains(name + "/scale") || dtype(name) != "Q4S64") return false;
  NSDictionary* spec = specs_[[NSString stringWithUTF8String:name.c_str()]];
  if (![spec[@"scale_dtype"] isEqual:@"F32"]) return false;
  const auto dims = shape(name);
  if (dims.size() != 2 || dims[0] <= 0 || dims[0] > 28672 ||
      dims[1] <= 0 || dims[1] > 14336 || dims[1] % 64 != 0) return false;
  const uint64_t elements = dims[0] * dims[1];
  if (elements / 2 > serial_weight_.capacity) return false;

  // Never publish a view of either scratch buffer in the tensor or scale cache.
  weight = read(name, "data_offsets", false, false, &serial_weight_);
  scales = read(name, "scale_offsets", true, false, &serial_scale_);
  scales.shape[1] /= 64;
  return true;
}

Tensor WeightStore::read(const std::string& name, const std::string& field, bool scales, bool background,
                         ReadBuffer* destination) {
  NSDictionary* spec = specs_[[NSString stringWithUTF8String:name.c_str()]];
  if (!spec) throw std::runtime_error("Unknown tensor: " + name);
  NSArray* offsets = spec[[NSString stringWithUTF8String:field.c_str()]];
  if (!offsets) throw std::runtime_error("Missing tensor offsets: " + name);
  const uint64_t begin = [offsets[0] unsignedLongLongValue];
  const uint64_t end = [offsets[1] unsignedLongLongValue];
  const uint64_t length = end - begin;
  if (destination) {
    // A short declared range must never expose stale bytes from a larger projection.
    const auto dims = shape(name);
    const uint64_t elements = dims[0] * dims[1];
    const uint64_t expected = scales ? elements / 64 * sizeof(float) : elements / 2;
    if (end < begin || length != expected || length > destination->capacity) {
      throw std::runtime_error("Invalid serial projection range: " + name);
    }
  }
  const auto read_start = std::chrono::steady_clock::now();
  id<MTLBuffer> buffer = destination ? destination->buffer : nil;
  const bool allocate = !buffer;
  if (allocate) {
    const auto capacity = destination ? destination->capacity : length;
    buffer = [device_ newBufferWithLength:capacity options:resource_options];
    if (!buffer) throw std::runtime_error("Metal weight allocation failed: " + name);
    if (destination) destination->buffer = buffer;
  }
  const auto allocated = read_profile_ ? std::chrono::steady_clock::now() : read_start;
  if (read_profile_ && allocate) track_buffer(buffer, read_profile_);
  const auto pread_start = read_profile_ ? std::chrono::steady_clock::now() : read_start;
  uint64_t completed = 0;
  while (completed < length) {
    const ssize_t result = pread(fd_, static_cast<uint8_t*>(buffer.contents) + completed, length - completed, data_begin_ + begin + completed);
    if (result < 0) throw std::runtime_error(std::strerror(errno));
    if (result == 0) throw std::runtime_error("Unexpected end of model file: " + name);
    completed += result;
  }
  const auto finished = read_profile_ ? std::chrono::steady_clock::now() : read_start;
  uint64_t elapsed_ns;
  {
    const std::lock_guard lock(read_stats_mutex_);
    if (read_profile_) {
      auto& phases = background ? prefetched_reads_ : synchronous_reads_;
      ++phases.calls;
      phases.bytes += length;
      phases.allocation_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(allocated - read_start).count();
      phases.pread_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(finished - pread_start).count();
    }
    bytes_read_ += length;
    read_bytes_by_name_[name] += length;
    ++read_calls_;
    elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - read_start).count();
    read_ns_ += elapsed_ns;
  }
  if (!background && read_profile_) {
    auto& profile = foreground_reads_[scales ? name + "/scale" : name];
    ++profile.direct_calls;
    profile.direct_bytes += length;
    profile.direct_ns += elapsed_ns;
  }
  const std::string type = scales ? "F32" : dtype(name);
  return Tensor{buffer, shape(name), data_type(type)};
}

Tensor WeightStore::scale(const std::string& name) {
  const std::string key = name + "/scale";
  auto found = cache_.find(key);
  if (found != cache_.end()) return found->second;
  if (Tensor value = take_prefetched(key); value.buffer) {
    // Scale entries are independent of the weight budget and may be released explicitly.
    cache_[key] = value;
    return value;
  }
  Tensor result = read_scale(name);
  cache_[key] = result;
  return result;
}

Tensor WeightStore::read_scale(const std::string& name, bool background) {
  Tensor result = read(name, "scale_offsets", true, background);
  const uint64_t group = std::stoull(dtype(name).substr(3));
  result.shape = {result.shape[0], result.shape[1] / static_cast<int64_t>(group)};
  return result;
}

Tensor WeightStore::embedding(const std::string& name, const std::vector<int32_t>& ids) {
  NSDictionary* spec = specs_[[NSString stringWithUTF8String:name.c_str()]];
  if (!spec) throw std::runtime_error("Unknown embedding: " + name);
  const std::string type = dtype(name);
  if (type.starts_with("Q4S")) throw std::runtime_error("Quantized embeddings are not supported by the native frontend");
  const auto shape = shape_of(spec[@"shape"]);
  NSArray* offsets = spec[@"data_offsets"];
  const uint64_t begin = [offsets[0] unsignedLongLongValue];
  const uint64_t end = [offsets[1] unsignedLongLongValue];
  const uint64_t stride = (end - begin) / shape[0];
  const uint64_t bytes = stride * ids.size();
  NSMutableData* data = [NSMutableData dataWithLength:bytes];
  for (size_t index = 0; index < ids.size(); ++index) {
    const uint64_t offset = data_begin_ + begin + stride * static_cast<uint32_t>(ids[index]);
    const ssize_t result = pread(fd_, static_cast<uint8_t*>(data.mutableBytes) + index * stride, stride, offset);
    if (result != static_cast<ssize_t>(stride)) throw std::runtime_error("Could not read embedding row");
  }
  id<MTLBuffer> buffer = [device_ newBufferWithBytes:data.bytes length:data.length options:resource_options];
  return Tensor{buffer, {static_cast<int64_t>(ids.size()), shape[1]}, data_type(type)};
}

uint16_t float_to_fp16_bits(float value) {
  __fp16 bits = value;
  return *reinterpret_cast<uint16_t*>(&bits);
}

float fp16_bits_to_float(uint16_t bits) {
  __fp16 value = *reinterpret_cast<__fp16*>(&bits);
  return float(value);
}

uint16_t float_to_bf16(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t rounding = 0x7fff + ((bits >> 16) & 1);
  return static_cast<uint16_t>((bits + rounding) >> 16);
}

float bf16_to_float(uint16_t value) {
  uint32_t bits = uint32_t(value) << 16;
  float result;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

void save_tensor(const std::string& path, const std::string& name, const Tensor& value) {
  @autoreleasepool {
    const uint64_t bytes = value.byte_size();
    NSMutableArray* shape = [NSMutableArray new];
    for (int64_t dimension : value.shape) [shape addObject:@(dimension)];
    NSDictionary* root = @{[NSString stringWithUTF8String:name.c_str()]: @{ @"dtype": value.dtype == MPSDataTypeBFloat16 ? @"BF16" : value.dtype == MPSDataTypeFloat16 ? @"F16" : @"F32", @"shape": shape, @"data_offsets": @[@0, @(bytes)] }};
    NSData* header = [NSJSONSerialization dataWithJSONObject:root options:0 error:nil];
    int fd = open(path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0) throw std::runtime_error("Could not create tensor artifact: " + path);
    const uint64_t length = header.length;
    if (write(fd, &length, 8) != 8 || write(fd, header.bytes, header.length) != static_cast<ssize_t>(header.length)) {
      close(fd);
      throw std::runtime_error("Could not write tensor header");
    }
    const uint64_t written = write(fd, value.data(), bytes);
    close(fd);
    if (written != bytes) throw std::runtime_error("Could not write tensor data");
  }
}

Tensor load_tensor(const std::string& path, const std::string& name) {
  WeightStore store(path);
  return store.tensor(name);
}

std::vector<int32_t> read_token_ids(const std::string& path) {
  @autoreleasepool {
    NSData* data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()]];
    if (!data) throw std::runtime_error("Could not read token IDs: " + path);
    NSDictionary* root = json_object(data);
    std::vector<int32_t> result;
    for (NSNumber* value in root[@"ids"]) result.push_back(value.intValue);
    if (result.empty()) throw std::runtime_error("No token IDs");
    return result;
  }
}

}  // namespace onyx
