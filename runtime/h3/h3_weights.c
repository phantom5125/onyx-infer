#include "h3_weights.h"

#include <dirent.h>
#include <dispatch/dispatch.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

struct h3_weight_store {
    h3_st_header *headers;
    size_t count;
};

static void fail(char *error, size_t error_size, const char *format, ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

static int weight_file_name(const char *name) {
    static const char safetensors[] = ".safetensors";
    static const char onyxpack[] = ".onxpack";
    size_t length = strlen(name);
    return (length > sizeof(safetensors) - 1 &&
            !strcmp(name + length - (sizeof(safetensors) - 1), safetensors)) ||
           (length > sizeof(onyxpack) - 1 &&
            !strcmp(name + length - (sizeof(onyxpack) - 1), onyxpack));
}

static int compare_paths(const void *left, const void *right) {
    const char *const *a = left;
    const char *const *b = right;
    return strcmp(*a, *b);
}

static void free_paths(char **paths, size_t count) {
    if (!paths) return;
    for (size_t index = 0; index < count; index++) free(paths[index]);
    free(paths);
}

h3_weight_store *h3_weight_store_open(const char *directory,
                                      char *error, size_t error_size) {
    if (!directory || !*directory) {
        fail(error, error_size, "weight directory is required");
        return NULL;
    }
    DIR *stream = opendir(directory);
    if (!stream) {
        fail(error, error_size, "cannot open weight directory: %s", directory);
        return NULL;
    }
    char **paths = NULL;
    size_t count = 0;
    size_t capacity = 0;
    struct dirent *entry;
    while ((entry = readdir(stream)) != NULL) {
        if (!weight_file_name(entry->d_name)) continue;
        if (count == capacity) {
            size_t next = capacity ? capacity * 2 : 8;
            char **grown = realloc(paths, next * sizeof(*grown));
            if (!grown) {
                fail(error, error_size, "out of memory listing weight shards");
                closedir(stream);
                free_paths(paths, count);
                return NULL;
            }
            paths = grown;
            capacity = next;
        }
        size_t length = strlen(directory) + strlen(entry->d_name) + 2;
        paths[count] = malloc(length);
        if (!paths[count]) {
            fail(error, error_size, "out of memory resolving a weight shard");
            closedir(stream);
            free_paths(paths, count);
            return NULL;
        }
        snprintf(paths[count], length, "%s/%s", directory, entry->d_name);
        count++;
    }
    closedir(stream);
    if (!count) {
        fail(error, error_size, "no safetensors or Onyx pack shards in %s", directory);
        free(paths);
        return NULL;
    }
    qsort(paths, count, sizeof(*paths), compare_paths);
    h3_weight_store *store = calloc(1, sizeof(*store));
    if (!store) {
        fail(error, error_size, "out of memory creating weight store");
        free_paths(paths, count);
        return NULL;
    }
    store->headers = calloc(count, sizeof(*store->headers));
    if (!store->headers) {
        fail(error, error_size, "out of memory allocating weight headers");
        free(store);
        free_paths(paths, count);
        return NULL;
    }
    store->count = count;
    for (size_t index = 0; index < count; index++) {
        char detail[384];
        if (!h3_st_read_header(paths[index], &store->headers[index], detail,
                               sizeof(detail))) {
            fail(error, error_size, "%s", detail);
            free_paths(paths, count);
            h3_weight_store_free(store);
            return NULL;
        }
    }
    free_paths(paths, count);
    return store;
}

void h3_weight_store_free(h3_weight_store *store) {
    if (!store) return;
    for (size_t index = 0; index < store->count; index++) {
        h3_st_free_header(&store->headers[index]);
    }
    free(store->headers);
    free(store);
}

size_t h3_weight_store_shards(const h3_weight_store *store) {
    return store ? store->count : 0;
}

const h3_st_tensor *h3_weight_find(const h3_weight_store *store,
                                   const char *name,
                                   const h3_st_header **header) {
    if (header) *header = NULL;
    if (!store || !name) return NULL;
    for (size_t index = 0; index < store->count; index++) {
        const h3_st_tensor *tensor = h3_st_find(&store->headers[index], name);
        if (tensor) {
            if (header) *header = &store->headers[index];
            return tensor;
        }
    }
    return NULL;
}

static int read_range(int descriptor, void *data, size_t bytes, uint64_t offset,
                      const char *name, char *error, size_t error_size) {
    size_t done = 0;
    while (done < bytes) {
        size_t chunk = bytes - done < (size_t)(1u << 30) ? bytes - done : (size_t)(1u << 30);
        ssize_t count = pread(descriptor, (unsigned char *)data + done, chunk,
                              (off_t)(offset + done));
        if (count <= 0) {
            fail(error, error_size, "cannot read %s: %s", name,
                 count < 0 ? strerror(errno) : "unexpected end of file");
            return 0;
        }
        done += (size_t)count;
    }
    return 1;
}

static uint16_t bf16_bits(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    uint32_t rounding = 0x7fff + ((bits >> 16) & 1);
    return (uint16_t)((bits + rounding) >> 16);
}

uint16_t *h3_weight_read_bf16(const h3_st_header *header,
                              const h3_st_tensor *tensor,
                              char *error, size_t error_size) {
    if (!header || !tensor || tensor->dtype != H3_DTYPE_BF16) {
        fail(error, error_size, "logical BF16 tensor is required");
        return NULL;
    }
    uint64_t count = h3_st_tensor_elements(tensor);
    if (!count || count > SIZE_MAX / sizeof(uint16_t)) {
        fail(error, error_size, "invalid BF16 tensor size: %s", tensor->name);
        return NULL;
    }
    size_t elements = (size_t)count;
    uint16_t *output = malloc(elements * sizeof(*output));
    if (!output) {
        fail(error, error_size, "out of memory restoring %s", tensor->name);
        return NULL;
    }
    if (!tensor->quantization_group) {
        if (!h3_st_read_data(header, tensor, output, elements * sizeof(*output),
                             error, error_size)) {
            free(output);
            return NULL;
        }
        return output;
    }
    size_t packed_bytes = elements / 2;
    size_t scale_count = elements / tensor->quantization_group;
    if (scale_count > SIZE_MAX / sizeof(float)) {
        fail(error, error_size, "invalid Q4 scale count: %s", tensor->name);
        free(output);
        return NULL;
    }
    uint8_t *packed = malloc(packed_bytes);
    float *scales = malloc(scale_count * sizeof(*scales));
    int descriptor = open(header->path, O_RDONLY);
    int ok = packed && scales && descriptor >= 0;
    if (ok) ok = read_range(descriptor, packed, packed_bytes, tensor->file_offset,
                            tensor->name, error, error_size) &&
                 read_range(descriptor, scales, scale_count * sizeof(*scales),
                            tensor->scale_file_offset, tensor->name, error, error_size);
    if (descriptor >= 0) close(descriptor);
    if (!ok) {
        if (descriptor < 0) fail(error, error_size, "cannot open %s", header->path);
        else if (!packed || !scales) fail(error, error_size, "out of memory restoring %s", tensor->name);
        free(packed);
        free(scales);
        free(output);
        return NULL;
    }
    uint64_t rows = tensor->shape[0];
    uint64_t columns = tensor->shape[1];
    uint32_t group = tensor->quantization_group;
    dispatch_apply((size_t)rows, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t row) {
        const uint8_t *source = packed + row * (columns / 2);
        const float *row_scales = scales + row * (columns / group);
        uint16_t *destination = output + row * columns;
        for (uint64_t column = 0; column < columns; column++) {
            uint8_t byte = source[column / 2];
            int quantized = column % 2 ? (byte >> 4) : (byte & 15);
            destination[column] = bf16_bits((float)(quantized - 8) * row_scales[column / group]);
        }
    });
    free(packed);
    free(scales);
    return output;
}

int h3_weight_stream_bf16(const h3_st_header *header,
                          const h3_st_tensor *tensor, h3_gpu_tensor *target,
                          size_t elements, char *error, size_t error_size) {
    if (!target || !tensor || h3_st_tensor_elements(tensor) != elements) {
        fail(error, error_size, "invalid BF16 streaming destination");
        return 0;
    }
    if (!tensor->quantization_group)
        return h3_gpu_tensor_stream_file_bf16(target, header->path, tensor->file_offset,
                                              elements, error, error_size);
    uint16_t *values = h3_weight_read_bf16(header, tensor, error, error_size);
    if (!values) return 0;
    int ok = h3_gpu_tensor_write_bf16(target, values, elements);
    free(values);
    if (!ok) fail(error, error_size, "cannot write restored Q4 weights to Metal");
    return ok;
}

static h3_gpu_tensor *load_tensor(const h3_weight_store *store, h3_gpu *gpu,
                                  const char *name, int ndim,
                                  const uint64_t *shape, h3_dtype dtype,
                                  char *error, size_t error_size) {
    const h3_st_header *header = NULL;
    const h3_st_tensor *tensor = h3_weight_find(store, name, &header);
    if (!tensor) {
        fail(error, error_size, "required weight is absent: %s", name);
        return NULL;
    }
    if (tensor->dtype != dtype || tensor->ndim != ndim) {
        fail(error, error_size, "weight %s has dtype/rank %s/%d, expected %s/%d",
             name, h3_dtype_name(tensor->dtype), tensor->ndim,
             h3_dtype_name(dtype), ndim);
        return NULL;
    }
    uint64_t elements = 1;
    for (int dimension = 0; dimension < ndim; dimension++) {
        if (tensor->shape[dimension] != shape[dimension]) {
            fail(error, error_size, "weight %s shape mismatch at dimension %d",
                 name, dimension);
            return NULL;
        }
        if (shape[dimension] && elements > UINT64_MAX / shape[dimension]) {
            fail(error, error_size, "weight %s shape overflows", name);
            return NULL;
        }
        elements *= shape[dimension];
    }
    if (elements > SIZE_MAX) {
        fail(error, error_size, "weight %s is too large for this process", name);
        return NULL;
    }
    h3_gpu_tensor *result = NULL;
    if (dtype == H3_DTYPE_BF16 && tensor->quantization_group) {
        uint16_t *values = h3_weight_read_bf16(header, tensor, error, error_size);
        if (values) {
            result = h3_gpu_tensor_from_bf16(gpu, values, (size_t)elements);
            free(values);
        }
    } else {
        result = dtype == H3_DTYPE_BF16 ?
            h3_gpu_tensor_load_bf16(gpu, header->path, tensor->file_offset,
                                    (size_t)elements) :
            h3_gpu_tensor_load_f32(gpu, header->path, tensor->file_offset,
                                   (size_t)elements);
    }
    if (!result && (!error || !error_size || !error[0])) {
        fail(error, error_size, "cannot load %s: %s", name, h3_gpu_error(gpu));
    }
    return result;
}

h3_gpu_tensor *h3_weight_load_bf16(const h3_weight_store *store, h3_gpu *gpu,
                                   const char *name, int ndim,
                                   const uint64_t *shape,
                                   char *error, size_t error_size) {
    return load_tensor(store, gpu, name, ndim, shape, H3_DTYPE_BF16,
                       error, error_size);
}

h3_gpu_tensor *h3_weight_load_f32(const h3_weight_store *store, h3_gpu *gpu,
                                  const char *name, int ndim,
                                  const uint64_t *shape,
                                  char *error, size_t error_size) {
    return load_tensor(store, gpu, name, ndim, shape, H3_DTYPE_F32,
                       error, error_size);
}
