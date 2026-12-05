#import "h3_onyxpack.h"

#import <Foundation/Foundation.h>

#include <limits.h>
#include <stdlib.h>
#include <string.h>

static int fail(char *error, size_t error_size, NSString *message) {
    if (error && error_size)
        snprintf(error, error_size, "%s", message.UTF8String);
    return 0;
}

static int offsets(NSArray *value, uint64_t *begin, uint64_t *end) {
    if (![value isKindOfClass:NSArray.class] || value.count != 2) return 0;
    *begin = [value[0] unsignedLongLongValue];
    *end = [value[1] unsignedLongLongValue];
    return *end >= *begin;
}

static h3_dtype dtype(NSString *name) {
    if ([name isEqualToString:@"BF16"]) return H3_DTYPE_BF16;
    if ([name isEqualToString:@"F32"]) return H3_DTYPE_F32;
    if ([name isEqualToString:@"F16"]) return H3_DTYPE_F16;
    if ([name isEqualToString:@"I8"]) return H3_DTYPE_I8;
    if ([name isEqualToString:@"U8"]) return H3_DTYPE_U8;
    if ([name isEqualToString:@"I32"]) return H3_DTYPE_I32;
    if ([name isEqualToString:@"U32"]) return H3_DTYPE_U32;
    if ([name isEqualToString:@"I64"]) return H3_DTYPE_I64;
    if ([name isEqualToString:@"U64"]) return H3_DTYPE_U64;
    if ([name isEqualToString:@"BOOL"]) return H3_DTYPE_BOOL;
    return H3_DTYPE_UNKNOWN;
}

int h3_onyxpack_read_header(const char *path, h3_st_header *header,
                            char *error, size_t error_size) {
    @autoreleasepool {
        memset(header, 0, sizeof(*header));
        NSString *filename = [NSString stringWithUTF8String:path];
        NSError *io_error = nil;
        NSData *file_data = [NSData dataWithContentsOfFile:filename options:NSDataReadingMappedIfSafe error:&io_error];
        if (file_data.length < 16 || memcmp(file_data.bytes, "ONYXPK01", 8) != 0)
            return fail(error, error_size, @"invalid Onyx pack prefix");
        uint64_t header_size = 0;
        memcpy(&header_size, (const uint8_t *)file_data.bytes + 8, 8);
        unsigned long long file_size = file_data.length;
        if (header_size > 256u * 1024u * 1024u || header_size > file_size - 16)
            return fail(error, error_size, @"invalid Onyx pack header size");
        NSData *json = [file_data subdataWithRange:NSMakeRange(16, (NSUInteger)header_size)];
        id root = [NSJSONSerialization JSONObjectWithData:json options:0 error:&io_error];
        if (![root isKindOfClass:NSDictionary.class] ||
            ![root[@"format"] isEqualToString:@"onyx.pack.v1"] ||
            ![root[@"tensors"] isKindOfClass:NSArray.class])
            return fail(error, error_size, @"unsupported Onyx pack metadata");
        NSArray *tensors = root[@"tensors"];
        header->path = strdup(path);
        header->file_size = file_size;
        header->header_size = header_size;
        header->onyx_pack = 1;
        header->tensors = calloc(tensors.count, sizeof(*header->tensors));
        if (!header->path || (tensors.count && !header->tensors)) {
            h3_st_free_header(header);
            return fail(error, error_size, @"out of memory indexing Onyx pack");
        }
        uint64_t body = 16 + header_size;
        for (NSDictionary *spec in tensors) {
            if (![spec isKindOfClass:NSDictionary.class]) goto malformed;
            h3_st_tensor *tensor = &header->tensors[header->tensor_count];
            NSString *name = spec[@"name"];
            NSArray *shape = spec[@"shape"];
            NSString *source = spec[@"source_dtype"];
            NSString *stored = spec[@"dtype"];
            if (![name isKindOfClass:NSString.class] ||
                ![shape isKindOfClass:NSArray.class] || shape.count > 8 ||
                ![source isKindOfClass:NSString.class] ||
                ![stored isKindOfClass:NSString.class]) goto malformed;
            tensor->name = strdup(name.UTF8String);
            tensor->ndim = (int)shape.count;
            tensor->dtype = dtype(source);
            if (!tensor->name || tensor->dtype == H3_DTYPE_UNKNOWN) goto malformed;
            uint64_t elements = 1;
            for (NSUInteger dimension = 0; dimension < shape.count; dimension++) {
                uint64_t value = [shape[dimension] unsignedLongLongValue];
                if (value && elements > UINT64_MAX / value) goto malformed;
                elements *= value;
                tensor->shape[dimension] = value;
            }
            if (!offsets(spec[@"data_offsets"], &tensor->data_begin,
                         &tensor->data_end) ||
                tensor->data_end > file_size - body) goto malformed;
            tensor->file_offset = body + tensor->data_begin;
            if ([stored hasPrefix:@"Q4S"]) {
                unsigned long group = strtoul(stored.UTF8String + 3, NULL, 10);
                if (group < 2 || group > UINT32_MAX || group % 2 ||
                    tensor->ndim != 2 || tensor->dtype != H3_DTYPE_BF16 ||
                    tensor->shape[1] % group || elements / 2 != tensor->data_end - tensor->data_begin)
                    goto malformed;
                uint64_t scale_begin = 0, scale_end = 0;
                if (!offsets(spec[@"scale_offsets"], &scale_begin, &scale_end) ||
                    scale_end > file_size - body ||
                    scale_end - scale_begin != (elements / group) * sizeof(float))
                    goto malformed;
                tensor->quantization_group = (uint32_t)group;
                tensor->scale_file_offset = body + scale_begin;
                tensor->scale_data_begin = scale_begin;
                tensor->scale_data_end = scale_end;
            } else {
                size_t item_size = h3_dtype_size(tensor->dtype);
                if (![stored isEqualToString:source] || !item_size ||
                    elements > UINT64_MAX / item_size ||
                    elements * item_size != tensor->data_end - tensor->data_begin)
                    goto malformed;
            }
            header->tensor_count++;
        }
        return 1;

    malformed:
        h3_st_free_header(header);
        return fail(error, error_size, @"malformed Onyx pack tensor metadata");
    }
}
