#ifndef H3_ONYXPACK_H
#define H3_ONYXPACK_H

#include "h3_safetensors.h"

int h3_onyxpack_read_header(const char *path, h3_st_header *header,
                            char *error, size_t error_size);

#endif
