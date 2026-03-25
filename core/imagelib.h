#ifndef IMAGELIB_H
#define IMAGELIB_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

int optimize_jpeg(const unsigned char* input_buffer,
                  size_t input_size,
                  unsigned char** output_buffer,
                  size_t* output_size,
                  int quality,
                  int target_width);

void free_buffer(unsigned char* buffer);

const char* last_error();

#ifdef __cplusplus
}
#endif

#endif