#include "imagelib.h"

#include <turbojpeg.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <future>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#if defined(__SSE2__)
#include <emmintrin.h>
#endif

static thread_local std::string g_last_error;

static void set_error(const char* msg) {
  g_last_error = msg ? msg : "unknown error";
}

const char* last_error() {
  return g_last_error.c_str();
}

void free_buffer(unsigned char* buffer) {
  if (buffer) {
    tjFree(buffer);
  }
}

static bool safe_mul_size(size_t a, size_t b, size_t* out) {
  if (a == 0 || b == 0) {
    *out = 0;
    return true;
  }
  if (a > (std::numeric_limits<size_t>::max() / b)) {
    return false;
  }
  *out = a * b;
  return true;
}

static void resize_bgra_nn_range(const unsigned char* src,
                                 int src_w,
                                 int src_h,
                                 unsigned char* dst,
                                 int dst_w,
                                 int dst_h,
                                 const std::vector<int>& xmap,
                                 int y_start,
                                 int y_end) {
  for (int y = y_start; y < y_end; ++y) {
    int src_y = static_cast<int>((static_cast<long long>(y) * src_h) / dst_h);
    const unsigned char* src_row = src + (static_cast<size_t>(src_y) * src_w * 4);
    unsigned char* dst_row = dst + (static_cast<size_t>(y) * dst_w * 4);

#if defined(__SSE2__)
    int x = 0;
    for (; x + 3 < dst_w; x += 4) {
      int sx0 = xmap[x + 0];
      int sx1 = xmap[x + 1];
      int sx2 = xmap[x + 2];
      int sx3 = xmap[x + 3];

      const unsigned int p0 = *reinterpret_cast<const unsigned int*>(src_row + sx0 * 4);
      const unsigned int p1 = *reinterpret_cast<const unsigned int*>(src_row + sx1 * 4);
      const unsigned int p2 = *reinterpret_cast<const unsigned int*>(src_row + sx2 * 4);
      const unsigned int p3 = *reinterpret_cast<const unsigned int*>(src_row + sx3 * 4);

      __m128i v = _mm_set_epi32(static_cast<int>(p3), static_cast<int>(p2),
                                static_cast<int>(p1), static_cast<int>(p0));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_row + x * 4), v);
    }
    for (; x < dst_w; ++x) {
      int sx = xmap[x];
      std::memcpy(dst_row + x * 4, src_row + sx * 4, 4);
    }
#else
    for (int x = 0; x < dst_w; ++x) {
      int sx = xmap[x];
      std::memcpy(dst_row + x * 4, src_row + sx * 4, 4);
    }
#endif
  }
}

static void resize_bgra_nn_mt(const unsigned char* src,
                              int src_w,
                              int src_h,
                              unsigned char* dst,
                              int dst_w,
                              int dst_h) {
  std::vector<int> xmap(dst_w);
  for (int x = 0; x < dst_w; ++x) {
    xmap[x] = static_cast<int>((static_cast<long long>(x) * src_w) / dst_w);
  }

  int hw = static_cast<int>(std::thread::hardware_concurrency());
  if (hw <= 0) {
    hw = 4;
  }
  int threads = (dst_h >= 256) ? std::min(hw, 8) : 1;
  if (threads <= 1) {
    resize_bgra_nn_range(src, src_w, src_h, dst, dst_w, dst_h, xmap, 0, dst_h);
    return;
  }

  int chunk = (dst_h + threads - 1) / threads;
  std::vector<std::future<void>> futures;
  futures.reserve(static_cast<size_t>(threads));

  for (int t = 0; t < threads; ++t) {
    int y_start = t * chunk;
    if (y_start >= dst_h) {
      break;
    }
    int y_end = std::min(dst_h, y_start + chunk);
    futures.emplace_back(std::async(std::launch::async, [=, &xmap]() {
      resize_bgra_nn_range(src, src_w, src_h, dst, dst_w, dst_h, xmap, y_start, y_end);
    }));
  }

  for (auto& f : futures) {
    f.get();
  }
}

int optimize_jpeg(const unsigned char* input_buffer,
                  size_t input_size,
                  unsigned char** output_buffer,
                  size_t* output_size,
                  int quality,
                  int target_width) {
  if (!input_buffer || input_size == 0 || !output_buffer || !output_size) {
    set_error("invalid arguments");
    return -1;
  }

  if (quality < 1) {
    quality = 1;
  } else if (quality > 100) {
    quality = 100;
  }

  tjhandle dec = tjInitDecompress();
  if (!dec) {
    set_error(tjGetErrorStr2(dec));
    return -2;
  }
  tjhandle enc = tjInitCompress();
  if (!enc) {
    set_error(tjGetErrorStr2(enc));
    tjDestroy(dec);
    return -3;
  }

  int width = 0;
  int height = 0;
  int subsamp = 0;
  int colorspace = 0;

  if (tjDecompressHeader3(dec, input_buffer, static_cast<unsigned long>(input_size),
                          &width, &height, &subsamp, &colorspace) != 0) {
    set_error(tjGetErrorStr2(dec));
    tjDestroy(enc);
    tjDestroy(dec);
    return -4;
  }

  if (width <= 0 || height <= 0) {
    set_error("invalid image dimensions");
    tjDestroy(enc);
    tjDestroy(dec);
    return -5;
  }

  int out_w = (target_width > 0) ? target_width : width;
  if (out_w <= 0) {
    set_error("invalid target width");
    tjDestroy(enc);
    tjDestroy(dec);
    return -6;
  }
  int out_h = static_cast<int>((static_cast<long long>(height) * out_w) / width);
  if (out_h <= 0) {
    set_error("invalid target height");
    tjDestroy(enc);
    tjDestroy(dec);
    return -7;
  }

  size_t decode_bytes = 0;
  if (!safe_mul_size(static_cast<size_t>(width) * 4, static_cast<size_t>(height), &decode_bytes)) {
    set_error("image too large");
    tjDestroy(enc);
    tjDestroy(dec);
    return -8;
  }

  unsigned char* decode_buf = static_cast<unsigned char*>(tjAlloc(decode_bytes));
  if (!decode_buf) {
    set_error("decode buffer allocation failed");
    tjDestroy(enc);
    tjDestroy(dec);
    return -9;
  }

  if (tjDecompress2(dec, input_buffer, static_cast<unsigned long>(input_size),
                    decode_buf, width, 0, height, TJPF_BGRA,
                    TJFLAG_FASTDCT | TJFLAG_FASTUPSAMPLE) != 0) {
    set_error(tjGetErrorStr2(dec));
    tjFree(decode_buf);
    tjDestroy(enc);
    tjDestroy(dec);
    return -10;
  }

  unsigned char* resize_buf = decode_buf;
  size_t resize_bytes = decode_bytes;

  if (out_w != width || out_h != height) {
    if (!safe_mul_size(static_cast<size_t>(out_w) * 4, static_cast<size_t>(out_h), &resize_bytes)) {
      set_error("resize buffer too large");
      tjFree(decode_buf);
      tjDestroy(enc);
      tjDestroy(dec);
      return -11;
    }
    resize_buf = static_cast<unsigned char*>(tjAlloc(resize_bytes));
    if (!resize_buf) {
      set_error("resize buffer allocation failed");
      tjFree(decode_buf);
      tjDestroy(enc);
      tjDestroy(dec);
      return -12;
    }

    resize_bgra_nn_mt(decode_buf, width, height, resize_buf, out_w, out_h);
  }

  unsigned char* jpeg_buf = nullptr;
  unsigned long jpeg_size = 0;
  int out_subsamp = TJSAMP_420;

  if (tjCompress2(enc, resize_buf, out_w, 0, out_h, TJPF_BGRA,
                  &jpeg_buf, &jpeg_size, out_subsamp, quality,
                  TJFLAG_FASTDCT) != 0) {
    set_error(tjGetErrorStr2(enc));
    if (resize_buf != decode_buf) {
      tjFree(resize_buf);
    }
    tjFree(decode_buf);
    tjDestroy(enc);
    tjDestroy(dec);
    return -13;
  }

  if (resize_buf != decode_buf) {
    tjFree(resize_buf);
  }
  tjFree(decode_buf);

  *output_buffer = jpeg_buf;
  *output_size = static_cast<size_t>(jpeg_size);

  tjDestroy(enc);
  tjDestroy(dec);
  return 0;
}