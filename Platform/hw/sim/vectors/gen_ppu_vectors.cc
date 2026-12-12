// Test vectors for NPU_PPU from TFLM's own requantization code.
// One line per case (hex): acc bias mult shift zp act_min act_max expected
//
//   B=<TFLM src root, e.g. Platform/build/sw/src>
//   g++ -O2 -fwrapv -std=c++14 -I$B -I$B/third_party/gemmlowp gen_ppu_vectors.cc -o gen_ppu
//   ./gen_ppu 200000 > ppu_vectors.hex
// -fwrapv: int32 overflow wraps (x * (1 << left_shift), acc + bias), as in hardware.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <random>

#include "tensorflow/lite/kernels/internal/common.h"

int main(int argc, char** argv) {
  const long n = argc > 1 ? atol(argv[1]) : 100000;
  std::mt19937_64 rng(2026);
  auto pick = [&](std::initializer_list<int64_t> v) { return *(v.begin() + rng() % v.size()); };
  for (long i = 0; i < n; ++i) {
    int32_t acc, bias, mult;
    int shift;
    switch (i % 4) {
      case 0:   // typical FC output stage
        acc = (int32_t)((int64_t)(rng() % 4000001) - 2000000);
        bias = (int32_t)((int64_t)(rng() % 200001) - 100000);
        mult = (int32_t)((1u << 30) + rng() % (1u << 30));
        shift = -(int)(rng() % 14);
        break;
      case 1:   // anything
        acc = (int32_t)rng();
        bias = (int32_t)rng();
        mult = (int32_t)(rng() & 0x7fffffff);
        shift = (int)(rng() % 62) - 31;
        break;
      case 2:   // edges
        acc = (int32_t)pick({INT32_MIN, INT32_MAX, 0, -1, 1, (1 << 30), -(1 << 30)});
        bias = (int32_t)pick({0, -1, 1, INT32_MIN, INT32_MAX});
        mult = (int32_t)pick({0, 1, (1 << 30), INT32_MAX, (1 << 30) + 1});
        shift = (int)pick({-31, -30, -1, 0, 1, 7, 30});
        break;
      default:  // small left shifts (multiplier > 1)
        acc = (int32_t)((int64_t)(rng() % 20001) - 10000);
        bias = (int32_t)((int64_t)(rng() % 2001) - 1000);
        mult = (int32_t)((1u << 30) + rng() % (1u << 30));
        shift = (int)(rng() % 8);
        break;
    }
    const int zp = (int)(rng() % 256) - 128;
    int lo = (int)(rng() % 256) - 128, hi = (int)(rng() % 256) - 128;
    if (i % 3 != 2) { lo = -128; hi = 127; }   // most layers: no fused activation
    if (lo > hi) { int t = lo; lo = hi; hi = t; }
    int32_t y = tflite::MultiplyByQuantizedMultiplier((int32_t)(acc + bias), mult, shift);
    y += zp;
    y = y < lo ? lo : (y > hi ? hi : y);
    printf("%08x %08x %08x %02x %02x %02x %02x %02x\n", (uint32_t)acc, (uint32_t)bias,
           (uint32_t)mult, (unsigned)(shift & 0x3f), (unsigned)(zp & 0xff), (unsigned)(lo & 0xff),
           (unsigned)(hi & 0xff), (unsigned)(y & 0xff));
  }
  return 0;
}
