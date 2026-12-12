// Exhaustive check: the NPU_SmRecip step sequence == tflite::GetReciprocal(s, 12)
// for every s in 1 .. 2^31 - 1, then vectors for tb_sm_recip:
//   T=../../../../tflite-micro; g++ -O2 -fopenmp -std=c++17 -I$T -I$T/third_party/gemmlowp \
//     gen_recip_vectors.cc -o /tmp/gen_recip && /tmp/gen_recip recip_vectors.txt
#include <cstdio>
#include <cstdint>
#include "tensorflow/lite/kernels/internal/common.h"

static int32_t srdhm(int32_t a, int32_t b) {     // as the RTL: product, nudge, truncate
  if (a == INT32_MIN && b == INT32_MIN) return INT32_MAX;
  int64_t p = (int64_t)a * b;
  return (int32_t)((p + (1ll << 30)) >> 31);   // == nudge + truncate toward zero
}
static int32_t satshl(int32_t x, int e) {
  int32_t th = (1 << (31 - e)) - 1;
  if (x > th) return INT32_MAX;
  if (x < -th) return INT32_MIN;
  return (int32_t)((uint32_t)x << e);
}
static int32_t recip_hw(int32_t sum, int* shift) {
  uint32_t s = (uint32_t)sum;
  int clz = __builtin_clz(s);
  *shift = 35 - clz;                               // 12 - clz + 31 - 8
  int32_t hd = (int32_t)((s << clz) >> 1);
  int32_t x = (int32_t)((uint32_t)1515870810 + (uint32_t)srdhm(hd, -1010580540));
  for (int i = 0; i < 3; ++i) {
    int32_t q = (int32_t)((uint32_t)(1 << 29) - (uint32_t)srdhm(hd, x));
    x = (int32_t)((uint32_t)x + (uint32_t)satshl(srdhm(x, q), 2));
  }
  return satshl(x, 1);
}
int main(int argc, char** argv) {
  uint64_t bad = 0;
  uint32_t lo = 1, hi = 0x7fffffffu;
  #pragma omp parallel for reduction(+:bad) schedule(static, 1 << 20)
  for (int64_t v = lo; v <= hi; ++v) {
    int nb, sh;
    int32_t r = tflite::GetReciprocal((int32_t)v, 12, &nb);
    int32_t h = recip_hw((int32_t)v, &sh);
    if (r != h || sh != nb + 31 - 8) { if (bad < 5) printf("bad %lld: %d %d\n", (long long)v, r, h); ++bad; }
  }
  printf("checked 1..2^31-1, mismatches %llu\n", (unsigned long long)bad);
  if (argc > 1) {                                  // vectors for tb: sum scale shift
    FILE* f = fopen(argv[1], "w");
    uint32_t st = 12345;
    for (int i = 0; i < 4000; ++i) {
      int32_t v;
      if (i < 64) v = i < 32 ? (int32_t)(1u << (i % 31)) + (i >= 31) : (int32_t)((1u << (i - 32)) - 1) + (i == 32);
      else { st = st * 1103515245u + 12345u; v = (int32_t)((st >> 1) >> ((st >> 7) % 31)); if (v < 1) v = 1; }
      if (i == 63) v = 0x7fffffff;
      int sh; int32_t h = recip_hw(v, &sh);
      fprintf(f, "%08x %08x %02x\n", (uint32_t)v, (uint32_t)h, sh & 63);
    }
    fclose(f);
  }
  return bad != 0;
}
