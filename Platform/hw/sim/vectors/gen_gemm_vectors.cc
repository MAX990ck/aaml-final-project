// Test cases for NPU_GemmCore: int8 GEMM + per-tensor requant, expected
// values from TFLM's MultiplyByQuantizedMultiplier (the FullyConnected output
// stage with the input zero point folded into the bias).
//
// Format (decimal, whitespace separated):
//   ncases
//   per case: M KB NB nruns zp act_min act_max
//     per run: init drain, then A (M x K/nruns, row-major),
//              then B (K/nruns x N, row-major [k][n])
//     N lines: bias mult shift (mult / shift the same on every line: the
//       core takes one pair, cfg_mult / cfg_shift)
//     M x N expected int8
//
//   B=<TFLM src>; g++ -O2 -fwrapv -std=c++14 -I$B -I$B/third_party/gemmlowp \
//     gen_gemm_vectors.cc -o gen_gemm && ./gen_gemm > gemm_vectors.txt
#include <stdint.h>
#include <stdio.h>

#include <random>
#include <vector>

#include "tensorflow/lite/kernels/internal/common.h"

struct Case { int M, K, N, runs; };

int main() {
  const Case cases[] = {
      {1, 16, 16, 1},   {5, 64, 32, 1},    {40, 32, 48, 1},  {125, 64, 32, 1},
      {20, 512, 16, 1}, {64, 128, 128, 1}, {30, 64, 32, 2},  {3, 48, 80, 3},
      {125, 128, 256, 2},                                // M * NB = 2000 C words
  };
  std::mt19937 rng(7);
  auto i8 = [&]() { int v = (int)(rng() % 256) - 128; return (rng() % 16 == 0) ? -128 : v; };
  printf("%d\n", (int)(sizeof(cases) / sizeof(cases[0])));
  for (const Case& c : cases) {
    const int KB = c.K / 16 / c.runs, NB = c.N / 16;
    const int zp = (int)(rng() % 256) - 128;
    int lo = -128, hi = 127;
    if (&c == &cases[3]) { lo = zp; }                 // a fused ReLU-like clamp
    std::vector<int> A(c.M * c.K), B(c.K * c.N), bias(c.N), mult(c.N), shift(c.N);
    for (auto& v : A) v = i8();
    for (auto& v : B) v = i8();
    const int ci = (int)(&c - cases);
    const int mu = (int)((1u << 30) + rng() % (1u << 30));
    const int sh = (ci % 4 == 3) ? (int)(rng() % 3) : -(int)(rng() % 13);   // some left shifts
    for (int n = 0; n < c.N; ++n) {
      bias[n] = (int)(rng() % 200001) - 100000;
      mult[n] = mu;
      shift[n] = sh;
    }
    printf("%d %d %d %d %d %d %d\n", c.M, KB, NB, c.runs, zp, lo, hi);
    const int Kr = c.K / c.runs;
    for (int r = 0; r < c.runs; ++r) {
      printf("%d %d\n", r == 0, r == c.runs - 1);
      for (int m = 0; m < c.M; ++m)
        for (int k = 0; k < Kr; ++k) printf("%d ", A[m * c.K + r * Kr + k]);
      printf("\n");
      for (int k = 0; k < Kr; ++k)
        for (int n = 0; n < c.N; ++n) printf("%d ", B[(r * Kr + k) * c.N + n]);
      printf("\n");
    }
    for (int n = 0; n < c.N; ++n) printf("%d %d %d\n", bias[n], mult[n], shift[n]);
    for (int m = 0; m < c.M; ++m) {
      for (int n = 0; n < c.N; ++n) {
        int32_t acc = 0;
        for (int k = 0; k < c.K; ++k) acc += A[m * c.K + k] * B[k * c.N + n];
        acc += bias[n];
        int32_t y = tflite::MultiplyByQuantizedMultiplier(acc, mult[n], shift[n]) + zp;
        y = y < lo ? lo : (y > hi ? hi : y);
        printf("%d ", y);
      }
      printf("\n");
    }
  }
  return 0;
}
