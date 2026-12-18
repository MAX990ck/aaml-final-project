// Test cases for the whole NPU (tb_npu): int8 FULLY_CONNECTED and
// BATCH_MATMUL layers, expected outputs from TFLM's own reference kernels,
// called the way the micro kernels call them:
//   FC   reference_integer_ops::FullyConnected (per-tensor mult / shift,
//        input and filter offsets, optional bias)
//   BMM  reference_ops::BatchMatMul<int8_t, int32_t>(rhs [N][K], lhs) with
//        input_offset = -lhs_zp, weights_offset = -rhs_zp (micro
//        batch_matmul.cc EvalInt8; a k-major rhs is transposed first)
//
// Format (decimal, whitespace separated):
//   ncases
//   per case: type(0 FC, 1 BMM) M K N kxn has_bias a_zp b_zp out_zp
//             act_min act_max mult shift a_off b_off c_off c_stride a_stride
//     A  M x K (row-major [m][k])
//     B  stored order: kxn = 0: N x K ([n][k]), kxn = 1: K x N ([k][n])
//     bias N (if has_bias)
//     expected M x N
//   a_off / b_off / c_off: byte offsets of the tensors (alignment tests),
//   a_stride: bytes between A rows (K = dense), c_stride: between C rows.
//
//   B=<TFLM src>; g++ -O2 -fwrapv -std=c++14 -I$B -I$B/third_party/gemmlowp \
//     gen_npu_vectors.cc -o gen_npu && ./gen_npu > npu_vectors.txt
#include <math.h>
#include <stdint.h>
#include <stdio.h>

#include <random>
#include <vector>

#include "tensorflow/lite/kernels/internal/reference/batch_matmul.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/fully_connected.h"
#include "tensorflow/lite/kernels/internal/types.h"

struct Case { int type, M, K, N, kxn, bias, a_pad, c_pad; };

int main() {
  const Case cases[] = {
      // FC (type 0): filter is N x K
      {0, 1, 16, 16, 0, 1, 0, 0},    {0, 7, 100, 50, 0, 1, 0, 0},   {0, 125, 64, 64, 0, 1, 0, 0},
      {0, 125, 512, 64, 0, 1, 0, 0}, {0, 64, 2048, 16, 0, 1, 0, 0}, {0, 1, 512, 64, 0, 1, 0, 0},
      {0, 33, 48, 40, 0, 0, 5, 9},   {0, 20, 77, 130, 0, 1, 3, 0},  {0, 3, 2, 3, 0, 1, 0, 2},
      // BMM (type 1): attention shapes and odd ones, both rhs layouts
      {1, 125, 64, 125, 0, 0, 0, 0}, {1, 125, 125, 64, 1, 0, 0, 0}, {1, 13, 37, 29, 0, 0, 0, 0},
      {1, 13, 37, 29, 1, 0, 2, 3},   {1, 60, 16, 200, 0, 0, 0, 0},  {1, 9, 300, 18, 1, 0, 1, 1},
      // M * NB = 2000 C words: past the first 1024
      {0, 125, 128, 256, 0, 1, 0, 0},
  };
  const int ncases = (int)(sizeof(cases) / sizeof(cases[0]));
  std::mt19937 rng(11);
  auto rnd = [&](int lo, int hi) { return lo + (int)(rng() % (unsigned)(hi - lo + 1)); };
  printf("%d\n", ncases);
  for (int ci = 0; ci < ncases; ++ci) {
    const Case& c = cases[ci];
    const int M = c.M, K = c.K, N = c.N;
    std::vector<int8_t> A(M * K), Bnk(N * K), Bst(N * K), out(M * N);
    std::vector<int32_t> bias(N);
    for (auto& v : A) v = (int8_t)rnd(-128, 127);
    for (auto& v : Bnk) v = (int8_t)rnd(-128, 127);
    if (ci == 9) for (int i = 0; i < M * K; i += 7) A[i] = -128;   // extremes
    for (auto& v : bias) v = rnd(-200000, 200000);
    // stored B
    for (int n = 0; n < N; ++n)
      for (int k = 0; k < K; ++k) {
        if (c.kxn) Bst[k * N + n] = Bnk[n * K + k];
        else       Bst[n * K + k] = Bnk[n * K + k];
      }
    // quantization: a / b zero points, a multiplier that keeps outputs in range
    const int a_zp = (ci % 5 == 1) ? -128 : rnd(-128, 127);
    const int b_zp = (c.type == 0 && ci % 3 != 2) ? 0 : rnd(-60, 60);
    const int out_zp = rnd(-128, 127);
    int act_min = -128, act_max = 127;
    if (ci == 3) act_min = out_zp;                 // fused ReLU
    const double real = 40.0 / (sqrt((double)K) * 140.0 * 75.0);
    int shift = 0;
    double q = frexp(real, &shift);                // real = q * 2^shift, q in [0.5, 1)
    int32_t mult = (int32_t)llround(q * (double)(1ll << 31));
    if (mult == (1ll << 31)) { mult /= 2; ++shift; }
    if (ci == 8) { mult = 0x7fffffff; shift = 3; }  // left shift, saturation

    tflite::FullyConnectedParams p;
    p.input_offset = -a_zp;
    p.weights_offset = -b_zp;
    p.output_offset = out_zp;
    p.output_multiplier = mult;
    p.output_shift = shift;
    p.quantized_activation_min = act_min;
    p.quantized_activation_max = act_max;
    if (c.type == 0) {
      int32_t di[2] = {M, K}, df[2] = {N, K}, db[1] = {N}, dout[2] = {M, N};
      tflite::reference_integer_ops::FullyConnected(
          p, tflite::RuntimeShape(2, di), A.data(), tflite::RuntimeShape(2, df), Bnk.data(),
          tflite::RuntimeShape(1, db), c.bias ? bias.data() : nullptr,
          tflite::RuntimeShape(2, dout), out.data());
    } else {
      // micro EvalInt8: rhs (as N x K) first, lhs shape swapped to K x M
      int32_t dr[2] = {N, K}, dl[2] = {K, M}, dout[2] = {M, N};
      tflite::reference_ops::BatchMatMul<int8_t, int32_t>(
          p, tflite::RuntimeShape(2, dr), Bnk.data(), tflite::RuntimeShape(2, dl), A.data(),
          tflite::RuntimeShape(2, dout), out.data());
    }

    const int a_off = rnd(0, 3), b_off = rnd(0, 3), c_off = rnd(0, 3);
    const int a_stride = K + c.a_pad, c_stride = N + c.c_pad;
    printf("%d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d\n", c.type, M, K, N, c.kxn,
           c.bias, a_zp, b_zp, out_zp, act_min, act_max, mult, shift, a_off, b_off, c_off,
           c_stride, a_stride);
    for (auto v : A) printf("%d ", v);
    printf("\n");
    for (auto v : Bst) printf("%d ", v);
    printf("\n");
    if (c.bias) {
      for (auto v : bias) printf("%d ", v);
      printf("\n");
    }
    for (auto v : out) printf("%d ", v);
    printf("\n");
  }
  return 0;
}
