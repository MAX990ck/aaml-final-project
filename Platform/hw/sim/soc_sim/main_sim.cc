// Program for tb_soc: the final project NPU driven by the real CPU RTL
// (custom instructions, D-cache coherence port) through the GEMM driver
// (npu_final.cc). The CPU writes the operands, so they sit dirty in the
// D-cache and the NPU's range clean / flush must get them to memory. Small
// FULLY_CONNECTED / BATCH_MATMUL layers (unaligned tensors, both B layouts,
// a second M chunk) are checked against TFLM's reference kernels. Every
// case runs twice: round 0 with C dirty in the D-cache, round 1 with C
// still cached clean from round 0's check (the flush must invalidate it).
// Ranges of 16+ lines use the D-cache set walk (NPU_CohMaint).
//
//   B=../../../build/sw/src          (or any TFLM source tree)
//   OUT=build MAIN=main_sim.cc EXTRA_SRCS="../../../sw/project/npu_final.cc" \
//     EXTRA_INC="-I$B -I$B/third_party/gemmlowp -I$B/third_party/flatbuffers/include" ./build.sh
//   OUT=build ./run.sh +max_cycles=20000000
#include <stdio.h>
#include <string.h>

#include "npu_final.h"
#include "perf.h"
#include "tensorflow/lite/kernels/internal/reference/batch_matmul.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/fully_connected.h"
#include "tensorflow/lite/kernels/internal/types.h"

namespace {

struct Case {
  int bmm, M, K, N, kxn, bias, a_zp, b_zp, out_zp, a_off, c_off;
};

const Case kCases[] = {
    {0, 13, 37, 29, 0, 1, 17, 0, 9, 1, 3},     // FC, odd sizes, unaligned
    {0, 6, 64, 40, 0, 0, -128, 0, -5, 0, 0},   // FC, no bias
    {1, 13, 37, 29, 0, 0, 22, 11, 8, 2, 1},    // BMM adj_y (N x K)
    {1, 11, 30, 21, 1, 0, -128, -13, -14, 3, 2},// BMM K x N
    {0, 70, 2048, 1, 0, 1, 5, 0, 1, 1, 1},     // FC, K = 2048: two M chunks (64 + 6)
    {0, 3, 512, 150, 0, 1, -7, 5, 2, 1, 2},    // FC, 3 N tiles: async LOAD_B, two banks
};

alignas(16) int8_t g_a[70 * 2048 + 8];
alignas(16) int8_t g_b[512 * 150];
alignas(16) int8_t g_bnk[512 * 150];
alignas(16) int32_t g_bias[160];
alignas(16) int8_t g_ref[4096];
alignas(16) int8_t g_out[4096 + 16];

uint32_t g_seed = 7;
int8_t Rnd8() { g_seed = g_seed * 1664525u + 1013904223u; return (int8_t)(g_seed >> 24); }

bool RunCase(int idx, const Case& c, int round) {
  const int M = c.M, K = c.K, N = c.N;
  int8_t* a = g_a + c.a_off;
  int8_t* out = g_out + c.c_off;
  for (int i = 0; i < M * K; ++i) a[i] = Rnd8();
  for (int i = 0; i < N * K; ++i) g_bnk[i] = Rnd8();
  for (int i = 0; i < N; ++i) g_bias[i] = (int32_t)(Rnd8()) * 300;
  for (int n = 0; n < N; ++n)
    for (int k = 0; k < K; ++k) {
      if (c.kxn) g_b[k * N + n] = g_bnk[n * K + k];
      else       g_b[n * K + k] = g_bnk[n * K + k];
    }
  tflite::FullyConnectedParams p;
  p.input_offset = -c.a_zp;
  p.weights_offset = -c.b_zp;
  p.output_offset = c.out_zp;
  p.output_multiplier = 1518500250;   // ~0.707
  p.output_shift = -9;
  p.quantized_activation_min = -128;
  p.quantized_activation_max = 127;
  if (!c.bmm) {
    int32_t di[2] = {M, K}, df[2] = {N, K}, db[1] = {N}, dout[2] = {M, N};
    tflite::reference_integer_ops::FullyConnected(
        p, tflite::RuntimeShape(2, di), a, tflite::RuntimeShape(2, df), g_bnk,
        tflite::RuntimeShape(1, db), c.bias ? g_bias : nullptr, tflite::RuntimeShape(2, dout),
        g_ref);
  } else {
    int32_t dr[2] = {N, K}, dl[2] = {K, M}, dout[2] = {M, N};
    tflite::reference_ops::BatchMatMul<int8_t, int32_t>(
        p, tflite::RuntimeShape(2, dr), g_bnk, tflite::RuntimeShape(2, dl), a,
        tflite::RuntimeShape(2, dout), g_ref);
  }
  if (round == 0) {
    memset(g_out, 0x5a, sizeof(g_out));   // dirty lines over C
  }
  else {                                  // C cached clean; reset only the guards
    for (int i = 0; i < c.c_off; ++i) g_out[i] = 0x5a;
    for (int i = c.c_off + M * N; i < c.c_off + M * N + 8; ++i) g_out[i] = 0x5a;
  }

  npu::GemmJob j;
  j.a = a;  j.lda = K;
  j.b = g_b;  j.b_kxn = c.kxn != 0;  j.ldb = c.kxn ? N : K;
  j.bias = c.bias ? g_bias : nullptr;
  j.c = out;  j.ldc = N;
  j.M = M;  j.K = K;  j.N = N;
  j.oa = -c.a_zp;  j.ob = -c.b_zp;
  j.out_zp = c.out_zp;  j.act_min = -128;  j.act_max = 127;
  j.mult = p.output_multiplier;  j.shift = p.output_shift;
  j.coh_a = true;  j.coh_b = true;  j.coh_c = true;
  if (c.bias) npu::CacheClean(g_bias, (uint32_t)(N * 4));
  uint32_t t0 = perf_get_mcycle();
  const bool ok = npu::Gemm(j);
  uint32_t t1 = perf_get_mcycle();

  int bad = 0, first = -1;
  for (int i = 0; i < M * N; ++i)
    if (out[i] != g_ref[i]) { if (first < 0) first = i; ++bad; }
  for (int i = 0; i < c.c_off; ++i) if (g_out[i] != 0x5a) ++bad;
  for (int i = c.c_off + M * N; i < c.c_off + M * N + 8; ++i) if (g_out[i] != 0x5a) ++bad;
  printf("[sim] case %d.%d %s M %d K %d N %d: %s, npu %u cycles", idx, round, c.bmm ? "BMM" : "FC", M, K, N,
         (ok && !bad) ? "PASS" : "FAIL", (unsigned)(t1 - t0));
  if (bad && first >= 0) printf(" (%d wrong, first %d: %d vs %d)", bad, first, out[first], g_ref[first]);
  printf("\n");
  return ok && !bad;
}

}  // namespace

int main() {
  printf("\n[sim] final project NPU system simulation\n");
  printf("[sim] COMP %s\n", cfu_raw_op(0, 3, 10, 20) == 33 ? "ok" : "FAIL");
  int pass = 0;
  const int n = (int)(sizeof(kCases) / sizeof(kCases[0]));
  for (int r = 0; r < 2; ++r)
    for (int i = 0; i < n; ++i) pass += RunCase(i, kCases[i], r);
  printf("[sim] %d / %d PASS\n", pass, 2 * n);

  // coherence cost: 64 KiB of g_a, lines absent / dirty; 256 B (line by line)
  uint32_t t0 = perf_get_mcycle();
  npu::CacheClean(g_a, 65536);
  uint32_t t1 = perf_get_mcycle();
  for (int i = 0; i < 65536; i += 32) g_a[i] = (int8_t)i;
  uint32_t t2 = perf_get_mcycle();
  npu::CacheFlush(g_a, 65536);
  uint32_t t3 = perf_get_mcycle();
  npu::CacheClean(g_a, 256);
  uint32_t t4 = perf_get_mcycle();
  printf("[sim] coh: clean 64K %u, flush 64K (32K dirty in cache) %u, clean 256B %u cycles\n",
         (unsigned)(t1 - t0), (unsigned)(t3 - t2), (unsigned)(t4 - t3));
  fflush(stdout);
  putchar(4);  // tb_soc ends on 0x04
  fflush(stdout);
  return 0;
}
