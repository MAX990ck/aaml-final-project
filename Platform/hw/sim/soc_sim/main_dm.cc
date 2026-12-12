// Program for tb_soc: the NPU's COPY / RSUM / STAT / OUT modes driven by the
// real CPU RTL through the driver (npu::Copy, npu::Transpose0213,
// npu::RowSums, softmax_npu::Run). The CPU writes the inputs (dirty in the
// D-cache) and patterns over the outputs; results are compared with the
// CPU's own memcpy / transpose / sums / softmax_lut::Run, and the bytes
// around each output are checked.
//
//   B=<TFLM tree, e.g. a firmware build's src>
//   OUT=build_dm MAIN=main_dm.cc \
//     EXTRA_SRCS="../../../sw/project/npu_final.cc $B/tensorflow/lite/kernels/internal/quantization_util.cc" \
//     EXTRA_INC="-I$B -I$B/third_party/gemmlowp -I$B/third_party/flatbuffers/include" ./build.sh
//   OUT=build_dm ./run.sh +max_cycles=60000000
#include <stdio.h>
#include <string.h>

#include "npu_final.h"
#include "perf.h"
#include "softmax_npu.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"

namespace {

alignas(16) int8_t g_src[40000];
alignas(16) int8_t g_dst[40000];
alignas(16) int8_t g_ref[40000];
alignas(16) int32_t g_sums[80];
softmax_lut::Tables g_tab;

uint32_t g_seed = 3;
uint32_t Rnd() { g_seed = g_seed * 1664525u + 1013904223u; return g_seed >> 8; }

int g_pass = 0, g_total = 0;
void Report(const char* what, bool ok, int bad, uint32_t cyc) {
  printf("[sim] %-28s %s, %u cycles", what, ok && !bad ? "PASS" : "FAIL", (unsigned)cyc);
  if (bad) printf(" (%d wrong)", bad);
  printf("\n");
  g_pass += ok && !bad;
  ++g_total;
}

// out (n bytes at g_dst + off) vs g_ref, and the 16 bytes around it untouched
int Check(int off, int n) {
  int bad = 0;
  for (int i = 0; i < n; ++i) bad += g_dst[off + i] != g_ref[i];
  for (int i = 0; i < off; ++i) bad += g_dst[i] != (int8_t)0x5a;
  for (int i = off + n; i < off + n + 16; ++i) bad += g_dst[i] != (int8_t)0x5a;
  return bad;
}

void TestCopy(int n, int so, int dof) {
  for (int i = 0; i < n; ++i) g_src[so + i] = (int8_t)Rnd();
  memset(g_dst, 0x5a, sizeof(g_dst));
  memcpy(g_ref, g_src + so, n);
  uint32_t t0 = perf_get_mcycle();
  const bool ok = npu::Copy(g_src + so, g_dst + dof, (uint32_t)n);
  uint32_t t1 = perf_get_mcycle();
  static char name[48];   // not at the top of the stack: libc reads whole words past a string
  snprintf(name, sizeof(name), "copy %d (+%d -> +%d)", n, so, dof);
  Report(name, ok, Check(dof, n), t1 - t0);
}

void TestTranspose(int A, int B, int D) {
  const int n = A * B * D;
  for (int i = 0; i < n; ++i) g_src[i] = (int8_t)Rnd();
  memset(g_dst, 0x5a, sizeof(g_dst));
  for (int a = 0; a < A; ++a)
    for (int b = 0; b < B; ++b)
      for (int d = 0; d < D; ++d) g_ref[(b * A + a) * D + d] = g_src[(a * B + b) * D + d];
  uint32_t t0 = perf_get_mcycle();
  const bool ok = npu::Transpose0213(g_src, g_dst, A, B, D);
  uint32_t t1 = perf_get_mcycle();
  static char name[48];   // not at the top of the stack: libc reads whole words past a string
  snprintf(name, sizeof(name), "transpose [%d][%d][%d]", A, B, D);
  Report(name, ok, Check(0, n), t1 - t0);
}

// out over in (a RESHAPE alias): in place, and shifted by part of a row
void TestTransposeOverlap(int A, int B, int D, int shift) {
  const int n = A * B * D;
  int8_t* in = g_dst + 64;
  for (int i = 0; i < n; ++i) g_src[i] = (int8_t)Rnd();
  memset(g_dst, 0x5a, sizeof(g_dst));
  memcpy(in, g_src, n);
  for (int a = 0; a < A; ++a)
    for (int b = 0; b < B; ++b)
      for (int d = 0; d < D; ++d) g_ref[(b * A + a) * D + d] = g_src[(a * B + b) * D + d];
  uint32_t t0 = perf_get_mcycle();
  const bool ok = npu::Transpose0213(in, in + shift, A, B, D);
  uint32_t t1 = perf_get_mcycle();
  static char name[48];
  snprintf(name, sizeof(name), "transpose in place [%d][%d][%d] %+d", A, B, D, shift);
  int bad = 0;
  for (int i = 0; i < n; ++i) bad += in[shift + i] != g_ref[i];
  Report(name, ok, bad, t1 - t0);
}

void TestRowSums(int R, int C) {
  for (int i = 0; i < R * C; ++i) g_src[i] = (int8_t)Rnd();
  memset(g_sums, 0x5a, sizeof(g_sums));
  uint32_t t0 = perf_get_mcycle();
  const bool ok = npu::RowSums(g_src, R, C, g_sums);
  uint32_t t1 = perf_get_mcycle();
  int bad = 0;
  for (int r = 0; r < R; ++r) {
    int32_t s = 0;
    for (int c = 0; c < C; ++c) s += g_src[r * C + c];
    bad += g_sums[r] != s;
  }
  bad += g_sums[R] != 0x5a5a5a5a;
  static char name[48];   // not at the top of the stack: libc reads whole words past a string
  snprintf(name, sizeof(name), "row sums %dx%d", R, C);
  Report(name, ok, bad, t1 - t0);
}

void TestSoftmax(int R, int C) {
  // attention-like rows: some keys masked to -128, the rest close together
  for (int r = 0; r < R; ++r) {
    const int valid = 1 + (int)(Rnd() % (unsigned)C);
    const int spread = 1 + (int)(Rnd() % 64);
    for (int c = 0; c < C; ++c)
      g_src[r * C + c] = c < valid ? (int8_t)(127 - (int)(Rnd() % (unsigned)spread)) : (int8_t)-128;
  }
  softmax_lut::Run(g_tab, g_src, g_ref, R, C);
  memset(g_dst, 0x5a, sizeof(g_dst));
  uint32_t t0 = perf_get_mcycle();
  const bool ok = softmax_npu::Run(g_tab, g_src, g_dst, R, C);
  uint32_t t1 = perf_get_mcycle();
  static char name[48];   // not at the top of the stack: libc reads whole words past a string
  snprintf(name, sizeof(name), "softmax %dx%d", R, C);
  Report(name, ok, Check(0, R * C), t1 - t0);
}

}  // namespace

int main() {
  printf("\n[sim] NPU data movement / row ops system simulation\n");
#if defined(DM_OVERLAP_ONLY)
  TestTransposeOverlap(60, 8, 64, 0);
  TestTransposeOverlap(8, 60, 64, -40);
  TestTransposeOverlap(20, 8, 64, 24);
  printf("[sim] dm %d / %d PASS\n", g_pass, g_total);
  fflush(stdout);
  putchar(4);
  fflush(stdout);
  return 0;
#endif
  TestCopy(5000, 3, 1);
  TestCopy(4096, 0, 0);
  TestTranspose(20, 8, 64);       // [1,20,8,64] -> [1,8,20,64]: a run per b
  TestTranspose(8, 20, 64);       // the way back: a run per a, strided rows
  TestTranspose(5, 7, 33);
  TestRowSums(30, 512);
  TestRowSums(7, 37);
  // big enough for several chunks: the next chunk loads (async) while one runs
  TestCopy(36000, 1, 3);
  TestTranspose(60, 8, 64);
  TestTranspose(8, 60, 64);
  TestRowSums(64, 512);
  // the model's softmax parameters (input scale 39.29, beta 1)
  tflite::SoftmaxParams p = {};
  int shift;
  tflite::PreprocessSoftmaxScaling(1.0, (double)39.29224395751953f, 5, &p.input_multiplier, &shift);
  p.input_left_shift = shift;
  p.diff_min = -1.0 * tflite::CalculateInputRadius(5, p.input_left_shift);
  softmax_lut::Build(p, &g_tab);
  npu::CacheClean(&g_tab, sizeof(g_tab));
  TestSoftmax(24, 125);
  TestSoftmax(5, 37);
  TestSoftmax(280, 125);
  printf("[sim] dm %d / %d PASS\n", g_pass, g_total);
  fflush(stdout);
  putchar(4);  // tb_soc ends on 0x04
  fflush(stdout);
  return 0;
}
