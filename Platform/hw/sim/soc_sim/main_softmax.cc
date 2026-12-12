// Program for tb_soc: cycles of the softmax LUT kernel vs the TFLM reference
// on the real CPU RTL, plus an output check. Rows look like the model's
// attention scores (input scale 39.29, beta 1): valid keys near the max,
// masked keys at -128.
//
//   B=../../../build/sw/src
//   OUT=build_softmax MAIN=main_softmax.cc \
//     EXTRA_SRCS="$B/tensorflow/lite/kernels/internal/quantization_util.cc" \
//     EXTRA_INC="-I$B -I$B/third_party/gemmlowp -I$B/third_party/flatbuffers/include" ./build.sh
//   OUT=build_softmax ./run.sh +max_cycles=60000000
#include <stdio.h>
#include <string.h>

#include "perf.h"
#include "softmax_lut_core.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/softmax.h"

namespace {
constexpr int kDepth = 125;
constexpr int kRows = 8;
int8_t g_in[kRows * kDepth], g_ref[kRows * kDepth], g_lut[kRows * kDepth];
softmax_lut::Tables g_tab;
uint32_t seed = 1;
uint32_t rnd() { seed = seed * 1664525u + 1013904223u; return seed >> 8; }
}  // namespace

int main() {
  printf("\n[sim] softmax LUT bench\n");
  tflite::SoftmaxParams p = {};
  int shift;
  tflite::PreprocessSoftmaxScaling(1.0, (double)39.29224395751953f, 5, &p.input_multiplier, &shift);
  p.input_left_shift = shift;
  p.diff_min = -1.0 * tflite::CalculateInputRadius(5, p.input_left_shift);

  const int valid[kRows] = {12, 2, 20, 45, 125, 125, 60, 1};   // keys that are not masked
  for (int r = 0; r < kRows; ++r)
    for (int c = 0; c < kDepth; ++c)
      g_in[r * kDepth + c] = c < valid[r] ? (int8_t)(122 + rnd() % 6) : (int8_t)-128;

  const int32_t dims[2] = {kRows, kDepth};
  const tflite::RuntimeShape shape(2, dims);
  uint32_t t0 = perf_get_mcycle();
  tflite::reference_ops::Softmax(p, shape, g_in, shape, g_ref);
  uint32_t t1 = perf_get_mcycle();
  softmax_lut::Build(p, &g_tab);
  uint32_t t2 = perf_get_mcycle();
  softmax_lut::Run(g_tab, g_in, g_lut, kRows, kDepth);
  uint32_t t3 = perf_get_mcycle();

  int bad = 0;
  for (int i = 0; i < kRows * kDepth; ++i) bad += g_ref[i] != g_lut[i];
  const unsigned n = kRows * kDepth;
  printf("SOFTMAX,elements,%u\n", n);
  printf("SOFTMAX,reference,%u,cyc/elem x100 %u\n", (unsigned)(t1 - t0), (unsigned)((t1 - t0) * 100 / n));
  printf("SOFTMAX,lut_build,%u\n", (unsigned)(t2 - t1));
  printf("SOFTMAX,lut_run,%u,cyc/elem x100 %u\n", (unsigned)(t3 - t2), (unsigned)((t3 - t2) * 100 / n));
  printf("SOFTMAX,kvalid,%d,diff_min,%d\n", (int)g_tab.kvalid, p.diff_min);
  printf("SOFTMAX,mismatch,%d -> %s\n", bad, bad ? "FAIL" : "PASS");
  fflush(stdout);
  putchar(4);
  fflush(stdout);
  return 0;
}
