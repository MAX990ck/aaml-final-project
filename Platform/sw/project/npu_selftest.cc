// NPU self test (Lab menu): FULLY_CONNECTED and BATCH_MATMUL layers of the
// BERT shapes (and odd ones) on the final project NPU, against TFLM's
// reference kernels on the CPU, with random data. Prints PASS / FAIL and the
// cycles of both. Then the elementwise path (npu::Ew, a random table) in the
// broadcast patterns of BERT, against the CPU's own lookup, and the ARITH
// modes (random H0 / H1 / thresholds, against the same form on the CPU).
// Then the data
// movement / row ops at the model's sizes: RESHAPE copy, both TRANSPOSEs,
// MEAN row sums, softmax (vs softmax_lut::Run, i.e. the reference).
#include "npu_selftest.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "npu_final.h"
#include "perf.h"
#include "softmax_npu.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/batch_matmul.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/fully_connected.h"
#include "tensorflow/lite/kernels/internal/types.h"

namespace {

struct Case {
  const char* name;
  int bmm;        // 0 FC (filter N x K), 1 BMM
  int M, K, N;
  int kxn;        // BMM rhs K x N
  int bias;
  int a_zp, b_zp, out_zp;
};

const Case kCases[] = {
    {"fc  qkv/out  125x512x512 (tile)", 0, 125, 512, 512, 0, 1, -56, 0, -3},
    {"fc  ffn_down 125x2048x64 (tile)", 0, 125, 2048, 64, 0, 1, -128, 0, -65},
    {"fc  odd      7x100x50", 0, 7, 100, 50, 0, 1, 17, 0, 9},
    {"fc  no bias  33x48x40", 0, 33, 48, 40, 0, 0, 3, 5, -7},
    {"bmm qk       125x64x125 adj_y", 1, 125, 64, 125, 0, 0, 22, 11, 8},
    {"bmm av       125x125x64", 1, 125, 125, 64, 1, 0, -128, -13, -14},
    {"bmm odd      13x37x29", 1, 13, 37, 29, 1, 0, 5, -9, 4},
};

alignas(16) int8_t g_a[125 * 2048];
alignas(16) int8_t g_b[2048 * 512];
alignas(16) int8_t g_bnk[2048 * 512];
alignas(16) int32_t g_bias[512];
alignas(16) int8_t g_ref[125 * 512];
alignas(16) int8_t g_out[125 * 512 + 64];

uint32_t g_seed = 1;
inline int8_t Rnd8() {
  g_seed = g_seed * 1664525u + 1013904223u;
  return (int8_t)(g_seed >> 24);
}
inline int32_t RndBias() {
  g_seed = g_seed * 1664525u + 1013904223u;
  return (int32_t)(g_seed >> 14) - 131072;
}

// real scale ~ 40 / (sqrt(K) * 140 * 75) as a quantized multiplier
void MakeMultiplier(int K, int32_t* mult, int* shift) {
  double real = 40.0 / (__builtin_sqrt((double)K) * 140.0 * 75.0);
  int s = 0;
  while (real < 0.5) { real *= 2.0; --s; }
  *mult = (int32_t)(real * 2147483648.0);
  *shift = s;
}

bool RunCase(const Case& c) {
  const int M = c.M, K = c.K, N = c.N;
  for (int i = 0; i < M * K; ++i) g_a[i] = Rnd8();
  for (int i = 0; i < N * K; ++i) g_bnk[i] = Rnd8();
  for (int i = 0; i < N; ++i) g_bias[i] = RndBias();
  for (int n = 0; n < N; ++n)
    for (int k = 0; k < K; ++k) {
      if (c.kxn) g_b[k * N + n] = g_bnk[n * K + k];
      else       g_b[n * K + k] = g_bnk[n * K + k];
    }
  int32_t mult;
  int shift;
  MakeMultiplier(K, &mult, &shift);
  tflite::FullyConnectedParams p;
  p.input_offset = -c.a_zp;
  p.weights_offset = -c.b_zp;
  p.output_offset = c.out_zp;
  p.output_multiplier = mult;
  p.output_shift = shift;
  p.quantized_activation_min = -128;
  p.quantized_activation_max = 127;

  uint32_t t0 = perf_get_mcycle();
  if (!c.bmm) {
    int32_t di[2] = {M, K}, df[2] = {N, K}, db[1] = {N}, dout[2] = {M, N};
    tflite::reference_integer_ops::FullyConnected(
        p, tflite::RuntimeShape(2, di), g_a, tflite::RuntimeShape(2, df), g_bnk,
        tflite::RuntimeShape(1, db), c.bias ? g_bias : nullptr, tflite::RuntimeShape(2, dout),
        g_ref);
  } else {
    int32_t dr[2] = {N, K}, dl[2] = {K, M}, dout[2] = {M, N};
    tflite::reference_ops::BatchMatMul<int8_t, int32_t>(
        p, tflite::RuntimeShape(2, dr), g_bnk, tflite::RuntimeShape(2, dl), g_a,
        tflite::RuntimeShape(2, dout), g_ref);
  }
  uint32_t t1 = perf_get_mcycle();

  memset(g_out, 0x5a, sizeof(g_out));
  npu::GemmJob j;
  j.a = g_a;
  j.lda = K;
  j.b = g_b;
  j.b_kxn = c.kxn != 0;
  j.ldb = c.kxn ? N : K;
  j.bias = c.bias ? g_bias : nullptr;
  j.c = g_out;
  j.ldc = N;
  j.M = M;
  j.K = K;
  j.N = N;
  j.oa = -c.a_zp;
  j.ob = -c.b_zp;
  j.out_zp = c.out_zp;
  j.act_min = -128;
  j.act_max = 127;
  j.mult = mult;
  j.shift = shift;
  j.coh_a = true;
  j.coh_b = true;
  j.coh_c = true;
  // the bias is written by the CPU here (constant in the model)
  if (c.bias) npu::CacheClean(g_bias, (uint32_t)(N * 4));
  uint32_t t2 = perf_get_mcycle();
  const bool ok = npu::Gemm(j);
  uint32_t t3 = perf_get_mcycle();

  int bad = 0, first = -1;
  for (int i = 0; i < M * N; ++i)
    if (g_out[i] != g_ref[i]) { if (first < 0) first = i; ++bad; }
  for (int i = M * N; i < (int)sizeof(g_out) && i < M * N + 64; ++i)
    if (g_out[i] != 0x5a) ++bad;
  printf("  %-34s %s  npu %9u cyc  cpu %10u cyc", c.name, (ok && bad == 0) ? "PASS" : "FAIL",
         (unsigned)(t3 - t2), (unsigned)(t1 - t0));
  if (!ok) printf("  (NPU error)");
  if (bad) printf("  %d wrong, first at %d: npu %d ref %d", bad, first, g_out[first], g_ref[first]);
  printf("\n");
  return ok && bad == 0;
}

// ---------------- elementwise ----------------
struct EwCase {
  const char* name;
  int R, C, mx, my;
};

const EwCase kEwCases[] = {
    {"ew  full + full  125x512", 125, 512, npu::kEwFull, npu::kEwFull},
    {"ew  full + row   125x512", 125, 512, npu::kEwFull, npu::kEwRow},
    {"ew  row  x col   125x512", 125, 512, npu::kEwRow, npu::kEwCol},
    {"ew  col  - full  125x512", 125, 512, npu::kEwCol, npu::kEwFull},
    {"ew  full + col   500x125", 500, 125, npu::kEwFull, npu::kEwCol},
    {"ew  full * scal  500x125", 500, 125, npu::kEwFull, npu::kEwScalar},
    {"ew  odd          37x19", 37, 19, npu::kEwScalar, npu::kEwFull},
};

inline int8_t EwVal(const int8_t* p, int mode, int r, int c, int C) {
  switch (mode) {
    case npu::kEwFull: return p[r * C + c];
    case npu::kEwRow: return p[r];
    case npu::kEwCol: return p[c];
    default: return p[0];
  }
}

bool RunEwCase(const EwCase& c, const int8_t* tab) {
  const int R = c.R, C = c.C;
  int8_t* x = g_a;
  int8_t* y = g_bnk;
  for (int i = 0; i < R * C; ++i) { x[i] = Rnd8(); y[i] = Rnd8(); }
  uint32_t t0 = perf_get_mcycle();
  for (int r = 0; r < R; ++r)
    for (int k = 0; k < C; ++k) {
      const uint8_t a = (uint8_t)EwVal(x, c.mx, r, k, C), b = (uint8_t)EwVal(y, c.my, r, k, C);
      g_ref[r * C + k] = tab[((a ^ 0x80u) << 8) | (b ^ 0x80u)];
    }
  uint32_t t1 = perf_get_mcycle();
  memset(g_out, 0x5a, sizeof(g_out));
  npu::EwJob j;
  j.table = tab;  j.x = x;  j.x_mode = c.mx;  j.y = y;  j.y_mode = c.my;
  j.out = g_out;  j.R = R;  j.C = C;
  uint32_t t2 = perf_get_mcycle();
  const bool ok = npu::Ew(j);
  uint32_t t3 = perf_get_mcycle();
  int bad = 0, first = -1;
  for (int i = 0; i < R * C; ++i)
    if (g_out[i] != g_ref[i]) { if (first < 0) first = i; ++bad; }
  for (int i = R * C; i < (int)sizeof(g_out) && i < R * C + 64; ++i)
    if (g_out[i] != 0x5a) ++bad;
  printf("  %-34s %s  npu %9u cyc  cpu %10u cyc", c.name, (ok && bad == 0) ? "PASS" : "FAIL",
         (unsigned)(t3 - t2), (unsigned)(t1 - t0));
  if (!ok) printf("  (NPU error)");
  if (bad && first >= 0) printf("  %d wrong, first at %d: npu %d ref %d", bad, first, g_out[first], g_ref[first]);
  printf("\n");
  return ok && bad == 0;
}

// ---------------- ARITH modes ----------------
struct ArCase {
  const char* name;
  int mode, R, C, mx, my;
};

const ArCase kArCases[] = {
    {"ew  arith add full + full 125x512", NPU_EWM_AADD, 125, 512, npu::kEwFull, npu::kEwFull},
    {"ew  arith mul row  x col  125x512", NPU_EWM_AMUL, 125, 512, npu::kEwRow, npu::kEwCol},
    {"ew  arith sqd full - row  125x512", NPU_EWM_ASQD, 125, 512, npu::kEwFull, npu::kEwRow},
};

alignas(32) int32_t g_ar[768];

inline int32_t ArV(int mode, int32_t a, int32_t b) {
  return mode == NPU_EWM_AMUL ? a * b : mode == NPU_EWM_ASQD ? (a - b) * (a - b) : a + b;
}

bool RunArCase(const ArCase& c) {
  const int R = c.R, C = c.C;
  // H0 / H1 in the ranges the driver allows; thresholds: sorted v samples
  const int32_t lim = c.mode == NPU_EWM_AADD ? (1 << 20) : c.mode == NPU_EWM_AMUL ? 255 : 23000;
  for (int i = 0; i < 512; ++i) {
    g_seed = g_seed * 1664525u + 1013904223u;
    g_ar[i] = (int32_t)(g_seed % (uint32_t)(2 * lim + 1)) - lim;
  }
  int32_t* t = g_ar + 512;
  for (int j = 0; j < 255; ++j) {
    int32_t v = ArV(c.mode, g_ar[(uint8_t)Rnd8()], g_ar[256 + (uint8_t)Rnd8()]);
    int k = j;
    while (k > 0 && t[k - 1] > v) { t[k] = t[k - 1]; --k; }
    t[k] = v;
  }
  t[254] = 0x7fffffff;                         // never reached
  g_ar[767] = 0;
  npu::CacheClean(g_ar, sizeof(g_ar));
  int8_t* x = g_a;
  int8_t* y = g_bnk;
  for (int i = 0; i < R * C; ++i) { x[i] = Rnd8(); y[i] = Rnd8(); }
  uint32_t t0 = perf_get_mcycle();
  for (int r = 0; r < R; ++r)
    for (int k = 0; k < C; ++k) {
      const int32_t v = ArV(c.mode, g_ar[EwVal(x, c.mx, r, k, C) + 128], g_ar[256 + EwVal(y, c.my, r, k, C) + 128]);
      int lo = 0, n = 255;                     // thresholds <= v
      while (n > 0) {
        const int h = n >> 1;
        if (t[lo + h] <= v) { lo += h + 1; n -= h + 1; } else n = h;
      }
      g_ref[r * C + k] = (int8_t)(lo - 128);
    }
  uint32_t t1 = perf_get_mcycle();
  memset(g_out, 0x5a, sizeof(g_out));
  npu::EwJob j;
  j.table = nullptr;  j.arith = g_ar;  j.arith_mode = c.mode;
  j.x = x;  j.x_mode = c.mx;  j.y = y;  j.y_mode = c.my;
  j.out = g_out;  j.R = R;  j.C = C;
  uint32_t t2 = perf_get_mcycle();
  const bool ok = npu::Ew(j);
  uint32_t t3 = perf_get_mcycle();
  int bad = 0, first = -1;
  for (int i = 0; i < R * C; ++i)
    if (g_out[i] != g_ref[i]) { if (first < 0) first = i; ++bad; }
  for (int i = R * C; i < (int)sizeof(g_out) && i < R * C + 64; ++i)
    if (g_out[i] != 0x5a) ++bad;
  printf("  %-34s %s  npu %9u cyc  cpu %10u cyc", c.name, (ok && bad == 0) ? "PASS" : "FAIL",
         (unsigned)(t3 - t2), (unsigned)(t1 - t0));
  if (!ok) printf("  (NPU error)");
  if (bad && first >= 0) printf("  %d wrong, first at %d: npu %d ref %d", bad, first, g_out[first], g_ref[first]);
  printf("\n");
  return ok && bad == 0;
}

// ---------------- data movement / row ops ----------------
softmax_lut::Tables g_sm_tab;

void DmReport(const char* name, bool ok, int bad, uint32_t npu_cyc, uint32_t cpu_cyc, int* pass) {
  printf("  %-34s %s  npu %9u cyc  cpu %10u cyc", name, (ok && bad == 0) ? "PASS" : "FAIL",
         (unsigned)npu_cyc, (unsigned)cpu_cyc);
  if (!ok) printf("  (NPU not used / error)");
  if (bad) printf("  %d wrong", bad);
  printf("\n");
  *pass += (ok && bad == 0) ? 1 : 0;
}

int RunDmCases(int* total) {
  int pass = 0;
  int8_t* src = g_a;
  int8_t* ref = g_ref;
  int8_t* dst = g_out;
  const int n = 125 * 512;
  for (int i = 0; i < n; ++i) src[i] = Rnd8();

  // RESHAPE: a copy
  uint32_t t0 = perf_get_mcycle();
  memcpy(ref, src, n);
  uint32_t t1 = perf_get_mcycle();
  memset(dst, 0x5a, sizeof(g_out));
  bool ok = npu::Copy(src, dst, n);
  uint32_t t2 = perf_get_mcycle();
  int bad = 0;
  for (int i = 0; i < n; ++i) bad += dst[i] != ref[i];
  DmReport("dm  copy (RESHAPE)  64000 B", ok, bad, t2 - t1, t1 - t0, &pass);

  // TRANSPOSE (0, 2, 1, 3): [125][8][64] and back
  const int dims[2][3] = {{125, 8, 64}, {8, 125, 64}};
  for (int k = 0; k < 2; ++k) {
    const int A = dims[k][0], B = dims[k][1], D = dims[k][2];
    t0 = perf_get_mcycle();
    for (int a = 0; a < A; ++a)
      for (int b = 0; b < B; ++b) memcpy(ref + (b * A + a) * D, src + (a * B + b) * D, D);
    t1 = perf_get_mcycle();
    memset(dst, 0x5a, sizeof(g_out));
    ok = npu::Transpose0213(src, dst, A, B, D);
    t2 = perf_get_mcycle();
    bad = 0;
    for (int i = 0; i < n; ++i) bad += dst[i] != ref[i];
    DmReport(k == 0 ? "dm  transpose 125x8x64" : "dm  transpose 8x125x64", ok, bad, t2 - t1,
             t1 - t0, &pass);
  }

  // MEAN: row sums of [125][512]
  int32_t* sums = reinterpret_cast<int32_t*>(g_bias);
  int32_t want[125];
  t0 = perf_get_mcycle();
  for (int r = 0; r < 125; ++r) {
    int32_t s = 0;
    for (int c = 0; c < 512; ++c) s += src[r * 512 + c];
    want[r] = s;
  }
  t1 = perf_get_mcycle();
  ok = npu::RowSums(src, 125, 512, sums);
  t2 = perf_get_mcycle();
  bad = 0;
  for (int r = 0; r < 125; ++r) bad += sums[r] != want[r];
  DmReport("dm  row sums (MEAN) 125x512", ok, bad, t2 - t1, t1 - t0, &pass);

  // softmax [1000][125] with the model's parameters, attention-like rows
  tflite::SoftmaxParams p = {};
  int shift;
  tflite::PreprocessSoftmaxScaling(1.0, (double)39.29224395751953f, 5, &p.input_multiplier, &shift);
  p.input_left_shift = shift;
  p.diff_min = -1.0 * tflite::CalculateInputRadius(5, p.input_left_shift);
  softmax_lut::Build(p, &g_sm_tab);
  npu::CacheClean(&g_sm_tab, sizeof(g_sm_tab));
  const int R = 500, C = 125;                  // g_out holds 64000 + 64
  for (int r = 0; r < R; ++r) {
    const int valid = 1 + (int)((uint8_t)Rnd8() % C);
    const int spread = 1 + (int)((uint8_t)Rnd8() % 64);
    for (int c = 0; c < C; ++c)
      src[r * C + c] = c < valid ? (int8_t)(127 - (int)((uint8_t)Rnd8() % spread)) : (int8_t)-128;
  }
  t0 = perf_get_mcycle();
  softmax_lut::Run(g_sm_tab, src, ref, R, C);
  t1 = perf_get_mcycle();
  memset(dst, 0x5a, sizeof(g_out));
  ok = softmax_npu::Run(g_sm_tab, src, dst, R, C);
  t2 = perf_get_mcycle();
  bad = 0;
  for (int i = 0; i < R * C; ++i) bad += dst[i] != ref[i];
  DmReport("dm  softmax 500x125", ok, bad, t2 - t1, t1 - t0, &pass);
  *total += 5;
  return pass;
}

}  // namespace

void npu_selftest(void) {
  printf("\n=== NPU self test (final project NPU vs TFLM reference) ===\n");
  printf("  COMP check: %s\n", cfu_raw_op(0, 3, 10, 20) == 33 ? "ok" : "FAIL");
  int pass = 0;
  const int n = (int)(sizeof(kCases) / sizeof(kCases[0]));
  for (int i = 0; i < n; ++i) pass += RunCase(kCases[i]) ? 1 : 0;
  int total = n;
  if (npu::EwSupported(1)) {
    int8_t* tab = g_b;                         // 64 KiB of the B area
    for (int i = 0; i < 65536; ++i) tab[i] = Rnd8();
    npu::CacheClean(tab, 65536);
    const int ne = (int)(sizeof(kEwCases) / sizeof(kEwCases[0]));
    for (int i = 0; i < ne; ++i) pass += RunEwCase(kEwCases[i], tab) ? 1 : 0;
    total += ne;
    const int na = (int)(sizeof(kArCases) / sizeof(kArCases[0]));
    for (int i = 0; i < na; ++i) pass += RunArCase(kArCases[i]) ? 1 : 0;
    total += na;
    pass += RunDmCases(&total);
  }
  printf("=== NPU self test: %d / %d PASS ===\n", pass, total);
}
