// Host test of elementwise_lut.cc against TFLM's own kernels (KernelRunner):
//   - every broadcast pattern of the BERT model, random data and parameters
//   - all 65536 input pairs per kind (shape 256 x 256), several parameter sets
//   - MEAN over the last axis, equal and different input / output parameters
// Built only with -DELEMENTWISE_LUT_HOST_TEST (see the end of this file for
// the build; the firmware build skips this file).
#if defined(ELEMENTWISE_LUT_HOST_TEST)

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <random>
#include <vector>

#include "elementwise_lut.h"
#include "menu.h"
#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/micro/kernels/kernel_runner.h"
#include "tensorflow/lite/micro/kernels/micro_ops.h"
#include "tensorflow/lite/micro/kernels/reduce.h"
#include "tensorflow/lite/micro/test_helpers.h"

// perf.cc (linked for the patched TFLM kernels) refers to the menu; no menu here.
void menu_run(const Menu*) {}

namespace {

std::mt19937 rng(5);

struct Dims {
  int n;
  int d[5];
};

TfLiteIntArray* MakeDims(std::vector<int>& store, const std::vector<int>& shape) {
  store.assign(1, (int)shape.size());
  store.insert(store.end(), shape.begin(), shape.end());
  return reinterpret_cast<TfLiteIntArray*>(store.data());
}

int Count(const std::vector<int>& s) {
  int n = 1;
  for (int v : s) n *= v;
  return n;
}

float RndScale() { return 0.002f * (float)(1 + rng() % 500); }
int RndZp() { return (int)(rng() % 256) - 128; }

enum { ADD = 0, SUB, MUL, SQD };
const char* kNames[] = {"ADD", "SUB", "MUL", "SQUARED_DIFFERENCE"};

TfLiteRegistration RefReg(int k) {
  switch (k) {
    case ADD: return tflite::Register_ADD();
    case SUB: return tflite::Register_SUB();
    case MUL: return tflite::Register_MUL();
    default: return tflite::Register_SQUARED_DIFFERENCE();
  }
}
TfLiteRegistration LutReg(int k) {
  switch (k) {
    case ADD: return Register_ADD_LUT();
    case SUB: return Register_SUB_LUT();
    case MUL: return Register_MUL_LUT();
    default: return Register_SQUARED_DIFFERENCE_LUT();
  }
}

// Runs one binary op with both registrations; returns the mismatch count.
long RunBinary(int k, const std::vector<int>& s1, const std::vector<int>& s2,
               const std::vector<int>& so, const std::vector<int8_t>& a,
               const std::vector<int8_t>& b, float sc1, int z1, float sc2, int z2, float sco,
               int zo, bool const2, int act) {
  std::vector<int> d1, d2, dout, ins = {2, 0, 1}, outs = {1, 2};
  const int no = Count(so);
  std::vector<int8_t> o_ref(no), o_lut(no);
  long bad = 0;
  for (int pass = 0; pass < 2; ++pass) {
    TfLiteTensor t[3];
    t[0] = tflite::testing::CreateQuantizedTensor(a.data(), MakeDims(d1, s1), sc1, z1);
    t[1] = tflite::testing::CreateQuantizedTensor(b.data(), MakeDims(d2, s2), sc2, z2);
    t[2] = tflite::testing::CreateQuantizedTensor(pass ? o_lut.data() : o_ref.data(),
                                                  MakeDims(dout, so), sco, zo);
    if (const2) t[1].allocation_type = kTfLiteMmapRo;
    TfLiteAddParams add_p = {static_cast<TfLiteFusedActivation>(act), false};
    TfLiteMulParams mul_p = {static_cast<TfLiteFusedActivation>(act)};
    TfLiteSubParams sub_p = {static_cast<TfLiteFusedActivation>(act), false};
    void* bd = (k == ADD) ? (void*)&add_p : (k == MUL) ? (void*)&mul_p :
               (k == SUB) ? (void*)&sub_p : nullptr;
    const TfLiteRegistration reg = pass ? LutReg(k) : RefReg(k);
    tflite::micro::KernelRunner runner(reg, t, 3, reinterpret_cast<TfLiteIntArray*>(ins.data()),
                                       reinterpret_cast<TfLiteIntArray*>(outs.data()), bd);
    if (runner.InitAndPrepare() != kTfLiteOk || runner.Invoke() != kTfLiteOk) {
      printf("  %s: %s kernel failed\n", kNames[k], pass ? "LUT" : "reference");
      return -1;
    }
  }
  for (int i = 0; i < no; ++i) bad += (o_ref[i] != o_lut[i]);
  return bad;
}

std::vector<int8_t> RndData(int n) {
  std::vector<int8_t> v(n);
  for (auto& x : v) x = (int8_t)(rng() % 16 == 0 ? (rng() % 2 ? 127 : -128) : (int)(rng() % 256) - 128);
  return v;
}

long RunMean(const std::vector<int>& s, float sci, int zi, float sco, int zo) {
  std::vector<int> d_in, d_ax, d_out, ins = {2, 0, 1}, outs = {1, 2};
  std::vector<int> so = s;
  so.back() = 1;
  const std::vector<int8_t> a = RndData(Count(s));
  std::vector<int8_t> o_ref(Count(so)), o_lut(Count(so));
  int32_t axis_v[1] = {-1};
  for (int pass = 0; pass < 2; ++pass) {
    TfLiteTensor t[3];
    t[0] = tflite::testing::CreateQuantizedTensor(a.data(), MakeDims(d_in, s), sci, zi);
    t[1] = tflite::testing::CreateTensor(axis_v, MakeDims(d_ax, {1}));
    t[1].allocation_type = kTfLiteMmapRo;
    t[2] = tflite::testing::CreateQuantizedTensor(pass ? o_lut.data() : o_ref.data(),
                                                  MakeDims(d_out, so), sco, zo);
    TfLiteReducerParams p = {true};
    const TfLiteRegistration reg = pass ? Register_MEAN_FAST() : tflite::Register_MEAN();
    tflite::micro::KernelRunner runner(reg, t, 3, reinterpret_cast<TfLiteIntArray*>(ins.data()),
                                       reinterpret_cast<TfLiteIntArray*>(outs.data()), &p);
    if (runner.InitAndPrepare() != kTfLiteOk || runner.Invoke() != kTfLiteOk) {
      printf("  MEAN: %s kernel failed\n", pass ? "fast" : "reference");
      return -1;
    }
  }
  long bad = 0;
  for (size_t i = 0; i < o_ref.size(); ++i) bad += (o_ref[i] != o_lut[i]);
  return bad;
}

struct Pattern {
  int k;
  std::vector<int> s1, s2, so;
  bool const2;
};

}  // namespace

int main() {
  long total_bad = 0, checked = 0;
  // 1. the model's broadcast patterns
  const std::vector<Pattern> pats = {
      {ADD, {1, 125, 512}, {1, 125, 512}, {1, 125, 512}, false},
      {SQD, {1, 125, 512}, {1, 125, 1}, {1, 125, 512}, false},
      {ADD, {1, 125, 1}, {}, {1, 125, 1}, true},
      {MUL, {1, 125, 1}, {512}, {1, 125, 512}, true},
      {MUL, {1, 125, 512}, {1, 125, 512}, {1, 125, 512}, false},
      {MUL, {1, 125, 1}, {1, 125, 512}, {1, 125, 512}, false},
      {SUB, {512}, {1, 125, 512}, {1, 125, 512}, false},
      {MUL, {1, 8, 125, 125}, {}, {1, 8, 125, 125}, true},
      {ADD, {1, 8, 125, 125}, {1, 1, 1, 125}, {1, 8, 125, 125}, false},
      {ADD, {1, 8, 125, 125}, {}, {1, 8, 125, 125}, true},
      {ADD, {125, 512}, {1, 125, 512}, {1, 125, 512}, false},
      {SUB, {}, {1, 1, 1, 125}, {1, 1, 1, 125}, false},
      {MUL, {1, 1, 1, 125}, {}, {1, 1, 1, 125}, true},
      {ADD, {1, 125, 512}, {1, 125, 512}, {1, 125, 512}, true},
  };
  for (const Pattern& p : pats) {
    for (int rep = 0; rep < 3; ++rep) {
      const std::vector<int> s1 = p.s1.empty() ? std::vector<int>{} : p.s1;
      const std::vector<int> s2 = p.s2.empty() ? std::vector<int>{} : p.s2;
      const auto a = RndData(Count(s1)), b = RndData(Count(s2));
      const int act = (rep == 2 && p.k != SQD) ? kTfLiteActRelu : kTfLiteActNone;
      long bad = RunBinary(p.k, s1, s2, p.so, a, b, RndScale(), RndZp(), RndScale(), RndZp(),
                           RndScale(), RndZp(), p.const2, act);
      checked += Count(p.so);
      if (bad != 0) {
        printf("pattern %s rep %d: %ld mismatches\n", kNames[p.k], rep, bad);
        total_bad += bad < 0 ? 1 : bad;
      }
    }
  }
  printf("broadcast patterns: %zu x 3, %ld outputs checked\n", pats.size(), checked);

  // 2. all 65536 pairs: in1 = row, in2 = column of a 256 x 256 tensor
  std::vector<int8_t> a(65536), b(65536);
  for (int i = 0; i < 65536; ++i) {
    a[i] = (int8_t)((i >> 8) - 128);
    b[i] = (int8_t)((i & 255) - 128);
  }
  long ex = 0;
  for (int k = 0; k < 4; ++k) {
    for (int rep = 0; rep < 8; ++rep) {
      long bad = RunBinary(k, {256, 256}, {256, 256}, {256, 256}, a, b, RndScale(), RndZp(),
                           RndScale(), RndZp(), RndScale(), RndZp(), false, kTfLiteActNone);
      ex += 65536;
      if (bad != 0) {
        printf("exhaustive %s rep %d: %ld mismatches\n", kNames[k], rep, bad);
        total_bad += bad < 0 ? 1 : bad;
      }
    }
  }
  printf("exhaustive pairs: %ld outputs checked\n", ex);

  // 3. MEAN over the last axis
  long mean_out = 0;
  for (int rep = 0; rep < 40; ++rep) {
    const bool same = (rep % 4 == 0);
    const float si = RndScale();
    const int zi = RndZp();
    long bad = RunMean({1, 125, 512}, si, zi, same ? si : RndScale(), same ? zi : RndZp());
    mean_out += 125;
    if (bad != 0) {
      printf("MEAN rep %d (%s params): %ld mismatches\n", rep, same ? "same" : "different", bad);
      total_bad += bad < 0 ? 1 : bad;
    }
  }
  printf("MEAN: %ld outputs checked\n", mean_out);
  extern long g_arith_built, g_arith_failed, g_arith_evals;
  printf("ARITH form: %ld tables in the form, %ld kept as tables, %ld evals by the form\n",
         g_arith_built, g_arith_failed, g_arith_evals);
  if (g_arith_failed != 0 || g_arith_evals == 0) total_bad++;   // every BERT kind should fit
  printf("elementwise_lut_test: %s\n", total_bad == 0 ? "PASS" : "FAIL");
  return total_bad == 0 ? 0 : 1;
}

// Build (host, from Platform/sw; B = a TFLM source tree, e.g. ../build/sw/src):
//   see Platform/sw/project/elementwise_lut_host_build.sh
#endif  // ELEMENTWISE_LUT_HOST_TEST
