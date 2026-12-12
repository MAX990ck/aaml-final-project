// Host test: softmax_lut::Run against tflite::reference_ops::Softmax (int8 -> int8).
// Not part of the firmware (guarded by SOFTMAX_LUT_HOST_TEST). Build and run:
//
//   B=Platform/build/sw/src
//   g++ -O2 -std=c++14 -DSOFTMAX_LUT_HOST_TEST -I$B -I$B/third_party/gemmlowp \
//     -I$B/third_party/flatbuffers/include -IPlatform/sw/project \
//     Platform/sw/project/softmax_lut_test.cc \
//     $B/tensorflow/lite/kernels/internal/quantization_util.cc -o /tmp/softmax_lut_test
//   /tmp/softmax_lut_test        # exit 0: every output byte equal
//
// Params are derived exactly as CalculateSoftmaxParams (softmax_common.cc)
// does for int8 -> int8, for the 8 input scales of bert_medium_int8.tflite and
// a sweep of other scales / betas, over random and adversarial rows.
#if defined(SOFTMAX_LUT_HOST_TEST)

#include <stdio.h>
#include <string.h>

#include <random>
#include <vector>

#include "softmax_lut_core.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/softmax.h"

namespace {

tflite::SoftmaxParams MakeParams(float input_scale, float beta) {
  tflite::SoftmaxParams p = {};
  int left_shift;
  tflite::PreprocessSoftmaxScaling(static_cast<double>(beta), static_cast<double>(input_scale),
                                   softmax_lut::kScaledDiffIntegerBits, &p.input_multiplier,
                                   &left_shift);
  p.input_left_shift = left_shift;
  p.diff_min = -1.0 * tflite::CalculateInputRadius(softmax_lut::kScaledDiffIntegerBits,
                                                   p.input_left_shift);
  return p;
}

// Returns the number of mismatching bytes.
long Compare(const tflite::SoftmaxParams& p, const std::vector<int8_t>& in, int outer, int depth) {
  std::vector<int8_t> ref(in.size()), lut(in.size());
  const int32_t dims[2] = {outer, depth};   // TFLM's RuntimeShape has no initializer_list ctor
  const tflite::RuntimeShape shape(2, dims);
  tflite::reference_ops::Softmax(p, shape, in.data(), shape, ref.data());
  softmax_lut::Tables t;
  softmax_lut::Build(p, &t);
  softmax_lut::Run(t, in.data(), lut.data(), outer, depth);
  long bad = 0;
  for (size_t i = 0; i < in.size(); ++i) bad += ref[i] != lut[i];
  return bad;
}

}  // namespace

int main() {
  // Input scales of the 8 SOFTMAX ops in bert_medium_int8.tflite (beta = 1).
  std::vector<float> scales = {39.29224395751953f, 39.47340393066406f, 39.28495788574219f,
                               39.28962707519531f, 39.30982208251953f, 39.30349349975586f,
                               39.291507720947266f, 39.2809944152832f};
  // Other params: the kernel must be exact for any model, not only this one.
  for (float s = 1.0f / 512; s < 200.0f; s *= 1.37f) scales.push_back(s);
  const float betas[] = {1.0f, 0.5f, 2.0f};

  std::mt19937 rng(12345);
  long checked = 0, bad = 0;
  int configs = 0;
  for (float beta : betas) {
    for (float s : scales) {
      const tflite::SoftmaxParams p = MakeParams(s, beta);
      ++configs;
      for (int depth : {1, 2, 7, 125, 300}) {
        const int outer = depth >= 125 ? 64 : 256;
        std::vector<int8_t> in((size_t)outer * depth);
        for (int r = 0; r < outer; ++r) {
          int8_t* row = &in[(size_t)r * depth];
          const int kind = r % 6;
          for (int c = 0; c < depth; ++c) {
            int v;
            switch (kind) {
              case 0: v = (int)(rng() % 256) - 128; break;                   // uniform
              case 1: v = 120 + (int)(rng() % 8); break;                      // near the max
              case 2: v = (c * 7 % 11 < 3) ? -128 : 122 + (int)(rng() % 6);   // masked keys
              case 3: v = 5; break;                                           // all equal
              case 4: v = (c == depth / 2) ? 127 : -128; break;               // one hot
              default: v = 100 + (int)(rng() % 28) - (int)(rng() % 3) * 40; break;
            }
            row[c] = (int8_t)(v > 127 ? 127 : (v < -128 ? -128 : v));
          }
        }
        bad += Compare(p, in, outer, depth);
        checked += (long)in.size();
      }
      // Exhaustive pairs for depth 2: every (a, b).
      std::vector<int8_t> pairs;
      for (int a = -128; a < 128; ++a)
        for (int b = -128; b < 128; ++b) {
          pairs.push_back((int8_t)a);
          pairs.push_back((int8_t)b);
        }
      bad += Compare(p, pairs, 65536, 2);
      checked += (long)pairs.size();
    }
  }
  printf("softmax_lut vs reference: %d param sets, %ld outputs, %ld mismatches -> %s\n", configs,
         checked, bad, bad ? "FAIL" : "PASS");
  return bad ? 1 : 0;
}

#endif  // SOFTMAX_LUT_HOST_TEST
