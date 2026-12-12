#ifndef PLATFORM_SW_PROJECT_SOFTMAX_LUT_CORE_H_
#define PLATFORM_SW_PROJECT_SOFTMAX_LUT_CORE_H_

// Bit-exact int8 -> int8 softmax with Prepare-time tables.
//
// tflite::reference_ops::Softmax (int8 in, int8 out) computes, per row,
//   diff  = x - max(row)                       (int8, so diff in [-255, 0])
//   e     = exp_on_negative_values(Q5.26(MultiplyByQuantizedMultiplier>1(diff)))
//   sum   = sum of Rescale<12>(e) over diff >= diff_min
//   out   = clamp(RDivByPOT(SRDHM(1/sum, e), nbits + 23) - 128) for diff >= diff_min,
//           -128 otherwise
// e depends only on diff, so SoftmaxLutBuild evaluates the reference's own
// functions once for all 256 diffs; a row then needs table loads, one
// GetReciprocal and one SRDHM per distinct diff. Nothing is approximated, so
// the output equals the reference for every input
// (dse/../Platform/sw/project/softmax_lut_test.cc checks this on the host).
//
// Header-only: used by the TFLM kernel (softmax_lut.cc), the host test and
// the soc_sim cycle benchmark.

#include <stdint.h>

#include "fixedpoint/fixedpoint.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/types.h"

namespace softmax_lut {

constexpr int kDiffs = 256;                     // -diff in [0, 255]
constexpr int kScaledDiffIntegerBits = 5;       // as in reference_ops::Softmax
constexpr int kAccumulationIntegerBits = 12;

struct Tables {
  int32_t exp0[kDiffs];   // exp_on_negative_values(...).raw(), FixedPoint<int32, 0>
  int32_t acc[kDiffs];    // Rescale<12>(exp).raw(), the term added to the row sum
  int32_t kvalid;         // diffs -kvalid..0 take part (diff >= diff_min)
};

inline void Build(const tflite::SoftmaxParams& p, Tables* t) {
  using FixedPointScaledDiff = gemmlowp::FixedPoint<int32_t, kScaledDiffIntegerBits>;
  t->kvalid = -1;
  for (int k = 0; k < kDiffs; ++k) {
    const int32_t diff = -k;
    if (diff >= p.diff_min) {
      const int32_t rescaled = tflite::MultiplyByQuantizedMultiplierGreaterThanOne(
          diff, p.input_multiplier, p.input_left_shift);
      const auto e = gemmlowp::exp_on_negative_values(FixedPointScaledDiff::FromRaw(rescaled));
      t->exp0[k] = e.raw();
      t->acc[k] = gemmlowp::Rescale<kAccumulationIntegerBits>(e).raw();
      t->kvalid = k;
    } else {
      t->exp0[k] = 0;
      t->acc[k] = 0;
    }
  }
}

// out = softmax(in) for `outer` rows of `depth` int8 values.
inline void Run(const Tables& t, const int8_t* in, int8_t* out, int outer, int depth) {
  using FixedPoint0 = gemmlowp::FixedPoint<int32_t, 0>;
  const int32_t kvalid = t.kvalid;
  int8_t row_out[kDiffs];              // output per -diff, for this row
  for (int i = 0; i < outer; ++i, in += depth, out += depth) {
    int32_t mx = -128;
    for (int c = 0; c < depth; ++c) mx = in[c] > mx ? in[c] : mx;

    // Same additions, in the same order, as the reference (plain int32 adds).
    int32_t sum = 0;
    for (int c = 0; c < depth; ++c) {
      const int32_t k = mx - in[c];
      if (k <= kvalid) sum += t.acc[k];
    }
    int num_bits_over_unit;
    const FixedPoint0 shifted_scale = FixedPoint0::FromRaw(
        tflite::GetReciprocal(sum, kAccumulationIntegerBits, &num_bits_over_unit));
    const int shift = num_bits_over_unit + 31 - 8;

    // One SRDHM per distinct diff: a per-row table when that is cheaper.
    if (kvalid + 1 < depth) {
      for (int32_t k = 0; k <= kvalid; ++k) {
        const int32_t u = gemmlowp::RoundingDivideByPOT(
            (shifted_scale * FixedPoint0::FromRaw(t.exp0[k])).raw(), shift) - 128;
        row_out[k] = (int8_t)(u > 127 ? 127 : (u < -128 ? -128 : u));
      }
      for (int c = 0; c < depth; ++c) {
        const int32_t k = mx - in[c];
        out[c] = k <= kvalid ? row_out[k] : (int8_t)-128;
      }
    } else {
      for (int c = 0; c < depth; ++c) {
        const int32_t k = mx - in[c];
        if (k <= kvalid) {
          const int32_t u = gemmlowp::RoundingDivideByPOT(
              (shifted_scale * FixedPoint0::FromRaw(t.exp0[k])).raw(), shift) - 128;
          out[c] = (int8_t)(u > 127 ? 127 : (u < -128 ? -128 : u));
        } else {
          out[c] = -128;
        }
      }
    }
  }
}

}  // namespace softmax_lut

#endif  // PLATFORM_SW_PROJECT_SOFTMAX_LUT_CORE_H_
