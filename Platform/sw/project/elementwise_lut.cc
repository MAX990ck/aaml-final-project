// int8 elementwise kernels with Prepare-time tables (elementwise_lut.h).
//
// Binary ops (ADD, SUB, MUL, SQUARED_DIFFERENCE), int8 in / out:
//   out = T[in1][in2], a 256 x 256 table per set of quantization parameters.
// The table is produced by TFLM's own kernel: Prepare runs the reference
// Eval once on all 65536 (in1, in2) pairs, through a stand-in context whose
// tensors are those pairs. Each output element of these kernels depends only
// on its two input elements and on the op data that TFLM's own Prepare
// computed, so the table reproduces the reference bit for bit, for any input.
// Tables are kept across interpreters (keyed by op kind and quantization), so
// only the first Prepare of a parameter set builds one; they live on the heap.
//
// On the board the lookups run on the NPU (npu::Ew, NPU_EwCore: the table
// and both operands are DMAed into the NPU, 2 elements per cycle); the CPU
// loops below are the fallback and the host-test path.
//
// Prepare builds the ARITH block straight from the op data when the form fits
// (BuildArithDirect: about 8K evaluations of the output step instead of 65536
// of the whole kernel, and no 64 KiB table); the
// table route below is the fallback. The direct block was checked equal to
// the table on all 65536 pairs for every parameter set of the model
// (-DEW_ARITH_VERIFY=1 host run, hw/sim/host_npu).
//
// ARITH form (NPU_EwCore modes 5..7, 4 elements per cycle, 3 KiB instead of
// the 64 KiB table): each of these TFLM kernels computes
//   out = g(v),  v = H0[x] + H1[y] (ADD, SUB), H0[x] * H1[y] (MUL),
//                    (H0[x] - H1[y])^2 (SQUARED_DIFFERENCE)
// with H0 / H1 the per-input steps (offset, shift, rescale; taken from the
// op data TFLM's Prepare filled in) and g the output requantization, which
// is non-decreasing in v. So g is "count of thresholds <= v" - 128 with 255
// thresholds. Prepare derives the thresholds from the table and accepts the
// form only if it reproduces every one of the 65536 table entries (else the
// op keeps the table), so the NPU output is the table's, bit for bit.
//
// Shapes: the output is seen as R rows x C columns (C = last dim); each input
// is the full R x C, one value per row (R x 1), one per column (C), or a
// scalar. That covers every broadcast in BERT (LayerNorm mean / rsqrt / gamma
// / beta, the attention mask). Anything else runs TFLM's Eval.
//
// MEAN, int8, over the last axis only: row sums in int32 (on the NPU, RSUM
// mode, when it runs), then the same final
// step as reference_ops::Mean / QuantizedMeanOrSum (copied, including the
// float rounding), which is the only part that depends on the parameters.
#include "elementwise_lut.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <malloc.h>   // memalign

#include "attn_fuse.h"
#include "graph_fuse.h"
#include "layer_norm_npu.h"
#include "npu_final.h"   // NPU_TRACE
#include "tensorflow/lite/kernels/internal/cppmath.h"
#include "tensorflow/lite/kernels/internal/min.h"
#include "tensorflow/lite/kernels/internal/max.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/add.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/micro_ops.h"
#include "tensorflow/lite/micro/kernels/mul.h"
#include "tensorflow/lite/micro/kernels/reduce.h"
#include "tensorflow/lite/micro/kernels/sub.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/types.h"

namespace {

enum Kind { kAdd = 0, kSub, kMul, kSqDiff, kMean, kKinds };
enum Mode { kFull = 0, kRow, kCol, kScalar };
static_assert(int(kFull) == int(npu::kEwFull) && int(kRow) == int(npu::kEwRow) &&
                  int(kCol) == int(npu::kEwCol) && int(kScalar) == int(npu::kEwScalar),
              "input modes are npu::EwMode");

TfLiteRegistration& Base(int kind) {
  static TfLiteRegistration reg[kKinds];
  static bool done = false;
  if (!done) {
    reg[kAdd] = tflite::Register_ADD();
    reg[kSub] = tflite::Register_SUB();
    reg[kMul] = tflite::Register_MUL();
    reg[kSqDiff] = tflite::Register_SQUARED_DIFFERENCE();
    reg[kMean] = tflite::Register_MEAN();
    done = true;
  }
  return reg[kind];
}

struct OpState {
  void* base;            // the TFLM kernel's user_data
  const int8_t* lut;     // binary: 64 KiB table, null = TFLM's Eval
  const int32_t* arith;  // binary: ARITH parameter block (768 words), or null
  int arith_mode;        // its NPU_EwCore mode (5 / 6 / 7)
  bool swap;             // table indexed [in2][in1]
  int8_t mode1, mode2;   // binary: input modes
  bool mean_fast;        // MEAN: fast path
  const int32_t* mean_thr;  // MEAN, rescaled: 255 row-sum thresholds, or null
  int rows, cols;        // output R x C (MEAN: rows of the input, C reduced)
};

// ---------------- table cache ----------------
struct Key {
  int32_t kind;
  float s1, s2, so;
  int32_t z1, z2, zo;
  int32_t act;
  int32_t swap;
};

struct CacheEntry {
  Key key;
  int8_t* table;
  int32_t* arith;        // ARITH block, null if the form does not fit
  int arith_mode;
};

constexpr int kCacheSize = 256;
CacheEntry g_cache[kCacheSize];
int g_cache_n = 0;

// ---------------- stand-in context for the table build ----------------
TfLiteEvalTensor g_fake[3];
TfLiteEvalTensor* FakeGetEvalTensor(const TfLiteContext*, int idx) { return &g_fake[idx]; }

struct IntArray3 {
  int size;
  int data[2];
};

// Runs the TFLM kernel's Eval on in1 / in2 (n elements each, same shape).
bool RunReference(int kind, TfLiteContext* context, TfLiteNode* node, void* base,
                  const int8_t* in1, const int8_t* in2, int8_t* out, int n) {
  static IntArray3 dims;     // [n]
  static IntArray3 inputs;   // {0, 1}
  static IntArray3 outputs;  // {2}
  dims.size = 1;
  dims.data[0] = n;
  inputs.size = 2;
  inputs.data[0] = 0;
  inputs.data[1] = 1;
  outputs.size = 1;
  outputs.data[0] = 2;
  TfLiteIntArray* d = reinterpret_cast<TfLiteIntArray*>(&dims);
  g_fake[0].data.data = const_cast<int8_t*>(in1);
  g_fake[0].dims = d;
  g_fake[0].type = kTfLiteInt8;
  g_fake[1].data.data = const_cast<int8_t*>(in2);
  g_fake[1].dims = d;
  g_fake[1].type = kTfLiteInt8;
  g_fake[2].data.data = out;
  g_fake[2].dims = d;
  g_fake[2].type = kTfLiteInt8;

  TfLiteContext fake_ctx = *context;
  fake_ctx.GetEvalTensor = FakeGetEvalTensor;
  TfLiteNode fake_node = *node;
  fake_node.inputs = reinterpret_cast<TfLiteIntArray*>(&inputs);
  fake_node.outputs = reinterpret_cast<TfLiteIntArray*>(&outputs);
  fake_node.user_data = base;
  return Base(kind).invoke(&fake_ctx, &fake_node) == kTfLiteOk;
}

// ---------------- ARITH form ----------------
#if defined(ELEMENTWISE_LUT_HOST_TEST)
}  // namespace
long g_arith_built = 0, g_arith_failed = 0, g_arith_evals = 0;   // host test counters
namespace {
#endif
// squared_difference.cc's op data (file-local there; same layout)
struct SqDiffOpData {
  bool requires_broadcast;
  tflite::ArithmeticParams arithmetic_params;
};

// Per-input step of a kind for input 1 or 2 at byte q (H0 / H1 entries).
int32_t InputStep(int kind, const void* base, int input, int q) {
  using tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp;
  switch (kind) {
    case kAdd: {
      const tflite::OpDataAdd* d = static_cast<const tflite::OpDataAdd*>(base);
      const int32_t off = input == 1 ? d->input1_offset : d->input2_offset;
      return MultiplyByQuantizedMultiplierSmallerThanOneExp(
          (off + q) * (1 << d->left_shift), input == 1 ? d->input1_multiplier : d->input2_multiplier,
          input == 1 ? d->input1_shift : d->input2_shift);
    }
    case kSub: {
      const tflite::OpDataSub* d = static_cast<const tflite::OpDataSub*>(base);
      const int32_t off = input == 1 ? d->input1_offset : d->input2_offset;
      const int32_t v = MultiplyByQuantizedMultiplierSmallerThanOneExp(
          (off + q) * (1 << d->left_shift), input == 1 ? d->input1_multiplier : d->input2_multiplier,
          input == 1 ? d->input1_shift : d->input2_shift);
      return input == 1 ? v : -v;              // raw_sub = s1 - s2 = s1 + (-s2)
    }
    case kMul: {
      const tflite::OpDataMul* d = static_cast<const tflite::OpDataMul*>(base);
      return q - (input == 1 ? d->input1_zero_point : d->input2_zero_point);
    }
    default: {                                 // kSqDiff
      const tflite::ArithmeticParams& p = static_cast<const SqDiffOpData*>(base)->arithmetic_params;
      const int32_t off = input == 1 ? p.input1_offset : p.input2_offset;
      return MultiplyByQuantizedMultiplierSmallerThanOneExp(
          (off + q) * (1 << p.left_shift), input == 1 ? p.input1_multiplier : p.input2_multiplier,
          input == 1 ? p.input1_shift : p.input2_shift);
    }
  }
}

// ARITH block for a table: words 0..255 H0 (X operand), 256..511 H1 (Y),
// 512..766 thresholds, 767 zero. Null if the form does not reproduce the
// table (or a value does not fit the NPU's arithmetic).
int32_t* BuildArith(int kind, const void* base, bool swap, const int8_t* table, int* mode) {
  if (base == nullptr) return nullptr;
  int32_t h0[256], h1[256];
  int32_t lo0 = 0x7fffffff, hi0 = -0x7fffffff, lo1 = 0x7fffffff, hi1 = -0x7fffffff;
  for (int i = 0; i < 256; ++i) {
    // X = input 1 (input 2 when swapped)
    h0[i] = InputStep(kind, base, swap ? 2 : 1, i - 128);
    h1[i] = InputStep(kind, base, swap ? 1 : 2, i - 128);
    lo0 = h0[i] < lo0 ? h0[i] : lo0;
    hi0 = h0[i] > hi0 ? h0[i] : hi0;
    lo1 = h1[i] < lo1 ? h1[i] : lo1;
    hi1 = h1[i] > hi1 ? h1[i] : hi1;
  }
  // value ranges the NPU computes exactly (int32 sum; 18-bit DSP operands)
  const int32_t kAddMax = 1 << 29, kOpMax = 1 << 15;
  auto in = [](int32_t lo, int32_t hi, int32_t m) { return lo > -m && hi < m; };
  int md;
  if (kind == kMul) {
    if (!in(lo0, hi0, kOpMax) || !in(lo1, hi1, kOpMax)) return nullptr;
    md = NPU_EWM_AMUL;
  }
  else if (kind == kSqDiff) {
    // |H0 - H1| <= 46340: the square fits int32 (and the 18-bit operand)
    const int32_t m0 = -lo0 > hi0 ? -lo0 : hi0, m1 = -lo1 > hi1 ? -lo1 : hi1;
    if (!in(lo0, hi0, kOpMax) || !in(lo1, hi1, kOpMax) || m0 + m1 > 46340) return nullptr;
    md = NPU_EWM_ASQD;
  }
  else {
    if (!in(lo0, hi0, kAddMax) || !in(lo1, hi1, kAddMax)) return nullptr;
    md = NPU_EWM_AADD;
  }
  // v of every pair: the smallest / largest v giving each output value
  int32_t vmin[256], vmax[256];
  for (int o = 0; o < 256; ++o) {
    vmin[o] = 0x7fffffff;
    vmax[o] = -0x7fffffff - 1;
  }
  for (int x = 0; x < 256; ++x) {
    const int8_t* trow = table + (x << 8);
    const int32_t a = h0[x];
    for (int y = 0; y < 256; ++y) {
      const int32_t b = h1[y];
      const int32_t v = md == NPU_EWM_AMUL ? a * b : md == NPU_EWM_ASQD ? (a - b) * (a - b) : a + b;
      const int o = trow[y] + 128;
      if (v < vmin[o]) vmin[o] = v;
      if (v > vmax[o]) vmax[o] = v;
    }
  }
  // t[j] = smallest v giving an output >= j - 127 (none: 0x7fffffff, above
  // every v); the form holds iff each output's largest v is below the next
  // threshold
  int32_t* blk = static_cast<int32_t*>(memalign(32, 768 * sizeof(int32_t)));
  if (blk == nullptr) return nullptr;
  int32_t* t = blk + 512;
  int32_t run = 0x7fffffff;
  for (int o = 255; o >= 1; --o) {
    if (vmin[o] < run) run = vmin[o];
    t[o - 1] = run;
  }
  // (an output that never occurs has vmax = INT32_MIN and passes)
  bool ok = true;
  for (int o = 0; o < 255 && ok; ++o) ok = vmax[o] < t[o];
#if defined(ELEMENTWISE_LUT_HOST_TEST)
  if (ok) g_arith_built++; else g_arith_failed++;
#endif
  if (!ok) {
    free(blk);
    return nullptr;
  }
  memcpy(blk, h0, sizeof(h0));
  memcpy(blk + 256, h1, sizeof(h1));
  blk[767] = 0;
  *mode = md;
  return blk;
}

// Output step of a kind for a combined value v (the rest of the reference's
// per-element function after H0 / H1 and the combine): requantize, add the
// output offset, clamp. Non-decreasing in v when the output multiplier is
// positive or 0 (QuantizeMultiplier of a positive scale; 0: a constant).
int32_t OutputStep(int kind, const void* base, int32_t v) {
  using tflite::MultiplyByQuantizedMultiplier;
  using tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp;
  int32_t o, lo, hi;
  switch (kind) {
    case kAdd: {
      const tflite::OpDataAdd* d = static_cast<const tflite::OpDataAdd*>(base);
      o = MultiplyByQuantizedMultiplierSmallerThanOneExp(v, d->output_multiplier, d->output_shift) +
          d->output_offset;
      lo = d->output_activation_min;
      hi = d->output_activation_max;
      break;
    }
    case kSub: {
      const tflite::OpDataSub* d = static_cast<const tflite::OpDataSub*>(base);
      o = MultiplyByQuantizedMultiplierSmallerThanOneExp(v, d->output_multiplier, d->output_shift) +
          d->output_offset;
      lo = d->output_activation_min;
      hi = d->output_activation_max;
      break;
    }
    case kMul: {
      const tflite::OpDataMul* d = static_cast<const tflite::OpDataMul*>(base);
      o = d->output_zero_point +
          MultiplyByQuantizedMultiplier(v, d->output_multiplier, d->output_shift);
      lo = d->output_activation_min;
      hi = d->output_activation_max;
      break;
    }
    default: {                                 // kSqDiff
      const tflite::ArithmeticParams& p = static_cast<const SqDiffOpData*>(base)->arithmetic_params;
      o = MultiplyByQuantizedMultiplierSmallerThanOneExp(v, p.output_multiplier, p.output_shift) +
          p.output_offset;
      lo = p.quantized_activation_min;
      hi = p.quantized_activation_max;
      break;
    }
  }
  return o < lo ? lo : (o > hi ? hi : o);
}

int32_t OutputMultiplier(int kind, const void* base) {
  switch (kind) {
    case kAdd: return static_cast<const tflite::OpDataAdd*>(base)->output_multiplier;
    case kSub: return static_cast<const tflite::OpDataSub*>(base)->output_multiplier;
    case kMul: return static_cast<const tflite::OpDataMul*>(base)->output_multiplier;
    default: return static_cast<const SqDiffOpData*>(base)->arithmetic_params.output_multiplier;
  }
}

// ARITH block straight from the op data, without the 64 KiB table (option A
// of the Prepare speed-up): H0 / H1 as BuildArith, and t[j] = the smallest v
// in [vlo, vhi] with OutputStep(v) >= j - 127 (0x7fffffff if none), found by
// binary search; [vlo, vhi] holds every H0[x] op H1[y]. Since OutputStep is
// non-decreasing and int8-clamped, the threshold count - 128 equals it on
// [vlo, vhi], so the block gives the reference's output for every pair.
// Null if a value does not fit the NPU's arithmetic (then the table path).
// Checked against the table on all 65536 pairs for every parameter set of
// the model on the host (-DEW_ARITH_VERIFY=1, hw/sim/host_npu).
int32_t* BuildArithDirect(int kind, const void* base, bool swap, int* mode) {
  if (base == nullptr || OutputMultiplier(kind, base) < 0) return nullptr;
  int32_t h0[256], h1[256];
  int64_t lo0 = INT32_MAX, hi0 = INT32_MIN, lo1 = INT32_MAX, hi1 = INT32_MIN;
  for (int i = 0; i < 256; ++i) {
    h0[i] = InputStep(kind, base, swap ? 2 : 1, i - 128);
    h1[i] = InputStep(kind, base, swap ? 1 : 2, i - 128);
    lo0 = h0[i] < lo0 ? h0[i] : lo0;
    hi0 = h0[i] > hi0 ? h0[i] : hi0;
    lo1 = h1[i] < lo1 ? h1[i] : lo1;
    hi1 = h1[i] > hi1 ? h1[i] : hi1;
  }
  const int64_t kAddMax = 1 << 29, kOpMax = 1 << 15;
  auto in = [](int64_t lo, int64_t hi, int64_t m) { return lo > -m && hi < m; };
  int md;
  int64_t vlo, vhi;
  if (kind == kMul) {
    if (!in(lo0, hi0, kOpMax) || !in(lo1, hi1, kOpMax)) return nullptr;
    md = NPU_EWM_AMUL;
    const int64_t c[4] = {lo0 * lo1, lo0 * hi1, hi0 * lo1, hi0 * hi1};
    vlo = vhi = c[0];
    for (int k = 1; k < 4; ++k) {
      vlo = c[k] < vlo ? c[k] : vlo;
      vhi = c[k] > vhi ? c[k] : vhi;
    }
  }
  else if (kind == kSqDiff) {
    const int64_t m0 = -lo0 > hi0 ? -lo0 : hi0, m1 = -lo1 > hi1 ? -lo1 : hi1;
    if (!in(lo0, hi0, kOpMax) || !in(lo1, hi1, kOpMax) || m0 + m1 > 46340) return nullptr;
    md = NPU_EWM_ASQD;
    const int64_t d = (hi0 - lo1) > (hi1 - lo0) ? (hi0 - lo1) : (hi1 - lo0);
    vlo = 0;
    vhi = d * d;
  }
  else {
    if (!in(lo0, hi0, kAddMax) || !in(lo1, hi1, kAddMax)) return nullptr;
    md = NPU_EWM_AADD;
    vlo = lo0 + lo1;
    vhi = hi0 + hi1;
  }
  int32_t* blk = static_cast<int32_t*>(memalign(32, 768 * sizeof(int32_t)));
  if (blk == nullptr) return nullptr;
  int32_t* t = blk + 512;
  int64_t a = vlo;                             // thresholds are non-decreasing
  for (int j = 0; j < 255; ++j) {
    const int32_t want = j - 127;
    int64_t l = a, h = vhi + 1;                // h: none in range
    while (l < h) {
      const int64_t m = l + (h - l) / 2;
      if (OutputStep(kind, base, (int32_t)m) >= want) h = m;
      else l = m + 1;
    }
    t[j] = l > vhi ? INT32_MAX : (int32_t)l;
    a = l;
  }
  memcpy(blk, h0, sizeof(h0));
  memcpy(blk + 256, h1, sizeof(h1));
  blk[767] = 0;
  *mode = md;
  return blk;
}

// out of an ARITH block for one pair (X, Y operand bytes), as NPU_EwCore
int8_t ArithApply(const int32_t* blk, int mode, int8_t x, int8_t y) {
  const int32_t p = blk[x + 128], q = blk[256 + y + 128];
  const int32_t v = mode == NPU_EWM_AMUL   ? (int32_t)((uint32_t)p * (uint32_t)q)
                    : mode == NPU_EWM_ASQD ? (int32_t)((uint32_t)(p - q) * (uint32_t)(p - q))
                                           : (int32_t)((uint32_t)p + (uint32_t)q);
  const int32_t* t = blk + 512;
  int lo = 0, n = 255;                         // count of t[j] <= v (sorted)
  while (n > 0) {
    const int half = n >> 1;
    if (t[lo + half] <= v) { lo += half + 1; n -= half + 1; }
    else n = half;
  }
  return static_cast<int8_t>(lo - 128);
}

#if defined(EW_ARITH_VERIFY)
}  // namespace
long g_direct_sets = 0, g_direct_bad = 0, g_direct_null = 0;   // host verification
namespace {
#endif

const int8_t* GetTable(int kind, const Key& key, TfLiteContext* context, TfLiteNode* node,
                       void* base, const int32_t** arith, int* arith_mode) {
  *arith = nullptr;
  for (int i = 0; i < g_cache_n; ++i) {
    if (memcmp(&g_cache[i].key, &key, sizeof(Key)) == 0) {
      *arith = g_cache[i].arith;
      *arith_mode = g_cache[i].arith_mode;
      return g_cache[i].table;
    }
  }
  if (g_cache_n >= kCacheSize) return nullptr;
  // the ARITH block from the op data, no table (the CPU path, BinEval, then
  // evaluates the block)
  int dmd = 0;
  int32_t* direct = BuildArithDirect(kind, base, key.swap != 0, &dmd);
#if !defined(EW_ARITH_VERIFY)
  if (direct != nullptr) {
    if (npu::EwSupported(1)) npu::CacheClean(direct, 768 * sizeof(int32_t));
    g_cache[g_cache_n].key = key;
    g_cache[g_cache_n].table = nullptr;
    g_cache[g_cache_n].arith = direct;
    g_cache[g_cache_n].arith_mode = dmd;
    ++g_cache_n;
    *arith = direct;
    *arith_mode = dmd;
    return nullptr;
  }
#endif
  // the table (~10 M cycles each): show progress ('+': it also fits the
  // NPU's ARITH form, '.': table only)
  if (g_cache_n == 0) printf("Building elementwise tables ");
  int8_t* table = static_cast<int8_t*>(malloc(65536));
  int8_t* a = static_cast<int8_t*>(malloc(65536));
  int8_t* b = static_cast<int8_t*>(malloc(65536));
  bool ok = table && a && b;
  if (ok) {
    // entry i = (u << 8) | v: in1 = u - 128, in2 = v - 128 (swapped: in2 = u)
    for (int i = 0; i < 65536; ++i) {
      const int8_t u = static_cast<int8_t>((i >> 8) - 128);
      const int8_t v = static_cast<int8_t>((i & 255) - 128);
      a[i] = key.swap ? v : u;
      b[i] = key.swap ? u : v;
    }
    ok = RunReference(kind, context, node, base, a, b, table, 65536);
  }
  free(a);
  free(b);
  if (!ok) {
    free(table);
    return nullptr;
  }
  int md = 0;
  int32_t* ab = BuildArith(kind, base, key.swap != 0, table, &md);
#if defined(EW_ARITH_VERIFY)
  // the direct block against the table, every pair
  ++g_direct_sets;
  if (direct == nullptr) {
    ++g_direct_null;
    printf("[direct: none, table %s]", ab ? "fits" : "does not fit");
  }
  else {
    long bad = 0;
    for (int i = 0; i < 65536; ++i) {
      const int8_t u = static_cast<int8_t>((i >> 8) - 128), v = static_cast<int8_t>((i & 255) - 128);
      bad += ArithApply(direct, dmd, u, v) != table[i];
    }
    if (bad) printf("[direct: %ld of 65536 differ, kind %d]", bad, kind);
    g_direct_bad += bad != 0;
    free(direct);
  }
#endif
  printf(ab ? "+" : ".");
  fflush(stdout);
  // the NPU reads the table / block from DDR: write them back once
  if (npu::EwSupported(1)) {
    npu::CacheClean(table, 65536);
    if (ab) npu::CacheClean(ab, 768 * sizeof(int32_t));
  }
  g_cache[g_cache_n].key = key;
  g_cache[g_cache_n].table = table;
  g_cache[g_cache_n].arith = ab;
  g_cache[g_cache_n].arith_mode = md;
  ++g_cache_n;
  *arith = ab;
  *arith_mode = md;
  return table;
}

// Mode of an input against the output (R x C, C = last output dim).
bool Classify(const TfLiteTensor* in, const TfLiteTensor* out, int8_t* mode) {
  const int on = out->dims->size;
  const int in_n = in->dims->size;
  const int C = on > 0 ? out->dims->data[on - 1] : 1;
  const int total = tflite::NumElements(out);
  const int n = tflite::NumElements(in);
  if (n == 1) { *mode = kScalar; return true; }
  if (in_n > on || C == 0) return false;
  // right-aligned shapes
  bool same = true, col = true, row = true;
  for (int i = 1; i <= on; ++i) {
    const int od = out->dims->data[on - i];
    const int id = (i <= in_n) ? in->dims->data[in_n - i] : 1;
    if (id != od) same = false;
    if (i == 1) {
      if (id != od) col = false;
      if (id != 1) row = false;
    }
    else {
      if (id != 1) col = false;
      if (id != od) row = false;
    }
  }
  if (same && n == total) { *mode = kFull; return true; }
  if (col && n == C) { *mode = kCol; return true; }
  if (row && n == total / C) { *mode = kRow; return true; }
  return false;
}

// ---------------- binary ops ----------------
template <int K>
void* BinInit(TfLiteContext* context, const char* buffer, size_t length) {
  OpState* s = static_cast<OpState*>(context->AllocatePersistentBuffer(context, sizeof(OpState)));
  if (s == nullptr) return nullptr;
  memset(s, 0, sizeof(OpState));
  s->base = Base(K).init ? Base(K).init(context, buffer, length) : nullptr;
  return s;
}

template <int K>
TfLiteStatus BinPrepare(TfLiteContext* context, TfLiteNode* node) {
  OpState* s = static_cast<OpState*>(node->user_data);
  node->user_data = s->base;
  TfLiteStatus status = Base(K).prepare ? Base(K).prepare(context, node) : kTfLiteOk;
  node->user_data = s;
  s->lut = nullptr;
  s->arith = nullptr;
  if (status != kTfLiteOk) return status;

  tflite::MicroContext* mc = tflite::GetMicroContext(context);
  TfLiteTensor* in1 = mc->AllocateTempInputTensor(node, 0);
  TfLiteTensor* in2 = mc->AllocateTempInputTensor(node, 1);
  TfLiteTensor* out = mc->AllocateTempOutputTensor(node, 0);
  int8_t m1 = kFull, m2 = kFull;
  if (in1 && in2 && out && in1->type == kTfLiteInt8 && in2->type == kTfLiteInt8 &&
      out->type == kTfLiteInt8 && out->dims->size >= 1 && Classify(in1, out, &m1) &&
      Classify(in2, out, &m2)) {
    const int on = out->dims->size;
    s->cols = out->dims->data[on - 1];
    s->rows = s->cols ? tflite::NumElements(out) / s->cols : 0;
    s->mode1 = m1;
    s->mode2 = m2;
    // fixed operand (per row or scalar) selects a contiguous 256-byte table row
    s->swap = (m2 == kRow || m2 == kScalar) && !(m1 == kRow || m1 == kScalar);
    Key key;
    memset(&key, 0, sizeof(key));
    key.kind = K;
    key.s1 = in1->params.scale;
    key.s2 = in2->params.scale;
    key.so = out->params.scale;
    key.z1 = in1->params.zero_point;
    key.z2 = in2->params.zero_point;
    key.zo = out->params.zero_point;
    key.act = node->builtin_data ? *static_cast<const int32_t*>(node->builtin_data) : 0;
    key.swap = s->swap;
    s->lut = GetTable(K, key, context, node, s->base, &s->arith, &s->arith_mode);
  }
  NPU_TRACE("PREP EW %d: modes %d %d lut %d arith %d\n", K, m1, m2, s->lut != nullptr,
            s->arith != nullptr);
  if (K == kAdd) {
    LayerNormPrepare(context, node);           // the last node of a LayerNorm?
    AttnPrepare(context, node);                // of an attention score chain?
  }
  if (in1) mc->DeallocateTempTfLiteTensor(in1);
  if (in2) mc->DeallocateTempTfLiteTensor(in2);
  if (out) mc->DeallocateTempTfLiteTensor(out);
  return kTfLiteOk;
}

template <int K>
TfLiteStatus BinEval(TfLiteContext* context, TfLiteNode* node) {
  if (FuseSkip(node)) return kTfLiteOk;        // done by a fused kernel before it
  if (K == kAdd || K == kMul) {                // a fused kernel starting here
    const int f = K == kAdd ? LayerNormEval(context, node) : AttnEval(context, node);
    if (f != 0) return f > 0 ? kTfLiteOk : kTfLiteError;
  }
  OpState* s = static_cast<OpState*>(node->user_data);
  if (s->lut == nullptr && s->arith == nullptr) {
    node->user_data = s->base;
    TfLiteStatus st = Base(K).invoke(context, node);
    node->user_data = s;
    return st;
  }
  const int8_t* a = tflite::micro::GetTensorData<int8_t>(tflite::micro::GetEvalInput(context, node, 0));
  const int8_t* b = tflite::micro::GetTensorData<int8_t>(tflite::micro::GetEvalInput(context, node, 1));
  int8_t* o = tflite::micro::GetTensorData<int8_t>(tflite::micro::GetEvalOutput(context, node, 0));
  const int R = s->rows, C = s->cols;
  if (npu::EwSupported(C)) {
    // table row operand = X (high index byte), column operand = Y
    npu::EwJob j;
    j.table  = s->lut;
    j.arith  = s->arith;
    j.arith_mode = s->arith_mode;
    j.x      = s->swap ? b : a;
    j.x_mode = s->swap ? s->mode2 : s->mode1;
    j.y      = s->swap ? a : b;
    j.y_mode = s->swap ? s->mode1 : s->mode2;
    j.out    = o;
    j.R      = R;
    j.C      = C;
    if (npu::Ew(j)) return kTfLiteOk;
  }
  // the ARITH form on the CPU (no table, or the host test: it checks the form
  // against TFLM's kernel)
#if defined(ELEMENTWISE_LUT_HOST_TEST)
  if (s->arith != nullptr) {
    g_arith_evals++;
#else
  if (s->lut == nullptr) {
#endif
    const int8_t* xs = s->swap ? b : a;
    const int8_t* ys = s->swap ? a : b;
    const int xm = s->swap ? s->mode2 : s->mode1, ym = s->swap ? s->mode1 : s->mode2;
    for (int r = 0; r < R; ++r)
      for (int c = 0; c < C; ++c) {
        const int8_t x = xs[(xm == kFull ? r * C + c : xm == kRow ? r : xm == kCol ? c : 0)];
        const int8_t y = ys[(ym == kFull ? r * C + c : ym == kRow ? r : ym == kCol ? c : 0)];
        o[r * C + c] = ArithApply(s->arith, s->arith_mode, x, y);
      }
    return kTfLiteOk;
  }
  // per-row start and per-column step of each input
  const int rs1 = s->mode1 == kFull ? C : (s->mode1 == kRow ? 1 : 0);
  const int cs1 = (s->mode1 == kFull || s->mode1 == kCol) ? 1 : 0;
  const int rs2 = s->mode2 == kFull ? C : (s->mode2 == kRow ? 1 : 0);
  const int cs2 = (s->mode2 == kFull || s->mode2 == kCol) ? 1 : 0;
  // the table's row operand (outer index) and column operand (inner index)
  const int8_t* pr = s->swap ? b : a;
  const int8_t* pc = s->swap ? a : b;
  const int rsr = s->swap ? rs2 : rs1, csr = s->swap ? cs2 : cs1;
  const int rsc = s->swap ? rs1 : rs2, csc = s->swap ? cs1 : cs2;
  const uint8_t* t = reinterpret_cast<const uint8_t*>(s->lut);
  for (int r = 0; r < R; ++r) {
    const int8_t* x = pr + r * rsr;
    const int8_t* y = pc + r * rsc;
    int8_t* po = o + r * C;
    if (csr == 0) {
      // one table row for the whole output row
      const uint8_t* tr = t + ((static_cast<uint8_t>(*x) ^ 0x80u) << 8);
      if (csc == 1) {
        for (int c = 0; c < C; ++c) po[c] = static_cast<int8_t>(tr[static_cast<uint8_t>(y[c]) ^ 0x80u]);
      }
      else {
        const int8_t v = static_cast<int8_t>(tr[static_cast<uint8_t>(*y) ^ 0x80u]);
        for (int c = 0; c < C; ++c) po[c] = v;
      }
    }
    else if (csc == 1) {
      for (int c = 0; c < C; ++c) {
        po[c] = static_cast<int8_t>(
            t[((static_cast<uint32_t>(static_cast<uint8_t>(x[c])) ^ 0x80u) << 8) |
              (static_cast<uint8_t>(y[c]) ^ 0x80u)]);
      }
    }
    else {
      const uint32_t yc = static_cast<uint8_t>(*y) ^ 0x80u;
      for (int c = 0; c < C; ++c) {
        po[c] = static_cast<int8_t>(
            t[((static_cast<uint32_t>(static_cast<uint8_t>(x[c])) ^ 0x80u) << 8) | yc]);
      }
    }
  }
  return kTfLiteOk;
}

// The reference's float step for one row sum (QuantizedMeanOrSum,
// compute_sum = false). The fallback and the threshold build both call this,
// so the table gives the same bytes.
__attribute__((noinline)) int MeanRescale(int32_t sum, int C, float scale, float bias, int32_t zp) {
  float float_mean = static_cast<float>(sum) / static_cast<float>(C);
  float result = tflite::TfLiteMin(
      tflite::TfLiteRound(float_mean * scale + bias) + zp, static_cast<float>(127));
  result = tflite::TfLiteMax(result, static_cast<float>(-128));
  return static_cast<int8_t>(result);
}

// MeanRescale is non-decreasing in sum when scale > 0: each step (int to
// float, divide by C > 0, multiply by scale > 0, add, round, add, clamp) is
// monotone. So the output is -128 + the number of thresholds t[k] <= sum,
// with t[k] the smallest sum giving at least k - 127 (k = 0..254); sums
// outside [-128 C, 127 C] cannot occur. Built once per parameter set.
struct MeanThrKey {
  int32_t C, zp;
  float scale, bias;
};
struct MeanThrEntry {
  MeanThrKey key;
  int32_t* thr;
};
constexpr int kMeanThrCache = 64;
MeanThrEntry g_mean_thr[kMeanThrCache];
int g_mean_thr_n = 0;

const int32_t* MeanThresholds(TfLiteContext* context, int C, float scale, float bias, int32_t zp) {
  if (!(scale > 0.0f) || C <= 0 || C > (1 << 16)) return nullptr;
  const MeanThrKey key = {C, zp, scale, bias};
  for (int i = 0; i < g_mean_thr_n; ++i) {
    if (memcmp(&g_mean_thr[i].key, &key, sizeof(key)) == 0) return g_mean_thr[i].thr;
  }
  if (g_mean_thr_n == kMeanThrCache) return nullptr;
  // on the heap, like g_cache: the cache outlives the interpreter, and a
  // second one (another 't') reuses the arena, so an arena buffer here
  // would be another tensor's memory by then
  (void)context;
  int32_t* thr = static_cast<int32_t*>(malloc(255 * sizeof(int32_t)));
  if (thr == nullptr) return nullptr;
  const int32_t lo = -128 * C, hi = 127 * C;
  int32_t a = lo;  // thresholds are non-decreasing: search above the last one
  for (int k = 0; k < 255; ++k) {
    const int v = k - 127;
    // smallest s in [a, hi + 1] with MeanRescale(s) >= v (hi + 1: none)
    int32_t l = a, h = hi + 1;
    while (l < h) {
      const int32_t m = l + (h - l) / 2;
      if (MeanRescale(m, C, scale, bias, zp) >= v) h = m;
      else l = m + 1;
    }
    thr[k] = l;
    a = l;
  }
  g_mean_thr[g_mean_thr_n].key = key;
  g_mean_thr[g_mean_thr_n].thr = thr;
  ++g_mean_thr_n;
  return thr;
}

// ---------------- MEAN ----------------
void* MeanInit(TfLiteContext* context, const char* buffer, size_t length) {
  return BinInit<kMean>(context, buffer, length);
}

TfLiteStatus MeanPrepare(TfLiteContext* context, TfLiteNode* node) {
  OpState* s = static_cast<OpState*>(node->user_data);
  node->user_data = s->base;
  TfLiteStatus status = Base(kMean).prepare(context, node);
  node->user_data = s;
  s->mean_fast = false;
  s->mean_thr = nullptr;
  if (status != kTfLiteOk) return status;

  tflite::MicroContext* mc = tflite::GetMicroContext(context);
  TfLiteTensor* in = mc->AllocateTempInputTensor(node, 0);
  TfLiteTensor* axis = mc->AllocateTempInputTensor(node, 1);
  TfLiteTensor* out = mc->AllocateTempOutputTensor(node, 0);
  if (in && axis && out && in->type == kTfLiteInt8 && out->type == kTfLiteInt8 &&
      axis->type == kTfLiteInt32 && tflite::IsConstantTensor(axis) &&
      tflite::NumElements(axis) == 1 && in->dims->size >= 1) {
    const int rank = in->dims->size;
    int ax = axis->data.i32[0];
    if (ax < 0) ax += rank;
    const int C = in->dims->data[rank - 1];
    if (ax == rank - 1 && C > 0 && tflite::NumElements(out) * C == tflite::NumElements(in)) {
      s->mean_fast = true;
      s->cols = C;
      s->rows = tflite::NumElements(in) / C;
      const tflite::OpDataReduce* d = static_cast<const tflite::OpDataReduce*>(s->base);
      const bool same = (d->input_zp == d->output_zp && d->input_scale == d->output_scale);
      const float scale = d->input_scale / d->output_scale;
      const float bias = -d->input_zp * scale;
      s->mean_thr = same ? nullptr : MeanThresholds(context, C, scale, bias, d->output_zp);
    }
  }
  NPU_TRACE("PREP MEAN: fast %d\n", (int)s->mean_fast);
  if (in) mc->DeallocateTempTfLiteTensor(in);
  if (axis) mc->DeallocateTempTfLiteTensor(axis);
  if (out) mc->DeallocateTempTfLiteTensor(out);
  return kTfLiteOk;
}

// one output byte of the fast MEAN from its row sum
int8_t MeanRow(const OpState* s, int32_t sum) {
  const tflite::OpDataReduce* d = static_cast<const tflite::OpDataReduce*>(s->base);
  const int C = s->cols;
  if (d->input_zp == d->output_zp && d->input_scale == d->output_scale) {
    // reference_ops::Mean<T, U>
    return static_cast<int8_t>(sum / static_cast<int32_t>(C));
  }
  if (s->mean_thr != nullptr) {
    // count of thresholds <= sum (they are sorted)
    const int32_t* t = s->mean_thr;
    int lo = 0, n = 255;
    while (n > 0) {
      const int half = n >> 1;
      if (t[lo + half] <= sum) { lo += half + 1; n -= half + 1; }
      else n = half;
    }
    return static_cast<int8_t>(lo - 128);
  }
  // QuantizedMeanOrSum (compute_sum = false), the reference's float step
  const float scale = d->input_scale / d->output_scale;
  const float bias = -d->input_zp * scale;
  return static_cast<int8_t>(MeanRescale(sum, C, scale, bias, d->output_zp));
}

constexpr int kMeanNpuRows = 1024;

TfLiteStatus MeanEval(TfLiteContext* context, TfLiteNode* node) {
  if (FuseSkip(node)) return kTfLiteOk;        // done by a fused kernel before it
  OpState* s = static_cast<OpState*>(node->user_data);
  if (s->mean_fast) {                          // a LayerNorm starting here, fused
    const int ln = LayerNormEval(context, node);
    if (ln != 0) return ln > 0 ? kTfLiteOk : kTfLiteError;
  }
  if (!s->mean_fast) {
    node->user_data = s->base;
    TfLiteStatus st = Base(kMean).invoke(context, node);
    node->user_data = s;
    return st;
  }
  const int8_t* in = tflite::micro::GetTensorData<int8_t>(tflite::micro::GetEvalInput(context, node, 0));
  int8_t* out = tflite::micro::GetTensorData<int8_t>(tflite::micro::GetEvalOutput(context, node, 0));
  const int R = s->rows, C = s->cols;
  // row sums on the NPU (RSUM mode) when it runs; the same int32 sums
  static int32_t npu_sums[kMeanNpuRows] __attribute__((aligned(32)));
  const bool on_npu = R <= kMeanNpuRows && npu::RowSums(in, R, C, npu_sums);
  for (int r = 0; r < R; ++r) {
    int32_t sum = 0;
    if (on_npu) {
      sum = npu_sums[r];
    }
    else {
      const int8_t* p = in + r * C;
      for (int c = 0; c < C; ++c) sum += p[c];
    }
    out[r] = MeanRow(s, sum);
  }
  return kTfLiteOk;
}

}  // namespace

bool EwBinaryNodeInfo(const TfLiteRegistration* reg, const TfLiteNode* node, EwNodeInfo* info) {
  if (reg == nullptr || node == nullptr || node->user_data == nullptr) return false;
  int kind = -1;
  if (reg->invoke == BinEval<kAdd>) kind = kAdd;
  else if (reg->invoke == BinEval<kSub>) kind = kSub;
  else if (reg->invoke == BinEval<kMul>) kind = kMul;
  else if (reg->invoke == BinEval<kSqDiff>) kind = kSqDiff;
  const OpState* s = static_cast<const OpState*>(node->user_data);
  if (kind < 0 || (s->lut == nullptr && s->arith == nullptr)) return false;
  info->lut = s->lut;
  info->arith = s->arith;
  info->arith_mode = s->arith_mode;
  info->swap = s->swap;
  info->mode1 = s->mode1;
  info->mode2 = s->mode2;
  info->rows = s->rows;
  info->cols = s->cols;
  return true;
}

bool EwMeanNodeInfo(const TfLiteRegistration* reg, const TfLiteNode* node, int* rows, int* cols) {
  if (reg == nullptr || reg->invoke != MeanEval || node == nullptr || node->user_data == nullptr)
    return false;
  const OpState* s = static_cast<const OpState*>(node->user_data);
  if (!s->mean_fast) return false;
  *rows = s->rows;
  *cols = s->cols;
  return true;
}

int8_t EwNodeApply(const EwNodeInfo& e, int8_t in1, int8_t in2) {
  const int8_t x = e.swap ? in2 : in1, y = e.swap ? in1 : in2;
  if (e.lut != nullptr)
    return e.lut[((static_cast<uint32_t>(static_cast<uint8_t>(x)) ^ 0x80u) << 8) |
                 (static_cast<uint8_t>(y) ^ 0x80u)];
  return ArithApply(e.arith, e.arith_mode, x, y);
}

int8_t EwMeanRow(const TfLiteNode* node, int32_t sum) {
  return MeanRow(static_cast<const OpState*>(node->user_data), sum);
}

bool EwMeanNodeParams(const TfLiteNode* node, EwMeanParams* p) {
  const OpState* s = static_cast<const OpState*>(node->user_data);
  if (s == nullptr || !s->mean_fast) return false;
  const tflite::OpDataReduce* d = static_cast<const tflite::OpDataReduce*>(s->base);
  p->same = (d->input_zp == d->output_zp && d->input_scale == d->output_scale);
  p->C = s->cols;
  p->thr = s->mean_thr;
  p->scale = d->input_scale / d->output_scale;
  p->bias = -d->input_zp * p->scale;
  p->zp = d->output_zp;
  return true;
}

int8_t EwMeanApply(const EwMeanParams& p, int32_t sum) {
  if (p.same) return static_cast<int8_t>(sum / static_cast<int32_t>(p.C));
  if (p.thr != nullptr) {
    const int32_t* t = p.thr;
    int lo = 0, n = 255;
    while (n > 0) {
      const int half = n >> 1;
      if (t[lo + half] <= sum) { lo += half + 1; n -= half + 1; }
      else n = half;
    }
    return static_cast<int8_t>(lo - 128);
  }
  return static_cast<int8_t>(MeanRescale(sum, p.C, p.scale, p.bias, p.zp));
}

TfLiteRegistration Register_ADD_LUT() {
  return tflite::micro::RegisterOp(BinInit<kAdd>, BinPrepare<kAdd>, BinEval<kAdd>);
}
TfLiteRegistration Register_SUB_LUT() {
  return tflite::micro::RegisterOp(BinInit<kSub>, BinPrepare<kSub>, BinEval<kSub>);
}
TfLiteRegistration Register_MUL_LUT() {
  return tflite::micro::RegisterOp(BinInit<kMul>, BinPrepare<kMul>, BinEval<kMul>);
}
TfLiteRegistration Register_SQUARED_DIFFERENCE_LUT() {
  return tflite::micro::RegisterOp(BinInit<kSqDiff>, BinPrepare<kSqDiff>, BinEval<kSqDiff>);
}
TfLiteRegistration Register_MEAN_FAST() {
  return tflite::micro::RegisterOp(MeanInit, MeanPrepare, MeanEval);
}
