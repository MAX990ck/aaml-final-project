// Host random-input check: the same inputs through two builds, then compare.
//   ./host_opt <N> <seed>   project kernels + NPU functional model (build.sh)
//   ./host_ref <N> <seed>   built with -DREF_TFLM=1 -DNPU_OFF=1 -DATTN_CONST=0
//                           -DCLS_ROWS=0 -DMASK_CONST=0: TFLM's own kernels
//                           only, no data_move_set_model, so no project
//                           Prepare runs and every plan table stays empty
// Each case prints "case <i> <kind> L=<L> raw: <output bytes>"; the "case"
// lines of the two runs must be identical (a bitwise check, stricter than the
// 1e-4 tolerance). Cases: the 5 public samples, fixed edge cases, then random
// [CLS] .. [SEP] sequences with zero padding (some without padding, over the
// whole vocabulary). Inputs are generated from <seed> (xorshift), so both
// builds see the same inputs.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model_data.h"
#include "../../../sw/models/public_testbench.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tflm_ops.h"
#if !(defined(REF_TFLM) && REF_TFLM)
#include "attn_fuse.h"
#include "data_move_npu.h"
#include "mask_const.h"
#endif

namespace {

const int kSeq = 125;
const int kVocab = 30522;
const int kCls = 101, kSep = 102;

alignas(16) uint8_t arena[24 << 20];

uint64_t g_rng = 1;
uint32_t Next() {
  g_rng ^= g_rng << 13;
  g_rng ^= g_rng >> 7;
  g_rng ^= g_rng << 17;
  return (uint32_t)(g_rng >> 16);
}
int Uniform(int lo, int hi) { return lo + (int)(Next() % (uint32_t)(hi - lo + 1)); }

// [CLS] t .. t [SEP], then 0; mask 1 on the first L tokens, then 0
void Sequence(int L, int32_t* ids, int32_t* mask) {
  for (int i = 0; i < kSeq; ++i) {
    ids[i] = 0;
    mask[i] = i < L ? 1 : 0;
  }
  for (int i = 1; i < L - 1; ++i) ids[i] = Uniform(999, kVocab - 1);
  ids[0] = kCls;
  if (L >= 2) ids[L - 1] = kSep;
}

// case c: the inputs, its kind and L (the count of mask 1s, -1 if not 0 / 1)
const char* MakeCase(int c, int32_t* ids, int32_t* mask, int* L) {
  if (c < 5) {
    memcpy(ids, public_input_ids[c], sizeof(int32_t) * kSeq);
    memcpy(mask, public_attention_mask[c], sizeof(int32_t) * kSeq);
    *L = 0;
    for (int i = 0; i < kSeq; ++i) *L += mask[i] == 1;
    return "public";
  }
  static const int kLens[] = {1, 2, 124, 125};
  if (c < 9) {
    *L = kLens[c - 5];
    Sequence(*L, ids, mask);
    return "length";
  }
  *L = -1;
  switch (c) {
    case 9:                                      // mask all 0
      Sequence(60, ids, mask);
      for (int i = 0; i < kSeq; ++i) mask[i] = 0;
      *L = 0;
      return "mask0";
    case 10:                                     // mask all 1 over padding
      Sequence(60, ids, mask);
      for (int i = 0; i < kSeq; ++i) mask[i] = 1;
      *L = kSeq;
      return "mask1";
    case 11:                                     // ids all 0
      for (int i = 0; i < kSeq; ++i) ids[i] = 0, mask[i] = 1;
      *L = kSeq;
      return "ids0";
    case 12:                                     // ids all the last token
      for (int i = 0; i < kSeq; ++i) ids[i] = kVocab - 1, mask[i] = 1;
      *L = kSeq;
      return "idsmax";
    case 13:                                     // mask random 0 / 1
      Sequence(kSeq, ids, mask);
      *L = 0;
      for (int i = 0; i < kSeq; ++i) *L += (mask[i] = (int32_t)(Next() & 1));
      return "maskbits";
    case 14: {                                   // mask values other than 0 / 1
      static const int32_t kOdd[] = {2, -1, 1000, -1000, INT32_MIN, INT32_MAX, 0, 1};
      Sequence(80, ids, mask);
      for (int i = 0; i < kSeq; ++i) mask[i] = kOdd[Next() % 8];
      return "maskodd";
    }
    default:
      break;
  }
  if (Next() % 4 == 0) {                         // no padding, whole vocabulary
    for (int i = 0; i < kSeq; ++i) ids[i] = Uniform(0, kVocab - 1), mask[i] = 1;
    *L = kSeq;
    return "randfull";
  }
  *L = Uniform(1, kSeq);
  Sequence(*L, ids, mask);
  return "rand";
}

}  // namespace

int main(int argc, char** argv) {
  const int n = argc > 1 ? atoi(argv[1]) : 50;
  g_rng = (argc > 2 ? strtoull(argv[2], nullptr, 0) : 1) * 0x9e3779b97f4a7c15ull | 1;

  const tflite::Model* model = tflite::GetModel(g_model);
  ProjectOpResolver resolver;
#if defined(REF_TFLM) && REF_TFLM
  resolver.AddAdd();
  resolver.AddBatchMatMul();
  resolver.AddCast();
  resolver.AddDequantize();
  resolver.AddFullyConnected();
  resolver.AddGather();
  resolver.AddMean();
  resolver.AddMul();
  resolver.AddQuantize();
  resolver.AddReshape();
  resolver.AddRsqrt();
  resolver.AddSoftmax();
  resolver.AddSquaredDifference();
  resolver.AddStridedSlice();
  resolver.AddSub();
  resolver.AddTanh();
  resolver.AddTranspose();
  resolver.AddRelu();
  printf("mode: reference (TFLM kernels)\n");
#else
  tflm_register_project_ops(&resolver);
  data_move_set_model(model);
  printf("mode: project (NPU functional model)\n");
#endif
  tflite::MicroInterpreter it(model, resolver, arena, sizeof(arena));
  if (it.AllocateTensors() != kTfLiteOk) { printf("alloc failed\n"); return 1; }

  // the inputs by their names in the flatbuffer (TFLM keeps no tensor names
  // at run time: TfLiteTensor::name is null)
  TfLiteTensor* t_ids = nullptr;
  TfLiteTensor* t_mask = nullptr;
  const auto* sg = model->subgraphs() ? model->subgraphs()->Get(0) : nullptr;
  const auto* sg_in = sg ? sg->inputs() : nullptr;
  const auto* sg_t = sg ? sg->tensors() : nullptr;
  for (int k = 0; sg_in != nullptr && sg_t != nullptr && k < (int)sg_in->size() && k < 2; ++k) {
    const auto* name = sg_t->Get(sg_in->Get(k))->name();
    const char* s = name ? name->c_str() : "";
    printf("input %d: %s\n", k, s);
    if (strstr(s, "input_ids")) t_ids = it.input(k);
    if (strstr(s, "attention_mask")) t_mask = it.input(k);
  }
  TfLiteTensor* out = it.output(0);
  if (t_ids == nullptr || t_mask == nullptr || t_ids == t_mask || out == nullptr ||
      t_ids->type != kTfLiteInt32 || t_mask->type != kTfLiteInt32 ||
      t_ids->bytes != sizeof(int32_t) * kSeq || t_mask->bytes != sizeof(int32_t) * kSeq) {
    printf("unexpected model inputs (ids %p, mask %p)\n", (void*)t_ids, (void*)t_mask);
    return 1;
  }

#if !(defined(REF_TFLM) && REF_TFLM)
  printf("plans: attn_const=%d mask_const=%d\n", attn_const_plans(), mask_const_plans());
  const int attn0 = attn_const_count(), mask0 = mask_const_count();
#endif
  for (int c = 0; c < n; ++c) {
    int L = 0;
    const char* kind = MakeCase(c, t_ids->data.i32, t_mask->data.i32, &L);
    if (it.Invoke() != kTfLiteOk) { printf("case %d %s invoke failed\n", c, kind); return 1; }
    printf("case %d %s L=%d raw:", c, kind, L);
    for (size_t k = 0; k < out->bytes; ++k) printf(" %02x", out->data.uint8[k]);
    printf("\n");
    fflush(stdout);
  }
#if !(defined(REF_TFLM) && REF_TFLM)
  printf("runs: attn_const=%d (expect %d) mask_const=%d (expect %d)\n",
         attn_const_count() - attn0, 6 * n, mask_const_count() - mask0, n);
#endif
  return 0;
}
