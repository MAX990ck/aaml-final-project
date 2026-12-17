// FULLY_CONNECTED kernel for the final project NPU.
//
// Init / Prepare are TFLM's own (micro/kernels/fully_connected.cc), so the
// quantization (OpDataFullyConnected: per-tensor multiplier / shift, zero
// points, activation range) is exactly the reference kernel's. Prepare also
// cleans the filter and the bias out of the D-cache once (they are constant;
// the NPU reads them from DDR). Eval runs int8 x int8 -> int8 on the NPU:
//   acc = sum_k (x + input_offset) * (w + weights_offset) + bias
// as reference_integer_ops::FullyConnected does; anything else (or an NPU
// error) goes to TFLM's Eval.
#include "fc_npu.h"

#include "attn_fuse.h"
#include "cls_rows.h"
#include "ffn_ksplit.h"
#include "graph_fuse.h"
#include "layout_fuse.h"
#include "mask_const.h"
#include "npu_final.h"
#include "tensorflow/lite/kernels/internal/types.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/fully_connected.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"

namespace {

using tflite::OpDataFullyConnected;
using tflite::kFullyConnectedInputTensor;
using tflite::kFullyConnectedWeightsTensor;
using tflite::kFullyConnectedBiasTensor;
using tflite::kFullyConnectedOutputTensor;

struct OpData {
  OpDataFullyConnected fc;  // first: TFLM's Prepare / Eval use it as theirs
  bool npu;                 // int8 path on the NPU
};

TfLiteRegistration& Reference() {
  static TfLiteRegistration reg = tflite::Register_FULLY_CONNECTED();
  return reg;
}

void* Init(TfLiteContext* context, const char* buffer, size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(OpData));
}

bool KSplitFcJob(TfLiteContext* context, const TfLiteNode* node, npu::GemmJob* j);

TfLiteStatus Prepare(TfLiteContext* context, TfLiteNode* node) {
  static int prep_count = 0;
  const int prep_id = prep_count++;
  NPU_TRACE("PREP FC %d: reference\n", prep_id);
  TF_LITE_ENSURE_OK(context, Reference().prepare(context, node));
  NPU_TRACE("PREP FC %d: tensors\n", prep_id);
  OpData* data = static_cast<OpData*>(node->user_data);
  data->npu = false;

  tflite::MicroContext* micro_context = tflite::GetMicroContext(context);
  TfLiteTensor* input = micro_context->AllocateTempInputTensor(node, kFullyConnectedInputTensor);
  TfLiteTensor* filter =
      micro_context->AllocateTempInputTensor(node, kFullyConnectedWeightsTensor);
  TfLiteTensor* bias = micro_context->AllocateTempInputTensor(node, kFullyConnectedBiasTensor);
  TfLiteTensor* output =
      micro_context->AllocateTempOutputTensor(node, kFullyConnectedOutputTensor);
  TF_LITE_ENSURE(context, input != nullptr && filter != nullptr && output != nullptr);

  if (input->type == kTfLiteInt8 && filter->type == kTfLiteInt8 &&
      output->type == kTfLiteInt8 && tflite::NumDimensions(filter) == 2 &&
      (bias == nullptr || bias->type == kTfLiteInt32)) {
    const int N = filter->dims->data[0];
    const int K = filter->dims->data[1];
    const int M = (int)(tflite::NumElements(input) / K);
    data->npu = npu::GemmSupported(M, K, N, true) && (filter->data.data != nullptr);
    NPU_TRACE("PREP FC %d: M %d K %d N %d npu %d filter %p bias %p\n", prep_id, M, K, N,
              (int)data->npu, filter->data.data, bias ? bias->data.data : nullptr);
    if (data->npu) {
      npu::CacheClean(filter->data.data, (uint32_t)(N * K));
      if (bias != nullptr && bias->data.data != nullptr) {
        npu::CacheClean(bias->data.data, (uint32_t)(N * 4));
      }
    }
  }

  micro_context->DeallocateTempTfLiteTensor(input);
  micro_context->DeallocateTempTfLiteTensor(filter);
  if (bias != nullptr) micro_context->DeallocateTempTfLiteTensor(bias);
  micro_context->DeallocateTempTfLiteTensor(output);
  MaskConstBuild(context);                       // constant mask chains (mask_const.h), once
  AttnConstPrepare(context, node);               // the output projection of a constant attention?
  AttnTailPrepare(context, node);                // the V projection beside an attention tail?
  // CLS-only rows (cls_rows.h): the analysis after the last FC's Prepare
  // (the LayerNorms before it are prepared then), not at the first Eval
  GraphView g;
  if (GetGraphView(context, &g)) {
    const int i = NodeIndex(g, node);
    bool last = i >= 0;
    for (int k = i + 1; last && k < g.nops; ++k)
      if (NodeCode(g, k) == tflite::BuiltinOperator_FULLY_CONNECTED) last = false;
    if (last) {
      ClsRowsBuild(context);
      KSplitBuild(context, KSplitFcJob);         // the FFN pairs (ffn_ksplit.h)
    }
  }
  NPU_TRACE("PREP FC %d: done\n", prep_id);
  return kTfLiteOk;
}

// the NPU job of the node (int8 path), input `alt` when not null
void FcJob(TfLiteContext* context, const TfLiteNode* node, const int8_t* alt, npu::GemmJob* jp) {
  const OpData* data = static_cast<const OpData*>(node->user_data);
  const TfLiteEvalTensor* input =
      tflite::micro::GetEvalInput(context, node, kFullyConnectedInputTensor);
  const TfLiteEvalTensor* filter =
      tflite::micro::GetEvalInput(context, node, kFullyConnectedWeightsTensor);
  const TfLiteEvalTensor* bias =
      tflite::micro::GetEvalInput(context, node, kFullyConnectedBiasTensor);
  TfLiteEvalTensor* output =
      tflite::micro::GetEvalOutput(context, node, kFullyConnectedOutputTensor);
  const tflite::RuntimeShape fshape = tflite::micro::GetTensorShape(filter);
  const int N = fshape.Dims(0);
  const int K = fshape.Dims(1);
  const int M = tflite::micro::GetTensorShape(input).FlatSize() / K;
  const OpDataFullyConnected& q = data->fc;
  npu::GemmJob& j = *jp;
  j.a = alt != nullptr ? alt : tflite::micro::GetTensorData<int8_t>(input);
  j.lda = K;
  j.b = tflite::micro::GetTensorData<int8_t>(filter);
  j.b_kxn = false;
  j.ldb = K;
  j.bias = tflite::micro::GetOptionalTensorData<int32_t>(bias);
  j.c = tflite::micro::GetTensorData<int8_t>(output);
  j.ldc = N;
  j.M = M;
  // CLS-only rows (cls_rows.h): only row 0 of the output is read, and row
  // 0 of it depends on row 0 of the input alone
  if (M > 1 && ClsRow0(context, node->outputs->data[kFullyConnectedOutputTensor])) j.M = 1;
  j.K = K;
  j.N = N;
  j.oa = -q.input_zero_point;
  j.ob = -q.filter_zero_point;
  j.out_zp = q.output_zero_point;
  j.act_min = q.output_activation_min;
  j.act_max = q.output_activation_max;
  j.mult = q.output_multiplier;
  j.shift = q.output_shift;
  j.coh_a = true;    // activations: written by the CPU
  j.coh_b = false;   // filter: cleaned in Prepare
  j.coh_c = true;
  j.a_tensor = node->inputs->data[kFullyConnectedInputTensor];
}

// KSplitBuild: the job of a FULLY_CONNECTED of ours on the NPU
bool KSplitFcJob(TfLiteContext* context, const TfLiteNode* node, npu::GemmJob* j) {
  const OpData* data = static_cast<const OpData*>(node->user_data);
  if (data == nullptr || !data->npu) return false;
  FcJob(context, node, nullptr, j);
  return true;
}

TfLiteStatus Eval(TfLiteContext* context, TfLiteNode* node) {
  if (FuseSkip(node)) return kTfLiteOk;          // computed by a fused kernel
  if (AttnConstStart(context, node)) return kTfLiteOk;   // Q / K of a constant attention: not needed
  const OpData* data = static_cast<const OpData*>(node->user_data);
  // the input in a scratch buffer (layout_fuse.h: context form)
  const int8_t* alt = LayoutFcInput(context, node);
  if (data->npu) {
    npu::GemmJob j;
    FcJob(context, node, alt, &j);
    FcPrefetchNext(context, node);                 // the next FC's first B tile, during the last RUN
    // RESHAPE + TRANSPOSE after it folded into the C layout (layout_fuse.h)
    const bool fused = LayoutFc(context, node, FcNpuReadsInputFirst(context, node), &j.c, &j.ldc,
                                &j.c_split, &j.c_split_stride);
    // an FFN pair: the first FC writes K chunks, the second reads them
    const bool chunked = !fused && KSplitUp(node, &j);
    KSplitUpDone(node, false);
    if (alt == nullptr) KSplitDown(node, false, &j);
    NPU_TRACE_CALL("FC", 1);
    const bool done = npu::Gemm(j);
    NPU_TRACE_CALL("FC", 0);
    if (done) {
      if (chunked) KSplitUpDone(node, true);
      if (fused) LayoutDone(node);
      return kTfLiteOk;
    }
    if (fused) return kTfLiteError;   // the output may overlap the input, partly written
    if (j.ksplit) KSplitRestore(node, const_cast<int8_t*>(j.a));
  }
  // on the CPU: a LayerNorm's y may still be going out (layer_norm_npu.cc LN_KEEP)
  npu::BgOutWait();
  if (npu::g_bgout_err) {
    npu::g_bgout_err = false;
    return kTfLiteError;
  }
  if (alt != nullptr) LayoutFcInputToTensor(context, node, alt);
  return Reference().invoke(context, node);
}

}  // namespace

bool FcNpuReadsInputFirst(TfLiteContext* context, const TfLiteNode* node) {
  const OpData* data = static_cast<const OpData*>(node->user_data);
  if (data == nullptr || !data->npu) return false;
  const TfLiteEvalTensor* input =
      tflite::micro::GetEvalInput(context, node, kFullyConnectedInputTensor);
  const TfLiteEvalTensor* filter =
      tflite::micro::GetEvalInput(context, node, kFullyConnectedWeightsTensor);
  const int K = tflite::micro::GetTensorShape(filter).Dims(1);
  const int M = tflite::micro::GetTensorShape(input).FlatSize() / K;
  // npu::Gemm: one M chunk (mt_max = M) -> LOAD_A once, before the first RUN
  return M >= 1 && M <= NPU_MAX_M && M * ((K + 15) / 16) <= NPU_A_WORDS;
}

void FcPrefetchNext(TfLiteContext* context, const TfLiteNode* node) {
  npu::SetPrefetch(nullptr);
  GraphView g;
  if (!GetGraphView(context, &g)) return;
  const int i = NodeIndex(g, node);
  if (i < 0) return;
  for (int k = i + 1; k < g.nops; ++k) {
    const int code = NodeCode(g, k);
    const TfLiteNode* n = &g.nar[k].node;
    if (code == tflite::BuiltinOperator_FULLY_CONNECTED) {
      const OpData* data = static_cast<const OpData*>(n->user_data);
      if (data == nullptr || !data->npu || g.nar[k].registration == nullptr ||
          g.nar[k].registration->invoke != Eval)
        return;
      static npu::GemmJob j;
      j = npu::GemmJob();                      // FcJob does not set every field (ksplit)
      FcJob(context, n, nullptr, &j);
      KSplitDown(n, true, &j);
      npu::SetPrefetch(&j);
      return;
    }
    if (code != tflite::BuiltinOperator_RESHAPE && code != tflite::BuiltinOperator_TRANSPOSE &&
        !FuseSkipHas(n))
      return;
  }
}

bool FcNpuRunTo(TfLiteContext* context, const TfLiteNode* node, int8_t* out) {
  const OpData* data = static_cast<const OpData*>(node->user_data);
  if (data == nullptr || !data->npu) return false;
  npu::GemmJob j;
  FcJob(context, node, nullptr, &j);
  if (!LayoutFc(context, node, true, &j.c, &j.ldc, &j.c_split, &j.c_split_stride)) return false;
  j.c = out;
  if (!npu::Gemm(j)) return false;
  LayoutDone(node);
  return true;
}

bool FcNpuRunRows(TfLiteContext* context, const TfLiteNode* node, const int8_t* a, int rows,
                  int8_t* out) {
  const OpData* data = static_cast<const OpData*>(node->user_data);
  if (data == nullptr || !data->npu || a == nullptr || out == nullptr || rows < 1) return false;
  npu::GemmJob j;
  FcJob(context, node, a, &j);
  j.M = rows;
  j.c = out;
  j.ldc = j.N;
  j.c_split = 0;
  j.c_split_stride = 0;
  j.a_tensor = -1;                               // not the input tensor: no A reuse
  j.coh_a = true;
  j.coh_c = true;
  return npu::Gemm(j);
}

TfLiteRegistration Register_FULLY_CONNECTED_NPU() {
  return tflite::micro::RegisterOp(Init, Prepare, Eval);
}
