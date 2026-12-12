// SOFTMAX kernel with Prepare-time exp tables (softmax_lut_core.h).
//
// int8 -> int8: bit-exact with tflite::reference_ops::Softmax, the kernel TFLM
// runs by default, so outputs do not change for any input. Every other type
// combination falls back to the same reference calls as micro/kernels/softmax.cc.
//
// On the board the int8 path runs on the NPU (softmax_npu.h): per row chunk,
// STAT mode gives each row's max and sum of acc[max - x], the CPU turns each
// sum into the reference's reciprocal (GetReciprocal: scale, shift), and OUT
// mode produces RDivByPOT(SRDHM(scale, exp0[max - x]), shift) - 128 per
// element: softmax_lut::Run's integer steps, so the bytes are the same. Any
// row outside what the hardware does (shift > 31, ...) or an NPU error runs
// softmax_lut::Run for the whole tensor instead.
// Registered in tflm_ops.cc: resolver->AddSoftmax(Register_SOFTMAX_LUT()).
#include "softmax_lut.h"

#include "graph_fuse.h"
#include "npu_final.h"   // NPU_TRACE
#include "softmax_lut_core.h"
#include "softmax_npu.h"
#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/kernels/internal/reference/softmax.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/softmax.h"
#include "tensorflow/lite/micro/micro_log.h"

namespace {

struct OpData {
  tflite::SoftmaxParams params;   // as TFLM's SoftmaxPrepare computes them
  bool use_lut;                   // int8 in, int8 out
  softmax_lut::Tables* tables;    // persistent, built in Prepare
};

void* Init(TfLiteContext* context, const char* buffer, size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(OpData));
}

TfLiteStatus Prepare(TfLiteContext* context, TfLiteNode* node) {
  static int prep_count = 0;
  NPU_TRACE("PREP SOFTMAX %d\n", prep_count++);
  tflite::MicroContext* micro_context = tflite::GetMicroContext(context);
  TF_LITE_ENSURE_EQ(context, tflite::NumInputs(node), 1);
  TF_LITE_ENSURE_EQ(context, tflite::NumOutputs(node), 1);
  TfLiteTensor* input = micro_context->AllocateTempInputTensor(node, 0);
  TF_LITE_ENSURE(context, input != nullptr);
  TF_LITE_ENSURE(context, tflite::NumDimensions(input) >= 1);
  TfLiteTensor* output = micro_context->AllocateTempOutputTensor(node, 0);
  TF_LITE_ENSURE(context, output != nullptr);

  OpData* data = static_cast<OpData*>(node->user_data);
  auto* params = static_cast<TfLiteSoftmaxParams*>(node->builtin_data);
  TfLiteStatus status =
      tflite::CalculateSoftmaxParams(context, input, output, params, &data->params);

  data->use_lut = status == kTfLiteOk && input->type == kTfLiteInt8 &&
                  output->type == kTfLiteInt8;
  data->tables = nullptr;
  if (data->use_lut) {
    data->tables = static_cast<softmax_lut::Tables*>(
        context->AllocatePersistentBuffer(context, sizeof(softmax_lut::Tables)));
    if (data->tables == nullptr) {
      status = kTfLiteError;
    } else {
      softmax_lut::Build(data->params, data->tables);
      // the NPU reads exp0 / acc from DDR
      if (npu::EwSupported(1)) npu::CacheClean(data->tables, sizeof(softmax_lut::Tables));
    }
  }

  micro_context->DeallocateTempTfLiteTensor(input);
  micro_context->DeallocateTempTfLiteTensor(output);
  return status;
}

TfLiteStatus Eval(TfLiteContext* context, TfLiteNode* node) {
  if (FuseSkip(node)) return kTfLiteOk;          // computed by a fused kernel
  const TfLiteEvalTensor* input = tflite::micro::GetEvalInput(context, node, 0);
  TfLiteEvalTensor* output = tflite::micro::GetEvalOutput(context, node, 0);
  const OpData* data = static_cast<const OpData*>(node->user_data);
  const tflite::RuntimeShape in_shape = tflite::micro::GetTensorShape(input);
  const tflite::RuntimeShape out_shape = tflite::micro::GetTensorShape(output);

  if (data->use_lut) {
    const int trailing = in_shape.DimensionsCount() - 1;
    const int outer = tflite::MatchingFlatSizeSkipDim(in_shape, trailing, out_shape);
    const int depth = tflite::MatchingDim(in_shape, trailing, out_shape, trailing);
    const int8_t* in = tflite::micro::GetTensorData<int8_t>(input);
    int8_t* out = tflite::micro::GetTensorData<int8_t>(output);
    if (!softmax_npu::Run(*data->tables, in, out, outer, depth))
      softmax_lut::Run(*data->tables, in, out, outer, depth);
    return kTfLiteOk;
  }

  // Fallback: what micro/kernels/softmax.cc does.
  const tflite::SoftmaxParams& p = data->params;
  switch (input->type) {
    case kTfLiteFloat32:
      tflite::reference_ops::Softmax(p, in_shape, tflite::micro::GetTensorData<float>(input),
                                     out_shape, tflite::micro::GetTensorData<float>(output));
      return kTfLiteOk;
    case kTfLiteInt8:
      if (output->type == kTfLiteInt16) {
        tflite::reference_ops::Softmax(p, in_shape, tflite::micro::GetTensorData<int8_t>(input),
                                       out_shape, tflite::micro::GetTensorData<int16_t>(output));
        return kTfLiteOk;
      }
      break;
    case kTfLiteInt16:
      tflite::reference_ops::SoftmaxInt16(p, in_shape,
                                          tflite::micro::GetTensorData<int16_t>(input), out_shape,
                                          tflite::micro::GetTensorData<int16_t>(output));
      return kTfLiteOk;
    default:
      break;
  }
  MicroPrintf("SOFTMAX_LUT: type %d -> %d not supported.", input->type, output->type);
  return kTfLiteError;
}

}  // namespace

bool SoftmaxNodeTables(const TfLiteRegistration* reg, const TfLiteNode* node,
                       const softmax_lut::Tables** tables) {
  if (reg == nullptr || reg->invoke != Eval || node->user_data == nullptr) return false;
  const OpData* data = static_cast<const OpData*>(node->user_data);
  if (!data->use_lut || data->tables == nullptr) return false;
  *tables = data->tables;
  return true;
}

TfLiteRegistration Register_SOFTMAX_LUT() {
  return tflite::micro::RegisterOp(Init, Prepare, Eval);
}
