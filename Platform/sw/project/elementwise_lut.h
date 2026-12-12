#ifndef PLATFORM_SW_PROJECT_ELEMENTWISE_LUT_H_
#define PLATFORM_SW_PROJECT_ELEMENTWISE_LUT_H_

#include "tensorflow/lite/c/common.h"

// int8 binary elementwise ops through a Prepare-time 256 x 256 output table,
// and a fast int8 MEAN over the last axis (elementwise_lut.cc). Bit-exact
// with TFLM's own kernels for every input; other types and shapes run TFLM's
// kernels unchanged.
TfLiteRegistration Register_ADD_LUT();
TfLiteRegistration Register_SUB_LUT();
TfLiteRegistration Register_MUL_LUT();
TfLiteRegistration Register_SQUARED_DIFFERENCE_LUT();
TfLiteRegistration Register_MEAN_FAST();

// For the fused LayerNorm (layer_norm_npu.cc): what Prepare decided for a
// node of these kernels. A binary node (ADD / SUB / MUL /
// SQUARED_DIFFERENCE with its table): out = T[x][y] with (x, y) = (in1, in2),
// or (in2, in1) when swap; lut[((x ^ 0x80) << 8) | (y ^ 0x80)] = T[x][y];
// arith: the same as the NPU's ARITH block (or null); modes npu::EwMode of
// in1 / in2 against the rows x cols output.
struct EwNodeInfo {
  const int8_t* lut;
  const int32_t* arith;
  int arith_mode;
  bool swap;
  int mode1, mode2;
  int rows, cols;
};
// False unless reg is one of these binary kernels and the node has a table
// or an ARITH block (lut is null when Prepare built only the block).
bool EwBinaryNodeInfo(const TfLiteRegistration* reg, const TfLiteNode* node, EwNodeInfo* info);
// That node's output for one pair of input bytes (in1, in2).
int8_t EwNodeApply(const EwNodeInfo& e, int8_t in1, int8_t in2);
// MEAN over the last axis on the fast path: rows x cols input.
bool EwMeanNodeInfo(const TfLiteRegistration* reg, const TfLiteNode* node, int* rows, int* cols);
// That MEAN's output byte for one row sum.
int8_t EwMeanRow(const TfLiteNode* node, int32_t sum);
// The same with the node's parameters taken once (no float compare per row).
struct EwMeanParams {
  bool same;            // input and output quantization equal: sum / C
  int C;
  const int32_t* thr;   // 255 thresholds, or null (the float step)
  float scale, bias;
  int32_t zp;
};
bool EwMeanNodeParams(const TfLiteNode* node, EwMeanParams* p);
int8_t EwMeanApply(const EwMeanParams& p, int32_t sum);

#endif  // PLATFORM_SW_PROJECT_ELEMENTWISE_LUT_H_
