#ifndef PLATFORM_SW_PROJECT_FC_NPU_H_
#define PLATFORM_SW_PROJECT_FC_NPU_H_

#include "tensorflow/lite/c/common.h"

// FULLY_CONNECTED on the final project NPU: int8 x int8 -> int8 runs on the
// NPU (bit-exact with reference_integer_ops::FullyConnected), every other
// type or shape uses TFLM's own kernel (fc_npu.cc).
TfLiteRegistration Register_FULLY_CONNECTED_NPU();

// True when this FULLY_CONNECTED node (after Prepare) runs on the NPU and
// reads its whole input into the A buffer (one LOAD_A, M <= 1023 and
// M * ceil(K / 16) <= A words) before it writes any output byte: then its
// output may overlap its input (data_move_npu.cc's RESHAPE alias).
bool FcNpuReadsInputFirst(TfLiteContext* context, const TfLiteNode* node);

// The node's NPU path with its folded output layout (layout_fuse.h, a Q / K
// / V form) but the final tensor at `out` instead (attention on chip: V in
// a buffer of its own); its RESHAPE / TRANSPOSE are skipped. False: not
// done (not the NPU form, or an NPU error).
bool FcNpuRunTo(TfLiteContext* context, const TfLiteNode* node, int8_t* out);

// The node's NPU path for `rows` rows of input `a` (rows x K bytes, dense,
// written by the CPU or the NPU) into `out` (rows x N bytes, dense), no
// output layout (attn_fuse.cc: the constant attention's one row). False:
// not done (not the NPU form, or an NPU error).
bool FcNpuRunRows(TfLiteContext* context, const TfLiteNode* node, const int8_t* a, int rows,
                  int8_t* out);

// Looks past `node` (over RESHAPE / TRANSPOSE nodes and nodes in the skip
// set) for the next node to run; when it is a FULLY_CONNECTED on the NPU,
// sets it as the GEMM to prefetch (npu::SetPrefetch: its first B tile is
// loaded while the current op's last step runs), else clears it.
void FcPrefetchNext(TfLiteContext* context, const TfLiteNode* node);

#endif  // PLATFORM_SW_PROJECT_FC_NPU_H_
