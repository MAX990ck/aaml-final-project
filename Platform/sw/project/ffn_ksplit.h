#ifndef PLATFORM_SW_PROJECT_FFN_KSPLIT_H_
#define PLATFORM_SW_PROJECT_FFN_KSPLIT_H_

#include "npu_final.h"
#include "tensorflow/lite/c/common.h"

// K split of the FFN's second FULLY_CONNECTED (-DFFN_KSPLIT=0 turns it off).
//
// Its input [125, 2048] is twice the A buffer. Split over M, the array idles
// while each half loads, and the 1 MiB of weights is read twice. Split over K
// (npu::GemmKSplit) the loads run beside the compute and the weights are read
// once. Both operands must be dense per K chunk, or their short rows cost
// more than the split saves:
//   - weights: copied once, in Prepare, to tiles of NPU_KS_N x NPU_KS_K
//   - input: the FULLY_CONNECTED before it writes it that way (its C layout,
//     GemmJob::c_split); nobody else may read that tensor
// The zero-point term oa * sum(weights of the row) goes into the bias copy.
//
// Pairs (up, down) are found from the graph, shapes and constants only.

// Finds the pairs and prepares their weights: after the last FC's Prepare and
// the CLS row analysis (a pair of which only row 0 is needed is left alone).
// Job gives a FULLY_CONNECTED's NPU job, or false when it is not on the NPU.
typedef bool (*KSplitJob)(TfLiteContext* context, const TfLiteNode* node, npu::GemmJob* j);
void KSplitBuild(TfLiteContext* context, KSplitJob job);

// `up` of a pair: its output in K chunks (j: the C layout). KSplitUpDone
// tells how it was written in this Invoke (false: row by row, by TFLM).
bool KSplitUp(const TfLiteNode* node, npu::GemmJob* j);
void KSplitUpDone(const TfLiteNode* node, bool chunked);

// `down` of a pair whose input is (next: will be, for the prefetch during
// `up`) in K chunks: j becomes the K split job.
bool KSplitDown(const TfLiteNode* node, bool next, npu::GemmJob* j);
// The NPU failed on it: the input back to rows, for TFLM's kernel.
void KSplitRestore(const TfLiteNode* node, int8_t* a);

// Diagnostics: pairs found; K split layers run.
int ksplit_plans(void);
int ksplit_runs(void);

#endif  // PLATFORM_SW_PROJECT_FFN_KSPLIT_H_
