#ifndef PLATFORM_SW_PROJECT_LAYER_NORM_NPU_H_
#define PLATFORM_SW_PROJECT_LAYER_NORM_NPU_H_

#include <stdint.h>

#include "tensorflow/lite/c/common.h"

// Fused LayerNorm on the NPU (layer_norm_npu.cc). BERT's int8 LayerNorm is
// ten TFLM nodes in a row:
//   m = MEAN(x)  d = SQD(x, m)  v = MEAN(d)  v2 = ADD(v, eps)  r = RSQRT(v2)
//   g = MUL(r, gamma)  p = MUL(x, g)  q = MUL(m, g)  s = SUB(beta, q)
//   y = ADD(p, s)
// The first MEAN's Eval computes y for all ten, each step exactly as its own
// kernel would (same tables, same int8 intermediates), with the intermediates
// kept in the NPU's A buffer; the other nine nodes then return at once.

// When the node before the first MEAN is the residual ADD x = ADD(a, b) and
// x is read only by the LayerNorm, that ADD is fused too: the ADD's Eval runs
// the eleven nodes and x never goes to memory.
//
// Called by every fast MEAN's and every ADD's Eval. Returns 1 when this node
// starts a LayerNorm the fused path applies to and y is computed (the
// following nodes of it are then skipped, graph_fuse.h), 0 when nothing was
// done (run the node as usual), -1 when the Invoke must fail (RSQRT's input
// below its zero point, as the reference fails, or an NPU error after y was
// partly written).
int LayerNormEval(TfLiteContext* context, TfLiteNode* start);

// Called at the end of every ADD node's Prepare: when it is the last node of
// such a LayerNorm (the ten nodes are prepared then), records the fused plan
// (started by its first MEAN, or by the residual ADD before it).
void LayerNormPrepare(TfLiteContext* context, const TfLiteNode* last_add);

// True when this RSQRT node is step 4 of a fused LayerNorm with the row
// parameters on chip: its input is then in range for every input x
// (BuildOnChip), so neither the fused path nor TFLM's RSQRT can fail on
// stale rows (cls_rows.h treats it as row by row).
bool LayerNormRowLocal(const TfLiteNode* rsqrt);

// LayerNorms fused so far (diagnostics).
int layer_norm_fused_count(void);
// Of them, with the row parameters (mean, rsqrt) computed on the NPU.
int layer_norm_onchip_count(void);

// Defined in the patched TFLM elementwise.cc: the int8 RSQRT table of an
// RSQRT node (out = lut[in + 128] for in >= input_offset).
bool RsqrtInt8Table(const TfLiteRegistration* reg, const TfLiteNode* node,
                    const int8_t** lut, int* input_offset);

#endif  // PLATFORM_SW_PROJECT_LAYER_NORM_NPU_H_
