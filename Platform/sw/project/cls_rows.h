#ifndef PLATFORM_SW_PROJECT_CLS_ROWS_H_
#define PLATFORM_SW_PROJECT_CLS_ROWS_H_

#include "tensorflow/lite/c/common.h"

// CLS-only rows (cls_rows.cc, -DCLS_ROWS=0 turns it off). The classifier
// reads one row of the last encoder's output (STRIDED_SLICE of row 0), and
// the nodes before it back to the last attention work row by row, so only
// row 0 of their outputs is ever read. Those kernels compute row 0 alone.
//
// Analysis: a backward pass over the graph marks each tensor with the rows
// its readers need: none, row 0, or all. The seed is a STRIDED_SLICE that
// reads only row 0 of an [1, .., R, C] input. A node passes "row 0" on to
// its inputs only when its row r depends on row r of each input alone:
//   - FULLY_CONNECTED: input 0 (the weights and the bias: all)
//   - ADD, SUB, MUL, SQUARED_DIFFERENCE: inputs with R rows (broadcast ones:
//     all)
//   - MEAN over the last axis only
//   - RSQRT, only inside a fused LayerNorm whose RSQRT input is proven in
//     range for any input (layer_norm_npu.cc LayerNormRowLocal): the rows
//     not computed hold stale bytes, and only that RSQRT check could fail
//     the Invoke on them
// Every other node, a subgraph output and a tensor nobody reads need all
// rows. Tensors read by several nodes take the most any of them needs.
//
// Exactness: a kernel that computes only row 0 of a "row 0" tensor writes
// the same row 0 as before; no node reads its other rows (or only nodes
// whose own outputs' other rows nobody reads, which cannot fail on stale
// bytes: FC, ADD, SUB, MUL, SQD, MEAN never fail; RSQRT see above).

// Forget the analysis (a Prepare that changes its inputs: FC, LayerNorm).
void ClsRowsReset(void);
// Run the analysis now when it is not valid (the last FC's Prepare, so the
// Eval does not pay for it).
void ClsRowsBuild(TfLiteContext* context);
// Only row 0 of tensor `t` is read (runs the analysis first when needed).
bool ClsRow0(TfLiteContext* context, int t);

// Diagnostics: tensors marked "row 0" by the last analysis.
int cls_rows_tensors(void);

#endif  // PLATFORM_SW_PROJECT_CLS_ROWS_H_
