#ifndef PLATFORM_SW_PROJECT_LAYOUT_FUSE_H_
#define PLATFORM_SW_PROJECT_LAYOUT_FUSE_H_

#include <stdint.h>

#include "tensorflow/lite/c/common.h"

// Head transposes folded into the GEMM output (layout_fuse.cc). BERT
// attention has two head reorders, each a RESHAPE and a TRANSPOSE
// (0, 2, 1, 3) of pure data movement:
//   Q / K / V:  F = FC(x) [A][B * D] -> RESHAPE [A][B][D] -> TRANSPOSE T [B][A][D]
//   context:    O = BMM [H][M][N] -> TRANSPOSE [M][H][N] -> RESHAPE R [M][H * N]
//               (each head writes columns of every row: when R's bytes are
//               not clear of the BMM inputs, a scratch buffer in R's layout
//               that R's FC reads instead, LayoutFcInput)
// The GEMM writes its result straight in the final layout (npu::GemmJob
// c_split / per-head C address), and the RESHAPE and TRANSPOSE nodes return
// at once. The bytes of T / R are exactly those of the unfused nodes.

// Prepare hooks: TRANSPOSE's Prepare (the last node of the Q / K / V form)
// and RESHAPE's Prepare (the last node of the context form).
void LayoutPrepareTranspose(TfLiteContext* context, const TfLiteNode* transpose);
void LayoutPrepareReshape(TfLiteContext* context, const TfLiteNode* reshape);

// FC's Eval: when the FC starts the Q / K / V form and it is safe, the C
// layout to use (c, ldc, c_split, c_split_stride for npu::GemmJob).
// reads_input_first: the FC's NPU path loads its whole input before writing.
bool LayoutFc(TfLiteContext* context, const TfLiteNode* fc, bool reads_input_first, int8_t** c,
              int* ldc, int* c_split, int* c_split_stride);

// BATCH_MATMUL's Eval: when it starts the context form and it is safe, the C
// of head h is c + h * head_stride with row stride ldc. lhs / rhs: its inputs
// (bytes) that the output must not overlap.
bool LayoutBmm(TfLiteContext* context, const TfLiteNode* bmm, const void* lhs, uint32_t lhs_bytes,
               const void* rhs, uint32_t rhs_bytes, int8_t** c, int* ldc, int* head_stride);

// The FC's final layout tensor (bytes) when it starts a Q / K / V form.
bool LayoutFcTarget(TfLiteContext* context, const TfLiteNode* fc, const void** p, uint32_t* n);

// After the GEMM wrote the final layout: skip the two data-movement nodes.
void LayoutDone(const TfLiteNode* gemm);

// Context form with R over the BMM inputs (BERT: R over the probabilities):
// the heads write a scratch buffer in R's layout, and R's only reader (the
// FULLY_CONNECTED right after the RESHAPE) reads that instead. At the FC's
// Eval: the buffer to read in place of its input (once; null if none).
// LayoutFcInputToTensor copies it into the input tensor (CPU fallback).
const int8_t* LayoutFcInput(TfLiteContext* context, const TfLiteNode* fc);
bool LayoutFcInputToTensor(TfLiteContext* context, const TfLiteNode* fc, const int8_t* p);

// Forms fused so far (diagnostics).
int layout_fused_count(void);

#endif  // PLATFORM_SW_PROJECT_LAYOUT_FUSE_H_
