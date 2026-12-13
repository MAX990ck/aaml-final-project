#ifndef PLATFORM_SW_PROJECT_MASK_CONST_H_
#define PLATFORM_SW_PROJECT_MASK_CONST_H_

#include <stdint.h>

#include "tensorflow/lite/c/common.h"

// Constant attention mask (mask_const.cc, -DMASK_CONST=0 turns it off).
// BERT turns attention_mask into the additive mask with
//   RESHAPE -> CAST (float) -> QUANTIZE (int8) -> SUB(c1, q) -> MUL(., c2)
// QUANTIZE clamps to int8, so whatever the int32 input, each element of q is
// one of 256 bytes, and every later element is the same function of the q
// element at its place (the other operands are scalar constants). Prepare
// runs that function, the nodes' own tables (EwNodeApply), on all 256 bytes;
// when it gives one value v for every byte, the chain's output is v in every
// element for every input. This model: v = 127 (the zero point) in all 125.
//
// Then the chain's first node writes v to the output tensor and skips the
// rest; the chain and the nodes feeding only it (RESHAPE, CAST) do not run.
//
// Applies to a QUANTIZE with int8 output followed by ADD / SUB / MUL nodes,
// each with a one-element constant as its other operand and the chain tensor
// read by that node alone; the chain may end where it reaches several readers
// or another node. The nodes skipped are those whose outputs only the chain
// reads (none is a subgraph output); the first of them must be RESHAPE, CAST
// or QUANTIZE (their Evals call MaskConstStart) and the others RESHAPE, CAST,
// QUANTIZE, ADD, SUB or MUL (their Evals call FuseSkip first).

// QUANTIZE's Prepare (a second AllocateTensors): forget the plans.
void MaskConstReset(void);
// Make the plans now when not made (FC's Prepare: the chain is prepared by
// then, and the Eval does not pay for it).
void MaskConstBuild(TfLiteContext* context);
// Tensor t is such a chain's output: every element is *v for any input.
bool MaskConstValue(TfLiteContext* context, int t, int8_t* v);
// Eval of RESHAPE / CAST / QUANTIZE: when the node is the first of a chain,
// writes the value, puts the other nodes in the skip set and returns true.
bool MaskConstStart(TfLiteContext* context, const TfLiteNode* node);

// CAST and QUANTIZE: TFLM's kernels, with FuseSkip and MaskConstStart
// first in the Eval (and MaskConstReset in QUANTIZE's Prepare).
TfLiteRegistration Register_CAST_MASK();
TfLiteRegistration Register_QUANTIZE_MASK();

// Diagnostics: chains found / folded Invokes so far.
int mask_const_plans(void);
int mask_const_count(void);

#endif  // PLATFORM_SW_PROJECT_MASK_CONST_H_
