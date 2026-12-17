#ifndef PLATFORM_SW_PROJECT_ATTN_FUSE_H_
#define PLATFORM_SW_PROJECT_ATTN_FUSE_H_

#include "tensorflow/lite/c/common.h"

// Attention score chain as one NPU ARITH job (attn_fuse.cc). BERT scales and
// masks the scores with three int8 nodes in a row:
//   u = MUL(s, c1)   w = ADD(u, mask)   z = ADD(w, c2)     (c1, c2 constants)
// For fixed c1, c2 each z element depends only on (s, mask) element, and the
// three steps compose to the ARITH ADD form of the middle ADD:
//   z = h(H0[T1(s)] + H1[mask]),  T1(s) = MUL(s, c1),  h(v) = T2(g(v)),
// with H0 / H1 / g the middle ADD's own block and T2(w) = ADD(w, c2), both
// non-decreasing. Prepare builds the composed block and checks it against
// the three nodes on all 65536 (s, mask) pairs; only then is it used.

// Called at the end of every ADD node's Prepare: when it is the last node of
// such a chain, records the fused job for the chain's MUL.
void AttnPrepare(TfLiteContext* context, const TfLiteNode* last_add);
// From a FULLY_CONNECTED's Prepare: builds the tail of the chain whose MUL is
// node fc - 4 (its SOFTMAX prepared by then), so the first Eval need not.
void AttnTailPrepare(TfLiteContext* context, const TfLiteNode* fc);

// Called by every MUL's Eval: 1 when this MUL starts a fused chain and z is
// computed (the two ADDs are then skipped), 0 when nothing was done, -1 when
// the Invoke must fail (an NPU error after z, in place over s, was partly
// written).
int AttnEval(TfLiteContext* context, TfLiteNode* mul);

// Called first by every BATCH_MATMUL's Eval: when it is the QK of an
// attention whose chain, SOFTMAX, V projection and AV are all in the NPU
// forms, runs them all on chip (scores, z and the probabilities stay in the A
// buffer; per head: QK to A, the chain / STAT / OUT in the background, AV
// from A) and skips the nodes up to AV. 1 done, 0 not done, -1 failed.
int AttnOnChip(TfLiteContext* context, TfLiteNode* qk);
// Attentions run on chip so far (diagnostics).
int attn_onchip_count(void);

// Constant attention (attn_fuse.cc, -DATTN_CONST=0 turns it off): when the
// chain's z does not depend on the score for any mask byte, every SOFTMAX row
// is the same function of the mask row, so the Q / K side and the chain do
// not change the output, and PV, its TRANSPOSE / RESHAPE and the output
// projection FC have equal rows: one row is computed and broadcast.
// Prepare hook: the end of every FULLY_CONNECTED's Prepare (the output
// projection is the last node of the form; the others are prepared by then).
void AttnConstPrepare(TfLiteContext* context, const TfLiteNode* fc);
// FULLY_CONNECTED's Eval (after FuseSkip): true when this FC is the first
// node of a constant attention's Q / K side; the rest of that side and the
// chain are then in the skip set, and the FC itself is not run.
bool AttnConstStart(TfLiteContext* context, const TfLiteNode* node);
// BATCH_MATMUL's Eval (after FuseSkip): the PV of a constant attention
// whose Q / K side was skipped in this Invoke. 1 done (PV, its TRANSPOSE /
// RESHAPE and the FC after them; those three are skipped), 0 not done (the
// probabilities were written in full: run PV as usual), -1 failed.
int AttnConstPV(TfLiteContext* context, TfLiteNode* bmm);
// The broadcast of the output projection's row may be left to its reader:
// AttnConstClaim(t) in the reader's Prepare (after the attention's; the
// caller checks it is t's only reader) returns true when t is a constant
// attention's output (not CLS-only rows). Then, per Invoke, t is not
// written; AttnConstRow(t) gives its row (N bytes, written by the NPU, not
// in the D-cache) until AttnConstTaken(t) (the reader used it) or
// AttnConstMaterialize() (writes the M rows of t now: a reader that reads
// t itself, such as the unfused ADD).
bool AttnConstClaim(int tensor);
const int8_t* AttnConstRow(int tensor);
void AttnConstTaken(int tensor);
void AttnConstMaterialize(void);
// Constant attentions found in Prepare / run so far (diagnostics).
int attn_const_plans(void);
int attn_const_count(void);

// Chains fused so far (diagnostics).
int attn_fused_count(void);
// Of them, run with the SOFTMAX beside the next FULLY_CONNECTED (EW_RUNs in
// the background: z stays in the A buffer, the FC overlaps the softmax).
int attn_tail_count(void);
#if defined(OP_PROFILE)
void attn_tail_prof_print(unsigned sample);   // TAILPROF lines (OP_PROFILE)
#endif

#endif  // PLATFORM_SW_PROJECT_ATTN_FUSE_H_
