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

// Chains fused so far (diagnostics).
int attn_fused_count(void);
// Of them, run with the SOFTMAX beside the next FULLY_CONNECTED (EW_RUNs in
// the background: z stays in the A buffer, the FC overlaps the softmax).
int attn_tail_count(void);

#endif  // PLATFORM_SW_PROJECT_ATTN_FUSE_H_
