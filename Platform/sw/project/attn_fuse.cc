// Attention score chain MUL -> ADD -> ADD as one ARITH job (attn_fuse.h).
//
// Applies when, checked in the Prepare of the last ADD:
//   - nodes j, j + 1, j + 2 are MUL, ADD, ADD (this project's kernels);
//     MUL has one scalar constant input c1 and the other s; the first ADD
//     reads u and an operand m (the mask); the second reads w and a scalar
//     constant c2
//   - u and w are read by nothing else and are not subgraph outputs
//   - s and u have the same shape (u is full in the first ADD), and the first
//     ADD has an ARITH ADD block
//   - T2 is non-decreasing, the composed values fit the NPU's adder, and the
//     composed block gives the three nodes' z on all 65536 (s, m) pairs
// At Eval, z's bytes must not overlap s's or m's (or z == s exactly: each row
// chunk is loaded before its output is written); else the nodes run as usual.
#include "attn_fuse.h"

#include <malloc.h>
#include <stdio.h>
#include <string.h>

#include "cls_rows.h"
#include "elementwise_lut.h"
#include "fc_npu.h"
#include "graph_fuse.h"
#include "layout_fuse.h"
#include "mask_const.h"
#include "npu_final.h"
#if defined(OP_PROFILE)
#include "perf.h"
#endif
#include "softmax_lut.h"
#include "softmax_lut_core.h"
#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/micro/micro_context.h"

namespace {

struct Chain {
  const TfLiteNode* mul;        // key
  const TfLiteNode* add1;
  const TfLiteNode* add2;
  int ts, tm, tz;               // s, the mask, z
  int x_mode, y_mode;           // NPU operand modes (X = s side or the mask)
  bool s_is_x;                  // the composed block's X operand is s
  int R, C;
  int32_t* blk;                 // composed ARITH ADD block (768 words)
  // the tail (BuildTail): z goes straight on to the SOFTMAX (node j + 3) on
  // the NPU, in the background beside the FULLY_CONNECTED (node j + 4) that
  // does not depend on it
  int tail_state;                // 0 not looked at (the next nodes are prepared
                                // after this chain: BuildTail at the first Eval), 1 / 2
  bool tail;
  const TfLiteNode* smx;
  const TfLiteNode* fc;
  const TfLiteRegistration* fc_reg;
  const softmax_lut::Tables* st;
  int tp;                       // the softmax output (probabilities)
  int fc_in, fc_out;
  // on chip (AttnOnChip, from the QK BATCH_MATMUL before the MUL): 0 not
  // looked at, 1 / 2
  int oc_state;
  TfLiteNode* qk;
  TfLiteNode* av;
};

constexpr int kMaxChains = 16;
Chain g_chain[kMaxChains];
int g_nchain = 0;
int g_fused = 0;
int g_tails = 0;
#if defined(OP_PROFILE)
// per tail of one Invoke (OP_PROFILE): the FC's cycles, the tail steps done
// when the FC returns (of 3 per chunk), the cycles after it, Pump calls and
// the EW_RUNs issued inside them
struct TailProf {
  uint32_t pre, fc, after, steps_at_fc, steps, pumps, ew_in_pump;
};
TailProf g_tprof[4];
int g_ntprof = 0;
bool g_in_pump = false;
uint32_t g_ew_issued = 0;
#endif

int8_t Apply(const EwNodeInfo& e, const TfLiteNode* n, int t_first, int8_t first, int8_t other) {
  return n->inputs->data[0] == t_first ? EwNodeApply(e, first, other) : EwNodeApply(e, other, first);
}

bool Build(TfLiteContext* context, const GraphView& g, int j, Chain* c) {
  const TfLiteNode* n0 = &g.nar[j].node;
  const TfLiteNode* n1 = &g.nar[j + 1].node;
  const TfLiteNode* n2 = &g.nar[j + 2].node;
  if (NodeCode(g, j) != tflite::BuiltinOperator_MUL || NodeCode(g, j + 1) != tflite::BuiltinOperator_ADD ||
      NodeCode(g, j + 2) != tflite::BuiltinOperator_ADD)
    return false;
  EwNodeInfo e0, e1, e2;
  if (!EwBinaryNodeInfo(g.nar[j].registration, n0, &e0) ||
      !EwBinaryNodeInfo(g.nar[j + 1].registration, n1, &e1) ||
      !EwBinaryNodeInfo(g.nar[j + 2].registration, n2, &e2))
    return false;
  if (n0->inputs == nullptr || n0->inputs->size != 2) return false;
  // MUL(s, c1): which input is the scalar constant
  int tc1 = -1, ts = -1;
  for (int k = 0; k < 2; ++k) {
    const int t = n0->inputs->data[k];
    const int md = k == 0 ? e0.mode1 : e0.mode2;
    if (IsConstTensor(g, t) && md == npu::kEwScalar && tc1 < 0) tc1 = t;
    else ts = t;
  }
  if (tc1 < 0 || ts < 0) return false;
  const int tu = NodeOut(n0);
  const int tm = OtherInput(n1, tu);
  const int tw = NodeOut(n1);
  const int tc2 = OtherInput(n2, tw);
  const int tz = NodeOut(n2);
  if (tu < 0 || tm < 0 || tw < 0 || tc2 < 0 || tz < 0 || tm == tu || tc2 == tw) return false;
  if (!IsConstTensor(g, tc2) ||
      (n2->inputs->data[0] == tc2 ? e2.mode1 : e2.mode2) != npu::kEwScalar)
    return false;
  if (!OnlyReadBy(g, tu, j + 1, j + 1) || !OnlyReadBy(g, tw, j + 2, j + 2)) return false;
  // shapes: u full in the first ADD, s the same as u, z the same as w
  const int u_mode = n1->inputs->data[0] == tu ? e1.mode1 : e1.mode2;
  const int m_mode = n1->inputs->data[0] == tu ? e1.mode2 : e1.mode1;
  const int s_mode = n0->inputs->data[0] == ts ? e0.mode1 : e0.mode2;
  if (u_mode != npu::kEwFull || s_mode != npu::kEwFull || e0.rows != e1.rows ||
      e0.cols != e1.cols || e2.rows != e1.rows || e2.cols != e1.cols ||
      (n2->inputs->data[0] == tw ? e2.mode1 : e2.mode2) != npu::kEwFull)
    return false;
  if (e1.arith == nullptr || e1.arith_mode != NPU_EWM_AADD) return false;

  tflite::MicroContext* mc = tflite::GetMicroContext(context);
  const int8_t c1 = static_cast<const int8_t*>(mc->GetEvalTensor(tc1)->data.data)[0];
  const int8_t c2 = static_cast<const int8_t*>(mc->GetEvalTensor(tc2)->data.data)[0];
  int8_t t1[256], t2[256];
  for (int v = -128; v < 128; ++v) {
    t1[v + 128] = Apply(e0, n0, ts, (int8_t)v, c1);
    t2[v + 128] = Apply(e2, n2, tw, (int8_t)v, c2);
  }
  for (int v = 1; v < 256; ++v)
    if (t2[v] < t2[v - 1]) return false;          // T2 must be non-decreasing

  // the first ADD's X operand: u (then X of the composed block is s) or m
  const bool u_is_in1 = n1->inputs->data[0] == tu;
  const bool u_is_x = e1.swap ? !u_is_in1 : u_is_in1;
  const int32_t* h0 = e1.arith;
  const int32_t* h1 = e1.arith + 256;
  const int32_t* tt = e1.arith + 512;
  int32_t* blk = static_cast<int32_t*>(memalign(32, 768 * sizeof(int32_t)));
  if (blk == nullptr) return false;
  int64_t lo0 = INT32_MAX, hi0 = INT32_MIN, lo1 = INT32_MAX, hi1 = INT32_MIN;
  for (int i = 0; i < 256; ++i) {
    // composed H for the s side: H[T1(s)]
    const int32_t a = u_is_x ? h0[t1[i] + 128] : h0[i];
    const int32_t b = u_is_x ? h1[i] : h1[t1[i] + 128];
    blk[i] = a;
    blk[256 + i] = b;
    lo0 = a < lo0 ? a : lo0;
    hi0 = a > hi0 ? a : hi0;
    lo1 = b < lo1 ? b : lo1;
    hi1 = b > hi1 ? b : hi1;
  }
  const int64_t vlo = lo0 + lo1, vhi = hi0 + hi1;
  if (vlo <= -(1 << 29) || vhi >= (1 << 29)) { free(blk); return false; }
  // h(v) = T2(g(v)), g(v) = count of tt <= v - 128
  auto h = [&](int64_t v) -> int {
    int lo = 0, n = 255;
    while (n > 0) {
      const int half = n >> 1;
      if (tt[lo + half] <= v) { lo += half + 1; n -= half + 1; }
      else n = half;
    }
    return t2[lo];                                // index g + 128 = lo
  };
  int64_t a = vlo;
  for (int k = 0; k < 255; ++k) {
    int64_t l = a, hh = vhi + 1;
    while (l < hh) {
      const int64_t m = l + (hh - l) / 2;
      if (h(m) >= k - 127) hh = m;
      else l = m + 1;
    }
    blk[512 + k] = l > vhi ? INT32_MAX : (int32_t)l;
    a = l;
  }
  blk[767] = 0;
  // check: every (s, m) pair against the three nodes
  for (int s = -128; s < 128; ++s) {
    const int8_t u = t1[s + 128];
    for (int m = -128; m < 128; ++m) {
      const int8_t w = Apply(e1, n1, tu, u, (int8_t)m);
      const int8_t want = t2[w + 128];
      const int8_t got = u_is_x ? EwNodeApply(EwNodeInfo{nullptr, blk, NPU_EWM_AADD, false,
                                                          0, 0, 0, 0}, (int8_t)s, (int8_t)m)
                                : EwNodeApply(EwNodeInfo{nullptr, blk, NPU_EWM_AADD, false,
                                                          0, 0, 0, 0}, (int8_t)m, (int8_t)s);
      if (got != want) { free(blk); return false; }
    }
  }
  if (npu::EwSupported(1)) npu::CacheClean(blk, 768 * sizeof(int32_t));
  c->mul = n0;
  c->add1 = n1;
  c->add2 = n2;
  c->ts = ts;
  c->tm = tm;
  c->tz = tz;
  c->s_is_x = u_is_x;
  c->x_mode = u_is_x ? npu::kEwFull : m_mode;
  c->y_mode = u_is_x ? m_mode : npu::kEwFull;
  c->R = e1.rows;
  c->C = e1.cols;
  c->blk = blk;
  return true;
}

// SOFTMAX on z next (its NPU tables, the hardware reciprocal for every row,
// z read by it alone), then a FULLY_CONNECTED that reads neither z nor the
// probabilities: the tail runs the softmax beside that FC
void BuildTail(TfLiteContext* context, const GraphView& g, int j, Chain* c) {
  c->tail = false;
  if (NodeCode(g, j + 3) != tflite::BuiltinOperator_SOFTMAX ||
      NodeCode(g, j + 4) != tflite::BuiltinOperator_FULLY_CONNECTED)
    return;
  const TfLiteNode* smx = &g.nar[j + 3].node;
  const TfLiteNode* fc = &g.nar[j + 4].node;
  if (smx->inputs == nullptr || smx->inputs->size != 1 || smx->inputs->data[0] != c->tz) return;
  if (!OnlyReadBy(g, c->tz, j + 3, j + 3)) return;
  const softmax_lut::Tables* st = nullptr;
  if (!SoftmaxNodeTables(g.nar[j + 3].registration, smx, &st) || st->kvalid < 0) return;
  int32_t amax = 0;
  for (int k = 0; k <= st->kvalid; ++k) amax = st->acc[k] > amax ? st->acc[k] : amax;
  // the hardware reciprocal: every row sum within 1 .. 2^28 - 1 (softmax_npu.h)
  if (!(st->acc[0] > 0 && (int64_t)c->C * amax < (int64_t(1) << 28))) return;
  const int tp = NodeOut(smx);
  if (tp < 0 || fc->inputs == nullptr || fc->inputs->size < 1) return;
  for (int k = 0; k < fc->inputs->size; ++k)
    if (fc->inputs->data[k] == c->tz || fc->inputs->data[k] == tp) return;
  const tflite::MicroContext* mc = tflite::GetMicroContext(context);
  (void)mc;
  c->smx = smx;
  c->fc = fc;
  c->fc_reg = g.nar[j + 4].registration;
  c->st = st;
  c->tp = tp;
  c->fc_in = fc->inputs->data[0];
  c->fc_out = NodeOut(fc);
  c->tail = c->fc_out >= 0 && c->fc_reg != nullptr && c->fc_reg->invoke != nullptr;
}

size_t ModeBytes(int mode, int R, int C) {
  return mode == npu::kEwFull ? (size_t)R * C : mode == npu::kEwRow ? R : mode == npu::kEwCol ? C : 1;
}

bool Overlap(const int8_t* a, size_t na, const int8_t* b, size_t nb) {
  return a < b + nb && b < a + na;
}

uint32_t StepOf(int mode, int cb) {
  return mode == npu::kEwFull ? NPU_EW_CSTEP | (uint32_t)cb
                              : mode == npu::kEwRow ? 1u : mode == npu::kEwCol ? NPU_EW_CSTEP : 0u;
}

// ---- the tail: z = chain(s) and softmax(z) per row chunk in the A buffer
// above the FC's A words (z never goes to memory), as EW_RUNs in the
// background (one at a time), while the FC runs. The FC's RUNs compute in
// the background too (npu::g_pump set: NPU_RUN_BG), and GemmBatch calls
// Pump after each: Pump issues the tail's next EW_RUN whenever the EW core
// is free and its next chunk load whenever the loader is, until the FC's
// compute is over (STATUS bit 3). Chunk loads: async, NPU_A_BESIDE (A words
// >= kEwBase, the FC reads below), R bank 1 (the FC's row terms are bank 0).
constexpr int kEwBase = 4096;                   // first A word of the tail
int32_t g_tstats[2 * 1024] __attribute__((aligned(32)));   // STAT records (unread)

struct Tail {
  const Chain* c;
  const int8_t* s;
  const int8_t* m;
  int8_t* p;                    // the probabilities
  int cb, rc, nch, mb, xb[2];   // A words: mask at mb, chunk k at xb[k % 2]
  int ch, step;                 // the next EW_RUN: chunk ch, step 0 chain, 1 STAT, 2 OUT
  int want;                     // a chunk to load (its buffer is free), or -1
  int pend;                     // the chunk of the tail's last async load, or -1
  uint32_t pend_seq;            // npu::g_async_seq when it was issued
  bool noload;                  // no loads yet (before the FC's LOAD_A)
  bool done;
  uint32_t err;
} g_tail;

uint32_t TailLoad(int k, uint32_t flags) {
  const Tail& t = g_tail;
  const int r0 = k * t.rc, rt = t.c->R - r0 < t.rc ? t.c->R - r0 : t.rc;
  return npu::LoadA(t.s + r0 * t.c->C, rt, t.c->C, 0, t.xb[k % 2], flags | NPU_A_RBANK(1));
}

// chunk k's rows are in the A buffer (st: a STATUS just read)
bool ChunkIn(const Tail& t, int k, uint32_t st) {
  if (t.want == k) return false;                // not issued yet
  if (t.pend != k) return true;                 // loaded before (or chunk 0, at the start)
  // the tail's async load is over when no async load runs, or when
  // GemmBatch has issued one since (the loader takes one at a time)
  return !(st & 1u) || npu::g_async_seq != t.pend_seq;
}

// one pass: the next EW_RUN, then a wanted load (st: STATUS)
void TailTry(uint32_t st) {
  Tail& t = g_tail;
  const Chain& c = *t.c;
  if (!(st & 4u) && !t.done) {                  // the EW core is free
    const int r0 = t.ch * t.rc, rt = c.R - r0 < t.rc ? c.R - r0 : t.rc;
    const int xb = t.xb[t.ch % 2];
    const uint32_t bg = NPU_EW_BG | NPU_EW_BESIDE;
    bool go = true;
    if (t.step == 0) {
      go = ChunkIn(t, t.ch, st);
      if (go) {
        // chunk ch + 1 goes to chunk ch - 1's buffer: its OUT is over (the
        // EW core is free)
        if (t.ch + 1 < t.nch) t.want = t.ch + 1;
        const int mm = c.s_is_x ? c.y_mode : c.x_mode;
        const uint32_t sstep = StepOf(npu::kEwFull, t.cb), mstep = StepOf(mm, t.cb);
        t.err |= c.s_is_x
            ? npu::EwRunToA(NPU_EWM_AADD, rt, c.C, xb, sstep, t.mb, mstep, xb, t.cb, bg | NPU_EW_TSET(0))
            : npu::EwRunToA(NPU_EWM_AADD, rt, c.C, t.mb, mstep, xb, sstep, xb, t.cb, bg | NPU_EW_TSET(0));
      }
    } else if (t.step == 1) {
      t.err |= npu::EwRun(NPU_EWM_STAT, rt, c.C, xb, NPU_EW_CSTEP | (uint32_t)t.cb, 0, 0u, g_tstats,
                          0, bg | NPU_EW_TSET(1));
    } else {
      t.err |= npu::EwRun(NPU_EWM_OUT, rt, c.C, xb, NPU_EW_CSTEP | (uint32_t)t.cb, 0, NPU_EW_YPRM,
                          t.p + r0 * c.C, 0, bg | NPU_EW_TSET(1));
    }
#if defined(OP_PROFILE)
    if (go && g_in_pump) ++g_ew_issued;
#endif
    if (go && ++t.step == 3) {
      t.step = 0;
      if (++t.ch == t.nch) t.done = true;
    }
  }
  if (t.want >= 0 && !t.noload && !(st & 1u)) {  // the loader is free
    t.err |= TailLoad(t.want, NPU_A_ASYNC | NPU_A_BESIDE);
    t.pend = t.want;
    t.pend_seq = npu::g_async_seq;
    t.want = -1;
  }
}

// GemmBatch's g_pump: passes while the FC's RUN computes in the background
void Pump(void) {
  Tail& t = g_tail;
  t.noload = false;
#if defined(OP_PROFILE)
  if (g_ntprof < 4) ++g_tprof[g_ntprof].pumps;
  g_in_pump = true;
  struct Out { ~Out() { g_in_pump = false; } } out;
#endif
  for (;;) {
    if (t.done && t.want < 0) return;
    const uint32_t st = npu::Status();
    TailTry(st);
    if (!(st & 8u)) return;
  }
}

// GemmBatch's g_pump_wait: before a command that needs the loader (the FC's
// LOAD_Q / next LOAD_B), EW_RUNs while the loader is busy, but no load of
// the tail's own (the FC's goes first)
void PumpWait(void) {
  Tail& t = g_tail;
  const bool nl = t.noload;
  t.noload = true;
  for (;;) {
    const uint32_t st = npu::Status();
    if (!(st & 1u)) break;
    TailTry(st);
  }
  t.noload = nl;
}

bool Clear(const void* a, size_t na, const void* b, size_t nb) {
  const char* pa = static_cast<const char*>(a);
  const char* pb = static_cast<const char*>(b);
  return !(na && nb && pa < pb + nb && pb < pa + na);
}

// 1: z, the probabilities and the FC are done (the ADDs, the SOFTMAX and the
// FC skipped); 0: not done (the usual path); -1: the Invoke fails
int RunTail(TfLiteContext* context, const Chain& c, const int8_t* s, const int8_t* m) {
#if defined(OP_PROFILE)
  const uint64_t tpe = perf_get_mcycle64();
#endif
  tflite::MicroContext* mc = tflite::GetMicroContext(context);
  const int mm = c.s_is_x ? c.y_mode : c.x_mode;
  if (mm != npu::kEwCol && mm != npu::kEwScalar) return 0;
  int8_t* p = static_cast<int8_t*>(mc->GetEvalTensor(c.tp)->data.data);
  const size_t ns = (size_t)c.R * c.C;
  // the FC: its A words below kEwBase, its outputs clear of what the tail reads
  const TfLiteEvalTensor* fin = mc->GetEvalTensor(c.fc_in);
  const TfLiteEvalTensor* fw = mc->GetEvalTensor(c.fc->inputs->data[1]);
  const TfLiteEvalTensor* fo = mc->GetEvalTensor(c.fc_out);
  if (fin == nullptr || fw == nullptr || fo == nullptr || fw->dims->size != 2) return 0;
  const int K = fw->dims->data[1];
  int nin = 1, nout = 1;
  for (int k = 0; k < fin->dims->size; ++k) nin *= fin->dims->data[k];
  for (int k = 0; k < fo->dims->size; ++k) nout *= fo->dims->data[k];
  const int M = K > 0 ? nin / K : 0;
  if (M < 1 || M * ((K + 15) / 16) > kEwBase) return 0;
  const size_t mbytes = ModeBytes(mm, c.R, c.C);
  // the probabilities may sit over s at or below it (chunk c's output only
  // reaches s rows already loaded); the FC's outputs clear of all three
  if (!Clear(fo->data.data, (size_t)nout, s, ns) || !Clear(fo->data.data, (size_t)nout, m, mbytes) ||
      !Clear(fo->data.data, (size_t)nout, p, ns) || (!Clear(p, ns, s, ns) && p > s) ||
      !Clear(p, ns, m, mbytes))
    return 0;
  const void* tgt = nullptr;
  uint32_t ntgt = 0;
  if (LayoutFcTarget(context, c.fc, &tgt, &ntgt) &&
      (!Clear(tgt, ntgt, s, ns) || !Clear(tgt, ntgt, m, mbytes) || !Clear(tgt, ntgt, p, ns)))
    return 0;

  Tail& t = g_tail;
  memset(&t, 0, sizeof(t));
  t.c = &c;
  t.s = s;
  t.m = m;
  t.p = p;
  t.cb = (c.C + 15) / 16;
  t.mb = kEwBase;
  int rmax = (NPU_A_WORDS - kEwBase - t.cb) / (2 * t.cb);
  if (rmax > NPU_MAX_M) rmax = NPU_MAX_M;
  if (rmax < 1) return 0;
  t.nch = (c.R + rmax - 1) / rmax;
  t.rc = (c.R + t.nch - 1) / t.nch;
  t.xb[0] = kEwBase + t.cb;
  t.xb[1] = t.xb[0] + t.rc * t.cb;
  t.want = -1;
  t.pend = -1;
  // operands, tables (the chain's block in set 0, softmax's exp0 / acc in
  // set 1), the mask and the first chunk
  npu::CacheClean(s, (uint32_t)ns);
  npu::CacheClean(m, (uint32_t)mbytes);
  npu::CacheFlush(p, (uint32_t)ns);
  npu::CacheFlush(g_tstats, sizeof(g_tstats));
  uint32_t r = npu::LoadTable(c.blk, 3, 1024, NPU_A_TSET(0));
  r |= npu::LoadTable(c.st, 2, 1024, NPU_A_TSET(1));
  r |= mm == npu::kEwCol ? npu::LoadA(m, 1, c.C, 0, t.mb) : npu::LoadA(m, 1, 1, 0, t.mb);
  r |= TailLoad(0, 0);
  if (r != 0) return 0;
  // the ADDs and the SOFTMAX return at once; the FC runs now, the tail beside
  // it (the first chain step now, its loads once the FC's LOAD_A is in)
  const TfLiteNode* skip[3] = {c.add1, c.add2, c.smx};
  FuseSkipSet(skip, 3);
  t.noload = true;
  TailTry(npu::Status());
  npu::g_pump = Pump;
  npu::g_pump_wait = PumpWait;
#if defined(OP_PROFILE)
  if (g_ntprof < 4) memset(&g_tprof[g_ntprof], 0, sizeof(TailProf));
  g_ew_issued = 0;
  const uint64_t tp0 = perf_get_mcycle64();
#endif
  const TfLiteStatus fs = c.fc_reg->invoke(context, const_cast<TfLiteNode*>(c.fc));
  npu::g_pump = nullptr;
  npu::g_pump_wait = nullptr;
  t.noload = false;
#if defined(OP_PROFILE)
  const uint64_t tp1 = perf_get_mcycle64();
  const uint32_t steps_fc = (uint32_t)(t.ch * 3 + t.step);
#endif
  while (!t.done || t.want >= 0) TailTry(npu::Status());
  const uint32_t e = npu::Sync();
#if defined(OP_PROFILE)
  if (g_ntprof < 4) {
    TailProf& q = g_tprof[g_ntprof++];
    q.pre = (uint32_t)(tp0 - tpe);
    q.fc = (uint32_t)(tp1 - tp0);
    q.after = (uint32_t)(perf_get_mcycle64() - tp1);
    q.steps_at_fc = steps_fc;
    q.steps = (uint32_t)(t.nch * 3);
    q.ew_in_pump = g_ew_issued;
  }
#endif
  FuseSkipAdd(&c.fc, 1);
  ++g_tails;
  if (fs != kTfLiteOk || e != 0 || t.err != 0) return -1;
  return 1;
}

}  // namespace

void AttnTailPrepare(TfLiteContext* context, const TfLiteNode* fc) {
  if (g_nchain == 0) return;
  GraphView g;
  if (!GetGraphView(context, &g)) return;
  const int f = NodeIndex(g, fc);
  if (f < 4) return;
  for (int k = 0; k < g_nchain; ++k) {
    Chain* c = &g_chain[k];
    if (NodeIndex(g, c->mul) != f - 4) continue;   // the tail's FC is node j + 4
    BuildTail(context, g, f - 4, c);               // its SOFTMAX (j + 3) is prepared by now
    c->tail_state = c->tail ? 1 : 2;
  }
}

void AttnPrepare(TfLiteContext* context, const TfLiteNode* last_add) {
  if (!npu::EwSupported(1)) return;
  GraphView g;
  if (!GetGraphView(context, &g)) return;
  const int i = NodeIndex(g, last_add);
  if (i < 2) return;
  Chain c;
  memset(&c, 0, sizeof(c));
  if (!Build(context, g, i - 2, &c)) return;
  for (int k = 0; k < g_nchain; ++k)
    if (g_chain[k].mul == c.mul) {                // a second AllocateTensors
      free(g_chain[k].blk);
      g_chain[k] = c;
      return;
    }
  if (g_nchain < kMaxChains) g_chain[g_nchain++] = c;
  else free(c.blk);
}

int AttnEval(TfLiteContext* context, TfLiteNode* mul) {
  Chain* c = nullptr;
  for (int k = 0; k < g_nchain; ++k)
    if (g_chain[k].mul == mul) c = &g_chain[k];
  if (c == nullptr) return 0;
  tflite::MicroContext* mc = tflite::GetMicroContext(context);
  const int8_t* s = static_cast<const int8_t*>(mc->GetEvalTensor(c->ts)->data.data);
  const int8_t* m = static_cast<const int8_t*>(mc->GetEvalTensor(c->tm)->data.data);
  if (c->tail_state == 0) {                     // not built in the FC's Prepare (AttnTailPrepare)
    GraphView g;
    const int j = GetGraphView(context, &g) ? NodeIndex(g, mul) : -1;
    if (j >= 0) BuildTail(context, g, j, c);
    c->tail_state = c->tail ? 1 : 2;
  }
  if (c->tail) {
    NPU_TRACE_CALL("ATTN", 1);
    const int r = RunTail(context, *c, s, m);
    NPU_TRACE_CALL("ATTN", 0);
    if (r != 0) {
      if (r > 0) ++g_fused;
      return r;
    }
  }
  int8_t* z = static_cast<int8_t*>(mc->GetEvalTensor(c->tz)->data.data);
  const size_t nz = (size_t)c->R * c->C;
  const int m_mode = c->s_is_x ? c->y_mode : c->x_mode;
  if ((z != s && Overlap(z, nz, s, nz)) || Overlap(z, nz, m, ModeBytes(m_mode, c->R, c->C)))
    return 0;
  npu::EwJob j;
  j.table = nullptr;
  j.arith = c->blk;
  j.arith_mode = NPU_EWM_AADD;
  j.x = c->s_is_x ? s : m;
  j.x_mode = c->x_mode;
  j.y = c->s_is_x ? m : s;
  j.y_mode = c->y_mode;
  j.out = z;
  j.R = c->R;
  j.C = c->C;
  if (!npu::Ew(j)) return z == s ? -1 : 0;     // in place: s may be partly overwritten
  const TfLiteNode* skip[2] = {c->add1, c->add2};
  FuseSkipSet(skip, 2);
  ++g_fused;
  return 1;
}

// ---------------- attention on chip ----------------
//
// From the QK BATCH_MATMUL (node j - 1 of the chain's MUL j): nodes j .. j + 3
// the chain and SOFTMAX (BuildTail's form), j + 4 the V projection with its
// RESHAPE / TRANSPOSE folded (j + 5, j + 6: layout_fuse), j + 7 AV (lhs the
// probabilities, rhs V's final tensor). The V projection runs first (the A
// buffer is then free); then per head h, in A words:
//   Q_h at kQa[h % 2] (QK's LOAD_A, R bank 1), its scores at kSa[h % 2]
//   (QK: RUN to A), the chain / STAT / OUT on them in place (EW_RUNs in the
//   background; OUT makes AV's row terms, R bank 0), AV_h with A at kSa
// QK of h + 1 and AV of h - 1 run while the EW core works on h. s, z and the
// probabilities never go to memory.
namespace tflite {
bool BatchMatMulNpuJob(TfLiteContext* context, TfLiteNode* node, npu::GemmJob* j, int* heads);
}

namespace {

constexpr int kQa[2] = {0, 512};
constexpr int kSa[2] = {1024, 2048};
constexpr int kMaskW = 3072;
int g_onchip = 0;
// V of the attention on chip (its final layout [heads][M][D]): its tensor's
// bytes may lie over Q / K, which the heads still read after V is made
constexpr uint32_t kVBytes = 64 * 1024;
int8_t g_vbuf[kVBytes] __attribute__((aligned(64)));

bool Apart(const void* a, size_t na, const void* b, size_t nb) { return Clear(a, na, b, nb); }

uint32_t SetGemmQuant(const npu::GemmJob& j) {
  const bool zp = j.oa != 0 || j.ob != 0;
  const uint32_t act = ((uint32_t)(j.act_max & 0xff) << 16) | ((uint32_t)(j.act_min & 0xff) << 8) |
                       (uint32_t)(j.out_zp & 0xff);
  uint32_t r = NPU_CMD(NPU_SET_QUANT, act, NPU_Q_UNIFORM | (zp ? NPU_Q_ZP : 0u));
  r |= NPU_CMD(NPU_SET_MULT, (uint32_t)j.mult, (uint32_t)j.shift);
  return r;
}

uint32_t SetGemmZp(const npu::GemmJob& j) {
  uint32_t r = NPU_CMD(NPU_SET_ZP, (uint32_t)j.oa, (uint32_t)j.ob);
  r |= NPU_CMD(NPU_SET_KCONST, (uint32_t)(j.K * j.oa * j.ob), 0u);
  return r;
}

// the graph form, once per chain (at its first QK)
bool OnChipForm(TfLiteContext* context, const GraphView& g, int j, Chain* c) {
  if (!c->tail || j < 1 || j + 7 >= g.nops) return false;
  if (NodeCode(g, j - 1) != tflite::BuiltinOperator_BATCH_MATMUL ||
      NodeCode(g, j + 5) != tflite::BuiltinOperator_RESHAPE ||
      NodeCode(g, j + 6) != tflite::BuiltinOperator_TRANSPOSE ||
      NodeCode(g, j + 7) != tflite::BuiltinOperator_BATCH_MATMUL)
    return false;
  TfLiteNode* qk = const_cast<TfLiteNode*>(&g.nar[j - 1].node);
  TfLiteNode* av = const_cast<TfLiteNode*>(&g.nar[j + 7].node);
  const int tvt = NodeOut(&g.nar[j + 6].node);
  if (NodeOut(qk) != c->ts || av->inputs == nullptr || av->inputs->size != 2 ||
      av->inputs->data[0] != c->tp || av->inputs->data[1] != tvt)
    return false;
  if (!OnlyReadBy(g, c->ts, j, j) || !OnlyReadBy(g, c->tp, j + 7, j + 7)) return false;
  const int mm = c->s_is_x ? c->y_mode : c->x_mode;
  if (mm != npu::kEwCol && mm != npu::kEwScalar) return false;
  npu::GemmJob q, a;
  int hq = 0, ha = 0;
  if (!tflite::BatchMatMulNpuJob(context, qk, &q, &hq) ||
      !tflite::BatchMatMulNpuJob(context, av, &a, &ha))
    return false;
  const int cbn = (q.N + 15) / 16;
  if (hq != ha || q.b_kxn || !a.b_kxn || a.M != q.M || a.K != q.N || q.N != c->C ||
      hq * q.M != c->R || q.M > 512 || q.M * ((q.K + 15) / 16) > kQa[1] - kQa[0] ||
      q.M * cbn > kSa[1] - kSa[0])
    return false;
  // the V projection: NPU path with its layout folded (writes V's final tensor)
  const void* tgt = nullptr;
  uint32_t ntgt = 0;
  if (!FcNpuReadsInputFirst(context, c->fc) || !LayoutFcTarget(context, c->fc, &tgt, &ntgt))
    return false;
  c->qk = qk;
  c->av = av;
  return true;
}

int RunOnChip(TfLiteContext* context, Chain& c) {
  tflite::MicroContext* mc = tflite::GetMicroContext(context);
  npu::GemmJob q, a;
  int H = 0, h2 = 0;
  if (!tflite::BatchMatMulNpuJob(context, c.qk, &q, &H) ||
      !tflite::BatchMatMulNpuJob(context, c.av, &a, &h2))
    return 0;
  const int8_t* m = static_cast<const int8_t*>(mc->GetEvalTensor(c.tm)->data.data);
  const int mm = c.s_is_x ? c.y_mode : c.x_mode;
  const size_t mbytes = ModeBytes(mm, c.R, c.C);
  const size_t nq = (size_t)H * q.M * q.K, nk = (size_t)H * q.N * q.K, nv = (size_t)H * a.K * a.N;
  // V in its own buffer; the context output clear of what is read later
  const void* vt = nullptr;
  uint32_t nvt = 0;
  if (!LayoutFcTarget(context, c.fc, &vt, &nvt) || vt != a.b || nvt < nv || nv > kVBytes) return 0;
  a.b = g_vbuf;
  vt = g_vbuf;
  int8_t* ctx = a.c;
  int ldc = a.N, head = a.M * a.N;
  // R over Q / K: the scratch buffer (layout_fuse.h), read by R's FC
  const bool fused = LayoutBmm(context, c.av, q.a, (uint32_t)nq, q.b, (uint32_t)nk, &ctx, &ldc, &head);
  const size_t nctx = fused ? (size_t)a.M * ldc : (size_t)H * a.M * a.N;
  if (!Apart(ctx, nctx, q.a, nq) || !Apart(ctx, nctx, q.b, nk) || !Apart(ctx, nctx, m, mbytes) ||
      !Apart(ctx, nctx, vt, nv))
    return 0;

  // 1. V (its Eval folds its RESHAPE / TRANSPOSE: LayoutDone)
  if (!FcNpuRunTo(context, c.fc, g_vbuf)) return -1;
  const TfLiteNode* skip[6] = {c.mul, c.add1, c.add2, c.smx, c.fc, c.av};
  FuseSkipAdd(skip, 6);

  // 2. operands, tables, the mask
  npu::CacheClean(q.a, (uint32_t)nq);
  npu::CacheClean(q.b, (uint32_t)nk);
  npu::CacheClean(m, (uint32_t)mbytes);
  npu::CacheFlush(ctx, (uint32_t)nctx);
  npu::CacheFlush(g_tstats, sizeof(g_tstats));
  uint32_t r = npu::LoadTable(c.blk, 3, 1024, NPU_A_TSET(0));
  r |= npu::LoadTable(c.st, 2, 1024, NPU_A_TSET(1));
  r |= mm == npu::kEwCol ? npu::LoadA(m, 1, c.C, 0, kMaskW) : npu::LoadA(m, 1, 1, 0, kMaskW);
  if (r != 0) return -1;

  // 3. heads, as soon as each step can go without holding the CPU:
  //   loads (async, the loader one at a time): Q_h (A word kQa[h % 2], R bank
  //     1, beside) and K_h (B bank 0) for QK h, V_h (B bank 1, CT slot h % 2)
  //     for AV h
  //   QK h (synchronous: C rows to A at kSa[h % 2]) once Q_h / K_h are in,
  //     AV h - 2 has left kSa[h % 2] and no EW step writes A
  //   the EW steps of head e (chain, STAT, OUT) whenever the EW core is free;
  //     OUT (row terms to R bank 0) once AV e - 1 is over
  //   AV h (drain behind, compute in the background) once OUT h is over
  // SET_ZP before each load / OUT / RUN of the other GEMM (the loader and
  // OUT take oa / ob / kconst at their start).
  const int cb = (c.C + 15) / 16, M = q.M;
  const uint32_t bg = NPU_EW_BG | NPU_EW_BESIDE;
  const uint32_t mstep = StepOf(mm, cb), sstep = StepOf(npu::kEwFull, cb);
  int gq = 0, ga = 0, eh = 0, estep = 0, outdone = 0, zp = 0;
  int lq = 0, lk = 0, lv = 0;                   // Q / K / V loads issued (heads)
  int qkdone = 0;                               // QK runs over
  bool ewa = false;                             // the running EW step writes A
  auto set_zp = [&](int w) {
    if (zp != w) { r |= SetGemmZp(w == 1 ? q : a); zp = w; }
  };
  while (ga < H && r == 0) {
    const uint32_t st = npu::Status();
    const bool ewfree = !(st & 4u), ldfree = !(st & 1u), avfree = !(st & 10u);
    if (ewfree) { outdone = eh; ewa = false; }
    // EW
    if (ewfree && eh < H) {
      const int sa = kSa[eh % 2];
      if (estep == 0 && eh < qkdone) {
        r |= c.s_is_x
            ? npu::EwRunToA(NPU_EWM_AADD, M, c.C, sa, sstep, kMaskW, mstep, sa, cb, bg | NPU_EW_TSET(0))
            : npu::EwRunToA(NPU_EWM_AADD, M, c.C, kMaskW, mstep, sa, sstep, sa, cb, bg | NPU_EW_TSET(0));
        estep = 1;
        ewa = true;
        continue;
      }
      if (estep == 1) {
        r |= npu::EwRun(NPU_EWM_STAT, M, c.C, sa, NPU_EW_CSTEP | (uint32_t)cb, 0, 0u, g_tstats, 0,
                        bg | NPU_EW_TSET(1));
        estep = 2;
        continue;
      }
      if (estep == 2 && ga >= eh && avfree) {   // AV of eh - 1 has read R bank 0
        set_zp(2);
        r |= npu::EwRunToA(NPU_EWM_OUT, M, c.C, sa, NPU_EW_CSTEP | (uint32_t)cb, 0, NPU_EW_YPRM, sa, cb,
                           bg | NPU_EW_TSET(1) | NPU_EW_RTERM | NPU_EW_RTBANK(0));
        estep = 0;
        ++eh;
        ewa = true;
        continue;
      }
    }
    // AV of head ga: its OUT is over, V_ga in, the previous AV's compute and
    // drain are over (C half / R bank 0)
    if (ga < outdone && lv > ga && ldfree && avfree) {
      set_zp(2);
      r |= SetGemmQuant(a);
      r |= NPU_CMD(NPU_SET_SHAPE, (uint32_t)M, ((uint32_t)a.N << 16) | (uint32_t)a.K);
      r |= NPU_CMD(NPU_SET_STRIDE, (uint32_t)a.ldb, (uint32_t)ldc);
      r |= NPU_CMD(NPU_RUN, (uintptr_t)(ctx + (size_t)ga * head),
                   NPU_RUN_INIT | NPU_RUN_DRAIN | NPU_BANK(1) | NPU_RUN_BEHIND | NPU_RUN_HALF(ga & 1) |
                       NPU_RUN_CT(ga & 1) | NPU_RUN_RBANK(0) | NPU_RUN_ABASE(kSa[ga % 2]) | NPU_RUN_BG);
      ++ga;
      continue;
    }
    // QK of head gq: Q / K in, kSa[gq % 2] free (AV gq - 2 computed), the A
    // writer free (no EW step to A), no drain behind (QK takes both C halves)
    if (gq < H && lq > gq && lk > gq && ldfree && gq <= ga + 1 && gq <= eh + 1 &&
        !ewa && avfree) {
      set_zp(1);
      r |= SetGemmQuant(q);
      r |= NPU_CMD(NPU_SET_SHAPE, (uint32_t)M, ((uint32_t)q.N << 16) | (uint32_t)q.K);
      r |= NPU_CMD(NPU_RUN, ((uint32_t)cb << 16) | (uint32_t)kSa[gq % 2],
                   NPU_RUN_INIT | NPU_RUN_DRAIN | NPU_BANK(0) | NPU_RUN_RBANK(1) | NPU_RUN_TOA |
                       NPU_RUN_ABASE(kQa[gq % 2]));
      ++gq;
      qkdone = gq;
      continue;
    }
    // loads, one at a time, in the order they are needed
    if (ldfree) {
      if (lq < H && lq <= gq && lq == lk) {     // Q_lq: kQa[lq % 2] free (QK lq - 2 over), R bank 1 free
        set_zp(1);
        r |= NPU_CMD(NPU_SET_SHAPE, (uint32_t)M, ((uint32_t)q.N << 16) | (uint32_t)q.K);
        r |= NPU_CMD(NPU_SET_STRIDE, (uint32_t)q.lda, 0u);
        r |= NPU_CMD(NPU_LOAD_A, (uintptr_t)(q.a + (size_t)lq * q.M * q.K),
                     NPU_A_BASE(kQa[lq % 2]) | NPU_A_RBANK(1) | NPU_A_ASYNC | NPU_A_BESIDE);
        ++lq;
        continue;
      }
      if (lk < lq && lk <= gq) {                // K_lk: B bank 0 free (QK lk - 1 over)
        set_zp(1);
        r |= NPU_CMD(NPU_SET_SHAPE, (uint32_t)M, ((uint32_t)q.N << 16) | (uint32_t)q.K);
        r |= NPU_CMD(NPU_SET_STRIDE, (uint32_t)q.ldb, 0u);
        r |= NPU_CMD(NPU_LOAD_B, (uintptr_t)(q.b + (size_t)lk * q.N * q.K), NPU_BANK(0) | NPU_B_ASYNC);
        ++lk;
        continue;
      }
      if (lv < H && lv <= ga && lv < gq && (lv == ga ? avfree : true)) {   // V_lv: bank 1 free
        set_zp(2);
        r |= NPU_CMD(NPU_SET_SHAPE, (uint32_t)M, ((uint32_t)a.N << 16) | (uint32_t)a.K);
        r |= NPU_CMD(NPU_SET_STRIDE, (uint32_t)a.ldb, (uint32_t)ldc);
        r |= NPU_CMD(NPU_LOAD_B, (uintptr_t)(a.b + (size_t)lv * a.K * a.N),
                     NPU_B_KXN | NPU_BANK(1) | NPU_B_CT(lv & 1) | NPU_B_ASYNC);
        ++lv;
        continue;
      }
    }
  }
  r |= npu::Sync();
  if (r != 0) return -1;
  if (fused) LayoutDone(c.av);
  ++g_onchip;
  ++g_fused;
  return 1;
}

}  // namespace

// -DATTN_ON_CHIP=1 turns it on (off by default: on the board its heads run
// mostly one after another, slower than the tail beside the V projection)
#ifndef ATTN_ON_CHIP
#define ATTN_ON_CHIP 0
#endif

int AttnOnChip(TfLiteContext* context, TfLiteNode* qk) {
  if (!ATTN_ON_CHIP || g_nchain == 0 || !npu::EwSupported(1)) return 0;
  GraphView g;
  if (!GetGraphView(context, &g)) return 0;
  const int i = NodeIndex(g, qk);
  if (i < 0 || i + 1 >= g.nops) return 0;
  Chain* c = nullptr;
  for (int k = 0; k < g_nchain; ++k)
    if (g_chain[k].mul == &g.nar[i + 1].node) c = &g_chain[k];
  if (c == nullptr) return 0;
  if (c->oc_state == 0) {
    if (c->tail_state == 0) {
      BuildTail(context, g, i + 1, c);
      c->tail_state = c->tail ? 1 : 2;
    }
    c->oc_state = OnChipForm(context, g, i + 1, c) ? 1 : 2;
  }
  if (c->oc_state != 1 || c->qk != qk) return 0;
  return RunOnChip(context, *c);
}

int attn_onchip_count(void) { return g_onchip; }

int attn_fused_count(void) { return g_fused; }
int attn_tail_count(void) { return g_tails; }

#if defined(OP_PROFILE)
void attn_tail_prof_print(unsigned sample) {
  for (int i = 0; i < g_ntprof; ++i) {
    const TailProf& q = g_tprof[i];
    printf("TAILPROF,%u,%d,pre=%lu,fc=%lu,after=%lu,steps_at_fc_end=%lu/%lu,pumps=%lu,ew_in_pump=%lu\n", sample, i,
           (unsigned long)q.pre, (unsigned long)q.fc, (unsigned long)q.after, (unsigned long)q.steps_at_fc,
           (unsigned long)q.steps, (unsigned long)q.pumps, (unsigned long)q.ew_in_pump);
  }
  g_ntprof = 0;
}
#endif

// ---------------- constant attention (A+) ----------------
//
// When the chain's z does not depend on the score s for any mask byte m
// (checked in Prepare on all 65536 (s, m) pairs with the composed block,
// which Build checked against the three nodes), z only depends on the mask
// row: every SOFTMAX row is the same for all query rows and heads, and Q / K
// (their FCs, RESHAPE / TRANSPOSE nodes and the QK BATCH_MATMUL) do not
// change the output. Then, per Invoke:
//   - the Eval of the first of those nodes (an FC) puts the rest of them and
//     the chain (MUL, ADD, ADD, SOFTMAX) in the skip set
//   - PV's Eval makes the one probability row from the mask (zt, then the
//     SOFTMAX's own tables on the CPU: softmax_lut::Run, bit-exact), runs PV
//     for one query row per head into a row in R's layout ([M][H * D], head h
//     at column h * D), the output projection FC for that one row, and
//     broadcasts the FC's row to all M rows of its output (EW COPY with a
//     column operand); the TRANSPOSE, RESHAPE and FC after PV are skipped.
// Each output row of PV, of the TRANSPOSE / RESHAPE and of the FC is a
// function of its own input row only, and those rows are all equal, so the
// bytes are those of the unfused nodes for any input. An NPU error before
// the broadcast writes the probability row to every row of the SOFTMAX
// output and lets PV and the nodes after it run as usual.
// -DATTN_CONST=0 turns it off.
#ifndef ATTN_CONST
#define ATTN_CONST 1
#endif
// -DATTN_CONST_ROW=0: always broadcast (no reader takes the row)
#ifndef ATTN_CONST_ROW
#define ATTN_CONST_ROW 1
#endif

namespace {

constexpr int kMaxDead = 12;                    // Q / K side nodes
constexpr int kMaxConstSkip = kMaxDead + 4;     // and MUL, ADD, ADD, SOFTMAX
constexpr int kMaxConstHeads = 64;
constexpr int kMaxKeys = 1024;
constexpr int kMaxRow = 2048;

struct ConstAttn {
  const TfLiteNode* fo;                         // key: the output projection FC
  const Chain* c;
  const TfLiteNode* first;                      // its Eval skips the rest
  const TfLiteNode* skip[kMaxConstSkip];
  int nskip;
  TfLiteNode* pv;
  const TfLiteNode* after[3];                   // TRANSPOSE, RESHAPE, the FC
  const softmax_lut::Tables* st;
  int m_mode, tp;
  int H, M, Kk, D, N;                           // heads, query rows, keys, head width, FC outputs
  int8_t zt[256];                               // z for mask byte m (index m + 128)
  const int8_t* prow;                           // the probability row made in Prepare (a
                                                // constant mask, mask_const.h), or null
  bool active;                                  // this Invoke: the first node skipped the rest
  int to;                                       // the FC's output tensor
  bool claimed;                                 // its reader takes the row (AttnConstClaim)
};

constexpr int kMaxConst = 16;
ConstAttn g_const[kMaxConst];
int g_nconst = 0;
int g_const_runs = 0;
int8_t g_cprow[kMaxConst][kMaxKeys] __attribute__((aligned(64)));   // prow of plan k

int8_t g_zrow[kMaxKeys] __attribute__((aligned(64)));
int8_t g_prow[kMaxKeys] __attribute__((aligned(64)));      // read by the NPU
int8_t g_crow[kMaxRow] __attribute__((aligned(64)));       // PV's row, written by the NPU
int8_t g_orow[kMaxRow] __attribute__((aligned(64)));       // the FC's row, written by the NPU

// a broadcast left out (AttnConstClaim): tensor to's M rows would each be
// g_orow (N bytes); until the reader takes the row or it is written
struct Pending {
  bool on;
  int to;
  int8_t* out;
  int M, N;
};
Pending g_pend;

int Producer(const GraphView& g, int t) {
  for (int j = 0; j < g.nops; ++j) {
    const TfLiteIntArray* o = g.nar[j].node.outputs;
    if (o == nullptr) continue;
    for (int k = 0; k < o->size; ++k)
      if (o->data[k] == t) return j;
  }
  return -1;
}

bool InList(const int* l, int n, int x) {
  for (int k = 0; k < n; ++k)
    if (l[k] == x) return true;
  return false;
}

// every reader of t is one of the n nodes in l, and t is not a subgraph output
bool ReadersIn(const GraphView& g, int t, const int* l, int n) {
  for (int j = 0; j < g.nops; ++j) {
    const TfLiteIntArray* in = g.nar[j].node.inputs;
    if (in == nullptr || InList(l, n, j)) continue;
    for (int k = 0; k < in->size; ++k)
      if (in->data[k] == t) return false;
  }
  if (g.sg->outputs() != nullptr)
    for (unsigned k = 0; k < g.sg->outputs()->size(); ++k)
      if (g.sg->outputs()->Get(k) == t) return false;
  return true;
}

bool Dims4(const TfLiteEvalTensor* t, int d1, int d2, int d3) {
  return t != nullptr && t->type == kTfLiteInt8 && t->dims->size == 4 && t->dims->data[0] == 1 &&
         t->dims->data[1] == d1 && t->dims->data[2] == d2 && t->dims->data[3] == d3;
}

// row (C bytes, in memory) to all R rows of out (dense) on the NPU
bool Broadcast(const int8_t* row, int8_t* out, int R, int C) {
  if (!npu::EwSupported(C) || R < 1 || R > NPU_MAX_M) return false;
  npu::CacheFlush(out, (uint32_t)(R * C));
  uint32_t r = npu::Sync();
  r |= npu::LoadA(row, 1, C, 0, 0);
  r |= npu::EwRun(NPU_EWM_COPY, R, C, 0, NPU_EW_CSTEP, 0, 0u, out, 0);
  return r == 0;
}

}  // namespace

void AttnConstPrepare(TfLiteContext* context, const TfLiteNode* fo) {
  if (!ATTN_CONST || g_nchain == 0) return;
  GraphView g;
  if (!GetGraphView(context, &g)) return;
  const int i = NodeIndex(g, fo);
  if (i < 3 || NodeCode(g, i) != tflite::BuiltinOperator_FULLY_CONNECTED ||
      NodeCode(g, i - 1) != tflite::BuiltinOperator_RESHAPE ||
      NodeCode(g, i - 2) != tflite::BuiltinOperator_TRANSPOSE ||
      NodeCode(g, i - 3) != tflite::BuiltinOperator_BATCH_MATMUL)
    return;
  TfLiteNode* pv = const_cast<TfLiteNode*>(&g.nar[i - 3].node);
  const TfLiteNode* tr = &g.nar[i - 2].node;
  const TfLiteNode* rs = &g.nar[i - 1].node;
  const int to = NodeOut(pv), tt = NodeOut(tr), tr2 = NodeOut(rs), tf = NodeOut(fo);
  if (to < 0 || tt < 0 || tr2 < 0 || tf < 0 || tr->inputs == nullptr || tr->inputs->data[0] != to ||
      rs->inputs == nullptr || rs->inputs->data[0] != tt || fo->inputs == nullptr ||
      fo->inputs->size < 2 || fo->inputs->data[0] != tr2 || pv->inputs == nullptr ||
      pv->inputs->size != 2)
    return;
  if (!OnlyReadBy(g, to, i - 2, i - 2) || !OnlyReadBy(g, tt, i - 1, i - 1) ||
      !OnlyReadBy(g, tr2, i, i))
    return;
  // PV = BATCH_MATMUL(P, V), P the SOFTMAX output, read by PV alone
  const int tp = pv->inputs->data[0], tv = pv->inputs->data[1];
  const TfLiteBatchMatMulParams* bp = static_cast<const TfLiteBatchMatMulParams*>(pv->builtin_data);
  if (bp == nullptr || bp->adj_x || bp->adj_y || !OnlyReadBy(g, tp, i - 3, i - 3)) return;
  const int js = Producer(g, tp);
  if (js < 0 || js >= i - 3 || NodeCode(g, js) != tflite::BuiltinOperator_SOFTMAX) return;
  const TfLiteNode* smx = &g.nar[js].node;
  if (smx->inputs == nullptr || smx->inputs->size != 1) return;
  const Chain* c = nullptr;
  for (int k = 0; k < g_nchain; ++k)
    if (g_chain[k].tz == smx->inputs->data[0]) c = &g_chain[k];
  if (c == nullptr) return;
  const int jm = NodeIndex(g, c->mul);
  if (jm < 1 || jm + 2 >= js || !OnlyReadBy(g, c->ts, jm, jm) || !OnlyReadBy(g, c->tz, js, js))
    return;
  const softmax_lut::Tables* st = nullptr;
  if (!SoftmaxNodeTables(g.nar[js].registration, smx, &st)) return;
  // shapes: P [1][H][M][Kk], V [1][H][Kk][D], PV [1][H][M][D], the FC
  // [M][H * D] x [N][H * D] -> M * N
  tflite::MicroContext* mc = tflite::GetMicroContext(context);
  const TfLiteEvalTensor* P = mc->GetEvalTensor(tp);
  if (P == nullptr || P->dims->size != 4) return;
  const int H = P->dims->data[1], M = P->dims->data[2], Kk = P->dims->data[3];
  const TfLiteEvalTensor* V = mc->GetEvalTensor(tv);
  if (V == nullptr || V->dims->size != 4) return;
  const int D = V->dims->data[3];
  const TfLiteEvalTensor* W = mc->GetEvalTensor(fo->inputs->data[1]);
  const TfLiteEvalTensor* F = mc->GetEvalTensor(tf);
  if (!Dims4(P, H, M, Kk) || !Dims4(V, H, Kk, D) || !Dims4(mc->GetEvalTensor(to), H, M, D) ||
      W == nullptr || W->type != kTfLiteInt8 || W->dims->size != 2 || F == nullptr ||
      F->type != kTfLiteInt8)
    return;
  // the TRANSPOSE is (0, 2, 1, 3) and the RESHAPE gives M rows of H * D:
  // row m of the FC's input is head h's row m at columns h * D ..
  if (tr->inputs->size != 2 || !IsConstTensor(g, tr->inputs->data[1])) return;
  const TfLiteEvalTensor* perm = mc->GetEvalTensor(tr->inputs->data[1]);
  if (perm == nullptr || perm->type != kTfLiteInt32 || perm->dims->size != 1 ||
      perm->dims->data[0] != 4 || perm->data.i32[0] != 0 || perm->data.i32[1] != 2 ||
      perm->data.i32[2] != 1 || perm->data.i32[3] != 3)
    return;
  const TfLiteEvalTensor* X = mc->GetEvalTensor(tr2);
  if (X == nullptr) return;
  int nx = 1;
  for (int k = 0; k < X->dims->size; ++k) nx *= X->dims->data[k];
  const int N = W->dims->data[0];
  int nf = 1;
  for (int k = 0; k < F->dims->size; ++k) nf *= F->dims->data[k];
  if (nx != M * H * D || W->dims->data[1] != H * D || nf != M * N || c->R != H * M || c->C != Kk ||
      H > kMaxConstHeads || Kk > kMaxKeys || Kk > NPU_MAX_KN || H * D > kMaxRow ||
      N > kMaxRow || M > NPU_MAX_M)
    return;

  ConstAttn a;
  memset(&a, 0, sizeof(a));
  // z for each mask byte, the same for every score byte
  a.m_mode = c->s_is_x ? c->y_mode : c->x_mode;
  if (a.m_mode != npu::kEwCol && a.m_mode != npu::kEwScalar) return;
  const EwNodeInfo e{nullptr, c->blk, NPU_EWM_AADD, false, 0, 0, 0, 0};
  for (int m = -128; m < 128; ++m) {
    int8_t z0 = 0;
    for (int s = -128; s < 128; ++s) {
      const int8_t z = c->s_is_x ? EwNodeApply(e, (int8_t)s, (int8_t)m)
                                 : EwNodeApply(e, (int8_t)m, (int8_t)s);
      if (s == -128) z0 = z;
      else if (z != z0) return;
    }
    a.zt[m + 128] = z0;
  }
  // the Q / K side: from the QK node back, every node whose outputs only
  // nodes of the set read
  int dead[kMaxDead];
  int nd = 0;
  const int jq = Producer(g, c->ts);
  if (jq < 0 || jq >= jm) return;
  dead[nd++] = jq;
  for (bool grew = true; grew;) {
    grew = false;
    for (int x = 0; x < nd; ++x) {
      const TfLiteIntArray* in = g.nar[dead[x]].node.inputs;
      if (in == nullptr) continue;
      for (int k = 0; k < in->size; ++k) {
        const int t = in->data[k];
        if (t < 0 || IsConstTensor(g, t)) continue;
        const int p = Producer(g, t);
        if (p < 0 || InList(dead, nd, p)) continue;
        const TfLiteIntArray* po = g.nar[p].node.outputs;
        bool only = po != nullptr;
        for (int q = 0; only && q < po->size; ++q) only = ReadersIn(g, po->data[q], dead, nd);
        if (!only) continue;
        if (nd == kMaxDead) return;
        dead[nd++] = p;
        grew = true;
      }
    }
  }
  int f = 0;
  for (int x = 1; x < nd; ++x)
    if (dead[x] < dead[f]) f = x;
  if (NodeCode(g, dead[f]) != tflite::BuiltinOperator_FULLY_CONNECTED) return;
  a.fo = fo;
  a.c = c;
  a.first = &g.nar[dead[f]].node;
  for (int x = 0; x < nd; ++x)
    if (x != f) a.skip[a.nskip++] = &g.nar[dead[x]].node;
  a.skip[a.nskip++] = c->mul;
  a.skip[a.nskip++] = c->add1;
  a.skip[a.nskip++] = c->add2;
  a.skip[a.nskip++] = smx;
  a.pv = pv;
  a.after[0] = tr;
  a.after[1] = rs;
  a.after[2] = fo;
  a.st = st;
  a.tp = tp;
  a.H = H;
  a.M = M;
  a.Kk = Kk;
  a.D = D;
  a.N = N;
  a.active = false;
  a.prow = nullptr;
  a.to = NodeOut(fo);
  a.claimed = false;
  int slot = -1;
  for (int k = 0; k < g_nconst; ++k)
    if (g_const[k].fo == fo) slot = k;          // a second AllocateTensors
  if (slot < 0 && g_nconst < kMaxConst) slot = g_nconst++;
  if (slot < 0) return;
  // a constant mask (mask_const.h): every key's z is zt[v], so the
  // probability row is the same at every Invoke; made here once
  int8_t v = 0;
  if (MaskConstValue(context, c->tm, &v)) {
    int8_t* pr = g_cprow[slot];
    memset(g_zrow, a.zt[v + 128], (size_t)Kk);
    softmax_lut::Run(*st, g_zrow, pr, 1, Kk);
    npu::CacheClean(pr, (uint32_t)Kk);          // the NPU reads it (PV)
    a.prow = pr;
  }
  g_const[slot] = a;
}

bool AttnConstStart(TfLiteContext* context, const TfLiteNode* node) {
  (void)context;
  for (int k = 0; k < g_nconst; ++k) {
    ConstAttn& a = g_const[k];
    if (a.first != node) continue;
    FuseSkipAdd(a.skip, a.nskip);
    a.active = true;
    return true;
  }
  return false;
}

int AttnConstPV(TfLiteContext* context, TfLiteNode* bmm) {
  ConstAttn* a = nullptr;
  for (int k = 0; k < g_nconst; ++k)
    if (g_const[k].pv == bmm && g_const[k].active) a = &g_const[k];
  if (a == nullptr) return 0;
  a->active = false;
  AttnConstMaterialize();                       // g_orow is about to change
  tflite::MicroContext* mc = tflite::GetMicroContext(context);
  // the probability row: made in Prepare (constant mask), or z from the
  // mask, then the SOFTMAX's own tables
  const int Kk = a->Kk;
  const int8_t* prow = a->prow;
  if (prow == nullptr) {
    const int8_t* m = static_cast<const int8_t*>(mc->GetEvalTensor(a->c->tm)->data.data);
    for (int k = 0; k < Kk; ++k)
      g_zrow[k] = a->zt[(a->m_mode == npu::kEwCol ? m[k] : m[0]) + 128];
    softmax_lut::Run(*a->st, g_zrow, g_prow, 1, Kk);
    npu::CacheClean(g_prow, (uint32_t)Kk);
    prow = g_prow;
  }

  // PV for one query row per head, into R's row layout
  npu::GemmJob j;
  int H = 0;
  bool ok = tflite::BatchMatMulNpuJob(context, bmm, &j, &H) && H == a->H && j.K == Kk &&
            j.N == a->D && j.b_kxn;
  if (ok) {
    static npu::GemmJob js[kMaxConstHeads];
    npu::CacheClean(j.b, (uint32_t)(H * Kk * a->D));
    npu::CacheFlush(g_crow, (uint32_t)(H * a->D));
    for (int h = 0; h < H; ++h) {
      js[h] = j;
      js[h].a = prow;
      js[h].lda = Kk;
      js[h].M = 1;
      js[h].b = j.b + h * Kk * a->D;
      js[h].c = g_crow + h * a->D;
      js[h].ldc = H * a->D;
    }
    ok = npu::GemmBatch(js, H);
  }
  // the output projection for that row
  if (ok) ok = FcNpuRunRows(context, a->after[2], g_crow, 1, g_orow);
  if (!ok) {
    // the probabilities in full; PV and the nodes after it run as usual
    int8_t* p = static_cast<int8_t*>(mc->GetEvalTensor(a->tp)->data.data);
    for (int r = 0; r < a->H * a->M; ++r) memcpy(p + r * Kk, prow, (size_t)Kk);
    return 0;
  }
  const int to = NodeOut(a->after[2]);
  int8_t* out = static_cast<int8_t*>(mc->GetEvalTensor(to)->data.data);
  if (ClsRow0(context, to)) {
    // only row 0 of the output is read (cls_rows.h): no broadcast
    memcpy(out, g_orow, (size_t)a->N);
  } else if (a->claimed) {
    // the reader (a fused LayerNorm's residual ADD) takes the row itself
    g_pend.on = true;
    g_pend.to = to;
    g_pend.out = out;
    g_pend.M = a->M;
    g_pend.N = a->N;
#if NPU_HOST_MODEL
    memset(out, 0x5a, (size_t)a->M * a->N);     // host check: nothing reads it unwritten
#endif
  } else if (!Broadcast(g_orow, out, a->M, a->N)) {
    // on the CPU (g_orow is not in the D-cache: flushed before the FC wrote it)
    for (int r = 0; r < a->M; ++r) memcpy(out + r * a->N, g_orow, (size_t)a->N);
  }
  FuseSkipAdd(a->after, 3);
  ++g_const_runs;
  return 1;
}

bool AttnConstClaim(int tensor) {
#if ATTN_CONST_ROW
  for (int k = 0; k < g_nconst; ++k)
    if (g_const[k].to == tensor && g_const[k].N <= kMaxRow) {
      g_const[k].claimed = true;
      return true;
    }
#else
  (void)tensor;
#endif
  return false;
}

const int8_t* AttnConstRow(int tensor) {
  return (g_pend.on && g_pend.to == tensor) ? g_orow : nullptr;
}

void AttnConstTaken(int tensor) {
  if (g_pend.on && g_pend.to == tensor) g_pend.on = false;
}

void AttnConstMaterialize(void) {
  if (!g_pend.on) return;
  g_pend.on = false;
  if (!Broadcast(g_orow, g_pend.out, g_pend.M, g_pend.N))
    for (int r = 0; r < g_pend.M; ++r) memcpy(g_pend.out + r * g_pend.N, g_orow, (size_t)g_pend.N);
}

int attn_const_plans(void) { return g_nconst; }
int attn_const_count(void) { return g_const_runs; }
