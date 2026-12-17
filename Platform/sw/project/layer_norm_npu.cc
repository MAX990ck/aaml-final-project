// Fused int8 LayerNorm on the NPU (layer_norm_npu.h).
//
// Exactness: every step is computed as its own kernel computes it, so y is
// the unfused y byte for byte, for any input:
//   - MEAN: the same int32 row sums (NPU RSUM) and the same final step
//     (EwMeanRow, the MEAN node's own thresholds or float step).
//   - binary steps: the node's own table, on the NPU as LUT or as its ARITH
//     block (Prepare checked the block against all 65536 table entries),
//     with the node's own operand order (swap) and broadcast modes; on the
//     CPU (ADD(v, eps), one value per row) the table itself.
//   - RSQRT: the node's own 256-entry table; an input below its zero point
//     fails the Invoke, as the reference does.
// The int8 intermediates are the unfused ones; they stay in the A buffer
// (EW_RUN output to A) instead of going to memory.
//
// Applies when the graph has the ten nodes in a row (layer_norm_npu.h) with
// these tensors, checked once in the Prepare of the last ADD (all ten are
// prepared by then; Prepare is not timed):
//   - each node's inputs are the pattern's tensors (either order for the
//     binary ones: the node's own order is kept); eps, gamma, beta are
//     constants of the model
//   - no other node reads an intermediate (m, d, v, v2, r, g, p, q, s), and
//     none is a subgraph output
//   - the kernels are this project's (tables built), the shapes are x
//     R x C, m / v / r R x 1, gamma / beta C, and the A buffer holds a chunk
// y may overlap x (the arena planner may give y x's bytes): rows go in
// chunks, each chunk's x is loaded before its y is written, and the chunks
// run upward when y starts at or below x, downward otherwise, so no y write
// reaches x rows not yet loaded.
//
// A buffer per chunk of rc rows (cb = ceil(C / 16) words per row):
//   R1   rc * cb   x, then p (MUL(x, g) in place)
//   R2   rc * cb   d, then g, q (in place), s (in place)
//   MROW rc        m, one word per row (byte 0)
//   RROW rc        r
//   GCOL cb        gamma, BCOL cb  beta (loaded once)
// Per chunk: LOAD x -> RSUM -> CPU m -> LOAD m -> SQD -> RSUM -> CPU
// v, v2, r -> LOAD r -> MUL g -> MUL p -> MUL q -> SUB s -> ADD y (to memory).
#ifndef LN_BPREFETCH
#define LN_BPREFETCH 0   // the next FC's first B tile during the LN's last step
#endif
#ifndef LN_RES3
#define LN_RES3 1        // residual RunPiped: next chunk's b whole at the last step
#endif                   // (3 loads); 0: a and b in halves at steps 0, 2, 4, 5
#ifndef LN_KEEP
#define LN_KEEP 1        // y also stays in the A buffer for the next FC (KeepOut)
#endif
#ifndef LN_FUSE_RSUM
#define LN_FUSE_RSUM 1   // the residual ADD / SQD keep their row sums on the NPU
#endif                   // (NPU_EW_RSUMS): the MEAN after reads them, not A
#ifndef LN_RC
#define LN_RC 0          // rows per chunk (0: as few equal chunks as fit)
#endif
// the steps (0 .. nst - 1) at which the next chunk's input loads: residual
// (LN_RES3): the halves of a, then b (-1: the last step); otherwise the
// halves of x. From step 1 on the chunk before is done (one EW at a time);
// at step 0 only R1 is free (the last step reads R2), so b loads at >= 1.
// The steps must differ (one load per step).
#ifndef LN_AT_A0
#define LN_AT_A0 0
#endif
#ifndef LN_AT_A1
#define LN_AT_A1 2
#endif
#ifndef LN_AT_B
#define LN_AT_B (-1)
#endif
#ifndef LN_AT_X0
#define LN_AT_X0 1
#endif
#ifndef LN_AT_X1
#define LN_AT_X1 3
#endif
#if defined(LN_KNOBS)    // host schedule search (hw/sim/host_npu): from the environment
int ln_knob(const char* name, int dflt);
#define LN_K(name) ln_knob(#name, name)
#else
#define LN_K(name) (name)
#endif
#ifndef LN_TCACHE
#define LN_TCACHE 1      // chunk 0 loads step st's table into LUT slot st + 1 too,
#endif                   // the later chunks copy it back (npu::TableCopy, in the background)
#ifndef LN_PREPLAN
#define LN_PREPLAN 1     // RunPiped's calls made in Prepare (LnProg), Eval replays
#endif                   // them; 0: RunPiped works them out at every Eval
#include "layer_norm_npu.h"

#include <malloc.h>
#include <stdlib.h>
#include <string.h>

#include "cls_rows.h"
#include "data_move_npu.h"
#include "elementwise_lut.h"
#include "fc_npu.h"
#include "attn_fuse.h"
#include "graph_fuse.h"
#include "npu_final.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_context.h"
#include "tensorflow/lite/micro/micro_graph.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace {

constexpr int kSteps = 10;
// A RunPiped command program, made in Prepare: the npu:: calls RunPiped
// would make, in order, with the tensors' pointers as offsets (the arena
// sets the data pointers after Prepare). The Eval only replays it.
enum { kPAbs = 0, kPa, kPb, kPGamma, kPBeta, kPY, kPtrs };   // pointer of a call
enum { kOpLoadA = 0, kOpTable, kOpThr, kOpRowThr, kOpEw, kOpEwToA, kOpTCopy };
struct LnOp {
  uint8_t kind, sel;
  uint8_t chk;              // before it: 1 return 0 if a command failed;
                            // 2 the same, then y is being written
  const void* abs;          // kPAbs: the pointer (an ARITH block, thresholds)
  int32_t off;              // else: byte offset from the tensor sel
  uint32_t v[10];           // the call's other arguments
};
struct LnProg {
  int n;
  LnOp* op;                 // null: none (RunPiped)
};

// pattern tensors
enum { kX = 0, kM, kD, kV, kV2, kR, kG, kP, kQ, kS, kY, kEps, kGamma, kBeta, kTensors };
// A buffer places
enum { kR1 = 0, kR2, kMRow, kRRow, kGCol, kBCol, kACol, kNoPlace };   // kACol: a row input (row programs)

struct Plan {
  const TfLiteNode* start;      // the node whose Eval runs it (key): the
                                // residual ADD, or the first MEAN
  int state;                    // 1 fuse, 2 not
  const TfLiteNode* node[kSteps];
  int t[kTensors];              // tensor indices
  EwNodeInfo ew[kSteps];        // binary steps 1, 3, 5 .. 9
  EwMeanParams mean0, mean2;    // the two MEANs
  const int8_t* rsqrt_lut;      // RSQRT's table and zero point
  int rsqrt_offset;
  int8_t rtab[256];             // v -> r = RSQRT(ADD(v, eps)), index v + 128
  uint8_t rbad[256];            // 1: RSQRT's input is below its zero point
  // residual: x = ADD(a, b) computed here too (the ADD node before the MEAN)
  bool res;
  const TfLiteNode* add;
  EwNodeInfo ew_add;
  int ta, tb;                   // its inputs
  int R, C;
  // row parameters on chip (BuildOnChip): m and v from the row sums by the
  // NPU's threshold search (EW_RUN RSUM, NPU_EW_THR) straight to MROW /
  // RROW; RROW then holds v, and step 5 uses ew5v, its block with rtab
  // folded into the r operand's table
  bool onchip;
  int32_t* thr0;                // m = (count of thr0 <= sum) - 128 (255 words)
  int32_t* thr2;                // v, the same
  int32_t* blk5;                // step 5's ARITH block over v
  EwNodeInfo ew5v;
  bool piped;                   // onchip and every step an ARITH block: RunPiped
  // a residual input that may come as one row (attn_fuse.h AttnConstClaim:
  // a constant attention's output projection), or -1; the row programs
  // read it as a column operand (ACOL) and do not load it
  int rowt;
  // LN_KEEP: the next node is an FC reading y and y fits in the A buffer
  // with the chunks: y stays there (its LOAD_A is skipped, npu::g_aload)
  // and is written out by a background COPY
  bool keep;
  LnProg prog[4];               // its programs: [down + 2 * row] (LN_PREPLAN)
};

constexpr int kMaxPlans = 32;
Plan g_plan[kMaxPlans];
int g_nplan = 0;
int g_fused = 0;
int g_onchip = 0;                               // of them, with the row parameters on chip


// steps whose output goes to the A buffer, and their places
constexpr int kStepPlace[kSteps] = {kNoPlace, kR2, kNoPlace, kNoPlace, kNoPlace,
                                    kR2, kR1, kR2, kR2, kNoPlace};

int Place(const Plan& p, int tensor) {
  if (tensor == p.t[kX] || tensor == p.t[kP]) return kR1;
  if (p.res && tensor == p.ta) return kR1;     // a, b; x = ADD(a, b) in place over a
  if (p.res && tensor == p.tb) return kR2;
  if (tensor == p.t[kD] || tensor == p.t[kG] || tensor == p.t[kQ] || tensor == p.t[kS]) return kR2;
  if (tensor == p.t[kM]) return kMRow;
  if (tensor == p.t[kR]) return kRRow;
  if (tensor == p.t[kGamma]) return kGCol;
  if (tensor == p.t[kBeta]) return kBCol;
  return kNoPlace;
}

// Place, with tensor p.rowt in ACOL (row: its row program)
int PlaceR(const Plan& p, int tensor, bool row) {
  return (row && tensor == p.rowt) ? kACol : Place(p, tensor);
}

// operand mode each place holds
int PlaceMode(int place) {
  return place <= kR2 ? npu::kEwFull : place <= kRRow ? npu::kEwRow : npu::kEwCol;
}

bool HasTensor(const TfLiteIntArray* list, int idx) {
  if (list == nullptr) return false;
  for (int k = 0; k < list->size; ++k)
    if (list->data[k] == idx) return true;
  return false;
}

// binary node k: inputs are {a, other}; returns other (or -1)
int Other(const TfLiteNode* n, int a) {
  if (n->inputs == nullptr || n->inputs->size != 2) return -1;
  if (n->inputs->data[0] == a) return n->inputs->data[1];
  if (n->inputs->data[1] == a) return n->inputs->data[0];
  return -1;
}

int Out(const TfLiteNode* n) {
  return (n->outputs != nullptr && n->outputs->size == 1) ? n->outputs->data[0] : -1;
}

bool IsConst(const tflite::SubGraph* sg, const tflite::Model* model, int idx) {
  if (idx < 0 || sg->tensors() == nullptr || idx >= (int)sg->tensors()->size()) return false;
  const tflite::Buffer* b = model->buffers()->Get(sg->tensors()->Get(idx)->buffer());
  return b != nullptr && b->data() != nullptr && b->data()->size() != 0;
}

// mode of tensor `idx` in binary node k (in1 / in2)
int ModeOf(const Plan& p, int k, int idx) {
  return p.node[k]->inputs->data[0] == idx ? p.ew[k].mode1 : p.ew[k].mode2;
}

bool Match(TfLiteContext* context, const TfLiteNode* mean, Plan* p) {
  const tflite::Model* model = data_move_model();
  if (model == nullptr) return false;
  tflite::MicroContext* mc = tflite::GetMicroContext(context);
  (void)mc;
  tflite::MicroGraph& graph = mc->graph();
  const int sgi = graph.GetCurrentSubgraphIndex();
  const tflite::SubGraph* sg = model->subgraphs()->Get(sgi);
  if (sg == nullptr || sg->operators() == nullptr) return false;
  const int nops = (int)sg->operators()->size();
  const tflite::NodeAndRegistration* nar = graph.GetAllocations()[sgi].node_and_registrations;
  int i = 0;
  while (i < nops && &nar[i].node != mean) ++i;
  if (i + kSteps > nops) return false;

  static const int kCode[kSteps] = {
      tflite::BuiltinOperator_MEAN, tflite::BuiltinOperator_SQUARED_DIFFERENCE,
      tflite::BuiltinOperator_MEAN, tflite::BuiltinOperator_ADD, tflite::BuiltinOperator_RSQRT,
      tflite::BuiltinOperator_MUL,  tflite::BuiltinOperator_MUL,  tflite::BuiltinOperator_MUL,
      tflite::BuiltinOperator_SUB,  tflite::BuiltinOperator_ADD};
  const TfLiteRegistration* reg[kSteps];
  for (int k = 0; k < kSteps; ++k) {
    reg[k] = nar[i + k].registration;
    if (reg[k] == nullptr || reg[k]->builtin_code != kCode[k]) return false;
    p->node[k] = &nar[i + k].node;
    if (Out(p->node[k]) < 0) return false;
  }
  const TfLiteNode* const* n = p->node;
  int* t = p->t;
  if (n[0]->inputs == nullptr || n[2]->inputs == nullptr || n[4]->inputs == nullptr ||
      n[4]->inputs->size != 1)
    return false;
  t[kX] = n[0]->inputs->data[0];
  t[kM] = Out(n[0]);
  if (Other(n[1], t[kX]) != t[kM]) return false;
  t[kD] = Out(n[1]);
  if (n[2]->inputs->data[0] != t[kD]) return false;
  t[kV] = Out(n[2]);
  t[kEps] = Other(n[3], t[kV]);
  t[kV2] = Out(n[3]);
  if (n[4]->inputs->data[0] != t[kV2]) return false;
  t[kR] = Out(n[4]);
  t[kGamma] = Other(n[5], t[kR]);
  t[kG] = Out(n[5]);
  if (Other(n[6], t[kX]) != t[kG]) return false;
  t[kP] = Out(n[6]);
  if (Other(n[7], t[kM]) != t[kG]) return false;
  t[kQ] = Out(n[7]);
  t[kBeta] = Other(n[8], t[kQ]);
  t[kS] = Out(n[8]);
  if (Other(n[9], t[kP]) != t[kS]) return false;
  t[kY] = Out(n[9]);
  if (!IsConst(sg, model, t[kEps]) || !IsConst(sg, model, t[kGamma]) ||
      !IsConst(sg, model, t[kBeta]))
    return false;
  // all distinct
  for (int a = 0; a < kTensors; ++a)
    for (int b = a + 1; b < kTensors; ++b)
      if (t[a] == t[b]) return false;
  // intermediates: read by these nodes only, not subgraph outputs
  for (int a = kM; a <= kS; ++a) {
    for (int j = 0; j < nops; ++j)
      if ((j < i || j >= i + kSteps) && HasTensor(nar[j].node.inputs, t[a])) return false;
    if (sg->outputs() != nullptr)
      for (unsigned k = 0; k < sg->outputs()->size(); ++k)
        if (sg->outputs()->Get(k) == t[a]) return false;
  }

  // kernels and shapes
  int R = 0, C = 0, R2 = 0, C2 = 0;
  if (!EwMeanNodeInfo(reg[0], n[0], &R, &C) || !EwMeanNodeInfo(reg[2], n[2], &R2, &C2) ||
      R2 != R || C2 != C)
    return false;
  for (int k : {1, 3, 5, 6, 7, 8, 9})
    if (!EwBinaryNodeInfo(reg[k], n[k], &p->ew[k])) return false;
  if (!RsqrtInt8Table(reg[4], n[4], &p->rsqrt_lut, &p->rsqrt_offset)) return false;
  if (p->ew[3].rows != R || p->ew[3].cols != 1 || ModeOf(*p, 3, t[kV]) != npu::kEwFull ||
      ModeOf(*p, 3, t[kEps]) != npu::kEwScalar)
    return false;
  for (int k : {1, 5, 6, 7, 8, 9}) {
    if (p->ew[k].rows != R || p->ew[k].cols != C) return false;
    for (int j = 0; j < 2; ++j) {
      const int idx = n[k]->inputs->data[j];
      const int pl = Place(*p, idx);
      if (pl == kNoPlace || ModeOf(*p, k, idx) != PlaceMode(pl)) return false;
    }
  }
  const int cb = (C + 15) / 16;
  if (!npu::EwSupported(C) || R < 1 || (NPU_A_WORDS - 2 * cb) / (2 * cb + 2) < 1) return false;
  if (!EwMeanNodeParams(n[0], &p->mean0) || !EwMeanNodeParams(n[2], &p->mean2)) return false;
  // v -> r: ADD(v, eps) (the node's own form) then RSQRT's table
  const int8_t eps = static_cast<const int8_t*>(mc->GetEvalTensor(t[kEps])->data.data)[0];
  const bool v_first = n[3]->inputs->data[0] == t[kV];
  for (int v = -128; v < 128; ++v) {
    const int8_t v2 = v_first ? EwNodeApply(p->ew[3], (int8_t)v, eps)
                              : EwNodeApply(p->ew[3], eps, (int8_t)v);
    p->rbad[v + 128] = v2 < p->rsqrt_offset;
    p->rtab[v + 128] = p->rsqrt_lut[v2 + 128];
  }
  p->R = R;
  p->C = C;
  return true;
}

// The residual ADD before the LayerNorm (node i - 1): x = ADD(a, b), x read
// only by the LayerNorm, both inputs full R x C. Then x never goes to memory.
bool MatchResidual(const GraphView& g, int i, Plan* p) {
  if (i < 1 || NodeCode(g, i - 1) != tflite::BuiltinOperator_ADD) return false;
  const TfLiteNode* a = &g.nar[i - 1].node;
  if (NodeOut(a) != p->t[kX] || a->inputs == nullptr || a->inputs->size != 2) return false;
  if (!OnlyReadBy(g, p->t[kX], i, i + kSteps - 1)) return false;
  if (!EwBinaryNodeInfo(g.nar[i - 1].registration, a, &p->ew_add)) return false;
  const EwNodeInfo& e = p->ew_add;
  if (e.rows != p->R || e.cols != p->C || e.mode1 != npu::kEwFull || e.mode2 != npu::kEwFull)
    return false;
  p->ta = a->inputs->data[0];
  p->tb = a->inputs->data[1];
  if (p->ta == p->tb) return false;
  for (int k = 0; k < kTensors; ++k)
    if (p->t[k] == p->ta || p->t[k] == p->tb) return false;
  p->add = a;
  p->res = true;
  return true;
}

// thresholds t[0..254] with (count of t <= s) - 128 == EwMeanApply(m, s)
// for every row sum s of C int8 values. MEAN's own thresholds, or for the
// integer mean (s / C, non-decreasing) the least s of each output value
bool MeanThresholds(const EwMeanParams& m, int C, int32_t* t) {
  if (m.thr != nullptr) {
    memcpy(t, m.thr, 255 * sizeof(int32_t));
  } else if (m.same) {
    const int32_t lo = -128 * C, hi = 127 * C;
    for (int k = 0; k < 255; ++k) {
      int32_t a = lo, b = hi + 1;               // least s in [lo, hi] with f(s) >= k - 127
      while (a < b) {
        const int32_t mid = a + (b - a) / 2;
        if (EwMeanApply(m, mid) >= k - 127) b = mid;
        else a = mid + 1;
      }
      t[k] = a > hi ? INT32_MAX : a;
    }
  } else {
    return false;                               // the float step: CPU
  }
  for (int k = 1; k < 255; ++k)
    if (t[k] < t[k - 1]) return false;          // the search needs them sorted
  return true;
}

void FreeOnChip(Plan* p) {
  free(p->thr0);
  free(p->thr2);
  free(p->blk5);
  p->thr0 = p->thr2 = p->blk5 = nullptr;
  for (LnProg& g : p->prog) {
    free(g.op);
    g.op = nullptr;
    g.n = 0;
  }
  p->onchip = false;
  p->piped = false;
}

// Row parameters on chip, when exact for every input:
//   - both MEANs have thresholds (MeanThresholds)
//   - RSQRT never fails: v of any row lies in [f2(C dmin), f2(C dmax)],
//     d = SQD's outputs (all 65536 pairs), and no v there is rbad
//   - step 5 (MUL(r, gamma)) has an ARITH block: r's table H is replaced by
//     H'[v] = H[rtab[v]], so the step reads v and computes what it computed
//     from r
void BuildOnChip(Plan* p) {
  p->onchip = false;
  const EwNodeInfo& e5 = p->ew[5];
  if (e5.arith == nullptr) return;
  p->thr0 = static_cast<int32_t*>(memalign(32, 256 * sizeof(int32_t)));
  p->thr2 = static_cast<int32_t*>(memalign(32, 256 * sizeof(int32_t)));
  p->blk5 = static_cast<int32_t*>(memalign(32, 768 * sizeof(int32_t)));
  if (p->thr0 == nullptr || p->thr2 == nullptr || p->blk5 == nullptr ||
      !MeanThresholds(p->mean0, p->C, p->thr0) || !MeanThresholds(p->mean2, p->C, p->thr2)) {
    FreeOnChip(p);
    return;
  }
  p->thr0[255] = p->thr2[255] = 0;
  // the range of v
  int dmin = 127, dmax = -128;
  const TfLiteNode* n1 = p->node[1];
  const bool x_first = n1->inputs->data[0] == p->t[kX];
  for (int a = -128; a < 128; ++a)
    for (int b = -128; b < 128; ++b) {
      const int d = x_first ? EwNodeApply(p->ew[1], (int8_t)a, (int8_t)b)
                            : EwNodeApply(p->ew[1], (int8_t)b, (int8_t)a);
      dmin = d < dmin ? d : dmin;
      dmax = d > dmax ? d : dmax;
    }
  const int vlo = EwMeanApply(p->mean2, dmin * p->C), vhi = EwMeanApply(p->mean2, dmax * p->C);
  for (int v = vlo; v <= vhi; ++v)
    if (p->rbad[v + 128]) { FreeOnChip(p); return; }
  // step 5 over v: r is its X operand (H0, words 0..255) or Y (H1, 256..511)
  const TfLiteNode* n5 = p->node[5];
  const int xt = e5.swap ? n5->inputs->data[1] : n5->inputs->data[0];
  const int off = xt == p->t[kR] ? 0 : 256;
  memcpy(p->blk5, e5.arith, 768 * sizeof(int32_t));
  for (int i = 0; i < 256; ++i) p->blk5[off + i] = e5.arith[off + p->rtab[i] + 128];
  p->ew5v = e5;
  p->ew5v.arith = p->blk5;
  p->ew5v.lut = nullptr;
  npu::CacheClean(p->thr0, 256 * sizeof(int32_t));
  npu::CacheClean(p->thr2, 256 * sizeof(int32_t));
  npu::CacheClean(p->blk5, 768 * sizeof(int32_t));
  p->onchip = true;
  p->piped = (!p->res || p->ew_add.arith != nullptr);
  for (int k : {1, 6, 7, 8, 9})
    if (p->ew[k].arith == nullptr) p->piped = false;
}

// the plan started by a node (made in Prepare), or null
const Plan* FindPlan(const TfLiteNode* start) {
  for (int k = 0; k < g_nplan; ++k)
    if (g_plan[k].start == start) return &g_plan[k];
  return nullptr;
}

// SET_EWX / SET_EWY rs2 of an operand mode
uint32_t Step(int mode, int cb) {
  if (mode == npu::kEwFull) return NPU_EW_CSTEP | (uint32_t)cb;
  if (mode == npu::kEwRow) return 1u;
  if (mode == npu::kEwCol) return NPU_EW_CSTEP;
  return 0u;
}

// row sums (int32) and the per-row bytes for one chunk
constexpr int kMaxRows = NPU_MAX_M;
int32_t g_sums[kMaxRows] __attribute__((aligned(32)));
int8_t g_mrow[kMaxRows] __attribute__((aligned(32)));
int8_t g_rrow[kMaxRows] __attribute__((aligned(32)));

// Pipelined on-chip LayerNorm (row parameters on chip, every step an ARITH
// block): chunks of rc rows in two places (parity), so the next chunk's
// input loads (async, in halves) while this chunk's EW steps run, and each
// step's table loads (async) into the other lane table set while the step
// before it runs. One async load at a time: a load waits for the previous
// one, an EW step for its own table (NPU hold rules).
//   A buffer: R1[2], R2[2] (rc * cb each), MROW, RROW (rc), GCOL, BCOL (cb)
// Returns as Run; down: chunks top-down (y above the inputs). R: rows 0 ..
// R - 1 (p.R, or 1 for CLS-only rows, cls_rows.h).
// LN_FUSE_RSUM: the steps whose output the next MEAN sums (the residual ADD,
// the SQD) store their row sums (NPU_EW_RSUMS), and that MEAN takes them
// (NPU_EW_FROMRS) instead of reading the rows back (rows >= 64 bytes)
uint32_t FuseFlags(const Plan& p, int k) {
  if (!LN_FUSE_RSUM || p.C < 64) return 0;
  constexpr int kThr0 = 100, kThr2 = 102;
  if (k == -1 || k == 1) return NPU_EW_RSUMS;
  if (k == kThr2 || (k == kThr0 && p.res)) return NPU_EW_FROMRS;
  return 0;
}

int RunPiped(const Plan& p, const int8_t* ia, const int8_t* ib, const int8_t* gamma,
             const int8_t* beta, int8_t* y, bool down, int R, bool row, bool keep) {
  const int C = p.C, cb = (C + 15) / 16;
  const int rmax = (NPU_A_WORDS - (row ? 3 : 2) * cb) / (4 * cb + 2);
  if (rmax < 1) return 0;
  int nch = (R + rmax - 1) / rmax;
  int rc = (R + nch - 1) / nch;
  if (LN_K(LN_RC) > 0 && LN_K(LN_RC) < rc) {   // smaller chunks: fit as well
    rc = LN_K(LN_RC);
    nch = (R + rc - 1) / rc;
  }
  // keep: y stays in the A buffer (LN_KEEP), rows at words 0.. as the next
  // FC's LOAD_A puts them; chunk c's R1 is its own rows there, R2 after y
  const int ry = keep ? R * cb : 0;
  const int b1[2] = {0, 2 * rc * cb};
  const int b2[2] = {keep ? ry : rc * cb, keep ? ry + rc * cb : 3 * rc * cb};
  const int bm = keep ? ry + 2 * rc * cb : 4 * rc * cb, br = bm + rc, bg = br + rc, bb = bg + cb,
            ba = bb + cb;
  if (keep && ba + cb > NPU_A_WORDS) return 0;
  auto r1 = [&](int c) {                       // chunk c's R1
    if (!keep) return b1[c & 1];
    return (down ? nch - 1 - c : c) * rc * cb;
  };
  auto base = [&](int place, int c) {
    const int par = c & 1;
    switch (place) {
      case kR1: return r1(c);
      case kR2: return b2[par];
      case kMRow: return bm;
      case kRRow: return br;
      case kGCol: return bg;
      case kACol: return ba;
      default: return bb;
    }
  };
  // the residual input that is a row (row programs): 0 a, 1 b, -1 none
  const int rsrc = !row ? -1 : p.rowt == p.ta ? 0 : 1;
  // the steps of a chunk: binary node k (-1: residual ADD), or the row
  // parameters (kThr0: m to MROW, kThr2: v to RROW)
  constexpr int kThr0 = 100, kThr2 = 102;
  int seq[10], nst = 0;
  if (p.res) seq[nst++] = -1;
  for (int k : {kThr0, 1, kThr2, 5, 6, 7, 8, 9}) seq[nst++] = k;
  auto info = [&](int k) -> const EwNodeInfo& {
    return k < 0 ? p.ew_add : k == 5 ? p.ew5v : p.ew[k];
  };
  // the next chunk's input, at these steps (long ones). Residual, LN_RES3:
  // a in halves at the ADD and the SQD, b whole at the last step (its
  // write to y runs on the write channel while b reads), so steps 4, 5
  // prefetch their next table instead (RTL replay: -6%)
#if LN_RES3
  const int ld_at_res[3] = {LN_K(LN_AT_A0), LN_K(LN_AT_A1),
                            LN_K(LN_AT_B) < 0 ? nst - 1 : LN_K(LN_AT_B)};
  const int nres = 3;
#else
  const int ld_at_res[4] = {0, 2, 4, 5};
  const int nres = 4;
#endif
  const int ld_at[2] = {LN_K(LN_AT_X0), LN_K(LN_AT_X1)};
  const int nld = p.res ? nres : 2;
  const int* at = p.res ? ld_at_res : ld_at;

  const int T = nch * nst;
  // step i's table into set i % 2 (async). LN_TCACHE (more than one chunk):
  // chunk 0's go to LUT slot st + 1 too, the later chunks copy them back
  const bool tc = LN_K(LN_TCACHE) && nch > 1;
  auto table = [&](int i) -> uint32_t {
    const int k = seq[i % nst], slot = i % nst + 1;
    const bool thr = k == kThr0 || k == kThr2;
    if (tc && i >= nst) return npu::TableCopy(slot, i & 1, thr);
    const uint32_t f = NPU_A_ASYNC | NPU_A_TSET(i & 1);
    const int32_t* th = k == kThr0 ? p.thr0 : p.thr2;
    if (tc) return thr ? npu::LoadThresholdsSlot(th, slot, f) : npu::LoadTableSlot(info(k).arith, slot, f);
    if (thr) return npu::LoadThresholds(th, f);
    return npu::LoadTable(info(k).arith, 3, 1024, f);
  };
  auto rows = [&](int c, int* r0, int* rt) {
    const int ci = down ? nch - 1 - c : c;
    *r0 = ci * rc;
    *rt = (R - *r0 < rc) ? R - *r0 : rc;
  };
  // load j of chunk c (async unless first): half h of input a (j / 2) or b;
  // LN_RES3: j = 0, 1 the halves of a, j = 2 all of b
  auto load = [&](int c, int j, uint32_t flags) -> uint32_t {
    int r0, rt;
    rows(c, &r0, &rt);
    const int half = (rt + 1) / 2;
    const int h = p.res ? j % 2 : j, src = p.res ? j / 2 : 0;
    int h0 = h ? half : 0, hn = h ? rt - half : half;
    if (LN_RES3 && src) h0 = 0, hn = rt;
    if (hn < 1 || src == rsrc) return 0;
    const int8_t* in = src ? ib : ia;
    const int dst = (src ? b2[c & 1] : r1(c)) + h0 * cb;
    return npu::LoadA(in + (r0 + h0) * C, hn, C, 0, dst, flags);
  };

  uint32_t r = npu::LoadA(gamma, 1, C, 0, bg) | npu::LoadA(beta, 1, C, 0, bb);
  if (rsrc >= 0) r |= npu::LoadA(rsrc ? ib : ia, 1, C, 0, ba);   // the row, once
  for (int j = 0; j < nld; ++j) r |= load(0, j, 0);
  if (r != 0) return 0;
  r = table(0);
  int tnext = 1;
  bool wrote = false;
  for (int i = 0; i < T; ++i) {
    const int c = i / nst, st = i % nst, par = c & 1, k = seq[st];
    const uint32_t ew = NPU_EW_BESIDE | NPU_EW_TSET(i & 1) | FuseFlags(p, k);
    int r0, rt;
    rows(c, &r0, &rt);
    if (tnext <= i) { r |= table(i); tnext = i + 1; }
    int d = -1;
    for (int j = 0; j < nld; ++j)
      if (at[j] == st) d = j;
    if (d >= 0 && c + 1 < nch) {
      r |= load(c + 1, d, NPU_A_ASYNC);
    } else if (tnext == i + 1 && i + 1 < T) {
      r |= table(i + 1);
      tnext = i + 2;
    }
    if (k == kThr0) {
      r |= npu::EwRowThrToA(rt, C, r1(c), bm, ew);
    } else if (k == kThr2) {
      r |= npu::EwRowThrToA(rt, C, b2[par], br, ew);
    } else {
      const EwNodeInfo& e = info(k);
      const TfLiteNode* nd = k < 0 ? p.add : p.node[k];
      const int in1 = nd->inputs->data[0], in2 = nd->inputs->data[1];
      const int xt = e.swap ? in2 : in1, yt = e.swap ? in1 : in2;
      const int xp = PlaceR(p, xt, row), yp = PlaceR(p, yt, row);
      const uint32_t mode = (uint32_t)e.arith_mode;
      if (k == 9) {
        if (r != 0) return wrote ? -1 : 0;
        wrote = true;
        // the next FC's first B tile while the last step runs (loader idle):
        // off by default (LN_BPREFETCH=1): on the board the LN grew ~8k and
        // the FC after it gained nothing (2026-12-12 profiles)
#if LN_BPREFETCH
        if (c + 1 == nch) r |= npu::PrefetchNow(0, 0);
#endif
        if (keep)                               // y to its rows in A (KeepOut writes it out)
          r |= npu::EwRunToA(mode, rt, C, base(xp, c), Step(PlaceMode(xp), cb), base(yp, c),
                             Step(PlaceMode(yp), cb), r1(c), cb, ew);
        else
          r |= npu::EwRun(mode, rt, C, base(xp, c), Step(PlaceMode(xp), cb), base(yp, c),
                          Step(PlaceMode(yp), cb), y + r0 * C, 0, ew);
      } else {
        r |= npu::EwRunToA(mode, rt, C, base(xp, c), Step(PlaceMode(xp), cb), base(yp, c),
                           Step(PlaceMode(yp), cb), base(k < 0 ? kR1 : kStepPlace[k], c), cb, ew);
      }
    }
  }
  if (r != 0) return wrote ? -1 : 0;
  return 1;
}

// RunPiped's calls as a program (LnProg; the same steps, loads and tables in
// the same order, so the NPU sees the same commands). False: none (RunPiped
// returns 0 there too).
bool BuildProg(const Plan& p, bool down, bool row, bool keep, LnProg* g) {
  g->n = 0;
  g->op = nullptr;
  const int R = p.R, C = p.C, cb = (C + 15) / 16;
  const int rmax = (NPU_A_WORDS - (row ? 3 : 2) * cb) / (4 * cb + 2);
  if (rmax < 1) return false;
  int nch = (R + rmax - 1) / rmax;
  int rc = (R + nch - 1) / nch;
  if (LN_K(LN_RC) > 0 && LN_K(LN_RC) < rc) {   // smaller chunks: fit as well
    rc = LN_K(LN_RC);
    nch = (R + rc - 1) / rc;
  }
  // keep: y stays in the A buffer (LN_KEEP), rows at words 0.. as the next
  // FC's LOAD_A puts them; chunk c's R1 is its own rows there, R2 after y
  const int ry = keep ? R * cb : 0;
  const int b1[2] = {0, 2 * rc * cb};
  const int b2[2] = {keep ? ry : rc * cb, keep ? ry + rc * cb : 3 * rc * cb};
  const int bm = keep ? ry + 2 * rc * cb : 4 * rc * cb, br = bm + rc, bg = br + rc, bb = bg + cb,
            ba = bb + cb;
  if (keep && ba + cb > NPU_A_WORDS) return false;
  auto r1 = [&](int c) {                       // chunk c's R1
    if (!keep) return b1[c & 1];
    return (down ? nch - 1 - c : c) * rc * cb;
  };
  auto base = [&](int place, int c) {
    const int par = c & 1;
    switch (place) {
      case kR1: return r1(c);
      case kR2: return b2[par];
      case kMRow: return bm;
      case kRRow: return br;
      case kGCol: return bg;
      case kACol: return ba;
      default: return bb;
    }
  };
  // the residual input that is a row (row programs): 0 a, 1 b, -1 none
  const int rsrc = !row ? -1 : p.rowt == p.ta ? 0 : 1;
  constexpr int kThr0 = 100, kThr2 = 102;
  int seq[10], nst = 0;
  if (p.res) seq[nst++] = -1;
  for (int k : {kThr0, 1, kThr2, 5, 6, 7, 8, 9}) seq[nst++] = k;
  auto info = [&](int k) -> const EwNodeInfo& {
    return k < 0 ? p.ew_add : k == 5 ? p.ew5v : p.ew[k];
  };
#if LN_RES3
  const int ld_at_res[3] = {LN_K(LN_AT_A0), LN_K(LN_AT_A1),
                            LN_K(LN_AT_B) < 0 ? nst - 1 : LN_K(LN_AT_B)};
  const int nres = 3;
#else
  const int ld_at_res[4] = {0, 2, 4, 5};
  const int nres = 4;
#endif
  const int ld_at[2] = {LN_K(LN_AT_X0), LN_K(LN_AT_X1)};
  const int nld = p.res ? nres : 2;
  const int* at = p.res ? ld_at_res : ld_at;
  const int T = nch * nst;

  LnOp* op = static_cast<LnOp*>(malloc(sizeof(LnOp) * (3 * T + nld + 4)));
  if (op == nullptr) return false;
  memset(op, 0, sizeof(LnOp) * (3 * T + nld + 4));
  int n = 0;
  uint8_t chk = 0;
  auto put = [&](int kind, int sel, const void* abs, int32_t off) -> uint32_t* {
    LnOp& o = op[n++];
    o.kind = (uint8_t)kind;
    o.sel = (uint8_t)sel;
    o.chk = chk;
    chk = 0;
    o.abs = abs;
    o.off = off;
    return o.v;
  };
  const bool tc = LN_K(LN_TCACHE) && nch > 1;   // as RunPiped
  auto table = [&](int i) {
    const int k = seq[i % nst], slot = i % nst + 1;
    const bool thr = k == kThr0 || k == kThr2;
    if (tc && i >= nst) {
      uint32_t* v = put(kOpTCopy, kPAbs, nullptr, 0);
      v[0] = (uint32_t)slot;
      v[1] = (uint32_t)(i & 1);
      v[2] = thr;
      return;
    }
    const uint32_t f = NPU_A_ASYNC | NPU_A_TSET(i & 1);
    uint32_t* v = thr ? put(kOpThr, kPAbs, k == kThr0 ? p.thr0 : p.thr2, 0)
                      : put(kOpTable, kPAbs, info(k).arith, 0);
    v[0] = f;
    v[1] = tc ? (uint32_t)slot : 0u;           // 0: no slot
  };
  auto rows = [&](int c, int* r0, int* rt) {
    const int ci = down ? nch - 1 - c : c;
    *r0 = ci * rc;
    *rt = (R - *r0 < rc) ? R - *r0 : rc;
  };
  auto load_a = [&](int sel, int32_t off, int rws, int len, int dst, uint32_t flags) {
    uint32_t* v = put(kOpLoadA, sel, nullptr, off);
    v[0] = (uint32_t)rws;
    v[1] = (uint32_t)len;
    v[2] = (uint32_t)dst;
    v[3] = flags;
  };
  auto load = [&](int c, int j, uint32_t flags) {
    int r0, rt;
    rows(c, &r0, &rt);
    const int half = (rt + 1) / 2;
    const int h = p.res ? j % 2 : j, src = p.res ? j / 2 : 0;
    int h0 = h ? half : 0, hn = h ? rt - half : half;
    if (LN_RES3 && src) h0 = 0, hn = rt;
    if (hn < 1 || src == rsrc) return;
    load_a(src ? kPb : kPa, (r0 + h0) * C, hn, C, (src ? b2[c & 1] : r1(c)) + h0 * cb, flags);
  };

  load_a(kPGamma, 0, 1, C, bg, 0);
  load_a(kPBeta, 0, 1, C, bb, 0);
  if (rsrc >= 0) load_a(rsrc ? kPb : kPa, 0, 1, C, ba, 0);
  for (int j = 0; j < nld; ++j) load(0, j, 0);
  chk = 1;
  table(0);
  int tnext = 1;
  for (int i = 0; i < T; ++i) {
    const int c = i / nst, st = i % nst, par = c & 1, k = seq[st];
    const uint32_t ew = NPU_EW_BESIDE | NPU_EW_TSET(i & 1) | FuseFlags(p, k);
    int r0, rt;
    rows(c, &r0, &rt);
    if (tnext <= i) { table(i); tnext = i + 1; }
    int d = -1;
    for (int j = 0; j < nld; ++j)
      if (at[j] == st) d = j;
    if (d >= 0 && c + 1 < nch) {
      load(c + 1, d, NPU_A_ASYNC);
    } else if (tnext == i + 1 && i + 1 < T) {
      table(i + 1);
      tnext = i + 2;
    }
    if (k == kThr0 || k == kThr2) {
      uint32_t* v = put(kOpRowThr, kPAbs, nullptr, 0);
      v[0] = (uint32_t)rt;
      v[1] = (uint32_t)C;
      v[2] = (uint32_t)(k == kThr0 ? r1(c) : b2[par]);
      v[3] = (uint32_t)(k == kThr0 ? bm : br);
      v[4] = ew;
    } else {
      const EwNodeInfo& e = info(k);
      const TfLiteNode* nd = k < 0 ? p.add : p.node[k];
      const int in1 = nd->inputs->data[0], in2 = nd->inputs->data[1];
      const int xt = e.swap ? in2 : in1, yt = e.swap ? in1 : in2;
      const int xp = PlaceR(p, xt, row), yp = PlaceR(p, yt, row);
      if (k == 9) chk = 2;
      const bool to_y = k == 9 && !keep;        // keep: y to its rows in A
      uint32_t* v = put(to_y ? kOpEw : kOpEwToA, to_y ? kPY : kPAbs, nullptr, to_y ? r0 * C : 0);
      v[0] = (uint32_t)e.arith_mode;
      v[1] = (uint32_t)rt;
      v[2] = (uint32_t)C;
      v[3] = (uint32_t)base(xp, c);
      v[4] = Step(PlaceMode(xp), cb);
      v[5] = (uint32_t)base(yp, c);
      v[6] = Step(PlaceMode(yp), cb);
      if (to_y) {
        v[7] = ew;
      } else {
        v[7] = (uint32_t)(k == 9 ? r1(c) : base(k < 0 ? kR1 : kStepPlace[k], c));
        v[8] = (uint32_t)cb;
        v[9] = ew;
      }
    }
  }
  g->op = op;
  g->n = n;
  return true;
}

// Replays a program (BuildProg); returns as RunPiped.
int RunProg(const LnProg& g, const int8_t* ia, const int8_t* ib, const int8_t* gamma,
            const int8_t* beta, int8_t* y) {
  const int8_t* const ptr[kPtrs] = {nullptr, ia, ib, gamma, beta, y};
  // queued (npu::QBegin): the errors so far are known at a QEnd; the first
  // check before y is written waits for them
  uint32_t r = 0;
  bool wrote = false;
  npu::QBegin();
  for (const LnOp *o = g.op, *e = g.op + g.n; o != e; ++o) {
    if (o->chk != 0) {
      if (o->chk == 2 && !wrote) {
        r |= npu::QEnd();
        npu::QBegin();
      }
      if (r != 0) {
        (void)npu::QEnd();
        return wrote ? -1 : 0;
      }
      if (o->chk == 2) wrote = true;
    }
    const uint32_t* v = o->v;
    switch (o->kind) {
      case kOpLoadA:
        r |= npu::LoadA(ptr[o->sel] + o->off, (int)v[0], (int)v[1], 0, (int)v[2], v[3]);
        break;
      case kOpTable:
        r |= v[1] ? npu::LoadTableSlot(o->abs, (int)v[1], v[0]) : npu::LoadTable(o->abs, 3, 1024, v[0]);
        break;
      case kOpThr:
        r |= v[1] ? npu::LoadThresholdsSlot(static_cast<const int32_t*>(o->abs), (int)v[1], v[0])
                  : npu::LoadThresholds(static_cast<const int32_t*>(o->abs), v[0]);
        break;
      case kOpTCopy:
        r |= npu::TableCopy((int)v[0], (int)v[1], v[2] != 0);
        break;
      case kOpRowThr:
        r |= npu::EwRowThrToA((int)v[0], (int)v[1], (int)v[2], (int)v[3], v[4]);
        break;
      case kOpEw:
        r |= npu::EwRun(v[0], (int)v[1], (int)v[2], (int)v[3], v[4], (int)v[5], v[6],
                        y + o->off, 0, v[7]);
        break;
      default:
        r |= npu::EwRunToA(v[0], (int)v[1], (int)v[2], (int)v[3], v[4], (int)v[5], v[6],
                           (int)v[7], (int)v[8], v[9]);
        break;
    }
  }
  r |= npu::QEnd();
  if (r != 0) return wrote ? -1 : 0;
  return 1;
}

// LN_KEEP, after the steps: y is in the A buffer (rows at words 0.., row
// step cb), as the next FC's LOAD_A would put it. Its R bank 0 rows (the
// zero-point row terms ob * row sums, ob = 0 for the int8 FC weights) are
// made 0 by an EW_RUN with NPU_EW_RTERM (ob 0), y goes out by a COPY in
// the background (npu::g_bgout: waited for before A is overwritten or y is
// read), and g_aload records it. False: an NPU error (y not written).
// y (R x cb words), R2 for two chunks, the row and column places fit
bool KeepFits(const Plan& p) {
  const int R = p.R, cb = (p.C + 15) / 16;
  for (int row = 0; row < 2; ++row) {
    const int rmax = (NPU_A_WORDS - (row ? 3 : 2) * cb) / (4 * cb + 2);
    if (rmax < 1) return false;
    const int nch = (R + rmax - 1) / rmax, rc = (R + nch - 1) / nch;
    if (R * cb + 2 * rc * cb + 2 * rc + 3 * cb > NPU_A_WORDS) return false;
  }
  return true;
}

bool KeepOut(const Plan& p, int8_t* y, int R) {
  const int C = p.C, cb = (C + 15) / 16;
  uint32_t r = NPU_CMD(NPU_SET_ZP, 0u, 0u);
  r |= npu::EwRunToA(NPU_EWM_COPY, R, 16, 0, Step(npu::kEwFull, cb), 0, 0u, R * cb, 1,
                     NPU_EW_RTERM | NPU_EW_RTBANK(0));
  if (r != 0) return false;                     // no background COPY that nothing waits for
  r |= npu::EwRun(NPU_EWM_COPY, R, C, 0, Step(npu::kEwFull, cb), 0, 0u, y, 0, NPU_EW_BG);
  if (r != 0) return false;
  npu::g_bgout = true;
  npu::g_aload = {true, p.t[kY], y, C, R, C, 0};
  return true;
}

// Returns 1 done, 0 nothing written (run unfused), -1 failed after y was
// partly written or RSQRT's input check failed (the Invoke fails).
int Run(TfLiteContext* context, const Plan& p) {
  tflite::MicroContext* mc = tflite::GetMicroContext(context);
  const int8_t* x = static_cast<const int8_t*>(mc->GetEvalTensor(p.t[kX])->data.data);
  const int8_t* ia = p.res ? static_cast<const int8_t*>(mc->GetEvalTensor(p.ta)->data.data) : x;
  const int8_t* ib = p.res ? static_cast<const int8_t*>(mc->GetEvalTensor(p.tb)->data.data) : nullptr;
  const int8_t* gamma = static_cast<const int8_t*>(mc->GetEvalTensor(p.t[kGamma])->data.data);
  const int8_t* beta = static_cast<const int8_t*>(mc->GetEvalTensor(p.t[kBeta])->data.data);
  int8_t* y = static_cast<int8_t*>(mc->GetEvalTensor(p.t[kY])->data.data);
  // CLS-only rows (cls_rows.h): when only row 0 of y is read, row 0 alone
  // (a row of y depends on that row of the inputs only)
  const int R = ClsRow0(context, p.t[kY]) ? 1 : p.R;
  const int C = p.C, cb = (C + 15) / 16;
  const uint32_t n = (uint32_t)R * (uint32_t)C;
  // a residual input left as one row (attn_fuse.h AttnConstRow): the row
  // programs (piped only; else it is written out first, LayerNormEval)
  const int8_t* row = (p.res && p.rowt >= 0 && p.piped) ? AttnConstRow(p.rowt) : nullptr;
  if (row != nullptr) (p.rowt == p.ta ? ia : ib) = row;

  const int rmax = (NPU_A_WORDS - 2 * cb) / (2 * cb + 2);
  const int nch = (R + rmax - 1) / rmax;
  const int rc = (R + nch - 1) / nch;
  int base[kNoPlace];
  base[kR1] = 0;
  base[kR2] = rc * cb;
  base[kMRow] = 2 * rc * cb;
  base[kRRow] = base[kMRow] + rc;
  base[kGCol] = base[kRRow] + rc;
  base[kBCol] = base[kGCol] + cb;

  // y may overlap the inputs (x, or a and b): run the chunks upward when y
  // starts at or below every input it overlaps, downward when above every one
  bool up_ok = true, down_ok = true;
  for (const int8_t* in : {ia, ib}) {
    if (in == nullptr || in == row || !(y < in + n && in < y + n)) continue;
    if (y > in) up_ok = false;
    if (y < in) down_ok = false;
  }
  if (!up_ok && !down_ok) return 0;
  const bool down = !up_ok;
  npu::CacheClean(ia, ia == row ? (uint32_t)C : n);
  if (ib) npu::CacheClean(ib, ib == row ? (uint32_t)C : n);
  npu::CacheFlush(y, n);
  if (p.piped) {
#if LN_BPREFETCH
    FcPrefetchNext(context, p.node[kSteps - 1]);   // used at the last chunk's last step
#endif
    // the program is for all p.R rows: fewer rows go through RunPiped
    const LnProg& g = p.prog[(down ? 1 : 0) + (row ? 2 : 0)];
    const bool keep = p.keep && R == p.R;
    int rr = (g.op != nullptr && R == p.R)
                 ? RunProg(g, ia, ib, gamma, beta, y)
                 : RunPiped(p, ia, ib, gamma, beta, y, down, R, row != nullptr, keep);
    npu::SetPrefetch(nullptr);
    if (row != nullptr && rr != 0) AttnConstTaken(p.rowt);
    if (rr == 1 && keep && !KeepOut(p, y, R)) rr = -1;
    return rr;
  }
  uint32_t r = npu::LoadA(gamma, 1, C, 0, base[kGCol]) | npu::LoadA(beta, 1, C, 0, base[kBCol]);
  if (r != 0) return 0;

  // binary step k on the NPU (k = -1: the residual ADD): output to A (its
  // place) or to y rows r0..
  auto step = [&](int k, int rt, int8_t* out) -> uint32_t {
    const EwNodeInfo& e = k < 0 ? p.ew_add : (k == 5 && p.onchip) ? p.ew5v : p.ew[k];
    const TfLiteNode* nd = k < 0 ? p.add : p.node[k];
    const int in1 = nd->inputs->data[0], in2 = nd->inputs->data[1];
    const int xt = e.swap ? in2 : in1, yt = e.swap ? in1 : in2;
    const int xp = Place(p, xt), yp = Place(p, yt);
    uint32_t q = e.arith ? npu::LoadTable(e.arith, 3, 1024) : npu::LoadTable(e.lut, 256, 256);
    const uint32_t mode = e.arith ? (uint32_t)e.arith_mode : NPU_EWM_LUT;
    if (out == nullptr)
      q |= npu::EwRunToA(mode, rt, C, base[xp], Step(PlaceMode(xp), cb), base[yp],
                         Step(PlaceMode(yp), cb), base[k < 0 ? kR1 : kStepPlace[k]], cb);
    else
      q |= npu::EwRun(mode, rt, C, base[xp], Step(PlaceMode(xp), cb), base[yp],
                      Step(PlaceMode(yp), cb), out, 0);
    return q;
  };

  bool wrote = false;
  for (int c = 0; c < nch; ++c) {
    const int ci = down ? nch - 1 - c : c;
    const int r0 = ci * rc, rt = (R - r0 < rc) ? R - r0 : rc;
    // x (= ADD(a, b) in the A buffer), m = MEAN(x)
    r = npu::LoadA(ia + r0 * C, rt, C, 0, base[kR1]);
    if (p.res) {
      r |= npu::LoadA(ib + r0 * C, rt, C, 0, base[kR2]);
      r |= step(-1, rt, nullptr);
    }
    if (p.onchip) {
      // m: the row sums through MEAN's thresholds, to MROW; d = SQD(x, m);
      // v likewise to RROW (step 5 reads v)
      r |= npu::LoadThresholds(p.thr0) | npu::EwRowThrToA(rt, C, base[kR1], base[kMRow]);
      r |= step(1, rt, nullptr);
      r |= npu::LoadThresholds(p.thr2) | npu::EwRowThrToA(rt, C, base[kR2], base[kRRow]);
      r |= step(5, rt, nullptr);
      r |= step(6, rt, nullptr);
      r |= step(7, rt, nullptr);
      r |= step(8, rt, nullptr);
      if (r != 0) return wrote ? -1 : 0;
      wrote = true;
      if (step(9, rt, y + r0 * C) != 0) return -1;
      continue;
    }
    npu::CacheFlush(g_sums, (uint32_t)rt * 4u);
    r |= npu::EwRun(NPU_EWM_RSUM, rt, C, base[kR1], Step(npu::kEwFull, cb), 0, 0u, g_sums, 0);
    if (r != 0) return wrote ? -1 : 0;
    for (int i = 0; i < rt; ++i) g_mrow[i] = EwMeanApply(p.mean0, g_sums[i]);
    npu::CacheClean(g_mrow, (uint32_t)rt);
    r = npu::LoadA(g_mrow, rt, 1, 0, base[kMRow]);
    // d = SQD(x, m); v = MEAN(d)
    r |= step(1, rt, nullptr);
    npu::CacheFlush(g_sums, (uint32_t)rt * 4u);
    r |= npu::EwRun(NPU_EWM_RSUM, rt, C, base[kR2], Step(npu::kEwFull, cb), 0, 0u, g_sums, 0);
    if (r != 0) return wrote ? -1 : 0;
    // v = MEAN(d), r = RSQRT(ADD(v, eps)): one table on the CPU
    for (int i = 0; i < rt; ++i) {
      const int v = EwMeanApply(p.mean2, g_sums[i]) + 128;
      if (p.rbad[v]) return -1;               // RSQRT fails the Invoke
      g_rrow[i] = p.rtab[v];
    }
    npu::CacheClean(g_rrow, (uint32_t)rt);
    r = npu::LoadA(g_rrow, rt, 1, 0, base[kRRow]);
    // g, p, q, s in the A buffer; y to memory
    r |= step(5, rt, nullptr);
    r |= step(6, rt, nullptr);
    r |= step(7, rt, nullptr);
    r |= step(8, rt, nullptr);
    if (r != 0) return wrote ? -1 : 0;
    wrote = true;
    if (step(9, rt, y + r0 * C) != 0) return -1;
  }
  return 1;
}

}  // namespace

void LayerNormPrepare(TfLiteContext* context, const TfLiteNode* last_add) {
  ClsRowsReset();                               // it reads the plans (LayerNormRowLocal)
  if (!npu::EwSupported(1) || data_move_model() == nullptr) return;
  tflite::MicroContext* mc = tflite::GetMicroContext(context);
  tflite::MicroGraph& graph = mc->graph();
  const int sgi = graph.GetCurrentSubgraphIndex();
  const tflite::SubGraph* sg = data_move_model()->subgraphs()->Get(sgi);
  if (sg == nullptr || sg->operators() == nullptr) return;
  const int nops = (int)sg->operators()->size();
  const tflite::NodeAndRegistration* nar = graph.GetAllocations()[sgi].node_and_registrations;
  int i = 0;
  while (i < nops && &nar[i].node != last_add) ++i;
  if (i >= nops || i < kSteps - 1) return;
  const TfLiteNode* mean = &nar[i - (kSteps - 1)].node;
  if (nar[i - (kSteps - 1)].registration == nullptr ||
      nar[i - (kSteps - 1)].registration->builtin_code != tflite::BuiltinOperator_MEAN)
    return;
  static Plan q;
  memset(&q, 0, sizeof(q));
  q.rowt = -1;
  q.state = Match(context, mean, &q) ? 1 : 2;
  q.start = mean;
  GraphView g;
  const bool gv = q.state == 1 && GetGraphView(context, &g);
  if (gv && MatchResidual(g, i - (kSteps - 1), &q))
    q.start = q.add;
  if (q.state == 1) BuildOnChip(&q);
  // a residual input that a constant attention may leave as one row: its
  // only reader is the ADD (node i - kSteps)
  if (q.piped && q.res)
    for (int t : {q.ta, q.tb})
      if (q.rowt < 0 && OnlyReadBy(g, t, i - kSteps, i - kSteps) && AttnConstClaim(t)) q.rowt = t;
  // y kept in A: the next node is an FC reading y (run, or skipped by a
  // constant attention: nothing else uses the NPU before the FC that runs)
  q.keep = false;
  if (LN_KEEP && gv && q.piped && i + 1 < g.nops &&
      NodeCode(g, i + 1) == tflite::BuiltinOperator_FULLY_CONNECTED &&
      g.nar[i + 1].node.inputs != nullptr && g.nar[i + 1].node.inputs->size >= 1 &&
      g.nar[i + 1].node.inputs->data[0] == q.t[kY])
    q.keep = KeepFits(q);
#if LN_PREPLAN && !LN_BPREFETCH
  if (q.piped) {
    for (int row = 0; row < (q.rowt >= 0 ? 2 : 1); ++row) {
      BuildProg(q, false, row != 0, q.keep, &q.prog[2 * row]);
      BuildProg(q, true, row != 0, q.keep, &q.prog[2 * row + 1]);
    }
  }
#endif
  NPU_TRACE("LN plan: %s%s%s R %d C %d\n", q.state == 1 ? "fused" : "not fused",
            q.onchip ? ", row parameters on chip" : "",
            q.res ? " with the residual ADD" : "", q.R, q.C);
  // kept only when fused (a second AllocateTensors replaces it)
  Plan* p = nullptr;
  for (int k = 0; k < g_nplan; ++k)
    if (g_plan[k].node[0] == mean) p = &g_plan[k];
  if (p == nullptr && q.state == 1 && g_nplan < kMaxPlans) p = &g_plan[g_nplan++];
  if (p != nullptr) {
    FreeOnChip(p);                              // a second AllocateTensors
    *p = q;
  } else {
    FreeOnChip(&q);
  }
}

int LayerNormEval(TfLiteContext* context, TfLiteNode* start) {
  // an earlier LayerNorm's y still going out (LN_KEEP): this node may read it
  if (npu::g_bgout) npu::BgOutWait();
  if (npu::g_bgout_err) {
    npu::g_bgout_err = false;
    return -1;
  }
  const Plan* p = npu::EwSupported(1) ? FindPlan(start) : nullptr;
  if (p == nullptr || p->state != 1) {
    AttnConstMaterialize();                     // a row left out: the node reads it
    return 0;
  }
  NPU_TRACE_CALL("LN", 1);
  const int st = Run(context, *p);
  NPU_TRACE_CALL("LN", 0);
  if (st == 0) AttnConstMaterialize();          // run unfused: the ADD reads its inputs
  if (st == 1) {
    // the nodes after the start one
    const int first = p->res ? 0 : 1;
    FuseSkipSet(p->node + first, kSteps - first);
    ++g_fused;
    if (p->onchip) ++g_onchip;
  }
  return st;
}

bool LayerNormRowLocal(const TfLiteNode* rsqrt) {
  for (int k = 0; k < g_nplan; ++k)
    if (g_plan[k].state == 1 && g_plan[k].onchip && g_plan[k].node[4] == rsqrt) return true;
  return false;
}

int layer_norm_fused_count(void) { return g_fused; }
int layer_norm_onchip_count(void) { return g_onchip; }
