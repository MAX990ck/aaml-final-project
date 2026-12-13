// Constant attention mask (mask_const.h).
//
// Exactness: the output of the chain is computed per element from the
// QUANTIZE element at its place by the nodes' own Prepare-time tables
// (EwNodeApply, bit-exact with TFLM's ADD / SUB / MUL), and Prepare checked
// all 256 values QUANTIZE can output (its output is clamped to int8 for any
// float input, and the CAST of any int32 is a float). So writing that one
// value is what the chain writes, for any attention_mask.
//
// Memory: the value is written at the first node's Eval, before the chain's
// last node would have run. Only tensors whose lifetime ends inside the
// skipped nodes (their own intermediates, the graph input they read) can
// share the output tensor's bytes there, and nothing reads them again.
#ifndef MASK_CONST
#define MASK_CONST 1
#endif
#include "mask_const.h"

#include <string.h>

#include "graph_fuse.h"
#include "elementwise_lut.h"
#include "npu_final.h"
#include "tensorflow/lite/micro/kernels/micro_ops.h"
#include "tensorflow/lite/micro/micro_context.h"

namespace {

constexpr int kMaxChain = 8;          // ADD / SUB / MUL nodes after the QUANTIZE
constexpr int kMaxNodes = 16;         // nodes skipped
constexpr int kMaxPlans = 4;

struct Plan {
  int t;                              // the chain's output tensor
  int8_t v;                           // its value
  int n;                              // its elements
  const TfLiteNode* first;            // writes v, skips the rest
  const TfLiteNode* skip[kMaxNodes];
  int nskip;
};

Plan g_plan[kMaxPlans];
int g_nplan = 0;
bool g_valid = false;
int g_runs = 0;

int Elements(const GraphView& g, int t) {
  const flatbuffers::Vector<int32_t>* s = g.sg->tensors()->Get(t)->shape();
  int n = 1;
  if (s != nullptr)
    for (unsigned k = 0; k < s->size(); ++k) n *= s->Get(k);
  return n;
}

bool IsInt8(const GraphView& g, int t) {
  return t >= 0 && t < (int)g.sg->tensors()->size() &&
         g.sg->tensors()->Get(t)->type() == tflite::TensorType_INT8;
}

bool IsOutput(const GraphView& g, int t) {
  if (g.sg->outputs() == nullptr) return false;
  for (unsigned k = 0; k < g.sg->outputs()->size(); ++k)
    if (g.sg->outputs()->Get(k) == t) return true;
  return false;
}

bool Reads(const TfLiteNode& n, int t) {
  if (n.inputs == nullptr) return false;
  for (int k = 0; k < n.inputs->size; ++k)
    if (n.inputs->data[k] == t) return true;
  return false;
}

int Producer(const GraphView& g, int t) {
  for (int j = 0; j < g.nops; ++j) {
    const TfLiteIntArray* o = g.nar[j].node.outputs;
    if (o == nullptr) continue;
    for (int k = 0; k < o->size; ++k)
      if (o->data[k] == t) return j;
  }
  return -1;
}

bool InSet(const int* s, int n, int x) {
  for (int k = 0; k < n; ++k)
    if (s[k] == x) return true;
  return false;
}

// every output of node j is read only by nodes of the set (and is not a
// subgraph output), except tensor `keep`
bool OutputsOnlyIn(const GraphView& g, int j, const int* s, int n, int keep) {
  const TfLiteIntArray* o = g.nar[j].node.outputs;
  if (o == nullptr) return false;
  for (int k = 0; k < o->size; ++k) {
    const int t = o->data[k];
    if (t == keep) continue;
    if (IsOutput(g, t)) return false;
    for (int r = 0; r < g.nops; ++r)
      if (!InSet(s, n, r) && Reads(g.nar[r].node, t)) return false;
  }
  return true;
}

bool Skippable(int code) {
  return code == tflite::BuiltinOperator_RESHAPE || code == tflite::BuiltinOperator_CAST ||
         code == tflite::BuiltinOperator_QUANTIZE || code == tflite::BuiltinOperator_ADD ||
         code == tflite::BuiltinOperator_SUB || code == tflite::BuiltinOperator_MUL;
}

// the plan of the QUANTIZE node qi, if its chain is constant
bool Match(const GraphView& g, int qi, Plan* p) {
  const int q = NodeOut(&g.nar[qi].node);
  if (!IsInt8(g, q)) return false;
  // the chain: one reader each, ADD / SUB / MUL with a one-element constant
  int idx[kMaxChain];
  EwNodeInfo ew[kMaxChain];
  bool cur_first[kMaxChain];
  int8_t cv[kMaxChain];
  int nc = 0, cur = q;
  while (nc < kMaxChain && !IsOutput(g, cur)) {
    int rd = -1, nrd = 0;
    for (int j = 0; j < g.nops; ++j)
      if (Reads(g.nar[j].node, cur)) {
        rd = j;
        ++nrd;
      }
    if (nrd != 1) break;
    const int code = NodeCode(g, rd);
    if (code != tflite::BuiltinOperator_ADD && code != tflite::BuiltinOperator_SUB &&
        code != tflite::BuiltinOperator_MUL)
      break;
    const TfLiteNode& n = g.nar[rd].node;
    const int other = OtherInput(&n, cur), out = NodeOut(&n);
    if (other < 0 || other == cur || !IsConstTensor(g, other) || !IsInt8(g, other) ||
        Elements(g, other) != 1 || !IsInt8(g, out) || Elements(g, out) != Elements(g, q))
      break;
    if (!EwBinaryNodeInfo(g.nar[rd].registration, &n, &ew[nc])) break;
    const tflite::Tensor* ot = g.sg->tensors()->Get(other);
    cv[nc] = static_cast<int8_t>(g.model->buffers()->Get(ot->buffer())->data()->Get(0));
    cur_first[nc] = n.inputs->data[0] == cur;
    idx[nc++] = rd;
    cur = out;
  }
  if (nc == 0) return false;
  // all 256 QUANTIZE bytes give one value
  int8_t v0 = 0;
  for (int b = -128; b < 128; ++b) {
    int8_t x = (int8_t)b;
    for (int k = 0; k < nc; ++k)
      x = cur_first[k] ? EwNodeApply(ew[k], x, cv[k]) : EwNodeApply(ew[k], cv[k], x);
    if (b == -128) v0 = x;
    else if (x != v0) return false;
  }
  // the nodes to skip: the QUANTIZE, the chain, and back from them every
  // producer whose outputs only these nodes read
  int s[kMaxNodes], ns = 0;
  s[ns++] = qi;
  for (int k = 0; k < nc; ++k) s[ns++] = idx[k];
  for (int k = 0; k < ns - 1; ++k)              // the chain's tensors: read by the next node only
    if (!OutputsOnlyIn(g, s[k], s, ns, -1)) return false;
  if (!OutputsOnlyIn(g, s[ns - 1], s, ns, cur)) return false;
  for (bool grew = true; grew;) {
    grew = false;
    for (int k = 0; k < ns && ns < kMaxNodes; ++k) {
      const TfLiteIntArray* in = g.nar[s[k]].node.inputs;
      for (int m = 0; in != nullptr && m < in->size && ns < kMaxNodes; ++m) {
        const int pj = in->data[m] < 0 ? -1 : Producer(g, in->data[m]);
        if (pj < 0 || InSet(s, ns, pj)) continue;
        s[ns] = pj;                             // try it in the set
        if (OutputsOnlyIn(g, pj, s, ns + 1, -1)) {
          ++ns;
          grew = true;
        }
      }
    }
  }
  // the first runs MaskConstStart, the others FuseSkip
  int f = 0;
  for (int k = 1; k < ns; ++k)
    if (s[k] < s[f]) f = k;
  const int fc = NodeCode(g, s[f]);
  if (fc != tflite::BuiltinOperator_RESHAPE && fc != tflite::BuiltinOperator_CAST &&
      fc != tflite::BuiltinOperator_QUANTIZE)
    return false;
  for (int k = 0; k < ns; ++k)
    if (!Skippable(NodeCode(g, s[k]))) return false;
  p->t = cur;
  p->v = v0;
  p->n = Elements(g, cur);
  p->first = &g.nar[s[f]].node;
  p->nskip = 0;
  for (int k = 0; k < ns; ++k)
    if (k != f) p->skip[p->nskip++] = &g.nar[s[k]].node;
  return true;
}

void Build(TfLiteContext* context) {
  g_valid = true;
  g_nplan = 0;
  GraphView g;
  if (!MASK_CONST || !GetGraphView(context, &g) || g.sg->tensors() == nullptr) return;
  for (int i = 0; i < g.nops && g_nplan < kMaxPlans; ++i)
    if (NodeCode(g, i) == tflite::BuiltinOperator_QUANTIZE && Match(g, i, &g_plan[g_nplan]))
      ++g_nplan;
}

TfLiteRegistration& CastRef() {
  static TfLiteRegistration r = tflite::Register_CAST();
  return r;
}

TfLiteRegistration& QuantizeRef() {
  static TfLiteRegistration r = tflite::Register_QUANTIZE();
  return r;
}

TfLiteStatus CastEval(TfLiteContext* context, TfLiteNode* node) {
  if (FuseSkip(node)) return kTfLiteOk;
  if (MaskConstStart(context, node)) return kTfLiteOk;
  return CastRef().invoke(context, node);
}

TfLiteStatus QuantizePrepare(TfLiteContext* context, TfLiteNode* node) {
  MaskConstReset();
  return QuantizeRef().prepare(context, node);
}

TfLiteStatus QuantizeEval(TfLiteContext* context, TfLiteNode* node) {
  if (FuseSkip(node)) return kTfLiteOk;
  if (MaskConstStart(context, node)) return kTfLiteOk;
  return QuantizeRef().invoke(context, node);
}

}  // namespace

void MaskConstReset(void) { g_valid = false; }

void MaskConstBuild(TfLiteContext* context) {
  if (!g_valid) Build(context);
}

bool MaskConstValue(TfLiteContext* context, int t, int8_t* v) {
  if (!g_valid) Build(context);
  for (int k = 0; k < g_nplan; ++k)
    if (g_plan[k].t == t) {
      *v = g_plan[k].v;
      return true;
    }
  return false;
}

bool MaskConstStart(TfLiteContext* context, const TfLiteNode* node) {
  for (int k = 0; k < g_nplan; ++k) {
    const Plan& p = g_plan[k];
    if (p.first != node) continue;
    int8_t* d = static_cast<int8_t*>(
        tflite::GetMicroContext(context)->GetEvalTensor(p.t)->data.data);
    memset(d, p.v, (size_t)p.n);
    npu::CacheClean(d, (uint32_t)p.n);           // the NPU reads it (attention chains)
    FuseSkipAdd(p.skip, p.nskip);
    ++g_runs;
    return true;
  }
  return false;
}

TfLiteRegistration Register_CAST_MASK() {
  TfLiteRegistration r = tflite::Register_CAST();
  r.invoke = CastEval;
  return r;
}

TfLiteRegistration Register_QUANTIZE_MASK() {
  TfLiteRegistration r = tflite::Register_QUANTIZE();
  r.prepare = QuantizePrepare;
  r.invoke = QuantizeEval;
  return r;
}

int mask_const_plans(void) { return g_nplan; }
int mask_const_count(void) { return g_runs; }
