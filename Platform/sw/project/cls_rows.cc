// CLS-only rows (cls_rows.h): which tensors are read at row 0 only.
//
// The analysis reads the graph only (the model's operators, tensor shapes,
// constants and the nodes' builtin parameters) plus which LayerNorms are
// fused with their RSQRT input in range (layer_norm_npu.cc). It runs once,
// after the last FC's Prepare (or at the first query after a reset), so the
// Eval only looks up one byte per query.
#ifndef CLS_ROWS
#define CLS_ROWS 1
#endif
#include "cls_rows.h"

#include <stdint.h>
#include <string.h>

#include "graph_fuse.h"
#include "layer_norm_npu.h"
#include "tensorflow/lite/c/builtin_op_data.h"

namespace {

enum : uint8_t { kNone = 0, kRow0 = 1, kAll = 2 };   // rows the readers need
constexpr int kMaxTensors = 4096;
constexpr int kMaxRank = 8;
uint8_t g_need[kMaxTensors];
int g_nt = 0;          // tensors analysed (0: none, every query false)
bool g_valid = false;
int g_row0 = 0;

// rows R of an [1, .., 1, R, X] tensor (rank >= 2), else -1
int Rows(const GraphView& g, int t) {
  if (t < 0 || t >= g_nt) return -1;
  const flatbuffers::Vector<int32_t>* s = g.sg->tensors()->Get(t)->shape();
  if (s == nullptr || s->size() < 2) return -1;
  const int n = (int)s->size();
  for (int i = 0; i < n - 2; ++i)
    if (s->Get(i) != 1) return -1;
  return s->Get(n - 2);
}

int Rank(const GraphView& g, int t) {
  if (t < 0 || t >= g_nt) return -1;
  const flatbuffers::Vector<int32_t>* s = g.sg->tensors()->Get(t)->shape();
  return s == nullptr ? -1 : (int)s->size();
}

// the int32 constant values of tensor t into v (at most n): count, or -1
int ConstI32(const GraphView& g, int t, int32_t* v, int n) {
  if (t < 0 || t >= g_nt || !IsConstTensor(g, t)) return -1;
  const tflite::Tensor* tt = g.sg->tensors()->Get(t);
  if (tt->type() != tflite::TensorType_INT32) return -1;
  const flatbuffers::Vector<uint8_t>* d = g.model->buffers()->Get(tt->buffer())->data();
  const int k = (int)(d->size() / 4);
  if (k > n) return -1;
  memcpy(v, d->data(), (size_t)k * 4);
  return k;
}

void Need(int t, uint8_t v) {
  if (t >= 0 && t < g_nt && g_need[t] < v) g_need[t] = v;
}

// STRIDED_SLICE node i reads only row 0 of its [1, .., R, C] input: R, else -1
// (begin 0 on the row axis, and that axis shrunk or ended at 1; positive
// stride; no ellipsis / new axis)
int SliceRow0(const GraphView& g, int i) {
  const TfLiteNode& n = g.nar[i].node;
  if (n.inputs == nullptr || n.inputs->size != 4 || n.builtin_data == nullptr) return -1;
  const TfLiteStridedSliceParams* p = static_cast<const TfLiteStridedSliceParams*>(n.builtin_data);
  const int in = n.inputs->data[0];
  const int R = Rows(g, in), rank = Rank(g, in);
  if (R < 1 || rank > kMaxRank) return -1;
  int32_t b[kMaxRank], e[kMaxRank], s[kMaxRank];
  if (ConstI32(g, n.inputs->data[1], b, kMaxRank) != rank ||
      ConstI32(g, n.inputs->data[2], e, kMaxRank) != rank ||
      ConstI32(g, n.inputs->data[3], s, kMaxRank) != rank)
    return -1;
  const int ax = rank - 2;
  if (p->ellipsis_mask != 0 || p->new_axis_mask != 0 || s[ax] < 1) return -1;
  const int b0 = ((p->begin_mask >> ax) & 1) ? 0 : b[ax];
  if (b0 != 0) return -1;
  if ((p->shrink_axis_mask >> ax) & 1) return R;
  if ((p->end_mask >> ax) & 1) return -1;     // to the last row
  return e[ax] == 1 ? R : -1;
}

// MEAN node over its input's last axis only
bool MeanLastAxis(const GraphView& g, const TfLiteNode& n) {
  if (n.inputs == nullptr || n.inputs->size != 2) return false;
  const int rank = Rank(g, n.inputs->data[0]);
  int32_t ax[kMaxRank];
  const int k = ConstI32(g, n.inputs->data[1], ax, kMaxRank);
  if (rank < 1 || k < 1) return false;
  for (int j = 0; j < k; ++j)
    if ((ax[j] < 0 ? ax[j] + rank : ax[j]) != rank - 1) return false;
  return true;
}

void Build(TfLiteContext* context) {
  g_valid = true;
  g_nt = 0;
  g_row0 = 0;
  GraphView g;
  if (!CLS_ROWS || !GetGraphView(context, &g) || g.sg->tensors() == nullptr) return;
  const int nt = (int)g.sg->tensors()->size();
  if (nt > kMaxTensors) return;
  g_nt = nt;
  memset(g_need, kNone, (size_t)nt);
  if (g.sg->outputs() != nullptr)
    for (unsigned k = 0; k < g.sg->outputs()->size(); ++k) Need(g.sg->outputs()->Get(k), kAll);

  // the seed: the first STRIDED_SLICE that reads row 0 alone
  int seed = -1, R = -1;
  for (int i = 0; i < g.nops && seed < 0; ++i) {
    if (NodeCode(g, i) != tflite::BuiltinOperator_STRIDED_SLICE) continue;
    const int r = SliceRow0(g, i);
    if (r > 1) {
      seed = i;
      R = r;
    }
  }

  // backward (the nodes are in execution order): every reader of a node's
  // outputs is done before the node
  for (int i = g.nops - 1; i >= 0; --i) {
    const TfLiteNode& n = g.nar[i].node;
    const TfLiteIntArray* in = n.inputs;
    const TfLiteIntArray* out = n.outputs;
    if (in == nullptr) continue;
    if (i == seed) {
      Need(in->data[0], kRow0);
      for (int k = 1; k < in->size; ++k) Need(in->data[k], kAll);
      continue;
    }
    uint8_t req = kNone;
    if (out != nullptr)
      for (int k = 0; k < out->size; ++k) {
        const int t = out->data[k];
        if (t >= 0 && t < g_nt && g_need[t] > req) req = g_need[t];
      }
    const bool local = seed >= 0 && req == kRow0 && out != nullptr && out->size == 1 &&
                       Rows(g, out->data[0]) == R;
    if (local) {
      switch (NodeCode(g, i)) {
        case tflite::BuiltinOperator_FULLY_CONNECTED:
          if (Rows(g, in->data[0]) == R) {
            Need(in->data[0], kRow0);
            for (int k = 1; k < in->size; ++k) Need(in->data[k], kAll);
            continue;
          }
          break;
        case tflite::BuiltinOperator_RSQRT:
          if (!LayerNormRowLocal(&n)) break;
          // fall through: one input, row r from row r
        case tflite::BuiltinOperator_ADD:
        case tflite::BuiltinOperator_SUB:
        case tflite::BuiltinOperator_MUL:
        case tflite::BuiltinOperator_SQUARED_DIFFERENCE:
          for (int k = 0; k < in->size; ++k)
            Need(in->data[k], Rows(g, in->data[k]) == R ? kRow0 : kAll);
          continue;
        case tflite::BuiltinOperator_MEAN:
          if (Rows(g, in->data[0]) == R && MeanLastAxis(g, n)) {
            Need(in->data[0], kRow0);
            Need(in->data[1], kAll);
            continue;
          }
          break;
        default:
          break;
      }
    }
    for (int k = 0; k < in->size; ++k) Need(in->data[k], kAll);
  }
  for (int t = 0; t < g_nt; ++t)
    if (g_need[t] == kRow0) ++g_row0;
}

}  // namespace

void ClsRowsReset(void) { g_valid = false; }

void ClsRowsBuild(TfLiteContext* context) {
  if (!g_valid) Build(context);
}

bool ClsRow0(TfLiteContext* context, int t) {
  if (!g_valid) Build(context);
  return t >= 0 && t < g_nt && g_need[t] == kRow0;
}

int cls_rows_tensors(void) { return g_row0; }
