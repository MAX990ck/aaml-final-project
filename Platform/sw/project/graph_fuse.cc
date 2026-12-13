// Skip set and graph helpers of the fused kernels (graph_fuse.h).
#include "graph_fuse.h"

#include "data_move_npu.h"
#include "tensorflow/lite/micro/micro_context.h"

namespace {
constexpr int kMaxSkip = 32;   // a constant attention adds up to 16 (attn_fuse.cc)
const TfLiteNode* g_skip[kMaxSkip];
int g_nskip = 0;
}  // namespace

void FuseSkipSet(const TfLiteNode* const* nodes, int n) {
  g_nskip = 0;
  for (int k = 0; k < n && k < kMaxSkip; ++k) g_skip[g_nskip++] = nodes[k];
}

void FuseSkipAdd(const TfLiteNode* const* nodes, int n) {
  // into a free slot (one FuseSkip took), else at the end
  for (int k = 0; k < n; ++k) {
    int i = 0;
    while (i < g_nskip && g_skip[i] != nullptr) ++i;
    if (i == g_nskip) {
      if (g_nskip == kMaxSkip) continue;        // cannot happen: at most a few pending
      ++g_nskip;
    }
    g_skip[i] = nodes[k];
  }
}

bool FuseSkipHas(const TfLiteNode* node) {
  for (int k = 0; k < g_nskip; ++k)
    if (g_skip[k] == node) return true;
  return false;
}

bool FuseSkip(const TfLiteNode* node) {
  for (int k = 0; k < g_nskip; ++k) {
    if (g_skip[k] == node) {
      g_skip[k] = nullptr;
      return true;
    }
  }
  return false;
}

bool GetGraphView(TfLiteContext* context, GraphView* g) {
  g->model = data_move_model();
  if (g->model == nullptr) return false;
  tflite::MicroGraph& graph = tflite::GetMicroContext(context)->graph();
  const int sgi = graph.GetCurrentSubgraphIndex();
  g->sg = g->model->subgraphs()->Get(sgi);
  if (g->sg == nullptr || g->sg->operators() == nullptr) return false;
  g->nops = (int)g->sg->operators()->size();
  g->nar = graph.GetAllocations()[sgi].node_and_registrations;
  return g->nar != nullptr;
}

int NodeIndex(const GraphView& g, const TfLiteNode* node) {
  // the nodes sit in one array (node_and_registrations): the index from the
  // address, no walk (a walk cost about 10 cycles a node, per Eval)
  const char* p = reinterpret_cast<const char*>(node);
  const char* p0 = reinterpret_cast<const char*>(&g.nar[0].node);
  if (p < p0) return -1;
  const uint32_t d = (uint32_t)(p - p0);
  const uint32_t i = d / (uint32_t)sizeof(tflite::NodeAndRegistration);
  if (i >= (uint32_t)g.nops || &g.nar[i].node != node) return -1;
  return (int)i;
}

int NodeCode(const GraphView& g, int i) {
  if (i < 0 || i >= g.nops || g.nar[i].registration == nullptr) return -1;
  return g.nar[i].registration->builtin_code;
}

bool OnlyReadBy(const GraphView& g, int t, int lo, int hi) {
  for (int j = 0; j < g.nops; ++j) {
    if (j >= lo && j <= hi) continue;
    const TfLiteIntArray* in = g.nar[j].node.inputs;
    if (in == nullptr) continue;
    for (int k = 0; k < in->size; ++k)
      if (in->data[k] == t) return false;
  }
  if (g.sg->outputs() != nullptr)
    for (unsigned k = 0; k < g.sg->outputs()->size(); ++k)
      if (g.sg->outputs()->Get(k) == t) return false;
  return true;
}

bool IsConstTensor(const GraphView& g, int t) {
  if (t < 0 || g.sg->tensors() == nullptr || t >= (int)g.sg->tensors()->size()) return false;
  const tflite::Buffer* b = g.model->buffers()->Get(g.sg->tensors()->Get(t)->buffer());
  return b != nullptr && b->data() != nullptr && b->data()->size() != 0;
}

int NodeOut(const TfLiteNode* n) {
  return (n->outputs != nullptr && n->outputs->size == 1) ? n->outputs->data[0] : -1;
}

int OtherInput(const TfLiteNode* n, int a) {
  if (n->inputs == nullptr || n->inputs->size != 2) return -1;
  if (n->inputs->data[0] == a) return n->inputs->data[1];
  if (n->inputs->data[1] == a) return n->inputs->data[0];
  return -1;
}
