// K split of the FFN's second FULLY_CONNECTED (ffn_ksplit.h).
#include "ffn_ksplit.h"

#include <string.h>

#include "cls_rows.h"
#include "graph_fuse.h"

#ifndef FFN_KSPLIT
#define FFN_KSPLIT 1
#endif

namespace {

constexpr int kMaxPairs = 8;
constexpr int kMaxN = 512, kMaxK = 2048, kMaxM = 128;

struct Pair {
  const TfLiteNode *up, *down;
  int M, K;
  bool chunked;                 // this Invoke's input is in K chunks
};

int g_pairs = 0;
int g_runs = 0;

#if FFN_KSPLIT && !defined(NPU_OFF)
Pair g_pair[kMaxPairs];
// cache-line aligned, so no line is shared with CPU data
alignas(64) int8_t g_w[kMaxPairs][kMaxN * kMaxK];
alignas(64) int32_t g_bias[kMaxPairs][kMaxN];
alignas(64) int8_t g_rows[kMaxM * kMaxK];        // KSplitRestore

Pair* Find(const TfLiteNode* node, bool up) {
  for (int i = 0; i < g_pairs; ++i)
    if ((up ? g_pair[i].up : g_pair[i].down) == node) return &g_pair[i];
  return nullptr;
}

// weights N x K -> tiles, bias with oa * row sums; false when it overflows
bool Pack(const npu::GemmJob& j, int8_t* w, int32_t* bias) {
  const int nk = j.K / NPU_KS_K;
  for (int n = 0; n < j.N; ++n) {
    const int8_t* row = j.b + n * j.ldb;
    int32_t sum = 0;
    for (int k = 0; k < j.K; ++k) sum += row[k];
    const int64_t b = (int64_t)j.bias[n] + (int64_t)j.oa * sum;
    if (b > INT32_MAX || b < INT32_MIN) return false;
    bias[n] = (int32_t)b;
    const int g = n / NPU_KS_N, r = n % NPU_KS_N;
    for (int c = 0; c < nk; ++c)
      memcpy(w + (g * nk + c) * (NPU_KS_N * NPU_KS_K) + r * NPU_KS_K, row + c * NPU_KS_K, NPU_KS_K);
  }
  npu::CacheClean(w, (uint32_t)(j.N * j.K));
  npu::CacheClean(bias, (uint32_t)(j.N * 4));
  return true;
}
#endif

}  // namespace

int ksplit_plans(void) { return g_pairs; }
int ksplit_runs(void) { return g_runs; }

#if FFN_KSPLIT && !defined(NPU_OFF)

void KSplitBuild(TfLiteContext* context, KSplitJob job) {
  g_pairs = 0;
  GraphView g;
  if (!GetGraphView(context, &g)) return;
  for (int i = 1; i < g.nops && g_pairs < kMaxPairs; ++i) {
    if (NodeCode(g, i) != tflite::BuiltinOperator_FULLY_CONNECTED ||
        NodeCode(g, i - 1) != tflite::BuiltinOperator_FULLY_CONNECTED)
      continue;
    const TfLiteNode *up = &g.nar[i - 1].node, *down = &g.nar[i].node;
    const int t = NodeOut(up);
    if (t < 0 || down->inputs->data[0] != t || !OnlyReadBy(g, t, i, i)) continue;
    if (!IsConstTensor(g, down->inputs->data[1])) continue;
    if (ClsRow0(context, t) || ClsRow0(context, NodeOut(down))) continue;
    npu::GemmJob u, d;
    if (!job(context, up, &u) || !job(context, down, &d)) continue;
    if (u.c_split != 0 || u.N != d.K || u.M != d.M || d.bias == nullptr || d.b_kxn) continue;
    if (d.M > kMaxM || d.K > kMaxK || d.N > kMaxN || !npu::KSplitOk(d.M, d.K, d.N, d.ob)) continue;
    if (!Pack(d, g_w[g_pairs], g_bias[g_pairs])) continue;
    g_pair[g_pairs++] = {up, down, d.M, d.K, false};
  }
}

bool KSplitUp(const TfLiteNode* node, npu::GemmJob* j) {
  const Pair* p = Find(node, true);
  if (p == nullptr || j->M != p->M) return false;
  j->ldc = NPU_KS_K;
  j->c_split = NPU_KS_K;
  j->c_split_stride = p->M * NPU_KS_K;
  return true;
}

void KSplitUpDone(const TfLiteNode* node, bool chunked) {
  Pair* p = Find(node, true);
  if (p != nullptr) p->chunked = chunked;
}

bool KSplitDown(const TfLiteNode* node, bool next, npu::GemmJob* j) {
  const Pair* p = Find(node, false);
  if (p == nullptr || j->M != p->M || !(next || p->chunked)) return false;
  const int i = (int)(p - g_pair);
  j->ksplit = true;
  j->b = g_w[i];
  j->bias = g_bias[i];
  if (!next) ++g_runs;
  return true;
}

void KSplitRestore(const TfLiteNode* node, int8_t* a) {
  Pair* p = Find(node, false);
  if (p == nullptr || !p->chunked) return;
  const int nk = p->K / NPU_KS_K;
  for (int c = 0; c < nk; ++c)
    for (int m = 0; m < p->M; ++m)
      memcpy(g_rows + m * p->K + c * NPU_KS_K, a + (c * p->M + m) * NPU_KS_K, NPU_KS_K);
  memcpy(a, g_rows, (size_t)(p->M * p->K));
  p->chunked = false;
}

#else

void KSplitBuild(TfLiteContext*, KSplitJob) {}
bool KSplitUp(const TfLiteNode*, npu::GemmJob*) { return false; }
void KSplitUpDone(const TfLiteNode*, bool) {}
bool KSplitDown(const TfLiteNode*, bool, npu::GemmJob*) { return false; }
void KSplitRestore(const TfLiteNode*, int8_t*) {}

#endif
