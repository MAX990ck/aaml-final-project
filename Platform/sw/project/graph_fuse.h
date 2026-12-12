#ifndef PLATFORM_SW_PROJECT_GRAPH_FUSE_H_
#define PLATFORM_SW_PROJECT_GRAPH_FUSE_H_

#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/micro/micro_graph.h"
#include "tensorflow/lite/schema/schema_generated.h"

// Shared by the fused kernels (layer_norm_npu.cc, attn_fuse.cc, the FC /
// BATCH_MATMUL output layouts): a fused kernel computes the output of several
// consecutive nodes at the first one, and the others return at once.
//
// Skip set: the nodes the last fused kernel computed for. FuseSkipSet
// replaces it; the Eval of every kernel that can be fused away calls
// FuseSkip first (MEAN, ADD, SUB, MUL, SQUARED_DIFFERENCE, RSQRT, RESHAPE,
// TRANSPOSE).
void FuseSkipSet(const TfLiteNode* const* nodes, int n);
// Adds nodes to the skip set (a fused kernel run inside another one).
void FuseSkipAdd(const TfLiteNode* const* nodes, int n);
bool FuseSkip(const TfLiteNode* node);
// The node is in the skip set (not taken out).
bool FuseSkipHas(const TfLiteNode* node);

// The current subgraph (needs data_move_set_model's model).
struct GraphView {
  const tflite::Model* model;
  const tflite::SubGraph* sg;
  const tflite::NodeAndRegistration* nar;
  int nops;
};
bool GetGraphView(TfLiteContext* context, GraphView* g);
// Index of a node of the subgraph, or -1.
int NodeIndex(const GraphView& g, const TfLiteNode* node);
// Builtin code of node i (-1 if none).
int NodeCode(const GraphView& g, int i);
// Tensor `t` is read only by nodes lo .. hi and is not a subgraph output.
bool OnlyReadBy(const GraphView& g, int t, int lo, int hi);
// Tensor `t` is a constant of the model.
bool IsConstTensor(const GraphView& g, int t);
// The single output of a node (-1 if not one output).
int NodeOut(const TfLiteNode* n);
// Binary node: inputs {a, other}; returns other (-1 if a is not an input).
int OtherInput(const TfLiteNode* n, int a);

#endif  // PLATFORM_SW_PROJECT_GRAPH_FUSE_H_
