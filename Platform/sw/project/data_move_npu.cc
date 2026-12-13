// RESHAPE / TRANSPOSE through the NPU (data_move_npu.h).
//
// Both are pure data movement, so the NPU's copy mode (NPU_EwCore COPY: the
// bytes go DDR -> A buffer -> DDR unchanged) gives the same output as TFLM's
// memcpy / reference transpose for any input. Prepare is TFLM's own; Eval
// takes the NPU path when it applies and otherwise (or on an NPU error)
// calls TFLM's Eval.
//
// RESHAPE alias: the bytes of a RESHAPE's output equal its input's, so the
// output tensor may simply point at the input's bytes, provided nothing
// overwrites them before the output's last reader. Checked once per node
// from the model graph (the arena layout is fixed, independent of the input
// data): the graph part in RESHAPE's Prepare (not timed), the part that needs
// the next node's Prepare and the tensor addresses at the first Eval (a few
// comparisons). All of:
//   - the next operator reads the output, and no later operator, and it is
//     not a subgraph output (so the output's only reader runs right after)
//   - that operator is FULLY_CONNECTED or TRANSPOSE (int8: no scratch
//     buffers), and either none of its outputs / intermediates overlaps the
//     input's bytes (the planner may reuse them once RESHAPE has read them)
//     or it reads all of its input before writing (the NPU paths: one A
//     load, FcNpuReadsInputFirst / TransposeReadsInputFirst; NPU errors are
//     AXI bus errors, which do not occur on the DDR range)
// Otherwise RESHAPE copies as before.
#include "data_move_npu.h"
#include "graph_fuse.h"
#include "layout_fuse.h"
#include "mask_const.h"

#include "fc_npu.h"

#include "npu_final.h"
#include "tensorflow/lite/kernels/internal/compatibility.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/micro_ops.h"
#include "tensorflow/lite/micro/memory_helpers.h"
#include "tensorflow/lite/micro/micro_allocator.h"
#include "tensorflow/lite/micro/micro_context.h"
#include "tensorflow/lite/micro/micro_graph.h"
#include "tensorflow/lite/micro/micro_utils.h"

namespace {

// below this many bytes the CPU copy is as fast as the NPU's fixed cost
constexpr int kMinBytes = 2048;

const TfLiteRegistration& BaseReshape() {
  static TfLiteRegistration reg = tflite::ops::micro::Register_RESHAPE();
  return reg;
}

const TfLiteRegistration& BaseTranspose() {
  static TfLiteRegistration reg = tflite::Register_TRANSPOSE();
  return reg;
}

const tflite::Model* g_model = nullptr;

size_t EvalBytes(const TfLiteEvalTensor* t) {
  size_t s = 0;
  if (t == nullptr || t->data.raw == nullptr || tflite::TfLiteTypeSizeOf(t->type, &s) != kTfLiteOk)
    return 0;
  return s * (size_t)tflite::ElementCount(*t->dims);
}

bool Overlap(const void* a, size_t na, const void* b, size_t nb) {
  const char* pa = static_cast<const char*>(a);
  const char* pb = static_cast<const char*>(b);
  return na != 0 && nb != 0 && pa < pb + nb && pb < pa + na;
}

bool HasTensor(const TfLiteIntArray* list, int idx) {
  if (list == nullptr) return false;
  for (int k = 0; k < list->size; ++k)
    if (list->data[k] == idx) return true;
  return false;
}

// TRANSPOSE node: takes TransposeEval's NPU path with the whole input in one
// A load (npu::Transpose0213 with out over in)
bool TransposeReadsInputFirst(TfLiteContext* context, const TfLiteNode* node) {
  if (!npu::EwSupported(1)) return false;
  const TfLiteEvalTensor* in = tflite::micro::GetEvalInput(context, node, 0);
  const TfLiteEvalTensor* perm = tflite::micro::GetEvalInput(context, node, 1);
  if (in == nullptr || perm == nullptr || perm->data.i32 == nullptr) return false;
  if (in->type != kTfLiteInt8 || in->dims->size != 4 || in->dims->data[0] != 1 ||
      perm->dims->size != 1 || perm->dims->data[0] != 4)
    return false;
  const int32_t* p = perm->data.i32;
  const int A = in->dims->data[1], B = in->dims->data[2], D = in->dims->data[3];
  return p[0] == 0 && p[1] == 2 && p[2] == 1 && p[3] == 3 && npu::EwSupported(D) &&
         A * B * D >= kMinBytes && A * B <= NPU_MAX_M &&
         B * ((D + 15) / 16) <= NPU_A_WORDS / 2 && A * B * ((D + 15) / 16) <= NPU_A_WORDS;
}

// The graph conditions above (Prepare: they need no tensor address and no
// later node's Prepare): the next node reads the output and no later node,
// it is not a subgraph output, and the next node is FULLY_CONNECTED or
// TRANSPOSE. Returns that node (or null).
const TfLiteNode* AliasCandidate(TfLiteContext* context, const TfLiteNode* node,
                                 int* next_code) {
  if (g_model == nullptr) return nullptr;
  tflite::MicroContext* mc = tflite::GetMicroContext(context);
  tflite::MicroGraph& graph = mc->graph();
  const int sg = graph.GetCurrentSubgraphIndex();
  const tflite::SubGraph* sgf = g_model->subgraphs()->Get(sg);
  if (sgf == nullptr || sgf->operators() == nullptr) return nullptr;
  const int nops = (int)sgf->operators()->size();
  const tflite::NodeAndRegistration* nar = graph.GetAllocations()[sg].node_and_registrations;
  int i = 0;
  while (i < nops && &nar[i].node != node) ++i;
  if (i + 1 >= nops) return nullptr;
  const int out_idx = node->outputs->data[0];
  const tflite::NodeAndRegistration& next = nar[i + 1];
  const int code = next.registration ? next.registration->builtin_code : -1;
  if (code != tflite::BuiltinOperator_FULLY_CONNECTED && code != tflite::BuiltinOperator_TRANSPOSE)
    return nullptr;
  if (!HasTensor(next.node.inputs, out_idx)) return nullptr;
  for (int j = i + 2; j < nops; ++j)
    if (HasTensor(nar[j].node.inputs, out_idx)) return nullptr;
  if (sgf->outputs() != nullptr)
    for (unsigned k = 0; k < sgf->outputs()->size(); ++k)
      if (sgf->outputs()->Get(k) == out_idx) return nullptr;
  *next_code = code;
  return &next.node;
}

// The rest (first Eval: the next node's Prepare and the tensor addresses):
// it reads its whole input first, or none of its outputs / intermediates
// overlaps the input's bytes.
bool CanAlias(TfLiteContext* context, const TfLiteNode* node, const TfLiteNode* next,
              int code) {
  tflite::MicroContext* mc = tflite::GetMicroContext(context);
  const TfLiteEvalTensor* in = mc->GetEvalTensor(node->inputs->data[0]);
  const size_t nb = EvalBytes(in);
  if (nb == 0) return false;
  const bool reads_first = code == tflite::BuiltinOperator_FULLY_CONNECTED
                               ? FcNpuReadsInputFirst(context, next)
                               : TransposeReadsInputFirst(context, next);
  if (reads_first) return true;
  const TfLiteIntArray* lists[2] = {next->outputs, next->intermediates};
  for (const TfLiteIntArray* l : lists) {
    if (l == nullptr) continue;
    for (int k = 0; k < l->size; ++k) {
      if (l->data[k] < 0) continue;
      const TfLiteEvalTensor* t = mc->GetEvalTensor(l->data[k]);
      if (t == nullptr || Overlap(in->data.raw, nb, t->data.raw, EvalBytes(t))) return false;
    }
  }
  return true;
}

// per RESHAPE node: 1 alias, 2 copy (the layout never changes), 3 candidate
// (Prepare's graph check passed; decided at the first Eval)
struct AliasMemo {
  const TfLiteNode* node;
  const TfLiteNode* next;
  int code;
  int state;
};
AliasMemo g_memo[64];
int g_nmemo = 0;

TfLiteStatus ReshapePrepare(TfLiteContext* context, TfLiteNode* node) {
  const TfLiteStatus st = BaseReshape().prepare(context, node);
  if (st != kTfLiteOk) return st;
  LayoutPrepareReshape(context, node);         // the end of BMM -> TRANSPOSE -> RESHAPE?
  int code = -1;
  const TfLiteNode* next = AliasCandidate(context, node, &code);
  for (int k = 0; k < g_nmemo; ++k)
    if (g_memo[k].node == node) {                // a second AllocateTensors
      g_memo[k] = AliasMemo{node, next, code, next ? 3 : 2};
      return kTfLiteOk;
    }
  if (g_nmemo < 64) g_memo[g_nmemo++] = AliasMemo{node, next, code, next ? 3 : 2};
  return kTfLiteOk;
}

int AliasState(TfLiteContext* context, const TfLiteNode* node) {
  for (int k = 0; k < g_nmemo; ++k) {
    AliasMemo& m = g_memo[k];
    if (m.node != node) continue;
    if (m.state == 3) m.state = CanAlias(context, node, m.next, m.code) ? 1 : 2;
    return m.state;
  }
  return 2;                                      // not prepared here: copy
}

TfLiteStatus ReshapeEval(TfLiteContext* context, TfLiteNode* node) {
  if (FuseSkip(node)) return kTfLiteOk;        // done by a fused kernel before it
  if (MaskConstStart(context, node)) return kTfLiteOk;   // a constant mask chain (mask_const.h)
  const TfLiteEvalTensor* in = tflite::micro::GetEvalInput(context, node, 0);
  TfLiteEvalTensor* out = tflite::micro::GetEvalOutput(context, node, 0);
  if (in->data.raw != out->data.raw && AliasState(context, node) == 1) {
    out->data.raw = in->data.raw;              // the reader takes the input's bytes
    return kTfLiteOk;
  }
  size_t bytes = 0;
  if (in->data.raw != out->data.raw && tflite::TfLiteTypeSizeOf(in->type, &bytes) == kTfLiteOk) {
    bytes *= tflite::ElementCount(*in->dims);
    if (bytes >= (size_t)kMinBytes && npu::Copy(in->data.raw, out->data.raw, (uint32_t)bytes))
      return kTfLiteOk;
  }
  return BaseReshape().invoke(context, node);
}

TfLiteStatus TransposeEval(TfLiteContext* context, TfLiteNode* node) {
  if (FuseSkip(node)) return kTfLiteOk;        // done by a fused kernel before it
  const TfLiteEvalTensor* in = tflite::micro::GetEvalInput(context, node, 0);
  const TfLiteEvalTensor* perm = tflite::micro::GetEvalInput(context, node, 1);
  TfLiteEvalTensor* out = tflite::micro::GetEvalOutput(context, node, 0);
  if (in->type == kTfLiteInt8 && in->dims->size == 4 && perm->dims->size == 1 &&
      perm->dims->data[0] == 4 && in->dims->data[0] == 1) {
    const int32_t* p = perm->data.i32;
    const int A = in->dims->data[1], B = in->dims->data[2], D = in->dims->data[3];
    if (p[0] == 0 && p[1] == 2 && p[2] == 1 && p[3] == 3 && A * B * D >= kMinBytes &&
        npu::Transpose0213(tflite::micro::GetTensorData<int8_t>(in),
                           tflite::micro::GetTensorData<int8_t>(out), A, B, D))
      return kTfLiteOk;
  }
  return BaseTranspose().invoke(context, node);
}

}  // namespace

TfLiteRegistration Register_RESHAPE_NPU() {
  TfLiteRegistration r = BaseReshape();
  r.prepare = ReshapePrepare;
  r.invoke = ReshapeEval;
  return r;
}

void data_move_set_model(const tflite::Model* model) { g_model = model; }

const tflite::Model* data_move_model(void) { return g_model; }

int data_move_alias_count(void) {
  int n = 0;
  for (int k = 0; k < g_nmemo; ++k) n += g_memo[k].state == 1;
  return n;
}

namespace {
TfLiteStatus TransposePrepare(TfLiteContext* context, TfLiteNode* node) {
  const TfLiteStatus st = BaseTranspose().prepare(context, node);
  if (st == kTfLiteOk) LayoutPrepareTranspose(context, node);   // FC -> RESHAPE -> TRANSPOSE?
  return st;
}
}  // namespace

TfLiteRegistration Register_TRANSPOSE_NPU() {
  TfLiteRegistration r = BaseTranspose();
  r.prepare = TransposePrepare;
  r.invoke = TransposeEval;
  return r;
}

// ---- GATHER (axis 0, batch_dims 0) of int8 rows through the NPU: one
// LOAD_A per index (the row at A word i * dw, async: the loads stream back
// to back) and one COPY of all the rows (dense output). The rows are model
// constants (the table is cleaned once in Prepare); indices out of range, or
// anything else, go to TFLM's kernel.
namespace {

const TfLiteRegistration& BaseGather() {
  static TfLiteRegistration reg = tflite::Register_GATHER();
  return reg;
}

TfLiteStatus GatherPrepare(TfLiteContext* context, TfLiteNode* node) {
  const TfLiteStatus st = BaseGather().prepare(context, node);
  if (st != kTfLiteOk || !npu::EwSupported(1)) return st;
  tflite::MicroContext* mc = tflite::GetMicroContext(context);
  TfLiteTensor* in = mc->AllocateTempInputTensor(node, 0);
  if (in != nullptr && in->type == kTfLiteInt8 && in->data.data != nullptr &&
      in->allocation_type == kTfLiteMmapRo)
    npu::CacheClean(in->data.data, (uint32_t)in->bytes);
  if (in != nullptr) mc->DeallocateTempTfLiteTensor(in);
  return st;
}

// true: done on the NPU
bool GatherNpu(TfLiteContext* context, TfLiteNode* node) {
  const auto* params = reinterpret_cast<const TfLiteGatherParams*>(node->builtin_data);
  const TfLiteEvalTensor* in = tflite::micro::GetEvalInput(context, node, 0);
  const TfLiteEvalTensor* idx = tflite::micro::GetEvalInput(context, node, 1);
  TfLiteEvalTensor* out = tflite::micro::GetEvalOutput(context, node, 0);
  if (params == nullptr || in == nullptr || idx == nullptr || out == nullptr ||
      in->type != kTfLiteInt8 || out->type != kTfLiteInt8 || idx->type != kTfLiteInt32 ||
      in->dims->size < 2 || params->batch_dims != 0 ||
      (params->axis != 0 && params->axis != -in->dims->size))
    return false;
  const int rows_in = in->dims->data[0];
  int D = 1;
  for (int k = 1; k < in->dims->size; ++k) D *= in->dims->data[k];
  const int n = tflite::ElementCount(*idx->dims);
  if (n < 1 || D < 1 || !npu::EwSupported(D) || n * D > (1 << 20)) return false;
  const int32_t* ix = idx->data.i32;
  for (int i = 0; i < n; ++i)
    if (ix[i] < 0 || ix[i] >= rows_in) return false;
  const int dw = (D + 15) / 16;
  const int rc = NPU_A_WORDS / dw < NPU_MAX_M ? NPU_A_WORDS / dw : NPU_MAX_M;
  if (rc < 1) return false;
  const int8_t* src = static_cast<const int8_t*>(in->data.data);
  int8_t* dst = static_cast<int8_t*>(out->data.data);
  npu::CacheFlush(dst, (uint32_t)(n * D));
  uint32_t r = 0;
  for (int i0 = 0; i0 < n && r == 0; i0 += rc) {
    const int nr = n - i0 < rc ? n - i0 : rc;
    r |= NPU_CMD(NPU_SET_SHAPE, 1u, (16u << 16) | (uint32_t)D);
    r |= NPU_CMD(NPU_SET_STRIDE, 0u, 0u);
    for (int i = 0; i < nr && r == 0; ++i)
      r |= NPU_CMD(NPU_LOAD_A, (uintptr_t)(src + (size_t)ix[i0 + i] * D),
                   NPU_A_BASE(i * dw) | NPU_A_ASYNC);
    r |= npu::EwRun(NPU_EWM_COPY, nr, D, 0, NPU_EW_CSTEP | (uint32_t)dw, 0, 0u,
                    dst + (size_t)i0 * D, 0);
  }
  return r == 0;
}

TfLiteStatus GatherEval(TfLiteContext* context, TfLiteNode* node) {
  if (GatherNpu(context, node)) return kTfLiteOk;
  return BaseGather().invoke(context, node);
}

}  // namespace

TfLiteRegistration Register_GATHER_NPU() {
  TfLiteRegistration r = BaseGather();
  r.prepare = GatherPrepare;
  r.invoke = GatherEval;
  return r;
}
