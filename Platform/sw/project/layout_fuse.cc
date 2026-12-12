// Head transposes folded into the GEMM output (layout_fuse.h).
//
// Graph checks (Prepare, once): the three nodes in a row, the TRANSPOSE perm
// a constant (0, 2, 1, 3), the two intermediate tensors read by nothing else
// and not subgraph outputs, and the shapes as in the header (D and N
// multiples of 16 for the NPU tiles).
// Address checks (each Eval, a few compares): the final tensor's bytes must
// not overlap the GEMM's inputs unless the GEMM reads them all first (the FC
// NPU path with one A load); the other tensors live at the GEMM's time are
// kept apart from the final tensor by the arena planner, except the GEMM's
// inputs and the two unwritten intermediates.
#include "layout_fuse.h"

#include <string.h>

#include "graph_fuse.h"
#include "tensorflow/lite/micro/micro_context.h"

namespace {

struct Form {
  const TfLiteNode* gemm;       // key
  const TfLiteNode* next[2];    // the RESHAPE / TRANSPOSE nodes
  int t_final;                  // T or R
  int t_in;                     // FC: its input x
  int A, B, D;                  // FC: T [B][A][D];  BMM: R [A = M][B = H][D = N]
  bool bmm;
  // BMM: R's only reader, a FULLY_CONNECTED right after the RESHAPE (or null):
  // when R overlaps the BMM inputs, the heads write a scratch buffer instead
  // and that FC reads it (LayoutFcInput)
  const TfLiteNode* reader;
};

// the context form's result when R itself cannot take it (R over the
// attention probabilities): written by the BMM, read by R's FC (in DDR, 16
// byte aligned; the NPU writes and reads it, the CPU only on a fallback)
constexpr uint32_t kScratch = 128 * 1024;
int8_t g_scratch[kScratch] __attribute__((aligned(64)));
struct Redirect {
  const TfLiteNode* bmm;        // the BMM that wrote it (armed at LayoutDone)
  const TfLiteNode* reader;
  int tensor;                   // R
  uint32_t n;
  bool armed;
} g_redirect = {nullptr, nullptr, -1, 0, false};

constexpr int kMaxForms = 64;
Form g_form[kMaxForms];
int g_nform = 0;
int g_fused = 0;

bool Perm0213(TfLiteContext* context, const GraphView& g, const TfLiteNode* tr) {
  if (tr->inputs == nullptr || tr->inputs->size != 2 || !IsConstTensor(g, tr->inputs->data[1]))
    return false;
  const TfLiteEvalTensor* p = tflite::GetMicroContext(context)->GetEvalTensor(tr->inputs->data[1]);
  if (p == nullptr || p->type != kTfLiteInt32 || p->dims->size != 1 || p->dims->data[0] != 4)
    return false;
  const int32_t* v = p->data.i32;
  return v[0] == 0 && v[1] == 2 && v[2] == 1 && v[3] == 3;
}

const TfLiteEvalTensor* Eval(TfLiteContext* context, int t) {
  return tflite::GetMicroContext(context)->GetEvalTensor(t);
}

int Count(const TfLiteEvalTensor* t) {
  int n = 1;
  for (int k = 0; k < t->dims->size; ++k) n *= t->dims->data[k];
  return n;
}

void Keep(const Form& f) {
  for (int k = 0; k < g_nform; ++k)
    if (g_form[k].gemm == f.gemm) {               // a second AllocateTensors
      g_form[k] = f;
      return;
    }
  if (g_nform < kMaxForms) g_form[g_nform++] = f;
}

const Form* Find(const TfLiteNode* gemm) {
  for (int k = 0; k < g_nform; ++k)
    if (g_form[k].gemm == gemm) return &g_form[k];
  return nullptr;
}

bool Overlap(const void* a, uint32_t na, const void* b, uint32_t nb) {
  const char* pa = static_cast<const char*>(a);
  const char* pb = static_cast<const char*>(b);
  return na && nb && pa < pb + nb && pb < pa + na;
}

}  // namespace

void LayoutPrepareTranspose(TfLiteContext* context, const TfLiteNode* transpose) {
  GraphView g;
  if (!GetGraphView(context, &g)) return;
  const int i = NodeIndex(g, transpose) - 2;     // the FC
  if (i < 0 || NodeCode(g, i) != tflite::BuiltinOperator_FULLY_CONNECTED ||
      NodeCode(g, i + 1) != tflite::BuiltinOperator_RESHAPE)
    return;
  const TfLiteNode* fc = &g.nar[i].node;
  const TfLiteNode* rs = &g.nar[i + 1].node;
  const int tf = NodeOut(fc), tr = NodeOut(rs), tt = NodeOut(transpose);
  if (tf < 0 || tr < 0 || tt < 0 || rs->inputs == nullptr || rs->inputs->data[0] != tf ||
      transpose->inputs == nullptr || transpose->inputs->data[0] != tr ||
      !Perm0213(context, g, transpose) || !OnlyReadBy(g, tf, i + 1, i + 1) ||
      !OnlyReadBy(g, tr, i + 2, i + 2) || fc->inputs == nullptr || fc->inputs->size < 2)
    return;
  const TfLiteEvalTensor* r = Eval(context, tr);
  const TfLiteEvalTensor* w = Eval(context, fc->inputs->data[1]);   // filter [N][K]
  if (r == nullptr || w == nullptr || r->dims->size != 4 || r->dims->data[0] != 1 ||
      w->dims->size != 2)
    return;
  const int A = r->dims->data[1], B = r->dims->data[2], D = r->dims->data[3];
  const int N = w->dims->data[0];
  if (N != B * D || D % 16 != 0 || Count(Eval(context, tf)) != A * B * D ||
      Count(Eval(context, tt)) != A * B * D)
    return;
  Form f;
  memset(&f, 0, sizeof(f));
  f.gemm = fc;
  f.next[0] = rs;
  f.next[1] = transpose;
  f.t_final = tt;
  f.t_in = fc->inputs->data[0];
  f.A = A;
  f.B = B;
  f.D = D;
  Keep(f);
}

void LayoutPrepareReshape(TfLiteContext* context, const TfLiteNode* reshape) {
  GraphView g;
  if (!GetGraphView(context, &g)) return;
  const int j = NodeIndex(g, reshape) - 2;       // the BATCH_MATMUL
  if (j < 0 || NodeCode(g, j) != tflite::BuiltinOperator_BATCH_MATMUL ||
      NodeCode(g, j + 1) != tflite::BuiltinOperator_TRANSPOSE)
    return;
  const TfLiteNode* bmm = &g.nar[j].node;
  const TfLiteNode* tr = &g.nar[j + 1].node;
  const int to = NodeOut(bmm), tt = NodeOut(tr), trs = NodeOut(reshape);
  if (to < 0 || tt < 0 || trs < 0 || tr->inputs == nullptr || tr->inputs->data[0] != to ||
      reshape->inputs == nullptr || reshape->inputs->data[0] != tt ||
      !Perm0213(context, g, tr) || !OnlyReadBy(g, to, j + 1, j + 1) ||
      !OnlyReadBy(g, tt, j + 2, j + 2))
    return;
  const TfLiteEvalTensor* o = Eval(context, to);
  if (o == nullptr || o->dims->size != 4 || o->dims->data[0] != 1) return;
  const int H = o->dims->data[1], M = o->dims->data[2], N = o->dims->data[3];
  if (Count(Eval(context, trs)) != H * M * N) return;
  Form f;
  memset(&f, 0, sizeof(f));
  f.gemm = bmm;
  f.next[0] = tr;
  f.next[1] = reshape;
  f.t_final = trs;
  f.A = M;
  f.B = H;
  f.D = N;
  f.bmm = true;
  f.reader = nullptr;
  if (j + 3 < g.nops && NodeCode(g, j + 3) == tflite::BuiltinOperator_FULLY_CONNECTED &&
      g.nar[j + 3].node.inputs != nullptr && g.nar[j + 3].node.inputs->size >= 1 &&
      g.nar[j + 3].node.inputs->data[0] == trs && OnlyReadBy(g, trs, j + 3, j + 3))
    f.reader = &g.nar[j + 3].node;
  Keep(f);
}

bool LayoutFc(TfLiteContext* context, const TfLiteNode* fc, bool reads_input_first, int8_t** c,
              int* ldc, int* c_split, int* c_split_stride) {
  const Form* f = Find(fc);
  if (f == nullptr || f->bmm) return false;
  int8_t* t = static_cast<int8_t*>(Eval(context, f->t_final)->data.data);
  const void* x = Eval(context, f->t_in)->data.data;
  const uint32_t n = (uint32_t)(f->A * f->B * f->D);
  const TfLiteEvalTensor* xe = Eval(context, f->t_in);
  if (!reads_input_first && Overlap(t, n, x, (uint32_t)Count(xe))) return false;
  *c = t;
  *ldc = f->D;
  *c_split = f->D;
  *c_split_stride = f->A * f->D;
  return true;
}

bool LayoutBmm(TfLiteContext* context, const TfLiteNode* bmm, const void* lhs, uint32_t lhs_bytes,
               const void* rhs, uint32_t rhs_bytes, int8_t** c, int* ldc, int* head_stride) {
  const Form* f = Find(bmm);
  if (f == nullptr || !f->bmm) return false;
  const uint32_t n = (uint32_t)(f->A * f->B * f->D);
  auto clear = [&](const void* p) {
    return !Overlap(p, n, lhs, lhs_bytes) && !Overlap(p, n, rhs, rhs_bytes);
  };
  // each head writes columns of every row of R: R must be clear of all the
  // inputs (in BERT the planner puts R over the attention probabilities, so
  // this form stays unfused there)
  int8_t* r = static_cast<int8_t*>(Eval(context, f->t_final)->data.data);
  g_redirect.armed = false;
  if (!clear(r)) {
    // R over an input: the scratch buffer, read by R's FC instead of R
    if (f->reader == nullptr || n > kScratch) return false;
    g_redirect.bmm = bmm;
    g_redirect.reader = f->reader;
    g_redirect.tensor = f->t_final;
    g_redirect.n = n;
    r = g_scratch;
  }
  else {
    g_redirect.bmm = nullptr;
  }
  *c = r;
  *ldc = f->B * f->D;
  *head_stride = f->D;
  return true;
}

void LayoutDone(const TfLiteNode* gemm) {
  const Form* f = Find(gemm);
  if (f == nullptr) return;
  if (f->bmm && g_redirect.bmm == gemm) g_redirect.armed = true;
  FuseSkipAdd(f->next, 2);                       // the skip set may hold a fused kernel's nodes
  ++g_fused;
}

bool LayoutFcTarget(TfLiteContext* context, const TfLiteNode* fc, const void** p, uint32_t* n) {
  const Form* f = Find(fc);
  if (f == nullptr || f->bmm) return false;
  *p = Eval(context, f->t_final)->data.data;
  *n = (uint32_t)(f->A * f->B * f->D);
  return true;
}

const int8_t* LayoutFcInput(TfLiteContext* context, const TfLiteNode* fc) {
  if (!g_redirect.armed || g_redirect.reader != fc) return nullptr;
  g_redirect.armed = false;                      // read once, by this Eval
  return g_scratch;
}

bool LayoutFcInputToTensor(TfLiteContext* context, const TfLiteNode* fc, const int8_t* p) {
  if (p != g_scratch) return false;
  int8_t* r = static_cast<int8_t*>(Eval(context, g_redirect.tensor)->data.data);
  memcpy(r, g_scratch, g_redirect.n);
  return true;
}

int layout_fused_count(void) { return g_fused; }
