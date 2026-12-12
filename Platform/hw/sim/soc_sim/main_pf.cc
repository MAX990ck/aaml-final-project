// Program for tb_soc: cost of the cross-GEMM B prefetch (npu::SetPrefetch /
// PrefetchNow). Two FCs of the model's shape (M 125, K 512, N 512) back to
// back, without and with the second one's first B tile prefetched during
// the first one's last RUN. Timing only: the operands are whatever memory
// holds (no reference check).
//
//   B=../../../build/sw/src
//   OUT=build_pf MAIN=main_pf.cc EXTRA_SRCS="../../../sw/project/npu_final.cc" \
//     EXTRA_INC="-I$B -I$B/third_party/gemmlowp -I$B/third_party/flatbuffers/include" ./build.sh
//   OUT=build_pf ./run.sh +max_cycles=6000000
#include <stdio.h>
#include <string.h>

#include "npu_final.h"
#include "perf.h"

namespace {

const int M = 125, K = 512, N = 512;
alignas(64) int8_t g_a[M * K];
alignas(64) int8_t g_b1[N * K];
alignas(64) int8_t g_b2[N * K];
alignas(64) int32_t g_bias[N];
alignas(64) int8_t g_c1[M * N];
alignas(64) int8_t g_c2[M * N];

void MakeJob(npu::GemmJob* j, const int8_t* b, int8_t* c) {
  memset(j, 0, sizeof(*j));
  j->a = g_a;  j->lda = K;
  j->b = b;  j->b_kxn = false;  j->ldb = K;
  j->bias = g_bias;
  j->c = c;  j->ldc = N;
  j->M = M;  j->K = K;  j->N = N;
  j->oa = 3;  j->ob = 0;
  j->out_zp = 1;  j->act_min = -128;  j->act_max = 127;
  j->mult = 1518500250;  j->shift = -9;
  j->coh_a = true;  j->coh_b = false;  j->coh_c = true;
  j->a_tensor = -1;
}

struct Perf { uint32_t cyc, job, hold, async, cmds; };

void Run(bool pre, Perf* p1, Perf* p2) {
  npu::GemmJob j1, j2;
  MakeJob(&j1, g_b1, g_c1);
  MakeJob(&j2, g_b2, g_c2);
  npu::g_aload.valid = false;
  npu::g_bload.valid = false;
  npu::SetPrefetch(pre ? &j2 : nullptr);
  Perf* ps[2] = {p1, p2};
  const npu::GemmJob* js[2] = {&j1, &j2};
  for (int k = 0; k < 2; ++k) {
    npu::PerfClear();
    const uint32_t t0 = perf_get_mcycle();
    npu::Gemm(*js[k]);
    const uint32_t t1 = perf_get_mcycle();
    ps[k]->cyc = t1 - t0;
    ps[k]->cmds = npu::PerfRead(0);
    ps[k]->job = npu::PerfRead(2);
    ps[k]->hold = npu::PerfRead(3);
    ps[k]->async = npu::PerfRead(6);
    if (k == 0) npu::SetPrefetch(nullptr);
  }
}

void Print(const char* s, int k, const Perf& p) {
  printf("[pf] %s fc%d: %u cycles, job %u, cpu %u, hold %u, async %u, cmds %u\n", s, k,
         (unsigned)p.cyc, (unsigned)p.job, (unsigned)(p.cyc - p.job), (unsigned)p.hold,
         (unsigned)p.async, (unsigned)p.cmds);
}

}  // namespace

int main() {
  printf("\n[pf] cross-GEMM B prefetch timing\n");
  npu::CacheClean(g_b1, sizeof(g_b1));
  npu::CacheClean(g_b2, sizeof(g_b2));
  npu::CacheClean(g_bias, sizeof(g_bias));
  Perf a1, a2, b1, b2;
  Run(false, &a1, &a2);           // warm
  Run(false, &a1, &a2);
  Run(true, &b1, &b2);
  Print("plain", 1, a1);
  Print("plain", 2, a2);
  Print("pre  ", 1, b1);
  Print("pre  ", 2, b2);
  printf("[pf] prefetch used %d, total plain %u pre %u\n", npu::g_bprefetch,
         (unsigned)(a1.cyc + a2.cyc), (unsigned)(b1.cyc + b2.cyc));
  fflush(stdout);
  putchar(4);
  fflush(stdout);
  return 0;
}
