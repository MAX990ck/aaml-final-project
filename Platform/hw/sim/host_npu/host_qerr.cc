// Queue error recovery on the host model.
// Build (BUILD = firmware build dir, HOSTLIB = libtflm_host.a, as in build.sh):
//   B=$BUILD/src; INC="-I$B -I$B/third_party/flatbuffers/include -I$B/third_party/gemmlowp \
//     -I$B/third_party/ruy -I../../../sw/app -I../../../sw/project -I$BUILD/generated"
//   g++ -O2 -std=c++17 -w -fpermissive -DNPU_HOST_MODEL=1 $INC -Dsoftware_cfu_raw=model_raw \
//     -Dsoftware_cfu=model_cfu -c npu_model.cc -o mod.o
//   g++ -O2 -std=c++17 -w -fpermissive -DNPU_HOST_MODEL=1 $INC host_qerr.cc \
//     ../../../sw/project/npu_final.cc mod.o $HOSTLIB -o host_qerr && ./host_qerr
// A queued command fails (bus error) in a GEMM; the same GEMM then runs
// again and must give the reference output (settings and A / B reuse may
// not trust what the failed queue was to set).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <random>
#include "npu_final.h"
void npu_model_fail_queued(unsigned n);
uint32_t model_raw(uint32_t, uint32_t, CfuWord, CfuWord);
uint32_t software_cfu_raw(uint32_t f3, uint32_t f7, CfuWord a, CfuWord b) { return model_raw(f3, f7, a, b); }
uint32_t software_cfu(CfuWord, CfuWord, uint32_t) { return 0; }
static int8_t A[125 * 512], B[512 * 512], C0[125 * 512], C1[125 * 512], A2[64 * 512];
static int32_t bias[512];
static npu::GemmJob Job(const int8_t* a, int M, int8_t* c, int mult, int t) {
  npu::GemmJob j{};
  j.a = a; j.lda = 512; j.b = B; j.ldb = 512; j.bias = bias; j.c = c; j.ldc = 512;
  j.M = M; j.K = 512; j.N = 512; j.oa = 12; j.ob = 0; j.out_zp = -3;
  j.act_min = -128; j.act_max = 127; j.mult = mult; j.shift = -9; j.a_tensor = t;
  return j;
}
int main() {
  std::mt19937 r(3);
  for (auto& x : A) x = (int8_t)r();
  for (auto& x : A2) x = (int8_t)r();
  for (auto& x : B) x = (int8_t)r();
  for (auto& x : bias) x = (int32_t)(r() % 20001) - 10000;
  const int m1 = 1288490189, m2 = 1500000000;
  // reference: the GEMM alone
  npu::Gemm(Job(A, 125, C0, m2, 7));
  int bad_total = 0;
  for (unsigned n = 1; n <= 40; ++n) {
    npu::CfgForget(); npu::g_aload.valid = false; npu::g_bload.valid = false;
    // another GEMM first: other settings in the NPU (and in g_cfg)
    npu::Gemm(Job(A2, 64, C1, m1, 3));
    // this one fails at its n-th queued command
    npu_model_fail_queued(n);
    const bool ok1 = npu::Gemm(Job(A, 125, C1, m2, 7));
    npu_model_fail_queued(0);
    memset(C1, 0x5a, sizeof(C1));
    const bool ok2 = npu::Gemm(Job(A, 125, C1, m2, 7));
    const int bad = memcmp(C0, C1, sizeof(C0)) != 0;
    bad_total += bad || !ok2;
    if (n <= 3 || bad || !ok2) printf("fail at %2u: first %s, again %s, output %s\n", n, ok1 ? "ok" : "failed", ok2 ? "ok" : "failed", bad ? "WRONG" : "right");
  }
  printf("queue error recovery: %d of 40 wrong -> %s\n", bad_total, bad_total ? "FAIL" : "PASS");
  return bad_total != 0;
}
