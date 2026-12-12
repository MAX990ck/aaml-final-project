// Program for tb_soc: the NPU's elementwise path (NPU_EwCore) driven by the
// real CPU RTL through npu::Ew (npu_final.cc). The CPU writes the table and
// the operands (dirty in the D-cache: the job's range cleans and the table's
// clean must get them to memory) and a pattern over the output (dirty: the
// flush must write it back and drop it). Every case runs twice; in round 1
// the output is cached clean from round 0's check. Each output is compared
// with the CPU's own lookup, and the bytes after the output are checked.
//
//   OUT=build_ew MAIN=main_ew.cc EXTRA_SRCS="../../../sw/project/npu_final.cc" ./build.sh
//   OUT=build_ew ./run.sh +max_cycles=40000000
#include <stdio.h>
#include <string.h>

#include "npu_final.h"
#include "perf.h"

namespace {

struct Case {
  int R, C, mx, my;
};

const Case kCases[] = {
    {20, 512, npu::kEwFull, npu::kEwFull},
    {20, 512, npu::kEwFull, npu::kEwRow},
    {16, 125, npu::kEwFull, npu::kEwCol},
    {8, 125, npu::kEwFull, npu::kEwScalar},
    {5, 64, npu::kEwRow, npu::kEwCol},
    {1, 125, npu::kEwScalar, npu::kEwCol},
    {7, 19, npu::kEwCol, npu::kEwFull},
    {33, 2048, npu::kEwFull, npu::kEwFull},   // 6 row chunks (overlapped loads)
    {60, 512, npu::kEwRow, npu::kEwFull},     // 3 chunks: X row values, then Y rows
    {40, 512, npu::kEwFull, npu::kEwScalar},  // 2 chunks, one row operand
};

constexpr int kMax = 33 * 2048;
alignas(16) int8_t g_tab[65536];
alignas(16) int8_t g_x[kMax + 16];
alignas(16) int8_t g_y[kMax + 16];
alignas(16) int8_t g_out[kMax + 64];

uint32_t g_seed = 5;
int8_t Rnd8() { g_seed = g_seed * 1664525u + 1013904223u; return (int8_t)(g_seed >> 24); }

int8_t Val(const int8_t* p, int mode, int r, int c, int C) {
  switch (mode) {
    case npu::kEwFull: return p[r * C + c];
    case npu::kEwRow: return p[r];
    case npu::kEwCol: return p[c];
    default: return p[0];
  }
}

bool RunCase(int idx, const Case& k, int round) {
  const int R = k.R, C = k.C;
  for (int i = 0; i < R * C; ++i) { g_x[i] = Rnd8(); g_y[i] = Rnd8(); }
  if (round == 0) memset(g_out, 0x5a, sizeof(g_out));
  else for (int i = R * C; i < R * C + 32; ++i) g_out[i] = 0x5a;   // guards only
  npu::EwJob j;
  j.table = g_tab;  j.x = g_x;  j.x_mode = k.mx;  j.y = g_y;  j.y_mode = k.my;
  j.out = g_out;  j.R = R;  j.C = C;
  uint32_t t0 = perf_get_mcycle();
  const bool ok = npu::Ew(j);
  uint32_t t1 = perf_get_mcycle();
  int bad = 0, first = -1;
  for (int r = 0; r < R; ++r)
    for (int c = 0; c < C; ++c) {
      const uint8_t x = (uint8_t)Val(g_x, k.mx, r, c, C), y = (uint8_t)Val(g_y, k.my, r, c, C);
      const int8_t want = g_tab[((x ^ 0x80u) << 8) | (y ^ 0x80u)];
      if (g_out[r * C + c] != want) { if (first < 0) first = r * C + c; ++bad; }
    }
  for (int i = R * C; i < R * C + 32; ++i) if (g_out[i] != 0x5a) ++bad;
  printf("[sim] ew %d.%d R %d C %d x %d y %d: %s, %u cycles", idx, round, R, C, k.mx, k.my,
         (ok && !bad) ? "PASS" : "FAIL", (unsigned)(t1 - t0));
  if (bad) printf(" (%d wrong, first %d)", bad, first);
  printf("\n");
  return ok && !bad;
}

}  // namespace

int main() {
  printf("\n[sim] NPU elementwise system simulation\n");
  for (int i = 0; i < 65536; ++i) g_tab[i] = Rnd8();
  npu::CacheClean(g_tab, 65536);
  int pass = 0;
  const int n = (int)(sizeof(kCases) / sizeof(kCases[0]));
  for (int r = 0; r < 2; ++r)
    for (int i = 0; i < n; ++i) pass += RunCase(i, kCases[i], r);
  printf("[sim] ew %d / %d PASS\n", pass, 2 * n);
  fflush(stdout);
  putchar(4);  // tb_soc ends on 0x04
  fflush(stdout);
  return 0;
}
