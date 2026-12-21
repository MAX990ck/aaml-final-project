// Program for tb_soc: the NPU's elementwise path (NPU_EwCore, ARITH modes)
// driven by the real CPU RTL through npu::Ew (npu_final.cc). The CPU writes
// the ARITH blocks and the operands (dirty in the D-cache: the job's range
// cleans and the blocks' clean must get them to memory) and a pattern over
// the output (dirty: the flush must write it back and drop it). Every case
// runs twice; in round 1 the output is cached clean from round 0's check.
// Each output is compared with the CPU's own evaluation of the block (as
// elementwise_lut.cc's ArithApply), and the bytes after the output are
// checked. (The LUT mode this test used before was removed from the NPU.)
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
// ARITH blocks, one per mode (AADD, AMUL, ASQD): words 0..255 H0 (X),
// 256..511 H1 (Y), 512..766 thresholds (non-decreasing), 767 zero
alignas(16) int32_t g_blk[3][768];
const int kModes[3] = {NPU_EWM_AADD, NPU_EWM_AMUL, NPU_EWM_ASQD};
alignas(16) int8_t g_x[kMax + 16];
alignas(16) int8_t g_y[kMax + 16];
alignas(16) int8_t g_out[kMax + 64];

uint32_t g_seed = 5;
int8_t Rnd8() { g_seed = g_seed * 1664525u + 1013904223u; return (int8_t)(g_seed >> 24); }

int32_t RndIn(int32_t lo, int32_t hi) {   // lo .. hi
  g_seed = g_seed * 1664525u + 1013904223u;
  return lo + (int32_t)((g_seed >> 8) % (uint32_t)(hi - lo + 1));
}

// H0 / H1 in -2^14 .. 2^14 (no 32-bit overflow in any mode), thresholds
// sorted over the range v takes in the mode
void MakeBlock(int32_t* blk, int mode) {
  for (int i = 0; i < 512; ++i) blk[i] = RndIn(-(1 << 14), 1 << 14);
  int32_t lo = -(1 << 15), hi = 1 << 15;                      // ADD
  if (mode == NPU_EWM_AMUL) { lo = -(1 << 27); hi = 1 << 27; }
  if (mode == NPU_EWM_ASQD) { lo = 0; hi = 1 << 29; }
  int32_t* t = blk + 512;
  for (int i = 0; i < 255; ++i) t[i] = RndIn(lo, hi);
  for (int i = 1; i < 255; ++i)                               // insertion sort
    for (int j = i; j > 0 && t[j - 1] > t[j]; --j) { int32_t v = t[j]; t[j] = t[j - 1]; t[j - 1] = v; }
  blk[767] = 0;
}

// as elementwise_lut.cc ArithApply (NPU_EwCore's ARITH lane)
int8_t ArithRef(const int32_t* blk, int mode, int8_t x, int8_t y) {
  const int32_t p = blk[x + 128], q = blk[256 + y + 128];
  const int32_t v = mode == NPU_EWM_AMUL   ? (int32_t)((uint32_t)p * (uint32_t)q)
                    : mode == NPU_EWM_ASQD ? (int32_t)((uint32_t)(p - q) * (uint32_t)(p - q))
                                           : (int32_t)((uint32_t)p + (uint32_t)q);
  const int32_t* t = blk + 512;
  int lo = 0, n = 255;                         // count of t[j] <= v (sorted)
  while (n > 0) {
    const int half = n >> 1;
    if (t[lo + half] <= v) { lo += half + 1; n -= half + 1; }
    else n = half;
  }
  return static_cast<int8_t>(lo - 128);
}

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
  const int mi = (idx + round) % 3;
  const int32_t* blk = g_blk[mi];
  npu::EwJob j;
  j.arith = blk;  j.arith_mode = kModes[mi];
  j.x = g_x;  j.x_mode = k.mx;  j.y = g_y;  j.y_mode = k.my;
  j.out = g_out;  j.R = R;  j.C = C;
  uint32_t t0 = perf_get_mcycle();
  const bool ok = npu::Ew(j);
  uint32_t t1 = perf_get_mcycle();
  int bad = 0, first = -1;
  for (int r = 0; r < R; ++r)
    for (int c = 0; c < C; ++c) {
      const int8_t x = Val(g_x, k.mx, r, c, C), y = Val(g_y, k.my, r, c, C);
      const int8_t want = ArithRef(blk, kModes[mi], x, y);
      if (g_out[r * C + c] != want) { if (first < 0) first = r * C + c; ++bad; }
    }
  for (int i = R * C; i < R * C + 32; ++i) if (g_out[i] != 0x5a) ++bad;
  printf("[sim] ew %d.%d R %d C %d x %d y %d mode %d: %s, %u cycles", idx, round, R, C, k.mx, k.my, kModes[mi],
         (ok && !bad) ? "PASS" : "FAIL", (unsigned)(t1 - t0));
  if (bad) printf(" (%d wrong, first %d)", bad, first);
  printf("\n");
  return ok && !bad;
}

}  // namespace

int main() {
  printf("\n[sim] NPU elementwise system simulation\n");
  for (int m = 0; m < 3; ++m) MakeBlock(g_blk[m], kModes[m]);
  npu::CacheClean(g_blk, sizeof(g_blk));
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
