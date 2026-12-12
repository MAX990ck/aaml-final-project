// Program for tb_soc: RV32M division on the CPU RTL (IterDivider) against a
// software restoring division; back-to-back divisions, a division right
// after a load and inside a data-dependent branch, results used at once.
//   OUT=build_div MAIN=main_div.cc ./build.sh && OUT=build_div ./run.sh +max_cycles=6000000
#include <stdint.h>
#include <stdio.h>

#include "perf.h"

namespace {

uint32_t g_seed = 12345;
uint32_t Rnd() { g_seed = g_seed * 1664525u + 1013904223u; return g_seed; }

uint32_t SwDivu(uint32_t a, uint32_t b, uint32_t* r) {
  if (b == 0) { *r = a; return 0xffffffffu; }
  uint32_t q = 0, rem = 0;
  for (int i = 31; i >= 0; --i) {
    const uint64_t sh = ((uint64_t)rem << 1) | ((a >> i) & 1u);
    if (sh >= b) { rem = (uint32_t)(sh - b); q |= 1u << i; }
    else rem = (uint32_t)sh;
  }
  *r = rem;
  return q;
}

void SwRef(uint32_t a, uint32_t b, uint32_t out[4]) {   // div, divu, rem, remu
  uint32_t ru;
  out[1] = SwDivu(a, b, &ru);
  out[3] = ru;
  if (b == 0) { out[0] = 0xffffffffu; out[2] = a; return; }
  if (a == 0x80000000u && b == 0xffffffffu) { out[0] = 0x80000000u; out[2] = 0; return; }
  const bool na = (int32_t)a < 0, nb = (int32_t)b < 0;
  uint32_t r;
  uint32_t q = SwDivu(na ? 0u - a : a, nb ? 0u - b : b, &r);
  out[0] = (na != nb) ? 0u - q : q;
  out[2] = na ? 0u - r : r;
}

void HwAll(uint32_t a, uint32_t b, uint32_t out[4]) {
  uint32_t q, qu, r, ru;
  asm volatile("div %0, %4, %5\n\tdivu %1, %4, %5\n\trem %2, %4, %5\n\tremu %3, %4, %5"
               : "=&r"(q), "=&r"(qu), "=&r"(r), "=&r"(ru) : "r"(a), "r"(b));
  out[0] = q; out[1] = qu; out[2] = r; out[3] = ru;
}

volatile uint32_t g_mem[64];

uint32_t RndOp(int k) {
  const uint32_t r = Rnd();
  switch (k & 3) {
    case 0: return r;
    case 1: return r >> (r & 31);
    case 2: return (r & 1) ? 0u - (r >> ((r >> 5) & 31)) : (r >> ((r >> 5) & 31));
    default: return (r & 1) ? 0xffffffffu ^ (r & 0xff) : (r & 0xff);
  }
}

}  // namespace

int main() {
  printf("\n[div] RV32M division on the CPU RTL\n");
  const uint32_t edges[] = {0, 1, 0xffffffffu, 0x80000000u, 0x7fffffffu, 2, 0xfffffffeu, 7,
                            0x80000001u, 0x10000u};
  int bad = 0, n = 0;
  uint32_t hw[4], sw[4];
  for (uint32_t a : edges)
    for (uint32_t b : edges) {
      HwAll(a, b, hw);
      SwRef(a, b, sw);
      for (int k = 0; k < 4; ++k)
        if (hw[k] != sw[k]) {
          if (bad < 8) printf("[div] ERR op %d a %08lx b %08lx hw %08lx sw %08lx\n", k,
                              (unsigned long)a, (unsigned long)b, (unsigned long)hw[k],
                              (unsigned long)sw[k]);
          ++bad;
        }
      ++n;
    }
  for (int i = 0; i < 3000; ++i) {
    const uint32_t a = RndOp(i), b = RndOp(i >> 2);
    HwAll(a, b, hw);
    SwRef(a, b, sw);
    for (int k = 0; k < 4; ++k)
      if (hw[k] != sw[k]) {
        if (bad < 8) printf("[div] ERR op %d a %08lx b %08lx hw %08lx sw %08lx\n", k,
                            (unsigned long)a, (unsigned long)b, (unsigned long)hw[k],
                            (unsigned long)sw[k]);
        ++bad;
      }
    ++n;
  }
  // a division on a just-loaded value, in a data-dependent branch, its result
  // feeding the next division and a store
  for (int i = 0; i < 64; ++i) g_mem[i] = RndOp(i) | 1u;
  uint32_t acc = 0x9e3779b9u, acc_sw = acc;
  for (int i = 0; i < 64; ++i) {
    const uint32_t v = g_mem[i];
    uint32_t q;
    if (v & 2) asm volatile("divu %0, %1, %2" : "=r"(q) : "r"(acc), "r"(v));
    else       asm volatile("remu %0, %1, %2" : "=r"(q) : "r"(acc), "r"(v));
    acc = q * 2654435761u + v;
    uint32_t r;
    const uint32_t qs = SwDivu(acc_sw, v, &r);
    acc_sw = ((v & 2) ? qs : r) * 2654435761u + v;
    g_mem[i] = acc;
  }
  if (acc != acc_sw) { printf("[div] ERR chain %08lx vs %08lx\n", (unsigned long)acc, (unsigned long)acc_sw); ++bad; }
  const uint32_t t0 = perf_get_mcycle();
  uint32_t x = 0xffffffffu;
  for (int i = 0; i < 100; ++i) asm volatile("divu %0, %0, %1" : "+r"(x) : "r"(3u));
  const uint32_t t1 = perf_get_mcycle();
  printf("[div] %d operand pairs x 4 ops + chain: %s (%d wrong); 100 dependent divu: %lu cycles\n", n,
         bad ? "FAIL" : "PASS", bad, (unsigned long)(t1 - t0));
  fflush(stdout);
  putchar(4);
  fflush(stdout);
  return 0;
}
