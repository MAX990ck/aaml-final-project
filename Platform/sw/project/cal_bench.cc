#include "cal_bench.h"

#include <stdint.h>
#include <stdio.h>

#include "npu_final.h"
#include "perf.h"
#include "tensorflow/lite/kernels/internal/common.h"

namespace {

constexpr int kReps = 8;
constexpr uint32_t kLine = 32;
constexpr uint32_t kDcacheBytes = 256 * kLine;   // 8 KiB

alignas(64) int8_t g_buf[16384];        // DMA source / coherence target
alignas(64) int8_t g_evict[4 * kDcacheBytes];
alignas(64) int32_t g_acc[1024];
alignas(64) int32_t g_mult[1024];
alignas(64) int32_t g_shift[1024];
alignas(64) int8_t g_out[1024];
volatile int32_t g_sink;

void report(const char* test, uint32_t size, uint32_t cycles) {
  printf("CAL,%s,%u,%u\n", test, (unsigned)size, (unsigned)cycles);
}

// Leave g_buf out of the D-cache (and clean) by reading a region 4x its size.
void evict_dcache() {
  int32_t s = 0;
  for (uint32_t i = 0; i < sizeof(g_evict); i += kLine) s += g_evict[i];
  g_sink = s;
}

// cycles of the empty measurement itself
uint32_t timer_overhead() {
  uint32_t best = 0xffffffffu;
  for (int r = 0; r < kReps; ++r) {
    uint32_t t0 = perf_get_mcycle();
    uint32_t t1 = perf_get_mcycle();
    if (t1 - t0 < best) best = t1 - t0;
  }
  return best;
}

// cmd_cycles: an NPU register command that does no memory work.
void bench_cmd(uint32_t ovh) {
  constexpr int kN = 64;
  uint32_t t0 = perf_get_mcycle();
  for (int i = 0; i < kN; ++i) (void)NPU_CMD(NPU_SET_KCONST, 0u, 0u);
  uint32_t t1 = perf_get_mcycle();
  report("cmd_x64", kN, t1 - t0 - ovh);
}

// coherence: CACHE_CLEAN over `bytes` with the lines absent, resident clean,
// resident dirty.
void bench_coherence(uint32_t ovh) {
  for (uint32_t bytes = 1024; bytes <= 4096; bytes *= 2) {
    evict_dcache();
    uint32_t t0 = perf_get_mcycle();
    npu::CacheClean(g_buf, bytes);
    uint32_t t1 = perf_get_mcycle();
    report("coh_absent", bytes, t1 - t0 - ovh);

    evict_dcache();
    int32_t s = 0;
    for (uint32_t i = 0; i < bytes; i += kLine) s += g_buf[i];
    g_sink = s;
    t0 = perf_get_mcycle();
    npu::CacheClean(g_buf, bytes);
    t1 = perf_get_mcycle();
    report("coh_clean", bytes, t1 - t0 - ovh);

    evict_dcache();
    for (uint32_t i = 0; i < bytes; i += kLine) g_buf[i] = (int8_t)i;
    t0 = perf_get_mcycle();
    npu::CacheClean(g_buf, bytes);
    t1 = perf_get_mcycle();
    report("coh_dirty", bytes, t1 - t0 - ovh);
  }
}

// DRAM read: LOAD_A of M x K bytes without coherence, so the command is only
// the NPU's 2-D DMA (bursts of up to 64 beats, 2 in flight).
// board - soc_sim (zero-latency slave) = what the real interconnect + MIG adds.
void bench_dma(uint32_t ovh) {
  static const int kK[] = {16, 64, 256, 1024, 2048};
  for (int k : kK) {
    const int m = 8;
    if (NPU_CMD(NPU_SET_SHAPE, (uint32_t)m, (16u << 16) | (uint32_t)k) != 0) {
      report("dma_shape_error", (uint32_t)(m * k), 0);
      continue;
    }
    (void)NPU_CMD(NPU_SET_STRIDE, 0u, 0u);
    uint32_t best = 0xffffffffu;
    for (int r = 0; r < kReps; ++r) {
      uint32_t t0 = perf_get_mcycle();
      (void)NPU_CMD(NPU_LOAD_A, (uintptr_t)g_buf, 0u);
      uint32_t t1 = perf_get_mcycle();
      if (t1 - t0 - ovh < best) best = t1 - t0 - ovh;
    }
    report("dma_read", (uint32_t)(m * k), best);
  }
}

// cpu_requant_cycles: the TFLM reference requant of one int32 output
// (per-channel multiplier / shift, output zp, int8 clamp).
void bench_requant(uint32_t ovh) {
  constexpr int kN = 1024;
  for (int i = 0; i < kN; ++i) {
    g_acc[i] = (int32_t)(i * 2654435761u) >> 8;
    g_mult[i] = 1073741824 + i * 1000;
    g_shift[i] = -7 - (i & 3);
  }
  uint32_t t0 = perf_get_mcycle();
  for (int i = 0; i < kN; ++i) {
    int32_t v = tflite::MultiplyByQuantizedMultiplier(g_acc[i], g_mult[i], g_shift[i]);
    v += -3;
    v = v < -128 ? -128 : (v > 127 ? 127 : v);
    g_out[i] = (int8_t)v;
  }
  uint32_t t1 = perf_get_mcycle();
  report("requant", kN, t1 - t0 - ovh);
}

// cpu_zp_cycles: a row sum of int8 (what the BMM zero-point fix needs).
void bench_zp(uint32_t ovh) {
  constexpr int kN = 4096;
  uint32_t t0 = perf_get_mcycle();
  int32_t s = 0;
  for (int i = 0; i < kN; ++i) s += g_buf[i];
  uint32_t t1 = perf_get_mcycle();
  g_sink = s;
  report("rowsum", kN, t1 - t0 - ovh);
}

}  // namespace

void cal_bench_run(void) {
  printf("\n=== CAL bench (PLATFORM_CLOCK_HZ in platform_config.h) ===\n");
  for (uint32_t i = 0; i < sizeof(g_buf); ++i) g_buf[i] = (int8_t)(i * 7);
  const uint32_t ovh = timer_overhead();
  report("timer", 0, ovh);
  bench_cmd(ovh);
  bench_coherence(ovh);
  bench_dma(ovh);
  bench_requant(ovh);
  bench_zp(ovh);
  printf("=== CAL bench done ===\n");
}
