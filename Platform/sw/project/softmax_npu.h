#ifndef PLATFORM_SW_PROJECT_SOFTMAX_NPU_H_
#define PLATFORM_SW_PROJECT_SOFTMAX_NPU_H_

// int8 softmax on the NPU (NPU_EwCore STAT / OUT), bit-exact with
// softmax_lut::Run and so with tflite::reference_ops::Softmax:
//   per row chunk: LOAD_A the rows; STAT -> {sum of acc[max - x], max} per
//   row, and the NPU's own GetReciprocal of each sum (NPU_SmRecip, the
//   same int32 steps) into its row parameters; OUT (NPU_EW_YPRM) ->
//   clamp(RDivByPOT(SRDHM(scale, exp0[max - x]), shift) - 128); row chunks
//   alternate between two A regions, the next one loading meanwhile.
//   The hardware path needs shift <= 31 for every row, i.e. sum < 2^28:
//   sum <= C * max(acc), checked once per call (input independent). Else
//   the CPU turns each STAT sum into (scale, shift) and LOADs them as Y.
// The table words are exp0[256] then acc[256] (the start of Tables), loaded
// to the EW table. Returns false when the NPU is not used (host, NPU_OFF,
// shift > 31, an NPU error, ...): then the caller runs softmax_lut::Run for
// the whole tensor, which overwrites anything written so far.
// Header-only: the TFLM kernel (softmax_lut.cc) and the soc_sim test.

#include <stdint.h>

#include "npu_final.h"
#include "softmax_lut_core.h"

namespace softmax_npu {

constexpr int kNpuRows = 1023;                  // rows per chunk (NPU_MAX_M)

// out = softmax(in) on the NPU; false: not done (the caller runs the CPU path)
inline bool Run(const softmax_lut::Tables& t, const int8_t* in, int8_t* out, int R, int C) {
  static int32_t g_stats[2 * kNpuRows] __attribute__((aligned(32)));    // {sum, max} per row
  static uint8_t g_params[8 * kNpuRows] __attribute__((aligned(32)));   // {scale, shift, max, 0, 0}
  if (!npu::EwSupported(C) || t.kvalid < 0 || R < 1) return false;
  // hardware reciprocal: every row sum in [acc[0], C * max(acc)] within 1 .. 2^28 - 1
  int32_t amax = 0;
  for (int k = 0; k <= t.kvalid; ++k) amax = t.acc[k] > amax ? t.acc[k] : amax;
  const bool hw = t.acc[0] > 0 && (int64_t)C * amax < (int64_t(1) << 28);
  const int cb = (C + 15) / 16;
  npu::CacheClean(in, (uint32_t)(R * C));
  npu::CacheFlush(out, (uint32_t)(R * C));
  uint32_t r = npu::LoadTable(&t, 2, 1024);     // exp0[256], then acc[256]
  if (hw) {
    // row chunks in two A regions: the next chunk loads while STAT / OUT
    // run on this one (npu::EwPipeline); the STAT records go unread
    const int half = NPU_A_WORDS / 2;
    if (half / cb < 1 || r != 0) return false;
    int rmax = half / cb;
    if (rmax > kNpuRows) rmax = kNpuRows;
    const int rc = npu::EwChunkRows(R, (uint32_t)(R * C), rmax);
    const int nch = (R + rc - 1) / rc;
    npu::CacheFlush(g_stats, (uint32_t)(rc * 8));
    auto load = [&](int c, int reg, uint32_t fl, int part) -> uint32_t {
      if (part != 0) return 0u;
      const int r0 = c * rc, rt = R - r0 < rc ? R - r0 : rc;
      return npu::LoadA(in + r0 * C, rt, C, 0, reg * half, fl);
    };
    auto run = [&](int c, int reg, uint32_t fl) -> uint32_t {
      const int r0 = c * rc, rt = R - r0 < rc ? R - r0 : rc;
      uint32_t q = npu::EwRun(NPU_EWM_STAT, rt, C, reg * half, NPU_EW_CSTEP | (uint32_t)cb, 0, 0u,
                              g_stats, 0, fl);
      q |= npu::EwRun(NPU_EWM_OUT, rt, C, reg * half, NPU_EW_CSTEP | (uint32_t)cb, 0,
                      NPU_EW_YPRM, out + r0 * C, 0, fl);
      return q;
    };
    return npu::EwPipeline(nch, load, run) == 0;
  }
  int rt_max = NPU_A_WORDS / (cb + 1);          // the rows and one parameter word per row
  if (rt_max > kNpuRows) rt_max = kNpuRows;
  for (int r0 = 0; r0 < R && r == 0; r0 += rt_max) {
    const int rt = R - r0 < rt_max ? R - r0 : rt_max;
    r |= npu::LoadA(in + r0 * C, rt, C, 0, 0);
    npu::CacheFlush(g_stats, (uint32_t)(rt * 8));
    r |= npu::EwRun(NPU_EWM_STAT, rt, C, 0, NPU_EW_CSTEP | (uint32_t)cb, 0, 0u, g_stats, 0);
    if (r != 0) return false;
    for (int i = 0; i < rt; ++i) {
      const int32_t sum = g_stats[2 * i];
      if (sum <= 0) return false;
      int num_bits_over_unit;
      const int32_t scale = tflite::GetReciprocal(sum, softmax_lut::kAccumulationIntegerBits,
                                                  &num_bits_over_unit);
      const int shift = num_bits_over_unit + 31 - 8;
      if (scale <= 0 || shift < 0 || shift > 31) return false;
      uint8_t* q = g_params + 8 * i;
      q[0] = (uint8_t)scale;
      q[1] = (uint8_t)(scale >> 8);
      q[2] = (uint8_t)(scale >> 16);
      q[3] = (uint8_t)(scale >> 24);
      q[4] = (uint8_t)shift;
      q[5] = (uint8_t)g_stats[2 * i + 1];       // row max
      q[6] = 0;
      q[7] = 0;
    }
    npu::CacheClean(g_params, (uint32_t)(rt * 8));
    r |= npu::LoadA(g_params, rt, 8, 0, rt * cb);
    r |= npu::EwRun(NPU_EWM_OUT, rt, C, 0, NPU_EW_CSTEP | (uint32_t)cb, rt * cb, 1u,
                    out + r0 * C, 0);
  }
  return r == 0;
}

}  // namespace softmax_npu

#endif  // PLATFORM_SW_PROJECT_SOFTMAX_NPU_H_
