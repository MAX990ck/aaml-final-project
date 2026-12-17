// Host functional model of the NPU (NPU.v): settings, LOAD_A (A buffer /
// table), LOAD_B (two banks), LOAD_Q, RUN (C = A * B with the zero-point
// offsets, bias and MultiplyByQuantizedMultiplier, as NPU_GemmCore / PPU),
// EW_RUN modes LUT, COPY, RSUM, ARITH 5..7, output to memory or to the A
// buffer (rs2[3]). STAT and OUT return NPU_ERR (the driver then uses the CPU).
// Replaces app/software_cfu.cc in the host build (-DNPU_HOST_MODEL=1).
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include "cfu.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include <algorithm>
#include "softmax_lut_core.h"

namespace {
const uint32_t kErr = 0xfffffffdu;
uint8_t A[8192][16];
uint8_t LUT[65536];            // 16K words, little-endian bytes
uint32_t m_ = 0, k_ = 0, n_ = 0, ld_ = 0, cst_ = 0;
uint32_t er_ = 0, ec_ = 0, em_ = 0;
uint32_t xb_ = 0, xr_ = 0, xc_ = 0, yb_ = 0, yr_ = 0, yc_ = 0, yp_ = 0;
long g_cmds = 0, g_toa = 0, g_runs = 0;
// GEMM state
int8_t Bb[2][2048 * 2048];     // bank: B[k][n] at k * 2048 + n
int32_t qb_[2048], qm_[2048], qs_[2048];
int32_t out_zp_ = 0, act_min_ = -128, act_max_ = 127, mult_ = 0, shift_ = 0, oa_ = 0, ob_ = 0;
bool q_uni_ = false, zp_en_ = false, q_bias_ = false;
int32_t Cacc[1024][2048];      // C buffer, for a K split over RUNs (no zero-point terms)

// ARITH / softmax lane tables (LUT words 0..1023): two sets (LOAD_A to the
// table rs2[4], EW_RUN rs2[5])
int32_t Par[2][1024];
int tset_ = 0;
int32_t LutWord(int i) { return Par[tset_][i]; }

uint8_t Op(uint32_t b, uint32_t r, uint32_t c, uint32_t m, uint32_t col) {
  const uint32_t w = (b + m * r + (c ? col / 16 : 0)) & 8191;
  return A[w][c ? col % 16 : 0];
}

// STAT row parameters {scale, shift, max} (NPU_SmRecip: GetReciprocal)
int32_t prm_scale_[1024], prm_shift_[1024], prm_max_[1024];
// EW row-sum RAM: an EW_RUN to A with rs2[9] stores each row's sum of its C
// output bytes; RSUM with rs2[4] | rs2[10] takes the sums from it
int32_t rsr_[1024];

uint32_t EwRun(uintptr_t rs1, uint32_t rs2) {
  const uint32_t R = er_, C = ec_ ? ec_ : 2048, mode = em_;
  tset_ = (rs2 >> 5) & 1;
  if (mode == 4 && !yp_) return kErr;          // OUT with Y parameters: not modelled
  const uint32_t cb = (C + 15) / 16;
  const bool toa = (rs2 & 8) != 0;
  static uint8_t out[1023 * 2048 + 64];
  uint32_t rowb = (mode == 2) ? 4 : (mode == 3) ? 8 : C;
  for (uint32_t m = 0; m < R; ++m) {
    if (mode == 3) {                           // STAT: {sum of acc[max - x], max}
      int mx = -128;
      for (uint32_t c = 0; c < C; ++c) mx = std::max(mx, (int)(int8_t)Op(xb_, xr_, xc_, m, c));
      uint32_t sum = 0;
      for (uint32_t c = 0; c < C; ++c)
        sum += (uint32_t)LutWord(256 + ((mx - (int8_t)Op(xb_, xr_, xc_, m, c)) & 255));
      memset(&out[m * 16], 0, 16);
      memcpy(&out[m * 16], &sum, 4);
      out[m * 16 + 4] = (uint8_t)mx;
      int nbits = 0;
      const int32_t sc = (int32_t)sum > 0 ? tflite::GetReciprocal((int32_t)sum,
                                                softmax_lut::kAccumulationIntegerBits, &nbits) : 0;
      prm_scale_[m] = sc;
      prm_shift_[m] = nbits + 31 - 8;
      prm_max_[m] = mx;
      continue;
    }
    if (mode == 4) {                           // OUT from the row parameters
      for (uint32_t c = 0; c < cb * 16; ++c) {
        const uint8_t x = Op(xb_, xr_, xc_, m, c);
        const uint32_t e = (uint32_t)LutWord((prm_max_[m] - (int8_t)x) & 255);
        const uint64_t v = ((uint64_t)(uint32_t)prm_scale_[m] * e + (1ull << 30)) >> 31;
        const int sh = prm_shift_[m] & 63;
        const uint32_t v32 = (uint32_t)v;
        const uint32_t mask = sh >= 32 ? 0xffffffffu : (1u << sh) - 1;
        const uint32_t d = (sh >= 32 ? 0 : (v32 >> sh)) + (((v32 & mask) > (mask >> 1)) ? 1u : 0u);
        out[m * cb * 16 + c] = d > 255 ? 0x7f : (uint8_t)(d - 128);
      }
      continue;
    }
    if (mode == 2) {
      int32_t s = 0;
      if ((rs2 & 16) && (rs2 & 1024)) s = rsr_[m & 1023];   // rs2[10]: from the row-sum RAM
      else for (uint32_t c = 0; c < C; ++c) s += (int8_t)Op(xb_, xr_, xc_, m, c);
      memset(&out[m * 16], 0, 16);
      if (rs2 & 16) {                        // rs2[4]: count of thresholds <= s, - 128
        int n = 0;
        for (int j = 0; j < 255; ++j) n += LutWord(512 + j) <= s;
        out[m * 16] = (uint8_t)(n - 128);
      } else {
        memcpy(&out[m * 16], &s, 4);
      }
      continue;
    }
    for (uint32_t c = 0; c < cb * 16; ++c) {
      const uint8_t x = Op(xb_, xr_, xc_, m, c), y = Op(yb_, yr_, yc_, m, c);
      uint8_t o = 0;
      if (mode == 0) o = LUT[((x ^ 0x80u) << 8) | (y ^ 0x80u)];
      else if (mode == 1) o = x;
      else {
        const int32_t p = LutWord(x ^ 0x80), q = LutWord(256 + (y ^ 0x80));
        const int32_t v = mode == 6 ? (int32_t)((uint32_t)p * (uint32_t)q)
                          : mode == 7 ? (int32_t)((uint32_t)(p - q) * (uint32_t)(p - q))
                                      : (int32_t)((uint32_t)p + (uint32_t)q);
        int n = 0;
        for (int j = 0; j < 255; ++j) n += LutWord(512 + j) <= v;
        o = (uint8_t)(n - 128);
      }
      out[m * cb * 16 + c] = o;
    }
  }
  if (toa) {
    ++g_toa;
    const uint32_t dst = (uint32_t)rs1 & 0x1fff, drs = ((uint32_t)rs1 >> 16) & 0x1fff;
    const bool rec = (mode == 2 || mode == 3);   // records: one A word per row
    const uint32_t nb = rec ? 1 : cb;
    if (!rec && (rs2 & 512))                     // rs2[9]: row sums to the row-sum RAM
      for (uint32_t m = 0; m < R && m < 1024; ++m) {
        int32_t s = 0;
        for (uint32_t c = 0; c < C; ++c) s += (int8_t)out[m * cb * 16 + c];
        rsr_[m] = s;
      }
    for (uint32_t m = 0; m < R; ++m)
      for (uint32_t c = 0; c < nb * 16; ++c)
        A[(dst + m * drs + c / 16) & 8191][c % 16] = out[m * (rec ? 16 : cb * 16) + c];
    return 0;
  }
  uint8_t* o = reinterpret_cast<uint8_t*>((uintptr_t)rs1);
  const uint32_t st = cst_ ? cst_ : rowb;
  for (uint32_t m = 0; m < R; ++m)
    memcpy(o + (uintptr_t)m * st, &out[m * ((mode == 2 || mode == 3) ? 16 : cb * 16)], rowb);
  return 0;
}

// command trace (NPU_TRACE=<file>, NPU_TRACE_<KIND>=<n>: the n-th call of
// that kind, npu_model_trace): "f7 rs1 rs2" in hex, host pointers mapped to
// the low 22 bits (tb_npu_replay: timing only, the data does not matter)
FILE* g_trace = nullptr;
uint32_t Map(uintptr_t v) {
  return (v >> 32) ? (uint32_t)(0x60000000u | (v & 0x3ffff0u)) : (uint32_t)v;
}

uint32_t Npu(uint32_t f7, uintptr_t rs1, uintptr_t rs2) {
  ++g_cmds;
  if (g_trace) fprintf(g_trace, "%02x %08x %08x\n", f7, Map(rs1), Map(rs2));
  // NPU_LOADS=<file>: every load (LOAD_A / B / Q): f7, source, bytes, rs2
  static FILE* loads = getenv("NPU_LOADS") ? fopen(getenv("NPU_LOADS"), "w") : nullptr;
  if (loads && f7 >= 0x10 && f7 <= 0x12)
    fprintf(loads, "%02x %llx %u %08x\n", f7, (unsigned long long)rs1,
            f7 == 0x10 ? m_ * k_ : f7 == 0x11 ? n_ * k_ : n_ * 4u, (uint32_t)rs2);
  switch (f7) {
    case 0x00: m_ = (uint32_t)rs1; k_ = rs2 & 0xffff; n_ = (rs2 >> 16) & 0xffff; return 0;
    case 0x05: ld_ = (uint32_t)rs1; cst_ = (uint32_t)rs2; return 0;
    case 0x06:
      er_ = (uint32_t)rs1; ec_ = rs2 & 0xffff; em_ = (rs2 >> 16) & 7;
      return (er_ >= 1 && er_ <= 1023 && ec_ >= 1 && ec_ <= 2048) ? 0 : kErr;
    case 0x07: xb_ = rs1 & 0x1fff; xr_ = rs2 & 0x1fff; xc_ = (rs2 >> 16) & 1; return 0;
    case 0x08: yb_ = rs1 & 0x1fff; yr_ = rs2 & 0x1fff; yc_ = (rs2 >> 16) & 1; yp_ = (rs2 >> 17) & 1; return 0;
    case 0x10: {
      const uint8_t* src = reinterpret_cast<const uint8_t*>(rs1);
      const uint32_t st = ld_ ? ld_ : k_;
      if (rs2 & 2) {                         // table, from word 4 * rs2[28:16]
        const uint32_t tb = ((rs2 >> 16) & 0x1fff) * 16, kp = (k_ + 15) / 16 * 16;
        for (uint32_t m = 0; m < m_; ++m) {
          memcpy(&LUT[tb + m * kp], src + (uintptr_t)m * st, k_);
          memset(&LUT[tb + m * kp + k_], 0, kp - k_);
        }
        const int set = (rs2 >> 4) & 1;
        for (uint32_t w = tb / 4; w < (tb + m_ * kp) / 4 && w < 1024; ++w)
          memcpy(&Par[set][w], &LUT[4 * w], 4);
        if (rs2 & 64)                        // rs2[6]: a slot, the lane tables too (word bits 9:0)
          for (uint32_t w = tb / 4; w < (tb + m_ * kp) / 4; ++w)
            memcpy(&Par[set][w & 1023], &LUT[4 * w], 4);
        return 0;
      }
      const uint32_t base = (rs2 >> 16) & 0x1fff, kb = (k_ + 15) / 16;
      for (uint32_t m = 0; m < m_; ++m)
        for (uint32_t c = 0; c < kb * 16; ++c)
          A[(base + m * kb + c / 16) & 8191][c % 16] = c < k_ ? src[(uintptr_t)m * st + c] : 0;
      return 0;
    }
    case 0x16: return EwRun(rs1, (uint32_t)rs2);
    case 0x1a: {                             // TCOPY: LUT slot rs1[3:0] (words 1024 s ..) to set rs2[4]
      const uint32_t s = (uint32_t)rs1 & 15, set = ((uint32_t)rs2 >> 4) & 1;
      const uint32_t w0 = (rs2 & 128) ? 512 : 0, w1 = (rs2 & 128) ? 766 : 767;
      for (uint32_t w = w0; w <= w1; ++w) memcpy(&Par[set][w], &LUT[4 * (1024 * s + w)], 4);
      return 0;
    }
    case 0x01:
      out_zp_ = (int8_t)(rs1 & 0xff); act_min_ = (int8_t)((rs1 >> 8) & 0xff);
      act_max_ = (int8_t)((rs1 >> 16) & 0xff);
      q_uni_ = rs2 & 1; zp_en_ = (rs2 >> 1) & 1; q_bias_ = (rs2 >> 2) & 1; return 0;
    case 0x02: mult_ = (int32_t)rs1; shift_ = (int32_t)(int8_t)((rs2 & 0x3f) << 2) >> 2; return 0;
    case 0x03: oa_ = (int32_t)(int16_t)((rs1 & 0x3ff) << 6) >> 6; ob_ = (int32_t)(int16_t)((rs2 & 0x3ff) << 6) >> 6; return 0;
    case 0x04: return 0;
    case 0x11: {                                     // LOAD_B
      const int8_t* src = reinterpret_cast<const int8_t*>(rs1);
      const int bank = (rs2 >> 3) & 1;
      const bool kxn = (rs2 >> 1) & 1;
      if (kxn) {                                     // K rows of N
        const uint32_t st = ld_ ? ld_ : n_;
        for (uint32_t k = 0; k < k_; ++k)
          for (uint32_t n = 0; n < n_; ++n) Bb[bank][k * 2048 + n] = src[(uintptr_t)k * st + n];
      } else {                                       // N rows of K
        const uint32_t st = ld_ ? ld_ : k_;
        for (uint32_t n = 0; n < n_; ++n)
          for (uint32_t k = 0; k < k_; ++k) Bb[bank][k * 2048 + n] = src[(uintptr_t)n * st + k];
      }
      return 0;
    }
    case 0x12: {                                     // LOAD_Q
      const int32_t* src = reinterpret_cast<const int32_t*>(rs1);
      for (uint32_t n = 0; n < n_; ++n) {
        if (rs2 & 2) { qb_[n] = src[n]; }
        else { qb_[n] = src[4 * n]; qm_[n] = src[4 * n + 1]; qs_[n] = src[4 * n + 2]; }
      }
      return 0;
    }
    case 0x13: {                                     // RUN
      ++g_runs;
      const bool init = (rs2 >> 1) & 1, drain = (rs2 >> 2) & 1;
      if (!(init && drain) && zp_en_) return kErr;   // CT / R hold one K tile's terms only
      // NPU_FAIL_KSPLIT=<n>: the n-th RUN that drains a split K fails (fallback test)
      if (drain && !init) {
        static const char* f = getenv("NPU_FAIL_KSPLIT");
        static int nth = 0;
        if (f != nullptr && ++nth == atoi(f)) return kErr;
      }
      const int bank = (rs2 >> 3) & 1;
      const bool toa = (rs2 >> 10) & 1;              // C rows to A: rs1 = rstep << 16 | word
      const uint32_t abase = (rs2 >> 16) & 0x1fff;   // A word of A[0][0]
      int8_t* c = reinterpret_cast<int8_t*>(rs1);
      const uint32_t cs = cst_ ? cst_ : n_, kb = (k_ + 15) / 16, nbw = (n_ + 15) / 16;
      const uint32_t dst = (uint32_t)rs1 & 0x1fff, drs = ((uint32_t)rs1 >> 16) & 0x1fff;
      static int8_t crow[2048];
      for (uint32_t m = 0; m < m_; ++m) {
        if (toa) memset(crow, 0, sizeof(crow));
        for (uint32_t n = 0; n < n_; ++n) {
          int32_t acc = init ? 0 : Cacc[m][n];
          for (uint32_t k = 0; k < k_; ++k) {
            const int32_t a = (int8_t)A[(abase + m * kb + k / 16) & 8191][k % 16];
            const int32_t b = Bb[bank][k * 2048 + n];
            acc += zp_en_ ? (a + oa_) * (b + ob_) : a * b;
          }
          Cacc[m][n] = acc;
          if (!drain) continue;
          if (q_bias_) acc += qb_[n];
          const int32_t mu = q_uni_ ? mult_ : qm_[n], sh = q_uni_ ? shift_ : qs_[n];
          int32_t o = tflite::MultiplyByQuantizedMultiplier(acc, mu, sh) + out_zp_;
          o = o < act_min_ ? act_min_ : (o > act_max_ ? act_max_ : o);
          if (toa) crow[n] = (int8_t)o;
          else c[(uintptr_t)m * cs + n] = (int8_t)o;
        }
        if (toa)
          for (uint32_t w = 0; w < nbw; ++w)
            memcpy(A[(dst + m * drs + w) & 8191], &crow[16 * w], 16);
      }
      return 0;
    }
    default: return 0;                               // settings, cache, PERF
  }
}
}  // namespace

void npu_model_stats(long* cmds, long* toa) { *cmds = g_cmds; *toa = g_toa; }

// on = 1 at the start of a call of `kind` (LN, ATTN, ...), 0 at its end: the
// call NPU_TRACE_<kind> (1 = first) is traced to NPU_TRACE
void npu_model_trace(const char* kind, int on) {
  static int calls[8];
  static const char* kinds[8];
  int k = 0;
  while (k < 8 && kinds[k] != nullptr && strcmp(kinds[k], kind) != 0) ++k;
  if (k == 8) return;
  kinds[k] = kind;
  // NPU_TRACE_ALL=<dir>: every call of every kind, to <dir>/<seq>_<kind>_<n>.tr
  // (seq: the calls of all kinds in order)
  if (const char* all = getenv("NPU_TRACE_ALL")) {
    if (on) {
      static int seq = 0;
      char f[512];
      ++calls[k];
      snprintf(f, sizeof(f), "%s/%04d_%s_%d.tr", all, ++seq, kind, calls[k]);
      if (g_trace) fclose(g_trace);
      g_trace = fopen(f, "w");
    } else if (g_trace) {
      fclose(g_trace);
      g_trace = nullptr;
    }
    return;
  }
  const char* path = getenv("NPU_TRACE");
  char var[64];
  snprintf(var, sizeof(var), "NPU_TRACE_%s", kind);
  const char* nth = getenv(var);
  if (path == nullptr || nth == nullptr) return;
  if (on) {
    if (++calls[k] == atoi(nth)) g_trace = fopen(path, "w");
  } else if (g_trace) {
    fclose(g_trace);
    g_trace = nullptr;
  }
}

// The command queue (NPU.v "Command queue"): a queued command runs at once
// here (the CPU runs nothing beside it); its first error is kept, the queued
// commands after it are dropped, SYNC / QDRAIN return the error first
// (QDRAIN clears it).
static uint32_t g_qerr = 0;
static unsigned g_queued = 0;
unsigned npu_model_queued(void) { return g_queued; }
static unsigned g_qfail = 0;                    // test hook: the n-th queued command fails (bus error)
void npu_model_fail_queued(unsigned n) { g_qfail = n; }
static bool Queueable(uint32_t f7, CfuWord rs2) {
  if (f7 <= 0x08) return true;
  if (f7 >= 0x10 && f7 <= 0x13) return (rs2 & 1u) == 0;
  if (f7 == 0x16) return (rs2 & 1u) == 0 || (rs2 & 8u) != 0;
  if (f7 == 0x1a) return true;
  return false;
}

uint32_t software_cfu_raw(uint32_t funct3, uint32_t funct7, CfuWord rs1, CfuWord rs2) {
  if (funct3 == 3 && Queueable(funct7, rs2)) {
    ++g_queued;
    if (g_qerr != 0) return 0;
    if (g_qfail != 0 && --g_qfail == 0) {
      g_qerr = 0xfffffffeu;
      return 0;
    }
    const uint32_t r = Npu(funct7, rs1, rs2);
    if (r == 0xfffffffdu || r == 0xfffffffeu) g_qerr = r;
    return 0;
  }
  if (funct3 == 3) funct3 = 1;                  // runs directly
  if (funct3 == 1 && (funct7 == 0x17 || funct7 == 0x19)) {
    uint32_t r = funct7 == 0x17 ? Npu(funct7, rs1, rs2) : 0u;
    if (g_qerr != 0) {
      r = g_qerr;
      if (funct7 == 0x19) g_qerr = 0;           // SYNC leaves it
    }
    return r;
  }
  if (funct3 == 1) return Npu(funct7, rs1, rs2);
  if (funct3 == 0) return (uint32_t)rs1 + (uint32_t)rs2 + funct7;
  return 0;
}

uint32_t software_cfu(CfuWord rs1, CfuWord rs2, uint32_t func) {
  return software_cfu_raw(0, func, rs1, rs2);
}
