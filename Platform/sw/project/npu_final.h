// Final project NPU: command encoding (must match Platform/hw/srcs/NPU.v) and
// the tiled GEMM driver used by the FULLY_CONNECTED and BATCH_MATMUL kernels.
//
// The NPU computes one tile at a time from its on-chip buffers:
//   C[m][n] = clamp(MultiplyByQuantizedMultiplier(
//               sum_k (A[m][k] + oa) * (B[k][n] + ob) + bias[n], mult, shift)
//               + out_zp)
// with A M x K (row-major, any row stride), B either N x K (n-major, like an
// FC filter) or K x N (k-major), int8 everywhere, any byte alignment. Every
// command is a blocking custom instruction; the D-cache is kept coherent by
// the NPU (range clean / flush) when asked.
//
// Elementwise: out[r][c] = T[x(r, c)][y(r, c)] with a 256 x 256 int8 table T
// (NPU_EwCore), each operand full, one value per row, one per column or a
// scalar.
#ifndef PLATFORM_SW_PROJECT_NPU_FINAL_H_
#define PLATFORM_SW_PROJECT_NPU_FINAL_H_

#include <stdint.h>

#include "cfu.h"

#define NPU_F3 1
#define NPU_F3Q 3           // queued (NPU.v "Command queue")

#define NPU_SET_SHAPE 0x00   // rs1 = M, rs2 = N << 16 | K
#define NPU_SET_QUANT 0x01   // rs1 = act_max << 16 | act_min << 8 | out_zp (bytes),
                             // rs2 = NPU_Q_* flags
#define NPU_SET_MULT 0x02    // rs1 = mult, rs2 = shift
#define NPU_SET_ZP 0x03      // rs1 = oa, rs2 = ob
#define NPU_SET_KCONST 0x04  // rs1 = K * oa * ob
#define NPU_SET_STRIDE 0x05  // rs1 = source row stride of the next loads (0 dense),
                             // rs2 = C row stride (0 = N)
#define NPU_SET_EWSHAPE 0x06 // rs1 = R, rs2 = NPU_EW_MODE(mode) | C of the next EW_RUN
#define NPU_SET_EWX 0x07     // rs1 = first A word, rs2 = NPU_EW_CSTEP | row step (words)
#define NPU_SET_EWY 0x08
#define NPU_PERF 0x09        // rs1 = counter (NPU_PC_*), returns it; rs2 = 1: then clear all
#define NPU_LOAD_A 0x10      // rs1 = A, rs2 = NPU_COH | NPU_A_TABLE | NPU_A_BASE(word)
#define NPU_LOAD_B 0x11      // rs1 = B, rs2 = NPU_COH | NPU_B_KXN | NPU_B_ASYNC | NPU_BANK(b)
#define NPU_LOAD_Q 0x12      // rs1 = records or biases, rs2 = NPU_COH | NPU_Q_BIAS_ONLY
#define NPU_RUN 0x13         // rs1 = C, rs2 = NPU_COH | NPU_RUN_INIT | NPU_RUN_DRAIN | NPU_BANK(b)
#define NPU_CACHE_CLEAN 0x14 // rs1 = address, rs2 = bytes
#define NPU_CACHE_FLUSH 0x15 // rs1 = address, rs2 = bytes
#define NPU_EW_RUN 0x16      // rs1 = out, rs2 = NPU_COH
#define NPU_SYNC 0x17        // wait for all background work; NPU_BUS on its bus error
#define NPU_STATUS 0x18      // at once: bit 3 RUN computing in the background, 2 EW in the
                             // background, 1 drain behind, 0 async load
#define NPU_QDRAIN 0x19      // waits for every queued command; their first error, else 0
#define NPU_TCOPY 0x1A       // LUT slot rs1 (table words 1024 s ..) to lane set rs2[4], in the
                             // background after the loads before it (the loads after it go
                             // on beside it); rs2[7]: thresholds only

#define NPU_Q_UNIFORM 1u     // SET_QUANT: mult / shift from SET_MULT
#define NPU_Q_ZP 2u          // SET_QUANT: zero-point terms (oa, ob, kconst)
#define NPU_Q_BIAS 4u        // SET_QUANT: add the LOAD_Q bias
#define NPU_COH 1u           // job: keep the D-cache coherent
#define NPU_B_KXN 2u         // LOAD_B: K rows of N
#define NPU_B_ASYNC 4u       // LOAD_B (either layout): returns at once, a RUN on
                             // the other bank overlaps it, other jobs wait for it
#define NPU_BANK(b) ((uint32_t)(b) << 3)      // LOAD_B / RUN: B bank 0 / 1
#define NPU_RUN_BEHIND (1u << 4)              // RUN: drain behind the next tile (D2)
#define NPU_RUN_HALF(h) ((uint32_t)(h) << 5)  // RUN: C / Q half
#define NPU_RUN_CT(c) ((uint32_t)(c) << 6)    // RUN: CT slot bit 1 (slot = {c, bank})
#define NPU_B_CT(c) ((uint32_t)(c) << 4)      // LOAD_B: CT slot bit 1
#define NPU_Q_HALF(h) ((uint32_t)(h) << 3)    // LOAD_Q: Q half
#define NPU_RUN_WAIT (1u << 7)                // RUN behind: complete once its own drain is out
#define NPU_RUN_RBANK(b) ((uint32_t)(b) << 8) // RUN: R bank of its drain (bank 1: M <= 512)
#define NPU_RUN_TOA (1u << 10)                // RUN (not behind): C rows to the A buffer,
                                              // rs1 = row step << 16 | first word (as EW_RUN)
#define NPU_RUN_ABASE(w) ((uint32_t)(w) << 16) // RUN: A word of A[0][0] (default 0)
#define NPU_RUN_BG (1u << 9)                  // RUN behind (not WAIT), or without NPU_RUN_DRAIN:
                                              // completes at once, the compute runs in the
                                              // background (STATUS bit 3)
#define NPU_A_RBANK(b) ((uint32_t)(b) << 3)   // LOAD_A: R bank it writes (bank 1: M <= 512)
#define NPU_Q_BIAS_ONLY 2u   // LOAD_Q: N int32 biases
#define NPU_RUN_INIT 2u
#define NPU_RUN_DRAIN 4u
#define NPU_A_TABLE 2u       // LOAD_A: write the EW table (M = 256, K = 256)
#define NPU_A_BASE(w) ((uint32_t)(w) << 16)   // LOAD_A: first A word
#define NPU_A_ASYNC 4u       // LOAD_A: returns at once, an EW_RUN with NPU_EW_BESIDE
                             // overlaps it (a table load: one reading the other
                             // lane table set), other jobs wait
#define NPU_A_TSET(s) ((uint32_t)(s) << 4)   // LOAD_A to the table: lane table set
#define NPU_A_LANES (1u << 6)                // LOAD_A to a LUT slot: the lane set too
#define NPU_TC_THR (1u << 7)                 // TCOPY: table words 512..766 only
#define NPU_TSLOTS 15                        // LUT slots 1 .. 15 (slot 0: the lane tables' words)
#define NPU_A_BESIDE (1u << 5)  // LOAD_A to A: other words than the jobs it runs beside
                                // (a RUN in the background reads its own; the driver
                                // keeps them apart)
#define NPU_EW_TOA 8u         // EW_RUN: output rows to the A buffer (rs1 = row step << 16 | word)
#define NPU_EW_THR 16u        // EW_RUN RSUM: word 0 = (count of thresholds <= row sum) - 128
#define NPU_TABLE_THR_WORD 128   // LOAD_A to the table at A word 128: table words 512.. (thresholds)
#define NPU_EW_BESIDE 4u     // EW_RUN: run beside an async LOAD_A (other A words)
#define NPU_EW_TSET(s) ((uint32_t)(s) << 5)  // EW_RUN: lane table set (ARITH, softmax, THR)
#define NPU_EW_BG (1u << 6)   // EW_RUN: in the background (completes once started; SYNC)
#define NPU_EW_RTERM (1u << 7)                // EW_RUN to A: each row's ob * (sum of its C
                                              // bytes) to R (ob at the job's start): the rows
                                              // are a GEMM A operand without a LOAD_A
#define NPU_EW_RTBANK(b) ((uint32_t)(b) << 8) // EW_RUN rs2[7]: the R bank (bank 1: R <= 512)
#define NPU_EW_RSUMS (1u << 9)                // EW_RUN to A: each row's sum of its C bytes to
                                              // the EW row-sum RAM (C >= 64)
#define NPU_EW_FROMRS (1u << 10)              // EW_RUN RSUM with NPU_EW_THR: the sums from
                                              // that RAM (no A reads; rows of the last RSUMS)
#define NPU_EW_CSTEP (1u << 16)               // SET_EWX / Y: one word per 16 columns
#define NPU_EW_YPRM (1u << 17)                // SET_EWY: OUT row parameters from STAT
#define NPU_EW_MODE(m) ((uint32_t)(m) << 16)  // SET_EWSHAPE: NPU_EwCore mode
#define NPU_EWM_LUT 0u       // out = T[x][y]
#define NPU_EWM_COPY 1u      // out = x
#define NPU_EWM_RSUM 2u      // int32 row sums
#define NPU_EWM_STAT 3u      // softmax: {sum acc[mx - x], mx} per row
#define NPU_EWM_OUT 4u       // softmax: output bytes from {scale, shift, mx} per row
#define NPU_EWM_AADD 5u      // ARITH: g(H0[x] + H1[y])
#define NPU_EWM_AMUL 6u      // ARITH: g(H0[x] * H1[y])
#define NPU_EWM_ASQD 7u      // ARITH: g((H0[x] - H1[y])^2)

// PERF counters (NPU.v, "Performance counters"): 32 bits, wrap. They only
// observe; reading one is a setting command (a few cycles, no job).
#define NPU_PC_CMDS 0        // commands accepted
#define NPU_PC_JOBS 1        // jobs accepted
#define NPU_PC_JOB 2         // cycles a job runs (the CPU waits on a blocking one)
#define NPU_PC_HOLD 3        // a job held in S_PREP by an async load
#define NPU_PC_COH 4         // coherence cycles (range clean / flush)
#define NPU_PC_RD 5          // TileReader busy
#define NPU_PC_ASYNC 6       // async load busy
#define NPU_PC_CORE 7        // GemmCore busy
#define NPU_PC_EW 8          // EwCore busy
#define NPU_PC_OW 9          // OutWriter busy
#define NPU_PC_OVL 10        // reader busy while GemmCore or EwCore is busy
#define NPU_PC_ROUT 11       // AXI read outstanding
#define NPU_PC_RBEAT 12      // AXI R beats
#define NPU_PC_WOUT 13       // AXI write outstanding
#define NPU_PC_WBEAT 14      // AXI W beats
#define NPU_PC_AR 15         // AXI AR bursts
#define NPU_PC_COUNT 16

#define NPU_ERR 0xfffffffdu  // illegal shape
#define NPU_BUS 0xfffffffeu  // bus error

// Debug switches: -DNPU_OFF=1 keeps every layer on the CPU (no NPU command
// from the kernels); -DPREP_TRACE=1 prints each kernel's Prepare steps.
#if defined(PREP_TRACE)
#include <stdio.h>
#define NPU_TRACE(...) printf(__VA_ARGS__)
#else
#define NPU_TRACE(...) ((void)0)
#endif

// Buffer limits (NPU_GemmCore parameters).
#define NPU_MAX_M 1023
#define NPU_MAX_KN 2048
#define NPU_A_WORDS 8192     // M * ceil(K / 16)
#define NPU_B_BLOCKS 128     // ceil(N / 16) * ceil(K / 16)
#define NPU_C_WORDS 1024     // M * ceil(N / 16)
#define NPU_ZP_MAX_N 512     // column-term buffer

// Host model command trace around one call of a fused kernel (kind "LN",
// "ATTN", ...; hw/sim/host_npu/npu_model.cc): nothing on the board.
#if defined(NPU_HOST_MODEL)
void npu_model_trace(const char* kind, int on);
#define NPU_TRACE_CALL(kind, on) npu_model_trace(kind, on)
#else
#define NPU_TRACE_CALL(kind, on) ((void)0)
#endif

namespace npu {

// What the A buffer holds from the last GemmBatch LOAD_A (word 0 on, R bank
// 0): a later FC on the same input tensor skips its LOAD_A. Any LOAD_A or
// EW_RUN issued since makes it invalid (NoteCmd, through NPU_CMD).
struct ALoaded {
  bool valid;
  int tensor;           // the input tensor's index (same subgraph)
  const int8_t* a;
  int lda, M, K;
  int32_t ob;           // R = ob * row sums: made at the LOAD_A
};
extern ALoaded g_aload;
extern int g_areuse;    // LOAD_As skipped (diagnostics)
// The first B tile of the next GEMM, loaded ahead (PrefetchNow) into bank
// `bank`, CT slot {ct, bank}: GemmBatch starts with it when it matches. Any
// LOAD_B issued since makes it invalid.
struct BLoaded {
  bool valid;
  const int8_t* b;
  int ldb, K, nt;
  bool kxn;
  int32_t oa, kconst;   // CT = oa * column sums + kconst: made at the LOAD_B
  int bank, ct;
};
extern BLoaded g_bload;
extern int g_bprefetch;  // B tiles used from a prefetch (diagnostics)
// A background EW_RUN (NPU_EW_BG) that writes out rows kept in the A buffer
// (layer_norm_npu.cc: the LayerNorm output, then read by the next FC from
// A): until it is waited for, nothing may overwrite those A words (a
// LOAD_A waits for it here) or read its output from memory (the readers
// call BgOutWait first). A wait that sees an NPU error sets g_bgout_err.
extern bool g_bgout;
extern bool g_bgout_err;
void BgOutWait(void);
inline void NoteCmd(uint32_t f7) {
  if (f7 == NPU_LOAD_A && g_bgout) BgOutWait();
  if (f7 == NPU_LOAD_A || f7 == NPU_EW_RUN) g_aload.valid = false;
  if (f7 == NPU_LOAD_B) g_bload.valid = false;
}

// The settings commands (SET_SHAPE .. SET_EWY) only write registers that
// nothing else writes (NPU.v, "Settings"), and their result depends on
// rs1 / rs2 alone: one sent again with the operands of the last one of its
// kind is not sent (NPU_CFG_SKIP=0 sends every one). g_cfg starts empty
// (the NPU's reset comes with the CPU's); CfgForget after anything that may
// leave the NPU's settings other than g_cfg says (a queue error: QEnd).
#ifndef NPU_CFG_SKIP
#define NPU_CFG_SKIP 1
#endif
struct CfgLast {
  bool valid;
  CfuWord rs1, rs2;
  uint32_t res;
};
extern CfgLast g_cfg[NPU_SET_EWY + 1];
extern uint32_t g_cfg_skips;   // settings commands not sent (host / OP_PROFILE only)
#if defined(NPU_HOST_MODEL) || defined(OP_PROFILE)
#define NPU_CFG_COUNT_() (++npu::g_cfg_skips)
#else
#define NPU_CFG_COUNT_() ((void)0)
#endif
inline void CfgForget(void) {
  for (int i = 0; i <= NPU_SET_EWY; ++i) g_cfg[i].valid = false;
}

// The command queue (NPU.v "Command queue"): while g_q is set, the settings
// commands, LOAD_A / B / Q, RUN and EW_RUN go with funct3 3: the NPU queues
// them and the CPU goes on at once (they return 0); one with D-cache work
// still runs directly. Anything else waits for the queued commands. The
// first error of a queued command is returned by SYNC (it stays) and by QEnd
// (QDRAIN: then cleared), and the queued commands after it do not run. Only code that neither reads nor
// writes the NPU's data from the CPU before QEnd sets g_q (QBegin).
// NPU_GEMM_BG=0: GemmBatch's RUNs compute in the background (NPU_RUN_BG)
// only with g_pump set.
#ifndef NPU_GEMM_BG
#define NPU_GEMM_BG 1
#endif

// NPU_QUEUE=0: every command runs directly.
#ifndef NPU_QUEUE
#define NPU_QUEUE 1
#endif
extern bool g_q;
#define NPU_QABLE_(f7) \
  ((f7) <= NPU_SET_EWY || ((f7) >= NPU_LOAD_A && (f7) <= NPU_RUN) || (f7) == NPU_EW_RUN || \
   (f7) == NPU_TCOPY)
#define NPU_ISSUE_(f7, a, b)                                          \
  ((NPU_QUEUE && NPU_QABLE_(f7) && npu::g_q) ? cfu_raw_op(NPU_F3Q, f7, a, b) \
                                             : cfu_raw_op(NPU_F3, f7, a, b))

#if NPU_CFG_SKIP
#define NPU_CMD(f7, a, b)                                                     \
  __extension__({                                                             \
    const CfuWord npu_a_ = (CfuWord)(a), npu_b_ = (CfuWord)(b);               \
    uint32_t npu_r_;                                                          \
    if ((f7) <= NPU_SET_EWY) {                                                \
      npu::CfgLast& npu_l_ = npu::g_cfg[(f7) <= NPU_SET_EWY ? (f7) : 0];      \
      if (npu_l_.valid && npu_l_.rs1 == npu_a_ && npu_l_.rs2 == npu_b_) {     \
        npu_r_ = npu_l_.res;                                                  \
        NPU_CFG_COUNT_();                                                     \
      } else {                                                                \
        npu_r_ = NPU_ISSUE_(f7, npu_a_, npu_b_);                              \
        npu_l_.valid = true;                                                  \
        npu_l_.rs1 = npu_a_;                                                  \
        npu_l_.rs2 = npu_b_;                                                  \
        npu_l_.res = npu_r_;                                                  \
      }                                                                       \
    } else {                                                                  \
      npu::NoteCmd(f7);                                                       \
      npu_r_ = NPU_ISSUE_(f7, npu_a_, npu_b_);                                \
    }                                                                         \
    npu_r_;                                                                   \
  })
#else
#define NPU_CMD(f7, a, b)                                                     \
  __extension__({                                                             \
    const CfuWord npu_a_ = (CfuWord)(a), npu_b_ = (CfuWord)(b);               \
    npu::NoteCmd(f7);                                                         \
    NPU_ISSUE_(f7, npu_a_, npu_b_);                                           \
  })
#endif

// Queue the commands from here (NPU_QUEUE); QEnd: wait for them, their
// first error or 0. On an error the queued commands after it did not run:
// QEnd calls JobsFailed.
inline void QBegin(void) { g_q = NPU_QUEUE != 0; }
uint32_t QEnd(void);
// After a failed NPU command: wait for the background work, forget the
// settings sent and what A and B hold; a LayerNorm output still going out
// is lost (g_bgout_err).
void JobsFailed(void);

inline uint32_t PerfRead(uint32_t i) { return NPU_CMD(NPU_PERF, i, 0); }
inline void PerfClear() { (void)NPU_CMD(NPU_PERF, 0, 1); }

// One GEMM (or one head of a batched one), int8 in / out.
struct GemmJob {
  const int8_t* a;      // A[0][0]
  int lda;              // bytes between A rows
  const int8_t* b;      // B (N x K or K x N)
  bool b_kxn;           // B is K x N
  int ldb;              // bytes between B rows (N x K: >= K, K x N: >= N)
  const int32_t* bias;  // N biases, or null
  int8_t* c;            // C[0][0]
  int ldc;              // bytes between C rows
  int M, K, N;
  int32_t oa, ob;       // A / B offsets (-zero points)
  int32_t out_zp, act_min, act_max;
  int32_t mult;         // per-tensor requantization
  int shift;
  bool coh_a, coh_b;    // the operands may be in the D-cache (activations)
  bool coh_c;           // flush C's range first (else the caller did)
  // C in blocks of columns (0: none): column n of row m goes to
  //   c + (n / c_split) * c_split_stride + m * ldc + n % c_split
  // (a [M][B * D] result stored as [B][M][D], i.e. RESHAPE + TRANSPOSE
  // (0, 2, 1, 3) folded in). c_split: a multiple of 16 that divides N.
  int c_split = 0;
  int c_split_stride = 0;
  // the input tensor's index (FULLY_CONNECTED), or -1: with one job and one
  // M chunk, its LOAD_A is skipped when the A buffer already holds it
  // (g_aload), and recorded after it
  int a_tensor = -1;
  // K split (0: none): A and B in K chunks of NPU_KS_K columns, set by
  // ffn_ksplit.cc when KSplitOk. a: chunk k (M x NPU_KS_K, dense) at
  // k * M * NPU_KS_K; b (N x K): tile (n group of NPU_KS_N, chunk k),
  // NPU_KS_N x NPU_KS_K dense, at (group * (K / NPU_KS_K) + k) tiles; bias:
  // with oa * (row sums of B) folded in. lda / ldb / b_kxn are not used.
  bool ksplit = false;
};

// K split tiles: one B bank (128 blocks), a quarter of A (M <= 128)
#define NPU_KS_K 256
#define NPU_KS_N 128
#define NPU_KS_REGIONS 4
// The shape and zero points allow the K split, and without it A would not
// fit the A buffer (the B tiles would be read once per M chunk).
bool KSplitOk(int M, int K, int N, int32_t ob);

// True when the shape fits the buffers (K whole in one tile).
bool GemmSupported(int M, int K, int N, bool zp);

// Runs the job on the NPU (tiles over M and N). Returns false on an NPU error
// (the caller then computes it on the CPU).
bool Gemm(const GemmJob& job);

// The next GEMM to prefetch (its first B tile), or none: SetPrefetch keeps a
// copy; PrefetchNow issues the async LOAD_B (once) when the loader would
// otherwise idle: GemmBatch before its last RUN, a LayerNorm before its last
// step. Returns the OR of the command results.
void SetPrefetch(const GemmJob* job);
uint32_t PrefetchNow(int bank, int ct);

// Jobs of the same shape and quantization (BATCH_MATMUL heads) as one tile
// stream: the next job's loads and compute overlap the previous drain.
// Returns false on an NPU error (the caller then computes them all on the
// CPU; C may be partly written). Jobs not alike run one by one.
bool GemmBatch(const GemmJob* jobs, int n);

// Background EW work beside a GEMM: GemmBatch calls g_pump (when set) after
// every RUN, so a driver can issue its next EW_RUN (NPU_EW_BG) whenever the
// EW core is free (Status() & 4 clear).
extern void (*g_pump)(void);
// With g_pump set, GemmBatch calls g_pump_wait (when set) before a command
// that waits for the loader (LOAD_Q, the next tile's async LOAD_B): it keeps
// the background EW work going until the loader is free, so the CPU does
// not sit in that command while the EW core idles.
extern void (*g_pump_wait)(void);
// With g_pump set, GemmBatch's RUNs but the last compute in the background
// (NPU_RUN_BG): g_pump runs while they do and may wait for STATUS bit 3 to
// clear. g_async_seq counts GemmBatch's async LOAD_Bs (issued after any
// earlier async load is done).
extern uint32_t g_async_seq;
uint32_t Status(void);                // NPU_STATUS
uint32_t Sync(void);                  // NPU_SYNC: 0, or NPU_BUS

// Elementwise job: out (R x C, dense) = T[x][y]. Operand layouts (dense):
// full x[r * C + c], row x[r], col x[c], scalar x[0].
enum EwMode { kEwFull = 0, kEwRow, kEwCol, kEwScalar };

struct EwJob {
  const int8_t* table;  // 64 KiB, T[x][y] at ((x ^ 0x80) << 8) | (y ^ 0x80);
                        // already in DDR (cleaned once by the caller)
  const int32_t* arith = nullptr;   // or the ARITH block (768 words, in DDR):
  int arith_mode = 0;               // used instead of the table (NPU_EWM_A*)
  const int8_t* x;
  int x_mode;           // EwMode
  const int8_t* y;
  int y_mode;
  int8_t* out;
  int R, C;
};

// True when the NPU runs elementwise jobs (not on the host, not NPU_OFF).
bool EwSupported(int C);

// Runs the job on the NPU (row chunks that fit the A buffer); cleans the
// operands and flushes out first. Returns false on an NPU error (the caller
// then computes it on the CPU).
bool Ew(const EwJob& job);

// ---- building blocks (no coherence: the caller cleans / flushes) ----
// LOAD_A of rows x len bytes (row stride ld, 0 = dense) at A word `base`.
// flags: NPU_A_ASYNC.
uint32_t LoadA(const void* p, int rows, int len, int ld, int base, uint32_t flags = 0);
// LOAD_A to the EW table (rows x len bytes, dense).
uint32_t LoadTable(const void* p, int rows, int len, uint32_t flags = 0);
// EW_RUN in `mode` over R x C; operand X / Y: first A word and the
// SET_EWX / SET_EWY rs2 (NPU_EW_CSTEP | row step); out row stride ldo (0 =
// the row's bytes). flags: NPU_EW_BESIDE.
uint32_t EwRun(uint32_t mode, int R, int C, int xb, uint32_t xstep, int yb, uint32_t ystep,
               void* out, int ldo, uint32_t flags = 0);

// The 255 ARITH thresholds alone (table words 512..766; H0 / H1 kept).
uint32_t LoadThresholds(const int32_t* thr, uint32_t flags = 0);
// Table cache in the LUT (free while no LUT-mode EW_RUN runs; any table
// load, LUT mode's too, writes its words): an ARITH block (as LoadTable(p,
// 3, 1024)) or thresholds into LUT slot `slot` (1 .. NPU_TSLOTS) and the
// lane set of `flags` at once; TableCopy puts a slot back into a lane set
// in the background. Like the table load it stands for, it starts after
// the loads before it, so a job on its set (an EW_RUN beside, which holds
// no A) still comes after them; the loads after it run beside it.
uint32_t LoadTableSlot(const void* p, int slot, uint32_t flags = 0);
uint32_t LoadThresholdsSlot(const int32_t* thr, int slot, uint32_t flags = 0);
uint32_t TableCopy(int slot, int set, bool thr);
// RSUM of R x C at A word xb (full rows) through the loaded thresholds: row
// m's (count of t <= sum) - 128 in byte 0 of A word dst + m (a row operand).
uint32_t EwRowThrToA(int R, int C, int xb, int dst, uint32_t flags = 0);

// EW_RUN as above, the output rows to the A buffer at word dst, dst_rstep
// words per row (an operand of a later EW_RUN; may be this job's own X or Y
// region: each word is read before its output is written).
uint32_t EwRunToA(uint32_t mode, int R, int C, int xb, uint32_t xstep, int yb, uint32_t ystep,
                  int dst, int dst_rstep, uint32_t flags = 0);

// ---- load / run overlap ----
// An op in row chunks, chunk c in A region c % 2: load(c, region, flags,
// part) issues part 0 or 1 of chunk c's LOAD_As (flags: 0 or NPU_A_ASYNC;
// nothing for a part it does not have), run(c, region, flags) its EW_RUNs
// (flags: 0 or NPU_EW_BESIDE). Chunk c + 1's first load is issued async
// before chunk c's runs, its second after them; a LOAD_A waits for the
// async one before it, so chunk c is complete when its runs start, and the
// last chunk's runs (no BESIDE) wait for its loads. Returns the OR of the
// results (an async load's bus error comes with a later job).
template <class Load, class Run>
inline uint32_t EwPipeline(int nch, Load load, Run run) {
  uint32_t r = load(0, 0, 0u, 0) | load(0, 0, 0u, 1);
  for (int c = 0; c < nch && r == 0; ++c) {
    const int reg = c & 1;
    const bool next = c + 1 < nch;
    if (next) r |= load(c + 1, reg ^ 1, NPU_A_ASYNC, 0);
    r |= run(c, reg, next ? NPU_EW_BESIDE : 0u);
    if (next) r |= load(c + 1, reg ^ 1, NPU_A_ASYNC, 1);
  }
  return r;
}

// rows per chunk for an op of R rows and `bytes` output: about 8 KiB or more
// per chunk, at most 6 chunks, at most max_rows (>= 1) rows
inline int EwChunkRows(int R, uint32_t bytes, int max_rows) {
  int n = (int)(bytes / 8192u);
  n = n < 1 ? 1 : (n > 6 ? 6 : n);
  int rc = (R + n - 1) / n;
  if (rc > max_rows) rc = max_rows;
  return rc < 1 ? 1 : rc;
}

// ---- data movement and row ops (clean / flush included) ----
// dst = src, n bytes. False: NPU error (nothing to undo: the caller copies).
bool Copy(const void* src, void* dst, uint32_t n);
// out[b][a][d] = in[a][b][d] (TRANSPOSE perm 0, 2, 1, 3 of [1][A][B][D]).
// False when the shape does not fit (A * B <= 1023, D <= 2048) or on error.
// out may overlap in when A * B * ceil(D / 16) <= NPU_A_WORDS (all of in is
// read first).
bool Transpose0213(const int8_t* in, int8_t* out, int A, int B, int D);
// sums[r] = sum of in[r][0 .. C - 1] (int8, dense rows).
bool RowSums(const int8_t* in, int R, int C, int32_t* sums);

// D-cache maintenance of a range, through the NPU.
inline void CacheClean(const void* p, uint32_t bytes) {
  (void)NPU_CMD(NPU_CACHE_CLEAN, (uintptr_t)p, bytes);
}
inline void CacheFlush(const void* p, uint32_t bytes) {
  (void)NPU_CMD(NPU_CACHE_FLUSH, (uintptr_t)p, bytes);
}

}  // namespace npu

#endif  // PLATFORM_SW_PROJECT_NPU_FINAL_H_
