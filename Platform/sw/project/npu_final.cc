// Tiled GEMM driver for the final project NPU (npu_final.h).
//
// Tiling: K is not split (the zero-point terms need the whole K in one
// tile), but for jobs prepared for it (GemmJob::ksplit, GemmKSplit). A is
// loaded once per M chunk (Mt rows: Mt * KB <= 8192 A words), B and the
// biases once per (M chunk, N tile); N tiles are as wide as the B buffer
// (NB * KB <= 128) and the C buffer (Mt * NB <= NPU_TILE_C_WORDS) allow. For
// the BERT layers (M = 125) this is one M chunk for K <= 1024, so every
// operand is read once, and two chunks for K = 2048.
//
// Coherence: the CPU waits on every NPU command, so each operand range is
// cleaned (A, B activations) or flushed (C) once per job, and the loads / runs
// themselves skip the per-command maintenance. Constant operands (FC filters,
// biases) are cleaned once in the kernel's Prepare.
#include "npu_final.h"

namespace npu {
namespace {

inline int CeilDiv(int a, int b) { return (a + b - 1) / b; }
inline int Min(int a, int b) { return a < b ? a : b; }

}  // namespace

bool GemmSupported(int M, int K, int N, bool zp) {
#if defined(NPU_OFF)
  return false;
#endif
  if (M < 1 || K < 1 || N < 1 || K > NPU_MAX_KN) return false;
  const int kb = CeilDiv(K, 16);
  if (kb > NPU_B_BLOCKS) return false;
  (void)zp;
  return true;  // M and N are tiled
}

namespace {

// jobs that can share one tile stream: all but a, b, c and bias the same
bool Alike(const GemmJob& x, const GemmJob& y) {
  return x.M == y.M && x.K == y.K && x.N == y.N && x.lda == y.lda && x.ldb == y.ldb &&
         x.ldc == y.ldc && x.b_kxn == y.b_kxn && (x.bias == nullptr) == (y.bias == nullptr) &&
         x.oa == y.oa && x.ob == y.ob && x.out_zp == y.out_zp && x.act_min == y.act_min &&
         x.act_max == y.act_max && x.mult == y.mult && x.shift == y.shift &&
         x.c_split == y.c_split && x.c_split_stride == y.c_split_stride;
}

}  // namespace

// tile sizes of a stream of nj jobs like j (GemmBatch's)
bool TilePlan(const GemmJob& j, int nj, int* mt, int* nt, bool* behind) {
  if (!GemmSupported(j.M, j.K, j.N, true)) return false;
  const bool zp = (j.oa != 0) || (j.ob != 0);
  const int kb = CeilDiv(j.K, 16);
  const int mt_max = Min(Min(j.M, NPU_MAX_M), NPU_A_WORDS / kb);
  if (mt_max < 1) return false;
  int nb_max = Min(NPU_B_BLOCKS / kb, NPU_TILE_C_WORDS / mt_max);
  if (zp) nb_max = Min(nb_max, NPU_ZP_MAX_N / 16);
  if (j.c_split != 0 && (j.c_split % 16 != 0 || j.N % j.c_split != 0)) return false;
  auto nt_for = [&](int nb) {
    int n = Min(j.N, nb * 16);
    if (j.c_split != 0) {
      n = Min(n, j.c_split) / 16 * 16;
      while (n > 16 && j.c_split % n != 0) n -= 16;
    }
    return n;
  };
  if (nb_max < 1) return false;
  int nt_max = nt_for(nb_max);
  const int nb_db = Min(Min(nb_max, (NPU_TILE_C_WORDS / 2) / mt_max), 64);
  const bool bh = nb_db >= 1 && nj * CeilDiv(j.M, mt_max) * CeilDiv(j.N, nt_max) >= 2;
  if (bh) nt_max = nt_for(nb_db);
  if (nt_max < 1) return false;
  *mt = mt_max;
  *nt = nt_max;
  *behind = bh;
  return true;
}

namespace {
GemmJob g_next;
bool g_next_set = false;
}  // namespace

void SetPrefetch(const GemmJob* job) {
  g_next_set = job != nullptr;
  if (job != nullptr) g_next = *job;
}

uint32_t PrefetchNow(int bank, int ct) {
  if (!g_next_set) return 0;
  g_next_set = false;
  const GemmJob& j = g_next;
  int mt = 0, nt = 0, k0 = j.K, ldb = j.ldb;
  bool behind = false;
  if (j.ksplit) { mt = j.M; nt = NPU_KS_N; k0 = NPU_KS_K; ldb = 0; }
  else if (!TilePlan(j, 1, &mt, &nt, &behind)) return 0;
  const int n0 = Min(nt, j.N);
  uint32_t r = NPU_CMD(NPU_SET_ZP, (uint32_t)j.oa, (uint32_t)j.ob);
  r |= NPU_CMD(NPU_SET_KCONST, (uint32_t)(j.K * j.oa * j.ob), 0u);
  r |= NPU_CMD(NPU_SET_SHAPE, (uint32_t)Min(mt, j.M), ((uint32_t)n0 << 16) | (uint32_t)k0);
  r |= NPU_CMD(NPU_SET_STRIDE, (uint32_t)ldb, (uint32_t)j.ldc);
  r |= NPU_CMD(NPU_LOAD_B, (uintptr_t)j.b,
               (j.b_kxn ? NPU_B_KXN : 0u) | NPU_B_ASYNC | NPU_BANK(bank) | NPU_B_CT(ct));
  if (r != 0) return r;
  g_bload.valid = true;
  g_bload.b = j.b;
  g_bload.ldb = ldb;
  g_bload.K = k0;
  g_bload.nt = n0;
  g_bload.kxn = j.b_kxn;
  g_bload.oa = j.oa;
  g_bload.kconst = j.K * j.oa * j.ob;
  g_bload.bank = bank;
  g_bload.ct = ct;
  return 0;
}

bool KSplitOk(int M, int K, int N, int32_t ob) {
  return GemmSupported(M, K, N, true) && ob == 0 && K % NPU_KS_K == 0 &&
         N % (NPU_KS_N * NPU_KS_G) == 0 && M * (NPU_KS_K / 16) * NPU_KS_REGIONS <= NPU_A_WORDS &&
         M * (NPU_KS_N / 16) <= NPU_C_WORDS / 2 && M * CeilDiv(K, 16) > NPU_A_WORDS;
}

namespace {

// K split, A ping-pong. NPU_KS_G N groups at once (a pass), group g of the
// pass in C half g and Q half g (NPU_RUN_CHALF): per chunk one RUN for each,
// so each A chunk is read once per pass. C (M x NPU_KS_N int32) accumulates
// over the K chunks, the last one drains. The chunks go 0 .. n-1 in one pass
// and n-1 .. 0 in the next, and chunk k sits in A region k % NPU_KS_REGIONS,
// so the chunks around a turn are not read again. While step g computes in the background,
// B of step g + 1 and A of step g + 2 load beside it. A RUN that drains
// hands its drain over too (NPU_RUN_BEHIND: it writes C while the next steps
// compute); the last one completes when its drain is out. The CT slot
// alternates every two steps and the drains name R bank 1, so that the loads
// (LOAD_A: R bank 0) do not wait for a drain. The zero-point terms
// cannot be used (CT / R hold one K tile): ob = 0, and oa * sum(B) is in the
// bias. Needs an NPU that takes NPU_RUN_BEHIND without NPU_RUN_INIT
// (NPU_JobDecode run_db_now): an older one would drain the wrong C half.
bool GemmKSplit(const GemmJob& j) {
  if (!KSplitOk(j.M, j.K, j.N, j.ob) || j.bias == nullptr || j.c_split != 0) return false;
  const int nk = j.K / NPU_KS_K, steps = nk * (j.N / NPU_KS_N);
  const int rw = j.M * (NPU_KS_K / 16);          // A words of a region
  if (j.coh_a) CacheClean(j.a, (uint32_t)(j.M * j.K));
  if (j.coh_b) CacheClean(j.b, (uint32_t)(j.N * j.K));
  if (j.coh_c) CacheFlush(j.c, (uint32_t)((j.M - 1) * j.ldc + j.N));
  QBegin();                                      // queued up to the QEnd below

  struct Step { int n, k, chunk, g; };           // pass, position in it, K chunk, group of the pass
  auto next = [&](Step s) -> Step {
    if (++s.g == NPU_KS_G) {
      s.g = 0;
      if (++s.k == nk) { s.k = 0; ++s.n; }
    }
    s.chunk = (s.n & 1) ? nk - 1 - s.k : s.k;
    return s;
  };
  auto group = [&](const Step& s) { return s.n * NPU_KS_G + s.g; };
  auto index = [&](const Step& s) { return (s.n * nk + s.k) * NPU_KS_G + s.g; };   // of the step: g below
  // A regions: the chunk in each and its parts there (rows in NPU_KS_PARTS
  // parts: an async load of a part fits beside a step's B load)
  const int prow = CeilDiv(j.M, NPU_KS_PARTS);
  const uint32_t all_parts = (1u << NPU_KS_PARTS) - 1u;
  int have[NPU_KS_REGIONS];
  uint32_t parts[NPU_KS_REGIONS];
  for (int i = 0; i < NPU_KS_REGIONS; ++i) { have[i] = -1; parts[i] = 0u; }
  auto shape = [&]() -> uint32_t {
    return NPU_CMD(NPU_SET_SHAPE, (uint32_t)j.M, ((uint32_t)NPU_KS_N << 16) | NPU_KS_K) |
           NPU_CMD(NPU_SET_STRIDE, 0u, (uint32_t)j.ldc);       // dense loads, C stride
  };
  auto has_all = [&](int chunk) { const int reg = chunk % NPU_KS_REGIONS;
                                  return have[reg] == chunk && parts[reg] == all_parts; };
  // the whole chunk, or (part >= 0) its rows part * prow ..
  auto load_a = [&](int chunk, int part, uint32_t fl) -> uint32_t {
    const int reg = chunk % NPU_KS_REGIONS;
    if (have[reg] != chunk) { have[reg] = chunk; parts[reg] = 0u; }
    const uint32_t want = part < 0 ? all_parts : (1u << part);
    if ((parts[reg] & want) == want) return 0u;
    parts[reg] |= want;
    if (part < 0)
      return NPU_CMD(NPU_LOAD_A, (uintptr_t)(j.a + chunk * j.M * NPU_KS_K),
                     NPU_A_BASE(reg * rw) | NPU_A_BESIDE | fl);
    const int r0 = part * prow, rows = Min(prow, j.M - r0);
    if (rows <= 0) return 0u;
    return NPU_CMD(NPU_SET_SHAPE, (uint32_t)rows, ((uint32_t)NPU_KS_N << 16) | NPU_KS_K) |
           NPU_CMD(NPU_LOAD_A, (uintptr_t)(j.a + chunk * j.M * NPU_KS_K + r0 * NPU_KS_K),
                   NPU_A_BASE(reg * rw + r0 * (NPU_KS_K / 16)) | NPU_A_BESIDE | fl);
  };
  // the parts of `chunk` not in A yet, up to *budget of them (null: all)
  auto load_parts = [&](int chunk, int* budget) -> uint32_t {
    uint32_t q = 0u;
    for (int p = 0; p < NPU_KS_PARTS && (budget == nullptr || *budget > 0); ++p) {
      const int reg = chunk % NPU_KS_REGIONS;
      if (have[reg] == chunk && (parts[reg] & (1u << p))) continue;
      q |= load_a(chunk, p, NPU_A_ASYNC);
      if (budget != nullptr) --*budget;
    }
    return q;
  };
  auto load_b = [&](const Step& s, int bank, uint32_t fl) -> uint32_t {
    return NPU_CMD(NPU_LOAD_B, (uintptr_t)(j.b + (group(s) * nk + s.chunk) * (NPU_KS_N * NPU_KS_K)),
                   NPU_BANK(bank) | NPU_B_CT((index(s) >> 1) & 1) | fl);
  };

  const uint32_t act = ((uint32_t)(j.act_max & 0xff) << 16) |
                       ((uint32_t)(j.act_min & 0xff) << 8) | (uint32_t)(j.out_zp & 0xff);
  uint32_t r = NPU_CMD(NPU_SET_QUANT, act, NPU_Q_UNIFORM | NPU_Q_BIAS);
  r |= NPU_CMD(NPU_SET_MULT, (uint32_t)j.mult, (uint32_t)j.shift);
  r |= NPU_CMD(NPU_SET_ZP, 0u, 0u);
  r |= NPU_CMD(NPU_SET_KCONST, 0u, 0u);
  r |= shape();
  const bool bpre = g_bload.valid && g_bload.b == j.b && g_bload.K == NPU_KS_K &&
                    g_bload.nt == NPU_KS_N && !g_bload.kxn;
  int bank = bpre ? g_bload.bank : 0;
  if (bpre) ++g_bprefetch;
  Step s = {0, 0, 0, 0};
  r |= load_a(s.chunk, -1, 0u);
  if (!bpre) r |= load_b(s, bank, 0u);
  for (int g = 0; g < steps && r == 0; ++g) {
    const Step s1 = next(s);
    const bool drain = s.k == nk - 1;
    if (s.k == 0)
      r |= NPU_CMD(NPU_LOAD_Q, (uintptr_t)(j.bias + group(s) * NPU_KS_N),
                   NPU_Q_BIAS_ONLY | NPU_Q_HALF(s.g));
    if (drain) {
      // the next step's B loads beside this RUN (its A chunk is the same one:
      // the other group's, or the next pass's first)
      if (g + 1 < steps) {
        r |= load_b(s1, bank ^ 1, NPU_B_ASYNC);
      }
      else if (g_next_set) {
        r |= PrefetchNow(bank ^ 1, 0);
        r |= shape();
      }
    }
    r |= NPU_CMD(NPU_RUN, (uintptr_t)(j.c + group(s) * NPU_KS_N),
                 (s.k == 0 ? NPU_RUN_INIT : 0u) |
                     (!drain ? NPU_RUN_BG | NPU_RUN_CHALF
                             : NPU_RUN_DRAIN | NPU_RUN_BEHIND | NPU_RUN_CT((g >> 1) & 1) |
                                   NPU_RUN_RBANK(1) |
                                   (g + 1 < steps ? NPU_RUN_BG : NPU_RUN_WAIT)) |
                     NPU_BANK(bank) | NPU_RUN_HALF(s.g) |
                     NPU_RUN_ABASE((s.chunk % NPU_KS_REGIONS) * rw));
    if (!drain) {
      r |= load_b(s1, bank ^ 1, NPU_B_ASYNC);
      r |= load_parts(s1.chunk, nullptr);        // the next step's chunk, whole
      // then up to NPU_KS_LOOK parts of later steps' chunks, earliest first,
      // into regions whose chunk no step before them (this one on) reads:
      // the reader fills the steps whose A is there already
      int budget = NPU_KS_LOOK;
      Step t = s1;
      for (int h = g + 2; h < steps && budget > 0; ++h) {
        t = next(t);
        if (has_all(t.chunk)) continue;
        const int reg = t.chunk % NPU_KS_REGIONS;
        bool busy = false;
        if (have[reg] != t.chunk) {
          Step u = s;
          for (int i = g; i < h && !busy; ++i) {
            busy = have[reg] == u.chunk;
            u = next(u);
          }
        }
        if (busy) break;
        r |= load_parts(t.chunk, &budget);
      }
      r |= shape();                               // M rows again (cfg skip: free when unchanged)
    }
    bank ^= 1;
    s = s1;
  }
  r |= QEnd();
  if (r != 0) {
    JobsFailed();                                // nothing left in the background
    return false;
  }
  return true;
}

}  // namespace

bool Gemm(const GemmJob& j) { return j.ksplit ? GemmKSplit(j) : GemmBatch(&j, 1); }

bool GemmBatch(const GemmJob* js, int nj) {
  if (nj < 1) return true;
  for (int h = 1; h < nj; ++h)
    if (!Alike(js[0], js[h])) {                 // not alike: one by one
      for (int k = 0; k < nj; ++k)
        if (!GemmBatch(&js[k], 1)) return false;
      return true;
    }
  const GemmJob& j = js[0];
  if (!GemmSupported(j.M, j.K, j.N, true)) return false;
  const bool zp = (j.oa != 0) || (j.ob != 0);
  const int kb = CeilDiv(j.K, 16);
  const int mt_max = Min(Min(j.M, NPU_MAX_M), NPU_A_WORDS / kb);
  if (mt_max < 1) return false;
  int nb_max = Min(NPU_B_BLOCKS / kb, NPU_TILE_C_WORDS / mt_max);
  if (zp) nb_max = Min(nb_max, NPU_ZP_MAX_N / 16);
  if (j.c_split != 0 && (j.c_split % 16 != 0 || j.N % j.c_split != 0)) return false;
  // N tile width for at most nb column blocks (inside one c_split block: a
  // multiple of 16 that divides c_split)
  auto nt_for = [&](int nb) {
    int nt = Min(j.N, nb * 16);
    if (j.c_split != 0) {
      nt = Min(nt, j.c_split) / 16 * 16;
      while (nt > 16 && j.c_split % nt != 0) nt -= 16;
    }
    return nt;
  };
  if (nb_max < 1) return false;
  int nt_max = nt_for(nb_max);
  // drain behind (D2): when the stream has two or more full-C tiles (over
  // all jobs), tiles of half a C (M * NB <= 512, NB <= 64): the drain of
  // tile g runs while tile g + 1 loads and streams, across jobs too. One
  // full-C tile in all stays one plain RUN.
  const int nb_db = Min(Min(nb_max, (NPU_TILE_C_WORDS / 2) / mt_max), 64);
  const bool behind = nb_db >= 1 && nj * CeilDiv(j.M, mt_max) * CeilDiv(j.N, nt_max) >= 2;
  if (behind) nt_max = nt_for(nb_db);
  if (nt_max < 1) return false;

  // one job, one M chunk, from a tensor: its A may be in the buffer already
  // (the same input as the FC before, nothing written to A since)
  const int mtiles = CeilDiv(j.M, mt_max), ntiles = CeilDiv(j.N, nt_max);
  const bool one = nj == 1 && mtiles == 1 && j.a_tensor >= 0;
  const bool reuse = one && g_aload.valid && g_aload.tensor == j.a_tensor && g_aload.a == j.a &&
                     g_aload.lda == j.lda && g_aload.M == j.M && g_aload.K == j.K &&
                     g_aload.ob == j.ob;

  // one-time coherence of the whole operands (A not read from memory when
  // reused: no clean)
  for (int h = 0; h < nj; ++h) {
    const GemmJob& x = js[h];
    if (x.coh_a && !reuse) CacheClean(x.a, (uint32_t)((x.M - 1) * x.lda + x.K));
    if (x.coh_b) {
      const uint32_t b_span = x.b_kxn ? (uint32_t)((x.K - 1) * x.ldb + x.N)
                                      : (uint32_t)((x.N - 1) * x.ldb + x.K);
      CacheClean(x.b, b_span);
    }
    if (x.coh_c) {
      const uint32_t c_span = x.c_split == 0
          ? (uint32_t)((x.M - 1) * x.ldc + x.N)
          : (uint32_t)((x.N / x.c_split - 1) * x.c_split_stride + (x.M - 1) * x.ldc + x.c_split);
      CacheFlush(x.c, c_span);
    }
  }

  // queued from here (no pump: it reads STATUS); every exit waits for them.
  // A failure found only then: nothing in A or B is kept for the next GEMM
  if (g_pump == nullptr) QBegin();
  auto fail = [&]() -> bool {
    (void)QEnd();
    JobsFailed();                       // no drain still writing C for the CPU's fallback
    return false;
  };

  // quantization (per tensor) and zero-point terms, once for all jobs
  uint32_t qflags = NPU_Q_UNIFORM | (zp ? NPU_Q_ZP : 0u) | (j.bias ? NPU_Q_BIAS : 0u);
  uint32_t act = ((uint32_t)(j.act_max & 0xff) << 16) | ((uint32_t)(j.act_min & 0xff) << 8) |
                 (uint32_t)(j.out_zp & 0xff);
  uint32_t r = 0;
  r |= NPU_CMD(NPU_SET_QUANT, act, qflags);
  r |= NPU_CMD(NPU_SET_MULT, (uint32_t)j.mult, (uint32_t)j.shift);
  r |= NPU_CMD(NPU_SET_ZP, (uint32_t)j.oa, (uint32_t)j.ob);
  r |= NPU_CMD(NPU_SET_KCONST, (uint32_t)(j.K * j.oa * j.ob), 0u);
  if (r != 0) return fail();

  // Tiles g = 0 .. G - 1 in order (job, M chunk, N tile). With one M chunk a
  // job's whole A is loaded before its first RUN writes C
  // (FcNpuReadsInputFirst relies on it). B of tile g + 1 is loaded into the
  // other bank while tile g runs (NPU_B_ASYNC, either layout); the NPU
  // makes LOAD_A / LOAD_Q wait for it. SET_SHAPE / SET_STRIDE are only
  // registers: the tile's own are set again before its RUN.
  // The tile walk uses counters only (no division: about 35 cycles each on
  // this CPU, and a tile used to need some 25 of them).
  const int G = nj * mtiles * ntiles;
  struct Tile {
    int h, m0, n0, mi, ni;
    uint32_t shape;               // SET_SHAPE rs2 / rs1
    uint32_t mt;
  };
  auto first = [&](Tile* t) {
    t->h = 0; t->mi = 0; t->ni = 0; t->m0 = 0; t->n0 = 0;
  };
  auto fill = [&](Tile* t) {
    const int mt = Min(mt_max, j.M - t->m0), nt = Min(nt_max, j.N - t->n0);
    t->mt = (uint32_t)mt;
    t->shape = ((uint32_t)nt << 16) | (uint32_t)j.K;
  };
  auto next = [&](Tile* t) {
    if (++t->ni < ntiles) { t->n0 += nt_max; return; }
    t->ni = 0; t->n0 = 0;
    if (++t->mi < mtiles) { t->m0 += mt_max; return; }
    t->mi = 0; t->m0 = 0;
    ++t->h;
  };
  auto c_at = [&](const Tile& t) -> int8_t* {
    const GemmJob& x = js[t.h];
    if (x.c_split == 0) return x.c + t.m0 * x.ldc + t.n0;
    // n0 is a multiple of nt_max, which divides c_split
    int blk = 0, off = t.n0;
    while (off >= x.c_split) { off -= x.c_split; ++blk; }
    return x.c + blk * x.c_split_stride + t.m0 * x.ldc + off;
  };
  auto shape = [&](const Tile& t) -> uint32_t { return NPU_CMD(NPU_SET_SHAPE, t.mt, t.shape); };
  // the first B tile prefetched (PrefetchNow): its bank and CT slot
  const int nt0 = Min(nt_max, j.N);
  const bool bpre = g_bload.valid && g_bload.b == j.b && g_bload.ldb == j.ldb && g_bload.K == j.K &&
                    g_bload.nt == nt0 && g_bload.kxn == j.b_kxn && g_bload.oa == j.oa &&
                    g_bload.kconst == j.K * j.oa * j.ob;
  const int ct0 = bpre ? g_bload.ct : 0;
  if (bpre) ++g_bprefetch;
  auto ct_of = [&](int g) { return g == 0 ? ct0 : (g >> 1) & 1; };
  // tile g: B bank g % 2 (async) and CT slot (g / 2) % 2, C / Q half g % 2:
  // the drain behind tile g keeps its half and slot while g + 1 runs and
  // g + 2 loads
  auto load_b = [&](const Tile& t, int g, int bank, bool as) -> uint32_t {
    const GemmJob& x = js[t.h];
    const int8_t* bt = x.b_kxn ? x.b + t.n0 : x.b + t.n0 * x.ldb;
    uint32_t q = NPU_CMD(NPU_SET_STRIDE, (uint32_t)x.ldb, (uint32_t)x.ldc);
    q |= NPU_CMD(NPU_LOAD_B, (uintptr_t)bt,
                 (x.b_kxn ? NPU_B_KXN : 0u) | (as ? NPU_B_ASYNC : 0u) | NPU_BANK(bank) |
                     NPU_B_CT(ct_of(g)));
    return q;
  };

  // R bank (behind only): switched at every LOAD_A, so a LOAD_A (the next M
  // chunk or job) runs while the drain behind reads the other bank's row
  // terms; a tile's drain reads the bank of its A
  int bank = bpre ? g_bload.bank : 0, rbank = 0, aloads = 0;
  if (reuse) ++g_areuse;
  Tile t, tn;
  first(&t);
  fill(&t);
  for (int g = 0; g < G; ++g) {
    const GemmJob& x = js[t.h];
    const bool more = g + 1 < G;
    if (more) {
      tn = t;
      next(&tn);
      fill(&tn);
    }
    r |= shape(t);
    if (t.ni == 0) {
      if (behind && aloads++ > 0) rbank ^= 1;
      r |= NPU_CMD(NPU_SET_STRIDE, (uint32_t)x.lda, (uint32_t)x.ldc);
      if (!reuse) r |= NPU_CMD(NPU_LOAD_A, (uintptr_t)(x.a + t.m0 * x.lda), NPU_A_RBANK(rbank));
      if (one) {
        g_aload.valid = r == 0;
        g_aload.tensor = x.a_tensor;
        g_aload.a = x.a;
        g_aload.lda = x.lda;
        g_aload.M = x.M;
        g_aload.K = x.K;
        g_aload.ob = x.ob;
      }
    }
    if (g == 0 && !bpre) r |= load_b(t, g, bank, false);
    if (x.bias) {
      if (g_pump && g_pump_wait) g_pump_wait();
      r |= NPU_CMD(NPU_LOAD_Q, (uintptr_t)(x.bias + t.n0), NPU_Q_BIAS_ONLY | NPU_Q_HALF(g & 1));
    }
    if (more) {
      r |= shape(tn);
      if (g_pump && g_pump_wait) g_pump_wait();
      r |= load_b(tn, g + 1, bank ^ 1, true);
      ++g_async_seq;
      r |= shape(t);
    }
    else {
      // the next GEMM's first B tile into the other bank (the loader is idle
      // during this last RUN); its CT slot apart from tile G - 2's (its drain
      // may still read it)
      if (g_next_set) {
        r |= PrefetchNow(bank ^ 1, G >= 2 ? ((((G - 2) >> 1) & 1) ^ 1) : 0);
        r |= shape(t);
        // this GEMM's zero points back (the RUN does not use them; a model
        // that applies them at the RUN, the host one, does)
        r |= NPU_CMD(NPU_SET_ZP, (uint32_t)j.oa, (uint32_t)j.ob);
        r |= NPU_CMD(NPU_SET_KCONST, (uint32_t)(j.K * j.oa * j.ob), 0u);
      }
      r |= NPU_CMD(NPU_SET_STRIDE, (uint32_t)x.ldb, (uint32_t)x.ldc);   // C stride of the RUN
    }
    // behind: every tile hands its drain over; the last one also waits for
    // it (NPU_RUN_WAIT), so the call returns with all of C written while its
    // own compute still overlapped the previous drain. The others compute in
    // the background (NPU_RUN_BG): the next tile's LOAD_Q (the other Q half)
    // loads during the compute; what the RUN reads (A, its B bank) waits
    // for it in the NPU's resource table
    r |= NPU_CMD(NPU_RUN, (uintptr_t)c_at(t),
                 NPU_RUN_INIT | NPU_RUN_DRAIN | NPU_BANK(bank) | NPU_RUN_HALF(g & 1) |
                     NPU_RUN_CT(ct_of(g)) | NPU_RUN_RBANK(rbank) |
                     (behind ? NPU_RUN_BEHIND | (more ? ((g_pump || NPU_GEMM_BG) ? NPU_RUN_BG : 0u) : NPU_RUN_WAIT)
                             : 0u));
    if (r != 0) return fail();
    bank ^= 1;
    if (g_pump) g_pump();
    t = tn;
  }
  if (QEnd() != 0) return fail();
  return true;
}

void (*g_pump)(void) = nullptr;
void (*g_pump_wait)(void) = nullptr;
uint32_t g_async_seq = 0;
ALoaded g_aload = {false, -1, nullptr, 0, 0, 0, 0};
BLoaded g_bload = {false, nullptr, 0, 0, 0, false, 0, 0, 0, 0};
int g_bprefetch = 0;
int g_areuse = 0;
CfgLast g_cfg[NPU_SET_EWY + 1] = {};
uint32_t g_cfg_skips = 0;
bool g_q = false;

uint32_t Status(void) { return NPU_CMD(NPU_STATUS, 0u, 0u); }

uint32_t Sync(void) { return NPU_CMD(NPU_SYNC, 0u, 0u); }

bool g_bgout = false;
bool g_bgout_err = false;

void JobsFailed(void) {
  (void)Sync();                         // nothing still runs in the background
  CfgForget();
  g_aload.valid = false;
  g_bload.valid = false;
  if (g_bgout) {                        // the error may have been its COPY's
    g_bgout = false;
    g_bgout_err = true;
  }
}

uint32_t QEnd(void) {
  if (!g_q) return 0;
  g_q = false;
  const uint32_t r = NPU_CMD(NPU_QDRAIN, 0u, 0u);
  if (r != 0) JobsFailed();
  return r;
}

void BgOutWait(void) {
  if (!g_bgout) return;
  g_bgout = false;
  if (Sync() != 0) g_bgout_err = true;
}

// ---------------- elementwise ----------------
//
// A buffer: the column / scalar operands once at word 0 (X, then Y), then
// two regions for the row chunks' full / row operands (X, then Y): the
// next chunk loads (async) while the current one runs (EwPipeline). The
// ARITH block (3 KiB) is loaded once per job.

bool EwSupported(int C) {
// NPU_HOST_MODEL: a host build whose software_cfu_raw is a functional model
// of the NPU's elementwise commands (verification only)
#if defined(NPU_OFF) || (!defined(__riscv) && !defined(NPU_HOST_MODEL))
  (void)C;
  return false;
#else
  return C >= 1 && C <= NPU_MAX_KN;
#endif
}

namespace {

// A words of an operand per row (full / row) or in all (col / scalar)
int EwRowWords(int mode, int cb) { return mode == kEwFull ? cb : (mode == kEwRow ? 1 : 0); }
int EwFixWords(int mode, int cb) { return mode == kEwCol ? cb : (mode == kEwScalar ? 1 : 0); }

// source bytes of an operand (for the coherence clean)
uint32_t EwSpan(int mode, int R, int C) {
  switch (mode) {
    case kEwFull: return (uint32_t)(R * C);
    case kEwRow: return (uint32_t)R;
    case kEwCol: return (uint32_t)C;
    default: return 1u;
  }
}

// LOAD_A of rows x len bytes (dense) at A word `base`
uint32_t EwLoad(const int8_t* p, int rows, int len, int base, uint32_t flags = 0) {
  uint32_t r = NPU_CMD(NPU_SET_SHAPE, (uint32_t)rows, (16u << 16) | (uint32_t)len);
  r |= NPU_CMD(NPU_SET_STRIDE, 0u, 0u);
  r |= NPU_CMD(NPU_LOAD_A, (uintptr_t)p, NPU_A_BASE(base) | flags);
  return r;
}

// SET_EWX / SET_EWY rs2 (funct7 must be a constant of the instruction)
uint32_t EwStep(int mode, int cb) {
  const uint32_t cstep = (mode == kEwFull || mode == kEwCol) ? NPU_EW_CSTEP : 0u;
  return cstep | (uint32_t)EwRowWords(mode, cb);
}

}  // namespace

uint32_t LoadA(const void* p, int rows, int len, int ld, int base, uint32_t flags) {
  uint32_t r = NPU_CMD(NPU_SET_SHAPE, (uint32_t)rows, (16u << 16) | (uint32_t)len);
  r |= NPU_CMD(NPU_SET_STRIDE, (uint32_t)ld, 0u);
  r |= NPU_CMD(NPU_LOAD_A, (uintptr_t)p, NPU_A_BASE(base) | flags);
  return r;
}

uint32_t LoadTable(const void* p, int rows, int len, uint32_t flags) {
  uint32_t r = NPU_CMD(NPU_SET_SHAPE, (uint32_t)rows, (16u << 16) | (uint32_t)len);
  r |= NPU_CMD(NPU_SET_STRIDE, 0u, 0u);
  r |= NPU_CMD(NPU_LOAD_A, (uintptr_t)p, NPU_A_TABLE | flags);
  return r;
}

uint32_t LoadThresholds(const int32_t* thr, uint32_t flags) {
  uint32_t r = NPU_CMD(NPU_SET_SHAPE, 1u, (16u << 16) | 1020u);
  r |= NPU_CMD(NPU_SET_STRIDE, 0u, 0u);
  r |= NPU_CMD(NPU_LOAD_A, (uintptr_t)thr, NPU_A_TABLE | NPU_A_BASE(NPU_TABLE_THR_WORD) | flags);
  return r;
}

uint32_t EwRowThrToA(int R, int C, int xb, int dst, uint32_t flags) {
  const uint32_t cb = (uint32_t)(C + 15) / 16;
  uint32_t r = NPU_CMD(NPU_SET_EWX, (uint32_t)xb, NPU_EW_CSTEP | cb);
  r |= NPU_CMD(NPU_SET_EWSHAPE, (uint32_t)R, NPU_EW_MODE(NPU_EWM_RSUM) | (uint32_t)C);
  r |= NPU_CMD(NPU_EW_RUN, (1u << 16) | (uint32_t)dst, NPU_EW_TOA | NPU_EW_THR | flags);
  return r;
}

uint32_t EwRun(uint32_t mode, int R, int C, int xb, uint32_t xstep, int yb, uint32_t ystep,
               void* out, int ldo, uint32_t flags) {
  uint32_t r = NPU_CMD(NPU_SET_EWX, (uint32_t)xb, xstep);
  r |= NPU_CMD(NPU_SET_EWY, (uint32_t)yb, ystep);
  r |= NPU_CMD(NPU_SET_EWSHAPE, (uint32_t)R, NPU_EW_MODE(mode) | (uint32_t)C);
  r |= NPU_CMD(NPU_SET_STRIDE, 0u, (uint32_t)ldo);
  r |= NPU_CMD(NPU_EW_RUN, (uintptr_t)out, flags);
  return r;
}

uint32_t EwRunToA(uint32_t mode, int R, int C, int xb, uint32_t xstep, int yb, uint32_t ystep,
                  int dst, int dst_rstep, uint32_t flags) {
  uint32_t r = NPU_CMD(NPU_SET_EWX, (uint32_t)xb, xstep);
  r |= NPU_CMD(NPU_SET_EWY, (uint32_t)yb, ystep);
  r |= NPU_CMD(NPU_SET_EWSHAPE, (uint32_t)R, NPU_EW_MODE(mode) | (uint32_t)C);
  r |= NPU_CMD(NPU_EW_RUN, ((uint32_t)dst_rstep << 16) | (uint32_t)dst, NPU_EW_TOA | flags);
  return r;
}

bool Copy(const void* src, void* dst, uint32_t n) {
  if (!EwSupported(1) || n == 0) return false;
  // rows of 2048 bytes (128 A words) in chunks (overlapped), then the tail
  constexpr int kW = 2048, kHalf = NPU_A_WORDS / 2 / (kW / 16);
  const int8_t* s = static_cast<const int8_t*>(src);
  int8_t* d = static_cast<int8_t*>(dst);
  CacheClean(s, n);
  CacheFlush(d, n);
  const int rows = (int)(n / kW);
  uint32_t r = 0;
  if (rows > 0) {
    const int rc = EwChunkRows(rows, (uint32_t)rows * kW, kHalf);
    const int nch = CeilDiv(rows, rc);
    auto load = [&](int c, int reg, uint32_t fl, int part) -> uint32_t {
      if (part != 0) return 0u;
      const int r0 = c * rc;
      return LoadA(s + r0 * kW, Min(rc, rows - r0), kW, 0, reg * (NPU_A_WORDS / 2), fl);
    };
    auto run = [&](int c, int reg, uint32_t fl) -> uint32_t {
      const int r0 = c * rc;
      return EwRun(NPU_EWM_COPY, Min(rc, rows - r0), kW, reg * (NPU_A_WORDS / 2),
                   NPU_EW_CSTEP | (kW / 16), 0, 0u, d + r0 * kW, 0, fl);
    };
    r = EwPipeline(nch, load, run);
    if (r != 0) return false;
  }
  const uint32_t off = (uint32_t)rows * kW;
  if (off < n) {
    const int len = (int)(n - off);
    r |= LoadA(s + off, 1, len, 0, 0);
    r |= EwRun(NPU_EWM_COPY, 1, len, 0, NPU_EW_CSTEP | (uint32_t)CeilDiv(len, 16), 0, 0u,
               d + off, 0);
  }
  return r == 0;
}

bool Transpose0213(const int8_t* in, int8_t* out, int A, int B, int D) {
  if (!EwSupported(D) || A < 1 || B < 1 || A * B > NPU_MAX_M) return false;
  const int dw = CeilDiv(D, 16);
  const int half = NPU_A_WORDS / 2;
  if (B * dw > half) return false;
  const uint32_t n = (uint32_t)(A * B * D);
  // out over in (a RESHAPE alias): the whole input is loaded before the
  // first output byte is written (one chunk), or nothing is done
  const bool overlap = in < out + n && out < in + n;
  if (overlap && A * B * dw > NPU_A_WORDS) return false;
  CacheClean(in, n);
  CacheFlush(out, n);
  // the input as A * B rows of D (row a * B + b), loaded in chunks of ac
  // values of a (B * ac rows) to A region reg
  const int ac = overlap ? A : EwChunkRows(A, n, half / (B * dw));
  const int nch = CeilDiv(A, ac);
  auto load = [&](int c, int reg, uint32_t fl, int part) -> uint32_t {
    if (part != 0) return 0u;
    const int a0 = c * ac;
    return LoadA(in + a0 * B * D, Min(ac, A - a0) * B, D, 0, reg * half, fl);
  };
  auto run = [&](int c, int reg, uint32_t fl) -> uint32_t {
    const int a0 = c * ac, an = Min(ac, A - a0), base = reg * half;
    uint32_t r = 0;
    if (B <= A) {
      // one run per b: rows a = a0 .. (step B rows) -> out[b][a0 ..], dense
      for (int b = 0; b < B && r == 0; ++b)
        r |= EwRun(NPU_EWM_COPY, an, D, base + b * dw, NPU_EW_CSTEP | (uint32_t)(B * dw), 0, 0u,
                   out + (b * A + a0) * D, 0, fl);
    }
    else {
      // one run per a: rows b = 0 .. B - 1 (consecutive) -> out[.][a], row stride A * D
      for (int a = 0; a < an && r == 0; ++a)
        r |= EwRun(NPU_EWM_COPY, B, D, base + a * B * dw, NPU_EW_CSTEP | (uint32_t)dw, 0, 0u,
                   out + (a0 + a) * D, A * D, fl);
    }
    return r;
  };
  return EwPipeline(nch, load, run) == 0;
}

bool RowSums(const int8_t* in, int R, int C, int32_t* sums) {
  if (!EwSupported(C) || R < 1) return false;
  const int cb = CeilDiv(C, 16);
  const int half = NPU_A_WORDS / 2;
  const int rc = EwChunkRows(R, (uint32_t)(R * C), Min(NPU_MAX_M, half / cb));
  const int nch = CeilDiv(R, rc);
  CacheClean(in, (uint32_t)(R * C));
  CacheFlush(sums, (uint32_t)(R * 4));
  auto load = [&](int c, int reg, uint32_t fl, int part) -> uint32_t {
    if (part != 0) return 0u;
    const int r0 = c * rc;
    return LoadA(in + r0 * C, Min(rc, R - r0), C, 0, reg * half, fl);
  };
  auto run = [&](int c, int reg, uint32_t fl) -> uint32_t {
    const int r0 = c * rc;
    return EwRun(NPU_EWM_RSUM, Min(rc, R - r0), C, reg * half, NPU_EW_CSTEP | (uint32_t)cb, 0,
                 0u, sums + r0, 0, fl);
  };
  return EwPipeline(nch, load, run) == 0;
}

bool Ew(const EwJob& j) {
  if (!EwSupported(j.C) || j.R < 1 || j.arith == nullptr) return false;
  const int cb = CeilDiv(j.C, 16);
  const int fx = EwFixWords(j.x_mode, cb), fy = EwFixWords(j.y_mode, cb);
  const int xw = EwRowWords(j.x_mode, cb), yw = EwRowWords(j.y_mode, cb);
  const int wr = xw + yw;
  const int rb = fx + fy;                      // first word of the row operands
  const int half = (NPU_A_WORDS - rb) / 2;     // the two A regions of the row chunks
  int rc = NPU_MAX_M;
  if (wr > 0) {
    if (half / wr < 1) return false;
    rc = EwChunkRows(j.R, (uint32_t)(j.R * j.C), Min(NPU_MAX_M, half / wr));
  }
  const int nch = CeilDiv(j.R, rc);

  CacheClean(j.x, EwSpan(j.x_mode, j.R, j.C));
  CacheClean(j.y, EwSpan(j.y_mode, j.R, j.C));
  CacheFlush(j.out, (uint32_t)(j.R * j.C));

  // the ARITH block (768 words: 3 rows of 1 KiB) to the lane tables
  uint32_t r = LoadTable(j.arith, 3, 1024);
  const uint32_t mode = (uint32_t)j.arith_mode;
  if (fx) r |= EwLoad(j.x, 1, j.x_mode == kEwCol ? j.C : 1, 0);
  if (fy) r |= EwLoad(j.y, 1, j.y_mode == kEwCol ? j.C : 1, fx);
  if (r != 0) return false;

  // chunk c: rows r0 .. r0 + rt - 1; in its region X rows, then Y rows
  // (part 0: the first row operand, part 1: Y when X also has rows)
  auto load = [&](int c, int reg, uint32_t fl, int part) -> uint32_t {
    const int r0 = c * rc, rt = Min(rc, j.R - r0);
    const int at = rb + reg * half;
    const int py = xw ? 1 : 0;                 // the part of Y
    uint32_t q = 0;
    if (part == 0 && j.x_mode == kEwFull) q |= EwLoad(j.x + r0 * j.C, rt, j.C, at, fl);
    if (part == 0 && j.x_mode == kEwRow)  q |= EwLoad(j.x + r0, rt, 1, at, fl);
    if (part == py && j.y_mode == kEwFull) q |= EwLoad(j.y + r0 * j.C, rt, j.C, at + rt * xw, fl);
    if (part == py && j.y_mode == kEwRow)  q |= EwLoad(j.y + r0, rt, 1, at + rt * xw, fl);
    return q;
  };
  auto run = [&](int c, int reg, uint32_t fl) -> uint32_t {
    const int r0 = c * rc, rt = Min(rc, j.R - r0);
    const int at = rb + reg * half;
    const int xb = xw ? at : 0, yb = yw ? at + rt * xw : fx;
    return EwRun(mode, rt, j.C, xb, EwStep(j.x_mode, cb), yb, EwStep(j.y_mode, cb),
                 j.out + r0 * j.C, 0, fl);
  };
  return EwPipeline(nch, load, run) == 0;
}

}  // namespace npu
