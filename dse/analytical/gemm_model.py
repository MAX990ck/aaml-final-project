"""Latency of one GEMM layer on one NPU config, and the best tiling for it.

Two levels:
  DRAM <-> on-chip buffers : buffer tile (Mt, Nt, Kt) + loop order over m, n, k
  buffers -> compute array : Dataflow.tile_cycles(mt, nt, kt)

DRAM traffic per operand. Loops with one trip are dropped first. An operand
is re-fetched once per iteration of a loop that does not index it and sits
outside its innermost indexing loop, unless the operand's resident footprint
fits on chip (inter-tile reuse):
  footprint(loop i) = data of the operand touched by every loop inside i
                      (full dimension for loops inside i, one tile otherwise)
  footprint x elem bytes <= capacity  ->  that loop costs no re-fetch
Capacity is buf / 2 with double buffering (the next footprint must stream in
alongside), buf_c for the int32 accumulators. The same rule decides partial
sums: if k is not innermost and the C footprint inside k does not fit buf_c,
int32 partial sums spill to DRAM. A footprint that does not fit is re-fetched
whole (all or nothing: LRU on a cyclic pattern; a hand-planned partial keep
could do better). With no capacities this is the single-tile reuse rule.

Layer latency:
  core  = max(compute, dram, ppu) + first-tile load   (double buffering)
        = compute + dram + ppu                         (otherwise)
  total = core + commands + coherence + CPU requant + CPU zero-point fix
"""

from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations, product
from math import ceil

from .dataflows import DATAFLOWS, NpuConfig
from .platform import Platform

ORDERS = ["".join(p) for p in permutations("mnk")]
RELEVANT = {"A": "mk", "B": "kn", "C": "mn", "bias": "n"}


@dataclass(frozen=True)
class Shape:
    """What the model needs from a GemmLayer; hashable so results cache."""
    op: str
    role: str
    batch: int
    M: int
    K: int
    N: int
    b_const: bool
    b_layout: str        # "NxK" or "KxN"
    a_zp: bool
    b_zp: bool

    @classmethod
    def from_layer(cls, g) -> "Shape":
        return cls(g.op, g.role, g.batch, g.M, g.K, g.N, g.b_const, g.b_layout, g.a_zp != 0, g.b_zp != 0)

    @property
    def macs(self) -> int:
        return self.batch * self.M * self.K * self.N


@dataclass(frozen=True)
class Mapping:
    Mt: int
    Nt: int
    Kt: int
    order: str           # outer -> inner, e.g. "nmk"


@dataclass
class LayerResult:
    shape: Shape
    mapping: Mapping
    compute: float
    dram: float
    ppu: float
    core: float
    cmd: float
    coh: float
    cpu_requant: float
    cpu_zp: float
    total: float
    dram_bytes: float
    bytes_a: float
    bytes_b: float
    bytes_c: float

    @property
    def bound(self) -> str:
        parts = {"compute": self.compute, "dram": self.dram, "ppu": self.ppu,
                 "cpu/cmd/coh": self.cmd + self.coh + self.cpu_requant + self.cpu_zp}
        return max(parts, key=parts.get)

    @property
    def oi(self) -> float:
        """Operational intensity, MACs per DRAM byte."""
        return self.shape.macs / self.dram_bytes if self.dram_bytes else float("inf")


def _splits(D: int, T: int):
    full, rem = divmod(D, T)
    out = [(T, full)] if full else []
    if rem:
        out.append((rem, 1))
    return out


@lru_cache(maxsize=None)
def compute_cycles(df_name: str, rows: int, cols: int, depth: int, M: int, N: int, K: int,
                   Mt: int, Nt: int, Kt: int) -> int:
    df = DATAFLOWS[df_name]
    c = NpuConfig(df_name, rows, cols, depth)
    tot = 0
    for mt, cm in _splits(M, Mt):
        for nt, cn in _splits(N, Nt):
            for kt, ck in _splits(K, Kt):
                tot += cm * cn * ck * df.tile_cycles(c, mt, nt, kt)
    return tot


ELEM_BYTES = {"A": 1, "B": 1, "C": 4, "bias": 4}   # C here = int32 partial sums


@lru_cache(maxsize=None)
def traffic(s: Shape, m: Mapping, c_out_bytes: int,
            caps: tuple[int, int, int] | None = None,
            prepack: bool = False) -> tuple[float, float, float, dict, float]:
    """(A bytes, B bytes, C bytes, contiguous run length per stream, partial-sum bytes).

    C bytes = final outputs (c_out bytes each) + int32 partial-sum spill; the
    spill is also returned on its own because its runs are 4 B per element.

    caps = (A, B, C) bytes a resident footprint may occupy (inter-tile reuse),
    or None for the single-tile reuse rule. prepack: constant weights were
    re-laid tile-major at Prepare time, so every B tile is one contiguous run.
    """
    T = {"m": ceil(s.M / m.Mt), "n": ceil(s.N / m.Nt), "k": ceil(s.K / m.Kt)}
    tile = {"m": min(m.Mt, s.M), "n": min(m.Nt, s.N), "k": min(m.Kt, s.K)}
    full = {"m": s.M, "n": s.N, "k": s.K}
    order = [d for d in m.order if T[d] > 1]
    cap = None if caps is None else {"A": caps[0], "B": caps[1], "bias": caps[1], "C": caps[2]}

    # A dimension splits into full tiles and one remainder tile; a remainder
    # footprint is smaller and may fit where a full one does not.
    splits = {d: _splits(full[d], tile[d]) for d in "mnk"}

    def fits(op: str, i: int, sizes: dict) -> bool:
        """Does the op's data touched inside loop order[i] stay on chip?"""
        if cap is None:
            return False
        inner = set(order[i + 1:])
        f = ELEM_BYTES[op]
        for d in RELEVANT[op]:
            f *= full[d] if d in inner else sizes[d]
        return f <= cap[op]

    def volume(op: str, per_elem) -> float:
        """sum over the op's elements of per_elem(tile sizes holding that element)."""
        dims = RELEVANT[op]
        tot = 0
        for combo in product(*(splits[d] for d in dims)):
            sizes = {d: sz for d, (sz, _) in zip(dims, combo)}
            elems = 1
            for sz, cnt in combo:
                elems *= sz * cnt
            tot += elems * per_elem(sizes)
        return tot

    def refetch(op: str):
        rel = [i for i, d in enumerate(order) if d in RELEVANT[op]]

        def f(sizes):
            r = 1
            for i, d in enumerate(order[: max(rel)] if rel else []):
                if d not in RELEVANT[op] and not fits(op, i, sizes):
                    r *= T[d]
            return r
        return f

    a = s.batch * volume("A", refetch("A"))
    b = (1 if s.b_const and s.batch == 1 else s.batch) * volume("B", refetch("B"))
    if s.b_const:
        b += 4 * volume("bias", refetch("bias"))                # int32 bias (+ folded input zp)
    k_inner = "k" not in order or all(order.index("k") > order.index(d) for d in "mn" if d in order)

    def spill(sizes):  # int32 partial sums go out and come back once per extra k tile unless they stay
        if k_inner or fits("C", order.index("k"), sizes):
            return 0
        return 8 * (T["k"] - 1)
    c_psum = s.batch * volume("C", spill)
    cbytes = s.batch * s.M * s.N * c_out_bytes + c_psum

    c_row = s.N * m.Mt if m.Nt == s.N else m.Nt                 # contiguous C elements
    runs = {
        "A": s.K * m.Mt if m.Kt == s.K else m.Kt,
        "B": (min(m.Kt, s.K) * min(m.Nt, s.N) if prepack and s.b_const
              else (s.K * m.Nt if m.Kt == s.K else m.Kt) if s.b_layout == "NxK"
              else (s.N * m.Kt if m.Nt == s.N else m.Nt)),
        "C": c_out_bytes * c_row,
        "C_psum": 4 * c_row,                                     # int32 partial sums
    }
    return a, b, cbytes, runs, c_psum


def evaluate(s: Shape, cfg: NpuConfig, m: Mapping, p: Platform) -> LayerResult | None:
    df = DATAFLOWS[cfg.dataflow]
    db = 2 if cfg.double_buffer else 1
    # buffer capacity (Gemv streams A / C straight through, Simd holds one vector each)
    if df.name not in ("gemv", "simd"):
        if m.Mt * m.Kt * db > cfg.buf_a or m.Kt * m.Nt * db > cfg.buf_b or m.Mt * m.Nt * 4 > cfg.buf_c:
            return None
    elif df.name == "gemv" and m.Nt * m.Kt > cfg.buf_b:
        return None
    if not df.mapping_ok(cfg, s, m.Mt, m.Nt, m.Kt, m.order):
        return None

    c_out = 1 if cfg.hw_requant else 4
    caps = None
    if p.inter_tile_reuse and df.scratchpad:
        caps = (cfg.buf_a // db, cfg.buf_b // db, cfg.buf_c)
    a, b, cb, runs, c_psum = traffic(s, m, c_out, caps, p.prepack_weights and s.b_const)
    n_out = min(cfg.outstanding, p.axi_max_outstanding)   # the interconnect accepts no more
    dram = (p.dram_cycles(a, runs["A"], n_out) + p.dram_cycles(b, runs["B"], n_out)
            + p.dram_cycles(cb - c_psum, runs["C"], n_out) + p.dram_cycles(c_psum, runs["C_psum"], n_out))
    compute = s.batch * compute_cycles(cfg.dataflow, cfg.rows, cfg.cols, cfg.depth,
                                       s.M, s.N, s.K, m.Mt, m.Nt, m.Kt)
    outs = s.batch * s.M * s.N
    ppu = outs / cfg.ppu_lanes if cfg.hw_requant else 0.0

    if cfg.double_buffer:
        first = (p.dram_cycles(min(m.Mt * m.Kt, s.M * s.K), runs["A"], n_out)
                 + p.dram_cycles(m.Kt * m.Nt, runs["B"], n_out))
        core = max(compute, dram, ppu) + first
    else:
        core = compute + dram + ppu

    n_tiles = s.batch * ceil(s.M / m.Mt) * ceil(s.N / m.Nt) * ceil(s.K / m.Kt)
    cmd = (n_tiles * df.cmds_per_tile(cfg) + 3) * p.cmd_cycles

    # Coherence: activations the CPU wrote (A, and B for BMM) and the output C.
    act_bytes = s.batch * s.M * s.K + (0 if s.b_const else s.batch * s.K * s.N)
    # The CPU just wrote the activations: up to a D-cache full of them are dirty.
    # Everything else (older activations, the output range) is assumed absent.
    lines = (act_bytes + outs * c_out) / p.coh_line_bytes
    dirty = min(act_bytes / p.coh_line_bytes, p.dcache_lines)
    if p.coh_mode == "cache_walk":   # one scan of the D-cache per layer, write back the dirty lines in range
        coh = p.dcache_lines * p.coh_walk_cycles + dirty * (p.coh_dirty_cycles - p.coh_resident_cycles)
    else:                            # Lab 5: one D-cache operation per line of every range
        coh = dirty * p.coh_dirty_cycles + (lines - dirty) * p.coh_absent_cycles

    cpu_rq = 0.0 if cfg.hw_requant else outs * p.cpu_requant_cycles
    # FC: weight zp = 0, input zp folds into the bias at Prepare time -> free.
    # BMM: both zps non-zero; without hw_zp the CPU needs row sums of A and column sums of B.
    cpu_zp = 0.0
    if not cfg.hw_zp and not s.b_const and (s.a_zp or s.b_zp):
        cpu_zp = s.batch * (s.M * s.K + s.K * s.N) * p.cpu_zp_cycles + outs * p.cpu_zp_cycles

    total = core + cmd + coh + cpu_rq + cpu_zp
    return LayerResult(s, m, compute, dram, ppu, core, cmd, coh, cpu_rq, cpu_zp, total, a + b + cb, a, b, cb)


def _cands(D: int, step: int, extra: tuple = ()) -> list[int]:
    out = {D}
    v = max(step, 1)
    while v < D:
        out.add(v)
        v *= 2
    out.update(x for x in extra if 0 < x <= D)
    return sorted(out)


def best_mapping(s: Shape, cfg: NpuConfig, p: Platform) -> LayerResult | None:
    df = DATAFLOWS[cfg.dataflow]
    gm, gn, gk = df.tile_granularity(cfg)
    best = None
    for Mt in _cands(s.M, gm, (1,) if df.name in ("gemv", "simd") else ()):
        for Nt in _cands(s.N, gn, (1,) if df.name == "simd" else ()):
            for Kt in _cands(s.K, gk):
                for order in ORDERS:
                    r = evaluate(s, cfg, Mapping(Mt, Nt, Kt, order), p)
                    if r is not None and (best is None or r.total < best.total):
                        best = r
    return best
