#!/usr/bin/env python3
"""Check analytical/gemm_model.traffic() against a brute-force buffer simulation.

Walks the tiled loop nest tile by tile. Each operand has its own buffer with
the capacity traffic() is given, managed LRU; every miss is a DRAM read.
The C buffer holds int32 accumulators: evicting an unfinished one writes
4 B / element, touching it again reads 4 B / element back, and a finished
tile writes c_out bytes / element once.

Also checks caps=None (single-tile reuse rule) against buffers that hold
exactly one tile each. Exit 0 when every random case matches.
"""

import random
import sys
from collections import OrderedDict
from itertools import product
from math import ceil

from analytical.gemm_model import ELEM_BYTES, Mapping, Shape, traffic


class Lru:
    """cap bytes, or cap entries when one_entry (the single-tile rule)."""
    def __init__(self, cap, one_entry=False):
        self.cap, self.used, self.d = (1 if one_entry else cap), 0, OrderedDict()
        self.one_entry = one_entry

    def touch(self, key, size):
        if self.one_entry:
            size = 1
        """True on a hit. On a miss inserts key and returns the evicted keys."""
        if key in self.d:
            self.d.move_to_end(key)
            return True, []
        out = []
        while self.used + size > self.cap:
            k, sz = self.d.popitem(last=False)
            self.used -= sz
            out.append(k)
        self.d[key] = size
        self.used += size
        return False, out


def simulate(s: Shape, m: Mapping, c_out: int, caps):
    """caps = (A, B, C) bytes, or None: every buffer holds one tile."""
    one = caps is None
    caps = caps or (0, 0, 0)
    T = {"m": ceil(s.M / m.Mt), "n": ceil(s.N / m.Nt), "k": ceil(s.K / m.Kt)}
    size = {"m": lambda i: min(m.Mt, s.M - i * m.Mt), "n": lambda i: min(m.Nt, s.N - i * m.Nt),
            "k": lambda i: min(m.Kt, s.K - i * m.Kt)}
    buf = {"A": Lru(caps[0], one), "B": Lru(caps[1], one), "bias": Lru(caps[1], one), "C": Lru(caps[2], one)}
    a = b = c = 0
    done = {}
    for it in product(*(range(T[d]) for d in m.order)):
        i = dict(zip(m.order, it))
        sm, sn, sk = size["m"](i["m"]), size["n"](i["n"]), size["k"](i["k"])
        if not buf["A"].touch((i["m"], i["k"]), sm * sk)[0]:
            a += sm * sk
        if not buf["B"].touch((i["k"], i["n"]), sk * sn)[0]:
            b += sk * sn
        if not buf["bias"].touch(i["n"], sn * 4)[0]:
            b += sn * 4
        key = (i["m"], i["n"])
        hit, ev = buf["C"].touch(key, sm * sn * 4)
        for e in ev:                                   # spill unfinished accumulators
            if done.get(e, 0) < T["k"]:
                c += 4 * size["m"](e[0]) * size["n"](e[1])
        if not hit and done.get(key, 0):               # bring partial sums back
            c += 4 * sm * sn
        done[key] = done.get(key, 0) + 1
        if done[key] == T["k"]:
            c += c_out * sm * sn
    return a, b, c


def main():
    rng = random.Random(0)
    bad = 0
    n_cases = 4000
    for case in range(n_cases):
        divisible = case % 2 == 0
        tm, tn, tk = (rng.choice([1, 2, 4, 8, 16]) for _ in range(3))
        if divisible:
            M, N, K = tm * rng.randint(1, 5), tn * rng.randint(1, 5), tk * rng.randint(1, 5)
        else:
            M, N, K = rng.randint(1, 60), rng.randint(1, 60), rng.randint(1, 60)
        s = Shape("FULLY_CONNECTED", "x", 1, M, K, N, True, "NxK", False, False)
        m = Mapping(min(tm, M), min(tn, N), min(tk, K), rng.choice(["mnk", "mkn", "nmk", "nkm", "kmn", "knm"]))
        c_out = rng.choice([1, 4])
        # capacity: at least one tile of each, up to about the whole operand
        caps = (rng.randint(m.Mt * m.Kt, M * K + 1), rng.randint(max(m.Kt * m.Nt, m.Nt * 4), K * N + N * 4 + 1),
                rng.randint(m.Mt * m.Nt * 4, M * N * 4 + 1))
        model = traffic(s, m, c_out, caps)[:3]
        sim = simulate(s, m, c_out, caps)
        # caps=None (single-tile rule) == every buffer holds exactly one tile
        single = traffic(s, m, c_out)[:3]
        sim1 = simulate(s, m, c_out, None)
        if single != sim1:
            bad += 1
            if bad <= 10:
                print(f"MISMATCH single-tile M{M} K{K} N{N} {m} model={single} sim={sim1}")
        if model != sim:
            bad += 1
            if bad <= 10:
                print(f"MISMATCH {'div' if divisible else 'rem'} M{M} K{K} N{N} {m} caps={caps} "
                      f"model={model} sim={sim}")
    print(f"{n_cases} cases, {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
