#!/usr/bin/env python3
"""Per-layer comparison of dataflows at equal resources.

Every dataflow gets 256 MACs, the same buffers, pack2, 2 reads in flight and
the same clock, so differences come from the dataflow alone. For each GEMM
shape it prints the total and the compute-only cycles of every dataflow, the
winner, and what a per-layer pick of the best dataflow would save over WS.

Usage:
  .venv/bin/python layer_compare.py [--tokens public|full|12,45] [--clock-mhz 65]
"""

import argparse
from collections import Counter, defaultdict

from analytical.dataflows import NpuConfig
from analytical.gemm_model import Shape, best_mapping
from analytical.platform import Platform
from analytical.token_skip import PUBLIC_VALID_TOKENS, skip_tokens
from run_dse import DEFAULT_MODEL
from tflite_parser.gemm import extract_gemms
from tflite_parser.model import load_tflite

K = 1024
BUF = dict(buf_a=128 * K, buf_b=32 * K, buf_c=64 * K, dsp_pack=2, outstanding=2)
CONFIGS = {
    "ws 16x16": NpuConfig("ws", 16, 16, 1, **BUF),
    "os 16x16": NpuConfig("os", 16, 16, 1, **BUF),
    "is 16x16": NpuConfig("is", 16, 16, 1, **BUF),
    "cube 4x16x4": NpuConfig("cube", 4, 16, 4, **BUF),
    "cube 8x8x4": NpuConfig("cube", 8, 8, 4, **BUF),
    "cube 16x4x4": NpuConfig("cube", 16, 4, 4, **BUF),
    "cube 4x4x16": NpuConfig("cube", 4, 4, 16, **BUF),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", default="public")
    ap.add_argument("--clock-mhz", type=float, default=65)
    ap.add_argument("--coh", default="range", choices=["range", "cache_walk"])
    args = ap.parse_args()

    p = Platform(clock_hz=args.clock_mhz * 1e6, coh_mode=args.coh)
    gemms = extract_gemms(load_tflite(str(DEFAULT_MODEL)))
    cases = ([None] if args.tokens == "full" else
             PUBLIC_VALID_TOKENS if args.tokens == "public" else [int(x) for x in args.tokens.split(",")])
    weights = Counter()
    for nv in cases:
        for g in (gemms if nv is None else skip_tokens(gemms, nv, True)):
            weights[Shape.from_layer(g)] += 1 / len(cases)

    names = list(CONFIGS)
    res = {(s, n): best_mapping(s, CONFIGS[n], p) for s in weights for n in names}
    ms = lambda c: c / (args.clock_mhz * 1e3)

    # group shapes by role and M (token count), weighted by how often they occur
    groups = defaultdict(list)
    for s, w in weights.items():
        groups[(s.role, s.M if s.role not in ("attn_qk", "attn_av") else s.M, s.K, s.N, s.batch)].append((s, w))

    print(f"tokens={args.tokens}, {args.clock_mhz:g} MHz, coherence={args.coh}; "
          f"every dataflow: 256 MAC, A128K B32K C64K, pack2, 2 in flight")
    print("cells: total ms (compute-only ms); * = fastest total\n")
    hdr = f"{'role':<10}{'MxKxN':>16}"
    print(hdr + "".join(f"{n:>21}" for n in names))
    tot = Counter()
    oracle = 0.0
    wins = Counter()
    for key in sorted(groups, key=lambda k: -sum(w * res[(s, 'ws 16x16')].total for s, w in groups[k])):
        role, M, Kd, N, b = key
        t = {n: sum(w * res[(s, n)].total for s, w in groups[key]) for n in names}
        c = {n: sum(w * res[(s, n)].compute for s, w in groups[key]) for n in names}
        best = min(t, key=t.get)
        wins[best] += 1
        for n in names:
            tot[n] += t[n]
        oracle += t[best]
        if ms(t["ws 16x16"]) < 0.05:
            continue
        shape = f"{'%dx' % b if b > 1 else ''}{M}x{Kd}x{N}"
        cells = "".join(f"{('*' if n == best else '') + f'{ms(t[n]):.2f} ({ms(c[n]):.2f})':>21}" for n in names)
        print(f"{role:<10}{shape:>16}{cells}")

    print("\n" + f"{'total':<26}" + "".join(f"{ms(tot[n]):>21.1f}" for n in names))
    ws = tot["ws 16x16"]
    print(f"\nper-layer best dataflow (oracle): {ms(oracle):.1f} ms vs WS only {ms(ws):.1f} ms "
          f"({1 - oracle / ws:.2%} less)")
    print("shapes won: " + ", ".join(f"{n} {k}" for n, k in wins.most_common()))


if __name__ == "__main__":
    main()
