#!/usr/bin/env python3
"""Summarize the board's per-op profile (OP_PROFILE build) against the parsed model.

Input: a UART log holding the OPPROF lines that app/op_profiler.cc prints:
  OPPROF,<sample>,<op index>,<op name>,<cycles>

Joins each line with out/all_ops.csv by op index (event i of one Invoke() is
operator i of subgraph 0), checks that the op names agree, and prints:
  - GEMM (FULLY_CONNECTED, BATCH_MATMUL) vs non-GEMM cycles
  - cycles per op type, with share and cycles per output element
  - cycles per encoder layer, and the most expensive single ops
Writes out/op_profile.csv (one row per op and sample).

Usage:
  python3 parse_op_profile.py uart.log [--clock-mhz 65]
"""

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GEMM_OPS = {"FULLY_CONNECTED", "BATCH_MATMUL"}
LINE = re.compile(r"OPPROF,(\d+),(\d+),([^,]+),(\d+)")


def load_ops(path: Path) -> dict[int, dict]:
    with path.open() as f:
        return {int(r["op_index"]): r for r in csv.DictReader(f)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--ops", default=str(ROOT / "out/all_ops.csv"), help="from parse_model.py")
    ap.add_argument("--clock-mhz", type=float, default=65.0, help="PLATFORM_CLOCK_HZ of the board run")
    ap.add_argument("-o", "--out", default=str(ROOT / "out/op_profile.csv"))
    args = ap.parse_args()

    ops = load_ops(Path(args.ops))
    samples: dict[int, dict[int, tuple[str, int]]] = defaultdict(dict)
    with open(args.log, errors="replace") as f:
        for line in f:
            m = LINE.search(line)
            if m:
                s, i, name, cyc = int(m[1]), int(m[2]), m[3].strip(), int(m[4])
                samples[s][i] = (name, cyc)
    if not samples:
        print("no OPPROF lines found; was the firmware built with -DOP_PROFILE=1?", file=sys.stderr)
        return 1

    ms = lambda c: c / (args.clock_mhz * 1e3)
    rows = []
    bad = 0
    for s in sorted(samples):
        ev = samples[s]
        missing = sorted(set(ops) - set(ev))
        print(f"\n=== sample {s}: {len(ev)} ops profiled, model has {len(ops)}"
              + (f", missing {missing[:10]}" if missing else ""))
        for i, (name, cyc) in sorted(ev.items()):
            ref = ops.get(i)
            if ref is None or ref["op"] != name:
                bad += 1
                if bad <= 5:
                    print(f"  op {i}: board says {name}, model says {ref['op'] if ref else 'nothing'}")
            rows.append({"sample": s, "op_index": i, "op": name,
                         "layer": ref["layer"] if ref else "", "out_shape": ref["out_shape"] if ref else "",
                         "out_elems": ref["out_elems"] if ref else "", "macs": ref["macs"] if ref else "",
                         "cycles": cyc, "ms": round(ms(cyc), 3)})

        total = sum(c for _, c in ev.values())
        gemm = sum(c for n, c in ev.values() if n in GEMM_OPS)
        print(f"total {total:,} cycles = {ms(total):,.1f} ms @ {args.clock_mhz:g} MHz")
        print(f"  GEMM     {gemm:>16,}  {gemm / total:6.1%}  {ms(gemm):10,.1f} ms")
        print(f"  non-GEMM {total - gemm:>16,}  {(total - gemm) / total:6.1%}  {ms(total - gemm):10,.1f} ms")

        by_op = defaultdict(lambda: [0, 0, 0, 0])      # count, cycles, out elems, macs
        for i, (name, cyc) in ev.items():
            ref = ops.get(i, {})
            b = by_op[name]
            b[0] += 1
            b[1] += cyc
            b[2] += int(ref.get("out_elems") or 0)
            b[3] += int(ref.get("macs") or 0)
        print(f"\n  {'op':<22}{'count':>6}{'cycles':>17}{'share':>8}{'ms':>11}{'cyc/elem':>10}{'cyc/MAC':>9}")
        for name, (n, cyc, el, mac) in sorted(by_op.items(), key=lambda kv: -kv[1][1]):
            print(f"  {name:<22}{n:>6}{cyc:>17,}{cyc / total:>8.1%}{ms(cyc):>11,.1f}"
                  f"{cyc / el if el else 0:>10.1f}{cyc / mac if mac else 0:>9.2f}")

        by_layer = defaultdict(lambda: [0, 0])
        for i, (name, cyc) in ev.items():
            lay = ops.get(i, {}).get("layer", "?")
            by_layer[lay][0 if name in GEMM_OPS else 1] += cyc
        print(f"\n  {'layer':<8}{'GEMM ms':>12}{'non-GEMM ms':>14}")
        for lay in sorted(by_layer, key=lambda x: int(x) if x.lstrip("-").isdigit() else 99):
            g, o = by_layer[lay]
            print(f"  {lay:<8}{ms(g):>12,.1f}{ms(o):>14,.1f}")

        print("\n  most expensive non-GEMM ops:")
        top = sorted(((c, i, n) for i, (n, c) in ev.items() if n not in GEMM_OPS), reverse=True)[:12]
        for c, i, n in top:
            ref = ops.get(i, {})
            print(f"    op {i:>3} {n:<20} layer {ref.get('layer', '?'):>2}  {ref.get('out_shape', ''):<14}"
                  f" {c:>14,} cycles  {ms(c):8,.1f} ms")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{len(rows)} rows -> {out}" + (f"; {bad} op name mismatches" if bad else "; op names match the model"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
