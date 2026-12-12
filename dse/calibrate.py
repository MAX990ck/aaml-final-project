#!/usr/bin/env python3
"""Fit the CAL parameters of analytical/platform.py from the CAL bench logs.

The bench (Platform/sw/project/cal_bench.cc) prints CAL,<test>,<size>,<cycles>.
It runs in two places:
  soc_sim  real CPU + D-cache + NPU RTL, but a zero-latency AXI slave
           (hw/sim/soc_sim/main_cal.cc)
  board    the OP_PROFILE firmware runs it before inference
CPU-side numbers (cmd, coherence, requant, row sum) come from the board when
given, else from soc_sim. The AXI latency needs the board: it is what the
board's DMA time adds over soc_sim's.

Usage:
  python3 calibrate.py --sim cal_sim.log [--board uart.log] [--clock-mhz 65]
"""

import argparse
import re
import sys
from collections import defaultdict

LINE = re.compile(r"CAL,(\w+),(\d+),(\d+)")
LINE_BYTES = 32
MAX_BEATS = 255          # NPU_VectorReader MAX_BURST_BEATS
IN_FLIGHT = 2            # AXI4_Master_Interface MAX_RD_OUTSTANDING


def load(path):
    d = defaultdict(dict)
    with open(path, errors="replace") as f:
        for line in f:
            m = LINE.search(line)
            if m:
                d[m[1]][int(m[2])] = int(m[3])
    return d


def fit(points: dict) -> tuple[float, float]:
    """Least squares cycles = a + b * size."""
    xs, ys = list(points), list(points.values())
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - b * mx, b


def cpu_side(d, label):
    out = {}
    if "cmd_x64" in d:
        out["cmd_cycles"] = d["cmd_x64"][64] / 64
    if "coh_absent" in d and len(d["coh_absent"]) > 1:
        # slope over sizes: per line, without the command's fixed part
        _, b_abs = fit(d["coh_absent"])
        _, b_cln = fit(d["coh_clean"])
        _, b_dty = fit(d["coh_dirty"])
        out["coh_absent_cycles"] = b_abs * LINE_BYTES     # line not in the D-cache
        out["coh_resident_cycles"] = b_cln * LINE_BYTES   # resident, clean
        out["coh_dirty_cycles"] = b_dty * LINE_BYTES      # resident, dirty: includes the write-back
    if "requant" in d:
        out["cpu_requant_cycles"] = d["requant"][1024] / 1024
    if "rowsum" in d:
        out["cpu_zp_cycles"] = d["rowsum"][4096] / 4096
    print(f"\n[{label}] CPU side")
    for k, v in out.items():
        print(f"  {k:<28} {v:8.2f}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", required=True, help="soc_sim log of main_cal.cc")
    ap.add_argument("--board", help="UART log of the OP_PROFILE firmware")
    ap.add_argument("--clock-mhz", type=float, default=65.0, help="board PLATFORM_CLOCK_HZ")
    args = ap.parse_args()

    sim = load(args.sim)
    if not sim:
        print("no CAL lines in the soc_sim log", file=sys.stderr)
        return 1
    res = cpu_side(sim, "soc_sim")

    if args.board:
        brd = load(args.board)
        if not brd:
            print("no CAL lines in the board log", file=sys.stderr)
            return 1
        res = cpu_side(brd, "board")
        dma_b, dma_s = brd["dma_read"], sim["dma_read"]
        big = sorted(dma_b)[-2:]
        beat = (dma_b[big[1]] - dma_b[big[0]]) / ((big[1] - big[0]) / 4)   # board cycles per beat, steady
        sim_beat = (dma_s[big[1]] - dma_s[big[0]]) / ((big[1] - big[0]) / 4)
        # Smallest transfer = one burst: fixed NPU cost + latency + beats. soc_sim
        # has the same fixed cost with no latency, so the difference is the latency.
        small = min(dma_b)
        fixed_sim = dma_s[small] - small / 4 * sim_beat
        lat = dma_b[small] - small / 4 * beat - fixed_sim
        print(f"\n[board] dma_read: {beat:.3f} cycles / beat steady ({4 / beat:.2f} B/cycle), "
              f"soc_sim {sim_beat:.3f} (random stalls)")
        print(f"  {small} B: board {dma_b[small]}, soc_sim {dma_s[small]} cycles; NPU fixed cost {fixed_sim:.1f}")
        print(f"  AXI read latency = {lat:.1f} cycles = {lat / args.clock_mhz * 1e3:.0f} ns @ {args.clock_mhz:g} MHz")
        for n in sorted(dma_b):
            pred = fixed_sim + lat + n / 4 * beat
            print(f"    check {n:>6} B: board {dma_b[n]:>5}, model {pred:7.0f} ({pred / dma_b[n] - 1:+.1%})")
        res["axi_latency_ns"] = lat / args.clock_mhz * 1e3
        res["axi_beat_cycles"] = beat

    print("\nsuggested analytical/platform.py values:")
    names = {"axi_latency_ns": "{:.0f}", "axi_beat_cycles": "{:.3f}", "cmd_cycles": "{:.0f}",
             "coh_absent_cycles": "{:.0f}", "coh_resident_cycles": "{:.0f}", "coh_dirty_cycles": "{:.0f}",
             "cpu_requant_cycles": "{:.1f}", "cpu_zp_cycles": "{:.1f}"}
    for k, f in names.items():
        if k in res:
            print(f"  {k} = {f.format(res[k])}")
    if "axi_latency_ns" not in res:
        print("  axi_latency_ns: needs --board (soc_sim's AXI slave has no latency)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
