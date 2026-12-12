#!/usr/bin/env python3
"""Design space exploration of NPU dataflows for the BERT GEMMs.

For every dataflow it sweeps array shape, buffer sizes and PPU lanes; for
each hardware point it picks the best tiling per layer (analytical/gemm_model),
sums the 66 GEMMs of one inference and checks the xc7a100t resource budget.

Usage:
  .venv/bin/python run_dse.py [--model M.tflite] [-o out/dse] [--quick] [-j N]

Writes to the output directory:
  sweep.csv              every hardware point (latency, resources, fits)
  best.csv               the fastest point that fits, per dataflow
  layers_<dataflow>.csv  per-layer breakdown of that point
  latency_vs_dsp.png, roofline.png, breakdown.png
GEMM time only: non-GEMM ops (layernorm, softmax, transpose, ...) stay on the
CPU and are not included.
"""

import argparse
import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import product
from pathlib import Path

from analytical.dataflows import DATAFLOWS, NpuConfig, resources
from analytical.gemm_model import Shape, best_mapping
from dataclasses import replace

from analytical.fmax import npu_fmax_mhz
from analytical.platform import CPU_FMAX_MHZ, Platform, clock_for
from analytical.token_skip import PUBLIC_VALID_TOKENS, skip_tokens
from tflite_parser.gemm import extract_gemms
from tflite_parser.model import load_tflite

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT.parent / "Platform/sw/models/bert_medium_int8.tflite"
K = 1024
SW_BASELINE_CYCLES = 52_635_942_199   # Final_Project.md, public_test_0, CPU only, whole model


# --------------------------------------------------------------------------
# Design space
# --------------------------------------------------------------------------
def design_space(quick: bool) -> list[NpuConfig]:
    bufs_a = [32 * K, 64 * K, 128 * K] if quick else [32 * K, 64 * K, 128 * K, 256 * K]
    bufs_b = [32 * K, 64 * K] if quick else [16 * K, 32 * K, 64 * K, 128 * K]
    bufs_c = [16 * K, 64 * K]
    ppus = [4, 8] if quick else [4, 8, 16]
    dims2 = [4, 8, 16, 32]
    cfgs = []

    # Reference points
    cfgs.append(NpuConfig("simd", depth=4, buf_a=4 * K, buf_b=4 * K, buf_c=0,
                          double_buffer=False, hw_requant=False, hw_zp=False))
    for rows, bb, rq in product([4, 8, 16, 32, 64], [16 * K, 64 * K, 128 * K], [False, True]):
        cfgs.append(NpuConfig("gemv", rows=rows, buf_a=4 * K, buf_b=bb, buf_c=4 * K,
                              double_buffer=False, hw_requant=rq))

    osts = [1, 2]          # SmartConnect accepts 2 reads in flight per port (MMIO.bd)
    for df in ("ws", "os", "is", "gemmini"):
        for r, c, a, b, cc, pl, pack, n in product(dims2, dims2, bufs_a, bufs_b, bufs_c, ppus, (1, 2), osts):
            cfgs.append(NpuConfig(df, r, c, 1, a, b, cc, ppu_lanes=pl, dsp_pack=pack, outstanding=n))
    for r, c, d, pack in product([4, 8, 16], [4, 8, 16], [4, 8, 16], [1, 2]):
        for a, b, cc, pl, n in product(bufs_a, bufs_b, bufs_c, ppus, osts):
            cfgs.append(NpuConfig("cube", r, c, d, a, b, cc, ppu_lanes=pl, dsp_pack=pack, outstanding=n))
    return cfgs


# --------------------------------------------------------------------------
# Evaluation (runs in worker processes)
# --------------------------------------------------------------------------
_SHAPES: list[tuple[Shape, int]] = []
_PLAT = Platform()
_FIXED_CLOCK: float | None = None     # --no-fmax: every config at this clock


def _init(shapes, plat=None, fixed_clock=None):
    global _SHAPES, _PLAT, _FIXED_CLOCK
    _SHAPES = shapes
    if plat is not None:
        _PLAT = plat
    _FIXED_CLOCK = fixed_clock


def plat_for(cfg: NpuConfig) -> tuple[Platform, float, str]:
    """Platform at the clock this config can run: min(SoC, NPU Fmax), 5 MHz steps."""
    fmax, crit = npu_fmax_mhz(cfg)
    clk = _FIXED_CLOCK if _FIXED_CLOCK else clock_for(fmax, _PLAT)
    return replace(_PLAT, clock_hz=clk), fmax, crit


def eval_config(cfg: NpuConfig) -> dict | None:
    res = resources(cfg)
    budget = _PLAT.budget
    p, fmax, crit = plat_for(cfg)
    total = compute = dram = 0.0
    for s, n in _SHAPES:
        r = best_mapping(s, cfg, p)
        if r is None:
            return None
        total += n * r.total
        compute += n * r.compute
        dram += n * r.dram
    return {
        "label": cfg.label(), **asdict(cfg),
        "macs_per_cycle": DATAFLOWS[cfg.dataflow].macs_per_cycle(cfg),
        "npu_fmax_mhz": round(fmax, 1), "critical_path": crit,
        "limited_by": "npu" if fmax < _PLAT.soc_fmax_mhz else "soc",
        "clock_mhz": p.clock_hz / 1e6,
        "gemm_cycles": total, "gemm_ms": total / p.clock_hz * 1e3,
        "compute_cycles": compute, "dram_cycles": dram,
        **{f"use_{k}": v for k, v in res.items()},
        "fits": all(res[k] <= budget[k] for k in budget),
    }


def layer_rows(cfg: NpuConfig, shapes) -> list[dict]:
    rows = []
    p, _, _ = plat_for(cfg)
    for s, n in shapes:
        r = best_mapping(s, cfg, p)
        rows.append({
            "role": s.role, "op": s.op, "count": n, "batch": s.batch, "M": s.M, "K": s.K, "N": s.N,
            "Mt": r.mapping.Mt, "Nt": r.mapping.Nt, "Kt": r.mapping.Kt, "order": r.mapping.order,
            "macs": s.macs, "dram_bytes": r.dram_bytes, "oi_mac_per_byte": round(r.oi, 2),
            "compute": r.compute, "dram": r.dram, "ppu": r.ppu, "cmd": r.cmd, "coh": r.coh,
            "cpu_requant": r.cpu_requant, "cpu_zp": r.cpu_zp, "total": r.total,
            "total_all": n * r.total, "ms_all": n * r.total / p.clock_hz * 1e3, "bound": r.bound,
            "util": round(s.macs / (r.total * DATAFLOWS[cfg.dataflow].macs_per_cycle(cfg)), 3),
        })
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------
COLORS = {"simd": "#7f7f7f", "gemv": "#8c564b", "ws": "#1f77b4", "os": "#ff7f0e",
          "is": "#2ca02c", "gemmini": "#9467bd", "cube": "#d62728"}


def plot_all(out: Path, sweep: list[dict], best: list[dict], shapes) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping plots")
        return
    top = min(best, key=lambda r: r["gemm_ms"])
    p_top, _, _ = plat_for(NpuConfig(**{k: top[k] for k in NpuConfig.__dataclass_fields__}))
    max_ost = max(b["outstanding"] for b in best)

    # 1. latency vs DSP, fitting points only
    fig, ax = plt.subplots(figsize=(8, 5))
    for df in COLORS:
        pts = [r for r in sweep if r["dataflow"] == df and r["fits"]]
        if pts:
            ax.scatter([r["use_dsp"] for r in pts], [r["gemm_ms"] for r in pts], s=8,
                       alpha=0.5, color=COLORS[df], label=df)
    wbytes = sum(n * (s.K * s.N if s.b_const else 0) for s, n in shapes)
    floor = wbytes / p_top.peak_bw_n(max_ost) / p_top.clock_hz * 1e3
    ax.axhline(floor, ls="--", color="k", lw=1)
    ax.text(1, floor * 1.08, f"weights read once, {max_ost} bursts in flight @ {p_top.clock_hz / 1e6:.0f} MHz"
            f" = {floor:.0f} ms", fontsize=8)
    ax.set_yscale("log")
    ax.set_xlabel("DSP48 used by NPU")
    ax.set_ylabel("GEMM latency per inference (ms, log)")
    ax.set_title(f"BERT GEMMs, clock = min(SoC {_PLAT.soc_fmax_mhz:.0f}, NPU Fmax) in 5 MHz steps")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "latency_vs_dsp.png", dpi=150)
    plt.close(fig)

    # 2. roofline: each dataflow's best point, per-layer OI
    fig, ax = plt.subplots(figsize=(9, 5.5))
    x_lo, x_hi = 0.1, 1000
    shown = [b for b in best if b["dataflow"] != "simd"]
    top = max(b["macs_per_cycle"] for b in shown)

    # memory-bound lines: attained = bandwidth x OI, for 1 and for the most bursts in flight
    p = p_top
    for n, style in sorted({(1, "k--"), (max_ost, "k-.")}):
        bw = p.peak_bw_n(n)
        ax.plot([x_lo, x_hi], [bw * x_lo, bw * x_hi], style, lw=1.2,
                label=f"memory bound: {bw:.2f} B/cycle x OI ({n} burst{'s' if n > 1 else ''} in flight)")
    bw = p.peak_bw_n(max_ost)
    # compute-bound ceilings, one per distinct peak, with the ridge point where they meet
    for peak in sorted({b["macs_per_cycle"] for b in shown}):
        names = ", ".join(b["dataflow"] for b in shown if b["macs_per_cycle"] == peak)
        ridge = peak / bw
        ax.plot([ridge, x_hi], [peak, peak], ":", color="k", lw=1.2)
        ax.plot([x_lo, ridge], [peak, peak], ":", color="0.75", lw=0.8)
        ax.axvline(ridge, color="0.6", lw=0.7)
        ax.text(x_hi, peak * 1.07, f"compute bound: {peak} MAC/cycle ({names})", ha="right", fontsize=7)
        ax.text(ridge * 1.05, 0.12, f"ridge OI={ridge:.0f}", fontsize=7, color="0.4", rotation=90)
    ridge_top = top / bw
    ax.axvspan(x_lo, ridge_top, color="tab:orange", alpha=0.06)
    ax.text(x_lo * 1.3, top * 2.2, "memory-bound region", fontsize=9, color="tab:orange")
    ax.text(ridge_top * 1.3, top * 2.2, "compute-bound region", fontsize=9, color="tab:blue")

    markers = {"gemv": "s", "ws": "o", "os": "^", "is": "v", "gemmini": "D", "cube": "*"}
    for b in shown:
        cfg = NpuConfig(**{k: b[k] for k in NpuConfig.__dataclass_fields__})
        rows = layer_rows(cfg, shapes)
        ax.scatter([r["oi_mac_per_byte"] for r in rows], [r["macs"] / r["total"] for r in rows],
                   color=COLORS[b["dataflow"]], marker=markers.get(b["dataflow"], "o"), s=18,
                   alpha=0.7, label=b["label"])
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(0.1, top * 4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Operational intensity (MAC / DRAM byte)")
    ax.set_ylabel("Attained MAC / cycle")
    ax.set_title("Roofline: best config per dataflow, one dot per layer shape")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(out / "roofline.png", dpi=150)
    plt.close(fig)

    # 3. breakdown of the best point per dataflow
    fig, ax = plt.subplots(figsize=(9, 5))
    parts = ["compute", "dram", "cmd", "coh", "cpu_requant", "cpu_zp"]
    pc = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#d62728", "#8c564b"]
    names = []
    for i, b in enumerate(best):
        cfg = NpuConfig(**{k: b[k] for k in NpuConfig.__dataclass_fields__})
        rows = layer_rows(cfg, shapes)
        clk = plat_for(cfg)[0].clock_hz
        vals = [sum(r[k] * r["count"] for r in rows) / clk * 1e3 for k in parts]
        left = 0
        for v, name, col in zip(vals, parts, pc):
            ax.barh(i, v, left=left, color=col, label=name if i == 0 else None)
            left += v
        ax.text(left, i, f" {b['gemm_ms']:.0f} ms", va="center", fontsize=8)
        names.append(f"{b['label']} @{b['clock_mhz']:.0f}MHz")
    ax.set_yticks(range(len(names)), names, fontsize=7)
    ax.set_xscale("log")
    ax.set_xlabel("ms (log; compute and dram overlap when double-buffered, so the bar overstates the total)")
    ax.set_title("Where the time goes: best config per dataflow")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "breakdown.png", dpi=150)
    plt.close(fig)

    # 4. Fmax model: estimated NPU Fmax vs array size
    fig, ax = plt.subplots(figsize=(8, 5))
    for df in COLORS:
        pts = [r for r in sweep if r["dataflow"] == df]
        if pts:
            ax.scatter([r["macs_per_cycle"] for r in pts], [r["npu_fmax_mhz"] for r in pts], s=8,
                       alpha=0.4, color=COLORS[df], label=df)
    ax.axhline(_PLAT.soc_fmax_mhz, ls="--", color="k", lw=1)
    ax.text(2, _PLAT.soc_fmax_mhz * 1.02, f"SoC (CPU) limit {_PLAT.soc_fmax_mhz:.1f} MHz", fontsize=8)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("MAC / cycle")
    ax.set_ylabel("estimated NPU Fmax (MHz)")
    ax.set_title("Fmax model (first order, uncalibrated)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fmax.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("-o", "--out", default=str(ROOT / "out/dse"))
    ap.add_argument("--quick", action="store_true", help="smaller sweep")
    ap.add_argument("-j", "--jobs", type=int, default=None)
    ap.add_argument("--tokens", default="public",
                    help="valid tokens per input: 'public' (the 5 public masks, averaged), "
                         "'full' (125, no skipping) or a list like 12,45,125")
    ap.add_argument("--no-cls-only", action="store_true", help="last layer computes every valid row")
    ap.add_argument("--soc-fmax", type=float, default=CPU_FMAX_MHZ,
                    help="Fmax of everything outside the NPU in MHz (current CPU ~67.7; raise it if you "
                         "re-pipeline the CPU)")
    ap.add_argument("--no-inter-tile-reuse", action="store_true",
                    help="single-tile reuse rule only (the model before inter-tile reuse)")
    ap.add_argument("--coh", choices=["range", "cache_walk"], default="range",
                    help="coherence: Lab 5 per-line range walk, or one scan of the D-cache tags per layer")
    ap.add_argument("--no-prepack", action="store_true",
                    help="FC weights stay in the tflite layout (no Prepare-time tile-major re-layout)")
    ap.add_argument("--no-fmax", type=float, default=None, metavar="MHZ",
                    help="ignore the Fmax model, run every config at this clock")
    args = ap.parse_args()

    global _PLAT, _FIXED_CLOCK
    _PLAT = Platform(soc_fmax_mhz=args.soc_fmax, inter_tile_reuse=not args.no_inter_tile_reuse,
                     prepack_weights=not args.no_prepack, coh_mode=args.coh)
    _FIXED_CLOCK = args.no_fmax * 1e6 if args.no_fmax else None
    gemms = extract_gemms(load_tflite(args.model))
    if args.tokens == "full":
        cases = [None]
    else:
        cases = PUBLIC_VALID_TOKENS if args.tokens == "public" else [int(x) for x in args.tokens.split(",")]
    weights = Counter()
    for nv in cases:
        layers = gemms if nv is None else skip_tokens(gemms, nv, not args.no_cls_only)
        for g in layers:
            weights[Shape.from_layer(g)] += 1 / len(cases)
    shapes = sorted(weights.items(), key=lambda kv: -kv[0].macs * kv[1])
    print(f"tokens: {args.tokens} -> per-input valid tokens {cases}, averaged; "
          f"CLS-only last layer: {not args.no_cls_only and cases != [None]}")
    cfgs = design_space(args.quick)
    print(f"{len(gemms)} GEMMs ({len(shapes)} unique shapes), {len(cfgs)} hardware points")
    print(f"NPU budget on xc7a100t: {_PLAT.budget}")

    with ProcessPoolExecutor(args.jobs, initializer=_init, initargs=(shapes, _PLAT, _FIXED_CLOCK)) as ex:
        sweep = [r for r in ex.map(eval_config, cfgs, chunksize=16) if r is not None]
    _init(shapes, _PLAT, _FIXED_CLOCK)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "sweep.csv", sweep)

    best = []
    for df in DATAFLOWS:
        pts = [r for r in sweep if r["dataflow"] == df and r["fits"]]
        if pts:
            best.append(min(pts, key=lambda r: (r["gemm_cycles"], r["use_dsp"], r["use_bram36"])))
    # The current Lab 5 NPU as it is, for reference
    lab5 = next(r for r in sweep if r["label"] == "gemv 4 A4K B16K C4K swRQ noDB")
    write_csv(out / "best.csv", best)
    for b in best:
        cfg = NpuConfig(**{k: b[k] for k in NpuConfig.__dataclass_fields__})
        write_csv(out / f"layers_{b['dataflow']}.csv", layer_rows(cfg, shapes))

    print(f"\n{'best config per dataflow (fits)':<52}{'MAC/cyc':>8}{'MHz':>5}{'Fmax':>6}  {'critical':<18}"
          f"{'GEMM ms':>9}{'vs Lab5':>9}{'DSP':>5}{'BRAM':>5}{'LUT':>7}{'FF':>7}")
    for r in [lab5] + best:
        name = "Lab5 NPU as built: " + r["label"] if r is lab5 else r["label"]
        print(f"{name:<52}{r['macs_per_cycle']:>8}{r['clock_mhz']:>5.0f}{r['npu_fmax_mhz']:>6.0f}  "
              f"{r['critical_path'] + ('' if r['limited_by'] == 'npu' else ' (soc)'):<18}"
              f"{r['gemm_ms']:>9.1f}{lab5['gemm_ms'] / r['gemm_ms']:>8.1f}x"
              f"{r['use_dsp']:>5}{r['use_bram36']:>5}{r['use_lut']:>7}{r['use_ff']:>7}")
    clk = clock_for(1e9, _PLAT)
    pf = replace(_PLAT, clock_hz=clk)
    wb = sum(n * s.K * s.N for s, n in shapes if s.b_const)
    print(f"\nDRAM floor @ {clk / 1e6:.0f} MHz (every weight read once): "
          + ", ".join(f"{n} in flight {wb / pf.peak_bw_n(n) / clk * 1e3:.1f} ms ({pf.peak_bw_n(n):.2f} B/cycle)"
                      for n in range(1, pf.axi_max_outstanding + 1)))
    print(f"CPU-only whole model (measured, 65 MHz): {SW_BASELINE_CYCLES / 65e6 * 1e3:.0f} ms; "
          f"GEMM ms above excludes the non-GEMM ops left on the CPU.")

    plot_all(out, sweep, best, shapes)
    print(f"Results in {out}/")


if __name__ == "__main__":
    main()
