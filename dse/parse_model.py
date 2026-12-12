#!/usr/bin/env python3
"""Parse a .tflite model and dump its GEMM workload (FC + BatchMatMul).

Usage:
  python3 parse_model.py [model.tflite] [-o out_dir]

Writes:
  <out_dir>/gemm_layers.csv   one row per FULLY_CONNECTED / BATCH_MATMUL
  <out_dir>/all_ops.csv       every operator (output size, MACs)
and prints a summary. Standard library only.
"""

import argparse
import csv
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from tflite_parser.gemm import all_ops, extract_gemms
from tflite_parser.model import load_tflite

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT.parent / "Platform/sw/models/bert_medium_int8.tflite"


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", default=str(DEFAULT_MODEL))
    ap.add_argument("-o", "--out", default=str(ROOT / "out"))
    args = ap.parse_args()

    model = load_tflite(args.model)
    gemms = extract_gemms(model)
    ops = all_ops(model, gemms)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "gemm_layers.csv", [g.to_dict() for g in gemms])
    write_csv(out_dir / "all_ops.csv", [asdict(o) for o in ops])

    total = sum(g.macs for g in gemms)
    print(f"Model : {model.path.name}  ({len(model.tensors)} tensors, {len(model.operators)} ops)")
    print(f"GEMMs : {len(gemms)}  total {total / 1e6:.1f} M MACs\n")

    # Group identical shapes by role
    groups = defaultdict(list)
    for g in gemms:
        groups[(g.role, g.op, g.batch, g.M, g.K, g.N, g.b_layout, g.b_const)].append(g)
    hdr = f"{'role':<11}{'op':<6}{'count':>6}{'batch':>6}{'M':>6}{'K':>6}{'N':>6}  {'B':<5}{'B const':<8}{'MACs/op':>10}{'share':>8}"
    print(hdr)
    print("-" * len(hdr))
    for (role, op, b, M, K, N, lay, bc), gs in sorted(groups.items(), key=lambda kv: -sum(g.macs for g in kv[1])):
        macs = sum(g.macs for g in gs)
        print(f"{role:<11}{op[:5]:<6}{len(gs):>6}{b:>6}{M:>6}{K:>6}{N:>6}  {lay:<5}{str(bc):<8}"
              f"{gs[0].macs / 1e6:>9.2f}M{100 * macs / total:>7.2f}%")

    fc = sum(g.macs for g in gemms if g.op == "FULLY_CONNECTED")
    w_bytes = sum(g.b_bytes for g in gemms if g.b_const)
    print(f"\nFC share of GEMM MACs : {100 * fc / total:.2f}%")
    print(f"Constant weight bytes : {w_bytes / 2**20:.2f} MiB (read at least once per inference)")
    print(f"Weights per-channel   : {all(g.b_per_channel for g in gemms if g.b_const)}, "
          f"weight zp all 0: {all(g.b_zp == 0 for g in gemms if g.b_const)}")
    print(f"Activation zp != 0    : {sum(g.a_zp != 0 for g in gemms)} / {len(gemms)} GEMMs (A side)")

    # Non-GEMM ops: element counts, a proxy for CPU-side work
    per_op = defaultdict(lambda: [0, 0])
    for o in ops:
        if o.macs == 0:
            per_op[o.op][0] += 1
            per_op[o.op][1] += o.out_elems
    print("\nNon-GEMM ops (run on CPU unless accelerated):")
    for name, (cnt, elems) in sorted(per_op.items(), key=lambda kv: -kv[1][1]):
        print(f"  {name:<20}{cnt:>5} ops {elems / 1e3:>10.1f} K output elems")
    print(f"\nCSV written to {out_dir}/")


if __name__ == "__main__":
    main()
