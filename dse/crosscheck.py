#!/usr/bin/env python3
"""Cross-check tflite_parser against the official `tflite` package.

Compares, for every tensor: name, shape, dtype, buffer, constness,
quant scale / zero point / axis; for every operator: opcode, inputs,
outputs, FC / BatchMatMul options; and recomputes each GEMM's
batch / M / K / N independently from the official reader.

Usage (needs the venv with `tflite`):
  .venv/bin/python crosscheck.py [model.tflite]
Exit code 0 = all match.
"""

import sys
from pathlib import Path

import numpy as np
import tflite

from tflite_parser.gemm import extract_gemms
from tflite_parser.model import load_tflite

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "Platform/sw/models/bert_medium_int8.tflite"

_CODE2NAME = {v: k for k, v in vars(tflite.BuiltinOperator).items() if not k.startswith("_")}
_TYPE2NAME = {v: k.lower() for k, v in vars(tflite.TensorType).items() if not k.startswith("_")}


def _arr(x) -> list:
    """tflite's *AsNumpy() returns 0 for an empty vector."""
    return [] if isinstance(x, int) else x.tolist()


class Checker:
    def __init__(self):
        self.errors = 0
        self.checks = 0

    def eq(self, what: str, mine, ref) -> None:
        self.checks += 1
        same = np.allclose(mine, ref, rtol=0, atol=0) if what.endswith("scale") else mine == ref
        if not same:
            self.errors += 1
            if self.errors <= 20:
                print(f"  MISMATCH {what}: parser={mine!r} tflite={ref!r}")


def main() -> int:
    path = sys.argv[1] if len(sys.argv) > 1 else str(DEFAULT_MODEL)
    buf = Path(path).read_bytes()
    ref_model = tflite.Model.GetRootAsModel(buf, 0)
    ref_sg = ref_model.Subgraphs(0)
    mine = load_tflite(path)
    c = Checker()

    # ---- tensors -------------------------------------------------------
    c.eq("tensor count", len(mine.tensors), ref_sg.TensorsLength())
    for i, t in enumerate(mine.tensors):
        r = ref_sg.Tensors(i)
        c.eq(f"t{i} name", t.name, r.Name().decode())
        c.eq(f"t{i} shape", t.shape, _arr(r.ShapeAsNumpy()))
        c.eq(f"t{i} dtype", t.dtype, _TYPE2NAME[r.Type()])
        c.eq(f"t{i} buffer", t.buffer, r.Buffer())
        rb = ref_model.Buffers(r.Buffer())
        c.eq(f"t{i} const", t.is_const, r.Buffer() > 0 and (rb.DataLength() > 0 or rb.Size() > 0))
        q = r.Quantization()
        c.eq(f"t{i} scale", t.quant.scale, _arr(q.ScaleAsNumpy()) if q else [])
        c.eq(f"t{i} zero_point", t.quant.zero_point, _arr(q.ZeroPointAsNumpy()) if q else [])
        c.eq(f"t{i} axis", t.quant.axis, q.QuantizedDimension() if q else 0)

    # ---- operators -----------------------------------------------------
    c.eq("op count", len(mine.operators), ref_sg.OperatorsLength())
    for i, op in enumerate(mine.operators):
        r = ref_sg.Operators(i)
        oc = ref_model.OperatorCodes(r.OpcodeIndex())
        code = max(oc.BuiltinCode(), oc.DeprecatedBuiltinCode())
        c.eq(f"op{i} opcode", op.op, _CODE2NAME[code])
        c.eq(f"op{i} inputs", op.inputs, _arr(r.InputsAsNumpy()))
        c.eq(f"op{i} outputs", op.outputs, _arr(r.OutputsAsNumpy()))
        if op.op == "FULLY_CONNECTED":
            o = tflite.FullyConnectedOptions()
            o.Init(r.BuiltinOptions().Bytes, r.BuiltinOptions().Pos)
            c.eq(f"op{i} keep_num_dims", op.options["keep_num_dims"], bool(o.KeepNumDims()))
            c.eq(f"op{i} weights_format", op.options["weights_format"], o.WeightsFormat())
        elif op.op == "BATCH_MATMUL":
            o = tflite.BatchMatMulOptions()
            o.Init(r.BuiltinOptions().Bytes, r.BuiltinOptions().Pos)
            c.eq(f"op{i} adj_x", op.options["adj_x"], bool(o.AdjX()))
            c.eq(f"op{i} adj_y", op.options["adj_y"], bool(o.AdjY()))

    # ---- GEMM dims, recomputed from the official reader only -----------
    gemms = extract_gemms(mine)
    total_ref = 0
    for g in gemms:
        r = ref_sg.Operators(g.op_index)
        ins = _arr(r.InputsAsNumpy())
        s0 = _arr(ref_sg.Tensors(ins[0]).ShapeAsNumpy())
        s1 = _arr(ref_sg.Tensors(ins[1]).ShapeAsNumpy())
        so = _arr(ref_sg.Tensors(_arr(r.OutputsAsNumpy())[0]).ShapeAsNumpy())
        if g.op == "FULLY_CONNECTED":
            n, k = s1
            ref = (1, int(np.prod(s0)) // k, k, n)
        else:
            o = tflite.BatchMatMulOptions()
            o.Init(r.BuiltinOptions().Bytes, r.BuiltinOptions().Pos)
            m, k = (s0[-1], s0[-2]) if o.AdjX() else (s0[-2], s0[-1])
            n = s1[-2] if o.AdjY() else s1[-1]
            ref = (int(np.prod(so[:-2])), m, k, n)
            c.eq(f"gemm op{g.op_index} out shape", so[-2:], [m, n])
        c.eq(f"gemm op{g.op_index} (batch,M,K,N)", (g.batch, g.M, g.K, g.N), ref)
        total_ref += ref[0] * ref[1] * ref[2] * ref[3]
    c.eq("total MACs", sum(g.macs for g in gemms), total_ref)

    print(f"{c.checks} checks, {c.errors} mismatches "
          f"({len(mine.tensors)} tensors, {len(mine.operators)} ops, {len(gemms)} GEMMs, "
          f"{total_ref / 1e6:.1f} M MACs)")
    print("PASS" if c.errors == 0 else "FAIL")
    return 0 if c.errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
