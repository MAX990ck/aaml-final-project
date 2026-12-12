"""Turn FULLY_CONNECTED / BATCH_MATMUL operators into uniform GEMM records.

Convention (per batch b):  C[M x N] = A[M x K] * B[K x N]
  FULLY_CONNECTED : A = input  (M = rows / tokens, K = in_features)
                    B = weight (stored N x K, i.e. "transposed", constant)
  BATCH_MATMUL    : A = x, B = y (both activations); adj_x / adj_y say how
                    they are stored. batch = product of the leading dims.
"""

import re
from dataclasses import dataclass, asdict

from .model import Model, Operator

GEMM_OPS = ("FULLY_CONNECTED", "BATCH_MATMUL")

_LAYER_RE = re.compile(r"layer_\._(\d+)/")
_ROLE_RULES = [  # (regex on output tensor name, role); first match wins
    (r"attention/self/query/", "q_proj"),
    (r"attention/self/key/", "k_proj"),
    (r"attention/self/value/", "v_proj"),
    (r"attention/self/MatMul_1$", "attn_av"),      # softmax(QK^T) * V
    (r"attention/self/MatMul$", "attn_qk"),        # Q * K^T
    (r"attention/output/dense/", "attn_out"),
    (r"intermediate/dense/", "ffn_up"),
    (r"/output/dense/", "ffn_down"),
    (r"pooler/dense/", "pooler"),
]


@dataclass
class GemmLayer:
    op_index: int
    op: str
    layer: int              # encoder layer, -1 outside the encoder
    role: str
    batch: int
    M: int
    K: int
    N: int
    macs: int
    a_const: bool
    b_const: bool
    b_layout: str           # how B is stored: "NxK" (B^T, FC weight) or "KxN"
    a_bytes: int            # int8 operand bytes over the whole op
    b_bytes: int
    bias_bytes: int
    c_bytes: int            # output bytes (int8 after requant)
    a_zp: int
    b_zp: int
    c_zp: int
    b_per_channel: bool
    fused_activation: str
    out_name: str

    def to_dict(self) -> dict:
        return asdict(self)


def _role(name: str) -> tuple[int, str]:
    m = _LAYER_RE.search(name)
    layer = int(m.group(1)) if m else -1
    for pat, role in _ROLE_RULES:
        if re.search(pat, name.split(";")[0]):
            return layer, role
    return layer, "classifier" if layer < 0 else "unknown"


def _prod(xs) -> int:
    p = 1
    for x in xs:
        p *= x
    return p


def _zp(t) -> int:
    return int(t.quant.zero_point[0]) if t is not None and t.quant.zero_point else 0


def _fc(model: Model, op: Operator) -> GemmLayer:
    a, w = model.t(op.inputs[0]), model.t(op.inputs[1])
    bias = model.t(op.inputs[2]) if len(op.inputs) > 2 else None
    out = model.t(op.outputs[0])
    N, K = w.shape
    M = a.numel // K
    layer, role = _role(out.name)
    return GemmLayer(
        op_index=op.index, op=op.op, layer=layer, role=role,
        batch=1, M=M, K=K, N=N, macs=M * K * N,
        a_const=a.is_const, b_const=w.is_const, b_layout="NxK",
        a_bytes=a.nbytes, b_bytes=w.nbytes,
        bias_bytes=bias.nbytes if bias is not None else 0,
        c_bytes=out.nbytes,
        a_zp=_zp(a), b_zp=_zp(w), c_zp=_zp(out),
        b_per_channel=w.quant.per_channel,
        fused_activation=op.options.get("fused_activation", "NONE"),
        out_name=out.name.split(";")[0],
    )


def _bmm(model: Model, op: Operator) -> GemmLayer:
    x, y = model.t(op.inputs[0]), model.t(op.inputs[1])
    out = model.t(op.outputs[0])
    adj_x, adj_y = op.options.get("adj_x", False), op.options.get("adj_y", False)
    M, K = (x.shape[-1], x.shape[-2]) if adj_x else (x.shape[-2], x.shape[-1])
    N = y.shape[-2] if adj_y else y.shape[-1]
    batch = _prod(out.shape[:-2])
    layer, role = _role(out.name)
    return GemmLayer(
        op_index=op.index, op=op.op, layer=layer, role=role,
        batch=batch, M=M, K=K, N=N, macs=batch * M * K * N,
        a_const=x.is_const, b_const=y.is_const,
        b_layout="NxK" if adj_y else "KxN",
        a_bytes=x.nbytes, b_bytes=y.nbytes, bias_bytes=0, c_bytes=out.nbytes,
        a_zp=_zp(x), b_zp=_zp(y), c_zp=_zp(out),
        b_per_channel=y.quant.per_channel,
        fused_activation="NONE",
        out_name=out.name.split(";")[0],
    )


def extract_gemms(model: Model) -> list[GemmLayer]:
    out = []
    for op in model.operators:
        if op.op == "FULLY_CONNECTED":
            out.append(_fc(model, op))
        elif op.op == "BATCH_MATMUL":
            out.append(_bmm(model, op))
    return out


@dataclass
class OpRecord:
    """Every operator, for the CPU-side (non-GEMM) cost picture."""
    op_index: int
    op: str
    layer: int
    out_shape: str
    out_elems: int
    out_dtype: str
    macs: int               # 0 for non-GEMM ops


def all_ops(model: Model, gemms: list[GemmLayer]) -> list[OpRecord]:
    macs = {g.op_index: g.macs for g in gemms}
    recs = []
    for op in model.operators:
        out = model.t(op.outputs[0])
        layer, _ = _role(out.name)
        recs.append(OpRecord(op.index, op.op, layer, "x".join(map(str, out.shape)),
                             out.numel, out.dtype, macs.get(op.index, 0)))
    return recs
