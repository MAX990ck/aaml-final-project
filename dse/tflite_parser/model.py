"""Read a .tflite model into plain dataclasses (tensors + operators).

Field ids follow tflite-micro/tensorflow/lite/schema/schema_generated.h
(VT_* = 4 + 2 * field_index).
"""

from dataclasses import dataclass, field
from pathlib import Path

from .builtin_ops import BUILTIN_OPS
from .flatbuf import Table, root

TENSOR_TYPES = {
    0: "float32", 1: "float16", 2: "int32", 3: "uint8", 4: "int64",
    5: "string", 6: "bool", 7: "int16", 8: "complex64", 9: "int8",
    10: "float64", 11: "complex128", 12: "uint64", 13: "resource",
    14: "variant", 15: "uint32", 16: "uint16", 17: "int4",
}
TYPE_BYTES = {
    "float32": 4, "float16": 2, "int32": 4, "uint8": 1, "int64": 8,
    "bool": 1, "int16": 2, "int8": 1, "float64": 8, "uint64": 8,
    "uint32": 4, "uint16": 2, "int4": 0.5,
}

# Builtin option union types used below
OPT_FULLY_CONNECTED = 8
OPT_BATCH_MATMUL = 101
FUSED_ACT = {0: "NONE", 1: "RELU", 2: "RELU_N1_TO_1", 3: "RELU6", 4: "TANH", 5: "SIGN_BIT", 6: "SIGMOID"}


@dataclass
class Quant:
    scale: list[float] = field(default_factory=list)
    zero_point: list[int] = field(default_factory=list)
    axis: int = 0

    @property
    def per_channel(self) -> bool:
        return len(self.scale) > 1


@dataclass
class Tensor:
    index: int
    name: str
    shape: list[int]
    dtype: str
    buffer: int
    is_const: bool          # backed by data in the flatbuffer (weights / bias)
    quant: Quant

    @property
    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= max(d, 1)
        return n

    @property
    def nbytes(self) -> int:
        return int(self.numel * TYPE_BYTES.get(self.dtype, 1))


@dataclass
class Operator:
    index: int
    op: str
    inputs: list[int]       # tensor indices, -1 = optional input absent
    outputs: list[int]
    options: dict


@dataclass
class Model:
    path: Path
    tensors: list[Tensor]
    operators: list[Operator]
    inputs: list[int]
    outputs: list[int]

    def t(self, idx: int) -> Tensor | None:
        return self.tensors[idx] if idx >= 0 else None


def _quant(q: Table | None) -> Quant:
    if q is None:
        return Quant()
    return Quant(scale=q.vector(8, "f"), zero_point=q.vector(10, "q"), axis=q.scalar(16, "i"))


def _buffer_has_data(b: Table) -> bool:
    # Buffer.data (VT 4) or, for >2 GB models, Buffer.offset (VT 6) / size (VT 8)
    return b.vector_len(4) > 0 or b.scalar(8, "Q") > 0


def _options(op_code: str, op: Table) -> dict:
    opt_type = op.scalar(10, "B")
    opt = op.table(12)
    if opt is None:
        return {}
    if op_code == "FULLY_CONNECTED" and opt_type == OPT_FULLY_CONNECTED:
        return {
            "fused_activation": FUSED_ACT.get(opt.scalar(4, "b"), "?"),
            "weights_format": opt.scalar(6, "b"),
            "keep_num_dims": bool(opt.scalar(8, "B")),
        }
    if op_code == "BATCH_MATMUL" and opt_type == OPT_BATCH_MATMUL:
        return {"adj_x": bool(opt.scalar(4, "B")), "adj_y": bool(opt.scalar(6, "B"))}
    return {}


def load_tflite(path: str | Path, subgraph: int = 0) -> Model:
    path = Path(path)
    data = memoryview(path.read_bytes())
    m = root(data)

    # OperatorCode: builtin_code (VT 10, int32) supersedes deprecated_builtin_code (VT 4, int8)
    op_names = []
    for oc in m.tables(6):
        code = max(oc.scalar(4, "b"), oc.scalar(10, "i"))
        op_names.append(BUILTIN_OPS.get(code, oc.string(6) or f"OP_{code}"))

    buffers = m.tables(12)
    sg = m.tables(8)[subgraph]

    tensors = []
    for i, t in enumerate(sg.tables(4)):
        buf_idx = t.scalar(8, "I")
        tensors.append(
            Tensor(
                index=i,
                name=t.string(10),
                shape=t.vector(4, "i"),
                dtype=TENSOR_TYPES.get(t.scalar(6, "b"), "?"),
                buffer=buf_idx,
                is_const=0 < buf_idx < len(buffers) and _buffer_has_data(buffers[buf_idx]),
                quant=_quant(t.table(12)),
            )
        )

    operators = []
    for i, op in enumerate(sg.tables(10)):
        name = op_names[op.scalar(4, "I")]
        operators.append(
            Operator(i, name, op.vector(6, "i"), op.vector(8, "i"), _options(name, op))
        )

    return Model(path, tensors, operators, sg.vector(6, "i"), sg.vector(8, "i"))
