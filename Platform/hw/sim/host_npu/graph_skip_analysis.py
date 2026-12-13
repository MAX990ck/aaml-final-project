#!/usr/bin/env python3
"""Read-only analysis of the BERT .tflite graph for input-independent skips.

    python3 graph_skip_analysis.py [model.tflite] [--lens 12,2,20,45,125]

Python 3 standard library only (no numpy / tflite / flatbuffers package).
Nothing is written; the report goes to stdout.

What it checks, per attention block (QK BATCH_MATMUL -> MUL(c1) -> ADD(mask)
-> ADD(c2) -> SOFTMAX -> PV BATCH_MATMUL):

  A. constant scores: the composed chain z = ADD2(ADD1(MUL(s, c1), m_valid), c2)
     takes one value for all 256 int8 s. Then every softmax row is uniform
     over the valid keys, identical across rows and heads, and Q / K (the FCs,
     RESHAPE / TRANSPOSE and the QK BATCH_MATMUL) do not affect the output.
  B. masked keys get probability exactly 0: for every row,
     z_masked - rowmax < diff_min, i.e. max(z_masked) - min(z_valid) < diff_min,
     so TFLM's int8 softmax writes -128 (= the output zero point) there and the
     PV BATCH_MATMUL gets exactly 0 from those V rows. If this holds in every
     layer, padded tokens never influence valid tokens: only the first L rows
     (L = valid length) need computing.
  C. [CLS]-only rows: backward propagation from the STRIDED_SLICE of the final
     hidden state, with BATCH_MATMUL needing only the LHS rows of its output
     rows but every RHS row. Ops whose output needs only row 0 are listed.

The integer arithmetic follows this repo's TFLM (tflite-micro/): ADD / SUB
(left_shift 20, QuantizeMultiplierSmallerThanOneExp), MUL (QuantizeMultiplier),
QUANTIZE (float32 division, TfLiteRound), softmax PreprocessSoftmaxScaling /
CalculateInputRadius, double rounding (TFLITE_SINGLE_ROUNDING off). This is a
planning tool: a firmware skip must still check its condition in Prepare with
TFLM's own kernels (as attn_fuse.cc does with EwNodeApply), and fall back
when the check fails. The reported margins say how far each proof is from
failing, so an off-by-one here would not change a verdict with margin > 0.
"""
import math
import os
import struct
import sys

# ---------------------------------------------------------------- tflite ---

OPS = {0: 'ADD', 2: 'CONCATENATION', 6: 'DEQUANTIZE', 9: 'FULLY_CONNECTED', 14: 'LOGISTIC',
       18: 'MUL', 22: 'RESHAPE', 25: 'SOFTMAX', 28: 'TANH', 36: 'GATHER', 39: 'TRANSPOSE',
       40: 'MEAN', 41: 'SUB', 45: 'STRIDED_SLICE', 53: 'CAST', 76: 'RSQRT',
       99: 'SQUARED_DIFFERENCE', 114: 'QUANTIZE', 126: 'BATCH_MATMUL', 150: 'GELU'}
TYPES = {0: 'f32', 1: 'f16', 2: 'i32', 3: 'u8', 4: 'i64', 6: 'bool', 7: 'i16', 9: 'i8'}


class FB:
    """Just enough flatbuffer reading for the TFLite schema."""

    def __init__(self, b):
        self.b = b

    def u32(self, o):
        return struct.unpack_from('<I', self.b, o)[0]

    def field(self, tab, slot):
        vt = tab - struct.unpack_from('<i', self.b, tab)[0]
        vlen = struct.unpack_from('<H', self.b, vt)[0]
        off = 4 + 2 * slot
        if off >= vlen:
            return None
        fo = struct.unpack_from('<H', self.b, vt + off)[0]
        return tab + fo if fo else None

    def table(self, tab, slot):
        p = self.field(tab, slot) if tab is not None else None
        return None if p is None else p + self.u32(p)

    def vec(self, tab, slot):
        p = self.field(tab, slot) if tab is not None else None
        if p is None:
            return None, 0
        v = p + self.u32(p)
        return v + 4, self.u32(v)

    def tables(self, tab, slot):
        s, n = self.vec(tab, slot)
        return [] if s is None else [s + 4 * i + self.u32(s + 4 * i) for i in range(n)]

    def scalars(self, tab, slot, fmt):
        s, n = self.vec(tab, slot)
        return list(struct.unpack_from('<%d%s' % (n, fmt), self.b, s)) if s is not None and n else []

    def string(self, tab, slot):
        s, n = self.vec(tab, slot)
        return '' if s is None else self.b[s:s + n].decode('utf-8', 'replace')

    def scalar(self, tab, slot, fmt, default=0):
        p = self.field(tab, slot) if tab is not None else None
        return default if p is None else struct.unpack_from('<' + fmt, self.b, p)[0]


class Tensor:
    pass


class Op:
    pass


class Model:
    def __init__(self, path):
        self.buf = open(path, 'rb').read()
        fb = self.fb = FB(self.buf)
        root = fb.u32(0)
        codes = [max(fb.scalar(oc, 0, 'b', 0), fb.scalar(oc, 3, 'i', 0)) for oc in fb.tables(root, 1)]
        self.buffers = fb.tables(root, 4)
        sg = fb.tables(root, 2)[0]
        self.inputs = fb.scalars(sg, 1, 'i')
        self.outputs = fb.scalars(sg, 2, 'i')
        self.tensors = []
        for i, t in enumerate(fb.tables(sg, 0)):
            T = Tensor()
            T.idx, T.shape = i, fb.scalars(t, 0, 'i')
            T.type = TYPES.get(fb.scalar(t, 1, 'b', 0), '?')
            T.buffer, T.name = fb.scalar(t, 2, 'I', 0), fb.string(t, 3)
            q = fb.table(t, 4)
            T.scale = fb.scalars(q, 2, 'f') if q else []
            T.zp = fb.scalars(q, 3, 'q') if q else []
            self.tensors.append(T)
        self.ops = []
        for i, o in enumerate(fb.tables(sg, 3)):
            O = Op()
            O.idx = i
            O.code = codes[fb.scalar(o, 0, 'I', 0)]
            O.name = OPS.get(O.code, 'OP%d' % O.code)
            O.inputs = [x for x in fb.scalars(o, 1, 'i')]
            O.outputs = fb.scalars(o, 2, 'i')
            O.opt = fb.table(o, 4)
            self.ops.append(O)
        self.producer = {}
        self.consumers = {}
        for O in self.ops:
            for t in O.outputs:
                self.producer[t] = O
            for t in O.inputs:
                if t >= 0:
                    self.consumers.setdefault(t, []).append(O)

    def is_const(self, t):
        T = self.tensors[t]
        if T.buffer == 0:
            return False
        s, n = self.fb.vec(self.buffers[T.buffer], 0)
        return s is not None and n > 0

    def const_vals(self, t):
        T = self.tensors[t]
        s, n = self.fb.vec(self.buffers[T.buffer], 0)
        fmt = {'i8': 'b', 'u8': 'B', 'i32': 'i', 'f32': 'f', 'i64': 'q', 'i16': 'h'}[T.type]
        return list(struct.unpack_from('<%d%s' % (n // struct.calcsize(fmt), fmt), self.buf, s))

    def act(self, O):
        return self.fb.scalar(O.opt, 0, 'b', 0) if O.opt else 0

    def elems(self, t):
        n = 1
        for d in self.tensors[t].shape:
            n *= d
        return n


# ------------------------------------------------- TFLM integer arithmetic ---

INT32_MIN, INT32_MAX = -(1 << 31), (1 << 31) - 1


def wrap32(x):
    x &= 0xffffffff
    return x - (1 << 32) if x >= (1 << 31) else x


def tfl_round(x):                       # std::round: half away from zero
    return math.floor(x + 0.5) if x >= 0 else -math.floor(-x + 0.5)


def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def srdhm(a, b):                        # SaturatingRoundingDoublingHighMul
    if a == INT32_MIN and b == INT32_MIN:
        return INT32_MAX
    ab = a * b
    v = ab + ((1 << 30) if ab >= 0 else 1 - (1 << 30))
    q = abs(v) >> 31
    return q if v >= 0 else -q          # int64 division truncates


def rdbpot(x, e):                       # RoundingDivideByPOT
    mask = (1 << e) - 1
    thr = (mask >> 1) + (1 if x < 0 else 0)
    return (x >> e) + (1 if (x & mask) > thr else 0)


def quantize_multiplier(d):
    if d == 0:
        return 0, 0
    q, shift = math.frexp(d)
    qf = tfl_round(q * (1 << 31))
    if qf == (1 << 31):
        qf //= 2
        shift += 1
    if shift < -31:
        shift, qf = 0, 0
    return qf, shift


def mbqm(x, qm, shift):                 # MultiplyByQuantizedMultiplier
    left = shift if shift > 0 else 0
    right = 0 if shift > 0 else -shift
    return rdbpot(srdhm(wrap32(x * (1 << left)), qm), right)


def mbqm_lt1(x, qm, shift):             # ...SmallerThanOneExp
    return rdbpot(srdhm(x, qm), -shift)


def act_range(act, scale, zp):          # CalculateActivationRangeQuantized, int8
    lo, hi = -128, 127
    q = lambda f: zp + tfl_round(f / scale)
    if act == 1:
        lo = max(lo, q(0.0))
    elif act == 2:
        lo, hi = max(lo, q(-1.0)), min(hi, q(1.0))
    elif act == 3:
        lo, hi = max(lo, q(0.0)), min(hi, q(6.0))
    return lo, hi


class Binary:
    """Elementwise int8 ADD / SUB / MUL with this node's TFLM parameters."""

    def __init__(self, m, O):
        self.kind = O.name
        a, b, o = (m.tensors[t] for t in (O.inputs[0], O.inputs[1], O.outputs[0]))
        self.za, self.zb, self.zo = a.zp[0], b.zp[0], o.zp[0]
        self.lo, self.hi = act_range(m.act(O), o.scale[0], o.zp[0])
        sa, sb, so = a.scale[0], b.scale[0], o.scale[0]
        if self.kind == 'MUL':
            self.om, self.os = quantize_multiplier(sa * sb / so)
        else:
            twice = 2.0 * max(sa, sb)     # 2 * float, exact in float32 and double
            self.m1, self.s1 = quantize_multiplier(sa / twice)
            self.m2, self.s2 = quantize_multiplier(sb / twice)
            self.om, self.os = quantize_multiplier(twice / ((1 << 20) * so))

    def __call__(self, x, y):
        xa, yb = x - self.za, y - self.zb
        if self.kind == 'MUL':
            r = self.zo + mbqm(xa * yb, self.om, self.os)
        else:
            p = mbqm_lt1(wrap32(xa * (1 << 20)), self.m1, self.s1)
            q = mbqm_lt1(wrap32(yb * (1 << 20)), self.m2, self.s2)
            raw = p + q if self.kind == 'ADD' else p - q
            r = mbqm_lt1(raw, self.om, self.os) + self.zo
        return min(max(r, self.lo), self.hi)


def softmax_params(m, O):
    beta = m.fb.scalar(O.opt, 0, 'f', 1.0) if O.opt else 1.0
    scale = m.tensors[O.inputs[0]].scale[0]
    real = min(beta * scale * (1 << (31 - 5)), (1 << 31) - 1.0)
    mult, shift = quantize_multiplier(real)
    radius = math.floor(1.0 * ((1 << 5) - 1) * (1 << (31 - 5)) / (1 << shift))
    return beta, mult, shift, -radius


# ---------------------------------------------------- mask chain (scalar) ---

def mask_value(m, t, v, mask_input, memo=None):
    """int value of tensor t when every attention_mask element is v."""
    if t == mask_input:
        return v
    if m.is_const(t):
        vals = m.const_vals(t)
        if len(set(vals)) != 1:
            raise ValueError('non-scalar constant %d on the mask path' % t)
        return vals[0]
    O = m.producer.get(t)
    if O is None:
        raise ValueError('tensor %d has no producer and is not the mask input' % t)
    if O.name == 'RESHAPE':
        return mask_value(m, O.inputs[0], v, mask_input)
    if O.name == 'CAST':
        x = mask_value(m, O.inputs[0], v, mask_input)
        return float(x) if m.tensors[t].type == 'f32' else int(x)
    if O.name == 'QUANTIZE':
        x = mask_value(m, O.inputs[0], v, mask_input)
        T = m.tensors[t]
        q = tfl_round(f32(f32(x) / f32(T.scale[0]))) + T.zp[0]
        return min(max(q, -128), 127)
    if O.name in ('ADD', 'SUB', 'MUL'):
        f = Binary(m, O)
        return f(mask_value(m, O.inputs[0], v, mask_input), mask_value(m, O.inputs[1], v, mask_input))
    raise ValueError('op %d %s on the mask path is not modelled' % (O.idx, O.name))


# ------------------------------------------------------------ the analysis ---

def single_consumer(m, t, name):
    cs = m.consumers.get(t, [])
    return cs[0] if len(cs) == 1 and cs[0].name == name else None


def find_attention(m):
    blocks = []
    for O in m.ops:
        if O.name != 'SOFTMAX':
            continue
        b = {'smx': O}
        add2 = m.producer.get(O.inputs[0])
        add1 = add2 and m.producer.get(next((t for t in add2.inputs if not m.is_const(t)), -1))
        mul = add1 and m.producer.get(add1.inputs[0] if not m.is_const(add1.inputs[0]) and
                                      m.producer.get(add1.inputs[0]) and
                                      m.producer[add1.inputs[0]].name == 'MUL' else add1.inputs[1])
        if not (add2 and add2.name == 'ADD' and add1 and add1.name == 'ADD' and mul and mul.name == 'MUL'):
            b['error'] = 'chain before SOFTMAX %d is not MUL -> ADD -> ADD' % O.idx
            blocks.append(b)
            continue
        qk = m.producer.get(next((t for t in mul.inputs if not m.is_const(t)), -1))
        pv = single_consumer(m, O.outputs[0], 'BATCH_MATMUL')
        b.update(add2=add2, add1=add1, mul=mul, qk=qk, pv=pv)
        b['u'] = mul.outputs[0]
        b['mask'] = add1.inputs[1] if add1.inputs[0] == b['u'] else add1.inputs[0]
        b['w'] = add1.outputs[0]
        blocks.append(b)
    return blocks


def bmm_adj(m, O):
    return (bool(m.fb.scalar(O.opt, 0, 'b', 0)), bool(m.fb.scalar(O.opt, 1, 'b', 0))) if O.opt else (False, False)


def analyse_block(m, b, mask_input):
    mul, add1, add2, smx = b['mul'], b['add1'], b['add2'], b['smx']
    s_t = next(t for t in mul.inputs if not m.is_const(t))
    c1_t = next(t for t in mul.inputs if m.is_const(t))
    c2_t = next(t for t in add2.inputs if m.is_const(t))
    c1, c2 = m.const_vals(c1_t)[0], m.const_vals(c2_t)[0]
    fmul, fadd1, fadd2 = Binary(m, mul), Binary(m, add1), Binary(m, add2)
    mv = {v: mask_value(m, b['mask'], v, mask_input) for v in (0, 1)}

    def chain(s, mval):
        u = fmul(s, c1) if mul.inputs[0] == s_t else fmul(c1, s)
        w = fadd1(u, mval) if add1.inputs[0] == b['u'] else fadd1(mval, u)
        return fadd2(w, c2) if add2.inputs[0] == b['w'] else fadd2(c2, w)

    zv = [chain(s, mv[1]) for s in range(-128, 128)]
    zm = [chain(s, mv[0]) for s in range(-128, 128)]
    # how far the MUL output gets from its zero point, in output levels (real
    # arithmetic): < 0.5 for every s means MUL is constant with room to spare
    S, C, U = m.tensors[s_t], m.tensors[c1_t], m.tensors[b['u']]
    c1r = (c1 - C.zp[0]) * C.scale[0]
    b['mul_levels'] = max(abs((s - S.zp[0]) * S.scale[0] * c1r / U.scale[0]) for s in range(-128, 128))
    beta, imult, ishift, diff_min = softmax_params(m, smx)
    gap = min(zv) - max(zm)                 # masked is at least gap below any row max
    p_t = m.tensors[smx.outputs[0]]
    pv_ok = b['pv'] is not None and b['pv'].inputs[0] == smx.outputs[0] and not bmm_adj(m, b['pv'])[0]
    b.update(mask_vals=mv, zv=sorted(set(zv)), zm=sorted(set(zm)), diff_min=diff_min,
             smx_mult=imult, smx_shift=ishift, beta=beta,
             const_scores=len(set(zv)) == 1,
             masked_zero=(max(zm) - min(zv) < diff_min) and p_t.zp[0] == -128 and pv_ok,
             margin=gap + diff_min - 1, p_zp=p_t.zp[0], pv_ok=pv_ok)


def liveness(m, cut):
    """Ops still needed when the tensors in `cut` (op -> input) are cut off."""
    need_t = set(m.outputs)
    live = set()
    for O in reversed(m.ops):
        if not any(t in need_t for t in O.outputs):
            continue
        live.add(O.idx)
        for t in O.inputs:
            if t >= 0 and not m.is_const(t) and t not in cut.get(O.idx, ()):
                need_t.add(t)
    return live


ROW_LOCAL = {'ADD', 'SUB', 'MUL', 'SQUARED_DIFFERENCE', 'RSQRT', 'TANH', 'FULLY_CONNECTED',
             'RESHAPE', 'TRANSPOSE', 'MEAN', 'SOFTMAX', 'GATHER', 'CAST', 'QUANTIZE', 'DEQUANTIZE'}


def row_needs(m):
    """Backward 'rows needed' along the sequence: 'row0' or 'all' per tensor.

    Starts at the STRIDED_SLICE that picks one sequence row. Row-local ops pass
    the need to their inputs; BATCH_MATMUL passes it to the LHS (rows) and asks
    every row of the RHS. Returns (needs, slice info, problems)."""
    need = {}
    problems = []
    info = None
    rank = {'row0': 1, 'all': 2}

    def put(t, r):
        if t >= 0 and not m.is_const(t) and rank[r] > rank.get(need.get(t), 0):
            need[t] = r

    for t in m.outputs:
        put(t, 'all')
    for O in reversed(m.ops):
        r = max((need.get(t) for t in O.outputs if need.get(t)), key=lambda x: rank[x], default=None)
        if r is None:
            continue
        if O.name == 'STRIDED_SLICE':
            begin, end, strides = (m.const_vals(t) for t in O.inputs[1:4])
            bm, em, sm = (m.fb.scalar(O.opt, k, 'i', 0) for k in (0, 1, 4))
            shape = m.tensors[O.inputs[0]].shape
            sel = []
            for ax in range(len(shape)):
                b0 = 0 if bm >> ax & 1 else begin[ax]
                e0 = shape[ax] if em >> ax & 1 else end[ax]
                if sm >> ax & 1:
                    e0 = b0 + 1
                sel.append((b0, e0, strides[ax]))
            info = dict(op=O.idx, shape=shape, sel=sel)
            seq_ax = 1
            if len(shape) == 3 and sel[seq_ax][1] - sel[seq_ax][0] == 1 and sel[seq_ax][0] == 0 and \
                    all(sel[a] == (0, shape[a], 1) for a in (0, 2)):
                put(O.inputs[0], 'row0')
            else:
                problems.append('STRIDED_SLICE %d does not pick sequence row 0' % O.idx)
                put(O.inputs[0], 'all')
        elif O.name == 'BATCH_MATMUL':
            adj_x, adj_y = bmm_adj(m, O)
            put(O.inputs[0], 'all' if adj_x else r)
            put(O.inputs[1], 'all')
        elif O.name in ROW_LOCAL:
            if O.name == 'MEAN':
                ax = m.const_vals(O.inputs[1])
                rk = len(m.tensors[O.inputs[0]].shape)
                if any(a % rk != rk - 1 for a in ax):
                    problems.append('MEAN %d reduces axis %s, not the last' % (O.idx, ax))
                    r = 'all'
            if O.name == 'TRANSPOSE':
                perm = m.const_vals(O.inputs[1])
                if perm not in ([0, 2, 1, 3], [0, 1, 2, 3]):
                    problems.append('TRANSPOSE %d perm %s not modelled' % (O.idx, perm))
                    r = 'all'
            for t in O.inputs:
                put(t, r)
        else:
            problems.append('op %d %s is not known to be row-local' % (O.idx, O.name))
            for t in O.inputs:
                put(t, 'all')
    return need, info, problems


def macs(m, O, rows=None, cols=None):
    """MACs of an FC / BATCH_MATMUL with its sequence rows (and BMM key length) overridden."""
    if O.name == 'FULLY_CONNECTED':
        w = m.tensors[O.inputs[1]].shape
        out = m.tensors[O.outputs[0]].shape
        r = 1
        for d in out[:-1]:
            r *= d
        return (rows if rows is not None else r) * w[0] * w[1]
    if O.name == 'BATCH_MATMUL':
        a, b_ = m.tensors[O.inputs[0]].shape, m.tensors[O.inputs[1]].shape
        adj_x, adj_y = bmm_adj(m, O)
        M, K = (a[-1], a[-2]) if adj_x else (a[-2], a[-1])
        N = b_[-2] if adj_y else b_[-1]
        batch = 1
        for d in a[:-2]:
            batch *= d
        return batch * (rows if rows is not None else M) * (cols if cols is not None and K == 125 else K) * \
            (cols if cols is not None and N == 125 else N)
    return 0


def main(argv):
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, '../../../sw/models/bert_medium_int8.tflite')
    lens = [12, 2, 20, 45, 125]
    args = list(argv[1:])
    while args:
        a = args.pop(0)
        if a == '--lens':
            lens = [int(x) for x in args.pop(0).split(',')]
        elif a in ('-h', '--help'):
            print(__doc__)
            return 0
        else:
            path = a
    m = Model(path)
    seq = 125
    print('model: %s  (%d ops, %d tensors)' % (os.path.normpath(path), len(m.ops), len(m.tensors)))

    # the attention_mask input: the graph input whose path reaches the score ADDs
    blocks = find_attention(m)
    mask_input = None
    for t in m.inputs:
        try:
            mask_value(m, blocks[0]['mask'], 1, t)
            mask_input = t
            break
        except (ValueError, IndexError, KeyError):
            pass
    if mask_input is None:
        print('attention_mask input not found on the score ADD path; stopping')
        return 1
    print('attention_mask input: tensor %d %s' % (mask_input, m.tensors[mask_input].shape))

    print('\n== A/B. attention blocks ==')
    print('z = the score chain output (SOFTMAX input) over all 256 int8 scores; "MUL lv" = the largest')
    print('|MUL output - zero point| in output levels, real arithmetic (< 0.5: MUL is constant)')
    print('layer  QK   MUL  SMX  PV | mask int (1/0) | z valid         | z masked        | MUL lv | diff_min'
          ' | A const | B masked=0 (margin)')
    for i, b in enumerate(blocks):
        if 'error' in b:
            print('%5d  %s' % (i, b['error']))
            continue
        analyse_block(m, b, mask_input)
        zv = b['zv']
        zvs = str(zv) if len(zv) <= 4 else '%d levels %d..%d' % (len(zv), zv[0], zv[-1])
        zm = b['zm']
        zms = str(zm) if len(zm) <= 3 else '%d..%d' % (zm[0], zm[-1])
        print('%5d %4d %4d %4d %4s | %4d / %4d    | %-15s | %-15s | %6.3f | %8d | %-7s | %s (%d)' % (
            i, b['qk'].idx if b['qk'] else -1, b['mul'].idx, b['smx'].idx,
            b['pv'].idx if b['pv'] else '-', b['mask_vals'][1], b['mask_vals'][0], zvs, zms,
            b['mul_levels'], b['diff_min'], 'YES' if b['const_scores'] else 'no',
            'YES' if b['masked_zero'] else 'no', b['margin']))
    good = [b for b in blocks if 'error' not in b]
    sm = good[0]
    print('\nsoftmax: beta %.3g, input_multiplier %d, input_left_shift %d, diff_min %d'
          % (sm['beta'], sm['smx_mult'], sm['smx_shift'], sm['diff_min']))
    if all(b['diff_min'] == 0 for b in good):
        print('  diff_min = 0 in every layer: only entries equal to the row max get a non-zero')
        print('  probability (1 / count of ties); every other entry is exactly 0.')
    if all(b['mask_vals'][0] == b['mask_vals'][1] for b in good):
        T = m.tensors[good[0]['mask']]
        print('  ! the attention_mask has NO effect: the mask operand of every score ADD is %d for'
              % good[0]['mask_vals'][1])
        print('    mask = 1 and for mask = 0 (scale %.4g: the mask chain quantizes 0 and -1 x 10000'
              % T.scale[0])
        print('    away before the multiply). Padded tokens take part in attention like any other.')
    all_b = all(b['masked_zero'] for b in good)
    print('B holds in every layer: %s' % ('YES -> padded rows can be skipped (valid length L)' if all_b
                                          else 'NO -> padded rows are needed'))
    for b in good:
        if not b['pv_ok']:
            print('  layer %d: PV BATCH_MATMUL is not the only consumer / P is not its LHS' % good.index(b))
        if b['p_zp'] != -128:
            print('  layer %d: softmax output zero point %d != -128' % (good.index(b), b['p_zp']))

    # A: what goes dead when the constant MULs stop depending on s
    const_layers = [i for i, b in enumerate(good) if b['const_scores']]
    base = liveness(m, {})
    cut = {b['mul'].idx: {next(t for t in b['mul'].inputs if not m.is_const(t))}
           for b in good if b['const_scores']}
    live = liveness(m, cut)
    dead = sorted(base - live)
    print('\n== A. constant-score layers: %s ==' % (const_layers or 'none'))
    if dead:
        dm = sum(macs(m, m.ops[k]) for k in dead)
        print('ops that no longer affect the output (%d):' % len(dead))
        for k in dead:
            O = m.ops[k]
            print('  %3d %-16s %s' % (k, O.name, ('%.2f M MAC' % (macs(m, O) / 1e6)) if macs(m, O) else ''))
        print('  MACs removed: %.2f M' % (dm / 1e6))
    # identical rows: the PV output of a constant layer has the same row
    # everywhere; row-local single-input ops keep that (FC: one row, broadcast)
    same = {}
    for i in const_layers:
        b = good[i]
        t = b['pv'].outputs[0]
        same[b['pv'].idx] = i
        while True:
            cs = m.consumers.get(t, [])
            if len(cs) != 1 or cs[0].name not in ('TRANSPOSE', 'RESHAPE', 'FULLY_CONNECTED'):
                break
            same[cs[0].idx] = i
            t = cs[0].outputs[0]
    for i in const_layers:
        b = good[i]
        ops = [k for k, l in sorted(same.items()) if l == i]
        mask_free = b['mask_vals'][0] == b['mask_vals'][1]
        print('  layer %d: softmax %d output is %s; PV %d output rows all equal (needs only the'
              ' column sums of V)' % (i, b['smx'].idx, 'one constant tensor (no mask effect)' if mask_free
                                      else 'uniform over valid keys', b['pv'].idx))
        print('           one row suffices for: %s' % ', '.join('%d %s' % (k, m.ops[k].name) for k in ops))

    # C: [CLS]-only rows
    need, info, problems = row_needs(m)
    print('\n== C. [CLS]-only rows ==')
    if info:
        print('STRIDED_SLICE %d on %s selects %s' % (info['op'], info['shape'], info['sel']))
    for p in problems:
        print('  ! ' + p)
    row0_ops = [O for O in m.ops if O.outputs and need.get(O.outputs[0]) == 'row0' and O.idx in live]
    if row0_ops:
        print('ops whose output needs only sequence row 0 (%d): %d..%d' % (
            len(row0_ops), row0_ops[0].idx, row0_ops[-1].idx))
        print('  ' + ', '.join('%d %s' % (O.idx, O.name) for O in row0_ops))
    first_full = [O for O in m.ops if O.idx > (row0_ops[0].idx if row0_ops else 0) and
                  O.outputs and need.get(O.outputs[0]) == 'all' and O.idx in live and
                  O.name in ('FULLY_CONNECTED', 'BATCH_MATMUL') and seq in m.tensors[O.outputs[0]].shape]
    if first_full:
        print('  still all rows after that point (K / V side): ' +
              ', '.join('%d %s' % (O.idx, O.name) for O in first_full))

    # Estimates: GEMM MACs and row-scaled elementwise elements
    print('\n== estimate (work counts, not cycles) ==')
    gemm_ops = [O for O in m.ops if O.name in ('FULLY_CONNECTED', 'BATCH_MATMUL')]
    ew_ops = [O for O in m.ops if O.name not in ('FULLY_CONNECTED', 'BATCH_MATMUL') and O.outputs and
              seq in m.tensors[O.outputs[0]].shape]
    const_smx = set()
    for i in const_layers:
        b = good[i]
        if b['mask_vals'][0] == b['mask_vals'][1]:     # MUL, ADD, ADD, SOFTMAX: one constant tensor
            const_smx |= {b['mul'].idx, b['add1'].idx, b['add2'].idx, b['smx'].idx}

    def work(use_a, use_same, use_c, L=seq):
        g = e = 0.0
        for O in gemm_ops + ew_ops:
            if use_a and (O.idx not in live or O.idx in const_smx):
                continue
            shp = m.tensors[O.outputs[0]].shape
            rows = L
            if use_c and need.get(O.outputs[0]) == 'row0':
                rows = 1
            if use_same and O.idx in same:
                rows = 1
            if O.name in ('FULLY_CONNECTED', 'BATCH_MATMUL'):
                if seq not in shp:
                    g += macs(m, O)
                elif O.name == 'BATCH_MATMUL':
                    g += macs(m, O, rows=rows, cols=L)
                else:
                    g += macs(m, O, rows=rows)
            else:
                frac = rows / seq * ((L / seq) if shp.count(seq) == 2 else 1)
                e += m.elems(O.outputs[0]) * frac
        return g, e

    full_g, full_e = work(False, False, False)
    print('today: %.0f M GEMM MACs, %.1f M row-scaled elementwise elements' % (full_g / 1e6, full_e / 1e6))
    print('  plan                                     GEMM    EW')
    for label, f in (('A  drop dead Q/K side, constant softmax', (True, False, False)),
                     ('A+ also one row for PV / O-proj', (True, True, False)),
                     ('C  [CLS]-only rows in the last layer', (False, False, True)),
                     ('A+ and C', (True, True, True))):
        g, e = work(*f)
        print('  %-40s %4.0f%%  %4.0f%%' % (label, 100 * g / full_g, 100 * e / full_e))
    if all_b:
        print('  with B (valid length L), A+ and C:')
        for L in lens:
            g, e = work(True, True, True, L)
            print('    L = %3d: %4.0f%%  %4.0f%%' % (L, 100 * g / full_g, 100 * e / full_e))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
