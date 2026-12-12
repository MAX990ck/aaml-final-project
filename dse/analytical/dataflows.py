"""Dataflows: how one on-chip tile C[mt x nt] += A[mt x kt] * B[kt x nt] runs.

Every dataflow answers the same questions so the GEMM model can compare them:
  macs_per_cycle(cfg)              peak throughput
  tile_cycles(cfg, mt, nt, kt)     compute cycles for one buffer tile
  mapping_ok(cfg, layer, ...)      tilings the hardware cannot run
  port_bytes(cfg)                  on-chip read width per buffer (BRAM count)
  logic(cfg)                       LUT / FF / DSP of the compute array

Array axes (cfg.rows, cfg.cols, cfg.depth) mean different things per dataflow;
see each class.
"""

from dataclasses import dataclass, replace
from math import ceil, log2


@dataclass(frozen=True)
class NpuConfig:
    dataflow: str
    rows: int = 1
    cols: int = 1
    depth: int = 1
    buf_a: int = 32768          # bytes, activations (A)
    buf_b: int = 32768          # bytes, weights / second operand (B)
    buf_c: int = 16384          # bytes, int32 accumulators (C)
    double_buffer: bool = True  # load the next tile while computing this one
    hw_requant: bool = True     # PPU: per-channel requant + clamp/ReLU, writes int8
    ppu_lanes: int = 4
    hw_zp: bool = True          # zero-point offsets added on the operand path
    dsp_pack: int = 1           # int8 MACs per DSP48. 2 = two products sharing the activation in one
                                # DSP48E1, same clock as the CPU (no 2x clock: CPU and NPU share one clock)
    outstanding: int = 1        # AXI read bursts in flight (same ID, in order; ports unchanged)

    def label(self) -> str:
        dims = {"simd": f"{self.depth}", "gemv": f"{self.rows}", "cube": f"{self.rows}x{self.cols}x{self.depth}"}
        d = dims.get(DATAFLOWS[self.dataflow].shape_kind, f"{self.rows}x{self.cols}")
        flags = ("" if self.hw_requant else " swRQ") + ("" if self.double_buffer else " noDB")
        flags += f" ppu{self.ppu_lanes}" if self.hw_requant and self.ppu_lanes != 4 else ""
        flags += (f" pack{self.dsp_pack}" if self.dsp_pack > 1 else "") + (f" ost{self.outstanding}" if self.outstanding > 1 else "")
        return (f"{self.dataflow} {d} A{self.buf_a // 1024}K B{self.buf_b // 1024}K "
                f"C{self.buf_c // 1024}K{flags}")

    def with_(self, **kw) -> "NpuConfig":
        return replace(self, **kw)


# pack2 systolic array, LUT / FF per MAC including the PE fabric, measured on
# NPU_PEArray (16 x 16, 128 DSP, 5033 LUT, 8600 FF after route). WS and IS
# share the PE structure; Gemmini / OS keep the estimate (extra accumulators).
PACK2_MEASURED = {"ws": (19.7, 33.6), "is": (19.7, 33.6)}


class Dataflow:
    name = ""
    shape_kind = "2d"
    desc = ""
    lut_per_mac = 20
    ff_per_mac = 50
    mult_in_dsp = True
    scratchpad = True           # A / B / C buffers hold tiles; False: operands stream through
    base_lut = 3500             # AXI master, DMA address gen, control, coherence walk
    base_ff = 2500

    def macs_per_cycle(self, c: NpuConfig) -> int:
        raise NotImplementedError

    def tile_cycles(self, c: NpuConfig, mt: int, nt: int, kt: int) -> int:
        raise NotImplementedError

    def mapping_ok(self, c: NpuConfig, layer, mt: int, nt: int, kt: int, order: str) -> bool:
        return True

    def tile_granularity(self, c: NpuConfig) -> tuple[int, int, int]:
        """Natural (m, n, k) step for tile sizes."""
        return (c.rows, c.cols, 8)

    def port_bytes(self, c: NpuConfig) -> dict:
        raise NotImplementedError

    def cmds_per_tile(self, c: NpuConfig) -> int:
        return 1

    def logic(self, c: NpuConfig) -> dict:
        macs = self.macs_per_cycle(c)
        dsp = ceil(macs / c.dsp_pack) if self.mult_in_dsp else 0
        lut = self.base_lut + macs * self.lut_per_mac
        ff = self.base_ff + macs * self.ff_per_mac
        if c.hw_requant:  # 32x32 fixed-point multiply (4 DSP) + rounding shift + clamp per lane
            dsp += 4 * c.ppu_lanes
            lut += 300 * c.ppu_lanes
            ff += 250 * c.ppu_lanes
        if c.hw_zp:
            lut += 2 * macs
        if c.dsp_pack == 2 and self.mult_in_dsp:
            if self.name in PACK2_MEASURED:
                # measured: out-of-context place & route of NPU_PEArray 16x16 (2026-12-10)
                lut += (PACK2_MEASURED[self.name][0] - self.lut_per_mac) * macs
                ff += (PACK2_MEASURED[self.name][1] - self.ff_per_mac) * macs
            else:
                # estimate: products split out of the 16-bit fields every cycle, sign
                # fixed and added in fabric (no PCIN cascade of packed partial sums)
                lut += 36 * macs
                ff += 34 * macs
        # outstanding reads: address / length FIFO per slot, read-data steering
        lut += 80 * (c.outstanding - 1)
        ff += 60 * (c.outstanding - 1)
        return {"lut": lut, "ff": ff, "dsp": dsp}


class SimdDot(Dataflow):
    """Baseline (Platform Lab 2): CPU-driven SIMD dot product.
    One command per output element: `depth` int8 MACs / cycle over K,
    operands burst-loaded into small buffers, no reuse between outputs."""
    name, shape_kind = "simd", "simd"
    desc = "SIMD dot product, one output per command (Lab 2 baseline)"
    lut_per_mac, ff_per_mac, mult_in_dsp, scratchpad = 40, 30, False, False

    def macs_per_cycle(self, c):
        return c.depth

    def tile_cycles(self, c, mt, nt, kt):
        return mt * nt * ceil(kt / c.depth)

    def mapping_ok(self, c, layer, mt, nt, kt, order):
        return mt == 1 and nt == 1 and kt == layer.K

    def tile_granularity(self, c):
        return (1, 1, c.depth)

    def port_bytes(self, c):
        return {"a": c.depth, "b": c.depth, "c": 4}


class Gemv(Dataflow):
    """Current Lab 5 NPU: `rows` output-stationary PE lanes, 1 MAC / lane / cycle.
    A weight block (nt rows x K) sits in the NPU; each token vector is a RUN
    command: ceil(nt / rows) * K cycles, no overlap with its B read / C write."""
    name, shape_kind = "gemv", "gemv"
    desc = "Lab 5 GEMV: weights resident, one token per RUN"
    lut_per_mac, ff_per_mac, mult_in_dsp, scratchpad = 80, 60, False, False   # radix-4 LUT multipliers

    def macs_per_cycle(self, c):
        return c.rows

    def tile_cycles(self, c, mt, nt, kt):
        return mt * ceil(nt / c.rows) * kt

    def mapping_ok(self, c, layer, mt, nt, kt, order):
        return mt == 1 and kt == layer.K and order[0] == "n"

    def tile_granularity(self, c):
        return (1, c.rows, 8)

    def port_bytes(self, c):
        return {"a": 1, "b": c.rows, "c": 4}


class SystolicWS(Dataflow):
    """Weight stationary systolic array (Gemmini WS, TPU-like).
    rows x cols PEs: rows along K, cols along N. A weight block (rows x cols)
    is preloaded (double-buffered in the PE, so preload hides behind the
    previous block), then mt rows of A stream through: one block = mt cycles."""
    name = "ws"
    desc = "Systolic weight-stationary (Gemmini WS / TPU)"
    lut_per_mac, ff_per_mac = 15, 60

    def macs_per_cycle(self, c):
        return c.rows * c.cols

    def tile_cycles(self, c, mt, nt, kt):
        blocks = ceil(kt / c.rows) * ceil(nt / c.cols)
        return blocks * max(mt, c.rows) + c.rows + c.cols   # preload hidden only if mt >= rows

    def tile_granularity(self, c):
        return (8, c.cols, c.rows)

    def port_bytes(self, c):
        return {"a": c.rows, "b": c.cols, "c": 4 * c.cols}


class SystolicOS(Dataflow):
    """Output stationary systolic array (Gemmini OS).
    rows x cols PEs hold a rows x cols block of C; A enters from the left
    (rows bytes / cycle), B from the top (cols bytes / cycle) for kt cycles.
    Shadow accumulators let the drain overlap the next block."""
    name = "os"
    desc = "Systolic output-stationary (Gemmini OS)"
    lut_per_mac, ff_per_mac = 15, 85

    def macs_per_cycle(self, c):
        return c.rows * c.cols

    def tile_cycles(self, c, mt, nt, kt):
        blocks = ceil(mt / c.rows) * ceil(nt / c.cols)
        return blocks * max(kt, c.rows) + c.rows + c.cols   # drain hidden only if kt >= rows

    def port_bytes(self, c):
        return {"a": c.rows, "b": c.cols, "c": 4 * c.cols}


class SystolicIS(Dataflow):
    """Input stationary systolic array: rows along K, cols along M.
    An A block (rows x cols) stays; nt weight columns stream through."""
    name = "is"
    desc = "Systolic input-stationary"
    lut_per_mac, ff_per_mac = 15, 60

    def macs_per_cycle(self, c):
        return c.rows * c.cols

    def tile_cycles(self, c, mt, nt, kt):
        blocks = ceil(kt / c.rows) * ceil(mt / c.cols)
        return blocks * max(nt, c.rows) + c.rows + c.cols

    def tile_granularity(self, c):
        return (c.cols, 8, c.rows)

    def port_bytes(self, c):
        return {"a": c.cols, "b": c.rows, "c": 4 * c.cols}


class Gemmini(Dataflow):
    """Gemmini-style: one systolic array that switches WS / OS per layer,
    scratchpad (A, B) + int32 accumulator SRAM, requant on mvout."""
    name = "gemmini"
    desc = "Gemmini: WS/OS chosen per layer, scratchpad + accumulator"
    lut_per_mac, ff_per_mac = 20, 95   # both PE datapaths

    def macs_per_cycle(self, c):
        return c.rows * c.cols

    def tile_cycles(self, c, mt, nt, kt):
        return min(SystolicWS.tile_cycles(self, c, mt, nt, kt), SystolicOS.tile_cycles(self, c, mt, nt, kt))

    def port_bytes(self, c):
        return {"a": c.rows, "b": c.cols, "c": 4 * c.cols}


class TriplerCube(Dataflow):
    """XJTU-Tripler / HiPU MPU: a rows x cols x depth MAC cube.
    Each cycle multiplies an A block (rows x depth) by a B block (depth x cols),
    reduces over depth with an adder tree, accumulates the rows x cols C block in
    vector registers (output stationary). HiPU is 8 x 8 x 8 with DSPs on a 2x
    clock; that is not allowed here (CPU and NPU share one clock), so its
    dsp_pack = 2 means same-clock packing like the other dataflows."""
    name, shape_kind = "cube", "cube"
    desc = "XJTU-Tripler HiPU MAC cube (outer-product block + adder tree)"
    lut_per_mac, ff_per_mac = 25, 20

    def macs_per_cycle(self, c):
        return c.rows * c.cols * c.depth

    def tile_cycles(self, c, mt, nt, kt):
        blocks = ceil(mt / c.rows) * ceil(nt / c.cols)
        pipe = int(log2(max(c.depth, 2))) + 4
        return blocks * ceil(kt / c.depth) + pipe

    def tile_granularity(self, c):
        return (c.rows, c.cols, c.depth)

    def port_bytes(self, c):
        return {"a": c.rows * c.depth, "b": c.cols * c.depth, "c": 4 * c.cols}

    def logic(self, c):
        r = super().logic(c)
        r["ff"] += 2 * c.rows * c.cols * 32   # accumulator block + shadow for drain
        return r


DATAFLOWS = {d.name: d for d in (SimdDot(), Gemv(), SystolicWS(), SystolicOS(), SystolicIS(), Gemmini(), TriplerCube())}


def bram36(nbytes: int, port_bytes: int) -> int:
    """BRAM36 for one buffer: capacity (4 KiB data each) or read width (8 B / port)."""
    return max(ceil(nbytes / 4096), ceil(port_bytes / 8)) if nbytes else 0


def resources(c: NpuConfig) -> dict:
    df = DATAFLOWS[c.dataflow]
    r = df.logic(c)
    pb = df.port_bytes(c)
    r["bram36"] = bram36(c.buf_a, pb["a"]) + bram36(c.buf_b, pb["b"]) + bram36(c.buf_c, pb["c"])
    return r
