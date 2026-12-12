"""First-order Fmax estimate of an NPU config on xc7a100t (-1 speed grade).

period = (worst of the candidate paths below) x congestion factor
  mac        multiply-accumulate in the PE. DSP48 with its internal
             pipeline ~ T_DSP_MAC; an unpipelined LUT multiplier + 32-bit
             accumulate (the Lab 5 GEMV) is the measured 14.65 ns path.
  broadcast  one operand driven to many PEs in the same cycle (GEMV B,
             cube A / B). Each fan-out doubling adds T_FANOUT of routing.
             Systolic arrays only talk to neighbours; their remaining
             broadcast is the control enable, usually register-tree driven.
  tree       cube: adder tree over `depth`, a register every 2 levels.
  buffer     wide on-chip read: BRAM clock-to-out + column mux over the
             BRAMs that make up the width.
  pack_fix   dsp_pack = 2: two int8 products share one DSP48E1 on the same
             clock (CPU and NPU must share one clock, so no 2x DSP clock).
             The packed P output is split, sign-corrected and added to a
             fabric accumulator: one more carry chain after the DSP.
congestion   period grows once the whole chip passes CONGEST_START LUT use.

Every T_* is CAL: replace with out-of-context synthesis of the NPU at a few
array sizes (report_timing_summary on the NPU alone), which takes minutes,
not a full SoC build.
"""

from math import log2

from .dataflows import DATAFLOWS, NpuConfig, resources
from .platform import DEVICE, SOC_WITHOUT_NPU

T_DSP_MAC = 4.5          # CAL ns: DSP48E1 MAC (MREG/PREG on) + fabric in/out
T_LUT_MAC = 14.65        # measured: Lab 5 bmem -> cmem path, 19 logic levels
T_ROUTE = 3.0            # CAL ns: register -> register base routing
T_FANOUT = 0.6           # CAL ns per doubling of an unregistered broadcast
T_CTRL_FANOUT = 0.25     # CAL ns per doubling of a register-tree driven enable
T_ADD_LEVEL = 1.0        # CAL ns per adder-tree level (32-bit, CARRY4)
T_BRAM = 3.2             # CAL ns: BRAM clock-to-out + routing
T_BRAM_MUX = 0.3         # CAL ns per doubling of BRAMs across the width
T_PACK_FIX = 3.96        # measured: NPU_PEArray worst path, psum + field adder (6 CARRY4), 2026-12-10
T_MODE_MUX = 0.5         # CAL ns: Gemmini WS / OS mux in the PE
CONGEST_START = 0.55     # CAL: chip LUT utilization where routing starts to hurt
CONGEST_SLOPE = 1.0      # CAL: period x (1 + slope x (util - start))


def _paths(c: NpuConfig) -> dict:
    df = DATAFLOWS[c.dataflow]
    macs = df.macs_per_cycle(c)
    p = {}
    p["mac"] = T_DSP_MAC if df.mult_in_dsp else T_LUT_MAC
    if c.dataflow == "gemmini":
        p["mac"] += T_MODE_MUX

    if c.dataflow == "gemv":
        p["broadcast"] = T_ROUTE + T_FANOUT * log2(max(c.rows, 2))
    elif c.dataflow == "cube":
        p["broadcast"] = T_ROUTE + T_FANOUT * log2(max(c.rows, c.cols, 2))
        p["tree"] = T_ROUTE + 2 * T_ADD_LEVEL       # registered every 2 levels
    elif c.dataflow == "simd":
        p["broadcast"] = T_ROUTE
    else:  # systolic: neighbour links, enable through a register tree
        p["broadcast"] = T_ROUTE + T_CTRL_FANOUT * log2(max(macs, 2))

    width = max(df.port_bytes(c).values())
    p["buffer"] = T_BRAM + T_BRAM_MUX * log2(max(width / 8, 1))
    if c.dsp_pack == 2 and df.mult_in_dsp:
        p["pack_fix"] = T_PACK_FIX
    return p


def npu_fmax_mhz(c: NpuConfig) -> tuple[float, str]:
    """(Fmax in MHz, name of the limiting path)."""
    paths = _paths(c)
    crit = max(paths, key=paths.get)
    util = (SOC_WITHOUT_NPU["lut"] + resources(c)["lut"]) / DEVICE["lut"]
    factor = 1 + CONGEST_SLOPE * max(0.0, util - CONGEST_START)
    if factor > 1.05 and paths[crit] * (factor - 1) > 0.5:
        crit += "+congestion"
    return 1e3 / (paths[max(paths, key=paths.get)] * factor), crit
