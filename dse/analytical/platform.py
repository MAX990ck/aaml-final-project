"""SoC-side constants the NPU cannot change, and the resource budget left for it.

Values marked CAL are first guesses: replace them with board / soc_sim
measurements (see README "Calibration"). The others come from the RTL or
the Vivado reports of the current build.
"""

from dataclasses import dataclass
from math import ceil

# xc7a100tcsg324-1 (Arty A7-100T)
DEVICE = {"lut": 63400, "ff": 126800, "bram36": 135, "dsp": 240}

# Platform/build/reports/post_route_utilization_{top,npu}.rpt (2026-12-07 build):
# whole SoC minus the Lab5 NPU = what the CPU, caches, AXI and UART use.
SOC_WITHOUT_NPU = {"lut": 31684 - 2917, "ff": 32077 - 1077, "bram36": 25 - 6, "dsp": 6 - 2}

# post_route_timing_summary.rpt, clk_out2 (65 MHz): worst CPU path
# (m_WB_Reg -> m_inst_queue CE) has 0.612 ns slack -> 1 / (15.385 - 0.612) ns.
CPU_FMAX_MHZ = 1e3 / (1e3 / 65 - 0.612)      # ~67.7 MHz with the current CPU
CLOCK_STEP_MHZ = 5                            # rule: PLATFORM_CLOCK_HZ in 5 MHz steps


@dataclass(frozen=True)
class Platform:
    clock_hz: float = 65e6          # the clock this evaluation runs at (set per NPU config)
    soc_fmax_mhz: float = CPU_FMAX_MHZ   # limit from everything outside the NPU (CPU, caches, bridges)

    # AXI: 32-bit data, INCR bursts up to 256 beats (AXI4_Master_Interface.v);
    # MIG ui_clk 81.25 MHz x 128 bit ~ 1.3 GB/s, far above 4 B x 65..100 MHz.
    axi_bytes: int = 4
    axi_max_burst: int = 256        # beats
    axi_latency_ns: float = 749.0   # board 2026-12-10 (cal_bench dma_read vs soc_sim): AR -> first beat, smartconnect + MIG
    axi_beat_cycles: float = 1.044  # board: steady cycles per 4 B beat (3.83 B/cycle; DDR refresh / page misses)
    axi_max_outstanding: int = 2    # SmartConnect S0x_AXI NUM_READ_OUTSTANDING = 2 in MMIO.bd (may not change)

    # CPU <-> NPU
    cmd_cycles: int = 6             # board: NPU register command 6.0 cycles (soc_sim 5.5)
    coh_line_bytes: int = 32        # D-cache line
    dcache_lines: int = 256         # data_block32Bx256 -> 8 KiB
    coh_mode: str = "range"         # range: Lab 5 NPU_CohMaint, one D-cache op per line of the range
                                    # cache_walk: scan the 256 D-cache entries once, act on lines in range
    coh_absent_cycles: int = 16     # board: range op on a line not in the D-cache (soc_sim 8.5)
    coh_resident_cycles: int = 4    # board = soc_sim: range op on a resident clean line
    coh_walk_cycles: float = 2      # CAL: cache_walk, per D-cache entry (tag read + compare)
    coh_dirty_cycles: int = 40      # board: resident dirty line incl. write-back (soc_sim 14.8, behavioral bus)

    # CPU fallbacks when the NPU does not do the work
    cpu_requant_cycles: float = 8   # board = soc_sim: TFLM MultiplyByQuantizedMultiplier + zp + clamp, 8.0 / output
    cpu_zp_cycles: float = 8.7      # board: int8 row sum per element (soc_sim 6.7)

    inter_tile_reuse: bool = True   # operands stay in the NPU buffers across tiles when they fit
    prepack_weights: bool = True    # FC weights re-laid tile-major in Prepare (allowed, not timed)

    # Fraction of the device usable before routing / timing falls apart
    lut_cap: float = 0.80
    ff_cap: float = 0.80
    bram_cap: float = 0.95
    dsp_cap: float = 1.00

    @property
    def budget(self) -> dict:
        caps = {"lut": self.lut_cap, "ff": self.ff_cap, "bram36": self.bram_cap, "dsp": self.dsp_cap}
        return {k: int(DEVICE[k] * caps[k]) - SOC_WITHOUT_NPU[k] for k in DEVICE}

    @property
    def axi_latency(self) -> int:
        """Burst latency in cycles at this clock (DRAM latency is fixed in ns)."""
        return ceil(self.axi_latency_ns * self.clock_hz / 1e9)

    def burst_cycles(self, beats: float, outstanding: int) -> float:
        """Steady-state cycles per burst with `outstanding` bursts in flight:
        the data bus needs `beats` cycles, the latency is shared by the bursts
        in flight."""
        data = beats * self.axi_beat_cycles
        return max(data, (data + self.axi_latency) / max(outstanding, 1))

    @property
    def peak_bw(self) -> float:
        """Best-case DRAM bytes / cycle: 256-beat bursts, one in flight."""
        L = self.axi_max_burst
        return self.axi_bytes * L / self.burst_cycles(L, 1)

    def peak_bw_n(self, outstanding: int) -> float:
        L = self.axi_max_burst
        return self.axi_bytes * L / self.burst_cycles(L, outstanding)

    def dram_cycles(self, nbytes: float, run_bytes: float, outstanding: int = 1) -> float:
        """Cycles to move `nbytes` when each contiguous run is `run_bytes` long."""
        if nbytes <= 0:
            return 0.0
        burst_bytes = min(max(run_bytes, self.axi_bytes), self.axi_max_burst * self.axi_bytes)
        beats = burst_bytes / self.axi_bytes
        return (nbytes / burst_bytes) * self.burst_cycles(beats, outstanding)


def clock_for(npu_fmax_mhz: float, p: Platform) -> float:
    """PLATFORM_CLOCK_HZ: the slower of SoC and NPU, rounded down to 5 MHz."""
    f = min(npu_fmax_mhz, p.soc_fmax_mhz)
    return max(CLOCK_STEP_MHZ, int(f // CLOCK_STEP_MHZ) * CLOCK_STEP_MHZ) * 1e6
