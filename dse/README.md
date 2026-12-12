# dse/ — BERT GEMM workload analysis and NPU dataflow DSE

The Lab 2 flow (parse the network, build an analytical model, explore the
design space) adapted to the final project: `bert_medium_int8.tflite`,
FULLY_CONNECTED and BATCH_MATMUL on a custom NPU behind the SoC's 32-bit AXI
master.

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```
`parse_model.py` needs only the standard library. `crosscheck.py` needs `tflite`.
`run_dse.py` needs matplotlib for its plots.

## Commands

| Command | Output |
|---|---|
| `python3 parse_model.py` | `out/gemm_layers.csv` and `out/all_ops.csv`, plus a summary of the 66 GEMMs and the non-GEMM ops |
| `.venv/bin/python crosscheck.py` | compares the parser with the official `tflite` package (5355 checks); exit 0 means everything matches |
| `python3 check_traffic.py` | compares the DRAM traffic formula with a tile-by-tile LRU buffer simulation (4000 random cases, each with and without inter-tile reuse); exit 0 means everything matches |
| `.venv/bin/python run_dse.py` | sweeps about 52k hardware points (about 12 min on 20 cores; `--quick` about 2 min) and writes `out/dse/` |

`run_dse.py` options:
- `--tokens public|full|12,45,...`: valid tokens per input. `public` averages the 5 public masks.
- `--no-cls-only`: compute every row of the last layer instead of only the CLS row.
- `--soc-fmax MHz`: Fmax of everything outside the NPU. The default, 67.7, is the current CPU. Raise it if you re-pipeline the CPU.
- `--no-inter-tile-reuse`: use only the single-tile reuse rule (the model before inter-tile reuse was added).
- `--no-prepack`: keep the FC weights in the tflite layout. By default the model assumes they are re-laid tile-major during Prepare: the TA allows this, and only `Invoke()` is timed. Each weight tile is then one contiguous run.
- `--no-fmax MHz`: skip the Fmax model and run every config at this clock.
- `--quick`: a smaller sweep.

## Layout

```
tflite_parser/   flatbuf.py (FlatBuffers reader), model.py (tensors / ops / quant),
                 gemm.py (FC + BMM -> C[MxN] = A[MxK] B[KxN], layer / role tags)
analytical/      platform.py (SoC constants, resource budget), dataflows.py,
                 gemm_model.py (tiling, DRAM traffic, latency, mapping search),
                 fmax.py (first-order NPU Fmax),
                 token_skip.py (padding / CLS-only skipping)
```

## Dataflows

| name | model | array axes |
|---|---|---|
| `simd` | Platform Lab 2 baseline: SIMD dot product, one command per output | depth = lanes |
| `gemv` | current Lab 5 NPU: weights resident, one RUN per token, no overlap | rows = PE lanes |
| `ws` | weight-stationary systolic array (Gemmini WS / TPU) | rows = K, cols = N |
| `os` | output-stationary systolic array (Gemmini OS) | rows = M, cols = N |
| `is` | input-stationary systolic array | rows = K, cols = M |
| `gemmini` | WS or OS chosen per layer; scratchpad + accumulator; requant on the way out | rows x cols |
| `cube` | XJTU-Tripler HiPU MPU: rows x cols x depth MAC cube with an adder tree over depth, output-stationary (HiPU is 8x8x8 with DSPs on a 2x clock; here pack2 is same-clock packing because CPU and NPU share one clock) | M x N x K |

## Latency model, per layer

```
core  = max(compute, DRAM, PPU) + first tile load    (double-buffered)
total = core + commands + D-cache coherence + CPU requant (if no PPU) + CPU zero-point fix (BMM, if no hw zp)
```
- **DRAM traffic**: an operand is re-fetched once for each iteration of any loop that does not index it and sits outside its innermost indexing loop. The exception is when the operand's resident footprint fits on chip (inter-tile reuse).
  - The footprint at a loop is the operand data touched by every loop inside it: the full dimension for loops inside it, one tile for the rest.
  - If footprint × element bytes ≤ capacity, that loop costs no re-fetch. Capacity is buf / 2 with double buffering (the next footprint streams in alongside), and buf_c for the int32 accumulators.
  - Partial sums follow the same rule: if k is not innermost and the C footprint inside k does not fit buf_c, int32 partial sums spill to DRAM.
  - Full tiles and the remainder tile are judged separately, because a smaller remainder footprint can fit where a full one does not.
  - A footprint that does not fit is re-fetched whole. This is what LRU does on a cyclic pattern. A hand-planned partial keep could do better.
  - `gemv` and `simd` stream their operands, so the rule does not apply to them.
- **Burst efficiency**: each operand's contiguous run length sets its burst length. Spilled int32 partial sums count 4 B per element in their runs, and final outputs count c_out bytes. Each burst pays the AXI latency (`axi_latency_ns` at the current clock), shared by the bursts in flight.
- **Resources**: DSP = MACs / dsp_pack, plus 4 per PPU lane. BRAM36 is the larger of capacity / 4 KiB and read width / 8 B. LUT and FF use per-MAC estimates.
- **Outstanding bursts**: with n read bursts in flight (same ID, in order, no change to the AXI ports), one burst costs max(beats, (beats + latency) / n) cycles. The SmartConnect slave ports in MMIO.bd accept at most 2 reads in flight (`NUM_READ_OUTSTANDING = 2`), and the AXI slave settings may not change, so n is capped at 2 (`axi_max_outstanding`). DRAM latency is fixed in ns, so it costs more cycles at a higher clock.
- **Coherence** (`--coh`):
  - `range` (Lab 5): one D-cache operation per line of every range. Per line: 40 cycles if dirty, 16 if not in the cache.
  - `cache_walk`: one scan of the 256 D-cache entries per layer, then write back the dirty lines in the range. This needs a tag-walk mode in the D-cache coherence port, a CPU change that the rules allow.
  - The model assumes that up to one D-cache full of activations is dirty, because the CPU just wrote them.
- **Clock**: CPU and NPU run on one clock, PLATFORM_CLOCK_HZ = min(SoC Fmax, NPU Fmax), rounded down to 5 MHz. ms = cycles / clock.
- **NPU Fmax** (`fmax.py`): the longest of these paths, times a congestion factor:
  - MAC: DSP pipeline 4.5 ns; an unpipelined LUT multiplier is 14.65 ns, measured on Lab 5.
  - Broadcast fan-out.
  - Adder tree (cube).
  - Wide BRAM read.
  - pack2 split / sign fix: two int8 products share one DSP48E1 on the same clock, then go to fabric accumulators. CPU and NPU share one clock, so Tripler's 2x DSP clock is not modeled.

  Anchor: the model gives 68.3 MHz for Lab 5 GEMV; the post-route report gives 67.7 MHz.
- **SoC Fmax**: the worst CPU path in the 65 MHz domain has 0.612 ns slack, so the CPU Fmax is about 67.7 MHz. Today's worst path (0.396 ns) is the Lab 5 NPU itself. Once the NPU is replaced, the CPU is the limit.
- **Budget**: the device total minus what the rest of the SoC uses, taken from the 2026-12-07 post-route reports. That leaves LUT 21.9k, BRAM36 109, DSP 236.

## Calibration (marked `CAL` in `analytical/platform.py`)

The bench `Platform/sw/project/cal_bench.cc` runs in soc_sim (`hw/sim/soc_sim/main_cal.cc`) and on the board. The board runs it in the OP_PROFILE firmware before inference. `calibrate.py --sim <log> [--board <log>]` fits the parameters from the logs.

| parameter | source | value |
|---|---|---|
| `axi_latency_ns` | board DMA minus soc_sim. The model fits 6 sizes (64 B to 16 KiB) within 4% | 749 (49 cycles @ 65 MHz) |
| `axi_beat_cycles` | board, steady-state DMA | 1.044 (3.83 B/cycle) |
| `cmd_cycles` | board (soc_sim 5.5) | 6 |
| `coh_absent_cycles` | board, range op on a line not in the D-cache (soc_sim 8.5) | 16 |
| `coh_resident_cycles` | board = soc_sim, resident clean line | 4 |
| `coh_dirty_cycles` | board, dirty line including the write-back (soc_sim 14.8) | 40 |
| `cpu_requant_cycles` | board = soc_sim, TFLM `MultiplyByQuantizedMultiplier` + zp + clamp | 8 |
| `cpu_zp_cycles` | board, int8 row sum (soc_sim 6.7) | 8.7 |
| `coh_walk_cycles` | `cache_walk` mode, per D-cache entry: not built yet | 2, estimate |
| `T_*` in `fmax.py` | out-of-context synthesis of the NPU at 2 or 3 array sizes | estimates |

Board per-op profile: `make run APP_DEFINES="-DOP_PROFILE=1 -DOP_PROFILE_SAMPLE=0" 2>&1 | tee ../dse/out/uart_opprof.log`, then `python3 parse_op_profile.py out/uart_opprof.log`. Run `make sw_clean` afterwards. Make does not track flags, so a later plain build would otherwise keep the profiler objects. With OP_PROFILE off, `tflm_runner.o` produces the same machine code as before.

The absolute ms values depend on these numbers. The ranking of dataflows depends on them much less.

## Scope

The model covers GEMM time only. Layernorm (decomposed into MEAN, SUB, MUL, RSQRT, ...), softmax, transpose, add and the other non-GEMM ops stay on the CPU and are not modeled. Profile them on the board per op before deciding what to accelerate next.
