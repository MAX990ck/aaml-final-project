#ifndef PLATFORM_SW_PROJECT_CAL_BENCH_H_
#define PLATFORM_SW_PROJECT_CAL_BENCH_H_

// Micro-benchmarks for the CAL parameters of dse/analytical/platform.py.
// Runs the same code in soc_sim (hw/sim/soc_sim/main_cal.cc) and on the board
// (OP_PROFILE build, before inference); dse/calibrate.py fits the parameters
// from the two logs. Output lines:
//   CAL,<test>,<size>,<cycles>
// Uses the final project NPU commands (npu_final.h).
void cal_bench_run(void);

#endif  // PLATFORM_SW_PROJECT_CAL_BENCH_H_
