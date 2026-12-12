// Program for tb_soc: the CAL micro-benchmarks (sw/project/cal_bench.cc), then
// ends the simulation. The NPU AXI slave of tb_soc answers with no latency
// (random 25% stalls), so dma_read here is the NPU-side cost alone; the board
// run of the same code (OP_PROFILE build) adds the interconnect + MIG latency.
//
//   B=../../../build/sw/src
//   OUT=build_cal MAIN=main_cal.cc EXTRA_SRCS=../../../sw/project/cal_bench.cc \
//     EXTRA_INC="-I$B -I$B/third_party/gemmlowp -I$B/third_party/flatbuffers/include" ./build.sh
//   OUT=build_cal ./run.sh +max_cycles=20000000 | tee build_cal/cal_sim.log
#include <stdio.h>

#include "cal_bench.h"

int main() {
  printf("\n[sim] CAL bench\n");
  cal_bench_run();
  fflush(stdout);
  putchar(4);  // tb_soc ends on 0x04
  fflush(stdout);
  return 0;
}
