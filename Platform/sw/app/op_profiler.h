#ifndef PLATFORM_SW_APP_OP_PROFILER_H_
#define PLATFORM_SW_APP_OP_PROFILER_H_

// Per-op mcycle profiler for TFLM, enabled with -DOP_PROFILE=1.
//
// TFLM calls BeginEvent / EndEvent around every operator's Invoke (see
// micro_graph.cc), so event i of one Invoke() is operator i of subgraph 0.
// The results are printed after Invoke() returns, so printing is not timed.
//
// Each op also gets the change of the 16 NPU PERF counters (npu_final.h
// NPU_PC_*): read before mcycle at the start and after it at the end, so the
// reads are not in the op's cycles. Counter 0 is read last at the start and
// first at the end, so the reads are not in its count either.
//
// Output lines:
//   OPPROF,<sample>,<op index>,<op name>,<cycles>
//   OPSUM,<sample>,<op name>,<count>,<cycles>
//   NPUHDR,<counter names>
//   NPUSUM,<sample>,<op name>,<16 counter sums>   (per op name)
//   NPUTOTAL,<sample>,<16 counter sums>

#include <stddef.h>
#include <stdint.h>

#include "tensorflow/lite/micro/micro_profiler_interface.h"

#ifndef OP_PROFILE_MAX_EVENTS
#define OP_PROFILE_MAX_EVENTS 1024
#endif
#define OP_PROFILE_MAX_TAGS 32
#define OP_PROFILE_NPU_PC 16
#ifndef OP_PROFILE_EV
#define OP_PROFILE_EV 128        // NPUOP lines kept
#endif
#ifndef OP_PROFILE_EV_MIN
#define OP_PROFILE_EV_MIN 20000  // cycles of an op to get an NPUOP line
#endif

class OpProfiler : public tflite::MicroProfilerInterface {
 public:
  uint32_t BeginEvent(const char* tag) override;
  void EndEvent(uint32_t event_handle) override;

  void Reset();
  void Print(size_t sample_index) const;
  uint64_t TotalCycles() const;

 private:
  const char* tags_[OP_PROFILE_MAX_EVENTS];
  uint64_t start_[OP_PROFILE_MAX_EVENTS];
  uint64_t cycles_[OP_PROFILE_MAX_EVENTS];
  uint32_t count_ = 0;
  uint32_t dropped_ = 0;

  // NPU counters: the snapshot at BeginEvent, the sums per op name
  uint32_t pc_begin_[OP_PROFILE_NPU_PC];
  const char* pc_tag_[OP_PROFILE_MAX_TAGS];
  uint32_t pc_sum_[OP_PROFILE_MAX_TAGS][OP_PROFILE_NPU_PC];
  uint32_t pc_tags_ = 0;
  // per op of at least OP_PROFILE_EV_MIN cycles (the first OP_PROFILE_EV of
  // them): its counters, for the NPUOP lines
  uint32_t ev_idx_[OP_PROFILE_EV];
  uint32_t pc_ev_[OP_PROFILE_EV][OP_PROFILE_NPU_PC];
  uint32_t ev_n_ = 0;
};

#endif  // PLATFORM_SW_APP_OP_PROFILER_H_
