// Compiled only with -DOP_PROFILE=1 (see op_profiler.h).
#if defined(OP_PROFILE)

#include "op_profiler.h"

#include <stdio.h>
#include <string.h>

#include "npu_final.h"
#include "perf.h"

static_assert(OP_PROFILE_NPU_PC == NPU_PC_COUNT, "NPU counter count");

uint32_t OpProfiler::BeginEvent(const char* tag) {
  if (count_ >= OP_PROFILE_MAX_EVENTS) {
    ++dropped_;
    return OP_PROFILE_MAX_EVENTS;
  }
  const uint32_t h = count_++;
  tags_[h] = tag;
  cycles_[h] = 0;
  for (uint32_t i = OP_PROFILE_NPU_PC; i-- > 0;) {   // counter 0 last
    pc_begin_[i] = npu::PerfRead(i);
  }
  start_[h] = perf_get_mcycle64();
  return h;
}

void OpProfiler::EndEvent(uint32_t event_handle) {
  const uint64_t now = perf_get_mcycle64();
  if (event_handle >= OP_PROFILE_MAX_EVENTS) return;
  cycles_[event_handle] = now - start_[event_handle];

  uint32_t d[OP_PROFILE_NPU_PC];
  for (uint32_t i = 0; i < OP_PROFILE_NPU_PC; ++i) {  // counter 0 first
    d[i] = npu::PerfRead(i) - pc_begin_[i];
  }
  if (cycles_[event_handle] >= OP_PROFILE_EV_MIN && ev_n_ < OP_PROFILE_EV) {
    ev_idx_[ev_n_] = event_handle;
    memcpy(pc_ev_[ev_n_++], d, sizeof(d));
  }
  const char* tag = tags_[event_handle];
  uint32_t t = 0;
  while (t < pc_tags_ && !(tag && pc_tag_[t] && strcmp(tag, pc_tag_[t]) == 0)) ++t;
  if (t == pc_tags_) {
    if (pc_tags_ == OP_PROFILE_MAX_TAGS) return;   // too many op names: not summed
    pc_tag_[t] = tag;
    memset(pc_sum_[t], 0, sizeof(pc_sum_[t]));
    ++pc_tags_;
  }
  for (uint32_t i = 0; i < OP_PROFILE_NPU_PC; ++i) pc_sum_[t][i] += d[i];
}

void OpProfiler::Reset() {
  count_ = 0;
  dropped_ = 0;
  pc_tags_ = 0;
  ev_n_ = 0;
}

uint64_t OpProfiler::TotalCycles() const {
  uint64_t t = 0;
  for (uint32_t i = 0; i < count_; ++i) {
    t += cycles_[i];
  }
  return t;
}

void OpProfiler::Print(size_t sample_index) const {
  const unsigned s = (unsigned)sample_index;
  printf("\n=== Op profile, sample %u: %u ops", s, (unsigned)count_);
  if (dropped_) {
    printf(" (%u events dropped, raise OP_PROFILE_MAX_EVENTS)", (unsigned)dropped_);
  }
  printf(" ===\n");
  for (uint32_t i = 0; i < count_; ++i) {
    printf("OPPROF,%u,%u,%s,", s, (unsigned)i, tags_[i] ? tags_[i] : "?");
    perf_print_cycles(cycles_[i]);
    putchar('\n');
  }

  // Per op name: tags are string literals from the op registrations, but
  // compare contents to be safe.
  bool done[OP_PROFILE_MAX_EVENTS] = {};
  for (uint32_t i = 0; i < count_; ++i) {
    if (done[i]) continue;
    uint32_t n = 0;
    uint64_t c = 0;
    for (uint32_t j = i; j < count_; ++j) {
      if (!done[j] && tags_[i] && tags_[j] && strcmp(tags_[i], tags_[j]) == 0) {
        done[j] = true;
        ++n;
        c += cycles_[j];
      }
    }
    printf("OPSUM,%u,%s,%u,", s, tags_[i] ? tags_[i] : "?", (unsigned)n);
    perf_print_cycles(c);
    putchar('\n');
  }
  printf("OPTOTAL,%u,", s);
  perf_print_cycles(TotalCycles());
  putchar('\n');

  printf("NPUHDR,cmds,jobs,job,hold,coh,rd,async,core,ew,ow,ovl,rout,rbeat,wout,wbeat,ar\n");
  uint32_t tot[OP_PROFILE_NPU_PC] = {};
  for (uint32_t t = 0; t < pc_tags_; ++t) {
    printf("NPUSUM,%u,%s", s, pc_tag_[t] ? pc_tag_[t] : "?");
    for (uint32_t i = 0; i < OP_PROFILE_NPU_PC; ++i) {
      printf(",%lu", (unsigned long)pc_sum_[t][i]);
      tot[i] += pc_sum_[t][i];
    }
    putchar('\n');
  }
  // the longer ops, one by one (those with NPU commands)
  for (uint32_t j = 0; j < ev_n_; ++j) {
    const uint32_t e = ev_idx_[j];
    if (pc_ev_[j][0] == 0) continue;
    printf("NPUOP,%u,%u,%s", s, (unsigned)e, tags_[e] ? tags_[e] : "?");
    for (uint32_t i = 0; i < OP_PROFILE_NPU_PC; ++i) printf(",%lu", (unsigned long)pc_ev_[j][i]);
    putchar('\n');
  }
  printf("NPUTOTAL,%u", s);
  for (uint32_t i = 0; i < OP_PROFILE_NPU_PC; ++i) printf(",%lu", (unsigned long)tot[i]);
  putchar('\n');
}

#endif  // OP_PROFILE
