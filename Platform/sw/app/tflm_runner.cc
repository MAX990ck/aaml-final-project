#include "tflm_runner.h"

#include <stdint.h>
#include <stdio.h>

#include "model_data.h"
#include "model_io.h"
#include "perf.h"
#include "platform_config.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "data_move_npu.h"
#include "tflm_ops.h"

// -DOP_PROFILE=1: per-op mcycle table after each Invoke (app/op_profiler.h).
// -DOP_PROFILE_SAMPLE=<i>: with OP_PROFILE, run only sample i.
// OP_PROFILE also runs the CAL micro-benchmarks first (project/cal_bench.h).
#if defined(OP_PROFILE)
#include "attn_fuse.h"   // attn_tail_prof_print
#include "cal_bench.h"
#include "op_profiler.h"
#endif

// -DPROJECT_DIAG=1: DIAG lines, outside the timed Invoke, that show the
// graph optimizations are active: plans found in Prepare, then the runs of
// each Invoke. Expected for this model: attn_const_plans=6,
// cls_rows_tensors=26, mask_const_plans=1, ksplit_plans=7; per sample
// attn_const_runs=6, mask_const_runs=1, ksplit_runs=7.
#if defined(PROJECT_DIAG) && PROJECT_DIAG
#include "attn_fuse.h"
#include "cls_rows.h"
#include "ffn_ksplit.h"
#include "mask_const.h"
#endif

// -DMEM_CHECK=1: checksums of the code and the model at a few points
// (MEMCHK lines), to compare with main.bin and find memory corruption.
#if defined(MEM_CHECK)
extern "C" char _stext, _etext;
namespace {
uint32_t mem_sum(const void* p, uint32_t bytes) {
  const uint32_t* w = static_cast<const uint32_t*>(p);
  uint32_t h = 0x811c9dc5u;
  for (uint32_t i = 0; i < bytes / 4; ++i) h = ((h << 5) | (h >> 27)) ^ w[i];
  return h;
}
void mem_check(const char* where) {
  const uint32_t text = mem_sum(&_stext, (uint32_t)(&_etext - &_stext));
  const uint32_t model = mem_sum(g_model, (uint32_t)g_model_len);
  printf("MEMCHK,%s,text=%08x,model=%08x\n", where, (unsigned)text, (unsigned)model);
}
}  // namespace
#define MEM_CHECK_AT(where) mem_check(where)
#else
#define MEM_CHECK_AT(where) ((void)0)
#endif

extern void reset_profile_state();
extern void print_profile_summary();

#ifndef TENSOR_ARENA_SIZE
#define TENSOR_ARENA_SIZE PLATFORM_DEFAULT_TENSOR_ARENA_SIZE
#endif

#ifndef MODEL_NAME
#define MODEL_NAME "unknown"
#endif

namespace {

alignas(16) uint8_t tensor_arena[TENSOR_ARENA_SIZE];

void print_duration(uint64_t cycles) {
  printf("Cycles: ");
  perf_print_cycles(cycles);
  putchar('\n');
  perf_print_time_ms(cycles);
}

}  // namespace

void tflm_run_inference(void) {
  reset_profile_state();
  MEM_CHECK_AT("start");
#if defined(OP_PROFILE) && !defined(OP_PROFILE_NO_CAL)
  cal_bench_run();   // -DOP_PROFILE_NO_CAL=1 skips it
  MEM_CHECK_AT("after_cal");
#endif

  printf("\n=== TFLM Functional Verification ===\n");
  printf("Model: %s (%d bytes)\n", MODEL_NAME, g_model_len);
  printf("Tensor arena: %u bytes\n", (unsigned)sizeof(tensor_arena));
  model_io_print_profile();

  const tflite::Model* model = tflite::GetModel(g_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    printf("Model schema mismatch: got %d, expected %d\n", model->version(),
           TFLITE_SCHEMA_VERSION);
    return;
  }

  ProjectOpResolver resolver;
  tflm_register_project_ops(&resolver);
  data_move_set_model(model);   // RESHAPE without a copy where the graph allows it

#if defined(OP_PROFILE)
  // Local, like the interpreter: the linker script does not KEEP .init_array,
  // so a global with a vtable might never be constructed.
  OpProfiler op_profiler;
  tflite::MicroInterpreter interpreter(model, resolver, tensor_arena,
                                       sizeof(tensor_arena), nullptr, &op_profiler);
#else
  tflite::MicroInterpreter interpreter(model, resolver, tensor_arena,
                                       sizeof(tensor_arena));
#endif
  MEM_CHECK_AT("before_alloc");
  const TfLiteStatus alloc_status = interpreter.AllocateTensors();
  MEM_CHECK_AT("after_alloc");
  if (alloc_status != kTfLiteOk) {
    printf("AllocateTensors failed.\n");
    return;
  }
#if defined(PROJECT_DIAG) && PROJECT_DIAG
  printf("DIAG,prepare,attn_const_plans=%d,cls_rows_tensors=%d,mask_const_plans=%d,ksplit_plans=%d\n",
         attn_const_plans(), cls_rows_tensors(), mask_const_plans(), ksplit_plans());
#endif

  TfLiteTensor* input_0 = interpreter.input(0);
  TfLiteTensor* input_1 = interpreter.input(1);
  TfLiteTensor* output = interpreter.output(0);

  if (input_0 == nullptr || input_1 == nullptr || output == nullptr) {
    printf("Model tensors are not available.\n");
    return;
  }

  const size_t sample_count = model_io_sample_count();
  uint64_t total_cycles = 0;

  for (size_t sample_index = 0; sample_index < sample_count; ++sample_index) {
#if defined(OP_PROFILE) && defined(OP_PROFILE_SAMPLE)
    if (sample_index != (size_t)(OP_PROFILE_SAMPLE)) continue;
#endif
    printf("\n========== Running Test Case %u ==========\n", (unsigned)sample_index);
    
    model_io_prepare_input(input_0, sample_index);
    model_io_prepare_input(input_1, sample_index);

    printf("Running inference...\n");
#if defined(OP_PROFILE)
    op_profiler.Reset();
#endif
#if defined(PROJECT_DIAG) && PROJECT_DIAG
    const int diag_attn0 = attn_const_count();
    const int diag_mask0 = mask_const_count();
    const int diag_ks0 = ksplit_runs();
#endif
    uint64_t start_cycles = perf_get_mcycle64();
    TfLiteStatus status = interpreter.Invoke();
    uint64_t cycles = perf_get_mcycle64() - start_cycles;
    
    total_cycles += cycles;

    if (status != kTfLiteOk) {
      printf("Invoke failed.\n");
      print_duration(cycles);
      return;
    }

    printf("Inference complete.\n");
    printf("Output type: %d\n", (int)output->type);
    printf("Output bytes: %u\n", (unsigned)output->bytes);
        
    model_io_verify_output(output, sample_index);
    print_duration(cycles);
#if defined(PROJECT_DIAG) && PROJECT_DIAG
    printf("DIAG,sample=%u,attn_const_runs=%d,mask_const_runs=%d,ksplit_runs=%d\n",
           (unsigned)sample_index, attn_const_count() - diag_attn0,
           mask_const_count() - diag_mask0, ksplit_runs() - diag_ks0);
#endif
#if defined(OP_PROFILE)
    op_profiler.Print(sample_index);
    attn_tail_prof_print((unsigned)sample_index);
#endif
  }

  print_profile_summary();
  if (sample_count > 1) {
    printf("\nTotal for %u samples:\n", (unsigned)sample_count);
    print_duration(total_cycles);
  }
}