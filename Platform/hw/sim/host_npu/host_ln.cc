// Host BERT with the NPU functional model (npu_model.cc): the fused
// LayerNorm and the elementwise drivers, outputs for every public sample.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "data_move_npu.h"
#include "attn_fuse.h"
#include "ffn_ksplit.h"
#include "layout_fuse.h"
#include "npu_final.h"
#include "layer_norm_npu.h"
#include "model_data.h"
#include "model_io.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tflm_ops.h"
void npu_model_stats(long* cmds, long* toa);
alignas(16) static uint8_t arena[24 << 20];
unsigned npu_model_queued(void);
// LN schedule search (EXTRA=-DLN_KNOBS): a knob from the environment
int ln_knob(const char* name, int dflt) {
  const char* e = getenv(name);
  return e ? atoi(e) : dflt;
}

int main(int argc, char** argv) {
  const tflite::Model* model = tflite::GetModel(g_model);
  ProjectOpResolver resolver;
  tflm_register_project_ops(&resolver);
  if (!(argc > 1 && strcmp(argv[1], "nomodel") == 0)) data_move_set_model(model);
  tflite::MicroInterpreter it(model, resolver, arena, sizeof(arena));
  if (it.AllocateTensors() != kTfLiteOk) { printf("alloc failed\n"); return 1; }
  TfLiteTensor* in0 = it.input(0); TfLiteTensor* in1 = it.input(1); TfLiteTensor* out = it.output(0);
  size_t ns = model_io_sample_count();
  if (const char* e = getenv("HOST_SAMPLES")) ns = (size_t)atoi(e) < ns ? (size_t)atoi(e) : ns;   // the first n only
  for (size_t s = 0; s < ns; ++s) {
    model_io_prepare_input(in0, s);
    model_io_prepare_input(in1, s);
    if (it.Invoke() != kTfLiteOk) { printf("invoke failed\n"); return 1; }
    printf("sample %zu raw:", s);
    for (size_t k = 0; k < out->bytes; ++k) printf(" %02x", out->data.uint8[k]);
    printf("\n");
    model_io_verify_output(out, s);
  }
  long c, t; npu_model_stats(&c, &t);
  printf("LayerNorm row parameters on chip: %d, attention tails beside the FC: %d, A loads reused: %d, attention on chip: %d, B prefetched: %d, settings not sent: %u, queued: %u\n", layer_norm_onchip_count(), attn_tail_count(), npu::g_areuse, attn_onchip_count(), npu::g_bprefetch, (unsigned)npu::g_cfg_skips, npu_model_queued());
  printf("LayerNorm fused: %d, attention chains fused: %d, head transposes folded: %d, RESHAPE without copy: %d, NPU commands %ld, EW to A %ld\n",
         layer_norm_fused_count(), attn_fused_count(), layout_fused_count(), data_move_alias_count(), c, t);
  printf("FFN K split: %d pairs, %d runs\n", ksplit_plans(), ksplit_runs());
  return 0;
}
