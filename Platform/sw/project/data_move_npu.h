#ifndef PLATFORM_SW_PROJECT_DATA_MOVE_NPU_H_
#define PLATFORM_SW_PROJECT_DATA_MOVE_NPU_H_

#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/schema/schema_generated.h"

// RESHAPE (a copy when not in place) and TRANSPOSE perm (0, 2, 1, 3) of
// [1][A][B][D] int8 through the NPU's copy mode (data_move_npu.cc). Other
// cases, and any NPU error, run TFLM's kernels unchanged.
// RESHAPE without a copy: when it is safe, the output tensor is made to
// point at the input's bytes (see data_move_npu.cc). Needs the model: call
// data_move_set_model before AllocateTensors (else RESHAPE always copies).
TfLiteRegistration Register_RESHAPE_NPU();
void data_move_set_model(const tflite::Model* model);
// The model given to data_move_set_model (also used by layer_norm_npu.cc).
const tflite::Model* data_move_model(void);
// RESHAPE nodes seen so far that run without a copy (diagnostics).
int data_move_alias_count(void);
TfLiteRegistration Register_TRANSPOSE_NPU();
// GATHER (axis 0) of int8 rows: one LOAD_A per index, one COPY out.
TfLiteRegistration Register_GATHER_NPU();

#endif  // PLATFORM_SW_PROJECT_DATA_MOVE_NPU_H_
