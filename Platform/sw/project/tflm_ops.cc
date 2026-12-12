#include "tflm_ops.h"

#include "data_move_npu.h"
#include "elementwise_lut.h"
#include "fc_npu.h"
#include "softmax_lut.h"

void tflm_register_project_ops(ProjectOpResolver* resolver) {
    resolver->AddAdd(Register_ADD_LUT());                         // Prepare-time tables
    resolver->AddBatchMatMul();
    resolver->AddCast();
    resolver->AddDequantize();
    resolver->AddFullyConnected(Register_FULLY_CONNECTED_NPU());   // NPU, bit-exact
    resolver->AddGather(Register_GATHER_NPU());                    // NPU row loads
    resolver->AddMean(Register_MEAN_FAST());                      // row sums
    resolver->AddMul(Register_MUL_LUT());
    resolver->AddQuantize();
    resolver->AddReshape(Register_RESHAPE_NPU());                  // NPU copy
    resolver->AddRsqrt();
    resolver->AddSoftmax(Register_SOFTMAX_LUT());   // bit-exact, Prepare-time exp tables
    resolver->AddSquaredDifference(Register_SQUARED_DIFFERENCE_LUT());
    resolver->AddStridedSlice();
    resolver->AddSub(Register_SUB_LUT());
    resolver->AddTanh();
    resolver->AddTranspose(Register_TRANSPOSE_NPU());              // NPU copy (0, 2, 1, 3)
    resolver->AddRelu();
}