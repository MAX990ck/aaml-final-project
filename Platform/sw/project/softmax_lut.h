#ifndef PLATFORM_SW_PROJECT_SOFTMAX_LUT_H_
#define PLATFORM_SW_PROJECT_SOFTMAX_LUT_H_

#include "tensorflow/lite/c/common.h"

// SOFTMAX with Prepare-time exp tables; int8 -> int8 bit-exact with the
// reference kernel, other types fall back to it (softmax_lut.cc).
TfLiteRegistration Register_SOFTMAX_LUT();

namespace softmax_lut {
struct Tables;
}
// The node's int8 tables when reg is this kernel's and it uses them (fused
// kernels running the softmax themselves, attn_fuse.cc), else false.
bool SoftmaxNodeTables(const TfLiteRegistration* reg, const TfLiteNode* node,
                       const softmax_lut::Tables** tables);

#endif  // PLATFORM_SW_PROJECT_SOFTMAX_LUT_H_
