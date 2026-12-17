#!/bin/bash
# Host build + run of elementwise_lut_test.cc against TFLM's own kernels.
#   ./elementwise_lut_host_build.sh <TFLM source tree> [work dir]
# The TFLM tree is the build's copy (Platform/build/sw/src, patches applied).
# The TFLM library is compiled once into <work dir>/libtflm_host.a.
set -e
B=$(realpath "$1")
W=$(realpath -m "${2:-/tmp/elementwise_lut_host}")
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$W/obj"
INC="-I$B -I$B/third_party/flatbuffers/include -I$B/third_party/gemmlowp -I$B/third_party/ruy -I$HERE -I$HERE/../app"
FLAGS="-O2 -std=c++17 -fno-rtti -fno-exceptions -fpermissive -w"
if [ ! -f "$W/libtflm_host.a" ]; then
  SRCS=$(find "$B/tensorflow" -name "*.cc" | grep -vE "_test.cc|_benchmark.cc|arc_mli|ethosu|/tools/|/examples/|cortex_m|xtensa|ceva|hexagon|riscv32_mcu|/testing/|python|/bluepill|/chre|/apollo|/stm32|/esp|/sparkfun|recording_|/kernels/cmsis")
  echo "compiling $(echo "$SRCS" | wc -l) TFLM sources for the host..."
  echo "$SRCS" | xargs -P "$(nproc)" -I{} sh -c 'o="'"$W"'/obj/$(echo {} | md5sum | cut -c1-16).o"; g++ '"$FLAGS $INC"' -c {} -o "$o"'
  ar rcs "$W/libtflm_host.a" "$W"/obj/*.o
fi
g++ $FLAGS -DELEMENTWISE_LUT_HOST_TEST $INC -I"$HERE" -I"$HERE/../app" \
  "$HERE/elementwise_lut_test.cc" "$HERE/elementwise_lut.cc" "$HERE/npu_final.cc" \
  "$HERE/layer_norm_npu.cc" "$HERE/data_move_npu.cc" "$HERE/fc_npu.cc" \
  "$HERE/graph_fuse.cc" "$HERE/cls_rows.cc" "$HERE/ffn_ksplit.cc" "$HERE/mask_const.cc" "$HERE/attn_fuse.cc" "$HERE/layout_fuse.cc" \
  "$HERE/softmax_lut.cc" \
  "$B/tensorflow/lite/micro/kernels/batch_matmul.cc" \
  "$B/tensorflow/lite/micro/kernels/elementwise.cc" \
  "$HERE/../app/perf.cc" "$HERE/../app/software_cfu.cc" "$W/libtflm_host.a" -lm -o "$W/elementwise_lut_test"
"$W/elementwise_lut_test"
