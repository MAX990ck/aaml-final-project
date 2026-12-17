#!/bin/sh
# Host BERT run with the NPU functional model (npu_model.cc): checks the
# elementwise drivers and the fused LayerNorm against TFLM on the host.
#   BUILD=<firmware build dir> HOSTLIB=<libtflm_host.a> ./build.sh && ./host_ln
# BUILD: a `make BUILD_DIR=...` firmware build (patched TFLM sources in
# $BUILD/src, model_data.c, generated headers). HOSTLIB: those TFLM sources
# compiled for the host (g++ -O2 -std=c++17, same includes) into one archive.
# Compare the "raw" lines with a -DNPU_OFF=1 host run (plain TFLM kernels).
set -e
P=$(cd "$(dirname "$0")/../../../sw" && pwd)
B=$BUILD/src
INC="-I$B -I$B/third_party/flatbuffers/include -I$B/third_party/gemmlowp -I$B/third_party/ruy -I$P/app -I$P/project -I$BUILD/generated"
FLAGS="-O2 -std=c++17 -fno-rtti -fno-exceptions -fpermissive -w -DNPU_HOST_MODEL=1 $EXTRA -DTFLM_MODEL_ENABLED=1 -DMODEL_NAME=\"bert_medium_int8.tflite\" -DTENSOR_ARENA_SIZE=8000000"
cd "$(dirname "$0")"
g++ $FLAGS $INC ${MAIN:-host_ln.cc} npu_model.cc stub.cc $P/project/tflm_ops.cc $P/project/data_move_npu.cc \
  $P/project/elementwise_lut.cc $P/project/layer_norm_npu.cc $P/project/graph_fuse.cc $P/project/cls_rows.cc $P/project/ffn_ksplit.cc $P/project/mask_const.cc $P/project/attn_fuse.cc $P/project/layout_fuse.cc $P/project/fc_npu.cc \
  $P/project/softmax_lut.cc $P/project/npu_final.cc $P/app/model_io.cc \
  $P/models/bert_stream_fe_profile.cc $P/app/perf.cc $B/tensorflow/lite/micro/kernels/elementwise.cc $B/tensorflow/lite/micro/kernels/batch_matmul.cc \
  -x c $BUILD/model_data.c -x none $HOSTLIB -lm -o ${OUT:-host_ln}
