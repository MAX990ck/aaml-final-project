#!/bin/bash
# Compiles tb_soc with the CPU and NPU RTL and runs build/prog.hex.
set -e
cd "$(dirname "$0")"
SRCS=../../srcs
OUT=${OUT:-build}
iverilog -g2012 -s tb_soc -I $SRCS/sources_1 -I $SRCS/sources_1/imports -o $OUT/tb_soc.vvp tb_soc.v \
  $SRCS/sources_1/riscv_defs.v $SRCS/sources_1/imports/*.v $SRCS/sources_1/imports/*.sv $SRCS/*.v 2>&1 \
  | grep -v "sorry\|timescale\|warning\|Pruning" || true
vvp -n $OUT/tb_soc.vvp +hex=$OUT/prog.hex "$@"
