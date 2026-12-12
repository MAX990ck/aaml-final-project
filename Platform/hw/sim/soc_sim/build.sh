#!/bin/bash
# Builds main_sim.cc (+ the given extra sources) into prog.hex for tb_soc.
set -e
cd "$(dirname "$0")"
SW=../../../sw
OUT=${OUT:-build}
mkdir -p $OUT
CC=riscv64-unknown-elf-gcc
CXX=riscv64-unknown-elf-g++
FLAGS="-march=rv32im -mabi=ilp32 -mcmodel=medany -O3 -g -ffunction-sections -fdata-sections -fno-builtin \
  -I$SW/app -I$SW/project $EXTRA_INC"
$CC $FLAGS -c $SW/runtime/crt0.s -o $OUT/crt0.o
$CC $FLAGS -std=c11 -c $SW/runtime/syscalls.c -o $OUT/syscalls.o
SRCS="${MAIN:-main_sim.cc} $EXTRA_SRCS"
OBJS=""
for s in $SRCS; do
  o=$OUT/$(basename ${s%.*}).o
  $CXX $FLAGS -std=c++11 -fno-rtti -fno-exceptions -fpermissive -c $s -o $o
  OBJS="$OBJS $o"
done
$CXX -march=rv32im -mabi=ilp32 -mcmodel=medany -T link_sim.ld -nostartfiles -Wl,--gc-sections -Wl,--no-relax \
  $OUT/crt0.o $OUT/syscalls.o $OBJS -lm -lstdc++ -lc -o $OUT/prog.elf
riscv64-unknown-elf-objcopy -O binary $OUT/prog.elf $OUT/prog.bin
python3 -c "
import sys,struct
b=open('$OUT/prog.bin','rb').read(); b+=b'\0'*((-len(b))%4)
open('$OUT/prog.hex','w').write('\n'.join('%08x'%w for w in struct.unpack('<%dI'%(len(b)//4),b))+'\n')"
riscv64-unknown-elf-size $OUT/prog.elf
