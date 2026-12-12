#!/usr/bin/env python3
"""Expected MEMCHK checksums of a firmware build (tflm_runner.cc, -DMEM_CHECK=1).

Usage: python3 memcheck.py <build dir with main.elf / main.bin> [uart.log]
Prints the text / model checksums of main.bin; with a log, compares every
MEMCHK line of the board against them.
"""
import re
import subprocess
import sys
from pathlib import Path

BASE = 0x60000000


def sym(elf, name):
    out = subprocess.run(["riscv64-unknown-elf-nm", elf], capture_output=True, text=True).stdout
    for line in out.splitlines():
        p = line.split()
        if len(p) == 3 and p[2] == name:
            return int(p[0], 16)
    raise SystemExit(f"symbol {name} not found")


def mem_sum(data):
    h = 0x811C9DC5
    for i in range(0, len(data) // 4 * 4, 4):
        w = int.from_bytes(data[i:i + 4], "little")
        h = (((h << 5) | (h >> 27)) & 0xFFFFFFFF) ^ w
    return h


def main():
    d = Path(sys.argv[1])
    elf, binf = str(d / "main.elf"), (d / "main.bin").read_bytes()
    stext, etext = sym(elf, "_stext"), sym(elf, "_etext")
    gm, gl = sym(elf, "g_model"), sym(elf, "g_model_len")
    mlen = int.from_bytes(binf[gl - BASE:gl - BASE + 4], "little")
    text = mem_sum(binf[stext - BASE:etext - BASE])
    model = mem_sum(binf[gm - BASE:gm - BASE + mlen])
    print(f"expected: text={text:08x} model={model:08x}  (model {mlen} bytes at {gm:08x})")
    if len(sys.argv) > 2:
        for line in Path(sys.argv[2]).read_text(errors="replace").splitlines():
            m = re.search(r"MEMCHK,(\w+),text=([0-9a-f]+),model=([0-9a-f]+)", line)
            if m:
                t, md = int(m.group(2), 16), int(m.group(3), 16)
                print(f"{m.group(1):14s} text {'OK ' if t == text else 'BAD'}  model {'OK' if md == model else 'BAD'}")


if __name__ == "__main__":
    main()
