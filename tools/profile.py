#!/usr/bin/env python3
"""Summarise a GGML_VK_PERF_LOGGER=1 dispatch log.

usage: profile.py <log> <block-index (-1 for last)> [rows]

Prints the total per block, the top operation families and the top individual
dispatches (calls, total microseconds).
"""
import re
import sys


def blocks(path):
    out, cur = [], None
    for line in open(path, errors="replace"):
        if line.startswith("Vulkan Timings"):
            cur = {}
            out.append(cur)
            continue
        if cur is None:
            continue
        m = re.match(r"\s*(.*?): (\d+) x ([\d.e+]+) us = ([\d.e+]+) us", line)
        if m:
            cur[m.group(1)] = (int(m.group(2)), float(m.group(4)))
        if line.startswith("Total time"):
            cur["_total"] = (1, float(re.search(r"([\d.e+]+) us", line).group(1)))
            cur = None
    return out


blocks_list = blocks(sys.argv[1])
index = int(sys.argv[2])
rows = int(sys.argv[3]) if len(sys.argv) > 3 else 60
print("blocks:", len(blocks_list), "totals ms:",
      [round(b.get("_total", (0, 0))[1] / 1000, 1) for b in blocks_list][:40])
block = blocks_list[index]
families = {}
for key, (calls, micros) in block.items():
    if key != "_total":
        family = key.split()[0]
        acc = families.setdefault(family, [0, 0])
        acc[0] += calls
        acc[1] += micros
print("--- families")
for key, (calls, micros) in sorted(families.items(), key=lambda z: -z[1][1])[:25]:
    print("%8.2f ms %5d calls  %s" % (micros / 1000, calls, key))
print("--- dispatches")
for key, (calls, micros) in sorted(
        ((k, v) for k, v in block.items() if k != "_total"),
        key=lambda z: -z[1][1])[:rows]:
    print("%8.2f ms %5d calls  %s" % (micros / 1000, calls, key[:150]))
