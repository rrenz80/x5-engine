#!/usr/bin/env python3
"""Alternating-turn speed comparison.

usage: turns.py <bin-dir> <turns> <reps> "<llama-bench args>" \\
                "on:VAR=1[,VAR=1]" "off:[VAR=0]" [...]

Each entry is name:settings, where settings are ';'-separated VAR=value pairs
or '@dir' to use a different binary directory. Runs alternate direction every
turn (on, off, off, on, ...) and prints median and max per series, so iGPU
clock drift does not favor one side.
"""
import json
import os
import statistics as st
import subprocess
import sys

bin_dir, turns, reps = sys.argv[1], int(sys.argv[2]), sys.argv[3]
args = sys.argv[4].split()
entries = []
for spec in sys.argv[5:]:
    name, _, rest = spec.partition(":")
    env, where = {}, bin_dir
    for kv in [x for x in rest.split(";") if x]:
        if kv.startswith("@"):
            where = kv[1:]
        else:
            key, _, value = kv.partition("=")
            env[key] = value
    entries.append((name, env, where))

root = os.path.expanduser(os.environ.get("X5_ROOT", "~/opt/x5-engine"))
results = {name: {} for name, _, _ in entries}
for turn in range(turns):
    order = entries if turn % 2 == 0 else entries[::-1]
    for name, env, where in order:
        e = dict(os.environ, X5_MESA="1", **env)
        proc = subprocess.run(
            [root + "/tools/guard.sh", name, "timeout", "280",
             root + "/tools/bench.sh", where, *args, "-r", reps, "-o", "json"],
            capture_output=True, text=True, env=e)
        text = proc.stdout
        start, end = text.find("[\n"), text.rfind("]")
        if start < 0:
            print(name, "NO DATA:", text[-200:], proc.stderr[-200:])
            sys.exit(1)
        for row in json.loads(text[start:end + 1]):
            key = ("pp%d" % row["n_prompt"] if row["n_prompt"] else "tg%d" % row["n_gen"])
            if row.get("n_depth"):
                key += "@%d" % row["n_depth"]
            results[name].setdefault(key, []).extend(row["samples_ts"])
for name in results:
    print("%-22s" % name, "  ".join(
        "%s median %.1f max %.1f (n=%d)" % (k, st.median(v), max(v), len(v))
        for k, v in results[name].items()))
