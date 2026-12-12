#!/usr/bin/env python3
"""Compare per-position distributions written by engine_eval.

usage: compare.py reference.bin other.bin [other.bin ...]

Each record is: int32 token id, float32 NLL, then 256 (int32 id, float32
log-probability) pairs. Prints mean NLL/perplexity, the NLL difference with its
standard error, top-1 agreement, KL divergence and the worst positions.
"""
import math
import struct
import sys

NTOP = 256
REC = 8 + 8 * NTOP
FMT = struct.Struct("<" + "if" * NTOP)


def read(path):
    data = open(path, "rb").read()
    assert len(data) % REC == 0, (path, len(data))
    out = []
    for off in range(0, len(data), REC):
        tok, nll = struct.unpack_from("<if", data, off)
        out.append((tok, nll, off))
    return data, out


data_a, a = read(sys.argv[1])
print(f"reference {sys.argv[1]}: {len(a)} positions, mean NLL "
      f"{sum(x[1] for x in a) / len(a):.5f}, perplexity "
      f"{math.exp(sum(x[1] for x in a) / len(a)):.4f}")
for path in sys.argv[2:]:
    data_b, b = read(path)
    n = min(len(a), len(b))
    top1 = 0
    kls, deltas = [], []
    non_finite = 0
    worst = []
    for k in range(n):
        tok_a, nll_a, off_a = a[k]
        tok_b, nll_b, off_b = b[k]
        assert tok_a == tok_b, (k, tok_a, tok_b)
        pa = FMT.unpack_from(data_a, off_a + 8)
        pb = FMT.unpack_from(data_b, off_b + 8)
        if not math.isfinite(nll_b):
            non_finite += 1
            continue
        if pa[0] == pb[0]:
            top1 += 1
        lookup = dict(zip(pb[0::2], pb[1::2]))
        floor = pb[-1]
        kl = 0.0
        for i in range(NTOP):
            lp = pa[2 * i + 1]
            if lp < -14:
                break
            kl += math.exp(lp) * (lp - lookup.get(pa[2 * i], floor))
        kls.append(kl)
        deltas.append(nll_b - nll_a)
        worst.append((kl, k))
    mean_delta = sum(deltas) / len(deltas)
    stderr = math.sqrt(sum((x - mean_delta) ** 2 for x in deltas) / len(deltas) / len(deltas))
    mean_b = sum(x[1] for x in b[:n]) / n
    sorted_kl = sorted(kls)
    worst.sort(reverse=True)
    print(f"{path}: {n} positions | NLL {mean_b:.5f} perplexity {math.exp(mean_b):.4f} "
          f"| NLL difference {mean_delta:+.5f} ± {stderr:.5f} "
          f"| top-1 same {100 * top1 / n:.2f}% "
          f"| KL mean {sum(kls) / len(kls):.2e} median {sorted_kl[len(kls) // 2]:.2e} "
          f"99% {sorted_kl[int(len(kls) * 0.99)]:.2e} max {sorted_kl[-1]:.2e} "
          f"| non-finite {non_finite}")
    print("     worst positions:", ", ".join(f"{k} ({kl:.3f})" for kl, k in worst[:6]))
