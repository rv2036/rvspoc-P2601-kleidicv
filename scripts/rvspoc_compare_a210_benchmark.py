#!/usr/bin/env python3

# SPDX-FileCopyrightText: 2026 P2601 contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Compare one scalar/RVV KleidiCV benchmark pair without third-party deps."""

import re
import statistics
import sys


MEAN = re.compile(r"^\s*(.+?)_mean\s+([0-9.eE+-]+)\s+ns\s+([0-9.eE+-]+)\s+ns")


def parse(path):
    rows = {}
    with open(path, encoding="utf-8", errors="replace") as stream:
        for line in stream:
            match = MEAN.match(line)
            if match:
                rows[match.group(1).strip()] = float(match.group(2))
    return rows


def main():
    if len(sys.argv) != 3:
        raise SystemExit(f"usage: {sys.argv[0]} RVV_LOG SCALAR_LOG")

    rvv = parse(sys.argv[1])
    scalar = parse(sys.argv[2])
    common = sorted(set(rvv) & set(scalar))
    missing = sorted(set(scalar) - set(rvv))
    ratios = [(name, scalar[name] / rvv[name]) for name in common if rvv[name] > 0]
    slow = sorted((name, ratio) for name, ratio in ratios if ratio < 1.0 / 1.02)
    total_rvv = sum(rvv[name] for name, _ in ratios)
    total_scalar = sum(scalar[name] for name, _ in ratios)
    ordered = sorted(ratio for _, ratio in ratios)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        median = ordered[middle]
    else:
        median = (ordered[middle - 1] + ordered[middle]) / 2
    p95 = statistics.quantiles(ordered, n=100, method="inclusive")[94]
    ratio_stddev = statistics.pstdev(ordered)
    scalar_case_throughput = len(ratios) / (total_scalar / 1e9)
    rvv_case_throughput = len(ratios) / (total_rvv / 1e9)

    print(f"common={len(ratios)} missing_in_rvv={len(missing)}")
    print(
        f"total_scalar={total_scalar / 1e9:.2f}s "
        f"total_rvv={total_rvv / 1e9:.2f}s "
        f"aggregate={total_scalar / total_rvv:.3f}x"
    )
    print(f"median={median:.3f}x min={ordered[0]:.3f}x max={ordered[-1]:.3f}x")
    print(
        f"p95_speedup={p95:.3f}x ratio_stddev={ratio_stddev:.3f}x "
        f"effective_case_throughput_scalar={scalar_case_throughput:.3f}/s "
        f"rvv={rvv_case_throughput:.3f}/s"
    )
    print(f"slow>1.02x count={len(slow)}")
    for name, ratio in slow:
        print(f"  SLOW {ratio:.3f}x {name}")


if __name__ == "__main__":
    main()
