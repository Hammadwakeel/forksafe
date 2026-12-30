#!/usr/bin/env python3
"""Parse trtexec benchmark logs (<name>_b<B>.log) -> results/trt_latency.json and a markdown table."""

import json
import re
import sys
from pathlib import Path

raw = Path(sys.argv[1])
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("results/trt_latency.json")
STAT = (
    r"min = ([\d.]+) ms, max = ([\d.]+) ms, mean = ([\d.]+) ms, median = ([\d.]+) ms, "
    r"percentile\(90%\) = ([\d.]+) ms, percentile\(95%\) = ([\d.]+) ms, percentile\(99%\) = ([\d.]+) ms"
)
rows = []
for f in sorted(raw.glob("*_b*.log")):
    m = re.match(r"(.+)_b(\d+)\.log", f.name)
    txt = f.read_text(errors="replace")
    thr = re.search(r"Throughput: ([\d.]+) qps", txt)
    lat = re.search(r"\] Latency: " + STAT, txt)
    gpu = re.search(r"GPU Compute Time: " + STAT, txt)
    if not (m and thr and lat and gpu):
        continue
    b = int(m.group(2))
    rows.append(
        {
            "engine": m.group(1),
            "batch": b,
            "throughput_qps": float(thr.group(1)),
            "images_per_s": float(thr.group(1)) * b,
            "latency_ms": dict(zip(["min", "max", "mean", "p50", "p90", "p95", "p99"], map(float, lat.groups()))),
            "gpu_compute_ms": dict(zip(["min", "max", "mean", "p50", "p90", "p95", "p99"], map(float, gpu.groups()))),
        }
    )
rows.sort(key=lambda r: (r["engine"], r["batch"]))
out.write_text(json.dumps(rows, indent=2))
print("| engine | batch | latency p50 ms | latency p99 ms | GPU compute p50 ms | images/s |")
print("|---|---|---|---|---|---|")
for r in rows:
    print(
        f"| {r['engine']} | {r['batch']} | {r['latency_ms']['p50']:.2f} | {r['latency_ms']['p99']:.2f} | "
        f"{r['gpu_compute_ms']['p50']:.2f} | {r['images_per_s']:.1f} |"
    )
