#!/usr/bin/env python3
"""Join decode_bench.jsonl with the per-run tegrastats logs -> results/decode_scaling.json + a markdown table."""

import json
import sys
from pathlib import Path

from forksafe.tegrastats import summarize

raw = Path(sys.argv[1])
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("results/decode_scaling.json")
rows = []
for line in (raw / "decode_bench.jsonl").read_text().splitlines():
    r = json.loads(line)
    ts = summarize(raw / f"tegrastats_{r['mode']}_{r['streams']}.log")
    r["tegrastats"] = ts
    rows.append(r)
nvp = (raw / "nvpmodel.txt").read_text().strip() if (raw / "nvpmodel.txt").exists() else ""
out.write_text(json.dumps({"nvpmodel": nvp, "runs": rows}, indent=2))
print(f"nvpmodel: {nvp.splitlines()[0] if nvp else '?'}")
print(
    "| mode | N | aggregate FPS | min stream FPS | NVDEC % @ MHz | VIC % | CPU % | GR3D % | EMC % | VDD_IN W | RAM MB |"
)
print("|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    t = r["tegrastats"]
    print(
        f"| {r['mode']} | {r['streams']} | {r['aggregate_fps']:.1f} | {r['min_stream_fps']:.1f} | "
        f"{t.get('nvdec_pct', 0):.0f} @ {t.get('nvdec_mhz', 0):.0f} | {t.get('vic_pct', 0):.0f} | "
        f"{t.get('cpu_pct', 0):.1f} | {t.get('gr3d_pct', 0):.0f} | {t.get('emc_pct', 0):.0f} | "
        f"{t.get('vdd_in_mw', 0) / 1000:.2f} | {t.get('ram_mb_max', 0):.0f} |"
    )
