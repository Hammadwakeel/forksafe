"""Parse Jetson ``tegrastats`` logs (run as root to get the NVDEC / VIC / EMC fields)."""

from __future__ import annotations

import re
import statistics as st
from pathlib import Path
from typing import Dict, List, Optional

_RAM = re.compile(r"RAM (\d+)/(\d+)MB")
_CPU = re.compile(r"CPU \[([^\]]+)\]")
_ENG = re.compile(r"\b(EMC_FREQ|GR3D_FREQ|NVDEC\d?|NVJPG\d?|VIC|OFA)\s+(off|(\d+)%(?:@\[?(\d+)\]?)?)")
_PWR = re.compile(r"\b(VDD_[A-Z_]+) (\d+)mW/(\d+)mW")


def parse_line(line: str) -> Optional[Dict[str, float]]:
    m = _RAM.search(line)
    if not m:
        return None
    out: Dict[str, float] = {"ram_mb": float(m.group(1))}
    c = _CPU.search(line)
    if c:
        loads = [float(x.split("%")[0]) for x in c.group(1).split(",") if "%" in x]
        out["cpu_pct"] = st.mean(loads) if loads else 0.0
    for name, raw, pct, mhz in _ENG.findall(line):
        key = name.lower().replace("_freq", "")
        out[f"{key}_pct"] = 0.0 if raw == "off" else float(pct)
        if mhz:
            out[f"{key}_mhz"] = float(mhz)
    for name, inst, _avg in _PWR.findall(line):
        out[f"{name.lower()}_mw"] = float(inst)
    return out


def summarize(path: str | Path, trim: float = 1 / 6) -> Dict[str, float]:
    """Mean of every field over the log with the first/last ``trim`` fraction dropped; RAM also as max."""
    rows: List[Dict[str, float]] = []
    for line in Path(path).read_text(errors="replace").splitlines():
        r = parse_line(line)
        if r:
            rows.append(r)
    if not rows:
        return {"samples": 0}
    k = int(len(rows) * trim)
    core = rows[k : len(rows) - k] or rows
    keys = sorted({key for r in core for key in r})
    out: Dict[str, float] = {"samples": float(len(core))}
    for key in keys:
        vals = [r[key] for r in core if key in r]
        out[key] = st.mean(vals)
    out["ram_mb_max"] = max(r["ram_mb"] for r in rows)
    return out
