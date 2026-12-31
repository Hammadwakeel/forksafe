"""Summarise fine-tuned TRT evals (val + held-out cams) and trtexec throughput; apply the val-only choice rule."""

import json
import re
from pathlib import Path

RAW = Path("results/raw/detector/finetune")
CLASSES = ["Person", "Forklift", "Transporter", "NovaCarter"]
OPT_BATCH = 4  # trtexec benchmarks the engine at its opt shape (finetuned_pipeline.sh)
BUDGET_IMG_S = 65.0  # design §6: 13 cameras x 10 FPS on <= 2 nodes


def throughput(log: Path) -> dict:
    text = log.read_text(errors="ignore")
    qps = float(re.findall(r"Throughput: ([0-9.]+) qps", text)[-1])
    lat = re.findall(r"\] Latency: .*?median = ([0-9.]+) ms.*?percentile\(99%\) = ([0-9.]+) ms", text)[-1]
    return {
        "batch": OPT_BATCH,
        "img_per_s": round(qps * OPT_BATCH, 1),
        "latency_median_ms": float(lat[0]),
        "latency_p99_ms": float(lat[1]),
    }


rows = []
for m in ("n", "s"):
    for s in (640, 800, 960):
        row = {
            "model": f"D-FINE-{m.upper()}",
            "size": s,
            "trt": throughput(RAW / "trtexec" / f"ft_dfine_{m}_{s}_build.log"),
        }
        for split in ("val", "val_holdout"):
            pc = json.loads((RAW / f"dfine_{m}_ft_{s}_{split}.json").read_text())["per_class"]
            row[split] = {c: {k: pc[c][k] for k in ("AP", "AP50", "AP75", "num_gt")} for c in CLASSES}
            row[split]["mean_AP"] = sum(pc[c]["AP"] for c in CLASSES) / 4
            row[split]["mean_AP50"] = sum(pc[c]["AP50"] for c in CLASSES) / 4
        rows.append(row)

ok = [r for r in rows if r["trt"]["img_per_s"] >= BUDGET_IMG_S]
choice = max(ok, key=lambda r: r["val"]["mean_AP"])
single = max([r for r in rows if r["trt"]["img_per_s"] >= 130.0], key=lambda r: r["val"]["mean_AP"])
out = {
    "rule": "best val mean AP among engines with >= budget images/s (val only; held-out not used)",
    "budget_img_per_s_per_node": BUDGET_IMG_S,
    "rows": rows,
    "choice": {"model": choice["model"], "size": choice["size"]},
    "single_node_fallback_130_img_s": {"model": single["model"], "size": single["size"]},
}
Path("results/detector_finetune_trt.json").write_text(json.dumps(out, indent=1))
for r in rows:
    print(
        r["model"],
        r["size"],
        r["trt"]["img_per_s"],
        round(r["val"]["mean_AP"], 4),
        round(r["val_holdout"]["mean_AP"], 4),
    )
print("choice", out["choice"], "single-node", out["single_node_fallback_130_img_s"])
