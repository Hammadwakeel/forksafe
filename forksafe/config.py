"""YAML configuration with dataset paths resolved relative to the repository (or FORKSAFE_DATASET)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "warehouse_015.yaml"


@dataclass
class Config:
    dataset_root: Path
    cache_dir: Path
    results_dir: Path
    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def calibration(self) -> Path:
        return self.dataset_root / "calibration.json"

    @property
    def ground_truth(self) -> Path:
        return self.dataset_root / "ground_truth.json"

    @property
    def gt_cache(self) -> Path:
        return self.cache_dir / f"{self.dataset_root.name.lower()}_gt.npz"

    def video(self, camera: str) -> Path:
        return self.dataset_root / "videos" / f"{camera}.mp4"


def _resolve(p: str) -> Path:
    path = Path(os.path.expandvars(os.path.expanduser(p)))
    return path if path.is_absolute() else REPO_ROOT / path


def load_config(path: Optional[str | Path] = None, dataset_root: Optional[str | Path] = None) -> Config:
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    ds = raw.get("dataset", {})
    root = dataset_root or os.environ.get("FORKSAFE_DATASET") or ds.get("root", "data/Warehouse_015")
    return Config(
        dataset_root=_resolve(str(root)),
        cache_dir=_resolve(raw.get("cache_dir", "data/cache")),
        results_dir=_resolve(raw.get("results_dir", "results")),
        raw=raw,
    )
