"""Fixed evaluation splits (design §2). Frame ranges are half-open [start, end)."""

from __future__ import annotations

from typing import Dict, Tuple

TRAIN: Tuple[int, int] = (0, 4500)
VAL: Tuple[int, int] = (4500, 5400)
TEST: Tuple[int, int] = (5400, 9000)
SPLITS: Dict[str, Tuple[int, int]] = {"train": TRAIN, "val": VAL, "test": TEST}

ALL_CAMERAS: Tuple[str, ...] = ("Camera",) + tuple(f"Camera_{i:02d}" for i in range(1, 13))
HOLDOUT_CAMERAS: Tuple[str, ...] = ("Camera_09", "Camera_10", "Camera_11", "Camera_12")
TRAIN_CAMERAS: Tuple[str, ...] = tuple(c for c in ALL_CAMERAS if c not in HOLDOUT_CAMERAS)


def split_of(frame: int) -> str:
    for name, (lo, hi) in SPLITS.items():
        if lo <= frame < hi:
            return name
    raise ValueError(f"frame {frame} outside all splits")
