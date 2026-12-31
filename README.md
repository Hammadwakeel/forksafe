# ForkSafe

Multi-camera forklift–pedestrian safety analytics in world coordinates on NVIDIA Jetson Orin Nano.
Research design (written before any measurement): [docs/design.md](docs/design.md).

Status: **phase 1** (geometry, ground truth, metrics, detector data, Jetson environment, detector baseline).
All numbers below are measured with the commands shown; nothing is estimated.

## Data

NVIDIA PhysicalAI-SmartSpaces `MTMC_Tracking_2025/val/Warehouse_015`
(<https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces>, licence **CC BY 4.0**): 13 calibrated
1080p30 cameras, 9,000 frames, 3D/2D ground truth for Person, Forklift, Transporter, NovaCarter. The scene is
synthetic (Omniverse digital humans). The dataset is **not** in this repository; point `configs/warehouse_015.yaml`
`dataset.root` (or `FORKSAFE_DATASET`) at a local copy.

Scene facts that matter for the evaluation (from the GT, `forksafe gt-events`):
73 persons, 2 forklifts, 1 Transporter, 1 NovaCarter. **Both forklifts are parked for all 9,000 frames**
(speed 0.0 m/s), so the design §3.5 conflict rule (forklift faster than 0.3 m/s) yields **0 GT forklift
events** in every split, while persons are within 3 m of a parked forklift in 49,258 / 11,749 / 42,994
person–forklift pair-frames (train / val / test). The same holds for the cross-scene test
scene Warehouse_006 (all forklifts parked). **No forklift-conflict precision/recall is reported**, and the
thresholds are not loosened to create events. These scenes measure false alarms of proximity rules near
parked forklifts; event recall is measured on the 2026 scenes below, which have moving forklifts.
Moving-robot events (same rule, vehicle = Transporter or NovaCarter, ≤ 0.5 m/s) are kept as a separate,
clearly labelled result: 65 / 32 / 26 events in train / val / test (`results/gt_events_transporter-novacarter.json`).

Forklift safety scenes with **moving** forklifts (MTMC_Tracking_2026, CC BY 4.0): development
2026_Warehouse_020 (16 cameras; 76 GT forklift events under the unchanged rule) and test 2026_Warehouse_006
(18 cameras, different layout; 46 events, never trained or tuned on). The parked-forklift limitation above
applies to the 2025 scenes only. A pre-registered occupant (driver) exclusion rule finds no occupants in
either scene (counts unchanged). **All scenes are synthetic** (Omniverse); real-camera performance is not
measured here.

Cross-scene tests (test only, no training or tuning): Warehouse_006 (primary; 10 cameras, all 4 classes)
and Warehouse_016 (person-only check; 12 cameras, no forklifts).

Splits (fixed in the design): train frames 0–4499, val 4500–5399, test 5400–8999 (used once per reported
configuration; the CLI refuses `--split test` without `--allow-test`). Cameras Camera_09–12 are held out of
detector training.

## Geometry (validation segment, GT boxes as input)

`forksafe geometry --split val` (every 10th frame of 4500–5399; priors and fusion parameters fitted on
train frames only). GT 2D boxes are *visible-part* boxes, so occluded feet are included: this is the
localisation error of a perfect detector.

Projection check (GT 3D box projected into each camera vs GT 2D box; boxes not touching the border, h ≥ 40 px):
person head-top |Δv| p50 3.4 px, GT floor point vs box bottom-centre |Δu| 4.9 px / |Δv| 4.8 px (n = 24,789).

Floor error vs GT 3D centre, metres, p50 (p90):

| Class | single view, bottom-centre homography | single view, height prior + VP axis | multi-view fused (≥ 2 cams) |
|---|---|---|---|
| Person | 0.175 (2.974) | 0.178 (2.238) | **0.053 (0.133)** |
| Forklift | 0.795 (1.067) | 0.240 (0.625) | **0.134 (0.232)** |
| Transporter | 0.533 (0.690) | 0.125 (0.245) | **0.068 (0.122)** |
| NovaCarter | 0.552 (0.862) | 0.413 (0.734) | **0.127 (0.218)** |

Single-view person p90 is dominated by occluded feet (visible box bottom above the floor contact); the
Huber-robust multi-view fusion removes most of it. Raw numbers: `results/geometry_val.json`.

## Edge: hardware decode scaling (Jetson Orin Nano 8 GB, JetPack 6.0, `nvpmodel` 15 W, default DVFS)

`scripts/jetson/decode_bench.sh` (GStreamer `filesrc ! qtdemux ! h264parse ! nvv4l2decoder ! fakesink` per
stream in the ForkSafe container, frames counted by a pad probe over 30 s after 5 s warm-up; root `tegrastats`
every 0.5 s; streams are the dataset's 1080p30 H.264 High-profile cameras). Raw: `results/raw/decode_worker8/`,
summary: `results/decode_scaling.json`.

| streams | as fast as possible: total FPS (per stream) | paced at 30 FPS: total FPS | NVDEC load (paced) | CPU (paced) | VDD_IN (paced) |
|---|---|---|---|---|---|
| 1 | 260.2 (260.2) | 30.0 | 40 % @ 166 MHz | 1.1 % | 4.04 W |
| 4 | 259.7 (64.9) | 120.0 | 64 % @ 363 MHz | 4.4 % | 4.31 W |
| 8 | 259.8 (32.5) | 240.0 | 92 % @ 524 MHz | 3.3 % | 4.39 W |
| 9 | 259.8 (28.8) | 259.8 (28.9 per stream) | 99 % @ 524 MHz | 4.5 % | 4.43 W |
| 13 | 259.9 (20.0) | 259.9 (20.0 per stream) | 99 % @ 524 MHz | 4.7 % | 4.44 W |

NVDEC saturates at ~260 FPS of 1080p H.264 regardless of the number of streams: **one Orin Nano decodes
at most 8 cameras at the full 30 FPS** (13 cameras get 20 FPS each). Adding VIC scaling to 960×544 RGBA in
NVMM costs 57–59 % VIC and no decode throughput. With all 13 cameras, either two nodes are needed for full
frame rate or frames must be skipped before decode (the 10 FPS detector policy of design §3.2 still has to
decode every frame of an H.264 stream with long GOPs).

## Detector data (design §2 splits)

`forksafe prep-det` builds COCO-format sets from the GT visible 2D boxes (`results/det_data_summary.json`):
every 10th frame (3 Hz; consecutive 30 FPS frames are near-duplicates). Train: frames 0–4499 of the 9 training
cameras (4,050 images; 92,903 person, 3,600 forklift, 890 Transporter, 1,011 NovaCarter boxes). Val: frames
4500–5399, training cameras (810 images) and held-out Camera_09–12 (360 images). Test sets are built but not
evaluated. Boxes under 10 px high or 4 px wide are kept as `iscrowd` ignore regions (71 in train).
Caveats: the 3,600 training forklift boxes come from 2 parked forklifts (one appearance and pose per camera),
and the GT omits persons that are mostly outside the frame (e.g. a head at the bottom border), which costs
detectors some precision against this GT.

## Detector: D-FINE on the Orin Nano (TensorRT 8.6.2 FP16, 15 W, default DVFS)

COCO-pretrained D-FINE (Apache-2.0, commit c09540b; COCO-only checkpoints, not the Objects365 ones) exported by
`scripts/detector/export_dfine.py` (model + NMS-free deploy postprocessor, dynamic batch, plain resize to S×S)
and built with `trtexec --fp16` (dynamic batch 1–13, opt 8). Latency = `trtexec` end-to-end median incl. H2D/D2H
(`results/raw/detector/trt/`):

| model @ input | batch 1 | batch 4 | batch 8 | batch 13 | images/s at batch 13 |
|---|---|---|---|---|---|
| D-FINE-N @ 640 | 7.91 ms | 28.34 ms | 55.87 ms | 95.54 ms | 141 |
| D-FINE-N @ 800 | 10.26 ms | 39.99 ms | 79.66 ms | 134.70 ms | 100 |
| D-FINE-N @ 960 | 14.45 ms | 56.05 ms | 111.41 ms | 186.06 ms | 73 |
| D-FINE-S @ 640 | 14.55 ms | 57.30 ms | 113.80 ms | 190.13 ms | 69 |
| D-FINE-S @ 800 | 20.57 ms | 81.82 ms | 160.19 ms | 268.30 ms | 49 |
| D-FINE-S @ 960 | not measured | | | | |

Batching buys almost nothing on the Orin Nano (N @ 640: 132 images/s at batch 1, 150 at batch 8): the GPU is already
saturated at batch 1. Thirteen cameras at the design's 10 FPS need 130 images/s: only N @ 640 fits on one node
(with no headroom); S @ 640 needs two nodes. The S @ 960 engine build (dynamic batch 1–13) was stopped twice by the
host memory guard (MemAvailable < 700 MB; builder workspace 2048 MB and 1024 MB), so it has no numbers.
Full table incl. p99 and GPU compute time: `results/trt_latency.json`.

Zero-shot person AP (COCO class "person" only; pycocotools AP@[.5:.95] / AP50; val segment, every 10th frame):

| model @ input | training cameras (18,512 persons) | held-out cameras (11,903 persons) |
|---|---|---|
| D-FINE-N @ 640 | 0.486 / 0.777 | 0.407 / 0.685 |
| D-FINE-N @ 800 | 0.470 / 0.801 | 0.397 / 0.714 |
| D-FINE-N @ 960 | 0.370 / 0.735 | 0.312 / 0.666 |
| D-FINE-S @ 640 | 0.575 / 0.824 | 0.489 / 0.741 |
| D-FINE-S @ 800 | 0.588 / 0.841 | 0.513 / 0.777 |

Small persons (area < 32²) are essentially missed zero-shot (APs ≤ 0.025). A larger input raises AP50 up to 800
but N loses localisation quality (AP) at 800 and both N sizes lose at 960 (large persons fall outside the COCO
training scale). Raw: `results/zeroshot_person_val.json`, `results/raw/detector/zeroshot/`.

### Fine-tuning (4 classes)

D-FINE initialised from COCO (Person head rows copied from COCO "person", other classes fresh), trained on the
train segment of cameras 01–08 (`scripts/detector/train_dfine.sh`; batch 4, 36 epochs, LR scaled linearly from the
D-FINE COCO recipe, input 640), on the Orin Nano itself inside a 3.5 GB cgroup plus a host-memory watchdog.
Training time: S 10:03 h, N 9:54 h; both finished all 36 epochs.
Validation = val segment, training cameras (810 images). The model and the deployment input size are chosen on
val only: each fine-tuned model is exported at 640/800/960 and the best val AP within the latency budget is taken.
Budget: the design target is 13 cameras at 10 FPS on ≤ 2 nodes, i.e. ≥ 65 images/s per node.

TensorRT FP16 engines of the best checkpoint (`scripts/detector/finetuned_pipeline.sh`, pycocotools, per class;
images/s = `trtexec` throughput at batch 4 x 4; held-out = val segment of Camera_09–12, 360 images).
Mean of 4 classes, AP / AP50:

| model @ input | images/s | val AP / AP50 | held-out cams AP / AP50 |
|---|---|---|---|
| D-FINE-N @ 640 | 156.5 | 0.569 / 0.761 | 0.534 / 0.772 |
| D-FINE-N @ 800 | 109.8 | 0.564 / 0.744 | 0.567 / 0.826 |
| D-FINE-N @ 960 | 77.5 | 0.509 / 0.719 | 0.497 / 0.755 |
| **D-FINE-S @ 640** | 70.1 | **0.695** / 0.844 | 0.616 / 0.825 |
| D-FINE-S @ 800 | 50.6 | 0.693 / 0.831 | 0.657 / 0.867 |
| D-FINE-S @ 960 | 36.5 | 0.664 / 0.823 | 0.650 / 0.870 |

Per class AP (val | held-out cams):

| model @ input | Person | Forklift | Transporter | NovaCarter |
|---|---|---|---|---|
| D-FINE-N @ 640 | 0.701 \| 0.597 | 0.891 \| 0.661 | 0.438 \| 0.528 | 0.245 \| 0.348 |
| D-FINE-N @ 800 | 0.710 \| 0.621 | 0.882 \| 0.634 | 0.483 \| 0.592 | 0.180 \| 0.419 |
| D-FINE-N @ 960 | 0.580 \| 0.517 | 0.847 \| 0.531 | 0.423 \| 0.578 | 0.186 \| 0.362 |
| D-FINE-S @ 640 | 0.802 \| 0.733 | 0.934 \| 0.672 | 0.660 \| 0.645 | 0.384 \| 0.413 |
| D-FINE-S @ 800 | 0.812 \| 0.755 | 0.939 \| 0.696 | 0.678 \| 0.692 | 0.342 \| 0.485 |
| D-FINE-S @ 960 | 0.782 \| 0.726 | 0.910 \| 0.683 | 0.639 \| 0.716 | 0.324 \| 0.473 |

GT instances val / held-out: Person 18,512 / 11,903, Forklift 720 / 360, Transporter 283 / 160, NovaCarter 69 / 142.

**Choice (val only): D-FINE-S @ 640.** It has the best val AP of all six engines and meets the two-node budget,
with almost no headroom (70.1 vs 65 images/s; a 7-camera node needs 70). On a single node only N @ 640 reaches
130 images/s. The held-out cameras would favour 800 for both models (S @ 800: 0.657); that split was not used for
the choice. Small objects stay weak (val APs ≤ 0.25). Summary and rule: `results/detector_finetune_trt.json`
(`scripts/detector/summarise_finetune.py`); raw evals and build logs: `results/raw/detector/finetune/`.

**Read the forklift score with care:** train and val share the scene, the cameras, the people and the same two
*parked* forklifts, so a val forklift AP of 0.93 mostly shows that the model recognises two objects it has already
seen in the same place. On the held-out cameras it drops to 0.67; the other warehouse tests unseen scenes.

### Cross-scene test: 2025 Warehouse_006 (run once, after the choice was committed)

The chosen engine (D-FINE-S @ 640, TRT FP16, batch 4) on an unseen warehouse: every 30th frame of the whole
recording, all 10 cameras, 3000 images; protocol fixed in `scripts/detector/prep_crossscene.py` before the run.
Evaluated once; nothing was tuned on it.

| class | AP | AP50 | AP75 | GT boxes |
|---|---|---|---|---|
| Person | 0.607 | 0.779 | 0.650 | 64,476 |
| Forklift | 0.298 | 0.355 | 0.347 | 1,500 |
| Transporter | 0.428 | 0.588 | 0.477 | 525 |
| NovaCarter | 0.537 | 0.678 | 0.599 | 1,395 |
| mean | 0.467 | 0.600 | 0.518 | |

Person transfers reasonably (val 0.802, held-out cameras 0.733, new scene 0.607). Forklift collapses from 0.934 on
val to 0.298: the training scene shows two parked forklifts, which is not enough to learn the class. This is the
main detector risk for the safety system; the 5-class retrain on more scenes is meant to address it.
Raw: `results/raw/detector/finetune/dfine_s_ft_640_crossscene_w006.json`.

## BEV association and tracking (phase 2; GT 2D boxes as input = upper bound, not a system result)

`forksafe/association.py`: every camera's boxes are lifted to the floor with a covariance; per class, the
cameras' detections are matched one-to-one per camera to clusters (Hungarian, squared Mahalanobis distance of
the floor positions under the summed covariances, chi-square and Euclidean gates), reliable views first, then
disjoint clusters are merged; positions are the Huber-IRLS fusion of the members. Person views whose foot looks
occluded or cut off (box shorter than 0.9 x the height of a standing person at the lifted point, or bottom on the
image border; training analysis: `scripts/tracking/foot_check_train.py`) get their covariance inflated along the
camera ray and cannot start a track on their own. `forksafe/tracker.py`: constant-velocity Kalman filter per
object in BEV, ByteTrack two-stage matching, OC-SORT observation-centric recovery (OCR) and re-update (ORU),
class-aware gates. No ReID / appearance bank yet. Detector rate 10 FPS (every 3rd frame), all cameras.

Warehouse_015, val segment (frames 4500-5399), parameters tuned on the same segment by coordinate descent
(144 configurations, `scripts/tracking/tune_bev.py`, `results/tracking_tuning_gtbox_val.json`); BEV metrics with a
1 m threshold:

| class | HOTA | DetA | AssA | IDF1 | MOTA | ID switches | GT ids / track ids |
|---|---|---|---|---|---|---|---|
| all (class-agnostic) | 0.810 | 0.821 | 0.801 | 0.874 | 0.888 | 257 | 77 / 148 |
| Person | 0.808 | 0.821 | 0.795 | 0.868 | 0.883 | 255 | 73 / 143 |
| Forklift (parked) | 0.853 | 0.831 | 0.886 | 0.993 | 0.987 | 0 | 2 / 2 |
| Transporter | 0.918 | 0.918 | 0.918 | 0.993 | 0.987 | 0 | 1 / 1 |
| NovaCarter | 0.794 | 0.781 | 0.807 | 0.968 | 0.937 | 2 | 1 / 2 |

Default parameters gave HOTA 0.765 on the same data. The test segment has not been run.
Components removed one at a time (same data, `scripts/tracking/ablate_w015_val.py`):

| configuration | HOTA | AssA | IDF1 | ID switches |
|---|---|---|---|---|
| full | 0.810 | 0.801 | 0.874 | 257 |
| no OCR | 0.803 | 0.791 | 0.852 | 303 |
| no ORU | 0.796 | 0.772 | 0.850 | 256 |
| no OCR, no ORU | 0.797 | 0.776 | 0.846 | 283 |
| single stage (no ByteTrack second stage) | 0.767 | 0.755 | 0.798 | 399 |
| no cluster merge | 0.801 | 0.787 | 0.857 | 272 |
| no occluded-foot check | 0.686 | 0.691 | 0.722 | 432 |
| baseline: per-camera IoU tracking + naive merge (`forksafe/baseline.py`, grid-tuned on the same data) | 0.464 | 0.520 | 0.558 | 667 |

These are validation numbers on the tuning data (selection effects included); design E6 reports them once on
the test segment.

2026_Warehouse_020 (development scene; Person + Forklift; 16 cameras, whole recording at 10 FPS; parameters
from Warehouse_015 plus range filters and a triangulation rule chosen on the first third of this scene,
`results/tracking_tuning_gtbox_dev2026_radius0.json`, `results/tracking_dev2026_candidates.json`): HOTA 0.344
(Person 0.350, Forklift 0.305; Forklift DetA 0.238).
The 2026 cameras are low (2.0-5.8 m) and nearly horizontal: on this scene 58 % of person views and 77 % of
forklift views lift to more than 40 m from the camera, where the single-view floor error has a median of
6.3 m (persons) and 16.2 m (forklifts), against 0.16-0.36 m for persons within 40 m
(`scripts/tracking/range_analysis_2026.py`, every 30th frame, class priors re-fitted on the scene). Far views are therefore
kept only as bearing-dominant evidence (a cluster of far views counts as localised only when two of its
camera rays cross at >= 40 deg), and objects seen only from far are often not localised within 1 m.

## Safety events: system alerts vs GT events (2026_Warehouse_020, development scene)

Alert rule, footprint, k-of-n hysteresis and event matching are fixed in design §3.5 (written before any system
result). (k, n) chosen on this scene by maximum F1 (`scripts/tracking/safety_dev.py`):

| tracks from | GT events | alerts | recall | precision | F1 | lead time p50 / p10 | detected before closest approach | false alarms / camera-hour |
|---|---|---|---|---|---|---|---|---|
| GT 2D boxes -> pipeline (k=2, n=9) | 76 | 29 | 0.250 | 0.621 | 0.356 | 1.17 s / 0.67 s | 18 of 19 | 8.25 |
| GT trajectories at 10 FPS, oracle (k=2, n=7) | 76 | 48 | 0.974 | 1.000 | 0.987 | 1.80 s / 0.84 s | 71 of 74 | 0.00 |

The rule itself loses little at 10 FPS with a class footprint and velocity heading (oracle row). The pipeline
loses the events because the forklift is not localised: only 29 of the 76 events have the forklift tracked
within 1 m at any step of the event (24 with both objects). 2026_Warehouse_006 (test scene) has not been used.
Raw: `results/safety_dev_020_gtbox.json`, `results/safety_dev_020_oracle.json`.

Warehouse_015 val (30 s, 13 cameras, GT-box tracks, k = 2, n = 9 from 2026_Warehouse_020, no tuning;
`scripts/tracking/safety_w015_val.py`): the Forklift rule raises 0 alerts next to the parked forklifts (0 GT
events). The moving-robot rule (Transporter + NovaCarter as vehicles, a separate result): 32 GT events,
18 alerts, recall 0.812, precision 0.722, median lead time 1.93 s, 5 false alarms (46.2 per camera-hour over
0.11 camera-hours).

## Definitions fixed before measurement

* Lifting, fusion: `forksafe/lifting.py` (module docstring).
* Safety conflict and GT events (design §3.5): `forksafe/safety.py` (module docstring): distance is person
  centre to the vehicle footprint rectangle, velocities are causal 0.5 s differences, TTC is the exact
  constant-velocity entry time into the footprint, one event per maximal run of conflict frames per pair.
* BEV tracking metrics: `forksafe/metrics/bev.py`, similarity `max(0, 1 − d / 1 m)` for HOTA and
  d ≤ 1 m for IDF1/CLEAR; checked against TrackEval in `tests/test_metrics_bev.py`.

## Usage

```bash
python -m venv .venv && .venv/bin/pip install -e ".[test,vision,eval]"
forksafe gt-index                       # stream ground_truth.json (305 MB) once into data/cache/*.npz
forksafe geometry --split val           # projection / lifting / multi-view errors -> results/
forksafe gt-events                      # design §3.5 GT conflict events -> results/
forksafe prep-det --workers 2           # COCO detector data + frames -> data/det/
python scripts/tracking/tune_bev.py     # BEV association + tracker tuning on W015 val (GT boxes), 2 processes
python scripts/tracking/ablate_w015_val.py
python scripts/tracking/safety_dev.py --base results/tracking_dev2026_candidates.json   # 2026 dev scene only
pytest -q && ruff check . && ruff format --check .
```

## Licence

MIT (code). Dataset: CC BY 4.0, NVIDIA PhysicalAI-SmartSpaces (not redistributed here).
