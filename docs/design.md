# ForkSafe: research design

Multi-camera forklift–pedestrian safety analytics on NVIDIA Jetson Orin Nano.
Status: design, written before any result was measured. Results that differ from the targets
below are reported as measured, never tuned on the test segment.

## 1. Problem

A warehouse is watched by many fixed 1080p cameras. The system must (a) find every person,
forklift and mobile robot, (b) give each one a single identity and a position in metres on the
floor plan across all cameras, and (c) raise an alert when a person and a moving forklift are on
a collision course, early enough to act and without the false alarms that make operators mute
the system. It must run on edge hardware (Jetson Orin Nano 8 GB, 15 W class) with no cloud.

Generic pipelines (one detector per camera, per-camera tracker, pixel-space "danger zone"
polygons) fail here for three known reasons: occlusion by racks and forklifts splits tracks,
the same person is counted once per camera, and pixel-distance rules fire whenever a person
walks *behind* a forklift in the image. ForkSafe works in world coordinates instead.

## 2. Data

NVIDIA PhysicalAI-SmartSpaces, `MTMC_Tracking_2025/val/Warehouse_015` (CC BY 4.0):
13 calibrated cameras (intrinsics, extrinsics, image→ground homography), 1920×1080 at 30 FPS,
9,000 frames (5 min), classes Person, Forklift, Transporter, NovaCarter, with per-frame 3D
location, 3D box size and yaw, global object id and visible 2D box per camera
(~146k person instances in the first 2,000 frames alone).

**Splits (fixed now).**
- *Temporal*: frames 0–5399 (first 3 min) for detector fine-tuning (0–4499 train, 4500–5399 val);
  frames 5400–8999 (last 2 min) are the test segment, used once per reported configuration.
- *Camera hold-out* (generalisation check): Camera_09–Camera_12 are never seen in training;
  detection is also reported on them separately.
- *Cross-scene* (unseen scenes, test only): never used for training and never used to choose any
  threshold, prior or parameter; every configuration fixed on Warehouse_015 is run on them unchanged.
  - Primary: `MTMC_Tracking_2025/train/Warehouse_006` (10 cameras; Person, Forklift, NovaCarter,
    Transporter; same format, CC BY 4.0). It comes from the dataset's train split, but ForkSafe never trains
    on it. Detection, geometry, tracking and safety are reported on it as the "cross-scene" row.
  - Secondary, person-only: `MTMC_Tracking_2025/val/Warehouse_016` (12 cameras; Person, Transporter,
    FourierGR1T2 humanoid; no forklifts). Only a person detection / localisation / tracking check.
- **Limitation of the 2025 scenes (measured from the GT, not a design choice):** every forklift in
  Warehouse_015 (ids 182, 183) and the 2025 Warehouse_006 is parked for the whole recording (GT path length 0.0 m). With the §3.5 rule (forklift
  faster than 0.3 m/s) there are therefore **zero forklift conflict events** in both scenes, so no forklift
  event precision/recall/lead time can be measured on this data, and the thresholds are not loosened to
  create events. What these scenes do measure for safety: false alarms of each rule variant while persons
  walk near parked forklifts (49,258 person–forklift pair-frames within 3 m in the W015 train segment).
  The moving vehicles are the Transporter and NovaCarter robots (≤ ~0.5 m/s); conflicts with them under the
  same rule are reported as a separate, clearly labelled "moving-robot events" result, never as forklift
  events. Moving forklifts are covered by the 2026 safety scenes below.
- *Forklift safety scenes* (`MTMC_Tracking_2026`, same dataset family, CC BY 4.0, moving forklifts up to
  1.56 m/s; classes Person, Forklift, PalletTruck):
  - Development: `MTMC_Tracking_2026/val/Warehouse_020` (16 cameras, 60 persons, 9 forklifts): safety and
    tracking parameters (e.g. k-of-n hysteresis) are chosen here.
  - Test: `MTMC_Tracking_2026/train/Warehouse_006` (18 cameras, different layout, 52 persons, 8 forklifts;
    not the same scene as the 2025 Warehouse_006): never trained or tuned on, reported once.
  - GT forklift events under the unchanged §3.5 rule: 76 (020) and 46 (006). Many have a minimum
    clearance of 0 m (55 / 22): in the GT, persons and forklifts pass through each other (the simulator
    has no collision response); the occupant rule of §3.5 finds no drivers among them (counts unchanged).
  - In these files `cameraMatrix`/`homography` differ from K [R|t]; geometry uses K [R|t], which matched
    the GT 2D boxes better on the development scene.
- **All data is synthetic** (Omniverse-rendered digital humans and vehicles). Real-camera generalisation is
  not measured by any of these scenes.

## 3. Pipeline

```
13 × RTSP/MP4 ──NVDEC (nvv4l2decoder)──▶ batched TensorRT detector (FP16 / INT8)
      │                                         │ per-camera 2D boxes + appearance embedding
      │                                         ▼
      │                         ground-plane lifting (calibration): foot point → world (x, y)
      │                                         │
      │                         cross-camera association per frame (BEV)
      │                                         │ world-distance gate + ReID cosine + Hungarian
      ▼                                         ▼
 per-camera stream                   global BEV tracker (Kalman CV, two-stage association,
 shards over N Jetsons ──ZeroMQ──▶   class-aware motion, track rebirth from appearance bank)
                                                │
                                     safety reasoner (world metres, TTC, k-of-n hysteresis)
                                                │
                                     alerts + floor-plan dashboard + metrics
```

### 3.1 Detector
- Main: **D-FINE** (Apache-2.0; ICLR 2025, fine-grained distribution refinement DETR), S and N
  sizes, COCO-pretrained, fine-tuned on the 4 classes. Real-time DETRs need no NMS, which keeps
  the batched TensorRT path simple and latency stable in crowded frames.
- Alternative: RT-DETRv2 (Apache-2.0).
- Reference only: YOLO11 (AGPL-3.0, so not shipped in the MIT package), to place D-FINE on the
  familiar baseline.
- Input size chosen on the validation split from {640, 800, 960}; small far-away persons are the
  main failure mode at 1080p.

### 3.2 Edge optimisation
- Hardware decode with NVDEC through GStreamer; frames stay in NVMM until the detector copy.
- One TensorRT engine with dynamic batch = number of cameras on the node.
- Precision: FP16 baseline; INT8 post-training quantisation with entropy and percentile
  calibration on 512 training frames; **layer-wise sensitivity** (per-layer INT8 vs FP16 mAP
  drop) to keep the most sensitive layers in FP16 (mixed precision); QAT with NVIDIA ModelOpt
  if PTQ loses more than 1 mAP point.
- Frame-rate policy: detector at 10 FPS per camera with the tracker predicting in between; the
  rate needed for the safety metric is measured, not assumed.
- **Distributed inference**: cameras sharded over 1, 2 or 4 Orin Nano nodes, BEV fusion on one
  node over ZeroMQ. Reported: cameras per node at 10 FPS, end-to-end alert latency p50/p99,
  power from tegrastats, perf/W, and accuracy identical to the single-node run.
- Reference: DeepStream 7 (nvinfer + nvtracker) on the same engine and streams.

### 3.3 Ground-plane lifting
- Person: bottom-centre of the box through the ground homography (z = 0).
- Forklift/robot: bottom-centre corrected by the class height prior and camera pitch, since the
  visible box bottom of a large vehicle is not its centre.
- Multi-view refinement: when an object is seen by ≥ 2 cameras, its world position is the
  confidence-weighted least-squares intersection of the cameras' ground rays (outlier-robust,
  Huber loss). Error is reported in metres against the 3D ground truth.

### 3.4 Cross-camera association and global tracking
- Per frame, detections from all cameras are clustered into objects with a cost combining world
  distance (gated at a class-specific radius) and ReID cosine distance (OSNet-x0.25, MIT,
  fine-tuned on training-segment crops), solved with Hungarian matching against existing tracks.
- Global tracker in BEV: constant-velocity Kalman per object, ByteTrack-style two-stage matching
  (high- then low-confidence clusters), observation-centric re-update after occlusion (OC-SORT),
  appearance bank for re-identification after long gaps.
- Metrics: HOTA, DetA, AssA, IDF1 and ID switches (TrackEval, MIT), in BEV with a 1 m match
  threshold, and per-camera 2D HOTA for comparison with per-camera trackers.

### 3.5 Safety reasoner
- Events are defined from the ground truth, not from the system: a **conflict** is a person within
  `d_alert` = 3.0 m of a forklift that moves faster than 0.3 m/s *and* a constant-velocity
  time-to-collision below 2.0 s. Each contiguous conflict interval is one event.
  Exact geometry (fixed before results, `forksafe/safety.py`): distance from the person centre to the
  forklift footprint rectangle; causal 0.5 s velocities; TTC = first entry time into the footprint under
  constant velocities. On Warehouse_015/006 the rule yields no forklift events (forklifts parked; see §2), so
  §3.5 metrics there are limited to false alarms per camera-hour; moving-robot (Transporter, NovaCarter)
  events under the same rule are a separate result. Forklift event P/R/F1 and lead time are measured on the
  2026 scenes (development 2026_Warehouse_020, test 2026_Warehouse_006; §2).
- Occupant exclusion (fixed 2026-12-30, before any system result): a person who, in total for at least 3 s,
  is inside a forklift's footprint while it moves faster than 0.3 m/s with relative speed below 0.2 m/s
  (i.e. rides along) is that forklift's occupant; the pair is excluded and event counts before and after
  the exclusion are both reported.
- The system raises an alert from its own tracks with the same rule plus k-of-n hysteresis
  (k, n chosen on the validation segment) and velocity estimated over 0.5 s.
- System alert definition (fixed 2026-12-30, before any system safety result): the rule is evaluated on
  confirmed BEV tracks at the tracker rate (10 FPS): person tracks vs Forklift tracks; vehicle footprint =
  mean GT (sx, sy) of the class on the development scene, as (longer side along the heading, shorter side across); vehicle heading = direction of its 0.5 s causal
  velocity when faster than 0.3 m/s, otherwise the last such heading (0 before the first); velocities are
  0.5 s causal differences of track positions; the occupant rule is applied to track pairs as to GT pairs.
  A pair is *alerting* at step t when at least k of its last n steps are conflict steps; each maximal run of
  alerting steps is one alert.
- Event matching (fixed 2026-12-30, before any system safety result): at every evaluated frame, tracks are
  assigned to GT objects of the same class by Hungarian matching on floor distance with a 1 m gate (as in
  CLEAR). An alert matches a GT event when, at some alerting frame f in [start - 2 s, end + 1 s] of the GT
  event, its person and vehicle tracks are assigned to that event's person and vehicle. A GT event is
  detected if at least one alert matches it; an alert that matches no GT event is a false alarm. Lead time
  = closest-approach frame minus the first matching alerting frame, in seconds (negative = late); the
  fraction of events detected before their closest approach is reported with it. Recall = detected /
  GT events, precision = alerts matching a GT event / all alerts.
- Metrics: event-level precision, recall and F1, alert lead time (seconds before the closest
  approach), false alarms per camera-hour (false alarms / (cameras x recording hours)).
- Ablation: pixel-space zone rule (typical baseline) vs world-distance rule vs world + TTC vs
  world + TTC + hysteresis.

## 4. Experiments (each reported once on the test segment)

| ID | Question | Rows |
|---|---|---|
| E1 | Detector accuracy | YOLO11s (ref), RT-DETRv2-S, D-FINE-N, D-FINE-S; COCO zero-shot vs fine-tuned; per class; held-out cameras |
| E2 | Precision | FP32 (PC), FP16, INT8 entropy, INT8 percentile, mixed precision, QAT |
| E3 | Throughput | cameras 1→13 on one Orin Nano; FPS, p50/p99 latency, GPU/CPU/NVDEC load, power |
| E4 | Distribution | 1, 2, 4 nodes; cameras per node at 10 FPS; alert latency; perf/W |
| E5 | Localisation | world error (m) per class: homography vs height-corrected vs multi-view |
| E6 | Tracking | per-camera ByteTrack + naive merge vs BEV tracker; components removed one at a time (ReID, multi-view, OC re-update, two-stage) |
| E7 | Safety | forklift event P/R/F1 and lead time on 2026_Warehouse_006 (k, n chosen on 2026_Warehouse_020); false alarms/h near parked forklifts on Warehouse_015 and the 2025 Warehouse_006; moving-robot events as a separate row; rule ablation |
| E8 | Reference | DeepStream 7 on the same engine/streams |

## 5. Targets (set now, before measurement)

- Detector: person AP50 ≥ 0.90 and forklift AP50 ≥ 0.95 on the test segment.
- Tracking: BEV HOTA ≥ 70, ID switches lower than per-camera baseline by ≥ 50 %.
- Safety: event recall ≥ 0.95 at precision ≥ 0.90; median lead time ≥ 1.0 s.
- Edge: 13 cameras at 10 FPS on ≤ 2 Orin Nano nodes; alert latency p99 ≤ 300 ms.

## 6. Engineering

Typed Python package `forksafe` (calibration, lifting, association, tracker, safety, metrics,
pipeline), YAML configs, CLI, structured logging, pytest unit tests (geometry and rules are
tested against ground truth), ruff + pytest CI, pinned Jetson Dockerfile (JetPack 6.0, L4T R36.3,
TensorRT 8.6), MIT licence, README with measured tables and a demo video (floor-plan view next to
the camera grid). No weights, engines or dataset files in git.
