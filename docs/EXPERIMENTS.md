# Experiment log

**No real-data scores exist yet.** The development environment cannot reach
Kaggle (network policy), has no GPU, and the data is 570 GB. Every entry
below was verified for correctness on synthetic DICOMs. Its effect on CV and
the leaderboard must be measured with the training notebook on Kaggle.
"Expected impact" is an estimate based on what competitors report (see
COMPETITION_INTEL.md), not a measurement.

| # | Change | Status | Evidence | Expected impact |
|---|---|---|---|---|
| 0 | Baseline: 3 slots (one per plane), raw image orientation, whole-FOV resize, horizontal-flip aug/TTA, rule or Claude labels, EffNetV2-B0 | runs end to end (synthetic) | 45 tests | rule labels: weak |
| 1 | **Public LLM label tables** (`labels/public_tables.py`, `build_targets.py --label-table`): auto-detected in the notebook, fused, preferred over rule labels | done | 4 tests, incl. end-to-end in the training notebook | **high**: LLM-quality labels at zero cost (competitors: label quality is the main lever) |
| 2 | **Canonical orientation + laterality normalisation** (all knees as left knees; fixed column/row/slice directions in patient space) | done | phantom test: 4 scan conventions × left/right knee × 3 planes give **bit-identical** arrays | **high** for medial/lateral labels (6 of 12 labels are side-specific) |
| 3 | **140 mm physical FOV crop** (uses PixelSpacing, centred on the knee) | done | unit test | medium: constant anatomical scale across 16 sites |
| 4 | **6 slots** (plane × fluid-sensitive/non-FS) | done | end-to-end test checks the 6-slot selection | medium: non-FS sequences show OA, cartilage and fracture lines better |
| 5 | Horizontal flip aug/TTA disabled when canonical | done | it would undo #2 | avoids a silent bug |
| 6 | **Selective slice decoding**: read headers, decode only the ~1.5×depth slices used | done | 36-slice 384² series: 36 → 24 pixel reads, **110 → 56 ms/series** | removes part of the Kaggle I/O bottleneck |
| 7 | Preprocessing time budget (≤45% of the session) | done | — | guarantees training time |

## Not done (and why)

* **Fork the 0.943 public notebook stack.** This is the highest-impact single
  action for a leaderboard number, but it must be done on kaggle.com (not
  reachable from here). Do it alongside this pipeline, then blend.
* **DINOv2 / CoAtNet backbones.** Supported via timm names in the config
  (`model.backbone=...`). Not benchmarked: no GPU or data here.
* **Rank-average ensembling across model families.** Only useful once there
  are two decorrelated trained families.
* **Pseudo-label round** (`build_targets.py --teacher`): already implemented;
  needs a first trained run.
