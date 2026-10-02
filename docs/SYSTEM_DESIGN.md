# System design

## The problem, reduced to its constraints

| Constraint | Consequence for the design |
|---|---|
| 4,407 training studies, but only **~58 have labels** | The main job is manufacturing labels. The LLM report reader is the first-class component, not a side script. |
| ~4,349 studies have **free-text reports in many languages** | The LLM reads the reports. It is multilingual out of the box, while regexes and keyword rules are not (they reach ~0.76 AUC). |
| **No reports at test time** | Reports are used only to train an image model. At test time the image model must work without them. |
| Metric = **macro AUC over 12 labels** | Every label counts equally. The weakest label (often PF OA, Fracture, Synovitis) is the cheapest to improve. Per-label weights and per-label attention exist for this. |
| Test set from **many sites/scanners**, prevalence may shift | CV is grouped by scanner fingerprint. Random folds overstate the score by ~0.05. |
| Kaggle notebook: **≤9 h, no internet**, T4/P100 | One series per plane, fixed tensor shapes, a deadline guard, and offline weights. |
| **Efficiency prize** rewards AUC per runtime | The same code gives a fast single-model entry (`--max-models 1 --no-tta`). |

## Pipeline

```
 train.csv reports ──► [1] LLM extraction ──► extractions.jsonl ──► [2] eval vs 58 gold
    (multilingual)       (Claude, Batches API)   (status+grade+quote)      │ calibrate mapping
                                                                           ▼
                                             [3] soft targets  ◄── label_mapping.csv
                                                   │  (+ gold overrides, + teacher blend in round 2)
 train_series/ DICOM ─► [4] series selection + scanner-grouped folds
                        [5] decode once -> uint8 volume cache
                                                   ▼
                        [6] train 2.5D multi-plane model (5 folds) ──► OOF preds ─┐
                                                   │                             │ round 2:
                                                   ▼                             │ teacher
 test_series/ DICOM ─► [7] predict.py (fold ensemble + flip TTA, deadline guard) │
                                                   ▼                             │
                                            submission.csv          ◄────────────┘
```

Each stage writes a file the next stage reads (`work/*.csv`, `work/*.jsonl`,
`work/volumes/*.npy`, `work/runs/<name>/`). So any stage can be re-run alone.
The expensive stages (LLM extraction, DICOM decode) run once and are cached.
Cheap stages (mapping, targets, folds) can be changed freely.

## Key decisions and why

**1. Extract rich, decide cheap.** The LLM records *certainty*
(definite/probable/possible/absent/not_mentioned), *grade* and a *verbatim
quote* for each finding. It does not output 0/1. Whether "trace effusion" or
"mucoid degeneration of the ACL" counts as positive is a labelling-convention
question, and the gold labels answer it. That decision sits in
`labels/targets.py` as a 12×6 probability table, calibrated with Beta
smoothing on the gold studies and scored out-of-fold. Changing it costs
seconds; re-running the LLM costs hours and money.

**2. Soft targets, not hard labels.** "Probable tear" becomes ~0.85, not 1. BCE
against a probability teaches the model the report's own uncertainty. Gold
labels override and get 3× sample weight.

**3. Scanner-grouped CV.** Fingerprint = Manufacturer + Model + Software +
Field strength + Coil. `StratifiedGroupKFold` keeps each scanner in one fold
and spreads the gold studies across folds. Epochs are selected on the large
report-labelled validation set. The ~12 gold studies per fold are reported
but never used for selection: too few, too noisy.

**4. One series per plane, 2.5D slices.** Fat-suppressed fluid-sensitive series
are preferred: effusion, contusion, tears, cysts and synovitis all show on
them. Each slice becomes a 3-channel image (itself and its neighbours), so an
ImageNet 2D backbone gets through-plane context at 2D cost.

**5. Label-wise attention over (plane, slice).** Each of the 12 labels has its
own softmax over all 3×K slice tokens. The medial meniscus lives at one end of
the sagittal stack, the MCL on coronal, PF OA on axial, and each label finds
its own evidence. A missing plane is masked out of the softmax, and the
attention maps show where the model looked.

**6. Canonical orientation, laterality and physical scale.** Every series is
put into one anatomical frame (fixed column/row/slice directions in DICOM
patient space), and right knees are mirrored into left knees. Medial is then
always on the same side and at the same end of the sagittal stack. Volumes
are cropped to a fixed 140 mm field of view, so anatomy has the same scale
across sites. Horizontal flips (augmentation and TTA) are disabled in this
mode, because a flipped canonical knee is a right knee again. Laterality
comes from DICOM tags, then the series description, then geometry (knee
centre x > 0 means the patient's left). `preprocess.py` prints which source
was used, so you can check that normalisation actually happened on the real
data. The older raw-orientation mode with anatomy-aware flips is still
available (`data.canonical: false`).

**7. The notebook never fails.** Every test study gets a row. Corrupt or
missing series are masked, not raised. A deadline stops inference early and
fills the remaining studies with 0.5. Column order comes from
`sample_submission.csv`.

**8. Noisy-student round.** OOF predictions from round 1 are blended into the
report-derived targets (`build_targets.py --teacher`, α≈0.3). Reports miss
findings, and the image model catches some. Gold labels are never blended.

## Where the score comes from (priority order)

1. **Label quality** (stage 1–2). Measure the cross-fitted AUC of targets vs.
   gold. Every point here caps the image model.
2. **Honest CV** (stage 4). Without it, every later decision is made on noise.
3. **Weakest labels.** Read `auc_gold_per_label`, up-weight or specialise.
4. **Backbone and resolution.** EfficientNetV2-S at 256 is the baseline. Try
   ConvNeXt-S/B and 384px when CV shows the gain.
5. **Ensembling.** 5 folds × 2–3 backbones, within the time budget.

## Inputs: 6 slots

Each study contributes up to 6 series: 3 planes × fluid-sensitive or not
(`data.slots: plane_fs`). A missing slot is masked out of the attention
softmax. See EXPERIMENTS.md for the change log and COMPETITION_INTEL.md for
the leaderboard context.

## Not verified yet

This code was developed without access to the real data: Kaggle is blocked
from the build environment. It is tested end-to-end on synthetic DICOMs (21
unit/integration tests), but check these against the real files first:

- Exact label column names in `train.csv` (`constants.LABELS`).
- `Report` column name and the gold-row convention (all 12 labels non-null).
- `sample_submission.csv` header (predict.py warns on a mismatch).
- Whether external datasets (MRNet, fastMRI, OAI) are allowed: the host has not ruled.
