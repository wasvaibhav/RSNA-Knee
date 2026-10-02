# RSNA Knee Abnormality Detection

Pipeline for the [RSNA Knee Abnormality Detection](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection)
Kaggle competition: predict 12 abnormalities from multi-plane knee MRI, scored
by macro AUC.

The core difficulty: only ~58 of 4,407 training studies have labels, while the
rest have free-text multilingual reports that are **not** available at test
time. The pipeline turns reports into calibrated soft labels with an LLM, then
trains an image-only model on them.

- **[docs/SYSTEM_DESIGN.md](docs/SYSTEM_DESIGN.md)**: constraints → design decisions, and where the score comes from.
- **[docs/PROMPT_DESIGN.md](docs/PROMPT_DESIGN.md)**: how the report-extraction prompt is built and iterated.
- **[docs/COMPETITION_INTEL.md](docs/COMPETITION_INTEL.md)**: leaderboard state and what top teams do.
- **[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)**: what changed, how it was verified, expected impact.

## Layout

```
src/rsna_knee/
  labels/     prompts.py (the prompt), schema.py, extract.py (Claude API), targets.py (calibration)
  data/       dicom.py, series.py (series selection), cv.py (scanner-grouped folds), dataset.py (2.5D)
  models/     net.py: shared 2D backbone + label-wise attention over (plane, slice)
  engine.py   training loop, TTA inference with deadline
  losses.py, metrics.py, config.py, constants.py
scripts/      numbered pipeline steps (below)
configs/      default.yaml
tests/        synthetic-DICOM unit + end-to-end tests
```

## Run it

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...        # or `ant auth login`
D=/path/to/rsna-knee-abnormality-detection

# 1-2  Labels: iterate the prompt on gold studies, then run the bulk batch
python scripts/extract_labels.py --train-csv $D/train.csv --only-gold --mode sync
python scripts/eval_labels.py    --train-csv $D/train.csv
python scripts/extract_labels.py --train-csv $D/train.csv --mode batch
python scripts/extract_labels.py --train-csv $D/train.csv --mode sync    # retry failures
# 3    Soft targets (uses work/label_mapping.csv from step 2)
python scripts/build_targets.py  --train-csv $D/train.csv
# 4-5  Series selection, grouped folds, volume cache
python scripts/make_folds.py  paths.data_dir=$D
python scripts/preprocess.py  paths.data_dir=$D
# 6    Train (any config key can be overridden: key.sub=value)
python scripts/train.py --name effv2s paths.data_dir=$D
# 6b   Round 2: blend OOF predictions into the targets and retrain
python scripts/build_targets.py --train-csv $D/train.csv --teacher work/runs/effv2s/oof.csv
python scripts/train.py --name effv2s_r2 paths.data_dir=$D
# 7    Kaggle notebook (upload work/runs/<name>/fold*.pt as a dataset)
python scripts/predict.py --checkpoints /kaggle/input/<weights> --out submission.csv
```

On Kaggle: attach offline wheels for `timm`, `pylibjpeg`, `pylibjpeg-libjpeg`
and `pylibjpeg-openjpeg`. Internet is off.

## Train on Kaggle (one notebook)

Import **`kaggle/rsna_knee_train.ipynb`** into Kaggle. Add the competition data,
select GPU T4 x2, turn Internet on (for pretrained backbone weights), and
*Save & Run All*. **No API key is needed.** Recommended: also *Add Input* →
`pilkwang/rsna-knee-llm-labels` (free public LLM labels). It is detected automatically. Reports are labelled by a free,
offline multilingual rule-based reader (`labels/rules.py`). An optional
`ANTHROPIC_API_KEY` secret switches to Claude for more accurate labels. It runs report labelling → folds → preprocessing → 5-fold
training inside one session (it stops cleanly before the 12 h limit). The trained
`fold*.pt` files end up in its output. The bulk LLM pass is skipped if its
projected cost exceeds `MAX_BULK_COST_USD`.

## Submit

Upload **`kaggle/rsna_knee_submission.ipynb`** as a Kaggle notebook (File →
Import Notebook), add the competition data, turn Internet off, and submit.
It is self-contained (the package is embedded) and always writes a valid
`submission.csv`:

- **Weights attached** (a dataset with `fold*.pt` from `scripts/train.py`):
  runs the image model, auto-detected.
- **No weights**: fits a metadata fallback on the gold studies in seconds.
  It is valid but weak (expect roughly 0.6).

After changing any code, regenerate both notebooks with `python scripts/build_notebook.py`.
A test fails if the committed notebook is stale.

## Kaggle CLI (push, run, submit from your machine)

```bash
pip install kaggle            # plus ~/.kaggle/kaggle.json from Kaggle → Settings → Create New Token
python scripts/kaggle_cli.py train              # push + run training (GPU, Internet on), waits up to 12 h
python scripts/kaggle_cli.py submit -m "v1"     # push + run submission notebook, then:
# kaggle competitions submit -c rsna-knee-abnormality-detection -f submission.csv \
#     -k <user>/rsna-knee-submission -v <version> -m "v1"
```

Before the first `train`, open the notebook on kaggle.com → Add-ons → Secrets
and enable `ANTHROPIC_API_KEY` for it. The CLI cannot attach secrets.

## Tests

```bash
pytest -q
```

The tests build a small synthetic DICOM dataset and run selection, decoding,
training, OOF evaluation and the `predict.py` submission end to end on CPU.

## Status

The code is tested on synthetic data only: the real competition data was not
reachable while this was written. Before the first real run, check the column
names listed at the end of `docs/SYSTEM_DESIGN.md`.
