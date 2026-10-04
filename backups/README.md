# Backups

Made on 4 Oct 2026 at the user's request ("ye 3 submission … backup?" → "haan sabhi kuch krdo").

## 1. Submissions (Kaggle keeps every submitted notebook version permanently)

| # | Kaggle submission ref | Submitted (IST) | Notebook (Kaggle) | Members | Gold (58) | Public LB |
|---|---|---|---|---|---|---|
| 0 | 56780890 | 3 Oct 00:52 | `vaibhavsinghkaira/knee-mri-twelve-findings-from-a-single-model` v4 (the user's own) | single model | — | **0.924** |
| SUB-1 | 56811417 | 4 Oct 07:22 | `vaibhavsinghkaira/rsna-knee-sub-tab` v2 | TA0–4, TB0–4, S1 (11) | 0.9077 | **0.926** |
| SUB-2 | 56822662 | 4 Oct 17:03 | `vaibhavsinghkaira/rsna-knee-sub-2` v1 | SUB-1 + FX1 heads (16) | 0.9119 | pending |

**Local copies of the exact notebooks**, pulled from Kaggle with their metadata:
- `notebooks/sub1_rsna-knee-sub-tab_v2/`: 11 members, GPU, offline, 11 kernel sources.
- `notebooks/sub2_rsna-knee-sub-2_v1/`: 11 members + `HEADS = {'fx1': 5 folds × 3 seeds}`, 12 kernel sources + `marwanmath/resnet-50-radimagenet-marwan`.
- `notebooks/sub0_user-single-model_v4/`: **not pulled.** The Kaggle API returned **403 Forbidden** for this browser-made notebook. Download it from the Kaggle website (open the notebook → File → Download) and drop it here.

Note: `submit/_push/` is scratch space that every build overwrites. The local `rsna-knee-sub-tab` copy there was overwritten by a later dry run. **The copies in this folder are the ones that were submitted.**

## 2. Checkpoints

The weights of every submitted member live in Kaggle kernel outputs (`rsna-knee-exp-*`, `rsna-knee-fx1`).
- **Second copy:** the private Kaggle dataset **`vaibhavsinghkaira/rsna-knee-ckpt-backup`**, made by `tools/backup_ckpts.py`. Its file list with sizes and SHA-256 is in `CKPT_MANIFEST.csv`.
- **Third copy:** `backups/ckpts/` on this laptop. It is not in git, because it is ~1.7 GB of binaries.

To re-run a submission from the backup dataset instead of the kernel outputs, attach `vaibhavsinghkaira/rsna-knee-ckpt-backup` as a dataset source. The notebook finds checkpoints by file name anywhere under `/kaggle/input`.

## 3. Code and results

Everything else is in git on branch `experiments-960`:
- code: `train/`, `tools/`, `submit/`;
- plans: `960.md`, `FAST_MODEL.md`;
- `EXPERIMENTS.md`;
- every run's gold/OOF predictions, `score.json` and Kaggle kernel log under `runs/`.

Not in git, on purpose:
- `comp/`: competition data. It is re-downloadable, and the competition rules do not allow redistributing it.
- `ext_labels/`: third-party public label sets, re-downloadable.
- Checkpoints (see §2).
