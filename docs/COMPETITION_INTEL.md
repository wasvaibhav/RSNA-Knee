# Competition intelligence (collected 2026-10-02)

Kaggle itself is not reachable from the development environment. Everything
here comes from web search and from competitors' public GitHub write-ups.
Treat each number as second-hand, with its source.

## Facts

| Item | Value |
|---|---|
| Task | 12 binary findings per knee MRI study (ACL, MCL, medial/lateral meniscus, medial/lateral/PF OA, effusion, synovitis, Baker's cyst, contusion, fracture) |
| Metric | Macro ROC-AUC over the 12 labels |
| Train | 4,407 studies, 24,371 series, ~820k DICOMs (~570 GB). **Only ~58 studies have labels**; all have multilingual free-text reports |
| Test | ~1,300 hidden studies, **no reports** at test time |
| Format | Code competition: notebook writes `submission.csv`, ≤ 9 h, Internet off |
| Deadline | Entry/team merge 2026-10-15, final 2026-10-22 23:59 UTC |
| Submissions | 5 per day (seen on the user's screen) |
| Prizes | $77k: 10 leaderboard + 3 efficiency prizes; winners must open-source (CC-BY-NC 4.0) |
| LLMs | Commercially hosted LLMs allowed for label extraction (host ruling 2026-08-08) |
| External MRI data | MRNet/OAI/fastMRI/SKM-TEA licence status unresolved: don't depend on them |
| Pretrained weights | Use permissively licensed weights (timm Apache-2.0, DINOv2 Apache-2.0) |

## Leaderboard state

| When | Score | Rank | Source |
|---|---|---|---|
| 2026-08-09 | 0.903 | 18 / 792 teams | HF blog "pipeline that placed 18th" (bishnoiyash) |
| ~late Sep | 0.935 | ~206 / 2406 | ShivenKhurana1/rsna-knee-abnormality |
| ~late Sep | 0.942 | 304 | Hisernberg/knee |
| current | **0.958 leader; places 2-13 at 0.954-0.956** | | NTejas-1/RSNA-Knee-Abnormality-Detection |
| public notebooks | 0.939-0.943 ("Speedy Raptors", "Bend the Knee to Speedy Raptors") | | several repos |

So a forked public notebook gives ~0.943, which is roughly rank 100-300.
Hisernberg's write-up: "Rank 1-3 (0.956+) is not reachable with public assets."

## What strong pipelines do

* **Labels:** LLM-extracted soft labels. Public tables exist:
  `pilkwang/rsna-knee-llm-labels` (Claude Opus 4.5, 3-state + probability),
  plus tables from flight0234, stevenleehans and yunusgmsoy. Teams fuse them.
  One team used local Qwen-35B via Ollama (18th place in August).
  gpt-5.4-mini labels scored 0.813 macro AUC against the gold studies.
* **Input:** 6 slots = 3 planes × fluid-sensitive or not; 8-16 slices per
  slot; 3-slice 2.5D windows.
* **Geometry:** canonical anatomical orientation; **all knees mirrored to
  left; horizontal flips forbidden**; fixed **140 mm physical FOV** crop;
  224-384 px.
* **Backbones:** DINOv2 (frozen or last 2 blocks tuned), CoAtNet-0/D4,
  MaxViT-T, ConvNeXt-T, EfficientNetV2-S, RadImageNet ResNet50.
* **Heads:** 12 learned finding queries, masked attention pooling over
  slices/slots; optional BiGRU within a series and a transformer across series.
* **Loss:** masked, confidence-weighted BCE on soft report labels plus gold labels.
* **Ensembling:** equal-weight or rank averaging across *decorrelated* model
  families. Tuned per-label blend weights did not help (−0.0008). Adding a
  duplicate family gave +0.000.
* **Validation:** OOF macro AUC against report labels on all ~4,400 studies
  (stable), plus the 58 gold studies (noisy). The public LB is noisy too:
  seed-only variants move it noticeably.
* **Compute:** strong teams train **off Kaggle** (e.g. "16 epochs in ~3 h on
  one 4090") or on pre-decoded corpora published as Kaggle datasets
  (`dreaddevelopment`). Reading raw DICOMs inside a Kaggle session is slow.
  T4 needs fp16 (bf16 is 3× slower).
