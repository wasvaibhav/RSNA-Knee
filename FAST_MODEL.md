# Fast feature-cache model (the "high model" plan)

> **TL;DR (Hinglish):** Encoder ko train karne ki jagah uske **features ek baar nikaal ke** unpe chhota
> attention "head" train karte hain. **Pehle run ka nateeja:** frozen RadImageNet + head (FX1) ne
> fine-tuned 5-model teacher (TA) jitna gold score diya, sirf **~12 min** mein (TA ~6 GPU-ghante leta hai).
> **DINOv2 is data pe kharab hai** (frozen aur fine-tuned dono), isliye plan se hata diya.
> Ab aage: (1) is tez loop pe **labels ke experiments**, (2) RadImageNet **288px** pe,
> (3) hamare fine-tuned ResNet50 ko feature extractor banana. Submission sirf aapki haan se.

Status (4 Oct 2026, ~16:30):
- **Steps 1–2 are done:** `train/fast_model.py`, pushed by `tools/push_fast_kernel.py` and run by `tools/run_fast.py`.
- **Step 3: 3 of 4 runs scored.** FX4 (DINOv2-B @280) is still running.

---

## 1. What we know now (all measured)

| Model | Result | Cost |
|---|---|---|
| 11 × fine-tuned ResNet50 ensemble (SUB-1) | **LB 0.926**, gold 0.9077 | ~14 GPU-h |
| Public fork stack (DINOv2 + RadImageNet heads + CoAtNet) | **LB 0.941** | — |
| Fine-tuned RadImageNet R50, single fold (M01) | gold 0.8947 | ~1.3 GPU-h |
| Fine-tuned RadImageNet R50, 5-fold teacher (TA) | gold 0.8938 | ~6 GPU-h |
| **Frozen RadImageNet R50 + head, 5 folds × 3 seeds (FX1)** | **gold 0.8910** (vs M01 −0.004, vs TA −0.003, both noise) | **~12 min** |
| Frozen DINOv2-B @224 + head (FX2) | gold 0.7861, **measurably worse** | ~30 min |
| Frozen DINOv2-S @224 + head (FX3) | gold 0.7973, **measurably worse** | ~10 min |
| Fine-tuned DINOv2-S (M08) | gold 0.7648, **measurably worse** | ~1.3 GPU-h |
| Fine-tuned ConvNeXt-T (M07), EfficientNet-B3 (M09) | **Killed** (host RAM); 20× slower | — |
| Pseudo-label students (S1, S2), BLEND5 (M02), 2.5D (M06) | all within noise of M01 | ~1.3 GPU-h each |
| *Exploratory, not pre-registered:* TAB + FX1 (15 members) | gold **0.9113** (vs M01 +0.017, CI −0.002…+0.038) | — |

Conclusions:
1. **Medical pretraining wins on knee MRI.** Natural-image DINOv2 is clearly worse here, both frozen and fine-tuned. **DINOv2 is dropped** (FX4 is still logged when it lands).
2. **The frozen RadImageNet head equals the fine-tuned teacher at ~1/30 of the cost.** This is the fast loop the plan was built for.
3. Frozen-head members still add to ensembles (the exploratory +0.003 on TAB). That is cheap diversity.

---

## 2. The idea (unchanged)

```
cache (4,407 studies × 6 slots × 16 slices, uint8)      <- 256 px and 320 px caches exist
        │  frozen encoder, inference only, once
        ▼
features  F[study, slot, slice, D]  (fp16; 2048-d for ResNet50 ≈ 1.7 GB)
        │  head trains in minutes
        ▼
head = slice attention → slot attention (+ slot embedding, presence mask) → 12 logits
```

### Encoders: done, dropped and next

| # | Encoder | Status |
|---|---|---|
| E1 | RadImageNet R50, frozen, 224 | ✅ **FX1 gold 0.8910**: the base of the fast loop |
| E2 | DINOv2-B/14, 224 / 280 | ❌ dropped (FX2 0.786); FX4 @280 pending, for the record only |
| E3 | DINOv2-S/14, 224 | ❌ dropped (FX3 0.797) |
| **E4** | **RadImageNet R50 @288** (320 cache → crop 288) | next: the resolution lever top teams report |
| **E5** | **Our fine-tuned TA fold models as frozen extractors** | next: knee-adapted features (see step 3b) |

**Measured cost:** FX1 extraction + 15 head runs ≈ 12 min in one session. DINOv2-B ≈ 30 min.

---

## 3. Implementation steps

Kaggle runs need the user's OK, per standing rule.

### Step 1: feature extraction ✅ done
- `train/fast_model.py` stage 1: one worker process per T4, fp16, no backward pass.
- It logs images/s and RSS. No run was killed.

### Step 2: head trainer ✅ done
- `train/fast_model.py` stage 2: 5 folds (the teachers' split, gold held out) × 3 seeds, 30 epochs, final epoch.
- **"Done when" met:** FX1 is within noise of M01.

### Step 3: encoder comparison 🟡 3 of 4 scored
- **Gate outcome, read strictly: NOT passed.** FX1 0.8910 < M01 0.8947.
  - The gap (−0.004, CI −0.035…+0.026) is noise.
  - The gate's purpose (the head is not the weak link) is met.
  - **Proposed: continue with E1 as the base. This needs the user's OK**, because it is a judgement call on a pre-set gate.

### Step 3b: new encoders (pre-register before running)
- **E4, RadImageNet @288.** `fast_model.py` with `IMG=288`, cache "320". One run, ~15 min.
- **E5, teacher features.** For fold k, extract with `ta{k}_fold{k}.pt` and train the head on the other folds only. Score on fold k and on gold.
  - **No leak:** ta_k never trained on fold k or on gold, so every OOF and gold prediction stays clean.
  - Cost: 5 extractions (~12 min each).
  - Needs a small change: build the encoder from a fine-tuned checkpoint (the `Net.enc` weights) and pick the extractor per fold.

### Step 4: labels on the fast loop (the main lever), not started
- **Code change first:** `fast_model.py` must **reuse the features** of an earlier run.
  - Attach that kernel's output (e.g. `rsna-knee-fx1`) as a source and skip extraction when `<prefix>_feats_s*.npy` is found under `/kaggle/input`.
  - Then each label run is head-only: **~5 min**.
- **Variants, still at most 2 per idea and pre-registered.** Use **5 seeds** to shrink noise.
  - BLEND5 vs opus45.
  - Round-2 pseudo labels, with TAB + FX heads as the teacher (silent cells only, as in pl_a).
  - Per-finding silence handling, learned on the **non-gold** corpus only.
- The label runs fit in the teammate's sessions as well as ours. The teammate's runs need View access to the `rsna-knee-fx1` output, or they re-extract (~12 min).

### Step 5: ensemble + submission notebook, not started
- Extend `submit/make_submission.py` with the path cache → frozen encoder → features → heads. Members are rank-averaged with the existing ResNet50 members.
- The **gold self-check stays mandatory** (max |diff| < 0.05).
- **Current best candidate (exploratory):** TAB + FX1, gold 0.9113.
- **Submission only with the user's explicit yes**, and only if it beats SUB-1's gold (0.9077).

### Step 6: 288 px → merged into step 3b (E4)
- The 320 px cache exists.
- For teammate runs, share the 4 `rsna-knee-cache320-shard-*` kernels with `busypersonn` (View).

---

## 4. Guardrails (unchanged)
1. Gold (58) never builds labels or picks settings. It only scores finished models.
2. One change per experiment, at most 2 variants per idea, and everything logged, including failures. Exploratory checks are labelled as such.
3. A gain counts only if it is measurable on gold **and** later confirmed on the LB. Each LB submission needs the user's OK.
4. Every Kaggle run is announced before it is pushed. Nothing runs unasked on either team account.

---

## 5. Fallbacks (unchanged, not needed yet)
- **Fix fine-tuning memory:** one GPU per job instead of DataParallel, gradient checkpointing, RSS logging. Then retry ConvNeXt-T.
- **Public-stack route:** fork the 0.941 notebook and blend in only measurably decorrelated members.
- **Better source labels:** an LLM re-extraction. It needs an API key and money: the user decides.

---

## 6. Budget (measured where possible; 2 accounts, ~60 GPU-h/week)

| Step | GPU time |
|---|---|
| E1 extraction + heads (FX1) | ~12 min ✅ |
| E4 RadImageNet @288 | ~15–20 min |
| E5 teacher features (5 extractions + heads) | ~1 h |
| Each label variant (head-only, 5 folds × 5 seeds) | ~5 min |
| Submission validation run | ~10 min (GPU) |
