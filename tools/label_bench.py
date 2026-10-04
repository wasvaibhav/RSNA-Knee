"""Score every training-label source against the 58 gold studies, one protocol.

Gold comes straight from comp/train.csv (the 58 rows that carry labels).
For each source: macro AUC, 95% bootstrap CI over studies, and a paired
bootstrap delta vs the repo baseline (opus45) using identical resamples.

58 studies is a small ruler: a delta whose CI crosses 0 is "not measurable",
not "no effect". Sources whose gold rows were overwritten with the gold answers
are flagged LEAK and must not be used for selection.

  python tools/label_bench.py            # prints table, writes label_bench.csv
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = os.path.join(HERE, "ext_labels")
L = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA",
     "PF OA", "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]
N_BOOT, SEED = 2000, 0


def auc(y, s):
    p, n = (y == 1).sum(), (y == 0).sum()
    if p == 0 or n == 0:
        return np.nan
    r = pd.Series(s).rank().to_numpy()
    return (r[y == 1].sum() - p * (p + 1) / 2) / (p * n)


def macro(Y, S):
    return np.nanmean([auc(Y[:, j], S[:, j]) for j in range(len(L))])


def ext(*p):
    return pd.read_csv(os.path.join(EXT, *p))


def cols(df, fmt="{0}", uid="StudyInstanceUID"):
    out = df[[uid] + [fmt.format(c) for c in L]].copy()
    out.columns = ["uid"] + L
    out["uid"] = out["uid"].astype(str)
    return out.set_index("uid").astype(float)


def gpt_soft():
    d = ext("rsna-knee-llm-report-labels-sol56", "report_labels_gpt56sol.csv")
    s = cols(d)
    c = cols(d, "{0}__conf")
    # hard 0/1 + confidence in that call -> probability of present
    return pd.DataFrame(np.where(s.values == 1, c.values, 1 - c.values),
                        index=s.index, columns=L)


def sources():
    opus = pd.read_csv(os.path.join(HERE, "labels_ds", "labels_v1_opus45.csv"))
    rep = pd.read_csv(os.path.join(HERE, "labels_ds", "labels_v2_repaired.csv"))
    S = {
        "opus45_v1 (repo baseline)": cols(opus, uid="STUDY_UID"),
        "opus45_v2_repaired (repo)": cols(rep, uid="STUDY_UID"),
        "steven_v1_full": cols(ext("rsna-knee-llm-report-labels", "llm_labels_full.csv")),
        "steven_v2_synfill": cols(ext("rsna-knee-llm-report-labels", "llm_labels_v2.csv")),
        "steven_v4_blend": cols(ext("rsna-knee-llm-report-labels", "llm_labels_v4_blend.csv")),
        "pilkwang_v2": cols(ext("rsna-knee-llm-labels", "report_labels_v2.csv")),
        "gpt56sol_hard": cols(ext("rsna-knee-llm-report-labels-sol56", "labels_llm_gpt56sol.csv")),
        "gpt56sol_soft": gpt_soft(),
        "qwen_v2_conf": cols(ext("rsna-knee-abnormality-qwen3-8b-weak-labels",
                                 "weak_labels_v2_filled.csv"), "{0}__confidence"),
        "yunus_v5_4src": cols(ext("rsna-knee-llm-labels-4-source-merged", "report_labels_v5.csv")),
        "barun_pseudo": cols(ext("rsna-knee-stratified-folds-and-llm-soft-labels",
                                 "train_folds_with_pseudo.csv"), "pseudo_{0}"),
    }
    # Pre-registered blend: plain mean of the RAW independent LLM reads only.
    # Excluded on purpose: anything already derived/merged/tuned (steven v2/v4,
    # yunus v5, barun pseudo, opus repaired) so the blend is not chosen by gold.
    raw = ["opus45_v1 (repo baseline)", "steven_v1_full", "pilkwang_v2",
           "gpt56sol_soft", "qwen_v2_conf"]
    # union of studies; a study missing from one source averages the others
    idx = S[raw[0]].index
    for k in raw[1:]:
        idx = idx.union(S[k].index)
    stack = np.stack([S[k].reindex(idx).to_numpy() for k in raw])
    blend = pd.DataFrame(np.nanmean(stack, axis=0), index=idx, columns=L)
    S["BLEND5_mean"] = blend

    # Pre-registered silence rule (stevenleehans): where the report is silent on
    # Synovitis (opus state 'u'), use the Effusion value instead. Never touches a
    # stated cell.
    st = opus.set_index(opus["STUDY_UID"].astype(str))["Synovitis_state"].reindex(idx)
    syn = blend.copy()
    u = (st == "u").to_numpy()
    syn.loc[u, "Synovitis"] = blend.loc[u, "Effusion"].to_numpy()
    S["BLEND5_synfill"] = syn
    return S


def main():
    t = pd.read_csv(os.path.join(HERE, "comp", "train.csv"))
    g = t.dropna(subset=["ACL"]).copy()
    g["StudyInstanceUID"] = g["StudyInstanceUID"].astype(str)
    g = g.set_index("StudyInstanceUID")
    Y = g[L].to_numpy(float)
    assert len(g) == 58, len(g)

    rng = np.random.RandomState(SEED)
    boots = [rng.randint(0, len(g), len(g)) for _ in range(N_BOOT)]

    S = sources()
    base = S["opus45_v1 (repo baseline)"].reindex(g.index).to_numpy()
    base_b = np.array([macro(Y[b], base[b]) for b in boots])

    rows = []
    for name, df in S.items():
        X = df.reindex(g.index).to_numpy()
        ok = np.isfinite(X).all(axis=1)
        cover = int(ok.sum())
        # a source missing gold rows is scored on the rows it has, and its delta
        # is taken against the baseline on exactly those same rows
        Yk, Xk, Bk = Y[ok], X[ok], base[ok]
        bk = [rng.randint(0, cover, cover) for _ in range(N_BOOT)] if cover < len(g) else boots
        bb = base_b if cover == len(g) else np.array([macro(Yk[b], Bk[b]) for b in bk])
        m = macro(Yk, Xk)
        mb = np.array([macro(Yk[b], Xk[b]) for b in bk])
        d = mb - bb
        per = {c: auc(Yk[:, j], Xk[:, j]) for j, c in enumerate(L)}
        rows.append({
            "source": name, "gold_rows": cover, "macro": m,
            "ci_lo": np.percentile(mb, 2.5), "ci_hi": np.percentile(mb, 97.5),
            "delta_vs_base": m - macro(Yk, Bk),
            "delta_ci_lo": np.percentile(d, 2.5), "delta_ci_hi": np.percentile(d, 97.5),
            "flag": "LEAK" if m > 0.99 else "", **per})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(HERE, "label_bench.csv"), index=False)
    pd.set_option("display.width", 250)
    print(out[["source", "gold_rows", "macro", "ci_lo", "ci_hi", "delta_vs_base",
               "delta_ci_lo", "delta_ci_hi", "flag"]].round(4).to_string(index=False))
    print()
    print(out[["source"] + L].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
