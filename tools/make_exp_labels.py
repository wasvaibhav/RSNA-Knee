"""Write the label variants the training experiments use into exp_labels_ds/.

Each file keeps the trainer's schema: STUDY_UID, the 12 labels, IS_GOLD and the
GOLD_* columns (copied from the repo's opus45 file, verified equal to train.csv),
so the trainer can hold the gold studies out.

  python tools/make_exp_labels.py && kaggle datasets create -p exp_labels_ds
"""
import json
import os
import shutil
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from label_bench import HERE, L, sources  # noqa: E402

OUT = os.path.join(HERE, "exp_labels_ds")


def main():
    os.makedirs(OUT, exist_ok=True)
    opus = pd.read_csv(os.path.join(HERE, "labels_ds", "labels_v1_opus45.csv"))
    opus["STUDY_UID"] = opus["STUDY_UID"].astype(str)
    shutil.copy(os.path.join(HERE, "labels_ds", "labels_v1_opus45.csv"), OUT)
    meta = opus[["STUDY_UID", "IS_GOLD"] + [c for c in opus.columns if c.startswith("GOLD_")]]

    S = sources()
    for fname, key in [("blend5.csv", "BLEND5_mean")]:
        v = S[key].reindex(opus["STUDY_UID"])
        assert v.notna().all().all(), "{0} has missing studies".format(key)
        df = meta.copy()
        df[L] = v.to_numpy()
        df.to_csv(os.path.join(OUT, fname), index=False)
        print(fname, df.shape)

    with open(os.path.join(OUT, "dataset-metadata.json"), "w") as fh:
        json.dump({"title": "rsna-knee-exp-labels",
                   "id": "vaibhavsinghkaira/rsna-knee-exp-labels",
                   "licenses": [{"name": "other"}]}, fh, indent=2)


if __name__ == "__main__":
    main()
