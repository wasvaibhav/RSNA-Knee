import numpy as np
import pandas as pd

from rsna_knee.constants import LABELS, STUDY_ID
from rsna_knee.labels.public_tables import find_label_tables, fuse, label_columns, load_label_table


def test_column_matching_variants():
    cols = ["StudyInstanceUID", "acl_prob", "MCL", "medial_meniscus", "Lateral Meniscus", "medial_oa_p", "label_lateral_oa",
            "PF_OA", "effusion_score", "synovitis", "bakers_cyst", "Contusion", "fracture_prob", "Report"]
    m = label_columns(pd.DataFrame(columns=cols))
    assert sorted(m.values()) == sorted(LABELS)


def test_probability_and_tristate_tables(tmp_path):
    ids = ["a", "b", "c"]
    probs = pd.DataFrame({STUDY_ID: ids, **{l.lower().replace(" ", "_").replace("'", "") + "_prob": [0.9, 0.1, 0.5] for l in LABELS}})
    probs.to_csv(tmp_path / "p.csv", index=False)
    states = pd.DataFrame({"study_id": ids, **{l: ["present", "absent", "unstated"] for l in LABELS}})
    states.to_parquet(tmp_path / "s.parquet") if _has_parquet() else states.to_csv(tmp_path / "s.csv", index=False)
    t1 = load_label_table(tmp_path / "p.csv")
    assert t1.loc["a", "ACL"] == 0.9 and t1.loc["b", "Fracture"] == 0.1
    s_path = tmp_path / ("s.parquet" if _has_parquet() else "s.csv")
    t2 = load_label_table(s_path)
    assert t2.loc["a", "ACL"] > 0.9 and t2.loc["b", "ACL"] < 0.1 and 0 < t2.loc["c", "ACL"] < 0.2
    f = fuse([t1, t2])
    assert np.isclose(f.loc["a", "ACL"], (0.9 + t2.loc["a", "ACL"]) / 2)
    found = find_label_tables(tmp_path)
    assert {p.name for p in found} == {"p.csv", s_path.name}


def test_competition_train_csv_is_not_a_label_table(tmp_path):
    df = pd.DataFrame({STUDY_ID: ["a"], "Report": ["x"], **{l: [1.0] for l in LABELS}})
    df.to_csv(tmp_path / "train.csv", index=False)
    assert find_label_tables(tmp_path) == []


def _has_parquet() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False
