from pathlib import Path

import pytest

from rsna_knee.kaggle_paths import find_data_dir, find_weights_dir
from rsna_knee.labels.rules import extract_rules
from rsna_knee.labels.schema import validate_extraction


def statuses(report: str) -> dict[str, str]:
    out = validate_extraction(extract_rules(report))
    return {k: v["status"] for k, v in out["findings"].items()}


@pytest.mark.parametrize(
    "report, expected",
    [
        ("Complete tear of the ACL. MCL is intact. No fracture. Moderate joint effusion.",
         {"acl": "definite", "mcl": "absent", "fracture": "absent", "effusion": "definite"}),
        ("Innenmeniskushinterhornriss. Außenmeniskus unauffällig. Keine Bakerzyste.",
         {"medial_meniscus": "definite", "lateral_meniscus": "absent", "bakers_cyst": "absent"}),
        ("Rotura del ligamento cruzado anterior. No se observan fracturas.", {"acl": "definite", "fracture": "absent"}),
        # Portuguese "no" = "in the", not a negation
        ("Edema ósseo no côndilo femoral lateral, compatível com contusão.", {"contusion": "probable"}),
        ("Lesione del legamento crociato anteriore. Menisco laterale integro.", {"acl": "definite", "lateral_meniscus": "absent"}),
        ("Ruptuur van de voorste kruisband. Geen gewrichtsvocht.", {"acl": "definite", "effusion": "absent"}),
        ("No effusion and an ACL tear.", {"effusion": "absent", "acl": "definite"}),
        ("Possible tear of the lateral meniscus.", {"lateral_meniscus": "possible"}),
        ("Tricompartmental osteoarthritis.", {"medial_oa": "definite", "lateral_oa": "definite", "pf_oa": "definite"}),
        ("Subchondral marrow edema in the medial tibial plateau related to degenerative change.", {"contusion": "possible"}),
        ("", {"acl": "not_mentioned"}),
    ],
)
def test_rules(report, expected):
    got = statuses(report)
    for key, status in expected.items():
        assert got[key] == status, (key, got[key])


def test_trace_effusion_is_probable_trace():
    f = extract_rules("Minimal joint effusion.")["findings"]["effusion"]
    assert (f["status"], f["grade"]) == ("probable", "trace")


def _touch(p: Path) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("x")
    return p


@pytest.mark.parametrize("layout", ["rsna-knee-abnormality-detection", "competitions/rsna-knee-abnormality-detection"])
def test_find_data_dir_in_either_layout(tmp_path, layout):
    d = tmp_path / layout
    _touch(d / "sample_submission.csv")
    _touch(d / "test_series.csv")
    _touch(tmp_path / "other" / "sample_submission.csv")  # unrelated dataset without test_series.csv
    assert find_data_dir(None, root=tmp_path) == str(d)
    assert find_data_dir("/explicit", root=tmp_path) == "/explicit"


def test_find_data_dir_missing_gives_readable_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Add Input"):
        find_data_dir(None, root=tmp_path)


def test_find_weights_dir_skips_competition_data(tmp_path):
    data = tmp_path / "competitions" / "rsna"
    _touch(data / "train_series" / "s" / "fold9.pt")  # must be ignored
    w = _touch(tmp_path / "notebooks" / "me" / "rsna-knee-train" / "work" / "runs" / "kaggle_t4" / "fold0.pt").parent
    assert find_weights_dir(None, root=tmp_path, exclude=str(data)) == str(w)
    assert find_weights_dir(None, root=tmp_path / "nothing") is None
