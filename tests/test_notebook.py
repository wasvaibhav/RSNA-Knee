"""Execute the committed Kaggle notebook against the synthetic dataset."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

import build_notebook
from rsna_knee.constants import LABELS, STUDY_ID

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "kaggle" / build_notebook.SUBMISSION_NB
TRAIN_NB = ROOT / "kaggle" / build_notebook.TRAIN_NB
TINY = (
    "model.backbone=resnet18 model.pretrained=false data.slices_per_plane=4 data.cache_depth=6 "
    "data.image_size=32 train.epochs=1 train.batch_size=2 train.grad_accum=1 train.num_workers=0 train.n_splits=2"
)


def run_notebook(nb_path: Path, cwd: Path, env: dict[str, str]) -> None:
    """Minimal runner: %%writefile cells write files, other code cells are exec'd in one namespace.

    Runs in a subprocess so the notebook's own sys.path/imports stay isolated.
    """
    driver = f"""
import json, os, sys
os.chdir({str(cwd)!r})
nb = json.load(open({str(nb_path)!r}))
ns = {{"__name__": "__main__"}}
for cell in nb["cells"]:
    if cell["cell_type"] != "code":
        continue
    src = "".join(cell["source"])
    if src.startswith("%%writefile "):
        first, _, body = src.partition("\\n")
        path = first.split(maxsplit=1)[1]
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "w").write(body)
    else:
        exec(compile(src, "<cell>", "exec"), ns)
"""
    subprocess.run([sys.executable, "-c", driver], check=True, env={**os.environ, **env})


def test_committed_notebooks_are_up_to_date():
    for name in build_notebook.NOTEBOOKS:
        assert (ROOT / "kaggle" / name).read_text() == build_notebook.render(name), "run: python scripts/build_notebook.py"


def test_notebook_writes_valid_submission_without_weights(fake_data, tmp_path):
    run_notebook(NB, tmp_path, {"RSNA_DATA_DIR": str(fake_data)})
    sub = pd.read_csv(tmp_path / "submission.csv", dtype={STUDY_ID: str})
    sample = pd.read_csv(fake_data / "sample_submission.csv", dtype={STUDY_ID: str})
    assert list(sub.columns) == list(sample.columns)
    assert sub[STUDY_ID].tolist() == sample[STUDY_ID].tolist()
    vals = sub[LABELS]
    assert vals.notna().all().all() and ((vals >= 0) & (vals <= 1)).all().all()
    # the fallback model should not be a constant 0.5 everywhere
    assert (vals != 0.5).any().any()


def test_notebook_has_no_api_dependency():
    nb = json.loads(NB.read_text())
    code = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "import anthropic" not in code


def test_train_notebook_then_submission_with_its_weights(fake_data, tmp_path):
    work = tmp_path / "work"
    env = {
        "RSNA_DATA_DIR": str(fake_data), "RSNA_WORK_DIR": str(work), "RSNA_CACHE_DIR": str(tmp_path / "vol"),
        "RSNA_FOLDS": "0,1", "RSNA_OVERRIDES": TINY, "ANTHROPIC_API_KEY": "",
    }
    # A public label table in a competitor's format (probability columns with a suffix).
    train = pd.read_csv(fake_data / "train.csv", dtype={STUDY_ID: str})
    table = pd.DataFrame({STUDY_ID: train[STUDY_ID], **{f"{l}_prob": 0.8 for l in LABELS}})
    table.to_csv(tmp_path / "public_labels.csv", index=False)
    env["RSNA_LABEL_TABLES"] = str(tmp_path / "public_labels.csv")
    (tmp_path / "train_nb").mkdir()
    run_notebook(TRAIN_NB, tmp_path / "train_nb", env)  # no API key -> rules + public table
    targets = pd.read_csv(work / "targets.csv", index_col=0)
    non_gold = targets[~targets["is_gold"]]
    assert len(non_gold) and (non_gold[LABELS] == 0.8).all().all()  # table values used for report-only studies
    assert set(pd.read_csv(work / "selection.csv", index_col=0).columns) == {
        "Sagittal|fs", "Sagittal|nonfs", "Coronal|fs", "Coronal|nonfs", "Axial|fs", "Axial|nonfs"}
    ckpts = sorted((work / "runs" / "kaggle_t4").glob("fold*.pt"))
    assert [p.name for p in ckpts] == ["fold0.pt", "fold1.pt"]

    (tmp_path / "sub_nb").mkdir()
    run_notebook(NB, tmp_path / "sub_nb", {"RSNA_DATA_DIR": str(fake_data), "RSNA_WEIGHTS_DIR": str(work)})
    sub = pd.read_csv(tmp_path / "sub_nb" / "submission.csv", dtype={STUDY_ID: str})
    assert len(sub) == 6 and sub[LABELS].notna().all().all()
