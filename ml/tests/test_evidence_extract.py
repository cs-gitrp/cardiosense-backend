"""extract.run end to end on a tiny PTB-XL tree made from the demo records, through the real served bundles.
Skips when the production bundles (git LFS) are not checked out."""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

ML = Path(__file__).resolve().parents[1]
REG = ML / "registry"
SAMPLES = ML / "samples"


def _have_bundles() -> bool:
    from cardiosense_ml.evidence.extract import SERVED_ORDER

    try:
        return all((REG / b / "bundle.json").exists() and (REG / b).stat() for b in SERVED_ORDER) and \
            (REG / "ptbxl71-combined-v1" / "ecgfounder.onnx").stat().st_size > 1_000_000
    except OSError:
        return False


pytestmark = pytest.mark.skipif(not _have_bundles(), reason="production bundles not checked out")


def _tiny_ptbxl(root: Path) -> None:
    import pandas as pd

    root.mkdir(parents=True)
    rows = []
    recs = sorted(SAMPLES.glob("ptbxl*.hea"))[:4]
    codes = [{"NORM": 100.0, "SR": 0.0}, {"CRBBB": 100.0, "SR": 0.0}, {"1AVB": 100.0, "SR": 0.0},
             {"LVH": 50.0, "SR": 0.0}]
    for k, (hea, sc) in enumerate(zip(recs, codes)):
        for ext in (".hea", ".dat"):
            shutil.copy(hea.with_suffix(ext), root / (hea.stem + ext))
        rows.append({"ecg_id": k + 1, "patient_id": k, "age": 50 + k, "sex": k % 2, "scp_codes": str(sc),
                     "strat_fold": [1, 9, 10, 10][k], "filename_lr": hea.stem, "filename_hr": hea.stem,
                     "validated_by_human": True})
    pd.DataFrame(rows).to_csv(root / "ptbxl_database.csv", index=False)
    meta_dir = Path("E:/chandan/.tools/data-ext/ptbxl-meta")
    if (meta_dir / "scp_statements.csv").exists():
        shutil.copy(meta_dir / "scp_statements.csv", root / "scp_statements.csv")
    else:
        pytest.skip("scp_statements.csv not available")


def test_extract_run_end_to_end(tmp_path):
    from cardiosense_ml.evidence import extract

    _tiny_ptbxl(tmp_path / "ptbxl")
    ext = tmp_path / "georgia"
    ext.mkdir()
    for hea in sorted(SAMPLES.glob("ptbxl*.hea"))[:2]:
        for e in (".hea", ".dat"):
            shutil.copy(hea.with_suffix(e), ext / (hea.stem + e))
    bundles = {b: str(REG / b) for b in extract.SERVED_ORDER}
    rep = extract.run(tmp_path / "ptbxl", bundles, {"georgia": ext}, tmp_path / "out", workers=1)
    assert rep["readings"]["n"] == 3 and rep["readings"]["errors"] == 0  # folds 9 and 10 only
    r = np.load(tmp_path / "out" / "readings.npz")
    assert r["p"].shape == (3, 71) and np.isfinite(r["p"]).all()
    assert set(np.unique(r["calls"])) <= {-2, -1, 0, 1}
    side = json.loads((tmp_path / "out" / "readings_meta.json").read_text())
    assert [s["ecg_id"] for s in side] == list(r["ecg_id"])
    e = np.load(tmp_path / "out" / "embeddings.npz")
    assert e["emb"].shape == (4, 1024) and list(e["fold"]) == [1, 9, 10, 10]
    pr = np.load(tmp_path / "out" / "probes.npz")
    assert set(pr.files) == {"damaged_white_noise_mV", "damaged_wander_mV", "damaged_leads_off", "external_georgia"}
    assert pr["damaged_leads_off"].shape == (2, 1024) and pr["external_georgia"].shape == (2, 1024)
    # an external copy of a PTB-XL record read like an upload embeds like the record itself
    assert np.allclose(pr["external_georgia"][0], e["emb"][0], atol=1e-3)

    # the PC-side analyses run on these outputs (the served flags are reproduced from the bundles' cut-offs)
    from cardiosense_ml.evidence import failures, subgroups

    s = subgroups.build(tmp_path / "ptbxl", tmp_path / "out", REG / "ptbxl71-combined-v1", tmp_path / "s.json",
                        n_boot=5)
    assert s["groups"]["all"]["n"] == 2 and sum(s["read_by"].values()) == 2
    one = next(x for x in s["statements"] if x["code"] == "1AVB")["groups"]["all"]
    assert one["positives"] == 1 and one["too_few"]
    f = failures.build(tmp_path / "ptbxl", tmp_path / "out", REG / "ptbxl71-combined-v1", tmp_path / "f.json")
    assert len(f["statements"]) == 71 and f["statements"]["1AVB"]["positives"] == 1
    assert json.loads((tmp_path / "f.json").read_text())["statements"]["NORM"]["no_test_positives"]
