"""Challenge-format reader: SNOMED parsing, lead order, resampling to 100 Hz."""
from __future__ import annotations

import numpy as np

from cardiosense_ml.data.challenge import PTBXL_TO_SNOMED, load_dataset, parse_comments


def test_challenge_reader(tmp_path):
    leads = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    fs, n = 500, 7500  # 15 s at 500 Hz
    sig = np.zeros((n, 12), np.float32)
    sig[:, 1] = 1.0  # lead II at 1 mV
    lines = [f"A0001 12 {fs} {n}"] + [f"A0001.dat 16 1000/mV 16 0 0 0 0 {l}" for l in leads]
    lines += ["# Age: 63", "# Sex: Female", "# Dx: 164889003,59118001"]
    (tmp_path / "A0001.hea").write_text("\n".join(lines) + "\n")
    np.round(sig * 1000).astype("<i2").tofile(tmp_path / "A0001.dat")
    c = parse_comments(tmp_path / "A0001.hea")
    assert c["age"] == 63 and c["sex"] == "f" and "164889003" in c["dx"]
    x, y, info = load_dataset(tmp_path, "toy")
    assert x.shape == (1, 1000, 12)
    assert abs(float(x[0, 500, 1]) - 1.0) < 0.01 and abs(float(x[0, 500, 0])) < 0.01
    labels = list(PTBXL_TO_SNOMED)
    assert y[0, labels.index("AFIB")] == 1 and y[0, labels.index("CRBBB")] == 1 and y[0].sum() == 2
    assert info[0]["seconds"] == 15.0
