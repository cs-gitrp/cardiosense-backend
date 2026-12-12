"""Export DelinNet to ONNX (the product runs models in the browser and in the API) and check parity with PyTorch.

Same approach as cardiosense_ml/export.py: the torch.export-based exporter, one self-contained file, a JSON card
beside it, and a parity check on real median beats. The graph takes the normalised beat (beat.normalise) [1, 12, 640]
and returns the raw outputs; decoding (model.decode) is a few lines of numpy that the browser mirrors.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .beat import LENGTH
from .model import build


def load_torch(pt_path: str | Path):
    import torch

    ck = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    cfg = ck["config"]
    m = build(cfg["width"], cfg["kernel"])
    m.load_state_dict(ck["state_dict"])
    return m.eval(), cfg


def export_onnx(pt_path: str | Path, out: str | Path, card: dict | None = None, opset: int = 18) -> dict:
    import torch

    model, cfg = load_torch(pt_path)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, (torch.zeros(1, 12, LENGTH),), str(out), input_names=["beat"],
                      output_names=["outputs", "p_logit"], dynamo=True, verbose=False, external_data=False, opset_version=opset)
    meta = {"input": f"float32 [1, 12, {LENGTH}]: 12-lead median beat at 500 Hz, R at sample 250, per-lead median "
                     "removed, divided by the beat's largest absolute value (delineation/beat.py)",
            "outputs": "float32 [1, 7, 640]: logits for P on, QRS on, QRS off, T off (softmax over time), then P, QRS, "
                       "T masks (sigmoid); p_logit [1, 1]: P waves present (sigmoid)",
            "config": cfg, "bytes": out.stat().st_size, **(card or {})}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    return meta


def check_parity(onnx_path: str | Path, pt_path: str | Path, X: np.ndarray) -> dict:
    """X: [n, 12, LENGTH] normalised beats. Largest absolute difference of raw outputs and of decoded positions."""
    import onnxruntime as ort
    import torch

    from .model import decode

    model, _ = load_torch(pt_path)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    d_out, d_pos = 0.0, 0.0
    for x in X:
        o1, p1 = sess.run(None, {"beat": x[None].astype(np.float32)})
        with torch.no_grad():
            o2, p2 = model(torch.from_numpy(x[None].astype(np.float32)))
        o2, p2 = o2.numpy(), p2.numpy()
        d_out = max(d_out, float(np.abs(o1 - o2).max()), float(np.abs(p1 - p2).max()))
        a, b = decode(o1[0], float(p1[0, 0])), decode(o2[0], float(p2[0, 0]))
        d_pos = max(d_pos, max(abs(a["pos"][k] - b["pos"][k]) for k in a["pos"]))
    return {"n": int(len(X)), "max_abs_output_diff": d_out, "max_abs_position_diff_samples": d_pos}


def ship(pt_path: str | Path, ludb_root: str | Path | None = None, version: str = "delinnet-v1",
         hybrid_thresholds: dict | None = None) -> dict:
    """Export the trained model into the package (weights/delinnet.onnx + .json card) and record parity on real
    median beats (the 11 demo ECGs, plus the 200 LUDB records when available) in results/delineation/delin_export.json."""
    import time

    from .. import results
    from ..data.wfdb_lite import read_record
    from .beat import normalise, prepare

    ml = Path(__file__).parents[2]
    onnx_path = Path(__file__).parent / "weights" / "delinnet.onnx"
    card = {"version": version, "trained_on": "PTB-XL folds 1-8 against GE 12SL global fiducials (PTB-XL+ 1.0.1); "
                                              "epoch chosen on fold 9",
            "hybrid_thresholds_ms": hybrid_thresholds or {}}
    meta = export_onnx(pt_path, onnx_path, card)
    beats = [normalise(prepare(read_record(p.with_suffix(""))[0], 500)["beat"]) for p in sorted((ml / "samples").glob("*.hea"))]
    if ludb_root is not None:
        from .ludb import read_signal

        data = Path(ludb_root) / "data"
        for p in sorted(data.glob("*.hea"), key=lambda q: int(q.stem)):
            pr = prepare(read_signal(p.with_suffix("")), 500)
            if pr["ok"]:
                beats.append(normalise(pr["beat"]))
    X = np.stack(beats)
    par = check_parity(onnx_path, pt_path, X)
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    t0 = time.perf_counter()
    for x in X[:50]:
        sess.run(None, {"beat": x[None]})
    ms = (time.perf_counter() - t0) / min(50, len(X)) * 1000
    results.write(ml / "results" / "delineation", "delin_export", {
        "onnx": "cardiosense_ml/delineation/weights/delinnet.onnx", "bytes": meta["bytes"],
        "parity": {**par, "beats": "11 demo ECGs" + (" + LUDB median beats" if ludb_root else "")},
        "cpu_ms_per_beat": ms, "card": card})
    return {"meta": meta, "parity": par, "cpu_ms_per_beat": ms}
