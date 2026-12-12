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
