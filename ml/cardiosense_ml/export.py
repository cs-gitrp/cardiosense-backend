"""Export trained ECG models to ONNX for in-browser use, with the whole prediction path inside the graph.

The exported graph takes the raw ECG (millivolts, 100 Hz, [1, 12, T] with T >= 250) and returns calibrated
probabilities [1, n_classes]. Inside it: per-lead scaling with the training statistics, 2.5 s windows every 1.25 s,
the model on every window, the mean of the logits, the per-label temperature, and the sigmoid. Putting all of it in
the graph means the web page cannot get a preprocessing step subtly wrong (the original app's worst bug).

An ensemble is exported as one graph that averages its members' logits before calibration, exactly as evaluate.py
scores it. `check_parity` compares the ONNX output with the PyTorch path on real records.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def build_record_model(run_dirs: list[Path], temperatures: np.ndarray | None, as_logits: bool = False):
    import torch
    import torch.nn as nn

    from .infer import load_run

    members, cks = [], []
    for d in run_dirs:
        m, ck, _ = load_run(d, device="cpu")
        members.append(m)
        cks.append(ck)
    classes = cks[0]["classes"]
    win, stride = cks[0]["config"].get("window", 250), cks[0]["config"].get("stride", 125)
    for ck in cks:
        if ck["classes"] != classes:
            raise ValueError("ensemble members disagree on classes")
        if ck["config"]["arch"] == "ecgfounder":
            raise ValueError("ECGFounder (500 Hz, full record) needs its own export path")
        if (ck["config"].get("window", 250), ck["config"].get("stride", 125)) != (win, stride):
            raise ValueError("ensemble members disagree on window/stride")
    masked = {bool(ck["config"].get("masked")) for ck in cks}
    if len(masked) != 1:
        raise ValueError("ensemble members disagree on lead-presence masking")
    masked = masked.pop()

    class Record(nn.Module):
        def __init__(self):
            super().__init__()
            self.members = nn.ModuleList(members)
            self.register_buffer("mean", torch.stack([torch.as_tensor(ck["mean"], dtype=torch.float32) for ck in cks]))
            self.register_buffer("std", torch.stack([torch.as_tensor(ck["std"], dtype=torch.float32) for ck in cks]))
            t = np.ones(len(classes), np.float32) if temperatures is None else np.asarray(temperatures, np.float32)
            self.register_buffer("temperature", torch.as_tensor(t))

        def forward(self, x):  # x: [1, 12, T] millivolts at 100 Hz
            # windows starting every `stride` samples (same starts as infer.predict_logits); built from indices
            # because ONNX cannot export unfold over a variable length
            n = (x.shape[2] - win) // stride + 1
            idx = torch.arange(n).unsqueeze(1) * stride + torch.arange(win).unsqueeze(0)   # [n, win]
            windows = x[0][:, idx].permute(1, 0, 2)                                         # [n, 12, win]
            logits = []
            if masked:  # NaN/inf marks samples/leads that were not recorded (digitised printouts, missing leads)
                present = torch.isfinite(windows).to(windows.dtype)
                windows = torch.where(present > 0, windows, torch.zeros_like(windows))
                vote = (present.flatten(1).sum(1) > 0).to(windows.dtype).view(-1, 1)  # empty windows do not vote
            for i, m in enumerate(self.members):
                z = (windows - self.mean[i].view(1, 12, 1)) / self.std[i].view(1, 12, 1)
                if masked:
                    z = torch.cat([z * present, present], dim=1)
                zw = m(z)
                if masked:  # nothing recorded anywhere -> 0/0 = NaN, which the caller must treat as a refusal
                    logits.append((zw * vote).sum(dim=0, keepdim=True) / vote.sum())
                else:
                    logits.append(zw.mean(dim=0, keepdim=True))
            z = torch.stack(logits).mean(dim=0)
            return z / self.temperature if as_logits else torch.sigmoid(z / self.temperature)

    model = Record().eval()
    return model, classes, {"window": win, "stride": stride, "fs": 100, "accepts_missing": masked}


def export_onnx(run_dirs: list[str | Path], out: str | Path, temperatures=None, opset: int = 18,
                logits: bool = False) -> dict:
    """logits=True: the graph returns the (temperature-scaled) mean logits instead of probabilities, for bundle
    members whose calibration is applied outside the graph."""
    import torch

    run_dirs = [Path(d) for d in run_dirs]
    model, classes, io_spec = build_record_model(run_dirs, temperatures, logits)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, 12, 1000)
    # torch.export-based exporter (the TorchScript one is deprecated); one self-contained file for the browser.
    # Length: 2.5 s to 10 min at 100 Hz, the same limits as the input layer.
    torch.onnx.export(model, (dummy,), str(out), input_names=["ecg_mv_100hz"],
                      output_names=["logits" if logits else "probabilities"],
                      dynamo=True, external_data=False, opset_version=opset,
                      dynamic_shapes={"x": {2: torch.export.Dim("samples", min=io_spec["window"], max=60000)}})
    meta = {"classes": classes,
            "input": ("float32 [1, 12, T], millivolts, 100 Hz, standard lead order, T >= 250; "
                      + ("NaN marks samples not recorded; output is NaN if nothing was recorded"
                         if io_spec["accepts_missing"] else
                         "every sample must be a finite number (NaN in, NaN out: refuse such input before calling)")),
            "output": ("float32 [1, n_classes], mean logits" if logits else
                       "float32 [1, n_classes], calibrated probabilities"), "members": [d.name for d in run_dirs],
            "temperature": None if temperatures is None else [float(t) for t in np.ravel(temperatures)],
            "bytes": out.stat().st_size, **io_spec}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    return meta


def export_founder_onnx(run_dirs: list[str | Path], out: str | Path, opset: int = 18) -> dict:
    """ECGFounder runs (one or an ensemble) as one ONNX graph: [1, 12, 5000] preprocessed by
    serving.ecgfounder -> mean logits [1, n_classes]. The per-lead scaling the run was trained with is inside."""
    import torch
    import torch.nn as nn

    from .infer import load_run

    run_dirs = [Path(d) for d in run_dirs]
    loaded = [load_run(d, device="cpu") for d in run_dirs]
    cks = [ck for _, ck, _ in loaded]
    classes = cks[0]["classes"]
    for ck in cks:
        if ck["config"]["arch"] != "ecgfounder" or ck["classes"] != classes:
            raise ValueError("export_founder_onnx takes ECGFounder runs of one task")

    class Founder(nn.Module):
        def __init__(self):
            super().__init__()
            self.members = nn.ModuleList([m for m, _, _ in loaded])
            self.register_buffer("mean", torch.stack([torch.as_tensor(ck["mean"], dtype=torch.float32) for ck in cks]))
            self.register_buffer("std", torch.stack([torch.as_tensor(ck["std"], dtype=torch.float32) for ck in cks]))

        def forward(self, x):  # x: [1, 12, 5000]
            zs = [m((x - self.mean[i].view(1, 12, 1)) / self.std[i].view(1, 12, 1)) for i, m in enumerate(self.members)]
            return torch.stack(zs).mean(dim=0)

    model = Founder().eval()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, (torch.zeros(1, 12, 5000),), str(out), input_names=["ecg_500hz_preprocessed"],
                      output_names=["logits"], dynamo=True, external_data=False, opset_version=opset)
    return {"classes": classes, "members": [d.name for d in run_dirs], "bytes": out.stat().st_size,
            "input": "float32 [1, 12, 5000]: serving.ecgfounder output", "output": "float32 [1, n_classes], mean logits"}


def founder_parity(onnx_path: str | Path, run_dirs: list[Path], x_prep: np.ndarray) -> dict:
    """x_prep: [n, 5000, 12] from serving.ecgfounder. Largest logit difference ONNX vs the evaluation path."""
    import onnxruntime as ort

    from .infer import load_run, predict_logits

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_z = np.concatenate([sess.run(None, {"ecg_500hz_preprocessed": r.T[None].astype(np.float32)})[0] for r in x_prep])
    ref = np.mean([predict_logits(m, ck, x_prep, dev) for m, ck, dev in (load_run(d, "cpu") for d in run_dirs)], axis=0)
    return {"n": int(len(x_prep)), "max_abs_diff": float(np.abs(onnx_z - ref).max())}


def torch_reference(run_dirs: list[Path], x_mv: np.ndarray, temperatures=None) -> np.ndarray:
    """The evaluation path (infer.predict_logits + ensemble mean + temperature), for parity checks."""
    from .evaluate import sigmoid
    from .infer import load_run, predict_logits

    z = np.mean([predict_logits(m, ck, x_mv, dev) for m, ck, dev in (load_run(d, "cpu") for d in run_dirs)], axis=0)
    t = 1.0 if temperatures is None else np.asarray(temperatures, np.float32)
    return sigmoid(z / t)


def check_parity(onnx_path: str | Path, run_dirs: list[Path], x_mv: np.ndarray, temperatures=None) -> dict:
    """x_mv: [n, T, 12] millivolts at 100 Hz. Returns the largest absolute probability difference."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_p = np.concatenate([sess.run(None, {"ecg_mv_100hz": r.T[None].astype(np.float32)})[0] for r in x_mv])
    ref = torch_reference(run_dirs, x_mv, temperatures)
    return {"n": int(len(x_mv)), "max_abs_diff": float(np.abs(onnx_p - ref).max()),
            "mean_abs_diff": float(np.abs(onnx_p - ref).mean())}
