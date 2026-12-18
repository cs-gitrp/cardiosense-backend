"""One way to open an ONNX Runtime session, for serving and for calibrating the calls.

Graph optimisations are off. onnxruntime 1.23.2 (the newest with Python 3.10 wheels, which a ZeroGPU Space builds
when its card does not ask for 3.12) fuses part of ecgfounder.onnx wrongly at every optimisation level from BASIC
up: outputs up to 0.41 off on a test input, 0.016 in probability on the demo ECGs, enough to flip calls. With optimisations off every bundled
model gives bit-identical outputs on 1.23.2 and 1.32, and 1.32 gives the same outputs either way, at the same speed.
The calls are calibrated on what this function serves, so calibration and serving cannot drift apart.
"""
from __future__ import annotations

from pathlib import Path


def ort_session(path: str | Path | bytes, threads: int = 2):
    """path: a model file, or a serialised model (bytes). threads: intra-op threads; 0 leaves ONNX Runtime's
    default."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(path if isinstance(path, bytes) else str(path), opts, providers=["CPUExecutionProvider"])
