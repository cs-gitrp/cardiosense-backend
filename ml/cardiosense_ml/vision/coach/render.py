"""One planned picture (dataset.synth_plan) -> its files and labels. Deterministic in the plan's seed."""
from __future__ import annotations

import cv2
import numpy as np

from . import camera, dataset, frames, page

INTERP = (cv2.INTER_AREA, cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_CUBIC)  # browsers shrink in different ways


def make(it: dict, signal: np.ndarray | None) -> tuple[np.ndarray, camera.Shot | None]:
    rng = np.random.default_rng(it["seed"])
    if it["role"] == "empty":
        return camera.empty_scene(rng), None
    pg = page.draw(signal, 500.0, it["layout_name"], rng)
    shot = camera.shoot(pg, rng)
    return shot.rgb, shot


def one(it: dict, folder: str) -> tuple[dict, np.ndarray, np.ndarray]:
    cv2.setNumThreads(1)
    sig = None if it["signal"] is None else dataset.load_ptbxl_signal("", it["signal"])
    rgb, shot = make(it, sig)
    row = {k: v for k, v in it.items() if k != "signal"}
    if it["role"] == "label":
        ok, buf = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
        buf.tofile(f"{folder}/{it['key']}.jpg")
        rgb = cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1]  # the model sees exactly what the digitiser sees
    h, w = rgb.shape[:2]
    row |= {"h": h, "w": w}
    if shot is not None:
        row |= {"block": np.round(frames.to_input_coords(shot.block, w, h), 5).tolist(), "turn": shot.turn,
                "sheet": np.round(frames.to_input_coords(shot.page_quad, w, h), 5).tolist(),
                "severity": {k: round(v, 3) for k, v in shot.severity.items() if v},
                "amounts": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in shot.amounts.items()}}
    interp = INTERP[it["seed"] % len(INTERP)]
    return row, frames.frame_input(rgb, interp), frames.detail_input(rgb)
