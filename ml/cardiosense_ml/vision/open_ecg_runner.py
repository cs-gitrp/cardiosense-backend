"""Run Open-ECG-Digitizer (Akershus, pinned 345f44e, CC BY-SA 4.0) on one image and keep what the product needs.

Self-contained on purpose: it imports only numpy, torch and the tool's own `src` package (never `cardiosense_ml`), so
it runs either in the API process (the Hugging Face Space, on ZeroGPU) or as a child process in the tool's own
virtual environment (`python open_ecg_runner.py --tool-dir ... --image in.npy --out out.npz`; the API's
`SubprocessDigitiser`), which frees all of torch's memory when the image is done.

The tool is used unchanged. Its `InferenceWrapper.forward` is followed step by step (same order, same seeded random
stream, same calls) so that the intermediate geometry the overlay needs (perspective points, the 90 degree turn,
the vertical crop, the traced rows in pixels) is kept instead of thrown away; the signal itself comes from the tool's
own `LeadIdentifier.identify_lines` (its `canonical_lines`), exactly as its CLI writes it.

Output (`run()` returns a dict of numpy arrays and scalars; the product side, `photo.py`, turns it into the response):

- `canonical_uv` [12, T]: the tool's canonical lines in microvolts (I..V6), NaN where nothing was traced, T samples
  spanning the traced width of the page (columns `first`..`last` of the aligned image).
- `lines_uv` [R, T]: the same rows before they were assigned to leads (to find which row and column each lead came from).
- `rows_px` [R, W']: each traced row's y in aligned-image pixels; column i is aligned column `x_offset` + i (the
  tool crops its rows to the traced columns; NaN = not traced).
- `rows_prob` [R, W]: the segmentation network's signal probability (the tool's normalised map, 0..1) under each
  traced point: what `photo.py` reports as trace confidence.
- geometry: `source_points` / `dest_points` (the perspective warp, in resampled-image pixels), `resampled_hw`,
  `rotated` (portrait page turned 90 degrees clockwise), `pre_rotation_hw`, `crop_y` (rows cut from the top),
  `aligned_hw`, `first` / `last` (traced columns), `px_per_mm`.
- layout: `layout_name`, `layout_cost`, `layout_flipped`, `n_detected` (lead-name labels the text network found).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np

COMMIT = "345f44e3f94769be6c7eef43d30ec71a887d5fca"
WEIGHTS = {
    "weights/unet_weights_07072025.pt": "17fe7071ef270102631306127262fc08c250d79d4e3aeb572ab1719dd34d320b",
    "weights/lead_name_unet_weights_07072025.pt": "840bd6bf2433ee6c22db67f57c861d9d427f29e10a32eeb334f0bcf061b175a2",
}
CONFIG = "src/config/inference_wrapper_george-moody-2024.yml"  # the authors' config for printed 3x4 pages
# the layouts a page is matched against: the george-moody file's 3x4 layouts plus the "all" file's 6x2, 12x1 and 6x1
# ones (open_ecg_layouts.yml says exactly what was taken and changed). A hint ("6x2", from the person when the
# layout was not recognised) keeps only the layouts whose name contains it.
LAYOUTS = str(Path(__file__).with_name("open_ecg_layouts.yml"))
LAYOUT_HINTS = {"3x4": "3x4", "6x2": "6x2", "12x1": "12x1", "6x1": "6x1"}

_MODELS: dict = {}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_tool(tool_dir: str | Path) -> None:
    """Refuse a checkout whose weights are not the pinned ones (an LFS pointer, a different file)."""
    root = Path(tool_dir)
    for rel, sha in WEIGHTS.items():
        p = root / rel
        if not p.exists() or p.stat().st_size < 1_000_000 or _sha256(p) != sha:
            raise RuntimeError(f"{p}: missing or not the pinned weights (SHA-256 {sha[:12]}...)")
    if not (root / "LICENSE").exists():
        raise RuntimeError(f"{root}: the tool's LICENSE file must ship with it (CC BY-SA 4.0)")


def load(tool_dir: str | Path, device: str = "cpu", resample_size: int = 3000, layouts: str = LAYOUTS):
    """The tool's InferenceWrapper with the authors' 3x4 config, every layout, on `device`. Cached per settings."""
    key = (str(tool_dir), device, int(resample_size), layouts)
    if key in _MODELS:
        return _MODELS[key]
    root = Path(tool_dir).resolve()
    check_tool(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import torch  # noqa: F401

    from src.config.default import get_cfg
    from src.model.inference_wrapper import InferenceWrapper

    cfg = get_cfg(str(root / CONFIG))
    kw = cfg.MODEL.KWARGS
    c = kw.config
    c.SEGMENTATION_MODEL.weight_path = str(root / c.SEGMENTATION_MODEL.weight_path)
    c.LAYOUT_IDENTIFIER.config_path = str(Path(layouts) if Path(layouts).is_absolute() else root / layouts)
    c.LAYOUT_IDENTIFIER.unet_config_path = str(root / c.LAYOUT_IDENTIFIER.unet_config_path)
    c.LAYOUT_IDENTIFIER.unet_weight_path = str(root / c.LAYOUT_IDENTIFIER.unet_weight_path)
    c.LAYOUT_IDENTIFIER.KWARGS.device = device
    model = InferenceWrapper(config=c, device=device, resample_size=int(resample_size),
                             rotate_on_resample=bool(kw.rotate_on_resample), enable_timing=False,
                             apply_dewarping=bool(kw.apply_dewarping))
    _MODELS.clear()  # one model in memory at a time
    _MODELS[key] = model
    return model


def run(image: np.ndarray, tool_dir: str | Path, device: str = "cpu", resample_size: int = 3000,
        layout_hint: str | None = None) -> dict:
    """image: [H, W, 3] uint8 RGB. Returns the dict described in the module docstring."""
    import torch

    model = load(tool_dir, device, resample_size)
    from src.seed import image_random_stream  # the tool's package: on sys.path once load() ran

    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("expected an [H, W, 3] uint8 RGB image")
    t0 = time.time()
    x = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).unsqueeze(0)
    hint = LAYOUT_HINTS.get(layout_hint) if layout_hint else None
    with torch.no_grad(), image_random_stream(model.seed):
        out = _digitise(model, x, hint)
    out["seconds"] = round(time.time() - t0, 2)
    out["device"] = device
    out["commit"] = COMMIT
    return out


def _digitise(model, image, hint: str | None) -> dict:
    """InferenceWrapper._digitize_image / _aligned_maps / _align_feature_maps, step by step, keeping the geometry."""
    import torch

    model._check_image_dimensions(image)
    if image.dtype == torch.uint8:
        image = image.to(model.device)
    image = model.min_max_normalize(image).to(model.device)
    model.times = {}
    image = model._resample_image(image)
    resampled_hw = (int(image.shape[2]), int(image.shape[3]))
    signal_prob, grid_prob, text_prob = model._get_feature_maps(image)
    params = model.perspective_detector(grid_prob)
    source_points = model.cropper(signal_prob, params)
    # == _align_feature_maps, with the turn and the crop recorded
    cr = model.cropper
    a_sig = cr.apply_perspective(signal_prob, source_points, fill_value=0)
    a_img = cr.apply_perspective(image, source_points, fill_value=0)
    a_grid = cr.apply_perspective(grid_prob, source_points, fill_value=0)
    a_text = cr.apply_perspective(text_prob, source_points, fill_value=0)
    pre_rot_hw = (int(a_img.shape[2]), int(a_img.shape[3]))
    rotated = False
    if model.rotate_on_resample:
        rotated = bool(a_img.shape[2] > a_img.shape[3])
        a_img, a_sig, a_grid, a_text = model._rotate_on_resample(a_img, a_sig, a_grid, a_text)
    # _crop_y's bounds, computed the same way, so the offset is known
    t = (a_sig + a_grid).squeeze().sum(dim=1)
    prob = torch.clamp(t - t.mean(), min=0)
    nz = (prob > 0).nonzero(as_tuple=True)[0]
    y1 = int(nz[0].item()) if nz.numel() else 0
    a_img, a_sig, a_grid, a_text = model._crop_y(a_img, a_sig, a_grid, a_text)
    # == _digitize_image
    mm_x, mm_y = model.pixel_size_finder(a_grid)
    px_per_mm = float((1 / mm_x + 1 / mm_y) / 2)
    if model.apply_dewarping:  # off in the authors' config; the overlay geometry below assumes it stays off
        raise RuntimeError("dewarping must stay off for the overlay geometry")
    # SignalExtractor.preprocess_lines crops the traced rows to the columns any candidate line covers and forgets
    # where that crop started; record it (the output is unchanged) so traced x maps back onto the aligned image
    ext = model.signal_extractor
    seen: dict = {}
    own = ext.preprocess_lines

    def _recording(lines):
        v = lines.clone()
        v[v == 0] = float("nan")
        cols = torch.nonzero(v.nan_to_num(0.0).abs().sum(0) > 0, as_tuple=True)[0]
        seen["x_offset"] = int(cols[0].item()) if cols.numel() else 0
        return own(lines)

    ext.preprocess_lines = _recording
    try:
        raw = ext(a_sig.squeeze())
    finally:
        del ext.preprocess_lines  # back to the class's own method
    x_off = int(seen.get("x_offset", 0))
    layout = model.identifier(raw, a_text, px_per_mm, layout_should_include_substring=hint)
    name, flipped, cost = model.layout_summary(layout)

    ident = model.identifier
    merged = ident._merge_nonoverlapping_lines(raw.clone()) if raw.shape[0] else raw
    rows_px = merged.cpu().numpy().astype(np.float32)
    first, last = 0, rows_px.shape[1] - 1
    if rows_px.shape[0]:
        valid = np.sum(~np.isnan(rows_px), axis=0)
        f = int(np.argmax(valid >= ident.required_valid_samples))
        l_ = rows_px.shape[1] - int(np.argmax(valid[::-1] >= ident.required_valid_samples)) - 1
        if f <= l_:
            first, last = f, l_
    sp = a_sig.squeeze().cpu().numpy()
    rows_prob = np.full(rows_px.shape, np.nan, np.float32)
    for r in range(rows_px.shape[0]):
        cols = np.flatnonzero(np.isfinite(rows_px[r]))
        ys = np.clip(np.round(rows_px[r, cols]).astype(int), 0, sp.shape[0] - 1)
        rows_prob[r, cols] = sp[ys, np.clip(cols + x_off, 0, sp.shape[1] - 1)]
    canon = layout.get("canonical_lines")
    lines = layout.get("lines")
    dest = cr._calculate_destination_points(resampled_hw[0], resampled_hw[1], source_points)
    return {
        "canonical_uv": (canon.cpu().numpy().astype(np.float32) if canon is not None
                         else np.full((12, 0), np.nan, np.float32)),
        "lines_uv": (lines.cpu().numpy().astype(np.float32) if lines is not None
                     else np.full((0, 0), np.nan, np.float32)),
        "rows_px": rows_px, "rows_prob": rows_prob, "x_offset": x_off,
        "source_points": source_points.cpu().numpy().astype(np.float64).reshape(4, 2),
        "dest_points": dest.cpu().numpy().astype(np.float64).reshape(4, 2),
        "resampled_hw": np.array(resampled_hw), "pre_rotation_hw": np.array(pre_rot_hw), "rotated": rotated,
        "crop_y": y1, "aligned_hw": np.array([int(a_img.shape[2]), int(a_img.shape[3])]),
        "first": first, "last": last, "px_per_mm": px_per_mm,
        "layout_name": str(name), "layout_cost": float(cost), "layout_flipped": str(flipped) == "True",
        "n_detected": int(layout.get("n_detected", 0)), "rows_in_layout": int(layout.get("rows_in_layout", 0)),
        "layout_json": __import__("json").dumps(ident.layouts.get(str(name)) or {}),
        "times": {k: round(float(v), 2) for k, v in model.times.items()},
    }


def save(out: dict, path: str | Path) -> None:
    arrays = {k: np.asarray(v) for k, v in out.items() if k != "times"}
    arrays["times_json"] = np.asarray(__import__("json").dumps(out.get("times", {})))
    np.savez_compressed(path, **arrays)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tool-dir", required=True)
    ap.add_argument("--image", required=True, help=".npy file holding an [H, W, 3] uint8 RGB array")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--resample-size", type=int, default=3000)
    ap.add_argument("--layout", default=None)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    os.environ.setdefault("MPLBACKEND", "Agg")
    if a.threads:
        import torch

        torch.set_num_threads(a.threads)
    img = np.load(a.image, allow_pickle=False)
    try:
        out = run(img, a.tool_dir, a.device, a.resample_size, a.layout)
    except Exception as e:  # reported to the API as the digitiser's failure, not a crash of this process
        Path(a.out).with_suffix(".error.txt").write_text(f"{type(e).__name__}: {e}", encoding="utf-8")
        return 2
    save(out, a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
