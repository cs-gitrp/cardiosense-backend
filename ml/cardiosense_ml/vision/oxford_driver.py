"""Run the Oxford ECG-Digitiser (Krones et al., PhysioNet Challenge 2024 winner) on a list of images.

Run with the Oxford venv's interpreter, working directory = the tool's repository (it imports `config` and
`src.run.digitize` from there). This file does not import cardiosense_ml.

It repeats the body of the tool's `src.run.digitize.run()` for each image (rotation by Hough lines, nnU-Net lead
segmentation, per-lead vectorisation, the tool's own out-of-range normalisation). The per-lead values it saves are the
ones the tool computes; three things differ from running the tool's CLI, and the second one changes what is scored
(in the tool's favour), so it is stated wherever results are reported:

1. The nnU-Net is loaded once, in-process, with the same settings as the tool's `nnUNetv2_predict -f all -tr
   nnUNetTrainer -c 2d -p nnUNetPlans` call (checkpoint_final, tile step 0.5, Gaussian weighting, mirroring on unless
   `--disable-tta`), and it reads the rotated image through the same PNG round trip and image reader.
2. The per-lead vectors are saved as they are (2.5 s or 10 s long). The tool's `run()` would pad every short lead
   with NaN at the END of a 10 s array (so aVR..V6 would sit at 0-2.5 s, not in their printed columns, and score about
   0 dB) and then write NaN as 0 mV (`np.nan_to_num`), so "not recovered" could not be told from 0 mV. Here NaN stays
   NaN and `cardiosense_ml.vision.digitisers.from_oxford` places each short lead in its printed GE column.
3. Images are decoded as RGB (`ImageReadMode.RGB`) so grayscale scans do not crash the tool's RGB-only Hough step;
   colour images decode identically. The tool's own loop only reads `.png`; JPEG files decode to the same pixels a
   PNG copy would hold.

Output per image: `<out>/<name>.npz` with one float32 array per lead found (mV, 500 Hz) plus `_meta` (JSON), or
`<out>/<name>.error.txt` when the tool raised.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import traceback

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="JSON {name: image path}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="models/M3")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--disable-tta", action="store_true")
    ap.add_argument("--time-budget", type=float, default=None, help="stop starting new images after this many s")
    args = ap.parse_args()

    sys.path.insert(0, os.getcwd())
    import torch
    from torchvision.io import ImageReadMode
    from torchvision.io.image import read_image, write_png
    from torchvision.transforms.functional import rotate

    torch.set_num_threads(args.threads)
    from nnunetv2.imageio.natural_image_reader_writer import NaturalImage2DIO
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    from config import DATASET_NAME, LEAD_LABEL_MAPPING, Y_SHIFT_RATIO
    from src.run import digitize as D

    predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=not args.disable_tta,
                                perform_everything_on_device=False, device=torch.device("cpu"), verbose=False,
                                verbose_preprocessing=False, allow_tqdm=False)
    predictor.initialize_from_trained_model_folder(
        os.path.join(args.model, "nnUNet_results", DATASET_NAME, "nnUNetTrainer__nnUNetPlans__2d"),
        use_folds=("all",), checkpoint_name="checkpoint_final.pth")
    reader = NaturalImage2DIO()
    tmp = tempfile.mkdtemp()

    def predict_mask(image_rotated):
        # same as D.predict_mask_nnunet: write the rotated image as PNG, let nnU-Net's reader load it, segment;
        # the tool then reads back seg[0] (written by NaturalImage2DIO.write_seg) as a [1, H, W] uint8 image
        p = os.path.join(tmp, "00000_temp_0000.png")
        write_png(image_rotated, p)
        img, props = reader.read_images([p])
        seg = predictor.predict_single_npy_array(img, props, None, None, False)
        return torch.from_numpy(np.asarray(seg[0]).astype(np.uint8))[None]

    images = json.load(open(args.images))
    os.makedirs(args.out, exist_ok=True)
    t_start = time.time()
    for k, (name, path) in enumerate(images.items()):
        if args.time_budget and time.time() - t_start > args.time_budget:
            print(f"time budget reached after {k} images", flush=True)
            break
        t0 = time.time()
        try:
            image = read_image(path, ImageReadMode.RGB)[:3]
            rot_angle = D.get_rotation_angle(image.permute(1, 2, 0).numpy().astype(np.uint8))
            image_rotated = rotate(image, rot_angle)
            mask_to_use = predict_mask(image_rotated)
            masks, positions, _ = D.cut_binary(mask_to_use, image_rotated)
            x_pixel_list = [v.shape[2] for v in masks.values() if v is not None]
            x_pixel_list_median = np.median(x_pixel_list)
            x_mean = np.mean([v for v in x_pixel_list if v < 2 * x_pixel_list_median])
            sec_per_pixel = 2.5 / x_mean
            mm_per_pixel = 25 * sec_per_pixel
            sec_per_pixel = mm_per_pixel / 25
            mV_per_pixel = mm_per_pixel / 10
            leads = {}
            for lead, mask in masks.items():
                if mask is not None:
                    leads[lead] = D.vectorise(image_rotated, mask, positions[lead]["y1"], sec_per_pixel,
                                              mV_per_pixel, Y_SHIFT_RATIO, lead).numpy().astype(np.float64)
            if not leads:
                raise ValueError(f"Signal is empty for record {name}.")  # the tool's own failure
            allv = np.concatenate(list(leads.values()))
            normalised = bool(np.nanmax(allv) > 10 or np.nanmin(allv) < -10)
            if normalised:  # the tool's rule, applied over all leads together as in run()
                lo, hi = np.nanmin(allv), np.nanmax(allv)
                leads = {k_: (v - lo) / (hi - lo) * 2 - 1 for k_, v in leads.items()}
            meta = {"rot_angle": None if not np.isfinite(rot_angle) else float(rot_angle),
                    "sec_per_pixel": float(sec_per_pixel), "normalised_out_of_range": normalised,
                    "seconds": round(time.time() - t0, 2), "image_hw": list(image.shape[1:]),
                    "lead_order": [k_ for k_ in LEAD_LABEL_MAPPING if k_ in leads]}
            np.savez_compressed(os.path.join(args.out, f"{name}.npz"), _meta=json.dumps(meta),
                                **{k_: v.astype(np.float32) for k_, v in leads.items()})
            print(f"ok {name} {meta['seconds']}s leads={len(leads)}", flush=True)
        except Exception as e:  # noqa: BLE001 - a failure is a result
            with open(os.path.join(args.out, f"{name}.error.txt"), "w") as f:
                f.write(f"{type(e).__name__}: {e}\n{traceback.format_exc()[-2000:]}")
            print(f"FAILED {name} {type(e).__name__}: {e} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
