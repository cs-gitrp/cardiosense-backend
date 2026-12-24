"""Photo (or scan, or PDF) of a paper ECG -> the 12-lead signal, the overlay geometry and per-lead image quality.

The digitiser is Open-ECG-Digitizer (Stenhede et al., npj Digit Med 2026; CC BY-SA 4.0; pinned 345f44e, weights
checked by SHA-256), run by `open_ecg_runner.py` either in this process (the Space) or in a child process with its
own virtual environment (`SubprocessDigitiser`, for a small machine: torch's memory goes when the image is done).
This module never imports torch.

What comes out (`read_page`):

- `signal`: [n, 12] mV at 500 Hz, NaN wherever the page did not show that lead (a 3x4 printout shows each lead for
  about 2.5 s, lead II for 10 s). It goes to the lead-presence-aware model as it is: never through the file-upload
  check that refuses more than 20% missing samples (FINDINGS, 17 Dec 2026).
- `image`: the page's size, the layout family, whether the page was turned, and per lead: the boxes (four corners,
  in pixels of the uploaded image, after its EXIF orientation), the traced line (a polyline in the same pixels) and
  the image quality below.

Per-lead image quality (what it is, exactly; it is NOT a calibrated doubt: the Paper 1 pilot found that image doubt
does not beat the classifier's own confidence, FINDINGS 17 Dec 2026):

- `recovered`: the fraction of the lead's printed window (its cell of the layout grid: a quarter of the traced width
  on a 3x4 page, the whole width for a rhythm strip) where the digitiser traced a line.
- `confidence`: the median, over the traced points, of the segmentation network's signal probability under the
  point (the tool's own normalised map, 0 to 1): how sure the network was that the pixels it followed are trace.
- `level`: how much of the lead was traced: "full" (recovered >= 0.9), "partial" (>= 0.5), "little" (below),
  "not_found" (nothing). It says where the digitiser found a line, NOT how accurate the line is.

Measured 18 Dec 2026 (ml/results/photo_e2e_kaggle.json; 24 D0 pages of 4 PTB-XL fold-10 records, resample 3000): on
288 leads, `confidence` does not track the digitisation accuracy (Spearman -0.18 with the lead's Challenge SNR; phone
photos at -3 to 3 dB had the same 0.5 confidence as clean renders at 15-22 dB), and `recovered` was >= 0.9 on almost
every lead whatever its SNR. So neither may be shown as doubt about the reading; how good a photo is comes from what
kind of image it is (the page-level note) until a learned per-lead error model exists (plan B3.2, camera coach).
"""
from __future__ import annotations

import io
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..io.ecg import LEADS
from .digitisers import resample_nan

FS = 500.0
PAPER_MM_PER_S = 25.0            # the speed every layout the tool knows is printed at (50 mm/s pages say so)
STANDARD_SECONDS = 10.0          # a standard page shows 10 s; a traced width within SNAP_RANGE is read as 10 s
SNAP_RANGE = (8.5, 11.5)         # (the calibration pulse at the left adds about 0.2 s of width)
MAX_SECONDS = 12.0
MAX_PIXELS = 50_000_000          # decoded size refused above this (decompression bombs)
MAX_SIDE = 4000                  # longer side scaled down to this before digitising (the tool works at <= 3000)
PDF_DPI = 200
MIN_SEGMENT = 0.02               # a lead's stretch of a traced row is at least this share of the page width
POLYLINE_POINTS = 400            # per lead and region, for the overlay
LAYOUTS_OFFERED = ("3x4", "6x2", "12x1")
# refusal rules (fixed in plan A6.1, and measured there: 200 of 200 ordinary photographs refused,
# ml/results/photo_refusal.json. They are not tuned to a test set; a change to any of them is measured afresh.)
MIN_ROWS = 2                     # traced rows that span at least MIN_ROW_WIDTH of the page
MIN_ROW_WIDTH = 0.3
MAX_LAYOUT_COST = 1.0            # the tool's layout-matching cost above which the layout is "not recognised"
MIN_LEADS_READ = 3               # leads with recovered >= 0.5, else "unreadable"
LABELS_SEEN = 2                  # more lead labels than this is the evidence the page really is an ECG printout
TRACED = {"full": 0.9, "partial": 0.5}
# median Challenge SNR (dB) of the served signal against the true one, by kind of image (ml/results/
# photo_e2e_kaggle.json, 4 records each, resample 3000, 18 Dec 2026): what the page-level wording can lean on
PHOTO_ACCURACY = {"source": "ml/results/photo_e2e_kaggle.json", "n_records_per_kind": 4,
                  "median_snr_db": {"clean render": 19.6, "PDF": 19.1, "photo of a monitor": 11.9,
                                    "crumpled paper": 6.6, "colour scan": 6.9, "phone photo": 0.0}}  # recovered fraction -> level (see the module docstring)


class PhotoError(Exception):
    """A reason the page cannot be read. code: not_image | unsupported | too_large | not_ecg | layout_unknown |
    unreadable | digitiser_failed | digitiser_unavailable.

    Two fields travel to the browser with some of those codes, and both are honest about not knowing:
      ecg_found  Did the digitiser read lead labels off the page? Sent with not_ecg, layout_unknown and the
                 `too_little_traced` unreadable. **Absent** wherever the page was never examined for them - a file
                 that is not an image, one too large, one too small, or the digitiser failing - because "no labels
                 were found" would then be a finding nobody made.
      reason     Which `unreadable` this is: too_small (the picture itself is tiny) or too_little_traced (a real
                 attempt was made and too few leads came out). The code alone cannot tell those apart, and they need
                 opposite advice: a bigger picture, or a better photograph of the printout.
    """

    def __init__(self, code: str, message: str, status: int = 422, **extra):
        super().__init__(message)
        self.code, self.status, self.extra = code, status, extra


# ------------------------------------------------------------------------------------------------ reading the upload

def sniff(data: bytes) -> str | None:
    """File kind from its first bytes: png, jpeg, webp, heic, pdf, or None."""
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if data[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    if data[4:8] == b"ftyp" and data[8:12] in (b"heic", b"heix", b"hevc", b"hevx", b"mif1", b"msf1", b"heim", b"heis"):
        return "heic"
    if data[:5] == b"%PDF-":
        return "pdf"
    return None


@dataclass
class Page:
    rgb: np.ndarray                   # [H, W, 3] uint8, what the digitiser reads
    width: int                        # the uploaded image's size (after EXIF orientation); overlay coordinates use it
    height: int
    kind: str                         # png | jpeg | webp | heic | pdf
    notes: list[str] = field(default_factory=list)
    pdf_text: str | None = None       # the PDF's own text layer, when it has one (better than OCR)


def load_page(data: bytes) -> Page:
    """Decode one uploaded image or the first page of a PDF. Raises PhotoError."""
    kind = sniff(data)
    if kind is None:
        raise PhotoError("unsupported", "This file is not a photo or PDF we can read. Send a PNG, JPG, HEIC or WebP "
                                        "photo, or a PDF of the printout.", status=415)
    notes: list[str] = []
    pdf_text = None
    if kind == "pdf":
        img, n_pages, pdf_text = _pdf_first_page(data)
        if n_pages > 1:
            notes.append(f"The PDF has {n_pages} pages; page 1 was read.")
    else:
        img = _decode_image(data, kind)
    w, h = img.size
    rgb = img.convert("RGB")
    scale = min(1.0, MAX_SIDE / max(w, h))
    if scale < 1.0:
        from PIL import Image

        rgb = rgb.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
    arr = np.asarray(rgb, dtype=np.uint8)
    if min(arr.shape[:2]) < 300:
        raise PhotoError("unreadable", "The image is too small to read the traces (it needs at least 300 pixels on "
                                       "its shorter side).", reason="too_small")
    return Page(rgb=arr, width=w, height=h, kind=kind, notes=notes, pdf_text=pdf_text)


def _decode_image(data: bytes, kind: str):
    from PIL import Image, ImageOps

    if kind == "heic":
        try:
            import pi_heif

            pi_heif.register_heif_opener()
        except ImportError:
            raise PhotoError("unsupported", "HEIC photos cannot be read on this server; send a JPG or PNG.",
                             status=415) from None
    Image.MAX_IMAGE_PIXELS = MAX_PIXELS
    try:
        img = Image.open(io.BytesIO(data))
        if img.size[0] * img.size[1] > MAX_PIXELS:
            raise PhotoError("too_large", f"The image is larger than {MAX_PIXELS // 1_000_000} megapixels.", 413)
        img.load()
        img = ImageOps.exif_transpose(img)
    except PhotoError:
        raise
    except Image.DecompressionBombError:
        raise PhotoError("too_large", f"The image is larger than {MAX_PIXELS // 1_000_000} megapixels.", 413) from None
    except Exception:
        raise PhotoError("not_image", "The image could not be opened; it may be damaged.") from None
    return img


def _pdf_first_page(data: bytes):
    try:
        import pypdfium2 as pdfium
    except ImportError:
        raise PhotoError("unsupported", "PDFs cannot be read on this server; send a photo of the printout.",
                         status=415) from None
    try:
        doc = pdfium.PdfDocument(data)
    except Exception:
        raise PhotoError("not_image", "The PDF could not be opened; it may be damaged or password-protected.") from None
    try:
        n = len(doc)
        if n == 0:
            raise PhotoError("not_image", "The PDF has no pages.")
        page = doc[0]
        w_pt, h_pt = page.get_size()
        scale = min(PDF_DPI / 72.0, MAX_SIDE / max(w_pt, h_pt))
        if w_pt * h_pt * scale * scale > MAX_PIXELS:
            raise PhotoError("too_large", "The PDF page is too large.", 413)
        img = page.render(scale=scale).to_pil()
        text = None
        try:
            text = page.get_textpage().get_text_range() or None
        except Exception:
            text = None
        return img, n, text
    finally:
        doc.close()


# ------------------------------------------------------------------------------------------------ the digitiser

class SubprocessDigitiser:
    """Runs open_ecg_runner.py in the tool's own Python, one image at a time; the child's memory is freed when it
    exits. min_free_mb: the child is stopped if the machine's free memory falls below this (needs psutil)."""

    def __init__(self, python: str, tool_dir: str, resample_size: int = 3000, threads: int = 0,
                 timeout_s: float = 300.0, min_free_mb: float = 800.0):
        self.python, self.tool_dir = python, tool_dir
        self.resample_size, self.threads, self.timeout_s, self.min_free_mb = resample_size, threads, timeout_s, min_free_mb
        self.name = f"open-ecg-digitizer (subprocess, resample {resample_size})"

    def __call__(self, rgb: np.ndarray, layout_hint: str | None = None) -> dict:
        runner = Path(__file__).with_name("open_ecg_runner.py")
        with tempfile.TemporaryDirectory(prefix="cs-photo-") as tmp:
            src, dst = Path(tmp) / "in.npy", Path(tmp) / "out.npz"
            np.save(src, rgb, allow_pickle=False)
            cmd = [self.python, "-I", str(runner), "--tool-dir", str(self.tool_dir), "--image", str(src),
                   "--out", str(dst), "--resample-size", str(self.resample_size)]
            if self.threads:
                cmd += ["--threads", str(self.threads)]
            if layout_hint:
                cmd += ["--layout", layout_hint]
            env = {**os.environ, "MPLBACKEND": "Agg"}
            log = Path(tmp) / "stderr.txt"
            with open(log, "wb") as fe:  # a file, not a pipe: a chatty child cannot fill a pipe and stall
                p = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=fe)
                killed = _watch(p, self.timeout_s, self.min_free_mb)
            err = log.read_bytes().decode("utf-8", "replace")[-2000:]
            if killed:
                raise PhotoError("digitiser_failed", f"Reading the photo was stopped ({killed}). Please try again "
                                                     "later.", status=503)
            if not dst.exists():
                why = (Path(tmp) / "out.error.txt")
                detail = why.read_text(encoding="utf-8") if why.exists() else err.strip().splitlines()[-1:] or ["?"]
                raise PhotoError("digitiser_failed", "The digitiser could not read this image.", status=422,
                                 detail=str(detail)[:300])
            return load_output(dst)


def _watch(p: subprocess.Popen, timeout_s: float, min_free_mb: float) -> str | None:
    try:
        import psutil
    except ImportError:
        psutil = None
    t0 = time.time()
    while p.poll() is None:
        if time.time() - t0 > timeout_s:
            p.kill()
            p.wait()
            return f"it took longer than {timeout_s:.0f} s"
        if psutil is not None and psutil.virtual_memory().available < min_free_mb * 1e6:
            p.kill()
            p.wait()
            return "the server ran low on memory"
        time.sleep(0.2)
    return None


class InProcessDigitiser:
    """Runs the tool in this process (the Space: torch is installed there; device "cuda" inside @spaces.GPU)."""

    def __init__(self, tool_dir: str, device: str = "cpu", resample_size: int = 3000):
        self.tool_dir, self.device, self.resample_size = tool_dir, device, resample_size
        self.name = f"open-ecg-digitizer (in process, {device}, resample {resample_size})"

    def __call__(self, rgb: np.ndarray, layout_hint: str | None = None) -> dict:
        from . import open_ecg_runner

        try:
            return open_ecg_runner.run(rgb, self.tool_dir, self.device, self.resample_size, layout_hint)
        except Exception as e:
            raise PhotoError("digitiser_failed", "The digitiser could not read this image.", status=422,
                             detail=f"{type(e).__name__}: {e}"[:300]) from None


def load_output(path: str | Path) -> dict:
    """A saved runner output (npz) back to the dict `run()` returns."""
    z = np.load(path, allow_pickle=False)
    out = {}
    for k in z.files:
        v = z[k]
        if k == "times_json":
            out["times"] = json.loads(str(v))
        elif v.ndim == 0:
            out[k] = v.item()
        else:
            out[k] = v
    return out


def digitiser_from_env():
    """CARDIOSENSE_DIGITISER = off (default) | subprocess | inprocess, with CARDIOSENSE_DIGITISER_DIR (the tool's
    checkout with its weights), CARDIOSENSE_DIGITISER_PYTHON (subprocess), CARDIOSENSE_DIGITISER_RESAMPLE (3000),
    CARDIOSENSE_DIGITISER_DEVICE (inprocess: cpu or cuda), CARDIOSENSE_DIGITISER_THREADS, _TIMEOUT."""
    mode = os.environ.get("CARDIOSENSE_DIGITISER", "off").lower()
    tool = os.environ.get("CARDIOSENSE_DIGITISER_DIR")
    if mode == "off" or not tool:
        return None
    rs = int(os.environ.get("CARDIOSENSE_DIGITISER_RESAMPLE", "3000"))
    if mode == "subprocess":
        return SubprocessDigitiser(os.environ.get("CARDIOSENSE_DIGITISER_PYTHON", sys.executable), tool, rs,
                                   int(os.environ.get("CARDIOSENSE_DIGITISER_THREADS", "0")),
                                   float(os.environ.get("CARDIOSENSE_DIGITISER_TIMEOUT", "300")))
    if mode == "inprocess":
        return InProcessDigitiser(tool, os.environ.get("CARDIOSENSE_DIGITISER_DEVICE", "cpu"), rs)
    raise ValueError(f"CARDIOSENSE_DIGITISER={mode!r}: expected off, subprocess or inprocess")


# ------------------------------------------------------------------------------------------------ geometry

def layout_family(name: str) -> str:
    """The tool's layout name -> 3x4 | 6x2 | 12x1 | 6x1 | unknown."""
    n = (name or "").lower()
    if "3x4" in n or n in ("6x4",):
        return "3x4"
    if "6x2" in n:
        return "6x2"
    if "12x1" in n:
        return "12x1"
    if "6x1" in n:
        return "6x1"
    return "unknown"


def _homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """3x3 H with H @ [x, y, 1] ~ dst for the four point pairs."""
    a, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        b += [u, v]
    h = np.linalg.solve(np.asarray(a, float), np.asarray(b, float))
    return np.append(h, 1.0).reshape(3, 3)


class Geometry:
    """Aligned-image pixels (what the tool traced on) -> pixels of the uploaded image."""

    def __init__(self, out: dict, page_w: int, page_h: int):
        self.crop_y = float(out["crop_y"])
        self.rotated = bool(out["rotated"])
        self.h0 = float(np.asarray(out["pre_rotation_hw"])[0])
        rh, rw = (float(v) for v in np.asarray(out["resampled_hw"]))
        self.sx, self.sy = page_w / rw, page_h / rh
        # torchvision's perspective(image, source -> dest): aligned = H(source pixels); invert it
        self.inv = _homography(np.asarray(out["dest_points"], float), np.asarray(out["source_points"], float))

    def __call__(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x, y = np.asarray(x, float), np.asarray(y, float) + self.crop_y
        if self.rotated:  # torch.rot90(k=3): turned point (x, y) came from (y, H0 - 1 - x)
            x, y = y, self.h0 - 1 - x
        p = self.inv @ np.vstack([x, y, np.ones_like(x)])
        return p[0] / p[2] * self.sx, p[1] / p[2] * self.sy


def _segments(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) runs of True."""
    if not mask.any():
        return []
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _decimate(xs: np.ndarray, ys: np.ndarray, n: int) -> list[list[float]]:
    if len(xs) > n:
        idx = np.unique(np.linspace(0, len(xs) - 1, n).round().astype(int))
        xs, ys = xs[idx], ys[idx]
    return [[round(float(a), 1), round(float(b), 1)] for a, b in zip(xs, ys) if math.isfinite(a) and math.isfinite(b)]


def lead_regions(out: dict) -> dict[str, list[dict]]:
    """Which traced row and which columns each canonical lead came from: {lead: [{"row", "k0", "k1", "win0",
    "win1"}]} in canonical sample indices (k: traced part, win: the layout cell it sits in)."""
    canon = np.asarray(out["canonical_uv"], float)
    lines = np.asarray(out["lines_uv"], float)
    if canon.size == 0 or lines.size == 0 or lines.shape[1] != canon.shape[1]:
        return {}
    T = canon.shape[1]
    flipped = bool(out.get("layout_flipped"))
    L = lines
    if flipped:  # as LeadIdentifier._canonicalize_lines does before assigning
        L = np.flip(lines, axis=(0, 1))
        L = np.nanmax(L) - L
    lay = json.loads(str(out.get("layout_json") or "{}"))
    cols = int(((lay.get("layout") or {}).get("cols")) or 1)
    cw = T // cols if cols else T
    res: dict[str, list[dict]] = {}
    for j, lead in enumerate(LEADS):
        fin = np.isfinite(canon[j])
        if not fin.any():
            continue
        for r in range(L.shape[0]):
            with np.errstate(invalid="ignore"):
                same = fin & (np.isclose(canon[j], L[r], atol=1e-3) | np.isclose(canon[j], -L[r], atol=1e-3))
            for k0, k1 in _segments(same):
                if k1 - k0 < max(5, MIN_SEGMENT * T):  # two leads can share a value by chance; a lead's own
                    continue                               # stretch of a row is long
                whole = (k1 - k0) > 1.2 * cw  # a rhythm strip: the whole row
                w0 = 0 if whole else (k0 // cw) * cw
                w1 = T if whole else min(T, max(w0 + cw, -(-k1 // cw) * cw))
                if w1 - w0 > cw and not whole:  # straddles cells: keep the traced part's own cells
                    w1 = min(T, -(-k1 // cw) * cw)
                row = (L.shape[0] - 1 - r) if flipped else r
                res.setdefault(lead, []).append({"row": int(row), "k0": int(k0), "k1": int(k1), "win0": int(w0),
                                                 "win1": int(w1), "flipped": flipped})
    return res


def _k_to_x(k: np.ndarray | float, out: dict, T: int, flipped: bool) -> np.ndarray:
    first, last = float(out["first"]), float(out["last"])  # in rows_px columns (aligned x - x_offset)
    k = np.asarray(k, float)
    if flipped:
        k = (T - 1) - k
    return first + k * (last - first) / max(T - 1, 1)


def overlay_and_quality(out: dict, page_w: int, page_h: int) -> dict[str, dict]:
    """Per lead: boxes and traced polylines in uploaded-image pixels, and the image quality described above."""
    geo = Geometry(out, page_w, page_h)
    canon = np.asarray(out["canonical_uv"], float)
    rows_px = np.asarray(out["rows_px"], float)
    rows_prob = np.asarray(out["rows_prob"], float)
    T = canon.shape[1] if canon.ndim == 2 else 0
    regions = lead_regions(out) if T else {}
    R = rows_px.shape[0] if rows_px.ndim == 2 else 0
    x_off = float(out.get("x_offset") or 0)
    med = np.array([np.nanmedian(rows_px[r]) if np.isfinite(rows_px[r]).any() else np.nan for r in range(R)])
    order = np.argsort(med)
    gaps = np.diff(med[order]) if R > 1 else np.array([])
    pitch = float(np.nanmedian(gaps)) if gaps.size and np.isfinite(gaps).any() else 60.0
    res = {}
    for j, lead in enumerate(LEADS):
        regs = regions.get(lead, [])
        if not regs:
            res[lead] = {"boxes": [], "traces": [], "quality": {"recovered": 0.0, "confidence": None,
                                                                "level": "not_found"}}
            continue
        boxes, traces, probs = [], [], []
        win_total, fin_total = 0, 0
        for g in regs:
            fin = np.isfinite(canon[j, g["win0"]:g["win1"]])
            win_total += fin.size
            fin_total += int(fin.sum())
            r = g["row"]
            xa0, xa1 = (v + x_off for v in sorted(_k_to_x(np.array([g["win0"], g["win1"] - 1]), out, T, g["flipped"])))
            yc = med[r] if r < R and np.isfinite(med[r]) else np.nan
            if np.isfinite(yc):
                corners_x = np.array([xa0, xa1, xa1, xa0])
                corners_y = np.array([yc - pitch / 2, yc - pitch / 2, yc + pitch / 2, yc + pitch / 2])
                bx, by = geo(corners_x, corners_y)
                boxes.append([[round(float(a), 1), round(float(b), 1)] for a, b in zip(bx, by)])
            if r < R:
                ka, kb = sorted(_k_to_x(np.array([g["k0"], g["k1"] - 1]), out, T, g["flipped"]))
                xs = np.arange(int(math.floor(ka)), int(math.ceil(kb)) + 1)
                xs = xs[(xs >= 0) & (xs < rows_px.shape[1])]
                ys = rows_px[r, xs]
                ok = np.isfinite(ys)
                if ok.any():
                    px, py = geo(xs[ok] + x_off, ys[ok])
                    traces.append(_decimate(px, py, POLYLINE_POINTS))
                    probs.append(rows_prob[r, xs[ok]])
        recovered = fin_total / win_total if win_total else 0.0
        conf = float(np.nanmedian(np.concatenate(probs))) if probs and np.concatenate(probs).size else None
        if conf is not None and not math.isfinite(conf):
            conf = None
        level = ("full" if recovered >= TRACED["full"] else "partial" if recovered >= TRACED["partial"] else
                 "little" if recovered > 0 else "not_found")
        res[lead] = {"boxes": boxes, "traces": traces,
                     "quality": {"recovered": round(recovered, 3), "confidence": None if conf is None else round(conf, 3),
                                 "level": level}}
    return res


# ------------------------------------------------------------------------------------------------ the page

def page_seconds(out: dict) -> tuple[float, float]:
    """(seconds the signal is given, seconds measured from the traced width at 25 mm/s)."""
    width_px = float(out["last"]) - float(out["first"]) + 1
    ppm = float(out.get("px_per_mm") or 0)
    measured = width_px / ppm / PAPER_MM_PER_S if ppm > 0 else float("nan")
    if not math.isfinite(measured) or SNAP_RANGE[0] <= measured <= SNAP_RANGE[1]:
        return STANDARD_SECONDS, measured
    return float(min(max(measured, 2.5), MAX_SECONDS)), measured


def labels_found(out: dict) -> bool:
    """Did the digitiser read lead labels (I, aVR, V3...) off the page? This is the same evidence the `not_ecg`
    rule already tests, reused here for one purpose only: a page with no lead labels is never told that its
    picture holds an ECG. It decides wording, never whether a page is refused - every refusal below fires on
    exactly the cut-offs it fired on before."""
    return int(out.get("n_detected") or 0) > LABELS_SEEN


def check_page(out: dict, layout_hint: str | None = None) -> None:
    """The refusals, in order: not an ECG printout, layout not recognised (not raised when the person picked the
    layout: the tool then uses the first layout of that family). Raises PhotoError."""
    rows = np.asarray(out.get("rows_px"), float)
    W = rows.shape[1] if rows.ndim == 2 and rows.size else 0
    wide = int(sum(np.isfinite(rows[r]).sum() >= MIN_ROW_WIDTH * W for r in range(rows.shape[0]))) if W else 0
    n_det = int(out.get("n_detected") or 0)
    if wide < MIN_ROWS and n_det <= LABELS_SEEN:
        raise PhotoError("not_ecg", "This doesn't look like an ECG printout: we found no ECG traces or lead labels. "
                                    "Send a photo of the whole printout, flat and in good light.", ecg_found=False)
    cost = float(out.get("layout_cost") if out.get("layout_cost") is not None else math.inf)
    if layout_hint:
        return
    if n_det <= LABELS_SEEN or not math.isfinite(cost) or cost > MAX_LAYOUT_COST:
        ecg = labels_found(out)
        raise PhotoError("layout_unknown",
                         "We found ECG traces but could not tell how the leads are arranged on the page. "
                         "Pick the layout that matches your printout." if ecg else
                         "We could not read this as an ECG printout: we found lines across the page, but no lead "
                         "labels. If it is a printout, pick its layout. If it is not, send a photo of the whole "
                         "printout, flat and in good light.",
                         layouts=list(LAYOUTS_OFFERED), ecg_found=ecg)


@dataclass
class PageReading:
    signal: np.ndarray            # [n, 12] mV at FS, NaN where not printed or not traced
    fs: float
    image: dict                   # the response's "image" block
    notes: list[str]


def read_page(page: Page, out: dict, layout_hint: str | None = None) -> PageReading:
    """Digitiser output -> signal, image block, notes. Raises PhotoError (not_ecg, layout_unknown, unreadable)."""
    check_page(out, layout_hint)
    canon = np.asarray(out["canonical_uv"], float)
    seconds, measured = page_seconds(out)
    n = int(round(seconds * FS))
    sig = resample_nan(canon.T, n) / 1000.0  # uV -> mV, [n, 12]
    sig = sig.astype(np.float32)
    notes = list(page.notes)
    try:
        leads = overlay_and_quality(out, page.width, page.height)
        read = [l for l, v in leads.items() if v["quality"]["recovered"] >= 0.5]
    except Exception:  # the overlay must never take the reading down: quality falls back to what the signal shows
        leads = {l: {"boxes": [], "traces": [], "quality": {
            "recovered": None, "confidence": None,
            "level": "not_found" if not np.isfinite(sig[:, j]).any() else "unknown"}} for j, l in enumerate(LEADS)}
        read = [l for j, l in enumerate(LEADS) if np.isfinite(sig[:, j]).sum() >= 0.5 * FS]
        notes.append("The overlay could not be drawn for this image; the signal was still read.")
    if len(read) < MIN_LEADS_READ or not np.isfinite(sig).any():
        ecg = labels_found(out)
        raise PhotoError("unreadable",
                         f"We could not read enough of the traces from this photo ({len(read)} of 12 leads). "
                         "Retake it flat, in even light, filling the frame." if ecg else
                         f"We could not read this as an ECG printout: only {len(read)} of 12 leads came out, and we "
                         "found no lead labels. If it is a printout, retake it flat, in even light, filling the "
                         "frame.",
                         reason="too_little_traced", leads={l: v["quality"] for l, v in leads.items()},
                         ecg_found=ecg)
    family = layout_family(str(out.get("layout_name", "")))
    if layout_hint:
        notes.append(f"Layout set to {layout_hint} as you chose.")
    notes.append(f"Read from {'a PDF page' if page.kind == 'pdf' else 'an image'} by Open-ECG-Digitizer; each lead "
                 "is used only where the page shows it.")
    if math.isfinite(measured) and seconds == STANDARD_SECONDS and abs(measured - seconds) > 0.3:
        notes.append(f"The traced width measures {measured:.1f} s at 25 mm/s; read as a standard {seconds:g} s page.")
    elif seconds != STANDARD_SECONDS:
        notes.append(f"The traced width measures {measured:.1f} s at 25 mm/s (not a standard 10 s page).")
    missing = [l for l, v in leads.items() if v["quality"]["level"] == "not_found"]
    if missing:
        notes.append(f"Not found on the page: {', '.join(missing)}.")
    image = {
        "width": page.width, "height": page.height, "kind": page.kind,
        "layout": family, "layout_detail": {"tool_layout": str(out.get("layout_name")),
                                            "matching_cost": _num(out.get("layout_cost")),
                                            "lead_labels_found": int(out.get("n_detected") or 0),
                                            "picked_by_person": layout_hint},
        "rotation": {"turned_90": bool(out.get("rotated")), "upside_down": bool(out.get("layout_flipped")),
                     "perspective_corrected": True},
        "scale": {"px_per_mm": _num(out.get("px_per_mm"), 3), "mm_per_s": PAPER_MM_PER_S, "mm_per_mV": 10.0,
                  "seconds": seconds, "measured_seconds": _num(measured, 2)},
        "leads": {l: {"boxes": v["boxes"], "traces": v["traces"]} for l, v in leads.items()},
        "quality": {"what": "how much of each lead the digitiser traced, from its own outputs: recovered = fraction "
                            "of the lead's printed window traced; confidence = median segmentation probability "
                            "under the traced points. NOT accuracy and not a doubt about the reading: on 288 "
                            "leads of 24 real pages, confidence did not track the digitisation error (Spearman "
                            "-0.18 with per-lead SNR).",
                    "levels": {"full": f"recovered >= {TRACED['full']}", "partial": f"recovered >= {TRACED['partial']}",
                               "little": "less", "not_found": "nothing traced"},
                    "accuracy_by_image_kind": PHOTO_ACCURACY,
                    "leads": {l: v["quality"] for l, v in leads.items()}},
        "digitiser": {"tool": "Open-ECG-Digitizer", "commit": str(out.get("commit") or "345f44e"),
                      "licence": "CC BY-SA 4.0", "seconds": _num(out.get("seconds"), 2),
                      "device": out.get("device")},
    }
    return PageReading(signal=sig, fs=FS, image=image, notes=notes)


def _num(v, nd: int = 4):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return round(f, nd) if math.isfinite(f) else None


_LOCK = threading.Lock()


def digitise(digitiser, page: Page, layout_hint: str | None = None) -> dict:
    """One image at a time per process (memory)."""
    with _LOCK:
        return digitiser(page.rgb, layout_hint)


# ------------------------------------------------------------------------------------------------ for tests and demos

GE_3X4_1R = {"layout": {"rows": 3, "cols": 4},
             "leads": [["I", "aVR", "V1", "V4"], ["II", "aVL", "V2", "V5"], ["III", "aVF", "V3", "V6"],
                       ["II", "II", "II", "II"]], "rhythm_leads": [], "total_rows": 4}


def synthetic_output(signal: np.ndarray, fs: float, width: int = 2376, height: int = 1680, T: int = 4000,
                     px_per_mm: float = 8.0, x0_mm: float = 20.0, row_mm=(70.0, 105.0, 140.0, 175.0)) -> dict:
    """A digitiser output in the runner's format, built from a known signal ([n, 12] mV, 10 s) laid out as a
    3x4 + II page the way `render.render_printout` draws it (same millimetres): what the real tool would return
    for a perfect read. The geometry is the identity (no perspective, no turn), so overlay pixels are page pixels."""
    n = signal.shape[0]
    t = np.linspace(0, n - 1, T)
    idx = np.clip(np.round(t).astype(int), 0, n - 1)
    full = signal[idx].T.astype(np.float64) * 1000.0  # [12, T] uV
    rows_leads = GE_3X4_1R["leads"]
    lines = np.full((4, T), np.nan)
    canon = np.full((12, T), np.nan)
    cw = T // 4
    for r, row in enumerate(rows_leads):
        for c, lead in enumerate(row):
            a, b = c * cw, (c + 1) * cw if c < 3 else T
            j = LEADS.index(lead)
            lines[r, a:b] = full[j, a:b]
            canon[j, a:b] = full[j, a:b]
    x_first = x0_mm * px_per_mm
    x_last = (x0_mm + 250.0) * px_per_mm
    W = int(math.ceil(x_last)) + 1
    xs = np.arange(W)
    rows_px = np.full((4, W), np.nan)
    k_of_x = (xs - x_first) / (x_last - x_first) * (T - 1)
    inside = (k_of_x >= 0) & (k_of_x <= T - 1)
    for r in range(4):
        k = np.clip(np.round(k_of_x).astype(int), 0, T - 1)
        rows_px[r, inside] = row_mm[r] * px_per_mm - lines[r, k[inside]] / 1000.0 * 10.0 * px_per_mm
    corners = np.array([[0, 0], [width, 0], [width, height], [0, height]], float)
    return {"canonical_uv": canon.astype(np.float32), "lines_uv": lines.astype(np.float32),
            "rows_px": rows_px.astype(np.float32), "rows_prob": np.where(np.isfinite(rows_px), 0.8, np.nan).astype(np.float32),
            "x_offset": 0, "source_points": corners, "dest_points": corners.copy(),
            "resampled_hw": np.array([height, width]), "pre_rotation_hw": np.array([height, width]), "rotated": False,
            "crop_y": 0, "aligned_hw": np.array([height, width]), "first": int(round(x_first)),
            "last": int(round(x_last)), "px_per_mm": px_per_mm, "layout_name": "3x4+1R", "layout_cost": 0.05,
            "layout_flipped": False, "n_detected": 11, "rows_in_layout": 4, "layout_json": json.dumps(GE_3X4_1R),
            "seconds": 0.0, "device": "synthetic", "commit": "synthetic", "times": {}}
