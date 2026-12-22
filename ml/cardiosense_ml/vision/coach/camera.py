"""Photograph a drawn page (page.py) the way people do: paper damage, pose, light, focus, resolution, compression.

`shoot` returns the camera frame, where the 12-lead block landed, and every amount used. Each damage type has a
severity in [0, 1]; 0 = absent. The ranges cover plan B3.2: glare, shadow, creases, crumpling, curl, perspective up to
30 degrees, sideways and upside-down pages, distance, cut edges, defocus, motion blur, low light, a monitor's moire,
handwriting over the traces, stains and WhatsApp-style recompression.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .page import PX_PER_MM, Page

DAMAGES = ("perspective", "tilt", "far", "cut", "glare", "shadow", "lowlight", "defocus", "motion", "crumple",
           "fold", "curl", "stain", "handwriting", "moire", "jpeg", "lowres")
P_ON = {"perspective": 0.55, "tilt": 0.5, "far": 0.35, "cut": 0.10, "glare": 0.30, "shadow": 0.45, "lowlight": 0.22,
        "defocus": 0.30, "motion": 0.18, "crumple": 0.20, "fold": 0.25, "curl": 0.25, "stain": 0.08,
        "handwriting": 0.15, "moire": 0.08, "jpeg": 0.45, "lowres": 0.30}
P_CLEAN = 0.12                   # a flat scan or screenshot: none of the above
P_TURNED = 0.12                  # sideways or upside down (90, 180 or 270 degrees)
MAX_TILT_DEG = 30.0


@dataclass
class Shot:
    rgb: np.ndarray              # the camera frame, uint8
    block: np.ndarray            # [4, 2] frame px, the page's TL, TR, BR, BL of the 12-lead block
    page_quad: np.ndarray        # [4, 2] frame px, corners of the sheet
    turn: int                    # how far the page's "up" is turned clockwise in the frame: 0 | 90 | 180 | 270
    severity: dict = field(default_factory=dict)
    amounts: dict = field(default_factory=dict)


def draw_severities(rng: np.random.Generator) -> dict[str, float]:
    if rng.random() < P_CLEAN:
        return {d: 0.0 for d in DAMAGES}
    # Beta(1.3, 1.6): mild and middling amounts most often, both ends present
    return {d: float(rng.beta(1.3, 1.6)) if rng.random() < P_ON[d] else 0.0 for d in DAMAGES}


def smooth_noise(h: int, w: int, cell: float, rng, octaves: int = 1) -> np.ndarray:
    """[h, w] float32 noise in about [-1, 1], features `cell` pixels wide."""
    out = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        c = max(2.0, cell / 2 ** o)
        g = rng.standard_normal((max(2, int(h / c) + 2), max(2, int(w / c) + 2))).astype(np.float32)
        out += amp * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
        tot += amp
        amp *= 0.5
    return np.clip(out / (tot * 1.6), -1.5, 1.5)


def background(h: int, w: int, rng) -> np.ndarray:
    kind = rng.choice(["plain", "wood", "cloth", "desk", "dark"], p=[0.25, 0.3, 0.15, 0.2, 0.1])
    base = np.array(rng.integers(60, 235, 3), np.float32)
    if kind == "dark":
        base = np.array(rng.integers(8, 60, 3), np.float32)
    if kind == "wood":
        base = np.array([rng.uniform(90, 200), 0, 0], np.float32)
        base[1], base[2] = base[0] * rng.uniform(0.68, 0.85), base[0] * rng.uniform(0.4, 0.65)
    sh, sw = h // 4 + 1, w // 4 + 1
    tex = smooth_noise(sh, sw, 60, rng, 3)
    if kind == "wood":
        rows = smooth_noise(sh, 8, 3, rng, 2)
        tex = 0.4 * tex + cv2.resize(rows, (sw, sh), interpolation=cv2.INTER_LINEAR)
        if rng.random() < 0.5:
            tex = cv2.resize(tex.T, (sw, sh))
    elif kind == "cloth":
        tex = tex * 0.5 + 0.5 * rng.standard_normal((sh, sw)).astype(np.float32)
    im = base[None, None] * (1 + float(rng.uniform(0.04, 0.16)) * tex[..., None])
    im = cv2.resize(im, (w, h), interpolation=cv2.INTER_LINEAR)
    if kind in ("desk", "wood") and rng.random() < 0.5:  # another sheet, a book, a pen
        for _ in range(int(rng.integers(1, 4))):
            c = np.array([rng.uniform(0, w), rng.uniform(0, h)])
            box = cv2.boxPoints(((float(c[0]), float(c[1])), (float(rng.uniform(0.03, 0.5) * w),
                                                                 float(rng.uniform(0.02, 0.5) * h)),
                                 float(rng.uniform(0, 90))))
            cv2.fillConvexPoly(im, box.astype(np.int32), [float(v) for v in rng.integers(10, 250, 3)], cv2.LINE_AA)
    return np.clip(im, 0, 255).astype(np.float32)


def _pose(page_w: float, page_h: float, fw: int, fh: int, sev: dict, turn: int, rng) -> tuple[np.ndarray, dict]:
    """Homography page px -> frame px from a pinhole camera over a tilted sheet."""
    f = 0.85 * max(fw, fh)
    d = rng.uniform(0, 2 * np.pi)
    a = np.deg2rad(MAX_TILT_DEG * sev["perspective"])
    ax, ay = a * np.sin(d), a * np.cos(d)
    roll = np.deg2rad(turn + (rng.choice([-1, 1]) * 14.0 * sev["tilt"]))
    cx, sx, cy, sy, cz, sz = np.cos(ax), np.sin(ax), np.cos(ay), np.sin(ay), np.cos(roll), np.sin(roll)
    R = (np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
         @ np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]))
    corners = np.array([(-page_w / 2, -page_h / 2, 0), (page_w / 2, -page_h / 2, 0), (page_w / 2, page_h / 2, 0),
                        (-page_w / 2, page_h / 2, 0)], float)
    # the sheet's larger share of the frame: 0.97 when close, down to 0.35 when far; over 1 = edges cut
    share = 0.97 - 0.62 * sev["far"] - rng.uniform(0, 0.08)
    if sev["cut"] > 0:
        share = 1.02 + 0.35 * sev["cut"]

    def project(z: float) -> np.ndarray:
        q = corners @ R.T + [0, 0, z]
        return q[:, :2] / q[:, 2:] * f

    lo, hi = 0.3 * max(page_w, page_h), 60 * max(page_w, page_h)
    for _ in range(50):                                       # bisection on the distance
        z = 0.5 * (lo + hi)
        e = np.ptp(project(z), axis=0) / [fw, fh]
        lo, hi = (z, hi) if e.max() > share else (lo, z)
    p = project(hi)
    e = np.ptp(p, axis=0)
    slack = np.maximum(0, np.array([fw, fh]) - e) / 2
    shift = np.array([rng.uniform(-1, 1), rng.uniform(-1, 1)]) * (slack * rng.uniform(0, 1) + 0.02 * fw * (share > 1))
    if sev["cut"] > 0:
        shift += rng.choice([-1, 1], 2) * np.array([fw, fh]) * 0.12 * sev["cut"]
    p = p - (p.min(0) + p.max(0)) / 2 + [fw / 2, fh / 2] + shift
    src = np.array([(0, 0), (page_w, 0), (page_w, page_h), (0, page_h)], np.float32)
    H = cv2.getPerspectiveTransform(src, p.astype(np.float32))
    return H, {"share": float(e.max() / max(fw, fh)), "angle_deg": float(np.rad2deg(a)),
               "roll_deg": float(np.rad2deg(roll) - turn)}


def _paper_field(page: np.ndarray, sev: dict, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """At 1/8 page resolution: shading (multiplier) and the sideways displacement (page px) of a bent sheet."""
    h, w = page.shape[0] // 8 + 1, page.shape[1] // 8 + 1
    shade = np.ones((h, w), np.float32)
    dx, dy = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if sev["crumple"] > 0:  # facets: random planes inside Voronoi cells, shaded by their slope
        k = int(rng.integers(40, 160))
        pts = np.stack([rng.uniform(0, w, k), rng.uniform(0, h, k)], 1).astype(np.float32)
        slope = rng.standard_normal((k, 2)).astype(np.float32)
        best, who = np.full((h, w), np.inf, np.float32), np.zeros((h, w), np.int32)
        for i, (px, py) in enumerate(pts):
            dd = (xx - px) ** 2 + (yy - py) ** 2
            m = dd < best
            best[m], who[m] = dd[m], i
        light = rng.standard_normal(2)
        light /= np.linalg.norm(light)
        fac = (slope @ light)[who].astype(np.float32)
        shade *= 1 + sev["crumple"] * 0.22 * cv2.GaussianBlur(fac, (0, 0), 1.2)
        sm = cv2.GaussianBlur(slope[who].astype(np.float32), (0, 0), 5)
        dx += sev["crumple"] * 14 * sm[..., 0]
        dy += sev["crumple"] * 14 * sm[..., 1]
    if sev["fold"] > 0:
        for _ in range(int(rng.integers(1, 4))):
            ang = rng.choice([0, np.pi / 2]) + rng.normal(0, 0.08)
            nx, ny = np.cos(ang), np.sin(ang)
            c = rng.uniform(0.25, 0.75) * (w * abs(nx) + h * abs(ny))
            d = xx * nx + yy * ny - c
            side = rng.choice([-1, 1])
            shade *= 1 + sev["fold"] * 0.18 * side * np.tanh(d / 6)
            shade *= 1 - sev["fold"] * 0.45 * np.exp(-(d / 1.6) ** 2)
            dy += sev["fold"] * 10 * np.exp(-np.abs(d) / 25) * ny
            dx += sev["fold"] * 10 * np.exp(-np.abs(d) / 25) * nx
    if sev["curl"] > 0:  # a sheet bowed along one axis: lines bend and one side darkens
        t = (xx / w) if rng.random() < 0.6 else (yy / h)
        bow = 4 * t * (1 - t)
        u = (yy / h - 0.5) if rng.random() < 0.5 else (xx / w - 0.5)
        dy += sev["curl"] * 60 * bow * (0.4 + u)
        shade *= 1 + sev["curl"] * 0.25 * (t - 0.5) * rng.choice([-1, 1])
    return np.clip(shade, 0.15, 1.6), dx, dy


def _scribble(im: np.ndarray, sev: float, rng) -> None:
    h, w = im.shape[:2]
    for _ in range(1 + int(sev * 6)):
        c = np.array([rng.uniform(0.05, 0.9) * w, rng.uniform(0.05, 0.95) * h])
        pts = [c]
        step = rng.uniform(8, 30)
        v = np.array([rng.uniform(0.3, 1), 0.0]) * step
        for k in range(int(rng.integers(12, 60))):
            v = v * 0.7 + rng.normal(0, step * 0.8, 2) + [step * 0.3, 0]
            pts.append(pts[-1] + v)
        colour = [(20, 30, 140), (15, 15, 15), (170, 20, 30)][int(rng.integers(0, 3))]
        cv2.polylines(im, [np.array(pts, np.int32)], False, colour, int(rng.integers(3, 7)), cv2.LINE_AA)


def _stain(im: np.ndarray, sev: float, rng) -> np.ndarray:
    h, w = im.shape[:2]
    m = np.zeros((h // 8 + 1, w // 8 + 1), np.float32)
    for _ in range(1 + int(sev * 5)):
        cv2.circle(m, (int(rng.uniform(0, m.shape[1])), int(rng.uniform(0, m.shape[0]))),
                   int(rng.uniform(8, 60)), float(rng.uniform(0.3, 1)), -1)
    m *= 1 + 0.5 * smooth_noise(*m.shape, 12, rng)
    m = cv2.resize(cv2.GaussianBlur(m, (0, 0), 2.5), (w, h))
    colour = np.array([rng.uniform(0.6, 0.85), rng.uniform(0.45, 0.7), rng.uniform(0.2, 0.5)], np.float32)
    return np.clip(im * (1 - np.clip(m, 0, 1)[..., None] * sev * (1 - colour)), 0, 255).astype(np.uint8)


def _light(h: int, w: int, sev: dict, quad: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    """(multiplier [h, w], added glare [h, w]) computed at 1/8 scale."""
    hh, ww = h // 8 + 1, w // 8 + 1
    yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
    a = rng.uniform(0, 2 * np.pi)
    mul = 1 + float(rng.uniform(0, 0.18)) * ((xx / ww - 0.5) * np.cos(a) + (yy / hh - 0.5) * np.sin(a))
    if sev["shadow"] > 0:  # a hand, a head or the phone itself: a soft-edged blob or half-plane
        m = np.zeros((hh, ww), np.float32)
        if rng.random() < 0.5:
            c = np.array([rng.uniform(0.2, 0.8) * ww, rng.uniform(0.2, 0.8) * hh])
            nrm = np.array([np.cos(a), np.sin(a)])
            m = (((xx - c[0]) * nrm[0] + (yy - c[1]) * nrm[1]) > 0).astype(np.float32)
        else:
            k = int(rng.integers(4, 8))
            th = np.sort(rng.uniform(0, 2 * np.pi, k))
            r = rng.uniform(0.2, 0.55, k) * max(hh, ww)
            c = np.array([rng.uniform(0, 1) * ww, rng.uniform(0, 1) * hh])
            poly = np.stack([c[0] + r * np.cos(th), c[1] + r * np.sin(th)], 1).astype(np.int32)
            cv2.fillPoly(m, [poly], 1.0)
        m = cv2.GaussianBlur(m, (0, 0), float(rng.uniform(0.8, 18)))
        mul *= 1 - (0.15 + 0.6 * sev["shadow"]) * m
    add = np.zeros((hh, ww), np.float32)
    if sev["glare"] > 0:  # a lamp or window mirrored on the sheet, somewhere on the page
        for _ in range(int(rng.integers(1, 3))):
            u, v = rng.uniform(0.1, 0.9, 2)
            c = (quad[0] * (1 - u) + quad[1] * u) * (1 - v) + (quad[3] * (1 - u) + quad[2] * u) * v
            size = (0.04 + 0.22 * sev["glare"]) * np.linalg.norm(quad[1] - quad[0])
            sx, sy, t = size / 8 * rng.uniform(0.6, 2.2), size / 8 * rng.uniform(0.4, 1), rng.uniform(0, np.pi)
            px, py = xx - c[0] / 8, yy - c[1] / 8
            r2 = ((px * np.cos(t) + py * np.sin(t)) / sx) ** 2 + ((-px * np.sin(t) + py * np.cos(t)) / sy) ** 2
            add += (90 + 330 * sev["glare"]) * np.exp(-0.5 * r2 ** rng.choice([1.0, 1.6]))
    return (cv2.resize(np.clip(mul, 0.03, 1.5), (w, h)), cv2.resize(np.clip(add, 0, 600), (w, h)))


def _disk(r: float) -> np.ndarray:
    n = int(np.ceil(r)) * 2 + 1
    yy, xx = np.mgrid[:n, :n] - n // 2
    k = np.clip(r + 0.5 - np.hypot(xx, yy), 0, 1).astype(np.float32)
    return k / k.sum()


def _streak(length: float, angle: float) -> np.ndarray:
    n = int(np.ceil(length)) | 1
    k = np.zeros((n, n), np.float32)
    c = n // 2
    d = np.array([np.cos(angle), np.sin(angle)]) * length / 2
    cv2.line(k, (int(round(c - d[0])), int(round(c - d[1]))), (int(round(c + d[0])), int(round(c + d[1]))), 1.0, 1,
             cv2.LINE_AA)
    return k / max(k.sum(), 1e-6)


FRAME_SIDES = (1280, 1600, 1920, 2560, 3000)


def shoot(page: Page, rng: np.random.Generator, sev: dict | None = None, long_side: int | None = None) -> Shot:
    sev = {**{d: 0.0 for d in DAMAGES}, **(sev if sev is not None else draw_severities(rng))}
    clean = not any(sev.values())
    long_side = int(long_side or rng.choice(FRAME_SIDES, p=[0.15, 0.2, 0.3, 0.2, 0.15]))
    short = int(long_side * float(rng.choice([3 / 4, 9 / 16], p=[0.65, 0.35])))
    turn = 0
    if not clean and rng.random() < P_TURNED:
        turn = int(rng.choice([90, 180, 270], p=[0.4, 0.2, 0.4]))
    portrait = (turn in (90, 270)) or (not clean and rng.random() < 0.15)
    fw, fh = (short, long_side) if portrait else (long_side, short)
    sheet = page.rgb.copy()
    ph, pw = sheet.shape[:2]
    if clean:  # a scan or screenshot: the sheet is the whole picture
        scale = long_side / pw
        rgb = cv2.resize(sheet, (long_side, int(ph * scale)), interpolation=cv2.INTER_AREA)
        if rng.random() < 0.5:
            rgb = _jpeg(rgb, int(rng.integers(75, 96)))
        q = np.array([(0, 0), (pw, 0), (pw, ph), (0, ph)], float) * scale
        return Shot(rgb, page.block * scale, q, 0, sev, {"px_per_mm": PX_PER_MM * scale, "clean": True})
    if sev["handwriting"] > 0:
        _scribble(sheet, sev["handwriting"], rng)
    if sev["stain"] > 0:
        sheet = _stain(sheet, sev["stain"], rng)
    H, amounts = _pose(pw, ph, fw, fh, sev, turn, rng)
    Hi = np.linalg.inv(H)
    yy, xx = np.mgrid[0:fh, 0:fw].astype(np.float32)
    den = Hi[2, 0] * xx + Hi[2, 1] * yy + Hi[2, 2]
    mx = ((Hi[0, 0] * xx + Hi[0, 1] * yy + Hi[0, 2]) / den).astype(np.float32)
    my = ((Hi[1, 0] * xx + Hi[1, 1] * yy + Hi[1, 2]) / den).astype(np.float32)
    shade, dx, dy = _paper_field(sheet, sev, rng)
    quad = cv2.perspectiveTransform(np.array([[(0, 0), (pw, 0), (pw, ph), (0, ph)]], np.float32), H)[0].astype(float)
    block = cv2.perspectiveTransform(page.block[None].astype(np.float32), H)[0].astype(float)
    if dx.any() or dy.any():
        mx8, my8 = mx / 8, my / 8
        ddx = cv2.remap(dx, mx8, my8, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        ddy = cv2.remap(dy, mx8, my8, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mx, my = mx + ddx, my + ddy
    # shrink the sheet first when the frame is much smaller, so the warp does not alias fine lines
    ppx = float(np.linalg.norm(quad[1] - quad[0])) / pw
    pre = 1.0
    if ppx < 0.75:
        pre = float(max(ppx * 1.2, 0.1))
        sheet = cv2.resize(sheet, (int(pw * pre), int(ph * pre)), interpolation=cv2.INTER_AREA)
    warped = cv2.remap(sheet, mx * pre, my * pre, cv2.INTER_LINEAR, borderValue=(0, 0, 0)).astype(np.float32)
    inside = ((mx >= 0) & (mx <= pw - 1) & (my >= 0) & (my <= ph - 1)).astype(np.float32)
    inside = cv2.GaussianBlur(inside, (0, 0), 0.8)
    shade_f = cv2.remap(shade, mx / 8, my / 8, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    warped *= shade_f[..., None]
    if sev["moire"] > 0:  # the page on a monitor: its pixel lattice, sampled by the camera, beats into bands
        p = float(pw / rng.uniform(1200, 1900))
        lat = 1 + sev["moire"] * 0.35 * (np.cos(2 * np.pi * mx / p) + 0.6 * np.cos(2 * np.pi * my / p)) / 1.6
        warped *= lat[..., None]
        warped *= np.array([rng.uniform(0.85, 1), rng.uniform(0.92, 1), rng.uniform(1, 1.12)], np.float32)
    im = background(fh, fw, rng)
    drop = cv2.GaussianBlur(inside, (0, 0), max(2.0, fw / 250))  # the sheet's own soft shadow
    im *= (1 - 0.35 * drop)[..., None]
    im = im * (1 - inside[..., None]) + warped * inside[..., None]
    mul, add = _light(fh, fw, sev, quad, rng)
    warm = np.array([rng.uniform(0.88, 1.08), 1.0, rng.uniform(0.82, 1.08)], np.float32)
    im = im * (mul[..., None] * warm) + add[..., None]
    gain = rng.uniform(0.82, 1.05)
    if sev["lowlight"] > 0:
        gain *= 1 - 0.85 * sev["lowlight"]
    im *= gain
    if sev["defocus"] > 0:
        r = 0.4 + sev["defocus"] * 0.0035 * long_side          # blur circle up to about 0.35% of the frame
        im = cv2.filter2D(im, -1, _disk(r), borderType=cv2.BORDER_REPLICATE)
        amounts["defocus_px"] = float(r)
    if sev["motion"] > 0:
        L = 1.5 + sev["motion"] * 0.010 * long_side
        im = cv2.filter2D(im, -1, _streak(L, rng.uniform(0, np.pi)), borderType=cv2.BORDER_REPLICATE)
        amounts["motion_px"] = float(L)
    noise = 1.0 + 2.5 * rng.random() + 14 * sev["lowlight"]
    g = rng.standard_normal((fh // 2 + 1, fw // 2 + 1, 3)).astype(np.float32) * noise  # sensor noise after denoising
    im += cv2.resize(g, (fw, fh), interpolation=cv2.INTER_LINEAR)
    if sev["lowlight"] > 0 and rng.random() < 0.6:            # the phone brightens the dark picture, noise and all
        im *= min(3.5, 0.8 / max(gain, 0.05))
    rgb = np.clip(im, 0, 255).astype(np.uint8)
    if sev["lowres"] > 0:
        k = 1 - 0.6 * sev["lowres"]
        rgb = cv2.resize(rgb, (max(320, int(fw * k)), max(320, int(fh * k))), interpolation=cv2.INTER_AREA)
        kx, ky = rgb.shape[1] / fw, rgb.shape[0] / fh
        quad, block = quad * [kx, ky], block * [kx, ky]
        amounts["lowres"] = float(k)
    if sev["jpeg"] > 0:
        rgb = _jpeg(rgb, int(88 - 66 * sev["jpeg"]))
    ppm = PX_PER_MM * np.linalg.norm(quad[1] - quad[0]) / pw
    return Shot(rgb, block, quad, turn, sev, {**amounts, "px_per_mm": float(ppm), "clean": False})


def _jpeg(rgb: np.ndarray, q: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1].copy()


def empty_scene(rng: np.random.Generator) -> np.ndarray:
    """A frame with no ECG on it: a desk, a text page, ruled or blank graph paper, a photo-like blur."""
    long_side = int(rng.choice((1280, 1600, 1920)))
    short = int(long_side * 0.75)
    fw, fh = (long_side, short) if rng.random() < 0.6 else (short, long_side)
    im = background(fh, fw, rng)
    kind = rng.choice(["desk", "text", "graph", "shapes"], p=[0.25, 0.35, 0.25, 0.15])
    if kind in ("text", "graph"):
        s = PX_PER_MM * 0.6
        W, H = int(297 * s), int(210 * s)
        if rng.random() < 0.5:
            W, H = H, W
        sheet = np.full((H, W, 3), 250, np.uint8)
        if kind == "graph":
            c = [int(v) for v in rng.integers(90, 220, 3)]
            step = rng.uniform(4, 8) * s
            for x in np.arange(0, W, step):
                cv2.line(sheet, (int(x), 0), (int(x), H), c, 1)
            for y in np.arange(0, H, step):
                cv2.line(sheet, (0, int(y)), (W, int(y)), c, 1)
        else:
            y = 12 * s
            while y < H - 10 * s:
                if rng.random() < 0.9:
                    words = "".join(chr(int(rng.integers(97, 123))) if rng.random() < 0.83 else " " for _ in
                                    range(int(rng.integers(20, 80))))
                    cv2.putText(sheet, words, (int(8 * s), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1,
                                cv2.LINE_AA)
                y += rng.uniform(5, 9) * s
        sev = draw_severities(rng)
        H_, _ = _pose(W, H, fw, fh, sev, int(rng.choice([0, 90, 180, 270])), rng)
        m = cv2.warpPerspective(np.ones((H, W), np.float32), H_, (fw, fh))
        w_ = cv2.warpPerspective(sheet, H_, (fw, fh)).astype(np.float32)
        im = im * (1 - m[..., None]) + w_ * m[..., None]
    elif kind == "shapes":
        for _ in range(int(rng.integers(2, 12))):
            cv2.ellipse(im, (int(rng.uniform(0, fw)), int(rng.uniform(0, fh))),
                        (int(rng.uniform(20, fw / 3)), int(rng.uniform(20, fh / 3))), float(rng.uniform(0, 180)), 0,
                        360, [float(v) for v in rng.integers(0, 255, 3)], -1, cv2.LINE_AA)
        im = cv2.GaussianBlur(im, (0, 0), float(rng.uniform(0.5, 8)))
    quad = np.array([(0, 0), (fw, 0), (fw, fh), (0, fh)], float)
    sev = draw_severities(rng)
    mul, add = _light(fh, fw, sev, quad, rng)
    im = im * mul[..., None] + add[..., None] * 0.5 + rng.standard_normal((fh, fw, 1)).astype(np.float32) * 3
    return _jpeg(np.clip(im, 0, 255).astype(np.uint8), int(rng.integers(50, 95)))
