"""Training, export and evaluation of the coach model (called by ml/kaggle/job_coach_train.py, whose docstring holds
the rules). Torch and ONNX Runtime; not imported by the product."""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from . import net, study
from .layouts import CLASSES, LAYOUTS

BATCH = 128
EMA = 0.998
REAL_REPEAT = 3


class Data:
    """Every picture of the study in memory: inputs, labels, who it is. Index arrays pick the splits."""

    def __init__(self, meta: list[dict], frame: np.ndarray, detail: np.ndarray):
        self.meta, self.frame, self.detail = meta, frame, detail
        self.keys = [m["key"] for m in meta]
        n = len(meta)
        self.layout = np.array([CLASSES.index(LAYOUTS[m["layout_name"]].cls) if m["layout_name"] != "none" else
                                CLASSES.index("none") for m in meta])
        self.has_page = (self.layout != CLASSES.index("none")).astype(np.float32)
        # real pictures have no drawn corners: they never train corners or turn
        self.drawn = np.array([m["source"] == "renders" for m in meta], np.float32)
        self.turn = np.array([net.TURNS.index(m.get("turn") or 0) for m in meta])
        self.quad = np.full((n, 8), 0.5, np.float32)
        self.snr = np.full((n, 12), np.nan, np.float32)
        self.page = np.full(n, np.nan)
        for i, m in enumerate(meta):
            if m.get("block"):
                self.quad[i] = np.asarray(m["block"], np.float32).reshape(8)
            if m.get("snr"):
                self.snr[i] = [np.nan if v is None else v for v in m["snr"]]
                self.page[i] = m["page_snr"] if m["page_snr"] is not None else np.nan

    def pick(self, **want) -> np.ndarray:
        labelled = want.pop("labelled", None)
        ok = np.ones(len(self.meta), bool)
        for k, v in want.items():
            ok &= np.array([m[k] == v for m in self.meta])
        if labelled:
            ok &= np.isfinite(self.page)
        return np.flatnonzero(ok)

    def summary(self) -> dict:
        from collections import Counter

        c = Counter((m["source"], m["split"], "labelled" if np.isfinite(p) else m.get("role", "unlabelled"))
                    for m, p in zip(self.meta, self.page))
        return {" / ".join(k): v for k, v in sorted(c.items())}


def load(root: str) -> Data:
    labels = {}
    for p in glob.glob(f"{root}/**/labels.jsonl", recursive=True):
        for ln in open(p):
            r = json.loads(ln)
            labels[r["key"]] = r
    meta, fr, de = [], [], []
    for ix in sorted(glob.glob(f"{root}/**/renders_*/index.jsonl", recursive=True)):
        d = Path(ix).parent
        rows = [json.loads(ln) for ln in open(ix)]
        meta += [{**r, "snr": None} | _lab(labels, r["key"]) for r in rows]
        fr.append(np.load(d / "inputs_frame.npy"))
        de.append(np.load(d / "inputs_detail.npy"))
        assert len(rows) == len(fr[-1]) == len(de[-1]), ix
    for it in sorted(glob.glob(f"{root}/**/labels_real/items.jsonl", recursive=True)):
        d = Path(it).parent
        rows = [json.loads(ln) for ln in open(it)]
        assert [r["key"] for r in rows] == json.load(open(d / "keys.json"))
        meta += [{**r, "role": "label"} | _lab(labels, r["key"]) for r in rows]
        fr.append(np.load(d / "inputs_frame.npy"))
        de.append(np.load(d / "inputs_detail.npy"))
    assert len({m["key"] for m in meta}) == len(meta), "a picture appears twice"
    return Data(meta, np.concatenate(fr), np.concatenate(de))


def _lab(labels: dict, key: str) -> dict:
    r = labels.get(key)
    return {"snr": r["snr"], "page_snr": r["page_snr"]} if r else {"snr": None, "page_snr": None}


# ------------------------------------------------------------------------------------------------ training

def _batch(d: Data, idx, device, rng, augment: bool):
    import torch
    import torch.nn.functional as F

    f = torch.from_numpy(d.frame[idx]).to(device).permute(0, 3, 1, 2).float() / 255
    e = torch.from_numpy(d.detail[idx]).to(device)[:, None].float() / 255
    q = torch.from_numpy(d.quad[idx]).to(device)
    if augment:
        n = len(idx)
        u = lambda lo, hi, *s: torch.empty(n, *s, 1, 1, device=device).uniform_(lo, hi)  # noqa: E731
        gain, lift = u(0.8, 1.2, 1), u(-0.08, 0.08, 1)
        f = f * gain * u(0.92, 1.08, 3) + lift
        e = e * gain + lift
        f = f + torch.randn_like(f) * u(0, 0.02, 1)
        z, tx, ty = (torch.empty(n, device=device).uniform_(*r) for r in ((0.94, 1.06), (-0.06, 0.06), (-0.06, 0.06)))
        th = torch.zeros(n, 2, 3, device=device)                  # output -> input, in -1..1 coordinates
        th[:, 0, 0] = th[:, 1, 1] = 1 / z
        th[:, 0, 2], th[:, 1, 2] = -2 * tx / z, -2 * ty / z
        f = F.grid_sample(f - 114 / 255, F.affine_grid(th, f.shape, align_corners=False), align_corners=False) + 114 / 255
        p = q.view(n, 4, 2)
        q = ((p - 0.5) * z[:, None, None] + 0.5 + torch.stack([tx, ty], 1)[:, None]).reshape(n, 8)
        f, e = f.clamp(0, 1), e.clamp(0, 1)
    b = {"layout": torch.from_numpy(d.layout[idx]).to(device), "turn": torch.from_numpy(d.turn[idx]).to(device),
         "quad": q, "has_page": torch.from_numpy(d.has_page[idx] * d.drawn[idx]).to(device),
         "snr": torch.from_numpy(d.snr[idx]).to(device)}
    return f, e, b


def predict_torch(model, d: Data, idx, device) -> dict[str, np.ndarray]:
    import torch

    model.eval()
    out = []
    with torch.no_grad(), torch.autocast("cuda", enabled=device != "cpu"):
        for k in range(0, len(idx), 256):
            f, e, _ = _batch(d, idx[k:k + 256], device, None, False)
            out.append([o.float().cpu().numpy() for o in model(f, e)])
    return dict(zip(("layout", "turn", "quad", "snr"), (np.concatenate(o) for o in zip(*out))))


def validation_score(d: Data, predict) -> dict:
    """V of the pre-registration, and its two halves."""
    res = {}
    for name, src in (("renders", "renders"), ("D0", "D0")):
        i = d.pick(source=src, split="val", labelled=True)
        p = predict(i)
        res[name] = study.spearman(net.page_score(p["layout"], p["snr"]), d.page[i])
    res["V"] = (res["renders"] + res["D0"]) / 2
    return res


def fit(d: Data, detail: bool, real: bool, epochs: int, out: Path, seed: int) -> dict:
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    idx = d.pick(source="renders", split="train")
    if real:
        r = d.pick(source="D0", split="train", labelled=True)
        idx = np.concatenate([idx] + [r] * REAL_REPEAT)
    for i in idx:  # nothing but training pictures, and no real one unless this is the research arm
        assert d.meta[i]["split"] == "train" and (real or d.meta[i]["source"] == "renders")
    model = net.build(detail).to(device).to(memory_format=torch.channels_last)
    body = list(model.body.parameters())
    ids = {id(p) for p in body}
    opt = torch.optim.AdamW([{"params": body, "lr": 5e-4}, {"params": [p for p in model.parameters() if id(p) not in ids],
                                                                "lr": 2e-3}], weight_decay=0.02)
    steps = len(idx) // BATCH
    warm, total = 2 * steps, epochs * steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    ema = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(EMA),
                                              use_buffers=True)
    scaler = torch.amp.GradScaler(enabled=device != "cpu")
    best, hist, t0 = None, [], time.time()
    for ep in range(epochs):
        model.train()
        perm, parts = rng.permutation(idx), []
        for k in range(steps):
            f, e, b = _batch(d, np.sort(perm[k * BATCH:(k + 1) * BATCH]), device, rng, True)
            with torch.autocast("cuda", enabled=device != "cpu"):
                o = model(f.contiguous(memory_format=torch.channels_last), e)
            loss, pt = net.loss([v.float() for v in o], b)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update_parameters(model)
            parts.append([float(v) for v in pt.values()])
        v = validation_score(d, lambda i: predict_torch(ema.module, d, i, device))
        row = {"epoch": ep, **{k: round(float(x), 4) for k, x in zip(pt, np.mean(parts, 0))},
               **{k: round(x, 4) for k, x in v.items()}}
        hist.append(row)
        if best is None or v["V"] > best["V"]:
            best = {"epoch": ep, **v}
            torch.save(ema.module.state_dict(), out)
        if ep % 5 == 0 or ep == epochs - 1:
            print(f"[{out.stem}] {row} {time.time() - t0:.0f} s", flush=True)
    return {"detail": detail, "real_training": real, "n_train": int(len(idx)), "epochs": epochs, "best": best,
            "history": hist, "minutes": round((time.time() - t0) / 60, 1)}


# ------------------------------------------------------------------------------------------------ predictors, export

def torch_predictor(path: Path, detail: bool):
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = net.build(detail, pretrained=False)
    m.load_state_dict(torch.load(path, map_location="cpu"))
    m.to(device)
    return lambda d, i: predict_torch(m, d, i, device)


def feeds(d: Data, i: int, detail: bool) -> dict[str, np.ndarray]:
    f = {"frame": (d.frame[i].transpose(2, 0, 1)[None] / 255).astype(np.float32)}
    if detail:
        f["detail"] = (d.detail[i][None, None] / 255).astype(np.float32)
    return f


def onnx_predictor(path: Path, detail: bool):
    import onnxruntime as ort

    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    def run(d: Data, idx):
        o = [s.run(None, feeds(d, i, detail)) for i in idx]
        return dict(zip(("layout", "turn", "quad", "snr"), (np.concatenate(v) for v in zip(*o))))

    return run


def export(d: Data, weights: Path, detail: bool, out: Path) -> dict:
    """Float and int8 ONNX; which one ships is the pre-registered agreement rule on validation pictures."""
    import torch

    m = net.build(detail, pretrained=False)
    m.load_state_dict(torch.load(weights, map_location="cpu"))
    net.export(m, str(out / "coach_float.onnx"), detail)
    rng = np.random.default_rng(0)
    cal = np.concatenate([rng.permutation(d.pick(source="renders", split="train"))[:200],
                          rng.permutation(d.pick(source="renders", split="val"))[:56]])
    net.quantise(str(out / "coach_float.onnx"), str(out / "coach_int8.onnx"), [feeds(d, i, detail) for i in cal])
    val = np.concatenate([d.pick(source=s, split="val", labelled=True) for s in ("renders", "D0")])
    val = rng.permutation(val)[:800]
    a, b = (onnx_predictor(out / f"coach_{k}.onnx", detail)(d, val) for k in ("float", "int8"))
    t = torch_predictor(weights, detail)(d, val)
    pa, pb, pt = (net.page_score(p["layout"], p["snr"]) for p in (a, b, t))
    rho, med = study.spearman(pa, pb), float(np.median(np.abs(pa - pb)))
    ok = rho >= 0.99 and med <= 0.5
    f = "coach_int8.onnx" if ok else "coach_float.onnx"
    return {"file": f, "int8_ships": bool(ok), "int8_vs_float": {"spearman": rho, "median_abs_db": med,
            "layout_agree": float(np.mean(a["layout"].argmax(1) == b["layout"].argmax(1)))},
            "float_vs_torch_max_db": float(np.abs(pa - pt).max()),
            "bytes": {k: os.path.getsize(out / f"coach_{k}.onnx") for k in ("float", "int8")}}


# ------------------------------------------------------------------------------------------------ evaluation

def evaluate(d: Data, predict) -> tuple[dict, dict]:
    groups = []
    for s in ("renders", "D0"):
        i = d.pick(source=s, split="val", labelled=True)
        p = predict(d, i)
        groups.append((net.page_score(p["layout"], p["snr"]), d.page[i]))
    th = study.choose_threshold(groups)
    test = np.concatenate([d.pick(source=s, split="test", labelled=True) for s in ("renders",) + study.SOURCES])
    p = predict(d, test)
    score, cls = net.page_score(p["layout"], p["snr"]), p["layout"].argmax(1)
    rows = [{"source": d.meta[i]["source"], "capture": d.meta[i]["capture"], "record": str(d.meta[i]["record"]),
             "pred": float(score[k]), "true": float(d.page[i]), "pred12": p["snr"][k], "true12": d.snr[i],
             "layout_ok": bool(cls[k] == d.layout[i])} for k, i in enumerate(test)]
    res = {"threshold": th["threshold"], "threshold_choice": th, "test": study.analyse(rows, th["threshold"])}
    r = [(x, d.meta[i]) for x, i in zip(rows, test) if x["source"] == "renders"]
    pr, tr, rec = [x["pred"] for x, _ in r], [x["true"] for x, _ in r], [x["record"] for x, _ in r]
    by = {}
    for dmg in sorted({k for _, m in r for k in m.get("severity", {})}):
        hard = [x for x, m in r if m.get("severity", {}).get(dmg, 0) >= 0.5]
        by[dmg] = {"n_severe": len(hard), "median_true": float(np.median([x["true"] for x in hard])) if hard else None,
                   "median_pred": float(np.median([x["pred"] for x in hard])) if hard else None}
    quad_i = [k for k, i in enumerate(test) if d.meta[i]["source"] == "renders"]
    gap = np.abs(p["quad"][quad_i] - d.quad[test[quad_i]]).reshape(-1, 4, 2)
    res["renders"] = {"tracking": study.tracking(pr, tr, rec), "acceptance": study.acceptance(pr, tr, rec, th["threshold"]),
                      "layout_accuracy": float(np.mean([x["layout_ok"] for x, _ in r])),
                      "turn_accuracy": float(np.mean(p["turn"][quad_i].argmax(1) == d.turn[test[quad_i]])),
                      "corner_error_median": float(np.median(np.hypot(gap[..., 0], gap[..., 1]))),
                      "corner_error_p90": float(np.percentile(np.hypot(gap[..., 0], gap[..., 1]), 90)), "severe_damage": by}
    e = d.pick(role="empty", split="test")
    pe = predict(d, e)
    res["no_page"] = {"n": int(len(e)), "recognised": float(np.mean(pe["layout"].argmax(1) == CLASSES.index("none"))),
                      "page_called_none": float(np.mean(cls == CLASSES.index("none")))}
    full = predict(d, np.arange(len(d.meta)))
    return res, full


def describe_unlabelled(root: str, predict, out: Path, n: int) -> dict:
    """The Pakistani printouts: which layout the model sees (no signals exist, so no accuracy of the score)."""
    import cv2

    from . import frames

    files = [p for p in sorted(glob.glob(f"{root}/**/*.jpg", recursive=True)) if "cardiac-patients" in p]
    if not files:
        return {"n": 0, "note": "not attached"}
    rng = np.random.default_rng(0)
    files = [files[i] for i in sorted(rng.choice(len(files), min(n, len(files)), replace=False))]
    ims = [cv2.imread(p)[..., ::-1] for p in files]
    d = type("D", (), {})()
    d.frame = np.stack([frames.frame_input(x) for x in ims])
    d.detail = np.stack([frames.detail_input(x) for x in ims])
    p = predict(d, range(len(ims)))
    cls = p["layout"].argmax(1)
    tiles = [cv2.resize(x, (480, 360), interpolation=cv2.INTER_AREA) for x in ims[:12]]
    cv2.imwrite(str(out / "pakistan_sheet.jpg"), np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, 12, 4)])[..., ::-1])
    s = net.page_score(p["layout"], p["snr"])
    return {"n": len(ims), "layouts_seen": {c: int((cls == k).sum()) for k, c in enumerate(CLASSES)},
            "page_score_quartiles": [float(v) for v in np.percentile(s, [25, 50, 75])],
            "note": "no digital signals: the acceptance tests cannot be run on this source"}


def fixtures(d: Data, ship: Path, detail: bool, out: Path) -> None:
    """A few of our own drawings (PTB-XL, CC BY 4.0) with the shipped model's outputs: the browser's parity test."""
    import cv2

    out.mkdir(parents=True, exist_ok=True)
    pick = [d.pick(source="renders", split="test", labelled=True)[k] for k in (0, 1, 2, 3)]
    pick.append(d.pick(role="empty", split="test")[0])
    p = onnx_predictor(ship, detail)(d, pick)
    rows = []
    for k, i in enumerate(pick):
        cv2.imwrite(str(out / f"{k}_frame.png"), d.frame[i][..., ::-1])
        cv2.imwrite(str(out / f"{k}_detail.png"), d.detail[i])
        rows.append({"key": d.keys[i], **{o: p[o][k].tolist() for o in p},
                     "page_score": float(net.page_score(p["layout"][k:k + 1], p["snr"][k:k + 1])[0])})
    json.dump(rows, open(out / "outputs.json", "w"), indent=1)


def bundle(res: dict, ship: Path, detail: bool, out: Path) -> None:
    """What the browser needs beside the file: checksum, inputs, threshold, what passed, and what it must not claim."""
    s = res["arms"]["shipped"]
    json.dump({
        "name": "camera-coach-v1", "created": res["created"], "code": res["code"],
        "model": {"file": "coach.onnx", "sha256": hashlib.sha256(ship.read_bytes()).hexdigest(),
                  "bytes": ship.stat().st_size, "int8": res["export"]["int8_ships"]},
        "inputs": ["frame", "detail"] if detail else ["frame"],
        "layouts": list(CLASSES), "turns": list(net.TURNS), "threshold_db": s["threshold"],
        "usable_db": study.USABLE_DB, "score_ships": s["test"]["score_ships"], "layout_ships": s["test"]["layout_ships"],
        "evidence": {k: {"n": v["tracking"]["n"], "spearman": v["tracking"]["spearman"], "ci95": v["tracking"]["ci95"],
                         "median_accepted": v["acceptance"]["median_accepted"],
                         "median_rejected": v["acceptance"]["median_rejected"],
                         "layout_accuracy": v["layout_accuracy"]} for k, v in s["test"]["sources"].items()},
        "source": "ml/results/coach/results.json (pre-registration: ml/kaggle/job_coach_train.py)",
    }, open(out, "w"), indent=1)
