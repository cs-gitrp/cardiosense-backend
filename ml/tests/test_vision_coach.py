"""Camera coach: page geometry, drawn pictures, splits, inputs, scoring and the pre-registered rules on known answers."""
from __future__ import annotations

import json
import signal
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

cv2 = pytest.importorskip("cv2")

from cardiosense_ml.data.wfdb_lite import read_record
from cardiosense_ml.io.ecg import LEADS
from cardiosense_ml.vision import bench
from cardiosense_ml.vision.coach import camera, dataset, frames, labels, layouts, page, study

SAMPLE = Path(__file__).parents[1] / "samples" / "ptbxl00057_norm"


@pytest.fixture(scope="module")
def ecg() -> np.ndarray:
    return np.asarray(read_record(SAMPLE)[0][:, :12], float)


def test_every_layout_prints_each_lead_where_the_digitiser_expects_it():
    for name, lay in layouts.LAYOUTS.items():
        m = layouts.printed_window(lay, 5000, 5000 / lay.seconds)
        assert set(np.flatnonzero(m.any(0))) == {LEADS.index(l) for l in lay.leads}, name
        if lay.cols > 1:  # V6 is in the last column, bottom row, at the end of the page's time
            assert lay.cell("V6") == (lay.rows - 1, lay.cols - 1)
            assert m[-1, LEADS.index("V6")] and not m[0, LEADS.index("V6")]
    m = layouts.printed_window(layouts.LAYOUTS["3x4+1R"], 5000, 500)
    from cardiosense_ml.vision import digitisers as dg
    assert np.array_equal(m, dg.printed_mask("3x4", 5000, 500))  # the benchmark's window


@pytest.mark.parametrize("name", ["3x4+1R", "12x1", "6x1_cabrera"])
def test_drawn_trace_sits_in_its_lead_cell(ecg, name):
    """Draw one lead alone: the ink it adds lies inside the cell the labels say it has."""
    lay = layouts.LAYOUTS[name]
    only = np.zeros_like(ecg)
    j = LEADS.index("aVF")
    only[:, j] = 0.4 * np.sign(np.sin(np.arange(5000) / 7))
    a = page.draw(np.zeros_like(ecg), 500, name, np.random.default_rng(3))
    b = page.draw(only, 500, name, np.random.default_rng(3))
    ys, xs = np.nonzero(np.abs(a.rgb.astype(int) - b.rgb).sum(2) > 150)
    r, c = lay.cell("aVF")
    x0, y0 = a.block[0]
    x1, y1 = a.block[2]
    w, h = (x1 - x0) / lay.cols, (y1 - y0) / lay.rows
    assert len(xs) > 500
    assert np.median(xs) == pytest.approx(x0 + (c + 0.5) * w, abs=0.1 * w)
    assert np.median(ys) == pytest.approx(y0 + (r + 0.5) * h, abs=0.35 * h)


def test_camera_puts_the_sheet_where_it_says(ecg):
    """The labelled sheet corners are the real ones: paper inside them, background outside."""
    pg = page.draw(ecg, 500, "3x4+1R", np.random.default_rng(1))
    pg.rgb[:] = 255
    s = camera.shoot(pg, np.random.default_rng(5), {"perspective": 0.8, "tilt": 0.5, "far": 0.5}, long_side=1280)
    m = np.zeros(s.rgb.shape[:2], np.uint8)
    cv2.fillConvexPoly(m, s.page_quad.round().astype(np.int32), 1)
    inner = cv2.erode(m, np.ones((15, 15), np.uint8)).astype(bool)
    outer = cv2.dilate(m, np.ones((15, 15), np.uint8)) == 0
    std = lambda k: s.rgb[k].astype(float).std(0).mean()  # noqa: E731
    assert s.rgb[inner].mean() > s.rgb[outer].mean() + 20 or std(inner) < std(outer)
    assert 0.2 < m.mean() < 0.9


def test_drawing_is_deterministic_and_damage_is_graded(ecg):
    pg = page.draw(ecg, 500, "6x2", np.random.default_rng(2))
    a, b = (camera.shoot(pg, np.random.default_rng(9), {"defocus": 0.5}, long_side=1280).rgb for _ in range(2))
    assert np.array_equal(a, b)
    lap = [cv2.Laplacian(camera.shoot(pg, np.random.default_rng(9), {"defocus": v, "tilt": 0.1}, long_side=1600)
                         .rgb[..., 1], cv2.CV_64F).var() for v in (0.0, 0.3, 0.9)]
    assert lap[0] > lap[1] > lap[2]


def test_model_inputs_geometry():
    s, dw, dh, x, y = frames.letterbox(1920, 1080)
    assert (dw, dh, x, y) == (320, 180, 0, 70)
    im = np.zeros((1080, 1920, 3), np.uint8)
    im[540:, 960:] = 255
    f = frames.frame_input(im)
    assert f.shape == (320, 320, 3) and (f[0] == frames.PAD).all() and f[200, 300].min() == 255 and f[100, 20].max() == 0
    assert np.allclose(frames.to_input_coords([[960, 540]], 1920, 1080), [[0.5, 0.5]])
    assert frames.detail_input(im).shape == (192, 288)
    for x0, y0, side in frames.patch_windows(400, 3000):
        assert 0 <= x0 <= 400 - side and 0 <= y0 <= 3000 - side


def test_browser_fixture_matches():
    """src/lib/coach/fixtures/frames.json in the website is this, checked there against its own code."""
    p = Path(__file__).parent / "data" / "coach_frames.json"
    want = json.loads(p.read_text())
    for c in want:
        assert list(frames.letterbox(c["w"], c["h"])) == pytest.approx(c["letterbox"])
        assert np.allclose(frames.patch_windows(c["w"], c["h"]), c["patches"])


def test_drawn_records_share_no_patient_with_the_photo_sources():
    ids = np.arange(1, 2001)
    meta = pd.DataFrame({"patient_id": ids // 2, "strat_fold": ids % 10 + 1}, index=ids)
    held = {10, 500, 901}
    r = dataset.synth_records(meta, held)
    bad = set(meta.loc[sorted(held), "patient_id"])
    for split, folds in (("train", range(1, 9)), ("val", [9]), ("test", [10])):
        m = meta.loc[r[split]]
        assert set(m.strat_fold) <= set(folds) and not set(m.patient_id) & bad
    assert len(dataset.pm_record_ids()) == 100
    plan = dataset.synth_plan(r)
    keys = [p["key"] for p in plan]
    assert len(set(keys)) == len(keys) == sum(dataset.SYNTH.values()) + sum(dataset.EMPTY.values()) + dataset.EXTRA_VIEWS
    assert all(p["record"] in set(r[p["split"]]) for p in plan[::97] if p["record"] >= 0)
    assert plan == dataset.synth_plan(r)


def test_score_is_the_benchmarks(ecg):
    """The fast scoring (printed columns only) gives the official number, 0 dB for a missing lead."""
    lay = layouts.LAYOUTS["3x4+1R"]
    m = layouts.printed_window(lay, 5000, 500)
    est = np.where(m, np.roll(ecg, 3, 0) + 0.03 * np.random.default_rng(0).standard_normal(ecg.shape), np.nan)
    est[:, LEADS.index("V4")] = np.nan
    fast, full = (labels.score(ecg, est, m, 500, crop=c) for c in (True, False))
    assert np.allclose(fast["snr"], full["snr"], atol=0.6)
    assert fast["snr"][LEADS.index("V4")] == 0.0 and fast["recovered"][LEADS.index("V4")] == 0.0
    assert labels.score(ecg, None, m, 500)["page_snr"] == 0.0


def test_threshold_is_the_best_cut_with_equal_weight():
    rng = np.random.default_rng(0)
    t1, t2 = rng.uniform(0, 12, 400), rng.uniform(0, 12, 4000)
    c = study.choose_threshold([(t1 + 1.0, t1), (t2 + 1.0, t2)])  # predictions 1 dB too high
    assert c["threshold"] == pytest.approx(7.0, abs=0.15) and c["youden_j"] > 0.95
    with pytest.raises(ValueError):
        study.choose_threshold([(t1, t1 * 0)])


def _rows(rho_noise: float, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    for s in study.SOURCES:
        for r in range(60):
            for cap in ("scan", "phone photo"):
                t = rng.uniform(0, 14)
                out.append({"source": s, "capture": cap, "record": f"{s}{r}", "true": t,
                            "pred": t + rng.normal(0, rho_noise) if rho_noise < 50 else rng.uniform(0, 14),
                            "pred12": np.full(12, t), "true12": np.full(12, t), "layout_ok": True})
    return out


def test_verdicts_pass_a_good_coach_and_fail_a_blind_one():
    good, blind = study.analyse(_rows(2.0), 6.0), study.analyse(_rows(99), 6.0)
    assert good["score_ships"] and good["every_capture_kind_passes"] and all(good["useful"].values())
    assert not blind["score_ships"] and not any(blind["useful"].values())
    one = [r for r in _rows(2.0) if r["source"] != "D2"]          # an absent source can never count as a pass
    assert not study.analyse(one, 6.0)["score_ships"]


def test_few_accepted_pictures_is_not_a_pass():
    rows = _rows(1.0)[:120]
    a = study.acceptance([r["pred"] for r in rows], [r["true"] for r in rows], [r["record"] for r in rows], 30.0)
    assert not a["testable"] and not a["passes"]


def test_intervals_resample_whole_ecgs():
    """Ten copies of every picture add no information: the interval must not shrink as if they did."""
    rng = np.random.default_rng(1)
    t = rng.uniform(0, 10, 40)
    p = t + rng.normal(0, 4, 40)
    one = study.tracking(p, t, np.arange(40))["ci95"]
    ten = study.tracking(np.repeat(p, 10), np.repeat(t, 10), np.repeat(np.arange(40), 10))["ci95"]
    assert (ten[1] - ten[0]) > 0.8 * (one[1] - one[0])


def test_int16_signals_round_trip():
    from cardiosense_ml.vision.coach import worker

    x = np.array([[0.1234, np.nan], [-3.2, 0.0]])
    y = worker.from_int16(worker.to_int16(x))
    assert np.isnan(y[0, 1]) and np.nanmax(np.abs(x - y)) <= 5.1e-4


def test_d0_splits_follow_ptbxl_folds():
    assert bench.ptbxl_split("D0_000121") == "test"
    assert {bench.ptbxl_split(r) for r in bench.PTBXL_FOLDS} == {"train", "val", "test"}


# ---------------------------------------------------------------- a picture that never comes back (22 Dec 2026)

def test_timeout_cap_is_well_clear_of_the_slowest_real_picture():
    """11,680 drawn pictures digitised on 22 Dec: median 2.1 s, 99.9th 8.2 s, slowest 15.6 s. The cap must be far
    enough above that for a slow page to still be labelled, not scored 0 dB."""
    from cardiosense_ml.vision.coach import worker

    assert worker.PICTURE_TIMEOUT_S >= 10 * 15.6


def test_capped_passes_a_quick_call_through():
    from cardiosense_ml.vision.coach import worker

    with worker._capped(30.0) as timed_out:
        answer = 1 + 1
    assert answer == 2 and not timed_out


@pytest.mark.skipif(not hasattr(signal, "SIGALRM"), reason="no alarm clock on this platform (Kaggle has one)")
def test_capped_gives_up_on_a_hung_call_and_carries_on():
    import time as _time

    from cardiosense_ml.vision.coach import worker

    t0 = _time.time()
    with worker._capped(0.2) as timed_out:
        _time.sleep(10)
        raise AssertionError("should not get here")
    assert timed_out and _time.time() - t0 < 5


class _Worker:
    """Stands in for a process: `alive` until it is joined for long enough, or stopped."""

    def __init__(self, needs: float):
        self.needs, self.waited, self.stopped, self.killed = needs, 0.0, False, False

    def is_alive(self) -> bool:
        return not self.stopped and self.waited < self.needs

    def join(self, timeout=None) -> None:
        self.waited += timeout if timeout is not None else self.needs

    def terminate(self) -> None:
        self.stopped = True

    def kill(self) -> None:
        self.killed = True


def test_workers_are_stopped_once_the_budget_is_spent():
    """The 22 Dec run: one worker sat inside a single picture for eight hours and Kaggle killed the session at 12 h,
    so the job never wrote its summary. Past the budget the stuck one is stopped and the others are left alone."""
    from cardiosense_ml.vision.coach import worker

    quick, stuck = _Worker(0.0), _Worker(1e9)
    stopped = worker.join_or_stop([quick, stuck], time.time() + 0.1)
    assert stopped == 1
    assert stuck.stopped and not quick.stopped


def test_a_worker_past_the_budget_does_not_block_for_ever():
    from cardiosense_ml.vision.coach import worker

    t0 = time.time()
    worker.join_or_stop([_Worker(1e9)], time.time() - 1)  # the budget is already gone
    assert time.time() - t0 < 5


def test_capped_sets_the_flag_and_restores_the_clock_where_an_alarm_exists(monkeypatch):
    """The alarm branch itself, on a platform without one: the timeout is swallowed, the flag is set, the caller's
    handler and timer are put back."""
    from cardiosense_ml.vision.coach import worker

    calls = {"timer": [], "handler": []}
    monkeypatch.setattr(worker.signal, "SIGALRM", 14, raising=False)
    monkeypatch.setattr(worker.signal, "setitimer", lambda which, s: calls["timer"].append(s), raising=False)
    monkeypatch.setattr(worker.signal, "ITIMER_REAL", 0, raising=False)
    monkeypatch.setattr(worker.signal, "signal", lambda sig, fn: calls["handler"].append(fn) or "previous",
                        raising=False)

    with worker._capped(7.0) as timed_out:
        raise TimeoutError("as the alarm would")
    assert timed_out
    assert calls["timer"] == [7.0, 0]           # armed, then disarmed
    assert calls["handler"][-1] == "previous"   # the caller's own handler is back
