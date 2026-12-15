"""Benchmark plumbing: sampling, image lookup, true-signal loading, seed variability and the report summary."""
from __future__ import annotations

import json

import numpy as np
import pytest

from cardiosense_ml.io.ecg import LEADS
from cardiosense_ml.vision import bench, report
from cardiosense_ml.vision import digitisers as dg

HEADER_NAMES = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")  # D0 headers say AVR


def _write_record(folder, rec, sig, fs, names=HEADER_NAMES, unit="mV"):
    folder.mkdir(parents=True, exist_ok=True)
    raw = np.round(sig * 1000).astype("<i2")
    raw.tofile(folder / f"{rec}.dat")
    lines = [f"{rec} 12 {fs} {sig.shape[0]}"]
    lines += [f"{rec}.dat 16 1000(0)/{unit} 16 0 0 0 0 {n}" for n in names]
    (folder / f"{rec}.hea").write_text("\n".join(lines) + "\n")


@pytest.fixture
def db(tmp_path):
    rng = np.random.default_rng(0)
    truth = {}
    for i in range(1, 6):
        rec = f"D0_{i:06d}"
        sig = rng.normal(0, 0.5, (5000, 12)).astype(np.float32)
        _write_record(tmp_path / "D0" / rec, rec, sig, 500)
        truth[rec] = sig
        for v in bench.D0_VARIANTS:
            if not (i == 2 and v == "06"):  # one image missing
                (tmp_path / "D0" / rec / f"{rec}_{v}.{'png' if v in ('02', '15') else 'jpeg'}").write_bytes(b"x")
        (tmp_path / "D0" / rec / f"{rec}_01.pdf").write_bytes(b"%PDF")
    rec = "D2_000001"
    sig = rng.normal(0, 0.5, (5000, 12)).astype(np.float32)
    _write_record(tmp_path / "D2" / rec, rec, sig, 1000,
                  names=("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"))
    truth[rec] = sig
    for pg in "lp":
        for v in bench.D2_VARIANTS:
            (tmp_path / "D2" / rec / f"{rec}_{pg}{v}.jpg").write_bytes(b"x")
    return tmp_path, truth


def test_sampling_is_deterministic_and_sorted(db):
    base, _ = db
    assert bench.list_records(str(base), "D0") == [f"D0_{i:06d}" for i in range(1, 6)]
    a = bench.sample_records(str(base), "D0", 3)
    assert a == bench.sample_records(str(base), "D0", 3) == sorted(a) and len(set(a)) == 3
    assert bench.sample_records(str(base), "D0", 99) == bench.list_records(str(base), "D0")


def test_plan_items_and_image_lookup(db):
    base, _ = db
    items = bench.plan_items(str(base), "D0", ["D0_000002"], ("01", "02", "06"))
    paths = {it["key"]: it["pages"][""] for it in items}
    assert paths["D0_000002_01"] is None          # PDF only: not an image
    assert paths["D0_000002_02"].endswith(".png")
    assert paths["D0_000002_06"] is None          # missing image is kept as an item, scored 'image_missing'
    d2 = bench.plan_items(str(base), "D2", ["D2_000001"], ("01",))
    assert len(d2) == 1 and set(d2[0]["pages"]) == {"l", "p"}
    assert d2[0]["pages"]["l"].endswith("D2_000001_l01.jpg") and d2[0]["pages"]["p"].endswith("D2_000001_p01.jpg")
    assert bench._page_name(d2[0], "l") == "D2_000001_limb_01"      # the tool reads "limb" in the file name
    assert bench._page_name(d2[0], "p") == "D2_000001_precordial_01"
    again = bench.items_from_ids(str(base), ["D0_000002_02", "D2_000001_01"])
    assert [it["key"] for it in again] == ["D0_000002_02", "D2_000001_01"]


def test_load_truth_maps_header_names_to_standard_order(db):
    base, truth = db
    sig, fs = bench.load_truth(str(base), "D0", "D0_000003")
    assert fs == 500 and sig.shape == (5000, 12)
    np.testing.assert_allclose(sig, np.round(truth["D0_000003"] * 1000) / 1000, atol=1e-6)
    # a header in a different lead order is reordered
    names = ("V1", "V2", "V3", "V4", "V5", "V6", "I", "II", "III", "aVR", "aVL", "aVF")
    s = np.random.default_rng(1).normal(0, 0.5, (2500, 12)).astype(np.float32)
    _write_record(base / "DX" / "DX_000001", "DX_000001", s, 250, names=names)
    got, _ = bench.load_truth(str(base), "DX", "DX_000001")
    np.testing.assert_allclose(got[:, LEADS.index("V1")], np.round(s[:, 0] * 1000) / 1000, atol=1e-6)
    np.testing.assert_allclose(got[:, LEADS.index("aVF")], np.round(s[:, 11] * 1000) / 1000, atol=1e-6)


def test_seed_variability(tmp_path):
    out = tmp_path
    (out / "signals").mkdir()
    rng = np.random.default_rng(2)
    base_sig = rng.normal(0, 0.5, (5000, 12)).astype(np.float32)
    mask = dg.printed_mask("3x4", 5000, 500)
    items = [{"key": "D0_000001_02", "source": "D0", "record": "D0_000001", "variant": "02"},
             {"key": "D0_000002_02", "source": "D0", "record": "D0_000002", "variant": "02"}]
    rows = []
    for s, eps in ((42, 0.0), (43, 0.01), (44, -0.01)):
        x = np.where(mask, base_sig + eps, np.nan).astype(np.float32)
        np.savez_compressed(out / "signals" / f"open-ecg-digitizer_s{s}_g_00000.npz", D0_000001_02=x)
        rows.append({"tool": "open-ecg-digitizer", "seed": s, "key": "D0_000001_02", "mean_snr": 10 + eps * 100})
    (out / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    ref = {"D0_000001_02": np.where(mask, base_sig, np.nan).astype(np.float32)}
    res = bench.seed_variability([out], "open-ecg-digitizer", (42, 43, 44), items, reference=ref, out=out)
    a, b = res
    assert a["n_seeds_with_output"] == 3 and b["n_seeds_with_output"] == 0
    assert a["mean_sd_mv"] == pytest.approx(0.01, rel=1e-3)          # SD of (0, +e, -e) with ddof=1 is e
    assert a["mean_pair_rms_mv"] == pytest.approx((0.01 + 0.01 + 0.02) / 3, rel=1e-3)
    assert a["snr_range_db"] == pytest.approx(2.0)
    assert a["seed42_matches_main_max_abs_mv"] == 0.0
    assert (out / "seed_variability.jsonl").read_text().count("\n") == 2


def _row(tool, src, var, status, snr, rec=0.9, seed=42, key=None):
    return {"tool": tool, "seed": seed, "key": key or f"{src}_{var}_{snr}", "source": src, "variant": var,
            "status": status, "leads": list(LEADS), "snr": [snr] * 12, "mean_snr": snr, "mean_snr_head": snr,
            "mean_snr_noshift": snr - 1, "mean_r": None if status != "ok" else 0.8,
            "mean_rmse_mv": None if status != "ok" else 0.1, "mean_recovered": rec if status == "ok" else 0.0}


def test_report_summary_counts_failures_and_uses_main_seed():
    rows = [_row("open-ecg-digitizer", "D0", "02", "ok", s) for s in (2.0, 4.0, 6.0)]
    rows += [_row("open-ecg-digitizer", "D0", "02", "no_output", 0.0, key="fail")]
    rows += [_row("open-ecg-digitizer", "D0", "02", "image_missing", 0.0, key="missing")]
    rows += [_row("open-ecg-digitizer", "D0", "02", "ok", 50.0, seed=43, key="otherseed")]
    rows += [_row("open-ecg-digitizer", "D0", "02", "ok", 3.0, key="dup"), _row("open-ecg-digitizer", "D0", "02",
                                                                                 "ok", 5.0, key="dup")]
    out = report.build(rows, [], [], [])
    g = out["by_tool_source_variant"]["open-ecg-digitizer"]["D0"]["02"]
    assert g["n_items"] == 6 and g["n_scored"] == 5 and g["n_no_output"] == 1 and g["n_image_missing"] == 1
    assert g["failure_rate"] == pytest.approx(0.2)
    assert g["mean_snr"]["n"] == 5 and g["mean_snr"]["median"] == 4.0      # failure counted as 0 dB; seed 43 ignored
    assert g["mean_r"]["n"] == 4                                            # r only where there was output
    assert out["by_tool_source_variant"]["open-ecg-digitizer"]["D0"]["all"]["n_items"] == 6
    assert report.describe([]) == {"n": 0, "median": None, "q25": None, "q75": None, "mean": None}


def _ahus_csv(path, sig_mv):
    """Write what Open-ECG-Digitizer writes: header of lead names, one row per sample, microvolts, 'nan' blanks."""
    np.savetxt(path, sig_mv * 1000.0, delimiter=",", header=",".join(LEADS), comments="")


def test_score_item_reads_each_tool_output(db, tmp_path):
    base, truth = db
    base = str(base)
    true, _ = bench.load_truth(base, "D0", "D0_000001")
    rip = 0.01 * np.cos(np.arange(5000))[:, None]
    tmp = tmp_path / "toolout"
    tmp.mkdir()
    it = bench.plan_items(base, "D0", ["D0_000001"], ("02",))[0]
    _ahus_csv(tmp / "D0_000001_02_timeseries_canonical.csv",
              np.where(dg.printed_mask("3x4", 5000, 500), true + rip, np.nan))
    row, pages, est = bench._score_item((base, "open-ecg-digitizer", 42, it, str(tmp), False, 1.0))
    assert row["status"] == "ok" and pages == [] and est.shape == (5000, 12)
    assert row["mean_recovered"] == 1.0 and row["mean_snr"] > 25
    it4 = bench.plan_items(base, "D0", ["D0_000001"], ("04",))[0]           # no CSV written: the tool gave nothing
    row, _, est = bench._score_item((base, "open-ecg-digitizer", 42, it4, str(tmp), False, 1.0))
    assert row["status"] == "no_output" and est is None and row["mean_snr"] == 0
    assert bench._score_item((base, "open-ecg-digitizer", 42, it4, str(tmp), True, 1.0))[0] is None  # crash: retry
    it6 = bench.plan_items(base, "D0", ["D0_000002"], ("06",))[0]           # image absent from the database
    assert bench._score_item((base, "open-ecg-digitizer", 42, it6, str(tmp), False, 1.0))[0]["status"] == "image_missing"
    # Oxford: per-lead vectors from t = 0; a missing npz without an error file means "not run yet"
    leads = {l: (true[:, LEADS.index(l)] + rip[:, 0])[(0 if l == "II" else dg.column_of(l) * 1250):][: 5000 if l == "II" else 1250]
             for l in LEADS}
    np.savez_compressed(tmp / "D0_000001_02.npz", _meta="{}", **leads)
    row, _, _ = bench._score_item((base, "oxford-ecg-digitiser", 42, it, str(tmp), False, 1.0))
    assert row["status"] == "ok" and row["mean_snr"] > 25
    assert bench._score_item((base, "oxford-ecg-digitiser", 42, it4, str(tmp), False, 1.0))[0] is None
    (tmp / "D0_000001_04.error.txt").write_text("ValueError")
    assert bench._score_item((base, "oxford-ecg-digitiser", 42, it4, str(tmp), False, 1.0))[0]["status"] == "no_output"


def test_score_item_d2_merges_pages(db, tmp_path):
    base, _ = db
    base = str(base)
    true, fs = bench.load_truth(base, "D2", "D2_000001")
    assert fs == 1000
    tmp = tmp_path / "toolout_d2"
    tmp.mkdir()
    it = bench.plan_items(base, "D2", ["D2_000001"], ("00",))[0]
    page = np.full_like(true, np.nan)
    page[:, :6] = true[:, :6] + 0.01 * np.cos(np.arange(5000))[:, None]  # the limb page, already as the tool writes
    _ahus_csv(tmp / "D2_000001_limb_00_timeseries_canonical.csv", page)  # the chest page gave nothing
    row, pages, est = bench._score_item((base, "open-ecg-digitizer", 42, it, str(tmp), False, 1.0))
    assert row["status"] == "ok" and {p["page"]: p["status"] for p in pages} == {"l": "ok", "p": "no_output"}
    assert row["recovered"][:6] == [1.0] * 6 and row["recovered"][6:] == [0.0] * 6
    assert min(row["snr"][:6]) > 25 and row["snr"][6:] == [0] * 6


def test_missing_d2_page_is_not_charged_to_the_tool(db, tmp_path):
    base, _ = db
    base = str(base)
    true, _ = bench.load_truth(base, "D2", "D2_000001")
    tmp = tmp_path / "toolout_missing"
    tmp.mkdir()
    it = bench.plan_items(base, "D2", ["D2_000001"], ("00",))[0]
    it["pages"]["p"] = None  # the chest page image does not exist
    page = np.full_like(true, np.nan)
    page[:, :6] = true[:, :6] + 0.01 * np.cos(np.arange(5000))[:, None]
    _ahus_csv(tmp / "D2_000001_limb_00_timeseries_canonical.csv", page)
    row, _, _ = bench._score_item((base, "open-ecg-digitizer", 42, it, str(tmp), False, 1.0))
    assert row["status"] == "ok" and row["page_status"] == {"l": "ok", "p": "image_missing"}
    assert min(row["snr"][:6]) > 25 and all(np.isnan(row["snr"][6:]))  # chest leads not scored at all
    assert row["mean_snr"] == pytest.approx(np.mean(row["snr"][:6]))


def test_run_broke_only_for_real_crashes():
    assert not bench.run_broke("open-ecg-digitizer", {"returncode": 0, "log_tail": ""})
    assert not bench.run_broke("open-ecg-digitizer", {"returncode": 1, "log_tail": "Error processing x.png: boom"})
    assert bench.run_broke("open-ecg-digitizer", {"returncode": -9, "log_tail": ""})        # killed, no traceback
    assert bench.run_broke("open-ecg-digitizer", {"returncode": 1, "log_tail": "Traceback (most recent call last)"})
    assert not bench.run_broke("oxford-ecg-digitiser", {"returncode": -9, "log_tail": ""})  # per-image files decide


def test_oxford_output_on_a_6x1_page_is_refused(db, tmp_path):
    base, _ = db
    tmp = tmp_path / "toolout_ox"
    tmp.mkdir()
    it = bench.plan_items(str(base), "D2", ["D2_000001"], ("00",))[0]
    np.savez_compressed(tmp / "D2_000001_limb_00.npz", _meta="{}", I=np.zeros(1250))
    with pytest.raises(ValueError):
        bench._score_item((str(base), "oxford-ecg-digitiser", 42, it, str(tmp), False, 1.0))


def test_load_truth_refuses_wrong_units_and_invalid_samples(tmp_path):
    s = np.random.default_rng(3).normal(0, 0.5, (2500, 12)).astype(np.float32)
    _write_record(tmp_path / "DU" / "DU_000001", "DU_000001", s, 250, unit="uV")
    with pytest.raises(ValueError, match="units"):
        bench.load_truth(str(tmp_path), "DU", "DU_000001")
    s[10, 3] = -32.768  # stored as -32768
    _write_record(tmp_path / "DV" / "DV_000001", "DV_000001", s, 250)
    with pytest.raises(ValueError, match="invalid"):
        bench.load_truth(str(tmp_path), "DV", "DV_000001")


def test_shards_partition_the_sample(db):
    base, _ = db
    bench_sample, folds = dict(bench.SAMPLE), dict(bench.SAMPLE_FOLDS)
    try:
        bench.SAMPLE["D0"] = 4  # the fixture has 5 D0 records, with made-up IDs that have no PTB-XL fold
        bench.SAMPLE_FOLDS.clear()
        bench.SHARDS["t1"], bench.SHARDS["t2"] = ("D0", slice(0, 2), ("02",)), ("D0", slice(2, 4), ("02",))
        a, b = bench.shard_items(str(base), "t1"), bench.shard_items(str(base), "t2")
        recs = bench.sample_records(str(base), "D0", 4)
        assert [it["record"] for it in a + b] == recs and not {it["key"] for it in a} & {it["key"] for it in b}
    finally:
        bench.SAMPLE.clear()
        bench.SAMPLE.update(bench_sample)
        bench.SAMPLE_FOLDS.update(folds)
        bench.SHARDS.pop("t1", None)
        bench.SHARDS.pop("t2", None)
    # the seed subset is a subset of shard d0a's images (seed 42 of those images comes from that shard)
    d0a = bench.SHARDS["d0a"]
    assert d0a[0] == bench.SEED_SUBSET["source"] and set(bench.SEED_SUBSET["variants"]) <= set(d0a[2])
    assert bench.SEED_SUBSET["records"].stop <= d0a[1].stop


def test_report_writes_results_and_figures(tmp_path):
    rows = [_row(t, src, v, "ok", snr, key=f"{t}{src}{v}{snr}") for t in ("open-ecg-digitizer", "oxford-ecg-digitiser")
            for src, v in (("D0", "02"), ("D0", "06"), ("D2", "00")) for snr in (1.0, 5.0, 9.0)
            if not (t == "oxford-ecg-digitiser" and src == "D2")]
    run = tmp_path / "job"
    run.mkdir()
    (run / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    sv = [{"tool": "open-ecg-digitizer", "key": "k", "variant": "02", "seeds": [42, 43, 44], "n_seeds_with_output": 3,
           "mean_sd_mv": 0.0, "mean_pair_rms_mv": 0.0, "snr_range_db": 0.0, "mean_snr_seeds": 5.0}]
    (run / "seed_variability.jsonl").write_text(json.dumps(sv[0]))
    report.main([str(run), "--out", str(tmp_path / "res")])
    res = json.loads((tmp_path / "res" / "digitisation_bench.json").read_text())
    assert res["by_tool_source_variant"]["oxford-ecg-digitiser"]["D0"]["06"]["mean_snr"]["median"] == 5.0
    assert res["seed_variability"]["all"]["share_identical"] == 1.0
    for f in res["figures"]:
        assert (tmp_path / "res" / "figures" / f).exists() and (tmp_path / "res" / "figures" / f).with_suffix(".pdf").exists()
    assert len(res["figures"]) == 3


def test_seed_analysis_joins_main_run_and_seed_job(tmp_path):
    main, seedjob = tmp_path / "main", tmp_path / "seeds"
    mask = dg.printed_mask("3x4", 5000, 500)
    x = np.where(mask, np.random.default_rng(5).normal(0, 0.5, (5000, 12)), np.nan).astype(np.float32)
    for d, seeds in ((main, (42,)), (seedjob, (42, 43, 44))):
        (d / "signals").mkdir(parents=True)
        rows = []
        for s in seeds:
            y = x + (0.02 if (d == seedjob and s == 42) else 0.0)  # the repeat run differs by 0.02 mV
            np.savez_compressed(d / "signals" / f"open-ecg-digitizer_s{s}_g_00000.npz", D0_000001_02=y)
            rows.append({"tool": "open-ecg-digitizer", "seed": s, "key": "D0_000001_02", "source": "D0",
                         "record": "D0_000001", "variant": "02", "mean_snr": 10.0})
        (d / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    res = report.seed_analysis([main, seedjob])
    assert len(res) == 1 and res[0]["seeds"] == [42, 43, 44]
    assert res[0]["mean_sd_mv"] == 0.0                         # seed 42 taken from the main run, not the repeat
    assert res[0]["seed42_matches_main_max_abs_mv"] == pytest.approx(0.02, abs=1e-6)


def test_d0_fold_table_matches_ptbxl_and_the_sample_is_test_fold_only(tmp_path):
    folds = bench.PTBXL_FOLDS
    assert len(folds) == 977
    assert sum(f <= 8 for f in folds.values()) == 779
    assert sum(f == 9 for f in folds.values()) == 88 and sum(f == 10 for f in folds.values()) == 110
    assert bench.ptbxl_split("D0_000022") in ("train", "val", "test") and bench.ptbxl_split("D1_000001") is None
    assert bench.SAMPLE_FOLDS["D0"] == (10,)
    # a fake database holding 3 fold-10 records and 3 others: only fold-10 records can be sampled
    f10 = sorted(r for r, f in folds.items() if f == 10)[:3]
    other = sorted(r for r, f in folds.items() if f in (1, 9))[:3]
    for r in f10 + other:
        (tmp_path / "D0" / r).mkdir(parents=True)
    got = bench.sample_records(str(tmp_path), "D0", 2, folds=(10,))
    assert len(got) == 2 and set(got) <= set(f10)
    assert bench.sample_records(str(tmp_path), "D0", None, folds=(10,)) == f10
    (tmp_path / "D0" / "D0_999999").mkdir()  # an ID with no fold must stop the sample, not vanish from it
    with pytest.raises(KeyError):
        bench.sample_records(str(tmp_path), "D0", 2, folds=(10,))
