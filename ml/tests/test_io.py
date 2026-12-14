"""ECG input layer: every format, every unit, and the failure cases a real upload can hit."""
from __future__ import annotations

import io
import json
import zipfile

import numpy as np
import pytest

from cardiosense_ml.io.ecg import LEADS, ECGInputError, build, canonical_lead, model_window, resample
from cardiosense_ml.io.readers import read_ecg


def realistic(fs=500, seconds=10, hr=72, seed=0):
    """12-lead ECG in mV with exact limb-lead relations (III = II - I, Goldberger leads) and P-QRS-T beats."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(fs * seconds)) / fs
    beat = lambda centre, width, amp: amp * np.exp(-0.5 * ((t[:, None] - centre) / width) ** 2)
    rr = 60 / hr
    centres = np.arange(0.4, seconds - 0.3, rr)
    wave = lambda p, q, r, s, tw: (beat(centres - 0.16, 0.02, p) + beat(centres - 0.03, 0.008, q) + beat(centres, 0.01, r)
                                   + beat(centres + 0.03, 0.01, s) + beat(centres + 0.25, 0.05, tw)).sum(1)
    I = wave(0.08, -0.05, 0.9, -0.15, 0.2)
    II = wave(0.12, -0.08, 1.3, -0.2, 0.3)
    leads = {"I": I, "II": II, "III": II - I, "aVR": -(I + II) / 2, "aVL": I - II / 2, "aVF": II - I / 2}
    for k, amp in enumerate((0.4, 0.8, 1.2, 1.6, 1.4, 1.1)):
        leads[f"V{k + 1}"] = wave(0.05, -0.1, amp, -0.6 + 0.1 * k, 0.15 + 0.03 * k)
    sig = np.stack([leads[l] for l in LEADS], 1) + rng.normal(0, 0.01, (len(t), 12))
    return sig.astype(np.float32)


# ----------------------------------------------------------------------------------------------- core

def test_canonical_lead_aliases():
    assert [canonical_lead(x) for x in ("I", "avr", "AVL", "Lead II", "MLII", "v6", "ECG V1", "D3")] == \
           ["I", "aVR", "aVL", "II", "II", "V6", "V1", "III"]
    assert canonical_lead("Resp") is None and canonical_lead("") is None


def test_build_mv_passthrough_and_units():
    x = realistic()
    cols = {l: x[:, j] for j, l in enumerate(LEADS)}
    e = build(cols, 500, "t")
    assert e.signal.shape == (5000, 12) and np.allclose(e.signal, x, atol=1e-5)
    assert any("millivolts" in n for n in e.notes)
    e_uv = build({k: v * 1000 for k, v in cols.items()}, 500, "t")
    assert np.allclose(e_uv.signal, x, atol=1e-3) and any("microvolts" in n for n in e_uv.notes)
    e_v = build({k: v / 1000 for k, v in cols.items()}, 500, "t")
    assert np.allclose(e_v.signal, x, atol=1e-4)
    e_explicit = build({k: v * 1000 for k, v in cols.items()}, 500, "t", units="uV")
    assert np.allclose(e_explicit.signal, x, atol=1e-3) and not any("Units were not stated" in n for n in e_explicit.notes)
    with pytest.raises(ECGInputError, match="Unknown signal unit"):
        build(cols, 500, "t", units="furlongs")
    with pytest.raises(ECGInputError, match="does not look like an ECG"):
        build({k: v * 1e6 for k, v in cols.items()}, 500, "t")


def test_build_rejects_normalised_and_bad_shapes():
    x = realistic()
    z = (x - x.mean(0)) / x.std(0)
    with pytest.raises(ECGInputError, match="normalised"):
        build({l: z[:, j] for j, l in enumerate(LEADS)}, 500, "t")
    with pytest.raises(ECGInputError, match="at least 2.5 s"):
        build({"I": x[:500, 0], "II": x[:500, 1]}, 500, "t")
    with pytest.raises(ECGInputError, match="outside the supported range"):
        build({"I": x[:, 0]}, 20, "t")
    with pytest.raises(ECGInputError, match="different lengths"):
        build({"I": x[:, 0], "II": x[:-5, 1]}, 500, "t")
    with pytest.raises(ECGInputError, match="appears twice"):
        build({"I": x[:, 0], "Lead I": x[:, 0]}, 500, "t")
    with pytest.raises(ECGInputError, match="None of the channels"):
        build({"Resp": x[:, 0]}, 500, "t")


def test_gaps_filled_or_rejected():
    x = realistic()
    cols = {l: x[:, j].astype(float).copy() for j, l in enumerate(LEADS)}
    cols["V2"][100:150] = np.nan
    e = build(cols, 500, "t")
    assert np.isfinite(e.signal).all() and any("interpolation" in n for n in e.notes)
    cols["V3"][:] = np.nan
    cols["V4"][:] = np.nan
    cols["V5"][:] = np.nan
    with pytest.raises(ECGInputError, match="missing or not numbers"):
        build(cols, 500, "t")


def test_limb_leads_derived_exactly_and_checked():
    x = realistic()
    keep = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]
    e = build({l: x[:, LEADS.index(l)] for l in keep}, 500, "t")
    assert set(e.derived) == {"III", "aVR", "aVL", "aVF"} and not e.missing
    for l in ("III", "aVR", "aVL", "aVF"):
        err = np.abs(e.signal[:, LEADS.index(l)] - x[:, LEADS.index(l)])
        assert err.mean() < 0.02  # only the independent test noise of three leads remains
    full = build({l: x[:, j] for j, l in enumerate(LEADS)}, 500, "t")
    assert not any("do not agree" in n for n in full.notes)
    swapped = x.copy()
    swapped[:, [0, 1]] = swapped[:, [1, 0]]  # I and II swapped
    bad = build({l: swapped[:, j] for j, l in enumerate(LEADS)}, 500, "t")
    assert any("do not agree" in n for n in bad.notes)


def test_long_recordings_cut():
    x = np.tile(realistic(fs=100, seconds=10), (61, 1))  # 610 s
    e = build({l: x[:, j] for j, l in enumerate(LEADS)}, 100, "t")
    assert e.seconds == 600 and any("first 10 minutes" in n for n in e.notes)


def test_resample_and_model_window():
    x = realistic(fs=500)
    e = build({l: x[:, j] for j, l in enumerate(LEADS)}, 500, "t")
    r = resample(e, 100)
    assert r.shape == (1000, 12)
    assert abs(np.ptp(r[:, 1]) - np.ptp(x[:, 1])) / np.ptp(x[:, 1]) < 0.25  # peaks survive anti-aliasing
    w, notes = model_window(e, 100)
    assert w.shape == (1000, 12) and not notes
    short = build({l: x[:1600, j] for j, l in enumerate(LEADS)}, 500, "t")  # 3.2 s
    w2, _ = model_window(short, 100)
    assert w2.shape == (320, 12)  # never padded
    x512 = realistic(fs=512)
    e512 = build({l: x512[:, j] for j, l in enumerate(LEADS)}, 512, "t")
    assert resample(e512, 500).shape == (5000, 12)
    one = build({"I": x[:, 0]}, 500, "t", derive_limb=False)
    with pytest.raises(ECGInputError, match="needs all 12 leads"):
        model_window(one)


def test_resample_keeps_partly_recorded_leads_in_place():
    from cardiosense_ml.io.ecg import ECG

    x = realistic(fs=500)  # 10 s
    full = resample(ECG(signal=x.copy(), fs=500.0, source="t"), 100)
    printout = np.full_like(x, np.nan)
    for j in range(12):  # 3x4 layout: lead j shown in quarter j // 3; lead II also as the rhythm strip
        q = j // 3
        printout[q * 1250:(q + 1) * 1250, j] = x[q * 1250:(q + 1) * 1250, j]
    printout[:, 1] = x[:, 1]
    printout[1000:1050, 11] = x[1000:1050, 11]  # a 0.1 s scrap outside its quarter: too short to resample, dropped
    r = resample(ECG(signal=printout, fs=500.0, source="t"), 100)
    assert r.shape == (1000, 12)
    assert np.isfinite(r[:, 1]).all() and np.allclose(r[:, 1], full[:, 1], atol=1e-5)
    for j in (0, 4, 8, 11):
        q = j // 3
        have = np.flatnonzero(np.isfinite(r[:, j]))
        assert have.min() == q * 250 and have.max() == (q + 1) * 250 - 1 and len(have) == 250, j
        inner = slice(q * 250 + 25, (q + 1) * 250 - 25)  # away from the stretch edges, same as resampling it whole
        assert np.allclose(r[inner, j], full[inner, j], atol=0.02), j
    assert not np.isfinite(r[200:210, 11]).any()  # the scrap was dropped (len(have) == 250 above also checks it)
    w, _ = model_window(ECG(signal=printout, fs=500.0, source="t"), 100, allow_missing=True)
    assert w.shape == (1000, 12) and np.isnan(w).any()
    with pytest.raises(ECGInputError, match="No lead"):
        model_window(ECG(signal=np.full_like(x, np.nan), fs=500.0, source="t"), allow_missing=True)


# ----------------------------------------------------------------------------------------------- readers

def _wfdb_bytes(x, fs, name="rec", ext=".dat", offset=0, comments=(), gain=1000.0, unit="mV"):
    lines = [f"{name} 12 {fs} {len(x)}"] + [
        f"{name}{ext} 16{('+' + str(offset)) if offset else ''} {gain:g}(0)/{unit} 16 0 0 0 0 {l}" for l in LEADS]
    lines += list(comments)
    per_mv = gain * (1000.0 if unit == "uV" else 1.0)  # stored integers per millivolt
    data = b"\0" * offset + np.round(x * per_mv).astype("<i2").tobytes()
    return {f"{name}.hea": ("\n".join(lines) + "\n").encode(), f"{name}{ext}": data}


def test_wfdb_dat_mat_zip_and_errors():
    x = realistic()
    e = read_ecg(_wfdb_bytes(x, 500))
    assert e.source == "wfdb" and np.allclose(e.signal, x, atol=2e-3)
    m = read_ecg(_wfdb_bytes(x, 500, "A0001", ".mat", 24, ["# Age: 61", "# Sex: Female"]))
    assert np.allclose(m.signal, x, atol=2e-3) and m.age == 61 and m.sex == "f"
    uv = read_ecg(_wfdb_bytes(x, 500, gain=1.0, unit="uV"))  # integers are microvolts, header says uV
    assert np.allclose(uv.signal, x, atol=2e-3)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for k, v in _wfdb_bytes(x, 500).items():
            zf.writestr(f"folder/{k}", v)
    assert np.allclose(read_ecg({"rec.zip": buf.getvalue()}).signal, x, atol=2e-3)
    files = _wfdb_bytes(x, 500)
    files.pop("rec.dat")
    with pytest.raises(ECGInputError, match="was not uploaded"):
        read_ecg(files)


def test_csv_variants():
    x = realistic()
    head = ",".join(["time_ms_unused"] * 0 + ["ms"] + list(LEADS))
    rows = "\n".join(",".join([f"{i * 2:g}"] + [f"{v:.5f}" for v in x[i]]) for i in range(len(x)))
    e = read_ecg({"a.csv": (head + "\n" + rows).encode()})
    assert e.fs == 500 and np.allclose(e.signal, x, atol=1e-4) and any("'ms' column" in n for n in e.notes)
    plain = "\n".join(",".join(f"{v:.5f}" for v in r) for r in x)
    e2 = read_ecg({"b.csv": plain.encode()})
    assert e2.fs == 500 and any("10-second" in n for n in e2.notes) and any("standard order" in n for n in e2.notes)
    rows_as_leads = "\n".join(",".join(f"{v:.5f}" for v in x[:, j]) for j in range(12))
    assert np.allclose(read_ecg({"c.csv": rows_as_leads.encode()}).signal, x, atol=1e-4)
    euro = ";".join(LEADS) + "\n" + "\n".join(";".join(f"{v:.5f}".replace(".", ",") for v in r) for r in x)
    assert np.allclose(read_ecg({"d.csv": euro.encode()}, fs=500).signal, x, atol=1e-4)
    odd = "\n".join(",".join(f"{v:.5f}" for v in r) for r in x[:4321])
    with pytest.raises(ECGInputError, match="sampling rate"):
        read_ecg({"e.csv": odd.encode()})
    assert read_ecg({"e.csv": odd.encode()}, fs=500).seconds == pytest.approx(8.642)
    with pytest.raises(ECGInputError, match="different numbers of columns"):
        read_ecg({"f.csv": (plain + "\n1,2").encode()})
    with pytest.raises(ECGInputError, match="not numbers"):
        read_ecg({"g.csv": ",".join(LEADS).encode() + b"\n" + plain.replace("0.0", "x", 1).encode()})


def test_json_variants():
    x = realistic(fs=100)
    ours = {"sampling_rate": 100, "leads": list(LEADS), "signal": x.tolist()}
    assert np.allclose(read_ecg({"a.json": json.dumps(ours).encode()}).signal, x, atol=1e-5)
    per_lead = {"fs": 100, **{l: x[:, j].tolist() for j, l in enumerate(LEADS)}}
    assert np.allclose(read_ecg({"b.json": json.dumps(per_lead).encode()}).signal, x, atol=1e-5)
    nested = {"fs": 100, "units": "uV", "leads": {l: (x[:, j] * 1000).tolist() for j, l in enumerate(LEADS)}}
    assert np.allclose(read_ecg({"c.json": json.dumps(nested).encode()}).signal, x, atol=1e-3)
    transposed = [x[:, j].tolist() for j in range(12)]
    e = read_ecg({"d.json": json.dumps(transposed).encode()})
    assert e.fs == 100 and np.allclose(e.signal, x, atol=1e-5)
    with pytest.raises(ECGInputError, match="not valid"):
        read_ecg({"e.json": b'{"signal": [1, 2'})
    with pytest.raises(ECGInputError, match="no ECG samples"):
        read_ecg({"f.json": b'{"patient": "x"}'})


def test_npy():
    x = realistic()
    for arr in (x, x.T):
        buf = io.BytesIO()
        np.save(buf, arr)
        assert np.allclose(read_ecg({"a.npy": buf.getvalue()}).signal, x, atol=1e-5)
    buf = io.BytesIO()
    np.save(buf, np.array([{"a": 1}], dtype=object), allow_pickle=True)
    with pytest.raises(ECGInputError, match="pickled"):
        read_ecg({"b.npy": buf.getvalue()})


def test_edf_against_pyedflib(tmp_path):
    pyedflib = pytest.importorskip("pyedflib")
    x = realistic()
    path = str(tmp_path / "rec.edf")
    w = pyedflib.EdfWriter(path, 13, file_type=pyedflib.FILETYPE_EDFPLUS)
    heads = [{"label": l, "dimension": "uV", "sample_frequency": 500, "physical_max": 5000, "physical_min": -5000,
              "digital_max": 32767, "digital_min": -32768} for l in LEADS]
    heads.append({"label": "Resp", "dimension": "", "sample_frequency": 500, "physical_max": 1, "physical_min": -1,
                  "digital_max": 32767, "digital_min": -32768})
    w.setSignalHeaders(heads)
    w.writeSamples([x[:, j].astype(np.float64) * 1000 for j in range(12)] + [np.zeros(len(x))])
    w.close()
    with open(path, "rb") as fh:
        e = read_ecg({"rec.edf": fh.read()})
    assert e.source == "edf" and e.fs == 500
    assert np.allclose(e.signal, x, atol=1e-3)
    assert any("not standard ECG leads: Resp" in n for n in e.notes)


def test_apple_watch_export_never_keeps_personal_fields():
    x = realistic(fs=512, seconds=30)
    lines = ["Name,Jane Example", "Date of Birth,1 Jan 1980", "Recorded Date,2026-12-01 10:00:00 +0530",
             "Classification,Sinus Rhythm", "Symptoms,", "Software Version,2.0", "Device,Watch7,1",
             "Sample Rate,512 hertz", "", "Lead,Lead I", "Unit,µV", ""] + [f"{v * 1000:.3f}" for v in x[:, 0]]
    e = read_ecg({"ecg_2026-12-01.csv": "\n".join(lines).encode("utf-8")})
    assert e.source == "apple-watch" and e.fs == 512 and e.present == ("I",)
    assert np.allclose(e.signal[:, 0], x[:, 0], atol=1e-3)
    assert "Jane" not in repr(e) and "1980" not in repr(e)
    with pytest.raises(ECGInputError, match="needs all 12 leads"):
        model_window(e)


def test_upload_limits():
    with pytest.raises(ECGInputError, match="limit"):
        read_ecg({"big.csv": b"0" * (26 * 1024 * 1024)})
    with pytest.raises(ECGInputError, match="empty"):
        read_ecg({"a.csv": b"   "})
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("bomb.csv", b"0" * (110 * 1024 * 1024))
    with pytest.raises(ECGInputError, match="more than 100 MB"):
        read_ecg({"bomb.zip": buf.getvalue()})
    with pytest.raises(ECGInputError, match="damaged"):
        read_ecg({"x.zip": b"PK\x03\x04garbage"})


def test_demo_samples_read_cleanly():
    """Every committed demo ECG must read as a full 12-lead, 500 Hz, 10 s recording in millivolts."""
    import pathlib

    folder = pathlib.Path(__file__).parents[1] / "samples"
    heads = sorted(folder.glob("*.hea"))
    assert len(heads) >= 10
    for h in heads:
        e = read_ecg({h.name: h.read_bytes(), h.with_suffix(".dat").name: h.with_suffix(".dat").read_bytes()})
        assert e.fs == 500 and e.seconds == 10 and not e.missing and not e.notes, (h.name, e.summary())
        assert 0.2 < np.percentile(np.abs(e.signal), 99) < 10  # millivolts, not normalised or microvolts


def test_cabrera_inverted_avr_is_flipped():
    """'-aVR' (Cabrera display) holds the negated aVR trace; it must be flipped back, never read upside down."""
    from cardiosense_ml.io.ecg import is_inverted

    assert is_inverted("-aVR") and is_inverted("\u2212aVR") and not is_inverted("aVR") and not is_inverted("-Resp")
    x = realistic()
    cols = {l: x[:, j] for j, l in enumerate(LEADS)}
    cols["-aVR"] = -cols.pop("aVR")
    e = build(cols, 500, "t")
    assert np.allclose(e.signal[:, LEADS.index("aVR")], x[:, LEADS.index("aVR")], atol=1e-5)
    assert any("Cabrera" in n for n in e.notes) and not any("do not agree" in n for n in e.notes)


def test_odd_sampling_rates_fill_the_whole_output():
    from cardiosense_ml.io.ecg import ECG

    for fs, seconds in ((999.9, 60), (499.988, 60), (2047.0, 600), (257.0, 10), (512.0, 10)):
        n = int(round(fs * seconds))
        e = ECG(signal=np.zeros((n, 12), np.float32) + 0.1, fs=fs, source="t")
        for out in (500.0, 100.0):
            r = resample(e, out)
            assert np.isfinite(r).all(), (fs, out)
            assert abs(len(r) - seconds * out) <= 0.001 * seconds * out + 1, (fs, out, len(r))


def test_corrupted_values_are_refused():
    x = realistic(fs=500).astype(np.float64)
    x[100:120, 7] = 1e39
    with pytest.raises(ECGInputError, match="corrupted"):
        build({l: x[:, j] for j, l in enumerate(LEADS)}, 500, "t", units="mV")


def test_reader_guesses_are_cautions():
    x = realistic(fs=500)
    body = "\n".join(",".join(f"{v:.4f}" for v in row) for row in x).encode()  # no header, no rate
    e = read_ecg({"a.csv": body})
    assert any("sampling rate was not stated" in c for c in e.cautions)
    assert any("Channels had no names" in c for c in e.cautions)
    named = "I,II,III,aVR,aVL,aVF,V1,V2,V3,V4,V5,V6\n" + body.decode()
    clean = read_ecg({"b.csv": named.encode()}, fs=500, units="mV")
    assert clean.cautions == []
    swapped = x.copy()
    swapped[:, [0, 1]] = swapped[:, [1, 0]]  # I and II swapped: the limb leads no longer agree
    e = build({l: swapped[:, j] for j, l in enumerate(LEADS)}, 500, "t", units="mV")
    assert any("limb leads do not agree" in c for c in e.cautions)



def test_only_brief_dropouts_are_filled():
    x = realistic(fs=500).astype(np.float64)
    y = x.copy()
    y[1000:1020, 2] = np.nan      # 0.04 s dropout inside III: filled
    y[600:, 0] = np.nan           # lead I stops after 1.2 s: left empty, not a flat line
    e = build({l: y[:, j] for j, l in enumerate(LEADS)}, 500, "t", units="mV", derive_limb=False)
    assert np.isfinite(e.signal[:, 2]).all()
    assert np.isnan(e.signal[600:, 0]).all() and np.isfinite(e.signal[:600, 0]).all()
    assert any("brief dropouts" in n for n in e.notes) and any("only partly recorded" in n for n in e.cautions)


def test_wfdb_format_212_upload(tmp_path):
    wfdb = pytest.importorskip("wfdb")
    x = realistic(fs=500).astype(np.float64)
    wfdb.wrsamp("rec212", fs=500, units=["mV"] * 12, sig_name=list(LEADS), p_signal=x, fmt=["212"] * 12,
                adc_gain=[200.0] * 12, baseline=[0] * 12, write_dir=str(tmp_path))
    e = read_ecg({"rec212.hea": (tmp_path / "rec212.hea").read_bytes(),
                  "rec212.dat": (tmp_path / "rec212.dat").read_bytes()})
    assert e.signal.shape == (5000, 12) and np.abs(e.signal - x).max() < 0.01  # 212 keeps 12 bits: 5 uV steps


def test_microvolts_written_mkv_are_understood():
    x = realistic(fs=500)
    e = build({l: x[:, j] * 1000 for j, l in enumerate(LEADS)}, 500, "t", units="mkV")  # Russian-style microvolts
    assert np.allclose(e.signal, x, atol=1e-4)
