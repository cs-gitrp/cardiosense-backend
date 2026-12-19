"""GE MUSE, Philips, HL7 aECG and DICOM readers: real files, files written from the demo ECGs, hostile files."""
from __future__ import annotations

import base64
import gzip
import io
import re
import struct
import time
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pytest
from hospital_files import LEADS, SECRETS, WRITERS, aecg, dicom, lzw_pack, muse, philips, xli_pack

from cardiosense_ml.io import dicom_ecg, hospital, xli, xmltree
from cardiosense_ml.io.ecg import ECG, ECGInputError
from cardiosense_ml.io.formats import FORMATS, describe
from cardiosense_ml.io.readers import read_ecg

HERE = Path(__file__).parent
REAL = HERE / "data" / "hospital"
SAMPLES = HERE.parent / "samples"
HALF_STEP_UV = {"muse-xml": 2.44, "philips-xml": 2.5, "hl7-aecg": 1.25, "dicom": 0.625}


def real(name: str) -> bytes:
    return gzip.decompress((REAL / f"{name}.gz").read_bytes())


def demo(name: str = "ptbxl00172_crbbb") -> np.ndarray:
    h = SAMPLES / f"{name}.hea"
    return read_ecg({h.name: h.read_bytes(), h.with_suffix(".dat").name: h.with_suffix(".dat").read_bytes()}).signal


@pytest.fixture(scope="module")
def x():
    return demo()


def lead(e: ECG, name: str) -> np.ndarray:
    return e.signal[:, LEADS.index(name)].astype(np.float64)


def read(data: bytes, name: str = "upload.bin") -> ECG:
    return read_ecg({name: data})


# ------------------------------------------------------------------------------------- the demo ECGs, written and read

@pytest.mark.parametrize("kind", WRITERS)
@pytest.mark.parametrize("name", sorted(p.stem for p in SAMPLES.glob("*.hea")))
def test_demo_ecgs_come_back_the_same(kind, name):
    x = demo(name)
    e = read(WRITERS[kind](x))
    assert (e.source, e.fs, e.signal.shape, e.missing) == (kind, 500, x.shape, ())
    assert (e.age, e.sex) == (60, "f")
    error = np.abs(e.signal - x).max(axis=0) * 1000
    stored = [LEADS.index(l) for l in LEADS if l not in e.derived]
    assert error[stored].max() <= HALF_STEP_UV[kind] + 0.01  # half a step of the format's own resolution
    # MUSE stores I and II only: the other limb leads carry both roundings and the demo file's own
    assert error.max() <= (2 * 2.44 + 1.5 if kind == "muse-xml" else HALF_STEP_UV[kind] + 0.01)
    assert e.derived == (("III", "aVR", "aVL", "aVF") if kind == "muse-xml" else ())
    assert not e.cautions


def test_content_decides_not_the_name(x):
    for kind, write in WRITERS.items():
        for name in ("a.xml", "a.txt", "a.csv", "a.dcm", "a.edf", "a"):
            assert read(write(x), name).source == kind
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("export/one.xml", muse(x))
    assert read(buf.getvalue(), "export.zip").source == "muse-xml"
    for name in ("a.xml", "a.dcm"):
        with pytest.raises(ECGInputError, match="whatever its name says"):
            read(b"I,II\n1,2\n3,4\n", name)


# ----------------------------------------------------------------------------------------------------- the real files

def test_real_muse_file():
    """GE MAC 55 through MUSE 9: every stored lead passes the file's checksum, and the machine's own averaged beat
    (which the reader ignores) is found in the recording at the same size."""
    raw = real("muse_mac55.xml")
    e = read(raw, "muse.xml")
    assert (e.source, e.fs, e.seconds, e.age, e.sex, e.missing) == ("muse-xml", 500, 10, 60, "m", ())
    assert e.notes == ["Leads III, aVR, aVL, aVF were computed from leads I and II (Einthoven/Goldberger)."]
    text = raw.decode("latin-1")
    median = text[text.index("<WaveformType>Median"):text.index("<WaveformType>Rhythm")]
    beats = dict(zip(re.findall(r"<LeadID>(\w+)<", median), re.findall(r"<WaveFormData>([^<]+)<", median)))
    assert list(beats) == ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]
    for name, b64 in beats.items():
        _assert_beat_in(lead(e, name), np.frombuffer(base64.b64decode(b64), "<i2") * 4.88 / 1000, name, 0.97, 0.1)


@pytest.mark.parametrize("name,age,sex,seconds", [("philips_1_03_heartstart", 50, "m", 10.528),
                                                  ("philips_1_04_pagewriter", 32, "f", 10.6),
                                                  ("philips_1_04_01_pagewriter", 69, None, 10.6)])
def test_real_philips_files(name, age, sex, seconds):
    e = read(real(f"{name}.xml"))
    assert (e.source, e.fs, e.seconds, e.age, e.sex, e.missing, e.derived) == \
           ("philips-xml", 500, pytest.approx(seconds), age, sex, (), ())
    assert len(e.notes) == 1 and "calibration pulse" in e.notes[0] and not e.cautions
    i, ii, iii, r, l, f = (lead(e, n) for n in LEADS[:6])  # 5 uV steps: within two of them everywhere
    assert np.abs(iii - (ii - i)).max() < 0.0101 and np.abs(r + l + f).max() < 0.0151


def test_real_philips_calibration_pulse_is_one_millivolt_in_every_lead(monkeypatch):
    """The machine's own proof of scale and of the restored leads: its 1 mV pulse is stored as 200, 200, -200, -400,
    -200, 0 in the limb leads, and comes out as 1 mV in all twelve only if the differences are undone correctly."""
    monkeypatch.setattr(hospital, "_calibration_start", lambda data, fs: len(data[0]))
    for name in ("philips_1_03_heartstart", "philips_1_04_pagewriter", "philips_1_04_01_pagewriter"):
        s = read(real(f"{name}.xml")).signal
        assert len(s) == 5500 and np.allclose(s[5350:5450], 1.0) and not s[5300:5350].any() and not s[5450:].any()


def test_real_philips_restored_leads_match_the_machines_own_beats():
    for name, floor in (("philips_1_04_pagewriter", 0.99), ("philips_1_04_01_pagewriter", 0.965)):
        raw = real(f"{name}.xml").decode("utf-16")
        e = read(real(f"{name}.xml"))
        head = re.search(r'<repbeats[^>]*samplespersec="(\d+)" resolution="([\d.]+)"', raw)
        step, uv = int(head[1]) // 500, float(head[2])
        beats = re.findall(r'<repbeat leadname="(\w+)">.*?<waveform[^>]*>([^<]+)</waveform>', raw, re.S)
        assert [b[0] for b in beats] == list(LEADS)
        for label, b64 in beats:
            if name == "philips_1_04_pagewriter" and label == "V3":
                continue  # this electrode was loose: 12 mV of drift in the recording
            a = np.frombuffer(base64.b64decode(b64), "<i2")
            _assert_beat_in(lead(e, label), a[a != 32767][::step] * uv / 1000, label, floor, 0.12)


def _assert_beat_in(recording, beat, name, floor, scale_tolerance):
    n = len(beat)
    w = np.lib.stride_tricks.sliding_window_view(recording, n)
    b = beat - beat.mean()
    r = (w @ b) / (np.sqrt(((w - w.mean(1, keepdims=True)) ** 2).sum(1)) * np.linalg.norm(b) + 1e-12)
    k = int(np.argmax(r))
    assert r[k] > floor, (name, r[k])
    assert np.polyfit(beat, w[k], 1)[0] == pytest.approx(1, abs=scale_tolerance), name


def test_aecg_standard_example():
    raw = real("aecg_hl7_example.xml")
    e = read(raw, "aecg.xml")
    assert (e.source, e.fs, e.seconds, e.age, e.sex, e.missing, e.derived, e.notes) == \
           ("hl7-aecg", 500, 10, 46, "m", (), (), [])
    text = raw.decode("utf-8")
    for label in ("I", "AVR", "V6"):  # 2.5 uV a step in this file
        digits = re.search(rf'MDC_ECG_LEAD_{label}"[^>]*/>.*?<digits>([^<]+)<', text, re.S)[1].split()
        assert len(digits) == 5000
        name = label.replace("AV", "aV")
        assert np.allclose(lead(e, name), np.array(digits, float) * 0.0025, atol=1e-6)


@pytest.mark.parametrize("name,fs,age,sex", [("dicom_mortara", 1000, 42, "f"), ("dicom_ge_maclab", 240, 55, "m"),
                                             ("dicom_biosignal_implicit", 500, 55, "f")])
def test_real_dicom_files_match_pydicoms_own_scaling(name, fs, age, sex):
    import pydicom

    raw = real(f"{name}.dcm")
    e = read(raw, "x.dcm")
    assert (e.source, e.fs, e.seconds, e.age, e.sex, e.missing, e.derived, e.notes) == \
           ("dicom", fs, 10, age, sex, (), (), [])
    ds = pydicom.dcmread(io.BytesIO(raw))
    group = ds.WaveformSequence[0]
    unit = group.ChannelDefinitionSequence[0].ChannelSensitivityUnitsSequence[0].CodeValue
    order = [c.ChannelSourceSequence[0].CodeMeaning.split("Lead ")[1].split()[0] for c in group.ChannelDefinitionSequence]
    theirs = ds.waveform_array(0) * {"uV": 1e-3, "mV": 1.0}[unit]
    for j, label in enumerate(order):
        assert np.allclose(lead(e, label), theirs[:, j], atol=1e-6), label


def test_every_format_says_what_it_was_checked_on():
    d = describe(25)
    by = {f["source"]: f for f in d["formats"]}
    assert set(by) == {"wfdb", "csv", "json", "npy", "edf", "apple-watch", *WRITERS}
    assert {f["checked_on"]["kind"] for f in FORMATS} <= {"public_records", "vendor_files", "standard_example", "own_files"}
    assert by["hl7-aecg"]["checked_on"]["kind"] == "standard_example"  # no vendor export of this one was found
    assert by["edf"]["checked_on"]["kind"] == by["apple-watch"]["checked_on"]["kind"] == "own_files"


# ---------------------------------------------------------------------------------------------- variants of each format

def test_muse_variants(x):
    e = read(muse(x, sex="UNKNOWN", age="18", age_units="MONTHS", uv=2.5, fs=250))
    assert (e.fs, e.age, e.sex) == (250, 1.5, None)
    assert np.allclose(lead(e, "V4"), x[:, 9], atol=0.00126)
    more = read(muse(x, extra_leads={"V3R": x[:, 8], "V4R": x[:, 9], "Wilhelmina": x[:, 0]}))
    assert more.notes[0] == "Ignored channels that are not standard ECG leads: V3R, V4R and 1 with another name."
    off = read(muse(x, lead_off=("V2",)))
    assert any(n.startswith("The ECG machine marked lead V2 as disconnected") for n in off.cautions)
    raw = muse(x).replace(b"<LeadDataCRC32>", b"<LeadDataCRC32>1", 1)  # the averaged beat's: not read, so no matter
    assert not read(raw).cautions
    at = raw.rindex(b"<LeadDataCRC32>")
    changed = read(raw[:at] + re.sub(rb"<LeadDataCRC32>\d+", b"<LeadDataCRC32>12345", raw[at:]))
    assert any(n.startswith("The file's own checksum does not match lead V6") for n in changed.cautions)
    assert not read(muse(x, crc=False)).cautions  # 0: the writer gave none
    gap = x.copy()
    gap[1000:1020, 6] = -32768 * 4.88 / 1000  # the code for "no value"
    filled = read(muse(gap))
    assert np.abs(lead(filled, "V1")).max() < 5 and any("filled by interpolation" in n for n in filled.notes)


def test_muse_takes_the_rhythm_recording_with_the_most_leads(x):
    right = muse(x[:, :] * 0 + 0.5, leads=("I",), median=False).decode("latin-1")
    extra = right[right.index("<Waveform>"):right.index("</Waveform>") + len("</Waveform>")]
    e = read(muse(x, extra=extra))
    assert np.allclose(lead(e, "I"), x[:, 0], atol=0.003) and any("2 rhythm recordings" in n for n in e.notes)


def test_philips_variants(x):
    for kw in ({"version": "1.03", "encoding": "utf-8"}, {"version": "1.03", "compressed": False},
               {"compressed": False}, {"compressed": False, "differences": True}, {"pulse": False}, {"uv": 2.5},
               {"fs": 1000}):
        e = read(philips(x, **kw))
        step = kw.get("uv", 5)
        assert e.signal.shape == x.shape and np.abs(e.signal - x).max() * 1000 <= step / 2 + 0.01, kw
        assert (e.age, e.sex, e.fs) == (60, "f", kw.get("fs", 500)), kw
        assert bool(e.notes) == kw.get("pulse", True), kw
    assert read(philips(x, age="<months>30</months>")).age == 2.5
    assert read(philips(x, age="")).age is None  # only defaultage="50" is left, which is not the patient's
    resaved = philips(x, encoding="utf-8").replace(b'encoding="utf-8"', b'encoding="utf-16"')  # a common mistake
    assert read(resaved).source == "philips-xml"


def test_aecg_variants(x):
    for kw in ({"unit": "mV", "uv": 1}, {"origin": 100, "uv": 5}, {"uv": 1, "time": '<increment value="2" unit="ms"/>'},
               {"leads": ("I", "II", "V1", "V2", "V3", "V4", "V5", "V6")}):
        e = read(aecg(x, **kw))
        assert e.fs == 500 and np.abs(lead(e, "V5") - x[:, 10]).max() * 1000 <= kw.get("uv", 2.5) / 2 + 0.01, kw
        assert not e.missing
    assert read(aecg(x, age='<value xsi:type="PQ" value="8" unit="mo"/>')).age == 0.67
    assert read(aecg(x, age=None)).age == 60  # from the birth date and the recording's date
    assert read(aecg(x, sex="UN")).sex is None
    assert read(aecg(x, fs=499.9999999)).fs == 500


def test_dicom_variants(x):
    for kw in ({"syntax": "implicit"}, {"syntax": "big"}, {"naming": "MDC"}, {"naming": "words"}, {"correction": None, "baseline": None},
               {"unit": "mV", "sensitivity": 0.00125}, {"correction": 2, "sensitivity": 0.5},
               {"interpretation": "SL", "sensitivity": 1}, {"interpretation": "US", "baseline": -20000}):
        e = read(dicom(x, **kw))
        assert e.signal.shape == x.shape and np.abs(e.signal - x).max() * 1000 <= 0.63, kw
        assert (e.age, e.sex, e.fs) == (60, "f", 500), kw
    assert read(dicom(x, age="009M")).age == 0.75
    assert read(dicom(x, age=None)).age == 60
    assert read(dicom(x, age="", sex="O")).sex is None
    bare = dicom(x)[132:]  # no preamble
    assert read(bare).source == "dicom"


def test_dicom_padding(x):
    cut = x.copy()
    cut[4500:] = -32768 * 1.25 / 1000
    e = read(dicom(cut, padding=b"\x00\x80"))
    assert np.isnan(e.signal[4500:]).all() and np.isfinite(e.signal[:4500]).all()
    # a padding value of 0 (as a real converter writes): zero crossings are signal, a long empty end is not
    e = read(dicom(x, padding=b"\x00\x00"))
    assert np.isfinite(e.signal).all() and not e.notes
    cut[4500:] = 0
    assert np.isnan(read(dicom(cut, padding=b"\x00\x00")).signal[4500:]).all()


def test_ages():
    y = hospital.PER_YEAR
    assert hospital.age_years("60") == 60 and hospital.age_years("18", y["months"]) == 1.5
    assert hospital.age_years("10", y["days"]) == 0.03
    for bad in ("", None, "0", "000", "999", "-4", "unknown", "nan", "inf", "1e400"):
        assert hospital.age_years(bad) is None, bad
    d = hospital.parse_date
    assert hospital.age_between(d("19610423"), d("2021-04-22")) == 59
    assert hospital.age_between(d("19610423"), d("20210423093000")) == 60
    assert hospital.age_between(d("20210101"), d("20210301")) == 0.17
    assert hospital.age_between(d("20210101"), d("20200101")) is None
    assert hospital.age_between(d("18000101"), d("20200101")) is None
    assert d("19611399") is None and d("04-23-1961", month_first=True).year == 1961 and d("garbage") is None


# ------------------------------------------------------------------------------------------------- what is turned down

def _drop(data: bytes, pattern: bytes) -> bytes:
    out, n = re.subn(pattern, b"", data, flags=re.S)
    assert n, pattern
    return out


def _ds(**values):
    def edit(ds):
        for k, v in values.items():
            setattr(ds.WaveformSequence[0], k, v)
    return edit


def _channel(j, fn):
    return lambda ds: fn(ds.WaveformSequence[0].ChannelDefinitionSequence[j])


def test_refusals_say_why(x):
    cases = [
        (muse(x, rhythm=False), "only averaged beats"),
        (muse(x, rhythm=False, median=False), "no waveform"),
        (philips(x, waveform=False), "only averaged beats"),
        (aecg(x, rhythm=False), "only averaged beats"),
        (dicom(x, rhythm=False), "only averaged beats"),
        (dicom(x[:600], median=False, label="BEAT 1", edit=_ds(WaveformOriginality="DERIVED")), "only averaged beats"),
        (dicom(x, rhythm=False, median=False), "no ECG waveform"),
        (dicom(x, rhythm=False, median=False, sop="1.2.840.10008.5.1.4.1.1.104.1"), "PDF report"),
        (muse(x[:500]), "at least 2.5 s"),
        (_drop(muse(x), rb"<LeadAmplitudeUnitsPerBit>[^<]*</LeadAmplitudeUnitsPerBit>"), "amplitude per bit"),
        (muse(x, units="FURLONGS"), "amplitude unit"),
        (_drop(muse(x), rb"<SampleBase>\d+</SampleBase>"), "sampling rate"),
        (_drop(philips(x, encoding="utf-8"), rb'resolution="5"|<resolution>5</resolution>'), "amplitude per step"),
        (_drop(philips(x, encoding="utf-8"), rb'leadlabels="[^"]*"|<acquisitiontype>[^<]*</acquisitiontype>'), "does not name its leads"),
        (philips(x, encoding="utf-8").replace(b'"XLI"', b'"ZIP"'), "compression this reader does not know"),
        (philips(x, encoding="utf-8").replace(b'bitspersample="16"', b'bitspersample="12"'), "16-bit"),
        (_drop(aecg(x), rb"<increment[^>]*>"), "sampling rate"),
        (_drop(aecg(x), rb"<scale[^>]*>"), "amplitude scale"),
        (aecg(x).replace(b"<digits>", b"<digits>NaN ", 1), "not numbers"),
        (aecg(x).replace(b"<digits>", b"<digits>1e999 ", 1), "not numbers"),
        (aecg(x).replace(b"MDC_ECG_LEAD_V2", b"MDC_ECG_LEAD_V1", 1), "appears twice"),
        (dicom(x, edit=_ds(WaveformSampleInterpretation="MB")), "does not know"),
        (dicom(x, edit=_ds(NumberOfWaveformSamples=50000)), "cut short"),
        (dicom(x, edit=_ds(NumberOfWaveformSamples=5_000_000)), "far longer"),
        (dicom(x, edit=_ds(NumberOfWaveformChannels=11)), "does not describe all of its channels"),
        (dicom(x, edit=_channel(3, lambda c: delattr(c, "ChannelSensitivity"))), "amplitude scale"),
        (dicom(x, edit=_channel(3, lambda c: setattr(c.ChannelSourceSequence[0], "CodeMeaning", "Lead V1"))), "two different leads"),
        (dicom(x, edit=_channel(3, lambda c: setattr(c, "ChannelSampleSkew", "300"))), "different times"),
        (b"<html><body>hello</body></html>", "not an ECG format"),
        (b"<CardiologyXML><PatientInfo/></CardiologyXML>", "CardioSoft"),
    ]
    for k, (data, why) in enumerate(cases):
        with pytest.raises(ECGInputError, match=why):
            read(data)
            pytest.fail(f"case {k} ({why}) was read")


def test_dicom_compressed_as_a_whole_is_refused(x):
    """The library would inflate it without a limit."""
    import pydicom

    ds = pydicom.dcmread(io.BytesIO(dicom(x)))
    ds.file_meta.TransferSyntaxUID = "1.2.840.10008.1.2.1.99"
    out = io.BytesIO()
    pydicom.dcmwrite(out, ds, implicit_vr=False, little_endian=True)
    with pytest.raises(ECGInputError, match="deflated"):
        read(out.getvalue())
    ds.file_meta.TransferSyntaxUID = "1.2.840.10008.1.2.4.50"  # JPEG: only pictures use it
    out = io.BytesIO()
    pydicom.dcmwrite(out, ds, implicit_vr=False, little_endian=True)
    with pytest.raises(ECGInputError, match="compressed"):
        read(out.getvalue())


def test_muse_leads_that_start_apart_are_refused(x):
    raw = muse(x)
    at = raw.rindex(b"<LeadTimeOffset>0<")
    with pytest.raises(ECGInputError, match="different times"):
        read(raw[:at] + raw[at:].replace(b"<LeadTimeOffset>0<", b"<LeadTimeOffset>2500<", 1))


# ------------------------------------------------------------------------------------------------------------- privacy

def test_nothing_personal_survives(x, caplog, capfd, recwarn):
    import logging

    caplog.set_level(logging.DEBUG)
    said = []
    for kind, write in WRITERS.items():
        data = write(x)
        held = data.decode("utf-16") if data[:2] in (b"\xff\xfe", b"\xfe\xff") else data.decode("latin-1")
        assert sum(s in held for s in SECRETS) >= 6, kind  # the file really does carry them
        e = read(data)
        said.append(repr(vars(e)) + repr(e.summary()))
        for cut in range(200, len(data), max(1, len(data) // 25)):  # messages about broken files
            try:
                read(data[:cut])
            except ECGInputError as err:
                said.append(str(err))
    spoken = "\n".join(said) + caplog.text + "".join(capfd.readouterr()) + "".join(str(w.message) for w in recwarn)
    for s in SECRETS:
        assert s.lower() not in spoken.lower(), s


def test_the_xml_tree_never_holds_personal_text(x):
    for data in (muse(x), philips(x), aecg(x)):
        tree = xmltree.parse(data)
        held = " ".join((n.text or "") + " ".join(n.attrib.values()) for n in tree.iter())
        for s in SECRETS:
            if s not in ("1961-04-23", "04-23-1961", "19610423"):  # a birth date is kept until the age is worked out
                assert s not in held


# -------------------------------------------------------------------------------------------------------- hostile files

def _refused_quickly(data: bytes, match: str, seconds: float = 8.0):
    t = time.perf_counter()
    with pytest.raises(ECGInputError, match=match):
        read(data)
    assert time.perf_counter() - t < seconds


def test_entities_and_external_references_are_refused(x, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("500")
    laughs = '<!DOCTYPE RestingECG [<!ENTITY a "ha">' + "".join(
        f'<!ENTITY {chr(98 + k)} "{f"&{chr(97 + k)};" * 10}">' for k in range(9)) + "]>"
    for doctype in (laughs, f'<!DOCTYPE RestingECG [<!ENTITY x SYSTEM "{secret.as_uri()}">]>',
                    '<!DOCTYPE RestingECG [<!ENTITY % p SYSTEM "http://127.0.0.1:9/x.dtd"> %p;]>'):
        data = muse(x, doctype=doctype).replace(b"<SampleBase>500", b"<SampleBase>&x;")
        _refused_quickly(data, "entities")
    assert read(muse(x)).source == "muse-xml"  # the plain DOCTYPE every MUSE file carries is fine


def test_xml_bombs_are_refused_quickly():
    many = b"<RestingECG>" + b"<a/>" * 5_000_000 + b"</RestingECG>"
    _refused_quickly(many, "far more elements")
    _refused_quickly(b"<RestingECG>" + b"<a>" * 500_000, "nested far deeper")
    attrs = b" ".join(b'a%d=""' % k for k in range(1_500_000))
    _refused_quickly(b"<RestingECG><b " + attrs + b"/></RestingECG>", "single tag")
    _refused_quickly(b"<RestingECG><!--" + b"x" * 20_000_000 + b"--></RestingECG>", "single tag")
    _refused_quickly(b"<RestingECG>", "damaged or cut short")


def test_xli_bombs_and_damage():
    s = np.round(200 * np.sin(np.arange(5000) / 20)).astype(np.int64)
    s[100:110] = [32767, -32768] * 5  # 16-bit arithmetic wraps on purpose
    assert np.array_equal(xli.decode(xli_pack(s), 1, 5000)[0], s)
    for n in (4999, 5001):
        with pytest.raises(ECGInputError):
            xli.decode(xli_pack(s), 1, n)
    chunk = lzw_pack(b"\0" * 2_000_000)  # 10-bit codes: a few kilobytes
    with pytest.raises(ECGInputError, match="damaged"):
        xli.lzw_decode(chunk, 10_000)
    rng = np.random.default_rng(0)
    for _ in range(300):
        junk = rng.integers(0, 256, int(rng.integers(1, 400)), np.uint8).tobytes()
        with pytest.raises(ECGInputError):
            xli.lzw_decode(junk, 100_000)
    with pytest.raises(ECGInputError, match="cut short"):
        xli.decode(struct.pack("<ihh", 2**31 - 1, 1, 0) + b"abc", 1, 10)


def _dicom_shell(body: bytes) -> bytes:
    uid = b"1.2.840.10008.1.2.1\0"
    element = struct.pack("<HH2sH", 2, 0x10, b"UI", len(uid)) + uid
    return b"\0" * 128 + b"DICM" + struct.pack("<HH2sHI", 2, 0, b"UL", 4, len(element)) + element + body


def test_dicom_bombs_are_refused_quickly():
    item = b"\xfe\xff\x00\xe0"
    sequence = lambda body, n=None: struct.pack("<HH2sHI", 0x5400, 0x100, b"SQ", 0, len(body) if n is None else n) + body
    _refused_quickly(_dicom_shell(sequence((item + b"\0\0\0\0") * 2_500_000)), "far more elements")
    _refused_quickly(_dicom_shell(sequence((item + b"\0\0\0\0") * 2_500_000, 0xFFFFFFFF)), "far more elements")
    small = b"".join(struct.pack("<HH2sH", 0x0009 + 2 * (k >> 16), k & 0xFFFF, b"LO", 0) for k in range(1_000_000))
    _refused_quickly(_dicom_shell(sequence(item + struct.pack("<I", len(small)) + small)), "far more elements")
    _refused_quickly(_dicom_shell(small), "far more elements")
    nested = (struct.pack("<HH2sHI", 0x5400, 0x100, b"SQ", 0, 0xFFFFFFFF) + item + b"\xff\xff\xff\xff") * 100_000
    _refused_quickly(_dicom_shell(nested), "damaged")


def test_too_large_after_unzipping():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("a.xml", b"<RestingECG>" + b" " * (30 * 1024 * 1024) + b"</RestingECG>")
    with pytest.raises(ECGInputError, match="larger than 25 MB"):
        read(buf.getvalue(), "a.zip")


@pytest.mark.parametrize("kind", ["muse_mac55.xml", "philips_1_04_pagewriter.xml", "philips_1_03_heartstart.xml",
                                  "aecg_hl7_example.xml", "dicom_ge_maclab.dcm", "dicom_biosignal_implicit.dcm"])
def test_truncated_and_mutated_files_never_crash(kind):
    """Every outcome is a reading or a plain refusal. Deterministic; a longer run is in the commit's report."""
    data, rng = real(kind), np.random.default_rng(len(kind))
    outcomes = {"read": 0, "refused": 0}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for trial in range(60):
            b = bytearray(data)
            if trial % 3 == 0:
                b = b[: int(rng.integers(0, len(b)))]
            elif trial % 3 == 1:  # damage the headers more than the samples
                for _ in range(int(rng.integers(1, 12))):
                    b[int(rng.integers(0, min(len(b), 20000)))] = int(rng.integers(0, 256))
            else:
                at, n = int(rng.integers(0, len(b))), int(rng.integers(1, 3000))
                b[at:at + n] = b[at:at + n] * 2 if trial % 2 else b""
            try:
                e = read(bytes(b), "x.xml" if kind.endswith("xml") else "x.dcm")
                assert isinstance(e, ECG) and np.nanmax(np.abs(e.signal)) <= 1000
                outcomes["read"] += 1
            except ECGInputError as err:
                assert 10 < len(str(err)) < 300
                outcomes["refused"] += 1
    assert outcomes["refused"] > 10


def test_a_library_missing_on_the_server_is_not_blamed_on_the_file(x, monkeypatch):
    import sys

    for module, data in (("defusedxml.common", muse(x)), ("pydicom", dicom(x))):
        with monkeypatch.context() as m:
            m.setitem(sys.modules, module, None)
            with pytest.raises(ImportError):
                read(data)


def test_labels_from_dicom_words():
    name = lambda text: dicom_ecg._LEAD_WORDS.match(text)
    assert name("Lead I (Einthoven)")[1] == "I" and name("aVR, augmented voltage, right")[1] == "aVR"
    assert name("Lead V1")[1] == "V1" and name("III")[1] == "III"
    for other in ("Lead I-b", "V1R", "V10", "Invasive pressure", "Lead IV", "Impedance"):
        assert name(other) is None, other
