"""Writers that turn a 12-lead signal into each hospital format, for the tests (and the API's tests).

They follow the structure of the real files in data/hospital (see its README), written independently of the readers
where that is possible: pydicom writes the DICOM files; the XLI packer here is the inverse of the reader's. Every file
carries made-up personal details (SECRETS) in all the places such files keep them, so a test can check that none of
them comes out again.
"""
from __future__ import annotations

import base64
import io
import struct
import zlib

import numpy as np

LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
EIGHT = ("I", "II", "V1", "V2", "V3", "V4", "V5", "V6")
BORN, TAKEN = "1961-04-23", "2021-10-05"  # 60 years old
SECRETS = ("Quixotezebra", "Wilhelmina", "PIDX73915", "ORDX55120", "Saint Elsewhere", "19610423", "1961-04-23",
           "04-23-1961", "Drfeelgood", "complains of")


def _b64(raw: bytes, width: int = 76) -> str:
    s = base64.b64encode(raw).decode()
    return "\n".join(s[i:i + width] for i in range(0, len(s), width))


def _counts(x: np.ndarray, uv: float) -> np.ndarray:
    return np.round(np.asarray(x, np.float64) * 1000 / uv).astype("<i2")


# ------------------------------------------------------------------------------------------------------------ GE MUSE

def muse(x: np.ndarray, fs: int = 500, uv: float = 4.88, leads=EIGHT, age: str = "60", age_units: str = "YEARS",
         sex: str = "FEMALE", rhythm: bool = True, median: bool = True, crc: bool = True, lead_off=(), extra: str = "",
         doctype: str = '<!DOCTYPE RestingECG SYSTEM "restecg.dtd">', units: str = "MICROVOLTS",
         extra_leads: dict | None = None) -> bytes:
    def wave(kind, columns):
        out = [f"<Waveform><WaveformType>{kind}</WaveformType><WaveformStartTime>0</WaveformStartTime>"
               f"<NumberofLeads>{len(columns)}</NumberofLeads><SampleType>CONTINUOUS_SAMPLES</SampleType>"
               f"<SampleBase>{fs}</SampleBase><SampleExponent>0</SampleExponent>"]
        for name, col in columns.items():
            raw = _counts(col, uv).tobytes()
            out.append(
                f"<LeadData><LeadByteCountTotal>{len(raw)}</LeadByteCountTotal><LeadTimeOffset>0</LeadTimeOffset>"
                f"<LeadSampleCountTotal>{len(raw) // 2}</LeadSampleCountTotal>"
                f"<LeadAmplitudeUnitsPerBit>{uv}</LeadAmplitudeUnitsPerBit>"
                f"<LeadAmplitudeUnits>{units}</LeadAmplitudeUnits><LeadHighLimit>32767</LeadHighLimit>"
                f"<LeadLowLimit>-32768</LeadLowLimit><LeadID>{name}</LeadID>"
                f"<LeadOffsetFirstSample>0</LeadOffsetFirstSample><FirstSampleBaseline>0</FirstSampleBaseline>"
                f"<LeadSampleSize>2</LeadSampleSize><LeadOff>{'TRUE' if name in lead_off else 'FALSE'}</LeadOff>"
                f"<BaselineSway>FALSE</BaselineSway><LeadDataCRC32>{zlib.crc32(raw) if crc else 0}</LeadDataCRC32>"
                f"<WaveFormData>{_b64(raw)}</WaveFormData></LeadData>")
        return "".join(out) + "</Waveform>"

    cols = {l: x[:, LEADS.index(l)] for l in leads} | (extra_leads or {})
    beat = {l: np.resize(c[:600], 600) * 3 for l, c in cols.items()}  # a median that would show if it were read
    return f"""<?xml version="1.0" encoding="ISO-8859-1"?>
{doctype}
<RestingECG>
 <MuseInfo><MuseVersion>9.0.9.18167</MuseVersion></MuseInfo>
 <PatientDemographics><PatientID>PIDX73915</PatientID><PatientAge>{age}</PatientAge><AgeUnits>{age_units}</AgeUnits>
  <DateofBirth>04-23-1961</DateofBirth><Gender>{sex}</Gender><PatientLastName>Quixotezebra</PatientLastName>
  <PatientFirstName>Wilhelmina</PatientFirstName></PatientDemographics>
 <TestDemographics><SiteName>Saint Elsewhere</SiteName><AcquisitionDate>10-05-2021</AcquisitionDate>
  <OverreaderLastName>Drfeelgood</OverreaderLastName></TestDemographics>
 <Order><OrderNumber>ORDX55120</OrderNumber></Order>
 <Diagnosis><DiagnosisStatement><StmtText>complains of chest pain, Confirmed by Drfeelgood</StmtText>
 </DiagnosisStatement></Diagnosis>{extra}
 {wave("Median", beat) if median else ""}
 {wave("Rhythm", cols) if rhythm else ""}
</RestingECG>""".encode("latin-1")


# ------------------------------------------------------------------------------------------------------------ Philips

def lzw_pack(data: bytes) -> bytes:
    """LZW with fixed 10-bit codes, most significant bit first; 1023 ends it; the table stops growing when full."""
    table, codes, at = {bytes([i]): i for i in range(256)}, [], b""
    for k in range(len(data)):
        grown = at + data[k:k + 1]
        if grown in table:
            at = grown
            continue
        codes.append(table[at])
        if len(table) < 1023:
            table[grown] = len(table)
        at = data[k:k + 1]
    codes += [table[at]] * bool(at) + [1023]
    bits = "".join(f"{c:010b}" for c in codes)
    bits += "0" * (-len(bits) % 8)
    return int(bits, 2).to_bytes(len(bits) // 8, "big")


def xli_pack(x: np.ndarray) -> bytes:
    """One lead (int16) as an XLI chunk: first two samples, then second differences one place late, plus 64."""
    s = np.asarray(x, np.int64)
    last = -(s[2:] - 2 * s[1:-1] + s[:-2])
    d = np.concatenate([s[:2], last[1:] + 64, [64]]).astype(np.int16).astype(np.uint16)
    body = lzw_pack((d >> 8).astype(np.uint8).tobytes() + (d & 255).astype(np.uint8).tobytes())
    return struct.pack("<ihh", len(body), 1, int(np.int64(last[0]).astype(np.int16))) + body


def philips(x: np.ndarray, fs: int = 500, uv: float = 5, version: str = "1.04", compressed: bool = True,
            differences: bool | None = None, pulse: bool = True, sex: str = "Female", age: str | None = None,
            encoding: str = "utf-16", waveform: bool = True) -> bytes:
    """version 1.03 keeps rate and resolution in the signal description and names no leads; 1.04 puts them on the
    waveform. differences: store III, aVR, aVL, aVF as differences (default: when compressed, as real files do)."""
    c = [_counts(x[:, j], uv).astype(np.int64) for j in range(12)]
    if pulse:
        step = np.repeat([0, round(1000 / uv), 0], [fs // 10, fs // 5, fs // 10])
        c = [np.concatenate([v, step]) for v in c]
    if compressed if differences is None else differences:
        i, ii, iii, avr, avl, avf = c[:6]
        c[2:6] = [ii - i - iii, -((i + ii) // 2) - avr, (i - iii) // 2 - avl, (ii + iii) // 2 - avf]
    n = len(c[0])
    blank = np.zeros(n, np.int64)
    raw = b"".join(xli_pack(v) for v in c + [blank] * 4) if compressed else np.stack(c).astype("<i2").tobytes()
    ms = f"{n * 1000 / fs:g}"
    old = version == "1.03"
    kind = (f'compressflag="{compressed}" compressmethod="{"XLI" if compressed else "Uncompressed"}" filterflag="True" '
            f'dataencoding="Base64" durationperchannel="{ms}" nbitspersample="16"' if old else
            f'dataencoding="Base64" compression="{"XLI" if compressed else "Uncompressed"}" numberofleads="12" '
            f'leadlabels="{" ".join(LEADS)}" durationperchannel="{ms}" samplespersecond="{fs}" resolution="{uv:g}" '
            f'signaloffset="0" signalsigned="True" bitspersample="16"')
    beat = _b64(_counts(x[:600, 0] * 3, uv).tobytes())
    years = age if age is not None else ("<years>60</years>" if old else "<dateofbirth>1961-04-23</dateofbirth>")
    doc = f"""<?xml version="1.0" encoding="{encoding}"?>
<restingecgdata xmlns="http://www3.medical.philips.com" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" status="New">
 <documentinfo><documentname>PIDX73915.xml</documentname><documenttype>{'SierraECG' if old else 'PhilipsECG'}</documenttype>
  <documentversion>{version}</documentversion><comments>complains of palpitations</comments></documentinfo>
 <userdefines><userdefine><label>Ordering MD</label><value>Drfeelgood</value></userdefine></userdefines>
 <orderinfo><ordernumber>ORDX55120</ordernumber></orderinfo>
 <dataacquisition date="{TAKEN}" time="09:00:00"><acquirer><institutionname>Saint Elsewhere</institutionname></acquirer>
  <signalcharacteristics><samplingrate>{fs}</samplingrate><{'signalresolution' if old else 'resolution'}>{uv:g}</{'signalresolution' if old else 'resolution'}>
   <acquisitiontype>{'STD-12' if old else '10-WIRE'}</acquisitiontype><bitspersample>16</bitspersample>
   <signalsigned>True</signalsigned><numberchannelsallocated>12</numberchannelsallocated></signalcharacteristics></dataacquisition>
 <patient><generalpatientdata><patientid>PIDX73915</patientid><MRN>PIDX73915</MRN>
  <name><lastname>Quixotezebra</lastname><firstname>Wilhelmina</firstname></name>
  <age defaultage="50">{years}</age><sex>{sex}</sex></generalpatientdata></patient>
 <waveforms>{f'<parsedwaveforms {kind}>{_b64(raw)}</parsedwaveforms>' if waveform else ''}
  <repbeats dataencoding="Base64" samplespersec="{fs}" resolution="{uv:g}"><repbeat leadname="I"><waveform duration="1200">{beat}</waveform></repbeat></repbeats>
 </waveforms>
</restingecgdata>"""
    return doc.encode(encoding)  # utf-16 writes the byte order mark, as the real files do


# ----------------------------------------------------------------------------------------------------------- HL7 aECG

def aecg(x: np.ndarray, fs: float = 500, uv: float = 2.5, leads=LEADS, origin: float = 0.0, unit: str = "uV",
         age: str | None = '<value xsi:type="PQ" value="60" unit="a"/>', sex: str = "F", rhythm: bool = True,
         median: bool = True, time: str | None = None, extra: str = "") -> bytes:
    per = {"uV": 1000.0, "mV": 1.0, "V": 1e-3}[unit]  # units per millivolt
    step = uv * per / 1000

    def sequence(name, col):
        digits = np.round((np.asarray(col, np.float64) * per - origin) / step).astype(int)
        return (f'<component><sequence><code code="MDC_ECG_LEAD_{name.upper()}" codeSystem="2.16.840.1.113883.6.24"/>'
                f'<value xsi:type="SLIST_PQ"><origin value="{origin:g}" unit="{unit}"/><scale value="{step:.9g}" unit="{unit}"/>'
                f'<digits>{" ".join(map(str, digits))}</digits></value></sequence></component>')

    clock = time or f'<increment value="{1 / fs:.9g}" unit="s"/>'
    series = lambda kind, cols: (
        f'<series><id extension="PIDX73915"/><code code="{kind}" codeSystem="2.16.840.1.113883.5.4"/><component><sequenceSet>'
        f'<component><sequence><code code="TIME_ABSOLUTE"/><value xsi:type="GLIST_TS"><head value="20211005090000"/>{clock}'
        f'</value></sequence></component>{"".join(sequence(l, c) for l, c in cols.items())}</sequenceSet></component>')
    cols = {l: x[:, LEADS.index(l)] for l in leads}
    beat = series("REPRESENTATIVE_BEAT", {l: c[:600] * 3 for l, c in cols.items()}) + "</series>"
    beat = f"<derivation><derivedSeries>{beat[len('<series>'):-len('</series>')]}</derivedSeries></derivation>" if rhythm \
        else f"<component>{beat}</component>"
    reported = (f'<controlVariable><relatedObservation><code code="21612-7" codeSystem="2.16.840.1.113883.6.1"/>{age}'
                '</relatedObservation></controlVariable>') if age else ""
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<AnnotatedECG xmlns="urn:hl7-org:v3" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" type="Observation">
 <id root="61d1a24f-b47e-41aa-ae95-f8ac302f4eeb" extension="PIDX73915"/><code code="93000"/>
 <effectiveTime><low value="20211005090000"/><high value="20211005090010"/></effectiveTime>
 <componentOf><timepointEvent><componentOf><subjectAssignment><subject><trialSubject><id extension="PIDX73915"/>
  <subjectDemographicPerson><name><family>Quixotezebra</family><given>Wilhelmina</given></name>
   <administrativeGenderCode code="{sex}"/><birthTime value="19610423"/></subjectDemographicPerson></trialSubject></subject>
 </subjectAssignment></componentOf></timepointEvent></componentOf>
 {reported}<pertainsTo><subjectFindingComment><text>complains of dizziness, seen by Drfeelgood</text></subjectFindingComment></pertainsTo>
 {f'<component>{series("RHYTHM", cols)}{beat if median else ""}</series></component>' if rhythm else beat}{extra}
</AnnotatedECG>""".encode("utf-8")


# ------------------------------------------------------------------------------------------------------------- DICOM

SCP_NUMBER = {"I": 1, "II": 2, "V1": 3, "V2": 4, "V3": 5, "V4": 6, "V5": 7, "V6": 8, "III": 61, "aVR": 62, "aVL": 63,
              "aVF": 64}


def dicom(x: np.ndarray, fs: float = 500, sensitivity: float = 1.25, unit: str = "uV", correction: float | None = 1,
          baseline: float | None = 0, leads=LEADS, age: str | None = "060Y", sex: str | None = "F", median: bool = True,
          rhythm: bool = True, syntax: str = "explicit", interpretation: str = "SS", naming: str = "SCPECG",
          padding: bytes | None = None, label: str = "RHYTHM", sop: str = "1.2.840.10008.5.1.4.1.1.9.1.1",
          edit=None) -> bytes:
    """syntax: explicit, implicit or big (endian). naming: SCPECG, MDC or words. edit(ds): last changes before saving."""
    import pydicom
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.sequence import Sequence
    from pydicom.uid import generate_uid

    per = {"uV": 1000.0, "mV": 1.0}[unit]
    fmt = {"SS": "i2", "US": "u2", "SB": "i1", "SL": "i4"}[interpretation]
    order = ">" if syntax == "big" else "<"

    def item(**kw):
        d = Dataset()
        for k, v in kw.items():
            setattr(d, k, v)
        return d

    def group(name, originality, signal):
        g = item(MultiplexGroupTimeOffset="0.0", WaveformOriginality=originality, NumberOfWaveformChannels=len(leads),
                 NumberOfWaveformSamples=len(signal), SamplingFrequency=str(fs), MultiplexGroupLabel=name)
        channels = []
        for l in leads:
            src = item(CodeValue={"SCPECG": f"5.6.3-9-{SCP_NUMBER[l]}", "MDC": f"2:{SCP_NUMBER[l]}", "words": "L1"}[naming],
                       CodingSchemeDesignator={"words": "99VENDOR"}.get(naming, naming), CodeMeaning=f"Lead {l}")
            ch = item(ChannelSourceSequence=Sequence([src]), ChannelSensitivity=str(sensitivity),
                      ChannelSensitivityUnitsSequence=Sequence([item(CodeValue=unit, CodingSchemeDesignator="UCUM",
                                                                     CodeMeaning="unit")]),
                      WaveformBitsStored=8 * np.dtype(fmt).itemsize, ChannelSampleSkew="0")
            if correction is not None:
                ch.ChannelSensitivityCorrectionFactor = str(correction)
            if baseline is not None:
                ch.ChannelBaseline = str(baseline)
            channels.append(ch)
        g.ChannelDefinitionSequence = Sequence(channels)
        g.WaveformBitsAllocated = 8 * np.dtype(fmt).itemsize
        g.WaveformSampleInterpretation = interpretation
        counts = np.round((signal * per - (baseline or 0)) / (sensitivity * (correction or 1)))
        g.add_new("WaveformData", "OW" if np.dtype(fmt).itemsize > 1 else "OB", counts.astype(order + fmt).tobytes())
        if padding is not None:
            g.add_new("WaveformPaddingValue", "OW", padding)
        return g

    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = {"explicit": "1.2.840.10008.1.2.1", "implicit": "1.2.840.10008.1.2",
                                      "big": "1.2.840.10008.1.2.2"}[syntax]
    ds.file_meta.MediaStorageSOPClassUID = ds.SOPClassUID = sop
    ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID = generate_uid()
    ds.Modality, ds.StudyDate, ds.AcquisitionDateTime = "ECG", "20211005", "20211005090000"
    ds.PatientName, ds.PatientID, ds.PatientBirthDate = "Quixotezebra^Wilhelmina", "PIDX73915", "19610423"
    ds.InstitutionName, ds.ReferringPhysicianName, ds.AccessionNumber = "Saint Elsewhere", "Drfeelgood", "ORDX55120"
    ds.PatientComments = "complains of chest pain"
    ds.PatientSex, ds.PatientAge = sex, age
    private = ds.private_block(0x1455, "Quixotezebra", create=True)
    private.add_new(0x01, "LO", "Quixotezebra")
    x = np.asarray(x, np.float64)[:, [LEADS.index(l) for l in leads]]
    ds.WaveformSequence = Sequence(([group(label, "ORIGINAL", x)] if rhythm else [])
                                   + ([group("MEDIAN BEAT", "DERIVED", x[:600] * 3)] if median else []))
    if edit:
        edit(ds)
    out = io.BytesIO()
    pydicom.dcmwrite(out, ds, implicit_vr=syntax == "implicit", little_endian=syntax != "big", enforce_file_format=True)
    return out.getvalue()


WRITERS = {"muse-xml": muse, "philips-xml": philips, "hl7-aecg": aecg, "dicom": dicom}
