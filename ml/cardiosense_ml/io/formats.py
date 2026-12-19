"""What each supported file format is, and what its reader was really checked on (served at GET /v1/ecg/formats).

`source` is what a reading's `summary.source` says. `checked_on.kind`:
  public_records    recordings from public research databases
  vendor_files      files written by the maker's own ECG machine or system
  standard_example  the example file published with the standard
  own_files         only files we wrote ourselves to the format's layout
Every hospital format was also checked with the demo ECGs written into it and read back. None has been tried at scale in
a hospital: other software versions and settings may differ from the few files listed.
"""
from __future__ import annotations

FORMATS: list[dict] = [
    {"source": "wfdb", "name": "WFDB record", "extensions": [".hea", ".dat", ".mat", ".zip"], "group": "general",
     "how": "The .hea file together with its signal file, or both in a .zip.",
     "checked_on": {"kind": "public_records", "detail": "PTB-XL and the PhysioNet challenge databases."}},
    {"source": "csv", "name": "Table of samples (CSV, TSV, TXT)", "extensions": [".csv", ".tsv", ".txt"], "group": "general",
     "how": "One column (or row) per lead, with lead names in the first row if possible.",
     "checked_on": {"kind": "own_files", "detail": "Common layouts; there is no one standard."}},
    {"source": "json", "name": "JSON", "extensions": [".json"], "group": "general",
     "how": "A 'signal' table, or one list of samples per lead.",
     "checked_on": {"kind": "own_files", "detail": "Common layouts; there is no one standard."}},
    {"source": "npy", "name": "NumPy array", "extensions": [".npy"], "group": "general",
     "how": "A table of samples with 12 (or 8) leads.",
     "checked_on": {"kind": "own_files", "detail": "Arrays written by NumPy."}},
    {"source": "edf", "name": "EDF / EDF+", "extensions": [".edf"], "group": "general",
     "how": "Channels named like ECG leads, all at one sampling rate.",
     "checked_on": {"kind": "own_files", "detail": "Files written with the pyEDFlib library, none from a machine."}},
    {"source": "apple-watch", "name": "Apple Watch ECG export", "extensions": [".csv"], "group": "watch",
     "how": "One CSV file from the Health app's export. It holds one lead.",
     "checked_on": {"kind": "own_files", "detail": "Files in Apple's layout, none from a real watch."}},
    {"source": "muse-xml", "name": "GE MUSE XML", "extensions": [".xml"], "group": "hospital",
     "how": "A resting ECG exported from GE MUSE as XML, with its waveforms.",
     "checked_on": {"kind": "vendor_files", "detail": "Test exports of one recording from MUSE 9 and a MAC 55 machine."},
     "limits": ["Files with only averaged beats are refused.",
                "III, aVR, aVL and aVF are computed from leads I and II, as MUSE stores eight leads."]},
    {"source": "philips-xml", "name": "Philips ECG XML", "extensions": [".xml"], "group": "hospital",
     "how": "SierraECG 1.03 or PhilipsECG 1.04 XML, as PageWriter machines, HeartStart monitors and TraceMasterVue "
            "export it.",
     "checked_on": {"kind": "vendor_files", "detail": "Four recordings: a HeartStart MRx (1.03), two PageWriter Touch "
                                                      "(1.04) and a PageWriter TC (1.04.01)."},
     "limits": ["Files with only averaged beats are refused.",
                "Philips does not publish its compression (XLI); it is read from a public description of it."]},
    {"source": "hl7-aecg", "name": "HL7 annotated ECG (aECG)", "extensions": [".xml"], "group": "hospital",
     "how": "The HL7 v3 XML format used in drug trials, with a rhythm series.",
     "checked_on": {"kind": "standard_example", "detail": "The standard's own example, a Mortara ELI 250 recording. No "
                                                          "export from a hospital system has been tried."},
     "limits": ["Files with only averaged beats are refused."]},
    {"source": "dicom", "name": "DICOM ECG", "extensions": [".dcm"], "group": "hospital",
     "how": "A DICOM waveform file with ECG leads (12-lead ECG, General ECG or similar).",
     "checked_on": {"kind": "vendor_files", "detail": "Three recordings: a Mortara EL250, a GE Marquette MACLAB and a "
                                                      "BioSignal converter."},
     "limits": ["Files with only averaged beats are refused.",
                "Compressed DICOM, and DICOM files that hold a PDF or a picture of an ECG, are refused."]},
]


def describe(max_upload_mb: int) -> dict:
    return {"formats": FORMATS, "max_upload_mb": max_upload_mb,
            "recognised_by": "what the file holds, not its name, for hospital formats",
            "privacy": "Names, identifiers, dates and free text in a file are dropped while it is read. Only the "
                       "recording, and the age and sex if the file states them, are used."}
