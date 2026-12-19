# Real hospital ECG files used by the tests

Openly licensed example files, gzipped. The waveforms are untouched. Identity fields (names, record numbers, staff,
institutions, device ids) were blanked in the MUSE, Philips, Mortara and GE files, although their publishers had already
anonymised them; birth dates are the publishers' placeholders or set to 1 January. Checked 19 Dec 2026.

| File | Written by | From | Licence |
| --- | --- | --- | --- |
| `muse_mac55.xml` | GE MAC 55, MUSE 9.0.9 (a research test patient) | [overdodactyl/musePHI](https://github.com/overdodactyl/musePHI) `inst/extdata/muse/muse_ecg1.xml` | MIT, (c) 2024 Pat Johnson |
| `philips_1_03_heartstart.xml` | Philips HeartStart MRx, SierraECG 1.03 | [sixlettervariables/sierra-ecg-tools](https://github.com/sixlettervariables/sierra-ecg-tools) `1_03/129DYPRG.XML` | MIT, (c) 2014-2024 Christopher A. Watford |
| `philips_1_04_pagewriter.xml` | Philips PageWriter Touch, PhilipsECG 1.04 | the same, `1_04/ad4d3d80-d165_1-04_orig.xml` | MIT, as above |
| `philips_1_04_01_pagewriter.xml` | Philips PageWriter TC, PhilipsECG 1.04.01 | the same, `1_04_01/2020-5-18_15-48-11.xml` | MIT, as above |
| `aecg_hl7_example.xml` | the HL7 aECG standard's example (Mortara ELI 250 waveform, fictional trial) | [FDA/aecg-python](https://github.com/FDA/aecg-python) `subject1_0.xml` | CC0 1.0 |
| `dicom_mortara.dcm` | Mortara EL250 | [pydicom/pydicom](https://github.com/pydicom/pydicom) `waveform_ecg.dcm` | MIT, (c) 2008-2020 Darcy Mason and pydicom contributors |
| `dicom_ge_maclab.dcm` | GE Marquette MACLAB, 240 Hz | [ArturRod/ecg-dicom-web-viewer](https://github.com/ArturRod/ecg-dicom-web-viewer) `example/test_ecg.dcm` | MIT, (c) 2022 Arturo Rodrigo |
| `dicom_biosignal_implicit.dcm` | BioSignal MCONV converter, implicit VR, padding value 0 | [LIRYC-IHU/ecg-hub](https://github.com/LIRYC-IHU/ecg-hub) `test_ecg.dcm` | Apache 2.0, unchanged |

MIT licence text, for the files above marked MIT: Permission is hereby granted, free of charge, to any person obtaining a
copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction,
including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

Apache License 2.0: https://www.apache.org/licenses/LICENSE-2.0
