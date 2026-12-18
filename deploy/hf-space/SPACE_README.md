---
title: CardioSense API
emoji: 🫀
colorFrom: red
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
python_version: "3.12"
startup_duration_timeout: 30m
short_description: ECG reading that says when it can't tell (research demo)
pinned: false
---

# CardioSense API

Research demonstration, not a medical device. Reads a 12-lead ECG (or a printout, or fewer leads), measures the
intervals with a learned wave-boundary model, and gives each of 71 PTB-XL statements a probability and a call
(likely / unlikely / can't tell) with a stated error guarantee, or declines with the reason.

All models run on the CPU (ONNX Runtime); the ZeroGPU hardware is only what free accounts host Gradio Spaces on.
API docs: `/docs`.

Photo reading (`POST /v1/ecg/image`, when this Space was assembled with `--digitiser`) uses
[Open-ECG-Digitizer](https://github.com/Ahus-AIM/Open-ECG-Digitizer) (Stenhede et al., Akershus University Hospital,
npj Digital Medicine 2026), pinned at commit 345f44e, unchanged, under CC BY-SA 4.0 (`digitiser/open-ecg-digitizer/LICENSE`).
The printed text is read with RapidOCR and PaddleOCR's PP-OCRv4 models (both Apache-2.0).
