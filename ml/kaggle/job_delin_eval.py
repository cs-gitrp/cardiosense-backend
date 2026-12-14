"""Kaggle job (CPU): classical vs learned vs hybrid measurements on PTB-XL folds 9 and 10, against 12SL and Uni-G.

Runs the product functions (measure.measure, delineation.measure_learned via ONNX) end to end on the raw 500 Hz
records. Hybrid thresholds are chosen on fold 9; fold 10 is reported once. Inputs: the code bundle (with the exported
model in cardiosense_ml/delineation/weights/) and cardiosense-delin-data (12SL / Uni-G global values).
"""
import glob
import os
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "neurokit2", "onnxruntime"], check=True)
sys.path.insert(0, os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0])))
from cardiosense_ml.delineation.evaluate import run_ptbxl  # noqa: E402

data = os.path.dirname(glob.glob("/kaggle/input/**/12sl_global.csv", recursive=True)[0])
run_ptbxl(data, "/kaggle/working/delin_eval", workers=os.cpu_count() or 4)
