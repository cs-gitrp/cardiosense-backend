"""Kaggle job (CPU), 100 Hz only: verify PTB-XL 1.0.3 against SHA256SUMS and write the model-ready cache to /kaggle/working/ptbxl."""
import glob
import os
import subprocess
import sys

ml_root = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True)[0]))
ptbxl = os.path.dirname(glob.glob("/kaggle/input/**/ptbxl_database.csv", recursive=True)[0])
print("code:", ml_root, "| data:", ptbxl, "| cpus:", os.cpu_count(), flush=True)
sys.exit(subprocess.call([sys.executable, "-m", "cardiosense_ml", "prepare-ptbxl", "--data", ptbxl,
                          "--out", "/kaggle/working/ptbxl", "--no-500", "--workers", str(os.cpu_count() or 4)], cwd=ml_root))
