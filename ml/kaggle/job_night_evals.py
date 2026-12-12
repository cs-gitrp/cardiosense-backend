"""Kaggle CPU notebook: three evaluations in one session (Kaggle allows 5 CPU sessions and keeps no queue)."""
# %% [markdown]
# # CardioSense night evaluations (12 Dec 2026)
#
# Three independent evaluations, run one after another in their own Python process, so one failing cannot stop
# the others. Each writes its own results folder under `/kaggle/working/`.
#
# 1. **Learned wave boundaries vs 12SL** (branch `feat/learned-delineation`, code bundle `cardiosense-ml-src`):
#    classical, learned and hybrid intervals on PTB-XL folds 9 and 10; hybrid thresholds chosen on fold 9, fold 10
#    reported once, including a paired comparison on the same records. Targets (fold 10 vs 12SL): QT median error
#    <= 15 ms and >= 60% within 20 ms; QRS <= 6 ms and >= 80% within 10 ms; PR <= 8 ms.
# 2. **Quality gate vs model harm, with a high-pass arm and per-record harm** (code bundle `cardiosense-ml-night`).
# 3. **Limb-electrode reversal checks** (code bundle `cardiosense-ml-night`): rule chosen on folds 1-8, fold 10 once.

# %% Setup
import glob
import os
import subprocess
import sys
import time


def bundle(slug: str) -> str:
    hits = [p for p in glob.glob("/kaggle/input/**/cardiosense_ml/__init__.py", recursive=True) if f"/{slug}/" in p]
    assert hits, f"code bundle {slug} is not attached"
    return os.path.dirname(os.path.dirname(hits[0]))


subprocess.run([sys.executable, "-m", "pip", "install", "-q", "neurokit2", "onnxruntime"], check=True)
MAIN, DELIN = bundle("cardiosense-ml-night"), bundle("cardiosense-ml-src")
for name, path in (("main", MAIN), ("delineation", DELIN)):
    print(f"{name:<12}: {path} | build {open(os.path.join(path, 'cardiosense_ml', 'BUILD')).read().strip()}")
print("PTB-XL      :", glob.glob("/kaggle/input/**/ptbxl_database.csv", recursive=True)[:1])
print("12SL values :", glob.glob("/kaggle/input/**/12sl_global.csv", recursive=True)[:1])
print("pilot models:", sorted(glob.glob("/kaggle/input/**/superdiagnostic_*_s0/model.pt", recursive=True)))
print("CPU cores   :", os.cpu_count())
STATUS = {}


def step(name: str, code_path: str, code: str):
    """Run one evaluation in its own process with its own code bundle; its output streams into this cell."""
    t0 = time.time()
    r = subprocess.run([sys.executable, "-u", "-c", f"import sys; sys.path.insert(0, {code_path!r})\n{code}"])
    STATUS[name] = {"exit_code": r.returncode, "minutes": round((time.time() - t0) / 60, 1)}
    print(f"\n{name}: exit code {r.returncode}, {STATUS[name]['minutes']} min", flush=True)


# %% 1. Learned wave boundaries vs 12SL (folds 9 and 10)
step("delineation", DELIN, """
import glob, os
from cardiosense_ml.delineation.evaluate import run_ptbxl
data = os.path.dirname(glob.glob('/kaggle/input/**/12sl_global.csv', recursive=True)[0])
run_ptbxl(data, '/kaggle/working/delin_eval', workers=os.cpu_count() or 4)
""")

# %% 2. Quality gate vs model harm (high-pass arm, per-record harm)
step("quality_gate", MAIN, """
import glob, os
from pathlib import Path
from cardiosense_ml.quality_calibrate import run
found = {}
for p in sorted(glob.glob('/kaggle/input/**/superdiagnostic_*_s0/model.pt', recursive=True)):
    d = Path(p).parent
    if 'ecgfounder' not in d.name and 'masked' not in d.name:
        found.setdefault(d.name, d)
run(list(found.values()), '/kaggle/working/quality', workers=os.cpu_count() or 4,
    name='quality_gate_vs_model_highpass', with_highpass=True)
""")

# %% 3. Limb-electrode reversal checks
step("reversal", MAIN, """
import os
from cardiosense_ml.reversal_eval import run
run('/kaggle/working/reversal', workers=os.cpu_count() or 4)
""")

# %% [markdown]
# ## Summary

# %% What ran, and the headline numbers of each
import json  # noqa: E402

print(json.dumps(STATUS, indent=1))
for f in ("delin_eval/delineation_vs_12sl.json", "quality/quality_gate_vs_model_highpass.json",
          "reversal/lead_reversal.json"):
    p = f"/kaggle/working/{f}"
    if not os.path.exists(p):
        print("missing:", f)
        continue
    d = json.load(open(p))
    if "fold10" in d:
        for m in ("classical", "learned", "hybrid"):
            e = d["fold10"]["12SL"][m]
            print(f"fold 10 {m:<9}", {k: (round(e[k]["median_abs_error"], 1), round(e[k]["within_tolerance_all"], 3))
                                      for k in ("pr_ms", "qrs_ms", "qt_ms")})
    if "per_record" in d:
        print("gate per record:", d["per_record"])
    if "chosen" in d:
        print("reversal chosen:", d["chosen"], "| fold 10:", d.get("test"))
