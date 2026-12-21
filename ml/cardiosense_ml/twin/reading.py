"""Rules that look at the served reading: does it read as normal, and can its P waves be compared."""
from __future__ import annotations

import math

# NORM and the sinus rhythms: none changes the shape of a beat (the library is chosen by the same five)
NORMAL_CODES = {"NORM", "SR", "STACH", "SBRAD", "SARRH"}
# rhythms with no P wave of their own before each beat, or no fixed PR: nothing to compare
NO_P_CODES = ("AFIB", "AFLT", "SVTAC", "PSVT", "PACE", "2AVB", "3AVB")


def reads_normal(diagnosis: dict | None, measured: list[dict] | None = None) -> bool:
    """The product reads this ECG as normal: NORM is flagged, nothing abnormal is called "likely", and no finding by
    measurement other than a fast or slow rate (the twin is matched on rate)."""
    d = diagnosis or {}
    if d.get("status") not in ("ok", "caution"):
        return False
    st = {s["code"]: s for s in d.get("statements") or []}
    if not (st.get("NORM") or {}).get("flagged"):
        return False
    if any(s.get("call") == "likely" for c, s in st.items() if c not in NORMAL_CODES):
        return False
    return not any(f["code"] not in ("TACHY", "BRADY") for f in measured or [])


def no_p_rhythm(diagnosis: dict | None) -> str | None:
    """The first rhythm the model calls likely or flags that has no comparable P wave, or None."""
    st = {s["code"]: s for s in (diagnosis or {}).get("statements") or []}
    return next((c for c in NO_P_CODES if c in st and (st[c].get("call") == "likely" or st[c].get("flagged"))), None)


def p_comparable(pr_ms, p_probability, diagnosis: dict | None) -> bool:
    if pr_ms is None or not math.isfinite(pr_ms) or (p_probability is not None and p_probability < 0.5):
        return False
    return no_p_rhythm(diagnosis) is None
