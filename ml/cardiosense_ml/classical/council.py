"""The council: three readers' votes on a finding, whether they agree, and what that was worth on PTB-XL fold 10.

Definitions are the pre-registered ones (kaggle/job_classical_reader.py, section 5):
  deep model, classical reader   likely = yes, unlikely = no, can't tell = no vote
  textbook rules                 "met" = yes only for rules whose "met" was right at least half of the time on fold 9;
                                 "not met" = no only for rules that find at least half of the cases there; else no vote
  agreement                      agree: at least two votes, all the same; disagree: a yes and a no; can't tell: fewer
                                 than two votes
"""
from __future__ import annotations

import numpy as np

YES, NO, NONE = 1, 0, -1
AGREE, DISAGREE, UNSURE = 1, 0, -1
AGREEMENT_NAMES = {AGREE: "agree", DISAGREE: "disagree", UNSURE: "can't tell"}
MIN_MET, MIN_PPV, MIN_SENS = 5, 0.5, 0.5


def agreement(votes) -> np.ndarray:
    """votes: the readers' vote arrays (YES / NO / NONE), same shape. Returns AGREE / DISAGREE / UNSURE."""
    v = np.stack([np.asarray(x) for x in votes])
    yes, no = (v == YES).sum(0), (v == NO).sum(0)
    return np.where((yes > 0) & (no > 0), DISAGREE, np.where(yes + no >= 2, AGREE, UNSURE)).astype(np.int8)


def rule_counts(verdict: np.ndarray, y: np.ndarray) -> dict:
    """Which of a rule's verdicts count as a vote, decided on fold 9. verdict: 1 met, 0 not met, -1 not measurable."""
    v, y = np.asarray(verdict), np.asarray(y).astype(bool)
    met, pos = v == 1, y & (v != -1)
    ppv = float(y[met].mean()) if met.any() else None
    sens = float(met[pos].mean()) if pos.any() else None
    return {"met_counts": bool(met.sum() >= MIN_MET and ppv >= MIN_PPV),
            "not_met_counts": bool(sens is not None and sens >= MIN_SENS),
            "fold9": {"met": int(met.sum()), "positives": int(pos.sum()), "ppv": None if ppv is None else round(ppv, 4),
                      "sensitivity": None if sens is None else round(sens, 4)}}


def rule_vote(verdict, counts: dict | None) -> np.ndarray:
    v = np.asarray(verdict)
    out = np.full(v.shape, NONE, np.int8)
    if counts:
        if counts["met_counts"]:
            out[v == 1] = YES
        if counts["not_met_counts"]:
            out[v == 0] = NO
    return out


# ------------------------------------------------------------------------------------------- what agreement was worth
def patient_weights(patients: np.ndarray, n_boot: int, seed: int = 0) -> np.ndarray:
    """[n_boot, records]: how often each record is in each resample, patients drawn with replacement."""
    u, idx = np.unique(patients, return_inverse=True)
    rng = np.random.default_rng(seed)
    w = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(n_boot)])
    return w[:, idx].astype(np.float64)


def _ci(v) -> list[float] | None:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)] if len(v) > 50 else None


def _r(v) -> float | None:
    return None if v is None or not np.isfinite(v) else round(float(v), 4)


def _share(num: np.ndarray, den: np.ndarray, W: np.ndarray) -> tuple[dict, np.ndarray]:
    """num, den: counts per record. The pooled share with its patient-bootstrap interval, and the resampled shares."""
    with np.errstate(invalid="ignore", divide="ignore"):
        boots = (W @ num) / (W @ den)
        p = num.sum() / den.sum() if den.sum() else np.nan
    return {"share": _r(p), "ci95": _ci(boots), "k": int(num.sum()), "n": int(den.sum())}, boots


def worth(model: np.ndarray, agree: np.ndarray, y: np.ndarray, W: np.ndarray, call: int) -> dict:
    """For the deep model's "likely" (call=YES: how often right) or "unlikely" (call=NO: how often wrong), by agreement.
    model, agree, y: [records, findings]."""
    y = np.asarray(y).astype(bool)
    hit = y  # likely and present = right; unlikely and present = wrong
    out, boots = {}, {}
    for name, code in (("agree", AGREE), ("disagree", DISAGREE), ("cant_tell", UNSURE)):
        g = (model == call) & (agree == code)
        out[name], boots[name] = _share((g & hit).sum(1), g.sum(1), W)
    g = model == call
    out["all"], _ = _share((g & hit).sum(1), g.sum(1), W)
    a, d = out["agree"]["share"], out["disagree"]["share"]
    if a is not None and d is not None:
        out["difference_agree_minus_disagree"] = {"value": _r(a - d), "ci95": _ci(boots["agree"] - boots["disagree"])}
        if call == NO:
            with np.errstate(invalid="ignore", divide="ignore"):
                out["ratio_disagree_over_agree"] = {"value": _r(d / a) if a else None,
                                                    "ci95": _ci(boots["disagree"] / boots["agree"])}
    out["difference_within_findings"] = _mantel_haenszel(model, agree, hit, W, call)
    return out


def _mantel_haenszel(model, agree, hit, W, call) -> dict | None:
    """Agree minus disagree with each finding compared only with itself."""
    ga, gd = (model == call) & (agree == AGREE), (model == call) & (agree == DISAGREE)

    def stat(w):
        na, nd = w @ ga, w @ gd
        ka, kd = w @ (ga & hit), w @ (gd & hit)
        with np.errstate(invalid="ignore", divide="ignore"):
            wt = na * nd / (na + nd)
            d = wt * (ka / na - kd / nd)
        ok = (na > 0) & (nd > 0)
        den = np.where(ok, wt, 0).sum(-1)
        return np.where(ok, d, 0).sum(-1) / np.where(den > 0, den, np.nan)

    one = stat(np.ones((1, len(model))))[0]
    return None if not np.isfinite(one) else {"value": _r(one), "ci95": _ci(stat(W))}


def beyond_probability(model, agree, y, p, W, call, n_boot: int = 500) -> dict | None:
    """Does disagreement say anything the deep model's own probability does not? Logistic regression of "the finding is
    there" on logit(p), disagree and can't tell, among one kind of call; coefficients in log-odds."""
    r, f = np.nonzero(model == call)
    if len(r) < 50:
        return None
    q = np.clip(p[r, f], 1e-6, 1 - 1e-6)
    X = np.column_stack([np.ones(len(r)), np.log(q / (1 - q)), agree[r, f] == DISAGREE, agree[r, f] == UNSURE]).astype(float)
    t = np.asarray(y)[r, f].astype(float)

    def fit(w):
        b = np.zeros(X.shape[1])
        for _ in range(30):
            mu = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
            s = w * mu * (1 - mu)
            step = np.linalg.solve(X.T @ (X * s[:, None]) + 1e-3 * np.eye(X.shape[1]), X.T @ (w * (t - mu)) - 1e-3 * b)
            b = b + step
            if np.abs(step).max() < 1e-7:
                break
        return b

    b = fit(np.ones(len(r)))
    B = np.stack([fit(w[r]) for w in W[:n_boot]])
    names = ("logit_probability", "disagree", "cant_tell")
    return {"n": int(len(r)), "resamples": int(min(n_boot, len(W))),
            **{k: {"log_odds": _r(b[i + 1]), "ci95": _ci(B[:, i + 1])} for i, k in enumerate(names)}}


def abstention_experiment(model, agree, y, p, W) -> dict:
    """Wrong and right "likely" calls given up by saying "can't tell" where the readers disagree, against giving up, per
    finding, the same number of the model's least probable "likely" calls."""
    y = np.asarray(y).astype(bool)
    likely = model == YES
    a = likely & (agree == DISAGREE)
    b = np.zeros_like(a)
    for f in range(model.shape[1]):
        rows = np.flatnonzero(likely[:, f])
        b[rows[np.argsort(p[rows, f], kind="stable")[: int(a[:, f].sum())]], f] = True
    gain = (a & ~y).sum(1) - (b & ~y).sum(1)
    per = lambda m: round(float(m.sum() / len(model)), 4)
    boots = W @ gain
    return {"likely_calls": int(likely.sum()), "given_up": int(a.sum()),
            "by_disagreement": {"wrong_removed": int((a & ~y).sum()), "right_lost": int((a & y).sum())},
            "by_low_probability": {"wrong_removed": int((b & ~y).sum()), "right_lost": int((b & y).sum())},
            "wrong_likely_per_ecg": {"now": per(likely & ~y), "by_disagreement": per(likely & ~a & ~y),
                                     "by_low_probability": per(likely & ~b & ~y)},
            "extra_wrong_removed": {"value": int(gain.sum()), "ci95": _ci(boots)},
            "recommended": bool(gain.sum() > 0 and (_ci(boots) or [0])[0] > 0)}


def analyse(codes: list[str], model: np.ndarray, classical: np.ndarray, rules: np.ndarray, y: np.ndarray, p: np.ndarray,
            patients: np.ndarray, n_boot: int = 2000, min_calls: int = 10) -> dict:
    """Section 6 of the pre-registration. Arrays are [records, findings]: votes of the deep model, the classical reader and
    the rules, labels, the deep model's probability."""
    W = patient_weights(patients, n_boot)
    ag = agreement([model, classical, rules])
    y = np.asarray(y).astype(bool)
    likely, unlikely = worth(model, ag, y, W, YES), worth(model, ag, y, W, NO)
    d = likely.get("difference_agree_minus_disagree") or {}
    dn = unlikely.get("difference_agree_minus_disagree") or {}
    ratio = (unlikely.get("ratio_disagree_over_agree") or {}).get("value")
    if ratio is None and unlikely["agree"]["share"] == 0 and (unlikely["disagree"]["share"] or 0) > 0:
        ratio = float("inf")
    rule_a = bool(d.get("ci95") and d["value"] >= 0.10 and d["ci95"][0] > 0)
    rule_b = bool(dn.get("ci95") and ratio is not None and ratio >= 3 and dn["ci95"][1] < 0)
    per = []
    for f, c in enumerate(codes):
        row = {"code": c, "positives": int(y[:, f].sum()),
               "share_of_ecgs": {n: round(float((ag[:, f] == k).mean()), 4) for k, n in
                                 ((AGREE, "agree"), (DISAGREE, "disagree"), (UNSURE, "cant_tell"))}}
        for key, call in (("likely", YES), ("unlikely", NO)):
            w = worth(model[:, [f]], ag[:, [f]], y[:, [f]], W, call)
            enough = min(w["agree"]["n"], w["disagree"]["n"]) >= min_calls
            row[key] = {k: w[k] for k in ("agree", "disagree", "cant_tell", "all")}
            row[key]["enough_calls"] = enough
            row[key]["difference"] = w.get("difference_agree_minus_disagree") if enough else None
        per.append(row)
    undecided = {}
    for name, others in (("both_yes", (YES, YES)), ("classical_yes", (YES, None)), ("classical_no", (NO, None)),
                         ("both_no", (NO, NO))):
        g = (model == NONE) & (classical == others[0])
        if others[1] is not None:
            g &= rules == others[1]
        undecided[name], _ = _share((g & y).sum(1), g.sum(1), W)
    votes = np.stack([model, classical, rules])
    n_yes = (votes == YES).sum(0)
    return {
        "records": int(len(model)), "patients": int(len(np.unique(patients))), "findings": len(codes), "resamples": n_boot,
        "model_likely": {**likely, "right_means": "the finding is in PTB-XL's labels", "rule": "difference >= 0.10 and its "
                         "95% interval above 0", "carries_information": rule_a},
        "model_unlikely": {**unlikely, "share_means": "share of these \"unlikely\" calls that were wrong", "rule": "wrong "
                           "at least 3 times as often when the readers disagree, interval of the difference excludes 0",
                           "carries_information": rule_b},
        "model_cant_tell": undecided,
        "beyond_probability": {"likely": beyond_probability(model, ag, y, p, W, YES),
                               "unlikely": beyond_probability(model, ag, y, p, W, NO)},
        "abstention_experiment": abstention_experiment(model, ag, y, p, W),
        "rates": {"pairs": {n: round(float((ag == k).mean()), 4) for k, n in
                            ((AGREE, "agree"), (DISAGREE, "disagree"), (UNSURE, "cant_tell"))},
                  "pairs_with_a_yes": {n: round(float((ag[n_yes > 0] == k).mean()), 4) for k, n in
                                       ((AGREE, "agree"), (DISAGREE, "disagree"), (UNSURE, "cant_tell"))},
                  "ecgs_with_a_disagreement": round(float((ag == DISAGREE).any(1).mean()), 4),
                  "disagreements_per_ecg": round(float((ag == DISAGREE).sum(1).mean()), 4)},
        "per_finding": per,
    }


# ------------------------------------------------------------------------------------------------ one visitor's reading
VERSION = "1"
CALL_VOTE = {"likely": YES, "unlikely": NO}
NOTE = ("Three readers of one ECG: the deep model, a classical model on our own measurements, and textbook rules. The two "
        "models learned from the same labelled ECGs, so their agreement is not independent evidence.")


def unavailable(reason: str) -> dict:
    return {"available": False, "reason": reason, "version": VERSION, "findings": []}


def _rules_part(st: dict | None, counts: dict | None) -> dict:
    if st is None:
        return {"verdict": None, "call": None, "rules": [], "reason": "no textbook rule in use stands for this finding"}
    v = st["rules_verdict"]
    out = {"verdict": v, "call": None, "rules": st["rules"], "reason": None}
    if v == "not_measurable":
        out["reason"] = "the rule needs a lead or a value that could not be measured"
    elif v == "met":
        out.update({"call": "likely"} if counts and counts["met_counts"] else
                   {"reason": "this rule is often met without the finding, so it does not count as a vote"})
    else:
        out.update({"call": "unlikely"} if counts and counts["not_met_counts"] else
                   {"reason": "this rule misses most cases of the finding, so not meeting it does not count as a vote"})
    return out


def _meaning(card: dict, code: str, call: str | None, agree: str | None) -> dict | None:
    """How often the deep model was right on PTB-XL fold 10 when it made this call and the readers stood like this: for
    this finding where there were enough such calls, else over all findings."""
    if call not in CALL_VOTE or agree is None:
        return None
    side, key = ("likely" if call == "likely" else "unlikely"), agree.replace("can't tell", "cant_tell")
    per = next((p for p in card["per_finding"] if p["code"] == code), None)
    for scope, src in (("this finding", per[side] if per and per[side]["enough_calls"] else None),
                       ("all findings", card[f"model_{side}"])):
        row = (src or {}).get(key)
        if row and row["share"] is not None and row["n"] >= 10:
            share, ci = row["share"], row["ci95"]
            if side == "unlikely":  # stored as the share that was wrong
                share, ci = round(1 - share, 4), ci and [round(1 - ci[1], 4), round(1 - ci[0], 4)]
            return {"model_right": share, "ci95": ci, "calls": row["n"], "scope": scope}
    return None


def read(reader, classical: dict, criteria_block: dict, diagnosis: dict) -> dict:
    """The "council" field of a reading. reader: reader.ClassicalReader; classical: its output for this ECG."""
    if not classical["ok"]:
        return unavailable(f"The classical reader could not read this ECG: {classical['reason']}.")
    b = reader.bundle
    card, counts, hidden = b["council"], b["rules"], b["not_shown"]
    rules = {s["code"]: s for s in (criteria_block or {}).get("statements") or []}
    rows = []
    for s in diagnosis.get("statements") or []:
        c = s["code"]
        mine = classical["calls"].get(c)
        row = {"code": c, "name": s["name"], "model": {"call": s["call"], "probability": s["probability"]},
               "classical": {**mine, "reason": None, "reasons": []} if mine else
               {"call": None, "probability": None, "reason": hidden.get(c) or "fewer than 50 training cases", "reasons": []},
               "rules": _rules_part(rules.get(c), counts.get(c)), "agreement": None, "votes": None, "meaning": None}
        if mine:  # only where all of this was measured
            votes = [CALL_VOTE.get(row[k]["call"], NONE) for k in ("model", "classical", "rules")]
            row["agreement"] = AGREEMENT_NAMES[int(agreement(votes))]
            row["votes"] = {"yes": votes.count(YES), "no": votes.count(NO), "none": votes.count(NONE)}
            row["meaning"] = _meaning(card, c, s["call"], row["agreement"])
        rows.append(row)
    # reasons where there is something to explain: anything but "everyone who spoke said unlikely"
    ask = [r["code"] for r in rows if r["votes"] and (r["agreement"] != "agree" or r["votes"]["yes"])]
    why = reader.reasons(classical["x"], ask) if ask else {}
    for r in rows:
        r["classical"]["reasons"] = why.get(r["code"], [])
    of = lambda k: [r["code"] for r in rows if r["agreement"] == k]
    return {"available": True, "reason": None, "version": VERSION, "findings": rows,
            "summary": {"agree_present": [r["code"] for r in rows if r["agreement"] == "agree" and r["votes"]["yes"]],
                        "disagree": of("disagree"), "cant_tell": of("can't tell"),
                        "agree_absent": sum(1 for r in rows if r["agreement"] == "agree" and r["votes"]["no"]),
                        "not_compared": sum(1 for r in rows if r["agreement"] is None)},
            "disagreement_carries_information": {"likely": card["model_likely"]["carries_information"],
                                                 "unlikely": card["model_unlikely"]["carries_information"]},
            "reader": {"name": b["name"], "version": b["version"]}, "note": NOTE}
