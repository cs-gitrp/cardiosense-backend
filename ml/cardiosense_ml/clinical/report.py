"""Figures (PNG + PDF via plots._save) and the model card, both built from the results record (clinical_lab.json)."""
from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np

from .. import plots
from .data import BY_NAME, FEATURES, HOSPITAL_NAMES, HOSPITALS
from .models import CONFIGS, FAMILY_NAMES, used_features

plt = plots.plt
C1, C2, C3, GREY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
HOSP_LABEL = {"cleveland": "Cleveland", "hungarian": "Hungary", "switzerland": "Switzerland", "va": "VA Long Beach"}
METHOD_LABEL = {"none": "uncalibrated", "sigmoid": "sigmoid (Platt)", "isotonic": "isotonic"}


def _f(x, d=3):
    return "n/a" if x is None else f"{x:.{d}f}"


def ci(m: dict | None, d=3) -> str:
    if not m:
        return "n/a"
    if "low" in m:
        return f"{m['value']:.{d}f} ({m['low']:.{d}f}-{m['high']:.{d}f})"
    return f"{m['value']:.{d}f}"


def config_label(n: str) -> str:
    c = CONFIGS[n]
    if c["family"] == "points":
        return "Points score (6 core features)"
    extra = {"all": "13 features", "core": "8 core features"}[c["features"]]
    return f"{FAMILY_NAMES[c['family']]}, {extra}" + (" + missing flags" if c["flags"] else "")


# ---------------------------------------------------------------- figures

def _dots(ax, rows, series, xlabel, ref=None):
    """rows: labels; series: [(name, color, marker, [(pt, lo, hi) or None per row])]."""
    k = len(series)
    offs = np.linspace(-0.18, 0.18, k) if k > 1 else [0.0]
    for (name, color, marker, vals), off in zip(series, offs):
        first = True
        for i, v in enumerate(vals):
            if v is None:
                continue
            pt, lo, hi = v
            ax.errorbar(pt, i + off, xerr=[[pt - lo], [hi - pt]], fmt=marker, ms=4.5, capsize=2, lw=1.2,
                        color=color, label=name if first else None)
            first = False
    if ref is not None:
        ax.axvline(ref, color=GREY, lw=0.8, ls="--")
    ax.set_yticks(range(len(rows)), rows)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlabel(xlabel)


def _t(m):
    return None if not m else (m["value"], m.get("low", m["value"]), m.get("high", m["value"]))


def figures(rec: dict, y: np.ndarray, hosp: np.ndarray, loho_res: dict, shap_ex, out: Path) -> list[str]:
    out = Path(out)
    made = []
    names = [n for n in CONFIGS if n in rec["cv"]]
    chosen = rec["choice"]["config"]

    # 1. missingness by hospital
    miss = np.array([[rec["data"]["missing_rate_by_hospital"][h][c] for h in HOSPITALS] for c in FEATURES])
    fig, ax = plt.subplots(figsize=(4.6, 5))
    im = ax.imshow(miss, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(miss.shape[0]):
        for j in range(miss.shape[1]):
            ax.text(j, i, f"{miss[i, j]:.0%}", ha="center", va="center", fontsize=7,
                    color="white" if miss[i, j] > 0.55 else "#1f1f1f")
    ax.set_xticks(range(4), [HOSP_LABEL[h] for h in HOSPITALS], rotation=20)
    ax.set_yticks(range(len(FEATURES)), [f"{c} ({BY_NAME[c].label.lower()[:28]})" for c in FEATURES], fontsize=7)
    ax.grid(False)
    ax.set_title("Share of patients with the value not recorded")
    fig.colorbar(im, ax=ax, fraction=0.04, format=lambda v, _: f"{v:.0%}")
    made.append(plots._save(fig, out, "missingness_by_hospital"))

    # 2. random split vs leave-one-hospital-out
    fig, ax = plt.subplots(figsize=(6, 0.42 * len(names) + 1.2))
    _dots(ax, [config_label(n) for n in names], [
        ("random CV, AUC over all patients pooled", C1, "o",
         [_t(rec["cv"][n]["none"]["overall"]["auc"]) for n in names]),
        ("random CV, AUC within each hospital (mean of 4)", C3, "D",
         [_t(rec["cv"][n]["none"]["mean_auc_over_hospitals"]) for n in names]),
        ("hospital held out (mean of 4)", C2, "s", [_t(rec["loho"][n]["none"]["mean_auc"]) for n in names]),
    ], "AUC (95% CI)", ref=0.5)
    ax.legend(loc="lower left", fontsize=7, frameon=False)
    ax.set_title("Same models, measured three ways")
    made.append(plots._save(fig, out, "auc_cv_vs_loho"))

    # 3. leave-one-hospital-out AUC per held-out hospital
    fig, axes = plt.subplots(1, 4, figsize=(11, 0.36 * len(names) + 1.4), sharey=True)
    for ax, h in zip(axes, HOSPITALS):
        _dots(ax, [config_label(n) for n in names],
              [("", C2, "s", [_t(rec["loho"][n]["none"]["by_hospital"][h]["auc"]) for n in names])], "AUC", ref=0.5)
        b = rec["loho"][chosen]["none"]["by_hospital"][h]
        ax.set_title(f"{HOSP_LABEL[h]} held out\n(n {b['n']}, {b['n_disease']} with disease)", fontsize=8)
    for lab in axes[0].get_yticklabels():
        if lab.get_text() == config_label(chosen):
            lab.set_fontweight("bold")
    fig.suptitle("Leave one hospital out: AUC on the hospital the model never saw", y=1.02)
    made.append(plots._save(fig, out, "loho_auc_by_hospital"))

    # 4. the hospital shortcut
    sc = rec["shortcut"]
    rows = [("hospital name only, random CV", _t(sc["hospital_only_cv"]["auc"])),
            ("missing flags only, random CV", _t(sc["flags_only_cv"]["auc"])),
            ("missing flags only, leave-one-hospital-out", _t(sc["flags_only_loho"]["mean_auc"]))]
    for n in ("rf_flags", "rf_all", chosen):
        if n in rec["cv"]:
            rows.append((f"{config_label(n)}, random CV", _t(rec["cv"][n]["none"]["overall"]["auc"])))
            rows.append((f"{config_label(n)}, leave-one-hospital-out", _t(rec["loho"][n]["none"]["mean_auc"])))
    rows = list(dict.fromkeys(rows))
    made.append(plots.forest([(r, *v) for r, v in rows], out, "hospital_shortcut", xlabel="AUC (95% CI)"))

    # 5. reliability of the chosen model on held-out hospitals (pooled), per calibration method
    for m in ("none", "sigmoid", "isotonic"):
        made.append(plots.reliability(y, loho_res[chosen]["prob"][m], out, name=f"reliability_loho_{m}",
                                      label=f"({config_label(chosen)}, {METHOD_LABEL[m]}, held-out hospitals)"))

    # 6. reliability per held-out hospital (5 equal-width bins: small hospitals)
    fig, axes = plt.subplots(1, 4, figsize=(11, 3), sharey=True)
    edges = np.linspace(0, 1, 6)
    for ax, h in zip(axes, HOSPITALS):
        msk = hosp == h
        ax.plot([0, 1], [0, 1], color=GREY, lw=0.8, ls="--")
        for m, color, marker in zip(("none", "sigmoid", "isotonic"), (C1, C2, C3), ("o", "s", "D")):
            p = loho_res[chosen]["prob"][m][msk]
            b = np.clip(np.digitize(p, edges[1:-1]), 0, 4)
            xs = [p[b == k].mean() for k in range(5) if (b == k).sum() >= 5]
            ys = [y[msk][b == k].mean() for k in range(5) if (b == k).sum() >= 5]
            ax.plot(xs, ys, marker=marker, ms=4.5, lw=1.5, color=color, label=METHOD_LABEL[m])
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Predicted", title=HOSP_LABEL[h])
    axes[0].set_ylabel("Observed share with disease")
    axes[0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.suptitle(f"Calibration on each held-out hospital ({config_label(chosen)}; bins with >= 5 patients)", y=1.04)
    made.append(plots._save(fig, out, "reliability_by_hospital"))

    # 7. calibration-in-the-large per held-out hospital
    fig, ax = plt.subplots(figsize=(5.5, 2.6))
    _dots(ax, [HOSP_LABEL[h] for h in HOSPITALS],
          [(METHOD_LABEL[m], c, mk, [_t(rec["loho"][chosen][m]["by_hospital"][h].get("citl")) for h in HOSPITALS])
           for m, c, mk in zip(("none", "sigmoid", "isotonic"), (C1, C2, C3), ("o", "s", "D"))],
          "calibration-in-the-large (log-odds; > 0 = model under-predicts)", ref=0.0)
    ax.legend(fontsize=7, frameon=False, loc="best")
    ax.set_title(f"{config_label(chosen)}: is the average risk right at a new hospital?", fontsize=8)
    made.append(plots._save(fig, out, "citl_by_hospital"))

    # 8. permutation importance (held-out hospitals)
    pis = rec["explain"]["permutation_importance_loho"]
    fig, axes = plt.subplots(1, len(pis), figsize=(4.2 * len(pis), 4), squeeze=False)
    for ax, (n, pi) in zip(axes[0], pis.items()):
        mean = {c: v for c, v in pi["mean_over_hospitals"].items() if c in used_features(n)}
        order = sorted(mean, key=mean.get)
        ax.barh(range(len(order)), [mean[c] for c in order], color=C1, height=0.7)
        proxies = rec["shortcut"]["hospital_proxies"]
        ax.set_yticks(range(len(order)), [c + (" *" if proxies[c]["proxy"] else "") for c in order])
        ax.axvline(0, color=GREY, lw=0.8)
        ax.set(xlabel="drop in AUC when shuffled", title=config_label(n))
    fig.text(0.01, -0.02, "Mean over the 4 held-out hospitals. * hospital proxy: missing-rate spread across hospitals >= 50 points, or the feature alone "
             "names the hospital (balanced accuracy >= 0.5)", fontsize=7)
    made.append(plots._save(fig, out, "permutation_importance"))

    # 9. SHAP for the shipped model
    if shap_ex is not None:
        import shap
        shap.plots.beeswarm(shap_ex, max_display=15, show=False)
        f = plt.gcf()
        f.set_size_inches(6, 5)
        who = rec["explain"].get("shap_best_auc_model", {}).get("config", chosen)
        plt.title(f"SHAP, {config_label(who)}, refitted on all {len(y)} patients\n(cp_4.0 = asymptomatic; "
                  "values on the probability scale for random forests, log-odds otherwise)", fontsize=8)
        made.append(plots._save(f, out, "shap_beeswarm"))
    return [str(Path(p).as_posix()) for p in made]


# ---------------------------------------------------------------- model card

def model_card(rec: dict) -> str:
    d, ch, fm, sc = rec["data"], rec["choice"], rec["final_model"], rec["shortcut"]
    n, m = ch["config"], ch["calibration"]
    L = []
    w = L.append
    w(f"# Model card: CardioSense Clinical Risk Lab ({config_label(n)})\n")
    w(f"Generated from `clinical_lab.json` (code commit `{rec['code_commit']}`, {rec['created_at']}). Every number "
      "below is read from that file.\n")
    w("## Intended use\n")
    w("- **Education and research demo only. Not a medical device.** It must not be used to diagnose, rule out or "
      "triage heart disease, or to make any decision about a person's care.")
    w("- It shows how a classical risk model is built and, more importantly, how its performance changes when it "
      "meets a hospital it has never seen.")
    w("- It is separate from CardioSense's ECG analysis and is not combined with it.\n")
    w("## Data\n")
    w(f"{rec['dataset']}. Outcome: {rec['target']}.\n")
    w("| Hospital | Patients | With disease | Men |\n| --- | --- | --- | --- |")
    for h in HOSPITALS:
        w(f"| {HOSPITAL_NAMES[h]} | {d['rows_by_hospital'][h]} | {d['disease_rate_by_hospital'][h]:.0%} | "
          f"{d['male_rate_by_hospital'][h]:.0%} |")
    w(f"| **All** | {d['rows']} | {d['disease_rate']:.0%} | {d['male_rate']:.0%} |\n")
    dup = ", ".join(f"{x['hospital']} row {x['row_in_file']}" for x in d["exact_duplicates_dropped"]) or "none"
    w(f"- {d['rows_read']} rows read; exact duplicates dropped: {dup}. Ages {d['age_range'][0]:.0f}-"
      f"{d['age_range'][1]:.0f}. Cholesterol 0 recoded as missing in {d['zero_recoded_as_missing']['chol']} rows "
      f"(resting blood pressure 0: {d['zero_recoded_as_missing']['trestbps']}).")
    mr = d["missing_rate_by_hospital"]
    gaps = []
    for c in FEATURES:
        bad = [f"{HOSP_LABEL[h]} {mr[h][c]:.0%}" for h in HOSPITALS if mr[h][c] >= 0.5]
        if bad:
            gaps.append(f"{c} ({', '.join(bad)})")
    w("- Patients referred for angiography in the 1980s. Missingness differs sharply by hospital (figure "
      "`missingness_by_hospital`); not recorded for half or more of a hospital's patients: "
      + ("; ".join(gaps) or "none") + ".\n")
    w("## How it was tested\n")
    for k, v in rec["protocols"].items():
        w(f"- **{k}**: {v}")
    w("- All preprocessing (imputation, scaling, one-hot encoding, missing flags) is fitted inside each training "
      "set only. Hyperparameters were fixed in advance, not tuned.\n")
    w("## Performance by protocol (uncalibrated AUC, 95% CI)\n")
    w("| Model | Random CV, pooled | Random CV, within hospital (mean of 4) | Hospital held out (mean of 4) | "
      "Cost of a new hospital |\n| --- | --- | --- | --- | --- |")
    for c in rec["cv"]:
        a, w_, b = (rec["cv"][c]["none"]["overall"]["auc"], rec["cv"][c]["none"]["mean_auc_over_hospitals"],
                    rec["loho"][c]["none"]["mean_auc"])
        mark = " **(shipped)**" if c == n else ""
        w(f"| {config_label(c)}{mark} | {ci(a)} | {ci(w_)} | {ci(b)} | {b['value'] - w_['value']:+.3f} |")
    w("\nThe pooled random-split number is what the original CardioSense model was judged by. It is inflated: over "
      "several hospitals pooled, a model also scores by telling the hospitals apart, and their disease rates range "
      "from " + f"{min(d['disease_rate_by_hospital'].values()):.0%} to {max(d['disease_rate_by_hospital'].values()):.0%}"
      ". Measured the same way (AUC within each hospital, mean of 4), the cost of meeting a hospital the model has "
      "never seen is the last column. The held-out number is the honest estimate for a new setting.\n")
    w("## Which model ships, and why\n")
    w("```\n" + inspect.cleandoc(ch["rule"]) + "\n```\n")
    w(f"- Best mean leave-one-hospital-out AUC among models without flags: **{ch['best_by_auc']}** "
      f"({ch['best_mean_loho_auc']:.3f}); within {ch['tolerance']} of it: {', '.join(ch['within_tolerance'])}.")
    w(f"- Shipped: **{config_label(n)}** with **{METHOD_LABEL[m]}** calibration (mean per-hospital Brier: "
      + ", ".join(f"{METHOD_LABEL[k]} {v:.4f}" for k, v in ch["mean_loho_brier_by_method"].items()) + ").")
    w(f"- Refitted on all {fm['training_rows']} patients. Features used: {', '.join(fm['features_used'])}. "
      f"Youden threshold (from inner out-of-fold predictions): {fm['threshold']:.3f}.")
    w("- Caveat: the choice was made on the leave-one-hospital-out results, so the shipped model's numbers there are "
      "slightly optimistic; no untouched fifth hospital remains.\n")
    w(f"## Shipped model by held-out hospital ({METHOD_LABEL[m]})\n")
    w("| Held-out hospital | n (disease) | AUC | Sensitivity | Specificity | Brier | ECE | Mean predicted vs observed | "
      "Calibration-in-the-large |\n| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for h in HOSPITALS:
        b = rec["loho"][n][m]["by_hospital"][h]
        w(f"| {HOSP_LABEL[h]} | {b['n']} ({b['n_disease']}) | {ci(b['auc'])} | {ci(b['sensitivity'])} | "
          f"{ci(b['specificity'])} | {ci(b['brier'])} | {ci(b['ece'])} | {b['mean_predicted']:.2f} vs "
          f"{b['observed_rate']:.2f} | {ci(b.get('citl'), 2)} |")
    w(f"\nSame model, AUC within each hospital: random CV (that hospital's patients were also in training) vs "
      "held out (never seen):\n")
    w("| Hospital | Random CV | Held out |\n| --- | --- | --- |")
    for h in HOSPITALS:
        w(f"| {HOSP_LABEL[h]} | {ci(rec['cv'][n][m]['by_hospital'][h]['auc'])} | "
          f"{ci(rec['loho'][n][m]['by_hospital'][h]['auc'])} |")
    cvb = rec["cv"][n][m]["overall"]
    w(f"\nRandom CV, same model and calibration, all patients: AUC {ci(cvb['auc'])}, sensitivity "
      f"{ci(cvb['sensitivity'])}, specificity {ci(cvb['specificity'])}, Brier {ci(cvb['brier'])}, "
      f"ECE {ci(cvb['ece'])}.\n")
    eces = [b["ece"] for c in rec["loho"] for k in rec["loho"][c] for b in rec["loho"][c][k]["by_hospital"].values()
            if b.get("ece") and "low" in b["ece"]]
    skew = sum(e["high"] - e["value"] > e["value"] - e["low"] for e in eces)
    w(f"ECE intervals: {skew} of {len(eces)} held-out-hospital intervals reach further above the point value than "
      "below it. Resampling noise adds apparent miscalibration, so treat ECE intervals as rough and read the "
      "reliability figures.\n")
    w("Calibration-in-the-large is the intercept a in logit(observed) = a + logit(predicted): 0 is right on "
      "average, positive means the model predicts too little risk for that hospital.\n")
    w("### Calibration methods compared (leave one hospital out, mean of 4 hospitals)\n")
    w("| Model | Method | Mean AUC | Mean Brier |\n| --- | --- | --- | --- |")
    for c in rec["loho"]:
        for k in ("none", "sigmoid", "isotonic"):
            s = rec["loho"][c][k]
            w(f"| {config_label(c)} | {METHOD_LABEL[k]} | {ci(s['mean_auc'])} | {ci(s['mean_brier'], 4)} |")
    w("")
    w("## The hospital shortcut\n")
    fi = sc["flags_identify_hospital"]
    w(f"- Hospital name alone predicts disease with AUC {ci(sc['hospital_only_cv']['auc'])} (random CV).")
    w(f"- The missing-value flags alone: AUC {ci(sc['flags_only_cv']['auc'])} on random CV, but "
      f"{ci(sc['flags_only_loho']['mean_auc'])} (mean) when the hospital is held out: "
      + ", ".join(f"{HOSP_LABEL[h]} {ci(v)}" for h, v in sc["flags_only_loho"]["by_hospital"].items()) + ".")
    w(f"- The flags name the hospital correctly for {ci(fi['accuracy'])} of patients (balanced accuracy "
      f"{fi['balanced_accuracy']:.3f}; always guessing the largest hospital: {fi['chance_accuracy']:.3f}).")
    for fam, row in sc["flags_vs_no_flags"].items():
        w(f"- {FAMILY_NAMES[fam]}: adding the flags changes AUC by {ci(row['cv'])} on random CV and by "
          f"{row['loho_mean']:+.3f} (mean) leave-one-hospital-out ("
          + ", ".join(f"{HOSP_LABEL[h]} {ci(v)}" for h, v in row["loho_by_hospital"].items()) + ").")
    prox = [c for c, v in sc["hospital_proxies"].items() if v["proxy"]]
    w(f"- Features that act as hospital proxies (missing-rate spread >= 50 points or the feature alone names the "
      f"hospital with balanced accuracy >= 0.5): {', '.join(prox) or 'none'}.\n")
    w("## Explanations\n")
    pi = rec["explain"]["permutation_importance_loho"].get(n)
    if pi:
        top = sorted(((k, v) for k, v in pi["mean_over_hospitals"].items() if k in fm["features_used"]),
                     key=lambda kv: -kv[1])
        w("- Permutation importance on held-out hospitals (drop in AUC, mean of 4): "
          + ", ".join(f"{k} {v:.3f}" for k, v in top) + ".")
    pf = rec["explain"]["permutation_importance_loho"].get("rf_flags")
    if pf and n != "rf_flags":
        top = sorted(pf["mean_over_hospitals"].items(), key=lambda kv: -kv[1])[:6]
        w("- For comparison, the original approach (random forest + missing flags), same measure: "
          + ", ".join(f"{k} {v:.3f}" for k, v in top) + " (permuting a column also permutes its missing pattern).")
    for key, who in (("shap_final_model", n), ("shap_best_auc_model", None)):
        sh = rec["explain"].get(key)
        if not sh:
            continue
        who = who or sh["config"]
        if sh["status"] == "ok":
            w(f"- SHAP for {config_label(who)} ({sh['explainer']}, shap {sh['shap_version']}, mean |SHAP| on "
              f"{sh['scale']}, all patients): "
              + ", ".join(f"{k} {v:.3f}" for k, v in list(sh["mean_abs_by_feature"].items())[:8]) + ".")
        else:
            w(f"- SHAP for {config_label(who)}: {sh['status']}.")
    if "points_table" in rec["explain"]:
        w("\n### Points table\n\n| Finding | Points |\n| --- | --- |")
        for r in rec["explain"]["points_table"]["points"]:
            w(f"| {r['bin']} | {r['points']} |")
        risk = rec["explain"]["points_table"]["risk"]
        if "shipped_probability" in risk[0]:
            w(f"\n| Total | Probability (shipped, {METHOD_LABEL[m]}) | Before calibration |\n| --- | --- | --- |")
            for r in risk:
                w(f"| {r['total']} | {r['shipped_probability']:.2f} | {r['probability']:.2f} |")
        else:
            w("\n| Total | Probability (what predict() returns) |\n| --- | --- |")
            for r in risk:
                w(f"| {r['total']} | {r['probability']:.2f} |")
    w("")
    w("## Known failure modes\n")
    worst = min(HOSPITALS, key=lambda h: rec["loho"][n][m]["by_hospital"][h]["auc"]["value"])
    wb = rec["loho"][n][m]["by_hospital"][worst]
    a_cv, a_lo = rec["cv"][n][m]["mean_auc_over_hospitals"]["value"], rec["loho"][n][m]["mean_auc"]["value"]
    w(f"- **Some hospitals are simply harder:** within-hospital AUC is {a_cv:.3f} on random CV and {a_lo:.3f} with "
      f"the hospital held out (mean of 4); lowest on {HOSP_LABEL[worst]} ({ci(wb['auc'])} held out). The pooled "
      f"random-CV AUC ({cvb['auc']['value']:.3f}) overstates what a single new hospital should expect.")
    with_citl = [h for h in HOSPITALS if rec["loho"][n][m]["by_hospital"][h].get("citl")]
    if with_citl:
        big = max(with_citl, key=lambda h: abs(rec["loho"][n][m]["by_hospital"][h]["citl"]["value"]))
        bb = rec["loho"][n][m]["by_hospital"][big]
        w(f"- **Average risk off where the case mix differs:** largest at {HOSP_LABEL[big]}: predicted "
          f"{bb['mean_predicted']:.0%} on average against {bb['observed_rate']:.0%} observed (calibration-in-the-large "
          f"{ci(bb['citl'], 2)}). Calibration fitted on other hospitals cannot know a new hospital's base rate.")
    w("- **Referral population, 1980s:** every patient was sent for angiography because a doctor suspected heart "
      "disease. Risks are far higher than in the general population and do not apply to people without symptoms.")
    w(f"- **Mostly men** ({d['male_rate']:.0%}); ages {d['age_range'][0]:.0f}-{d['age_range'][1]:.0f}. "
      "Women and people outside that age range are poorly represented; ages under 18 are refused.")
    w("- **Missing inputs:** a missing value is filled with the training median or most common value, which can hide "
      "real risk; the prediction lists every filled field as a warning.")
    w("- **The outcome is narrow:** > 50% narrowing on angiography; it says nothing about heart attack risk, "
      "rhythm problems or heart failure.\n")
    w("## Encoding table (original UCI codes)\n")
    w("The web form may send the form field or the UCI name, with either the label or the code. Anything else is "
      "refused with a message.\n")
    w("| Form field | UCI name | Meaning | Values | Required | Note |\n| --- | --- | --- | --- | --- | --- |")
    for r in rec["encoding_table"]:
        w(f"| `{r['form_field']}` | `{r['uci_name']}` | {r['meaning']} | {r['values']} | {r['required']} | "
          f"{r['note']} |")
    if rec.get("figures"):
        w("\n## Figures\n")
        for p in rec["figures"]:
            w(f"- `figures/{Path(p).name}` (and `.pdf`)")
    return "\n".join(L) + "\n"
