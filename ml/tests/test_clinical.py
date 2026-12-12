"""Clinical Risk Lab: loader, encodings, leakage, protocols, predict(). Synthetic UCI-format files, no downloads."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import roc_auc_score

from cardiosense_ml import metrics
from cardiosense_ml.clinical import data, evaluate as ev, lab, models
from cardiosense_ml.clinical.data import FEATURES, HOSPITALS, InputError, encode_form
from cardiosense_ml.clinical.predict import DEFAULT_MODEL, predict

GOOD_FORM = {"age": 58, "sex": "male", "chest_pain": "asymptomatic", "resting_bp": 140, "cholesterol": 250,
             "fasting_blood_sugar_high": "no", "resting_ecg": "normal", "max_heart_rate": 125,
             "exercise_angina": "yes", "st_depression": 1.8, "st_slope": "flat", "major_vessels": 1,
             "thallium_scan": "reversible defect"}
GOOD_CODES = {"age": 58, "sex": 1, "cp": 4, "trestbps": 140, "chol": 250, "fbs": 0, "restecg": 0, "thalach": 125,
              "exang": 1, "oldpeak": 1.8, "slope": 2, "ca": 1, "thal": 7}


def _synthetic(n_per=70, seed=0) -> dict[str, str]:
    """UCI-format text per hospital with signal, hospital-specific missingness, '?' and 0-as-missing."""
    rng = np.random.default_rng(seed)
    out = {}
    for k, h in enumerate(HOSPITALS):
        n = n_per
        age = rng.integers(30, 76, n)
        sex = rng.integers(0, 2, n)
        cp = rng.integers(1, 5, n)
        thalach = rng.integers(90, 200, n)
        exang = rng.integers(0, 2, n)
        oldpeak = np.round(rng.uniform(-0.5, 4, n), 1)
        risk = 0.05 * (age - 54) + 0.8 * sex + 1.2 * (cp == 4) + 1.0 * exang + 0.6 * oldpeak - 0.02 * (thalach - 140)
        num = np.where(rng.random(n) < 1 / (1 + np.exp(-(risk - 0.5 + 0.4 * k))), rng.integers(1, 5, n), 0)
        cols = {
            "age": age, "sex": sex, "cp": cp, "trestbps": rng.integers(95, 180, n), "chol": rng.integers(150, 400, n),
            "fbs": rng.integers(0, 2, n), "restecg": rng.integers(0, 3, n), "thalach": thalach, "exang": exang,
            "oldpeak": oldpeak, "slope": rng.integers(1, 4, n), "ca": rng.integers(0, 4, n),
            "thal": rng.choice([3, 6, 7], n), "num": num,
        }
        df = pd.DataFrame(cols).astype(object)
        if h == "switzerland":
            df["chol"] = 0                          # 0 = not recorded
        if h != "cleveland":
            df.loc[rng.random(n) < 0.9, "ca"] = "?"
            df.loc[rng.random(n) < 0.6, "thal"] = "?"
        if h == "va":
            df.loc[rng.random(n) < 0.3, ["trestbps", "thalach", "exang", "oldpeak"]] = "?"
            df.loc[0, "trestbps"] = 0
        out[h] = "\n".join(",".join(str(v) for v in row) for row in df.itertuples(index=False)) + "\n"
    first = out["hungarian"].splitlines()[0]
    out["hungarian"] += first + "\n"               # one exact duplicate
    return out


@pytest.fixture(scope="module")
def uci_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("uci")
    for h, text in _synthetic().items():
        (d / f"processed.{h}.data").write_text(text)
    return d


@pytest.fixture(scope="module")
def frame(uci_dir):
    return data.load(uci_dir, allow_download=False)


# ---------------------------------------------------------------- loader

def test_loader_parses_missing_zeros_and_duplicates(frame):
    df, rep = frame
    assert list(df.columns[:13]) == FEATURES and {"hospital", "num", "y"} <= set(df.columns)
    assert rep["rows_read"] == 4 * 70 + 1 and rep["rows"] == 4 * 70
    assert rep["exact_duplicates_dropped"] == [{"hospital": "hungarian", "row_in_file": 71}]
    sw = df[df.hospital == "switzerland"]
    assert sw.chol.isna().all() and rep["zero_recoded_as_missing"]["chol"] == 70
    assert rep["zero_recoded_as_missing"]["trestbps"] == 1
    assert df.loc[df.hospital == "va", "trestbps"].isna().any()
    assert df.loc[df.hospital == "cleveland", "ca"].notna().all()
    assert df.loc[df.hospital == "hungarian", "ca"].isna().mean() > 0.7
    assert ((df.num > 0).astype(int) == df.y).all()
    assert rep["missing_rate_by_hospital"]["switzerland"]["chol"] == 1.0


def test_loader_rejects_wrong_codes(tmp_path):
    texts = _synthetic(n_per=60)
    rows = texts["cleveland"].splitlines()
    parts = rows[0].split(",")
    parts[2] = "0"  # chest pain 0 does not exist in the original 1-4 coding
    rows[0] = ",".join(parts)
    texts["cleveland"] = "\n".join(rows) + "\n"
    for h, t in texts.items():
        (tmp_path / f"processed.{h}.data").write_text(t)
    with pytest.raises(ValueError, match="cp"):
        data.load(tmp_path, allow_download=False)


def test_download_only_missing_files(tmp_path):
    texts = _synthetic(n_per=60)
    (tmp_path / "processed.cleveland.data").write_text(texts["cleveland"])
    asked = []

    def fake(url):
        asked.append(url)
        return texts[url.rsplit("processed.", 1)[1].split(".data")[0]].encode()

    got = data.download(tmp_path, fetch=fake)
    assert len(got) == 3 and all(u.startswith(data.UCI_URL) for u in asked)
    assert not any("cleveland" in u for u in asked)
    with pytest.raises(RuntimeError):
        data.download(tmp_path / "empty", fetch=lambda u: b"<html>not found</html>")


# ---------------------------------------------------------------- encodings and form validation

def test_form_labels_and_original_codes_agree():
    a, b = encode_form(GOOD_FORM), encode_form(GOOD_CODES, uci_codes=True)
    assert a == b
    assert a["cp"] == 4 and a["thal"] == 7 and a["slope"] == 2 and a["sex"] == 1
    assert encode_form({"age": 50, "sex": "F", "chest_pain": "Typical Angina"})["cp"] == 1
    assert encode_form({"age": 50, "sex": 0, "cp": "non-anginal pain", "thal": "fixed defect", "restecg": "LVH"})[
        "restecg"] == 2
    assert encode_form({"age": 50, "sex": 0, "cp": "2", "exang": True}, uci_codes=True)["exang"] == 1
    row = encode_form({"age": 50, "sex": 0, "cp": "atypical angina", "cholesterol": None, "st_slope": "unknown"})
    assert np.isnan(row["chol"]) and np.isnan(row["slope"]) and np.isnan(row["thal"])


@pytest.mark.parametrize("bad, field", [
    ({"chest_pain": 0}, "chest_pain"),                 # the old 0-based web form code
    ({"chest_pain": 3}, "chest_pain"),                 # old "asymptomatic" = UCI "non-anginal": numbers need opt-in
    ({"chest_pain": "none"}, "chest_pain"),            # str(None) must not mean "asymptomatic"
    ({"thallium_scan": 2}, "thallium_scan"),           # the old 1/2/3 thal code
    ({"st_slope": 0}, "st_slope"),
    ({"age": 150}, "age"), ({"age": 12}, "age"), ({"age": "abc"}, "age"), ({"age": True}, "age"),
    ({"age": float("inf")}, "age"),
    ({"cholesterol": 0}, "cholesterol"),               # 0 is "not recorded" in the files; on a form it's an error
    ({"major_vessels": 1.5}, "major_vessels"), ({"major_vessels": 4}, "major_vessels"),
    ({"resting_ecg": "weird"}, "resting_ecg"), ({"chest_pain": 2.5}, "chest_pain"),
    ({"cholestrol": 200}, "cholestrol"),               # typo -> unknown field, not silently ignored
])
def test_form_rejects_bad_values(bad, field):
    with pytest.raises(InputError) as e:
        encode_form({**GOOD_FORM, **bad})
    assert any(field in p for p in e.value.problems), e.value.problems


def test_legacy_payload_is_refused_unless_uci_codes_declared():
    legacy = {"age": 50, "sex": 1, "cp": 3, "thal": 3}  # old form: asymptomatic + reversible defect
    with pytest.raises(InputError) as e:
        encode_form(legacy)
    assert len(e.value.problems) == 2 and all("uci_codes=True" in p for p in e.value.problems)
    row = encode_form(legacy, uci_codes=True)            # caller states these are UCI codes
    assert row["cp"] == 3 and row["thal"] == 3
    with pytest.raises(InputError):
        encode_form({**legacy, "cp": 0}, uci_codes=True)


def test_form_reports_every_problem_and_required_fields():
    with pytest.raises(InputError) as e:
        encode_form({"chest_pain": 9, "age": 200, "cp": 4})
    probs = e.value.problems
    assert any("given twice" in p for p in probs) and any(p.startswith("age:") for p in probs)
    assert any(p == "sex: required" for p in probs)
    with pytest.raises(InputError):
        encode_form(["not", "a", "dict"])


def test_encoding_table_documents_every_feature():
    table = data.encoding_table()
    assert [r["uci_name"] for r in table] == FEATURES
    cp = next(r for r in table if r["uci_name"] == "cp")
    assert "4 = asymptomatic" in cp["values"] and "1 = typical angina" in cp["values"]


# ---------------------------------------------------------------- leakage

class Recorder(TransformerMixin, BaseEstimator):
    seen: list = []

    def fit(self, X, y=None):
        Recorder.seen.append(set(X.index))
        return self

    def transform(self, X):
        return X


def test_preprocessing_fitted_on_training_rows_only(frame, monkeypatch):
    df, _ = frame
    X, y = df[FEATURES].copy(), df.y.to_numpy()
    test = np.flatnonzero(df.hospital == "va")
    train = np.flatnonzero(df.hospital != "va")
    X.iloc[test, FEATURES.index("age")] = 1e6           # sentinel: any leak moves the scaler/imputer
    X.iloc[test, FEATURES.index("thalach")] = np.nan     # and the thalach median would shift if test rows counted
    real = models.make_model

    def spy(name, seed=0):
        m = real(name, seed)
        m.steps.insert(0, ("spy", Recorder()))
        return m

    monkeypatch.setattr(ev, "make_model", spy)
    Recorder.seen = []
    p, thr = ev._fit_predict("lr_all", X, y, train, test, 0)
    assert len(Recorder.seen) == 5 + 2 * 6            # inner OOF fits + two calibrated models (5 folds + refit)
    assert all(s <= set(X.index[train]) for s in Recorder.seen)
    fold = ev.fit_fold("lr_all", X.iloc[train], y[train], 0)
    tr_age = X.iloc[train].age
    pipes = [fold["models"]["none"]] + [cc.estimator for m in ("sigmoid", "isotonic")
                                         for cc in fold["models"][m].calibrated_classifiers_]
    for pipe in pipes:
        num = pipe.named_steps["prep"].named_transformers_["num"]
        cols = list(num.feature_names_in_)
        assert num.named_steps["scale"].mean_[cols.index("age")] < 100
        assert num.named_steps["impute"].statistics_[cols.index("thalach")] == pytest.approx(
            X.iloc[train].thalach.median())
    assert abs(pipes[0].named_steps["prep"].named_transformers_["num"].named_steps["scale"].mean_[0]
               - tr_age.mean()) < 1e-9
    assert set(p) == set(ev.METHODS) and all(len(v) == len(test) for v in p.values())


def test_points_score_imputes_inside_fit(frame):
    df, _ = frame
    X, y = df[FEATURES].copy(), df.y.to_numpy()
    m = models.PointsScore().fit(X.iloc[:150], y[:150])
    assert m.fill_["age"] == X.iloc[:150].age.median()
    assert m.points_.dtype.kind == "i" and np.abs(m.points_).max() <= 5
    risk = [r["probability"] for r in m.table()["risk"]]
    assert np.all(np.diff(risk) > 0) or np.all(np.diff(risk) < 0)
    row = X.iloc[[0]].copy()
    row["age"] = np.nan
    filled = row.copy()
    filled["age"] = m.fill_["age"]
    assert m.predict_proba(row)[0, 1] == m.predict_proba(filled)[0, 1]


# ---------------------------------------------------------------- protocols

def test_loho_has_four_disjoint_hospital_folds(frame):
    df, _ = frame
    hosp = df.hospital.to_numpy()
    folds = ev.loho_splits(hosp)
    assert [h for h, _, _ in folds] == list(HOSPITALS)
    for h, tr, te in folds:
        assert set(hosp[te]) == {h} and h not in set(hosp[tr]) and len(set(tr) & set(te)) == 0
    assert sorted(np.concatenate([te for _, _, te in folds])) == list(range(len(df)))


def test_cv_splits_cover_each_row_once_per_repeat(frame):
    df, _ = frame
    splits = ev.cv_splits(df.y.to_numpy(), repeats=2, folds=5)
    for r in range(2):
        te = np.concatenate([t for rr, _, t in splits if rr == r])
        assert sorted(te) == list(range(len(df)))


def test_calibrator_sees_the_scores_we_threshold_on(frame):
    """Our calibrated Youden threshold maps inner OOF scores through the calibrator; check the score type matches."""
    df, _ = frame
    X, y = df[FEATURES], df.y.to_numpy()
    for name in ("lr_core", "points"):                   # decision_function and predict_proba paths
        fold = ev.fit_fold(name, X, y, 0)
        for m in ("sigmoid", "isotonic"):
            cc = fold["models"][m].calibrated_classifiers_[0]
            s = ev._score(cc.estimator, X, fold["response"])
            assert np.allclose(cc.calibrators[0].predict(s), fold["models"][m].predict_proba(X)[:, 1])


def test_fast_metrics_match_reference():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 400)
    P = np.round(rng.random((400, 3)), 1)                # ties, values on bin edges (0.1, 0.2, 0.5) and 1.0
    P[:5, 0] = 1.0
    assert ev.fast_auc(y, P) == pytest.approx(np.mean([roc_auc_score(y, P[:, j]) for j in range(3)]))
    assert ev.ece(y, P[:, 0]) == pytest.approx(metrics.ece(y, P[:, 0]))
    assert ev.brier(y, P[:, 0]) == pytest.approx(np.mean((P[:, 0] - y) ** 2))
    s = ev.summarize(y, P, (P >= 0.5).astype(float), n_boot=30)
    assert s["auc"]["repeat_min"] <= s["auc"]["value"] <= s["auc"]["repeat_max"]
    assert s["auc"]["low"] <= s["auc"]["value"] <= s["auc"]["high"] and "citl" not in s
    s1 = ev.summarize(y, P[:, 0], P[:, 0] >= 0.5, n_boot=30)
    assert "citl" in s1 and s1["sensitivity"]["value"] == pytest.approx(np.mean(P[y == 1, 0] >= 0.5))
    p = np.full(400, y.mean())
    assert ev.citl(y, p) == pytest.approx(0, abs=1e-8)
    assert ev.citl(y, np.full(400, 0.1)) == pytest.approx(np.log(y.mean() / (1 - y.mean())) - np.log(0.1 / 0.9))
    assert ev.citl(y, np.full(400, 0.9)) < 0         # predicts too much -> negative
    with pytest.raises(ValueError):
        ev.citl(np.ones(10), np.full(10, 0.5))


def test_choose_skips_flags_and_prefers_simple():
    def entry(auc, briers=(0.2, 0.19, 0.21)):
        return {m: {"mean_auc": {"value": auc}, "mean_brier": {"value": b}} for m, b in zip(ev.METHODS, briers)}
    s = {"rf_flags": entry(0.95), "rf_core": entry(0.82), "lr_all": entry(0.815), "points": entry(0.70)}
    c = ev.choose(s)
    assert c["config"] == "lr_all" and c["calibration"] == "sigmoid" and c["best_by_auc"] == "rf_core"


def test_results_are_deterministic(frame):
    df, _ = frame
    X, y, hosp = df[FEATURES], df.y.to_numpy(), df.hospital.to_numpy()
    a = ev.run_loho(X, y, hosp, ["points"], seed=3)     # seeded inner folds inside CalibratedClassifierCV
    b = ev.run_loho(X, y, hosp, ["points"], seed=3)
    for n in a:
        for m in ev.METHODS:
            assert np.array_equal(a[n]["prob"][m], b[n]["prob"][m])
    for name in ("rf_all", "hgb_all"):                 # the random models are seeded too
        r1 = models.make_model(name, 3).fit(X, y).predict_proba(X)
        r2 = models.make_model(name, 3).fit(X, y).predict_proba(X)
        assert np.array_equal(r1, r2)


# ---------------------------------------------------------------- full run and predict()

@pytest.fixture(scope="module")
def small_run(uci_dir, tmp_path_factory):
    out = tmp_path_factory.mktemp("lab")
    rec = lab.run(uci_dir, out, repeats=1, n_boot=20, names=["points"], perm_repeats=2)
    return out, rec


def test_lab_writes_results_model_and_card(small_run):
    out, rec = small_run
    assert (out / "clinical_lab.json").exists() and (out / lab.MODEL_FILE).exists()
    assert rec["choice"]["config"] == "points"
    assert not np.isnan(rec["cv"]["points"]["isotonic"]["overall"]["brier"]["value"])
    assert rec["shortcut"]["flags_identify_hospital"]["accuracy"]["value"] > 0.5
    for h in HOSPITALS:
        assert rec["loho"]["points"]["none"]["by_hospital"][h]["n"] == 70
    card = (out / "model_card.md").read_text(encoding="utf-8")
    assert "not a medical device" in card.lower() and "| `chest_pain` | `cp` |" in card
    from cardiosense_ml.clinical.report import ci
    m = rec["choice"]["calibration"]
    assert ci(rec["loho"]["points"]["none"]["mean_auc"]) in card         # card numbers come from the record
    assert ci(rec["loho"]["points"][m]["by_hospital"]["va"]["auc"]) in card
    assert all((out / "figures" / f"{n}.pdf").exists() for n in ("auc_cv_vs_loho", "loho_auc_by_hospital",
                                                                  "hospital_shortcut", "missingness_by_hospital"))
    preds = pd.read_csv(out / "loho_predictions.csv")
    assert len(preds) == 280 and preds.filter(like="__").notna().all().all()


def test_predict_accepts_encodings_and_explains(small_run):
    out, _ = small_run
    model = str(out / lab.MODEL_FILE)
    a, b = predict(GOOD_FORM, model), predict(GOOD_CODES, model, uci_codes=True)
    assert a["probability"] == b["probability"] and 0 < a["probability"] < 1
    assert set(a) >= {"probability", "calibrated", "top_factors", "warnings"}
    assert isinstance(a["calibrated"]["applied"], bool)
    assert all(f["effect"] in ("raises risk", "lowers risk") for f in a["top_factors"])
    pts = {f["label"]: f["points"] for f in a["top_factors"]}      # points model: factors are its own points
    assert set(pts) <= {lab for _, lab, _ in models.POINT_BINS} and "referred without chest pain (asymptomatic)" in pts
    assert "not a medical device" in a["warnings"][-1]
    few = predict({"age": 60, "sex": "female", "chest_pain": "non-anginal pain"}, model)
    assert any("not given" in w for w in few["warnings"])
    ws = " ".join(a["warnings"])                        # points score: 6 features
    assert "cholesterol" in ws and "too few of the four hospitals" in ws
    assert "resting_bp" in ws and "not part of this model" in ws


def test_predict_refuses_bad_input(small_run):
    out, _ = small_run
    model = str(out / lab.MODEL_FILE)
    for bad in ({**GOOD_FORM, "chest_pain": 0}, {**GOOD_FORM, "age": 5}, {"age": 50, "sex": "male"},
                {**GOOD_FORM, "extra": 1}):
        with pytest.raises(InputError):
            predict(bad, model)


@pytest.mark.skipif(not DEFAULT_MODEL.exists(), reason="shipped model not built yet")
def test_shipped_model_predicts():
    r = predict(GOOD_FORM)
    low = predict({"age": 35, "sex": "female", "chest_pain": "atypical angina", "resting_bp": 115,
                   "max_heart_rate": 175, "exercise_angina": "no", "st_depression": 0})
    assert 0 < low["probability"] < r["probability"] < 1
    with pytest.raises(InputError):
        predict({**GOOD_FORM, "thallium_scan": 2})
