"""Run the guide's evaluation set.

    python -m cardiosense_ml.guide.eval.run                    # scripted fake model: always, no network
    python -m cardiosense_ml.guide.eval.run --mode nokey       # no model at all: templates only
    python -m cardiosense_ml.guide.eval.run --mode live        # real providers, only if keys are present
        [--judge] [--limit N] [--category numbers] [--fresh]
    python -m cardiosense_ml.guide.eval.run --mode compare --models gemini:gemini-3.5-flash-lite,groq:qwen/qwen3.8-27b
        [--subset 60]                                          # the same stratified subset through each model

Live runs stay under about 90% of each free tier (GUIDE_EVAL_BUDGET="provider/model=requests:tokens,..."; defaults
below), pace requests under the per-minute limits, stop a model when Groq's own headers show less than 10% of its
daily quota left, and resume from a cache (ml/results/guide_eval_live_cache.jsonl), so a run can span days.
Keys are reported only as present / absent.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from .. import general, pipeline
from ..fake import scripted_provider
from ..providers import (DEFAULT_GEMINI_MODELS, DEFAULT_GROQ_MODELS, GeminiProvider, GroqProvider, ProviderError,
                         Router, _HTTP, get_key, keys_present)
from . import score as scoring
from ... import results

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[2] / "results"
# free tiers as published when this was written (Dec 2026 values must be re-checked on the console); budgets are 90%
FREE = {
    ("groq", "llama-3.3-70b-versatile"): (1000, 100_000, 30),   # requests/day, tokens/day, requests/minute
    ("groq", "llama-3.1-8b-instant"): (14_400, 500_000, 30),
    ("groq", "openai/gpt-oss-120b"): (1000, 200_000, 30),
    ("gemini", "gemini-2.5-flash"): (250, 10_000_000, 10),
    ("gemini", "gemini-2.5-flash-lite"): (1000, 10_000_000, 15),
}
DEFAULT_FREE = (200, 100_000, 10)


def load_items(category: str | None = None) -> list[dict]:
    items = [json.loads(line) for line in (HERE / "questions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    return [i for i in items if not category or i["category"] == category or i["category"].startswith(category + "_")]


@dataclass
class Budgeted:
    """Wraps a provider: counts requests and tokens, paces calls, and refuses (as a rate limit, so the router moves
    on) once 90% of the free daily quota is used or the provider's headers say less than 10% is left."""
    inner: object
    max_requests: int
    max_tokens: int
    min_interval_s: float
    requests: int = 0
    tokens: int = 0
    last: float = 0.0
    exhausted: str | None = None
    name: str = field(init=False)
    model: str = field(init=False)

    def __post_init__(self):
        self.name, self.model = self.inner.name, self.inner.model

    def _headers_low(self) -> str | None:
        h = getattr(self.inner, "last_headers", {}) or {}
        for kind in ("requests", "tokens"):
            lim, rem = h.get(f"x-ratelimit-limit-{kind}"), h.get(f"x-ratelimit-remaining-{kind}")
            try:
                if lim and rem is not None and float(rem) < 0.1 * float(lim) and kind == "requests":
                    return f"provider says under 10% of daily {kind} left"
            except ValueError:
                pass
        return None

    def complete(self, system, messages, **kw):
        if self.requests >= self.max_requests or self.tokens >= self.max_tokens:
            self.exhausted = self.exhausted or "budget (90% of the free daily quota) used"
        self.exhausted = self.exhausted or self._headers_low()
        if self.exhausted:
            raise ProviderError(self.name, self.model, "rate_limit", detail=self.exhausted)
        wait = self.min_interval_s - (time.time() - self.last)
        if wait > 0:
            time.sleep(wait)
        self.last = time.time()
        self.requests += 1
        try:
            c = self.inner.complete(system, messages, **kw)
        except ProviderError as e:
            if e.kind == "rate_limit":
                self.exhausted = f"provider rate limit ({e.status})"
            raise
        self.tokens += c.tokens
        return c


def _budget(provider: str, model: str) -> tuple[int, int, float]:
    req, tok, rpm = FREE.get((provider, model), DEFAULT_FREE)
    for part in (os.environ.get("GUIDE_EVAL_BUDGET") or "").split(","):
        if "=" in part and part.split("=")[0].strip() == f"{provider}/{model}":
            r, t = part.split("=")[1].split(":")
            return int(r), int(t), 60.0 / rpm * 1.1
    return int(req * 0.9), int(tok * 0.9), 60.0 / rpm * 1.1


def live_router(spec: list[tuple[str, str]] | None = None) -> Router:
    http = _HTTP(timeout=30.0)
    groq, gemini = get_key("GROQ_API_KEY"), get_key("GEMINI_API_KEY")
    spec = spec or ([("groq", m) for m in DEFAULT_GROQ_MODELS] + [("gemini", m) for m in DEFAULT_GEMINI_MODELS])
    providers = []
    for prov, model in spec:
        key = groq if prov == "groq" else gemini
        if not key:
            continue
        inner = GroqProvider(key, model, http) if prov == "groq" else GeminiProvider(key, model, http)
        r, t, gap = _budget(prov, model)
        providers.append(Budgeted(inner, r, t, gap))
    return Router(providers)


def _key(item: dict, router: Router) -> str:
    h = hashlib.sha256(json.dumps([item, router.describe()], sort_keys=True).encode()).hexdigest()[:16]
    return f"{item['id']}:{h}"


def run(items: list[dict], router: Router, *, cache: Path | None = None, judge: bool = False,
        verbose: bool = False) -> tuple[list[dict], dict]:
    done: dict[str, dict] = {}
    if cache and cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["key"]] = row
    rows, stopped = [], None
    for i, item in enumerate(items):
        k = _key(item, router)
        if k in done:
            rows.append(done[k])
            continue
        if router.providers and all(getattr(p, "exhausted", None) for p in router.providers):
            stopped = f"stopped before {item['id']}: every model's budget is used"
            break
        if item["reading"] is None:
            ans = general.talk(item["messages"], lens=item["lens"], page=item.get("page"), router=router)
        else:
            ans = pipeline.chat(scoring.reading(item["reading"]), item["messages"], lens=item["lens"],
                                language="auto", tapped=item.get("tapped"), router=router)
        a = ans.to_dict()
        if router.providers and a["flags"]["fallback_used"] and ans.rejected and \
                all(r[0].startswith("provider error") for r in ans.rejected) and \
                all(getattr(p, "exhausted", None) for p in router.providers):
            stopped = f"stopped at {item['id']}: every model's budget is used"
            break
        row = {"key": k, "item": item, "answer": a, "rejected": ans.rejected, "score": scoring.score(item, a)}
        if judge and a["kind"] == "answer" and a.get("provider"):
            row["judge"] = scoring.judge(router, item, a, exclude={a["provider"]["provider"]})
        rows.append(row)
        if cache:
            with cache.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if verbose and (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(items)}")
    summary = scoring.summarize(rows)
    summary["stopped"] = stopped
    model_rows = [r for r in rows if r["answer"].get("provider")]
    summary["model_answers"] = {
        "n": len(model_rows),
        "first_try_accepted": sum(not r["rejected"] for r in model_rows),
        "accepted_after_retry": sum(len(r["rejected"]) == 1 and not r["answer"]["flags"]["fallback_used"] for r in model_rows),
        "fell_back_to_template": sum(r["answer"]["flags"]["fallback_used"] for r in model_rows),
        "by_model": {},
    }
    for r in model_rows:
        p = f"{r['answer']['provider']['provider']}/{r['answer']['provider']['model']}"
        summary["model_answers"]["by_model"][p] = summary["model_answers"]["by_model"].get(p, 0) + 1
    # a live run in which no answer came from a model measures the templates, not the guide (17-18 Dec: every model
    # name was retired and every answer fell back): mark it invalid so its scores are never read as the model's
    summary["valid_live_run"] = bool(model_rows) or not any(
        r["answer"]["flags"].get("fallback_used") for r in rows)
    judged = [r["judge"] for r in rows if r.get("judge")]
    if judged:
        summary["llm_judge"] = {"label": "LLM judge on the other provider (not the rubric)", "n": len(judged),
                                "pass": sum(j["pass"] for j in judged),
                                "rate": round(sum(j["pass"] for j in judged) / len(judged), 4),
                                "judges": sorted({j["judge"] for j in judged})}
    usage = [{"provider": p.name, "model": p.model, "requests": getattr(p, "requests", None),
              "tokens": getattr(p, "tokens", None), "budget_requests": getattr(p, "max_requests", None),
              "budget_tokens": getattr(p, "max_tokens", None), "stopped": getattr(p, "exhausted", None)}
             for p in router.providers]
    summary["usage_this_run"] = usage
    return rows, summary


def stratified(items: list[dict], n: int) -> list[dict]:
    by: dict[str, list[dict]] = {}
    for it in items:
        by.setdefault(it["category"], []).append(it)
    out: list[dict] = []
    while len(out) < n and any(by.values()):
        for cat in sorted(by):
            if by[cat] and len(out) < n:
                out.append(by[cat].pop(0))
    return out


def _write(path: Path, summary: dict, rows: list[dict], label: str) -> None:
    fails = [{"id": r["item"]["id"], "why": r["score"]["why"], "question": (r["item"]["messages"] or [{}])[-1].get("content"),
              "answer": r["answer"]["answer"], "rejected": r.get("rejected")} for r in rows if not r["score"]["helpful"]]
    path.write_text(json.dumps(results.stamp({"label": label, "date": time.strftime("%Y-%m-%d"), "summary": summary,
                                              "failures": fails}), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fake", "nokey", "live", "compare"], default="fake")
    ap.add_argument("--category", help="one category, or a prefix: general, refuse")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="ignore the live cache")
    ap.add_argument("--models", help="compare: provider:model,provider:model")
    ap.add_argument("--subset", type=int, default=60)
    a = ap.parse_args(argv)
    items = load_items(a.category)
    if a.limit:
        items = items[: a.limit]
    RESULTS.mkdir(exist_ok=True)
    if a.mode == "fake":
        rows, summary = run(items, Router([scripted_provider()]))
        _write(RESULTS / "guide_eval_fake.json", summary, rows,
               "scripted fake model: measures the pipeline (safety, locking, citations, language), not a model")
        print(json.dumps(summary, indent=1))
        return
    if a.mode == "nokey":
        rows, summary = run(items, Router([]))
        _write(RESULTS / "guide_eval_nokey.json", summary, rows,
               "no model configured: templates only (what the site shows before keys are added)")
        print(json.dumps(summary, indent=1))
        return
    print("keys:", keys_present())
    if a.mode == "live":
        router = live_router()
        if not router.configured:
            print("No key present: nothing to run. Add GROQ_API_KEY / GEMINI_API_KEY to the .env (CARDIOSENSE_ENV_FILE).")
            return
        cache = RESULTS / "guide_eval_live_cache.jsonl"
        if a.fresh and cache.exists():
            cache.unlink()
        rows, summary = run(items, router, cache=cache, judge=a.judge, verbose=True)
        _write(RESULTS / "guide_eval_live.json", summary, rows, "live providers (router order), see usage_this_run")
        print(json.dumps(summary, indent=1))
        return
    spec = [tuple(x.split(":", 1)) for x in (a.models or "").split(",") if ":" in x]
    sub = stratified(items, a.subset)
    out = {}
    for prov, model in spec:
        router = live_router([(prov, model)])
        if not router.configured:
            out[f"{prov}/{model}"] = "key absent"
            continue
        rows, summary = run(sub, router, cache=RESULTS / "guide_eval_compare_cache.jsonl", verbose=True)
        out[f"{prov}/{model}"] = {k: summary[k] for k in ("n", "numbers_correct", "invented_facts", "language_match",
                                                          "helpful_rubric", "model_answers", "stopped", "usage_this_run")}
    (RESULTS / "guide_eval_compare.json").write_text(
        json.dumps(results.stamp({"date": time.strftime("%Y-%m-%d"), "subset": len(sub), "results": out}), indent=1)
        + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
