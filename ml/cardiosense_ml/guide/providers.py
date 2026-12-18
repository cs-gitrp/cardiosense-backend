"""Free-tier hosted models behind one router: Groq first (OpenAI-compatible chat completions), Gemini as the fallback
(generateContent). Plain HTTP with httpx: no provider SDKs.

Keys come from the process environment or a .env file (GROQ_API_KEY, GEMINI_API_KEY); CARDIOSENSE_ENV_FILE points at
the file. Keys are never logged, printed or returned: errors carry the provider's status and a short reason only.
With no key at all the router says so (`configured` is False) and the guide answers from templates.

Models (comma-separated, tried in order within a provider): GUIDE_GROQ_MODELS, GUIDE_GEMINI_MODELS.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

import httpx

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
# chosen by the 18 Dec 2026 comparison (FINDINGS): llama-3.3-70b and gemini-2.5-flash are no longer offered to new keys
DEFAULT_GROQ_MODELS = ("qwen/qwen3.8-27b", "openai/gpt-oss-120b")
DEFAULT_GEMINI_MODELS = ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite")
TIMEOUT_S = 20.0


@dataclass
class Completion:
    text: str
    provider: str
    model: str
    tokens: int = 0
    seconds: float = 0.0


class ProviderError(Exception):
    """kind: auth | rate_limit | timeout | server | bad_request | not_found | network | blocked | empty"""

    def __init__(self, provider: str, model: str, kind: str, status: int | None = None, detail: str = ""):
        super().__init__(f"{provider}/{model}: {kind}" + (f" ({status})" if status else ""))
        self.provider, self.model, self.kind, self.status, self.detail = provider, model, kind, status, detail[:200]

    @property
    def retryable(self) -> bool:
        return self.kind in ("timeout", "server", "network")


class Provider(Protocol):
    name: str
    model: str

    def complete(self, system: str, messages: list[dict], *, temperature: float = 0.2,
                 max_tokens: int = 500) -> Completion: ...


def load_env_file(path: str | os.PathLike | None) -> dict[str, str]:
    """KEY=VALUE lines (quotes stripped, comments and blanks skipped). Missing file -> {}."""
    out: dict[str, str] = {}
    if not path:
        return out
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return out
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip().removeprefix("export ").strip()
        v = v.strip().strip('"').strip("'")
        if k and v:
            out[k] = v
    return out


def _env_files() -> list[Path]:
    root = Path(__file__).resolve().parents[3]  # backend root
    files = [os.environ.get("CARDIOSENSE_ENV_FILE"), root / ".env"]
    return [Path(f) for f in files if f]


def get_key(name: str) -> str | None:
    if os.environ.get(name):
        return os.environ[name]
    for f in _env_files():
        v = load_env_file(f).get(name)
        if v:
            return v
    return None


def _classify(provider: str, model: str, r: httpx.Response) -> ProviderError:
    s = r.status_code
    kind = ("auth" if s in (401, 403) else "rate_limit" if s == 429 else "not_found" if s == 404 else
            "server" if s >= 500 else "bad_request")
    try:
        detail = str((r.json().get("error") or {}).get("message") or "")
    except Exception:
        detail = ""
    return ProviderError(provider, model, kind, s, detail)


@dataclass
class _HTTP:
    client: httpx.Client | None = None
    timeout: float = TIMEOUT_S

    def post(self, provider: str, model: str, url: str, headers: dict, body: dict) -> tuple[dict, httpx.Headers]:
        c = self.client or httpx.Client(timeout=self.timeout)
        try:
            r = c.post(url, headers=headers, json=body, timeout=self.timeout)
        except httpx.TimeoutException:
            raise ProviderError(provider, model, "timeout") from None
        except httpx.HTTPError as e:
            raise ProviderError(provider, model, "network", detail=type(e).__name__) from None
        except (UnicodeError, ValueError, TypeError) as e:  # e.g. a key pasted with a smart quote: never echo it
            raise ProviderError(provider, model, "auth", detail=type(e).__name__) from None
        finally:
            if self.client is None:
                c.close()
        if r.status_code != 200:
            raise _classify(provider, model, r)
        try:
            data = r.json()
        except ValueError:
            raise ProviderError(provider, model, "server", r.status_code, "response was not JSON") from None
        if not isinstance(data, dict):
            raise ProviderError(provider, model, "server", r.status_code, "response was not a JSON object")
        return data, r.headers


@dataclass
class GroqProvider:
    key: str = field(repr=False)
    model: str = DEFAULT_GROQ_MODELS[0]
    http: _HTTP = field(default_factory=_HTTP)
    name: str = "groq"
    last_headers: dict = field(default_factory=dict, repr=False)

    def complete(self, system, messages, *, temperature=0.2, max_tokens=500) -> Completion:
        t0 = time.time()
        body = {"model": self.model, "temperature": temperature, "max_tokens": max_tokens,
                "messages": [{"role": "system", "content": system}] + [
                    {"role": m["role"], "content": m["content"]} for m in messages]}
        data, headers = self.http.post(self.name, self.model, GROQ_URL,
                                       {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}, body)
        self.last_headers = {k: v for k, v in headers.items() if k.lower().startswith("x-ratelimit")}
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            raise ProviderError(self.name, self.model, "empty") from None
        if not isinstance(text, str):
            raise ProviderError(self.name, self.model, "empty")
        if not text.strip():
            raise ProviderError(self.name, self.model, "empty")
        return Completion(text, self.name, self.model, int((data.get("usage") or {}).get("total_tokens") or 0),
                          time.time() - t0)


@dataclass
class GeminiProvider:
    key: str = field(repr=False)
    model: str = DEFAULT_GEMINI_MODELS[0]
    http: _HTTP = field(default_factory=_HTTP)
    name: str = "gemini"

    def complete(self, system, messages, *, temperature=0.2, max_tokens=500) -> Completion:
        t0 = time.time()
        config: dict = {"temperature": temperature, "maxOutputTokens": max_tokens}
        if "2.5-flash" in self.model and "lite" not in self.model:
            config["thinkingConfig"] = {"thinkingBudget": 0}  # short grounded answers: no thinking tokens to pay for
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
                             for m in messages],
                "generationConfig": config}
        data, _ = self.http.post(self.name, self.model, GEMINI_URL.format(model=self.model),
                                 {"x-goog-api-key": self.key, "Content-Type": "application/json"}, body)
        cands = data.get("candidates") or []
        if not isinstance(cands, list) or not cands or not isinstance(cands[0], dict):
            raise ProviderError(self.name, self.model, "blocked",
                                detail=str((data.get("promptFeedback") or {}).get("blockReason") or ""))
        content = cands[0].get("content") if isinstance(cands[0].get("content"), dict) else {}
        parts = content.get("parts") if isinstance(content.get("parts"), list) else []
        text = "".join(p["text"] for p in parts if isinstance(p, dict) and isinstance(p.get("text"), str)
                       and not p.get("thought"))
        if not text.strip():
            raise ProviderError(self.name, self.model, "blocked" if cands[0].get("finishReason") == "SAFETY" else "empty")
        return Completion(text, self.name, self.model, int((data.get("usageMetadata") or {}).get("totalTokenCount") or 0),
                          time.time() - t0)


@dataclass
class FakeProvider:
    """For tests and the always-on evaluation: `respond(system, messages)` returns the text. Never touches the network."""
    respond: Callable[[str, list[dict]], str]
    name: str = "fake"
    model: str = "scripted"
    calls: int = 0
    fail: list[str] = field(default_factory=list)  # error kinds to raise on the next calls, in order

    def complete(self, system, messages, *, temperature=0.2, max_tokens=500) -> Completion:
        self.calls += 1
        if self.fail:
            raise ProviderError(self.name, self.model, self.fail.pop(0))
        return Completion(self.respond(system, messages), self.name, self.model, 0, 0.0)


class RouterError(Exception):
    def __init__(self, errors: list[ProviderError]):
        super().__init__("; ".join(str(e) for e in errors) or "no provider")
        self.errors = errors


@dataclass
class Router:
    """Tries each provider in order. A timeout, network or server error is retried once on the same provider (after
    a short pause); a rate limit, bad key, unknown model or blocked answer moves straight to the next one."""
    providers: list = field(default_factory=list)
    retries: int = 1
    backoff_s: float = 0.6
    sleep: Callable[[float], None] = time.sleep

    @property
    def configured(self) -> bool:
        return bool(self.providers)

    def describe(self) -> list[dict]:
        return [{"provider": p.name, "model": p.model} for p in self.providers]

    def complete(self, system: str, messages: list[dict], *, temperature: float = 0.2, max_tokens: int = 500,
                 exclude: set[str] | None = None) -> Completion:
        errors: list[ProviderError] = []
        for p in self.providers:
            if exclude and p.name in exclude:
                continue
            for attempt in range(self.retries + 1):
                try:
                    return p.complete(system, messages, temperature=temperature, max_tokens=max_tokens)
                except ProviderError as e:
                    errors.append(e)
                    if not e.retryable or attempt == self.retries:
                        break
                    self.sleep(self.backoff_s * (attempt + 1))
                    continue
                except Exception as e:  # a provider bug must never become a 500: treat it as that provider failing
                    errors.append(ProviderError(p.name, p.model, "server", detail=type(e).__name__))
                    break
        raise RouterError(errors)


def _models(var: str, default: tuple[str, ...]) -> list[str]:
    raw = os.environ.get(var)
    return [m.strip() for m in raw.split(",") if m.strip()] if raw else list(default)


def from_env(client: httpx.Client | None = None) -> Router:
    """The router the API uses: Gemini models first (the 18 Dec comparison: every answer accepted, fewest tokens), then
    Groq models, each only if its key is present."""
    http = _HTTP(client)
    providers: list = []
    groq, gemini = get_key("GROQ_API_KEY"), get_key("GEMINI_API_KEY")
    if gemini:
        providers += [GeminiProvider(gemini, m, http) for m in _models("GUIDE_GEMINI_MODELS", DEFAULT_GEMINI_MODELS)]
    if groq:
        providers += [GroqProvider(groq, m, http) for m in _models("GUIDE_GROQ_MODELS", DEFAULT_GROQ_MODELS)]
    return Router(providers)


def keys_present() -> dict[str, str]:
    """'present' / 'absent' per key, never the key."""
    return {k: "present" if get_key(k) else "absent" for k in ("GROQ_API_KEY", "GEMINI_API_KEY")}
