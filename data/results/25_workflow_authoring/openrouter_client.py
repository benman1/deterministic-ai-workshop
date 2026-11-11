"""OpenRouter client for the free-model runtime baseline (docs/openrouter_baseline_plan.md, task 1.1).

    models = list_free_models()                      # no key needed; sorted ids of free, text-only models
    client = OpenRouterClient(models, make_transport(load_key()), daily_limit=1000)
    result = client.complete(prompt, case_index)     # one decision: full, partial or deny, or a recorded failure

`list_free_models()` asks `https://openrouter.ai/api/v1/models` and keeps a model when its prompt and completion prices are
both exactly 0, `architecture.output_modalities` is exactly `["text"]` (so no image, audio or music model) and its context
length is at least 8,000 tokens. The ids are sorted so that the order is the same on every run.

`complete(prompt, case_index)` starts at model number `case_index` modulo the number of models still in play, so the three
wordings of one case go to the same model. It sends a chat completion with temperature 0 and `max_tokens` 1024. When the model
answers with an empty text (a reasoning model that spent its tokens thinking), the same model gets the same prompt once more
with `max_tokens` 2048, and the last word of that text is the answer.

Why 1024 and 2048 (measured on 2026-11-11, `docs/openrouter_baseline_plan.md` task 1.2): every free model that answered
reasons before it answers, and `max_tokens` counts the hidden reasoning. With 16 tokens each of the 8 models that answered
returned an empty text, so the first request of each call was wasted; with 256, 5 of the 8 models that can answer still ran out
(they need 141 to 686 tokens for one boundary case), which scored a budget as a model failure. At 1024, 8 of the 12 listed
models answered at the first request; the other 4 are a 429 from the provider (2), a 403 "not available in your region" (1) and
a model still reasoning at 1024 tokens (1). The call moves on to the next model on HTTP 429, any
5xx or other HTTP error, a timeout (30 seconds), a network error, an empty reply after the retry, or a reply that is not
exactly one of `full`, `partial`, `deny`. It tries at most 4 models. If all 4 fail, `complete` returns a result with
`outcome` None: that is a recorded failure and the caller carries on. A reply in prose counts as invalid for that model (its
failure streak grows) and is not a failure of the pool unless all 4 models fail.

A model whose last 3 calls all failed is benched for the rest of the run. One success clears the streak.

Pacing: at least 3.5 seconds pass between two requests (OpenRouter allows 20 a minute on free models), retries and moves to
the next model included. The daily budget counts every request line of today (UTC) in the log, and no request is sent once
`daily_limit` is reached: `complete` raises `DailyLimitReached` instead. A 429 whose message names a daily limit raises it too.
A 401 raises `AuthError` and nothing more is sent, because every other model would fail the same way.

Log: every request, including each retry, adds one JSON line to `openrouter_log.jsonl`, flushed at once:
    ts                       UTC time the request was sent
    label                    free text from the caller (the runner puts the case and the wording here)
    case_index, call, try    the case index given to `complete`, the call's number in this run, the request's number in the call
    requested, returned      the model id asked for and the `model` field of the answer (null when there was no answer)
    status                   HTTP status; 0 when no answer came (timeout or network error)
    seconds, max_tokens      wall seconds for the request and the token limit sent
    prompt_tokens, completion_tokens   from the answer's `usage`, null when absent
    outcome                  `full`, `partial` or `deny`, or null
    reason                   ok, empty, unparseable, rate_limited, server_error, http_error, provider_error, timeout, network
    error                    the provider's short error message, cut to 200 characters, the key removed
    reply                    the last 80 characters of the reply text, spaces collapsed, the key removed ("..." marks a cut);
                             null when the answer had no text. It is there so that a prose answer can be read.
Headers and the request body are not logged, and the reply is not logged in full. The key is held only by the transport; the client never sees it.

The key is read from `.env` at the repository root by parsing its lines. It is never printed, logged or passed on the command
line. If it is missing the script stops with a message naming `.env` and nothing is sent.
"""
from __future__ import annotations

import http.client
import json
import re
import socket
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, NamedTuple, Sequence

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from runtime_baseline import OUTCOMES, parse_outcome  # noqa: E402 - the book's parser, not a copy

REPO_ROOT = HERE.parents[2]
ENV_PATH = REPO_ROOT / ".env"
KEY_NAME = "OPENROUTER_API_KEY"
LOG_PATH = HERE / "openrouter_log.jsonl"

MODELS_URL = "https://openrouter.ai/api/v1/models"
CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
USER_AGENT = "workshop-baseline/1.0"  # a generic client name: nothing about the user or the project is sent

TIMEOUT_SECONDS = 30
MIN_CONTEXT = 8_000
TEMPERATURE = 0
MAX_TOKENS, RETRY_MAX_TOKENS = 1024, 2048  # a ceiling, not a target: the reasoning counts against it
MAX_MODELS_PER_CALL = 4
BENCH_AFTER = 3  # failed calls in a row
MIN_INTERVAL = 3.5  # seconds between two requests; the limit is 20 a minute
ERROR_CHARS = 200
REPLY_CHARS = 80
_WORD = re.compile(r"[a-z]+")


class UserError(Exception):
    """Something the person running the script can fix; the message says what and where."""


class AuthError(UserError):
    """OpenRouter refused the key (HTTP 401)."""


class DailyLimitReached(Exception):
    """The day's request budget is used; nothing was sent for this call."""


class AllModelsBenched(Exception):
    """Every model in the list failed 3 calls in a row."""


class Response(NamedTuple):
    status: int  # HTTP status, or 0 when no answer came
    body: object  # the parsed JSON, or None
    error: str | None = None  # "timeout", "network: <class>" when status is 0


Transport = Callable[[dict], Response]  # chat-completion payload -> Response; holds the key itself


class Completion(NamedTuple):
    outcome: str | None  # full, partial, deny, or None for a recorded failure
    requested: str | None  # the model that gave the outcome (None on failure)
    returned: str | None  # that answer's `model` field
    tries: int  # requests this call sent, retries and moves included
    models_tried: tuple[str, ...]


# ---- key --------------------------------------------------------------------------------------

def load_key(env_path: Path = ENV_PATH) -> str:
    """The value of OPENROUTER_API_KEY in the env file, read by parsing lines. Never printed."""
    where = f"{env_path.name} ({env_path})"
    try:
        lines = env_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        raise UserError(f"no {where}: add a line {KEY_NAME}=... to it. Nothing was sent.") from None
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        name, sep, value = line.partition("=")
        if sep and name.strip() == KEY_NAME:
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            if value:
                return value
    raise UserError(f"{where} has no {KEY_NAME}: add a line {KEY_NAME}=... to it. Nothing was sent.")


# ---- transport --------------------------------------------------------------------------------

def _read_json(raw: bytes) -> object:
    try:
        return json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None


def make_transport(key: str, url: str = CHAT_URL, timeout: float = TIMEOUT_SECONDS) -> Transport:
    """A function that posts one chat-completion payload with the key and returns a Response. Never raises on HTTP or network errors."""
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": USER_AGENT}

    def post(payload: dict) -> Response:
        request = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as answer:
                return Response(answer.status, _read_json(answer.read()))
        except urllib.error.HTTPError as err:
            try:
                body = _read_json(err.read())
            except (OSError, http.client.HTTPException):
                body = None
            return Response(err.code, body)
        except (socket.timeout, TimeoutError):
            return Response(0, None, "timeout")
        except urllib.error.URLError as err:
            if isinstance(err.reason, (socket.timeout, TimeoutError)):
                return Response(0, None, "timeout")
            return Response(0, None, f"network: {type(err.reason).__name__}")
        except (OSError, http.client.HTTPException) as err:
            return Response(0, None, f"network: {type(err).__name__}")

    return post


def filter_free_models(payload: object) -> list[str]:
    """Ids of the free text models in a `/models` answer, sorted. Anything unreadable is left out, never guessed."""
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        raise ValueError("the model list has no `data` list")
    keep = set()
    for model in data:
        if not isinstance(model, dict) or not isinstance(model.get("id"), str):
            continue
        pricing, arch = model.get("pricing"), model.get("architecture")
        if not isinstance(pricing, dict) or not isinstance(arch, dict):
            continue
        try:
            free = float(pricing["prompt"]) == 0 and float(pricing["completion"]) == 0
        except (KeyError, TypeError, ValueError):
            continue
        context = model.get("context_length")
        if (free and arch.get("output_modalities") == ["text"]
                and isinstance(context, int) and not isinstance(context, bool) and context >= MIN_CONTEXT):
            keep.add(model["id"])
    return sorted(keep)


def list_free_models(fetch: Callable[[], object] | None = None) -> list[str]:
    """Sorted ids of the free text models OpenRouter lists now. `fetch` returns the parsed `/models` JSON (default: a GET, no key)."""
    if fetch is None:
        def fetch() -> object:
            request = urllib.request.Request(MODELS_URL, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as answer:
                return _read_json(answer.read())
    return filter_free_models(fetch())


# ---- the client -------------------------------------------------------------------------------

def last_word_outcome(text: str) -> str | None:
    """The last word of a long reply if it is full, partial or deny, else None (for reasoning models given room to think)."""
    words = _WORD.findall(text.lower())
    return words[-1] if words and words[-1] in OUTCOMES else None


def _short(text: object, secret: str) -> str | None:
    if not isinstance(text, str) or not text:
        return None
    if secret:
        text = text.replace(secret, "[removed]")
    return " ".join(text.split())[:ERROR_CHARS]


def _tail(text: object, secret: str) -> str | None:
    """The last REPLY_CHARS characters of a reply with spaces collapsed and the key removed; None when there is no text."""
    if not isinstance(text, str):
        return None
    if secret:
        text = text.replace(secret, "[removed]")
    text = " ".join(text.split())
    return text if len(text) <= REPLY_CHARS else "..." + text[-(REPLY_CHARS - 3):]


class _Sent(NamedTuple):
    """One request as it came back, before the reply is judged."""
    ts: str
    seconds: float
    status: int
    returned: str | None
    text: str | None  # the first choice's content; "" when it is null; None when the answer has no choice
    prompt_tokens: object
    completion_tokens: object
    error: str | None
    reply: str | None  # the tail of `text`, ready for the log
    reason: str  # ok, rate_limited, server_error, http_error, provider_error, timeout, network


def _is_daily_limit(sent: _Sent) -> bool:
    message = (sent.error or "").lower()
    return sent.status == 429 and ("per-day" in message or "per day" in message or "daily" in message)


class OpenRouterClient:
    def __init__(self, models: Sequence[str], transport: Transport, *, daily_limit: int = 50, log_path: Path = LOG_PATH,
                 secret: str = "", clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep,
                 now: Callable[[], datetime] | None = None, min_interval: float = MIN_INTERVAL):
        if not models:
            raise ValueError("no models to call")
        if daily_limit < 1:
            raise ValueError(f"daily_limit must be at least 1, got {daily_limit}")
        self.models = list(models)
        self.transport = transport
        self.daily_limit = daily_limit
        self.log_path = Path(log_path)
        self.secret = secret  # used only to remove it from text before logging
        self.clock, self.sleep = clock, sleep
        self.now = now or (lambda: datetime.now(timezone.utc))
        self.min_interval = min_interval
        self.streak = {m: 0 for m in self.models}  # failed calls in a row
        self.benched: list[str] = []
        self.calls = 0
        self._tries = 0  # requests sent in the current call
        self._last_request: float | None = None
        self._day = self._today()
        self._sent = self._count_log(self._day)

    # -- budget and pacing
    def _today(self) -> str:
        return self.now().astimezone(timezone.utc).strftime("%Y-%m-%d")

    def _count_log(self, day: str) -> int:
        """Request lines of `day` already in the log (a line that is cut off or not JSON is skipped)."""
        if not self.log_path.is_file():
            return 0
        count = 0
        with self.log_path.open(encoding="utf-8") as log:
            for line in log:
                try:
                    ts = json.loads(line).get("ts")
                except (ValueError, AttributeError):
                    continue
                count += isinstance(ts, str) and ts.startswith(day)
        return count

    @property
    def sent_today(self) -> int:
        return self._sent

    def _before_request(self) -> None:
        today = self._today()
        if today != self._day:  # UTC midnight passed during the run: a new day's budget
            self._day, self._sent = today, self._count_log(today)
        if self._sent >= self.daily_limit:
            raise DailyLimitReached(f"{self._sent} requests are logged for {self._day} (UTC); the limit is {self.daily_limit}")
        if self._last_request is not None:
            wait = self._last_request + self.min_interval - self.clock()
            if wait > 0:
                self.sleep(wait)
        self._sent += 1  # the request counts even if it times out
        self._last_request = self.clock()

    # -- one request
    def _send(self, model: str, prompt: str, max_tokens: int) -> _Sent:
        payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
                   "temperature": TEMPERATURE, "max_tokens": max_tokens}
        self._before_request()
        self._tries += 1
        ts = self.now().astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        started = self.clock()
        response = self.transport(payload)
        seconds = round(self.clock() - started, 3)
        body = response.body if isinstance(response.body, dict) else {}
        err_obj = body.get("error")
        error = _short(err_obj.get("message") if isinstance(err_obj, dict) else err_obj, self.secret) \
            or _short(response.error, self.secret)
        usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        text = None
        choices = body.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            message = choices[0].get("message")
            content = message.get("content") if isinstance(message, dict) else None
            text = content if isinstance(content, str) else ""
        if response.status == 0:
            reason = "timeout" if response.error == "timeout" else "network"
        elif response.status == 429:
            reason = "rate_limited"
        elif response.status >= 500:
            reason = "server_error"
        elif response.status != 200:
            reason = "http_error"
        elif err_obj or text is None:
            reason = "provider_error"
        else:
            reason = "ok"
        returned = body.get("model") if isinstance(body.get("model"), str) else None
        return _Sent(ts, seconds, response.status, returned, text, usage.get("prompt_tokens"), usage.get("completion_tokens"),
                     error, _tail(text, self.secret), reason)

    def _log(self, sent: _Sent, base: dict, model: str, max_tokens: int, outcome: str | None, reason: str) -> None:
        row = {"ts": sent.ts, **base, "try": self._tries, "requested": model, "returned": sent.returned, "status": sent.status,
               "seconds": sent.seconds, "max_tokens": max_tokens, "prompt_tokens": sent.prompt_tokens,
               "completion_tokens": sent.completion_tokens, "outcome": outcome, "reason": reason, "error": sent.error,
               "reply": sent.reply}
        with self.log_path.open("a", encoding="utf-8") as log:
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            log.flush()

    def _try_model(self, model: str, prompt: str, base: dict) -> tuple[str | None, _Sent]:
        """One call to one model: the request, the retry for an empty reply, the verdict. Every request is logged."""
        max_tokens, judge = MAX_TOKENS, parse_outcome
        sent = self._send(model, prompt, max_tokens)
        if sent.reason == "ok" and not sent.text.strip():  # a reasoning model that used its tokens thinking
            self._log(sent, base, model, max_tokens, None, "empty")
            max_tokens, judge = RETRY_MAX_TOKENS, last_word_outcome
            sent = self._send(model, prompt, max_tokens)
        outcome, reason = None, sent.reason
        if reason == "ok":
            if not sent.text.strip():
                reason = "empty"
            else:
                outcome = judge(sent.text)
                reason = "ok" if outcome else "unparseable"
        self._log(sent, base, model, max_tokens, outcome, reason)
        if sent.status == 401:
            raise AuthError(f"OpenRouter refused the key (HTTP 401): check {KEY_NAME} in {ENV_PATH.name}. Nothing more was sent.")
        if _is_daily_limit(sent):
            raise DailyLimitReached(f"OpenRouter says the daily limit is used: {sent.error}")
        return outcome, sent

    def complete(self, prompt: str, case_index: int, label: str | None = None) -> Completion:
        """One decision. Starts at model `case_index` of those not benched and tries up to 4 models. `label` goes into the log."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be non-empty text")
        if isinstance(case_index, bool) or not isinstance(case_index, int) or case_index < 0:
            raise ValueError(f"case_index must be an integer of 0 or more, got {case_index!r}")
        active = [m for m in self.models if m not in self.benched]
        if not active:
            raise AllModelsBenched(f"all {len(self.models)} models failed {BENCH_AFTER} calls in a row")
        self.calls += 1
        self._tries = 0
        base = {"label": label, "case_index": case_index, "call": self.calls}
        start = case_index % len(active)
        order = [active[(start + k) % len(active)] for k in range(min(MAX_MODELS_PER_CALL, len(active)))]
        tried: list[str] = []
        for model in order:
            tried.append(model)
            outcome, sent = self._try_model(model, prompt, base)
            if outcome:
                self.streak[model] = 0
                return Completion(outcome, model, sent.returned, self._tries, tuple(tried))
            self.streak[model] += 1
            if self.streak[model] >= BENCH_AFTER:
                self.benched.append(model)
        return Completion(None, None, None, self._tries, tuple(tried))
