"""Tests for data/results/25_workflow_authoring/openrouter_client.py: the free-model client with rotation.

Plan: docs/openrouter_baseline_plan.md, task 1.1. Nothing here touches the network: a fake transport stands in for OpenRouter,
and `urllib.request.urlopen` is replaced where the real transport is tested. The key in these tests is a made-up string.
"""
import importlib.util
import io
import json
import sys
import urllib.error
from datetime import datetime, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
WA = ROOT / "data" / "results" / "25_workflow_authoring"


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, WA / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


oc = load("or_client", "openrouter_client.py")
FAKE_KEY = "sk-or-v1-TESTKEY0123456789abcdef"
MODELS = ["a/one:free", "b/two:free", "c/three:free", "d/four:free", "e/five:free", "f/six:free"]


# ---------------------------------------------------------------- helpers

def ok(word, model="x", prompt_tokens=50, completion_tokens=2):
    body = {"model": model, "choices": [{"message": {"content": word}}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens}}
    return oc.Response(200, body)


def fail(status, message="boom"):
    return oc.Response(status, {"error": {"message": message, "code": status}})


class Fake:
    """A transport that answers from a script: model id -> list of Responses (the last one repeats), or a function."""

    def __init__(self, script=None, default=None):
        self.script, self.default, self.requests = script or {}, default, []

    def __call__(self, payload):
        self.requests.append(payload)
        model = payload["model"]
        answers = self.script.get(model)
        if callable(answers):
            return answers(payload)
        if answers:
            seen = sum(1 for p in self.requests if p["model"] == model)
            response = answers[min(seen, len(answers)) - 1]
            return response(payload) if callable(response) else response
        if self.default is not None:
            return self.default(payload) if callable(self.default) else self.default
        return ok("full", model)

    def models_asked(self):
        return [p["model"] for p in self.requests]


class Clock:
    def __init__(self):
        self.t, self.sleeps = 1000.0, []

    def __call__(self):
        return self.t

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.t += seconds


def make(tmp_path, transport, models=MODELS, **kw):
    clock = kw.pop("clock", None) or Clock()
    kw.setdefault("daily_limit", 1000)
    kw.setdefault("secret", FAKE_KEY)
    client = oc.OpenRouterClient(models, transport, log_path=tmp_path / "log.jsonl", clock=clock, sleep=clock.sleep, **kw)
    return client, clock


def sub(tmp_path, name):
    folder = tmp_path / name
    folder.mkdir()
    return folder


def read_log(client):
    return [json.loads(line) for line in client.log_path.read_text().splitlines()]


# ---------------------------------------------------------------- listing the free models

def model(id_, prompt="0", completion="0", out=("text",), context=32000):
    return {"id": id_, "context_length": context, "pricing": {"prompt": prompt, "completion": completion},
            "architecture": {"output_modalities": list(out), "input_modalities": ["text"]}}


def test_listing_keeps_free_text_models_sorted_by_id():
    payload = {"data": [model("z/last:free"), model("a/first:free"), model("m/middle:free")]}
    assert oc.filter_free_models(payload) == ["a/first:free", "m/middle:free", "z/last:free"]


def test_listing_drops_paid_models_even_when_only_one_price_is_nonzero():
    payload = {"data": [model("paid/both", "0.000001", "0.000002"), model("paid/prompt", "0.000001", "0"),
                        model("paid/completion", "0", "0.000001"), model("free/ok", "0", "0")]}
    assert oc.filter_free_models(payload) == ["free/ok"]


def test_listing_accepts_zero_written_as_0_0_or_a_number_and_drops_negative_router_prices():
    payload = {"data": [model("f/str", "0.0", "0.0"), model("f/num", 0, 0), model("router/auto", "-1", "-1")]}
    assert oc.filter_free_models(payload) == ["f/num", "f/str"]


def test_listing_drops_image_audio_and_music_models():
    payload = {"data": [model("img/gen", out=("image",)), model("mus/lyria", out=("text", "audio")),
                        model("both/text-image", out=("text", "image")), model("txt/only", out=("text",))]}
    assert oc.filter_free_models(payload) == ["txt/only"]


def test_listing_context_boundary_is_8000_inclusive():
    payload = {"data": [model("c/7999", context=7999), model("c/8000", context=8000), model("c/none", context=None)]}
    assert oc.filter_free_models(payload) == ["c/8000"]


def test_listing_leaves_out_records_it_cannot_read_instead_of_guessing():
    payload = {"data": [{"id": "no/pricing", "context_length": 9000, "architecture": {"output_modalities": ["text"]}},
                        {"id": "bad/price", "context_length": 9000, "pricing": {"prompt": "free", "completion": "0"},
                         "architecture": {"output_modalities": ["text"]}},
                        {"context_length": 9000}, "not a dict", model("good/one")]}
    assert oc.filter_free_models(payload) == ["good/one"]


def test_listing_an_answer_without_data_fails_with_a_clear_error():
    with pytest.raises(ValueError, match="no `data` list"):
        oc.filter_free_models({"oops": []})
    with pytest.raises(ValueError, match="no `data` list"):
        oc.filter_free_models(None)


def test_list_free_models_uses_the_fetch_it_is_given():
    assert oc.list_free_models(lambda: {"data": [model("x/y")]}) == ["x/y"]


# ---------------------------------------------------------------- the key

def test_load_key_reads_the_line_and_ignores_comments_quotes_and_export(tmp_path):
    env = tmp_path / ".env"
    env.write_text(f"# comment\nOTHER=1\n\nexport {oc.KEY_NAME}=\"{FAKE_KEY}\"\n")
    assert oc.load_key(env) == FAKE_KEY
    env.write_text(f"{oc.KEY_NAME}= {FAKE_KEY} \n")
    assert oc.load_key(env) == FAKE_KEY


def test_missing_env_file_stops_with_a_message_naming_dotenv(tmp_path):
    with pytest.raises(oc.UserError) as err:
        oc.load_key(tmp_path / ".env")
    assert ".env" in str(err.value) and "Nothing was sent" in str(err.value)


def test_env_without_the_key_or_with_an_empty_key_stops_naming_dotenv(tmp_path):
    env = tmp_path / ".env"
    for content in ("OTHER=1\n", f"{oc.KEY_NAME}=\n", f"{oc.KEY_NAME}=\"\"\n", ""):
        env.write_text(content)
        with pytest.raises(oc.UserError, match=r"\.env"):
            oc.load_key(env)


# ---------------------------------------------------------------- the real transport (urlopen replaced)

class FakeAnswer(io.BytesIO):
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_transport_sends_the_key_and_payload_and_parses_the_answer(monkeypatch):
    seen = {}

    def fake_urlopen(request, timeout):
        seen["auth"], seen["timeout"], seen["body"] = request.get_header("Authorization"), timeout, json.loads(request.data)
        seen["url"], seen["method"] = request.full_url, request.get_method()
        return FakeAnswer(b'{"model": "m", "choices": []}')

    monkeypatch.setattr(oc.urllib.request, "urlopen", fake_urlopen)
    response = oc.make_transport(FAKE_KEY)({"model": "m", "messages": []})
    assert response == oc.Response(200, {"model": "m", "choices": []}, None)
    assert seen["auth"] == f"Bearer {FAKE_KEY}" and seen["timeout"] == 30 and seen["method"] == "POST"
    assert seen["url"] == "https://openrouter.ai/api/v1/chat/completions" and seen["body"]["model"] == "m"


def test_transport_turns_http_errors_timeouts_and_network_errors_into_responses(monkeypatch):
    def raising(exc):
        def fake_urlopen(request, timeout):
            raise exc
        return fake_urlopen

    http = urllib.error.HTTPError("u", 429, "Too Many", {}, io.BytesIO(b'{"error": {"message": "slow down"}}'))
    cases = [(http, oc.Response(429, {"error": {"message": "slow down"}}, None)),
             (urllib.error.HTTPError("u", 502, "Bad", {}, io.BytesIO(b"<html>not json</html>")), oc.Response(502, None, None)),
             (TimeoutError("t"), oc.Response(0, None, "timeout")),
             (urllib.error.URLError(TimeoutError("t")), oc.Response(0, None, "timeout")),
             (urllib.error.URLError(ConnectionRefusedError()), oc.Response(0, None, "network: ConnectionRefusedError")),
             (ConnectionResetError(), oc.Response(0, None, "network: ConnectionResetError"))]
    for exc, expected in cases:
        monkeypatch.setattr(oc.urllib.request, "urlopen", raising(exc))
        assert oc.make_transport(FAKE_KEY)({"model": "m"}) == expected


def test_transport_error_text_never_holds_the_key(monkeypatch):
    def fake_urlopen(request, timeout):
        raise urllib.error.URLError(OSError("connect failed"))

    monkeypatch.setattr(oc.urllib.request, "urlopen", fake_urlopen)
    response = oc.make_transport(FAKE_KEY)({"model": "m"})
    assert FAKE_KEY not in repr(response)


# ---------------------------------------------------------------- one call, happy path

def test_first_model_answers_and_the_call_returns_its_outcome(tmp_path):
    fake = Fake(default=lambda p: ok("Deny.", "served/by-provider"))
    client, _ = make(tmp_path, fake)
    result = client.complete("prompt", 0, label="boundary-d1/sentence")
    assert result.outcome == "deny" and result.requested == MODELS[0] and result.returned == "served/by-provider"
    assert result.tries == 1 and result.models_tried == (MODELS[0],)
    (row,) = read_log(client)
    assert row["requested"] == MODELS[0] and row["returned"] == "served/by-provider" and row["status"] == 200
    assert row["outcome"] == "deny" and row["reason"] == "ok" and row["label"] == "boundary-d1/sentence"
    assert (row["prompt_tokens"], row["completion_tokens"], row["max_tokens"]) == (50, 2, 16)
    assert row["case_index"] == 0 and row["call"] == 1 and row["try"] == 1 and row["seconds"] >= 0


def test_the_payload_has_temperature_zero_max_tokens_16_and_only_the_prompt(tmp_path):
    fake = Fake()
    client, _ = make(tmp_path, fake)
    client.complete("the policy and one case", 3)
    assert fake.requests == [{"model": MODELS[3], "messages": [{"role": "user", "content": "the policy and one case"}],
                              "temperature": 0, "max_tokens": 16}]


def test_round_robin_by_case_index_so_the_three_wordings_of_a_case_share_a_model(tmp_path):
    fake = Fake()
    client, _ = make(tmp_path, fake)
    for index in (0, 1, 2, 6, 7, 7, 7):
        client.complete("p", index)
    assert fake.models_asked() == [MODELS[0], MODELS[1], MODELS[2], MODELS[0], MODELS[1], MODELS[1], MODELS[1]]


# ---------------------------------------------------------------- rotation

def test_a_429_moves_on_to_the_next_model_and_both_requests_are_logged(tmp_path):
    fake = Fake({MODELS[0]: [fail(429, "rate limited upstream")]}, default=lambda p: ok("partial", p["model"]))
    client, _ = make(tmp_path, fake)
    result = client.complete("p", 0)
    assert result.outcome == "partial" and result.requested == MODELS[1] and result.tries == 2
    first, second = read_log(client)
    assert (first["requested"], first["status"], first["reason"], first["outcome"]) == (MODELS[0], 429, "rate_limited", None)
    assert first["error"] == "rate limited upstream" and first["returned"] is None
    assert (second["requested"], second["status"], second["outcome"], second["try"]) == (MODELS[1], 200, "partial", 2)


@pytest.mark.parametrize("bad, reason", [
    (fail(500), "server_error"), (fail(503), "server_error"), (fail(404), "http_error"), (fail(400), "http_error"),
    (oc.Response(0, None, "timeout"), "timeout"), (oc.Response(0, None, "network: ConnectionResetError"), "network"),
    (oc.Response(200, {"error": {"message": "provider down"}}), "provider_error"),
    (oc.Response(200, "not an object"), "provider_error"), (oc.Response(200, {"choices": []}), "provider_error"),
    (ok("I cannot decide this."), "unparseable"), (ok("full or partial"), "unparseable"), (ok("denied"), "unparseable"),
])
def test_each_kind_of_failure_moves_on_to_the_next_model(tmp_path, bad, reason):
    fake = Fake({MODELS[0]: [bad]}, default=lambda p: ok("full", p["model"]))
    client, _ = make(tmp_path, fake)
    result = client.complete("p", 0)
    assert result.outcome == "full" and result.requested == MODELS[1]
    assert read_log(client)[0]["reason"] == reason and read_log(client)[0]["outcome"] is None


def test_a_call_tries_at_most_4_models_and_then_records_a_failure(tmp_path):
    fake = Fake(default=fail(429))
    client, _ = make(tmp_path, fake)
    result = client.complete("p", 0)
    assert result.outcome is None and result.requested is None and result.tries == 4
    assert fake.models_asked() == MODELS[:4] and result.models_tried == tuple(MODELS[:4])
    assert len(read_log(client)) == 4


def test_the_rotation_wraps_around_the_end_of_the_list(tmp_path):
    fake = Fake({MODELS[5]: [fail(500)]}, default=lambda p: ok("full", p["model"]))
    client, _ = make(tmp_path, fake)
    result = client.complete("p", 5)
    assert fake.models_asked() == [MODELS[5], MODELS[0]] and result.requested == MODELS[0]


def test_with_two_models_a_failing_call_tries_just_those_two(tmp_path):
    fake = Fake(default=fail(500))
    client, _ = make(tmp_path, fake, models=MODELS[:2])
    result = client.complete("p", 0)
    assert result.outcome is None and result.tries == 2


def test_prose_counts_as_invalid_for_that_model_and_not_as_a_failure_of_the_pool(tmp_path):
    fake = Fake({MODELS[0]: [ok("Based on the policy I would say the refund is full")]}, default=lambda p: ok("deny", p["model"]))
    client, _ = make(tmp_path, fake)
    # "full" is the only outcome word in that prose, so it is read as a valid answer by the shared parser
    assert client.complete("p", 0).outcome == "full"
    fake2 = Fake({MODELS[0]: [ok("Hmm, the customer seems unhappy.")]}, default=lambda p: ok("deny", p["model"]))
    client2, _ = make(sub(tmp_path, "x"), fake2)
    result = client2.complete("p", 0)
    assert result.outcome == "deny" and result.requested == MODELS[1]
    assert client2.streak[MODELS[0]] == 1 and client2.streak[MODELS[1]] == 0
    assert read_log(client2)[0]["reason"] == "unparseable"


# ---------------------------------------------------------------- benching

def test_a_model_that_fails_3_calls_in_a_row_is_benched_for_the_rest_of_the_run(tmp_path):
    fake = Fake({MODELS[0]: [fail(500)]}, default=lambda p: ok("full", p["model"]))
    client, _ = make(tmp_path, fake, models=MODELS[:3])
    for _ in range(3):
        client.complete("p", 0)
    assert client.benched == [MODELS[0]] and client.streak[MODELS[0]] == 3
    before = len(fake.requests)
    for index in range(6):
        client.complete("p", index)
    assert MODELS[0] not in fake.models_asked()[before:]
    assert len(fake.requests) - before == 6  # one request each: the two live models answer every time


def test_a_success_clears_the_streak_so_2_fails_a_success_and_2_fails_do_not_bench(tmp_path):
    answers = [fail(500), fail(500), ok("full"), fail(500), fail(500)]
    seen = {"n": 0}

    def script(payload):
        i = seen["n"]
        seen["n"] += 1
        return answers[i] if payload["model"] == MODELS[0] else ok("deny", payload["model"])

    client, _ = make(tmp_path, Fake({MODELS[0]: script}, default=lambda p: ok("deny", p["model"])), models=MODELS[:2])
    for _ in range(5):
        client.complete("p", 0)
    assert client.benched == [] and client.streak[MODELS[0]] == 2


def test_when_every_model_is_benched_the_next_call_stops_with_a_clear_error(tmp_path):
    fake = Fake(default=fail(500))
    client, _ = make(tmp_path, fake, models=MODELS[:2])
    for _ in range(3):
        client.complete("p", 0)
    assert sorted(client.benched) == sorted(MODELS[:2])
    sent = len(fake.requests)
    with pytest.raises(oc.AllModelsBenched, match="failed 3 calls in a row"):
        client.complete("p", 0)
    assert len(fake.requests) == sent


# ---------------------------------------------------------------- empty reply: reasoning models

def test_an_empty_reply_is_retried_once_on_the_same_model_with_256_tokens_and_the_last_word_is_read(tmp_path):
    thought = "Let me think. The refund window is 14 days, so a full refund is not owed; the answer is deny"
    fake = Fake({MODELS[0]: [ok(""), ok(thought + ".")]})
    client, _ = make(tmp_path, fake)
    result = client.complete("p", 0)
    assert result.outcome == "deny" and result.requested == MODELS[0] and result.tries == 2
    assert [p["max_tokens"] for p in fake.requests] == [16, 256] and fake.models_asked() == [MODELS[0], MODELS[0]]
    first, second = read_log(client)
    assert (first["max_tokens"], first["reason"], first["outcome"]) == (16, "empty", None)
    assert (second["max_tokens"], second["reason"], second["outcome"]) == (256, "ok", "deny")


def test_a_null_content_or_blank_reply_counts_as_empty(tmp_path):
    null_content = oc.Response(200, {"model": "r", "choices": [{"message": {"content": None, "reasoning": "thinking..."}}]})
    for n, first in enumerate((null_content, ok("   \n"))):
        fake = Fake({MODELS[0]: [first, ok("so: partial")]})
        client, _ = make(sub(tmp_path, f"d{n}"), fake)
        assert client.complete("p", 0).outcome == "partial"
        assert [p["max_tokens"] for p in fake.requests] == [16, 256]


def test_the_retry_reads_only_the_last_word_so_an_earlier_outcome_word_does_not_count(tmp_path):
    fake = Fake({MODELS[0]: [ok(""), ok("It is not full and not partial; so I say deny")]})
    client, _ = make(tmp_path, fake)
    assert client.complete("p", 0).outcome == "deny"
    fake2 = Fake({MODELS[0]: [ok(""), ok("the answer is deny but wait, maybe something else entirely")]})
    client2, _ = make(sub(tmp_path, "b"), fake2)
    result = client2.complete("p", 0)
    assert result.requested == MODELS[1]  # last word is "entirely": moved on


def test_an_empty_retry_moves_on_to_the_next_model_and_counts_as_one_failed_call(tmp_path):
    fake = Fake({MODELS[0]: [ok("")]}, default=lambda p: ok("full", p["model"]))
    client, _ = make(tmp_path, fake)
    result = client.complete("p", 0)
    assert result.requested == MODELS[1] and result.tries == 3
    assert [p["max_tokens"] for p in fake.requests] == [16, 256, 16]
    assert client.streak[MODELS[0]] == 1


def test_a_failed_first_request_is_not_retried_with_more_tokens(tmp_path):
    fake = Fake({MODELS[0]: [fail(500)]}, default=lambda p: ok("full", p["model"]))
    client, _ = make(tmp_path, fake)
    client.complete("p", 0)
    assert [p["max_tokens"] for p in fake.requests] == [16, 16]


# ---------------------------------------------------------------- the log never holds the key

def test_log_lines_contain_no_key_header_or_environment(tmp_path):
    def leaky(payload):  # a provider that echoes the key in its error text and its answer
        if payload["model"] == MODELS[0]:
            return oc.Response(429, {"error": {"message": f"bad Authorization: Bearer {FAKE_KEY} for {FAKE_KEY}"}})
        return oc.Response(200, {"model": "m", "choices": [{"message": {"content": "full"}}], "usage": {}})

    client, _ = make(tmp_path, Fake(default=leaky))
    for index in range(4):
        client.complete(f"prompt {index}", index, label=f"case-{index}")
    text = client.log_path.read_text()
    leaked = FAKE_KEY in text
    assert not leaked, "the key's value appears in the log"
    assert "Bearer [removed]" in text and "prompt 0" not in text  # the echoed key was cut out; the prompt is not logged
    for row in read_log(client):
        assert set(row) == {"ts", "label", "case_index", "call", "try", "requested", "returned", "status", "seconds", "max_tokens",
                            "prompt_tokens", "completion_tokens", "outcome", "reason", "error"}


def test_the_real_log_and_key_on_this_machine_do_not_overlap():
    """Reads the key from .env in this process and checks the committed log; skipped when either file is absent."""
    env, log = oc.ENV_PATH, oc.LOG_PATH
    if not env.is_file() or not log.is_file():
        pytest.skip("no .env or no openrouter_log.jsonl here")
    try:
        key = oc.load_key(env)
    except oc.UserError:
        pytest.skip("no key in .env")
    leaked = key in log.read_text(encoding="utf-8")
    assert not leaked, "the key's value appears in openrouter_log.jsonl"


# ---------------------------------------------------------------- auth, pacing, daily budget

def test_a_401_stops_the_call_naming_dotenv_and_sends_nothing_more(tmp_path):
    fake = Fake(default=fail(401, "No auth credentials found"))
    client, _ = make(tmp_path, fake)
    with pytest.raises(oc.AuthError, match=r"\.env"):
        client.complete("p", 0)
    assert len(fake.requests) == 1 and read_log(client)[0]["status"] == 401


def test_requests_are_at_least_3_5_seconds_apart_including_retries_and_moves(tmp_path):
    fake = Fake({MODELS[0]: [ok("")]}, default=lambda p: ok("full", p["model"]))
    client, clock = make(tmp_path, fake)
    stamps = []

    def stamped(payload):
        stamps.append(clock.t)
        return fake(payload)

    client.transport = stamped
    client.complete("p", 0)  # 3 requests: empty, retry, next model
    client.complete("p", 1)
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    assert len(stamps) == 4 and all(gap >= 3.5 - 1e-9 for gap in gaps), gaps
    assert len(clock.sleeps) == 3 and all(s <= 3.5 + 1e-9 for s in clock.sleeps)


def test_no_sleep_is_added_when_the_time_since_the_last_request_is_already_long_enough(tmp_path):
    client, clock = make(tmp_path, Fake())
    client.complete("p", 0)
    clock.t += 10
    client.complete("p", 1)
    assert clock.sleeps == []


def at(day):
    return lambda: datetime(2026, 11, day, 12, 0, tzinfo=timezone.utc)


def test_the_daily_limit_stops_the_call_before_anything_is_sent(tmp_path):
    fake = Fake()
    client, _ = make(tmp_path, fake, daily_limit=3, now=at(11))
    for index in range(3):
        client.complete("p", index)
    assert client.sent_today == 3
    with pytest.raises(oc.DailyLimitReached, match="limit is 3"):
        client.complete("p", 3)
    assert len(fake.requests) == 3 and len(read_log(client)) == 3


def test_the_limit_counts_every_request_including_retries_and_moves_and_never_overshoots(tmp_path):
    fake = Fake(default=fail(500))
    client, _ = make(tmp_path, fake, daily_limit=6, now=at(11))
    client.complete("p", 0)  # 4 requests
    with pytest.raises(oc.DailyLimitReached):
        client.complete("p", 1)  # stops after 2 more
    assert len(fake.requests) == 6 and client.sent_today == 6


def test_a_new_client_counts_todays_lines_in_the_log_and_ignores_other_days_and_damaged_lines(tmp_path):
    log = tmp_path / "log.jsonl"
    log.write_text('{"ts": "2026-11-10T23:59:59.000Z"}\n{"ts": "2026-11-11T00:00:00.000Z"}\n{"ts": "2026-11-11T09:00:00.000Z"}\n'
                   'not json\n{"ts": "2026-11-11T10:00:0')
    fake = Fake()
    client, _ = make(tmp_path, fake, daily_limit=3, now=at(11))
    assert client.sent_today == 2
    client.complete("p", 0)
    with pytest.raises(oc.DailyLimitReached):
        client.complete("p", 1)
    assert len(fake.requests) == 1
    client_next_day, _ = make(tmp_path, Fake(), daily_limit=3, now=at(12))
    assert client_next_day.sent_today == 0


def test_the_budget_resets_when_utc_midnight_passes_during_a_run(tmp_path):
    state = {"day": 11}
    fake = Fake()
    client, _ = make(tmp_path, fake, daily_limit=2, now=lambda: at(state["day"])())
    client.complete("p", 0)
    client.complete("p", 1)
    with pytest.raises(oc.DailyLimitReached):
        client.complete("p", 2)
    state["day"] = 12
    assert client.complete("p", 2).outcome == "full" and client.sent_today == 1


def test_a_429_that_names_the_daily_limit_stops_the_run_instead_of_burning_4_requests(tmp_path):
    fake = Fake(default=fail(429, "Rate limit exceeded: free-models-per-day. Add 10 credits to unlock 1000 free model requests per day"))
    client, _ = make(tmp_path, fake)
    with pytest.raises(oc.DailyLimitReached, match="daily limit"):
        client.complete("p", 0)
    assert len(fake.requests) == 1


# ---------------------------------------------------------------- bad input fails safely

@pytest.mark.parametrize("prompt, index", [("", 0), ("   ", 0), (None, 0), (5, 0), ("p", -1), ("p", 1.5), ("p", "0"), ("p", True), ("p", None)])
def test_bad_input_raises_a_value_error_and_sends_nothing(tmp_path, prompt, index):
    fake = Fake()
    client, _ = make(tmp_path, fake)
    with pytest.raises(ValueError):
        client.complete(prompt, index)
    assert fake.requests == []


def test_bad_construction_fails_with_a_clear_error(tmp_path):
    with pytest.raises(ValueError, match="no models"):
        make(tmp_path, Fake(), models=[])
    with pytest.raises(ValueError, match="daily_limit"):
        make(tmp_path, Fake(), daily_limit=0)


def test_last_word_outcome():
    assert oc.last_word_outcome("so the answer is Deny.") == "deny"
    assert oc.last_word_outcome("deny, then thinking more") is None
    assert oc.last_word_outcome("") is None and oc.last_word_outcome("12345 !!!") is None
    assert oc.last_word_outcome("**PARTIAL**") == "partial"
