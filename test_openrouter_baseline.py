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
    assert (row["prompt_tokens"], row["completion_tokens"], row["max_tokens"]) == (50, 2, 1024)
    assert row["case_index"] == 0 and row["call"] == 1 and row["try"] == 1 and row["seconds"] >= 0


def test_the_payload_has_temperature_zero_max_tokens_1024_and_only_the_prompt(tmp_path):
    fake = Fake()
    client, _ = make(tmp_path, fake)
    client.complete("the policy and one case", 3)
    assert fake.requests == [{"model": MODELS[3], "messages": [{"role": "user", "content": "the policy and one case"}],
                              "temperature": 0, "max_tokens": 1024}]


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

def test_an_empty_reply_is_retried_once_on_the_same_model_with_2048_tokens_and_the_last_word_is_read(tmp_path):
    thought = "Let me think. The refund window is 14 days, so a full refund is not owed; the answer is deny"
    fake = Fake({MODELS[0]: [ok(""), ok(thought + ".")]})
    client, _ = make(tmp_path, fake)
    result = client.complete("p", 0)
    assert result.outcome == "deny" and result.requested == MODELS[0] and result.tries == 2
    assert [p["max_tokens"] for p in fake.requests] == [1024, 2048] and fake.models_asked() == [MODELS[0], MODELS[0]]
    first, second = read_log(client)
    assert (first["max_tokens"], first["reason"], first["outcome"]) == (1024, "empty", None)
    assert (second["max_tokens"], second["reason"], second["outcome"]) == (2048, "ok", "deny")


def test_a_null_content_or_blank_reply_counts_as_empty(tmp_path):
    null_content = oc.Response(200, {"model": "r", "choices": [{"message": {"content": None, "reasoning": "thinking..."}}]})
    for n, first in enumerate((null_content, ok("   \n"))):
        fake = Fake({MODELS[0]: [first, ok("so: partial")]})
        client, _ = make(sub(tmp_path, f"d{n}"), fake)
        assert client.complete("p", 0).outcome == "partial"
        assert [p["max_tokens"] for p in fake.requests] == [1024, 2048]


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
    assert [p["max_tokens"] for p in fake.requests] == [1024, 2048, 1024]
    assert client.streak[MODELS[0]] == 1


def test_a_failed_first_request_is_not_retried_with_more_tokens(tmp_path):
    fake = Fake({MODELS[0]: [fail(500)]}, default=lambda p: ok("full", p["model"]))
    client, _ = make(tmp_path, fake)
    client.complete("p", 0)
    assert [p["max_tokens"] for p in fake.requests] == [1024, 1024]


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
                            "prompt_tokens", "completion_tokens", "outcome", "reason", "error", "reply"}


def test_the_log_keeps_a_short_reply_so_a_prose_answer_can_be_read(tmp_path):
    prose = "The customer asked 5 days before departure on a standard fare, so the answer under the policy is deny"
    client, _ = make(tmp_path, Fake({MODELS[0]: [ok(prose, MODELS[0])]}, default=fail(500)), models=MODELS[:1])
    client.complete("p", 0)
    row = read_log(client)[0]
    assert row["outcome"] == "deny"  # "deny" is the only one of the three words in the text
    assert row["reply"].endswith("the answer under the policy is deny")
    assert len(row["reply"]) <= oc.REPLY_CHARS and row["reply"].startswith("...")  # the tail is kept; a cut is marked


def test_a_short_reply_is_logged_whole_with_spaces_collapsed_and_a_missing_reply_is_null(tmp_path):
    fake = Fake({MODELS[0]: [ok("  Full\n refund ", MODELS[0])], MODELS[1]: [fail(500)]})
    client, _ = make(tmp_path, fake)
    client.complete("p", 0)
    client.complete("p", 1)
    rows = read_log(client)
    assert rows[0]["reply"] == "Full refund"
    assert rows[1]["reply"] is None and rows[1]["status"] == 500  # no answer text, so nothing to show


def test_the_key_is_removed_from_the_logged_reply(tmp_path):
    echo = ok(f"my key is {FAKE_KEY} deny", MODELS[0])
    client, _ = make(tmp_path, Fake({MODELS[0]: [echo]}))
    client.complete("p", 0)
    text = client.log_path.read_text()
    leaked = FAKE_KEY in text
    assert not leaked and "[removed]" in text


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


# ================================================================ the runner (task 1.2)
# openrouter_run.py with a fake transport and a fake model list: no network, no sleeping. The runner imports the client by its
# file name, so its exception classes are not the ones loaded above; these tests look at exit codes, files and text.

import io
import urllib.error as urlerr

run = load("or_run", "openrouter_run.py")
rb = run.rb

RUN_MODELS = ["a/one:free", "b/two:free", "c/three:free", "d/four:free", "e/five:free"]
LISTED = {"data": [model("openrouter/free"), *[model(m) for m in reversed(RUN_MODELS)], model("paid/x", "0.1", "0.1")]}
POLICY = rb.POLICY_PATH.read_text(encoding="utf-8")
RIGHT = {rb.build_prompt(POLICY, p.case, p.wording): rb.expected(p.case) for p in run.build_pairs()}


def right_answer(payload):
    """Answers every prompt the way the policy function does."""
    prompt = payload["messages"][0]["content"]
    return ok(RIGHT[prompt], payload["model"])


class Env:
    """One tmp folder holding the env file, the three outputs and the captured text of a run."""

    def __init__(self, tmp_path, with_key=True):
        self.dir = tmp_path
        self.env = tmp_path / ".env"
        if with_key:
            self.env.write_text(f"OTHER=1\nOPENROUTER_API_KEY={FAKE_KEY}\n")
        self.out, self.models, self.log = tmp_path / "out.jsonl", tmp_path / "models.json", tmp_path / "log.jsonl"
        self.keys_given, self.listed = [], 0
        self.stdout = io.StringIO()

    def argv(self, *extra):
        return ["--env", str(self.env), "--out", str(self.out), "--models-file", str(self.models), "--log", str(self.log), *extra]

    def go(self, fake, *extra, payload=LISTED, fetch=None):
        def count_fetch():
            self.listed += 1
            return payload

        def factory(key):
            self.keys_given.append(key)
            return fake

        code = run.main(self.argv(*extra), fetch=fetch or count_fetch, transport_factory=factory, sleep=lambda s: None, log=self.stdout)
        return code

    def rows(self):
        return [json.loads(x) for x in self.out.read_text().splitlines()] if self.out.is_file() else []

    def log_rows(self):
        return [json.loads(x) for x in self.log.read_text().splitlines()] if self.log.is_file() else []

    def everything(self, capsys_err=""):
        parts = [self.stdout.getvalue(), capsys_err]
        for path in (self.out, self.models, self.log):
            parts.append(path.read_text() if path.is_file() else "")
        return "\n".join(parts)


def test_the_pairs_are_the_16_boundary_cases_and_150_random_ones_in_3_wordings_from_runtime_baseline():
    pairs = run.build_pairs()
    assert len(pairs) == 498 and len({(p.case.id, p.wording) for p in pairs}) == 498
    cases = [p.case for p in pairs[::3]]
    assert cases == rb.build_cases()[:166]  # the same Case objects, same order: nothing was copied or redrawn
    assert [c.kind for c in cases] == ["boundary"] * 16 + ["random"] * 150
    assert [p.wording for p in pairs[:3]] == list(rb.WORDING_NAMES) and [p.index for p in pairs[:7]] == [0, 0, 0, 1, 1, 1, 2]


def test_routers_are_left_out_of_the_model_list_and_named_with_a_reason():
    use, dropped = run.choose_models(["a/x:free", "openrouter/free", "b/y:free", "openrouter/auto"])
    assert use == ["a/x:free", "b/y:free"]
    assert [d["id"] for d in dropped] == ["openrouter/free", "openrouter/auto"] and all("router" in d["reason"] for d in dropped)


def test_a_probe_of_10_pairs_writes_the_models_file_first_then_10_rows_and_10_log_lines(tmp_path, capsys):
    env = Env(tmp_path)
    fake = Fake(default=right_answer)
    assert env.go(fake, "--limit", "10", "--daily-limit", "50") == 0
    rows = env.rows()
    assert len(rows) == 10 and all(r["outcome"] == r["expected"] and not r["failed"] for r in rows)
    doc = json.loads(env.models.read_text())
    assert doc["models"] == RUN_MODELS and doc["count"] == 5 and len(doc["models"]) >= 3  # sorted, free, no router
    assert [d["id"] for d in doc["dropped"]] == ["openrouter/free"] and doc["earlier"] == []
    assert doc["date"] == datetime.now(timezone.utc).strftime("%Y-%m-%d")
    assert len(env.log_rows()) == 10 and env.keys_given == [FAKE_KEY]
    lines = [x for x in env.stdout.getvalue().splitlines() if x.startswith("[")]
    assert len(lines) == 10 and lines[0].startswith("[1/10] boundary-d1-std-customer sentence -> ")
    assert "openrouter/free" not in fake.models_asked()


def test_limit_counts_pairs_and_the_three_wordings_of_a_case_share_a_model_while_the_next_case_moves_on(tmp_path):
    env = Env(tmp_path)
    assert env.go(Fake(default=right_answer), "--limit", "4") == 0
    rows = env.rows()
    assert [(r["case_index"], r["wording"]) for r in rows] == [(0, "sentence"), (0, "short"), (0, "terse"), (1, "sentence")]
    assert [r["requested"] for r in rows] == RUN_MODELS[0:1] * 3 + RUN_MODELS[1:2]


def test_the_prompt_sent_is_exactly_the_prompt_the_local_baseline_builds(tmp_path):
    env = Env(tmp_path)
    fake = Fake(default=right_answer)
    env.go(fake, "--limit", "1")
    pair = run.build_pairs()[0]
    assert fake.requests[0]["messages"] == [{"role": "user", "content": rb.build_prompt(POLICY, pair.case, pair.wording)}]
    assert fake.requests[0]["temperature"] == 0 and fake.requests[0]["max_tokens"] == 1024


def test_resume_skips_the_pairs_already_in_the_output_and_sends_nothing_when_all_are_done(tmp_path):
    env = Env(tmp_path)
    first = Fake(default=right_answer)
    assert env.go(first, "--limit", "4") == 0
    second = Fake(default=right_answer)
    assert env.go(second, "--limit", "7") == 0
    assert len(second.requests) == 3 and len(env.rows()) == 7
    assert len({(r["case"], r["wording"]) for r in env.rows()}) == 7
    third, listed_before = Fake(default=right_answer), env.listed
    assert env.go(third, "--limit", "7") == 0
    assert third.requests == [] and env.listed == listed_before  # not even the model list was asked for
    assert "nothing to do" in env.stdout.getvalue()


def test_a_shorter_limit_after_a_longer_run_is_not_treated_as_damage(tmp_path):
    env = Env(tmp_path)
    env.go(Fake(default=right_answer), "--limit", "9")
    fake = Fake(default=right_answer)
    assert env.go(fake, "--limit", "3") == 0 and fake.requests == []


def test_a_torn_last_line_is_dropped_and_its_pair_is_done_again(tmp_path):
    env = Env(tmp_path)
    env.go(Fake(default=right_answer), "--limit", "3")
    env.out.write_text(env.out.read_text() + '{"case": "boundary-d1-std-customer", "wor')
    fake = Fake(default=right_answer)
    assert env.go(fake, "--limit", "4") == 0
    assert len(env.rows()) == 4 and "dropped a torn last line" in env.stdout.getvalue()


def test_missing_key_stops_naming_dotenv_and_sends_nothing_not_even_the_model_list(tmp_path, capsys):
    env = Env(tmp_path, with_key=False)
    fake = Fake(default=right_answer)
    assert env.go(fake, "--limit", "3") == 1
    err = capsys.readouterr().err
    assert ".env" in err and "OPENROUTER_API_KEY" in err
    assert fake.requests == [] and env.listed == 0 and env.keys_given == []
    assert not env.out.exists() and not env.models.exists() and not env.log.exists()


def test_a_key_the_provider_refuses_stops_the_run_after_one_request_naming_dotenv(tmp_path, capsys):
    env = Env(tmp_path)
    fake = Fake(default=fail(401, "No auth credentials found"))
    assert env.go(fake, "--limit", "5") == 1
    assert ".env" in capsys.readouterr().err and len(fake.requests) == 1 and env.rows() == []


def test_the_model_list_being_unreachable_stops_the_run_before_any_chat_request(tmp_path, capsys):
    env = Env(tmp_path)

    def down():
        raise urlerr.URLError("name resolution failed")

    fake = Fake(default=right_answer)
    assert env.go(fake, "--limit", "3", fetch=down) == 1
    err = capsys.readouterr().err
    assert "openrouter.ai/api/v1/models" in err and "URLError" in err
    assert fake.requests == [] and not env.models.exists() and env.rows() == []


def test_an_answer_with_no_free_text_model_stops_with_a_clear_message(tmp_path, capsys):
    env = Env(tmp_path)
    fake = Fake(default=right_answer)
    assert env.go(fake, "--limit", "3", payload={"data": [model("openrouter/free"), model("paid/x", "1", "1")]}) == 1
    assert "no free text model" in capsys.readouterr().err and fake.requests == []


def test_the_daily_limit_stops_the_run_with_exit_2_and_never_sends_more_than_the_limit(tmp_path):
    env = Env(tmp_path)
    fake = Fake(default=right_answer)
    assert env.go(fake, "--limit", "10", "--daily-limit", "4") == 2
    assert len(fake.requests) == 4 and len(env.rows()) == 4 and len(env.log_rows()) == 4
    assert "daily limit reached" in env.stdout.getvalue() and "4 of 10 pairs" in env.stdout.getvalue()
    again = Fake(default=right_answer)
    assert env.go(again, "--limit", "10", "--daily-limit", "4") == 2 and again.requests == []  # the log remembers today's count
    assert env.go(again, "--limit", "10", "--daily-limit", "6") == 2 and len(again.requests) == 2  # a raised limit sends 2 more
    assert len(env.log_rows()) == 6


def test_a_prose_reply_is_invalid_for_that_model_and_the_next_model_answers(tmp_path):
    env = Env(tmp_path)
    prose = ok("It depends on the fare and when the customer asked.", RUN_MODELS[0])
    fake = Fake({RUN_MODELS[0]: [prose]}, default=right_answer)
    assert env.go(fake, "--limit", "1") == 0
    row = env.rows()[0]
    assert row["failed"] is False and row["requested"] == RUN_MODELS[1] and row["models_tried"] == RUN_MODELS[:2] and row["tries"] == 2
    logged = env.log_rows()
    assert [(r["requested"], r["reason"], r["outcome"]) for r in logged] == [(RUN_MODELS[0], "unparseable", None), (RUN_MODELS[1], "ok", row["outcome"])]
    assert logged[0]["reply"] == "It depends on the fare and when the customer asked."  # the prose can be read in the log


def test_when_four_models_fail_the_pair_is_a_recorded_failure_and_the_run_goes_on(tmp_path):
    env = Env(tmp_path)
    fake = Fake(default=fail(500, "upstream down"))
    assert env.go(fake, "--limit", "2") == 0  # failures are results, not errors
    rows = env.rows()
    assert len(rows) == 2 and all(r["failed"] and r["outcome"] is None and r["tries"] == 4 and len(r["models_tried"]) == 4 for r in rows)
    assert "FAILED" in env.stdout.getvalue()


def test_the_pair_whose_call_benches_a_model_records_it(tmp_path):
    env = Env(tmp_path)
    fake = Fake(default=fail(500))  # case 0: three wordings, models 0 to 3 fail each time, so they are benched on the third
    env.go(fake, "--limit", "3")
    rows = env.rows()
    assert [r["benched"] for r in rows] == [[], [], RUN_MODELS[:4]]
    assert "benched a/one:free" in env.stdout.getvalue()


def test_when_every_model_is_benched_the_run_stops_with_exit_1_and_what_was_done_stays_in_the_file(tmp_path, capsys):
    env = Env(tmp_path)
    three = {"data": [model(m) for m in RUN_MODELS[:3]]}
    assert env.go(Fake(default=fail(500)), "--limit", "9", payload=three) == 1
    err = capsys.readouterr().err
    assert "failed 3 calls in a row" in err and "3 of 9 pairs are in" in err
    assert len(env.rows()) == 3 and all(r["failed"] for r in env.rows())


def test_the_models_file_keeps_the_list_it_replaces_and_does_not_repeat_an_unchanged_one(tmp_path):
    env = Env(tmp_path)
    env.go(Fake(default=right_answer), "--limit", "1")
    env.go(Fake(default=right_answer), "--limit", "2")
    assert json.loads(env.models.read_text())["earlier"] == []  # same list: nothing to keep
    changed = {"data": [model(m) for m in RUN_MODELS[:3]]}
    env.go(Fake(default=right_answer), "--limit", "3", payload=changed)
    doc = json.loads(env.models.read_text())
    assert doc["models"] == RUN_MODELS[:3] and len(doc["earlier"]) == 1 and doc["earlier"][0]["models"] == RUN_MODELS


def test_a_models_file_that_is_not_ours_stops_the_run_and_is_left_alone(tmp_path, capsys):
    env = Env(tmp_path)
    env.models.write_text("not json at all")
    fake = Fake(default=right_answer)
    assert env.go(fake, "--limit", "2") == 1
    assert "not a model list" in capsys.readouterr().err and env.models.read_text() == "not json at all" and fake.requests == []


def test_a_second_run_cannot_write_while_another_holds_the_output_file(tmp_path, capsys):
    import fcntl
    env = Env(tmp_path)
    with env.out.open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fake = Fake(default=right_answer)
        assert env.go(fake, "--limit", "2") == 1
    assert "another run holds" in capsys.readouterr().err and fake.requests == []


def test_a_damaged_output_line_stops_the_run_with_its_line_number(tmp_path, capsys):
    env = Env(tmp_path)
    env.out.write_text('{"case": "no-such-case", "wording": "short", "days": 1, "flex": false, "airline": false}\n')
    fake = Fake(default=right_answer)
    assert env.go(fake, "--limit", "2") == 1
    assert "line 1" in capsys.readouterr().err and fake.requests == []


@pytest.mark.parametrize("flag, value", [("--limit", "0"), ("--limit", "-3"), ("--daily-limit", "0")])
def test_bad_numbers_stop_the_run_before_anything_is_sent(tmp_path, capsys, flag, value):
    env = Env(tmp_path)
    fake = Fake(default=right_answer)
    assert env.go(fake, flag, value) == 1
    assert "whole number of 1 or more" in capsys.readouterr().err and fake.requests == [] and env.listed == 0


def test_a_full_run_leaves_no_key_in_any_file_or_in_the_text_it_printed(tmp_path, capsys):
    env = Env(tmp_path)
    leaky = Fake(default=lambda p: oc.Response(429, {"error": {"message": f"Authorization: Bearer {FAKE_KEY} refused"}}))
    env.go(leaky, "--limit", "5")
    env.go(Fake(default=right_answer), "--limit", "9")
    text = env.everything(capsys.readouterr().err)
    leaked = FAKE_KEY in text
    assert not leaked, "the key's value appears in an output, the log, the models file or the printed text"
    assert "Bearer [removed]" in text


# ================================================================ the analysis (task 2.1)
# openrouter_analyze.py reads the three files the runner wrote. The tests make those files with the real runner and a fake
# transport (498 pairs, no network), then check each figure against a count made here, row by row, in a second way.

import re

an = load("or_analyze", "openrouter_analyze.py")
RESULTS_MD = ROOT / "data" / "results" / "RESULTS_workflow_authoring.md"
PAIR_OF = {rb.build_prompt(POLICY, p.case, p.wording): p for p in run.build_pairs()}
TOKENS = {"a/one:free": (100, 5), "b/two:free": (110, 6), "c/three:free": (120, 7), "d/four:free": (130, 8), "e/five:free": (140, 9)}
WRONG_FOR_TERSE = {"full": "deny", "deny": "full", "partial": "full"}


def mixed(payload):
    """A pool whose five models misbehave in five different ways.

    one: an empty text first (a reasoning model out of tokens), the right word on the retry.
    two: always HTTP 429, so it is benched after 3 calls and never answers.
    three: right everywhere except the boundary cases, where it says `partial`.
    four: right, except in the terse wording, where it gives another outcome (so its three wordings disagree); and one 429 on
          the short wording of case 2 (by then b/two is benched, so case 2 starts on d/four), so that case is answered by two models.
    five: always prose, which is invalid for it, so the next model answers.
    """
    model_id = payload["model"]
    pair = PAIR_OF[payload["messages"][0]["content"]]
    want = rb.expected(pair.case)
    p, c = TOKENS[model_id]
    if model_id == "b/two:free" or (model_id == "d/four:free" and pair.index == 2 and pair.wording == "short"):
        return fail(429, "rate limited")
    if model_id == "e/five:free":
        return ok("I am not sure what the refund should be for this customer.", model_id, p, c)  # no outcome word: invalid
    if model_id == "a/one:free" and payload["max_tokens"] == oc.MAX_TOKENS:
        return ok("", model_id, p, c)
    word = want
    if model_id == "c/three:free" and pair.case.kind == "boundary":
        word = "partial" if want != "partial" else "deny"
    if model_id == "d/four:free" and pair.wording == "terse":
        word = WRONG_FOR_TERSE[want]
    return ok(word, model_id, p, c)


class Done:
    """The files of one finished run in a tmp folder, and the paths the analyzer needs."""

    def __init__(self, folder, transport):
        self.env = Env(folder)
        assert self.env.go(Fake(default=transport), "--daily-limit", "5000") == 0
        self.results, self.md = folder / "results.json", folder / "RESULTS.md"
        self.md.write_text(f"# t\n\ntext before\n\n{an.BEGIN}\n{an.END}\n\ntext after\n", encoding="utf-8")

    def argv(self, *extra):
        return ["--outputs", str(self.env.out), "--log", str(self.env.log), "--models-file", str(self.env.models),
                "--results-json", str(self.results), "--results-md", str(self.md), *extra]

    def analyze(self):
        return an.analyze(an.read_outputs(self.env.out), an.read_log(self.env.log), json.loads(self.env.models.read_text()))


@pytest.fixture(scope="module")
def mixed_run(tmp_path_factory):
    return Done(tmp_path_factory.mktemp("mixed"), mixed)


def by_model(results):
    return {m["id"]: m for m in results["models"]}


# ---- the Wilson interval

def test_wilson_interval_matches_the_closed_forms_and_known_values():
    lo, hi = an.wilson(63, 63)
    assert lo == pytest.approx(63 / (63 + 1.96 ** 2), abs=1e-12) and hi == 1.0  # k = n has a closed form
    assert an.wilson(0, 10)[0] == 0.0 and an.wilson(0, 10)[1] == pytest.approx(1.96 ** 2 / (10 + 1.96 ** 2), abs=1e-12)  # k = 0 likewise
    lo, hi = an.wilson(5, 10)
    assert (round(lo, 4), round(hi, 4)) == (0.2366, 0.7634)
    assert an.wilson(1, 1)[0] == pytest.approx(1 / (1 + 1.96 ** 2), abs=1e-12)


@pytest.mark.parametrize("k, n", [(0, 0), (1, 0), (5, 4), (-1, 4)])
def test_wilson_interval_refuses_a_count_that_is_not_k_of_n(k, n):
    with pytest.raises(ValueError):
        an.wilson(k, n)


# ---- the figures of a run whose models misbehave in known ways

def test_the_run_used_to_test_the_analysis_has_all_498_pairs_and_the_pool_misbehaves_as_designed(mixed_run):
    rows = mixed_run.env.rows()
    assert len(rows) == 498 and not any(r["failed"] for r in rows)
    assert {r["requested"] for r in rows} <= set(RUN_MODELS) - {"b/two:free", "e/five:free"}  # these two never answer


def test_pairs_are_counted_and_the_count_is_498(mixed_run):
    pairs = mixed_run.analyze()["pairs"]
    assert (pairs["expected"], pairs["complete"], pairs["answered"], pairs["recorded_failures"]) == (498, 498, 498, 0)
    assert (pairs["cases"], pairs["boundary"], pairs["random"]) == (166, 48, 450)


def test_per_model_n_correct_and_accuracy_match_a_count_made_row_by_row(mixed_run):
    models = by_model(mixed_run.analyze())
    for mid in RUN_MODELS:
        mine = [r for r in mixed_run.env.rows() if r["returned"] == mid]
        right = sum(r["outcome"] == rb.expected(rb.Case(r["case"], r["kind"], r["days"], r["flex"], r["airline"])) for r in mine)
        m = models[mid]
        assert (m["pairs_answered"], m["correct"]) == (len(mine), right), mid
        if mine:
            lo, hi = an.wilson(right, len(mine))
            assert m["accuracy"] == round(right / len(mine), 4) and (m["wilson_low"], m["wilson_high"]) == (round(lo, 4), round(hi, 4))
        else:
            assert m["accuracy"] is None and m["wilson_low"] is None and m["wilson_high"] is None


def test_a_model_wrong_on_the_boundary_cases_shows_it_in_its_boundary_accuracy_and_the_others_do_not(mixed_run):
    models = by_model(mixed_run.analyze())
    three = models["c/three:free"]
    assert three["boundary_n"] > 0 and three["boundary_correct"] == 0 and three["boundary_accuracy"] == 0.0
    assert three["correct"] == three["pairs_answered"] - three["boundary_n"]
    one, four = models["a/one:free"], models["d/four:free"]
    assert one["boundary_correct"] == one["boundary_n"] > 0
    assert four["boundary_n"] > 0 and four["boundary_correct"] == four["boundary_n"] * 2 // 3  # wrong in the terse wording only
    assert sum(m["boundary_n"] for m in models.values()) == 48


def test_agreement_across_the_three_wordings_drops_for_the_model_whose_terse_answer_differs(mixed_run):
    models = by_model(mixed_run.analyze())
    four, one = models["d/four:free"], models["a/one:free"]
    assert four["agreement_cases"] > 0 and four["agreement_agree"] == 0 and four["agreement_rate"] == 0.0
    assert one["agreement_agree"] == one["agreement_cases"] > 0 and one["agreement_rate"] == 1.0
    assert models["b/two:free"]["agreement_cases"] == 0 and models["b/two:free"]["agreement_rate"] is None


def test_the_pool_is_marked_as_a_pool_of_different_models_and_its_figures_add_up(mixed_run):
    res = mixed_run.analyze()
    pool, models = res["pool"], res["models"]
    assert pool["is_pool_of_different_models"] is True and pool["models_in_pool"] == 3
    assert pool["answered"] == sum(m["pairs_answered"] for m in models) == 498
    assert pool["correct"] == sum(m["correct"] for m in models) and pool["accuracy"] == round(pool["correct"] / 498, 4)
    assert pool["agreement_cases"] == sum(m["agreement_cases"] for m in models) + pool["cases_split_across_models"]
    by_case = {}
    for r in mixed_run.env.rows():
        by_case.setdefault(r["case"], []).append(r)
    split = [rs for rs in by_case.values() if len({r["returned"] for r in rs}) > 1]  # counted here from the rows, a second way
    assert pool["cases_split_across_models"] == len(split) >= 1 and pool["agreement_cases"] == 166  # every case had 3 answers
    assert pool["split_cases_agree"] == sum(len({r["outcome"] for r in rs}) == 1 for rs in split)
    assert pool["agreement_agree"] == sum(len({r["outcome"] for r in rs}) == 1 for rs in by_case.values())
    assert "pool" in pool["note"].lower() and "not one model" in pool["note"].lower()


def test_a_prose_reply_is_invalid_for_that_model_and_is_not_a_pool_failure(mixed_run):
    res = mixed_run.analyze()
    five = by_model(res)["e/five:free"]
    assert five["not_ok_by_reason"] == {"unparseable": five["requests"]} and five["pairs_answered"] == 0
    assert five["calls_asked"] == five["calls_failed"] == 3 and five["benched"] is True  # 3 failed calls, then the bench
    assert res["pool"]["failed"] == 0 and res["pairs"]["recorded_failures"] == 0


def test_requests_failures_rotations_and_benching_match_the_log_and_the_rows(mixed_run):
    res = mixed_run.analyze()
    models, pool = by_model(res), res["pool"]
    log = mixed_run.env.log_rows()
    for mid in RUN_MODELS:
        asked = [x for x in log if x["requested"] == mid]
        assert models[mid]["requests"] == len(asked), mid
        assert models[mid]["requests_not_ok"] == sum(x["reason"] != "ok" for x in asked), mid
    assert models["b/two:free"]["not_ok_by_reason"] == {"rate_limited": 3} and models["b/two:free"]["benched"] is True
    assert models["a/one:free"]["not_ok_by_reason"] == {"empty": models["a/one:free"]["pairs_answered"]}  # one empty text per call
    assert models["a/one:free"]["benched"] is False
    assert pool["requests"] == len(log) and pool["requests_not_ok"] == sum(x["reason"] != "ok" for x in log)
    assert pool["rotations"] == sum(len(r["models_tried"]) - 1 for r in mixed_run.env.rows()) > 0
    assert pool["benched_models"] == ["b/two:free", "e/five:free"] or pool["benched_models"] == ["e/five:free", "b/two:free"]
    assert pool["calls"] == 498 and pool["log_matches_outputs"] is True
    assert pool["returned_differs_from_requested"] == 0 and pool["requests_returned_another_model"] == 0  # the fake echoes the id asked


def test_an_answer_that_names_another_model_than_the_one_asked_is_counted_and_grouped_under_the_id_returned(tmp_path):
    def renamed(payload):
        resp = right_answer(payload)
        return oc.Response(200, {**resp.body, "model": "served/by-someone-else:free"})

    res = Done(tmp_path, renamed).analyze()
    models = by_model(res)
    assert models["served/by-someone-else:free"]["pairs_answered"] == 498 and models["served/by-someone-else:free"]["listed"] is False
    assert res["pool"]["returned_differs_from_requested"] == 498
    assert res["pool"]["requests_returned_another_model"] == res["pool"]["requests"] == 498  # every request succeeded at once
    assert all(m["pairs_answered"] == 0 for m in res["models"] if m["id"] != "served/by-someone-else:free")


def test_tokens_per_1000_decisions_divide_all_the_tokens_a_model_used_by_the_decisions_it_gave(mixed_run):
    res = mixed_run.analyze()
    models, pool = by_model(res), res["pool"]
    log = mixed_run.env.log_rows()
    for mid in ("a/one:free", "c/three:free", "d/four:free"):
        p, c = TOKENS[mid]
        mine = [x for x in log if x["requested"] == mid]
        with_usage = [x for x in mine if x["prompt_tokens"] is not None]  # a 429 reports no usage and costs no tokens
        assert models[mid]["requests_without_usage"] == len(mine) - len(with_usage)
        assert models[mid]["prompt_tokens"] == p * len(with_usage) and models[mid]["completion_tokens"] == c * len(with_usage)
        assert models[mid]["tokens_per_1000_decisions"] == round((p + c) * len(with_usage) / models[mid]["pairs_answered"] * 1000, 1)
    assert models["d/four:free"]["requests_without_usage"] == 1  # the one 429 on the short wording of case 2
    assert models["b/two:free"]["tokens_per_1000_decisions"] is None  # no decision, so no per-decision figure
    assert models["b/two:free"]["prompt_tokens"] == 0  # a 429 reports no usage
    total = sum(m["prompt_tokens"] + m["completion_tokens"] for m in models.values())
    assert pool["tokens_per_1000_decisions"] == round(total / 498 * 1000, 1)


def test_accepted_replies_are_counted_as_bare_words_and_a_word_inside_prose_is_not_bare(mixed_run):
    pool = mixed_run.analyze()["pool"]
    log = mixed_run.env.log_rows()
    assert pool["ok_requests"] == sum(x["reason"] == "ok" for x in log) and pool["ok_replies_bare_word"] == pool["ok_requests"]
    for reply, outcome, bare in [("full", "full", True), (" Deny.\n", "deny", True), ("`partial`", "partial", True),
                                 ("The answer is deny.", "deny", False), ("not full", "full", False), ("...ly full", "full", False),
                                 ("deny", "full", False), (None, "full", False), ("full", None, False), ("", "full", False)]:
        assert an.is_bare_word(reply, outcome) is bare, (reply, outcome)


def test_a_model_that_answers_inside_a_sentence_is_accepted_but_not_counted_as_a_bare_word(tmp_path):
    def wordy(payload):
        resp = right_answer(payload)
        word = resp.body["choices"][0]["message"]["content"]
        return ok(f"The outcome is {word}", payload["model"])

    pool = Done(tmp_path, wordy).analyze()["pool"]
    assert pool["ok_requests"] == 498 and pool["ok_replies_bare_word"] == 0 and pool["answered"] == 498


def test_every_model_in_the_list_gets_a_row_even_with_no_answer_and_the_list_is_in_the_results(mixed_run):
    res = mixed_run.analyze()
    assert [m["id"] for m in res["models"]] and set(by_model(res)) == set(RUN_MODELS)
    assert all(m["listed"] for m in res["models"]) and res["models_listed"] == 5 and res["models_answered"] == 3
    assert [d["id"] for d in res["models_left_out"]] == ["openrouter/free"]


# ---- recorded failures and a pair that no model could answer

def test_a_pair_no_model_could_answer_is_a_recorded_failure_counted_in_the_pool_not_in_any_model(tmp_path):
    def sometimes_nothing(payload):
        pair = PAIR_OF[payload["messages"][0]["content"]]
        return fail(500, "down") if pair.index == 7 else right_answer(payload)

    done = Done(tmp_path, sometimes_nothing)
    res = done.analyze()
    assert res["pairs"]["complete"] == 498 and res["pairs"]["recorded_failures"] == 3 and res["pairs"]["answered"] == 495
    pool = res["pool"]
    assert pool["failed"] == 3 and pool["answered"] == 495 and sum(m["pairs_answered"] for m in res["models"]) == 495
    assert pool["accuracy"] == 1.0 and pool["accuracy_failures_counted_wrong"] == round(495 / 498, 4)
    assert pool["cases_with_a_failed_wording"] == 1


# ---- the exit codes and what is written

def test_main_writes_the_results_json_and_fills_the_block_in_the_markdown_and_exits_0(mixed_run, capsys):
    assert an.main(mixed_run.argv()) == 0
    written = json.loads(mixed_run.results.read_text())
    assert written == json.loads(json.dumps(mixed_run.analyze()))  # the file holds exactly what analyze() returns
    text = mixed_run.md.read_text()
    assert text.startswith("# t\n\ntext before\n\n") and text.endswith("\n\ntext after\n")
    block = text.split(an.BEGIN)[1].split(an.END)[0]
    assert "e/five:free" in block and "498" in block
    # the figures in the block are the JSON's own text, so a grep for the JSON value finds them
    for mid, m in by_model(written).items():
        assert f"`{mid}`" in block
    pool = written["pool"]
    for value in (pool["correct"], pool["accuracy"], pool["rotations"], pool["requests"], pool["tokens_per_1000_decisions"]):
        assert re.search(rf"(?<![\w.]){re.escape(str(value))}(?![\w])", block), value
    assert "wrote" in capsys.readouterr().out


def test_running_the_analysis_twice_gives_the_same_files(mixed_run):
    assert an.main(mixed_run.argv()) == 0
    first = (mixed_run.results.read_bytes(), mixed_run.md.read_bytes())
    assert an.main(mixed_run.argv()) == 0
    assert (mixed_run.results.read_bytes(), mixed_run.md.read_bytes()) == first


def test_fewer_than_498_pairs_exits_2_and_writes_nothing(tmp_path, capsys):
    env = Env(tmp_path)
    assert env.go(Fake(default=right_answer), "--limit", "40", "--daily-limit", "5000") == 0
    results, md = tmp_path / "r.json", tmp_path / "r.md"
    md.write_text(f"{an.BEGIN}\n{an.END}\n")
    code = an.main(["--outputs", str(env.out), "--log", str(env.log), "--models-file", str(env.models),
                    "--results-json", str(results), "--results-md", str(md)])
    err = capsys.readouterr().err
    assert code == 2 and "40 of 498" in err and "openrouter_run.py" in err
    assert not results.exists() and md.read_text() == f"{an.BEGIN}\n{an.END}\n"


def test_an_empty_or_missing_output_file_exits_nonzero_with_a_clear_message(tmp_path, capsys):
    md = tmp_path / "r.md"
    md.write_text(f"{an.BEGIN}\n{an.END}\n")
    base = ["--log", str(tmp_path / "l.jsonl"), "--models-file", str(tmp_path / "m.json"),
            "--results-json", str(tmp_path / "r.json"), "--results-md", str(md)]
    assert an.main(["--outputs", str(tmp_path / "nope.jsonl"), *base]) == 1
    assert "nope.jsonl" in capsys.readouterr().err
    (tmp_path / "empty.jsonl").write_text("")
    assert an.main(["--outputs", str(tmp_path / "empty.jsonl"), *base]) in (1, 2)
    assert not (tmp_path / "r.json").exists()


def test_a_damaged_row_a_duplicate_pair_and_a_wrong_expected_value_stop_the_analysis_with_the_line_number(mixed_run, tmp_path, capsys):
    lines = mixed_run.env.out.read_text().splitlines()
    base = ["--log", str(mixed_run.env.log), "--models-file", str(mixed_run.env.models),
            "--results-json", str(tmp_path / "r.json"), "--results-md", str(mixed_run.md)]
    cases = {
        "not json": (lines[:4] + ["{broken"] + lines[5:], "line 5"),
        "duplicate": (lines + [lines[0]], "twice"),
        "wrong expected": (lines[:2] + [json.dumps({**json.loads(lines[2]), "expected": "deny" if json.loads(lines[2])["expected"] != "deny" else "full"})] + lines[3:], "line 3"),
        "failed flag disagrees": (lines[:1] + [json.dumps({**json.loads(lines[1]), "failed": True})] + lines[2:], "line 2"),
        "unknown outcome": (lines[:1] + [json.dumps({**json.loads(lines[1]), "outcome": "maybe"})] + lines[2:], "line 2"),
    }
    for name, (rows, needle) in cases.items():
        bad = tmp_path / "bad.jsonl"
        bad.write_text("\n".join(rows) + "\n")
        assert an.main(["--outputs", str(bad), *base]) == 1, name
        assert needle in capsys.readouterr().err, name
        assert not (tmp_path / "r.json").exists(), name


def test_a_markdown_file_without_the_markers_stops_before_anything_is_written(mixed_run, tmp_path, capsys):
    md = tmp_path / "plain.md"
    md.write_text("# no markers here\n")
    out = tmp_path / "r.json"
    argv = mixed_run.argv("--results-md", str(md), "--results-json", str(out))
    assert an.main(argv) == 1
    assert "BEGIN GENERATED" in capsys.readouterr().err and not out.exists() and md.read_text() == "# no markers here\n"


def test_bad_options_fail_with_a_message_and_exit_nonzero(capsys):
    with pytest.raises(SystemExit) as e:
        an.main(["--no-such-option"])
    assert e.value.code != 0


def test_the_analysis_never_reads_the_key_or_the_environment():
    src = (WA / "openrouter_analyze.py").read_text(encoding="utf-8")
    for forbidden in ("load_key", "os.environ", "getenv", "printenv", "pgrep", "Authorization", "urllib", "http.client"):
        assert forbidden not in src, forbidden


def test_a_key_in_the_input_never_reaches_the_results_or_the_markdown(tmp_path):
    def leaky(payload):
        resp = mixed(payload)
        if resp.status != 200:
            return oc.Response(resp.status, {"error": {"message": f"Authorization: Bearer {FAKE_KEY} refused"}})
        return resp

    done = Done(tmp_path, leaky)
    assert an.main(done.argv()) == 0
    assert FAKE_KEY not in done.results.read_text() and FAKE_KEY not in done.md.read_text()


# ---- the committed files on this machine

def result4_section(text):
    """From the `## Result 4` heading to the next `## ` heading."""
    start = text.index("## Result 4")
    nxt = text.find("\n## ", start + 1)
    return text[start: nxt if nxt >= 0 else len(text)]


def real_results():
    return json.loads((WA / "openrouter_results.json").read_text(encoding="utf-8"))


def test_the_committed_results_are_what_the_analysis_gives_for_the_committed_outputs():
    fresh = an.analyze(an.read_outputs(an.OUT_PATH), an.read_log(an.LOG_PATH), json.loads(an.MODELS_PATH.read_text()))
    assert json.loads(json.dumps(fresh)) == real_results(), "openrouter_results.json is stale: run openrouter_analyze.py"


def test_the_committed_results_cover_all_498_pairs_and_the_markdown_block_is_what_the_results_render_to():
    res = real_results()
    assert res["pairs"]["complete"] == 498 == res["pairs"]["expected"]
    text = RESULTS_MD.read_text(encoding="utf-8")
    assert an.BEGIN in text and an.END in text
    block = text[text.index(an.BEGIN): text.index(an.END) + len(an.END)]
    assert block == an.render_block(res), "the generated block in RESULTS_workflow_authoring.md is stale: run openrouter_analyze.py"


def test_five_numbers_of_the_results_appear_verbatim_in_the_appended_section():
    res = real_results()
    text = RESULTS_MD.read_text(encoding="utf-8")
    section = result4_section(text)
    pool = res["pool"]
    checked = [res["pairs"]["complete"], pool["correct"], pool["requests"], pool["rotations"], pool["tokens_per_1000_decisions"],
               max(m["pairs_answered"] for m in res["models"])]
    for value in checked:
        assert re.search(rf"(?<![\w.]){re.escape(str(value))}(?![\w])", section), f"{value!r} is not in the appended section"
    assert len(set(map(str, checked))) >= 5


def test_the_appended_section_states_the_limits_the_plan_names():
    text = " ".join(RESULTS_MD.read_text(encoding="utf-8").split())
    section = result4_section(text).lower()
    for phrase in ("free models change or disappear", "not one model", "per-model n is small", "may be logged by the providers",
                   "synthetic"):
        assert phrase in section, f"the section does not say '{phrase}'"


def test_the_results_and_the_markdown_hold_no_key_and_no_home_path():
    env = oc.ENV_PATH
    texts = [(WA / "openrouter_results.json").read_text(encoding="utf-8"), RESULTS_MD.read_text(encoding="utf-8")]
    assert all("/Users/" not in t for t in texts)
    if not env.is_file():
        pytest.skip("no .env here")
    try:
        key = oc.load_key(env)
    except oc.UserError:
        pytest.skip("no key in .env")
    leaked = any(key in t for t in texts)
    assert not leaked, "the key's value appears in the results or the markdown"


def test_the_numbers_table_rows_for_the_openrouter_results_equal_the_values_at_the_keys_they_name():
    res, text = real_results(), RESULTS_MD.read_text(encoding="utf-8")
    rows = re.findall(r"^\| ([\d.]+) \| `openrouter_results\.json`, `([\w.]+)` \| found \|$", text, re.MULTILINE)
    assert len(rows) >= 5, rows
    for shown, key in rows:
        value = res
        for part in key.split("."):
            value = value[part]
        assert str(value) == shown, f"{key} is {value!r} in the results but {shown} in the table"


def test_what_the_section_says_about_the_run_is_true_of_the_committed_results():
    res = real_results()
    pool, models = res["pool"], res["models"]
    # "each model that answered gave the policy function's outcome every time"
    assert pool["correct"] == pool["answered"] and all(m["correct"] == m["pairs_answered"] for m in models)
    # "no model gave different outcomes to the three wordings of a case"
    assert all(m["agreement_agree"] == m["agreement_cases"] for m in models)
    # "every accepted reply was the bare word, so the leniency decided no answer"
    assert pool["ok_replies_bare_word"] == pool["ok_requests"] > 0
    # "some listed models never gave an answer (the rows with n/a)"
    assert any(m["listed"] and m["pairs_answered"] == 0 for m in models)
    # "some requests were not OK, calls moved to another model, some models were benched"
    assert pool["requests_not_ok"] > 0 and pool["rotations"] > 0 and pool["benched_models"]
    # "answered between a handful and a few dozen pairs each"
    counts = [m["pairs_answered"] for m in models if m["pairs_answered"]]
    assert min(counts) <= 10 and max(counts) <= 100
    # "the cases are verified customers only": the 166 cases come from build_cases(), which draws verified states
    assert {r["case"] for r in an.read_outputs(an.OUT_PATH)} <= {c.id for c in rb.build_cases()}
