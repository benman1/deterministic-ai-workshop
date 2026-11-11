"""Tests for policy_llm_hosted.py: hosted (OpenRouter) models answer the refund cases, task 3.2 of docs/policy_llm_plan.md.

Nothing here touches the network: a fake transport stands in for OpenRouter. The key is a made-up string. The rows go into the
same file as the Qwen rows, so two other scripts that read that file are tested here too: `policy_llm_run.py --resume` and
`policy_llm_projection.py` must not choke on a hosted row.
"""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

import policy_llm_hosted as ph
import policy_llm_projection as pp
import policy_llm_run as pr

oc = ph.oc
FAKE_KEY = "sk-or-v1-TESTKEY0123456789abcdef"
MODELS = ["a/one:free", "b/two:free", "c/three:free"]
TEMPLATE = "Rules.\n\n{case}\n\nAnswer with one word: full, partial or deny.\n"
DAY = datetime(2026, 11, 11, 12, 0, 0, tzinfo=timezone.utc)


class Log:
    def __init__(self):
        self.lines = []

    def write(self, text):
        self.lines.append(text)
        return len(text)

    def flush(self):
        pass

    @property
    def text(self):
        return "".join(self.lines)


def case_rows(n=4):
    """Even ids are full, odd ids are deny."""
    return [{"id": i, "days": 20 + i, "flex": False, "airline": False, "plain": "full" if i % 2 == 0 else "deny",
             "source": "generator", "case_text": f"Case sentence {i}."} for i in range(n)]


def ok(text, model="x", completion_tokens=3):
    body = {"model": model, "choices": [{"message": {"content": text}}],
            "usage": {"prompt_tokens": 90, "completion_tokens": completion_tokens}}
    return oc.Response(200, body)


def fail(status, message="boom"):
    return oc.Response(status, {"error": {"message": message, "code": status}})


class Fake:
    """Transport: model id -> a function (payload -> Response), a Response, or a list (the last repeats)."""

    def __init__(self, script=None, default=None):
        self.script, self.default, self.requests = script or {}, default, []

    def __call__(self, payload):
        self.requests.append(payload)
        model = payload["model"]
        answer = self.script.get(model, self.default)
        if callable(answer):
            return answer(payload)
        if isinstance(answer, list):
            seen = sum(1 for p in self.requests if p["model"] == model)
            answer = answer[min(seen, len(answer)) - 1]
            return answer(payload) if callable(answer) else answer
        return answer if answer is not None else fail(500, "no script")

    def count(self, model=None):
        return sum(1 for p in self.requests if model is None or p["model"] == model)


def right_answer(payload):
    """The right outcome for the case sentence in the prompt: even case number -> full, odd -> deny."""
    n = int(payload["messages"][0]["content"].split("Case sentence ")[1].split(".")[0])
    return ok("full" if n % 2 == 0 else "deny")


class Setup:
    def __init__(self, tmp_path, rows=None, models=MODELS):
        rows = case_rows() if rows is None else rows
        cases_b = "".join(json.dumps(r) + "\n" for r in rows).encode()
        self.cases, self.prompt, self.meta = tmp_path / "cases.jsonl", tmp_path / "prompt.txt", tmp_path / "cases.meta.json"
        self.cases.write_bytes(cases_b)
        self.prompt.write_bytes(TEMPLATE.encode())
        self.meta.write_text(json.dumps({"cases_sha256": hashlib.sha256(cases_b).hexdigest(),
                                         "prompt_sha256": hashlib.sha256(TEMPLATE.encode()).hexdigest()}))
        self.models = tmp_path / "models.json"
        self.models.write_text(json.dumps({"models": list(models)}))
        self.env = tmp_path / ".env"
        self.env.write_text(f"OPENROUTER_API_KEY={FAKE_KEY}\n")
        self.out = tmp_path / "results.jsonl"
        self.log = tmp_path / "hosted_log.jsonl"
        self.status = tmp_path / "status.json"
        self.earlier = tmp_path / "earlier_log.jsonl"
        self.tmp = tmp_path

    def argv(self, *extra, daily_limit=1000):
        return ["--cases", str(self.cases), "--prompt", str(self.prompt), "--meta", str(self.meta),
                "--models-file", str(self.models), "--env", str(self.env), "--out", str(self.out), "--log", str(self.log),
                "--status", str(self.status), "--earlier-log", str(self.earlier), "--daily-limit", str(daily_limit), *extra]

    def run(self, transport, *extra, daily_limit=1000, now=lambda: DAY):
        out = Log()
        code = ph.main(self.argv(*extra, daily_limit=daily_limit), transport_factory=lambda key: transport,
                       sleep=lambda s: None, now=now, log=out, min_interval=0)
        return code, out.text

    def rows(self):
        if not self.out.exists():
            return []
        return [json.loads(line) for line in self.out.read_text(encoding="utf-8").splitlines() if line.strip()]

    def requests_logged(self):
        return [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()] if self.log.exists() else []


@pytest.fixture
def s(tmp_path):
    return Setup(tmp_path)


# ---- the happy path ---------------------------------------------------------------------------

def test_every_model_answers_every_case_and_one_row_is_written_per_pair(s):
    code, out = s.run(Fake(default=right_answer))
    assert code == 0
    rows = s.rows()
    assert len(rows) == 12  # 3 models x 4 cases
    assert {(r["system"], r["case_id"]) for r in rows} == {(m, i) for m in MODELS for i in range(4)}
    assert all(r["correct"] for r in rows)


def test_a_row_has_the_fields_of_a_qwen_row_that_the_summary_needs_and_names_the_provider(s):
    s.run(Fake(default=right_answer), "--n", "1")
    row = s.rows()[0]
    for key in ("system", "model", "case_id", "reply", "parsed", "plain", "correct", "seconds", "prompt_sha256",
                "hit_token_limit"):
        assert key in row
    assert row["provider"] == "openrouter"
    assert row["system"] == "a/one:free"
    assert row["plain"] == "full" and row["parsed"] == "full" and row["reply"] == "full"
    assert row["prompt_sha256"] == pr.prompt_hash(pr.fill_prompt(TEMPLATE, "Case sentence 0."))
    assert row["completion_tokens"] == 3 and row["prompt_tokens"] == 90
    assert row["requests"] == 1 and row["max_tokens"] == oc.MAX_TOKENS


def test_the_prompt_sent_is_the_filled_prompt_in_one_user_turn_with_temperature_zero(s):
    fake = Fake(default=right_answer)
    s.run(fake, "--n", "1")
    payload = fake.requests[0]
    assert payload["messages"] == [{"role": "user", "content": pr.fill_prompt(TEMPLATE, "Case sentence 0.")}]
    assert payload["temperature"] == 0
    assert payload["max_tokens"] == oc.MAX_TOKENS


def test_work_goes_case_by_case_so_that_a_stop_leaves_every_model_on_the_same_cases(s):
    fake = Fake(default=right_answer)
    s.run(fake, "--n", "2")
    order = [(p["messages"][0]["content"].split("Case sentence ")[1][0], p["model"]) for p in fake.requests]
    assert order == [("0", m) for m in MODELS] + [("1", m) for m in MODELS]


def test_the_closing_report_gives_n_and_right_per_model(s):
    code, out = s.run(Fake(default=right_answer))
    assert "a/one:free: rows written 4" in out and "right 4 of 4" in out


# ---- how a reply is read ----------------------------------------------------------------------

def test_the_first_outcome_word_is_the_answer_not_the_only_one(s):
    """The plan's rule is the first of the words; the book's parser would refuse this reply (two different words)."""
    s.run(Fake(default=ok("Deny. It is not full.")), "--n", "1", "--model", "a/one:free")
    row = s.rows()[0]
    assert row["parsed"] == "deny" and row["plain"] == "full" and row["correct"] is False


def test_a_reply_with_no_outcome_word_is_a_row_with_parsed_null_and_counts_as_wrong(s):
    s.run(Fake(default=ok("I cannot decide.")), "--n", "1", "--model", "a/one:free")
    row = s.rows()[0]
    assert row["parsed"] is None and row["correct"] is False and row["reply"] == "I cannot decide."


def test_a_think_block_in_the_text_is_removed_before_reading(s):
    s.run(Fake(default=ok("<think>maybe deny</think>full")), "--n", "1", "--model", "a/one:free")
    row = s.rows()[0]
    assert row["parsed"] == "full" and row["reply"] == "full"


def test_an_empty_reply_is_asked_again_with_the_larger_budget_and_the_row_records_both_requests(s):
    fake = Fake({"a/one:free": [ok(""), ok("full")]})
    s.run(fake, "--n", "1", "--model", "a/one:free")
    assert [p["max_tokens"] for p in fake.requests] == [oc.MAX_TOKENS, oc.RETRY_MAX_TOKENS]
    row = s.rows()[0]
    assert row["parsed"] == "full" and row["requests"] == 2 and row["max_tokens"] == oc.RETRY_MAX_TOKENS


def test_a_reply_still_empty_after_the_retry_is_a_wrong_row_not_a_service_failure(s):
    fake = Fake({"a/one:free": ok("")})
    s.run(fake, "--n", "1", "--model", "a/one:free")
    row = s.rows()[0]
    assert row["reply"] == "" and row["parsed"] is None and row["correct"] is False
    assert row["requests"] == 2 and row["max_tokens"] == oc.RETRY_MAX_TOKENS


@pytest.mark.parametrize("used, expected", [(oc.MAX_TOKENS, True), (oc.MAX_TOKENS - 1, False), (5, False)])
def test_hit_token_limit_is_true_only_when_the_completion_used_the_whole_budget(s, used, expected):
    s.run(Fake({"a/one:free": ok("full", completion_tokens=used)}), "--n", "1", "--model", "a/one:free")
    assert s.rows()[0]["hit_token_limit"] is expected


# ---- service failures and benching ------------------------------------------------------------

def test_a_failed_request_writes_no_row_and_the_other_models_carry_on(s):
    fake = Fake({"a/one:free": fail(429, "rate limited upstream")}, default=right_answer)
    code, out = s.run(fake, "--n", "1")
    assert code == 0
    assert {r["system"] for r in s.rows()} == {"b/two:free", "c/three:free"}
    assert "FAILED" in out and "a/one:free" in out


def test_a_model_is_benched_after_three_failed_calls_in_a_row_and_is_not_asked_again(s):
    fake = Fake({"a/one:free": fail(429, "rate limited upstream")}, default=right_answer)
    code, out = s.run(fake)
    assert code == 0
    assert fake.count("a/one:free") == 3  # cases 0, 1, 2; benched before case 3
    assert fake.count("b/two:free") == 4
    status = json.loads(s.status.read_text())
    one = status["models"]["a/one:free"]
    assert one["state"] == "skipped" and one["n"] == 0
    assert "429" in one["reason"] and "3" in one["reason"]
    assert status["models"]["b/two:free"]["state"] == "ran" and status["models"]["b/two:free"]["n"] == 4


def test_a_success_clears_the_failure_streak(s):
    """fail, fail, answer, fail, fail, answer over six cases. Without the reset the second run of failures would bench the model."""
    s = Setup(s.tmp, rows=case_rows(6))
    fake = Fake({"a/one:free": [fail(500), fail(500), right_answer, fail(500), fail(500), right_answer]}, default=right_answer)
    s.run(fake)
    assert fake.count("a/one:free") == 6
    one = json.loads(s.status.read_text())["models"]["a/one:free"]
    assert one["state"] == "ran" and one["n"] == 2 and one["reason"] is None


def test_when_every_model_is_benched_the_run_stops_with_exit_1_and_says_so(s, capsys):
    code, out = s.run(Fake(default=fail(403, "not available in your region")))
    assert code == 1
    assert "every model failed 3 calls in a row" in capsys.readouterr().err
    assert s.rows() == []
    models = json.loads(s.status.read_text())["models"]
    assert all(v["state"] == "skipped" and "403" in v["reason"] for v in models.values())


def test_a_401_stops_the_run_at_once_naming_the_env_file(s, capsys):
    fake = Fake(default=fail(401, "no auth"))
    code, _ = s.run(fake)
    assert code == 1 and fake.count() == 1
    assert ".env" in capsys.readouterr().err


# ---- the daily limit ---------------------------------------------------------------------------

def test_the_daily_limit_stops_the_run_with_exit_2_and_keeps_the_rows_written(s):
    fake = Fake(default=right_answer)
    code, out = s.run(fake, daily_limit=5)
    assert code == 2 and fake.count() == 5
    assert len(s.rows()) == 5
    assert "daily limit" in out.lower()


def test_a_stop_by_the_limit_leaves_each_model_within_one_case_of_the_others(s):
    s.run(Fake(default=right_answer), daily_limit=7)  # 3 models: two whole cases and one request
    per_model = {m: sum(1 for r in s.rows() if r["system"] == m) for m in MODELS}
    assert max(per_model.values()) - min(per_model.values()) <= 1


def test_requests_in_the_earlier_openrouter_logs_count_against_the_same_day(s):
    lines = [json.dumps({"ts": "2026-11-11T05:00:00.000Z"})] * 4 + [json.dumps({"ts": "2026-11-10T23:59:59.000Z"})] * 50
    s.earlier.write_text("\n".join(lines) + "\n")
    fake = Fake(default=right_answer)
    code, _ = s.run(fake, daily_limit=6)  # 4 earlier requests today leave room for 2
    assert code == 2 and fake.count() == 2


def test_with_the_limit_already_used_nothing_is_sent(s):
    s.earlier.write_text(json.dumps({"ts": "2026-11-11T05:00:00.000Z"}) + "\n")
    fake = Fake(default=right_answer)
    code, _ = s.run(fake, daily_limit=1)
    assert code == 2 and fake.count() == 0 and s.rows() == []


def test_a_429_that_names_the_daily_limit_stops_the_run(s):
    fake = Fake(default=fail(429, "Rate limit exceeded: free-models-per-day"))
    code, out = s.run(fake)
    assert code == 2 and fake.count() == 1


# ---- resume ------------------------------------------------------------------------------------

def test_a_second_run_sends_nothing_and_leaves_the_file_unchanged(s):
    s.run(Fake(default=right_answer))
    before = s.out.read_bytes()
    fake = Fake(default=right_answer)
    code, out = s.run(fake)
    assert code == 0 and fake.count() == 0 and s.out.read_bytes() == before
    assert "nothing to do" in out


def test_a_run_after_a_stop_does_only_the_pairs_that_are_missing(s):
    s.run(Fake(default=right_answer), daily_limit=5)
    fake = Fake(default=right_answer)
    code, _ = s.run(fake)
    assert code == 0 and fake.count() == 7
    rows = s.rows()
    assert len(rows) == 12 and len({(r["system"], r["case_id"]) for r in rows}) == 12


def test_a_prompt_that_changed_after_rows_exist_is_refused_and_nothing_is_sent(s):
    s.run(Fake(default=right_answer), "--n", "1")
    bad = {**json.loads(s.out.read_text().splitlines()[0]), "prompt_sha256": "0" * 16}
    s.out.write_text(json.dumps(bad) + "\n")
    fake = Fake(default=right_answer)
    code, _ = s.run(fake)
    assert code == 1 and fake.count() == 0


def test_the_qwen_rows_already_in_the_file_are_kept_and_not_asked_for(s):
    qwen = {"system": "qwen3-0.6b", "model": "Qwen/Qwen3-0.6B", "case_id": 0, "reply": "full", "parsed": "full",
            "plain": "full", "correct": True, "new_tokens": 1, "hit_token_limit": False, "seconds": 1.0,
            "prompt_sha256": pr.prompt_hash(pr.fill_prompt(TEMPLATE, "Case sentence 0."))}
    s.out.write_text(json.dumps(qwen) + "\n")
    s.run(Fake(default=right_answer), "--n", "1")
    rows = s.rows()
    assert rows[0] == qwen and len(rows) == 4


# ---- ranges and options -----------------------------------------------------------------------

def test_start_and_end_select_the_cases(s):
    s.run(Fake(default=right_answer), "--start", "2", "--end", "4", "--model", "a/one:free")
    assert [r["case_id"] for r in s.rows()] == [2, 3]


def test_a_range_past_the_end_is_an_error_and_nothing_is_sent(s, capsys):
    fake = Fake(default=right_answer)
    code, _ = s.run(fake, "--start", "3", "--end", "9")
    assert code == 1 and fake.count() == 0 and s.rows() == []
    assert "cannot reach 9" in capsys.readouterr().err


def test_a_model_that_is_not_in_the_models_file_is_an_error(s, capsys):
    fake = Fake(default=right_answer)
    code, _ = s.run(fake, "--model", "z/none:free")
    assert code == 1 and fake.count() == 0
    assert "z/none:free" in capsys.readouterr().err


def test_end_and_n_together_are_refused(s, capsys):
    code, _ = s.run(Fake(default=right_answer), "--end", "2", "--n", "2")
    assert code == 1 and "not both" in capsys.readouterr().err


def test_the_default_daily_limit_is_the_cautious_fifty():
    args = ph.build_parser().parse_args([])
    assert args.daily_limit == 50


# ---- the key and the inputs -------------------------------------------------------------------

def test_a_missing_key_stops_naming_the_env_file_and_sends_nothing(s, capsys):
    s.env.write_text("OTHER=1\n")
    fake = Fake(default=right_answer)
    code, _ = s.run(fake)
    assert code == 1 and fake.count() == 0 and s.rows() == []
    assert ".env" in capsys.readouterr().err


def test_a_changed_prompt_file_stops_before_anything_is_sent(s, capsys):
    s.prompt.write_text(TEMPLATE.replace("one word", "two words"))
    fake = Fake(default=right_answer)
    code, _ = s.run(fake)
    assert code == 1 and fake.count() == 0
    assert "SHA-256" in capsys.readouterr().err


def test_a_missing_models_file_is_a_one_line_error(s, capsys):
    s.models.unlink()
    code, _ = s.run(Fake(default=right_answer))
    assert code == 1 and "models.json" in capsys.readouterr().err


def test_a_models_file_without_a_models_list_is_a_one_line_error(s, capsys):
    s.models.write_text(json.dumps({"models": []}))
    code, _ = s.run(Fake(default=right_answer))
    assert code == 1 and "models" in capsys.readouterr().err


def test_a_damaged_line_in_the_results_file_stops_the_run(s, capsys):
    s.out.write_text("not json\n")
    fake = Fake(default=right_answer)
    code, _ = s.run(fake)
    assert code == 1 and fake.count() == 0
    assert "line 1" in capsys.readouterr().err


def test_the_key_is_in_no_file_even_when_a_model_repeats_it(s):
    fake = Fake(default=ok(f"full {FAKE_KEY}"))
    s.run(fake, "--n", "1")
    for path in (s.out, s.log, s.status):
        assert FAKE_KEY not in path.read_text(encoding="utf-8")
    assert "[removed]" in s.out.read_text(encoding="utf-8")


def test_every_request_is_in_the_log_with_the_case_and_no_headers(s):
    s.run(Fake({"a/one:free": [ok(""), ok("full")]}, default=right_answer), "--n", "1")
    lines = s.requests_logged()
    assert len(lines) == 4  # the empty one, its retry, and two more models
    assert lines[0]["reason"] == "empty" and lines[1]["max_tokens"] == oc.RETRY_MAX_TOKENS
    assert all(l["label"].startswith("policy case 0") for l in lines)
    assert not any("Authorization" in json.dumps(l) for l in lines)


# ---- the status file --------------------------------------------------------------------------

def test_the_status_file_lists_every_model_with_n_right_and_state(s):
    s.run(Fake({"c/three:free": ok("deny")}, default=right_answer))
    status = json.loads(s.status.read_text())
    assert set(status["models"]) == set(MODELS)
    assert status["models"]["a/one:free"] == {"n": 4, "right": 4, "state": "ran", "reason": None}
    assert status["models"]["c/three:free"]["n"] == 4 and status["models"]["c/three:free"]["right"] == 2


def test_a_model_that_never_got_a_row_because_the_limit_came_first_is_not_reached(s):
    s.run(Fake(default=right_answer), daily_limit=1)
    models = json.loads(s.status.read_text())["models"]
    assert models["a/one:free"]["n"] == 1
    assert models["c/three:free"]["state"] == "not reached" and models["c/three:free"]["n"] == 0


def test_a_skip_reason_from_an_earlier_run_is_kept_until_the_model_answers(s):
    s.run(Fake({"a/one:free": fail(403, "not available in your region")}, default=right_answer))
    assert json.loads(s.status.read_text())["models"]["a/one:free"]["state"] == "skipped"
    s.run(Fake({"a/one:free": right_answer}, default=right_answer))
    assert json.loads(s.status.read_text())["models"]["a/one:free"]["state"] == "ran"


def test_a_model_benched_part_way_keeps_its_reason_through_a_run_that_sends_nothing(s):
    """Super-vl in the real run: answered some cases, was benched, then a run stopped by the limit rewrote its note to null."""
    s = Setup(s.tmp, rows=case_rows(6))
    # model a answers cases 0 and 1, then fails 3 calls in a row (cases 2, 3, 4) and is benched
    s.run(Fake({"a/one:free": [right_answer, right_answer, fail(503), fail(503), fail(503)]}, default=right_answer),
          "--end", "5", daily_limit=1000)
    first = json.loads(s.status.read_text())["models"]["a/one:free"]
    assert first["state"] == "ran" and first["n"] == 2 and "503" in first["reason"]
    s.earlier.write_text("\n".join([json.dumps({"ts": "2026-11-11T05:00:00.000Z"})] * 1000) + "\n")  # the day's budget is gone
    before = s.status.read_bytes()
    code, _ = s.run(Fake(default=right_answer), "--end", "5", daily_limit=1000)
    assert code == 2
    assert s.status.read_bytes() == before


def test_the_note_of_a_model_benched_part_way_is_cleared_when_it_answers_again(s):
    s = Setup(s.tmp, rows=case_rows(6))
    s.run(Fake({"a/one:free": [right_answer, right_answer, fail(503), fail(503), fail(503)]}, default=right_answer),
          "--end", "5")
    assert json.loads(s.status.read_text())["models"]["a/one:free"]["reason"]
    s.run(Fake(default=right_answer), "--end", "5")  # the failed pairs are asked again and answered
    one = json.loads(s.status.read_text())["models"]["a/one:free"]
    assert one["n"] == 5 and one["reason"] is None


# ---- the other scripts that read the file -----------------------------------------------------

def hosted_row(case_id, system="a/one:free"):
    return {"system": system, "provider": "openrouter", "model": system, "case_id": case_id, "reply": "full",
            "parsed": "full", "plain": "full", "correct": True, "completion_tokens": 3, "prompt_tokens": 90,
            "max_tokens": 1024, "requests": 1, "hit_token_limit": False, "seconds": 4.0, "prompt_sha256": "0" * 16}


def test_the_local_runner_reads_a_file_with_hosted_rows_without_error(tmp_path):
    f = tmp_path / "r.jsonl"
    f.write_text(json.dumps(hosted_row(0)) + "\n")
    assert pr.read_done(f) == {("a/one:free", 0): "0" * 16}


def test_the_local_runner_still_refuses_an_unknown_system_that_is_not_a_hosted_row(tmp_path):
    f = tmp_path / "r.jsonl"
    f.write_text(json.dumps({**hosted_row(0), "provider": "other", "system": "qwen3-8b"}) + "\n")
    with pytest.raises(pr.UserError, match="line 1 is not a result record of a known system"):
        pr.read_done(f)


def test_the_local_runner_refuses_a_hosted_row_without_a_prompt_hash(tmp_path):
    f = tmp_path / "r.jsonl"
    row = hosted_row(0)
    del row["prompt_sha256"]
    f.write_text(json.dumps(row) + "\n")
    with pytest.raises(pr.UserError, match="line 1"):
        pr.read_done(f)


def test_the_projection_ignores_hosted_rows_even_for_the_probe_cases(tmp_path):
    small, large = "qwen3-0.6b", "qwen3-1.7b"
    rows = []
    for i in range(20):
        for system in (small, large):
            rows.append({"system": system, "model": "m", "case_id": i, "reply": "full", "parsed": "full", "plain": "full",
                         "correct": True, "new_tokens": 1, "hit_token_limit": False, "seconds": 10.0,
                         "prompt_sha256": "0" * 16})
    rows += [hosted_row(i) for i in range(20)]
    f = tmp_path / "r.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    kept = pp.read_probe(f)
    assert len(kept) == 40 and all(r["system"] in (small, large) for r in kept)


def test_a_local_resume_after_hosted_rows_were_added_does_not_stop_on_them(tmp_path):
    """policy_llm_run.main with --resume must skip its own rows and not refuse the hosted ones."""
    import test_policy_llm_run as t
    cases, prompt, meta = t.make_files(tmp_path)
    out = tmp_path / "out.jsonl"
    digest = pr.prompt_hash(pr.fill_prompt(prompt.read_text(), "Case sentence 0."))
    out.write_text(json.dumps({**hosted_row(0), "prompt_sha256": digest}) + "\n")
    log = Log()
    code = pr.main(["--cases", str(cases), "--prompt", str(prompt), "--meta", str(meta), "--out", str(out), "--resume",
                    "--n", "1", "--system", "qwen3-0.6b"], loader=lambda a, name: t.fake_model(name), log=log)
    assert code == 0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["system"] for r in rows] == ["a/one:free", "qwen3-0.6b"]
