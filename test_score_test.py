"""Tests for data/results/22_rules_loop/score_test.py: the single scoring run on the Meridian test split.

Every test here uses made-up rows, or the train and calibration splits. None reads a real test-split row,
and none runs the script's main() against the real data. The real run happens once, by hand, after
rules_final.py is committed (protocol.md step 7).
"""
import ast
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

import meridian as M

ROOT = Path(__file__).parent
LOOP_DIR = ROOT / "data" / "results" / "22_rules_loop"
SCORE_TEST = LOOP_DIR / "score_test.py"
MARK = "SECRETTESTTEXT"  # appears in every made-up test row; it must never reach a file or the terminal


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def st():
    return load_module(SCORE_TEST, "score_test_under_test")


# ---------- made-up data ----------

RULES = {"baggage_claim": ["bag"], "cancellation_request": ["cancel"], "refund_claim": ["refund"]}
KEEP = ["baggage_claim", "cancellation_request"]  # refund_claim is not kept


def make_row(split, route, i, text=None):
    text = text if text is not None else f"{MARK} {route} {i}"
    return {"id": f"{split}-{route}-{i}", "label": route, "text": text, "split": split, "scenario": i}


def synthetic_rows(per_route=4):
    """Rows per split. Texts carry the rule keyword for three routes, so the rules fire on them."""
    kw = {"baggage_claim": "bag", "cancellation_request": "cancel", "refund_claim": "refund"}
    rows = []
    for split in ("train", "calibration", "test"):
        for route in M.ROUTES:
            for i in range(per_route):
                rows.append(make_row(split, route, i, f"{MARK} {kw.get(route, 'other')} {route} {i}"))
    return rows


def synthetic_embeddings(rows, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for split in ("train", "calibration", "test"):
        labels = [M.ROUTE_ID[r["label"]] for r in rows if r["split"] == split]
        out[split] = np.eye(len(M.ROUTES))[labels] + 0.05 * rng.normal(size=(len(labels), len(M.ROUTES)))
    return out


def by_split(rows, split):
    return [r for r in rows if r["split"] == split]


# ---------- the exact tests and intervals ----------

def test_mcnemar_exact_matches_the_notebook_05_value(st):
    assert st.mcnemar_exact(8, 3) == pytest.approx(0.2265625)  # notebook 05: b 8, c 3


def test_mcnemar_is_one_when_there_are_no_discordant_pairs(st):
    assert st.mcnemar_exact(0, 0) == 1.0


def test_mcnemar_is_symmetric_and_exact_at_the_extremes(st):
    assert st.mcnemar_exact(3, 8) == st.mcnemar_exact(8, 3)
    assert st.mcnemar_exact(10, 0) == pytest.approx(2 * 0.5 ** 10)
    assert st.mcnemar_exact(5, 5) == pytest.approx(1.0)


def test_proportion_has_no_interval_for_zero_trials_instead_of_nan(st):
    got = st.proportion(0, 0)
    assert got == {"right": 0, "n": 0, "accuracy": None, "wilson": None}
    json.loads(json.dumps(got), parse_constant=lambda c: pytest.fail(f"non-JSON constant {c}"))


@pytest.mark.parametrize("k,n", [(0, 10), (10, 10), (3, 7), (183, 200)])
def test_proportion_wilson_stays_inside_zero_to_one(st, k, n):
    p = st.proportion(k, n)
    lo, hi = p["wilson"]
    assert 0.0 <= lo <= k / n <= hi <= 1.0
    assert (lo, hi) == pytest.approx(M.wilson(k, n))


# ---------- the metrics ----------

def run_metrics(st, rules=RULES, keep=KEEP, cascade=None, reason="not asked"):
    rows = synthetic_rows()
    emb = synthetic_embeddings(rows)
    return st.metrics(by_split(rows, "train"), by_split(rows, "test"), emb["train"], emb["test"],
                      rules, keep, cascade=cascade, cascade_reason=reason)


def test_happy_path_counts_answered_right_and_the_combined_total(st):
    m = run_metrics(st)
    # 4 test rows per route. A kept group fires alone on its own 4 rows each (bag, cancel): 8 answered, all right.
    # The refund group fires on 4 rows but is not kept, so the encoder answers them.
    assert m["n"] == 32
    assert m["rules_answered"] == {"right": 8, "n": 8, "accuracy": 1.0, "wilson": pytest.approx(list(M.wilson(8, 8)))}
    assert m["rules_then_encoder"]["right"] >= m["encoder_alone"]["right"] - 0
    assert m["mcnemar"]["b"] >= 0 and m["mcnemar"]["c"] == 0
    assert m["mcnemar"]["p"] == st.mcnemar_exact(m["mcnemar"]["b"], m["mcnemar"]["c"])
    assert m["test_messages_no_kept_group_fires"] == 32 - 8
    assert m["test_messages_no_group_fires"] == 32 - 12  # the refund group fires on 4 more


def test_a_wrong_rule_answer_is_counted_and_costs_the_combined_total(st):
    rows = synthetic_rows()
    test = by_split(rows, "test")
    # one message of a route with no rule says "bag": the kept baggage group answers it wrongly
    bad = make_row("test", "visa_entry_question", 99, f"{MARK} bag on my trip")
    emb = synthetic_embeddings(rows)
    ev = test + [bad]
    E_eval = np.vstack([emb["test"], np.eye(len(M.ROUTES))[[M.ROUTE_ID["visa_entry_question"]]]])
    m = st.metrics(by_split(rows, "train"), ev, emb["train"], E_eval, RULES, KEEP, cascade=None, cascade_reason="x")
    assert m["rules_answered"]["n"] == 9 and m["rules_answered"]["right"] == 8
    assert (m["mcnemar"]["b"], m["mcnemar"]["c"]) == (0, 1)  # the encoder is right there, the combination is not
    assert m["scenarios"]["wrong_rule_answers"] == 1 and m["scenarios"]["distinct_in_wrong_rule_answers"] == 1
    assert m["scenarios"]["discordant_messages"] == 1 and m["scenarios"]["distinct_in_discordant"] == 1


def test_a_right_rule_answer_where_the_encoder_is_wrong_counts_for_b_not_c(st):
    rows = synthetic_rows()
    emb = synthetic_embeddings(rows)
    # the rule says "bag" and the label is baggage_claim, but the embedding points at visa_entry_question
    good = make_row("test", "baggage_claim", 97, f"{MARK} bag lost")
    E_eval = np.vstack([emb["test"], np.eye(len(M.ROUTES))[[M.ROUTE_ID["visa_entry_question"]]]])
    m = st.metrics(by_split(rows, "train"), by_split(rows, "test") + [good], emb["train"], E_eval,
                   RULES, KEEP, cascade=None, cascade_reason="x")
    assert (m["mcnemar"]["b"], m["mcnemar"]["c"]) == (1, 0)
    assert m["mcnemar"]["p"] == 1.0
    assert m["rules_then_encoder"]["right"] == m["encoder_alone"]["right"] + 1


def test_two_kept_groups_firing_on_one_message_leave_it_to_the_encoder(st):
    rows = synthetic_rows()
    emb = synthetic_embeddings(rows)
    both = make_row("test", "baggage_claim", 98, f"{MARK} cancel the bag")
    E_eval = np.vstack([emb["test"], np.eye(len(M.ROUTES))[[M.ROUTE_ID["baggage_claim"]]]])
    m = st.metrics(by_split(rows, "train"), by_split(rows, "test") + [both], emb["train"], E_eval,
                   RULES, KEEP, cascade=None, cascade_reason="x")
    assert m["rules_answered"]["n"] == 8  # the double firing is not an answer
    assert m["test_messages_no_kept_group_fires"] == 32 - 8 + 0  # the double firing is not "no group fires" either
    assert m["per_route"]["baggage_claim"]["firings"] == 5 and m["per_route"]["cancellation_request"]["firings"] == 5


def test_with_no_kept_group_the_script_reports_zero_answered_and_the_encoder_without_dividing_by_zero(st):
    m = run_metrics(st, keep=[])
    assert m["rules_answered"] == {"right": 0, "n": 0, "accuracy": None, "wilson": None}
    assert m["rules_then_encoder"]["right"] == m["encoder_alone"]["right"]
    assert (m["mcnemar"]["b"], m["mcnemar"]["c"], m["mcnemar"]["p"]) == (0, 0, 1.0)
    assert m["test_messages_no_kept_group_fires"] == m["n"]
    json.loads(json.dumps(m), parse_constant=lambda c: pytest.fail(f"non-JSON constant {c}"))


def test_per_route_reports_kept_and_null_precision_for_a_group_that_never_fires(st):
    m = run_metrics(st, rules={**RULES, "visa_entry_question": ["zzzz"]}, keep=KEEP)
    assert m["per_route"]["visa_entry_question"] == {"kept": False, "firings": 0, "right": 0, "precision": None}
    assert m["per_route"]["baggage_claim"]["kept"] is True
    assert m["per_route"]["refund_claim"]["kept"] is False and m["per_route"]["refund_claim"]["precision"] == 1.0


def test_an_empty_evaluation_set_does_not_crash(st):
    rows = synthetic_rows()
    emb = synthetic_embeddings(rows)
    m = st.metrics(by_split(rows, "train"), [], emb["train"], emb["test"][:0], RULES, KEEP, cascade=None, cascade_reason="x")
    assert m["n"] == 0 and m["encoder_alone"]["wilson"] is None and m["mcnemar"]["p"] == 1.0


def test_metrics_hold_no_text_or_id(st):
    m = run_metrics(st)
    dumped = json.dumps(m)
    assert MARK not in dumped and "test-baggage_claim" not in dumped


# ---------- the cascade overlap ----------

def test_cascade_escalates_everything_at_q_one_and_nothing_at_q_zero(st):
    rows = synthetic_rows()
    emb = synthetic_embeddings(rows)
    y = [M.ROUTE_ID[r["label"]] for r in by_split(rows, "train")]
    assert st.cascade_escalated(emb["train"], y, emb["test"], T=0.28, q=1.0, C=1.0).all()
    assert not st.cascade_escalated(emb["train"], y, emb["test"], T=0.28, q=0.0, C=1.0).any()


def test_cascade_overlap_counts_rule_answered_messages_the_cascade_escalates(st):
    cfg = {"encoder": "bge-small", "T": 0.28, "q": 1.0, "alpha": 0.02, "C": 1.0, "expected_escalated": 32}
    m = run_metrics(st, cascade=cfg)
    assert m["cascade_overlap"]["escalated_total"] == 32
    assert m["cascade_overlap"]["rule_answered_and_escalated"] == 8  # every rule-answered message
    assert m["cascade_overlap_reason"] is None


def test_cascade_overlap_is_null_with_a_reason_when_the_threshold_cannot_be_recovered(st):
    m = run_metrics(st, cascade=None, reason="no results file")
    assert m["cascade_overlap"] is None and m["cascade_overlap_reason"] == "no results file"


def test_cascade_overlap_is_null_when_the_recovered_threshold_does_not_reproduce_notebook_05(st):
    cfg = {"encoder": "bge-small", "T": 0.28, "q": 1.0, "alpha": 0.02, "C": 1.0, "expected_escalated": 17}
    m = run_metrics(st, cascade=cfg)
    assert m["cascade_overlap"] is None
    assert "32" in m["cascade_overlap_reason"] and "17" in m["cascade_overlap_reason"]


def test_load_cascade_config_reads_the_notebook_values_without_loading_a_model(st):
    cfg, reason = st.load_cascade_config(ROOT / "data" / "results")
    assert reason is None
    assert cfg["encoder"] == "bge-small" and cfg["alpha"] == 0.02
    assert cfg["T"] == pytest.approx(0.28097647232467987) and cfg["q"] == pytest.approx(0.8490048142248252)
    assert cfg["C"] == 1.0 and cfg["expected_escalated"] == 17


def test_load_cascade_config_returns_a_reason_for_a_missing_file(st, tmp_path):
    cfg, reason = st.load_cascade_config(tmp_path)
    assert cfg is None and "03_calibration_and_conformal.json" in reason or "01_encoders_and_baseline.json" in reason


# ---------- the guards ----------

def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def make_repo(tmp_path, *, commit=True, kept=None):
    repo = (tmp_path / "repo").resolve()
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "config", "user.email", "t@example.com")
    git(repo, "config", "user.name", "t")
    (repo / "rules_final.py").write_text(f"RULES = {RULES!r}\nKEEP = {KEEP!r}\n")
    (repo / "round_3.json").write_text(json.dumps({"kept": KEEP if kept is None else kept}))
    rows = synthetic_rows()
    (repo / "data.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    if commit:
        git(repo, "add", "rules_final.py", "round_3.json", "data.jsonl")
        git(repo, "commit", "-q", "-m", "fixture")
    return repo, rows


def call_run(st, repo, rows, **kw):
    emb = synthetic_embeddings(rows)
    args = dict(rules_path=repo / "rules_final.py", results_path=repo / "results.json", round3_path=repo / "round_3.json",
                data_path=repo / "data.jsonl", repo_dir=repo, load_embeddings=lambda: emb,
                cascade_config=None, cascade_reason="fixture has no cascade files")
    args.update(kw)
    return st.run(**args)


def test_run_writes_every_protocol_metric_and_nothing_sensitive(st, tmp_path, capsys):
    repo, rows = make_repo(tmp_path)
    out = call_run(st, repo, rows)
    text = out.read_text()
    res = json.loads(text, parse_constant=lambda c: pytest.fail(f"non-JSON constant {c}"))
    for key in ("n", "rules_answered", "encoder_alone", "rules_then_encoder", "mcnemar",
                "test_messages_no_kept_group_fires", "test_messages_no_group_fires", "per_route",
                "cascade_overlap", "cascade_overlap_reason", "scenarios", "kept", "rules_file_sha256",
                "rules_file_commit", "splits_read", "encoder"):
        assert key in res, key
    assert res["splits_read"] == ["train", "test"]
    assert res["kept"] == KEEP
    shown = capsys.readouterr()
    for blob in (text, shown.out, shown.err):
        assert MARK not in blob and "test-baggage_claim" not in blob


def test_run_refuses_a_second_time_and_leaves_the_first_result_alone(st, tmp_path):
    repo, rows = make_repo(tmp_path)
    out = call_run(st, repo, rows)
    first = out.read_text()
    with pytest.raises(st.Refusal, match="results.json already exists"):
        call_run(st, repo, rows)
    assert out.read_text() == first


def test_run_never_overwrites_a_results_file_that_appears_after_the_guard(st, tmp_path, monkeypatch):
    repo, rows = make_repo(tmp_path)
    monkeypatch.setattr(st, "guard", lambda *a, **k: KEEP)  # simulate a second run that passed the guard first
    first = call_run(st, repo, rows)
    before = first.read_text()
    with pytest.raises(st.Refusal, match="already exists"):
        call_run(st, repo, rows)
    assert first.read_text() == before


def test_run_refuses_uncommitted_changes_to_the_rules_file(st, tmp_path):
    repo, rows = make_repo(tmp_path)
    (repo / "rules_final.py").write_text((repo / "rules_final.py").read_text() + "# edited\n")
    with pytest.raises(st.Refusal, match="uncommitted"):
        call_run(st, repo, rows)
    assert not (repo / "results.json").exists()


def test_run_refuses_staged_but_uncommitted_changes_to_the_rules_file(st, tmp_path):
    repo, rows = make_repo(tmp_path)
    (repo / "rules_final.py").write_text((repo / "rules_final.py").read_text() + "# edited\n")
    git(repo, "add", "rules_final.py")
    with pytest.raises(st.Refusal, match="uncommitted"):
        call_run(st, repo, rows)


def test_run_refuses_a_rules_file_that_was_never_committed(st, tmp_path):
    repo, rows = make_repo(tmp_path, commit=False)
    with pytest.raises(st.Refusal, match="not committed"):
        call_run(st, repo, rows)
    assert not (repo / "results.json").exists()


def test_run_refuses_outside_a_git_repository(st, tmp_path):
    plain = (tmp_path / "plain").resolve()
    plain.mkdir()
    (plain / "rules_final.py").write_text(f"RULES = {RULES!r}\nKEEP = {KEEP!r}\n")
    (plain / "round_3.json").write_text(json.dumps({"kept": KEEP}))
    with pytest.raises(st.Refusal, match="not committed"):
        call_run(st, plain, [], rules_path=plain / "rules_final.py", results_path=plain / "results.json",
                 round3_path=plain / "round_3.json", data_path=plain / "data.jsonl", repo_dir=plain)


def test_run_refuses_when_keep_differs_from_round_3(st, tmp_path):
    repo, rows = make_repo(tmp_path, kept=["baggage_claim"])
    with pytest.raises(st.Refusal, match="KEEP"):
        call_run(st, repo, rows)
    assert not (repo / "results.json").exists()


def test_run_refuses_a_missing_data_file_and_names_it(st, tmp_path):
    repo, rows = make_repo(tmp_path)
    with pytest.raises(st.Refusal, match="data.jsonl"):
        call_run(st, repo, rows, data_path=repo / "nope" / "data.jsonl")
    assert not (repo / "results.json").exists()


def test_run_refuses_embeddings_that_do_not_line_up_with_the_rows(st, tmp_path):
    repo, rows = make_repo(tmp_path)
    emb = synthetic_embeddings(rows)
    emb["test"] = emb["test"][:-1]
    with pytest.raises(st.Refusal, match="embeddings"):
        call_run(st, repo, rows, load_embeddings=lambda: emb)
    assert not (repo / "results.json").exists()


def test_the_default_embedding_loader_refuses_when_the_cache_is_missing_instead_of_loading_a_model(st, tmp_path, monkeypatch):
    monkeypatch.setattr(M, "CACHE", tmp_path)
    with pytest.raises(st.Refusal, match="bge-small.npz"):
        st.cached_bge_small()


def test_main_takes_no_arguments(st, capsys):
    assert st.main(["--split", "train"]) == 2
    assert "usage" in capsys.readouterr().err.lower()


def test_main_turns_a_refusal_into_a_clear_error_and_a_non_zero_exit(st, tmp_path, monkeypatch, capsys):
    repo, rows = make_repo(tmp_path)
    monkeypatch.setattr(st, "RULES_FILE", repo / "rules_final.py")
    monkeypatch.setattr(st, "RESULTS", repo / "results.json")
    (repo / "results.json").write_text("{}")
    monkeypatch.setattr(st, "ROUND_3", repo / "round_3.json")
    monkeypatch.setattr(st, "ROOT", repo)
    assert st.main([]) == 1
    assert "results.json already exists" in capsys.readouterr().err


# ---------- the real rules and the real encoder, on train and calibration only ----------

def test_on_the_calibration_split_the_answer_logic_agrees_with_round_3_json(st):
    loop = load_module(LOOP_DIR / "loop.py", "rules_loop_for_agreement")
    rows = loop.load_rows(("train", "calibration"))
    z = np.load(M.CACHE / "bge-small.npz")  # per-key lazy: the test array is never read
    rules = loop.load_rules(LOOP_DIR / "rules_final.py")
    keep = load_module(LOOP_DIR / "rules_final.py", "rules_final_for_keep").KEEP
    m = st.metrics(rows["train"], rows["calibration"], z["train"], z["calibration"], rules, keep,
                   cascade=None, cascade_reason="calibration check")
    r3 = json.loads((LOOP_DIR / "round_3.json").read_text())
    assert m["rules_answered"]["n"] == r3["with_kept"]["calibration"]["answered"]
    assert m["rules_answered"]["right"] == r3["with_kept"]["calibration"]["right"]
    for route, v in r3["splits"]["calibration"]["per_route"].items():
        assert (m["per_route"][route]["firings"], m["per_route"][route]["right"]) == (v["firings"], v["right"])
    assert m["rules_then_encoder"]["right"] <= m["n"]


# ---------- the directory stays light ----------

def test_score_test_imports_no_torch_or_transformers():
    banned = {"torch", "transformers"}
    seen = set()
    for node in ast.walk(ast.parse(SCORE_TEST.read_text())):
        if isinstance(node, ast.Import):
            seen |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            seen.add(node.module.split(".")[0])
    assert not seen & banned


def test_the_script_has_no_flag_that_picks_another_split_or_another_output_path():
    src = SCORE_TEST.read_text()
    assert "argparse" not in src and "--split" not in src and "--out" not in src
