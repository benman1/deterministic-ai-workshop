"""Task 1.10 of docs/hf_release_plan.md: four small decoders as comparison rows beside the Qwen3.5 head.

Groups. (1) The pure rules of release/hf/decoder_comparison.py (swap parsing, stop rules). (2) Feature extraction
with a fake backbone: order, log lines, and every stop. (3) The saved-features file. (4) The rows. (5) `main` with
fake loaders on a temporary copy of the real sources and results.json: one row per model, a skipped model, reuse of
saved features, and every failure that must stop the run before a model loads. (6) The pre-registration came
before the first feature file. (7) The real run: every number in release/hf/qwen/results.json is recomputed from the
saved features. Groups 1 to 6 fail at import until the script exists; group 7 fails until it has run.
"""
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "release" / "hf"))
sys.path.insert(0, str(HERE / "release" / "hf" / "qwen"))
import decoder_comparison as dc  # noqa: E402
import fit_head as fh  # noqa: E402
import train_router as tr  # noqa: E402

QWEN = HERE / "release" / "hf" / "qwen"
SOURCES = HERE / "release" / "hf" / "sources"
PROTOCOL = QWEN / "PROTOCOL.md"
KEYS = ["qwen3_0.6b_base", "smollm2_360m", "granite_4.0_350m", "lfm2.5_350m_base"]


# ---- synthetic data and fakes -----------------------------------------------------------------

def real_rows():
    return tr.load_rows()


class FakeBackbone:
    """The interface of dc.Backbone: token_ids(text), embed_one(text) -> (last, n_tokens, last_token_id), n_parameters,
    special_token_ids.

    A fixed vector per route plus noise keyed on the text, so a head can learn it. `fault` maps a text to
    'nan', 'inf', 'special' or 'long' to trigger one stop rule."""

    def __init__(self, rows, dim=24, noise=0.3, fault=None, n_parameters=1234):
        rng = np.random.default_rng(11)
        self.centre = {r: rng.normal(size=dim) * 5 for r in tr.ROUTES}
        self.route_of = {r["text"]: r["label"] for r in rows}
        self.dim, self.noise, self.fault = dim, noise, fault or {}
        self.n_parameters, self.special_token_ids = n_parameters, {0, 1}
        self.calls = 0

    def token_ids(self, text):
        fault = self.fault.get(text)
        return [5] * (299 if fault == "long" else 19) + [1 if fault == "special" else 7]

    def embed_one(self, text):
        self.calls += 1
        seed = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
        v = self.centre[self.route_of[text]] + np.random.default_rng(seed).normal(scale=self.noise, size=self.dim)
        v = v.astype(np.float32)
        fault = self.fault.get(text)
        if fault == "nan":
            v[3] = np.nan
        elif fault == "inf":
            v[3] = np.inf
        ids = self.token_ids(text)
        return v, len(ids), ids[-1]


class FakeReference:
    def encode(self, texts, batch_size=16):
        return np.ones((len(texts), 4), dtype=np.float32)


SPEC = {"repo": "fake/model", "revision": "a" * 40, "hub_parameters": 1000, "architecture": "FakeForCausalLM",
        "stage": "base", "licence": "Apache-2.0 (fake)"}


def synthetic(dim=16, seed=1, noise=0.15):
    """8 routes; per route 4 train, 2 calibration and 2 test scenarios of 5 variants each (the 320-row shape of 1.9)."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(8, dim))
    rows, feats = [], []
    for ri, route in enumerate(tr.ROUTES):
        for si in range(8):
            split = "train" if si < 4 else "calibration" if si < 6 else "test"
            for v in range(5):
                rows.append({"label": route, "scenario": f"s{si:02d}", "variant": v + 1, "text": f"{route} {si} {v}",
                             "id": f"{route[:3]}-s{si:02d}-{v + 1}", "split": split})
                feats.append(centres[ri] + rng.normal(scale=noise, size=dim))
    return rows, np.array(feats, dtype=np.float32) * 10


SMALL = {"train": 160, "calibration": 80, "test": 80}
GOOD = lambda: {"free_percent": 70, "swap_used_mb": 1000.0, "swap_total_mb": 2000.0}  # noqa: E731
LAT = {"n": 100, "median_ms": 50.0, "p95_ms": 60.0, "batch_size": 1}
META = {"data": {"file": "release/hf/sources/meridian_triage.jsonl", "sha256": "d" * 64},
        "features_file": {"file": "release/hf/sources/decoder_features_x.npz", "sha256": "f" * 64},
        "machine": "test machine", "threads": 2, "versions": {"torch": "0"}, "date": "2026-12-10T00:00:00+00:00",
        "load": {"load_average_1m": 1.0, "free_percent": 70, "swap_used_mb": 1000.0}, "longest_message_tokens": 20}


# ---- pure rules -------------------------------------------------------------------------------

def test_parse_swap_reads_total_and_used_from_the_sysctl_line():
    line = "vm.swapusage: total = 9216.00M  used = 7725.50M  free = 1490.50M  (encrypted)"
    assert dc.parse_swap(line) == (9216.0, 7725.5)
    assert dc.parse_swap("total = 0.00M  used = 0.00M  free = 0.00M") == (0.0, 0.0)     # no swap file at all


def test_parse_swap_and_parse_level_return_none_for_text_they_cannot_read():
    assert dc.parse_swap("") is None and dc.parse_swap("vm.swapusage: unavailable") is None
    assert dc.parse_level("") is None and dc.parse_level("n/a") is None and dc.parse_level("1234") is None


def test_parse_level_reads_the_kernels_free_memory_percentage():
    assert dc.parse_level("79\n") == 79 and dc.parse_level("0") == 0 and dc.parse_level(" 100 ") == 100


def test_launch_problem_refuses_a_start_under_the_floor_and_names_the_numbers():
    assert dc.launch_problem({"free_percent": 24}) == "free memory is 24% at launch, under the floor of 25%; free memory first"
    assert dc.launch_problem({"free_percent": 25}) is None          # the floor itself is allowed
    assert dc.launch_problem({"free_percent": None}) is None        # unreadable (not macOS): no memory rule
    assert dc.launch_problem({}) is None


def test_a_high_share_of_swap_in_use_alone_does_not_refuse_a_launch():
    """The rule this replaces: 95% of the swap file in use with 79% of memory free stopped task 1.10's first attempt."""
    mem = {"free_percent": 79, "swap_used_mb": 9693.5, "swap_total_mb": 10240.0}
    assert dc.launch_problem(mem) is None
    assert _ok(memory=mem) is None


def _ok(**kw):
    base = dict(n_tokens=20, last=np.ones(4), last_token_id=7, special_ids={0, 1},
                memory={"free_percent": 60, "swap_used_mb": 1000.0})
    base.update(kw)
    return dc.stop_reason(**base)


def test_stop_reason_is_none_for_a_healthy_message():
    assert _ok() is None
    assert _ok(n_tokens=256) is None                                          # the limit itself is allowed
    assert _ok(memory={"free_percent": 25, "swap_used_mb": 1000.0}) is None   # exactly the floor is allowed
    assert _ok(memory=None) is None                                           # nothing readable: no memory rule
    assert _ok(memory={"free_percent": None, "swap_used_mb": None}) is None


@pytest.mark.parametrize("kw,word", [
    (dict(last=np.array([1.0, np.nan])), "NaN"),
    (dict(last=np.array([1.0, np.inf])), "infinite"),
    (dict(n_tokens=257), "257 tokens"),
    (dict(last_token_id=1), "special token"),
    (dict(memory={"free_percent": 24, "swap_used_mb": 1000.0}), "free memory is 24%"),
])
def test_stop_reason_names_each_rule(kw, word):
    assert word in _ok(**kw)


def test_swap_in_use_is_not_a_stop_rule_however_large_or_fast_it_grows():
    assert _ok(memory={"free_percent": 60, "swap_used_mb": 99999.0, "swap_total_mb": 100000.0}) is None


def test_throughput_rule_stops_a_chunk_slower_than_three_times_the_estimate():
    base = dict(n_tokens=5, last=np.ones(2), last_token_id=7, special_ids=set(), estimate_per_message=0.2)
    assert "more than 3 times the estimate of 0.200 s" in dc.stop_reason(**base, chunk_seconds_per_message=0.61)
    assert dc.stop_reason(**base, chunk_seconds_per_message=0.6) is None          # exactly three times is allowed
    assert dc.stop_reason(**base, chunk_seconds_per_message=None) is None         # not at a chunk boundary


def test_stop_reason_stops_when_the_first_fifty_took_more_than_twice_the_estimate():
    base = dict(n_tokens=5, last=np.ones(2), last_token_id=7, special_ids=set())
    assert dc.stop_reason(**base, elapsed_first50=10.1, estimate_first50=5.0) is not None
    assert dc.stop_reason(**base, elapsed_first50=10.0, estimate_first50=5.0) is None      # exactly twice is allowed


# ---- extract_all ------------------------------------------------------------------------------

def test_extract_all_returns_one_row_per_message_in_order_with_a_line_per_hundred():
    rows, _ = synthetic()
    bb, lines = FakeBackbone(rows), []
    ids, X, info = dc.extract_all(bb, rows, estimate_per_message=10.0, log=lines.append, read_memory=GOOD)
    assert ids == [r["id"] for r in rows] and X.shape == (320, 24) and X.dtype == np.float32
    assert len(lines) == 4 and lines[0].startswith("extracted") and "100/320" in lines[0] and "320/320" in lines[-1]
    assert "s per message" in lines[0] and "mean norm" in lines[0]
    assert info["longest_message_tokens"] == 20 and bb.calls == 320


@pytest.mark.parametrize("fault,word", [("nan", "NaN"), ("inf", "infinite"), ("special", "special token"),
                                        ("long", "300 tokens")])
def test_extract_all_stops_at_the_first_bad_message_and_names_its_id(fault, word):
    rows, _ = synthetic()
    bad = rows[7]
    bb = FakeBackbone(rows, fault={bad["text"]: fault})
    with pytest.raises(RuntimeError, match=rf"{re.escape(bad['id'])}.*{word}"):
        dc.extract_all(bb, rows, estimate_per_message=10.0, log=lambda s: None, read_memory=GOOD)
    assert bb.calls == 8                              # it did not go on after the bad message


def test_extract_all_stops_when_a_hundred_messages_run_slower_than_three_times_the_estimate():
    rows, _ = synthetic()
    calls = [0]

    def clock():                     # 1 ms per message for the first 150 calls, then 1 s per message
        calls[0] += 1
        clock.t += 0.001 if calls[0] <= 150 else 1.0
        return clock.t
    clock.t = 0.0
    with pytest.raises(RuntimeError, match=r"message 200\): the last messages averaged"):
        dc.extract_all(FakeBackbone(rows), rows, estimate_per_message=0.001, log=lambda s: None, read_memory=GOOD,
                       slow_factor=1e9, clock=clock)


def test_extract_all_does_not_stop_on_swap_growth_when_throughput_and_memory_are_fine():
    rows, _ = synthetic()
    grows = iter({"free_percent": 60, "swap_used_mb": 1000.0 + 500 * k} for k in range(1000))
    ids, X, _ = dc.extract_all(FakeBackbone(rows), rows, estimate_per_message=10.0, log=lambda s: None,
                               read_memory=lambda: next(grows))
    assert len(ids) == 320 and X.shape[0] == 320


def test_extract_all_stops_when_free_memory_falls_under_the_floor_in_the_middle_of_a_run():
    rows, _ = synthetic()
    readings = iter([{"free_percent": 60, "swap_used_mb": 1000.0}] * 3 + [{"free_percent": 12, "swap_used_mb": 1000.0}] * 500)
    with pytest.raises(RuntimeError, match=r"message 30\): free memory is 12%"):
        dc.extract_all(FakeBackbone(rows), rows, estimate_per_message=10.0, log=lambda s: None,
                       read_memory=lambda: next(readings), check_every=10)


def test_extract_all_stops_when_the_first_fifty_are_slower_than_twice_the_estimate():
    rows, _ = synthetic()
    with pytest.raises(RuntimeError, match="first 50"):
        dc.extract_all(FakeBackbone(rows), rows, estimate_per_message=1e-9, log=lambda s: None, read_memory=GOOD)


def test_extract_all_refuses_no_messages_and_a_bad_estimate():
    with pytest.raises(ValueError, match="no messages"):
        dc.extract_all(FakeBackbone([]), [], estimate_per_message=1.0, log=lambda s: None)
    rows, _ = synthetic()
    for bad in (0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="positive finite"):
            dc.extract_all(FakeBackbone(rows), rows, estimate_per_message=bad, log=lambda s: None)


# ---- features file ----------------------------------------------------------------------------

def test_features_round_trip_and_carry_the_revision_and_the_data_hash(tmp_path):
    rows, X = synthetic()
    p = tmp_path / "f.npz"
    dc.save_features(p, rows, X, "r" * 40, "h" * 64)
    z = np.load(p, allow_pickle=False)
    assert sorted(z.files) == ["data_sha256", "ids", "last", "revision"]
    np.testing.assert_array_equal(dc.load_features(p, rows, "r" * 40, "h" * 64), X)
    assert [q.name for q in tmp_path.iterdir()] == ["f.npz"]


def test_load_features_refuses_another_revision_other_data_and_a_changed_row_order(tmp_path):
    rows, X = synthetic()
    p = tmp_path / "f.npz"
    dc.save_features(p, rows, X, "r" * 40, "h" * 64)
    with pytest.raises(ValueError, match="revision.*--reextract"):
        dc.load_features(p, rows, "q" * 40, "h" * 64)
    with pytest.raises(ValueError, match="different data.*--reextract"):
        dc.load_features(p, rows, "r" * 40, "0" * 64)
    swapped = [rows[1], rows[0]] + rows[2:]
    with pytest.raises(ValueError, match=r"row 0 is for"):
        dc.load_features(p, swapped, "r" * 40, "h" * 64)
    with pytest.raises(ValueError, match="319"):
        dc.load_features(p, rows[:-1], "r" * 40, "h" * 64)


def test_save_features_refuses_a_row_count_mismatch_and_non_finite_values(tmp_path):
    rows, X = synthetic()
    with pytest.raises(ValueError, match="320 messages but 319"):
        dc.save_features(tmp_path / "a.npz", rows, X[:-1], "r", "h")
    X2 = X.copy()
    X2[5, 2] = np.inf
    with pytest.raises(ValueError, match="NaN or infinite"):
        dc.save_features(tmp_path / "b.npz", rows, X2, "r", "h")
    assert list(tmp_path.iterdir()) == []


# ---- the rows ---------------------------------------------------------------------------------

def test_build_row_uses_the_head_procedure_of_task_1_7_and_is_labelled_unpublished():
    rows, X = synthetic()
    row = dc.build_row("fake", SPEC, rows, X, LAT, LAT, META, FakeBackbone(rows).n_parameters, expected=SMALL)
    ref, _, _ = fh.run_split(rows, X, expected=SMALL)
    assert row["test"] == ref["test"] and row["head"] == ref["head"]
    assert row["head"]["fit_intercept"] is False and row["head"]["centred"] is False
    assert row["packaged"] is False and row["can_change_headline"] is False and row["published"] is False
    assert row["source_script"] == "release/hf/decoder_comparison.py" and (HERE / row["source_script"]).is_file()
    assert row["latency"] == LAT and row["reference_latency"]["median_ms"] == 50.0
    assert row["features"] == "last" and row["features_file"] == META["features_file"]


def test_build_row_carries_the_grouped_cross_validation_on_the_folds_of_task_1_3():
    rows, X = synthetic()
    row = dc.build_row("fake", SPEC, rows, X, LAT, LAT, META, 1234, expected=SMALL)
    cv = row["cv"]
    assert cv["n_folds"] == 5 and cv["pooled"]["n"] == 320 and sum(cv["per_fold_k"]) == cv["pooled"]["k"]
    assert cv["post_hoc"] is False and "pre-registered" in cv["note"]


def test_build_row_names_the_model_both_parameter_counts_and_how_the_features_were_made():
    rows, X = synthetic()
    row = dc.build_row("fake", SPEC, rows, X, LAT, LAT, META, 1234, expected=SMALL)
    mo = row["model"]
    assert mo["repo"] == "fake/model" and mo["revision"] == "a" * 40 and mo["licence"].startswith("Apache-2.0")
    assert mo["parameters_hub"] == 1000 and mo["parameters_loaded"] == 1234
    assert mo["dtype"] == "float32" and mo["max_length"] == 256 and mo["dimensions"] == X.shape[1]
    assert "last token" in mo["pooling"] and mo["stage"] == "base"
    assert "no instruction" in mo["input"].lower()


def test_build_row_refuses_features_that_do_not_match_the_rows():
    rows, X = synthetic()
    with pytest.raises(ValueError, match="320 messages"):
        dc.build_row("fake", SPEC, rows, X[:-1], LAT, LAT, META, 1, expected=SMALL)


def test_skipped_row_says_why_names_the_source_and_cannot_change_the_headline():
    row = dc.skipped_row("fake", SPEC, "ValueError: Tokenizer class TokenizersBackend does not exist", META)
    assert row["skipped"] is True and "TokenizersBackend" in row["reason"]
    assert row["packaged"] is False and row["can_change_headline"] is False and row["published"] is False
    assert row["source_script"] == "release/hf/decoder_comparison.py"
    assert row["model"]["repo"] == "fake/model" and row["model"]["parameters_hub"] == 1000
    assert "test" not in row and "latency" not in row


def test_every_model_spec_has_a_pinned_revision_a_licence_line_and_the_hub_parameter_count():
    assert list(dc.MODELS) == KEYS
    for key, s in dc.MODELS.items():
        assert re.fullmatch(r"[0-9a-f]{40}", s["revision"]), key
        assert s["hub_parameters"] > 0 and s["licence"] and s["architecture"] and s["stage"] in ("base", "instruct")
    assert dc.MODELS["granite_4.0_350m"]["stage"] == "instruct"
    assert "LFM Open License v1.0" in dc.MODELS["lfm2.5_350m_base"]["licence"]


# ---- main with fake loaders, on a temporary copy of the real files ---------------------------

def _work(tmp_path):
    work = tmp_path / "work"
    if not work.exists():
        shutil.copytree(SOURCES, work / "sources")
        res = json.loads((QWEN / "results.json").read_text())
        for key in KEYS:                      # start from the file fit_head.py wrote, whatever the real run has added
            res["comparison_rows"].pop(key, None)
        (work / "results.json").write_text(json.dumps(res, indent=2) + "\n")
        (work / "features").mkdir()
    return work


def _argv(work, *extra):
    return ["--rows", str(work / "sources" / "meridian_triage.jsonl"),
            "--manifest", str(work / "sources" / "MANIFEST.md"),
            "--results", str(work / "results.json"), "--features-dir", str(work / "features"), *extra]


def _loader(rows, fail=(), fault=None, calls=None):
    def load(spec_key, spec):
        if calls is not None:
            calls.append(spec_key)
        if spec_key in fail:
            raise dc.ModelLoadError("ValueError: Tokenizer class TokenizersBackend does not exist or is not currently imported.")
        return FakeBackbone(rows, fault=fault)
    return load


def _run(work, rows, *args, fail=(), fault=None, calls=None, memory=GOOD):
    return dc.main(_argv(work, *args), load_backbone=_loader(rows, fail, fault, calls),
                   make_reference=FakeReference, read_memory=memory, slow_factor=1e9,
                   throughput_factor=1e9)


def test_main_extracts_scores_times_and_writes_one_row_per_model_without_touching_other_keys(tmp_path, capsys):
    work, rows = _work(tmp_path), real_rows()
    before = json.loads((work / "results.json").read_text())
    assert _run(work, rows, "--models", "qwen3_0.6b_base,smollm2_360m") == 0
    after = json.loads((work / "results.json").read_text())
    assert {k: v for k, v in after.items() if k != "comparison_rows"} == {k: v for k, v in before.items() if k != "comparison_rows"}
    assert set(after["comparison_rows"]) == set(before["comparison_rows"]) | {"qwen3_0.6b_base", "smollm2_360m"}
    for key in ("qwen3_0.6b_base", "smollm2_360m"):
        row = after["comparison_rows"][key]
        f = work / "features" / f"decoder_features_{key}.npz"
        assert row["test"]["n"] == 200 and row["latency"]["n"] == 100 and row["reference_latency"]["n"] == 100
        assert row["features_file"]["sha256"] == hashlib.sha256(f.read_bytes()).hexdigest()
        assert row["model"]["parameters_loaded"] == 1234
    out = capsys.readouterr().out
    assert out.count("extracted") == 24 and out.count("latency") >= 40            # 12 per model; 10 per timing, 2 timings, 2 models
    assert "test " in out and "/200" in out


def test_main_records_a_model_that_does_not_load_as_a_skipped_row_and_goes_on(tmp_path, capsys):
    work, rows = _work(tmp_path), real_rows()
    assert _run(work, rows, "--models", "granite_4.0_350m,lfm2.5_350m_base", fail={"lfm2.5_350m_base"}) == 0
    got = json.loads((work / "results.json").read_text())["comparison_rows"]
    assert got["granite_4.0_350m"]["test"]["n"] == 200
    skipped = got["lfm2.5_350m_base"]
    assert skipped["skipped"] is True and "TokenizersBackend" in skipped["reason"]
    assert not (work / "features" / "decoder_features_lfm2.5_350m_base.npz").exists()
    assert "skipped lfm2.5_350m_base" in capsys.readouterr().out


def test_main_reuses_saved_features_so_the_second_run_extracts_nothing(tmp_path, capsys):
    work, rows = _work(tmp_path), real_rows()
    assert _run(work, rows, "--models", "smollm2_360m") == 0
    first = json.loads((work / "results.json").read_text())["comparison_rows"]["smollm2_360m"]
    capsys.readouterr()
    assert _run(work, rows, "--models", "smollm2_360m") == 0
    out = capsys.readouterr().out
    assert out.count("extracted") == 0 and "reusing" in out
    second = json.loads((work / "results.json").read_text())["comparison_rows"]["smollm2_360m"]
    assert second["test"] == first["test"] and second["head"] == first["head"] and second["cv"] == first["cv"]
    assert _run(work, rows, "--models", "smollm2_360m", "--reextract") == 0
    assert capsys.readouterr().out.count("extracted") == 12


def test_main_rerun_replaces_only_its_own_keys_and_keeps_the_rows_of_task_1_7(tmp_path):
    work, rows = _work(tmp_path), real_rows()
    assert _run(work, rows, "--models", "smollm2_360m") == 0
    first = (work / "results.json").read_bytes()
    assert _run(work, rows, "--models", "smollm2_360m") == 0
    got = json.loads((work / "results.json").read_text())
    assert got["comparison_rows"]["mean_pooled"] and got["comparison_rows"]["last_centred_intercept"]
    a, b = json.loads(first), got
    for d in (a, b):
        d["comparison_rows"]["smollm2_360m"].pop("date")
        d["comparison_rows"]["smollm2_360m"].pop("latency")
        d["comparison_rows"]["smollm2_360m"].pop("reference_latency")
        d["comparison_rows"]["smollm2_360m"].pop("load")
    assert a == b


def test_main_probe_times_ten_messages_and_writes_nothing(tmp_path, capsys):
    work, rows = _work(tmp_path), real_rows()
    keep = (work / "results.json").read_bytes()
    assert _run(work, rows, "--probe", "--models", "qwen3_0.6b_base,lfm2.5_350m_base", fail={"lfm2.5_350m_base"}) == 0
    out = capsys.readouterr().out
    assert "estimate" in out and "1200" in out and "would skip lfm2.5_350m_base" in out
    assert (work / "results.json").read_bytes() == keep and list((work / "features").iterdir()) == []


# ---- failures stop the run before any model is loaded ----------------------------------------

def _never(*a, **k):
    raise AssertionError("a model was loaded although the run should have stopped first")


def _stops(work, capsys, *extra, **kw):
    code = dc.main(_argv(work, *extra), load_backbone=_never, make_reference=_never,
                   read_memory=kw.get("memory", GOOD))
    return code, capsys.readouterr().err


def test_main_stops_on_an_unknown_model_key_and_lists_the_valid_ones(tmp_path, capsys):
    code, err = _stops(_work(tmp_path), capsys, "--models", "gpt5")
    assert code == 1 and "gpt5" in err and "qwen3_0.6b_base" in err


def test_main_stops_when_results_json_is_missing(tmp_path, capsys):
    work = _work(tmp_path)
    (work / "results.json").unlink()
    code, err = _stops(work, capsys)
    assert code == 1 and "results.json" in err and "fit_head.py" in err


def test_main_stops_on_tampered_data_and_leaves_results_untouched(tmp_path, capsys):
    work = _work(tmp_path)
    f = work / "sources" / "meridian_triage.jsonl"
    f.write_bytes(f.read_bytes() + b"\n")
    keep = (work / "results.json").read_bytes()
    code, err = _stops(work, capsys)
    assert code == 1 and "meridian_triage.jsonl" in err and "hash" in err
    assert (work / "results.json").read_bytes() == keep


def test_main_stops_when_results_json_was_written_for_other_data(tmp_path, capsys):
    work = _work(tmp_path)
    res = json.loads((work / "results.json").read_text())
    res["data"]["sha256"] = "0" * 64
    (work / "results.json").write_text(json.dumps(res))
    code, err = _stops(work, capsys)
    assert code == 1 and "different data" in err


def test_main_stops_at_launch_when_free_memory_is_under_the_floor(tmp_path, capsys):
    work = _work(tmp_path)
    keep = (work / "results.json").read_bytes()
    code, err = _stops(work, capsys, memory=lambda: {"free_percent": 12, "swap_used_mb": 100.0})
    assert code == 1 and "free memory is 12%" in err and "floor of 25%" in err
    assert (work / "results.json").read_bytes() == keep


def test_main_launches_when_most_of_the_swap_file_is_in_use_but_memory_is_free(tmp_path, capsys):
    work, rows = _work(tmp_path), real_rows()
    busy = lambda: {"free_percent": 79, "swap_used_mb": 9693.5, "swap_total_mb": 10240.0}  # noqa: E731
    assert _run(work, rows, "--models", "smollm2_360m", memory=busy) == 0
    assert "memory free 79%, swap in use 9694 MB" in capsys.readouterr().out


def test_main_stops_when_saved_features_are_for_another_revision(tmp_path, capsys):
    work, rows = _work(tmp_path), real_rows()
    assert _run(work, rows, "--models", "smollm2_360m") == 0
    f = work / "features" / "decoder_features_smollm2_360m.npz"
    z = dict(np.load(f, allow_pickle=False))
    z["revision"] = np.array("0" * 40)
    np.savez(f, **z)
    keep = (work / "results.json").read_bytes()
    code, err = _stops(work, capsys, "--models", "smollm2_360m")
    assert code == 1 and "revision" in err and "--reextract" in err
    assert (work / "results.json").read_bytes() == keep


def test_main_stops_when_a_model_returns_nan_keeps_earlier_rows_and_saves_no_features(tmp_path, capsys):
    work, rows = _work(tmp_path), real_rows()
    bad = next(r for r in rows if r["split"] == "calibration")
    code = _run(work, rows, "--models", "qwen3_0.6b_base,smollm2_360m", fault={bad["text"]: "nan"})
    assert code == 1
    assert "NaN" in capsys.readouterr().err
    got = json.loads((work / "results.json").read_text())["comparison_rows"]
    assert "qwen3_0.6b_base" not in got and "smollm2_360m" not in got     # the first model already stopped the run
    assert list((work / "features").iterdir()) == []


# ---- the pre-registration came before the first feature ---------------------------------------

def _git(*args):
    return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True).stdout.strip()


def test_protocol_has_the_dated_task_1_10_pre_registration_with_the_four_models_and_the_skip_rule():
    text = PROTOCOL.read_text()
    m = re.search(r"^### 10 December 2026: task 1\.10 pre-registration.*$", text, re.M)
    assert m, "no dated task 1.10 pre-registration under Outcome"
    section = text[m.start():]
    for key, s in dc.MODELS.items():
        assert s["repo"] in section and s["revision"] in section, key
    assert "does not load in transformers 4.57.6" in section and "No workaround is tried" in section
    assert "granite-4.0-350m-base" in section and "instruct" in section
    assert text.index("task 1.8, int8 features extracted") < m.start() and "## Outcome" in text[: m.start()]
    assert len(fh._PREDICTION.findall(text)) == 1, "the pre-registration must not add a prediction line"


def test_protocol_records_the_replaced_swap_rule_with_its_numbers_and_the_log_of_the_first_attempt():
    text = PROTOCOL.read_text()
    m = re.search(r"^### 10 December 2026: task 1\.10, the swap stop rule replaced.*$", text, re.M)
    assert m, "the replacement of the swap rule is not recorded under Outcome"
    section = text[m.start():]
    assert text.index("task 1.10 pre-registration") < m.start()
    assert f"under 25%" in section and "2,048 MB" in section and "message 20" in section and "95%" in section
    assert str(dc.MEMORY_FLOOR_PERCENT) == "25" and dc.THROUGHPUT_FACTOR == 3.0
    log = (QWEN / "decoder_comparison_attempt1.log").read_text()
    assert "stop at bag-s04-5 (message 20): swap in use is 95%" in log and log.rstrip().endswith("exit 1")


def test_protocol_records_the_second_replacement_with_its_numbers_and_the_log_of_the_second_attempt():
    text = PROTOCOL.read_text()
    m = re.search(r"^### 10 December 2026: task 1\.10, the swap-growth rule replaced by a throughput rule.*$", text, re.M)
    assert m, "the replacement of the swap-growth rule is not recorded under Outcome"
    section = text[m.start():]
    assert text.index("the swap stop rule replaced") < m.start()
    assert "message 460" in section and "2831 MB" in section and "3 times" in section and "64% or 65%" in section
    assert dc.THROUGHPUT_FACTOR == 3.0 and dc.MEMORY_FLOOR_PERCENT == 25
    log = (QWEN / "decoder_comparison_attempt2.log").read_text()
    assert "granite_4.0_350m: stop at" in log or "stop at pay-s02-5 (message 460): swap in use grew by 2831 MB" in log
    assert log.count("extracted 1200/1200") + log.count("extracted  1200/1200") >= 1 and log.rstrip().endswith("exit 1")


def test_in_this_repository_the_pre_registration_commit_precedes_every_decoder_feature_file():
    pre = _git("log", "-S", "task 1.10 pre-registration", "--reverse", "--format=%H", "--", "release/hf/qwen/PROTOCOL.md").splitlines()
    assert pre, "the pre-registration was never committed"
    added = _git("log", "--diff-filter=A", "--reverse", "--format=%H", "--", "release/hf/sources/decoder_features_*.npz").splitlines()
    for c in added:
        assert c != pre[0]
        assert subprocess.run(["git", "merge-base", "--is-ancestor", pre[0], c], cwd=HERE).returncode == 0


# ---- the real run: every number recomputed from the saved features ---------------------------

RESULTS = QWEN / "results.json"


def _results():
    return json.loads(RESULTS.read_text())


def _loaded_keys():
    rows = _results()["comparison_rows"]
    return [k for k in KEYS if k in rows and not rows[k].get("skipped")]


def test_real_results_have_a_row_or_a_skipped_row_with_a_reason_for_each_of_the_four_models():
    rows = _results()["comparison_rows"]
    for key in KEYS:
        assert key in rows, f"no row for {key}: run release/hf/decoder_comparison.py"
        row = rows[key]
        assert row["packaged"] is False and row["can_change_headline"] is False and row["published"] is False
        assert row["source_script"] == "release/hf/decoder_comparison.py"
        if row.get("skipped"):
            assert len(row["reason"]) > 20
        else:
            assert row["test"]["n"] == 200 and row["latency"]["n"] == 100 and row["model"]["parameters_loaded"] > 0


def test_real_rows_keep_the_two_rows_of_task_1_7_and_the_other_keys():
    res = _results()
    assert {"mean_pooled", "last_centred_intercept"} <= set(res["comparison_rows"])
    assert res["test"]["k"] == 181 and "baselines" in res and "quantization" in res


def test_real_row_models_match_the_pinned_specs():
    rows = _results()["comparison_rows"]
    for key in KEYS:
        mo, spec = rows[key]["model"], dc.MODELS[key]
        assert mo["repo"] == spec["repo"] and mo["revision"] == spec["revision"]
        assert mo["parameters_hub"] == spec["hub_parameters"] and mo["licence"] == spec["licence"]


def test_real_counts_and_intervals_are_recomputed_from_the_saved_features():
    rows, res = real_rows(), _results()
    for key in _loaded_keys():
        row = res["comparison_rows"][key]
        X = dc.load_features(SOURCES / f"decoder_features_{key}.npz", rows, dc.MODELS[key]["revision"],
                             res["data"]["sha256"])
        fresh, _, _ = fh.run_split(rows, X)
        assert row["test"] == fresh["test"] and row["head"] == fresh["head"], key
        assert row["model"]["dimensions"] == X.shape[1]
        assert row["cv"]["pooled"]["k"] == fh.cross_validate(rows, X)["pooled"]["k"], key


def test_real_features_files_are_in_the_manifest_with_their_size_and_hash():
    manifest = (SOURCES / "MANIFEST.md").read_text()
    for key in _loaded_keys():
        f = SOURCES / f"decoder_features_{key}.npz"
        sha = hashlib.sha256(f.read_bytes()).hexdigest()
        assert _results()["comparison_rows"][key]["features_file"]["sha256"] == sha
        assert f"`decoder_features_{key}.npz` | {f.stat().st_size} | `{sha}`" in manifest


def test_real_latency_is_one_message_per_call_for_each_model_and_its_bge_reference():
    for key in _loaded_keys():
        row = _results()["comparison_rows"][key]
        for lat in (row["latency"], row["reference_latency"]):
            assert lat["n"] == 100 and lat["batch_size"] == 1 and 0 < lat["median_ms"] <= lat["p95_ms"]
        assert row["threads"] >= 1 and "load_average_1m" in row["load"]


def test_real_lfm_licence_text_travels_with_the_row():
    f = SOURCES / "lfm2.5-350m-base_LICENSE.txt"
    assert f.read_text().lstrip().startswith("LFM Open License v1.0")
    assert "lfm2.5-350m-base_LICENSE.txt" in (SOURCES / "MANIFEST.md").read_text()
    assert "lfm2.5-350m-base_LICENSE.txt" in _results()["comparison_rows"]["lfm2.5_350m_base"]["model"]["licence_file"]
