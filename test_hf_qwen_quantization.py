"""Task 1.8 of docs/hf_release_plan.md: what does int8 cost model A in accuracy and time?

Fails at import until release/hf/qwen/score_quantized.py exists and extract_features.py has its int8 mode.
The pre-registered rule and its order in git are tested in test_hf_qwen_quant_protocol.py. Groups here:
(2) the int8 building blocks of extract_features.py on a tiny torch model (no Qwen weights, no network); (3) the
scoring script on synthetic features; (4) the real run, which fails until `quantization` is in release/hf/qwen/results.json and
which recomputes every number from the files it came from.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
HF = HERE / "release" / "hf"
QWEN = HF / "qwen"
SOURCES = HF / "sources"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HF))
sys.path.insert(0, str(QWEN))

import extract_features as ef  # noqa: E402
import meridian as m  # noqa: E402
import plot_quantization as pq  # noqa: E402
import score_quantized as sq  # noqa: E402
import train_router as tr  # noqa: E402
import verify_sources  # noqa: E402

torch = pytest.importorskip("torch")

ROWS = SOURCES / "meridian_triage.jsonl"
MANIFEST = SOURCES / "MANIFEST.md"
FP32_FEATURES = SOURCES / "qwen_features.npz"
INT8_FEATURES = SOURCES / "qwen_features_int8.npz"
RESULTS = QWEN / "results.json"
RUN_JSON = QWEN / "quantize_run.json"
LOG = QWEN / "quantize.log"
HEAD = QWEN / "head.safetensors"
TEST_PREDICTIONS = QWEN / "test_predictions.json"



def _rows():
    return [json.loads(line) for line in ROWS.read_text().splitlines()]


# ---- 2. the int8 building blocks of extract_features.py -----------------------------------------

class Tiny(torch.nn.Module):
    """A backbone with Linear layers, and a sibling head that must stay float."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(3)
        self.body = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.ReLU(), torch.nn.Linear(32, 16))
        self.score = torch.nn.Linear(16, 8, bias=False)


def test_count_linear_counts_every_linear_layer():
    assert ef.count_linear(Tiny()) == 3
    assert ef.count_linear(torch.nn.ReLU()) == 0


def test_quantize_int8_replaces_every_linear_of_the_backbone_and_nothing_else():
    net = Tiny()
    x = torch.randn(5, 16)
    before = net.body(x).detach()
    info = ef.quantize_int8(net.body)
    assert info["linear_before"] == 2 and info["replaced"] == 2
    assert ef.count_linear(net.body) == 0, "an fp32 Linear is left in the backbone"
    assert type(net.score) is torch.nn.Linear, "the sibling head was quantized"
    after = net.body(x).detach()
    assert not torch.equal(before, after), "output is bit-identical, so nothing was quantized"
    assert torch.allclose(before, after, atol=0.1), "int8 output is far from fp32 on a tiny layer"
    assert info["engine"] == torch.backends.quantized.engine and info["seconds"] >= 0


def test_quantize_int8_fails_loudly_when_the_module_has_no_linear_layer():
    with pytest.raises(RuntimeError, match="no Linear layer"):
        ef.quantize_int8(torch.nn.Sequential(torch.nn.ReLU()))


def test_cosines_are_one_for_equal_rows_zero_for_orthogonal_rows():
    a = np.array([[1.0, 0.0], [0.0, 2.0]])
    assert ef.cosines(a, a).tolist() == pytest.approx([1.0, 1.0])
    assert ef.cosines(a, a[::-1]).tolist() == pytest.approx([0.0, 0.0])


def test_cosines_refuse_a_shape_mismatch_and_a_zero_row():
    with pytest.raises(ValueError, match="shape"):
        ef.cosines(np.ones((2, 3)), np.ones((3, 3)))
    with pytest.raises(ValueError, match="zero"):
        ef.cosines(np.zeros((1, 3)), np.ones((1, 3)))


def test_reference_check_passes_on_equal_features_and_names_the_difference_otherwise():
    last, mean = np.random.default_rng(0).normal(size=(4, 8)).astype(np.float32), np.ones((4, 8), np.float32)
    out = ef.check_fp32_reference(last, mean, last.copy(), mean.copy())
    assert out["max_abs_diff_last"] == 0.0 and out["max_abs_diff_mean"] == 0.0
    bad = last.copy()
    bad[2, 5] += 0.5
    with pytest.raises(RuntimeError, match=r"fp32 reference .* 0\.5"):
        ef.check_fp32_reference(last, mean, bad, mean.copy())


def test_resource_trace_keeps_the_extremes_of_what_it_read():
    reads = iter([dict(anon_mb=100.0, avail_mb=900.0, rss_mb=1.0), dict(anon_mb=300.0, avail_mb=500.0, rss_mb=1.0),
                  dict(anon_mb=200.0, avail_mb=700.0, rss_mb=1.0)])
    trace = ef.ResourceTrace(lambda: next(reads))
    for _ in range(3):
        trace()
    assert trace.max_anon_mb == 300.0 and trace.min_avail_mb == 500.0 and trace.reads == 3


def test_the_int8_output_never_defaults_to_the_fp32_feature_file():
    assert ef.default_out("int8").name == "qwen_features_int8.npz"
    assert ef.default_out("none") == ef.OUT_PATH and ef.default_out("int8") != ef.OUT_PATH


def test_main_refuses_int8_with_bfloat16(capsys):
    code = ef.main(["--mode", "probe", "--quantize", "int8", "--dtype", "bfloat16"])
    assert code == 1 and "float32" in capsys.readouterr().err


def test_main_refuses_to_write_int8_features_over_the_fp32_file(capsys):
    code = ef.main(["--mode", "full", "--quantize", "int8", "--estimate-per-message", "0.5", "--out", str(FP32_FEATURES)])
    assert code == 1 and "fp32" in capsys.readouterr().err


def test_main_int8_needs_the_saved_fp32_features_to_check_against(tmp_path, capsys):
    code = ef.main(["--mode", "probe", "--quantize", "int8", "--fp32-features", str(tmp_path / "nope.npz")])
    assert code == 1 and "nope.npz" in capsys.readouterr().err


class QTok:
    def __call__(self, text, return_tensors="pt", add_special_tokens=True, truncation=False):
        ids = [(sum(map(ord, w)) % 60) + 1 for w in text.split()] or [1]
        return {"input_ids": torch.tensor([ids])}


class QBackbone(torch.nn.Module):
    def __init__(self, dim=16):
        super().__init__()
        torch.manual_seed(2)
        self.emb = torch.nn.Embedding(64, dim)
        self.language_model = torch.nn.Sequential(torch.nn.Linear(dim, dim), torch.nn.Tanh(), torch.nn.Linear(dim, dim))

    def forward(self, input_ids=None, **kw):
        from types import SimpleNamespace

        return SimpleNamespace(last_hidden_state=self.language_model(torch.cumsum(self.emb(input_ids), dim=1)))


class QModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = QBackbone()


TEXTS = ["where is my bag", "i want a refund for the flight", "my card was charged twice", "please rebook me on the next one"]


def _saved(model):
    last, mean, _, _ = ef.time_extract(model, QTok(), TEXTS)
    return last, mean


def test_int8_setup_checks_the_reference_then_quantizes_then_times_the_same_messages(capsys):
    model = QModel().eval()
    saved_last, saved_mean = _saved(model)
    ref, info, q8, mem = ef.int8_setup(model, QTok(), TEXTS, saved_last, saved_mean)
    assert ref["max_abs_diff_last"] == 0.0 and ref["messages"] == 4 and ref["seconds_per_message"] > 0
    assert info["linear_before"] == 2 and info["replaced"] == 2
    assert ef.count_linear(model.model.language_model) == 0
    assert 0.9 < q8["median_cosine"] <= 1.0 and q8["seconds_per_message"] > 0 and q8["tokens_min"] >= 1
    assert set(mem) == {"anon_after_load_mb", "anon_after_quantize_mb", "malloc_trim_called", "anon_after_trim_mb"}
    assert isinstance(mem["malloc_trim_called"], bool) and mem["anon_after_trim_mb"] >= 0
    out = capsys.readouterr().out.splitlines()
    assert [k for k in ("fp32 reference (same process)", "quantization: int8 dynamic", "int8 reference:")
            if any(line.startswith(k) for line in out)] == ["fp32 reference (same process)", "quantization: int8 dynamic",
                                                              "int8 reference:"]
    assert [i for i, line in enumerate(out) if line.startswith("fp32 reference")][0] < \
        [i for i, line in enumerate(out) if line.startswith("quantization:")][0]


def test_int8_setup_stops_before_quantizing_when_the_float32_reference_does_not_match():
    model = QModel().eval()
    saved_last, saved_mean = _saved(model)
    saved_last[1, 3] += 0.5
    with pytest.raises(RuntimeError, match="fp32 reference"):
        ef.int8_setup(model, QTok(), TEXTS, saved_last, saved_mean)
    assert ef.count_linear(model.model.language_model) == 2, "the model was quantized although the reference failed"


def test_int8_setup_refuses_a_model_without_a_language_model_and_fewer_saved_rows_than_messages():
    class Plain(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Linear(2, 2)

    with pytest.raises(RuntimeError, match="language_model"):
        ef.int8_setup(Plain(), QTok(), TEXTS, np.zeros((4, 16)), np.zeros((4, 16)))
    model = QModel().eval()
    saved_last, saved_mean = _saved(model)
    with pytest.raises(ValueError, match="fewer"):
        ef.int8_setup(model, QTok(), TEXTS, saved_last[:2], saved_mean[:2])


def test_finish_memory_peak_is_the_largest_reading_including_the_one_after_quantizing():
    trace = ef.ResourceTrace(lambda: dict(anon_mb=2300.0, avail_mb=3300.0, rss_mb=1.0))
    trace()
    mem = {"anon_after_load_mb": 3700.0, "anon_after_quantize_mb": 3830.0, "malloc_trim_called": True,
           "anon_after_trim_mb": 2276.0}
    out = ef.finish_memory(mem, trace, {"anon_mb": 2360.0, "peak_mb": 5535.0})
    assert out["anon_peak_sampled_mb"] == 3830.0 and out["vm_hwm_mb"] == 5535.0 and out["anon_end_mb"] == 2360.0
    assert out["avail_min_mb"] == 3300.0 and out["anon_after_trim_mb"] == 2276.0
    assert mem == {"anon_after_load_mb": 3700.0, "anon_after_quantize_mb": 3830.0, "malloc_trim_called": True,
                   "anon_after_trim_mb": 2276.0}, "the input dict was changed"


# ---- 3. the scoring script on synthetic features -------------------------------------------------

def test_mcnemar_exact_p_matches_notebook_06_and_the_binomial_by_hand():
    assert sq.mcnemar_exact_p(0, 4) == pytest.approx(0.125)       # notebook 06: int8-only 0, fp32-only 4, p = 0.125
    assert sq.mcnemar_exact_p(4, 0) == pytest.approx(0.125)
    assert sq.mcnemar_exact_p(0, 0) == 1.0
    assert sq.mcnemar_exact_p(5, 5) == 1.0
    assert sq.mcnemar_exact_p(1, 9) == pytest.approx(2 * (1 + 10) / 1024)


def _clusters(n_clusters=10, size=5):
    return np.repeat(np.array([f"c{i}" for i in range(n_clusters)]), size)


def test_paired_difference_counts_the_discordant_pairs_and_the_signed_difference():
    cl = _clusters()
    fp = np.ones(50, bool)
    q = fp.copy()
    q[[0, 1, 7]] = False                 # int8 loses three messages the fp32 model had right
    q[20] = True
    fp[20] = False                       # and gains one
    d = sq.paired_difference(fp, q, cl, n_boot=500, seed=0)
    assert (d["k_fp32"], d["k_int8"], d["n"]) == (49, 47, 50)
    assert (d["fp32_only_right"], d["int8_only_right"]) == (3, 1)
    assert d["difference"] == pytest.approx(-2 / 50) and d["difference_points"] == pytest.approx(-4.0)
    lo, hi = d["cluster_ci"]
    assert lo <= d["difference"] <= hi
    assert d["mcnemar_exact_p"] == pytest.approx(sq.mcnemar_exact_p(3, 1))


def test_paired_difference_of_identical_predictions_is_exactly_zero_with_a_zero_width_interval():
    cl = _clusters()
    ok = np.arange(50) % 3 != 0
    d = sq.paired_difference(ok, ok.copy(), cl, n_boot=300, seed=0)
    assert d["difference"] == 0 and d["cluster_ci"] == [0.0, 0.0]
    assert d["mcnemar_exact_p"] == 1.0 and d["fp32_only_right"] == 0 and d["int8_only_right"] == 0


def test_paired_difference_refuses_mismatched_lengths():
    with pytest.raises(ValueError, match="length"):
        sq.paired_difference(np.ones(5, bool), np.ones(6, bool), np.array(list("aabbc")), n_boot=10, seed=0)


@pytest.mark.parametrize("k_q,low,expect_loss,expect_nb06,expect_plan,expect_publish", [
    (178, -0.0250, True, True, True, True),      # lost 3 of 200 = 1.5 points, interval low -2.5
    (177, -0.0200, False, True, True, False),    # lost 4 = 2.0 points exactly: "under 2 points" is false
    (181, 0.0000, True, True, True, True),       # no change
    (185, 0.0100, True, True, True, True),       # a gain
    (179, -0.0300, True, True, True, True),      # lower end exactly -3.0: notebook 06's bar is ">="
    (179, -0.0301, True, False, True, False),    # just under notebook 06's bar, still above the plan's -4.5
    (179, -0.0449, True, False, True, False),
    (179, -0.0450, True, False, False, False),   # exactly -4.5 is not "above -4.5"
    (179, -0.0600, True, False, False, False),
])
def test_gate_holds_at_each_boundary(k_q, low, expect_loss, expect_nb06, expect_plan, expect_publish):
    g = sq.gate_verdict(k_fp=181, k_q=k_q, n=200, ci_low=low)
    assert g["loss_under_2_points"] is expect_loss
    assert g["notebook06_floor_met"] is expect_nb06
    assert g["plan_floor_met"] is expect_plan
    assert g["publishable"] is expect_publish
    assert g["meets_plan_as_written"] is (expect_loss and expect_plan)


def test_gate_rounds_the_float_trap_so_exactly_three_points_is_not_decided_by_the_last_bit():
    g = sq.gate_verdict(k_fp=194, k_q=194, n=200, ci_low=0.97 - 1.0)    # -0.030000000000000027
    assert g["ci_low_points"] == -3.0 and g["notebook06_floor_met"] is True


def test_gate_names_every_failed_condition_in_one_sentence():
    g = sq.gate_verdict(k_fp=181, k_q=170, n=200, ci_low=-0.09)
    for word in ("loss", "-3.0", "-4.5"):
        assert word in g["sentence"], g["sentence"]
    ok = sq.gate_verdict(k_fp=181, k_q=181, n=200, ci_low=-0.01)
    assert "passes" in ok["sentence"]


def test_head_predictions_on_the_fp32_features_reproduce_the_stored_test_predictions():
    z = np.load(FP32_FEATURES, allow_pickle=False)
    coef, sigma, _ = sq.load_head(HEAD)
    split = np.array([r["split"] for r in _rows()])
    pred = sq.head_predictions(coef, sigma, z["last"][split == "test"])
    stored = [p["pred"] for p in json.loads(TEST_PREDICTIONS.read_text())]
    assert [m.ROUTES[i] for i in pred] == stored


def test_load_head_refuses_a_file_without_the_three_arrays(tmp_path):
    from safetensors.numpy import save_file

    bad = tmp_path / "h.safetensors"
    save_file({"coef": np.zeros((8, 4))}, str(bad))
    with pytest.raises(ValueError, match="sigma"):
        sq.load_head(bad)


def _synthetic_world(tmp_path, noise=0.02, seed=0):
    """The real rows with synthetic 1,024-wide features: one direction per route, so a head learns them.
    Returns paths for a copy of results.json made by hand, features, head and a run json."""
    rows = _rows()
    rng = np.random.default_rng(seed)
    y = np.array([m.ROUTE_ID[r["label"]] for r in rows])
    centres = rng.normal(size=(8, 1024)) * 2.0
    fp = (centres[y] + rng.normal(size=(1200, 1024))).astype(np.float32) + 5.0
    q = (fp + rng.normal(size=fp.shape).astype(np.float32) * noise).astype(np.float32)
    ids = np.array([r["id"] for r in rows])
    np.savez(tmp_path / "fp32.npz", ids=ids, last=fp, mean=fp)
    np.savez(tmp_path / "int8.npz", ids=ids, last=q, mean=q)
    import fit_head as fh

    res, head, _ = fh.run_split(rows, fp)
    fh.save_head(tmp_path / "head.safetensors", head)
    results = {"test": res["test"], "head": res["head"], "cost": {"seconds_per_message": 0.643, "peak_rss_mb": 5570,
               "source": "release/hf/qwen/extract.log"}, "keep": {"me": 1}}
    (tmp_path / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    preds = [{"id": r["id"], "pred": m.ROUTES[i]} for r, i, s in
             zip(rows, head.predict(fp), [r["split"] for r in rows]) if s == "test"]
    (tmp_path / "test_predictions.json").write_text(json.dumps(preds, indent=1) + "\n")
    sha = hashlib.sha256((tmp_path / "int8.npz").read_bytes()).hexdigest()
    run = {"task": "1.8", "features_sha256": sha, "machine": "test machine", "threads": 4, "batch_size": 1,
           "torch": "x", "quantization": {"method": "quantize_dynamic", "engine": "x86", "linear_replaced": 10,
                                           "linear_before": 10},
           "fp32_reference": {"messages": 10, "seconds_per_message": 0.60, "max_abs_diff_last": 0.0,
                              "max_abs_diff_mean": 0.0},
           "int8_reference": {"messages": 10, "seconds_per_message": 0.40, "median_cosine": 0.99, "min_cosine": 0.97},
           "full_run": {"messages": 1200, "seconds": 480.0, "seconds_per_message": 0.4, "features_per_second": 2.5},
           "memory": {"anon_after_load_mb": 3700.0, "anon_after_quantize_mb": 2900.0, "anon_end_mb": 2950.0,
                      "anon_peak_sampled_mb": 3750.0, "vm_hwm_mb": 5500.0, "avail_min_mb": 1900.0}}
    (tmp_path / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    return tmp_path


def _args(w):
    return ["--rows", str(ROWS), "--manifest", str(MANIFEST), "--fp32-features", str(w / "fp32.npz"),
            "--int8-features", str(w / "int8.npz"), "--head", str(w / "head.safetensors"),
            "--results", str(w / "results.json"), "--run-json", str(w / "run.json"),
            "--test-predictions", str(w / "test_predictions.json")]


def test_main_writes_the_quantization_block_and_leaves_every_other_key_alone(tmp_path, capsys):
    w = _synthetic_world(tmp_path)
    before = json.loads((w / "results.json").read_text())
    assert sq.main(_args(w)) == 0
    after = json.loads((w / "results.json").read_text())
    assert {k: v for k, v in after.items() if k != "quantization"} == before
    q = after["quantization"]
    assert set(q["variants"]) == {"head_unchanged", "head_refit"}
    for v in q["variants"].values():
        assert {"test", "difference_from_fp32", "gate", "agreement_with_fp32"} <= set(v)
    assert q["fp32_reference"]["k"] == before["test"]["k"]
    assert q["speed"]["int8_features_per_second"] == pytest.approx(2.5)
    assert q["speed"]["fp32_seconds_per_message_same_process"] == pytest.approx(0.60)
    assert q["memory"]["vm_hwm_mb"] == 5500.0
    assert "decision" in q["gate"] and q["gate"]["publish_variant"] in ("head_unchanged", "head_refit", None)
    out = capsys.readouterr().out
    assert "head unchanged" in out and "head refit" in out and "difference" in out


def test_main_is_idempotent_a_second_run_gives_a_byte_identical_file(tmp_path):
    w = _synthetic_world(tmp_path)
    assert sq.main(_args(w)) == 0
    first = (w / "results.json").read_bytes()
    assert sq.main(_args(w)) == 0
    assert (w / "results.json").read_bytes() == first


def test_small_noise_keeps_the_unchanged_head_and_it_ships(tmp_path):
    w = _synthetic_world(tmp_path, noise=0.001)
    assert sq.main(_args(w)) == 0
    q = json.loads((w / "results.json").read_text())["quantization"]
    assert q["variants"]["head_unchanged"]["difference_from_fp32"]["difference_points"] == 0.0
    assert q["gate"]["publish_variant"] == "head_unchanged"


def test_heavy_noise_fails_the_gate_and_nothing_ships(tmp_path):
    w = _synthetic_world(tmp_path, noise=40.0)
    assert sq.main(_args(w)) == 0
    q = json.loads((w / "results.json").read_text())["quantization"]
    assert q["variants"]["head_unchanged"]["gate"]["publishable"] is False
    assert q["gate"]["publish_variant"] is None and "no variant is published" in q["gate"]["decision"].lower()


def test_the_block_takes_the_peak_anonymous_memory_from_every_reading_not_from_the_run_files_own_field(tmp_path):
    w = _synthetic_world(tmp_path)
    run = json.loads((w / "run.json").read_text())
    run["memory"]["anon_peak_sampled_mb"] = 100.0           # a run file written by the first version of the extractor
    run["memory"]["anon_after_quantize_mb"] = 3900.0
    (w / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    assert sq.main(_args(w)) == 0
    assert json.loads((w / "results.json").read_text())["quantization"]["memory"]["anon_peak_sampled_mb"] == 3900.0


def test_the_block_names_the_files_it_was_given_not_the_defaults(tmp_path):
    w = _synthetic_world(tmp_path)
    assert sq.main(_args(w)) == 0
    f = json.loads((w / "results.json").read_text())["quantization"]["features"]
    assert f["run_json"] == "run.json" and f["file"] == "int8.npz" and f["fp32_file"] == "fp32.npz"


@pytest.mark.parametrize("break_it,word", [
    ("missing_int8", "int8.npz"),
    ("nan", "NaN"),
    ("swapped_ids", "ids"),
    ("wrong_run_hash", "sha256"),
    ("no_test_key", "test"),
    ("fp32_count_differs", "181"),
])
def test_main_failure_cases_exit_1_name_the_problem_and_leave_results_untouched(tmp_path, capsys, break_it, word):
    w = _synthetic_world(tmp_path)
    before = (w / "results.json").read_bytes()
    if break_it == "missing_int8":
        (w / "int8.npz").unlink()
    elif break_it == "nan":
        z = dict(np.load(w / "int8.npz"))
        z["last"][3, 3] = np.nan
        np.savez(w / "int8.npz", **z)
        run = json.loads((w / "run.json").read_text())
        run["features_sha256"] = hashlib.sha256((w / "int8.npz").read_bytes()).hexdigest()
        (w / "run.json").write_text(json.dumps(run))
    elif break_it == "swapped_ids":
        z = dict(np.load(w / "int8.npz"))
        z["ids"][[0, 1]] = z["ids"][[1, 0]]
        np.savez(w / "int8.npz", **z)
        run = json.loads((w / "run.json").read_text())
        run["features_sha256"] = hashlib.sha256((w / "int8.npz").read_bytes()).hexdigest()
        (w / "run.json").write_text(json.dumps(run))
    elif break_it == "wrong_run_hash":
        run = json.loads((w / "run.json").read_text())
        run["features_sha256"] = "0" * 64
        (w / "run.json").write_text(json.dumps(run))
    elif break_it == "no_test_key":
        r = json.loads((w / "results.json").read_text())
        r.pop("test")
        (w / "results.json").write_text(json.dumps(r, indent=2) + "\n")
        before = (w / "results.json").read_bytes()
    elif break_it == "fp32_count_differs":
        r = json.loads((w / "results.json").read_text())
        r["test"]["k"] = 181 if r["test"]["k"] != 181 else 180
        (w / "results.json").write_text(json.dumps(r, indent=2) + "\n")
        before = (w / "results.json").read_bytes()
    code = sq.main(_args(w))
    err = capsys.readouterr().err
    assert code == 1 and word in err, err
    assert (w / "results.json").read_bytes() == before


# ---- the figure ---------------------------------------------------------------------------------

def test_figure_rows_come_from_the_results_file_and_nothing_else(tmp_path):
    w = _synthetic_world(tmp_path)
    assert sq.main(_args(w)) == 0
    res = json.loads((w / "results.json").read_text())
    rows = pq.rows_from_results(res)
    assert [r["k"] for r in rows] == [res["test"]["k"]] + [res["quantization"]["variants"][v]["test"]["k"]
                                                            for v in sq.VARIANTS]
    assert rows[0]["diff"] is None and all(r["diff"] for r in rows[1:])
    assert rows[1]["diff"]["points"] == res["quantization"]["variants"]["head_unchanged"]["difference_from_fp32"]["difference_points"]


def test_figure_is_written_and_refuses_a_results_file_without_the_block(tmp_path, capsys):
    w = _synthetic_world(tmp_path)
    bare = w / "results.json"
    out = tmp_path / "f.png"
    assert pq.main(["--results", str(bare), "--out", str(out)]) == 1 and "score_quantized" in capsys.readouterr().err
    assert not out.exists()
    assert sq.main(_args(w)) == 0
    assert pq.main(["--results", str(bare), "--out", str(out)]) == 0
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and out.stat().st_size > 10_000


def test_figure_footer_sentence_follows_the_gate_field():
    assert "Neither" in pq.verdict_sentence({"publish_variant": None})
    assert "head unchanged" in pq.verdict_sentence({"publish_variant": "head_unchanged"})


# ---- 4. the real run (fails until task 1.8 has run) ---------------------------------------------

def _real_results():
    assert RESULTS.is_file(), "release/hf/qwen/results.json is missing: task 1.7 has not run"
    return json.loads(RESULTS.read_text())


def test_real_results_carry_the_quantization_block_with_both_heads_the_paired_interval_speed_and_memory():
    q = _real_results().get("quantization")
    assert q, "results.json has no `quantization` key: task 1.8 has not run"
    assert set(q["variants"]) == {"head_unchanged", "head_refit"}
    for name, v in q["variants"].items():
        d = v["difference_from_fp32"]
        assert d["n"] == 200 and len(d["cluster_ci"]) == 2 and d["cluster_ci"][0] <= d["difference"] <= d["cluster_ci"][1], name
        assert {"k_fp32", "k_int8", "fp32_only_right", "int8_only_right", "mcnemar_exact_p"} <= set(d), name
        assert 0.0 <= v["agreement_with_fp32"] <= 1.0
        assert v["test"]["n"] == 200 and len(v["test"]["wilson"]) == 2 and len(v["test"]["cluster_ci"]) == 2
    s, mem = q["speed"], q["memory"]
    assert s["int8_features_per_second"] > 0 and s["fp32_features_per_second_same_process"] > 0
    assert s["int8_seconds_per_message_full_run"] > 0 and s["fp32_seconds_per_message_task_1_6_full_run"] > 0
    assert mem["vm_hwm_mb"] > 0 and mem["anon_after_quantize_mb"] > 0 and mem["anon_peak_sampled_mb"] > 0
    assert q["gate"]["decision"] and "publish_variant" in q["gate"]
    assert q["method"]["linear_replaced"] > 0 and q["method"]["linear_replaced"] == q["method"]["linear_before"]


def test_real_numbers_recompute_from_the_features_and_the_head():
    res, q = _real_results(), _real_results()["quantization"]
    rows = _rows()
    split = np.array([r["split"] for r in rows])
    y = np.array([m.ROUTE_ID[r["label"]] for r in rows])[split == "test"]
    clusters = m.cluster_ids(rows)[split == "test"]
    fp = np.load(FP32_FEATURES, allow_pickle=False)["last"][split == "test"]
    q8 = np.load(INT8_FEATURES, allow_pickle=False)["last"][split == "test"]
    coef, sigma, _ = sq.load_head(HEAD)
    ok_fp = sq.head_predictions(coef, sigma, fp) == y
    ok_q = sq.head_predictions(coef, sigma, q8) == y
    assert int(ok_fp.sum()) == res["test"]["k"] == q["fp32_reference"]["k"]
    v = q["variants"]["head_unchanged"]
    assert v["test"]["k"] == int(ok_q.sum()) == v["difference_from_fp32"]["k_int8"]
    d = sq.paired_difference(ok_fp, ok_q, clusters, n_boot=tr.N_BOOT, seed=tr.BOOT_SEED)
    assert v["difference_from_fp32"]["cluster_ci"] == pytest.approx(d["cluster_ci"])
    assert v["difference_from_fp32"]["fp32_only_right"] == d["fp32_only_right"]
    g = sq.gate_verdict(int(ok_fp.sum()), int(ok_q.sum()), 200, d["cluster_ci"][0])
    assert v["gate"]["publishable"] == g["publishable"]


def test_real_gate_decision_is_consistent_with_the_two_variant_verdicts():
    q = _real_results()["quantization"]
    ok = {k: v["gate"]["publishable"] for k, v in q["variants"].items()}
    want = ("head_unchanged" if ok["head_unchanged"] else "head_refit" if ok["head_refit"] else None)
    assert q["gate"]["publish_variant"] == want


def test_real_int8_features_have_the_acceptance_shape_and_are_in_the_manifest():
    assert INT8_FEATURES.is_file(), "release/hf/sources/qwen_features_int8.npz is missing: task 1.8 has not run"
    assert ef.validate_features(INT8_FEATURES, _rows(), dim=1024) == []
    listed = {r["file"] for r in verify_sources.parse_manifest(MANIFEST.read_text())}
    assert "qwen_features_int8.npz" in listed
    assert verify_sources.verify(MANIFEST) == []


def test_real_int8_features_differ_from_the_fp32_ones_but_stay_close():
    a = np.load(FP32_FEATURES, allow_pickle=False)["last"]
    b = np.load(INT8_FEATURES, allow_pickle=False)["last"]
    assert not np.array_equal(a, b), "the int8 file is a copy of the fp32 file"
    cos = ef.cosines(a, b)
    assert 0.0 < float(np.median(cos)) <= 1.0


def test_real_run_json_belongs_to_the_real_int8_file():
    run = json.loads(RUN_JSON.read_text())
    assert run["features_sha256"] == hashlib.sha256(INT8_FEATURES.read_bytes()).hexdigest()
    assert run["quantization"]["method"].startswith("torch.ao.quantization.quantize_dynamic")
    assert run["batch_size"] == 1 and run["threads"] >= 1
    assert run["fp32_reference"]["max_abs_diff_last"] < 1e-3


def test_real_log_has_the_probe_the_estimate_and_a_line_per_fifty_in_order():
    text = LOG.read_text()
    assert re.search(r"quantization: .*Linear layers replaced", text)
    assert re.search(r"fp32 reference \(same process\): .*seconds per message", text)
    assert re.search(r"int8 reference: .*seconds per message", text)
    est = text.index("estimate:")
    counts = [int(mm.group(1)) for mm in re.finditer(r"^extracted\s+(\d+)\b", text, re.M)]
    assert counts == list(range(50, 1201, 50)), counts
    assert est < text.index("extracted    50")
    assert re.search(r"^done: 1200 messages in", text, re.M)


def test_real_log_reports_hetzner_disk_before_and_after_within_half_a_gigabyte():
    text = LOG.read_text()
    before = int(re.search(r"disk_free_kb before=(\d+)", text).group(1))
    after = int(re.search(r"disk_free_kb after_cleanup=(\d+)", text).group(1))
    assert abs(before - after) <= 0.5 * 1024 * 1024, (before, after)


def test_real_figure_exists_and_is_a_png():
    png = QWEN / "results_quantization.png"
    assert png.is_file(), "release/hf/qwen/results_quantization.png is missing: run plot_quantization.py"
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
