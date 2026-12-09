"""Task 1.6 of docs/hf_release_plan.md: extract frozen Qwen3.5-0.8B-Base features for the 1,200 Meridian
messages. Fails at import until release/hf/qwen/extract_features.py exists. The first group tests the
building blocks with a tiny fake model (no Qwen weights, no network). The last group checks the real
run: the saved features, the log and the manifest."""
import hashlib
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).parent
QWEN = HERE / "release" / "hf" / "qwen"
sys.path.insert(0, str(QWEN))
sys.path.insert(0, str(HERE / "release" / "hf"))

import extract_features as ef  # noqa: E402
import verify_sources  # noqa: E402

ROWS = HERE / "release" / "hf" / "sources" / "meridian_triage.jsonl"
MANIFEST = HERE / "release" / "hf" / "sources" / "MANIFEST.md"
FEATURES = HERE / "release" / "hf" / "sources" / "qwen_features.npz"
LOG = QWEN / "extract.log"
PROTOCOL = QWEN / "PROTOCOL.md"


# ---- a tiny stand-in for the Qwen classifier --------------------------------------------------

torch = pytest.importorskip("torch")


class FakeTok:
    """Words become ids 1..60; a message of w words has w tokens."""

    def __call__(self, text, return_tensors="pt", add_special_tokens=True, truncation=False):
        ids = [(sum(map(ord, w)) % 60) + 1 for w in text.split()] or [1]
        return {"input_ids": torch.tensor([ids])}


class FakeBackbone(torch.nn.Module):
    def __init__(self, dim=8):
        super().__init__()
        torch.manual_seed(1)
        self.emb = torch.nn.Embedding(64, dim)
        self.norm = torch.nn.LayerNorm(dim)

    def forward(self, input_ids=None, **kw):
        h = self.emb(input_ids)
        h = torch.cumsum(h, dim=1)  # every position depends on the ones before it, as in a decoder
        return SimpleNamespace(last_hidden_state=self.norm(h))


class FakeClassifier(torch.nn.Module):
    """Mirrors GenericForSequenceClassification with pad_token_id None: batch of 1, last position."""

    def __init__(self, dim=8, labels=8, position=-1):
        super().__init__()
        self.model = FakeBackbone(dim)
        self.score = torch.nn.Linear(dim, labels, bias=False)
        self.position = position

    def forward(self, input_ids=None, **kw):
        h = self.model(input_ids=input_ids).last_hidden_state
        return SimpleNamespace(logits=self.score(h)[:, self.position])


def _rows(n=12):
    return [{"id": f"r-{i}", "text": f"please help me with thing number {i} today"} for i in range(n)]


# ---- numbers and rules ------------------------------------------------------------------------

def test_estimate_is_per_message_time_times_count():
    assert ef.estimate_seconds(0.25, 1200) == pytest.approx(300.0)
    assert ef.estimate_seconds(0.25, 50) == pytest.approx(12.5)


@pytest.mark.parametrize("bad", [0, -1.0, float("nan"), float("inf")])
def test_estimate_refuses_a_time_that_cannot_be_a_timing(bad):
    with pytest.raises(ValueError, match="per-message"):
        ef.estimate_seconds(bad, 1200)


@pytest.mark.parametrize("available_mb,want", [(5463, "float32"), (5000, "float32"), (4999, "bfloat16"), (0, "bfloat16")])
def test_dtype_is_float32_unless_under_5_gb_is_available(available_mb, want):
    assert ef.pick_dtype(available_mb) == want


GOOD = dict(n_tokens=40, last=np.ones(4, np.float32), mean=np.ones(4, np.float32),
            anon_mb=3800.0, swap_used_mb=0.0, avail_mb=1500.0)


def test_no_stop_reason_on_a_healthy_message():
    assert ef.stop_reason(**GOOD) is None


@pytest.mark.parametrize("change,word", [
    ({"last": np.array([1, np.nan, 0, 0], np.float32)}, "NaN"),
    ({"mean": np.array([1, np.inf, 0, 0], np.float32)}, "infinite"),
    ({"n_tokens": 257}, "256"),
    ({"anon_mb": 5200.5}, "resident"),
    ({"swap_used_mb": 1.0}, "swap"),
    ({"avail_mb": 100.0}, "available"),
])
def test_each_stop_rule_names_its_cause(change, word):
    reason = ef.stop_reason(**{**GOOD, **change})
    assert reason is not None and word in reason


def test_stop_rules_hold_at_their_boundaries():
    assert ef.stop_reason(**{**GOOD, "n_tokens": 256}) is None
    assert ef.stop_reason(**{**GOOD, "anon_mb": 5200.0}) is None
    assert ef.stop_reason(**{**GOOD, "swap_used_mb": 0.0}) is None


def test_first_fifty_rule_is_twice_the_estimate():
    assert ef.stop_reason(**GOOD, elapsed_first50=25.0, estimate_first50=12.5) is None  # exactly 2x
    reason = ef.stop_reason(**GOOD, elapsed_first50=25.1, estimate_first50=12.5)
    assert reason is not None and "twice" in reason


def test_log_line_carries_count_time_norm_and_memory():
    line = ef.log_line(150, 61.234, 83.5, 3912.0, 5434.0)
    assert re.search(r"\b150\b", line) and "61.2" in line and "83.5" in line and "3912" in line and "5434" in line
    assert "\n" not in line


# ---- the data guard ---------------------------------------------------------------------------

def _manifest(tmp_path, data: bytes, name="meridian_triage.jsonl", sha=None):
    (tmp_path / name).write_bytes(data)
    sha = sha or hashlib.sha256(data).hexdigest()
    man = tmp_path / "MANIFEST.md"
    man.write_text(f"| `{name}` | {len(data)} | `{sha}` | origin | 2026-12-09 | note |\n")
    return tmp_path / name, man


def test_check_data_accepts_a_file_that_matches_its_manifest_row(tmp_path):
    path, man = _manifest(tmp_path, b'{"id": "a"}\n')
    ef.check_data(path, man)


def test_check_data_names_the_hash_when_one_byte_is_added(tmp_path):
    path, man = _manifest(tmp_path, b'{"id": "a"}\n')
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(RuntimeError, match="meridian_triage.jsonl.*(size|hash)"):
        ef.check_data(path, man)


def test_check_data_refuses_a_file_the_manifest_does_not_list(tmp_path):
    path, man = _manifest(tmp_path, b"x\n", name="other.jsonl")
    other = tmp_path / "meridian_triage.jsonl"
    other.write_bytes(b"x\n")
    with pytest.raises(RuntimeError, match="not listed"):
        ef.check_data(other, man)


def test_check_data_reports_a_missing_file_with_its_path(tmp_path):
    _, man = _manifest(tmp_path, b"x\n")
    with pytest.raises(FileNotFoundError, match="nowhere.jsonl"):
        ef.check_data(tmp_path / "nowhere.jsonl", man)


# ---- pooling and the extractor ----------------------------------------------------------------

def test_pool_takes_the_last_position_and_the_mean_over_all_positions():
    hidden = torch.arange(24, dtype=torch.float32).reshape(1, 3, 8)
    last, mean = ef.pool_hidden(hidden)
    assert last.shape == (8,) and mean.shape == (8,) and last.dtype == np.float32
    assert np.array_equal(last, np.arange(16, 24, dtype=np.float32))
    assert np.allclose(mean, np.arange(24, dtype=np.float32).reshape(3, 8).mean(0))


def test_extract_one_returns_both_vectors_and_the_token_count():
    model, tok = FakeClassifier(), FakeTok()
    last, mean, n = ef.extract_one(model, tok, "one two three four five")
    assert n == 5 and last.shape == (8,) and mean.shape == (8,)
    assert last.dtype == np.float32 and not np.allclose(last, mean)


def test_extract_one_refuses_a_message_over_the_limit_instead_of_truncating():
    long = " ".join(["word"] * 257)
    with pytest.raises(ValueError, match="257 tokens.*256"):
        ef.extract_one(FakeClassifier(), FakeTok(), long)
    last, _, n = ef.extract_one(FakeClassifier(), FakeTok(), " ".join(["word"] * 256))
    assert n == 256 and last.shape == (8,)


def test_extract_one_refuses_a_message_with_no_tokens_with_a_clear_error():
    class EmptyTok:
        def __call__(self, text, **kw):
            return {"input_ids": torch.zeros((1, 0), dtype=torch.long)}

    with pytest.raises(ValueError, match="no tokens"):
        ef.extract_one(FakeClassifier(), EmptyTok(), "")


def test_score_check_passes_when_the_class_reads_the_last_position():
    diff = ef.score_check(FakeClassifier(), FakeTok(), [r["text"] for r in _rows(10)])
    assert diff < 1e-5


def test_score_check_fails_when_the_class_reads_another_position():
    with pytest.raises(RuntimeError, match="score check.*1e-05"):
        ef.score_check(FakeClassifier(position=0), FakeTok(), [r["text"] for r in _rows(10)])


def test_score_check_uses_a_seeded_score_so_two_runs_agree():
    a = ef.score_check(FakeClassifier(), FakeTok(), [r["text"] for r in _rows(10)])
    b = ef.score_check(FakeClassifier(), FakeTok(), [r["text"] for r in _rows(10)])
    assert a == b


def test_extract_all_logs_every_fifty_and_returns_arrays_in_row_order(capsys):
    rows = _rows(120)
    ids, last, mean = ef.extract_all(FakeClassifier(), FakeTok(), rows, estimate_per_message=1.0,
                                     every=50, probe_resources=lambda: dict(rss_mb=100.0, anon_mb=100.0, swap_used_mb=0.0, avail_mb=2000.0))
    out = capsys.readouterr().out.splitlines()
    assert ids == [r["id"] for r in rows]
    assert last.shape == (120, 8) and mean.shape == (120, 8) and last.dtype == np.float32
    counted = [ln for ln in out if re.match(r"extracted\s+(50|100|120)\b", ln)]
    assert len(counted) == 3, out
    single = ef.extract_one(FakeClassifier(), FakeTok(), rows[7]["text"])
    assert np.array_equal(last[7], single[0])


def test_extract_all_stops_on_a_nan_feature_and_names_the_row(capsys):
    class NanBackbone(FakeBackbone):
        def forward(self, input_ids=None, **kw):
            out = super().forward(input_ids=input_ids)
            if input_ids.shape[1] == 9:  # only the message "a b c d e f g h i"
                out.last_hidden_state = out.last_hidden_state * float("nan")
            return out

    model = FakeClassifier()
    model.model = NanBackbone()
    rows = _rows(5) + [{"id": "bad-one", "text": "a b c d e f g h i"}]
    with pytest.raises(RuntimeError, match="bad-one.*NaN"):
        ef.extract_all(model, FakeTok(), rows, estimate_per_message=1.0, every=50,
                       probe_resources=lambda: dict(rss_mb=1.0, anon_mb=1.0, swap_used_mb=0.0, avail_mb=2000.0))


def test_extract_all_stops_when_memory_is_over_the_limit():
    with pytest.raises(RuntimeError, match="resident"):
        ef.extract_all(FakeClassifier(), FakeTok(), _rows(10), estimate_per_message=1.0, every=5,
                       probe_resources=lambda: dict(rss_mb=6000.0, anon_mb=6000.0, swap_used_mb=0.0, avail_mb=2000.0))


# ---- the loaded weights are the checkpoint's weights -------------------------------------------

def _checkpoint_from(model, tmp_path, extra=None):
    """A safetensors file holding the fake backbone's tensors under the checkpoint's names."""
    from safetensors.torch import save_file

    tensors = {k: v.detach().clone().contiguous()
               for k, v in model.state_dict().items() if k.startswith("model.language_model.")}
    tensors.update(extra or {})
    path = tmp_path / "ckpt.safetensors"
    save_file(tensors, str(path))
    return path


class FakeWrapped(torch.nn.Module):
    """Names its backbone tensors model.language_model.* as Qwen3_5ForSequenceClassification does."""

    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.language_model = FakeBackbone()
        self.score = torch.nn.Linear(8, 8, bias=False)


def test_weights_match_when_every_language_model_tensor_equals_the_file(tmp_path):
    model = FakeWrapped()
    ckpt = _checkpoint_from(model, tmp_path)
    n, worst = ef.check_weights(model, ckpt)
    assert n == 3 and worst == 0.0  # emb.weight, norm.weight, norm.bias


def test_weights_check_rounds_the_file_to_the_models_dtype_before_comparing(tmp_path):
    """A float32 tensor in the file loaded into a bfloat16 model is rounded, not wrong."""
    model = FakeWrapped()
    with torch.no_grad():
        model.model.language_model.norm.weight.add_(0.001234)  # a value bfloat16 cannot hold exactly
    ckpt = _checkpoint_from(model, tmp_path)
    low = model.to(torch.bfloat16)
    n, worst = ef.check_weights(low, ckpt)
    assert n == 3 and worst == 0.0


def test_weights_check_still_fails_in_bfloat16_when_a_value_is_really_different(tmp_path):
    model = FakeWrapped()
    ckpt = _checkpoint_from(model, tmp_path)
    low = model.to(torch.bfloat16)
    with torch.no_grad():
        low.model.language_model.emb.weight[0, 0] += 1.0
    with pytest.raises(RuntimeError, match="language_model.emb.weight"):
        ef.check_weights(low, ckpt)


def test_weights_check_ignores_the_vision_tower_and_extra_heads_in_the_file(tmp_path):
    model = FakeWrapped()
    extra = {"model.visual.blocks.0.weight": torch.zeros(3), "mtp.fc.weight": torch.zeros(3)}
    ckpt = _checkpoint_from(model, tmp_path, extra=extra)
    n, _ = ef.check_weights(model, ckpt)
    assert n == 3


def test_weights_check_fails_when_a_tensor_differs_and_names_it(tmp_path):
    model = FakeWrapped()
    ckpt = _checkpoint_from(model, tmp_path)
    with torch.no_grad():
        model.model.language_model.emb.weight[3, 2] += 0.5
    with pytest.raises(RuntimeError, match="language_model.emb.weight"):
        ef.check_weights(model, ckpt)


def test_weights_check_fails_when_the_model_has_a_tensor_the_file_lacks(tmp_path):
    model = FakeWrapped()
    ckpt = _checkpoint_from(model, tmp_path)
    model.model.language_model.extra = torch.nn.Linear(2, 2)
    with pytest.raises(RuntimeError, match="not in the checkpoint.*language_model.extra"):
        ef.check_weights(model, ckpt)


def test_weights_check_fails_when_the_file_has_a_language_model_tensor_the_model_lacks(tmp_path):
    model = FakeWrapped()
    ckpt = _checkpoint_from(model, tmp_path, extra={"model.language_model.layers.0.w": torch.zeros(2)})
    with pytest.raises(RuntimeError, match="not in the model.*layers.0.w"):
        ef.check_weights(model, ckpt)


def test_weights_check_fails_on_a_file_with_no_language_model_tensors(tmp_path):
    from safetensors.torch import save_file

    save_file({"mtp.fc.weight": torch.zeros(2)}, str(tmp_path / "c.safetensors"))
    with pytest.raises(RuntimeError, match="no model.language_model"):
        ef.check_weights(FakeWrapped(), tmp_path / "c.safetensors")


def test_a_large_file_backed_resident_size_does_not_stop_the_run():
    """Probe 1.6 measured VmRSS 5.4 GB with 3.7 GB anonymous: the rest is the memory-mapped checkpoint,
    which the kernel drops under pressure. The 5.2 GB rule applies to the anonymous part."""
    ids, last, _ = ef.extract_all(FakeClassifier(), FakeTok(), _rows(10), estimate_per_message=1.0, every=5,
                                  probe_resources=lambda: dict(rss_mb=5600.0, anon_mb=3702.0, swap_used_mb=0.0, avail_mb=2043.0))
    assert len(ids) == 10 and last.shape == (10, 8)


# ---- the feature file -------------------------------------------------------------------------

def _write(tmp_path, n=6, d=4, **change):
    rows = _rows(n)
    arrays = dict(ids=np.array([r["id"] for r in rows]), last=np.random.default_rng(0).normal(size=(n, d)).astype(np.float32),
                  mean=np.random.default_rng(1).normal(size=(n, d)).astype(np.float32))
    arrays.update(change)
    path = tmp_path / "f.npz"
    np.savez(path, **arrays)
    return path, rows


def test_validate_features_accepts_a_good_file(tmp_path):
    path, rows = _write(tmp_path)
    assert ef.validate_features(path, rows, dim=4) == []


def test_write_features_round_trips_without_pickle(tmp_path):
    rows = _rows(3)
    path = tmp_path / "f.npz"
    ef.write_features(path, [r["id"] for r in rows], np.zeros((3, 4), np.float32), np.ones((3, 4), np.float32))
    with np.load(path, allow_pickle=False) as z:
        assert sorted(z.files) == ["ids", "last", "mean"] and z["last"].dtype == np.float32
    assert ef.validate_features(path, rows, dim=4) == []


@pytest.mark.parametrize("change,word", [
    ({"last": np.full((6, 4), np.nan, np.float32)}, "NaN"),
    ({"mean": np.full((6, 4), np.inf, np.float32)}, "infinite"),
    ({"last": np.zeros((5, 4), np.float32)}, "shape"),
    ({"mean": np.zeros((6, 3), np.float32)}, "shape"),
    ({"last": np.zeros((6, 4), np.float64)}, "float32"),
    ({"ids": np.array(["r-1", "r-0", "r-2", "r-3", "r-4", "r-5"])}, "ids"),
])
def test_validate_features_names_each_defect(tmp_path, change, word):
    path, rows = _write(tmp_path, **change)
    problems = ef.validate_features(path, rows, dim=4)
    assert problems and any(word in p for p in problems), problems


def test_validate_features_reports_a_missing_array_and_a_missing_file(tmp_path):
    path = tmp_path / "f.npz"
    np.savez(path, ids=np.array(["r-0"]), last=np.zeros((1, 4), np.float32))
    assert any("mean" in p for p in ef.validate_features(path, _rows(1), dim=4))
    assert any("missing" in p for p in ef.validate_features(tmp_path / "none.npz", _rows(1), dim=4))


# ---- the command line fails early and clearly -------------------------------------------------

def test_main_refuses_a_data_file_that_does_not_match_the_manifest(tmp_path, capsys):
    path, man = _manifest(tmp_path, b'{"id": "a"}\n')
    path.write_bytes(b"changed\n")
    code = ef.main(["--mode", "probe", "--rows", str(path), "--manifest", str(man)])
    assert code == 1
    assert "meridian_triage.jsonl" in capsys.readouterr().err


def test_main_full_mode_needs_a_positive_estimate(tmp_path, capsys):
    path, man = _manifest(tmp_path, b'{"id": "a"}\n')
    code = ef.main(["--mode", "full", "--rows", str(path), "--manifest", str(man),
                    "--out", str(tmp_path / "f.npz")])
    assert code == 1 and "estimate" in capsys.readouterr().err
    code = ef.main(["--mode", "full", "--rows", str(path), "--manifest", str(man), "--estimate-per-message", "0",
                    "--out", str(tmp_path / "f.npz")])
    assert code == 1 and not (tmp_path / "f.npz").exists()


def test_main_refuses_to_overwrite_an_existing_feature_file(tmp_path, capsys):
    path, man = _manifest(tmp_path, b'{"id": "a"}\n')
    out = tmp_path / "f.npz"
    out.write_bytes(b"keep me")
    code = ef.main(["--mode", "full", "--rows", str(path), "--manifest", str(man), "--estimate-per-message", "0.3",
                    "--out", str(out)])
    assert code == 1 and "exists" in capsys.readouterr().err and out.read_bytes() == b"keep me"


# ---- the real run (fail until task 1.6 has been run) -------------------------------------------

def _real_rows():
    return [json.loads(line) for line in ROWS.read_text().splitlines()]


def test_real_features_have_the_acceptance_shape_and_no_nan():
    assert FEATURES.is_file(), f"{FEATURES} does not exist: task 1.6 has not run"
    with np.load(FEATURES, allow_pickle=False) as z:
        assert sorted(z.files) == ["ids", "last", "mean"]
        for name in ("last", "mean"):
            assert z[name].shape == (1200, 1024) and z[name].dtype == np.float32, name
            assert np.isfinite(z[name]).all(), name
    assert ef.validate_features(FEATURES, _real_rows(), dim=1024) == []


def test_real_features_are_listed_in_the_manifest_and_verify():
    rows = {r["file"]: r for r in verify_sources.parse_manifest(MANIFEST.read_text())}
    assert "qwen_features.npz" in rows
    assert verify_sources.verify(MANIFEST) == []


def test_real_log_has_the_timing_estimate_and_a_line_per_fifty():
    text = LOG.read_text()
    for dtype in ("float32", "bfloat16"):
        assert re.search(rf"probe {dtype}: .*seconds per message", text), f"no probe line for {dtype}"
    est = re.search(r"estimate: .*full run (\d+(?:\.\d+)?) s", text)
    assert est, "no estimate line"
    counts = [int(m.group(1)) for m in re.finditer(r"^extracted\s+(\d+)\b", text, re.M)]
    assert counts == list(range(50, 1201, 50)), counts
    assert text.index("estimate:") < text.index("extracted    50")
    assert re.search(r"weights check passed: 320 language_model tensors equal the checkpoint", text)
    assert re.search(r"score check .*max abs difference [0-9.e-]+ .*under 1e-05", text)


def test_real_log_reports_disk_before_and_after_within_half_a_gigabyte():
    text = LOG.read_text()
    before = int(re.search(r"disk_free_kb before=(\d+)", text).group(1))
    after = int(re.search(r"disk_free_kb after_cleanup=(\d+)", text).group(1))
    assert before - after <= 0.5 * 1024 * 1024, (before, after)


def test_protocol_text_above_outcome_was_not_edited_by_this_task():
    """The protocol says its text is not edited after the first feature is extracted. Task 1.6 appends under
    'Outcome' only, so the sections before it keep their wording."""
    text = PROTOCOL.read_text()
    head = text.split("## Outcome")[0]
    for must in ("Prediction: 182 of 200 right (91.0%), range 170 to 192 of 200 (85.0% to 96.0%).",
                 "Stop by PID if any swap use appears, if resident memory passes 5.2 GB"):
        assert must in head
