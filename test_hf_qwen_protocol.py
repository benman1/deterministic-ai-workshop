"""Task 1.5 of docs/hf_release_plan.md: the Qwen probe protocol is written, complete and committed
before any Qwen feature exists. Fails while release/hf/qwen/PROTOCOL.md is missing."""
import json
import re
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).parent
PROTOCOL = HERE / "release" / "hf" / "qwen" / "PROTOCOL.md"
PLAN = HERE / "docs" / "hf_release_plan.md"
ROWS = HERE / "release" / "hf" / "sources" / "meridian_triage.jsonl"

PROTOCOL_REL = "release/hf/qwen/PROTOCOL.md"
FEATURES_REL = "release/hf/sources/qwen_features.npz"

SECTIONS = ["**Question.**", "**Prediction", "**Facts read", "**Design.**", "**Stop rules.**",
            "**Reported either way.**", "**Not tested.**", "**Sources read.**"]

PREDICTION = re.compile(
    r"Prediction:\s*(\d+) of 200 right \((\d+\.\d)%\), range (\d+) to (\d+) of 200 "
    r"\((\d+\.\d)% to (\d+\.\d)%\)")


def _text():
    return PROTOCOL.read_text()


def _section(text, start, stop):
    a = text.index(start)
    b = text.index(stop, a) if stop else len(text)
    return text[a:b]


def test_protocol_exists_and_has_every_section_in_order():
    text = _text()
    positions = [text.index(s) for s in SECTIONS]
    assert positions == sorted(positions), "sections are out of order"


def test_prediction_is_one_numeric_range_and_its_percentages_match_the_counts():
    found = PREDICTION.findall(_text())
    assert len(found) == 1, f"expected exactly one machine-readable prediction line, got {len(found)}"
    point, point_pct, lo, hi, lo_pct, hi_pct = found[0]
    point, lo, hi = int(point), int(lo), int(hi)
    assert 0 <= lo <= point <= hi <= 200
    assert float(point_pct) == pytest.approx(100 * point / 200, abs=0.05)
    assert float(lo_pct) == pytest.approx(100 * lo / 200, abs=0.05)
    assert float(hi_pct) == pytest.approx(100 * hi / 200, abs=0.05)


def test_prediction_says_how_held_is_decided_and_where_it_is_recorded():
    block = _section(_text(), "**Prediction", "**Facts read")
    assert "prediction_held" in block
    assert "inclusive" in block


def test_pinned_revision_and_split_sizes_match_the_plan_and_the_data():
    text = _text()
    plan = PLAN.read_text()
    revision = re.search(r"Qwen/Qwen3\.5-0\.8B-Base` at `([0-9a-f]{40})`", plan).group(1)
    assert revision in text, "protocol does not pin the revision the plan reports"
    rows = [json.loads(line) for line in ROWS.read_text().splitlines()]
    sizes = {s: sum(r["split"] == s for r in rows) for s in ("train", "calibration", "test")}
    assert f"{sizes['train']} train, {sizes['calibration']} calibration, {sizes['test']} test" in text
    test_scenarios = {(r["label"], r["scenario"]) for r in rows if r["split"] == "test"}
    assert f"{len(test_scenarios)} test scenarios" in text


def test_head_design_follows_from_the_score_layer_having_no_bias():
    design = _section(_text(), "**Design.**", "**Stop rules.**")
    assert "fit_intercept=False" in design
    assert "bias=False" in _section(_text(), "**Facts read", "**Design.**")
    assert "centr" in design  # centring is named and excluded for the packaged head


def test_batch_of_one_because_the_text_config_has_no_pad_token_id():
    text = _text()
    assert "pad_token_id" in _section(text, "**Facts read", "**Design.**")
    assert "batch of 1" in _section(text, "**Design.**", "**Stop rules.**")


def test_disk_floor_is_the_same_four_gb_in_protocol_and_plan():
    text = _text()
    stop = _section(text, "**Stop rules.**", "**Reported either way.**")
    assert "under 4 GB" in stop
    plan = PLAN.read_text()
    plan_stop = _section(plan, "## Stop rules and what is reported either way", "## Out of scope")
    assert "under 8 GB" not in plan_stop, "plan stop rule still says 8 GB, task 1.6 says 4 GB"
    assert "under 4 GB" in plan_stop


def test_every_source_the_protocol_lists_exists():
    listed = re.findall(r"`((?:release|docs|data)/[^`]+)`", _section(_text(), "**Sources read.**", "## Outcome"))
    assert listed, "no sources listed"
    for rel in listed:
        assert (HERE / rel).exists(), f"listed source is missing: {rel}"


# ---- order in git: the protocol commit comes strictly before any feature commit -------------------

def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=False)


def protocol_precedes_features(repo):
    """Return a list of problems. Empty when no Qwen feature file exists, or when the protocol was
    committed in a strict ancestor of the commit that first added the features."""
    repo = Path(repo)
    on_disk = (repo / FEATURES_REL).exists()
    added = _git(repo, "log", "--diff-filter=A", "--format=%H", "--reverse", "--", FEATURES_REL).stdout.split()
    if not on_disk and not added:
        return []
    proto = _git(repo, "log", "--diff-filter=A", "--format=%H", "--reverse", "--", PROTOCOL_REL).stdout.split()
    if not proto:
        return [f"{FEATURES_REL} exists but {PROTOCOL_REL} was never committed"]
    if not added:
        return []  # features on disk, not committed yet, protocol already committed: in order
    if proto[0] == added[0]:
        return ["protocol and features were added in the same commit"]
    ok = _git(repo, "merge-base", "--is-ancestor", proto[0], added[0]).returncode == 0
    return [] if ok else ["features were committed before the protocol"]


def _repo(tmp_path):
    repo = tmp_path / "r"
    (repo / "release/hf/qwen").mkdir(parents=True)
    (repo / "release/hf/sources").mkdir(parents=True)
    for cmd in (["init", "-q"], ["config", "user.email", "t@example.com"], ["config", "user.name", "t"],
                ["config", "commit.gpgsign", "false"]):
        assert _git(repo, *cmd).returncode == 0
    return repo


def _commit(repo, rel, body="x"):
    (repo / rel).write_text(body)
    assert _git(repo, "add", rel).returncode == 0
    assert _git(repo, "commit", "-q", "-m", f"add {rel}").returncode == 0


def test_order_happy_protocol_committed_then_features(tmp_path):
    repo = _repo(tmp_path)
    _commit(repo, PROTOCOL_REL)
    _commit(repo, FEATURES_REL)
    assert protocol_precedes_features(repo) == []


def test_order_edge_no_features_anywhere_is_fine_even_without_a_protocol(tmp_path):
    repo = _repo(tmp_path)
    _commit(repo, "release/hf/sources/other.txt")
    assert protocol_precedes_features(repo) == []


def test_order_failure_features_committed_first(tmp_path):
    repo = _repo(tmp_path)
    _commit(repo, FEATURES_REL)
    _commit(repo, PROTOCOL_REL)
    assert protocol_precedes_features(repo) == ["features were committed before the protocol"]


def test_order_failure_same_commit(tmp_path):
    repo = _repo(tmp_path)
    (repo / PROTOCOL_REL).write_text("p")
    (repo / FEATURES_REL).write_text("f")
    assert _git(repo, "add", ".").returncode == 0
    assert _git(repo, "commit", "-q", "-m", "both").returncode == 0
    assert protocol_precedes_features(repo) == ["protocol and features were added in the same commit"]


def test_order_failure_features_on_disk_and_protocol_never_committed(tmp_path):
    repo = _repo(tmp_path)
    _commit(repo, "release/hf/sources/other.txt")
    (repo / FEATURES_REL).write_text("f")
    (repo / PROTOCOL_REL).write_text("p")  # written but not committed
    problems = protocol_precedes_features(repo)
    assert problems and "never committed" in problems[0]


def test_order_in_this_repository():
    assert protocol_precedes_features(HERE) == []
