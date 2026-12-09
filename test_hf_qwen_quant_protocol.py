"""Task 1.8 of docs/hf_release_plan.md: the int8 stop rule is written down, complete and committed before any
int8 feature exists. Fails while release/hf/qwen/PROTOCOL.md has no task 1.8 pre-registration."""
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).parent
SOURCES = HERE / "release" / "hf" / "sources"
PROTOCOL = HERE / "release" / "hf" / "qwen" / "PROTOCOL.md"
PLAN = HERE / "docs" / "hf_release_plan.md"
PROTOCOL_REL = "release/hf/qwen/PROTOCOL.md"
INT8_REL = "release/hf/sources/qwen_features_int8.npz"
MARKER = "task 1.8 pre-registration"


def _outcome():
    text = PROTOCOL.read_text()
    assert "## Outcome" in text
    return text.split("## Outcome", 1)[1]


def _prereg():
    outcome = _outcome()
    assert MARKER in outcome, "PROTOCOL.md has no task 1.8 pre-registration under Outcome"
    start = outcome.index(MARKER)
    nxt = outcome.find("\n### ", start)
    return outcome[start: nxt if nxt != -1 else len(outcome)]


def test_the_stop_rule_is_written_down_with_both_head_variants_and_every_threshold():
    block = _prereg()
    for must in ("quantize_dynamic", "head unchanged", "head refit", "2.0 points", "-3.0 points", "-4.5 points",
                 "paired", "5,000", "seed 0", "40 test scenarios", "before any int8 feature"):
        assert must in block, f"the pre-registration does not mention {must!r}"


def test_the_rule_says_which_variant_ships_when_both_pass_so_the_test_count_cannot_choose():
    assert "If both variants pass, the head unchanged ships" in _prereg()


def test_the_text_above_outcome_is_still_the_text_task_1_5_wrote():
    head = PROTOCOL.read_text().split("## Outcome")[0]
    assert "Prediction: 182 of 200 right (91.0%), range 170 to 192 of 200 (85.0% to 96.0%)." in head
    assert MARKER not in head


def test_the_plan_no_longer_calls_the_minus_4_5_floor_notebook_06s_bar():
    task = next(line for line in PLAN.read_text().splitlines() if line.startswith("- [") and "**1.8 " in line)
    assert "the bar notebook 06 set" not in task, "the plan still misquotes notebook 06's bar"
    assert "-3.0" in task or "-0.03" in task, "the plan does not give notebook 06's actual bar"


def test_notebook_06_really_sets_minus_0_03_and_bge_int8_measured_minus_0_045():
    src = (SOURCES / "notebook06_results.txt").read_text()
    assert "int8 minus fp32 accuracy, cluster-interval lower bound >= -0.03" in src
    assert "[-0.045, +0.000]" in src


def int8_preregistered_first(repo):
    """Problems, or []. No int8 feature file anywhere is fine. Otherwise the commit that first added the
    pre-registration marker to PROTOCOL.md must be a strict ancestor of the commit that added the features."""
    repo = Path(repo)
    on_disk = (repo / INT8_REL).exists()
    added = _git(repo, "log", "--diff-filter=A", "--format=%H", "--reverse", "--", INT8_REL).stdout.split()
    if not on_disk and not added:
        return []
    marked = _git(repo, "log", "-S" + MARKER, "--format=%H", "--reverse", "--", PROTOCOL_REL).stdout.split()
    if not marked:
        return ["the pre-registration was never committed"]
    if not added:
        return []
    if marked[0] == added[0]:
        return ["pre-registration and int8 features were added in the same commit"]
    ok = _git(repo, "merge-base", "--is-ancestor", marked[0], added[0]).returncode == 0
    return [] if ok else ["int8 features were committed before the pre-registration"]


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=False)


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


def test_order_happy_preregistration_then_features(tmp_path):
    repo = _repo(tmp_path)
    _commit(repo, PROTOCOL_REL, f"### 9 December 2026: {MARKER}\n")
    _commit(repo, INT8_REL)
    assert int8_preregistered_first(repo) == []


def test_order_edge_no_int8_features_anywhere(tmp_path):
    repo = _repo(tmp_path)
    _commit(repo, PROTOCOL_REL, "no marker yet\n")
    assert int8_preregistered_first(repo) == []


def test_order_failure_features_first(tmp_path):
    repo = _repo(tmp_path)
    _commit(repo, PROTOCOL_REL, "old text\n")
    _commit(repo, INT8_REL)
    _commit(repo, PROTOCOL_REL, f"old text\n### {MARKER}\n")
    assert int8_preregistered_first(repo) == ["int8 features were committed before the pre-registration"]


def test_order_failure_same_commit(tmp_path):
    repo = _repo(tmp_path)
    (repo / PROTOCOL_REL).write_text(f"### {MARKER}\n")
    (repo / INT8_REL).write_text("f")
    assert _git(repo, "add", ".").returncode == 0
    assert _git(repo, "commit", "-q", "-m", "both").returncode == 0
    assert int8_preregistered_first(repo) == ["pre-registration and int8 features were added in the same commit"]


def test_order_failure_features_on_disk_and_marker_never_committed(tmp_path):
    repo = _repo(tmp_path)
    _commit(repo, PROTOCOL_REL, "old text\n")
    (repo / INT8_REL).write_text("f")
    assert int8_preregistered_first(repo) == ["the pre-registration was never committed"]


def test_order_in_this_repository():
    assert int8_preregistered_first(HERE) == []
