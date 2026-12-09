"""Task 1.1 of docs/hf_release_plan.md: the release sources are copied into the repo and the
manifest matches them. Fails while release/hf/sources/ or release/hf/verify_sources.py is missing."""
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE / "release" / "hf"))
import verify_sources as vs  # noqa: E402

SOURCES = HERE / "release" / "hf" / "sources"


def _copy_sources(tmp_path):
    dst = tmp_path / "sources"
    shutil.copytree(SOURCES, dst)
    return dst


def test_manifest_matches_every_file():
    assert vs.verify(SOURCES / "MANIFEST.md") == []


def test_manifest_lists_the_five_required_sources():
    listed = {row["file"] for row in vs.parse_manifest((SOURCES / "MANIFEST.md").read_text())}
    assert vs.REQUIRED <= listed


def test_changed_file_is_reported_by_name(tmp_path):
    dst = _copy_sources(tmp_path)
    target = dst / "probe41_results.json"
    target.write_bytes(target.read_bytes() + b" ")
    problems = vs.verify(dst / "MANIFEST.md")
    assert any("probe41_results.json" in p and "hash" in p for p in problems), problems


def test_missing_file_is_reported_by_name(tmp_path):
    dst = _copy_sources(tmp_path)
    (dst / "probe36_analysis.out").unlink()
    problems = vs.verify(dst / "MANIFEST.md")
    assert any("probe36_analysis.out" in p and "missing" in p for p in problems), problems


def test_file_not_in_manifest_is_reported(tmp_path):
    dst = _copy_sources(tmp_path)
    (dst / "stray.txt").write_text("not listed")
    problems = vs.verify(dst / "MANIFEST.md")
    assert any("stray.txt" in p and "not in the manifest" in p for p in problems), problems


def test_manifest_with_no_rows_fails_rather_than_passing_empty(tmp_path):
    (tmp_path / "MANIFEST.md").write_text("# Manifest\n\nnothing here\n")
    problems = vs.verify(tmp_path / "MANIFEST.md")
    assert problems and any("no rows" in p for p in problems), problems


def test_absent_manifest_fails_with_a_clear_message(tmp_path):
    problems = vs.verify(tmp_path / "MANIFEST.md")
    assert problems and "MANIFEST.md" in problems[0]


def test_dataset_copy_has_the_documented_shape():
    rows = [json.loads(line) for line in (SOURCES / "meridian_triage.jsonl").read_text().splitlines()]
    assert len(rows) == 1200
    assert Counter(r["split"] for r in rows) == {"train": 800, "calibration": 200, "test": 200}
    assert len({r["label"] for r in rows}) == 8
    # scenario ids repeat across routes, so the cluster is the (route, scenario) pair
    sizes = Counter((r["label"], r["scenario"]) for r in rows)
    assert len(sizes) == 240 and set(sizes.values()) == {5}
    split_of = {}
    for r in rows:
        key = (r["label"], r["scenario"])
        assert split_of.setdefault(key, r["split"]) == r["split"], f"{key} straddles splits"


def test_notebook_text_carries_the_headline_row():
    text = (SOURCES / "notebook01_results.txt").read_text()
    assert "bge-small   C=1      acc 0.970  Wilson [0.936, 0.986]  cluster bootstrap [0.930, 0.995]" in text
    assert "/Users/" not in text, "a local path leaked into the transcription"


def test_probe_files_carry_the_numbers_the_plan_quotes():
    readme = (SOURCES / "probe36_README.md").read_text()
    assert "35.7 ms (p95 44.7)" in readme
    assert "encoder bge-small + LR (C=1): 194/200" in (SOURCES / "probe36_analysis.out").read_text()
    ladder = json.loads((SOURCES / "probe41_results.json").read_text())
    assert sum(ladder["8"]["lr"]) / 5 / 200 == pytest.approx(0.902)
    assert sum(ladder["8"]["max"]) / 5 / 200 == pytest.approx(0.664)
