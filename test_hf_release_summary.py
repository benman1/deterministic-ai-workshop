"""Task 4.1 of docs/hf_release_plan.md: the release is recorded in three places that name the same repositories.

`docs/hf_release_summary.md` (what went up, URLs, hashes, the Qwen probe against its prediction, the round trip, what was
left alone), a dated line in `docs/workplan-private-local-llm-workshop.md`, and the Hub URLs and weight hashes in
`release/hf/sources/MANIFEST.md`. Every URL, head commit, weight hash and figure is read from the records the runs wrote
(`publish_upload.json`, `qwen/results.json`, `roundtrip_*_predict.json`), so a number typed wrongly fails here."""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).parent
HF = HERE / "release" / "hf"
sys.path.insert(0, str(HF))

import verify_sources as vs  # noqa: E402

SUMMARY = HERE / "docs" / "hf_release_summary.md"
WORKPLAN = HERE / "docs" / "workplan-private-local-llm-workshop.md"
MANIFEST = HF / "sources" / "MANIFEST.md"
PLAN = HERE / "docs" / "hf_release_plan.md"

UPLOAD = json.loads((HF / "publish_upload.json").read_text())
QWEN = json.loads((HF / "qwen" / "results.json").read_text())
PREDICT = {t: json.loads((HF / f"roundtrip_{t}_predict.json").read_text()) for t in ("model-bge", "model-qwen")}
MODELS = [r for r in UPLOAD["repos"] if r["repo_type"] == "model"]


def weights_hash(repo: dict) -> str:
    return next(f["sha256"] for f in repo["files"] if f["path"] == "model.safetensors")


def read(path: Path) -> str:
    return path.read_text() if path.is_file() else ""


def problems(summary: str, workplan: str, manifest: str) -> list[str]:
    """One sentence per thing the three texts get wrong against the records; an empty list means they agree."""
    found = []
    for repo in UPLOAD["repos"]:
        for where, text in (("summary", summary), ("workplan", workplan), ("manifest", manifest)):
            if repo["url"] not in text:
                found.append(f"{where}: does not name {repo['url']}")
        for where, text in (("summary", summary), ("manifest", manifest)):
            if repo["sha"] not in text:
                found.append(f"{where}: does not give the head {repo['sha']} of {repo['repo_id']}")
    for repo in MODELS:
        for where, text in (("summary", summary), ("manifest", manifest)):
            if weights_hash(repo) not in text:
                found.append(f"{where}: does not give the weights hash of {repo['repo_id']}")
    k, n = QWEN["test"]["k"], QWEN["test"]["n"]
    p = QWEN["prediction"]
    for needle in (f"{k} of {n}", str(p["point"]), f"{p['low']} to {p['high']}"):
        if needle not in summary:
            found.append(f"summary: the probe result is missing `{needle}`")
    verdict = "prediction held" if QWEN["prediction_held"] else "prediction did not hold"
    if verdict not in summary.lower():
        found.append(f"summary: does not say `{verdict}`")
    for target, rec in PREDICT.items():
        figure = f"{rec['max_abs_diff']:.2e}"
        if figure not in summary:
            found.append(f"summary: the largest logit difference {figure} of {target} is missing")
        if rec["disagreements"] != 0:
            found.append(f"{target}: the record shows {rec['disagreements']} disagreements")
    if "chelseaai/README" not in summary:
        found.append("summary: does not mention the Space chelseaai/README that is already public")
    if "private" not in summary:
        found.append("summary: does not say the repositories are private")
    if not re.search(r"10 December 2026", workplan):
        found.append("workplan: no line dated 10 December 2026")
    return found


def test_the_three_texts_agree_with_the_records():
    assert problems(read(SUMMARY), read(WORKPLAN), read(MANIFEST)) == []


def test_an_empty_workplan_is_reported_for_every_url():
    found = problems(read(SUMMARY), "", read(MANIFEST))
    assert sum("workplan: does not name" in p for p in found) == 3
    assert "workplan: no line dated 10 December 2026" in found


@pytest.mark.parametrize("mutation, expected", [
    (lambda s: s.replace(UPLOAD["repos"][0]["url"], "https://huggingface.co/chelseaai/other"), "does not name"),
    (lambda s: s.replace(UPLOAD["repos"][1]["sha"], UPLOAD["repos"][1]["sha"][:-1] + "0"), "does not give the head"),
    (lambda s: s.replace(weights_hash(MODELS[0]), weights_hash(MODELS[0])[:-1] + "0"), "weights hash"),
    (lambda s: s.replace("181 of 200", "182 of 200"), "probe result is missing `181 of 200`"),
    (lambda s: s.replace("prediction held", "prediction came true"), "does not say `prediction held`"),
    (lambda s: s.replace("5.53e-06", "5.54e-06"), "5.53e-06"),
    (lambda s: s.replace("chelseaai/README", "the org card"), "chelseaai/README"),
])
def test_a_wrong_summary_is_caught(mutation, expected):
    summary = read(SUMMARY)
    changed = mutation(summary)
    assert changed != summary, "the mutation did not change the summary, so it tests nothing"
    found = problems(changed, read(WORKPLAN), read(MANIFEST))
    assert any(expected in p for p in found), found


def test_the_manifest_still_verifies_and_the_hub_rows_are_not_file_rows(tmp_path):
    assert vs.verify(MANIFEST) == []
    sources = tmp_path / "sources"
    shutil.copytree(MANIFEST.parent, sources)
    rows = vs.parse_manifest((sources / "MANIFEST.md").read_text())
    folder_files = [p for p in sources.iterdir() if p.is_file() and p.name != "MANIFEST.md"]
    assert len(rows) == len(folder_files)
    assert not any("huggingface.co" in r["file"] for r in rows)


def test_a_hub_row_shaped_like_a_file_row_would_be_caught(tmp_path):
    sources = tmp_path / "sources"
    shutil.copytree(MANIFEST.parent, sources)
    bad = f"| `{MODELS[0]['repo_id']}` | 3412035064 | `{weights_hash(MODELS[0])}` | Hub | | |\n"
    with (sources / "MANIFEST.md").open("a") as f:
        f.write(bad)
    found = vs.verify(sources / "MANIFEST.md")
    assert any("listed in the manifest but missing" in p for p in found), found


def cited_commits(summary: str) -> list[str]:
    return sorted(set(re.findall(r"`([0-9a-f]{7})`", summary)))


def test_every_commit_the_summary_cites_exists_and_the_release_log_shows_commits():
    cited = cited_commits(read(SUMMARY))
    assert len(cited) >= 25, f"only {len(cited)} commits cited"
    for sha in cited:
        out = subprocess.run(["git", "cat-file", "-t", sha], cwd=HERE, capture_output=True, text=True)
        assert out.stdout.strip() == "commit", f"{sha} is not a commit in this repository"
    touching = subprocess.run(["git", "log", "--format=%h", "--", "release/hf"], cwd=HERE, capture_output=True,
                              text=True).stdout.split()
    assert len(touching) >= 100
    on_the_log = [sha for sha in cited if any(t.startswith(sha) or sha.startswith(t) for t in touching)]
    assert len(on_the_log) >= 20, "fewer than 20 cited commits appear in `git log -- release/hf`"


def test_a_made_up_commit_is_not_a_commit():
    out = subprocess.run(["git", "cat-file", "-t", "0000000"], cwd=HERE, capture_output=True, text=True)
    assert out.stdout.strip() != "commit"


def test_the_plan_marks_task_4_1_done_and_names_the_summary():
    line = next(l for l in PLAN.read_text().splitlines() if "**4.1 Record the release.**" in l)
    assert line.startswith("- [x]"), line[:40]
    assert "docs/hf_release_summary.md" in line
