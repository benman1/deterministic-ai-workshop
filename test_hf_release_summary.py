"""Task 4.1 of docs/hf_release_plan.md: the release is recorded in three places that name the same repositories.
Task 3.1 of docs/hf_meanpool_plan.md extends the checks to the second head of model A: the new head commit, the 13 files,
the two new files, the mean-pooled result and its round trip, and the Hub read that followed the upload.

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
UPDATES = UPLOAD.get("updates") or []
MEAN_PLAN = HERE / "docs" / "hf_meanpool_plan.md"
HUB_READ = json.loads((HF / "hub_read_after_meanpool.json").read_text())
MEAN_TRIP = json.loads((HF / "roundtrip_model-qwen_mean_pooled.json").read_text())


def weights_hash(repo: dict) -> str:
    return next(f["sha256"] for f in repo["files"] if f["path"] == "model.safetensors")


def current_files(repo: dict) -> dict:
    """The files a repository holds now: the first upload with the changed and new files of each later update laid over it."""
    files = {f["path"]: f for f in repo["files"]}
    for u in UPDATES:
        if u["repo_id"] == repo["repo_id"]:
            files.update({f["path"]: f for f in u["changed_files"]})
    return files


def current_head(repo: dict) -> str:
    later = [u["sha"] for u in UPDATES if u["repo_id"] == repo["repo_id"]]
    return later[-1] if later else repo["sha"]


def read(path: Path) -> str:
    return path.read_text() if path.is_file() else ""


def second_head_problems(summary: str, workplan: str, manifest: str) -> list[str]:
    """What the three texts get wrong about the mean-pooled head, against results.json and the records of tasks 2.2 and 3.1."""
    found = []
    head = QWEN["mean_pooled_head"]
    row = QWEN["comparison_rows"]["mean_pooled"]
    figures = {
        "the test count": f"{head['test']['k']} ({head['test']['k'] / head['test']['n']:.3f})",
        "the cross-validation count": f"{row['cv']['pooled']['k']:,} ({row['cv']['pooled']['accuracy']:.3f})",
        "the last-token cross-validation count": f"{QWEN['cv']['pooled']['k']:,} ({QWEN['cv']['pooled']['accuracy']:.3f})",
        "the mean-pooled cluster interval on the test split": f"{row['test']['cluster_ci'][0]:.3f} to {row['test']['cluster_ci'][1]:.3f}",
        "the per-fold counts of the mean-pooled head": ", ".join(str(x) for x in row["cv"]["per_fold_k"]),
        "the head file hash": head["sha256"],
        "the head file size": f"{head['bytes']:,} bytes",
    }
    for what, needle in figures.items():
        if needle not in summary:
            found.append(f"summary: {what} is missing: `{needle}`")
    if "post hoc" not in summary:
        found.append("summary: the mean-pooled head is not labelled post hoc")
    if "post hoc" not in workplan:
        found.append("workplan: the mean-pooled head is not labelled post hoc")
    example = next(f for f in UPDATES[-1]["changed_files"] if f["path"] == "mean_pooled_example.py")
    for where, text in (("summary", summary), ("manifest", manifest)):
        for what, needle in (("the head file hash", head["sha256"]), ("the example hash", example["sha256"])):
            if needle not in text:
                found.append(f"{where}: does not give {what} {needle}")
    new_head = UPDATES[-1]["sha"]
    if new_head not in workplan:
        found.append(f"workplan: does not give the new head {new_head} of model A")
    if f"{head['test']['k']} of {head['test']['n']}" not in workplan:
        found.append(f"workplan: does not give the mean-pooled result {head['test']['k']} of {head['test']['n']}")
    trip = MEAN_TRIP
    for what, needle in (
            ("the last-token count after the second upload", f"| Right of 200 | {trip['last_token']['right']} | {trip['mean_pooled']['right']} |"),
            ("the download time", f"{trip['downloaded']['seconds']:.1f} s"),
            ("the peak memory", f"{trip['mean_pooled']['peak_rss_mb']:,.1f} MB"),
            ("the Hetzner free space before", f"{trip['hetzner_disk_kb']['before']:,} KB"),
            ("the Hetzner free space after", f"{trip['hetzner_disk_kb']['after']:,} KB")):
        if needle not in summary:
            found.append(f"summary: {what} is missing: `{needle}`")
    if trip["last_token"]["differing_from_stored"] != 0 or trip["mean_pooled"]["differing_from_stored"] != 0 or not trip["ok"]:
        found.append("the round trip record of task 2.2 does not show 0 differing predictions for both heads")
    if [a["status"] for a in trip["anonymous"]] != [401, 401, 401]:
        found.append("the round trip record of task 2.2 does not show 401 for the three anonymous requests")
    # the Hub read that followed the upload
    stamp = HUB_READ["date"][11:16] + " UTC"
    if stamp not in summary:
        found.append(f"summary: does not give the time {stamp} of the Hub read")
    for r in HUB_READ["repos"]:
        if not r["ok"] or not r["private"]:
            found.append(f"the Hub read says {r['repo_id']} is not ok or not private")
        if r["sha"] not in summary:
            found.append(f"summary: does not give the head {r['sha']} that the Hub read found for {r['repo_id']}")
    counts = [r["hub_files"] for r in HUB_READ["repos"]]
    sizes = [r["hub_own_files"][".gitattributes"] for r in HUB_READ["repos"]]
    for needle in (f"so it lists {counts[0]}, {counts[1]} and {counts[2]} files", f"({sizes[0]:,}, {sizes[1]:,} and {sizes[2]:,} bytes)"):
        if needle not in summary:
            found.append(f"summary: the Hub's own `.gitattributes` figures are missing: `{needle}`")
    return found


def problems(summary: str, workplan: str, manifest: str) -> list[str]:
    """One sentence per thing the three texts get wrong against the records; an empty list means they agree."""
    found = []
    for repo in UPLOAD["repos"]:
        for where, text in (("summary", summary), ("workplan", workplan), ("manifest", manifest)):
            if repo["url"] not in text:
                found.append(f"{where}: does not name {repo['url']}")
        for where, text in (("summary", summary), ("manifest", manifest)):
            if current_head(repo) not in text:
                found.append(f"{where}: does not give the head {current_head(repo)} of {repo['repo_id']}")
            if current_head(repo) != repo["sha"] and repo["sha"] not in text:
                found.append(f"{where}: does not name the head {repo['sha']} of the first upload of {repo['repo_id']}")
        total = sum(f["bytes"] for f in current_files(repo).values())
        if f"{total:,}" not in summary:
            found.append(f"summary: does not give the {total:,} bytes of {repo['repo_id']}")
    for repo in MODELS:
        for where, text in (("summary", summary), ("manifest", manifest)):
            if weights_hash(repo) not in text:
                found.append(f"{where}: does not give the weights hash of {repo['repo_id']}")
    for repo in UPLOAD["repos"]:
        for f in current_files(repo).values():
            row = f"| `{f['path']}` | {f['bytes']:,} | `{f['sha256']}` |"
            if row not in summary:
                found.append(f"summary: the row of {repo['repo_id']} file {f['path']} is missing or differs: {row}")
    found += second_head_problems(summary, workplan, manifest)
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


@pytest.mark.parametrize("mutation, expected", [
    (lambda s: s.replace(UPDATES[-1]["sha"], UPDATES[-1]["sha"][:-1] + "0"), "does not give the head"),
    (lambda s: s.replace("1b154c226234295fd1d31870dab7d8ec15961043", "1b154c226234295fd1d31870dab7d8ec15961040"), "first upload"),
    (lambda s: s.replace("3,432,747,748", "3,432,747,749"), "bytes of"),
    (lambda s: s.replace("| `head_mean_pooled.safetensors` | 139,904 |", "| `head_mean_pooled.safetensors` | 139,905 |"), "head_mean_pooled.safetensors"),
    (lambda s: s.replace("1,125 (0.938)", "1,126 (0.938)"), "cross-validation count"),
    (lambda s: s.replace("192 (0.960)", "191 (0.955)"), "the test count"),
    (lambda s: s.replace("post hoc", "later"), "post hoc"),
    (lambda s: s.replace("224, 222, 225, 229, 225", "224, 222, 225, 229, 226"), "per-fold counts"),
    (lambda s: s.replace("2,548.5 MB", "2,548.6 MB"), "peak memory"),
    (lambda s: s.replace("7,569,900 KB", "7,569,901 KB"), "free space after"),
    (lambda s: s.replace("10:39 UTC", "10:40 UTC"), "time"),
    (lambda s: s.replace("so it lists 14, 17 and 5 files", "so it lists 12, 17 and 5 files"), "gitattributes"),
])
def test_a_wrong_second_head_figure_in_the_summary_is_caught(mutation, expected):
    summary = read(SUMMARY)
    changed = mutation(summary)
    assert changed != summary, "the mutation did not change the summary, so it tests nothing"
    found = problems(changed, read(WORKPLAN), read(MANIFEST))
    assert any(expected.lower() in p.lower() for p in found), found


def test_the_workplan_must_give_the_new_head_and_the_mean_pooled_result():
    workplan = read(WORKPLAN)
    assert any("new head" in p for p in problems(read(SUMMARY), workplan.replace(UPDATES[-1]["sha"], "0" * 40), read(MANIFEST)))
    assert any("mean-pooled result" in p for p in problems(read(SUMMARY), workplan.replace("192 of 200", "191 of 200"), read(MANIFEST)))


def test_the_manifest_must_give_the_new_head_and_the_two_new_file_hashes():
    manifest = read(MANIFEST)
    example = next(f for f in UPDATES[-1]["changed_files"] if f["path"] == "mean_pooled_example.py")
    found = problems(read(SUMMARY), read(WORKPLAN), manifest.replace(UPDATES[-1]["sha"], "0" * 40))
    assert any(p.startswith("manifest: does not give the head") for p in found), found
    found = problems(read(SUMMARY), read(WORKPLAN), manifest.replace(example["sha256"], "0" * 64))
    assert any("manifest: does not give the example hash" in p for p in found), found


def test_the_latest_update_is_the_one_the_hub_read_found_for_model_a():
    by = {r["target"]: r for r in HUB_READ["repos"]}
    assert by["model-qwen"]["sha"] == UPDATES[-1]["sha"] == MEAN_TRIP["head"]
    assert by["model-qwen"]["files_listed"] == len(current_files(MODELS[0])) == 13


def test_the_meanpool_plan_marks_task_3_1_done_and_the_decision_is_marked_done():
    line = next(l for l in MEAN_PLAN.read_text().splitlines() if "**3.1 Record.**" in l)
    assert line.startswith("- [x]"), line[:40]
    decision = next(l for l in PLAN.read_text().splitlines() if l.startswith("- **Model A:**"))
    assert "**Done 10 December 2026**" in decision and UPDATES[-1]["sha"] in decision, decision[:120]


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
