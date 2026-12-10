"""Task 2.2 of docs/hf_meanpool_plan.md: upload the mean-pooled head to the private repo and round trip it.

Fails at import until release/hf/meanpool_release.py exists, and the last group fails until the real run has written its
records. Groups: (1) `stage` puts the four changed or new files and the 13-file list where `publish.py --upload
--bundle .hf-upload` reads them; (2) `merge_upload` adds the run to `publish_upload.json` without touching the record of
task 3.2; (3) `anonymous_check` and `roundtrip_record` decide the acceptance criterion from the records of the parts;
(4) the command line; (5) the real records.
"""
import copy
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).parent
HF = HERE / "release" / "hf"
sys.path.insert(0, str(HF))

import meanpool_release as mr  # noqa: E402

REPO = "chelseaai/meridian-router-qwen3.5-0.8b"
WEIGHTS = "268acbe9d89c90fc7ed9688e857efe9a5e94ae6b564c8c9e94b111125f13cd4f"
OLD_HEAD, NEW_HEAD = "1b154c226234295fd1d31870dab7d8ec15961043", "a" * 40
LEAK = re.compile(r"hf_[A-Za-z0-9]{30,}|HF_TOKEN|/Users/|/root/|/home/|/private/|/tmp/")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def entry(path, data):
    return {"path": path, "bytes": len(data), "sha256": sha(data)}


# ------------------------------------------------------------------------------------------------ a small stand-in

OLD = {"README.md": b"old card", "results.json": b"{}", "model.safetensors": b"weights" * 10, "config.json": b"{}"}
NEW = {**OLD, "README.md": b"new card with the second head", "results.json": b'{"mean_pooled_head": {}}',
       "head_mean_pooled.safetensors": b"head" * 8, "mean_pooled_example.py": b"print('x')\n"}


def make_folders(tmp_path, old=OLD, new=NEW):
    """`.hf-upload/model-qwen` with the old files, `.hf-bundle/model-qwen` with the changed and new ones, and the
    Hetzner build record that lists all of the new state (weights included, as the real record does)."""
    upload, bundle = tmp_path / "up", tmp_path / "bundle"
    (upload / "model-qwen").mkdir(parents=True)
    (bundle / "model-qwen").mkdir(parents=True)
    for name, data in old.items():
        (upload / "model-qwen" / name).write_bytes(data)
    for name, data in new.items():
        if name != "model.safetensors" and name != "config.json":   # the weights and config are not rebuilt on this Mac
            (bundle / "model-qwen" / name).write_bytes(data)
    record = {"targets": {"model-qwen": {"weights": "verified", "files": [entry(n, d) for n, d in sorted(new.items())]}}}
    rec_path = tmp_path / "bundle_build.json"
    rec_path.write_text(json.dumps(record))
    return upload, bundle, rec_path


def test_stage_copies_the_changed_and_new_files_and_writes_the_list(tmp_path):
    upload, bundle, rec = make_folders(tmp_path)
    got = mr.stage(rec, bundle, upload, say=lambda s: None)
    assert got["copied"] == ["README.md", "head_mean_pooled.safetensors", "mean_pooled_example.py", "results.json"]
    assert got["kept"] == ["config.json", "model.safetensors"]
    for name, data in NEW.items():
        assert (upload / "model-qwen" / name).read_bytes() == data
    assert json.loads((upload / "model-qwen.files.json").read_text()) == [entry(n, d) for n, d in sorted(NEW.items())]


def test_stage_twice_gives_the_same_result_and_copies_nothing_the_second_time(tmp_path):
    upload, bundle, rec = make_folders(tmp_path)
    mr.stage(rec, bundle, upload, say=lambda s: None)
    before = (upload / "model-qwen.files.json").read_bytes()
    again = mr.stage(rec, bundle, upload, say=lambda s: None)
    assert again["copied"] == [] and sorted(again["kept"]) == sorted(NEW)
    assert (upload / "model-qwen.files.json").read_bytes() == before


def test_stage_refuses_a_bundle_file_that_is_not_the_one_the_build_record_hashed(tmp_path):
    upload, bundle, rec = make_folders(tmp_path)
    (bundle / "model-qwen" / "head_mean_pooled.safetensors").write_bytes(b"other bytes, other size....")
    with pytest.raises(mr.StageError, match="head_mean_pooled.safetensors.*hash"):
        mr.stage(rec, bundle, upload, say=lambda s: None)
    assert not (upload / "model-qwen" / "head_mean_pooled.safetensors").exists()      # nothing was copied
    assert not (upload / "model-qwen.files.json").exists()


def test_stage_refuses_weights_that_differ_from_the_build_record(tmp_path):
    upload, bundle, rec = make_folders(tmp_path)
    (upload / "model-qwen" / "model.safetensors").write_bytes(b"weights" * 10 + b"!")
    with pytest.raises(mr.StageError, match="model.safetensors.*not in the bundle"):
        mr.stage(rec, bundle, upload, say=lambda s: None)
    assert not (upload / "model-qwen.files.json").exists()


def test_stage_refuses_a_file_in_the_upload_folder_that_the_record_does_not_list(tmp_path):
    upload, bundle, rec = make_folders(tmp_path)
    (upload / "model-qwen" / "stray.txt").write_text("x")
    with pytest.raises(mr.StageError, match="stray.txt.*not in the build record"):
        mr.stage(rec, bundle, upload, say=lambda s: None)


def test_stage_refuses_a_record_that_did_not_verify_the_weights(tmp_path):
    upload, bundle, rec = make_folders(tmp_path)
    data = json.loads(rec.read_text())
    data["targets"]["model-qwen"]["weights"] = "skipped"
    rec.write_text(json.dumps(data))
    with pytest.raises(mr.StageError, match="weights"):
        mr.stage(rec, bundle, upload, say=lambda s: None)


def test_stage_refuses_a_missing_record_or_folder(tmp_path):
    upload, bundle, rec = make_folders(tmp_path)
    with pytest.raises(mr.StageError, match="does not exist"):
        mr.stage(tmp_path / "none.json", bundle, upload, say=lambda s: None)
    with pytest.raises(mr.StageError, match="does not exist"):
        mr.stage(rec, tmp_path / "no-bundle", upload, say=lambda s: None)


# ------------------------------------------------------------------------------------------------ the upload record

def run_record(sha_=NEW_HEAD, **over):
    files = [{**entry(n, d), "hub_size": len(d), "hub_check": "lfs-sha256" if n.endswith(".safetensors") else "git-blob-sha1",
              "match": True} for n, d in sorted(NEW.items())]
    rec = {"target": "model-qwen", "repo_id": REPO, "repo_type": "model", "url": f"https://huggingface.co/{REPO}",
           "private": True, "sha": sha_, "seconds": 30.0, "files": files, "problems": [], "ok": True,
           "commits": [{"label": "12 files", "bytes": 100, "seconds": 2.0, "new": True},
                       {"label": "model.safetensors", "bytes": 70, "seconds": 20.0, "new": False}]}
    rec.update(over)
    return {"task": "3.2 of docs/hf_release_plan.md", "date": "2026-12-10T11:00:00+00:00", "dry_run": False,
            "endpoint": "https://huggingface.co", "org": "chelseaai", "targets": ["model-qwen"], "repos": [rec],
            "error": None, "ok": True}


def base_record():
    old_files = [{**entry(n, d), "hub_size": len(d), "hub_check": "git-blob-sha1", "match": True} for n, d in sorted(OLD.items())]
    return {"task": "3.2 of docs/hf_release_plan.md", "ok": True,
            "repos": [{"target": "model-qwen", "repo_id": REPO, "sha": OLD_HEAD, "private": True, "files": old_files},
                      {"target": "model-bge", "repo_id": "chelseaai/meridian-router-bge-small", "sha": "b" * 40, "files": []}]}


def test_merge_adds_one_update_and_leaves_the_record_of_task_3_2_as_it_was():
    base = base_record()
    merged = mr.merge_upload(copy.deepcopy(base), run_record(), "publish_upload_meanpool.json")
    assert merged["repos"] == base["repos"] and merged["task"] == base["task"]
    (u,) = merged["updates"]
    assert u["task"] == mr.TASK and u["target"] == "model-qwen" and u["repo_id"] == REPO
    assert (u["previous_sha"], u["sha"]) == (OLD_HEAD, NEW_HEAD) and u["private"] is True
    assert u["record"] == "publish_upload_meanpool.json" and u["files_listed"] == u["files_matched"] == len(NEW)
    assert sorted(f["path"] for f in u["changed_files"]) == \
        ["README.md", "head_mean_pooled.safetensors", "mean_pooled_example.py", "results.json"]
    assert all(f["match"] is True for f in u["changed_files"])
    assert u["weights"] == {"path": "model.safetensors", "sha256": sha(NEW["model.safetensors"]), "new_commit": False}


def test_merge_twice_with_the_same_run_gives_the_same_record():
    once = mr.merge_upload(base_record(), run_record(), "publish_upload_meanpool.json")
    twice = mr.merge_upload(copy.deepcopy(once), run_record(), "publish_upload_meanpool.json")
    assert twice == once and len(twice["updates"]) == 1


@pytest.mark.parametrize("change,message", [
    ({"ok": False}, "did not end ok"),
    ({"private": False}, "private"),
    ({"problems": ["README.md: not on the Hub"]}, "problems"),
    ({"repo_id": "chelseaai/other"}, "model A"),
    ({"sha": OLD_HEAD}, "head did not move"),
    ({"sha": "xyz"}, "head"),
])
def test_merge_refuses_a_run_that_is_not_a_clean_private_upload_with_a_new_head(change, message):
    with pytest.raises(mr.StageError, match=message):
        mr.merge_upload(base_record(), run_record(**change), "publish_upload_meanpool.json")


def test_merge_refuses_a_run_that_committed_the_weights_again():
    run = run_record()
    run["repos"][0]["commits"][1]["new"] = True
    with pytest.raises(mr.StageError, match="weights"):
        mr.merge_upload(base_record(), run, "publish_upload_meanpool.json")


def test_merge_refuses_a_run_whose_weights_hash_differs_from_the_task_3_2_record():
    run = run_record()
    next(f for f in run["repos"][0]["files"] if f["path"] == "model.safetensors")["sha256"] = "c" * 64
    with pytest.raises(mr.StageError, match="weights"):
        mr.merge_upload(base_record(), run, "publish_upload_meanpool.json")


# ------------------------------------------------------------------------------------------------ the round trip record

def parts(**over):
    files = [{**entry(n, d), "match": True} for n, d in sorted(NEW.items())]
    p = {
        "fetch": {"command": "fetch", "ok": True, "problems": [], "private": True, "head": NEW_HEAD, "repo_id": REPO,
                  "files_listed": 13, "files_matched": 13, "files": files, "seconds": 60.0},
        "predict": {"command": "predict", "ok": True, "problems": [], "n": 200, "disagreements": 0, "max_abs_diff": 5e-6,
                    "reference_correct": 181, "files_listed": 13, "files_matched": 13, "seconds_per_message": 0.66,
                    "token_used": False, "repo_id": REPO},
        "check": {"command": "mean_pooled_check", "ok": True, "problems": [], "probe": False, "n": 200, "right": 192,
                  "expected_right": 192, "differing_from_recomputed": 0, "differing_from_stored": 0,
                  "seconds_per_message": 0.65, "peak_rss_mb": 2549.0, "files": {"listed": 13, "matched": 13},
                  "offline": True},
        "upload": {"sha": NEW_HEAD, "previous_sha": OLD_HEAD},
        "anonymous": [{"url": f"https://huggingface.co/api/models/{REPO}", "status": 401},
                      {"url": f"https://huggingface.co/{REPO}/resolve/main/head_mean_pooled.safetensors", "status": 401}],
        "disk": {"before_kb": 7570000, "after_kb": 7569990, "log": "roundtrip_model-qwen_mean_pooled_disk.log"},
    }
    p.update(over)
    return p


def test_the_record_of_a_clean_round_trip_is_ok_and_carries_both_heads():
    rec = mr.roundtrip_record(**parts())
    assert rec["ok"] is True and rec["problems"] == [] and rec["head"] == NEW_HEAD and rec["previous_head"] == OLD_HEAD
    assert rec["last_token"]["right"] == 181 and rec["last_token"]["differing_from_stored"] == 0
    assert rec["mean_pooled"]["right"] == 192 and rec["mean_pooled"]["differing_from_recomputed"] == 0
    assert rec["mean_pooled"]["differing_from_stored"] == 0 and rec["mean_pooled"]["post_hoc"] is True
    assert rec["downloaded"]["files_matched"] == rec["downloaded"]["files_listed"] == 13 and rec["private"] is True
    assert [a["status"] for a in rec["anonymous"]] == [401, 401]
    assert rec["hetzner_disk_kb"] == {"before": 7570000, "after": 7569990, "log": "roundtrip_model-qwen_mean_pooled_disk.log"}
    assert not LEAK.search(json.dumps(rec))


def mutate(path, value):
    p = parts()
    node = p
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return p


@pytest.mark.parametrize("path,value,message", [
    (("fetch", "head"), "d" * 40, "head"),
    (("fetch", "private"), False, "private"),
    (("fetch", "ok"), False, "fetch"),
    (("fetch", "files_matched"), 12, "13 files"),
    (("predict", "disagreements"), 1, "last-token"),
    (("predict", "n"), 199, "200"),
    (("predict", "reference_correct"), 180, "181"),
    (("predict", "ok"), False, "last-token"),
    (("check", "differing_from_recomputed"), 2, "mean-pooled"),
    (("check", "differing_from_stored"), 1, "mean-pooled"),
    (("check", "right"), 191, "192"),
    (("check", "n"), 5, "200"),
    (("check", "probe"), True, "probe"),
    (("check", "ok"), False, "mean-pooled"),
    (("upload", "sha"), "e" * 40, "head"),
    (("anonymous",), [{"url": "https://x", "status": 200}], "401"),
    (("anonymous",), [], "anonymous"),
    (("disk", "after_kb"), None, "disk"),
])
def test_the_record_names_each_way_the_acceptance_criterion_can_fail(path, value, message):
    rec = mr.roundtrip_record(**mutate(path, value))
    assert rec["ok"] is False
    assert any(message in p for p in rec["problems"]), rec["problems"]


def test_the_record_lists_a_different_file_between_the_two_folders():
    p = parts()
    p["predict"]["files_matched"] = 12
    rec = mr.roundtrip_record(**p)
    assert rec["ok"] is False and any("Hetzner" in x for x in rec["problems"])


def test_a_part_record_without_a_file_list_is_named_and_not_printed_as_none():
    p = parts()
    del p["check"]["files"]
    rec = mr.roundtrip_record(**p)
    assert rec["ok"] is False
    assert any("mean-pooled" in x and "does not say which files" in x for x in rec["problems"]), rec["problems"]
    assert not any("None" in x for x in rec["problems"]), rec["problems"]


def test_anonymous_check_reads_the_status_without_a_token_and_reports_a_failed_request_as_none():
    seen = []

    def fetch(url):
        seen.append(url)
        if "resolve" in url:
            raise OSError("no route")
        return 401

    got = mr.anonymous_check(REPO, ["head_mean_pooled.safetensors"], fetch=fetch)
    assert [g["status"] for g in got] == [401, None] and all(u.startswith("https://huggingface.co/") for u in seen)
    assert got[1]["error"] == "OSError"


def test_the_real_anonymous_fetch_sends_no_authorization_header(monkeypatch):
    sent = {}

    class Resp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        sent["headers"] = {k.lower(): v for k, v in req.header_items()}
        sent["method"] = req.get_method()
        return Resp()

    monkeypatch.setattr(mr.urllib.request, "urlopen", fake_urlopen)
    assert mr.anonymous_status("https://huggingface.co/x") == 200
    assert "authorization" not in sent["headers"] and sent["method"] == "GET"


def test_an_http_error_status_is_returned_as_the_status():
    def fake_urlopen(req, timeout=None):
        raise mr.urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, None)

    import unittest.mock as m
    with m.patch.object(mr.urllib.request, "urlopen", fake_urlopen):
        assert mr.anonymous_status("https://huggingface.co/x") == 401


def test_anonymous_status_refuses_a_url_that_is_not_https():
    with pytest.raises(ValueError, match="https"):
        mr.anonymous_status("http://huggingface.co/x")


DISK_TEXT = """# df on hetzner-server
BEFORE 2026-12-10T10:00:00Z
Filesystem      Size  Used Avail Use% Mounted on
/dev/sda1        38G   29G  7.3G  80% /
/dev/sda1       39037036 29822308 7570008  80% /

AFTER 2026-12-10T10:20:00Z (rm -rf of the scratch folders)
Filesystem      Size  Used Avail Use% Mounted on
/dev/sda1        38G   29G  7.3G  80% /
/dev/sda1       39037036 29822340 7569976  80% /
"""


def test_parse_disk_log_reads_the_kilobyte_rows_and_skips_the_human_readable_ones():
    assert mr.parse_disk_log(DISK_TEXT) == (7570008, 7569976)


@pytest.mark.parametrize("text", ["", "BEFORE x\n/dev/sda1 1 2 3 4 /\n", DISK_TEXT.split("AFTER")[0] + "AFTER\nnothing here\n"])
def test_parse_disk_log_refuses_a_log_without_both_readings(text):
    with pytest.raises(ValueError, match="BEFORE and an AFTER"):
        mr.parse_disk_log(text)


# ------------------------------------------------------------------------------------------------ the command line

def cli(*args):
    return subprocess.run([sys.executable, str(HF / "meanpool_release.py"), *map(str, args)], capture_output=True, text=True,
                          timeout=120, cwd=HERE)


def test_cli_stage_with_a_missing_record_exits_1_and_names_the_file(tmp_path):
    out = cli("stage", "--build-record", tmp_path / "none.json", "--bundle", tmp_path, "--upload", tmp_path)
    assert out.returncode == 1 and "does not exist" in out.stderr and not LEAK.search(out.stderr.replace(str(tmp_path), ""))


def test_cli_without_a_command_exits_2():
    assert cli().returncode == 2


def test_cli_stage_end_to_end_on_the_stand_in(tmp_path):
    upload, bundle, rec = make_folders(tmp_path)
    out = cli("stage", "--build-record", rec, "--bundle", bundle, "--upload", upload)
    assert out.returncode == 0, out.stderr
    assert "copied 4" in out.stdout and "kept 2" in out.stdout


def test_cli_merge_upload_end_to_end_on_the_stand_in(tmp_path):
    base, run = tmp_path / "publish_upload.json", tmp_path / "publish_upload_meanpool.json"
    base.write_text(json.dumps(base_record()))
    run.write_text(json.dumps(run_record()))
    out = cli("merge-upload", "--base", base, "--run", run)
    assert out.returncode == 0, out.stderr
    assert json.loads(base.read_text())["updates"][0]["sha"] == NEW_HEAD
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(run_record(private=False)))
    out = cli("merge-upload", "--base", base, "--run", bad)
    assert out.returncode == 1 and "private" in out.stderr


# ------------------------------------------------------------------------------------------------ the real records
# These fail until the run of task 2.2 has written them.

UPLOAD_RUN, UPLOAD_LOG = HF / "publish_upload_meanpool.json", HF / "publish_upload_meanpool.log"
TRIP, TRIP_LOG = HF / "roundtrip_model-qwen_mean_pooled.json", HF / "roundtrip_model-qwen_mean_pooled.log"
DISK = HF / "roundtrip_model-qwen_mean_pooled_disk.log"
PARTS = ["fetch", "predict", "check"]


def read(path):
    return json.loads(path.read_text())


def test_the_expected_counts_are_the_ones_in_results_json():
    results = read(HF / "qwen" / "results.json")
    assert results["test"]["k"] == mr.EXPECTED_LAST_TOKEN == 181
    assert results["comparison_rows"]["mean_pooled"]["test"]["k"] == mr.EXPECTED_MEAN_POOLED == 192


def test_the_real_upload_run_is_private_matched_and_left_the_weights_alone():
    run = read(UPLOAD_RUN)
    (r,) = run["repos"]
    assert run["ok"] is True and run["targets"] == ["model-qwen"] and r["repo_id"] == REPO and r["private"] is True
    assert r["ok"] is True and r["problems"] == [] and len(r["files"]) == 13 and all(f["match"] for f in r["files"])
    assert len(r["sha"]) == 40 and r["sha"] != OLD_HEAD
    w = next(f for f in r["files"] if f["path"] == "model.safetensors")
    assert w["sha256"] == WEIGHTS and w["hub_check"] == "lfs-sha256" and w["bytes"] == 3412035064
    assert [c["new"] for c in r["commits"] if c["label"] == "model.safetensors"] == [False]
    assert any(c["new"] for c in r["commits"] if c["label"] != "model.safetensors")


def test_the_real_upload_run_has_the_hashes_of_the_four_changed_files():
    (r,) = read(UPLOAD_RUN)["repos"]
    got = {f["path"]: f["sha256"] for f in r["files"]}
    built = {f["path"]: f["sha256"] for f in read(HF / "qwen" / "bundle_build.json")["targets"]["model-qwen"]["files"]}
    assert got == built
    results = read(HF / "qwen" / "results.json")
    assert got["head_mean_pooled.safetensors"] == results["mean_pooled_head"]["sha256"]
    assert got["mean_pooled_example.py"] == sha((HF / "qwen" / "mean_pooled_example.py").read_bytes())


def test_the_real_upload_log_and_record_hold_no_token_or_local_path():
    for path in (UPLOAD_RUN, UPLOAD_LOG):
        assert not LEAK.search(path.read_text()), path.name
    assert "upload: ok" in UPLOAD_LOG.read_text() and "private: yes" in UPLOAD_LOG.read_text()


def test_publish_upload_json_names_the_new_head_and_keeps_the_record_of_task_3_2():
    data = read(HF / "publish_upload.json")
    first = read(HF / "publish_upload_first.json")
    assert [r["sha"] for r in data["repos"]] == [r["sha"] for r in first["repos"]] and data["repos"][0]["sha"] == OLD_HEAD
    (u,) = data["updates"]
    (r,) = read(UPLOAD_RUN)["repos"]
    assert u["sha"] == r["sha"] and u["previous_sha"] == OLD_HEAD and u["record"] == UPLOAD_RUN.name
    assert u["files_matched"] == u["files_listed"] == 13 and u["private"] is True
    assert {f["path"] for f in u["changed_files"]} == {"README.md", "results.json", "head_mean_pooled.safetensors",
                                                       "mean_pooled_example.py"}
    assert u["weights"]["sha256"] == WEIGHTS and u["weights"]["new_commit"] is False


def test_the_staged_list_is_the_13_files_of_the_hetzner_rebuild():
    listing = HERE / ".hf-upload" / "model-qwen.files.json"
    if not listing.exists():
        pytest.skip(".hf-upload is git-ignored and exists only where the bundle was assembled")
    built = read(HF / "qwen" / "bundle_build.json")["targets"]["model-qwen"]["files"]
    assert read(listing) == built


def test_the_round_trip_record_shows_both_heads_with_0_of_200_differing():
    rec = read(TRIP)
    assert rec["task"] == mr.TASK and rec["ok"] is True and rec["problems"] == [] and rec["private"] is True
    assert rec["repo_id"] == REPO and len(rec["head"]) == 40 and rec["previous_head"] == OLD_HEAD
    assert rec["head"] == read(UPLOAD_RUN)["repos"][0]["sha"]
    lt, mp = rec["last_token"], rec["mean_pooled"]
    assert (lt["n"], lt["right"], lt["differing_from_stored"]) == (200, 181, 0) and lt["max_abs_diff"] <= 1e-3
    assert (mp["n"], mp["right"], mp["differing_from_stored"], mp["differing_from_recomputed"]) == (200, 192, 0, 0)
    assert mp["post_hoc"] is True and lt["token_used"] is False
    assert rec["downloaded"]["files_matched"] == rec["downloaded"]["files_listed"] == 13
    assert [a["status"] for a in rec["anonymous"]] == [401] * len(rec["anonymous"]) and len(rec["anonymous"]) >= 3
    assert rec["hetzner_disk_kb"]["before"] >= 5 * 1024 * 1024 and rec["hetzner_disk_kb"]["after"] >= rec["hetzner_disk_kb"]["before"] - 1024


def test_the_round_trip_parts_are_the_records_the_combined_one_was_built_from():
    rec = read(TRIP)
    fetch = read(HF / "roundtrip_model-qwen_mean_pooled_fetch.json")
    predict = read(HF / "roundtrip_model-qwen_mean_pooled_predict.json")
    check = read(HF / "roundtrip_model-qwen_mean_pooled_check.json")
    assert fetch["head"] == rec["head"] and fetch["files_matched"] == 13 and fetch["ok"] is True
    assert predict["disagreements"] == 0 and predict["n"] == 200 and predict["reference_correct"] == 181 and predict["ok"] is True
    assert check["right"] == 192 and check["differing_from_stored"] == 0 and check["probe"] is False and check["ok"] is True
    again = mr.roundtrip_record(fetch=fetch, predict=predict, check=check, upload=rec["upload"], anonymous=rec["anonymous"],
                                disk={"before_kb": rec["hetzner_disk_kb"]["before"], "after_kb": rec["hetzner_disk_kb"]["after"],
                                      "log": rec["hetzner_disk_kb"]["log"]}, date=rec["date"])
    assert again == rec


def test_the_round_trip_records_and_logs_hold_no_token_or_local_path():
    names = ["", "_fetch", "_predict", "_check"]
    for n in names:
        for ext in ("json", "log"):
            path = HF / f"roundtrip_model-qwen_mean_pooled{n}.{ext}"
            assert path.is_file(), path.name
            assert not LEAK.search(path.read_text()), path.name
    assert not LEAK.search(DISK.read_text().replace("/root/hf-release-scratch", "<scratch>"))


def test_the_round_trip_log_has_one_flushed_progress_line_per_20_messages_for_each_head():
    assert len(re.findall(r"^single +\d+/200", (HF / "roundtrip_model-qwen_mean_pooled_predict.log").read_text(), re.M)) == 10
    assert len(re.findall(r"^check: \d+/200 messages", (HF / "roundtrip_model-qwen_mean_pooled_check.log").read_text(), re.M)) == 10


def test_the_disk_log_has_a_before_and_an_after_reading_and_names_the_removed_folders():
    text = DISK.read_text()
    assert "BEFORE" in text and "AFTER" in text and text.count("/dev/sda1") >= 4 and "rm -rf" in text


def test_cli_record_end_to_end_on_the_stand_in_and_a_failed_part_exits_1(tmp_path):
    p = parts()
    base = tmp_path / "publish_upload.json"
    run = tmp_path / "publish_upload_meanpool.json"
    base.write_text(json.dumps(mr.merge_upload(base_record(), run_record(), run.name)))
    run.write_text(json.dumps(run_record()))
    for name in ("fetch", "predict", "check", "anonymous"):
        (tmp_path / f"{name}.json").write_text(json.dumps(p[name]))
    (tmp_path / "disk.log").write_text(DISK_TEXT)
    args = ["record", "--fetch", tmp_path / "fetch.json", "--predict", tmp_path / "predict.json",
            "--check", tmp_path / "check.json", "--upload-run", run, "--upload-base", base,
            "--anonymous", tmp_path / "anonymous.json", "--disk-log", tmp_path / "disk.log", "--out", tmp_path / "out.json"]
    out = cli(*args)
    assert out.returncode == 0, out.stderr
    rec = json.loads((tmp_path / "out.json").read_text())
    assert rec["ok"] is True and rec["head"] == NEW_HEAD and rec["upload"]["record"] == run.name
    bad = dict(p["check"], differing_from_stored=3)
    (tmp_path / "check.json").write_text(json.dumps(bad))
    out = cli(*args)
    assert out.returncode == 1 and "mean-pooled" in out.stderr
    assert json.loads((tmp_path / "out.json").read_text())["ok"] is False
    out = cli(*[a if a != tmp_path / "check.json" else tmp_path / "missing.json" for a in args])
    assert out.returncode == 1 and "does not exist" in out.stderr


def test_the_plan_marks_task_2_2_done_and_names_the_new_head_and_the_two_counts():
    lines = (HERE / "docs" / "hf_meanpool_plan.md").read_text().splitlines()
    i = next(n for n, l in enumerate(lines) if l.startswith("- [") and "**2.2 " in l)
    assert lines[i].startswith("- [x]")
    block = "\n".join(lines[i:next((n for n in range(i + 1, len(lines)) if lines[n].startswith(("- [", "## "))), len(lines))])
    head = read(UPLOAD_RUN)["repos"][0]["sha"]
    assert head in block and "181 of 200" in block and "192 of 200" in block and "post hoc" in block
    assert "401" in block and "updates[0].sha" in block
