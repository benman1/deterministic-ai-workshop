"""Task 3.2 of docs/hf_release_plan.md: `release/hf/publish.py --upload`, the private upload of the three repositories.

The tests run the upload against an in-memory Hub (`FakeHub`) that keeps what is committed, answers `repo_info` the way
the real one does (a size for every file, an `lfs.sha256` for large and binary files, a git blob id for the rest, and the
`.gitattributes` file that the Hub writes on creation) and can be told to misbehave: keep a repository public, drop a
file, corrupt a file, refuse a commit. The sign-in check (`whoami`) goes to the small localhost server of
`test_hf_publish.py`. Nothing here touches the real Hub; the last group reads the record of the real run."""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).parent
HF = HERE / "release" / "hf"
sys.path.insert(0, str(HF))

import publish as pub  # noqa: E402
from test_hf_publish import (BAD, GOOD, LEAK, READ_ONLY, Handler, base, env_file, reset_server)  # noqa: E402,F401

ORG = "chelseaai"
REPO_IDS = {"model-qwen": "chelseaai/meridian-router-qwen3.5-0.8b",
            "model-bge": "chelseaai/meridian-router-bge-small",
            "dataset": "chelseaai/meridian-triage"}
LOCAL_PATH = re.compile(r"/Users/|/root/|/home/|/private/|/tmp/")


# ------------------------------------------------------------------------------------------------------ fixtures

def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


FILES = {  # a small bundle of each shape: nested path, binary weights, text, a large file
    "model-bge": {"README.md": b"# card\n", "config.json": b'{"a": 1}\n', "1_Pooling/config.json": b'{"p": 1}\n',
                  "model.safetensors": b"W" * 5000},
    "dataset": {"README.md": b"# data\n", "train.jsonl": b'{"id": 1}\n' * 20, "test.jsonl": b'{"id": 2}\n' * 5},
    "model-qwen": {"README.md": b"# qwen\n", "config.json": b'{"q": 1}\n', "model.safetensors": b"Q" * 9000,
                   "results_intervals.png": b"\x89PNG" + b"\0" * 100},
}


def make_bundle(root: Path, targets=("model-bge", "dataset", "model-qwen")) -> Path:
    """`root/<target>/...` and `root/<target>.files.json`, the layout `build_bundle.py` writes."""
    for t in targets:
        listing = []
        for rel, data in FILES[t].items():
            p = root / t / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            listing.append({"path": rel, "bytes": len(data), "sha256": sha256(data)})
        (root / f"{t}.files.json").write_text(json.dumps(sorted(listing, key=lambda f: f["path"]), indent=2) + "\n")
    return root


class FakeHub:
    """The parts of `HfApi` that the upload calls, with a switch for each way the real Hub can disappoint."""

    def __init__(self, public=(), drop=(), corrupt=(), fail_commit=None, existing=None):
        self.repos = dict(existing or {})
        self.calls = []
        self.public, self.drop, self.corrupt, self.fail_commit = set(public), set(drop), set(corrupt), fail_commit
        self.commits = 0

    def create_repo(self, repo_id, repo_type="model", private=None, exist_ok=False, **kw):
        self.calls.append(("create_repo", repo_id, repo_type, private, exist_ok))
        key = (repo_type, repo_id)
        if key in self.repos:
            if not exist_ok:
                raise RuntimeError("409 repository exists")
            return f"https://huggingface.co/{repo_id}"
        self.repos[key] = {"private": False if repo_id in self.public else bool(private), "sha": "c0",
                           "files": {".gitattributes": b"*.safetensors filter=lfs diff=lfs merge=lfs -text\n"}}
        return f"https://huggingface.co/{repo_id}"

    def create_commit(self, repo_id, operations, commit_message, repo_type="model", **kw):
        self.calls.append(("create_commit", repo_id, [op.path_in_repo for op in operations], commit_message))
        if self.fail_commit:
            raise self.fail_commit
        repo, changed = self.repos[(repo_type, repo_id)], False
        for op in operations:
            if op.path_in_repo in self.drop:
                continue
            data = Path(op.path_or_fileobj).read_bytes()
            if op.path_in_repo in self.corrupt:
                data = data[:-1] + bytes([data[-1] ^ 1])
            if repo["files"].get(op.path_in_repo) != data:
                repo["files"][op.path_in_repo] = data
                changed = True
        if changed:
            self.commits += 1
            repo["sha"] = f"c{self.commits}"
        return SimpleNamespace(oid=repo["sha"])

    def repo_info(self, repo_id, repo_type="model", files_metadata=False, **kw):
        self.calls.append(("repo_info", repo_id, repo_type, files_metadata))
        repo = self.repos[(repo_type, repo_id)]
        siblings = []
        for name, data in repo["files"].items():
            big = name.endswith((".safetensors", ".png")) or len(data) > 10_000_000
            siblings.append(SimpleNamespace(
                rfilename=name, size=len(data) if files_metadata else None,
                blob_id=git_sha1(data) if files_metadata and not big else "pointer",
                lfs=SimpleNamespace(sha256=sha256(data), size=len(data)) if files_metadata and big else None))
        return SimpleNamespace(id=repo_id, private=repo["private"], sha=repo["sha"], siblings=siblings)


def listing_of(bundle, target):
    return pub.load_listing(bundle / f"{target}.files.json")


def lines():
    out = []
    return out, out.append


# ------------------------------------------------------------------------------------------ the file lists

def test_load_listing_reads_the_files_the_builder_wrote(tmp_path):
    bundle = make_bundle(tmp_path)
    got = listing_of(bundle, "model-bge")
    assert [f["path"] for f in got] == ["1_Pooling/config.json", "README.md", "config.json", "model.safetensors"]
    assert got[-1]["bytes"] == 5000 and got[-1]["sha256"] == sha256(b"W" * 5000)


@pytest.mark.parametrize("text,fragment", [
    ("not json", "not valid JSON"),
    ("{}", "list"),
    ("[]", "no files"),
    ('[{"path": "a", "bytes": 1}]', "sha256"),
    ('[{"path": "a", "bytes": -1, "sha256": "' + "0" * 64 + '"}]', "bytes"),
    ('[{"path": "a", "bytes": 1, "sha256": "xyz"}]', "sha256"),
    ('[{"path": "/etc/passwd", "bytes": 1, "sha256": "' + "0" * 64 + '"}]', "path"),
    ('[{"path": "../up", "bytes": 1, "sha256": "' + "0" * 64 + '"}]', "path"),
    ('[{"path": "a\\\\b", "bytes": 1, "sha256": "' + "0" * 64 + '"}]', "path"),
    ('[{"path": "a", "bytes": 1, "sha256": "' + "0" * 64 + '"}, {"path": "a", "bytes": 2, "sha256": "' + "1" * 64 + '"}]', "twice"),
    ('["a"]', "entry"),
])
def test_load_listing_refuses_a_bad_list_and_names_the_problem(tmp_path, text, fragment):
    p = tmp_path / "x.files.json"
    p.write_text(text)
    with pytest.raises(pub.PublishError) as e:
        pub.load_listing(p)
    assert fragment in str(e.value)


def test_load_listing_names_the_missing_file(tmp_path):
    with pytest.raises(pub.PublishError) as e:
        pub.load_listing(tmp_path / "absent.files.json")
    assert "absent.files.json" in str(e.value)


# ------------------------------------------------------------------------------------------ the local check

def test_check_local_passes_for_the_bundle_as_built(tmp_path):
    bundle = make_bundle(tmp_path)
    for t in FILES:
        assert pub.check_local(bundle / t, listing_of(bundle, t)) == []


def test_check_local_names_a_missing_file(tmp_path):
    bundle = make_bundle(tmp_path)
    (bundle / "model-bge" / "config.json").unlink()
    problems = pub.check_local(bundle / "model-bge", listing_of(bundle, "model-bge"))
    assert len(problems) == 1 and "config.json" in problems[0] and "missing" in problems[0]


def test_check_local_names_a_file_of_the_wrong_size(tmp_path):
    bundle = make_bundle(tmp_path)
    p = bundle / "model-bge" / "model.safetensors"
    p.write_bytes(p.read_bytes() + b"x")
    problems = pub.check_local(bundle / "model-bge", listing_of(bundle, "model-bge"))
    assert len(problems) == 1 and "model.safetensors" in problems[0] and "5001" in problems[0] and "5000" in problems[0]


def test_check_local_names_a_file_with_the_same_size_and_another_hash(tmp_path):
    bundle = make_bundle(tmp_path)
    p = bundle / "model-bge" / "model.safetensors"
    p.write_bytes(b"X" + p.read_bytes()[1:])
    problems = pub.check_local(bundle / "model-bge", listing_of(bundle, "model-bge"))
    assert len(problems) == 1 and "model.safetensors" in problems[0] and "sha256" in problems[0]


def test_check_local_refuses_a_file_that_is_not_in_the_list(tmp_path):
    bundle = make_bundle(tmp_path)
    (bundle / "model-bge" / "notes.txt").write_text("stray")
    (bundle / "model-bge" / "1_Pooling" / ".DS_Store").write_bytes(b"\0")
    problems = pub.check_local(bundle / "model-bge", listing_of(bundle, "model-bge"))
    assert len(problems) == 2 and all("not in the list" in p for p in problems)
    assert any("notes.txt" in p for p in problems) and any(".DS_Store" in p for p in problems)


def test_check_local_names_a_missing_folder(tmp_path):
    bundle = make_bundle(tmp_path)
    problems = pub.check_local(bundle / "absent", listing_of(bundle, "model-bge"))
    assert problems and "absent" in problems[0]


# ------------------------------------------------------------------------------------- the check against the Hub

def sib(name, data, big=False, size=None, blob=None, lfs_sha=None):
    return SimpleNamespace(rfilename=name, size=len(data) if size is None else size,
                           blob_id=blob or ("pointer" if big else git_sha1(data)),
                           lfs=SimpleNamespace(sha256=lfs_sha or sha256(data), size=len(data)) if big else None)


def one_file_listing(tmp_path, name="a.json", data=b"hello\n"):
    (tmp_path / name).write_bytes(data)
    return [{"path": name, "bytes": len(data), "sha256": sha256(data)}]


def test_compare_remote_matches_a_text_file_by_git_blob_id_and_a_large_file_by_sha256(tmp_path):
    listing = one_file_listing(tmp_path) + one_file_listing(tmp_path, "w.safetensors", b"\1" * 50)
    siblings = [sib("a.json", b"hello\n"), sib("w.safetensors", b"\1" * 50, big=True), sib(".gitattributes", b"x")]
    rows, problems = pub.compare_remote(listing, siblings, tmp_path)
    assert problems == [] and [r["hub_check"] for r in rows] == ["git-blob-sha1", "lfs-sha256"] and all(r["match"] for r in rows)


def test_compare_remote_names_a_file_the_hub_does_not_list(tmp_path):
    rows, problems = pub.compare_remote(one_file_listing(tmp_path), [], tmp_path)
    assert len(problems) == 1 and "a.json" in problems[0] and "not on the Hub" in problems[0] and rows[0]["match"] is False


def test_compare_remote_names_a_file_with_another_size(tmp_path):
    _, problems = pub.compare_remote(one_file_listing(tmp_path), [sib("a.json", b"hello\n", size=5)], tmp_path)
    assert len(problems) == 1 and "size" in problems[0] and "5" in problems[0] and "6" in problems[0]


def test_compare_remote_names_a_large_file_with_another_hash(tmp_path):
    listing = one_file_listing(tmp_path, "w.safetensors", b"\1" * 50)
    _, problems = pub.compare_remote(listing, [sib("w.safetensors", b"\1" * 50, big=True, lfs_sha="0" * 64)], tmp_path)
    assert len(problems) == 1 and "sha256" in problems[0]


def test_compare_remote_names_a_text_file_with_another_blob_id(tmp_path):
    _, problems = pub.compare_remote(one_file_listing(tmp_path), [sib("a.json", b"hello\n", blob="1" * 40)], tmp_path)
    assert len(problems) == 1 and "blob" in problems[0]


def test_compare_remote_refuses_a_file_on_the_hub_that_the_list_does_not_have(tmp_path):
    siblings = [sib("a.json", b"hello\n"), sib("surprise.bin", b"?")]
    _, problems = pub.compare_remote(one_file_listing(tmp_path), siblings, tmp_path)
    assert len(problems) == 1 and "surprise.bin" in problems[0]


def test_compare_remote_without_sizes_fails_instead_of_passing(tmp_path):
    """A listing from a call made without `files_metadata=True` has no sizes: that is not a match."""
    _, problems = pub.compare_remote(one_file_listing(tmp_path), [sib("a.json", b"hello\n", size=0)], tmp_path)
    assert problems
    s = sib("a.json", b"hello\n")
    s.size = None
    _, problems = pub.compare_remote(one_file_listing(tmp_path), [s], tmp_path)
    assert problems and "size" in problems[0]


# ------------------------------------------------------------------------------------ one repository, in memory

def go(tmp_path, target="model-bge", hub=None, **kw):
    bundle = make_bundle(tmp_path / "b")
    hub = hub or FakeHub()
    out, say = lines()
    rec = pub.upload_target(hub, ORG, target, bundle / target, listing_of(bundle, target), say=say, heartbeat=0, **kw)
    return hub, rec, out


@pytest.mark.parametrize("target,rtype", [("model-bge", "model"), ("model-qwen", "model"), ("dataset", "dataset")])
def test_a_target_goes_to_a_private_repo_of_the_right_name_and_type(tmp_path, target, rtype):
    hub, rec, _ = go(tmp_path, target)
    assert hub.calls[0] == ("create_repo", REPO_IDS[target], rtype, True, True)
    assert rec["repo_id"] == REPO_IDS[target] and rec["repo_type"] == rtype and rec["private"] is True
    assert rec["ok"] is True and rec["problems"] == [] and rec["url"].endswith(REPO_IDS[target] if rtype == "model" else "datasets/" + REPO_IDS[target])


def test_every_file_is_on_the_hub_and_checked_by_hash(tmp_path):
    hub, rec, _ = go(tmp_path, "model-bge")
    stored = hub.repos[("model", REPO_IDS["model-bge"])]["files"]
    assert {k: v for k, v in stored.items() if k != ".gitattributes"} == FILES["model-bge"]
    assert [f["path"] for f in rec["files"]] == sorted(FILES["model-bge"]) and all(f["match"] for f in rec["files"])
    assert {f["path"]: f["hub_check"] for f in rec["files"]}["model.safetensors"] == "lfs-sha256"


def test_the_hub_is_asked_for_file_sizes_and_hashes(tmp_path):
    hub, _, _ = go(tmp_path, "model-bge")
    assert ("repo_info", REPO_IDS["model-bge"], "model", True) in hub.calls


def test_a_repo_that_is_already_public_is_refused_before_any_file_goes_up(tmp_path):
    hub = FakeHub(public={REPO_IDS["model-bge"]})
    _, rec, _ = go(tmp_path, "model-bge", hub=hub)
    assert rec["ok"] is False and rec["private"] is False and any("public" in p for p in rec["problems"])
    assert not [c for c in hub.calls if c[0] == "create_commit"], "nothing may be uploaded to a public repo"


def test_large_files_get_a_commit_each_and_the_small_ones_share_one(tmp_path, monkeypatch):
    monkeypatch.setattr(pub, "LARGE_FILE", 1000)
    hub, rec, _ = go(tmp_path, "model-qwen")
    commits = [c for c in hub.calls if c[0] == "create_commit"]
    assert sorted(c[2] for c in commits) == [["README.md", "config.json", "results_intervals.png"], ["model.safetensors"]]
    assert rec["ok"] is True


def test_the_record_lists_each_commit_as_new_on_a_first_run(tmp_path, monkeypatch):
    monkeypatch.setattr(pub, "LARGE_FILE", 1000)
    _, rec, _ = go(tmp_path, "model-qwen")
    small = sum(len(FILES["model-qwen"][n]) for n in ("README.md", "config.json", "results_intervals.png"))
    assert [(c["label"], c["bytes"], c["new"]) for c in rec["commits"]] == [("3 files", small, True), ("model.safetensors", 9000, True)]


def test_the_log_has_a_line_for_each_commit_and_one_for_the_check_and_no_local_path(tmp_path, monkeypatch):
    monkeypatch.setattr(pub, "LARGE_FILE", 1000)
    _, _, out = go(tmp_path, "model-qwen")
    text = "\n".join(out)
    assert "create " + REPO_IDS["model-qwen"] in text and "private" in text
    assert text.count("committed") == 2 and "model.safetensors" in text and "9000" in text
    assert "4 of 4 files match" in text
    assert not LOCAL_PATH.search(text) and not LEAK.search(text)


def test_a_second_run_changes_nothing_and_still_passes(tmp_path):
    bundle = make_bundle(tmp_path / "b")
    hub = FakeHub()
    out, say = lines()
    for _ in range(2):
        rec = pub.upload_target(hub, ORG, "dataset", bundle / "dataset", listing_of(bundle, "dataset"), say=say, heartbeat=0)
        assert rec["ok"] is True
    assert hub.commits == 1, "the second run must not add a commit"
    assert [c["new"] for c in rec["commits"]] == [False], "the record must say the second run changed nothing"
    text = "\n".join(out)
    assert text.count("committed") == 1 and text.count("unchanged") == 1, "a skipped empty commit is not 'committed'"
    assert [c for c in hub.calls if c[0] == "create_repo"] == [("create_repo", REPO_IDS["dataset"], "dataset", True, True)] * 2


def test_a_file_the_hub_silently_drops_fails_the_check_and_is_named(tmp_path):
    _, rec, _ = go(tmp_path, "model-bge", hub=FakeHub(drop={"config.json"}))
    assert rec["ok"] is False and any("config.json" in p and "not on the Hub" in p for p in rec["problems"])
    assert {f["path"]: f["match"] for f in rec["files"]}["config.json"] is False


@pytest.mark.parametrize("name", ["model.safetensors", "config.json"])
def test_a_file_the_hub_corrupts_fails_the_check_whether_it_is_large_or_small(tmp_path, name):
    _, rec, _ = go(tmp_path, "model-bge", hub=FakeHub(corrupt={name}))
    assert rec["ok"] is False and any(name in p for p in rec["problems"])


def test_a_refused_commit_is_reported_with_the_file_and_the_token_scrubbed(tmp_path):
    hub = FakeHub(fail_commit=RuntimeError(f"403 Forbidden for {GOOD}"))
    with pytest.raises(pub.PublishError) as e:
        go(tmp_path, "dataset", hub=hub, token=GOOD)
    msg = str(e.value)
    assert "403" in msg and "dataset" in msg and GOOD not in msg and not LEAK.search(msg)


def test_an_unexpected_file_on_the_hub_is_a_problem(tmp_path):
    hub = FakeHub()
    hub.create_repo(REPO_IDS["dataset"], "dataset", True, True)
    hub.repos[("dataset", REPO_IDS["dataset"])]["files"]["old_upload.bin"] = b"x"
    _, rec, _ = go(tmp_path, "dataset", hub=hub)
    assert rec["ok"] is False and any("old_upload.bin" in p for p in rec["problems"])


def test_the_record_of_a_target_holds_no_local_path_and_no_token(tmp_path):
    _, rec, _ = go(tmp_path, "model-bge", token=GOOD)
    text = json.dumps(rec)
    assert not LOCAL_PATH.search(text) and not LEAK.search(text) and GOOD not in text


# --------------------------------------------------------------------------------------------- the script

def run_main(argv, environ=None, hub=None):
    hub = hub if hub is not None else FakeHub()
    code = pub.main(argv, environ={} if environ is None else environ, api_factory=lambda endpoint, token: hub)
    return code, hub


def upload_args(base_url, bundle, tmp_path, *more, token=GOOD):
    path = env_file(tmp_path, f"{pub.TOKEN_VARIABLE}={token}\n")
    return ["--upload", "--bundle", str(bundle), "--endpoint", base_url, "--env-file", str(path), *more]


def test_the_whole_upload_creates_three_private_repos_and_writes_a_record(base, tmp_path, capsys):
    bundle = make_bundle(tmp_path / "b")
    record = tmp_path / "record.json"
    code, hub = run_main(upload_args(base, bundle, tmp_path, "--json", str(record)))
    out = capsys.readouterr()
    assert code == 0, out
    assert sorted(k[1] for k in hub.repos) == sorted(REPO_IDS.values())
    assert all(r["private"] for r in hub.repos.values())
    data = json.loads(record.read_text())
    assert data["ok"] is True and data["task"].startswith("3.2") and data["dry_run"] is False
    assert [r["repo_id"] for r in data["repos"]] == [REPO_IDS[t] for t in ("model-qwen", "model-bge", "dataset")]
    assert all(r["private"] is True and r["ok"] is True for r in data["repos"])
    text = out.out + out.err + record.read_text()
    assert GOOD not in text and not LEAK.search(text) and not LOCAL_PATH.search(text) and pub.TOKEN_VARIABLE not in record.read_text()
    assert "upload: ok" in out.out


def test_only_limits_the_run_to_the_named_targets(base, tmp_path):
    bundle = make_bundle(tmp_path / "b")
    code, hub = run_main(upload_args(base, bundle, tmp_path, "--only", "dataset"))
    assert code == 0 and [k[1] for k in hub.repos] == [REPO_IDS["dataset"]]


def test_an_unknown_target_is_a_usage_error_and_contacts_nobody(base, tmp_path, capsys):
    bundle = make_bundle(tmp_path / "b")
    with pytest.raises(SystemExit) as e:
        run_main(upload_args(base, bundle, tmp_path, "--only", "space"))
    assert e.value.code == 2 and Handler.seen == []


def test_a_target_without_its_folder_fails_before_any_request(base, tmp_path, capsys):
    bundle = make_bundle(tmp_path / "b", targets=("model-bge", "dataset"))
    code, hub = run_main(upload_args(base, bundle, tmp_path))
    err = capsys.readouterr().err
    assert code == 1 and "model-qwen" in err and Handler.seen == [] and hub.calls == []


def test_a_changed_file_fails_before_any_request_and_names_it(base, tmp_path, capsys):
    bundle = make_bundle(tmp_path / "b")
    p = bundle / "dataset" / "train.jsonl"
    p.write_bytes(p.read_bytes() + b"x")
    code, hub = run_main(upload_args(base, bundle, tmp_path))
    err = capsys.readouterr().err
    assert code == 1 and "train.jsonl" in err and Handler.seen == [] and hub.calls == []


def test_a_read_only_token_stops_after_the_sign_in_check_and_creates_nothing(base, tmp_path, capsys):
    bundle = make_bundle(tmp_path / "b")
    code, hub = run_main(upload_args(base, bundle, tmp_path, token=READ_ONLY))
    out = capsys.readouterr()
    assert code == 1 and "write: no" in out.out and hub.calls == []


def test_a_rejected_token_stops_with_a_clear_message_and_creates_nothing(base, tmp_path, capsys):
    bundle = make_bundle(tmp_path / "b")
    code, hub = run_main(upload_args(base, bundle, tmp_path, token=BAD))
    out = capsys.readouterr()
    assert code == 1 and "rejected" in out.err and hub.calls == [] and BAD not in out.out + out.err


def test_no_token_exits_2_and_contacts_nobody(base, tmp_path, capsys):
    bundle = make_bundle(tmp_path / "b")
    hub = FakeHub()
    code = pub.main(["--upload", "--bundle", str(bundle), "--endpoint", base, "--env-file", str(tmp_path / "absent")],
                    environ={}, api_factory=lambda e, t: hub)
    assert code == 2 and Handler.seen == [] and hub.calls == []
    assert pub.TOKEN_VARIABLE in capsys.readouterr().err


def test_upload_and_dry_run_together_are_refused(base, tmp_path, capsys):
    bundle = make_bundle(tmp_path / "b")
    code, hub = run_main(upload_args(base, bundle, tmp_path, "--dry-run"))
    assert code == 2 and "one of" in capsys.readouterr().err and Handler.seen == []


def test_neither_mode_is_refused_and_the_message_names_both(base, tmp_path, capsys):
    path = env_file(tmp_path, f"{pub.TOKEN_VARIABLE}={GOOD}\n")
    code = pub.main(["--endpoint", base, "--env-file", str(path)], environ={})
    err = capsys.readouterr().err
    assert code == 2 and "--dry-run" in err and "--upload" in err and Handler.seen == []


def test_a_plain_http_endpoint_off_the_machine_is_refused_for_the_upload_too(tmp_path, capsys):
    bundle = make_bundle(tmp_path / "b")
    path = env_file(tmp_path, f"{pub.TOKEN_VARIABLE}={GOOD}\n")
    code = pub.main(["--upload", "--bundle", str(bundle), "--endpoint", "http://example.com", "--env-file", str(path)], environ={})
    assert code == 2 and "https" in capsys.readouterr().err


def test_a_verification_failure_exits_1_and_the_record_says_ok_false(base, tmp_path, capsys):
    bundle = make_bundle(tmp_path / "b")
    record = tmp_path / "record.json"
    code, hub = run_main(upload_args(base, bundle, tmp_path, "--json", str(record)), hub=FakeHub(drop={"README.md"}))
    out = capsys.readouterr()
    assert code == 1 and "upload: FAILED" in out.out and "README.md" in out.out
    data = json.loads(record.read_text())
    assert data["ok"] is False and any(not r["ok"] for r in data["repos"])


def test_a_commit_error_exits_1_with_the_token_scrubbed(base, tmp_path, capsys):
    bundle = make_bundle(tmp_path / "b")
    code, hub = run_main(upload_args(base, bundle, tmp_path), hub=FakeHub(fail_commit=RuntimeError(f"boom {GOOD}")))
    out = capsys.readouterr()
    assert code == 1 and "boom" in out.err and GOOD not in out.out + out.err and not LEAK.search(out.out + out.err)


def test_the_script_as_a_process_with_a_bad_endpoint_prints_no_token(tmp_path):
    bundle = make_bundle(tmp_path / "b")
    path = env_file(tmp_path, f"{pub.TOKEN_VARIABLE}={GOOD}\n")
    run = subprocess.run([sys.executable, str(HF / "publish.py"), "--upload", "--bundle", str(bundle),
                          "--endpoint", "http://example.com", "--env-file", str(path)],
                         capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"}, timeout=60)
    assert run.returncode == 2 and GOOD not in run.stdout + run.stderr and not LEAK.search(run.stdout + run.stderr)


# ------------------------------------------------------------------------------------ the record of the real run
# `publish_upload_first.*` is the first full run (model A went up in it); `publish_upload.*` is the run after it with
# the final code, which uploads nothing because the Hub already holds every file: the check that a rerun is safe.

FIRST, FIRST_LOG = HF / "publish_upload_first.json", HF / "publish_upload_first.log"
REAL, REAL_LOG = HF / "publish_upload.json", HF / "publish_upload.log"
NO_LEAK = r"/Users/|/root/|/home/|hf_[A-Za-z0-9]{30,}|HF_TOKEN"


@pytest.mark.parametrize("path", [FIRST, REAL])
def test_the_real_records_show_three_private_repos_with_every_file_matched(path):
    text = path.read_text()
    data = json.loads(text)
    assert data["task"].startswith("3.2") and data["endpoint"] == "https://huggingface.co" and data["ok"] is True
    assert data["dry_run"] is False and data["org"] == "chelseaai" and data["error"] is None
    assert [r["repo_id"] for r in data["repos"]] == [REPO_IDS[t] for t in ("model-qwen", "model-bge", "dataset")]
    for r in data["repos"]:
        assert r["private"] is True and r["ok"] is True and r["problems"] == [] and r["files"] and len(r["sha"]) == 40
        assert all(f["match"] is True and f["hub_check"] in ("lfs-sha256", "git-blob-sha1") for f in r["files"])
        assert all(f["hub_size"] == f["bytes"] for f in r["files"])
    assert not re.search(NO_LEAK, text)


def test_the_rerun_changed_nothing_on_the_hub():
    first, again = json.loads(FIRST.read_text()), json.loads(REAL.read_text())
    assert [r["sha"] for r in first["repos"]] == [r["sha"] for r in again["repos"]], "the head of a repository moved"
    assert all(c["new"] is False for r in again["repos"] for c in r["commits"]) and all(r["commits"] for r in again["repos"])


def test_model_a_on_the_hub_has_the_weights_that_task_2_1_hashed():
    pkg = {f["path"]: f for f in json.loads((HF / "qwen" / "package_check.json").read_text())["files"]}
    rec = {f["path"]: f for f in next(r for r in json.loads(REAL.read_text())["repos"] if r["target"] == "model-qwen")["files"]}
    assert pkg and set(pkg) <= set(rec)
    for name, f in pkg.items():
        assert (rec[name]["bytes"], rec[name]["sha256"]) == (f["bytes"], f["sha256"]) and rec[name]["match"] is True, name
    assert rec["model.safetensors"]["hub_check"] == "lfs-sha256" and rec["model.safetensors"]["bytes"] == 3412035064


def test_the_real_records_list_the_same_files_as_the_bundle_lists():
    # Task 2.2 of docs/hf_meanpool_plan.md changed four files of model A after this upload and rewrote its list in
    # `.hf-upload` to the 13 files of the repository now. `updates` of publish_upload.json names those four files, so
    # the records of this task, with the updates laid over them, must equal the list.
    updates = json.loads(REAL.read_text()).get("updates") or []
    for path in (FIRST, REAL):
        by_repo = {r["repo_id"]: {f["path"]: (f["bytes"], f["sha256"]) for f in r["files"]} for r in json.loads(path.read_text())["repos"]}
        for u in updates:
            by_repo[u["repo_id"]].update({f["path"]: (f["bytes"], f["sha256"]) for f in u["changed_files"]})
        for target, repo_id in REPO_IDS.items():
            listing = HF.parent.parent / ".hf-upload" / f"{target}.files.json"
            if not listing.exists():
                pytest.skip(f"{target}.files.json is gitignored and exists only where the bundle was assembled")
            want = {f["path"]: (f["bytes"], f["sha256"]) for f in json.loads(listing.read_text())}
            assert by_repo[repo_id] == want, (path.name, target)


def test_the_first_log_shows_the_weights_committed_and_the_rerun_log_shows_every_commit_unchanged():
    first, again = FIRST_LOG.read_text(), REAL_LOG.read_text()
    assert re.search(r"^  committed model\.safetensors \(3412035064 bytes\) in [\d.]+ s", first, re.M) and "upload: ok" in first
    assert "committed" not in again and again.count("unchanged") == 5 and "upload: ok" in again
    assert again.count("private: yes") == 3 and "private: NO" not in again
    for text in (first, again):
        assert not re.search(NO_LEAK, text)


@pytest.mark.parametrize("name,repo", [("dataset", "meridian-triage"), ("bge", "meridian-router-bge-small")])
def test_the_probe_records_for_the_two_small_repos_are_private_and_matched(name, repo):
    data = json.loads((HF / f"publish_upload_probe_{name}.json").read_text())
    (r,) = data["repos"]
    assert r["repo_id"] == f"chelseaai/{repo}" and r["private"] is True and r["ok"] is True and all(f["match"] for f in r["files"])
    again = {x["repo_id"]: x["sha"] for x in json.loads(REAL.read_text())["repos"]}
    assert again[r["repo_id"]] == r["sha"], "the full run must not have changed what the probe uploaded"
