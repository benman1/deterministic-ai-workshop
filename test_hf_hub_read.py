"""Task 3.1 of docs/hf_meanpool_plan.md: read the three Hub repositories again and compare them with the file lists.

Fails at import until release/hf/hub_read.py exists. The script only reads: the stand-in API below has `repo_info` and
nothing else, so a call to `create_repo` or `create_commit` would raise. Groups: (1) one repository against its list;
(2) the command line with a stand-in API; (3) the record the real read wrote.
"""
import hashlib
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).parent
HF = HERE / "release" / "hf"
sys.path.insert(0, str(HF))

import hub_read as hr  # noqa: E402
import publish  # noqa: E402

TOKEN = "hf_" + "A1b2C3d4" * 5
LEAK = re.compile(r"hf_[A-Za-z0-9]{20,}|HF_TOKEN|/Users/|/root/|/home/|/private/|/tmp/")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git_blob(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


FILES = {"README.md": b"a card", "config.json": b"{}", "model.safetensors": b"weights" * 20}


def make_upload(root: Path, targets=("model-qwen", "model-bge", "dataset")) -> Path:
    """An `.hf-upload` folder with one folder and one list per target."""
    for t in targets:
        (root / t).mkdir(parents=True)
        for name, data in FILES.items():
            (root / t / name).write_bytes(data)
        listing = [{"path": n, "bytes": len(d), "sha256": sha(d)} for n, d in sorted(FILES.items())]
        (root / f"{t}.files.json").write_text(json.dumps(listing))
    return root


def siblings(files=FILES, own=1689):
    out = []
    for name, data in files.items():
        lfs = {"sha256": sha(data), "size": len(data)} if name.endswith(".safetensors") else None
        out.append(SimpleNamespace(rfilename=name, size=len(data), blob_id=git_blob(data), lfs=lfs))
    out.append(SimpleNamespace(rfilename=".gitattributes", size=own, blob_id="0" * 40, lfs=None))
    return out


class ReadOnlyApi:
    """Has `repo_info` and nothing else: any write the script tried would be an AttributeError."""

    def __init__(self, private=True, files=FILES, sha_="b" * 40):
        self.private, self.files, self.sha, self.calls = private, files, sha_, []

    def repo_info(self, repo_id, repo_type, files_metadata=False, **kw):
        self.calls.append((repo_id, repo_type, files_metadata))
        return SimpleNamespace(private=self.private, sha=self.sha, siblings=siblings(self.files) if files_metadata else None)


def status_401(url):
    return 401


def listing_of(root, target):
    return json.loads((root / f"{target}.files.json").read_text())


# ------------------------------------------------------------------------------------------------ one repository

def test_a_private_repository_that_matches_its_list_is_ok(tmp_path):
    root = make_upload(tmp_path / "up")
    rec = hr.read_repo(ReadOnlyApi(), "chelseaai", "model-qwen", root / "model-qwen", listing_of(root, "model-qwen"), status_401)
    assert rec["ok"] is True and rec["problems"] == []
    assert rec["repo_id"] == "chelseaai/meridian-router-qwen3.5-0.8b" and rec["private"] is True
    assert rec["sha"] == "b" * 40
    assert (rec["files_listed"], rec["files_matched"], rec["hub_files"]) == (3, 3, 4)
    assert rec["hub_own_files"] == {".gitattributes": 1689}
    assert rec["bytes_listed"] == sum(len(d) for d in FILES.values())


def test_the_dataset_is_asked_for_under_the_dataset_type_and_url(tmp_path):
    root = make_upload(tmp_path / "up")
    api, urls = ReadOnlyApi(), []
    rec = hr.read_repo(api, "chelseaai", "dataset", root / "dataset", listing_of(root, "dataset"), lambda u: urls.append(u) or 401)
    assert api.calls == [("chelseaai/meridian-triage", "dataset", True)]
    assert rec["url"] == "https://huggingface.co/datasets/chelseaai/meridian-triage"
    assert urls == ["https://huggingface.co/api/datasets/chelseaai/meridian-triage",
                    "https://huggingface.co/datasets/chelseaai/meridian-triage/resolve/main/README.md"]


@pytest.mark.parametrize("what", ["public", "anonymous 200", "anonymous unreachable", "wrong weights", "missing file", "extra file"])
def test_every_way_to_disagree_is_named_and_makes_the_record_not_ok(tmp_path, what):
    root = make_upload(tmp_path / "up")
    files, private, fetch = dict(FILES), True, status_401
    if what == "public":
        private = False
    if what == "anonymous 200":
        fetch = lambda url: 200 if "resolve" in url else 401
    if what == "anonymous unreachable":
        def fetch(url):
            raise OSError("no route")
    if what == "wrong weights":
        files["model.safetensors"] = b"other" * 28
    if what == "missing file":
        del files["config.json"]
    if what == "extra file":
        files["stray.txt"] = b"x"
    rec = hr.read_repo(ReadOnlyApi(private=private, files=files), "chelseaai", "model-bge", root / "model-bge",
                       listing_of(root, "model-bge"), fetch)
    assert rec["ok"] is False
    assert rec["problems"], what
    text = " ".join(rec["problems"])
    expected = {"public": "public", "anonymous 200": "200", "anonymous unreachable": "OSError",
                "wrong weights": "model.safetensors", "missing file": "config.json", "extra file": "stray.txt"}[what]
    assert expected in text, text


# ------------------------------------------------------------------------------------------------ command line

def run(tmp_path, api=None, token_in_env=True, env_file=None, fetch=status_401, extra=()):
    root = make_upload(tmp_path / "up")
    out = tmp_path / "out.json"
    api = api or ReadOnlyApi()
    made = []

    def factory(endpoint, token):
        made.append((endpoint, token))
        return api

    environ = {"HF_TOKEN": TOKEN} if token_in_env else {}
    code = hr.main(["--upload", str(root), "--out", str(out), "--env-file", str(env_file or tmp_path / "no.env"), *extra],
                   environ=environ, api_factory=factory, fetch=fetch)
    return code, out, made, api


def test_the_command_reads_three_repositories_and_writes_one_record(tmp_path, capsys):
    code, out, made, api = run(tmp_path)
    assert code == 0
    rec = json.loads(out.read_text())
    assert rec["ok"] is True and rec["org"] == "chelseaai"
    assert [r["target"] for r in rec["repos"]] == ["model-qwen", "model-bge", "dataset"]
    assert len(api.calls) == 3 and all(c[2] for c in api.calls)
    assert made == [("https://huggingface.co", TOKEN)]
    printed = capsys.readouterr()
    assert TOKEN not in printed.out + printed.err and not LEAK.search(out.read_text())


def test_one_bad_repository_gives_exit_1_and_still_writes_the_record(tmp_path):
    code, out, made, api = run(tmp_path, api=ReadOnlyApi(private=False))
    assert code == 1
    assert json.loads(out.read_text())["ok"] is False


def test_no_token_is_a_usage_error_before_any_request(tmp_path, capsys):
    code, out, made, api = run(tmp_path, token_in_env=False)
    assert code == 2
    assert made == [] and api.calls == [] and not out.exists()
    assert "HF_TOKEN" in capsys.readouterr().err


def test_a_missing_list_is_a_usage_error_naming_the_file(tmp_path, capsys):
    root = make_upload(tmp_path / "up")
    (root / "dataset.files.json").unlink()
    api = ReadOnlyApi()
    code = hr.main(["--upload", str(root), "--out", str(tmp_path / "o.json"), "--env-file", str(tmp_path / "x")],
                   environ={"HF_TOKEN": TOKEN}, api_factory=lambda e, t: api, fetch=status_401)
    assert code == 2 and api.calls == []
    assert "dataset.files.json" in capsys.readouterr().err


def test_an_http_endpoint_is_refused_because_the_token_would_travel_in_the_clear(tmp_path, capsys):
    code, out, made, api = run(tmp_path, extra=("--endpoint", "http://example.com"))
    assert code == 2 and made == []
    assert TOKEN not in capsys.readouterr().err


def test_a_hub_error_is_reported_without_the_token(tmp_path, capsys):
    class Broken(ReadOnlyApi):
        def repo_info(self, *a, **kw):
            raise RuntimeError(f"401 for token {TOKEN}")

    code, out, made, api = run(tmp_path, api=Broken())
    assert code == 1
    err = capsys.readouterr().err
    assert "model-qwen" in err and TOKEN not in err
    assert TOKEN not in out.read_text() if out.exists() else True


# ------------------------------------------------------------------------------------------------ the real record

REAL = HF / "hub_read_after_meanpool.json"
UPLOAD = json.loads((HF / "publish_upload.json").read_text())


def test_the_real_read_found_three_private_repositories_that_match_the_lists():
    rec = json.loads(REAL.read_text())
    assert rec["task"] == "3.1 of docs/hf_meanpool_plan.md"
    assert rec["ok"] is True and rec["problems"] == []
    by = {r["target"]: r for r in rec["repos"]}
    assert list(by) == ["model-qwen", "model-bge", "dataset"]
    for r in by.values():
        assert r["private"] is True and r["ok"] is True
        assert r["files_matched"] == r["files_listed"]
        assert [a["status"] for a in r["anonymous"]] == [401, 401]
    assert by["model-qwen"]["files_listed"] == 13
    assert by["model-qwen"]["sha"] == UPLOAD["updates"][0]["sha"]
    assert by["model-bge"]["sha"] == next(r["sha"] for r in UPLOAD["repos"] if r["target"] == "model-bge")
    assert by["dataset"]["sha"] == next(r["sha"] for r in UPLOAD["repos"] if r["target"] == "dataset")


def test_the_real_record_holds_no_token_and_no_local_path():
    assert not LEAK.search(REAL.read_text())
