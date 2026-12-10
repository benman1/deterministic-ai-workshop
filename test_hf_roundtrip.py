"""Task 3.3 of docs/hf_release_plan.md: `release/hf/roundtrip.py`, the round trip from the private Hub repositories.

`fetch` downloads a private repository with the token into an empty folder and checks every file against the bundle's
file list. `predict` loads that folder with no token and compares its predictions on the 200 test messages with the
fitting scripts'. The tests use a fake downloader and a fake model backend, so nothing here touches the Hub or loads a
model; the last group reads the records of the real runs."""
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

import publish as pub  # noqa: E402
import roundtrip as rt  # noqa: E402

GOOD = "hf_" + "Gg" * 17
LEAK = re.compile(r"hf_[A-Za-z0-9]{30,}")
LOCAL_PATH = re.compile(r"/Users/|/root/|/home/|/private/|/tmp/")
HEAD = "1b154c226234295fd1d31870dab7d8ec15961043"
PLAN = HERE / "docs" / "hf_release_plan.md"


# ------------------------------------------------------------------------------------------------------ fixtures

def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


FILES = {"README.md": b"# card\n", "config.json": b'{"a": 1}\n', "1_Pooling/config.json": b'{"p": 1}\n',
         "model.safetensors": b"W" * 5000}


def make_listing(tmp_path, target="model-bge", files=FILES):
    """The bundle's `<target>.files.json` for `files`, and the folder of the bundle itself (the upload source)."""
    bundle = tmp_path / "bundle"
    bundle.mkdir(exist_ok=True)
    listing = [{"path": k, "bytes": len(v), "sha256": sha256(v)} for k, v in sorted(files.items())]
    (bundle / f"{target}.files.json").write_text(json.dumps(listing))
    return bundle, listing


def hub_files(files=FILES, hub_own=True):
    """What `repo_info(files_metadata=True).siblings` holds: a name and a size for every file."""
    out = [SimpleNamespace(rfilename=k, size=len(v)) for k, v in files.items()]
    if hub_own:
        out.append(SimpleNamespace(rfilename=".gitattributes", size=1519))
    return out


class FakeApi:
    def __init__(self, private=True, sha=HEAD, siblings=None):
        self.private, self.sha, self.calls = private, sha, []
        self.siblings = hub_files() if siblings is None else siblings

    def repo_info(self, repo_id, repo_type="model", **kw):
        self.calls.append((repo_id, repo_type, kw))
        return SimpleNamespace(sha=self.sha, private=self.private, siblings=self.siblings)


def fake_downloader(files=FILES, corrupt=None, drop=None, extra=None, seen=None):
    """What `snapshot_download(local_dir=...)` does: the files, the Hub's own `.gitattributes`, and a `.cache` folder."""
    def download(repo_id, repo_type, revision, local_dir, token, endpoint, **kw):
        if seen is not None:
            seen.append({"repo_id": repo_id, "repo_type": repo_type, "revision": revision, "token": token, "endpoint": endpoint})
        local = Path(local_dir)
        for rel, data in files.items():
            if rel == drop:
                continue
            if rel == corrupt:
                data = data[:-1] + bytes([data[-1] ^ 1])
            p = local / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        (local / ".gitattributes").write_text("*.safetensors filter=lfs\n")
        (local / ".cache" / "huggingface" / "download").mkdir(parents=True)
        (local / ".cache" / "huggingface" / "download" / "README.md.metadata").write_text("etag\n")
        for rel, data in (extra or {}).items():
            (local / rel).write_bytes(data)
        return str(local)
    return download


def fetch_args(tmp_path, bundle, target="model-bge", **over):
    d = dict(command="fetch", target=target, dir=tmp_path / "fresh", bundle=bundle, org="chelseaai",
             endpoint="https://huggingface.co", env_file=tmp_path / "no-env-file", out_dir=tmp_path / "out",
             min_free_gb=0.0)
    d.update(over)
    (tmp_path / "out").mkdir(exist_ok=True)
    return SimpleNamespace(**d)


def run_fetch(tmp_path, bundle, *, environ=None, api=None, downloader=None, free=lambda p: 10 ** 12, **over):
    a = fetch_args(tmp_path, bundle, **over)
    environ = {"HF_TOKEN": GOOD} if environ is None else environ
    return rt.run_fetch(a, environ, api_factory=lambda e, t: api or FakeApi(),
                        downloader=downloader or fake_downloader(), free_bytes=free), a


def out_text(a):
    return "".join(p.read_text() for p in sorted(Path(a.out_dir).iterdir()))


def read_record(a, name="fetch"):
    return json.loads((Path(a.out_dir) / f"roundtrip_{a.target}_{name}.json").read_text())


# -------------------------------------------------------------------------------------------- names and folders

def test_repo_id_follows_the_upload_names():
    assert rt.repo_id("chelseaai", "model-bge") == "chelseaai/meridian-router-bge-small"
    assert rt.repo_id("chelseaai", "model-qwen") == "chelseaai/meridian-router-qwen3.5-0.8b"
    assert rt.repo_id("chelseaai", "dataset") == "chelseaai/meridian-triage"


def test_repo_id_refuses_an_unknown_target():
    with pytest.raises(rt.UsageError, match="unknown target 'space'"):
        rt.repo_id("chelseaai", "space")


def test_fresh_dir_accepts_a_missing_or_empty_folder(tmp_path):
    assert rt.fresh_dir(tmp_path / "new") == tmp_path / "new"
    (tmp_path / "empty").mkdir()
    assert rt.fresh_dir(tmp_path / "empty") == tmp_path / "empty"


def test_fresh_dir_refuses_a_folder_with_something_in_it(tmp_path):
    (tmp_path / "used").mkdir()
    (tmp_path / "used" / "old.bin").write_bytes(b"x")
    with pytest.raises(rt.UsageError, match="not empty"):
        rt.fresh_dir(tmp_path / "used")


def test_fresh_dir_refuses_a_file(tmp_path):
    (tmp_path / "f").write_bytes(b"x")
    with pytest.raises(rt.UsageError, match="not a folder"):
        rt.fresh_dir(tmp_path / "f")


def test_free_space_check_fails_at_its_byte_boundary():
    rt.check_free_space(free_bytes=3_000, need_bytes=2_000, margin_bytes=1_000)
    with pytest.raises(rt.RoundTripError, match="free"):
        rt.check_free_space(free_bytes=2_999, need_bytes=2_000, margin_bytes=1_000)


# ------------------------------------------------------------------------------------- checking a downloaded folder

def folder_with(tmp_path, files=FILES):
    f = tmp_path / "dl"
    for rel, data in files.items():
        p = f / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return f


def test_verify_download_matches_every_listed_file(tmp_path):
    _, listing = make_listing(tmp_path)
    out = []
    rows, problems = rt.verify_download(folder_with(tmp_path), listing, say=out.append)
    assert problems == [] and all(r["match"] for r in rows) and len(rows) == 4
    assert len(out) == 4 and all(line.startswith("file ") for line in out)   # one line per file


def test_verify_download_ignores_the_hubs_gitattributes_and_the_cache_folder(tmp_path):
    _, listing = make_listing(tmp_path)
    f = folder_with(tmp_path)
    (f / ".gitattributes").write_text("x")
    (f / ".cache" / "huggingface").mkdir(parents=True)
    (f / ".cache" / "huggingface" / "a.metadata").write_text("x")
    assert rt.verify_download(f, listing)[1] == []


def test_verify_download_names_a_missing_file(tmp_path):
    _, listing = make_listing(tmp_path)
    f = folder_with(tmp_path, {k: v for k, v in FILES.items() if k != "config.json"})
    rows, problems = rt.verify_download(f, listing)
    assert problems == ["config.json: missing from the folder"]
    assert [r["match"] for r in rows if r["path"] == "config.json"] == [False]


def test_verify_download_names_another_size(tmp_path):
    _, listing = make_listing(tmp_path)
    f = folder_with(tmp_path, {**FILES, "README.md": FILES["README.md"] + b"x"})
    assert rt.verify_download(f, listing)[1] == ["README.md: 8 bytes in the folder, the list says 7"]


def test_verify_download_names_one_flipped_byte(tmp_path):
    _, listing = make_listing(tmp_path)
    data = FILES["model.safetensors"]
    f = folder_with(tmp_path, {**FILES, "model.safetensors": data[:-1] + b"X"})
    assert rt.verify_download(f, listing)[1] == ["model.safetensors: same size as the list but a different sha256"]


def test_verify_download_names_a_file_the_list_lacks(tmp_path):
    _, listing = make_listing(tmp_path)
    f = folder_with(tmp_path, {**FILES, "stray.bin": b"x"})
    assert rt.verify_download(f, listing)[1] == ["stray.bin: in the folder but not in the list"]


def test_verify_download_of_a_missing_folder_says_so(tmp_path):
    _, listing = make_listing(tmp_path)
    _, problems = rt.verify_download(tmp_path / "nope", listing)
    assert problems and "does not exist" in problems[0]


# ------------------------------------------------------------------------------------------------------ fetch

def test_fetch_downloads_checks_and_records(tmp_path, capsys):
    bundle, listing = make_listing(tmp_path)
    seen = []
    code, a = run_fetch(tmp_path, bundle, downloader=fake_downloader(seen=seen))
    assert code == 0
    assert seen == [{"repo_id": "chelseaai/meridian-router-bge-small", "repo_type": "model", "revision": HEAD,
                     "token": GOOD, "endpoint": "https://huggingface.co"}]   # pinned to the head it read
    rec = read_record(a)
    assert rec["ok"] is True and rec["repo_id"] == "chelseaai/meridian-router-bge-small"
    assert rec["head"] == HEAD and rec["private"] is True and rec["token_source"] == "environment"
    assert rec["files_matched"] == 4 and rec["files_listed"] == 4 and rec["problems"] == []
    assert [r["path"] for r in rec["files"]] == [f["path"] for f in listing]
    assert not (a.dir / ".cache").exists()         # the library's bookkeeping is not part of the model
    printed = capsys.readouterr().out
    assert printed.count("\nfile ") + printed.startswith("file ") == 4 and "fetch: ok" in printed


def test_fetch_leaves_no_token_variable_or_local_path_in_its_outputs(tmp_path, capsys):
    bundle, _ = make_listing(tmp_path)
    code, a = run_fetch(tmp_path, bundle)
    assert code == 0
    text = out_text(a) + capsys.readouterr().out
    assert not LEAK.search(text) and GOOD not in text and "HF_TOKEN" not in text and not LOCAL_PATH.search(text)


def test_fetch_stops_on_a_corrupted_download_and_names_the_file(tmp_path, capsys):
    bundle, _ = make_listing(tmp_path)
    code, a = run_fetch(tmp_path, bundle, downloader=fake_downloader(corrupt="model.safetensors"))
    assert code == 1
    rec = read_record(a)
    assert rec["ok"] is False and rec["files_matched"] == 3
    assert rec["problems"] == ["model.safetensors: same size as the list but a different sha256"]
    assert "fetch: FAILED" in capsys.readouterr().out


def test_fetch_fails_when_the_hub_drops_a_file(tmp_path):
    bundle, _ = make_listing(tmp_path)
    code, a = run_fetch(tmp_path, bundle, downloader=fake_downloader(drop="config.json"))
    assert code == 1 and read_record(a)["problems"] == ["config.json: missing from the folder"]


def test_fetch_fails_when_the_hub_adds_a_file_the_list_lacks(tmp_path):
    bundle, _ = make_listing(tmp_path)
    code, a = run_fetch(tmp_path, bundle, downloader=fake_downloader(extra={"stray.bin": b"x"}))
    assert code == 1 and read_record(a)["problems"] == ["stray.bin: in the folder but not in the list"]


def test_fetch_without_a_token_exits_2_and_downloads_nothing(tmp_path, capsys):
    bundle, _ = make_listing(tmp_path)
    seen = []
    code, a = run_fetch(tmp_path, bundle, environ={}, downloader=fake_downloader(seen=seen))
    assert code == 2 and seen == [] and not a.dir.exists()
    assert "no token" in capsys.readouterr().err


def test_fetch_into_a_folder_that_has_files_exits_2_and_keeps_them(tmp_path, capsys):
    bundle, _ = make_listing(tmp_path)
    (tmp_path / "fresh").mkdir()
    (tmp_path / "fresh" / "old.bin").write_bytes(b"old")
    seen = []
    code, a = run_fetch(tmp_path, bundle, downloader=fake_downloader(seen=seen))
    assert code == 2 and seen == [] and (a.dir / "old.bin").read_bytes() == b"old"
    assert "not empty" in capsys.readouterr().err


def test_a_second_fetch_into_the_same_folder_is_refused(tmp_path):
    bundle, _ = make_listing(tmp_path)
    assert run_fetch(tmp_path, bundle)[0] == 0
    assert run_fetch(tmp_path, bundle)[0] == 2


def test_fetch_refuses_an_endpoint_that_is_not_https(tmp_path, capsys):
    bundle, _ = make_listing(tmp_path)
    seen = []
    code, _ = run_fetch(tmp_path, bundle, endpoint="http://huggingface.co", downloader=fake_downloader(seen=seen))
    assert code == 2 and seen == [] and "https" in capsys.readouterr().err


def test_fetch_refuses_a_target_that_has_no_repository(tmp_path):
    bundle, _ = make_listing(tmp_path)
    assert run_fetch(tmp_path, bundle, target="space")[0] == 2


def test_fetch_with_a_missing_file_list_exits_1(tmp_path, capsys):
    code, _ = run_fetch(tmp_path, tmp_path / "empty-bundle")
    assert code == 1 and "files.json" in capsys.readouterr().err


def test_fetch_stops_before_downloading_when_the_disk_is_short(tmp_path, capsys):
    bundle, _ = make_listing(tmp_path)
    seen = []
    code, a = run_fetch(tmp_path, bundle, downloader=fake_downloader(seen=seen), free=lambda p: 100, min_free_gb=1.0)
    assert code == 1 and seen == []
    assert "free" in capsys.readouterr().err


def test_a_download_error_that_carries_the_token_is_scrubbed(tmp_path, capsys):
    bundle, _ = make_listing(tmp_path)

    def boom(**kw):
        raise OSError(f"401 for url with Authorization: Bearer {GOOD}")
    code, a = run_fetch(tmp_path, bundle, downloader=lambda *args, **kw: boom())
    err = capsys.readouterr().err
    assert code == 1 and GOOD not in err and not LEAK.search(err) and "401" in err


def test_fetch_records_a_repository_that_is_public(tmp_path):
    bundle, _ = make_listing(tmp_path)
    code, a = run_fetch(tmp_path, bundle, api=FakeApi(private=False))
    assert code == 0 and read_record(a)["private"] is False   # recorded, so a later run after go-live reads true to what it saw


# ------------------------------------------------------------ the Hub's file list, read before anything is downloaded

def test_compare_hub_list_accepts_the_list_plus_the_hubs_gitattributes(tmp_path):
    _, listing = make_listing(tmp_path)
    assert rt.compare_hub_list(listing, hub_files()) == []


def test_compare_hub_list_names_each_difference(tmp_path):
    _, listing = make_listing(tmp_path)
    siblings = [s for s in hub_files() if s.rfilename != "config.json"]
    siblings[0] = SimpleNamespace(rfilename=siblings[0].rfilename, size=siblings[0].size + 1)
    siblings.append(SimpleNamespace(rfilename="stray.bin", size=3))
    problems = rt.compare_hub_list(listing, siblings)
    assert f"{siblings[0].rfilename}: size on the Hub is {siblings[0].size}, the list says {siblings[0].size - 1}" in problems
    assert "config.json: not on the Hub" in problems and "stray.bin: on the Hub but not in the list" in problems


def test_compare_hub_list_with_no_list_from_the_hub_is_a_problem(tmp_path):
    _, listing = make_listing(tmp_path)
    assert rt.compare_hub_list(listing, None) == ["the Hub gave no file list for the repository"]


def test_fetch_stops_before_downloading_when_the_list_is_not_the_hubs(tmp_path, capsys):
    """The 11-file list of model A against a 6-file list: the case that cost a 3.4 GB download in the first attempt."""
    bundle, _ = make_listing(tmp_path)
    seen = []
    api = FakeApi(siblings=hub_files({**FILES, "extra.bin": b"1234"}))
    code, a = run_fetch(tmp_path, bundle, api=api, downloader=fake_downloader(seen=seen))
    assert code == 1 and seen == [] and not a.dir.exists()
    assert read_record(a)["problems"] == ["extra.bin: on the Hub but not in the list"]
    out = capsys.readouterr()
    assert "nothing was downloaded" in out.out and "extra.bin" in out.err
    assert api.calls[0][2] == {"files_metadata": True}


# ------------------------------------------------------------------------------------------------------ predict

class FakeBackend:
    """Stands in for the model: `summary` is what `run_single` returns."""
    def __init__(self, summary=None, load_problems=()):
        self.summary = summary or {"n": 200, "disagreements": 0, "disagree_at": [], "max_abs_diff": 5e-06, "tolerance": 1e-3,
                                   "seconds": 10.0, "seconds_per_message": 0.05, "mode": "one message per call"}
        self.load_problems, self.loaded = list(load_problems), []

    name = "fake"
    load_call = "Fake(<dir>)"

    def versions(self):
        return {"python": "3.12.3", "torch": "x"}

    def load_inputs(self):
        return {"test": [None] * 200, "correct": 194}

    def load(self, folder):
        self.loaded.append(Path(folder))
        return object(), {"seconds": 0.3, "dtype": "torch.float32", "problems": self.load_problems}

    def run(self, model, data, say):
        for i in range(20, 201, 20):
            say(f"single {i:4d}/200  disagreements 0")
        return self.summary


def predict_args(tmp_path, folder, bundle, target="model-bge", **over):
    d = dict(command="predict", target=target, dir=folder, bundle=bundle, out_dir=tmp_path / "out")
    d.update(over)
    (tmp_path / "out").mkdir(exist_ok=True)
    return SimpleNamespace(**d)


def run_predict(tmp_path, folder, bundle, backend=None, **over):
    a = predict_args(tmp_path, folder, bundle, **over)
    return rt.run_predict(a, backend=backend or FakeBackend()), a


def test_predict_passes_when_all_200_agree(tmp_path, capsys):
    bundle, _ = make_listing(tmp_path)
    folder = folder_with(tmp_path)
    backend = FakeBackend()
    code, a = run_predict(tmp_path, folder, bundle, backend)
    assert code == 0 and backend.loaded == [folder]
    rec = read_record(a, "predict")
    assert rec["ok"] is True and rec["n"] == 200 and rec["disagreements"] == 0
    assert rec["files_matched"] == 4 and rec["folder"] == "dl" and rec["token_used"] is False
    out = capsys.readouterr().out
    assert out.count("single ") == 10 and "predict: ok" in out       # one flushed line per 20 messages


def test_predict_fails_on_one_disagreement(tmp_path, capsys):
    bundle, _ = make_listing(tmp_path)
    s = {**FakeBackend().summary, "disagreements": 1, "disagree_at": [17]}
    code, a = run_predict(tmp_path, folder_with(tmp_path), bundle, FakeBackend(s))
    assert code == 1
    rec = read_record(a, "predict")
    assert rec["ok"] is False and rec["disagreements"] == 1 and any("1 of 200" in p for p in rec["problems"])
    assert "predict: FAILED" in capsys.readouterr().out


def test_predict_fails_when_the_logits_leave_the_tolerance(tmp_path):
    bundle, _ = make_listing(tmp_path)
    s = {**FakeBackend().summary, "max_abs_diff": 2e-3}
    code, a = run_predict(tmp_path, folder_with(tmp_path), bundle, FakeBackend(s))
    assert code == 1 and any("tolerance" in p for p in read_record(a, "predict")["problems"])


def test_predict_fails_when_it_did_not_see_200_messages(tmp_path):
    bundle, _ = make_listing(tmp_path)
    s = {**FakeBackend().summary, "n": 199}
    code, a = run_predict(tmp_path, folder_with(tmp_path), bundle, FakeBackend(s))
    assert code == 1 and any("199" in p for p in read_record(a, "predict")["problems"])


def test_predict_fails_when_the_load_reports_a_problem(tmp_path):
    bundle, _ = make_listing(tmp_path)
    code, a = run_predict(tmp_path, folder_with(tmp_path), bundle, FakeBackend(load_problems=["missing keys ['score.weight']"]))
    assert code == 1 and any("score.weight" in p for p in read_record(a, "predict")["problems"])


def test_predict_checks_the_folder_before_it_loads_anything(tmp_path, capsys):
    bundle, _ = make_listing(tmp_path)
    backend = FakeBackend()
    folder = folder_with(tmp_path, {**FILES, "model.safetensors": FILES["model.safetensors"][:-1] + b"X"})
    code, a = run_predict(tmp_path, folder, bundle, backend)
    assert code == 1 and backend.loaded == []
    assert "model.safetensors" in capsys.readouterr().err


def test_predict_of_a_missing_folder_exits_2(tmp_path, capsys):
    bundle, _ = make_listing(tmp_path)
    backend = FakeBackend()
    code, _ = run_predict(tmp_path, tmp_path / "nope", bundle, backend)
    assert code == 2 and backend.loaded == [] and "nope" in capsys.readouterr().err


def test_predict_has_no_model_for_the_dataset(tmp_path):
    bundle, _ = make_listing(tmp_path, target="dataset")
    code, _ = run_predict(tmp_path, folder_with(tmp_path), bundle, target="dataset")
    assert code == 2


def test_predict_record_has_no_token_or_local_path(tmp_path, capsys):
    bundle, _ = make_listing(tmp_path)
    code, a = run_predict(tmp_path, folder_with(tmp_path), bundle)
    text = out_text(a) + capsys.readouterr().out
    assert code == 0 and not LEAK.search(text) and "HF_TOKEN" not in text and not LOCAL_PATH.search(text)


def test_the_loader_never_receives_a_token(tmp_path):
    """predict loads a folder: `load` takes the folder only, so a token cannot reach the model code."""
    import inspect
    assert list(inspect.signature(FakeBackend.load).parameters) == ["self", "folder"]
    assert list(inspect.signature(rt.QwenBackend.load).parameters) == ["self", "folder"]
    assert list(inspect.signature(rt.BgeBackend.load).parameters) == ["self", "folder"]


# ------------------------------------------------------------------------------------------------ the verdict

def test_verdict_lists_each_way_a_run_can_fail():
    ok = FakeBackend().summary
    assert rt.verdict(ok, expected_n=200, tolerance=1e-3) == []
    assert rt.verdict({**ok, "disagreements": 3}, 200, 1e-3) == ["3 of 200 predictions differ from the fitting script"]
    assert "tolerance" in rt.verdict({**ok, "max_abs_diff": 1e-3 + 1e-9}, 200, 1e-3)[0]
    assert rt.verdict({**ok, "max_abs_diff": 1e-3}, 200, 1e-3) == []          # the limit itself passes
    assert "199" in rt.verdict({**ok, "n": 199}, 200, 1e-3)[0]
    assert "not a number" in rt.verdict({**ok, "max_abs_diff": float("nan")}, 200, 1e-3)[0]


# ------------------------------------------------------------------------------------------------ command line

def test_main_without_a_command_exits_2(capsys):
    with pytest.raises(SystemExit) as e:
        rt.main([])
    assert e.value.code == 2


def test_main_rejects_an_unknown_target(capsys):
    with pytest.raises(SystemExit) as e:
        rt.main(["fetch", "--target", "nothing", "--dir", "x"])
    assert e.value.code == 2


def test_predict_command_drops_the_token_and_goes_offline_before_it_loads(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", GOOD)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    seen = {}

    def fake(a, backend=None):
        import os
        seen["token"], seen["offline"] = os.environ.get("HF_TOKEN"), os.environ.get("HF_HUB_OFFLINE")
        return 0
    monkeypatch.setattr(rt, "run_predict", fake)
    assert rt.main(["predict", "--target", "model-bge", "--dir", str(tmp_path)]) == 0
    assert seen == {"token": None, "offline": "1"}


def test_run_stops_after_a_failed_fetch_and_never_predicts(tmp_path, monkeypatch):
    bundle, _ = make_listing(tmp_path)
    called = []
    monkeypatch.setattr(rt, "run_predict", lambda a, backend=None: called.append(1) or 0)
    code = rt.main(["run", "--target", "model-bge", "--dir", str(tmp_path / "fresh"), "--bundle", str(bundle),
                    "--out-dir", str(tmp_path), "--env-file", str(tmp_path / "none"), "--min-free-gb", "0"],
                   environ={"HF_TOKEN": GOOD}, api_factory=lambda e, t: FakeApi(),
                   downloader=fake_downloader(corrupt="model.safetensors"))
    assert code == 1 and called == []


def test_the_gitignore_keeps_the_download_folders_out_of_git():
    assert ".hf-roundtrip/" in (HERE / ".gitignore").read_text().splitlines()


# ------------------------------------------------------------------------- the real runs (fail until they have run)

REAL = {"model-bge": "bge-small", "model-qwen": "qwen"}


@pytest.mark.parametrize("target", ["model-bge", "model-qwen"])
def test_real_fetch_record_matches_the_upload_record_file_for_file(target):
    """The download is the commit that task 3.2 uploaded: same head, and the same path, size and SHA-256 for every file."""
    rec = json.loads((HF / f"roundtrip_{target}_fetch.json").read_text())
    assert rec["ok"] is True and rec["problems"] == [] and rec["private"] is True
    assert rec["files_matched"] == rec["files_listed"] > 0
    assert re.fullmatch(r"[0-9a-f]{40}", rec["head"])
    assert rec["repo_id"] == rt.repo_id("chelseaai", target)
    up = next(r for r in json.loads((HF / "publish_upload.json").read_text())["repos"] if r["repo_id"] == rec["repo_id"])
    assert rec["head"] == up["sha"]
    key = lambda rows: sorted((r["path"], r["bytes"], r["sha256"]) for r in rows)
    assert key(rec["files"]) == key(up["files"])
    assert rec["bytes_listed"] == sum(r["bytes"] for r in up["files"])


@pytest.mark.parametrize("target", ["model-bge", "model-qwen"])
def test_real_predict_record_has_zero_disagreements_on_all_200(target):
    rec = json.loads((HF / f"roundtrip_{target}_predict.json").read_text())
    assert rec["ok"] is True and rec["n"] == 200 and rec["disagreements"] == 0 and rec["problems"] == []
    assert rec["max_abs_diff"] <= 1e-3 and rec["token_used"] is False and rec["files_matched"] == rec["files_listed"]
    log = (HF / f"roundtrip_{target}_predict.log").read_text()
    assert len(re.findall(r"^single +\d+/200", log, re.M)) == 10          # one flushed line per 20 messages


@pytest.mark.parametrize("target", ["model-bge", "model-qwen"])
def test_real_records_and_logs_hold_no_token_or_local_path(target):
    for name in (f"roundtrip_{target}_fetch.json", f"roundtrip_{target}_fetch.log",
                 f"roundtrip_{target}_predict.json", f"roundtrip_{target}_predict.log"):
        text = (HF / name).read_text()
        assert not LEAK.search(text) and "HF_TOKEN" not in text, name
        assert not LOCAL_PATH.search(text), name


def test_the_plan_marks_task_3_3_done_and_names_both_repositories():
    text = PLAN.read_text()
    line = next(l for l in text.splitlines() if l.startswith("- [") and "**3.3 " in l)
    assert line.startswith("- [x]")
    assert "chelseaai/meridian-router-bge-small" in line and "chelseaai/meridian-router-qwen3.5-0.8b" in line
