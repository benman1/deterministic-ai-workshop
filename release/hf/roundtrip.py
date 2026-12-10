"""Round trip from the private Hub repositories (task 3.3 of docs/hf_release_plan.md).

    python roundtrip.py fetch   --target model-bge|model-qwen|dataset --dir EMPTY_FOLDER [--bundle DIR] [--org chelseaai]
    python roundtrip.py predict --target model-bge|model-qwen         --dir FOLDER       [--bundle DIR]
    python roundtrip.py run     --target model-bge|model-qwen         --dir EMPTY_FOLDER   (fetch, then predict)

`--bundle` holds `<target>.files.json`. It defaults to `.hf-bundle`, whose model-qwen list has the 6 small files only
(the weights were built on Hetzner). The 11-file list that the upload of task 3.2 used is in `.hf-upload`, so a model A
round trip passes `--bundle .hf-upload`; with the wrong list `fetch` stops before it downloads anything.

`fetch` reads the token the way `publish.py` does (environment first, then `~/chelsea-ai/.env`, never printed), asks
the Hub for the repository's head commit and whether it is private, downloads exactly that commit into an EMPTY folder
and compares every file with the bundle's list (`<target>.files.json`, size and SHA-256). It writes
`roundtrip_<target>_fetch.json` and `.log` next to this script. The only files it ignores are the Hub's own
`.gitattributes` and the library's `.cache` bookkeeping folder, which it removes.

`predict` takes a folder and no token. It checks the folder against the list again (so a copy made by rsync or scp is
checked the same way as a download), loads it with the call a user would make (`SentenceTransformer(<dir>)` for model B,
`AutoModelForSequenceClassification.from_pretrained(<dir>)` for model A), runs the 200 test messages one at a time and
compares the labels with the fitting script's stored predictions (`test_predictions.json`) and the logits with its
reference, within 1e-3. One flushed line per 20 messages. It writes `roundtrip_<target>_predict.json` and `.log`.

Model A needs `Qwen3_5ForSequenceClassification`, which only a recent transformers has (Hetzner's
`/root/p38-scratch/.venv`; this Mac's 4.57.6 has no such class). That is why `fetch` and `predict` are two commands:
`fetch` runs where the token is, `predict` runs where the model loads.

The exit code is 0 when everything matches, 1 when a file differs or a prediction disagrees or the Hub fails, and 2 when
the call was wrong (no token, a folder that is not empty, an endpoint that is not https, an unknown target).
Neither record nor log holds the token, the name of the variable, or a path on the machine."""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import platform
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import publish as pub  # noqa: E402  (token, endpoint, file list, SHA-256, scrubbing)

MODELS = ("model-bge", "model-qwen")
EXPECTED_N = 200            # the test messages
TOLERANCE = 1e-3            # logits against the fitting script's reference, as in tasks 2.1 and 2.2
MARGIN_GB = 1.0             # room to keep free beside the download
HEARTBEAT_SECONDS = 30.0
TASK = "3.3 of docs/hf_release_plan.md"


class RoundTripError(Exception):
    """A problem the person running the script can act on. The message never holds the token."""


class UsageError(RoundTripError):
    """The call was wrong before any request or any file was touched. The exit code is 2."""


def repo_id(org: str, target: str) -> str:
    if target not in pub.REPOS:
        raise UsageError(f"unknown target {target!r}; the targets are {', '.join(pub.REPOS)}")
    return f"{org}/{pub.REPOS[target][0]}"


def fresh_dir(path) -> Path:
    """The folder to download into: it does not exist or it is empty, so a file left by another run cannot pass as
    a download."""
    p = Path(path)
    if p.exists():
        if not p.is_dir():
            raise UsageError(f"{p} is not a folder")
        if any(p.iterdir()):
            raise UsageError(f"{p} is not empty: a round trip starts from an empty folder, so a file left from "
                             f"another run cannot pass for a download")
    return p


def check_free_space(free_bytes: int, need_bytes: int, margin_bytes: int) -> None:
    if free_bytes < need_bytes + margin_bytes:
        raise RoundTripError(f"only {free_bytes / 1e9:.2f} GB free, the download needs {need_bytes / 1e9:.2f} GB "
                             f"plus {margin_bytes / 1e9:.2f} GB of room")


def disk_free(path) -> int:
    p = Path(path).resolve()
    while not p.exists() and p != p.parent:
        p = p.parent
    return shutil.disk_usage(p).free


def verdict(summary: dict, expected_n: int, tolerance: float) -> list[str]:
    """The ways a run of `run_single` can fail the acceptance criterion: every label equals the fitting script's, on
    all `expected_n` messages, and the logits are within `tolerance` of its reference."""
    problems = []
    n = summary["n"]
    if n != expected_n:
        problems.append(f"predicted {n} messages, expected {expected_n}")
    if summary["disagreements"]:
        problems.append(f"{summary['disagreements']} of {n} predictions differ from the fitting script")
    diff = summary["max_abs_diff"]
    if not math.isfinite(diff):
        problems.append("the largest logit difference is not a number")
    elif diff > tolerance:
        problems.append(f"the largest logit difference {diff:.2e} is over the tolerance {tolerance:g}")
    return problems


def compare_hub_list(listing, siblings) -> list[str]:
    """Problems between the Hub's file list (`repo_info(files_metadata=True).siblings`) and the bundle's list, found
    before anything is downloaded: a listed file the Hub lacks, another size, a file on the Hub the list lacks."""
    if siblings is None:
        return ["the Hub gave no file list for the repository"]
    remote = {pub._get(s, "rfilename"): pub._get(s, "size") for s in siblings}
    problems, listed = [], {f["path"] for f in listing}
    for f in listing:
        if f["path"] not in remote:
            problems.append(f"{f['path']}: not on the Hub")
        elif remote[f["path"]] != f["bytes"]:
            problems.append(f"{f['path']}: size on the Hub is {remote[f['path']]}, the list says {f['bytes']}")
    for name in sorted(n for n in remote if n not in listed and n not in pub.HUB_OWN_FILES):
        problems.append(f"{name}: on the Hub but not in the list")
    return problems


def verify_download(folder, listing, say=None) -> tuple[list[dict], list[str]]:
    """Compare a folder with the bundle's list: one row per listed file (and one flushed line per file when `say` is
    given), and the problems. The Hub's own `.gitattributes` and a `.cache` folder are not counted as extra files."""
    folder = Path(folder)
    if not folder.is_dir():
        return [], [f"the folder {folder.name} does not exist"]
    rows, problems, n = [], [], len(listing)
    for i, f in enumerate(listing, 1):
        row = {"path": f["path"], "bytes": f["bytes"], "sha256": f["sha256"], "match": False}
        rows.append(row)
        p = folder / f["path"]
        if not p.is_file():
            problems.append(f"{f['path']}: missing from the folder")
        else:
            size = p.stat().st_size
            if size != f["bytes"]:
                problems.append(f"{f['path']}: {size} bytes in the folder, the list says {f['bytes']}")
            elif pub.file_sha256(p) != f["sha256"]:
                problems.append(f"{f['path']}: same size as the list but a different sha256")
            else:
                row["match"] = True
        if say:
            say(f"file {i:2d}/{n}  {f['path']}  {f['bytes']} bytes  sha256 {f['sha256'][:12]}  "
                f"{'match' if row['match'] else 'DIFFERENT'}")
    listed = {f["path"] for f in listing}
    for p in sorted(folder.rglob("*")):
        rel = p.relative_to(folder).as_posix()
        if not p.is_file() or rel in pub.HUB_OWN_FILES or rel.split("/")[0] == ".cache":
            continue
        if rel not in listed:
            problems.append(f"{rel}: in the folder but not in the list")
    return rows, problems


# ------------------------------------------------------------------------------------------------ reporting

class Reporter:
    """Prints each line flushed and writes the same line to the log."""

    def __init__(self, log_path):
        self.fh = open(log_path, "w", encoding="utf-8")

    def say(self, line: str) -> None:
        print(line, flush=True)
        self.fh.write(line + "\n")
        self.fh.flush()

    def fail(self, line: str) -> None:
        print(f"roundtrip: {line}", file=sys.stderr, flush=True)
        self.fh.write(f"error: {line}\n")
        self.fh.flush()

    def close(self) -> None:
        self.fh.close()


def _fail(text: str) -> None:
    print(f"roundtrip: {text}", file=sys.stderr, flush=True)


def _machine() -> str:
    try:
        import meridian
        return meridian.hardware()
    except Exception:  # the line is a label; never stop a run for it
        return f"{platform.system()} {platform.machine()}"


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _write_json(out_dir, name: str, record: dict) -> None:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / name).write_text(json.dumps(record, indent=2) + "\n")


# ------------------------------------------------------------------------------------------------ fetch

def hub_download(repo_id, repo_type, revision, local_dir, token, endpoint, **kw):
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id=repo_id, repo_type=repo_type, revision=revision, local_dir=str(local_dir),
                             token=token, endpoint=endpoint)


def run_fetch(a, environ, api_factory=pub.make_api, downloader=hub_download, free_bytes=disk_free) -> int:
    token, rep = "", None
    try:
        endpoint = pub.check_endpoint(a.endpoint)
        repo = repo_id(a.org, a.target)
        kind = pub.REPOS[a.target][1]
        folder = fresh_dir(a.dir)
        listing = pub.load_listing(Path(a.bundle) / f"{a.target}.files.json")
        token, source = pub.find_token(environ, a.env_file)
        total = sum(f["bytes"] for f in listing)
        free_before = free_bytes(folder)
        check_free_space(free_before, total, int(float(a.min_free_gb) * 1e9))
    except (pub.PublishError, RoundTripError) as e:
        _fail(pub.redact(e, token))
        return 2 if isinstance(e, (pub.UsageError, UsageError)) else 1
    import huggingface_hub

    rep = Reporter(Path(a.out_dir) / f"roundtrip_{a.target}_fetch.log")
    record = {"task": TASK, "command": "fetch", "date": _now(), "machine": _machine(), "target": a.target,
              "repo_id": repo, "repo_type": kind, "endpoint": endpoint, "token_source": source,
              "huggingface_hub": huggingface_hub.__version__, "folder": folder.name, "files_listed": len(listing),
              "bytes_listed": total, "files_matched": 0, "files": [], "problems": [], "ok": False}
    try:
        rep.say(f"fetch: {repo} ({kind}); token from the {source}; huggingface_hub {huggingface_hub.__version__}, "
                f"{record['machine']}")
        info = api_factory(endpoint, token).repo_info(repo_id=repo, repo_type=kind, files_metadata=True)
        head, private = info.sha, bool(info.private)
        record.update(head=head, private=private)
        hub_problems = compare_hub_list(listing, info.siblings)
        if hub_problems:
            for p in hub_problems:
                rep.fail(p)
            rep.say(f"fetch: FAILED. The Hub's file list differs from the list in {Path(a.bundle).name}/{a.target}.files.json, "
                    f"so nothing was downloaded.")
            record["problems"] = hub_problems
            _write_json(a.out_dir, f"roundtrip_{a.target}_fetch.json", record)
            rep.close()
            return 1
        rep.say(f"fetch: head {head}, {'private' if private else 'PUBLIC'}; {len(listing)} files, {total} bytes listed; "
                f"free disk {free_before / 1e9:.1f} GB; downloading that commit into the empty folder {folder.name}")
        t0 = time.monotonic()
        with pub._Heartbeat(rep.say, "download", HEARTBEAT_SECONDS):
            downloader(repo_id=repo, repo_type=kind, revision=head, local_dir=str(folder), token=token, endpoint=endpoint)
        seconds = time.monotonic() - t0
        shutil.rmtree(folder / ".cache", ignore_errors=True)
        rep.say(f"fetch: downloaded in {seconds:.1f} s ({total / 1e6 / max(seconds, 1e-9):.1f} MB/s); "
                f"checking every file against the list")
        rows, problems = verify_download(folder, listing, say=rep.say)
    except Exception as e:  # the Hub, the network or the disk: say what, without the token
        message = pub.redact(f"{type(e).__name__}: {e}", token)
        rep.fail(message)
        record["problems"] = [message]
        _write_json(a.out_dir, f"roundtrip_{a.target}_fetch.json", record)
        rep.close()
        return 1
    matched = sum(r["match"] for r in rows)
    record.update(seconds=seconds, files=rows, files_matched=matched, problems=problems, ok=not problems,
                  disk_free_bytes_before=free_before, disk_free_bytes_after=free_bytes(folder))
    if problems:
        for p in problems:
            rep.fail(p)
        rep.say(f"fetch: FAILED. {matched} of {len(listing)} files match the list.")
    else:
        rep.say(f"fetch: ok. {matched} of {len(listing)} files match the list (size and SHA-256), "
                f"head {head}, {'private' if private else 'PUBLIC'}.")
    _write_json(a.out_dir, f"roundtrip_{a.target}_fetch.json", record)
    rep.close()
    return 0 if record["ok"] else 1


# ------------------------------------------------------------------------------------------------ predict

class _Backend:
    """What `predict` needs from a model: its inputs, how to load a folder, and how to run the 200 messages."""

    package = None   # the packaging script that holds the fitting script's reference and `run_single`

    def _pkg(self):
        raise NotImplementedError

    def _args(self):
        pkg = self._pkg()
        return argparse.Namespace(rows=pkg.ROWS_PATH, manifest=pkg.MANIFEST_PATH, features=pkg.FEATURES_PATH,
                                  head=pkg.HEAD_PATH, predictions=pkg.PREDICTIONS_PATH)

    def load_inputs(self):
        return self._pkg().load_inputs(self._args())

    def _common_versions(self) -> dict:
        import numpy
        import torch
        import transformers

        return {"python": platform.python_version(), "numpy": numpy.__version__, "torch": torch.__version__,
                "transformers": transformers.__version__, "threads": torch.get_num_threads()}


class BgeBackend(_Backend):
    name = "model-bge"
    load_call = "SentenceTransformer(<dir>)"

    def _pkg(self):
        import package_bge
        return package_bge

    def versions(self):
        import sentence_transformers
        return {**self._common_versions(), "sentence_transformers": sentence_transformers.__version__}

    def load(self, folder):
        from sentence_transformers import SentenceTransformer

        pkg = self._pkg()
        t0 = time.perf_counter()
        model = SentenceTransformer(str(folder)).eval()
        info = {"seconds": time.perf_counter() - t0, "modules": [type(x).__name__ for x in model],
                "dtype": str(next(model.parameters()).dtype), "output_dimension": model.get_sentence_embedding_dimension(),
                "pooling": model[1].get_pooling_mode_str(), "max_seq_length": int(model.max_seq_length)}
        problems = []
        if info["modules"] != pkg.MODULES:
            problems.append(f"modules are {info['modules']}, not {pkg.MODULES}")
        if info["dtype"] != "torch.float32":
            problems.append(f"the default load gives {info['dtype']}, not torch.float32")
        if (info["output_dimension"], info["pooling"], info["max_seq_length"]) != (len(pkg.ROUTES), "cls", pkg.MAX_LENGTH):
            problems.append(f"output dimension {info['output_dimension']}, pooling {info['pooling']}, "
                            f"max_seq_length {info['max_seq_length']}")
        info["problems"] = problems
        return model, info

    def run(self, model, data, say):
        texts = [r["text"] for r in data["test"]]
        return self._pkg().run_single(model, texts, data["ref"], data["pred"], say=say)


class QwenBackend(_Backend):
    name = "model-qwen"
    load_call = "AutoModelForSequenceClassification.from_pretrained(<dir>)"

    def _pkg(self):
        sys.path.insert(0, str(HERE / "qwen"))
        import package_model
        return package_model

    def versions(self):
        return self._common_versions()

    def load(self, folder):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        pkg = self._pkg()
        t0 = time.perf_counter()
        tok = AutoTokenizer.from_pretrained(folder)
        model, loading = AutoModelForSequenceClassification.from_pretrained(folder, output_loading_info=True)
        model.eval()
        cfg = model.config
        info = {"seconds": time.perf_counter() - t0, "dtype": str(model.dtype), "architectures": cfg.architectures,
                "pad_token_id": cfg.get_text_config().pad_token_id,
                "missing_keys": sorted(loading.get("missing_keys", [])),
                "unexpected_keys": sorted(loading.get("unexpected_keys", [])),
                "mismatched_keys": [str(x) for x in loading.get("mismatched_keys", [])],
                "parameters": sum(p.numel() for p in model.parameters())}
        problems = []
        if info["missing_keys"] or info["unexpected_keys"] or info["mismatched_keys"]:
            problems.append(f"loading reported missing {info['missing_keys']}, unexpected {info['unexpected_keys']}, "
                            f"mismatched {info['mismatched_keys']}")
        if info["dtype"] != "torch.float32":
            problems.append(f"the default load gives {info['dtype']}, not torch.float32")
        if info["architectures"] != ["Qwen3_5ForSequenceClassification"]:
            problems.append(f"architectures is {info['architectures']}")
        if info["pad_token_id"] != pkg.PAD_ID:
            problems.append(f"pad_token_id is {info['pad_token_id']}, not {pkg.PAD_ID}")
        if [cfg.id2label[i] for i in range(len(pkg.ROUTES))] != pkg.ROUTES:
            problems.append("id2label is not the route list")
        info["problems"] = problems
        return (model, tok), info

    def run(self, handle, data, say):
        model, tok = handle
        texts = [r["text"] for r in data["test"]]
        return self._pkg().run_single(model, tok, texts, data["ref"], data["pred"], say=say)


BACKENDS = {"model-bge": BgeBackend, "model-qwen": QwenBackend}


def run_predict(a, backend=None) -> int:
    try:
        if a.target not in MODELS:
            raise UsageError(f"{a.target!r} has no model to load; the targets are {', '.join(MODELS)}")
        folder = Path(a.dir)
        if not folder.is_dir():
            raise UsageError(f"the folder {folder} does not exist")
        listing = pub.load_listing(Path(a.bundle) / f"{a.target}.files.json")
        repo = repo_id(getattr(a, "org", pub.DEFAULT_ORG), a.target)
    except (pub.PublishError, RoundTripError) as e:
        _fail(str(e))
        return 2 if isinstance(e, (pub.UsageError, UsageError)) else 1
    backend = backend or BACKENDS[a.target]()
    rep = Reporter(Path(a.out_dir) / f"roundtrip_{a.target}_predict.log")
    free_before = disk_free(folder)
    record = {"task": TASK, "command": "predict", "date": _now(), "machine": _machine(), "target": a.target,
              "repo_id": repo, "folder": folder.name, "token_used": False, "call": backend.load_call,
              "files_listed": len(listing), "files_matched": 0, "files": [], "problems": [], "ok": False,
              "disk_free_bytes": free_before}

    def finish(problems: list[str]) -> int:
        record["problems"] = problems
        record["ok"] = not problems
        for p in problems:
            rep.fail(p)
        _write_json(a.out_dir, f"roundtrip_{a.target}_predict.json", record)
        rep.close()
        return 0 if not problems else 1

    try:
        rep.say(f"predict: {repo} from the folder {folder.name}, no token; {record['machine']}; free disk {free_before / 1e9:.1f} GB")
        rows, problems = verify_download(folder, listing, say=rep.say)
        record.update(files=rows, files_matched=sum(r["match"] for r in rows))
        if problems:
            rep.say(f"predict: FAILED. The folder differs from the list, so nothing was loaded ({record['files_matched']} of {len(listing)} files match).")
            return finish(problems)
        rep.say(f"predict: the folder matches the list: {record['files_matched']} of {len(listing)} files (size and SHA-256)")
        record["versions"] = backend.versions()
        data = backend.load_inputs()
        rep.say(f"predict: reference = the fitting script's stored predictions on {len(data['test'])} test messages; "
                f"it gets {data['correct']} right")
        model, info = backend.load(folder)
        load_problems = list(info.pop("problems"))
        record["load"] = info
        rep.say(f"predict: loaded with {backend.load_call} in {info['seconds']:.1f} s; "
                + ", ".join(f"{k} {v}" for k, v in info.items() if k != "seconds"))
        if load_problems:
            rep.say("predict: FAILED. The load reported a problem, so no message was run.")
            return finish(load_problems)
        summary = backend.run(model, data, rep.say)
    except Exception as e:  # a model that does not load or run: say what and fail
        return finish([f"{type(e).__name__}: {e}"])
    record.update({k: summary[k] for k in ("n", "disagreements", "disagree_at", "max_abs_diff", "tolerance", "seconds",
                                           "seconds_per_message", "mode") if k in summary})
    record.update(reference_correct=data["correct"], disk_free_bytes_after=disk_free(folder))
    problems = verdict(summary, EXPECTED_N, TOLERANCE)
    rep.say(f"predict: {summary['n']} messages, {summary['disagreements']} label disagreements with the fitting script, "
            f"largest logit difference {summary['max_abs_diff']:.2e} (limit {TOLERANCE:g}), "
            f"{summary['seconds_per_message']:.3f} s per message")
    rep.say("predict: ok. The model loaded from the folder predicts like the fitting script on all 200." if not problems
            else "predict: FAILED.")
    return finish(problems)


# ------------------------------------------------------------------------------------------------ command line

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--dir", required=True, help="the folder: empty for fetch and run, the model folder for predict")
    common.add_argument("--bundle", default=str(ROOT / ".hf-bundle"), help="folder with <target>.files.json")
    common.add_argument("--out-dir", default=str(HERE), help="where the .json and .log records go")
    fetching = argparse.ArgumentParser(add_help=False)
    fetching.add_argument("--org", default=pub.DEFAULT_ORG)
    fetching.add_argument("--endpoint", default=pub.DEFAULT_ENDPOINT, help="the Hub; https, or http on localhost for tests")
    fetching.add_argument("--env-file", default=str(pub.DEFAULT_ENV_FILE), help="read the token from here when the environment has none")
    fetching.add_argument("--min-free-gb", type=float, default=MARGIN_GB, help="free disk to keep beside the download")
    f = sub.add_parser("fetch", parents=[common, fetching], help="download a private repository and check its files")
    f.add_argument("--target", required=True, choices=list(pub.REPOS))
    p = sub.add_parser("predict", parents=[common], help="load a folder (no token) and predict the 200 test messages")
    p.add_argument("--target", required=True, choices=list(MODELS))
    r = sub.add_parser("run", parents=[common, fetching], help="fetch, then predict")
    r.add_argument("--target", required=True, choices=list(MODELS))
    return ap


def main(argv=None, environ=None, api_factory=pub.make_api, downloader=hub_download) -> int:
    environ = os.environ if environ is None else environ
    a = build_parser().parse_args(argv)
    if a.command in ("fetch", "run"):
        code = run_fetch(a, environ, api_factory=api_factory, downloader=downloader)
        if a.command == "fetch" or code != 0:
            return code
    if a.command in ("predict", "run"):
        # a folder load needs no network and no token: make that true of this process, not only of the call
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ.pop(pub.TOKEN_VARIABLE, None)
        return run_predict(a)
    return 2


if __name__ == "__main__":
    sys.exit(main())
