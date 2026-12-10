"""Upload and round trip of the mean-pooled head (task 2.2 of docs/hf_meanpool_plan.md).

    python meanpool_release.py stage        --build-record bundle_build.json [--bundle DIR] [--upload DIR]
    python meanpool_release.py merge-upload --base publish_upload.json --run publish_upload_meanpool.json
    python meanpool_release.py anonymous    [--out FILE] [--repo ID] [--paths NAME ...]
    python meanpool_release.py record       --fetch F --predict P --check C --upload-run U --anonymous A --disk-log L --out FILE

`stage` makes `.hf-upload/model-qwen` (the files of the first upload, task 3.2) equal to the 13 files of the Hetzner
rebuild (task 2.1): it copies the changed and new files from `.hf-bundle/model-qwen`, keeps every file that already
equals its entry (the 3.4 GB weights are never copied), writes `model-qwen.files.json` from the build record, and
changes nothing when a file differs from its entry or a file is not listed. `publish.py --upload --bundle .hf-upload
--only model-qwen` then uploads from there.

`merge-upload` adds the record of that run to `publish_upload.json` as an entry of `updates`. The record of task 3.2
(`repos`) stays as it was, because other records and tests cite its head and its 11 files.

`anonymous` asks the Hub for the repository and for two of its files WITHOUT a token and records the HTTP status of each.

`record` builds `roundtrip_model-qwen_mean_pooled.json` from the records of the parts: the download (`roundtrip.py
fetch`), the last-token run (`roundtrip.py predict`), the mean-pooled run (`qwen/mean_pooled_check.py`), the upload,
the anonymous requests and the Hetzner disk log. It decides the acceptance criterion and lists every way it failed.

The exit code is 0 on success, 1 when a check fails, and 2 when the call was wrong (a missing input file).
Nothing here reads or prints a token."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import re
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

TASK = "2.2 of docs/hf_meanpool_plan.md"
REPO_ID = "chelseaai/meridian-router-qwen3.5-0.8b"
TARGET = "model-qwen"
WEIGHTS = "model.safetensors"
EXPECTED_N = 200                 # test messages
EXPECTED_LAST_TOKEN = 181        # right of 200, the primary head (results.json: test.k)
EXPECTED_MEAN_POOLED = 192       # right of 200, the post hoc head (results.json: comparison_rows.mean_pooled.test.k)
FILES_AFTER_UPLOAD = 13          # the repository after this task
MIN_FREE_KB = 5 * 1024 * 1024    # the plan stops below 5 GB free on Hetzner
DISK_SLACK_KB = 1024             # logs and caches may differ by this much between the two readings
ANONYMOUS_PATHS = ("README.md", "head_mean_pooled.safetensors")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_COMMIT = re.compile(r"^[0-9a-f]{40}$")
CHUNK = 8 * 1024 * 1024


class StageError(Exception):
    """A problem the person running the script can act on."""


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _read_json(path, what):
    path = Path(path)
    if not path.is_file():
        raise StageError(f"{what} {path.name} does not exist")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        raise StageError(f"{what} {path.name} is not valid JSON") from None


# ------------------------------------------------------------------------------------------------ stage

def _matches(path: Path, entry: dict) -> bool:
    return path.is_file() and path.stat().st_size == entry["bytes"] and file_sha256(path) == entry["sha256"]


def stage(build_record, bundle, upload, say=print) -> dict:
    """Make `<upload>/model-qwen` equal to the files of `build_record` and write `<upload>/model-qwen.files.json`.

    Every check runs before anything is copied. Returns the sorted names that were `copied` and `kept`."""
    record = _read_json(build_record, "the build record")
    target = (record.get("targets") or {}).get(TARGET) or {}
    if target.get("weights") != "verified":
        raise StageError(f"the build record did not verify the weights of {TARGET} (weights: {target.get('weights')!r}); "
                         f"the weights are the one file this upload must leave unchanged")
    files = target.get("files")
    if not isinstance(files, list) or not files:
        raise StageError("the build record lists no files for model-qwen")
    for f in files:
        if not (isinstance(f, dict) and isinstance(f.get("path"), str) and isinstance(f.get("bytes"), int)
                and isinstance(f.get("sha256"), str) and _SHA256.match(f["sha256"])):
            raise StageError(f"the build record has a malformed entry: {f!r}")
    src_dir, dst_dir = Path(bundle) / TARGET, Path(upload) / TARGET
    for folder, name in ((src_dir, "the bundle folder"), (dst_dir, "the upload folder")):
        if not folder.is_dir():
            raise StageError(f"{name} {folder.parent.name}/{folder.name} does not exist")
    listed = {f["path"] for f in files}
    problems, copy, kept = [], [], []
    for f in files:
        name = f["path"]
        if _matches(dst_dir / name, f):
            kept.append(name)
            continue
        src = src_dir / name
        if not src.is_file():
            state = "differs from the build record in the upload folder" if (dst_dir / name).is_file() else "is missing from the upload folder"
            problems.append(f"{name}: {state} and is not in the bundle")
        elif not _matches(src, f):
            problems.append(f"{name}: the bundle copy has another size or hash than the build record")
        else:
            copy.append(name)
    for p in sorted(dst_dir.rglob("*")):
        rel = p.relative_to(dst_dir).as_posix()
        if p.is_file() and rel not in listed:
            problems.append(f"{rel}: in the upload folder but not in the build record")
    if problems:
        raise StageError("nothing was copied:\n  " + "\n  ".join(problems))
    for name in copy:
        shutil.copyfile(src_dir / name, dst_dir / name)
        say(f"copied {name} ({(dst_dir / name).stat().st_size} bytes)")
    entries = {f["path"]: f for f in files}
    for name in copy:
        if not _matches(dst_dir / name, entries[name]):
            raise StageError(f"{name}: the copy differs from the build record")
    (Path(upload) / f"{TARGET}.files.json").write_text(json.dumps(files, indent=2) + "\n")
    return {"copied": sorted(copy), "kept": sorted(kept), "listed": len(files)}


# ------------------------------------------------------------------------------------------------ merge-upload

def merge_upload(base: dict, run: dict, run_name: str) -> dict:
    """Add the upload run `run` (the record `publish.py --upload --only model-qwen --json` wrote) to `base["updates"]`."""
    if run.get("ok") is not True or run.get("targets") != [TARGET] or len(run.get("repos") or []) != 1:
        raise StageError("the run record is not one clean upload of model A (ok, one target, one repository)")
    r = run["repos"][0]
    if r.get("repo_id") != REPO_ID:
        raise StageError(f"the run uploaded {r.get('repo_id')!r}, not model A ({REPO_ID})")
    if r.get("ok") is not True:
        raise StageError("the upload of model A did not end ok")
    if r.get("private") is not True:
        raise StageError("the repository is not private")
    if r.get("problems"):
        raise StageError(f"the upload has problems: {r['problems']}")
    new = r.get("sha")
    if not isinstance(new, str) or not _COMMIT.match(new):
        raise StageError(f"the head {new!r} is not a 40-digit commit id")
    base_repo = next((x for x in base.get("repos") or [] if x.get("target") == TARGET), None)
    if base_repo is None:
        raise StageError("the base record has no model-qwen repository")
    updates = [u for u in base.get("updates") or [] if u.get("sha") != new]
    chain = [base_repo["sha"]] + [u["sha"] for u in updates]
    previous = chain[-1]
    if new == previous:
        raise StageError(f"the head did not move: it is still {new[:12]}")
    files = r.get("files") or []
    matched = sum(1 for f in files if f.get("match") is True)
    if not files or matched != len(files):
        raise StageError(f"only {matched} of {len(files)} files match on the Hub")
    old = {f["path"]: (f["bytes"], f["sha256"]) for f in base_repo.get("files") or []}
    weights = next((f for f in files if f["path"] == WEIGHTS), None)
    if weights is None or old.get(WEIGHTS) != (weights["bytes"], weights["sha256"]) or weights.get("hub_check") != "lfs-sha256":
        raise StageError("the weights differ from the record of task 3.2 (size or SHA-256), so the upload changed them")
    weight_commits = [c for c in r.get("commits") or [] if c.get("label") == WEIGHTS]
    if not weight_commits or any(c.get("new") for c in weight_commits):
        raise StageError("the weights were committed again; they must stay as they were")
    changed = [{k: f[k] for k in ("path", "bytes", "sha256", "hub_check", "match")}
               for f in files if old.get(f["path"]) != (f["bytes"], f["sha256"])]
    update = {"task": TASK, "date": run.get("date"), "target": TARGET, "repo_id": REPO_ID, "private": True,
              "previous_sha": previous, "sha": new, "record": run_name, "files_listed": len(files),
              "files_matched": matched, "changed_files": changed,
              "weights": {"path": WEIGHTS, "sha256": weights["sha256"], "new_commit": False}}
    out = dict(base)
    out["updates"] = updates + [update]
    return out


# ------------------------------------------------------------------------------------------------ anonymous

def anonymous_status(url: str, timeout: float = 20.0) -> int:
    """The HTTP status of a GET to `url` with no token and no other header of ours. The body is not read."""
    if not url.startswith("https://"):
        raise ValueError(f"{url!r} must be an https URL")
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="GET"), timeout=timeout) as response:
            return int(response.status)
    except urllib.error.HTTPError as e:
        return int(e.code)


def anonymous_check(repo_id: str, paths, fetch=anonymous_status, endpoint="https://huggingface.co") -> list[dict]:
    """One row per request: the repository's API page, then `resolve/main/<path>` for each path. A request that fails
    to reach the Hub gets `status: None` and the name of the error."""
    urls = [f"{endpoint}/api/models/{repo_id}"] + [f"{endpoint}/{repo_id}/resolve/main/{p}" for p in paths]
    rows = []
    for url in urls:
        try:
            rows.append({"url": url, "status": fetch(url)})
        except Exception as e:  # a network error: the row says so, and the round trip record fails on it
            rows.append({"url": url, "status": None, "error": type(e).__name__})
    return rows


# ------------------------------------------------------------------------------------------------ the round trip record

def parse_disk_log(text: str) -> tuple[int, int]:
    """Free kilobytes before and after, from a log with a `BEFORE` and an `AFTER` block that each hold the `df -k` row
    of the root disk (`/dev/... total used available percent /`)."""
    found = {}
    block = None
    for line in text.splitlines():
        head = line.split(" ", 1)[0]
        if head in ("BEFORE", "AFTER"):
            block = head
        elif block and block not in found and line.startswith("/dev/"):
            parts = line.split()
            if len(parts) >= 4 and parts[3].isdigit():
                found[block] = int(parts[3])
    if len(found) != 2:
        raise ValueError("the disk log needs a BEFORE and an AFTER block, each with a `df -k` row")
    return found["BEFORE"], found["AFTER"]


def roundtrip_record(fetch, predict, check, upload, anonymous, disk, date=None) -> dict:
    """The acceptance criterion of task 2.2 from the records of its parts. `ok` is True when `problems` is empty."""
    problems = []
    if fetch.get("ok") is not True:
        problems.append(f"the fetch did not end ok: {fetch.get('problems')}")
    if fetch.get("private") is not True:
        problems.append("the repository is not private after the upload")
    if upload.get("sha") != fetch.get("head"):
        problems.append(f"the downloaded head {str(fetch.get('head'))[:12]} is not the uploaded head {str(upload.get('sha'))[:12]}")
    if fetch.get("files_listed") != FILES_AFTER_UPLOAD or fetch.get("files_matched") != fetch.get("files_listed"):
        problems.append(f"{fetch.get('files_matched')} of {fetch.get('files_listed')} downloaded files match the list; "
                        f"the repository holds {FILES_AFTER_UPLOAD} files")
    if predict.get("ok") is not True:
        problems.append(f"the last-token run did not end ok: {predict.get('problems')}")
    if predict.get("n") != EXPECTED_N:
        problems.append(f"the last-token run covers {predict.get('n')} messages, expected {EXPECTED_N}")
    if predict.get("disagreements") != 0:
        problems.append(f"{predict.get('disagreements')} of {predict.get('n')} last-token predictions differ from the stored ones")
    if predict.get("reference_correct") != EXPECTED_LAST_TOKEN:
        problems.append(f"the stored last-token predictions get {predict.get('reference_correct')} right, expected {EXPECTED_LAST_TOKEN}")
    if predict.get("token_used") is not False:
        problems.append("the last-token run was not tokenless")
    if check.get("ok") is not True:
        problems.append(f"the mean-pooled check did not end ok: {check.get('problems')}")
    if check.get("probe") is not False:
        problems.append("the mean-pooled check was a probe, not the 200 messages")
    if check.get("n") != EXPECTED_N:
        problems.append(f"the mean-pooled check covers {check.get('n')} messages, expected {EXPECTED_N}")
    if check.get("right") != EXPECTED_MEAN_POOLED:
        problems.append(f"the mean-pooled head got {check.get('right')} right, expected {EXPECTED_MEAN_POOLED}")
    for key, what in (("differing_from_recomputed", "recomputed from the head file and the features"),
                      ("differing_from_stored", "stored")):
        if check.get(key) != 0:
            problems.append(f"{check.get(key)} mean-pooled predictions differ from the {what} ones")
    if check.get("offline") is not True:
        problems.append("the mean-pooled check did not run offline")
    for name, rec, listed, matched in (("last-token", predict, predict.get("files_listed"), predict.get("files_matched")),
                                       ("mean-pooled", check, (check.get("files") or {}).get("listed"),
                                        (check.get("files") or {}).get("matched"))):
        if listed is None or matched is None:
            problems.append(f"the {name} record does not say which files it checked on Hetzner")
        elif listed != FILES_AFTER_UPLOAD or matched != listed:
            problems.append(f"the copy on Hetzner has {matched} of {listed} files matching the list for the {name} run; "
                            f"expected {FILES_AFTER_UPLOAD} of {FILES_AFTER_UPLOAD}")
    if not anonymous:
        problems.append("no anonymous request was made")
    for row in anonymous or []:
        if row.get("status") != 401:
            problems.append(f"an anonymous request to {row.get('url')} answered {row.get('status')}, expected 401")
    before, after = disk.get("before_kb"), disk.get("after_kb")
    if not (isinstance(before, int) and isinstance(after, int)):
        problems.append("the Hetzner disk reading before or after is missing")
    else:
        if before < MIN_FREE_KB:
            problems.append(f"Hetzner had {before} KB free before the run, under the 5 GB the plan requires")
        if after < before - DISK_SLACK_KB:
            problems.append(f"Hetzner has {before - after} KB less free after the run: the scratch folders were not removed")
    return {
        "task": TASK, "command": "roundtrip_mean_pooled", "date": date or _now(), "repo_id": REPO_ID,
        "private": fetch.get("private"), "head": fetch.get("head"), "previous_head": upload.get("previous_sha"),
        "upload": upload,
        "downloaded": {"files_listed": fetch.get("files_listed"), "files_matched": fetch.get("files_matched"),
                       "seconds": fetch.get("seconds"),
                       "on_hetzner": {"files_listed": predict.get("files_listed"), "files_matched": predict.get("files_matched")}},
        "last_token": {"call": predict.get("call"), "n": predict.get("n"), "right": predict.get("reference_correct"),
                       "differing_from_stored": predict.get("disagreements"), "max_abs_diff": predict.get("max_abs_diff"),
                       "seconds_per_message": predict.get("seconds_per_message"), "token_used": predict.get("token_used")},
        "mean_pooled": {"example": "mean_pooled_example.py", "n": check.get("n"), "right": check.get("right"),
                        "differing_from_recomputed": check.get("differing_from_recomputed"),
                        "differing_from_stored": check.get("differing_from_stored"),
                        "seconds_per_message": check.get("seconds_per_message"), "peak_rss_mb": check.get("peak_rss_mb"),
                        "post_hoc": True},
        "anonymous": anonymous,
        "hetzner_disk_kb": {"before": before, "after": after, "log": disk.get("log")},
        "problems": problems, "ok": not problems,
    }


# ------------------------------------------------------------------------------------------------ command line

def _fail(text: str) -> None:
    print(f"meanpool_release: {text}", file=sys.stderr, flush=True)


def _write(path, data) -> None:
    Path(path).write_text(json.dumps(data, indent=2) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("stage", help="make .hf-upload/model-qwen equal to the 13 files of the Hetzner rebuild")
    s.add_argument("--build-record", default=str(HERE / "qwen" / "bundle_build.json"))
    s.add_argument("--bundle", default=str(ROOT / ".hf-bundle"))
    s.add_argument("--upload", default=str(ROOT / ".hf-upload"))
    m = sub.add_parser("merge-upload", help="add an upload run to publish_upload.json as an update")
    m.add_argument("--base", default=str(HERE / "publish_upload.json"))
    m.add_argument("--run", default=str(HERE / "publish_upload_meanpool.json"))
    a = sub.add_parser("anonymous", help="ask the Hub for the repository and two files without a token")
    a.add_argument("--repo", default=REPO_ID)
    a.add_argument("--paths", nargs="+", default=list(ANONYMOUS_PATHS))
    a.add_argument("--out", default=None)
    r = sub.add_parser("record", help="build roundtrip_model-qwen_mean_pooled.json from the records of the parts")
    r.add_argument("--fetch", required=True)
    r.add_argument("--predict", required=True)
    r.add_argument("--check", required=True)
    r.add_argument("--upload-run", default=str(HERE / "publish_upload_meanpool.json"))
    r.add_argument("--upload-base", default=str(HERE / "publish_upload.json"))
    r.add_argument("--anonymous", required=True)
    r.add_argument("--disk-log", required=True)
    r.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    try:
        if args.command == "stage":
            got = stage(args.build_record, args.bundle, args.upload)
            print(f"stage: copied {len(got['copied'])} files, kept {len(got['kept'])} files as they were, "
                  f"wrote {TARGET}.files.json with {got['listed']} files", flush=True)
            return 0
        if args.command == "merge-upload":
            base = _read_json(args.base, "the base record")
            run = _read_json(args.run, "the run record")
            merged = merge_upload(base, run, Path(args.run).name)
            _write(args.base, merged)
            u = merged["updates"][-1]
            print(f"merge-upload: {u['repo_id']} head {u['previous_sha'][:12]} -> {u['sha'][:12]}, "
                  f"{u['files_matched']} of {u['files_listed']} files match, {len(u['changed_files'])} changed or new", flush=True)
            return 0
        if args.command == "anonymous":
            rows = anonymous_check(args.repo, args.paths)
            for row in rows:
                print(f"anonymous: {row['status']}  {row['url']}", flush=True)
            if args.out:
                _write(args.out, rows)
            return 0 if rows and all(x["status"] == 401 for x in rows) else 1
        fetch = _read_json(args.fetch, "the fetch record")
        predict = _read_json(args.predict, "the last-token record")
        check = _read_json(args.check, "the mean-pooled record")
        run = _read_json(args.upload_run, "the upload run record")
        base = _read_json(args.upload_base, "the upload record")
        rows = _read_json(args.anonymous, "the anonymous record")
        log = Path(args.disk_log)
        if not log.is_file():
            raise StageError(f"the disk log {log.name} does not exist")
        before, after = parse_disk_log(log.read_text())
        update = next((u for u in base.get("updates") or [] if u.get("sha") == run["repos"][0]["sha"]), None)
        if update is None:
            raise StageError("publish_upload.json has no update for this upload run: run merge-upload first")
        upload = {"sha": update["sha"], "previous_sha": update["previous_sha"], "record": Path(args.upload_run).name}
        record = roundtrip_record(fetch, predict, check, upload, rows,
                                  {"before_kb": before, "after_kb": after, "log": log.name})
        _write(args.out, record)
        for p in record["problems"]:
            _fail(p)
        print(f"record: {'ok' if record['ok'] else 'FAILED'}. last-token {record['last_token']['right']} of 200, "
              f"{record['last_token']['differing_from_stored']} differing; mean-pooled {record['mean_pooled']['right']} of 200, "
              f"{record['mean_pooled']['differing_from_stored']} differing", flush=True)
        return 0 if record["ok"] else 1
    except StageError as e:
        _fail(str(e))
        return 1
    except (ValueError, KeyError, OSError) as e:
        _fail(f"{type(e).__name__}: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
