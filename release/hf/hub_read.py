"""Read the three Hub repositories of the release and compare them with the file lists (task 3.1 of docs/hf_meanpool_plan.md).

    python hub_read.py [--upload DIR] [--out FILE] [--org NAME] [--endpoint URL] [--env-file FILE]

For each of model A, model B and the dataset: ask the Hub (with the token) whether the repository is private, which
commit is its head and which files it holds; compare every listed file by size and hash with `publish.compare_remote`
(the SHA-256 the Hub keeps for an LFS file, the git blob id for any other); then ask WITHOUT a token for the
repository's API page and its `README.md`, which must both answer 401. The lists are `<upload>/<target>.files.json`
and the local copies `<upload>/<target>/` (the folder `publish.py --upload` read).

This script only reads. It calls `repo_info` and nothing that writes. The record holds no token, user name or local
path. The exit code is 0 when all three repositories agree, 1 when one does not or the Hub cannot be read, and 2 when
the call was wrong (no token, an endpoint that is not https, a list that does not exist)."""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
from pathlib import Path

import publish
from meanpool_release import anonymous_status

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

TASK = "3.1 of docs/hf_meanpool_plan.md"
DEFAULT_OUT = HERE / "hub_read_after_meanpool.json"


def hub_paths(endpoint: str, repo_id: str, repo_type: str) -> tuple[str, str]:
    """The API page of the repository and the `resolve` URL of its README, as an anonymous visitor would ask."""
    kind = "datasets" if repo_type == "dataset" else "models"
    prefix = "datasets/" if repo_type == "dataset" else ""
    return f"{endpoint}/api/{kind}/{repo_id}", f"{endpoint}/{prefix}{repo_id}/resolve/main/README.md"


def read_repo(api, org, target, folder, listing, fetch, endpoint=publish.DEFAULT_ENDPOINT, token="") -> dict:
    """The record of one repository. Raises PublishError, with the token removed, when the Hub cannot be read."""
    name, rtype = publish.REPOS[target]
    repo_id = f"{org}/{name}"
    rec = {"target": target, "repo_id": repo_id, "repo_type": rtype, "url": publish.hub_url(endpoint, repo_id, rtype),
           "private": None, "sha": None, "files_listed": len(listing), "files_matched": 0, "hub_files": 0,
           "hub_own_files": {}, "bytes_listed": sum(f["bytes"] for f in listing), "anonymous": [], "problems": [],
           "ok": False}
    try:
        info = api.repo_info(repo_id=repo_id, repo_type=rtype, files_metadata=True)
    except Exception as e:  # the classes differ between library versions; the text is what a person needs
        raise publish.PublishError(f"{target}: reading the repository failed: {type(e).__name__}: "
                                   f"{publish.redact(e, token)[:300]}") from None
    rec["private"], rec["sha"] = bool(info.private), getattr(info, "sha", None)
    siblings = list(info.siblings or [])
    rec["hub_files"] = len(siblings)
    rec["hub_own_files"] = {publish._get(s, "rfilename"): publish._get(s, "size") for s in siblings
                            if publish._get(s, "rfilename") in publish.HUB_OWN_FILES}
    rows, problems = publish.compare_remote(listing, siblings, folder)
    rec["files_matched"], rec["problems"] = sum(1 for r in rows if r["match"]), problems
    if not info.private:
        rec["problems"].append(f"{repo_id} is public")
    for url in hub_paths(endpoint, repo_id, rtype):
        try:
            status = fetch(url)
        except Exception as e:  # a network error: the row says so and the record is not ok
            rec["anonymous"].append({"url": url, "status": None, "error": type(e).__name__})
            rec["problems"].append(f"anonymous request to {url} failed: {type(e).__name__}")
            continue
        rec["anonymous"].append({"url": url, "status": status})
        if status != 401:
            rec["problems"].append(f"anonymous request to {url} answered {status}, not 401")
    rec["ok"] = not rec["problems"] and rec["files_matched"] == rec["files_listed"] and bool(rec["private"])
    return rec


def _fail(text: str) -> None:
    print(f"hub_read: {text}", file=sys.stderr, flush=True)


def _say(text: str) -> None:
    print(text, flush=True)


def main(argv=None, environ=None, api_factory=None, fetch=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--upload", default=str(ROOT / ".hf-upload"))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--org", default=publish.DEFAULT_ORG)
    ap.add_argument("--endpoint", default=publish.DEFAULT_ENDPOINT)
    ap.add_argument("--env-file", default=str(publish.DEFAULT_ENV_FILE))
    a = ap.parse_args(argv)
    environ = os.environ if environ is None else environ
    api_factory = api_factory or publish.make_api
    fetch = fetch or anonymous_status
    upload, token = Path(a.upload), ""
    try:
        endpoint = publish.check_endpoint(a.endpoint)
        lists = {}
        for target in publish.REPOS:
            path = upload / f"{target}.files.json"
            if not path.is_file():
                raise publish.UsageError(f"the list {path.name} does not exist in {upload.name}")
            try:
                lists[target] = json.loads(path.read_text())
            except ValueError:
                raise publish.UsageError(f"the list {path.name} is not valid JSON") from None
        token, source = publish.find_token(environ, a.env_file)
        api = api_factory(endpoint, token)
        repos = []
        for target in publish.REPOS:
            rec = read_repo(api, a.org, target, upload / target, lists[target], fetch, endpoint, token)
            repos.append(rec)
            _say(f"{rec['repo_id']}: private {'yes' if rec['private'] else 'NO'}, head {rec['sha']}, "
                 f"{rec['files_matched']} of {rec['files_listed']} listed files match, {rec['hub_files']} on the Hub, "
                 f"anonymous {[r['status'] for r in rec['anonymous']]}")
            for p in rec["problems"]:
                _say(f"  problem: {p}")
    except publish.UsageError as e:
        _fail(publish.redact(e, token))
        return 2
    except publish.PublishError as e:
        _fail(publish.redact(e, token))
        return 1
    problems = [f"{r['target']}: {p}" for r in repos for p in r["problems"]]
    record = {"task": TASK, "date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
              "endpoint": endpoint, "token_source": source, "org": a.org, "repos": repos, "problems": problems,
              "ok": all(r["ok"] for r in repos)}
    Path(a.out).write_text(json.dumps(record, indent=2) + "\n")
    _say(f"record: {Path(a.out).name}, ok: {record['ok']}")
    return 0 if record["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
