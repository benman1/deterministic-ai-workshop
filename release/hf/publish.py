"""Preflight and private upload to Hugging Face (tasks 3.1 and 3.2 of docs/hf_release_plan.md).

    python publish.py --dry-run [--org chelseaai] [--endpoint URL] [--env-file FILE] [--json FILE]
    python publish.py --upload  [--bundle DIR] [--only TARGET ...] [--org chelseaai] [--endpoint URL]
                                [--env-file FILE] [--json FILE]

`--dry-run` finds the access token in the environment or in an env file, asks the Hub who it belongs to (`whoami`) and
checks that the token can write repositories in the organisation. It prints the user, the organisation with the user's
role in it, the kind of token, and `write: yes` or `write: no` (and the same for `read`). It creates nothing and uploads
nothing.

`--upload` does the same check first, then creates three PRIVATE repositories in the organisation and uploads the
folders that `build_bundle.py` made (task 2.3), one folder per repository:

    model-qwen  ->  chelseaai/meridian-router-qwen3.5-0.8b   (model)
    model-bge   ->  chelseaai/meridian-router-bge-small      (model)
    dataset     ->  chelseaai/meridian-triage                (dataset)

`--bundle DIR` holds `<target>/` and `<target>.files.json` for each target (default: `.hf-bundle` in the repository).
Before any request, every file in each folder is checked against its list (size and SHA-256) and a file that is not in
the list stops the run. A repository that already exists and is public stops the run before anything is uploaded. After
the upload, the Hub is asked for the size and hash of every file (`files_metadata=True`) and each one is compared with
the list: a large or binary file by the SHA-256 that the Hub keeps for it, any other file by its git blob id. A file that
is missing, of another size or of another hash, and a file the list does not have, fail the run. The only file the Hub
may add itself is `.gitattributes`. A second run on the same folders uploads nothing and gives the same result.

The exit code is 0 when the token can write and read in the organisation (and, for `--upload`, every file matches),
1 when it cannot, a file differs, or the Hub does not answer, and 2 when the call was wrong (no token, neither or both
of the modes, an endpoint that is not https, an unknown target).

Rules this script keeps:

* The token is never printed, logged or written to the record. Every error text passes through `redact` first, which
  removes the token and anything shaped like one.
* The environment is read first, the env file second (`~/chelsea-ai/.env` by default). A blank value counts as absent.
  An empty token is refused here because the library would fall back to whatever token the machine is logged in with.
* The endpoint is given to the library explicitly, so the `HF_ENDPOINT` variable cannot send the token elsewhere. It
  must be https, or http on the loopback address (the tests use that).
* Writing needs the user's role in the organisation to be admin or write AND the token to carry `repo.write` on the
  organisation (a fine-grained token) or the write role (a classic token). Reading private repositories, which the round
  trip of task 3.3 does, needs `repo.content.read` on the organisation, or any classic token role.
* Nothing is made public here. Going public is a decision of the person who owns the organisation.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.parse
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

TOKEN_VARIABLE = "HF_TOKEN"
DEFAULT_ENDPOINT = "https://huggingface.co"
DEFAULT_ORG = "chelseaai"
DEFAULT_ENV_FILE = Path.home() / "chelsea-ai" / ".env"
WRITE_ORG_ROLES = ("admin", "write")
LOOPBACK = ("127.0.0.1", "localhost", "::1")
_TOKEN_SHAPE = re.compile(r"hf_[A-Za-z0-9]{20,}")
_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
# bundle target -> (repository name in the organisation, repository type), in the order they are uploaded
REPOS = {"model-qwen": ("meridian-router-qwen3.5-0.8b", "model"),
         "model-bge": ("meridian-router-bge-small", "model"),
         "dataset": ("meridian-triage", "dataset")}
HUB_OWN_FILES = (".gitattributes",)   # written by the Hub when it creates a repository
LARGE_FILE = 50 * 1024 * 1024         # a file this big or bigger is committed on its own, so the log shows its progress
HEARTBEAT_SECONDS = 30.0
CHUNK = 8 * 1024 * 1024


class PublishError(Exception):
    """A problem the person running the script can act on. The message never holds the token."""


class UsageError(PublishError):
    """The call was wrong before any request: no token, an endpoint that is not https. The exit code is 2."""


def read_env_file(path) -> dict[str, str]:
    """The `KEY=VALUE` lines of an env file: `export` prefixes, single or double quotes, `#` comments and blank lines
    are understood. A missing file gives an empty dict. A line without `=` or with a bad name is skipped."""
    path = Path(path)
    if not path.is_file():
        return {}
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export ") or line.startswith("export\t"):
            line = line[len("export"):].lstrip()
        key, sep, value = line.partition("=")
        key = key.strip()
        if not sep or not _KEY.match(key):
            continue
        value = value.strip()
        if value[:1] in ("'", '"') and value.find(value[0], 1) > 0:
            value = value[1:value.find(value[0], 1)]
        else:
            value = re.split(r"\s+#", value, maxsplit=1)[0].strip()
        values[key] = value
    return values


def find_token(environ, env_file) -> tuple[str, str]:
    """The token and where it came from, `environment` or `env file`. The environment wins; a blank value is absent."""
    value = (environ.get(TOKEN_VARIABLE) or "").strip()
    if value:
        return value, "environment"
    value = read_env_file(env_file).get(TOKEN_VARIABLE, "").strip()
    if value:
        return value, "env file"
    raise UsageError(f"no token: set {TOKEN_VARIABLE} in the environment or put it in the env file {env_file}")


def check_endpoint(url: str) -> str:
    """The endpoint without a trailing slash, or an error when the token would travel in the clear off this machine."""
    parts = urllib.parse.urlsplit(url or "")
    host = parts.hostname
    if parts.scheme == "https" and host:
        return url.rstrip("/")
    if parts.scheme == "http" and host in LOOPBACK:
        return url.rstrip("/")
    raise UsageError(f"the endpoint {url!r} must be https (or http on localhost): the token is sent to it")


def redact(text: str, token: str) -> str:
    """`text` with the token, and anything shaped like a Hub token, replaced by `<token>`."""
    text = str(text)
    if token:
        text = text.replace(token, "<token>")
    return _TOKEN_SHAPE.sub("<token>", text)


def fetch_whoami(token: str, endpoint: str) -> dict:
    """The Hub's answer to `whoami` for `token`. Raises PublishError with a message that holds no token."""
    if not token or not token.strip():
        raise PublishError("the token is empty")   # the library would use a logged-in token instead
    try:
        return HfApi(endpoint=endpoint).whoami(token=token)
    except Exception as e:   # the error classes differ between library versions (requests in 0.36, another stack in 2.x)
        status = getattr(getattr(e, "response", None), "status_code", None)
        if status == 401:
            raise PublishError("the Hub rejected the token (401): it is expired, revoked or mistyped") from None
        if isinstance(status, int):
            raise PublishError(f"the Hub answered {status} to the whoami call") from None
        raise PublishError(f"could not get an answer from the Hub at {endpoint}: "
                           f"{type(e).__name__}: {redact(e, token)[:200]}") from None


def check_access(who, org: str) -> dict:
    """Decide from a `whoami` answer whether the token can write and read repositories in `org`."""
    who = who if isinstance(who, dict) else {}
    problems = []
    user = who.get("name") or None
    if not user:
        problems.append("the answer names no user")
    member = next((o for o in who.get("orgs") or []
                   if isinstance(o, dict) and str(o.get("name", "")).casefold() == org.casefold()), None)
    org_role = member.get("roleInOrg") if member else None
    if member is None:
        problems.append(f"{user or 'the user'} is not a member of {org}")
    elif org_role not in WRITE_ORG_ROLES:
        problems.append(f"the role in {org} is {org_role!r}, and writing needs admin or write")
    access = (who.get("auth") or {}).get("accessToken") or {}
    role, permissions, token_write, token_read = access.get("role"), [], False, False
    if role == "fineGrained":
        kind = "fine-grained"
        scopes = [s for s in (access.get("fineGrained") or {}).get("scoped") or []
                  if isinstance(s, dict) and (s.get("entity") or {}).get("type") == "org"
                  and str((s.get("entity") or {}).get("name", "")).casefold() == org.casefold()]
        permissions = sorted({p for s in scopes for p in s.get("permissions") or [] if str(p).startswith("repo.")})
        token_write, token_read = "repo.write" in permissions, "repo.content.read" in permissions
        if not scopes:
            problems.append(f"the token has no permissions on {org}")
        else:
            if not token_write:
                problems.append(f"the token lacks repo.write on {org}")
            if not token_read:
                problems.append(f"the token lacks repo.content.read on {org}, which the round trip of task 3.3 needs")
    elif role in ("write", "admin"):
        kind, token_write, token_read = role, True, True
    elif role == "read":
        kind, token_read = "read", True
        problems.append("the token has the read role, which cannot write")
    else:
        kind = "unknown"
        problems.append(f"the token role {role!r} is not one this check knows")
    return {"user": user, "org": org, "org_role": org_role, "token_kind": kind, "token_name": access.get("displayName"),
            "permissions": permissions, "write": bool(member) and org_role in WRITE_ORG_ROLES and token_write,
            "read": bool(member) and token_read, "problems": problems}


def preflight(token: str, source: str, org: str, endpoint: str, fetcher=fetch_whoami) -> dict:
    """Ask the Hub and decide. Returns the record that `--json` writes."""
    access = check_access(fetcher(token, endpoint), org)
    return {"task": "3.1 of docs/hf_release_plan.md",
            "date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "dry_run": True, "endpoint": endpoint, "token_source": source, **access,
            "ok": access["write"] and access["read"]}


def _say(text: str) -> None:
    print(text, flush=True)


def _fail(text: str) -> None:
    print(f"publish: {text}", file=sys.stderr, flush=True)


# --------------------------------------------------------------------------------------------- task 3.2: the upload

def load_listing(path) -> list[dict]:
    """The `<target>.files.json` that `build_bundle.py` wrote: a list of {path, bytes, sha256}, checked for shape."""
    path = Path(path)
    if not path.is_file():
        raise PublishError(f"the file list {path.name} is missing (looked in {path.parent.name}/): run build_bundle.py first")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        raise PublishError(f"{path.name} is not valid JSON") from None
    if not isinstance(data, list):
        raise PublishError(f"{path.name} must be a JSON list of files")
    if not data:
        raise PublishError(f"{path.name} lists no files")
    seen, out = set(), []
    for i, f in enumerate(data):
        if not isinstance(f, dict):
            raise PublishError(f"{path.name}: entry {i} is not an object")
        name, size, digest = f.get("path"), f.get("bytes"), f.get("sha256")
        parts = name.split("/") if isinstance(name, str) else []
        if not parts or any(p in ("", ".", "..") for p in parts) or "\\" in name:
            raise PublishError(f"{path.name}: entry {i} has path {name!r}; a path must be relative, with '/' and no '..'")
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise PublishError(f"{path.name}: {name} has bytes {size!r}; it must be a whole number of at least 0")
        if not isinstance(digest, str) or not _SHA256.match(digest):
            raise PublishError(f"{path.name}: {name} has no valid sha256 (64 hex digits)")
        if name in seen:
            raise PublishError(f"{path.name}: {name} is listed twice")
        seen.add(name)
        out.append({"path": name, "bytes": size, "sha256": digest})
    return out


def _stream(path: Path, *hashers) -> None:
    with open(path, "rb") as fh:
        while True:
            block = fh.read(CHUNK)
            if not block:
                return
            for h in hashers:
                h.update(block)


def file_sha256(path) -> str:
    h = hashlib.sha256()
    _stream(Path(path), h)
    return h.hexdigest()


def git_blob_sha1(path) -> str:
    """The id git gives a file: SHA-1 of `blob <size>\\0` and the bytes. The Hub reports it for files it keeps in git."""
    path = Path(path)
    h = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    _stream(path, h)
    return h.hexdigest()


def check_local(folder, listing) -> list[str]:
    """Problems between a folder and its list: a missing file, another size, another SHA-256, a file the list lacks."""
    folder = Path(folder)
    if not folder.is_dir():
        return [f"the folder {folder.name} does not exist"]
    problems, listed = [], {f["path"] for f in listing}
    for f in listing:
        p = folder / f["path"]
        if not p.is_file():
            problems.append(f"{f['path']}: missing from the folder")
            continue
        size = p.stat().st_size
        if size != f["bytes"]:
            problems.append(f"{f['path']}: {size} bytes in the folder, the list says {f['bytes']}")
        elif file_sha256(p) != f["sha256"]:
            problems.append(f"{f['path']}: same size as the list but a different sha256")
    for p in sorted(folder.rglob("*")):
        rel = p.relative_to(folder).as_posix()
        if p.is_file() and rel not in listed:
            problems.append(f"{rel}: in the folder but not in the list")
    return problems


def _get(obj, key):
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def compare_remote(listing, siblings, folder) -> tuple[list[dict], list[str]]:
    """Compare what the Hub reports (`siblings` of `repo_info(files_metadata=True)`) with the list.

    A file the Hub keeps in LFS (weights, images, large files) is checked by the SHA-256 the Hub holds for it; any other
    file by its git blob id against the one computed from the local copy. Returns one row per listed file and the
    problems: a file the Hub lacks, a size or hash that differs, a file on the Hub that the list lacks."""
    folder = Path(folder)
    remote = {_get(s, "rfilename"): s for s in siblings}
    rows, problems = [], []
    for f in listing:
        row = {"path": f["path"], "bytes": f["bytes"], "sha256": f["sha256"], "hub_size": None, "hub_check": None, "match": False}
        rows.append(row)
        s = remote.get(f["path"])
        if s is None:
            problems.append(f"{f['path']}: not on the Hub")
            continue
        size = _get(s, "size")
        row["hub_size"] = size if isinstance(size, int) else None
        if not isinstance(size, int):
            problems.append(f"{f['path']}: the Hub gave no size")
            continue
        if size != f["bytes"]:
            problems.append(f"{f['path']}: size on the Hub is {size}, the list says {f['bytes']}")
            continue
        lfs_sha = _get(_get(s, "lfs"), "sha256")
        if lfs_sha:
            row["hub_check"] = "lfs-sha256"
            if lfs_sha == f["sha256"]:
                row["match"] = True
            else:
                problems.append(f"{f['path']}: sha256 on the Hub is {lfs_sha[:12]}..., the list says {f['sha256'][:12]}...")
        else:
            row["hub_check"] = "git-blob-sha1"
            local = folder / f["path"]
            if not local.is_file():
                problems.append(f"{f['path']}: no local copy to compute the git blob id from")
            elif _get(s, "blob_id") == git_blob_sha1(local):
                row["match"] = True
            else:
                problems.append(f"{f['path']}: git blob id on the Hub differs from the local file")
    listed = {f["path"] for f in listing}
    for name in sorted(n for n in remote if n not in listed and n not in HUB_OWN_FILES):
        problems.append(f"{name}: on the Hub but not in the list")
    return rows, problems


class _Heartbeat:
    """Prints `label: N s so far` every `seconds` while a long call runs, so the log shows the run is alive."""

    def __init__(self, say, label, seconds):
        self.say, self.label, self.seconds = say, label, seconds
        self.stop, self.thread, self.t0 = threading.Event(), None, time.monotonic()

    def __enter__(self):
        if self.seconds and self.seconds > 0:
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()
        return self

    def _run(self):
        while not self.stop.wait(self.seconds):
            self.say(f"  ... {self.label}: {time.monotonic() - self.t0:.0f} s so far")

    def __exit__(self, *exc):
        self.stop.set()
        if self.thread:
            self.thread.join()


def hub_url(endpoint: str, repo_id: str, repo_type: str) -> str:
    return f"{endpoint.rstrip('/')}/{'datasets/' if repo_type == 'dataset' else ''}{repo_id}"


def upload_target(api, org, target, folder, listing, say=_say, token="", endpoint=DEFAULT_ENDPOINT, heartbeat=None) -> dict:
    """Create the private repository for `target`, upload `folder`, and compare the Hub's file list with `listing`.

    Returns the record of the target (`ok`, `problems`, one row per file). Raises PublishError, with the token removed
    from the text, when a Hub call fails. A repository that already exists and is public is not touched."""
    heartbeat = HEARTBEAT_SECONDS if heartbeat is None else heartbeat
    name, rtype = REPOS[target]
    repo_id, folder, t0 = f"{org}/{name}", Path(folder), time.monotonic()
    rec = {"target": target, "repo_id": repo_id, "repo_type": rtype, "url": hub_url(endpoint, repo_id, rtype),
           "private": None, "sha": None, "seconds": None, "commits": [], "files": [], "problems": [], "ok": False}

    def hub(what, call, *a, **kw):
        try:
            return call(*a, **kw)
        except Exception as e:   # the classes differ between library versions; the text is what a person needs
            raise PublishError(f"{target}: {what} failed: {type(e).__name__}: {redact(e, token)[:300]}") from None

    say(f"create {repo_id} ({rtype}, private)")
    hub("creating the repository", api.create_repo, repo_id=repo_id, repo_type=rtype, private=True, exist_ok=True)
    info = hub("reading the repository", api.repo_info, repo_id=repo_id, repo_type=rtype)
    rec["private"] = bool(info.private)
    if not info.private:
        rec["problems"].append(f"{repo_id} is public, so nothing was uploaded; making it private is a decision for its owner")
        rec["seconds"] = round(time.monotonic() - t0, 1)
        for p in rec["problems"]:
            say(f"  problem: {p}")
        return rec

    small = [f for f in listing if f["bytes"] < LARGE_FILE]
    batches = ([small] if small else []) + [[f] for f in listing if f["bytes"] >= LARGE_FILE]
    head, rec["commits"] = getattr(info, "sha", None), []
    for batch in batches:
        size = sum(f["bytes"] for f in batch)
        label = batch[0]["path"] if len(batch) == 1 else f"{len(batch)} files"
        say(f"  uploading {label} ({size} bytes)")
        t1 = time.monotonic()
        ops = [CommitOperationAdd(path_in_repo=f["path"], path_or_fileobj=str(folder / f["path"])) for f in batch]
        with _Heartbeat(say, label, heartbeat):
            done = hub(f"the commit of {label}", api.create_commit, repo_id=repo_id, repo_type=rtype, operations=ops,
                       commit_message=f"Add {label}" if len(batch) == 1 else f"Add {len(batch)} files: card, configs and metadata")
        secs = max(time.monotonic() - t1, 1e-9)
        # the library skips an empty commit and returns the commit it found: the head did not move, nothing was changed
        new_head = getattr(done, "oid", None)
        new = new_head is None or new_head != head
        head = new_head or head
        rec["commits"].append({"label": label, "bytes": size, "seconds": round(secs, 1), "new": new})
        if new:
            say(f"  committed {label} ({size} bytes) in {secs:.1f} s ({size / 1e6 / secs:.1f} MB/s)")
        else:
            say(f"  unchanged {label} ({size} bytes): already on the Hub, no new commit ({secs:.1f} s)")

    info = hub("reading the file list", api.repo_info, repo_id=repo_id, repo_type=rtype, files_metadata=True)
    rec["private"], rec["sha"] = bool(info.private), getattr(info, "sha", None)
    rec["files"], rec["problems"] = compare_remote(listing, info.siblings, folder)
    if not info.private:
        rec["problems"].append(f"{repo_id} is public after the upload")
    matched = sum(1 for r in rec["files"] if r["match"])
    rec["seconds"] = round(time.monotonic() - t0, 1)
    rec["ok"] = not rec["problems"] and matched == len(listing)
    say(f"verify {repo_id}: {matched} of {len(listing)} files match (size and hash), private: {'yes' if info.private else 'NO'}")
    for p in rec["problems"]:
        say(f"  problem: {p}")
    return rec


def make_api(endpoint: str, token: str):
    return HfApi(endpoint=endpoint, token=token)


def _print_access(record: dict, org: str, source: str) -> None:
    _say(f"user: {record['user'] or 'unknown'}")
    _say(f"org: {org} (role: {record['org_role']})" if record["org_role"] else f"org: {org} (not a member)")
    _say(f"token: {record['token_kind']}" + (f" \"{record['token_name']}\"" if record["token_name"] else "") + f", from the {source}")
    _say(f"write: {'yes' if record['write'] else 'no'}")
    _say(f"read: {'yes' if record['read'] else 'no'}")
    for problem in record["problems"]:
        _say(f"problem: {problem}")


def run_upload(a, environ, fetcher, api_factory) -> int:
    targets = a.only or list(REPOS)
    bundle, token = Path(a.bundle), ""
    try:
        endpoint = check_endpoint(a.endpoint)
        listings, problems = {}, []
        for t in targets:
            listings[t] = load_listing(bundle / f"{t}.files.json")
            _say(f"check {t}: {len(listings[t])} files, {sum(f['bytes'] for f in listings[t])} bytes against the list")
            problems += [f"{t}: {p}" for p in check_local(bundle / t, listings[t])]
        if problems:
            raise PublishError("a folder differs from its list, so nothing was sent:\n  " + "\n  ".join(problems))
        token, source = find_token(environ, a.env_file)
        access = preflight(token, source, a.org, endpoint, fetcher=fetcher)
    except PublishError as e:
        _fail(redact(e, token))
        return 2 if isinstance(e, UsageError) else 1
    _print_access(access, a.org, source)
    if not access["ok"]:
        _say("preflight: FAILED")
        return 1
    api = api_factory(endpoint, token)
    repos, error = [], None
    for t in targets:
        try:
            repos.append(upload_target(api, a.org, t, bundle / t, listings[t], say=_say, token=token, endpoint=endpoint))
        except PublishError as e:
            error = redact(e, token)
            _fail(error)
            break
        if not repos[-1]["ok"]:
            break   # a public repository or a mismatch: do not pile more uploads on top
    ok = error is None and len(repos) == len(targets) and all(r["ok"] for r in repos)
    record = {"task": "3.2 of docs/hf_release_plan.md", "date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
              "dry_run": False, "endpoint": endpoint, "token_source": source, "user": access["user"], "org": a.org,
              "org_role": access["org_role"], "targets": targets, "repos": repos, "error": error, "ok": ok}
    _say(f"upload: ok. {len(repos)} private repositories, every listed file matches on the Hub." if ok else "upload: FAILED")
    if a.json:
        Path(a.json).write_text(json.dumps(record, indent=2) + "\n")
    return 0 if ok else 1


def main(argv=None, environ=None, fetcher=fetch_whoami, api_factory=make_api) -> int:
    environ = os.environ if environ is None else environ
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="check the token and the access; create and upload nothing")
    ap.add_argument("--upload", action="store_true", help="create the private repositories and upload the bundle (task 3.2)")
    ap.add_argument("--bundle", default=str(ROOT / ".hf-bundle"), help="folder with <target>/ and <target>.files.json")
    ap.add_argument("--only", nargs="+", choices=list(REPOS), default=None, help="upload only these targets")
    ap.add_argument("--org", default=DEFAULT_ORG, help="organisation that will own the repositories")
    ap.add_argument("--endpoint", default=DEFAULT_ENDPOINT, help="the Hub; https, or http on localhost for tests")
    ap.add_argument("--env-file", default=str(DEFAULT_ENV_FILE), help="read the token from here when the environment has none")
    ap.add_argument("--json", default=None, help="write the record of the run to this file")
    a = ap.parse_args(argv)
    if a.dry_run == a.upload:
        _fail("give one of --dry-run (check access, change nothing) or --upload (create private repositories and upload, "
              "task 3.2 of docs/hf_release_plan.md), not both and not neither")
        return 2
    if a.upload:
        return run_upload(a, environ, fetcher, api_factory)
    token = ""
    try:
        endpoint = check_endpoint(a.endpoint)
        token, source = find_token(environ, a.env_file)
        record = preflight(token, source, a.org, endpoint, fetcher=fetcher)
    except PublishError as e:
        _fail(redact(e, token))
        return 2 if isinstance(e, UsageError) else 1
    _print_access(record, a.org, source)
    _say("preflight: ok. Dry run: nothing was created or uploaded." if record["ok"] else "preflight: FAILED")
    if a.json:
        Path(a.json).write_text(json.dumps(record, indent=2) + "\n")
    return 0 if record["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
