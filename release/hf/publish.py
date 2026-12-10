"""Preflight before any upload to Hugging Face (task 3.1 of docs/hf_release_plan.md).

    python publish.py --dry-run [--org chelseaai] [--endpoint URL] [--env-file FILE] [--json FILE]

Finds the access token in the environment or in an env file, asks the Hub who it belongs to (`whoami`) and checks that
the token can write repositories in the organisation. It prints the user, the organisation with the user's role in it,
the kind of token, and `write: yes` or `write: no` (and the same for `read`). It creates nothing and uploads nothing.
The exit code is 0 when the token can write and read in the organisation, 1 when it cannot or the Hub does not answer,
and 2 when the call was wrong (no token, no `--dry-run`, an endpoint that is not https).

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

Only `--dry-run` exists so far. The upload is task 3.2 and will add its own mode to this file.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import sys
import urllib.parse
from pathlib import Path

from huggingface_hub import HfApi

TOKEN_VARIABLE = "HF_TOKEN"
DEFAULT_ENDPOINT = "https://huggingface.co"
DEFAULT_ORG = "chelseaai"
DEFAULT_ENV_FILE = Path.home() / "chelsea-ai" / ".env"
WRITE_ORG_ROLES = ("admin", "write")
LOOPBACK = ("127.0.0.1", "localhost", "::1")
_TOKEN_SHAPE = re.compile(r"hf_[A-Za-z0-9]{20,}")
_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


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


def main(argv=None, environ=None) -> int:
    environ = os.environ if environ is None else environ
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="check the token and the access; create and upload nothing")
    ap.add_argument("--org", default=DEFAULT_ORG, help="organisation that will own the repositories")
    ap.add_argument("--endpoint", default=DEFAULT_ENDPOINT, help="the Hub; https, or http on localhost for tests")
    ap.add_argument("--env-file", default=str(DEFAULT_ENV_FILE), help="read the token from here when the environment has none")
    ap.add_argument("--json", default=None, help="write the record of the run to this file")
    a = ap.parse_args(argv)
    if not a.dry_run:
        _fail("only --dry-run exists so far; the upload is task 3.2 of docs/hf_release_plan.md")
        return 2
    token = ""
    try:
        endpoint = check_endpoint(a.endpoint)
        token, source = find_token(environ, a.env_file)
        record = preflight(token, source, a.org, endpoint)
    except PublishError as e:
        _fail(redact(e, token))
        return 2 if isinstance(e, UsageError) else 1
    _say(f"user: {record['user'] or 'unknown'}")
    _say(f"org: {a.org} (role: {record['org_role']})" if record["org_role"] else f"org: {a.org} (not a member)")
    _say(f"token: {record['token_kind']}" + (f" \"{record['token_name']}\"" if record["token_name"] else "") + f", from the {source}")
    _say(f"write: {'yes' if record['write'] else 'no'}")
    _say(f"read: {'yes' if record['read'] else 'no'}")
    for problem in record["problems"]:
        _say(f"problem: {problem}")
    _say("preflight: ok. Dry run: nothing was created or uploaded." if record["ok"] else "preflight: FAILED")
    if a.json:
        Path(a.json).write_text(json.dumps(record, indent=2) + "\n")
    return 0 if record["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
