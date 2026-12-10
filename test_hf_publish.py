"""Task 3.1 of docs/hf_release_plan.md: `release/hf/publish.py --dry-run`, the preflight before any upload.

The tests run the script against a small HTTP server on localhost that answers `/api/whoami-v2` the way the Hub does
(a fine-grained token, a read token, a rejected token), so they need no network and no real token. The last group reads
the record of the real run against the Hub."""
import copy
import json
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

HERE = Path(__file__).parent
HF = HERE / "release" / "hf"
sys.path.insert(0, str(HF))

import publish as pub  # noqa: E402

GOOD = "hf_" + "Gg" * 17       # a fine-grained token with repo.write on the org
READ_ONLY = "hf_" + "Rr" * 17  # a fine-grained token with repo.content.read on the org only
USER_ONLY = "hf_" + "Uu" * 17  # a fine-grained token scoped to the user and not to the org
WRITE_ONLY = "hf_" + "Ww" * 17 # repo.write on the org without repo.content.read
BAD = "hf_" + "Bb" * 17        # a token the server rejects
LEAK = re.compile(r"hf_[A-Za-z0-9]{30,}")


def fine_grained(org_permissions, user_permissions=("repo.write",), org="chelseaai", org_role="admin"):
    scoped = [{"entity": {"type": "user", "name": "someone"}, "permissions": list(user_permissions)}]
    if org_permissions is not None:
        scoped.insert(0, {"entity": {"type": "org", "name": org}, "permissions": list(org_permissions)})
    return {"name": "someone", "type": "user", "orgs": [{"name": org, "roleInOrg": org_role}],
            "auth": {"type": "access_token", "accessToken": {
                "displayName": "release", "role": "fineGrained",
                "fineGrained": {"global": ["discussion.write"], "scoped": scoped}}}}


def classic(role, org_role="admin"):
    return {"name": "someone", "type": "user", "orgs": [{"name": "chelseaai", "roleInOrg": org_role}],
            "auth": {"type": "access_token", "accessToken": {"displayName": "old", "role": role}}}


ANSWERS = {GOOD: fine_grained(["repo.write", "repo.content.read", "repo.access.read"]),
           READ_ONLY: fine_grained(["repo.content.read"]),
           USER_ONLY: fine_grained(None),
           WRITE_ONLY: fine_grained(["repo.write"])}


class Handler(BaseHTTPRequestHandler):
    seen: list = []
    raw_body: bytes | None = None   # when set, answer 200 with these bytes

    def do_GET(self):
        Handler.seen.append((self.path, self.headers.get("Authorization")))
        token = (self.headers.get("Authorization") or "").removeprefix("Bearer ")
        if self.path != "/api/whoami-v2":
            status, body = 404, b"{}"
        elif Handler.raw_body is not None:
            status, body = 200, Handler.raw_body
        elif token in ANSWERS:
            status, body = 200, json.dumps(ANSWERS[token]).encode()
        else:
            status, body = 401, b'{"error":"Invalid credentials in Authorization header"}'
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture(scope="module")
def base():
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.fixture(autouse=True)
def reset_server():
    Handler.seen = []
    Handler.raw_body = None


def env_file(tmp_path, text):
    path = tmp_path / "env"
    path.write_text(text)
    return path


# ---------------------------------------------------------------------------------------------- reading the token

def test_read_env_file_handles_export_quotes_comments_and_equals_signs(tmp_path):
    path = env_file(tmp_path, "# a comment\n\nPLAIN=one\nexport EXPORTED=two\nQUOTED=\"three\"\nSINGLE='four'\n"
                              "SPACED = five \nINLINE=six # note\nWITH_EQUALS=a=b==\nNOEQUALS\n  INDENTED=seven\nEMPTY=\n")
    assert pub.read_env_file(path) == {"PLAIN": "one", "EXPORTED": "two", "QUOTED": "three", "SINGLE": "four",
                                       "SPACED": "five", "INLINE": "six", "WITH_EQUALS": "a=b==", "INDENTED": "seven",
                                       "EMPTY": ""}


def test_read_env_file_returns_nothing_for_a_missing_file(tmp_path):
    assert pub.read_env_file(tmp_path / "absent") == {}


def test_the_environment_wins_over_the_file(tmp_path):
    path = env_file(tmp_path, f"{pub.TOKEN_VARIABLE}=from-file\n")
    assert pub.find_token({pub.TOKEN_VARIABLE: "from-env"}, path) == ("from-env", "environment")


@pytest.mark.parametrize("value", ["", "   ", "\t\n"])
def test_an_empty_or_blank_environment_value_falls_through_to_the_file(tmp_path, value):
    path = env_file(tmp_path, f"{pub.TOKEN_VARIABLE}=\"from-file\"\n")
    assert pub.find_token({pub.TOKEN_VARIABLE: value}, path) == ("from-file", "env file")


def test_the_token_is_stripped_of_surrounding_white_space(tmp_path):
    assert pub.find_token({pub.TOKEN_VARIABLE: "  tok \n"}, tmp_path / "absent") == ("tok", "environment")


@pytest.mark.parametrize("text", ["", "OTHER=1\n", f"{pub.TOKEN_VARIABLE}=\n", f"{pub.TOKEN_VARIABLE}=''\n"])
def test_no_token_anywhere_is_an_error_that_names_both_places_and_no_value(tmp_path, text):
    path = env_file(tmp_path, text)
    with pytest.raises(pub.PublishError) as e:
        pub.find_token({}, path)
    assert pub.TOKEN_VARIABLE in str(e.value) and "env" in str(e.value)


# ------------------------------------------------------------------------------------------------ the endpoint

@pytest.mark.parametrize("url", ["https://huggingface.co", "https://hub.example.org/", "http://127.0.0.1:8080", "http://localhost:9"])
def test_the_endpoint_must_be_https_or_loopback(url):
    assert pub.check_endpoint(url) == url.rstrip("/")


@pytest.mark.parametrize("url", ["http://huggingface.co", "http://example.com", "ftp://127.0.0.1", "huggingface.co", "", "https://"])
def test_a_plain_http_or_odd_endpoint_is_refused_so_the_token_never_leaves_in_the_clear(url):
    with pytest.raises(pub.PublishError):
        pub.check_endpoint(url)


def test_the_default_endpoint_is_the_hub_and_ignores_the_hf_endpoint_variable(monkeypatch):
    seen = {}

    class FakeApi:
        def __init__(self, endpoint=None, **kw):
            seen["endpoint"] = endpoint

        def whoami(self, token=None):
            seen["token"] = token
            return {}

    monkeypatch.setenv("HF_ENDPOINT", "https://elsewhere.example")
    monkeypatch.setattr(pub, "HfApi", FakeApi)
    pub.fetch_whoami("tok", pub.DEFAULT_ENDPOINT)
    assert seen == {"endpoint": "https://huggingface.co", "token": "tok"}


def test_an_empty_token_never_reaches_the_library_which_would_fall_back_to_a_logged_in_token(monkeypatch):
    class FakeApi:
        def __init__(self, **kw):
            raise AssertionError("must not be called")

    monkeypatch.setattr(pub, "HfApi", FakeApi)
    with pytest.raises(pub.PublishError):
        pub.fetch_whoami("", pub.DEFAULT_ENDPOINT)


# ---------------------------------------------------------------------------------------------------- redaction

def test_redact_removes_the_token_and_anything_shaped_like_one():
    text = f"401 for {GOOD} and also {BAD} in a header Bearer {GOOD}"
    out = pub.redact(text, GOOD)
    assert GOOD not in out and not LEAK.search(out) and "<token>" in out


def test_redact_removes_a_short_token_that_is_not_token_shaped_too():
    assert "abc" not in pub.redact("the value abc was sent", "abc")


def test_redact_with_an_empty_token_changes_nothing_else():
    assert pub.redact("plain text", "") == "plain text"


# ------------------------------------------------------------------------------------------- the access decision

def test_fine_grained_with_repo_write_on_the_org_may_write_and_read():
    r = pub.check_access(fine_grained(["repo.write", "repo.content.read"]), "chelseaai")
    assert (r["user"], r["org"], r["org_role"], r["token_kind"], r["write"], r["read"], r["problems"]) == \
           ("someone", "chelseaai", "admin", "fine-grained", True, True, [])
    assert r["permissions"] == ["repo.content.read", "repo.write"] and r["token_name"] == "release"


def test_fine_grained_without_repo_write_on_the_org_may_read_but_not_write():
    r = pub.check_access(fine_grained(["repo.content.read"]), "chelseaai")
    assert (r["write"], r["read"]) == (False, True)
    assert any("repo.write" in p for p in r["problems"])


def test_a_write_scope_on_the_user_does_not_give_write_on_the_org():
    r = pub.check_access(fine_grained(None, user_permissions=["repo.write"]), "chelseaai")
    assert (r["write"], r["read"]) == (False, False)
    assert any("chelseaai" in p for p in r["problems"])


@pytest.mark.parametrize("role,write", [("write", True), ("admin", True), ("read", False)])
def test_a_classic_token_follows_its_role(role, write):
    r = pub.check_access(classic(role), "chelseaai")
    assert r["token_kind"] == role and r["write"] is write and r["read"] is True


@pytest.mark.parametrize("org_role", ["read", "contributor", None])
def test_a_token_with_write_cannot_write_where_the_user_has_no_write_role_in_the_org(org_role):
    who = fine_grained(["repo.write", "repo.content.read"], org_role=org_role)
    r = pub.check_access(who, "chelseaai")
    assert r["write"] is False and any("role" in p for p in r["problems"])


def test_a_user_who_is_not_in_the_org_cannot_write():
    who = fine_grained(["repo.write"], org="someotherorg")
    r = pub.check_access(who, "chelseaai")
    assert (r["write"], r["read"], r["org_role"]) == (False, False, None)
    assert any("not a member" in p for p in r["problems"])


def test_the_org_name_is_matched_whole_and_without_case():
    assert pub.check_access(fine_grained(["repo.write"], org="ChelseaAI"), "chelseaai")["write"] is True
    assert pub.check_access(fine_grained(["repo.write"], org="chelseaaix"), "chelseaai")["write"] is False


@pytest.mark.parametrize("who", [{}, {"name": "x"}, {"name": "x", "orgs": [], "auth": {}}, {"name": "x", "auth": {"type": "oauth"}}])
def test_an_answer_without_the_fields_is_no_access_and_does_not_crash(who):
    r = pub.check_access(who, "chelseaai")
    assert r["write"] is False and r["problems"]


# -------------------------------------------------------------------------------------- the script end to end

def run_main(argv, environ=None):
    return pub.main(argv, environ={} if environ is None else environ)


def test_happy_path_prints_user_org_and_write_yes_and_no_token(base, tmp_path, capsys):
    path = env_file(tmp_path, f"{pub.TOKEN_VARIABLE}={GOOD}\n")
    record = tmp_path / "record.json"
    code = run_main(["--dry-run", "--endpoint", base, "--env-file", str(path), "--json", str(record)])
    out = capsys.readouterr()
    assert code == 0
    assert "user: someone" in out.out and "org: chelseaai (role: admin)" in out.out and "write: yes" in out.out
    assert GOOD not in out.out + out.err + record.read_text() and not LEAK.search(out.out + out.err + record.read_text())
    data = json.loads(record.read_text())
    assert data["write"] is True and data["ok"] is True and data["dry_run"] is True and data["token_source"] == "env file"
    assert "/" not in data["token_source"] and pub.TOKEN_VARIABLE not in record.read_text()
    assert Handler.seen == [("/api/whoami-v2", f"Bearer {GOOD}")]


def test_a_read_only_token_reports_write_no_and_exits_1(base, tmp_path, capsys):
    path = env_file(tmp_path, f"{pub.TOKEN_VARIABLE}={READ_ONLY}\n")
    code = run_main(["--dry-run", "--endpoint", base, "--env-file", str(path)])
    out = capsys.readouterr().out
    assert code == 1 and "write: no" in out and "read: yes" in out and "repo.write" in out and READ_ONLY not in out


def test_a_token_that_can_write_but_not_read_fails_the_preflight_because_task_3_3_reads_private_repos(base, tmp_path, capsys):
    path = env_file(tmp_path, f"{pub.TOKEN_VARIABLE}={WRITE_ONLY}\n")
    code = run_main(["--dry-run", "--endpoint", base, "--env-file", str(path)])
    out = capsys.readouterr().out
    assert code == 1 and "write: yes" in out and "read: no" in out and "repo.content.read" in out and "preflight: FAILED" in out


def test_the_environment_token_is_used_before_the_file_and_the_source_is_named(base, tmp_path, capsys):
    path = env_file(tmp_path, f"{pub.TOKEN_VARIABLE}={BAD}\n")
    code = run_main(["--dry-run", "--endpoint", base, "--env-file", str(path)], {pub.TOKEN_VARIABLE: GOOD})
    out = capsys.readouterr().out
    assert code == 0 and "environment" in out and "env file" not in out


def test_a_rejected_token_fails_with_a_clear_message_and_prints_no_token(base, tmp_path, capsys):
    path = env_file(tmp_path, f"{pub.TOKEN_VARIABLE}={BAD}\n")
    record = tmp_path / "record.json"
    code = run_main(["--dry-run", "--endpoint", base, "--env-file", str(path), "--json", str(record)])
    out = capsys.readouterr()
    assert code == 1
    assert "rejected" in out.err and "write: yes" not in out.out
    assert BAD not in out.out + out.err and not LEAK.search(out.out + out.err)
    assert not record.exists(), "a failed call writes no record that could be mistaken for a pass"


def test_no_token_exits_2_and_contacts_nobody(base, tmp_path, capsys):
    code = run_main(["--dry-run", "--endpoint", base, "--env-file", str(tmp_path / "absent")])
    out = capsys.readouterr()
    assert code == 2 and pub.TOKEN_VARIABLE in out.err and Handler.seen == []


def test_without_dry_run_it_refuses_and_contacts_nobody(base, tmp_path, capsys):
    path = env_file(tmp_path, f"{pub.TOKEN_VARIABLE}={GOOD}\n")
    code = run_main(["--endpoint", base, "--env-file", str(path)])
    out = capsys.readouterr()
    assert code == 2 and "--dry-run" in out.err and "3.2" in out.err and Handler.seen == []


def test_a_plain_http_endpoint_off_the_machine_is_refused_before_any_request(tmp_path, capsys):
    path = env_file(tmp_path, f"{pub.TOKEN_VARIABLE}={GOOD}\n")
    code = run_main(["--dry-run", "--endpoint", "http://example.com", "--env-file", str(path)])
    assert code == 2 and "https" in capsys.readouterr().err


def test_an_unreachable_hub_fails_with_a_clear_message(tmp_path, capsys):
    path = env_file(tmp_path, f"{pub.TOKEN_VARIABLE}={GOOD}\n")
    code = run_main(["--dry-run", "--endpoint", "http://127.0.0.1:1", "--env-file", str(path)])
    err = capsys.readouterr().err
    assert code == 1 and "could not" in err and GOOD not in err and not LEAK.search(err)


def test_an_answer_that_is_not_json_fails_with_a_clear_message(base, tmp_path, capsys):
    Handler.raw_body = b"<html>maintenance</html>"
    path = env_file(tmp_path, f"{pub.TOKEN_VARIABLE}={GOOD}\n")
    code = run_main(["--dry-run", "--endpoint", base, "--env-file", str(path)])
    assert code == 1 and "could not" in capsys.readouterr().err


def test_the_script_as_a_process_prints_no_token_on_either_stream(base, tmp_path):
    path = env_file(tmp_path, f"{pub.TOKEN_VARIABLE}={GOOD}\n")
    for token, expect in ((GOOD, 0), (BAD, 1)):
        run = subprocess.run([sys.executable, str(HF / "publish.py"), "--dry-run", "--endpoint", base, "--env-file", str(path)],
                             capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", pub.TOKEN_VARIABLE: token}, timeout=60)
        assert run.returncode == expect, run.stderr
        assert token not in run.stdout + run.stderr and not LEAK.search(run.stdout + run.stderr)


# ------------------------------------------------------------------------------------ the record of the real run

REAL = HF / "publish_preflight.json"
REAL_LOG = HF / "publish_preflight.log"


def test_the_real_record_shows_write_access_to_the_org_and_holds_no_token_or_local_path():
    text = REAL.read_text()
    data = json.loads(text)
    assert data["task"].startswith("3.1") and data["dry_run"] is True and data["endpoint"] == "https://huggingface.co"
    assert data["org"] == "chelseaai" and data["write"] is True and data["read"] is True and data["ok"] is True
    assert data["org_role"] in ("admin", "write") and data["problems"] == []
    assert not re.search(r"/Users/|/root/|/home/|hf_[A-Za-z0-9]{30,}|HF_TOKEN", text)


def test_the_real_log_has_the_lines_of_the_acceptance_and_no_token():
    text = REAL_LOG.read_text()
    assert re.search(r"^user: \S+$", text, re.M) and re.search(r"^org: chelseaai \(role: (admin|write)\)$", text, re.M)
    assert "write: yes" in text
    assert not re.search(r"/Users/|/root/|/home/|hf_[A-Za-z0-9]{30,}|HF_TOKEN", text)
