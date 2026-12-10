"""Task 2.6 of docs/hf_release_plan.md: `release/hf/check_links.py`.

The tests run the script against a small HTTP server on localhost (status codes, redirects, a slow page, a page that
lists the workshop and one that does not) and against fake card folders, so they need no network. The last group
reads the record of the real run against the live sites."""
import json
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

HERE = Path(__file__).parent
HF = HERE / "release" / "hf"
sys.path.insert(0, str(HF))

import check_links as cl  # noqa: E402

PAGES = {
    "/ok": (200, "<html>fine</html>"),
    "/gone": (404, "not here"),
    "/boom": (500, "server error"),
    "/training-with": (200, "<h1>Training</h1><p>Our Private  Local\nLLM workshop runs on 12 December.</p>"),
    "/training-without": (200, "<h1>Training</h1><p>Workshops for executives.</p>"),
}


class Handler(BaseHTTPRequestHandler):
    seen: list = []

    def do_GET(self):
        Handler.seen.append(self.path)
        path = self.path.split("?")[0]
        if path == "/redir":
            self.send_response(302)
            self.send_header("Location", "/ok")
            self.end_headers()
            return
        if path == "/loop":
            self.send_response(302)
            self.send_header("Location", "/loop")
            self.end_headers()
            return
        if path == "/slow":
            time.sleep(2.0)
        status, body = PAGES.get(path, (200, "<html>x</html>") if path == "/slow" else (404, "no"))
        data = body.encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture(scope="module")
def base():
    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def make_bundle(tmp_path: Path, cards: dict) -> Path:
    for target, text in cards.items():
        (tmp_path / target).mkdir(parents=True, exist_ok=True)
        (tmp_path / target / "README.md").write_text(text)
    return tmp_path


# ------------------------------------------------------------------------------------------------ the building blocks

def test_extract_urls_takes_each_url_once_and_drops_sentence_punctuation():
    text = "See [a](https://a.example/x?y=1&z=2). Also https://b.example/p, and https://a.example/x?y=1&z=2 again; (https://c.example)"
    assert cl.extract_urls(text) == ["https://a.example/x?y=1&z=2", "https://b.example/p", "https://c.example"]


def test_extract_urls_ignores_code_that_is_not_a_url_and_handles_empty_text():
    assert cl.extract_urls("") == []
    assert cl.extract_urls('from_pretrained("chelseaai/meridian") and ftp://x.example and a/b/c') == []


@pytest.mark.parametrize("url,expected", [
    ("https://www.sovrana.ai/?utm_source=huggingface&utm_medium=model-card&utm_campaign=meridian-router", "https://www.sovrana.ai/"),
    ("https://x.example/p?a=1&utm_source=h&b=2", "https://x.example/p?a=1&b=2"),
    ("https://x.example/p?UTM_Campaign=x#frag", "https://x.example/p#frag"),
    ("https://x.example/p", "https://x.example/p"),
])
def test_strip_utm_drops_only_the_utm_parameters(url, expected):
    assert cl.strip_utm(url) == expected


@pytest.mark.parametrize("url,own", [
    ("https://huggingface.co/chelseaai/meridian-router-bge-small", True),
    ("https://huggingface.co/datasets/chelseaai/meridian-triage", True),
    ("https://huggingface.co/BAAI/bge-small-en-v1.5", False),
    ("https://www.chelseaai.co.uk/en/training", False),
    ("https://huggingface.co/chelseaaix/other", False),
])
def test_is_own_repo_matches_only_the_organisation_of_this_release(url, own):
    assert cl.is_own_repo(url) is own


def test_lists_workshop_ignores_case_markup_and_white_space():
    assert cl.lists_workshop(PAGES["/training-with"][1]) is True
    assert cl.lists_workshop(PAGES["/training-without"][1]) is False
    assert cl.lists_workshop("") is False
    assert cl.lists_workshop("<b>Open source</b> models", titles=("open  source",)) is True


# ---------------------------------------------------------------------------------------------------------- fetch

def test_fetch_follows_a_redirect_and_reports_the_final_url(base):
    r = cl.fetch(base + "/redir", timeout=5)
    assert r["status"] == 200 and r["final_url"] == base + "/ok" and r["error"] is None


@pytest.mark.parametrize("path,status", [("/gone", 404), ("/boom", 500)])
def test_fetch_reports_an_error_status_with_its_code(base, path, status):
    r = cl.fetch(base + path, timeout=5)
    assert r["status"] == status and f"HTTP {status}" in r["error"]


def test_fetch_reports_a_timeout_and_a_refused_connection_without_raising(base):
    slow = cl.fetch(base + "/slow", timeout=0.3)
    assert slow["status"] is None and slow["error"]
    refused = cl.fetch("http://127.0.0.1:9/", timeout=2)
    assert refused["status"] is None and refused["error"]


def test_fetch_reports_a_redirect_loop_as_an_error(base):
    r = cl.fetch(base + "/loop", timeout=5)
    assert r["status"] != 200 and r["error"]


def test_fetch_returns_the_body_only_when_asked(base):
    assert cl.fetch(base + "/ok", 5)["body"] is None
    assert "fine" in cl.fetch(base + "/ok", 5, want_body=True)["body"]


# ------------------------------------------------------------------------------------------------------------ run

def fake(tmp_path, base, extra=""):
    card = f"[ok]({base}/ok?utm_source=huggingface&utm_medium=model-card) [r]({base}/redir) {extra}"
    return make_bundle(tmp_path, {"model-bge": card, "space": f"{base}/ok again"})


def test_run_passes_when_every_link_answers_200_and_checks_each_url_once(tmp_path, base):
    Handler.seen.clear()
    lines = []
    record = cl.run(fake(tmp_path, base), timeout=5, say=lines.append, fetcher=lambda u, t, want_body=False: cl.fetch(u, t, want_body))
    assert record["all_ok"] is True and len(record["checked"]) == 2
    assert Handler.seen.count("/ok") == 2   # one fetch for the two forms of /ok, one more after the redirect of /redir
    assert record["checked"][0]["forms"] == [base + "/ok?utm_source=huggingface&utm_medium=model-card", base + "/ok"]
    assert all("utm_" not in p for p in Handler.seen), "the check sent a UTM parameter"
    assert any(l.startswith("links: 2 of 2 checked URLs answered 200") for l in lines)


def test_run_names_the_failing_url_and_its_card(tmp_path, base):
    record = cl.run(fake(tmp_path, base, extra=f"[bad]({base}/gone)"), timeout=5, say=lambda s: None)
    assert record["all_ok"] is False
    bad = [c for c in record["checked"] if not c["ok"]]
    assert [b["url"] for b in bad] == [base + "/gone"] and bad[0]["status"] == 404 and bad[0]["cards"] == ["model-bge"]
    assert bad[0]["problem"] == "HTTP 404 Not Found"


def test_run_defers_this_releases_own_repositories_and_checks_them_on_request(tmp_path, base):
    urls = "https://huggingface.co/chelseaai/meridian-router-bge-small https://huggingface.co/datasets/chelseaai/meridian-triage"
    bundle = fake(tmp_path, base, extra=urls)
    seen = []
    record = cl.run(bundle, timeout=5, say=lambda s: None, fetcher=lambda u, t, want_body=False: seen.append(u) or {"url": u, "status": 200, "final_url": u, "error": None, "body": "" if want_body else None})
    assert len(record["deferred"]) == 2 and not any("huggingface.co" in u for u in seen)
    seen.clear()
    cl.run(bundle, timeout=5, include_own_repos=True, say=lambda s: None,
           fetcher=lambda u, t, want_body=False: seen.append(u) or {"url": u, "status": 200, "final_url": u, "error": None, "body": ""})
    assert sum("huggingface.co" in u for u in seen) == 2


def stub(pages):
    def fetcher(url, timeout, want_body=False):
        status, body = pages.get(url, (404, ""))
        return {"url": url, "status": status, "final_url": url, "error": None if status == 200 else f"HTTP {status}", "body": body if want_body else None}
    return fetcher


def test_a_link_to_the_training_page_needs_the_workshop_title_on_it(tmp_path):
    bundle = make_bundle(tmp_path, {"space": f"[t]({cl.TRAINING_URL}?utm_source=huggingface)"})
    with_title = cl.run(bundle, say=lambda s: None, fetcher=stub({cl.TRAINING_URL: PAGES["/training-with"]}))
    assert with_title["all_ok"] is True and with_title["workshop"]["listed"] is True
    without = cl.run(bundle, say=lambda s: None, fetcher=stub({cl.TRAINING_URL: PAGES["/training-without"]}))
    assert without["all_ok"] is False and without["checked"][0]["problem"] == "the page does not list the workshop"
    assert without["workshop"]["listed"] is False


def test_the_workshop_status_is_reported_even_when_no_card_links_the_training_page(tmp_path):
    bundle = make_bundle(tmp_path, {"space": "[a](https://a.example/)"})
    record = cl.run(bundle, say=lambda s: None, fetcher=stub({"https://a.example/": (200, ""), cl.TRAINING_URL: PAGES["/training-without"]}))
    assert record["all_ok"] is True and record["workshop"]["listed"] is False and record["workshop"]["status"] == 200


def test_run_refuses_a_bundle_without_any_card(tmp_path):
    with pytest.raises(FileNotFoundError, match="build the bundle first"):
        cl.run(tmp_path, say=lambda s: None)


# ------------------------------------------------------------------------------------------------ the command line

def test_main_exit_codes_and_the_json_record(tmp_path, base, capsys, monkeypatch):
    monkeypatch.setattr(cl, "fetch", lambda u, t=20.0, want_body=False: {"url": u, "status": 200 if "good" in u else 404, "final_url": u,
                                                                         "error": None if "good" in u else "HTTP 404 Not Found", "body": ""})
    good = make_bundle(tmp_path / "good", {"model-bge": "[a](https://x.example/good)"})
    bad = make_bundle(tmp_path / "bad", {"model-bge": "[a](https://x.example/good) [b](https://x.example/missing)"})
    out = tmp_path / "rec.json"
    assert cl.main(["--bundle", str(good), "--json", str(out)]) == 0
    assert json.loads(out.read_text())["all_ok"] is True
    assert cl.main(["--bundle", str(bad)]) == 1
    assert "FAIL" in capsys.readouterr().out
    assert cl.main(["--bundle", str(tmp_path / "empty")]) == 2
    assert "build the bundle first" in capsys.readouterr().err


def test_main_prints_one_flushed_line_per_url(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(cl, "fetch", lambda u, t=20.0, want_body=False: {"url": u, "status": 200, "final_url": u, "error": None, "body": ""})
    bundle = make_bundle(tmp_path, {"space": "[a](https://a.example/1) [b](https://b.example/2)"})
    cl.main(["--bundle", str(bundle)])
    out = capsys.readouterr().out.splitlines()
    assert [l for l in out if l.startswith("ok")] == ["ok        200  https://a.example/1", "ok        200  https://b.example/2"]


# ---------------------------------------------------------------------------------------------- the recorded run

RECORD = HF / "check_links.json"
LOG = HF / "check_links.log"


def need(path):
    return path.read_text() if path.is_file() else pytest.fail(f"{path} is missing: run check_links.py as task 2.6 describes")


def test_the_recorded_run_checked_the_live_sites_and_every_link_answered_200():
    rec = json.loads(need(RECORD))
    assert rec["task"].startswith("2.6 of docs/hf_release_plan.md") and rec["all_ok"] is True
    urls = {c["url"] for c in rec["checked"]}
    assert {"https://www.chelseaai.co.uk/en/case-studies/decision-engine", "https://www.sovrana.ai/"} <= urls
    assert all(c["status"] == 200 and c["ok"] for c in rec["checked"]) and len(rec["checked"]) >= 2
    assert all("utm_" not in c["url"] for c in rec["checked"]) and len({c["url"] for c in rec["checked"]}) == len(rec["checked"])
    assert any(any("utm_source=huggingface" in f for f in c["forms"]) for c in rec["checked"])


def test_the_recorded_run_lists_the_deferred_repositories_and_the_workshop_verdict():
    rec = json.loads(need(RECORD))
    assert len(rec["deferred"]) >= 3 and all(d["url"].startswith("https://huggingface.co/") for d in rec["deferred"])
    assert rec["workshop"]["page"] == cl.TRAINING_URL and rec["workshop"]["status"] == 200 and isinstance(rec["workshop"]["listed"], bool)


def test_the_recorded_cards_hold_a_link_to_the_training_page_only_if_the_page_lists_the_workshop():
    rec = json.loads(need(RECORD))
    space = HF.parent.parent / ".hf-bundle" / "space" / "README.md"
    if not space.is_file():
        pytest.skip(".hf-bundle is gitignored and absent on this checkout")
    links_training = "/en/training" in space.read_text()
    assert (not links_training) or rec["workshop"]["listed"]


def test_the_log_has_one_line_per_url_and_the_summary():
    text = need(LOG)
    rec = json.loads(need(RECORD))
    lines = text.splitlines()
    assert sum(1 for l in lines if re.match(r"^(ok|FAIL|deferred) ", l)) == len(rec["checked"]) + len(rec["deferred"])
    assert re.search(r"^links: \d+ of \d+ checked URLs answered 200, \d+ deferred, 0 failed$", text, re.M)
