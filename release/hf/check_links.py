"""Check that every link in the four cards is live (task 2.6 of docs/hf_release_plan.md).

    python check_links.py [--bundle DIR] [--timeout SECONDS] [--json FILE] [--include-own-repos]
                          [--workshop-title TEXT ...]

Reads `README.md` of `model-qwen`, `model-bge`, `dataset` and `space` under the bundle folder (default `.hf-bundle`),
takes every http or https URL out of the text, fetches each distinct one and expects status 200 after redirects.
It prints one flushed line per URL. The exit code is 0 when every checked URL answered 200 and the workshop rule
holds, 1 when one did not, and 2 when the bundle holds no card.

Three rules that came out of the plan:

* The fetch drops the `utm_*` parameters. A check that carried `utm_source=huggingface` would show up in the
  analytics of both sites as a visit from Hugging Face. Forms of one URL that differ only in their UTM tags are
  fetched once.
* The links to this release's own repositories (`huggingface.co/chelseaai/...` and `.../datasets/chelseaai/...`) answer
  404 until task 3.2 creates the repositories and until they are public. They are listed as deferred and left
  unchecked. `--include-own-repos` checks them, for the run after go-live.
* A card that links `/en/training` must find the workshop title on that page, so the link cannot promise a workshop
  the page does not list. Whether the page lists it is reported on every run, because the org card may link the
  workshop only when it does.

The script uses the standard library only. It sends a generic User-Agent and no cookies.
"""
from __future__ import annotations

import argparse
import datetime
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
TARGETS = ("model-qwen", "model-bge", "dataset", "space")
TRAINING_URL = "https://www.chelseaai.co.uk/en/training"
WORKSHOP_TITLES = ("private local llm",)
USER_AGENT = "link-check/1.0"

_URL = re.compile(r"https?://[^\s)\]>\"'`<]+")
_OWN_REPO = re.compile(r"^https?://huggingface\.co/(?:datasets/)?chelseaai/", re.I)


def extract_urls(text: str) -> list[str]:
    """Every distinct URL of `text` in order of first appearance, without the punctuation that ends a sentence."""
    seen, out = set(), []
    for m in _URL.finditer(text):
        url = m.group(0).rstrip(".,;:!?")
        if url not in seen:
            seen.add(url)
            out.append(url)
    return out


def strip_utm(url: str) -> str:
    """The URL without its `utm_*` query parameters; the other parameters and the fragment stay."""
    parts = urllib.parse.urlsplit(url)
    kept = [(k, v) for k, v in urllib.parse.parse_qsl(parts.query, keep_blank_values=True) if not k.lower().startswith("utm_")]
    return urllib.parse.urlunsplit(parts._replace(query=urllib.parse.urlencode(kept)))


def is_own_repo(url: str) -> bool:
    return bool(_OWN_REPO.match(url))


def lists_workshop(page_text: str, titles=WORKSHOP_TITLES) -> bool:
    """True when the page text holds one of the workshop titles, compared without case and with white space folded."""
    flat = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", page_text)).lower()
    return any(re.sub(r"\s+", " ", t.strip().lower()) in flat for t in titles)


def fetch(url: str, timeout: float = 20.0, want_body: bool = False) -> dict:
    """GET `url` and follow redirects. Returns status, final URL, an error text (or None) and the body when asked."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "text/html,*/*"})
    result = {"url": url, "status": None, "final_url": None, "error": None, "body": None}
    for attempt in (1, 2):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                result["status"] = response.status
                result["final_url"] = response.geturl()
                if want_body:
                    result["body"] = response.read(2_000_000).decode("utf-8", errors="replace")
                result["error"] = None
                return result
        except urllib.error.HTTPError as e:
            result.update(status=e.code, final_url=e.geturl(), error=f"HTTP {e.code} {e.reason}")
            return result
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            reason = getattr(e, "reason", e)
            result["error"] = f"{type(reason).__name__}: {reason}"
            if attempt == 2:
                return result
    return result


def read_cards(bundle: Path) -> dict[str, str]:
    cards = {}
    for t in TARGETS:
        path = Path(bundle) / t / "README.md"
        if path.is_file():
            cards[t] = path.read_text(encoding="utf-8")
    return cards


def run(bundle: Path, timeout: float = 20.0, include_own_repos: bool = False, titles=WORKSHOP_TITLES,
        say=print, fetcher=None) -> dict:
    """Check every URL of the cards. Returns the record that `--json` writes."""
    fetcher = fetcher or fetch
    cards = read_cards(bundle)
    if not cards:
        raise FileNotFoundError(f"no README.md under {bundle}: build the bundle first with build_bundle.py")
    groups: dict[str, dict] = {}   # the URL without its UTM tags -> the forms it appears in and the cards that hold it
    for target, text in cards.items():
        for url in extract_urls(text):
            g = groups.setdefault(strip_utm(url), {"forms": [], "cards": []})
            if url not in g["forms"]:
                g["forms"].append(url)
            if target not in g["cards"]:
                g["cards"].append(target)
    checked, deferred = [], []
    for target_url, g in groups.items():
        targets = g["cards"]
        if is_own_repo(target_url) and not include_own_repos:
            deferred.append({"url": target_url, "forms": g["forms"], "cards": targets,
                             "reason": "this release's own repository: created by task 3.2, public after go-live"})
            say(f"deferred  {target_url}  ({', '.join(targets)})")
            continue
        needs_title = urllib.parse.urlsplit(target_url).path.rstrip("/").endswith("/en/training")
        r = fetcher(target_url, timeout, want_body=needs_title)
        ok = r["status"] == 200
        problem = None if ok else (r["error"] or f"status {r['status']}")
        if ok and needs_title and not lists_workshop(r.get("body") or "", titles):
            ok, problem = False, "the page does not list the workshop"
        entry = {"url": target_url, "forms": g["forms"], "cards": targets, "status": r["status"],
                 "final_url": r["final_url"], "ok": ok, "problem": problem}
        checked.append(entry)
        final = "" if r["final_url"] in (None, target_url) else f" -> {r['final_url']}"
        say(f"{'ok' if ok else 'FAIL':9} {r['status'] if r['status'] else '---'}  {target_url}{final}" + ("" if ok else f"  ({problem})"))
    training = fetcher(TRAINING_URL, timeout, want_body=True)
    listed = training["status"] == 200 and lists_workshop(training.get("body") or "", titles)
    say(f"workshop  {'listed' if listed else 'not listed'} on {TRAINING_URL} (status {training['status']}, titles {list(titles)})")
    failed = [c for c in checked if not c["ok"]]
    say(f"links: {len(checked) - len(failed)} of {len(checked)} checked URLs answered 200, {len(deferred)} deferred, "
        f"{len(failed)} failed")
    return {"task": "2.6 of docs/hf_release_plan.md",
            "date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "cards": sorted(cards), "include_own_repos": include_own_repos, "checked": checked, "deferred": deferred,
            "workshop": {"page": TRAINING_URL, "titles": list(titles), "status": training["status"], "listed": listed},
            "all_ok": not failed}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bundle", default=str(ROOT / ".hf-bundle"), help="folder that holds the four target folders")
    ap.add_argument("--timeout", type=float, default=20.0)
    ap.add_argument("--json", default=None, help="write the record of the run to this file")
    ap.add_argument("--include-own-repos", action="store_true", help="also check this release's own repository links")
    ap.add_argument("--workshop-title", action="append", default=None, help="title to look for on /en/training (repeatable)")
    a = ap.parse_args(argv)
    titles = tuple(a.workshop_title) if a.workshop_title else WORKSHOP_TITLES
    try:
        record = run(Path(a.bundle), a.timeout, a.include_own_repos, titles, say=lambda s: print(s, flush=True))
    except FileNotFoundError as e:
        print(f"check_links: {e}", file=sys.stderr, flush=True)
        return 2
    if a.json:
        Path(a.json).write_text(json.dumps(record, indent=2) + "\n")
    return 0 if record["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
