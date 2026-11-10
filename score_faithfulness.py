"""Is a summary sentence supported by its article? A scorer, checked against human labels before it is used.

The scorer is MiniCheck-RoBERTa-Large (`lytang/MiniCheck-RoBERTa-Large`, MIT, 355M parameters). It reads
an article and one sentence and returns the probability that the article supports the sentence. A scorer
that has not been checked against people is a guess, so this script first runs it over the XSum rows of
the AggreFact benchmark, where people labelled each summary as consistent with its article or not, and
reports how often the scorer agrees with them.

    ~/ncm-study/.venv/bin/python score_faithfulness.py score --split val --limit 20 --out /tmp/probe.jsonl
    ~/ncm-study/.venv/bin/python score_faithfulness.py score --split val
    ~/ncm-study/.venv/bin/python score_faithfulness.py score --split test
    ~/ncm-study/.venv/bin/python score_faithfulness.py score --split test --resume --max-seconds 420   # a slice
    python score_faithfulness.py summarize
    python score_faithfulness.py decide            # the plan's rule on scorer_validation.json; exit 1 on STOP
    python score_faithfulness.py decide --check    # also require that line in docs/ncm_faithfulness_notes.md

It must run under the interpreter of `~/ncm-study/.venv` (torch 2.2.2). The module imports only the
standard library at the top, so the tests run under the workshop interpreter with a fake scorer.

The data
    `data/aggre_fact_sota.csv` of `github.com/Liyan06/AggreFact`, rows with `origin == xsum`: 777 in the
    `val` cut and 558 in the `test` cut, the counts in the MiniCheck paper's Table 11. The label is 1 for
    "consistent" and 0 for "unsupported". The file is not in this repository (its licence is not stated);
    the scores written here hold the row, the id, the label and the probability, never the article text.

The method (one rule, so the numbers can be repeated)
    An article is longer than the model's 512-token input, and the claim sits at the end of the input,
    so a single pass would cut the claim. Instead the article is split into chunks of at most 400 tokens
    (fewer when a long claim needs the room), each chunk is scored together with the whole claim, and the
    highest probability is the claim's score. Sentences are found with a regular expression, not with
    NLTK as in the MiniCheck code, so chunk boundaries can differ from the authors'. The length of every
    input is measured before the model is called and the call refuses an input over 512 tokens.
    "Supported" means a probability above the threshold (MiniCheck's own test is `> 0.5`).

The threshold
    Chosen on the `val` cut only, from 0.01 to 0.99 in steps of 0.01: the one with the highest balanced
    accuracy, ties going to the one nearest 0.5. It is then applied to the `test` cut without change.

The interval
    A percentile bootstrap, 2,000 resamples, seed 20261110. Rows of one article are not independent (479
    articles in 558 test rows), so the interval that counts resamples whole articles. The interval that
    resamples rows is printed beside it.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Mapping, NamedTuple, Sequence, TextIO

from ncm_generate import NCM_PYTHON, UserError, emit, machine_state

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "data" / "results" / "26_ncm_faithfulness"
STUDY = Path.home() / "ncm-study"
DEFAULT_DATA = STUDY / "data" / "aggrefact" / "aggre_fact_sota.csv"
DATA_URL = "https://raw.githubusercontent.com/Liyan06/AggreFact/main/data/aggre_fact_sota.csv"
MODEL_ID = "lytang/MiniCheck-RoBERTa-Large"
REVISION = "refs/pr/1"          # the safetensors weights; the pickle in `main` cannot be read with torch below 2.6
EXPECTED = {"val": 777, "test": 558}
CHUNK_TOKENS = 400              # MiniCheck's default for RoBERTa
MAX_LEN = 512
SPECIAL_TOKENS = 3              # <s> ... </s> claim </s>
SLACK = 4                       # room for the tokenizer joining words differently from counting them one by one
MIN_CHUNK = 32
RESAMPLES = 2000
SEED = 20261110
PROGRESS_EVERY = 50
REQUIRED_COLUMNS = ("id", "origin", "cut", "doc", "summary", "label")


class InputTooLong(ValueError):
    """The claim leaves no room for any article text in the model's input. It is refused, never cut."""


class Scorer(NamedTuple):
    count_tokens: Callable[[str], int]               # tokens of a text on its own
    pair_length: Callable[[str, str], int]           # tokens the model would read for (chunk, claim); nothing cut
    prob_supported: Callable[[str, str], float]      # p(supported) for one chunk and one claim
    max_len: int
    label: str                                       # what was loaded, for the log


# ---- chunks ----------------------------------------------------------------------------------

_SENTENCE_END = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"'”’)\]]))\s+")


def split_units(text: str) -> list[tuple[str, str]]:
    """Sentences of `text` in order, each with the separator that followed it: a space, or a newline at a paragraph end."""
    units: list[tuple[str, str]] = []
    for para in (p.strip() for p in text.split("\n")):
        if not para:
            continue
        sents = [s for s in _SENTENCE_END.split(para) if s]
        for i, s in enumerate(sents):
            units.append((s, "\n" if i == len(sents) - 1 else " "))
    return units


def _split_by_words(sentence: str, budget: int, count: Callable[[str], int]) -> list[str]:
    """A sentence longer than the budget, cut between words so each piece fits."""
    pieces: list[str] = []
    cur: list[str] = []
    used = 0
    for w in sentence.split():
        n = count(w)
        if cur and used + n > budget:
            pieces.append(" ".join(cur))
            cur, used = [], 0
        cur.append(w)
        used += n
    if cur:
        pieces.append(" ".join(cur))
    return pieces


def chunk_document(doc: str, budget: int, count: Callable[[str], int]) -> list[str]:
    """Split `doc` into chunks of whole sentences, each of at most `budget` tokens by `count`.

    A sentence longer than the budget is cut between words. Joined in order, the chunks hold every word of the
    document. An empty document gives no chunks.
    """
    sized: list[tuple[str, str, int]] = []
    for text, sep in split_units(doc):
        n = count(text)
        if n <= budget:
            sized.append((text, sep, n))
            continue
        pieces = _split_by_words(text, budget, count)
        for i, piece in enumerate(pieces):
            sized.append((piece, sep if i == len(pieces) - 1 else " ", count(piece)))
    chunks: list[str] = []
    cur: list[tuple[str, str]] = []
    used = 0
    for text, sep, n in sized:
        if cur and used + n > budget:
            chunks.append("".join(t + s for t, s in cur).strip())
            cur, used = [], 0
        cur.append((text, sep))
        used += n
    if cur:
        chunks.append("".join(t + s for t, s in cur).strip())
    return chunks


# ---- one example -----------------------------------------------------------------------------

def score_example(doc: str, claim: str, scorer: Scorer, chunk_tokens: int = CHUNK_TOKENS) -> dict:
    """The score of one claim against one article: the highest p(supported) over the article's chunks.

    An empty claim or an empty article is unsupported (p 0) and flagged, with no model call. The chunk size
    shrinks until every input, claim included, fits in the model's length; if the claim alone leaves no room,
    InputTooLong is raised. Nothing is truncated.
    """
    doc, claim = doc.strip(), claim.strip()
    base = {"p_max": 0.0, "chunk_probs": [], "n_chunks": 0, "claim_tokens": 0, "max_input_tokens": 0, "flag": ""}
    if not claim:
        return {**base, "flag": "empty_summary"}
    if not doc:
        return {**base, "flag": "empty_document", "claim_tokens": scorer.count_tokens(claim)}
    claim_tokens = scorer.count_tokens(claim)
    budget = min(chunk_tokens, scorer.max_len - SPECIAL_TOKENS - claim_tokens - SLACK)
    while True:
        if budget < MIN_CHUNK:
            raise InputTooLong(f"a claim of {claim_tokens} tokens leaves no room for the article in a "
                               f"{scorer.max_len}-token input")
        chunks = chunk_document(doc, budget, scorer.count_tokens)
        lengths = [scorer.pair_length(c, claim) for c in chunks]
        if max(lengths) <= scorer.max_len:
            break
        budget = int(budget * 0.9)       # the real length was longer than the count; try smaller chunks
    probs = [float(scorer.prob_supported(c, claim)) for c in chunks]
    return {**base, "p_max": max(probs), "chunk_probs": [round(p, 5) for p in probs], "n_chunks": len(chunks),
            "claim_tokens": claim_tokens, "max_input_tokens": max(lengths)}


# ---- data ------------------------------------------------------------------------------------

def load_rows(path: Path, split: str, expected: Mapping[str, int] | None = EXPECTED) -> list[dict]:
    """The XSum rows of one cut of the AggreFact file, in file order. Raises UserError."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise UserError(f"AggreFact file not found: {path} (get it with: curl -L -o {path} {DATA_URL})")
    csv.field_size_limit(2 ** 31 - 1)
    rows: list[dict] = []
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise UserError(f"{path} lacks the columns {', '.join(missing)}")
        for r in reader:
            if r["origin"] != "xsum" or r["cut"] != split:
                continue
            if r["label"] not in ("0", "1"):
                raise UserError(f"{path}: row {r['id']} has label {r['label']!r}; expected 0 or 1")
            rows.append({"row": len(rows), "id": r["id"], "label": int(r["label"]), "doc": r["doc"],
                         "summary": r["summary"]})
    if expected is not None and len(rows) != expected[split]:
        raise UserError(f"{path} holds {len(rows)} xsum {split} rows, expected {expected[split]}: this is not "
                        f"the split the study validates on")
    return rows


def doc_key(doc: str) -> str:
    return hashlib.sha256(doc.encode("utf-8")).hexdigest()[:12]


def sha256_of(path: Path) -> str | None:
    try:
        h = hashlib.sha256()
        with Path(path).expanduser().open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()
    except OSError:
        return None


def read_scores(path: Path) -> list[dict]:
    """Score records from a JSONL file. A damaged line is named, because skipping it would change the result."""
    out: list[dict] = []
    with Path(path).open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                rec["row"], rec["label"], rec["p_max"]
            except (ValueError, KeyError, TypeError):
                raise UserError(f"{path} line {n} is not a score record; fix or remove it") from None
            out.append(rec)
    return out


# ---- statistics ------------------------------------------------------------------------------

def predict(probs: Sequence[float], threshold: float) -> list[int]:
    """1 (supported) when the probability is above the threshold, as MiniCheck's own `prob > 0.5`."""
    return [1 if p > threshold else 0 for p in probs]


def balanced_accuracy(labels: Sequence[int], preds: Sequence[int]) -> float:
    """The mean of the recall on supported rows and the recall on unsupported rows."""
    pos = [p for y, p in zip(labels, preds) if y == 1]
    neg = [p for y, p in zip(labels, preds) if y == 0]
    if not pos or not neg:
        raise UserError("balanced accuracy needs rows of both classes")
    return (sum(p == 1 for p in pos) / len(pos) + sum(p == 0 for p in neg) / len(neg)) / 2


def choose_threshold(probs: Sequence[float], labels: Sequence[int]) -> tuple[float, float]:
    """The threshold in 0.01..0.99 with the best balanced accuracy on these rows; ties go nearest 0.5."""
    best: tuple[float, float] | None = None
    for k in range(1, 100):
        t = round(k / 100, 2)
        ba = balanced_accuracy(labels, predict(probs, t))
        if best is None or ba > best[1] + 1e-12 or (abs(ba - best[1]) <= 1e-12 and (abs(t - 0.5), t) < (abs(best[0] - 0.5), best[0])):
            best = (t, ba)
    assert best is not None
    return best


def bootstrap_interval(labels: Sequence[int], preds: Sequence[int], keys: Sequence[str] | None,
                       resamples: int = RESAMPLES, seed: int = SEED, level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap interval of the balanced accuracy.

    With `keys` (one per row: the article), whole articles are resampled. Without, rows are resampled within
    each class. A resample that loses a class is discarded.
    """
    rng = random.Random(seed)
    n = len(labels)
    hit = [int(y == p) for y, p in zip(labels, preds)]
    values: list[float] = []
    if keys is None:
        pos = [i for i in range(n) if labels[i] == 1]
        neg = [i for i in range(n) if labels[i] == 0]
        if not pos or not neg:
            raise UserError("balanced accuracy needs rows of both classes")
        for _ in range(resamples):
            tpr = sum(hit[i] for i in rng.choices(pos, k=len(pos))) / len(pos)
            tnr = sum(hit[i] for i in rng.choices(neg, k=len(neg))) / len(neg)
            values.append((tpr + tnr) / 2)
    else:
        groups: dict[str, list[int]] = {}
        for i, k in enumerate(keys):
            groups.setdefault(k, []).append(i)
        stats = [(sum(hit[i] for i in g if labels[i] == 1), sum(labels[i] == 1 for i in g),
                  sum(hit[i] for i in g if labels[i] == 0), sum(labels[i] == 0 for i in g)) for g in groups.values()]
        m = len(stats)
        for _ in range(resamples):
            tp = p = tn = q = 0
            for j in rng.choices(range(m), k=m):
                a, b, c, d = stats[j]
                tp, p, tn, q = tp + a, p + b, tn + c, q + d
            if p and q:
                values.append((tp / p + tn / q) / 2)
    if not values:
        raise UserError("every bootstrap resample lost a class")
    values.sort()
    alpha = (1 - level) / 2
    return values[int(round(alpha * (len(values) - 1)))], values[int(round((1 - alpha) * (len(values) - 1)))]


def describe(rows: Sequence[dict], threshold: float, resamples: int, seed: int, with_intervals: bool) -> dict:
    labels = [r["label"] for r in rows]
    probs = [r["p_max"] for r in rows]
    # An article is its AggreFact id (the BBC article id). The hash of the text is not the key: four test ids and
    # seven validation ids carry two texts that differ by one character or by whitespace, and no text is shared
    # by two ids, so the id is the one that keeps one article together.
    keys = [str(r.get("id", r["row"])) for r in rows]
    out = {
        "n": len(rows),
        "n_supported": sum(y == 1 for y in labels),
        "n_unsupported": sum(y == 0 for y in labels),
        "n_articles": len(set(keys)),
        "empty_summaries": sum(r.get("flag") == "empty_summary" for r in rows),
        "empty_articles": sum(r.get("flag") == "empty_document" for r in rows),
        "balanced_accuracy": balanced_accuracy(labels, predict(probs, threshold)),
        "balanced_accuracy_at_0.5": balanced_accuracy(labels, predict(probs, 0.5)),
        "chunks_per_example_mean": statistics.fmean(r.get("n_chunks", 0) for r in rows),
        "chunks_per_example_max": max(r.get("n_chunks", 0) for r in rows),
        "longest_input_tokens": max(r.get("max_input_tokens", 0) for r in rows),
        "seconds_per_example_median": statistics.median(r.get("seconds", 0.0) for r in rows),
    }
    if with_intervals:
        out["interval_by_article"] = list(bootstrap_interval(labels, predict(probs, threshold), keys, resamples, seed))
        out["interval_by_row"] = list(bootstrap_interval(labels, predict(probs, threshold), None, resamples, seed))
        out["interval_by_article_at_0.5"] = list(bootstrap_interval(labels, predict(probs, 0.5), keys, resamples, seed))
    return out


def summarize(val: Sequence[dict], test: Sequence[dict], resamples: int = RESAMPLES, seed: int = SEED,
              expected: Mapping[str, int] | None = None) -> dict:
    """Choose the threshold on `val`, apply it to `test`, and report both with intervals on `test`."""
    if expected is not None:
        for name, rows in (("val", val), ("test", test)):
            if len(rows) != expected[name]:
                raise UserError(f"the {name} scores hold {len(rows)} rows, expected {expected[name]}; "
                                f"finish the run (score --split {name} --resume) before summarizing")
    threshold, val_ba = choose_threshold([r["p_max"] for r in val], [r["label"] for r in val])
    return {
        "threshold": threshold,
        "threshold_rule": "from 0.01 to 0.99 in steps of 0.01 the highest balanced accuracy on val, ties nearest 0.5; "
                          "supported means probability above the threshold",
        "bootstrap": {"resamples": resamples, "seed": seed, "level": 0.95, "method": "percentile; "
                      "by_article resamples whole articles (an article is its AggreFact id), "
                      "by_row resamples rows within each class"},
        "val": describe(val, threshold, resamples, seed, with_intervals=False) | {"balanced_accuracy_at_chosen_threshold": val_ba},
        "test": describe(test, threshold, resamples, seed, with_intervals=True),
    }


# ---- the decision (task 2.3) -----------------------------------------------------------------

MIN_BALANCED_ACCURACY = 0.65    # the plan: below this on the test cut, the scorer is not used
CHANCE_FLOOR = 0.55             # the plan: an interval that reaches this cannot be told from a weak scorer
DEFAULT_NOTES = ROOT / "docs" / "ncm_faithfulness_notes.md"
DECISION_PREFIX = "Decision 2.3:"


def decide(validation: Mapping, expected: Mapping[str, int] | None = None) -> dict:
    """Apply the plan's rule to the test figure: stop if balanced accuracy is below 0.65 or the interval
    (the one over whole articles) includes 0.55. Exactly 0.65 does not stop; an interval that starts at 0.55 does."""
    try:
        test = validation["test"]
        ba, n, threshold = float(test["balanced_accuracy"]), int(test["n"]), float(validation["threshold"])
        lo, hi = (float(x) for x in test["interval_by_article"])
    except (KeyError, TypeError, ValueError):
        raise UserError("the validation file does not hold a test balanced accuracy with an interval; "
                        "run `python score_faithfulness.py summarize` first") from None
    if expected is not None and n != expected["test"]:
        raise UserError(f"the validation file covers {n} test rows, expected {expected['test']}; "
                        f"a partial test split cannot decide (run summarize on the complete files)")
    reasons = []
    if ba < MIN_BALANCED_ACCURACY:
        reasons.append(f"balanced accuracy {ba:.4f} is below {MIN_BALANCED_ACCURACY:.2f}")
    if lo <= CHANCE_FLOOR <= hi:
        reasons.append(f"the interval {lo:.4f} to {hi:.4f} includes {CHANCE_FLOOR:.2f}")
    return {"usable": not reasons, "reasons": reasons, "balanced_accuracy": ba, "interval": (lo, hi), "n": n,
            "threshold": threshold}


def decision_line(d: Mapping) -> str:
    """The one line that goes in the notes file. `decide --check` looks for exactly this line."""
    lo, hi = d["interval"]
    line = (f"{DECISION_PREFIX} {'USABLE' if d['usable'] else 'STOP'}. Test balanced accuracy {d['balanced_accuracy']:.4f}, "
            f"95% interval by article {lo:.4f} to {hi:.4f}, n={d['n']}, threshold {d['threshold']:.2f}. "
            f"Rule: stop below {MIN_BALANCED_ACCURACY:.2f} or when the interval includes {CHANCE_FLOOR:.2f}.")
    return line + (" Reasons: " + "; ".join(d["reasons"]) + "." if d["reasons"] else "")


def require_decision_in_notes(line: str, notes: Path) -> None:
    """Raise unless `line` is a line of the notes file on its own (markdown bold around it is allowed)."""
    try:
        text = Path(notes).read_text(encoding="utf-8")
    except OSError as e:
        raise UserError(f"notes file not readable: {notes} ({e.strerror or type(e).__name__})") from None
    found = [ln.strip().strip("*").strip() for ln in text.splitlines()]
    if line in found:
        return
    if any(ln.startswith(DECISION_PREFIX) for ln in found):
        raise UserError(f"{notes} has a '{DECISION_PREFIX}' line that does not match scorer_validation.json; "
                        "replace it with the output of `python score_faithfulness.py decide`")
    raise UserError(f"{notes} has no line starting '{DECISION_PREFIX}'; add the output of "
                    "`python score_faithfulness.py decide` (task 2.3)")


# ---- the loop --------------------------------------------------------------------------------

def peak_rss_gb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return (rss if sys.platform == "darwin" else rss * 1024) / 1e9


class Result(NamedTuple):
    records: list[dict]
    skipped: list[int]          # rows refused because the claim leaves no room for the article
    remaining: int              # rows not tried because the time budget ran out


def score_rows(rows: Sequence[dict], scorer: Scorer, sink: TextIO, log: TextIO, chunk_tokens: int = CHUNK_TOKENS,
               clock: Callable[[], float] = time.perf_counter, max_seconds: float | None = None,
               wall_clock: Callable[[], float] = time.time) -> Result:
    """Score each row, writing a JSON line (flushed) and a log line as it finishes.

    With `max_seconds`, stop before starting a row once that many seconds have passed on the wall clock (the
    first row always runs), and count the rows left so a `--resume` can finish them. The budget uses the wall
    clock because `clock`, which times each row, stops while the Mac sleeps: a slice that was suspended would
    never reach a budget measured on it (seen on 10 November 2026: a 480 s slice outlived a 10-minute limit).
    """
    records: list[dict] = []
    skipped: list[int] = []
    total, done = len(rows), 0
    t_start = wall_clock()
    for idx, r in enumerate(rows):
        if max_seconds is not None and idx > 0 and wall_clock() - t_start >= max_seconds:
            emit(log, f"time budget of {max_seconds:g} s reached; {total - idx} rows left for --resume")
            return Result(records, skipped, total - idx)
        t0 = clock()
        done += 1
        try:
            res = score_example(r["doc"], r["summary"], scorer, chunk_tokens)
        except InputTooLong as e:
            skipped.append(r["row"])
            emit(log, f"SKIP row {r['row']} id {r['id']}: {e}")
            continue
        rec = {"row": r["row"], "id": r["id"], "label": r["label"], "doc_key": doc_key(r["doc"]), **res,
               "seconds": round(clock() - t0, 3)}
        sink.write(json.dumps(rec) + "\n")
        sink.flush()
        records.append(rec)
        flag = f" [{rec['flag']}]" if rec["flag"] else ""
        emit(log, f"[{done}/{total}] row {rec['row']} id {rec['id']} label {rec['label']} p_max {rec['p_max']:.3f} "
                  f"chunks {rec['n_chunks']} tokens {rec['max_input_tokens']} {rec['seconds']:.1f} s{flag}")
        if done % PROGRESS_EVERY == 0 and done < total:
            try:
                ba = f"{balanced_accuracy([x['label'] for x in records], predict([x['p_max'] for x in records], 0.5)):.3f}"
            except UserError:
                ba = "n/a"
            emit(log, f"progress {done}/{total}: median {statistics.median(x['seconds'] for x in records):.1f} s per "
                      f"example, balanced accuracy at 0.5 so far {ba} (n={len(records)}), skipped {len(skipped)}, "
                      f"peak RSS {peak_rss_gb():.2f} GB")
    return Result(records, skipped, 0)


# ---- the real model --------------------------------------------------------------------------

def http_status(exc: BaseException) -> int | None:
    """An HTTP status carried by the exception or by what caused it."""
    seen = 0
    while exc is not None and seen < 6:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if isinstance(status, int):
            return status
        exc = exc.__cause__ or exc.__context__
        seen += 1
    return None


def download_failure(model_id: str, exc: BaseException) -> str:
    """The model id and the HTTP status, and nothing else the library said."""
    status = http_status(exc)
    return f"could not download {model_id} (" + (f"HTTP {status})" if status is not None else "no HTTP status)")


def tokenizer_scorer(tok, prob_fn: Callable[[str, str], float], label: str, max_len: int = MAX_LEN) -> Scorer:
    """A Scorer whose lengths come from a Hugging Face tokenizer and whose probability comes from `prob_fn`."""
    tok.model_max_length = 10 ** 6     # lengths are checked here; the tokenizer's own warning would only be noise
    return Scorer(
        count_tokens=lambda text: len(tok(text, add_special_tokens=False)["input_ids"]),
        pair_length=lambda chunk, claim: len(tok(chunk + tok.eos_token + claim, truncation=False)["input_ids"]),
        prob_supported=prob_fn, max_len=max_len, label=label)


def load_scorer(args: argparse.Namespace) -> Scorer:
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as e:
        raise UserError(f"cannot import {e.name}; run this script with {NCM_PYTHON}") from None
    torch.set_num_threads(args.threads)
    try:
        tok = AutoTokenizer.from_pretrained(args.model_id, revision=args.revision)
        model = AutoModelForSequenceClassification.from_pretrained(args.model_id, revision=args.revision).eval()
    except Exception as e:  # noqa: BLE001 - whatever the library raised, the person is told the id and the status only
        raise UserError(download_failure(args.model_id, e)) from None

    def prob_supported(chunk: str, claim: str) -> float:
        enc = tok(chunk + tok.eos_token + claim, truncation=False, return_tensors="pt")
        if enc["input_ids"].shape[1] > MAX_LEN:
            raise RuntimeError(f"input of {enc['input_ids'].shape[1]} tokens would be cut at {MAX_LEN}")
        with torch.no_grad():
            return float(model(**enc).logits.softmax(-1)[0, 1])

    n_params = sum(p.numel() for p in model.parameters())
    commit = getattr(model.config, "_commit_hash", None)
    label = (f"{args.model_id} revision {args.revision} (weights commit {commit}), {n_params:,} parameters, "
             f"torch {torch.__version__}, {args.threads} threads")
    return tokenizer_scorer(tok, prob_supported, label)


# ---- command line ----------------------------------------------------------------------------

def git_state() -> str:
    try:
        sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short=10", "HEAD"], capture_output=True,
                             text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "score_faithfulness.py"],
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return (sha or "unknown") + (" (script modified since)" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def default_scores(split: str) -> Path:
    return RESULTS / f"scorer_scores_{split}.jsonl"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="score_faithfulness.py", description="Score AggreFact-XSum summaries with "
                                "MiniCheck-RoBERTa-Large and report how well the scores agree with human labels.")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("score", help="score one cut of the labelled rows, one JSON line per row")
    s.add_argument("--split", choices=("val", "test"), required=True)
    s.add_argument("--data", default=str(DEFAULT_DATA), help="aggre_fact_sota.csv of github.com/Liyan06/AggreFact")
    s.add_argument("--out", default=None, help="JSONL to write; default data/results/26_ncm_faithfulness/scorer_scores_<split>.jsonl")
    s.add_argument("--start", type=int, default=0, help="first row of the cut; default 0")
    s.add_argument("--limit", type=int, default=None, help="score only this many rows from --start (a probe)")
    s.add_argument("--resume", action="store_true", help="append to an existing --out and skip rows already in it")
    s.add_argument("--max-seconds", type=float, default=None,
                   help="stop cleanly after this many seconds of scoring (at least one row runs); finish with --resume")
    s.add_argument("--chunk-tokens", type=int, default=CHUNK_TOKENS)
    s.add_argument("--threads", type=int, default=4)
    s.add_argument("--model-id", default=MODEL_ID)
    s.add_argument("--revision", default=REVISION)
    m = sub.add_parser("summarize", help="choose the threshold on val, apply it to test, write the validation JSON")
    m.add_argument("--val", default=str(default_scores("val")))
    m.add_argument("--test", default=str(default_scores("test")))
    m.add_argument("--data", default=str(DEFAULT_DATA), help="only to record its checksum")
    m.add_argument("--out", default=str(RESULTS / "scorer_validation.json"))
    m.add_argument("--resamples", type=int, default=RESAMPLES)
    m.add_argument("--seed", type=int, default=SEED)
    d = sub.add_parser("decide", help="apply the plan's rule (stop below 0.65 or an interval that includes 0.55) to the "
                                      "validation JSON and print the decision line; exit 1 on STOP")
    d.add_argument("--validation", default=str(RESULTS / "scorer_validation.json"))
    d.add_argument("--check", action="store_true",
                   help="also require that line in --notes (phase 3 and 4 run this before they start)")
    d.add_argument("--notes", default=str(DEFAULT_NOTES))
    return p


def run_score(args, loader, log, expected) -> int:
    out = Path(args.out) if args.out else default_scores(args.split)
    if args.limit is not None and args.limit < 1:
        raise UserError(f"--limit must be 1 or more, got {args.limit}")
    if args.start < 0:
        raise UserError(f"--start must be 0 or more, got {args.start}")
    if args.max_seconds is not None and args.max_seconds < 0:
        raise UserError(f"--max-seconds must be 0 or more, got {args.max_seconds:g}")
    if args.chunk_tokens < MIN_CHUNK or args.threads < 1:
        raise UserError(f"--chunk-tokens must be at least {MIN_CHUNK} and --threads at least 1")
    done: set[int] = set()
    if out.exists():
        if not args.resume:
            raise UserError(f"{out} already exists; add --resume to continue it or choose another --out")
        done = {r["row"] for r in read_scores(out)}
    rows = load_rows(Path(args.data), args.split, expected)
    stop = len(rows) if args.limit is None else min(len(rows), args.start + args.limit)
    if args.start >= len(rows):
        raise UserError(f"--start {args.start} is past the {len(rows)} rows of the {args.split} cut")
    todo = [r for r in rows[args.start:stop] if r["row"] not in done]
    scorer = loader(args)
    emit(log, f"score_faithfulness: {args.split} rows {args.start}..{stop - 1} of {len(rows)}, chunk size {args.chunk_tokens}")
    emit(log, f"model: {scorer.label}")
    emit(log, f"machine: {machine_state()}")
    emit(log, f"output: {out}; already done: {len(done)}; to do: {len(todo)}")
    out.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with out.open("a" if args.resume else "w", encoding="utf-8") as sink:
        res = score_rows(todo, scorer, sink, log, args.chunk_tokens, max_seconds=args.max_seconds)
    emit(log, f"scored: {len(res.records)}; skipped: {len(res.skipped)}; remaining: {res.remaining}; "
              f"peak RSS {peak_rss_gb():.2f} GB")
    emit(log, f"machine: {machine_state()}")
    meta_path = out.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {"runs": []}
    meta["runs"].append({"split": args.split, "rows": f"{args.start}..{stop - 1}", "scored": len(res.records),
                         "skipped": len(res.skipped), "remaining": res.remaining, "model": scorer.label, "chunk_tokens": args.chunk_tokens,
                         "script_commit": git_state(), "script_sha256": sha256_of(Path(__file__)), "data_sha256": sha256_of(Path(args.data)),
                         "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(started)),
                         "wall_seconds": round(time.time() - started, 1), "peak_rss_gb": round(peak_rss_gb(), 2),
                         "machine_after": machine_state()})
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return 0 if res.records or not todo else 1


def run_summarize(args, log, expected) -> int:
    for path in (args.val, args.test):
        if not Path(path).is_file():
            raise UserError(f"score file not found: {path} (run score --split val and score --split test first)")
    result = summarize(read_scores(Path(args.val)), read_scores(Path(args.test)), args.resamples, args.seed, expected)
    result["model"] = {"id": MODEL_ID, "revision": REVISION, "chunk_tokens": CHUNK_TOKENS, "max_input_tokens": MAX_LEN}
    result["data"] = {"file": "data/aggre_fact_sota.csv of github.com/Liyan06/AggreFact", "sha256": sha256_of(Path(args.data)),
                      "rows": dict(EXPECTED)}
    result["runs"] = {}
    for split, path in (("val", args.val), ("test", args.test)):
        meta = Path(path).with_suffix(".meta.json")
        result["runs"][split] = json.loads(meta.read_text(encoding="utf-8"))["runs"] if meta.exists() else None
    result["summarize_script_commit"] = git_state()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    t, tv = result["test"], result["val"]
    lo, hi = t["interval_by_article"]
    rlo, rhi = t["interval_by_row"]
    emit(log, f"threshold (chosen on val): {result['threshold']:.2f}; val balanced accuracy there {tv['balanced_accuracy']:.4f} (n={tv['n']})")
    emit(log, f"test balanced accuracy at that threshold: {t['balanced_accuracy']:.4f}, 95% interval by article "
              f"{lo:.4f} to {hi:.4f}, by row {rlo:.4f} to {rhi:.4f} (n={t['n']}, {t['n_articles']} articles)")
    alo, ahi = t["interval_by_article_at_0.5"]
    emit(log, f"test balanced accuracy at 0.5: {t['balanced_accuracy_at_0.5']:.4f}, interval by article {alo:.4f} to {ahi:.4f}")
    emit(log, f"written: {out}")
    return 0


def load_validation(path: Path) -> dict:
    """Read scorer_validation.json. Raises UserError, naming the file, when it is missing or not JSON."""
    if not path.is_file():
        raise UserError(f"validation file not found: {path} (run `python score_faithfulness.py summarize` first)")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        raise UserError(f"{path} is not valid JSON; rerun `python score_faithfulness.py summarize`") from None


def require_usable_scorer(validation: Path, notes: Path, expected: Mapping[str, int] | None = EXPECTED) -> str:
    """The check that phases 3 and 4 run before they start: the same test as `decide --check`, returning the
    decision line. Raises UserError unless the verdict is USABLE and that exact line is in the notes file."""
    d = decide(load_validation(validation), expected)
    if not d["usable"]:
        raise UserError("the scorer is not usable here; stop the plan at task 2.3 and write the result to the notes file")
    line = decision_line(d)
    require_decision_in_notes(line, notes)
    return line


def run_decide(args, log, expected) -> int:
    d = decide(load_validation(Path(args.validation)), expected)
    line = decision_line(d)
    emit(log, line)
    if not d["usable"]:
        raise UserError("the scorer is not usable here; stop the plan at task 2.3 and write the result to the notes file")
    if args.check:
        require_decision_in_notes(line, Path(args.notes))
    return 0


def main(argv: list[str] | None = None, loader: Callable[[argparse.Namespace], Scorer] = load_scorer,
         log: TextIO | None = None, expected: Mapping[str, int] | None = EXPECTED) -> int:
    log = log or sys.stdout
    args = build_parser().parse_args(argv)
    try:
        if args.command == "score":
            return run_score(args, loader, log, expected)
        if args.command == "decide":
            return run_decide(args, log, expected)
        return run_summarize(args, log, expected)
    except UserError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
