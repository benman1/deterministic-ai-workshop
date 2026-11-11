"""Score every generated summary, sentence by sentence, against the article it was written from (task 4.1).

Four systems wrote a summary of each of the first 100 XSum test documents: NCM, Qwen3-0.6B, Qwen3-1.7B and
the human reference summary (the control). This script reads the three summary files, scores each sentence of
each summary with the scorer that task 2.2 checked against human labels (`score_faithfulness.py`), and writes
one JSON line per (system, document).

    ~/ncm-study/.venv/bin/python score_summaries.py --n 5                # a probe: documents 0 to 4, four systems
    ~/ncm-study/.venv/bin/python score_summaries.py --start 5 --resume   # the rest
    python score_summaries.py --check                                    # one row per (system, document)?

It must run under the interpreter of `~/ncm-study/.venv` (torch 2.2.2). The module imports only the standard
library at the top, so the tests run under the workshop interpreter with a fake scorer.

The precondition
    Before anything is loaded the script runs the check of `python score_faithfulness.py decide --check`
    (task 2.3): the validation file must say the scorer is usable and the notes file must hold the decision
    line. If either fails the script stops. There is no flag to skip it.

The input
    Every system must have read the same article. `ncm_summaries.jsonl` holds the text NCM read; each Qwen and
    reference row carries `article_sha256`, and a row whose hash is not the hash of that text is refused. A
    document that one of the systems has no summary for stops the run, naming the system and the document.

The sentence rule (decided in the plan before any generated summary was scored)
    `score_faithfulness.split_units` is left as it is, because the validated scores were made with it. A
    summary is cut with it, and then a piece joins the piece before it when
      1. the piece before ends in a known abbreviation (Dr., Mr., Mrs., Ms., St., Jr., Sr., Prof., vs., etc.,
         Gen., Lt., Col., Sgt., Rev., Hon.) or in a single capital letter and a full stop ("J. K. Rowling");
      2. the piece before ends in `...`; or
      3. the piece starts with a lowercase letter (a stray full stop: "...German police. police say.").
    The rule looks at the form of the text only, never at a score, and is the same for every system. A
    summary that stopped at the 48-token limit is scored as it stands.

The unit of the result
    A summary is unsupported when any of its sentences has a score at or below the threshold (a sentence is
    supported only when its score is strictly above the threshold, as `score_faithfulness.predict` decides).
    The threshold is read from `scorer_validation.json` (0.07, chosen on the validation cut only). The same
    flag at 0.5 is written beside it as the sensitivity check. An empty summary has no sentence, is flagged
    `empty_summary` and is unsupported at both thresholds.

The output, one JSON object per line
    system, index, article_sha256, summary
    n_sentences, sentences       each sentence with its text, p_max (highest chunk probability), chunk_probs,
                                 n_chunks, claim_tokens, max_input_tokens and flag
    p_min                        the lowest sentence p_max (0.0 for an empty summary)
    unsupported                  p_min is at or below the validated threshold
    unsupported_at_0.5           p_min is at or below 0.5
    flag, seconds                "" or "empty_summary" / "empty_document"; seconds to score the summary

Failures
    A summary that raises is logged as `SKIP <system> doc <index>: <error>` and left out; the exit code is 1.
    `--check` verifies the file against the three summary files: one row per pair, the same article, the same
    summary, the same sentences, and flags that follow from the scores.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, NamedTuple, Sequence, TextIO

import score_faithfulness as sf
from ncm_generate import UserError, emit, machine_state, one_line
from qwen_generate import article_hash
from score_faithfulness import RESULTS, require_usable_scorer

ROOT = Path(__file__).resolve().parent
SYSTEMS = ("ncm", "qwen3-0.6b", "qwen3-1.7b", "reference")
QWEN_SYSTEMS = ("qwen3-0.6b", "qwen3-1.7b")
DEFAULT_NCM = RESULTS / "ncm_summaries.jsonl"
DEFAULT_QWEN = RESULTS / "qwen_summaries.jsonl"
DEFAULT_REFERENCE = RESULTS / "reference_summaries.jsonl"
DEFAULT_OUT = RESULTS / "scores.jsonl"
DEFAULT_VALIDATION = RESULTS / "scorer_validation.json"
SENSITIVITY_THRESHOLD = 0.5      # the threshold of the scorer's published figure, reported beside the primary
PROGRESS_EVERY = 50
LISTED = 10                      # names in an error before the list is cut

ABBREVIATIONS = frozenset(a.lower() for a in (
    "Dr.", "Mr.", "Mrs.", "Ms.", "St.", "Jr.", "Sr.", "Prof.", "vs.", "etc.", "Gen.", "Lt.", "Col.", "Sgt.", "Rev.",
    "Hon."))
_INITIAL = re.compile(r"[A-Z]\.")
_OPENING = "(\"'“‘["


# ---- the sentence rule ----------------------------------------------------------------------

def ends_with_abbreviation(piece: str) -> bool:
    """The piece ends in a known abbreviation, or in one capital letter and a full stop."""
    words = piece.split()
    if not words:
        return False
    last = words[-1].lstrip(_OPENING)
    return last.lower() in ABBREVIATIONS or bool(_INITIAL.fullmatch(last))


def ends_with_ellipsis(piece: str) -> bool:
    return piece.rstrip().endswith("...")


def starts_lowercase(piece: str) -> bool:
    return piece[:1].islower()


def summary_sentences(text: str) -> list[str]:
    """The sentences of a summary: `split_units` pieces, with a piece joined to the one before it (by one space)
    when that one ends in an abbreviation or `...`, or when the piece starts with a lowercase letter."""
    out: list[str] = []
    for piece, _ in sf.split_units(text):
        if out and (ends_with_abbreviation(out[-1]) or ends_with_ellipsis(out[-1]) or starts_lowercase(piece)):
            out[-1] = out[-1] + " " + piece
        else:
            out.append(piece)
    return out


# ---- reading the three summary files --------------------------------------------------------

def _listed(items: Sequence) -> str:
    text = ", ".join(str(i) for i in items[:LISTED])
    return text + (f" and {len(items) - LISTED} more" if len(items) > LISTED else "")


def read_jsonl(path: Path, allowed: Sequence[str] | None, need_article: bool = False) -> list[dict]:
    """Records of one summary file. `allowed` names the systems it may hold (None: a file without a `system`
    field, which is read as NCM). Raises UserError naming the file and the line."""
    path = Path(path)
    if not path.is_file():
        raise UserError(f"summary file not found: {path}")
    rows: list[dict] = []
    seen: set[tuple[str, int]] = set()
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                index, summary = rec["index"], rec["summary"]
                system = "ncm" if allowed is None else rec["system"]
                if isinstance(index, bool) or not isinstance(index, int) or not isinstance(summary, str):
                    raise TypeError
                text = rec["article"] if need_article else None
                sha = None if need_article else rec["article_sha256"]
                if need_article and not isinstance(text, str):
                    raise TypeError
                if not need_article and not isinstance(sha, str):
                    raise TypeError
            except (ValueError, KeyError, TypeError):
                raise UserError(f"{path.name} line {n} is not a summary record") from None
            if allowed is not None and system not in allowed:
                raise UserError(f"{path.name} line {n}: unknown system {one_line(str(system), 40)!r}; "
                                f"expected one of {', '.join(allowed)}")
            if (system, index) in seen:
                raise UserError(f"{path.name} line {n}: {system} document {index} appears twice")
            seen.add((system, index))
            rows.append({"system": system, "index": index, "summary": summary,
                         "article": text, "article_sha256": sha, "file": path.name})
    return rows


def read_summaries(ncm: Path, qwen: Path, reference: Path, start: int = 0, end: int | None = None,
                   systems: Sequence[str] = SYSTEMS) -> list[dict]:
    """One row per (document, system) for documents `start..end-1` (to the last NCM document when `end` is None),
    document by document, systems in the order of SYSTEMS. Each row holds the article NCM read, so the scorer
    reads the same text for every system. Raises UserError when a file is unusable, a document or a summary is
    missing, or a system read other text than NCM did."""
    ncm_rows = read_jsonl(ncm, None, need_article=True)
    articles = {r["index"]: r["article"] for r in ncm_rows}
    if start < 0:
        raise UserError(f"--start must be 0 or more, got {start}")
    stop = end if end is not None else (max(articles) + 1 if articles else 0)
    if stop <= start:
        raise UserError(f"the range {start}..{stop} is empty")
    absent = [i for i in range(start, stop) if i not in articles]
    if absent:
        raise UserError(f"{ncm} has no article for document(s) {_listed(absent)}; run ncm_generate.py on them first, "
                        f"because every system must read the text NCM read")
    by_system = {"ncm": {r["index"]: r for r in ncm_rows}}
    for r in read_jsonl(qwen, QWEN_SYSTEMS):
        by_system.setdefault(r["system"], {})[r["index"]] = r
    by_system["reference"] = {r["index"]: r for r in read_jsonl(reference, ("reference",))}
    problems = [f"{s}: missing {_listed([i for i in range(start, stop) if i not in by_system.get(s, {})])}"
                for s in systems if any(i not in by_system.get(s, {}) for i in range(start, stop))]
    if problems:
        raise UserError("the summary files do not cover documents "
                        f"{start}..{stop - 1} for every system ({'; '.join(problems)})")
    rows: list[dict] = []
    for i in range(start, stop):
        digest = article_hash(articles[i])
        for s in systems:
            r = by_system[s][i]
            if s != "ncm" and r["article_sha256"] != digest:
                raise UserError(f"{s} document {i} read different text from the article in {ncm.name} "
                                f"(sha256 {r['article_sha256']} against {digest}); systems must be scored on the same input")
            rows.append({"system": s, "index": i, "summary": r["summary"], "article": articles[i]})
    return rows


def read_threshold(path: Path) -> float:
    """The validated threshold, from scorer_validation.json."""
    value = sf.load_validation(Path(path)).get("threshold")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < 1:
        raise UserError(f"{path} does not hold a threshold between 0 and 1")
    return float(value)


# ---- scoring --------------------------------------------------------------------------------

def score_summary(row: dict, scorer: sf.Scorer, threshold: float) -> dict:
    """The score row of one summary: each sentence against the article, the lowest score, and the two flags."""
    t0 = time.perf_counter()
    units = summary_sentences(row["summary"])
    sentences = [{"text": u, **sf.score_example(row["article"], u, scorer)} for u in units]
    p_min = min((s["p_max"] for s in sentences), default=0.0)
    flag = "empty_summary" if not units else next((s["flag"] for s in sentences if s["flag"]), "")
    return {"system": row["system"], "index": row["index"], "article_sha256": article_hash(row["article"]),
            "summary": row["summary"], "n_sentences": len(units), "sentences": sentences, "p_min": p_min,
            "unsupported": is_unsupported(p_min, threshold),
            "unsupported_at_0.5": is_unsupported(p_min, SENSITIVITY_THRESHOLD),
            "flag": flag, "seconds": round(time.perf_counter() - t0, 3)}


def is_unsupported(p_min: float, threshold: float) -> bool:
    """Supported means strictly above the threshold, as `score_faithfulness.predict` decides."""
    return sf.predict([p_min], threshold)[0] == 0


class Result(NamedTuple):
    records: list[dict]
    skipped: list[tuple[str, int]]          # (system, document index)


def score_all(rows: Sequence[dict], scorer: sf.Scorer, sink: TextIO, log: TextIO, threshold: float) -> Result:
    """Score each row, writing a JSON line (flushed) and a log line as it finishes."""
    records: list[dict] = []
    skipped: list[tuple[str, int]] = []
    total = len(rows)
    for k, row in enumerate(rows, 1):
        try:
            rec = score_summary(row, scorer, threshold)
        except Exception as e:  # noqa: BLE001 - any failure of one summary is logged and the run goes on
            skipped.append((row["system"], row["index"]))
            emit(log, f"SKIP {row['system']} doc {row['index']}: {one_line(f'{type(e).__name__}: {e}')}")
            continue
        sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
        sink.flush()
        records.append(rec)
        verdict = "unsupported" if rec["unsupported"] else "supported"
        flag = f" [{rec['flag']}]" if rec["flag"] else ""
        emit(log, f"[{k}/{total}] {rec['system']} doc {rec['index']} {rec['n_sentences']} sentence(s) "
                  f"p_min {rec['p_min']:.3f} {verdict} {rec['seconds']:.1f} s{flag}")
        if k % PROGRESS_EVERY == 0 and k < total:
            bad = sum(r["unsupported"] for r in records)
            emit(log, f"progress {k}/{total}: unsupported so far {bad} of {len(records)}, median "
                      f"{statistics.median(r['seconds'] for r in records):.1f} s per summary, skipped {len(skipped)}, "
                      f"peak RSS {sf.peak_rss_gb():.2f} GB")
    return Result(records, skipped)


def report(records: Sequence[dict], skipped: Sequence[tuple[str, int]], threshold: float, log: TextIO) -> None:
    """One line per system: counts only. The shares, intervals and tests are task 4.2's."""
    for system in SYSTEMS:
        mine = [r for r in records if r["system"] == system]
        if not mine:
            continue
        med = statistics.median(r["seconds"] for r in mine)
        emit(log, f"{system}: scored {len(mine)}; unsupported at {threshold:g}: {sum(r['unsupported'] for r in mine)}; "
                  f"at {SENSITIVITY_THRESHOLD:g}: {sum(r['unsupported_at_0.5'] for r in mine)}; "
                  f"empty: {sum(r['flag'] == 'empty_summary' for r in mine)}; "
                  f"with more than one sentence: {sum(r['n_sentences'] > 1 for r in mine)}; "
                  f"median {med:.1f} s per summary")
    where = f" ({', '.join(f'{s} doc {i}' for s, i in skipped)})" if skipped else ""
    emit(log, f"skipped: {len(skipped)}{where}")


# ---- the scores file ------------------------------------------------------------------------

def read_scores_file(path: Path) -> list[dict]:
    """Rows of a scores file. A damaged line stops the run: skipping it would change the result."""
    path = Path(path)
    if not path.is_file():
        raise UserError(f"scores file not found: {path}")
    rows: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if rec["system"] not in SYSTEMS or isinstance(rec["index"], bool) or not isinstance(rec["index"], int):
                    raise TypeError
            except (ValueError, KeyError, TypeError):
                raise UserError(f"{path.name} line {n} is not a score record of a known system; "
                                f"fix or remove it") from None
            rows.append(rec)
    return rows


def known_pairs(ncm: Path, qwen: Path, reference: Path) -> set[tuple[str, int]]:
    """Every (system, document) that the three summary files hold, whatever range is being checked."""
    pairs = {(r["system"], r["index"]) for r in read_jsonl(ncm, None, need_article=True)}
    pairs |= {(r["system"], r["index"]) for r in read_jsonl(qwen, QWEN_SYSTEMS)}
    return pairs | {(r["system"], r["index"]) for r in read_jsonl(reference, ("reference",))}


def check_scores(scores: Path, ncm: Path, qwen: Path, reference: Path, threshold: float, start: int = 0,
                 end: int | None = None, systems: Sequence[str] = SYSTEMS) -> str:
    """The acceptance test of task 4.1: one row per (system, document) of the summary files, scored against the
    article NCM read, with the sentences the rule gives, a `p_min` that is the lowest sentence score and flags that
    follow from it. Returns a one-line confirmation, or raises UserError naming what is wrong."""
    expected = {(r["system"], r["index"]): r for r in read_summaries(ncm, qwen, reference, start, end, systems)}
    known = known_pairs(ncm, qwen, reference)
    got: dict[tuple[str, int], dict] = {}
    for rec in read_scores_file(scores):
        key = (rec["system"], rec["index"])
        if key in got:
            raise UserError(f"{Path(scores).name}: {key[0]} doc {key[1]} appears twice")
        got[key] = rec
    name = lambda keys: _listed([f"{s} doc {i}" for s, i in sorted(keys, key=lambda k: (k[1], SYSTEMS.index(k[0])))])  # noqa: E731
    # a row outside the selected documents or systems is not looked at; a row for a pair in none of the
    # summary files is extra whatever the selection
    missing, extra = set(expected) - set(got), set(got) - known
    if missing or extra:
        parts = ([f"missing {name(missing)}"] if missing else []) + ([f"extra {name(extra)}"] if extra else [])
        raise UserError(f"{Path(scores).name} does not hold one row per (system, document): {'; '.join(parts)}")
    for key in sorted(expected, key=lambda k: (k[1], SYSTEMS.index(k[0]))):
        src, rec = expected[key], got[key]
        who = f"{key[0]} doc {key[1]}"
        problem = None
        if rec.get("article_sha256") != article_hash(src["article"]):
            problem = "scored against a different article than the one NCM read"
        elif rec.get("summary") != src["summary"]:
            problem = "the summary differs from the one in the summary file"
        elif [s.get("text") for s in rec.get("sentences", [])] != summary_sentences(src["summary"]) \
                or rec.get("n_sentences") != len(summary_sentences(src["summary"])):
            problem = "the sentences are not those the sentence rule gives for the summary"
        else:
            try:
                p_min = min((float(s["p_max"]) for s in rec["sentences"]), default=0.0)
            except (KeyError, TypeError, ValueError):
                problem = "a sentence has no p_max"
            else:
                if rec.get("p_min") != p_min:
                    problem = f"p_min {rec.get('p_min')!r} is not the lowest sentence score {p_min!r}"
                elif rec.get("unsupported") is not is_unsupported(p_min, threshold):
                    problem = f"unsupported {rec.get('unsupported')!r} does not follow from p_min {p_min!r} at {threshold:g}"
                elif rec.get("unsupported_at_0.5") is not is_unsupported(p_min, SENSITIVITY_THRESHOLD):
                    problem = f"unsupported_at_0.5 {rec.get('unsupported_at_0.5')!r} does not follow from p_min {p_min!r}"
        if problem:
            raise UserError(f"{Path(scores).name}: {who}: {problem}")
    docs = sorted({i for _, i in expected})
    n_sys = len({s for s, _ in expected})
    return (f"{Path(scores).name} holds one row for each of {len(expected)} (system, document) pairs: "
            f"{n_sys} system{'s' if n_sys != 1 else ''}, {len(docs)} document{'s' if len(docs) != 1 else ''}, "
            f"{docs[0]} to {docs[-1]}")


# ---- command line ---------------------------------------------------------------------------

def git_state(*files: str) -> str:
    """The short commit, marked when any of `files` differs from it or is not tracked."""
    try:
        sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short=10", "HEAD"], capture_output=True,
                             text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", *files], capture_output=True,
                               text=True, timeout=10).stdout.strip()
        return (sha or "unknown") + (" (script modified since)" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="score_summaries.py", description="Score every sentence of every generated summary "
                                "against its article with the validated MiniCheck scorer; one JSON line per (system, "
                                "document).")
    p.add_argument("--start", type=int, default=0, help="first document index; default 0")
    p.add_argument("--end", type=int, default=None, help="one past the last document index; default every document in the NCM file")
    p.add_argument("--n", type=int, default=None, help="number of documents from --start (instead of --end)")
    p.add_argument("--system", action="append", choices=SYSTEMS, help="system to score; repeat for more than one; default all four")
    p.add_argument("--articles", default=str(DEFAULT_NCM), help="ncm_generate.py output: the article text and the NCM summaries")
    p.add_argument("--qwen", default=str(DEFAULT_QWEN), help="qwen_generate.py output")
    p.add_argument("--reference", default=str(DEFAULT_REFERENCE), help="reference_control.py output")
    p.add_argument("--out", default=str(DEFAULT_OUT), help=f"JSONL file to write; default {DEFAULT_OUT.relative_to(ROOT)}")
    p.add_argument("--resume", action="store_true", help="append to an existing --out and skip (system, document) pairs in it")
    p.add_argument("--check", action="store_true", help="do not score: check that --out holds one correct row per pair; exit 1 if not")
    p.add_argument("--validation", default=str(DEFAULT_VALIDATION), help="scorer_validation.json: the precondition and the threshold")
    p.add_argument("--notes", default=str(sf.DEFAULT_NOTES), help="notes file that must hold the scorer decision line")
    p.add_argument("--threads", type=int, default=4)
    p.set_defaults(model_id=sf.MODEL_ID, revision=sf.REVISION)       # the model that was validated; no flag to change it
    return p


def main(argv: list[str] | None = None, loader: Callable[[argparse.Namespace], sf.Scorer] = sf.load_scorer,
         log: TextIO | None = None, precondition: Callable[[Path, Path], str] = require_usable_scorer) -> int:
    log = log or sys.stdout
    args = build_parser().parse_args(argv)
    out = Path(args.out)
    systems = [s for s in SYSTEMS if s in (args.system or SYSTEMS)]
    try:
        if args.end is not None and args.n is not None:
            raise UserError("give --end or --n, not both")
        if args.threads < 1:
            raise UserError(f"--threads must be 1 or more, got {args.threads}")
        emit(log, precondition(Path(args.validation), Path(args.notes)))
        threshold = read_threshold(Path(args.validation))
        end = args.end if args.n is None else args.start + args.n
        paths = (Path(args.articles), Path(args.qwen), Path(args.reference))
        if args.check:
            emit(log, check_scores(out, *paths, threshold, args.start, end, systems))
            return 0
        done: set[tuple[str, int]] = set()
        if out.exists():
            if not args.resume:
                raise UserError(f"{out} already exists; add --resume to continue it or choose another --out")
            done = {(r["system"], r["index"]) for r in read_scores_file(out)}
        rows = read_summaries(*paths, args.start, end, systems)
        todo = [r for r in rows if (r["system"], r["index"]) not in done]
        first, last = rows[0]["index"], rows[-1]["index"]
        emit(log, f"score_summaries: documents {first}..{last}, systems {', '.join(systems)}; threshold {threshold:g} "
                  f"(sensitivity {SENSITIVITY_THRESHOLD:g})")
        emit(log, f"output: {out}; already done: {len(rows) - len(todo)}; to do: {len(todo)}")
        if not todo:
            emit(log, "nothing to do: every selected (system, document) pair is already in the output")
            return 0
        scorer = loader(args)
        emit(log, f"model: {scorer.label}")
        emit(log, f"machine: {machine_state()}")
        out.parent.mkdir(parents=True, exist_ok=True)
        started = time.time()
        with out.open("a", encoding="utf-8") as sink:
            res = score_all(todo, scorer, sink, log, threshold)
        report(res.records, res.skipped, threshold, log)
        emit(log, f"scored: {len(res.records)}; peak RSS {sf.peak_rss_gb():.2f} GB; machine: {machine_state()}")
        meta_path = out.with_suffix(".meta.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {"runs": []}
        meta["runs"].append({
            "documents": f"{first}..{last}", "systems": systems, "scored": len(res.records), "skipped": len(res.skipped),
            "model": scorer.label, "threshold": threshold, "sensitivity_threshold": SENSITIVITY_THRESHOLD,
            "script_commit": git_state("score_summaries.py", "score_faithfulness.py"),
            "script_sha256": sf.sha256_of(Path(__file__)), "scorer_script_sha256": sf.sha256_of(Path(sf.__file__)),
            "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(started)),
            "wall_seconds": round(time.time() - started, 1), "peak_rss_gb": round(sf.peak_rss_gb(), 2),
            "machine_after": machine_state()})
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return 1 if res.skipped else 0
    except UserError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
