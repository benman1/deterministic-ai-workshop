"""The human reference summaries as a control, one JSON line per document, on the text NCM read.

The study compares three systems: NCM, Qwen3-0.6B and Qwen3-1.7B. The XSum reference summary, written by
a person, is run through the same scorer as a fourth row. If the scorer marks many human summaries as
unsupported, the figure for the three models has to be read against that floor: the scorer is a proxy, and
a human-written reference is not guaranteed to be supported by the article. This script writes those rows.

    ~/ncm-study/.venv/bin/python reference_control.py --n 20
    ~/ncm-study/.venv/bin/python reference_control.py --start 20 --end 100 --resume
    python reference_control.py --check          # same indices in all four files? (needs no tokenizer)

It must run under the interpreter of `~/ncm-study/.venv` to write rows (it needs omegaconf and transformers,
for NCM's config and the GPT-2 tokenizer). `--check` and the tests need only the standard library.

Where the reference comes from
    NCM's `passages.pickle` holds each document as 560 GPT-2 ids: the article in ids 0 to 511 (padded), then
    the reference summary, `<|endoftext|>` and padding in ids 512 to 559. Those are the very rows
    `ncm_generate.py` cut its article text from, so the reference of document `i` is on the same row as the
    article NCM read and cannot belong to another document. The slot is 48 ids: at most 47 summary tokens and
    the end-of-text id. A longer reference is cut by the dataset (100 of 11,334 test documents; 2 in the
    first 100, documents 33 and 82), the same limit NCM's own scores are computed against.
    `reference_summaries.pickle` holds the full text of each reference; it is used only to find out whether
    the slot cut a reference (`hit_token_limit`) and to check that the two files agree.

Checks that stop the run (exit 1, no file written)
    * the article decoded from the passages row must equal the text in the articles file, for every document;
    * the reference text must start with the ids in the slot (the two reference sources must agree);
    * the number of passages and of references must be equal.

The output, one JSON object per line (the same fields as `qwen_summaries.jsonl` where they apply)
    system          always `reference`
    index           position of the document in the XSum test split (the `index` of ncm_summaries.jsonl)
    summary         the reference text from the slot (may be empty; kept, not skipped)
    summary_tokens  GPT-2 tokens in it, not counting the end-of-text id
    hit_token_limit true when the full reference is longer than the slot, so the text is cut
    article_sha256  first 16 hex digits of the SHA-256 of the article text, to show that the control row was
                    made for the text the other systems read

The precondition
    Like the generators, the script runs `require_usable_scorer` first (phase 3 waits for the decision of
    task 2.3). `--check` only reads files and skips it.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Callable, NamedTuple, Sequence, TextIO

from ncm_generate import NCM_PYTHON, STUDY, UserError, emit, need, one_line, read_done
from qwen_generate import SYSTEMS, article_hash, read_articles
from score_faithfulness import DEFAULT_NOTES, RESULTS, download_failure, require_usable_scorer

ROOT = Path(__file__).resolve().parent
SYSTEM = "reference"
DEFAULT_ARTICLES = RESULTS / "ncm_summaries.jsonl"
DEFAULT_QWEN = RESULTS / "qwen_summaries.jsonl"
DEFAULT_OUT = RESULTS / "reference_summaries.jsonl"
DEFAULT_VALIDATION = RESULTS / "scorer_validation.json"
PREVIEW = 5          # references repeated in the closing report so they can be read without scrolling
LISTED = 10          # document indices named in an error before the list is cut


class Source(NamedTuple):
    items: Sequence[Sequence[int]]              # passages: article ids, padding, reference ids, end id, padding
    refs: Sequence[str]                         # the full reference text per document
    encode: Callable[[str], list[int]]
    decode: Callable[[list[int]], str]          # ids -> text with special tokens removed
    pad_id: int
    eos_id: int
    prefix_len: int
    label: str                                  # what was loaded, for the log


# ---- pure helpers ----------------------------------------------------------------------------

def reference_ids(item: Sequence[int], prefix_len: int, pad_id: int, eos_id: int) -> list[int]:
    """The reference ids of one passages row: everything after the article prefix, up to the end-of-text id."""
    ids = list(item)[prefix_len:]
    if eos_id in ids:
        ids = ids[:ids.index(eos_id)]
    return [t for t in ids if t != pad_id]


def make_record(source: Source, index: int, article_text: str) -> dict:
    """The control row of document `index`. Raises UserError if the files do not describe the same document."""
    if not 0 <= index < len(source.items):
        raise UserError(f"document {index}: the passages file holds {len(source.items)} documents")
    item = source.items[index]
    article_ids = [t for t in list(item)[:source.prefix_len] if t != source.pad_id]
    if article_hash(source.decode(article_ids)) != article_hash(article_text):
        raise UserError(f"document {index}: the article in the passages file is not the text in the articles file; "
                        f"the two do not describe the same documents")
    ids = reference_ids(item, source.prefix_len, source.pad_id, source.eos_id)
    full_ids = source.encode(source.refs[index])
    if full_ids[:len(ids)] != ids:
        raise UserError(f"document {index}: the reference in the passages file is not the start of the one in "
                        f"reference_summaries.pickle; the two files disagree")
    return {
        "system": SYSTEM,
        "index": index,
        "summary": source.decode(ids),
        "summary_tokens": len(ids),
        "hit_token_limit": len(full_ids) > len(ids),
        "article_sha256": article_hash(article_text),
    }


def build_records(source: Source, rows: Sequence[dict], log: TextIO) -> list[dict]:
    """One record and one flushed log line per row of the articles file. Nothing is written here: a document
    that does not match stops the run, and the caller has then written no file."""
    if len(source.items) != len(source.refs):
        raise UserError(f"the passages file holds {len(source.items)} documents but reference_summaries.pickle "
                        f"holds {len(source.refs)}; they must be the same split")
    records: list[dict] = []
    for n, row in enumerate(rows, 1):
        rec = make_record(source, row["index"], row["article"])
        records.append(rec)
        cut = "+" if rec["hit_token_limit"] else ""
        emit(log, f"[{n}/{len(rows)}] {SYSTEM} doc {rec['index']} {rec['summary_tokens']}{cut} tokens: "
                  f"{one_line(rec['summary']) or '(empty)'}")
    return records


def report(records: Sequence[dict], log: TextIO) -> None:
    med = statistics.median(r["summary_tokens"] for r in records) if records else None
    emit(log, f"references written: {len(records)}")
    emit(log, f"median tokens per reference: {'n/a' if med is None else f'{med:.1f}'}")
    emit(log, f"cut at the dataset's limit: {sum(1 for r in records if r['hit_token_limit'])}")
    if records:
        emit(log, f"first {min(PREVIEW, len(records))} references:")
        for r in records[:PREVIEW]:
            emit(log, f"  doc {r['index']}: {one_line(r['summary']) or '(empty)'}")


# ---- the indices check -----------------------------------------------------------------------

def read_indices(path: Path, by_system: bool = False) -> dict[str, set[int]]:
    """Indices in a JSONL file, under the key `*` (or per `system` when `by_system`). Raises UserError naming the
    file, or the line of a damaged record."""
    if not path.is_file():
        raise UserError(f"file not found: {path}")
    found: dict[str, set[int]] = {}
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                index = row["index"]
                if isinstance(index, bool) or not isinstance(index, int):
                    raise TypeError
                key = str(row["system"]) if by_system else "*"
            except (ValueError, KeyError, TypeError):
                raise UserError(f"{path} line {n} is not a record with an integer index"
                                f"{' and a system' if by_system else ''}") from None
            found.setdefault(key, set()).add(index)
    return found


def _listed(indices: set[int]) -> str:
    shown = sorted(indices)
    text = ", ".join(str(i) for i in shown[:LISTED])
    return text + (f" and {len(shown) - LISTED} more" if len(shown) > LISTED else "")


def check_same_indices(reference: Path, articles: Path, qwen: Path) -> str:
    """The acceptance test of task 3.2: the control file, the NCM file and each Qwen system hold the same
    document indices. Returns a one-line confirmation, or raises UserError naming what differs."""
    base = read_indices(articles).get("*", set())
    if not base:
        raise UserError(f"{articles} holds no documents")
    sets = {SYSTEM: read_indices(reference).get("*", set())}
    per_system = read_indices(qwen, by_system=True)
    for system in SYSTEMS:
        sets[system] = per_system.get(system, set())
    problems = []
    for name, got in sets.items():
        if not got:
            problems.append(f"{name}: no rows")
            continue
        parts = []
        if base - got:
            parts.append(f"missing {_listed(base - got)}")
        if got - base:
            parts.append(f"extra {_listed(got - base)}")
        if parts:
            problems.append(f"{name}: {', '.join(parts)}")
    if problems:
        raise UserError(f"the files do not hold the same indices as {articles.name} ({'; '.join(problems)})")
    ordered = sorted(base)
    return (f"same indices in the reference file, the NCM file and both Qwen systems: {len(base)} documents, "
            f"{ordered[0]} to {ordered[-1]}")


# ---- the real data ---------------------------------------------------------------------------

def load_source(args: argparse.Namespace) -> Source:
    """Read NCM's config, both pickles and the GPT-2 tokenizer. Raises UserError."""
    config = Path(args.config or Path(args.ncm_root).expanduser() / "config" / "eval" / "xsum.yaml").expanduser()
    dd = Path(args.data_dir).expanduser()
    need(dd, "data directory", "--data-dir", is_dir=True)
    need(config, "config file", "--config")
    try:
        import pickle

        import transformers
        from omegaconf import OmegaConf
        from transformers import AutoTokenizer
    except ImportError as e:
        raise UserError(f"cannot import {e.name}; run this script with {NCM_PYTHON}") from None
    try:
        cfg = OmegaConf.load(config)
        split = cfg.eval.get("split", "test")
        prefix_len, pad = int(cfg.model.prefix_len), int(cfg.model.prefix_pad_token_id)
        data_file, refs_file = cfg.data[split], cfg.data[f"{split}_refs"]
        model_id = str(cfg.tokenizer.pre_tokenizer.model_id)
    except Exception as e:  # noqa: BLE001 - a config that lacks a key is the person's to fix
        raise UserError(f"config {config} cannot be used: {type(e).__name__}: {one_line(e)}") from None
    need(dd / data_file, "data file", "--data-dir")
    need(dd / refs_file, "reference file", "--data-dir")
    with (dd / data_file).open("rb") as f:
        items = pickle.load(f)
    with (dd / refs_file).open("rb") as f:
        refs = pickle.load(f)
    if not items or not all(isinstance(x, (list, tuple)) for x in items[:5]):
        raise UserError(f"{dd / data_file} does not hold one token-id list per document")
    if not refs or not all(isinstance(x, str) for x in refs[:5]):
        raise UserError(f"{dd / refs_file} does not hold one text per document")
    try:
        tok = AutoTokenizer.from_pretrained(model_id)
    except Exception as e:  # noqa: BLE001 - whatever the library raised, the person is told the id and the status only
        raise UserError(download_failure(model_id, e)) from None
    eos = tok.eos_token_id
    label = (f"{model_id} tokenizer (transformers {transformers.__version__}), prefix_len {prefix_len}, pad id {pad}, "
             f"end-of-text id {eos}, passages {dd / data_file}, references {dd / refs_file}")
    return Source(items, refs, lambda text: tok.encode(text), lambda ids: tok.decode(list(ids), skip_special_tokens=True),
                  pad, eos, prefix_len, label)


# ---- command line ----------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="reference_control.py", description="Write the human reference summary of each "
                                "XSum test document as a control row, on the same documents as the other systems.")
    p.add_argument("--start", type=int, default=0, help="first document index; default 0")
    p.add_argument("--end", type=int, default=None, help="one past the last document index")
    p.add_argument("--n", type=int, default=None, help="number of documents from --start (instead of --end)")
    p.add_argument("--articles", default=str(DEFAULT_ARTICLES), help="ncm_generate.py output to read the article text from")
    p.add_argument("--out", default=str(DEFAULT_OUT), help=f"JSONL file to write; default {DEFAULT_OUT.relative_to(ROOT)}")
    p.add_argument("--resume", action="store_true", help="append to an existing --out and skip indices already in it")
    p.add_argument("--check", action="store_true", help="only compare the indices of --out, --articles and --qwen, "
                   "and exit 1 if they differ")
    p.add_argument("--qwen", default=str(DEFAULT_QWEN), help="qwen_generate.py output, for --check")
    p.add_argument("--ncm-root", default=str(STUDY / "ncm"), help="clone of HazyResearch/ncm (for its XSum config)")
    p.add_argument("--config", default=None, help="NCM eval config; default <ncm-root>/config/eval/xsum.yaml")
    p.add_argument("--data-dir", default=str(STUDY / "data" / "xsum"), help="folder with passages.pickle and "
                   "reference_summaries.pickle")
    p.add_argument("--validation", default=str(DEFAULT_VALIDATION), help="scorer_validation.json for the precondition")
    p.add_argument("--notes", default=str(DEFAULT_NOTES), help="notes file that must hold the scorer decision line")
    return p


def main(argv: list[str] | None = None, loader: Callable[[argparse.Namespace], Source] = load_source,
         log: TextIO | None = None, precondition: Callable[[Path, Path], str] = require_usable_scorer) -> int:
    log = log or sys.stdout
    args = build_parser().parse_args(argv)
    out = Path(args.out)
    try:
        if args.check:
            emit(log, check_same_indices(out, Path(args.articles), Path(args.qwen)))
            return 0
        if args.end is not None and args.n is not None:
            raise UserError("give --end or --n, not both")
        emit(log, precondition(Path(args.validation), Path(args.notes)))
        done: set[int] = set()
        if out.exists():
            if not args.resume:
                raise UserError(f"{out} already exists; add --resume to continue it or choose another --out")
            done = read_done(out)
        rows = read_articles(Path(args.articles), args.start, args.end if args.n is None else args.start + args.n)
        first, last = rows[0]["index"], rows[-1]["index"]
        emit(log, f"reference_control: documents {first}..{last} ({len(rows)})")
        emit(log, f"articles: {args.articles}; output: {out}")
        todo = [r for r in rows if r["index"] not in done]
        emit(log, f"already done: {len(rows) - len(todo)}; to do: {len(todo)}")
        if not todo:
            emit(log, "nothing to do: every selected document is already in the output")
            return 0
        source = loader(args)
        emit(log, f"source: {source.label}")
        records = build_records(source, todo, log)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("a" if out.exists() else "w", encoding="utf-8") as sink:
            for rec in records:
                sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
            sink.flush()
    except UserError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    report(records, log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
