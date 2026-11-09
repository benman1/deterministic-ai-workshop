"""Duplicate share: how many messages repeat an earlier message, once case, spacing and ends are ignored.

A model call that answers the same question twice is paid for twice. This module counts how often
that happens in a file of messages, so a reader can find the number for their own traffic.

    .venv/bin/python dupe_share.py messages.csv --column text
    .venv/bin/python dupe_share.py messages.jsonl --column text

What it counts
    Two messages are the same when their normalized text is equal. Normalizing means: lowercase,
    drop whitespace and punctuation at both ends, and turn every run of whitespace inside into one
    space. "Where is my card?" and "  WHERE  is my card ?? " are the same message. "Where is my
    card" and "Where is my cards" are not: nothing is stemmed, corrected or matched by meaning.
    Punctuation means the Unicode punctuation classes (quotes, dashes, brackets, ?, !, ., the
    ellipsis and so on). A currency sign such as $ is a symbol, not punctuation, and stays.

    A duplicate is a message whose normalized text appeared earlier in the file. The first copy is
    not a duplicate, so n copies of one text give n - 1 duplicates. The count equals total minus
    the number of distinct normalized texts, so it does not depend on the order of the file.

    A blank text cell is a message, and its normalized text is the empty string. One blank is one
    message; a second blank repeats the first. A row with no text cell at all (a short CSV row)
    and a JSON null count as blank. Whitespace and bare punctuation also normalize to blank.

The interval
    The share comes with a Wilson 95% interval (`meridian.wilson`, the same formula as the rest of
    the repo). It treats the messages as independent draws. That is wrong for a file of generated
    variants of a few scenarios, or of one customer writing many times, and the interval is then
    too narrow.

Input
    .csv   with a header row; `--column` names the text column. Quoted cells may hold line breaks.
           A fully empty line is skipped; write a blank cell as "" in a one-column file.
    .jsonl one JSON object per line; `--column` names the key. Empty lines are skipped.
    Both are read as UTF-8 (a byte order mark is accepted). Nothing is written, no model is loaded.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import unicodedata
from pathlib import Path
from typing import Iterable, NamedTuple

import meridian as M


class DuplicateShare(NamedTuple):
    duplicates: int                              # messages whose normalized text appeared earlier
    total: int                                   # all messages, blanks included
    share: float | None                          # duplicates / total; None when there are no messages
    wilson: tuple[float, float] | None           # Wilson 95% interval of the share; None when total is 0


class InputError(Exception):
    """The file or column cannot be used. The message names it and is meant to be shown as is."""


def _is_edge(ch: str) -> bool:
    return ch.isspace() or unicodedata.category(ch).startswith("P")


def normalize(text: str) -> str:
    """Lowercase, strip whitespace and punctuation from both ends, collapse inner whitespace."""
    if not isinstance(text, str):
        raise TypeError(f"normalize needs a string, got {type(text).__name__}")
    s = text.lower()
    start, end = 0, len(s)
    while start < end and _is_edge(s[start]):
        start += 1
    while end > start and _is_edge(s[end - 1]):
        end -= 1
    return " ".join(s[start:end].split())


def duplicate_share(texts: Iterable[str]) -> DuplicateShare:
    """Count messages whose normalized text appeared earlier in `texts`.

    Returns (duplicates, total, share, wilson). An empty input gives 0, 0, None, None. An item
    that is not a string raises TypeError naming its position, and so does a bare string (which
    would be read letter by letter).
    """
    if isinstance(texts, (str, bytes)) or not isinstance(texts, Iterable):
        raise TypeError(f"duplicate_share needs a list of texts, got {type(texts).__name__}")
    seen: set[str] = set()
    duplicates = total = 0
    for i, text in enumerate(texts):
        if not isinstance(text, str):
            raise TypeError(f"item {i} is {type(text).__name__}, not str")
        key = normalize(text)
        if key in seen:
            duplicates += 1
        else:
            seen.add(key)
        total += 1
    if total == 0:
        return DuplicateShare(0, 0, None, None)
    lo, hi = M.wilson(duplicates, total)
    return DuplicateShare(duplicates, total, duplicates / total, (float(lo), float(hi)))


def _read_csv(path: Path, column: str) -> list[str]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None:
            raise InputError(f"{path} is empty (a CSV needs a header row)")
        if column not in header:
            raise InputError(f"column '{column}' not found in {path}; columns are: {', '.join(header[:20])}")
        idx = header.index(column)
        # An empty line gives [] and is not a message. A short row has no cell: a blank one.
        return [row[idx] if idx < len(row) else "" for row in reader if row]


def _read_jsonl(path: Path, column: str) -> list[str]:
    texts = []
    with open(path, encoding="utf-8-sig") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as e:
                raise InputError(f"{path} line {n} is not valid JSON ({e.msg})") from None
            if not isinstance(record, dict):
                raise InputError(f"{path} line {n} is not a JSON object")
            if column not in record:
                raise InputError(f"column '{column}' not found in {path} at line {n}")
            value = record[column]
            if value is None:
                value = ""
            if not isinstance(value, str):
                raise InputError(f"{path} line {n}: column '{column}' holds {type(value).__name__}, not text")
            texts.append(value)
    return texts


def load_texts(path: str | Path, column: str = "text") -> list[str]:
    """Read the `column` of a CSV or JSONL file as a list of strings. Raises InputError."""
    path = Path(path)
    if not path.exists():
        raise InputError(f"file not found: {path}")
    if not path.is_file():
        raise InputError(f"not a file: {path}")
    suffix = path.suffix.lower()
    readers = {".csv": _read_csv, ".jsonl": _read_jsonl, ".ndjson": _read_jsonl}
    if suffix not in readers:
        raise InputError(f"{path}: unsupported file type '{suffix}'; use .csv or .jsonl")
    try:
        return readers[suffix](path, column)
    except (OSError, UnicodeDecodeError, csv.Error) as e:
        raise InputError(f"cannot read {path}: {e}") from None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="dupe_share.py",
        description="Share of messages whose normalized text appeared earlier in a CSV or JSONL file.",
    )
    parser.add_argument("file", metavar="FILE", help="a .csv file with a header row, or a .jsonl file")
    parser.add_argument("--column", default="text", metavar="TEXT",
                        help="name of the column (CSV) or key (JSONL) that holds the message; default: text")
    args = parser.parse_args(argv)
    try:
        texts = load_texts(args.file, args.column)
    except InputError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    r = duplicate_share(texts)
    print(f"file: {args.file}")
    print(f"column: {args.column}")
    print(f"messages: {r.total}")
    print(f"duplicates: {r.duplicates}")
    if r.share is None:
        print("share: n/a (no messages)")
        print("wilson_95: n/a")
    else:
        print(f"share: {r.share:.4f}")
        print(f"wilson_95: {r.wilson[0]:.4f} to {r.wilson[1]:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
