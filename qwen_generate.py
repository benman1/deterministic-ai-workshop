"""Summaries from Qwen3-0.6B and Qwen3-1.7B of the articles NCM read, one JSON line per (system, document).

The study compares next-concept modeling (NCM) with two small autoregressive models on the same input.
`ncm_generate.py` saved the article text NCM was given (the first 512 GPT-2 tokens of each XSum test
document, decoded). This script reads that text, never the dataset, so every system sees the same words.

    ~/ncm-study/.venv/bin/python qwen_generate.py --n 20
    ~/ncm-study/.venv/bin/python qwen_generate.py --start 20 --end 100 --system qwen3-1.7b --resume

It must run under the interpreter of `~/ncm-study/.venv` (torch 2.2.2, transformers 4.55). The module
imports only the standard library at the top, so the tests run under the workshop interpreter with a
fake model.

The precondition
    Before anything is loaded the script runs the check of `python score_faithfulness.py decide --check`
    (task 2.3): the validation file must say the scorer is usable and the notes file must hold the
    decision line. If either fails the script stops. There is no flag to skip it.

The prompt and the decoding
    One user turn: the article, a blank line, then "Summarize the article in one sentence." The chat
    template is applied with `enable_thinking=False`, which ends the prompt with an empty think block, so
    the model answers at once. Decoding is greedy (`do_sample=False`; the model card's temperature,
    top-p and top-k are cleared) and stops after 48 new tokens. Weights are float32, one document per
    call, so a repeat run on the same machine gives the same text and `seconds` is per summary. The
    prompt was not tuned.

The output, one JSON object per line
    system          qwen3-0.6b or qwen3-1.7b
    model           the Hugging Face id
    index           position of the document in the XSum test split (the `index` of ncm_summaries.jsonl)
    summary         the answer with surrounding white space removed (may be empty; kept, not skipped)
    summary_tokens  Qwen tokens in the answer, not counting the end-of-turn token
    hit_token_limit true when the model had not stopped after 48 new tokens, so the sentence may be cut
    seconds         wall seconds to tokenize, generate and decode this document (model load excluded)
    article_sha256  first 16 hex digits of the SHA-256 of the article text, to show that all systems read
                    the same input

Failures
    A document that raises, or whose article text is empty, is logged as `SKIP <system> doc <index>:
    <error>` and left out. The skip count and the indices are printed per system. The exit code is 1
    when a system had documents to do and produced no summary.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Callable, NamedTuple, Sequence, TextIO

from ncm_generate import NCM_PYTHON, UserError, emit, machine_state, median_seconds, one_line
from score_faithfulness import DEFAULT_NOTES, RESULTS, download_failure, peak_rss_gb, require_usable_scorer

ROOT = Path(__file__).resolve().parent
DEFAULT_ARTICLES = RESULTS / "ncm_summaries.jsonl"
DEFAULT_OUT = RESULTS / "qwen_summaries.jsonl"
DEFAULT_VALIDATION = RESULTS / "scorer_validation.json"
SYSTEMS = {"qwen3-0.6b": "Qwen/Qwen3-0.6B", "qwen3-1.7b": "Qwen/Qwen3-1.7B"}
PROMPT = "Summarize the article in one sentence."
MAX_NEW_TOKENS = 48
PREVIEW = 5          # summaries repeated in the closing report so they can be read without scrolling
LISTED = 10          # document indices named in an error before the list is cut

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


class Generation(NamedTuple):
    text: str                  # decoded answer, special tokens removed
    new_tokens: int            # tokens in the answer, not counting the end-of-turn token
    hit_limit: bool            # the model had not stopped when the new-token limit ended it


class Model(NamedTuple):
    system: str
    model_id: str
    generate: Callable[[str], Generation]       # article text -> answer
    label: str                                  # what was loaded, for the log


class Result(NamedTuple):
    records: list[dict]
    skipped: list[tuple[int, str]]              # (document index, error text)


# ---- pure helpers ----------------------------------------------------------------------------

def build_user_message(article: str) -> str:
    return f"{article}\n\n{PROMPT}"


def clean_summary(text: str) -> str:
    """Remove a think block, if one got through, and the white space around the answer. An unfinished think
    block (the limit ended the run inside it) leaves nothing: reasoning is not a summary."""
    text = _THINK_BLOCK.sub("", text)
    if "<think>" in text:
        text = text.split("<think>", 1)[0]
    return text.strip()


def article_hash(article: str) -> str:
    return hashlib.sha256(article.encode("utf-8")).hexdigest()[:16]


def _missing_text(missing: Sequence[int]) -> str:
    shown = ", ".join(str(i) for i in missing[:LISTED])
    return shown + (f" and {len(missing) - LISTED} more" if len(missing) > LISTED else "")


def read_articles(path: Path, start: int, end: int | None) -> list[dict]:
    """Rows of the NCM file for documents `start..end-1` (to the last row when `end` is None), in index order.
    Raises UserError if the file or a record is unusable, or the file lacks a document of the range:
    a system must never be run on text NCM did not read."""
    if not path.is_file():
        raise UserError(f"articles file not found: {path} (run ncm_generate.py first, or set --articles)")
    by_index: dict[int, dict] = {}
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                index, article = row["index"], row["article"]
                if isinstance(index, bool) or not isinstance(index, int) or not isinstance(article, str):
                    raise TypeError
            except (ValueError, KeyError, TypeError):
                raise UserError(f"{path} line {n} is not a record with an integer index and an article text") from None
            if index in by_index:
                raise UserError(f"{path} line {n}: document {index} appears twice")
            by_index[index] = {"index": index, "article": article}
    if start < 0:
        raise UserError(f"--start must be 0 or more, got {start}")
    stop = end if end is not None else (max(by_index) + 1 if by_index else 0)
    if stop <= start:
        raise UserError(f"the range {start}..{stop} is empty")
    missing = [i for i in range(start, stop) if i not in by_index]
    if missing:
        raise UserError(f"{path} has no article for document(s) {_missing_text(missing)}; run ncm_generate.py on "
                        f"them first, because every system must read the text NCM read")
    return [by_index[i] for i in range(start, stop)]


def read_done(path: Path) -> set[tuple[str, int]]:
    """(system, index) pairs already in an output file. A damaged line stops the run: appending would hide it."""
    done: set[tuple[str, int]] = set()
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                system, index = row["system"], int(row["index"])
                if system not in SYSTEMS:
                    raise ValueError(system)
                done.add((system, index))
            except (ValueError, KeyError, TypeError):
                raise UserError(f"{path} line {n} is not a summary record of a known system; "
                                f"fix or remove it before --resume") from None
    return done


# ---- the loop --------------------------------------------------------------------------------

def generate_documents(model: Model, rows: Sequence[dict], sink: TextIO, log: TextIO,
                       clock: Callable[[], float] = time.perf_counter) -> Result:
    """Summarize the articles in `rows`, writing a JSON line and a log line as each one finishes."""
    records: list[dict] = []
    skipped: list[tuple[int, str]] = []
    total = len(rows)
    for row in rows:
        index, article = row["index"], row["article"]
        t0 = clock()
        try:
            if not article.strip():
                raise ValueError("the article text is empty")
            gen = model.generate(article)
        except Exception as e:  # noqa: BLE001 - any failure of one document is logged and the run goes on
            reason = one_line(f"{type(e).__name__}: {e}")
            skipped.append((index, reason))
            emit(log, f"SKIP {model.system} doc {index}: {reason}")
            continue
        rec = {
            "system": model.system,
            "model": model.model_id,
            "index": index,
            "summary": clean_summary(gen.text),
            "summary_tokens": gen.new_tokens,
            "hit_token_limit": gen.hit_limit,
            "seconds": round(clock() - t0, 3),
            "article_sha256": article_hash(article),
        }
        sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
        sink.flush()
        records.append(rec)
        cut = "+" if rec["hit_token_limit"] else ""
        emit(log, f"[{len(records) + len(skipped)}/{total}] {model.system} doc {index} {rec['summary_tokens']}{cut} "
                  f"tokens {rec['seconds']:.1f} s: {one_line(rec['summary']) or '(empty)'}")
    return Result(records, skipped)


def report(system: str, records: Sequence[dict], skipped: Sequence[tuple[int, str]], log: TextIO) -> None:
    med = median_seconds(records)
    emit(log, f"{system}: summaries written: {len(records)}")
    emit(log, f"{system}: median seconds per summary: {'n/a' if med is None else f'{med:.2f}'}")
    emit(log, f"{system}: cut at {MAX_NEW_TOKENS} tokens: {sum(1 for r in records if r['hit_token_limit'])}")
    if records:
        emit(log, f"{system}: first {min(PREVIEW, len(records))} summaries:")
        for r in records[:PREVIEW]:
            emit(log, f"  doc {r['index']}: {one_line(r['summary']) or '(empty)'}")
    where = f" (docs {', '.join(str(i) for i, _ in skipped)})" if skipped else ""
    emit(log, f"{system}: skipped: {len(skipped)}{where}")


# ---- the real models -------------------------------------------------------------------------

def quiet_tokenizers() -> None:
    """The log step that reads swap use runs `sysctl` after the tokenizer has been used, and the tokenizers
    library then warns about the fork on stderr. Turn its parallelism off, unless the person already chose."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def load_qwen(args: argparse.Namespace, system: str) -> Model:
    """Load tokenizer and weights from the Hugging Face cache (or download them), on CPU in float32."""
    model_id = SYSTEMS[system]
    quiet_tokenizers()
    try:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:
        raise UserError(f"cannot import {e.name}; run this script with {NCM_PYTHON}") from None
    try:
        tok = AutoTokenizer.from_pretrained(model_id)
        net = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32).eval()
    except Exception as e:  # noqa: BLE001 - whatever the library raised, the person is told the id and the status only
        raise UserError(download_failure(model_id, e)) from None
    eos = net.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos if eos is not None else tok.eos_token_id])

    def generate(article: str) -> Generation:
        prompt = tok.apply_chat_template([{"role": "user", "content": build_user_message(article)}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
        enc = tok(prompt, return_tensors="pt")
        with torch.no_grad():
            out = net.generate(**enc, do_sample=False, temperature=None, top_p=None, top_k=None,
                               max_new_tokens=MAX_NEW_TOKENS, pad_token_id=tok.pad_token_id)
        new = out[0, enc["input_ids"].shape[1]:].tolist()
        stopped = bool(new) and new[-1] in eos_ids
        body = new[:-1] if stopped else new
        return Generation(tok.decode(body, skip_special_tokens=True), len(body), not stopped and len(new) >= MAX_NEW_TOKENS)

    n_params = sum(p.numel() for p in net.parameters())
    commit = getattr(net.config, "_commit_hash", None)
    label = (f"{model_id} (weights commit {commit}), {n_params:,} parameters, float32, greedy, max {MAX_NEW_TOKENS} new "
             f"tokens, thinking off, torch {torch.__version__}, transformers {transformers.__version__}, "
             f"{torch.get_num_threads()} threads")
    return Model(system, model_id, generate, label)


# ---- command line ----------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="qwen_generate.py", description="Summarize the articles NCM read with Qwen3-0.6B "
                                "and Qwen3-1.7B (thinking off, greedy, at most 48 new tokens) and write one JSON line "
                                "per (system, document).")
    p.add_argument("--start", type=int, default=0, help="first document index; default 0")
    p.add_argument("--end", type=int, default=None, help="one past the last document index")
    p.add_argument("--n", type=int, default=None, help="number of documents from --start (instead of --end)")
    p.add_argument("--system", action="append", choices=sorted(SYSTEMS),
                   help="system to run; repeat for more than one; default both, smaller first")
    p.add_argument("--articles", default=str(DEFAULT_ARTICLES), help="ncm_generate.py output to read the article text from")
    p.add_argument("--out", default=str(DEFAULT_OUT), help=f"JSONL file to write; default {DEFAULT_OUT.relative_to(ROOT)}")
    p.add_argument("--resume", action="store_true", help="append to an existing --out and skip (system, index) pairs in it")
    p.add_argument("--validation", default=str(DEFAULT_VALIDATION), help="scorer_validation.json for the precondition")
    p.add_argument("--notes", default=str(DEFAULT_NOTES), help="notes file that must hold the scorer decision line")
    return p


def main(argv: list[str] | None = None, loader: Callable[[argparse.Namespace, str], Model] = load_qwen,
         log: TextIO | None = None, precondition: Callable[[Path, Path], str] = require_usable_scorer) -> int:
    log = log or sys.stdout
    args = build_parser().parse_args(argv)
    out = Path(args.out)
    systems = [s for s in SYSTEMS if s in (args.system or SYSTEMS)]     # fixed order: smaller model first
    failed = False
    try:
        if args.end is not None and args.n is not None:
            raise UserError("give --end or --n, not both")
        emit(log, precondition(Path(args.validation), Path(args.notes)))
        done: set[tuple[str, int]] = set()
        if out.exists():
            if not args.resume:
                raise UserError(f"{out} already exists; add --resume to continue it or choose another --out")
            done = read_done(out)
        rows = read_articles(Path(args.articles), args.start, args.end if args.n is None else args.start + args.n)
        first, last = rows[0]["index"], rows[-1]["index"]
        emit(log, f"qwen_generate: documents {first}..{last} ({len(rows)}), systems {', '.join(systems)}")
        emit(log, f"articles: {args.articles}; output: {out}")
        todo = {s: [r for r in rows if (s, r["index"]) not in done] for s in systems}
        if not any(todo.values()):
            emit(log, "nothing to do: every selected (system, document) pair is already in the output")
            return 0
        out.parent.mkdir(parents=True, exist_ok=True)
        for system in systems:
            emit(log, f"{system}: already done: {len(rows) - len(todo[system])}; to do: {len(todo[system])}")
            if not todo[system]:
                continue
            model = loader(args, system)
            emit(log, f"{system}: model: {model.label}")
            emit(log, f"{system}: machine: {machine_state()}")
            with out.open("a", encoding="utf-8") as sink:
                res = generate_documents(model, todo[system], sink, log)
            report(system, res.records, res.skipped, log)
            emit(log, f"{system}: peak memory so far: {peak_rss_gb():.2f} GB resident; machine: {machine_state()}")
            failed = failed or not res.records
            del model
            gc.collect()
    except UserError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
