"""First-token probabilities of Qwen3-0.6B and Qwen3-1.7B on the refund cases, under two orders of the outcomes
(`docs/policy_followup_plan.md`, task 1.2).

`policy_llm_run.py` found both models answering `full` almost every time. This script asks whether that is a habit of
the model or follows from how the prompt lists the outcomes. For each case and each prompt it makes one forward pass
(no generation) and stores the probability of the first token of `full`, `partial` and `deny` and the most likely
first token. The reply of a one-word prompt starts with that token, so the number says how sure the model is of its
first word before it has written anything.

    ~/ncm-study/.venv/bin/python policy_llm_firsttoken.py --n 5 --system qwen3-1.7b    # a small first run
    ~/ncm-study/.venv/bin/python policy_llm_firsttoken.py --resume                    # ids 0 to 149, both models

Results go to `data/results/26_policy_llm/policy_firsttoken_results.jsonl` (`--out`). Run it under the interpreter of
`~/ncm-study/.venv` (torch 2.2.2, transformers 4.55). The module imports only the standard library at the top, so
the tests run under the workshop interpreter with a fake model. It reuses the case reading and the hash precondition of
`policy_llm_run.py` and edits neither that file nor `policy_llm_results.jsonl`, which the hosted-model process
appends to. The default range is ids 0 to 149, the cases of the plan (the cases file holds 300).

The two prompts (made from `prompt.txt` in memory; nothing is saved, and the script stops if the lines are not found)
    original   `prompt.txt` as it is: the legend `Outcomes: full is a full refund, partial is half the fare, deny is
               no refund.` and the last line `Answer with one word: full, partial or deny.`
    reversed   the same text with the outcomes in the opposite order in both places: `Outcomes: deny is no refund,
               partial is half the fare, full is a full refund.` and `Answer with one word: deny, partial or full.`
               The five rules are not changed.
    One user turn, chat template with `enable_thinking=False`, so the next token is the first token of the reply.
    float32, one prompt per call, the softmax over the whole vocabulary at the last position.

The first token of an outcome
    The first token of the word as the reply starts it (lower case, no space before it): `full` is one token, as are
    `partial` and `deny` for the Qwen3 tokenizer (ids are in the model line of the log). The script stops if the three
    first tokens are not three different ids. A probe on Qwen3-1.7B (7 cases, both orders) put at most 0.0005 on the
    capitalised first tokens (`Full`, `Partial`), so they are not stored.

The precondition
    Before a model is loaded, `cases.jsonl` and `prompt.txt` must hash to the values in `cases.meta.json`, and the
    legend and last line of the prompt must be the ones above. With `--resume`, every row already in the output must
    have been made with the same filled prompt (compared by hash).

The output, one JSON object per line, two lines per (system, case): one for each order
    system, model, case_id   as in policy_llm_run.py
    order            original or reversed
    plain            the plain function's outcome for the case
    p_full, p_partial, p_deny   probability of the first token of that word, each in [0, 1]
    top_token        the most likely first token, decoded
    top_token_id     its id
    top_prob         its probability
    top_outcome      full, partial or deny when the top token is the first token of that word, else null
    seconds          wall seconds for the forward pass (model load excluded)
    prompt_sha256    first 16 hex digits of the SHA-256 of the filled prompt of that order

Failures
    A forward pass that raises, or gives a probability outside [0, 1], is logged as
    `SKIP <system> case <id> <order>: <error>` and left out. The exit code is 1 when a system had work to do and
    produced no row, or when the files are unusable (`error: ...`).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Callable, NamedTuple, Sequence, TextIO

from ncm_generate import NCM_PYTHON, UserError, emit, machine_state, median_seconds, one_line
from policy_llm_run import (CASE_DIR, DEFAULT_CASES, DEFAULT_META, DEFAULT_PROMPT, OUTCOMES, ROOT, facts_label,
                            fill_prompt, prompt_hash, read_cases, select_cases, _listed)
from qwen_generate import SYSTEMS, quiet_tokenizers
from score_faithfulness import download_failure, peak_rss_gb

DEFAULT_OUT = CASE_DIR / "policy_firsttoken_results.jsonl"
DEFAULT_END = 150    # ids 0 to 149: the cases of the plan
ORDERS = ("original", "reversed")
LEGEND_ORIGINAL = "Outcomes: full is a full refund, partial is half the fare, deny is no refund."
LEGEND_REVERSED = "Outcomes: deny is no refund, partial is half the fare, full is a full refund."
LAST_ORIGINAL = "Answer with one word: full, partial or deny."
LAST_REVERSED = "Answer with one word: deny, partial or full."


class FirstToken(NamedTuple):
    """What one forward pass says about the first token of the reply."""
    probs: dict[str, float]      # outcome word -> probability of the first token of that word
    top_id: int
    top_token: str               # decoded
    top_prob: float


class Scorer(NamedTuple):
    system: str
    model_id: str
    score: Callable[[str], FirstToken]     # filled prompt -> first-token probabilities
    token_ids: dict[str, int]              # outcome word -> id of its first token
    label: str                             # what was loaded, for the log


class Outcome(NamedTuple):
    records: list[dict]
    skipped: list[tuple[int, str, str]]    # (case id, order, error text)


# ---- pure helpers ----------------------------------------------------------------------------

def _replace_line(lines: list[str], old: str, new: str, what: str) -> None:
    """Replace the one line equal to `old` (ignoring its line ending) with `new`, keeping the line ending."""
    at = [i for i, line in enumerate(lines) if line.rstrip("\r\n") == old]
    if len(at) != 1:
        raise UserError(f"the prompt must hold the {what} line {old!r} exactly once, found {len(at)}; the reversed "
                        f"order is made by swapping the outcomes in that line")
    ending = lines[at[0]][len(old):]
    lines[at[0]] = new + ending


def reversed_template(prompt: str) -> str:
    """`prompt.txt` with the outcomes in the opposite order in the legend and in the last line. Raises UserError if the
    prompt does not hold those two lines, because then the change would not be the one the plan describes."""
    lines = prompt.splitlines(keepends=True)
    _replace_line(lines, LEGEND_ORIGINAL, LEGEND_REVERSED, "legend")
    if not lines or lines[-1].rstrip("\r\n") != LAST_ORIGINAL:
        raise UserError(f"the last line of the prompt must be {LAST_ORIGINAL!r} so the outcomes in it can be reversed")
    _replace_line(lines, LAST_ORIGINAL, LAST_REVERSED, "last")
    return "".join(lines)


def order_templates(prompt: str) -> dict[str, str]:
    return {"original": prompt, "reversed": reversed_template(prompt)}


def check_probs(probs: dict[str, float]) -> None:
    """Raises ValueError unless there is one finite probability in [0, 1] for each outcome."""
    if set(probs) != set(OUTCOMES):
        raise ValueError(f"probabilities for {sorted(probs)}, expected {sorted(OUTCOMES)}")
    for word, p in probs.items():
        if not (isinstance(p, float) and math.isfinite(p) and 0.0 <= p <= 1.0):
            raise ValueError(f"probability of {word!r} is {p!r}, not a number in [0, 1]")


def top_outcome(top_id: int, token_ids: dict[str, int]) -> str | None:
    """The outcome whose first token has id `top_id`, or None when the top token is something else."""
    for word, token_id in token_ids.items():
        if token_id == top_id:
            return word
    return None


def _sig(x: float) -> float:
    """Six significant digits, so a probability of 1e-9 is not rounded to 0."""
    return float(f"{x:.6g}")


def make_record(scorer: Scorer, row: dict, order: str, prompt: str, ft: FirstToken, seconds: float) -> dict:
    """The output row for one (system, case, order). Raises ValueError for a probability that is not in [0, 1]."""
    check_probs(ft.probs)
    if not (isinstance(ft.top_prob, float) and math.isfinite(ft.top_prob) and 0.0 <= ft.top_prob <= 1.0):
        raise ValueError(f"top probability is {ft.top_prob!r}, not a number in [0, 1]")
    return {
        "system": scorer.system,
        "model": scorer.model_id,
        "case_id": row["id"],
        "order": order,
        "plain": row["plain"],
        "p_full": _sig(ft.probs["full"]),
        "p_partial": _sig(ft.probs["partial"]),
        "p_deny": _sig(ft.probs["deny"]),
        "top_token": ft.top_token,
        "top_token_id": ft.top_id,
        "top_prob": _sig(ft.top_prob),
        "top_outcome": top_outcome(ft.top_id, scorer.token_ids),
        "seconds": round(seconds, 3),
        "prompt_sha256": prompt_hash(prompt),
    }


def read_done(path: Path) -> dict[tuple[str, int, str], str]:
    """(system, case id, order) -> prompt hash for rows already in an output file. A damaged line stops the run."""
    done: dict[tuple[str, int, str], str] = {}
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                system, case_id, order, digest = row["system"], int(row["case_id"]), row["order"], row["prompt_sha256"]
                if system not in SYSTEMS or order not in ORDERS or not isinstance(digest, str):
                    raise ValueError(system)
                done[(system, case_id, order)] = digest
            except (ValueError, KeyError, TypeError):
                raise UserError(f"{path} line {n} is not a first-token record of a known system and order; "
                                f"fix or remove it before --resume") from None
    return done


# ---- the loop --------------------------------------------------------------------------------

def _prob_text(rec: dict) -> str:
    return (f"full {rec['p_full']:.3f} partial {rec['p_partial']:.3f} deny {rec['p_deny']:.3f}, "
            f"top {rec['top_token']!r} {rec['top_prob']:.3f}")


def run_cases(scorer: Scorer, templates: dict[str, str], rows: Sequence[dict], sink: TextIO, log: TextIO,
              done: frozenset[tuple[int, str]] = frozenset(),
              clock: Callable[[], float] = time.perf_counter) -> Outcome:
    """One forward pass per case and order not in `done` (pairs of case id and order), writing a JSON line per pass and
    one log line per case as the case finishes."""
    records: list[dict] = []
    skipped: list[tuple[int, str, str]] = []
    total = len(rows)
    full_top = {order: [0, 0] for order in ORDERS}      # [cases where full is the top token, cases counted], plain != full
    for k, row in enumerate(rows, 1):
        case_id = row["id"]
        parts: list[str] = []
        spent = 0.0
        for order in ORDERS:
            if (case_id, order) in done:
                continue
            prompt = fill_prompt(templates[order], row["case_text"])
            t0 = clock()
            try:
                ft = scorer.score(prompt)
                rec = make_record(scorer, row, order, prompt, ft, clock() - t0)
            except Exception as e:  # noqa: BLE001 - any failure of one pass is logged and the run goes on
                reason = one_line(f"{type(e).__name__}: {e}")
                skipped.append((case_id, order, reason))
                emit(log, f"SKIP {scorer.system} case {case_id} {order}: {reason}")
                parts.append(f"{order}: SKIPPED")
                continue
            sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
            sink.flush()
            records.append(rec)
            spent += rec["seconds"]
            if row["plain"] != "full":
                full_top[order][1] += 1
                full_top[order][0] += rec["top_outcome"] == "full"
            parts.append(f"{order}: {_prob_text(rec)}")
        if not parts:
            continue
        counts = "; ".join(f"{order} {a}/{b}" for order, (a, b) in full_top.items())
        emit(log, f"[{k}/{total}] {scorer.system} case {case_id} ({facts_label(row)}), plain {row['plain']}: "
                  + " | ".join(parts) + f" | {spent:.1f} s | full is the top token on cases that are not full so far: {counts}")
    return Outcome(records, skipped)


def _mean(values: Sequence[float]) -> str:
    return f"{sum(values) / len(values):.4f}" if values else "n/a"


def report(system: str, records: Sequence[dict], skipped: Sequence[tuple[int, str, str]], log: TextIO) -> None:
    emit(log, f"{system}: rows written: {len(records)}")
    for order in ORDERS:
        recs = [r for r in records if r["order"] == order]
        other = [r for r in recs if r["plain"] != "full"]
        emit(log, f"{system}, {order}: {len(recs)} rows; mean p(full) on {len(other)} cases that are not full: "
                  f"{_mean([r['p_full'] for r in other])}; top token is full on "
                  f"{sum(r['top_outcome'] == 'full' for r in other)} of {len(other)} of them, "
                  f"on {sum(r['top_outcome'] == 'full' for r in recs)} of {len(recs)} cases; "
                  f"top token is not an outcome word on {sum(r['top_outcome'] is None for r in recs)}")
    med = median_seconds(list(records))
    emit(log, f"{system}: median seconds per forward pass: {'n/a' if med is None else f'{med:.2f}'}")
    where = f" (cases {_listed([i for i, _, _ in skipped])})" if skipped else ""
    emit(log, f"{system}: skipped: {len(skipped)}{where}")


# ---- the real models -------------------------------------------------------------------------

def load_for_firsttoken(args: argparse.Namespace, system: str) -> Scorer:
    """Load tokenizer and weights from the Hugging Face cache (or download them), on CPU in float32.

    The loading of `policy_llm_run.load_for_policy` with one forward pass in place of generation. The probabilities
    are the softmax over the whole vocabulary at the last position of the chat-formatted prompt, thinking off, which
    is the distribution the first generated token is drawn from."""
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
    token_ids = {word: tok.encode(word, add_special_tokens=False)[0] for word in OUTCOMES}
    if len(set(token_ids.values())) != len(OUTCOMES):
        raise UserError(f"the first tokens of {', '.join(OUTCOMES)} are not three different ids for {model_id}: {token_ids}")

    def score(prompt: str) -> FirstToken:
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        enc = tok(text, return_tensors="pt")
        with torch.no_grad():
            logits = net(**enc, use_cache=False, logits_to_keep=1).logits[0, -1]
        p = torch.softmax(logits.float(), dim=-1)
        top = int(p.argmax())
        return FirstToken({word: float(p[i]) for word, i in token_ids.items()}, top, tok.decode([top]), float(p[top]))

    n_params = sum(p.numel() for p in net.parameters())
    commit = getattr(net.config, "_commit_hash", None)
    ids = ", ".join(f"{word}={i}" for word, i in token_ids.items())
    label = (f"{model_id} (weights commit {commit}), {n_params:,} parameters, float32, one forward pass per prompt, "
             f"thinking off, first-token ids {ids}, torch {torch.__version__}, transformers {transformers.__version__}, "
             f"{torch.get_num_threads()} threads")
    return Scorer(system, model_id, score, token_ids, label)


# ---- command line ----------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="policy_llm_firsttoken.py",
        description="For each refund case and each of two outcome orders (original, reversed), make one forward pass of "
                    "Qwen3-0.6B and Qwen3-1.7B (thinking off) and write the probability of the first token of full, "
                    f"partial and deny, one JSON line per (system, case, order), to {DEFAULT_OUT.relative_to(ROOT)} "
                    "(or --out).")
    p.add_argument("--start", type=int, default=0, help="first case id; default 0")
    p.add_argument("--end", type=int, default=None, help=f"one past the last case id; default {DEFAULT_END} (ids 0 to 149)")
    p.add_argument("--n", type=int, default=None, help="number of cases from --start (instead of --end)")
    p.add_argument("--system", action="append", choices=sorted(SYSTEMS),
                   help="system to run; repeat for more than one; default both, smaller first")
    p.add_argument("--cases", default=str(DEFAULT_CASES), help="cases.jsonl from policy_llm_cases.py")
    p.add_argument("--prompt", default=str(DEFAULT_PROMPT), help="prompt.txt (the original order; the reversed one is made from it)")
    p.add_argument("--meta", default=str(DEFAULT_META), help="cases.meta.json holding the SHA-256 values of cases and prompt")
    p.add_argument("--out", default=str(DEFAULT_OUT), help=f"JSONL file to write; default {DEFAULT_OUT.relative_to(ROOT)}")
    p.add_argument("--resume", action="store_true", help="append to an existing --out and skip (system, case, order) triples in it")
    return p


def main(argv: list[str] | None = None, loader: Callable[[argparse.Namespace, str], Scorer] = load_for_firsttoken,
         log: TextIO | None = None) -> int:
    log = log or sys.stdout
    args = build_parser().parse_args(argv)
    out = Path(args.out)
    systems = [s for s in SYSTEMS if s in (args.system or SYSTEMS)]     # fixed order: smaller model first
    failed = False
    try:
        if args.end is not None and args.n is not None:
            raise UserError("give --end or --n, not both")
        template, all_rows = read_cases(Path(args.cases), Path(args.prompt), Path(args.meta))
        templates = order_templates(template)
        end = args.start + args.n if args.n is not None else (args.end if args.end is not None else min(DEFAULT_END, len(all_rows)))
        rows = select_cases(all_rows, args.start, end)
        emit(log, f"policy_llm_firsttoken: cases {rows[0]['id']}..{rows[-1]['id']} ({len(rows)} of {len(all_rows)}), "
                  f"orders {', '.join(ORDERS)}, systems {', '.join(systems)}")
        emit(log, f"cases and prompt checked against {Path(args.meta).name}; output: {out}")
        done: dict[tuple[str, int, str], str] = {}
        if out.exists():
            if not args.resume:
                raise UserError(f"{out} already exists; add --resume to continue it or choose another --out")
            done = read_done(out)
            wanted = {(row["id"], order): prompt_hash(fill_prompt(templates[order], row["case_text"]))
                      for row in all_rows for order in ORDERS}
            stale = sorted({cid for (_, cid, order), digest in done.items() if wanted.get((cid, order)) != digest})
            if stale:
                raise UserError(f"{out} has rows for case(s) {_listed(stale)} made with a different prompt than the one in "
                                f"{Path(args.prompt).name}; the prompt is not changed after results exist")
        todo = {s: [r for r in rows if any((s, r["id"], o) not in done for o in ORDERS)] for s in systems}
        if not any(todo.values()):
            emit(log, "nothing to do: every selected (system, case, order) triple is already in the output")
            return 0
        out.parent.mkdir(parents=True, exist_ok=True)
        for system in systems:
            emit(log, f"{system}: cases with a pass to do: {len(todo[system])} of {len(rows)}")
            if not todo[system]:
                continue
            emit(log, f"{system}: machine before the run: {machine_state()}")
            scorer = loader(args, system)
            emit(log, f"{system}: model: {scorer.label}")
            already = frozenset((cid, order) for (s, cid, order) in done if s == system)
            with out.open("a", encoding="utf-8") as sink:
                res = run_cases(scorer, templates, todo[system], sink, log, already)
            report(system, res.records, res.skipped, log)
            emit(log, f"{system}: peak memory so far: {peak_rss_gb():.2f} GB resident; machine: {machine_state()}")
            failed = failed or not res.records
            del scorer
            gc.collect()
    except UserError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
