"""Qwen3-0.6B and Qwen3-1.7B answer the refund cases after naming the rule, one JSON line per (system, case)
(`docs/policy_followup_plan.md`, task 1.1).

`policy_llm_run.py` asked for one word and both models answered `full` almost every time. This script asks the
same cases with the reason-first prompt, to see whether reading the rules before answering changes that.

    ~/ncm-study/.venv/bin/python policy_llm_reason.py --n 20 --system qwen3-1.7b    # task 2.1: ids 0 to 19
    ~/ncm-study/.venv/bin/python policy_llm_reason.py --system qwen3-1.7b --start 20 --end 150 --resume    # task 2.2, part 1
    ~/ncm-study/.venv/bin/python policy_llm_reason.py --system qwen3-0.6b --start 0 --end 150 --resume     # task 2.2, part 2
    Always pass --end 150: without it the range runs to the end of cases.jsonl (300 cases), twice the plan's 150.

Results go to `data/results/26_policy_llm/policy_reason_results.jsonl` (`--out`). Run it under the interpreter of
`~/ncm-study/.venv` (torch 2.2.2, transformers 4.55). The module imports only the standard library at the top, so
the tests run under the workshop interpreter with a fake model. It reuses the case reading, the hash precondition and
the `--resume` rules of `policy_llm_run.py` and does not edit that file or `policy_llm_results.jsonl`, which the
hosted-model process appends to.

The prompt (`reason_prompt.txt`, fixed before any run)
    The text of `prompt.txt` with its last line, `Answer with one word: full, partial or deny.`, replaced by
        First name the rule that applies and check its condition against the case. Then write the final line as: Answer: full, partial or deny.
    `reason_template` makes it from `prompt.txt`, and the script stops if `reason_prompt.txt` is not exactly that.
    One user turn, chat template with `enable_thinking=False`, greedy decoding, float32, one case per call, at most
    256 new tokens (the one-word run allowed 32). The two changes, a reasoning instruction and a longer budget,
    come together, so a difference from the one-word run cannot be assigned to one of them.

The precondition
    Before a model is loaded, `cases.jsonl` and `prompt.txt` must hash to the values in `cases.meta.json`, and
    `reason_prompt.txt` must be the derived text above. With `--resume`, every row already in the output must
    have been made with the same filled reason prompt (compared by hash). A changed prompt, or rows of the
    one-word run, are refused: the plan forbids choosing the prompt after seeing results.

How a reply is read (fixed in the plan before any output)
    `parse_answer_line`: the word after the last `Answer:` in the reply, lowercased, markdown asterisks ignored.
    If the reply has no `Answer:`, or the word after the last one is not full, partial or deny, `parsed` is null and
    the row is an error of kind "no outcome": it is kept and counted, never dropped. `first_word`, the reading of
    `policy_llm_run.parse_outcome` (the first outcome word anywhere in the reply), is stored beside it and is not
    used for the primary result, because the reasoning names outcomes (for example "full" inside a rule).
    Only the exact spelling `Answer:` counts, as the plan wrote it. The word must follow directly: `Answer: the
    refund is partial` has the word `the` after it, so it is "no outcome".

The output, one JSON object per line: the fields of `policy_llm_run.py` (system, model, case_id, reply, parsed,
plain, correct, new_tokens, hit_token_limit, seconds, prompt_sha256 of the filled reason prompt) plus `first_word`.

Other policies
    Task 2.3 uses `--cases`, `--prompt`, `--meta` and `--reason-prompt` for the 49-rule files (`long_cases.jsonl`,
    `long_prompt.txt`, `long_cases.meta.json`, and a `long_reason_prompt.txt` made with `reason_template`), and always
    `--out`, because the default `--out` is the five-rule file (a resume into it is refused: other prompt hash):

        D=data/results/26_policy_llm
        ~/ncm-study/.venv/bin/python policy_llm_reason.py --system qwen3-1.7b --end 40 \
            --cases $D/long_cases.jsonl --prompt $D/long_prompt.txt --meta $D/long_cases.meta.json \
            --reason-prompt $D/long_reason_prompt.txt --out $D/policy_reason_long_results.jsonl [--resume]

    The plan's stop rule (median above 150 s per case) was read after the first 5 cases (`--end 5`), as the first step of
    that command, and it applied: see `policy_reason_long_run.log`.

Failures
    A case that raises is logged as `SKIP <system> case <id>: <error>` and left out. The exit code is 1 when a
    system had cases to do and produced no row, or when the files are unusable (`error: ...`).
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path
from typing import Callable, Sequence, TextIO

from ncm_generate import NCM_PYTHON, UserError, emit, machine_state, median_seconds, one_line
from policy_llm_run import (CASE_DIR, DEFAULT_CASES, DEFAULT_META, DEFAULT_PROMPT, OUTCOMES, ROOT, Result, facts_label,
                            fill_prompt, parse_outcome, prompt_hash, read_cases, read_done, select_cases, _listed)
from qwen_generate import SYSTEMS, Generation, Model, clean_summary, quiet_tokenizers
from score_faithfulness import download_failure, peak_rss_gb

DEFAULT_REASON_PROMPT = CASE_DIR / "reason_prompt.txt"
DEFAULT_OUT = CASE_DIR / "policy_reason_results.jsonl"
MAX_NEW_TOKENS = 256
PREVIEW = 5          # wrong replies repeated in the closing report so they can be read without scrolling
LOG_REPLY = 300      # characters of the reply shown in a log line (the whole reply is in the output file)
ONE_WORD_LINE = "Answer with one word: full, partial or deny."
REASON_LINE = ("First name the rule that applies and check its condition against the case. "
               "Then write the final line as: Answer: full, partial or deny.")

_ANSWER_MARK = "Answer:"
_NEXT_WORD = re.compile(r"\s*(\w+)")


# ---- pure helpers ----------------------------------------------------------------------------

def parse_answer_line(reply: str) -> str | None:
    """The word after the last `Answer:` in the reply, lowercased, markdown asterisks ignored; None ("no outcome")
    if the reply has no `Answer:` or the word after the last one is not full, partial or deny."""
    text = reply.replace("*", "")
    at = text.rfind(_ANSWER_MARK)
    if at < 0:
        return None
    hit = _NEXT_WORD.match(text, at + len(_ANSWER_MARK))
    word = hit.group(1).lower() if hit else None
    return word if word in OUTCOMES else None


def reason_template(prompt: str) -> str:
    """`prompt.txt` with its last line replaced by the reason-first instruction. Raises UserError if the last line
    is not the one-word instruction, because then the replacement would not be the change the plan describes."""
    lines = prompt.splitlines(keepends=True)
    if not lines or lines[-1].rstrip("\r\n") != ONE_WORD_LINE:
        raise UserError(f"the last line of the prompt must be {ONE_WORD_LINE!r} so the reason-first line can replace it")
    return "".join(lines[:-1]) + REASON_LINE + "\n"


def read_reason_inputs(cases: Path, prompt: Path, meta: Path, reason_prompt: Path) -> tuple[str, str, list[dict]]:
    """(one-word template, reason-first template, all case rows), after `cases.jsonl` and `prompt.txt` are matched to
    the hashes in the meta file and `reason_prompt.txt` is matched to the text derived from `prompt.txt`.
    Raises UserError on any mismatch."""
    template, rows = read_cases(cases, prompt, meta)
    if not reason_prompt.is_file():
        raise UserError(f"reason prompt file not found: {reason_prompt} (make it with policy_llm_reason.reason_template, "
                        f"or set --reason-prompt)")
    expected = reason_template(template)
    if reason_prompt.read_bytes() != expected.encode("utf-8"):
        raise UserError(f"{reason_prompt.name} is not {prompt.name} with its last line replaced by the reason-first "
                        f"instruction (policy_llm_reason.REASON_LINE); the prompt is fixed before any run, so restore it")
    return template, expected, rows


# ---- the loop --------------------------------------------------------------------------------

def run_cases(model: Model, template: str, rows: Sequence[dict], sink: TextIO, log: TextIO,
              clock: Callable[[], float] = time.perf_counter) -> Result:
    """Ask the model each case in `rows` with the reason-first template, writing a JSON line and a log line as each
    one finishes. A reply without an outcome after its last `Answer:` is written with `parsed` null, not dropped."""
    records: list[dict] = []
    skipped: list[tuple[int, str]] = []
    total = len(rows)
    right = 0
    for row in rows:
        case_id = row["id"]
        prompt = fill_prompt(template, row["case_text"])
        t0 = clock()
        try:
            gen = model.generate(prompt)
            reply = clean_summary(gen.text)
            parsed = parse_answer_line(reply)
            first_word = parse_outcome(reply)
        except Exception as e:  # noqa: BLE001 - any failure of one case is logged and the run goes on
            reason = one_line(f"{type(e).__name__}: {e}")
            skipped.append((case_id, reason))
            emit(log, f"SKIP {model.system} case {case_id}: {reason}")
            continue
        rec = {
            "system": model.system,
            "model": model.model_id,
            "case_id": case_id,
            "reply": reply,
            "parsed": parsed,
            "plain": row["plain"],
            "correct": parsed == row["plain"],
            "new_tokens": gen.new_tokens,
            "hit_token_limit": gen.hit_limit,
            "seconds": round(clock() - t0, 3),
            "prompt_sha256": prompt_hash(prompt),
            "first_word": first_word,
        }
        sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
        sink.flush()
        records.append(rec)
        right += rec["correct"]
        no_outcome = sum(r["parsed"] is None for r in records)
        verdict = "right" if rec["correct"] else ("WRONG (no outcome)" if parsed is None else "WRONG")
        cut = "+" if rec["hit_token_limit"] else ""
        emit(log, f"[{len(records) + len(skipped)}/{total}] {model.system} case {case_id} ({facts_label(row)}): "
                  f"reply {one_line(reply, LOG_REPLY) or '(empty)'!r} -> answer {parsed or 'none'}, plain {row['plain']}, "
                  f"{verdict}; {rec['new_tokens']}{cut} tokens {rec['seconds']:.1f} s; {right}/{len(records)} right so far; "
                  f"no outcome {no_outcome}")
    return Result(records, skipped)


def report(system: str, records: Sequence[dict], skipped: Sequence[tuple[int, str]], log: TextIO) -> None:
    med = median_seconds(records)
    right = sum(r["correct"] for r in records)
    emit(log, f"{system}: rows written: {len(records)}")
    emit(log, f"{system}: right: {right} of {len(records)}" + (f" ({100 * right / len(records):.1f}%)" if records else ""))
    emit(log, f"{system}: no outcome: {sum(r['parsed'] is None for r in records)} (no Answer line, or no outcome word after the last one)")
    emit(log, f"{system}: first word differs from the Answer line: {sum(r['parsed'] != r['first_word'] for r in records)}")
    emit(log, f"{system}: cut at {MAX_NEW_TOKENS} tokens: {sum(r['hit_token_limit'] for r in records)}")
    emit(log, f"{system}: median seconds per case: {'n/a' if med is None else f'{med:.2f}'}")
    wrong = [r for r in records if not r["correct"]]
    if wrong:
        emit(log, f"{system}: first {min(PREVIEW, len(wrong))} wrong replies:")
        for r in wrong[:PREVIEW]:
            emit(log, f"  case {r['case_id']}: {one_line(r['reply'], LOG_REPLY) or '(empty)'!r} -> {r['parsed'] or 'no outcome'}, plain {r['plain']}")
    where = f" (cases {_listed([i for i, _ in skipped])})" if skipped else ""
    emit(log, f"{system}: skipped: {len(skipped)}{where}")


# ---- the real models -------------------------------------------------------------------------

def load_for_reason(args: argparse.Namespace, system: str) -> Model:
    """Load tokenizer and weights from the Hugging Face cache (or download them), on CPU in float32.

    The loading and decoding of `policy_llm_run.load_for_policy` with a limit of 256 new tokens. It is repeated here
    and not imported because that function reads its limit from its own module constant (32), and the one-word run
    is finished and its file is not edited for this study."""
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

    def generate(prompt: str) -> Generation:
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        enc = tok(text, return_tensors="pt")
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
    p = argparse.ArgumentParser(
        prog="policy_llm_reason.py",
        description="Ask Qwen3-0.6B and Qwen3-1.7B (thinking off, greedy, at most 256 new tokens) each refund case with the "
                    "reason-first prompt and write one JSON line per (system, case) to "
                    f"{DEFAULT_OUT.relative_to(ROOT)} (or --out).")
    p.add_argument("--start", type=int, default=0, help="first case id; default 0")
    p.add_argument("--end", type=int, default=None, help="one past the last case id")
    p.add_argument("--n", type=int, default=None, help="number of cases from --start (instead of --end)")
    p.add_argument("--system", action="append", choices=sorted(SYSTEMS),
                   help="system to run; repeat for more than one; default both, smaller first")
    p.add_argument("--cases", default=str(DEFAULT_CASES), help="cases.jsonl from policy_llm_cases.py")
    p.add_argument("--prompt", default=str(DEFAULT_PROMPT), help="prompt.txt (the one-word prompt the reason prompt is derived from)")
    p.add_argument("--meta", default=str(DEFAULT_META), help="cases.meta.json holding the SHA-256 values of cases and prompt")
    p.add_argument("--reason-prompt", default=str(DEFAULT_REASON_PROMPT),
                   help="reason_prompt.txt: --prompt with its last line replaced by the reason-first instruction")
    p.add_argument("--out", default=str(DEFAULT_OUT), help=f"JSONL file to write; default {DEFAULT_OUT.relative_to(ROOT)}")
    p.add_argument("--resume", action="store_true", help="append to an existing --out and skip (system, case) pairs in it")
    return p


def main(argv: list[str] | None = None, loader: Callable[[argparse.Namespace, str], Model] = load_for_reason,
         log: TextIO | None = None) -> int:
    log = log or sys.stdout
    args = build_parser().parse_args(argv)
    out = Path(args.out)
    systems = [s for s in SYSTEMS if s in (args.system or SYSTEMS)]     # fixed order: smaller model first
    failed = False
    try:
        if args.end is not None and args.n is not None:
            raise UserError("give --end or --n, not both")
        _, template, all_rows = read_reason_inputs(Path(args.cases), Path(args.prompt), Path(args.meta), Path(args.reason_prompt))
        rows = select_cases(all_rows, args.start, args.end if args.n is None else args.start + args.n)
        emit(log, f"policy_llm_reason: cases {rows[0]['id']}..{rows[-1]['id']} ({len(rows)} of {len(all_rows)}), "
                  f"systems {', '.join(systems)}")
        emit(log, f"cases, prompt and reason prompt checked against {Path(args.meta).name}; output: {out}")
        done: dict[tuple[str, int], str] = {}
        if out.exists():
            if not args.resume:
                raise UserError(f"{out} already exists; add --resume to continue it or choose another --out")
            done = read_done(out)
            wanted = {row["id"]: prompt_hash(fill_prompt(template, row["case_text"])) for row in all_rows}
            stale = sorted(cid for (_, cid), digest in done.items() if wanted.get(cid) != digest)
            if stale:
                raise UserError(f"{out} has rows for case(s) {_listed(stale)} made with a different prompt than the one in "
                                f"{Path(args.reason_prompt).name}; the prompt is not changed after results exist")
        todo = {s: [r for r in rows if (s, r["id"]) not in done] for s in systems}
        if not any(todo.values()):
            emit(log, "nothing to do: every selected (system, case) pair is already in the output")
            return 0
        out.parent.mkdir(parents=True, exist_ok=True)
        for system in systems:
            emit(log, f"{system}: already done: {len(rows) - len(todo[system])}; to do: {len(todo[system])}")
            if not todo[system]:
                continue
            emit(log, f"{system}: machine before the run: {machine_state()}")
            model = loader(args, system)
            emit(log, f"{system}: model: {model.label}")
            with out.open("a", encoding="utf-8") as sink:
                res = run_cases(model, template, todo[system], sink, log)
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
