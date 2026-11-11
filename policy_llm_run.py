"""Qwen3-0.6B and Qwen3-1.7B answer the 300 refund cases, one JSON line per (system, case)
(`docs/policy_llm_plan.md`, tasks 2.1 and 3.1).

`policy_llm_cases.py` fixed the cases and the prompt before any model ran. This script reads those
files, never the notebook, so every system sees the same words and the plain function's outcome
travels with each case.

    ~/ncm-study/.venv/bin/python policy_llm_run.py --n 20
    ~/ncm-study/.venv/bin/python policy_llm_run.py --start 20 --end 150 --resume   # task 3.1: ids 20 to 149

It must run under the interpreter of `~/ncm-study/.venv` (torch 2.2.2, transformers 4.55), the one
`qwen_generate.py` uses. The module imports only the standard library at the top, so the tests run under
the workshop interpreter with a fake model.

The precondition
    Before a model is loaded, `cases.jsonl` and `prompt.txt` must hash to the SHA-256 values that
    `cases.meta.json` recorded when they were built. Edit either file and the script stops. With
    `--resume`, every row already in the output must have been produced by the same filled prompt
    (compared by hash); a prompt that changed after results existed is refused, because the plan forbids
    choosing the prompt after seeing results.

The model call
    One user turn: `prompt.txt` with `{case}` replaced by the case sentence. Chat template applied with
    `enable_thinking=False`, greedy decoding (temperature, top-p and top-k cleared), float32, one case per
    call, stopping after 32 new tokens. A correct reply is one word, so 32 leaves room for a sentence
    that still names the outcome; the number of replies cut at 32 is reported.

How a reply is read (fixed in the plan before any output)
    The first of the words full, partial or deny in the reply, lowercased and matched as whole words, is
    the model's outcome. A reply with none of them has `parsed` null and is an error of kind "no
    outcome". `parse_outcome` is pure, and the reply is stored, so a change to the reading can be
    applied to the stored replies without running a model again.

The output, one JSON object per line
    system           qwen3-0.6b or qwen3-1.7b
    model            the Hugging Face id
    case_id          the `id` of the case in cases.jsonl
    reply            the answer with a think block (if one got through) and the surrounding white space removed
    parsed           full, partial, deny, or null when the reply has none of the three words
    plain            the plain function's outcome for the case
    correct          true when parsed equals plain
    new_tokens       Qwen tokens in the reply, not counting the end-of-turn token
    hit_token_limit  true when the model had not stopped after 32 new tokens
    seconds          wall seconds to tokenize, generate, decode and parse this case (model load excluded)
    prompt_sha256    first 16 hex digits of the SHA-256 of the filled prompt, to show that all systems
                     read the same input and that a resumed run uses the same prompt

Other policies
    Task 3.3 runs the 49-rule policy through this script with `--system qwen3-1.7b --cases .../long_cases.jsonl --prompt
    .../long_prompt.txt --meta .../long_cases.meta.json --out .../long_policy_results.jsonl` (files from `policy_llm_long.py`).
    A case needs `id`, `plain` and `case_text`; the other fields are for the person reading the cases file. The log line
    names the facts as "days 20, standard, customer" for the five-rule cases and prints the case sentence otherwise.

The output file is shared
    `policy_llm_hosted.py` (task 3.2) appends rows of hosted models to the same file. They carry `"provider": "openrouter"`
    and the model id as `system`; `read_done` accepts them and this script never asks for them. Qwen rows are the rows
    without a `provider` field.

Failures
    A case that raises is logged as `SKIP <system> case <id>: <error>` and left out. The exit code is 1
    when a system had cases to do and produced no row, or when the files are unusable (`error: ...`).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Callable, NamedTuple, Sequence, TextIO

from ncm_generate import NCM_PYTHON, UserError, emit, machine_state, median_seconds, one_line
from qwen_generate import SYSTEMS, Generation, Model, clean_summary, quiet_tokenizers
from score_faithfulness import download_failure, peak_rss_gb

ROOT = Path(__file__).resolve().parent
CASE_DIR = ROOT / "data" / "results" / "26_policy_llm"
DEFAULT_CASES = CASE_DIR / "cases.jsonl"
DEFAULT_PROMPT = CASE_DIR / "prompt.txt"
DEFAULT_META = CASE_DIR / "cases.meta.json"
DEFAULT_OUT = CASE_DIR / "policy_llm_results.jsonl"
OUTCOMES = ("full", "partial", "deny")
MAX_NEW_TOKENS = 32
PREVIEW = 5          # wrong replies repeated in the closing report so they can be read without scrolling
LISTED = 10          # case ids named in an error before the list is cut

_OUTCOME_WORD = re.compile(r"\b(full|partial|deny)\b")


class Result(NamedTuple):
    records: list[dict]
    skipped: list[tuple[int, str]]              # (case id, error text)


# ---- pure helpers ----------------------------------------------------------------------------

def parse_outcome(reply: str) -> str | None:
    """The first of the whole words full, partial or deny in the reply, lowercased; None if there is none."""
    hit = _OUTCOME_WORD.search(reply.lower())
    return hit.group(1) if hit else None


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def prompt_hash(prompt: str) -> str:
    return sha256_hex(prompt.encode("utf-8"))[:16]


def fill_prompt(template: str, case_text: str) -> str:
    """The same replacement `policy_llm_cases.fill_prompt` makes; repeated here so this module needs no z3."""
    return template.replace("{case}", case_text)


def facts_label(row: dict) -> str:
    """The facts of a case for the log line: days, fare type and who cancelled for the five-rule cases of
    `policy_llm_cases.py`, the case sentence for cases of another policy (task 3.3 has no `airline` fact)."""
    if all(k in row for k in ("days", "flex", "airline")):
        return f"days {row['days']}, {'flex' if row['flex'] else 'standard'}, {'airline' if row['airline'] else 'customer'}"
    return row["case_text"]


def _listed(ids: Sequence[int]) -> str:
    shown = ", ".join(str(i) for i in ids[:LISTED])
    return shown + (f" and {len(ids) - LISTED} more" if len(ids) > LISTED else "")


def read_cases(cases: Path, prompt: Path, meta: Path) -> tuple[str, list[dict]]:
    """The prompt template and all case rows, after the files are matched to the hashes in the meta file.
    Raises UserError if a file is missing or changed, or a row is not a usable case."""
    for path, what in ((cases, "cases file"), (prompt, "prompt file"), (meta, "meta file")):
        if not path.is_file():
            raise UserError(f"{what} not found: {path} (run policy_llm_cases.py first, or set the path)")
    try:
        recorded = json.loads(meta.read_text(encoding="utf-8"))
        want = {"cases": recorded["cases_sha256"], "prompt": recorded["prompt_sha256"]}
    except (ValueError, KeyError, TypeError):
        raise UserError(f"{meta} is not a cases.meta.json with cases_sha256 and prompt_sha256") from None
    cases_bytes, prompt_bytes = cases.read_bytes(), prompt.read_bytes()
    for what, data, path in (("cases", cases_bytes, cases), ("prompt", prompt_bytes, prompt)):
        if sha256_hex(data) != want[what]:
            raise UserError(f"{path.name} differs from the file {meta.name} describes (SHA-256 mismatch); the cases and "
                            f"the prompt are fixed before any run, so run the script that built them to see why: "
                            f"policy_llm_cases.py --check (five rules) or policy_llm_long.py --check (49 rules)")
    template = prompt_bytes.decode("utf-8")
    if template.count("{case}") != 1:
        raise UserError(f"{prompt.name} must hold the placeholder {{case}} exactly once, found {template.count('{case}')}")
    rows: list[dict] = []
    for n, line in enumerate(cases_bytes.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            ok = (isinstance(row["id"], int) and not isinstance(row["id"], bool) and row["id"] == len(rows)
                  and row["plain"] in OUTCOMES and isinstance(row["case_text"], str) and row["case_text"].strip())
        except (ValueError, KeyError, TypeError):
            ok = False
        if not ok:
            raise UserError(f"{cases} line {n} is not a case with id {len(rows)}, a plain outcome and a case sentence")
        rows.append(row)
    if not rows:
        raise UserError(f"{cases} holds no cases")
    return template, rows


def select_cases(rows: Sequence[dict], start: int, end: int | None) -> list[dict]:
    """Cases `start..end-1` (to the last case when `end` is None)."""
    if start < 0:
        raise UserError(f"--start must be 0 or more, got {start}")
    stop = len(rows) if end is None else end
    if stop > len(rows):
        raise UserError(f"the cases file has {len(rows)} cases, so --end/--n cannot reach {stop}")
    if stop <= start:
        raise UserError(f"the range {start}..{stop} is empty")
    return list(rows[start:stop])


def read_done(path: Path) -> dict[tuple[str, int], str]:
    """(system, case id) -> prompt hash for rows already in an output file. A damaged line stops the run."""
    done: dict[tuple[str, int], str] = {}
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                system, case_id, digest = row["system"], int(row["case_id"]), row["prompt_sha256"]
                hosted = row.get("provider") == "openrouter"   # task 3.2 rows (policy_llm_hosted.py), made with the same prompt
                if (system not in SYSTEMS and not (hosted and isinstance(system, str))) or not isinstance(digest, str):
                    raise ValueError(system)
                done[(system, case_id)] = digest
            except (ValueError, KeyError, TypeError):
                raise UserError(f"{path} line {n} is not a result record of a known system; "
                                f"fix or remove it before --resume") from None
    return done


# ---- the loop --------------------------------------------------------------------------------

def run_cases(model: Model, template: str, rows: Sequence[dict], sink: TextIO, log: TextIO,
              clock: Callable[[], float] = time.perf_counter) -> Result:
    """Ask the model each case in `rows`, writing a JSON line and a log line as each one finishes."""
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
            parsed = parse_outcome(reply)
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
        }
        sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
        sink.flush()
        records.append(rec)
        right += rec["correct"]
        verdict = "right" if rec["correct"] else ("WRONG (no outcome)" if parsed is None else "WRONG")
        cut = "+" if rec["hit_token_limit"] else ""
        facts = facts_label(row)
        emit(log, f"[{len(records) + len(skipped)}/{total}] {model.system} case {case_id} ({facts}): "
                  f"reply {one_line(reply) or '(empty)'!r} -> {parsed or 'no outcome'}, plain {row['plain']}, {verdict}; "
                  f"{rec['new_tokens']}{cut} tokens {rec['seconds']:.1f} s; {right}/{len(records)} right so far")
    return Result(records, skipped)


def report(system: str, records: Sequence[dict], skipped: Sequence[tuple[int, str]], log: TextIO) -> None:
    med = median_seconds(records)
    right = sum(r["correct"] for r in records)
    emit(log, f"{system}: rows written: {len(records)}")
    emit(log, f"{system}: right: {right} of {len(records)}" + (f" ({100 * right / len(records):.1f}%)" if records else ""))
    emit(log, f"{system}: no outcome in the reply: {sum(r['parsed'] is None for r in records)}")
    emit(log, f"{system}: cut at {MAX_NEW_TOKENS} tokens: {sum(r['hit_token_limit'] for r in records)}")
    emit(log, f"{system}: median seconds per case: {'n/a' if med is None else f'{med:.2f}'}")
    wrong = [r for r in records if not r["correct"]]
    if wrong:
        emit(log, f"{system}: first {min(PREVIEW, len(wrong))} wrong replies:")
        for r in wrong[:PREVIEW]:
            emit(log, f"  case {r['case_id']}: {one_line(r['reply']) or '(empty)'!r} -> {r['parsed'] or 'no outcome'}, plain {r['plain']}")
    where = f" (cases {_listed([i for i, _ in skipped])})" if skipped else ""
    emit(log, f"{system}: skipped: {len(skipped)}{where}")


# ---- the real models -------------------------------------------------------------------------

def load_for_policy(args: argparse.Namespace, system: str) -> Model:
    """Load tokenizer and weights from the Hugging Face cache (or download them), on CPU in float32.

    The same loading and decoding as `qwen_generate.load_qwen`, with the filled prompt as the whole user turn
    and 32 new tokens. It is repeated here and not imported because the committed NCM results pin
    `qwen_generate.py` to one commit (`test_ncm_faithfulness_summary.py` compares its bytes), so that file is
    not edited for this study."""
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
    p = argparse.ArgumentParser(prog="policy_llm_run.py", description="Ask Qwen3-0.6B and Qwen3-1.7B (thinking off, greedy, at "
                                "most 32 new tokens) each refund case and write one JSON line per (system, case).")
    p.add_argument("--start", type=int, default=0, help="first case id; default 0")
    p.add_argument("--end", type=int, default=None, help="one past the last case id")
    p.add_argument("--n", type=int, default=None, help="number of cases from --start (instead of --end)")
    p.add_argument("--system", action="append", choices=sorted(SYSTEMS),
                   help="system to run; repeat for more than one; default both, smaller first")
    p.add_argument("--cases", default=str(DEFAULT_CASES), help="cases.jsonl from policy_llm_cases.py")
    p.add_argument("--prompt", default=str(DEFAULT_PROMPT), help="prompt.txt from policy_llm_cases.py")
    p.add_argument("--meta", default=str(DEFAULT_META), help="cases.meta.json holding the SHA-256 values of the two files")
    p.add_argument("--out", default=str(DEFAULT_OUT), help=f"JSONL file to write; default {DEFAULT_OUT.relative_to(ROOT)}")
    p.add_argument("--resume", action="store_true", help="append to an existing --out and skip (system, case) pairs in it")
    return p


def main(argv: list[str] | None = None, loader: Callable[[argparse.Namespace, str], Model] = load_for_policy,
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
        rows = select_cases(all_rows, args.start, args.end if args.n is None else args.start + args.n)
        emit(log, f"policy_llm_run: cases {rows[0]['id']}..{rows[-1]['id']} ({len(rows)} of {len(all_rows)}), "
                  f"systems {', '.join(systems)}")
        emit(log, f"cases, prompt and hashes checked against {Path(args.meta).name}; output: {out}")
        done: dict[tuple[str, int], str] = {}
        if out.exists():
            if not args.resume:
                raise UserError(f"{out} already exists; add --resume to continue it or choose another --out")
            done = read_done(out)
            wanted = {row["id"]: prompt_hash(fill_prompt(template, row["case_text"])) for row in all_rows}
            stale = sorted(cid for (_, cid), digest in done.items() if wanted.get(cid) != digest)
            if stale:
                raise UserError(f"{out} has rows for case(s) {_listed(stale)} made with a different prompt than the one in "
                                f"{Path(args.prompt).name}; the prompt is not changed after results exist")
        todo = {s: [r for r in rows if (s, r["id"]) not in done] for s in systems}
        if not any(todo.values()):
            emit(log, "nothing to do: every selected (system, case) pair is already in the output")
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
