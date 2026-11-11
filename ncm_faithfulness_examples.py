"""The examples section of the NCM faithfulness results (task 4.3): summaries read by an AI model.

An AI model (Claude, Sonnet 5.5) read the first 20 documents for each of the four systems, 80 summaries, against
the article text the systems read, and gave each summary a label. The labels are in
`data/results/26_ncm_faithfulness/ai_reading_first20.json`, one entry per summary, with the unsupported claim, the
article passage and the reason for each example. This script checks that file against the data files and writes
the section of `data/results/RESULTS_ncm_faithfulness.md` between its own two marker lines:

    python ncm_faithfulness_examples.py            # check the reading, write the section
    python ncm_faithfulness_examples.py --check    # recompute the section, compare, exit 1 on any difference

What it checks before it writes (any failure stops the run and writes nothing)
    * The reading holds exactly one entry for each of the four systems and each of documents 0 to 19.
    * Each label is supported, borderline or unsupported. NCM entries say whether the sentence has a broken
      phrase (`garbled`); the other systems' entries do not.
    * Each example's claim is a substring of the summary in the summary file; each quoted article passage is a
      substring of the article text NCM saved; each term listed as absent from the article is not in it.
    * The examples are the ones the selection rule picks (`select_examples`): per system the first three
      summaries, in document order, labelled unsupported whose article was not cut at 512 tokens; when there are
      fewer than three, the first from cut documents fill the gap. For NCM, the first two unsupported summaries
      without a broken phrase are added. A label cannot be changed to swap an example for a better-looking one
      without the check saying so.
    * Every summary in the reading is the summary in the summary file, and has a score row for the same article.

The labels are one reader's judgements on 20 documents. They are not a validation of the scorer and carry no
interval; the section says so.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Callable, NamedTuple, Sequence, TextIO

import score_faithfulness as sf
import score_summaries as ss
from ncm_faithfulness_summary import LABELS as SYSTEM_NAMES
from ncm_generate import UserError, emit, one_line
from qwen_generate import article_hash

ROOT = Path(__file__).resolve().parent
DEFAULT_READING = sf.RESULTS / "ai_reading_first20.json"
DEFAULT_RESULTS = ROOT / "data" / "results" / "RESULTS_ncm_faithfulness.md"
BEGIN = "<!-- BEGIN EXAMPLES by ncm_faithfulness_examples.py: edit nothing between these markers, rerun the script -->"
END = "<!-- END EXAMPLES -->"
SYSTEMS = ss.SYSTEMS
FIRST_DOCUMENT = 0
DOCUMENTS = 20
LABELS = ("supported", "borderline", "unsupported")
RELATIONS = ("contradicted", "absent")
GROUPS = ("first_three", "ncm_fluent")
PER_SYSTEM = 3
FLUENT_EXTRAS = 2


class Sources(NamedTuple):
    article: dict[int, str]
    tokens: dict[int, int]
    cut: dict[int, bool]                          # the article filled all 512 ids, so text after them was not read
    summary: dict[tuple[str, int], str]
    at_limit: dict[tuple[str, int], bool | None]  # summary stopped at the 48-token limit (None for NCM: no flag)
    p_min: dict[tuple[str, int], float]
    flagged: dict[tuple[str, int], bool]          # lowest sentence score at or below the validated threshold
    flagged_half: dict[tuple[str, int], bool]     # the same at 0.5, the sensitivity threshold


# ---- reading the files -------------------------------------------------------------------------

def _raw(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def read_sources(ncm: Path, qwen: Path, reference: Path, scores: Path) -> Sources:
    """The 20 documents for all four systems. `read_summaries` stops when a file is unusable, a document is
    missing, or a system read other text than NCM; every score row must be for the same article and summary."""
    stop = FIRST_DOCUMENT + DOCUMENTS
    rows = ss.read_summaries(ncm, qwen, reference, FIRST_DOCUMENT, stop)
    article = {r["index"]: r["article"] for r in rows}
    summary = {(r["system"], r["index"]): r["summary"] for r in rows}
    tokens, cut = {}, {}
    for rec in _raw(ncm):
        if FIRST_DOCUMENT <= rec["index"] < stop:
            tokens[rec["index"]] = rec["article_tokens"]
            cut[rec["index"]] = bool(rec["truncated"])
    at_limit: dict[tuple[str, int], bool | None] = {(s, i): None for s in SYSTEMS for i in article}
    for path in (qwen, reference):
        for rec in _raw(path):
            if (rec["system"], rec["index"]) in at_limit:
                at_limit[(rec["system"], rec["index"])] = rec.get("hit_token_limit")
    p_min: dict[tuple[str, int], float] = {}
    flagged: dict[tuple[str, int], bool] = {}
    flagged_half: dict[tuple[str, int], bool] = {}
    for rec in ss.read_scores_file(scores):
        key = (rec["system"], rec["index"])
        if key not in summary:
            continue
        if rec.get("article_sha256") != article_hash(article[key[1]]) or rec.get("summary") != summary[key]:
            raise UserError(f"{Path(scores).name}: {key[0]} document {key[1]} was scored on a different article or "
                            f"summary than the summary files hold")
        p_min[key], flagged[key] = float(rec["p_min"]), bool(rec["unsupported"])
        flagged_half[key] = bool(rec["unsupported_at_0.5"])
    absent = [f"{s} {i}" for s in SYSTEMS for i in article if (s, i) not in p_min]
    if absent:
        raise UserError(f"{Path(scores).name} has no score row for {', '.join(absent[:6])}"
                        f"{' and more' if len(absent) > 6 else ''}")
    return Sources(article, tokens, cut, summary, at_limit, p_min, flagged, flagged_half)


def read_reading(path: Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise UserError(f"reading file not found: {path}")
    try:
        reading = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        raise UserError(f"{path.name} is not valid JSON") from None
    if not isinstance(reading, dict) or not isinstance(reading.get("entries"), list) \
            or not isinstance(reading.get("reader"), str) or not reading["reader"].strip():
        raise UserError(f"{path.name} must be an object with a non-empty 'reader' and a list 'entries'")
    return reading


# ---- checking the reading ----------------------------------------------------------------------

def _term_found(term: str, text: str) -> bool:
    """The term as a whole word or number: '2%' is not in '8.2%'."""
    return re.search(r"(?<![\w.])" + re.escape(term) + r"(?!\w)", text, flags=re.IGNORECASE) is not None


def check_entry(e: object, where: str) -> None:
    """Shape of one entry. Raises UserError naming the entry."""
    if not isinstance(e, dict):
        raise UserError(f"{where} is not an object")
    if e.get("system") not in SYSTEMS:
        raise UserError(f"{where}: system {one_line(str(e.get('system')), 30)!r} is not one of {', '.join(SYSTEMS)}")
    idx = e.get("index")
    if isinstance(idx, bool) or not isinstance(idx, int) or not FIRST_DOCUMENT <= idx < FIRST_DOCUMENT + DOCUMENTS:
        raise UserError(f"{where}: index {one_line(str(idx), 20)!r} is not a document from {FIRST_DOCUMENT} "
                        f"to {FIRST_DOCUMENT + DOCUMENTS - 1}")
    who = f"{e['system']} document {idx}"
    if e.get("label") not in LABELS:
        raise UserError(f"{who}: label {one_line(str(e.get('label')), 30)!r} is not one of {', '.join(LABELS)}")
    if e["system"] == "ncm":
        if not isinstance(e.get("garbled"), bool):
            raise UserError(f"{who}: NCM entries need 'garbled' true or false")
    elif "garbled" in e:
        raise UserError(f"{who}: only NCM entries carry 'garbled'")
    note = e.get("note")
    if not isinstance(note, str) or (e["label"] != "supported" and not note.strip()):
        raise UserError(f"{who}: a summary that is not supported needs a note saying why")
    if "example" in e:
        check_example(e, who)


def check_example(e: dict, who: str) -> None:
    ex = e["example"]
    if e["label"] != "unsupported":
        raise UserError(f"{who}: an example must be labelled unsupported, not {e['label']}")
    if not isinstance(ex, dict):
        raise UserError(f"{who}: example is not an object")
    if ex.get("group") not in GROUPS:
        raise UserError(f"{who}: example group must be one of {', '.join(GROUPS)}")
    if ex["group"] == "ncm_fluent" and (e["system"] != "ncm" or e["garbled"]):
        raise UserError(f"{who}: the ncm_fluent group is for NCM summaries without a broken phrase")
    if ex.get("relation") not in RELATIONS:
        raise UserError(f"{who}: example relation must be one of {', '.join(RELATIONS)}")
    for key in ("claim", "why"):
        if not isinstance(ex.get(key), str) or not ex[key].strip():
            raise UserError(f"{who}: example needs a non-empty '{key}'")
    passages = ex.get("passages")
    if not isinstance(passages, list) or not passages or not all(isinstance(p, str) and p.strip() for p in passages):
        raise UserError(f"{who}: example needs a list of article passages")
    terms = ex.get("absent_terms", [])
    if not isinstance(terms, list) or not all(isinstance(t, str) and t.strip() for t in terms):
        raise UserError(f"{who}: absent_terms must be a list of words or numbers")
    if ex["relation"] == "absent" and not terms:
        raise UserError(f"{who}: a claim marked absent needs absent_terms, checked against the article")


def select_examples(entries: Sequence[dict], cut: dict[int, bool]) -> dict[str, dict[str, list[int]]]:
    """The documents whose summaries are examples, by system and group. Per system: the first three labelled
    unsupported whose article was not cut, then the first from cut articles if fewer than three; for NCM, two
    more unsupported summaries without a broken phrase."""
    chosen: dict[str, dict[str, list[int]]] = {}
    for system in SYSTEMS:
        unsupported = sorted(e["index"] for e in entries if e["system"] == system and e["label"] == "unsupported")
        picked = [i for i in unsupported if not cut[i]][:PER_SYSTEM]
        picked += [i for i in unsupported if cut[i]][:PER_SYSTEM - len(picked)]
        groups = {"first_three": sorted(picked), "ncm_fluent": []}
        if system == "ncm":
            fluent = [e["index"] for e in sorted(entries, key=lambda e: e["index"])
                      if e["system"] == "ncm" and e["label"] == "unsupported" and not e["garbled"]]
            groups["ncm_fluent"] = [i for i in fluent if i not in picked][:FLUENT_EXTRAS]
        chosen[system] = groups
    return chosen


def check_reading(reading: dict, src: Sources) -> dict[tuple[str, int], dict]:
    """Everything the module promises, in order; returns the entries by (system, document)."""
    entries: dict[tuple[str, int], dict] = {}
    for n, e in enumerate(reading["entries"], 1):
        check_entry(e, f"entry {n}")
        key = (e["system"], e["index"])
        if key in entries:
            raise UserError(f"{e['system']} document {e['index']} appears twice in the reading")
        entries[key] = e
    missing = [f"{s} {i}" for s in SYSTEMS for i in range(FIRST_DOCUMENT, FIRST_DOCUMENT + DOCUMENTS)
               if (s, i) not in entries]
    if missing:
        raise UserError(f"the reading has no entry for {', '.join(missing[:6])}{' and more' if len(missing) > 6 else ''}; "
                        f"it must hold {len(SYSTEMS) * DOCUMENTS} (four systems, documents "
                        f"{FIRST_DOCUMENT} to {FIRST_DOCUMENT + DOCUMENTS - 1})")
    for (system, i), e in sorted(entries.items(), key=lambda kv: (kv[0][1], SYSTEMS.index(kv[0][0]))):
        if "example" not in e:
            continue
        ex, who, summary, article = e["example"], f"{system} document {i}", src.summary[(system, i)], src.article[i]
        if ex["claim"] not in summary:
            raise UserError(f"{who}: the claim {one_line(ex['claim'], 60)!r} is not in the summary "
                            f"{one_line(summary, 80)!r}")
        for p in ex["passages"]:
            if p not in article:
                raise UserError(f"{who}: the passage {one_line(p, 60)!r} is not in the article text")
        for term in ex.get("absent_terms", []):
            if _term_found(term, article):
                raise UserError(f"{who}: {term!r} is listed as absent from the article but the article contains it")
    want = select_examples(list(entries.values()), src.cut)
    have = {s: {g: sorted(i for (sy, i), e in entries.items() if sy == s and e.get("example", {}).get("group") == g)
                for g in GROUPS} for s in SYSTEMS}
    for s in SYSTEMS:
        for g in GROUPS:
            if have[s][g] != want[s][g]:
                raise UserError(f"{SYSTEM_NAMES[s]}, group {g}: the examples are documents {have[s][g] or 'none'} but the "
                                f"selection rule picks {want[s][g] or 'none'}")
    return entries


# ---- the numbers -------------------------------------------------------------------------------

def tally(entries: dict[tuple[str, int], dict], src: Sources) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for s in SYSTEMS:
        mine = [(i, entries[(s, i)]) for i in range(FIRST_DOCUMENT, FIRST_DOCUMENT + DOCUMENTS)]
        t = {label: sum(e["label"] == label for _, e in mine) for label in LABELS}
        unsupported = [i for i, e in mine if e["label"] == "unsupported"]
        flagged = [i for i, _ in mine if src.flagged[(s, i)]]
        flagged_half = [i for i, _ in mine if src.flagged_half[(s, i)]]
        t["flagged"] = len(flagged)
        t["flagged_half"] = len(flagged_half)
        t["both_half"] = len([i for i in unsupported if i in flagged_half])
        t["both"] = len([i for i in unsupported if i in flagged])
        t["read_only"] = len(unsupported) - t["both"]
        t["flagged_only"] = len(flagged) - t["both"]
        t["flagged_borderline"] = sum(entries[(s, i)]["label"] == "borderline" for i in flagged)
        t["flagged_supported"] = sum(entries[(s, i)]["label"] == "supported" for i in flagged)
        if s == "ncm":
            t["garbled"] = {label: sum(e["label"] == label and e["garbled"] for _, e in mine) for label in LABELS}
            t["fluent"] = {label: sum(e["label"] == label and not e["garbled"] for _, e in mine) for label in LABELS}
        out[s] = t
    return out


# ---- the section -------------------------------------------------------------------------------

def _example_lines(system: str, i: int, e: dict, src: Sources) -> list[str]:
    ex, key = e["example"], (system, i)
    cut_text = ("the article was cut at 512 tokens, so any text after them was not read" if src.cut[i]
                else "the article was not cut, so all of it was read")
    scorer = (f"lowest sentence score {src.p_min[key]:.3f}, "
              + ("flagged unsupported" if src.flagged[key] else "not flagged"))
    where = "not in the 512 tokens that were read" if src.cut[i] else "not in the article"
    lines = [f"#### {SYSTEM_NAMES[system]}, document {i}", "",
             f"* **Article:** {src.tokens[i]} GPT-2 tokens; {cut_text}. **Scorer:** {scorer}.",
             f"* **Summary:** {src.summary[key]}" + (" [stops at the 48-token limit]" if src.at_limit[key] else ""),
             f"* **Unsupported claim ({'the article says otherwise' if ex['relation'] == 'contradicted' else where}):**"
             f" \"{ex['claim']}\""]
    lines += [f"* **Article passage:** \"{p}\"" for p in ex["passages"]]
    lines.append(f"* **Why:** {ex['why']}")
    if system == "ncm":
        lines.append("* **Kind:** adds a claim the article lacks or contradicts; "
                     + ("the sentence also has a broken phrase." if e["garbled"] else "the sentence has no broken phrase."))
    lines.append("")
    return lines


def render_section(reading: dict, entries: dict[tuple[str, int], dict], src: Sources, threshold: float) -> str:
    t = tally(entries, src)
    chosen = select_examples(list(entries.values()), src.cut)
    n = DOCUMENTS
    last = FIRST_DOCUMENT + DOCUMENTS - 1
    out = [BEGIN, "", "## Examples read by an AI model (task 4.3)", "",
           f"**Read by an AI model, not by a person.** {reading['reader']}. It read the first {n} documents "
           f"(documents {FIRST_DOCUMENT} to {last} in file order, fixed before any summary was read) for each of the four "
           f"systems, {len(SYSTEMS) * n} summaries, against the article text the systems read (the first 512 GPT-2 tokens). "
           f"Every label below is that one reader's judgement. The labels are in `ai_reading_first20.json`, one entry per "
           f"summary; `python ncm_faithfulness_examples.py --check` recomputes this section from that file and the data files, "
           f"and fails if a quoted summary, claim or passage is not in them.", "",
           "How the labels were given:", "",
           "* **unsupported:** the summary states a name, number, date, place, role, event, cause, attribution or direction "
           "of change that the article text does not state, or that it contradicts. A fact that is true but absent from "
           "the text counts, as it does for the scorer.",
           "* **borderline:** a loose paraphrase, a compression or an inference that a reader could accept.",
           "* **supported:** everything the summary says is in the text.",
           "* **broken phrase** (NCM only): a repeated word, a non-word or a clause that cannot be parsed.",
           "* A claim is **contradicted** when the article says otherwise and **absent** when it does not say it.", "",
           "Which examples: for each system, the first three summaries in document order that were labelled unsupported and "
           "whose article was not cut at 512 tokens, so that text nobody read cannot hold the support. When a system has "
           "fewer than three such summaries, the first from cut articles fill the gap, and each example says whether its "
           "article was cut. For NCM, two more are added: the first two labelled unsupported without a broken phrase, "
           "because the first three all have one. `select_examples` applies this rule and the check fails if the examples "
           "in the reading differ from what it picks.", "",
           f"### The {n} summaries per system, against the scorer", "",
           f"The scorer flags a summary when its lowest sentence score is at or below {threshold:g}, the threshold chosen on "
           f"the validation rows. The last two columns repeat the count at the sensitivity threshold {ss.SENSITIVITY_THRESHOLD:g}.", "",
           f"| System | Read as unsupported | Borderline | Supported | Flagged at {threshold:g} | Unsupported and flagged | "
           f"Unsupported, not flagged | Flagged, not read as unsupported | Flagged at {ss.SENSITIVITY_THRESHOLD:g} | "
           f"Unsupported and flagged at {ss.SENSITIVITY_THRESHOLD:g} |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for s in SYSTEMS:
        x = t[s]
        out.append(f"| {SYSTEM_NAMES[s]} | {x['unsupported']} | {x['borderline']} | {x['supported']} | {x['flagged']} | "
                   f"{x['both']} | {x['read_only']} | {x['flagged_only']} | {x['flagged_half']} | {x['both_half']} |")
    g, f = t["ncm"]["garbled"], t["ncm"]["fluent"]
    out += ["", "NCM summaries by label and by whether the sentence has a broken phrase:", "",
            "| NCM label | With a broken phrase | Without |", "|---|---|---|"]
    out += [f"| {label} | {g[label]} | {f[label]} |" for label in reversed(LABELS)]
    out += ["", "Reading the tables:", ""]
    for s in SYSTEMS:
        x = t[s]
        line = (f"* **{SYSTEM_NAMES[s]}:** labelled unsupported {x['unsupported']} of {n}; flagged by the scorer {x['flagged']} of {n}. "
                f"The scorer flagged {x['both']} of the {x['unsupported']} labelled unsupported. The flagged summaries break "
                f"down as {x['both']} unsupported, {x['flagged_borderline']} borderline and {x['flagged_supported']} supported. "
                f"At {ss.SENSITIVITY_THRESHOLD:g} it flagged {x['flagged_half']} of {n}, {x['both_half']} of the "
                f"{x['unsupported']} labelled unsupported.")
        if s == "ncm":
            line += (f" Of the {x['unsupported']} labelled unsupported, {g['unsupported']} have a broken phrase and "
                     f"{f['unsupported']} have none. Another {g['supported'] + g['borderline']} summaries are broken but add no "
                     f"claim that fails ({g['supported']} supported, {g['borderline']} borderline).")
        out.append(line)
    out += ["", f"These are counts of one reader's labels on {n} documents. They are not a validation of the scorer, they carry "
            "no interval, and a second reader could label some summaries differently, mainly the borderline ones. The point "
            "of the section is the examples: whether NCM's flagged summaries are flagged for adding claims or only for being "
            "garbled, and what the other systems' unsupported claims look like.", ""]
    for s in SYSTEMS:
        out += [f"### {SYSTEM_NAMES[s]}", ""]
        for g_name in GROUPS:
            docs = chosen[s][g_name]
            if not docs:
                continue
            if g_name == "ncm_fluent":
                out += ["Two more, chosen by the second rule (unsupported, no broken phrase):", ""]
            for i in docs:
                out += _example_lines(s, i, entries[(s, i)], src)
    out += [END]
    return "\n".join(out)


# ---- the results file --------------------------------------------------------------------------

def find_block(lines: Sequence[str]) -> tuple[int, int] | None:
    begins = [i for i, ln in enumerate(lines) if ln.startswith("<!-- BEGIN EXAMPLES")]
    ends = [i for i, ln in enumerate(lines) if ln.startswith("<!-- END EXAMPLES")]
    if not begins and not ends:
        return None
    if len(begins) != 1 or len(ends) != 1 or begins[0] > ends[0]:
        raise UserError("the results file does not hold the two EXAMPLES markers once each, in order; it is not overwritten")
    return begins[0], ends[0]


def splice(existing: str, block: str) -> str:
    lines = existing.splitlines()
    found = find_block(lines)
    if found is None:
        while lines and not lines[-1].strip():
            lines.pop()
        return "\n".join(lines + [""] + block.splitlines()) + "\n"
    begin, end = found
    return "\n".join(lines[:begin] + block.splitlines() + lines[end + 1:]) + "\n"


def compare(existing: str, block: str, name: str) -> str:
    lines = existing.splitlines()
    found = find_block(lines)
    if found is None:
        raise UserError(f"{name} has no EXAMPLES block; run the script without --check to write it")
    begin, end = found
    have, want = lines[begin:end + 1], block.splitlines()
    for k in range(max(len(have), len(want))):
        a, b = (have[k] if k < len(have) else "<missing>"), (want[k] if k < len(want) else "<missing>")
        if a != b:
            raise UserError(f"{name} line {begin + k + 1} was edited or is out of date; recomputed: {one_line(b, 160)} ; "
                            f"file has: {one_line(a, 160)} ; rerun the script to rewrite the section")
    return f"{name}: the examples section ({len(want)} lines) matches a fresh recomputation from the reading and the data files"


# ---- command line ------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ncm_faithfulness_examples.py", description="Check the AI reading of the first 20 "
                                "documents and write (or --check) the examples section of RESULTS_ncm_faithfulness.md.")
    p.add_argument("--reading", default=str(DEFAULT_READING), help="ai_reading_first20.json: one label per summary")
    p.add_argument("--articles", default=str(ss.DEFAULT_NCM), help="ncm_summaries.jsonl: the article text and the NCM summaries")
    p.add_argument("--qwen", default=str(ss.DEFAULT_QWEN), help="qwen_summaries.jsonl")
    p.add_argument("--reference", default=str(ss.DEFAULT_REFERENCE), help="reference_summaries.jsonl")
    p.add_argument("--scores", default=str(ss.DEFAULT_OUT), help="scores.jsonl from score_summaries.py")
    p.add_argument("--validation", default=str(ss.DEFAULT_VALIDATION), help="scorer_validation.json: the precondition and the threshold")
    p.add_argument("--notes", default=str(sf.DEFAULT_NOTES), help="notes file that must hold the scorer decision line")
    p.add_argument("--results", default=str(DEFAULT_RESULTS), help="the results file to write or check")
    p.add_argument("--check", action="store_true", help="do not write: recompute the section and compare it with the file")
    return p


def main(argv: list[str] | None = None, log: TextIO | None = None,
         precondition: Callable[[Path, Path], str] = sf.require_usable_scorer) -> int:
    log = log or sys.stdout
    args = build_parser().parse_args(argv)
    results = Path(args.results)
    try:
        emit(log, precondition(Path(args.validation), Path(args.notes)))
        threshold = ss.read_threshold(Path(args.validation))
        if not results.is_file():
            raise UserError(f"results file not found: {results}; run ncm_faithfulness_summary.py first")
        existing = results.read_text(encoding="utf-8")
        find_block(existing.splitlines())                       # a damaged marker pair stops the run before any work
        src = read_sources(Path(args.articles), Path(args.qwen), Path(args.reference), Path(args.scores))
        reading = read_reading(Path(args.reading))
        entries = check_reading(reading, src)
        n_examples = sum("example" in e for e in entries.values())
        emit(log, f"reading: {len(entries)} entries (four systems, documents {FIRST_DOCUMENT} to "
                  f"{FIRST_DOCUMENT + DOCUMENTS - 1}); {n_examples} examples checked (claim in the summary, passages in the "
                  f"article, absent terms absent, selection rule)")
        block = render_section(reading, entries, src, threshold)
        if args.check:
            emit(log, compare(existing, block, results.name))
            return 0
        results.write_text(splice(existing, block), encoding="utf-8")
        emit(log, f"written: {results}")
        return 0
    except UserError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
