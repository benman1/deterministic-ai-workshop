"""The results table, the paired tests and the pre-registered rules for the NCM faithfulness study (task 4.2).

Four systems wrote a summary of each of the first 100 XSum test documents: NCM, Qwen3-0.6B, Qwen3-1.7B and the
human reference summary (the control). `score_summaries.py` scored every summary against its article and wrote
`scores.jsonl`. This script turns that file and the three summary files into the table of
`data/results/RESULTS_ncm_faithfulness.md`:

    ~/ncm-study/.venv/bin/python ncm_faithfulness_summary.py            # write the generated block
    ~/ncm-study/.venv/bin/python ncm_faithfulness_summary.py --check    # recompute it, compare, exit 1 on any difference

It must run under the interpreter of `~/ncm-study/.venv`: ROUGE-L needs `rouge_score` and the token counts need the
GPT-2 tokenizer. The module imports only the standard library at the top, so the tests run under the workshop
interpreter with a fake ROUGE-L and a fake token counter.

The precondition
    Before anything is read the script runs the check of `python score_faithfulness.py decide --check` (task 2.3):
    the validation file must say the scorer is usable and the notes file must hold the decision line. If either
    fails the script stops. There is no flag to skip it.

What it computes (the plan's pre-registered rules)
    Per system: the share of summaries with an unsupported sentence (lowest sentence score at or below the
    validated threshold) with a Wilson 95% interval; the same at 0.5 as a sensitivity column; empty summaries
    (counted as unsupported, listed apart); summaries with more than one sentence by `score_summaries.summary_sentences`;
    mean ROUGE-L (F-measure, stemmer on, as NCM's own `eval_merge.py` computes it, times 100) against the human
    reference summary with a bootstrap 95% interval; the median length in GPT-2 tokens; the number cut at the
    48-token limit (`hit_token_limit` for the Qwen systems and the reference; for NCM, 47 or more GPT-2 tokens);
    and the median seconds the generator recorded.
    Per pair of systems, on the documents both have: the discordant counts, the exact two-sided McNemar test,
    the difference in shares with a paired bootstrap 95% interval (2,000 resamples of documents, seed 20261110),
    and the difference in mean ROUGE-L. Holm's correction is applied over H1 and H2 only (NCM against each
    Qwen model), as pre-registered; the other pairs carry the uncorrected p and are descriptive.
    H1 and H2 are supported only when the corrected p is below 0.05 and the difference favours NCM. H3 holds when
    NCM's mean ROUGE-L is at least as high as both Qwen models. The script applies these rules mechanically;
    task 4.4 words the decision.

Exclusions, fixed in the plan before any scoring
    A system with fewer than 50 scored documents is reported with its count and left out of the tests. Among the
    other systems, a document that any of them has no score for is dropped for all, and the count is reported. An
    empty summary counts as unsupported and is listed apart.

The generated block
    Everything between the two marker lines of the results file is written by this script and by nothing else:
    the commit of each script (the last commit that changed it; the script refuses to write while any of them has
    uncommitted changes), the scorer's validation figure and the decision line. `--check` regenerates the block
    from the inputs and compares it with the file, so a number edited by hand fails the check. Text outside the
    markers is the author's and is kept when the block is rewritten.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import subprocess
import sys
from itertools import combinations
from pathlib import Path
from typing import Callable, NamedTuple, Sequence, TextIO

import score_faithfulness as sf
import score_summaries as ss
from ncm_generate import NCM_PYTHON, UserError, emit, one_line
from qwen_generate import article_hash, quiet_tokenizers

ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "data" / "results" / "RESULTS_ncm_faithfulness.md"
SYSTEMS = ss.SYSTEMS
LABELS = {"ncm": "NCM", "qwen3-0.6b": "Qwen3-0.6B", "qwen3-1.7b": "Qwen3-1.7B", "reference": "Reference (control)"}
SCRIPTS = ("ncm_generate.py", "qwen_generate.py", "reference_control.py", "score_faithfulness.py", "score_summaries.py",
           "ncm_faithfulness_summary.py")
MIN_DOCUMENTS = 50               # the plan: a system with fewer scored documents is reported and left out of the tests
NCM_CUT_TOKENS = 47              # NCM's rows carry no flag: a summary of 47 or more GPT-2 tokens counts as cut
ALPHA = 0.05
LEVEL = 0.95
Z = statistics.NormalDist().inv_cdf(0.5 + LEVEL / 2)
RESAMPLES = sf.RESAMPLES         # 2,000, as the scorer's own bootstrap
SEED = sf.SEED                   # 20261110
HYPOTHESES = (("H1", "qwen3-0.6b"), ("H2", "qwen3-1.7b"))      # NCM against each Qwen model
BEGIN = "<!-- BEGIN GENERATED by ncm_faithfulness_summary.py: edit nothing between these markers, rerun the script -->"
END = "<!-- END GENERATED -->"
HEADER = (
    "# NCM against small autoregressive models: unsupported claims on XSum\n\n"
    "Results of `docs/ncm_faithfulness_plan.md`. The block between the two markers below is written by "
    "`ncm_faithfulness_summary.py` from `scores.jsonl` and the three summary files; `python ncm_faithfulness_summary.py "
    "--check` recomputes it and fails if any number in it was edited by hand. Text outside the markers is written by hand "
    "(tasks 4.3 to 4.5).\n\n")


# ---- statistics ---------------------------------------------------------------------------------

def wilson_interval(k: int, n: int, z: float = Z) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials."""
    if n <= 0 or not 0 <= k <= n:
        raise ValueError(f"need 0 <= k <= n and n >= 1, got k={k}, n={n}")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    # at k = 0 the lower end is exactly 0 and at k = n the upper end is exactly 1; floating point leaves 1e-17 either way
    return (0.0 if k == 0 else max(0.0, centre - half)), (1.0 if k == n else min(1.0, centre + half))


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Exact two-sided McNemar test: the two-sided binomial test of the discordant pairs against 1/2."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1))
    return min(1.0, 2 * tail / 2 ** n)


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm's step-down adjusted p-values, in the keys' own order."""
    m = len(pvalues)
    out: dict[str, float] = {}
    running = 0.0
    for rank, key in enumerate(sorted(pvalues, key=lambda k: pvalues[k])):
        running = max(running, min(1.0, (m - rank) * pvalues[key]))
        out[key] = running
    return {k: out[k] for k in pvalues}


def resample_indices(n: int, resamples: int = RESAMPLES, seed: int = SEED) -> list[list[int]]:
    """The document indices of each bootstrap resample. Made once, so every pair is resampled the same way."""
    rng = random.Random(seed)
    return [rng.choices(range(n), k=n) for _ in range(resamples)]


def percentile_interval(values: Sequence[float], level: float = LEVEL) -> tuple[float, float]:
    """Percentile interval with the rank expression of `score_faithfulness.bootstrap_interval`."""
    ordered = sorted(values)
    alpha = (1 - level) / 2
    return ordered[int(round(alpha * (len(ordered) - 1)))], ordered[int(round((1 - alpha) * (len(ordered) - 1)))]


def bootstrap_mean_interval(values: Sequence[float], samples: Sequence[Sequence[int]]) -> tuple[float, float]:
    """Bootstrap interval of the mean of `values` (one per document). For a paired difference pass the per-document
    differences, so each resample takes the same documents from both systems."""
    n = len(values)
    return percentile_interval([sum(values[i] for i in idx) / n for idx in samples])


# ---- the data -----------------------------------------------------------------------------------

class Tools(NamedTuple):
    """What the real run needs from libraries that are not in the workshop interpreter."""
    rouge_l: Callable[[str, str], float]      # (target, prediction) -> F-measure in 0..1
    count_tokens: Callable[[str], int]        # GPT-2 tokens
    rouge_label: str
    commits: Callable[[], list[tuple[str, str]]]


def script_commits(root: Path, files: Sequence[str]) -> list[tuple[str, str]]:
    """(file, commit) for each file: the last commit that changed it. Raises UserError when git is unavailable, a file
    is not committed, or a file differs from its last commit, because the results must name the version that ran."""
    out: list[tuple[str, str]] = []
    problems: list[str] = []
    for name in files:
        try:
            sha = subprocess.run(["git", "-C", str(root), "log", "-1", "--abbrev=10", "--format=%h", "--", name],
                                 capture_output=True, text=True, timeout=20).stdout.strip()
            dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--", name], capture_output=True,
                                   text=True, timeout=20).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            raise UserError("git is not available; the results file records the commit of each script") from None
        if not sha:
            problems.append(f"{name} is not committed")
        elif dirty:
            problems.append(f"{name} has uncommitted changes")
        else:
            out.append((name, sha))
    if problems:
        raise UserError("; ".join(problems) + "; commit the scripts first, because the results file records the commit "
                        "of each one")
    return out


def load_rouge_and_tokenizer() -> tuple[Callable[[str, str], float], str, Callable[[str], int]]:
    try:
        from importlib.metadata import version
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        label = f"rouge_score {version('rouge-score')}"
    except ImportError as e:
        raise UserError(f"cannot import {e.name}; run this script with {NCM_PYTHON}") from None
    quiet_tokenizers()                  # script_commits runs git after the tokenizer has been used: no fork warning
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("gpt2")
    except ImportError as e:
        raise UserError(f"cannot import {e.name}; run this script with {NCM_PYTHON}") from None
    except (OSError, ValueError) as e:
        raise UserError(f"cannot load the GPT-2 tokenizer: {one_line(str(e), 120)}") from None
    return (lambda target, prediction: scorer.score(target, prediction)["rougeL"].fmeasure), label, \
        (lambda text: len(tok.encode(text)))


def real_tools() -> Tools:
    rouge_l, label, count = load_rouge_and_tokenizer()
    return Tools(rouge_l, count, f"{label}, rougeL, stemmer on, F-measure", lambda: script_commits(ROOT, SCRIPTS))


class Sources(NamedTuple):
    summaries: dict[tuple[str, int], dict]      # (system, document) -> summary, seconds, cut flag (None for NCM)
    article_sha: dict[int, str]                 # document -> hash of the article NCM read


def _raw_records(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def read_sources(ncm: Path, qwen: Path, reference: Path) -> Sources:
    """The three summary files, validated by `score_summaries.read_jsonl`, with the fields it does not return."""
    summaries: dict[tuple[str, int], dict] = {}
    article_sha: dict[int, str] = {}
    for path, allowed in ((ncm, None), (qwen, ss.QWEN_SYSTEMS), (reference, ("reference",))):
        shaped = ss.read_jsonl(path, allowed, need_article=allowed is None)
        for rec, raw in zip(shaped, _raw_records(path)):
            seconds = raw.get("seconds")
            cut = raw.get("hit_token_limit") if allowed is not None else None
            if allowed is not None and not isinstance(cut, bool):
                raise UserError(f"{Path(path).name}: {rec['system']} document {rec['index']} has no hit_token_limit flag")
            if seconds is not None and (isinstance(seconds, bool) or not isinstance(seconds, (int, float))):
                raise UserError(f"{Path(path).name}: {rec['system']} document {rec['index']} has a non-numeric seconds field")
            if rec["system"] == "ncm":
                article_sha[rec["index"]] = article_hash(rec["article"])
            summaries[(rec["system"], rec["index"])] = {"summary": rec["summary"], "seconds": seconds, "cut": cut}
    return Sources(summaries, article_sha)


def read_scores(scores: Path, sources: Sources, threshold: float) -> dict[str, dict[int, dict]]:
    """The score rows by system and document. Every row is checked against the summary files and its own numbers; a
    row that fails stops the run, because dropping it would change the result."""
    by_system: dict[str, dict[int, dict]] = {}
    name = Path(scores).name
    for rec in ss.read_scores_file(scores):
        system, index = rec["system"], rec["index"]
        who = f"{system} doc {index}"
        if index in by_system.get(system, {}):
            raise UserError(f"{name}: {who} appears twice")
        src = sources.summaries.get((system, index))
        if src is None:
            raise UserError(f"{name}: {who} is a row that no summary file holds")
        sentences = rec.get("sentences")
        if rec.get("article_sha256") != sources.article_sha.get(index):
            problem = "scored against a different article than the one NCM read"
        elif rec.get("summary") != src["summary"]:
            problem = "the summary differs from the one in the summary file"
        elif not isinstance(sentences, list) or [s.get("text") for s in sentences if isinstance(s, dict)] != \
                ss.summary_sentences(src["summary"]) or rec.get("n_sentences") != len(sentences):
            problem = "the sentences are not those the sentence rule gives for the summary"
        else:
            try:
                p_min = min((float(s["p_max"]) for s in sentences), default=0.0)
            except (KeyError, TypeError, ValueError):
                problem = "a sentence has no p_max"
            else:
                problem = None
                if rec.get("p_min") != p_min:
                    problem = f"p_min {rec.get('p_min')!r} is not the lowest sentence score {p_min!r}"
                elif rec.get("unsupported") is not ss.is_unsupported(p_min, threshold):
                    problem = f"unsupported {rec.get('unsupported')!r} does not follow from p_min {p_min!r} at {threshold:g}"
                elif rec.get("unsupported_at_0.5") is not ss.is_unsupported(p_min, ss.SENSITIVITY_THRESHOLD):
                    problem = f"unsupported_at_0.5 {rec.get('unsupported_at_0.5')!r} does not follow from p_min {p_min!r}"
        if problem:
            raise UserError(f"{name}: {who}: {problem}")
        by_system.setdefault(system, {})[index] = rec
    return by_system


def build_rows(scored: dict[str, dict[int, dict]], sources: Sources, tools: Tools) -> dict[str, dict[int, dict]]:
    """One row per scored (system, document) with the fields the analysis uses."""
    rows: dict[str, dict[int, dict]] = {}
    for system, docs in scored.items():
        for index, rec in docs.items():
            src = sources.summaries[(system, index)]
            tokens = tools.count_tokens(src["summary"])
            target = sources.summaries.get(("reference", index))
            rows.setdefault(system, {})[index] = {
                "unsupported": rec["unsupported"], "unsupported_05": rec["unsupported_at_0.5"],
                "empty": rec.get("flag") == "empty_summary", "sentences": rec["n_sentences"],
                "tokens": tokens, "cut": tokens >= NCM_CUT_TOKENS if src["cut"] is None else bool(src["cut"]),
                "seconds": src["seconds"],
                "rouge": None if system == "reference" or target is None else tools.rouge_l(target["summary"], src["summary"])}
    return rows


# ---- the analysis -------------------------------------------------------------------------------

class SystemStats(NamedTuple):
    system: str
    scored: int                  # rows in scores.jsonl
    documents: int               # rows used in the tests (equal to `scored` for a system left out)
    included: bool
    unsupported: int
    unsupported_05: int
    empty: int
    multi_sentence: int
    rouge: tuple[float, float, float] | None      # mean x 100 and its bootstrap interval
    median_tokens: float | None
    cut: int
    median_seconds: float | None


class PairStats(NamedTuple):
    a: str
    b: str
    documents: int
    only_a: int
    only_b: int
    both: int
    neither: int
    difference: float                          # share(a) - share(b)
    difference_interval: tuple[float, float]
    p: float
    holm_p: float | None                       # only for H1 and H2
    rouge_difference: tuple[float, float, float] | None


class Rule(NamedTuple):
    name: str
    statement: str
    supported: bool | None                     # None: could not be tested
    reason: str
    difference: float | None = None
    interval: tuple[float, float] | None = None
    p: float | None = None
    holm_p: float | None = None
    other: str = ""                            # the label of the system NCM is compared with


class Analysis(NamedTuple):
    systems: tuple[SystemStats, ...]
    pairs: tuple[PairStats, ...]
    documents: tuple[int, ...]                 # the analysis set
    dropped: int                               # documents an included system has no score for
    included: tuple[str, ...]
    resamples: int


def _mean_or_none(values: Sequence[float | None]) -> float | None:
    return None if not values or any(v is None for v in values) else statistics.fmean(values)       # type: ignore[arg-type]


def analyse(rows: dict[str, dict[int, dict]], min_documents: int = MIN_DOCUMENTS, resamples: int = RESAMPLES,
            seed: int = SEED) -> Analysis:
    included = tuple(s for s in SYSTEMS if len(rows.get(s, {})) >= min_documents)
    union = set().union(*(set(rows[s]) for s in included)) if included else set()
    docs = tuple(sorted(set.intersection(*(set(rows[s]) for s in included)))) if included else ()
    samples = resample_indices(len(docs), resamples, seed) if docs else []

    def used(system: str) -> list[dict]:
        return [rows[system][i] for i in docs] if system in included else [rows[system][i] for i in sorted(rows.get(system, {}))]

    stats_: list[SystemStats] = []
    for system in SYSTEMS:
        chosen = used(system) if system in rows else []
        rouge = None
        if system in included and system != "reference" and chosen:
            values = [r["rouge"] for r in chosen]
            if all(v is not None for v in values):
                lo, hi = bootstrap_mean_interval(values, samples)
                rouge = (100 * statistics.fmean(values), 100 * lo, 100 * hi)
        seconds = [r["seconds"] for r in chosen if r["seconds"] is not None]
        stats_.append(SystemStats(
            system, len(rows.get(system, {})), len(chosen), system in included,
            sum(r["unsupported"] for r in chosen), sum(r["unsupported_05"] for r in chosen),
            sum(r["empty"] for r in chosen), sum(r["sentences"] > 1 for r in chosen), rouge,
            statistics.median(r["tokens"] for r in chosen) if chosen else None, sum(r["cut"] for r in chosen),
            statistics.median(seconds) if seconds else None))

    pairs: list[PairStats] = []
    if len(included) >= 2 and len(docs) >= min_documents:
        for a, b in combinations(included, 2):
            ra, rb = [rows[a][i] for i in docs], [rows[b][i] for i in docs]
            only_a = sum(x["unsupported"] and not y["unsupported"] for x, y in zip(ra, rb))
            only_b = sum(y["unsupported"] and not x["unsupported"] for x, y in zip(ra, rb))
            both = sum(x["unsupported"] and y["unsupported"] for x, y in zip(ra, rb))
            n = len(docs)
            diffs = [int(x["unsupported"]) - int(y["unsupported"]) for x, y in zip(ra, rb)]
            rouge_diff = None
            if "reference" not in (a, b):
                paired = [None if x["rouge"] is None or y["rouge"] is None else x["rouge"] - y["rouge"] for x, y in zip(ra, rb)]
                if all(v is not None for v in paired):
                    lo, hi = bootstrap_mean_interval(paired, samples)          # type: ignore[arg-type]
                    rouge_diff = (100 * statistics.fmean(paired), 100 * lo, 100 * hi)   # type: ignore[arg-type]
            pairs.append(PairStats(a, b, n, only_a, only_b, both, n - only_a - only_b - both, (only_a - only_b) / n,
                                   bootstrap_mean_interval(diffs, samples), mcnemar_exact(only_a, only_b), None, rouge_diff))
        hypothesis_of = {("ncm", other): name for name, other in HYPOTHESES}
        family = {hypothesis_of[(p.a, p.b)]: p.p for p in pairs if (p.a, p.b) in hypothesis_of}
        adjusted = holm(family)
        pairs = [p._replace(holm_p=adjusted.get(hypothesis_of.get((p.a, p.b), ""))) for p in pairs]
    return Analysis(tuple(stats_), tuple(pairs), docs, len(union) - len(docs), included, resamples)


def name_of(system: str) -> str | None:
    """The hypothesis (H1, H2) that tests NCM against `system`, if any."""
    return next((h for h, s in HYPOTHESES if s == system), None)


def rule_results(analysis: Analysis) -> list[Rule]:
    """The plan's decision rules applied to the analysis, mechanically."""
    by_pair = {(p.a, p.b): p for p in analysis.pairs}
    by_system = {s.system: s for s in analysis.systems}
    out: list[Rule] = []
    for name, other in HYPOTHESES:
        label = LABELS[other]
        statement = f"NCM's unsupported share is lower than {label}'s, on the same documents"
        pair = by_pair.get(("ncm", other))
        if pair is None:
            out.append(Rule(name, statement, None, f"not tested: NCM and {label} do not both have {MIN_DOCUMENTS} documents "
                                                   f"in common"))
            continue
        favours = pair.difference < 0
        if pair.holm_p is not None and pair.holm_p < ALPHA and favours:
            supported, reason = True, "the Holm-corrected p is below 0.05 and the difference favours NCM"
        elif pair.holm_p is not None and pair.holm_p < ALPHA:
            supported, reason = False, (f"the Holm-corrected p is below 0.05 but the difference is in the other direction: "
                                        f"NCM's share is higher than {label}'s")
        else:
            supported, reason = False, f"no difference found at {pair.documents} documents (the Holm-corrected p is not below 0.05)"
        out.append(Rule(name, statement, supported, reason, pair.difference, pair.difference_interval, pair.p, pair.holm_p, label))
    ncm = by_system.get("ncm")
    statement = "NCM's ROUGE-L is at least as high as both Qwen models'"
    if ncm is None or ncm.rouge is None or any(by_system[s].rouge is None for _, s in HYPOTHESES):
        out.append(Rule("H3", statement, None, "not tested: ROUGE-L is missing for NCM or a Qwen model"))
    else:
        below = [LABELS[s] for _, s in HYPOTHESES if by_system[s].rouge[0] > ncm.rouge[0]]        # type: ignore[index]
        out.append(Rule("H3", statement, not below, "NCM's mean is at least as high as both" if not below else
                        "NCM's mean is lower than " + " and ".join(below)))
    return out


# ---- the generated block ------------------------------------------------------------------------

def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def points(x: float) -> str:
    return f"{100 * x:+.1f}"


def pvalue(p: float) -> str:
    return f"{p:.3g}"


def _share(k: int, n: int) -> str:
    lo, hi = wilson_interval(k, n)
    return f"{pct(k / n)} ({100 * lo:.1f} to {100 * hi:.1f})"


def _rouge_cell(r: tuple[float, float, float] | None, reference: bool = False) -> str:
    if reference:
        return "not applicable (the reference is the target)"
    return "not available" if r is None else f"{r[0]:.1f} ({r[1]:.1f} to {r[2]:.1f})"


def render_block(analysis: Analysis, threshold: float, validation: dict, decision: str, commits: Sequence[tuple[str, str]],
                 rouge_label: str, meta_line: str | None) -> str:
    """The text between the markers, markers included."""
    t, st = f"{threshold:g}", {s.system: s for s in analysis.systems}
    test = validation["test"]
    lo, hi = test["interval_by_article"]
    n = len(analysis.documents)
    first, last = (analysis.documents[0], analysis.documents[-1]) if n else (0, 0)
    out = [BEGIN, "", "## Results table (task 4.2)", ""]
    out.append(f"Documents: {n} (XSum test split, documents {first} to {last} in file order). Every system read the same "
               f"article text, the first 512 GPT-2 tokens, saved in `ncm_summaries.jsonl`. Systems in the tests: "
               f"{', '.join(LABELS[s] for s in analysis.included)}.")
    out.append("")
    if analysis.dropped:
        out.append(f"{analysis.dropped} document{'s' if analysis.dropped != 1 else ''} excluded because an included system has no "
                   f"score for {'them' if analysis.dropped != 1 else 'it'} (the pre-registered rule).")
    else:
        out.append("No document is excluded: every included system has a score for every document.")
    left = [LABELS[s.system] for s in analysis.systems if not s.included]
    if left:
        out.append("")
        out.append(f"Left out of the tests (fewer than {MIN_DOCUMENTS} scored documents): "
                   + ", ".join(f"{LABELS[s.system]} ({s.scored})" for s in analysis.systems if not s.included) + ".")
    out += ["", f"Scorer: MiniCheck-RoBERTa-Large (`{validation.get('model', {}).get('id', 'unknown')}`, revision "
                f"`{validation.get('model', {}).get('revision', 'unknown')}`), checked against human labels on AggreFact-XSum "
                f"before use. Test balanced accuracy {test['balanced_accuracy']:.4f}, 95% interval by article {lo:.4f} to "
                f"{hi:.4f}, n={test['n']} test rows; {test['balanced_accuracy_at_0.5']:.4f} at threshold 0.5. A summary is "
                f"unsupported when its lowest sentence score is at or below {t}, the threshold chosen on the validation rows only.",
            "", f"`{decision}`", ""]
    out.append(f"| System | Documents | Unsupported at {t} | Share (Wilson 95%) | Share at 0.5 (Wilson 95%) | Empty summaries | "
               f"More than one sentence | ROUGE-L, mean (bootstrap 95%) | Median GPT-2 tokens | Cut at the limit | Median seconds |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for system in SYSTEMS:
        s = st[system]
        if s.documents == 0:
            out.append(f"| {LABELS[system]} | 0 (excluded: no score) | not available | not available | not available | 0 | 0 | "
                       f"not available | not available | 0 | not available |")
            continue
        docs = str(s.documents) if s.included else f"{s.documents} (excluded: fewer than {MIN_DOCUMENTS})"
        seconds = "not applicable" if system == "reference" else ("not available" if s.median_seconds is None
                                                                  else f"{s.median_seconds:.2f}")
        out.append(f"| {LABELS[system]} | {docs} | {s.unsupported} | {_share(s.unsupported, s.documents)} | "
                   f"{_share(s.unsupported_05, s.documents)} | {s.empty} | {s.multi_sentence} | "
                   f"{_rouge_cell(s.rouge, system == 'reference')} | {s.median_tokens:.1f} | {s.cut} | {seconds} |")
    ref = st["reference"]
    out += ["", "How to read the columns:", "",
            "* An empty summary counts as unsupported and is listed in its own column. \"More than one sentence\" counts "
            "summaries that `score_summaries.summary_sentences` cuts into two or more sentences; the scorer was validated on "
            "one-sentence summaries (1,334 of 1,335; notes section 2.3), so a count of 0 means that validation covers every "
            "summary here.",
            f"* ROUGE-L is the mean F-measure times 100 against the human reference summary in `reference_summaries.jsonl` "
            f"({rouge_label}), with a bootstrap interval over documents. The reference is cut at the dataset's 48-id slot on "
            f"{ref.cut} of its {ref.documents} summaries, so those targets end mid-sentence. For scale, the NCM authors report "
            f"28.0 ROUGE-L for NCM on the full XSum test split (their paper, Table 2; notes section 1.3).",
            f"* Cut at the limit: `hit_token_limit` for the Qwen models and the reference; for NCM, summaries of {NCM_CUT_TOKENS} "
            f"or more GPT-2 tokens. A longer summary has more room for an unsupported claim.",
            "* Median seconds are the generators' own wall times per summary on a shared Mac under varying load; the same "
            "NCM text took several times longer in the repeat run (notes section 3.3), so they show load as much as speed "
            "and are not a benchmark. The reference needs no model call."]
    if ref.documents:
        out += [f"* The human reference is a control, not a zero line: {ref.unsupported} of {ref.documents} of its summaries are "
                f"unsupported at {t} ({ref.unsupported_05} at 0.5). An XSum reference holds facts that the article body does "
                f"not (notes section 4.1), so every other share is read against this one."]
    out += ["", "### Pairs of systems", "",
            f"Discordant counts are documents where exactly one of the two has an unsupported summary. The difference is the "
            f"share of A minus the share of B in percentage points, with a paired bootstrap 95% interval ({analysis.resamples:,} "
            f"resamples of documents, seed {SEED}). McNemar is the exact two-sided test on the discordant counts. Holm's "
            f"correction is applied over H1 and H2 only, as pre-registered; the other pairs carry the uncorrected p and are "
            f"descriptive. The ROUGE-L difference is A minus B in points with a paired bootstrap interval."]
    if analysis.pairs:
        out += ["", "| Pair | Only A unsupported | Only B unsupported | Both unsupported | Neither | Difference in share, points "
                    "(paired bootstrap 95%) | McNemar exact p | Holm-adjusted p (H1, H2) | ROUGE-L difference, points "
                    "(paired bootstrap 95%) |", "|---|---|---|---|---|---|---|---|---|"]
        for p in analysis.pairs:
            lo_d, hi_d = p.difference_interval
            rouge = "not applicable" if "reference" in (p.a, p.b) else (
                "not available" if p.rouge_difference is None else
                f"{p.rouge_difference[0]:+.1f} ({p.rouge_difference[1]:+.1f} to {p.rouge_difference[2]:+.1f})")
            holm_p = "" if p.holm_p is None else f"{pvalue(p.holm_p)} ({name_of(p.b)})"
            out.append(f"| {LABELS[p.a]} against {LABELS[p.b]} | {p.only_a} | {p.only_b} | {p.both} | {p.neither} | "
                       f"{points(p.difference)} ({points(lo_d)} to {points(hi_d)}) | {pvalue(p.p)} | {holm_p} | {rouge} |")
    else:
        out += ["", f"No pair was tested: fewer than two systems have {MIN_DOCUMENTS} documents in common."]
    out += ["", "### The pre-registered rules applied", "",
            "The rules are mechanical: H1 and H2 hold only if the Holm-corrected p is below 0.05 and the difference favours NCM; "
            "H3 holds if NCM's mean ROUGE-L is at least as high as both. Task 4.4 words the decision and its limits.", ""]
    for r in rule_results(analysis):
        verdict = "could not be tested" if r.supported is None else ("supported" if r.supported else "not supported")
        line = f"* **{r.name}** ({r.statement}): **{verdict}**, {r.reason}."
        if r.difference is not None and r.interval is not None and r.p is not None:
            line += (f" Difference NCM minus {r.other} {points(r.difference)} points (paired bootstrap 95% {points(r.interval[0])} "
                     f"to {points(r.interval[1])}); McNemar exact p {pvalue(r.p)}, Holm-adjusted {pvalue(r.holm_p or r.p)}.")
        out.append(line)
    out += ["", "### Scripts and commits", "",
            "Each commit is the last commit that changed the script; the script refuses to write this block while any of them "
            "has uncommitted changes.", "", "| Script | Commit |", "|---|---|"]
    out += [f"| `{name}` | {sha} |" for name, sha in commits]
    if meta_line:
        out += ["", meta_line]
    out += ["", END]
    return "\n".join(out)


def meta_description(meta_path: Path, script: Path) -> str | None:
    """What scores.meta.json says about the runs that wrote scores.jsonl, set beside the committed script."""
    try:
        runs = json.loads(Path(meta_path).read_text(encoding="utf-8"))["runs"]
        commits = sorted({str(r["script_commit"]) for r in runs})
        hashes = sorted({str(r["script_sha256"])[:8] for r in runs})
    except (OSError, ValueError, KeyError, TypeError):
        return None
    now = (sf.sha256_of(script) or "")[:8]
    text = (f"`{Path(meta_path).name}` records {len(runs)} scoring runs by `score_summaries.py` with script_commit "
            f"{', '.join(f'`{c}`' for c in commits)} and script sha256 beginning {', '.join(f'`{h}`' for h in hashes)}; the "
            f"committed `score_summaries.py` begins `{now}`.")
    if hashes != [now]:
        text += (" The runs came before the script was committed, so the commit in the meta file is not the one that adds "
                 "it; the table above names that commit. Notes section 4.1 records the check that re-scoring with the "
                 "committed script gives the same scores.")
    return text


# ---- the results file ---------------------------------------------------------------------------

def find_block(lines: Sequence[str]) -> tuple[int, int]:
    begins = [i for i, ln in enumerate(lines) if ln.startswith("<!-- BEGIN GENERATED")]
    ends = [i for i, ln in enumerate(lines) if ln.startswith("<!-- END GENERATED")]
    if len(begins) != 1 or len(ends) != 1 or begins[0] > ends[0]:
        raise UserError("the results file does not hold the two markers (one BEGIN GENERATED line and one END GENERATED "
                        "line, in that order); it is not overwritten")
    return begins[0], ends[0]


def splice(existing: str | None, block: str) -> str:
    if existing is None:
        return HEADER + block + "\n"
    lines = existing.splitlines()
    begin, end = find_block(lines)
    return "\n".join(lines[:begin] + block.splitlines() + lines[end + 1:]) + "\n"


def compare(existing: str, block: str, name: str) -> str:
    """One line saying the block matches; raises UserError naming the first line that differs."""
    lines = existing.splitlines()
    begin, end = find_block(lines)
    have, want = lines[begin:end + 1], block.splitlines()
    for k in range(max(len(have), len(want))):
        a, b = (have[k] if k < len(have) else "<missing>"), (want[k] if k < len(want) else "<missing>")
        if a != b:
            raise UserError(f"{name} line {begin + k + 1} was edited or is out of date; recomputed: {one_line(b, 160)} ; "
                            f"file has: {one_line(a, 160)} ; rerun the script to rewrite the block")
    return f"{name}: the generated block ({len(want)} lines) matches a fresh recomputation from the score and summary files"


# ---- command line -------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ncm_faithfulness_summary.py", description="Write (or --check) the generated block of "
                                "RESULTS_ncm_faithfulness.md from scores.jsonl and the three summary files.")
    p.add_argument("--scores", default=str(ss.DEFAULT_OUT), help="scores.jsonl from score_summaries.py")
    p.add_argument("--articles", default=str(ss.DEFAULT_NCM), help="ncm_summaries.jsonl: the article text and the NCM summaries")
    p.add_argument("--qwen", default=str(ss.DEFAULT_QWEN), help="qwen_summaries.jsonl")
    p.add_argument("--reference", default=str(ss.DEFAULT_REFERENCE), help="reference_summaries.jsonl")
    p.add_argument("--validation", default=str(ss.DEFAULT_VALIDATION), help="scorer_validation.json: the precondition and the threshold")
    p.add_argument("--notes", default=str(sf.DEFAULT_NOTES), help="notes file that must hold the scorer decision line")
    p.add_argument("--results", default=str(DEFAULT_RESULTS), help="the results file to write or check")
    p.add_argument("--check", action="store_true", help="do not write: recompute the block and compare it with the file; exit 1 on any difference")
    return p


def main(argv: list[str] | None = None, log: TextIO | None = None, tools: Tools | None = None,
         precondition: Callable[[Path, Path], str] = sf.require_usable_scorer, resamples: int = RESAMPLES) -> int:
    log = log or sys.stdout
    args = build_parser().parse_args(argv)
    results = Path(args.results)
    try:
        emit(log, precondition(Path(args.validation), Path(args.notes)))
        threshold = ss.read_threshold(Path(args.validation))
        validation = sf.load_validation(Path(args.validation))
        decision = sf.decision_line(sf.decide(validation, sf.EXPECTED))
        existing = None
        if results.exists():
            existing = results.read_text(encoding="utf-8")
            find_block(existing.splitlines())               # a file without the markers is never overwritten
        elif args.check:
            raise UserError(f"results file not found: {results}")
        sources = read_sources(Path(args.articles), Path(args.qwen), Path(args.reference))
        scored = read_scores(Path(args.scores), sources, threshold)
        emit(log, "scores: " + ", ".join(f"{LABELS[s]} {len(scored.get(s, {}))}" for s in SYSTEMS)
                  + "; checked against the summary files (article hash, summary text, sentences, p_min, both flags)")
        tools = tools or real_tools()
        rows = build_rows(scored, sources, tools)
        analysis = analyse(rows, resamples=resamples)
        if len(analysis.included) < 2:
            raise UserError(f"fewer than two systems have {MIN_DOCUMENTS} or more scored documents "
                            f"({', '.join(f'{LABELS[s.system]} {s.scored}' for s in analysis.systems)}); nothing to compare")
        emit(log, f"analysis set: {len(analysis.documents)} documents, {len(analysis.included)} systems "
                  f"({analysis.dropped} dropped); {len(analysis.pairs)} pairs")
        block = render_block(analysis, threshold, validation, decision, tools.commits(), tools.rouge_label,
                             meta_description(Path(args.scores).with_suffix(".meta.json"), ROOT / "score_summaries.py"))
        if args.check:
            emit(log, compare(existing or "", block, results.name))
            return 0
        results.parent.mkdir(parents=True, exist_ok=True)
        results.write_text(splice(existing, block), encoding="utf-8")
        emit(log, f"written: {results}")
        for r in rule_results(analysis):
            emit(log, f"{r.name}: {'could not be tested' if r.supported is None else ('supported' if r.supported else 'not supported')}"
                      f" ({r.reason})")
        return 0
    except UserError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
