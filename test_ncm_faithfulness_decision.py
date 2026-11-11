"""Tests for the decision section of data/results/RESULTS_ncm_faithfulness.md (task 4.4).

The decision section is written by hand, between the intro and the generated table. Nothing computes it, so these
tests tie it to the numbers that are computed: the headline direction follows the sign and the Holm-corrected p in
the generated table, every figure in the section is a figure of the generated table or the examples section, the
counts it quotes from the AI reading are the counts in the examples section, and the one count read from the data
files (articles cut at 512 tokens) is recomputed here. `decision_problems` returns what is wrong with a results
text; the first group runs it on the committed file, the second on copies with one thing damaged.
"""
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parent
RESULTS_FILE = ROOT / "data" / "results" / "RESULTS_ncm_faithfulness.md"
NCM_SUMMARIES = ROOT / "data" / "results" / "26_ncm_faithfulness" / "ncm_summaries.jsonl"

HEADING = "## Decision (task 4.4)"
GENERATED_BEGIN = "<!-- BEGIN GENERATED"
EXAMPLES_BEGIN = "<!-- BEGIN EXAMPLES"
# a figure the generated table can hold: a percentage, a signed difference, a p-value, a four-decimal score
FIGURE = re.compile(r"\d+\.\d+%|[+-]\d+\.\d+|\d\.\d+e-\d+|0\.\d{4,}")
SYSTEMS = ("NCM", "Qwen3-0.6B", "Qwen3-1.7B", "Reference (control)")


def blocks(text):
    """(decision section, generated block, examples block); an empty string for a part that is missing."""
    lines = text.splitlines()

    def between(start_prefix, end_prefix):
        starts = [i for i, ln in enumerate(lines) if ln.startswith(start_prefix)]
        ends = [i for i, ln in enumerate(lines) if ln.startswith(end_prefix)]
        return "\n".join(lines[starts[0]:ends[0] + 1]) if starts and ends else ""

    generated = between(GENERATED_BEGIN, "<!-- END GENERATED")
    examples = between(EXAMPLES_BEGIN, "<!-- END EXAMPLES")
    heads = [i for i, ln in enumerate(lines) if ln == HEADING]
    if not heads:
        return "", generated, examples
    stop = next((i for i in range(heads[0] + 1, len(lines))
                 if lines[i].startswith("## ") or lines[i].startswith("<!--")), len(lines))
    return "\n".join(lines[heads[0]:stop]), generated, examples


def pair_row(generated, pair):
    """(difference in points, Holm-adjusted p) of one pair row of the generated table."""
    for line in generated.splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells[0] == pair and len(cells) >= 9:
            return float(re.match(r"[+-]\d+\.\d", cells[5]).group()), float(cells[7].split()[0])
    raise AssertionError(f"no pair row for {pair}")


def expected_direction(generated):
    """'higher' or 'lower' when both H1 and H2 have a Holm-adjusted p below 0.05 and the difference has one sign,
    otherwise 'none' (the pre-registered wording: no difference found)."""
    rows = [pair_row(generated, f"NCM against {q}") for q in ("Qwen3-0.6B", "Qwen3-1.7B")]
    if all(holm < 0.05 and diff > 0 for diff, holm in rows):
        return "higher"
    if all(holm < 0.05 and diff < 0 for diff, holm in rows):
        return "lower"
    return "none"


def system_row(generated, system):
    for line in generated.splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells[0] == system and len(cells) == 11:
            return cells
    raise AssertionError(f"no system row for {system}")


def reading_counts(examples):
    """system -> (labelled unsupported, documents, flagged at 0.07, labelled and flagged), from the examples section."""
    found = {}
    pattern = re.compile(r"\* \*\*(.+?):\*\* labelled unsupported (\d+) of (\d+); flagged by the scorer (\d+) of \d+\. "
                         r"The scorer flagged (\d+) of the \d+ labelled unsupported")
    for m in pattern.finditer(examples):
        found[m.group(1)] = tuple(int(g) for g in m.groups()[1:])
    return found


def cut_articles(path=NCM_SUMMARIES):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return sum(1 for r in rows if r.get("truncated")), len(rows)


def decision_problems(text, cut=None):
    """What is wrong with the decision section of a results text; an empty list when it holds."""
    decision, generated, examples = blocks(text)
    if not decision:
        return [f"the file has no '{HEADING}' section"]
    problems = []
    lines = text.splitlines()
    if lines.index(HEADING) > next(i for i, ln in enumerate(lines) if ln.startswith(GENERATED_BEGIN)):
        problems.append("the decision comes after the generated table; it belongs first")
    body = decision.split("\n", 1)[1]
    headline = next((p for p in body.split("\n\n") if p.strip()), "")

    # the direction follows the table
    direction = expected_direction(generated)
    if direction == "higher" and "higher than" not in headline:
        problems.append("the headline does not say NCM's share is higher, as the table does")
    if direction == "lower" and "lower than" not in headline:
        problems.append("the headline does not say NCM's share is lower, as the table does")
    if direction == "none" and "no difference found" not in headline:
        problems.append("the headline does not say 'no difference found', as the rule requires")
    if direction != "lower" and "lower than" in headline:
        problems.append("the headline says NCM is lower, the table says it is not")
    if direction != "higher" and "higher than" in headline:
        problems.append("the headline says NCM is higher, the table says it is not")
    for needed in ("exact McNemar", "below 0.05", "not supported"):
        if needed not in body:
            problems.append(f"the decision does not say '{needed}'")
    if "H3" not in body or "supported" not in body.split("H3", 1)[-1]:
        problems.append("the decision does not give the verdict on H3")

    # every figure is a figure of the generated table or the examples section
    held = set(FIGURE.findall(generated + "\n" + examples))
    for figure in FIGURE.findall(decision):
        if figure not in held:
            problems.append(f"figure {figure} is in the decision and in neither the generated table nor the examples")

    # the shares of the four systems, with their intervals
    for system in SYSTEMS:
        cells = system_row(generated, system)
        share = cells[3]                      # '76.0% (66.8 to 83.3)'
        if share.split()[0] not in decision:
            problems.append(f"the share of {system} ({share.split()[0]}) is not in the decision")
    for q in ("Qwen3-0.6B", "Qwen3-1.7B"):
        diff, holm = pair_row(generated, f"NCM against {q}")
        if f"{diff:+.1f}" not in decision:
            problems.append(f"the difference {diff:+.1f} points against {q} is not in the decision")
        if f"{holm:.3g}" not in decision:
            problems.append(f"the Holm-adjusted p {holm:.3g} against {q} is not in the decision")

    # the counts it quotes from the AI reading
    counts = reading_counts(examples)
    if set(counts) != {"NCM", "Qwen3-0.6B", "Qwen3-1.7B", "Reference (control)"}:
        problems.append("the examples section does not hold the four reading counts")
    else:
        n = counts["NCM"][1]
        ncm_read, q06_read, q17_read = counts["NCM"][0], counts["Qwen3-0.6B"][0], counts["Qwen3-1.7B"][0]
        reader_gaps = (round(100 * (ncm_read - q06_read) / n), round(100 * (ncm_read - q17_read) / n))
        scorer_gaps = (round(100 * (counts["NCM"][2] - counts["Qwen3-0.6B"][2]) / n),
                       round(100 * (counts["NCM"][2] - counts["Qwen3-1.7B"][2]) / n))
        for phrase in (f"{reader_gaps[0]} and {reader_gaps[1]} points", f"{scorer_gaps[0]} and {scorer_gaps[1]} points",
                       f"{counts['Qwen3-0.6B'][3]} of the {q06_read}", f"{counts['Qwen3-1.7B'][3]} of the {q17_read}",
                       f"{counts['NCM'][3]} of the {ncm_read}", f"{counts['NCM'][2]} NCM summaries"):
            if phrase not in decision:
                problems.append(f"the decision does not quote '{phrase}' from the examples section")

    # the control, the reader and the article cut
    reference_flagged = system_row(generated, "Reference (control)")[2]
    if f"{reference_flagged} of 100" not in decision:
        problems.append(f"the decision does not name the reference control at {reference_flagged} of 100")
    for needed in ("one AI reader", "first 20 documents", "overstated"):
        if needed not in decision:
            problems.append(f"the decision does not say '{needed}'")
    if cut is not None and f"{cut[0]} of {cut[1]} articles" not in decision:
        problems.append(f"the decision does not say {cut[0]} of {cut[1]} articles are cut at 512 tokens")
    return problems


needs_results = pytest.mark.skipif(not RESULTS_FILE.exists(), reason="the results file has not been written yet")


@needs_results
def test_committed_results_hold_a_decision_section_that_agrees_with_the_tables():
    assert decision_problems(RESULTS_FILE.read_text(encoding="utf-8"), cut_articles()) == []


@needs_results
def test_the_decision_sits_outside_both_generated_blocks():
    text = RESULTS_FILE.read_text(encoding="utf-8")
    lines = text.splitlines()
    at = lines.index(HEADING)
    begins = [i for i, ln in enumerate(lines) if ln.startswith("<!-- BEGIN")]
    ends = [i for i, ln in enumerate(lines) if ln.startswith("<!-- END")]
    assert len(begins) == len(ends) == 2
    assert all(not (b < at < e) for b, e in zip(begins, ends))
    assert at < min(begins)


@needs_results
def test_the_article_cut_count_is_the_one_in_the_saved_articles():
    cut, total = cut_articles()
    assert total == 100
    assert f"{cut} of {total} articles" in blocks(RESULTS_FILE.read_text(encoding="utf-8"))[0]


# ---- the checker must notice damage ----------------------------------------------------------------------------

def damaged(old, new, count=1):
    text = RESULTS_FILE.read_text(encoding="utf-8")
    decision = blocks(text)[0]
    assert decision.count(old) >= 1, f"{old!r} is not in the decision section"
    return text.replace(decision, decision.replace(old, new, count))


@needs_results
@pytest.mark.parametrize("old,new,expected", [
    ("76.0%", "67.0%", "share of NCM"),                       # a share edited by hand
    ("2.44e-16", "2.44e-15", "Holm-adjusted p"),              # a p-value edited by hand
    ("+65.0", "+56.0", "difference"),                         # a difference edited by hand
    ("higher than", "lower than", "lower"),                   # the direction reversed
    ("1 of the 7", "3 of the 7", "does not quote"),           # a count from the AI reading edited
    ("55 of 100", "35 of 100", "reference control"),          # the control's count edited
    ("one AI reader", "two readers", "one AI reader"),        # the reader's limit dropped
    ("overstated", "exact", "overstated"),                    # the verdict on the gap dropped
])
def test_one_edited_figure_or_word_in_the_decision_is_found(old, new, expected):
    problems = decision_problems(damaged(old, new), cut_articles())
    assert any(expected in p for p in problems), problems


@needs_results
def test_an_invented_figure_in_the_decision_is_found():
    problems = decision_problems(damaged("(paired bootstrap 95%", "(about 12.5% of them, paired bootstrap 95%"),
                                 cut_articles())
    assert any("12.5%" in p for p in problems), problems


@needs_results
def test_a_missing_decision_section_is_one_clear_problem():
    text = RESULTS_FILE.read_text(encoding="utf-8").replace(HEADING, "## Something else")
    assert decision_problems(text, cut_articles()) == [f"the file has no '{HEADING}' section"]


@needs_results
def test_a_decision_moved_after_the_generated_table_is_found():
    text = RESULTS_FILE.read_text(encoding="utf-8")
    decision = blocks(text)[0]
    moved = text.replace(decision, "") + "\n" + decision + "\n"
    assert any("belongs first" in p for p in decision_problems(moved, cut_articles()))


@needs_results
def test_a_changed_article_cut_count_is_found():
    problems = decision_problems(RESULTS_FILE.read_text(encoding="utf-8"), (38, 100))
    assert any("38 of 100 articles" in p for p in problems), problems


def table(diff06, holm06, diff17, holm17):
    return "\n".join([
        "| Pair | a | b | c | d | Difference | p | Holm | R |",
        "|---|---|---|---|---|---|---|---|---|",
        f"| NCM against Qwen3-0.6B | 1 | 9 | 1 | 1 | {diff06:+.1f} (-40.0 to -20.0) | 0.001 | {holm06} (H1) | +1.0 (0 to 2) |",
        f"| NCM against Qwen3-1.7B | 1 | 9 | 1 | 1 | {diff17:+.1f} (-40.0 to -20.0) | 0.001 | {holm17} (H2) | +1.0 (0 to 2) |"])


@pytest.mark.parametrize("rows,expected", [
    ((65.0, 2.44e-16, 65.0, 1.64e-17), "higher"),       # the committed outcome
    ((-30.0, 0.001, -25.0, 0.002), "lower"),            # the outcome the pre-registered wording expects
    ((5.0, 0.4, 3.0, 0.8), "none"),                     # no difference found
    ((65.0, 0.04999, 65.0, 0.001), "higher"),           # boundary: just below alpha
    ((65.0, 0.05, 65.0, 0.001), "none"),                # boundary: exactly alpha is not below it
    ((-30.0, 0.001, 20.0, 0.001), "none"),              # significant in opposite directions
    ((65.0, 0.001, 5.0, 0.4), "none"),                  # one of the two is not significant
])
def test_the_direction_follows_the_table_and_the_alpha_boundary(rows, expected):
    assert expected_direction(table(*rows)) == expected


def test_a_pair_row_that_is_missing_is_an_error_not_a_default():
    with pytest.raises(AssertionError):
        pair_row(table(65.0, 0.001, 65.0, 0.001), "NCM against Nobody")


# ---- the outline passage quotes the results file (acceptance criterion of task 4.4) ----------------------------

OUTLINE = Path("/Users/ben/Dropbox/projects/deterministic_ai/DETAILED-OUTLINE.md")
needs_outline = pytest.mark.skipif(not OUTLINE.exists(), reason="the book outline is not on this machine")
DECIMALS = re.compile(r"\d+\.\d+(?:e-\d+)?|\d\.\d+e-\d+")
PASSAGE_START = "We ran the XSum checkpoint"
PASSAGE_END = "does not build on it"


def outline_passage(text):
    """The sentences task 4.4 added to heading 4.3 of the landscape chapter; an empty string when they are not there."""
    start = text.find(PASSAGE_START)
    end = text.find(PASSAGE_END, start) if start >= 0 else -1
    return text[start:end + len(PASSAGE_END)] if end >= 0 else ""


def outline_problems(outline_text, results_text):
    """What is wrong with the outline passage compared with the results file; an empty list when it holds."""
    passage = outline_passage(outline_text)
    if not passage:
        return ["the outline has no passage that starts 'We ran the XSum checkpoint' and ends 'does not build on it'"]
    problems = []
    _, generated, examples = blocks(results_text)
    decision = blocks(results_text)[0]
    held = set(DECIMALS.findall(results_text))
    for figure in DECIMALS.findall(passage):
        if figure not in held:
            problems.append(f"figure {figure} is in the outline and not in the results file")
    wanted = [f"{system_row(generated, s)[2]} of 100" for s in SYSTEMS]
    counts = reading_counts(examples)
    if len(counts) == 4:
        n = counts["NCM"][1]
        reader = [round(100 * (counts["NCM"][0] - counts[q][0]) / n) for q in ("Qwen3-0.6B", "Qwen3-1.7B")]
        scorer = [round(100 * (counts["NCM"][2] - counts[q][2]) / n) for q in ("Qwen3-0.6B", "Qwen3-1.7B")]
        wanted += [f"{counts['NCM'][0]} NCM, {counts['Qwen3-0.6B'][0]} Qwen3-0.6B and {counts['Qwen3-1.7B'][0]} Qwen3-1.7B",
                   f"{reader[0]} and {reader[1]} points", f"{scorer[0]} and {scorer[1]}",
                   f"{counts['Qwen3-0.6B'][3]} of the {counts['Qwen3-0.6B'][0]} and "
                   f"{counts['Qwen3-1.7B'][3]} of the {counts['Qwen3-1.7B'][0]}"]
    for phrase in wanted:
        if phrase not in passage:
            problems.append(f"the outline does not quote '{phrase}' from the results file")
    if "higher" not in passage or "lower than" in passage:
        problems.append("the outline passage does not say NCM's share is higher")
    for needed in ("one AI reader", "no second reader", "[A: our run"):
        if needed not in passage:
            problems.append(f"the outline passage does not say '{needed}'")
    if "—" in passage:
        problems.append("the outline passage holds an em-dash")
    if "no run of ours yet" in outline_text:
        problems.append("the outline still says 'no run of ours yet'")
    if not decision:
        problems.append("the results file has no decision section")
    return problems


@needs_results
@needs_outline
def test_the_outline_passage_quotes_the_results_file():
    problems = outline_problems(OUTLINE.read_text(encoding="utf-8"), RESULTS_FILE.read_text(encoding="utf-8"))
    assert problems == []


@needs_results
@needs_outline
@pytest.mark.parametrize("old,new,expected", [
    ("66.8%", "68.8%", "68.8"),                       # an interval end edited
    ("2.44e-16", "2.4e-15", "2.4e-15"),               # a p-value edited
    ("76 of 100", "67 of 100", "76 of 100"),          # a count edited
    ("1 of the 7", "3 of the 7", "1 of the 7"),       # a reader count edited
    ("higher than each Qwen model", "lower than each Qwen model", "higher"),
])
def test_one_edited_figure_in_the_outline_passage_is_found(old, new, expected):
    outline = OUTLINE.read_text(encoding="utf-8")
    passage = outline_passage(outline)
    assert old in passage, f"{old!r} is not in the outline passage"
    problems = outline_problems(outline.replace(passage, passage.replace(old, new, 1)),
                                RESULTS_FILE.read_text(encoding="utf-8"))
    assert any(expected in p for p in problems), problems


def test_an_outline_without_the_passage_is_one_clear_problem():
    problems = outline_problems("   - 4.3 Cheaper generation ... no run of ours yet", "# results")
    assert problems == ["the outline has no passage that starts 'We ran the XSum checkpoint' and ends 'does not build on it'"]


# ---- the draft key sentence of the landscape chapter ----------------------------------------------------------

KEY_SENTENCE_START = '- "Next-concept modeling (arXiv 2610.14162'


def key_sentence(text):
    return next((ln for ln in text.splitlines() if ln.startswith(KEY_SENTENCE_START)), "")


def key_sentence_problems(outline_text, results_text):
    line = key_sentence(outline_text)
    if not line:
        return ["the outline has no draft key sentence about next-concept modeling"]
    generated = blocks(results_text)[1]
    problems = []
    for system in ("NCM", "Qwen3-0.6B"):
        phrase = f"{system_row(generated, system)[2]} of 100"
        if phrase not in line:
            problems.append(f"the key sentence does not quote '{phrase}' from the results file")
    for stale in ("good generation", "not yet something a reader can run"):
        if stale in line:
            problems.append(f"the key sentence still says '{stale}', which the measurement contradicts")
    return problems


@needs_results
@needs_outline
def test_the_draft_key_sentence_agrees_with_the_measurement():
    problems = key_sentence_problems(OUTLINE.read_text(encoding="utf-8"), RESULTS_FILE.read_text(encoding="utf-8"))
    assert problems == []


@needs_results
@needs_outline
@pytest.mark.parametrize("old,new,expected", [
    ("76 of 100", "67 of 100", "76 of 100"),
    ("11 of 100", "12 of 100", "11 of 100"),
])
def test_one_edited_count_in_the_key_sentence_is_found(old, new, expected):
    outline = OUTLINE.read_text(encoding="utf-8")
    line = key_sentence(outline)
    assert old in line
    problems = key_sentence_problems(outline.replace(line, line.replace(old, new, 1)),
                                     RESULTS_FILE.read_text(encoding="utf-8"))
    assert any(expected in p for p in problems), problems


def test_the_old_key_sentence_is_found_stale():
    old = ('- "Next-concept modeling (arXiv 2610.14162, a preprint) predicts whole levels of codes in parallel; it makes '
           'good generation more affordable, and it is not yet something a reader can run."')
    generated = "\n".join(["| System | a | b | c | d | e | f | g | h | i | j |", "|---|---|---|---|---|---|---|---|---|---|---|"]
                          + [f"| {s} | 100 | {k} | 1% | 1% | 0 | 0 | 1 | 1 | 0 | 1 |" for s, k in
                             (("NCM", 76), ("Qwen3-0.6B", 11), ("Qwen3-1.7B", 11), ("Reference (control)", 55))])
    results = f"<!-- BEGIN GENERATED x -->\n{generated}\n<!-- END GENERATED -->"
    problems = key_sentence_problems(old, results)
    assert len(problems) == 4, problems
    assert key_sentence_problems("no such line", results) == ["the outline has no draft key sentence about next-concept modeling"]
