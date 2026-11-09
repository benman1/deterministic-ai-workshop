"""Tests for data/results/22_rules_loop/README.md (task 2.4 of docs/gate_rules_dedup_plan.md).

The README must hold a table with a probe 20 row and a row for this run, state the number of
revision rounds used, and carry three sentences on what the result shows and does not show.
Every number in the table and in those sentences must appear in a results JSON.

Probe 20's results.json has a `rule_errors` field that names test message ids with their gold
labels. The number walk below skips that key, so no test label is read here.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).parent
DIR = ROOT / "data" / "results" / "22_rules_loop"
README = DIR / "README.md"
PROBE_20 = ROOT / "data" / "results" / "20_rules_before_model" / "results.json"
RESULTS = DIR / "results.json"
ROUND_FILES = sorted(DIR.glob("round_*.json"))

SKIP_KEYS = {"rule_errors"}
SECTION = "## What it shows and what it does not"
BRITISH = re.compile(
    r"\b(?:generalis|normalis|optimis|recognis|summaris|organis)(?:e|es|ed|ing|ation)\b|"
    r"behaviour|colour|labelled|favour|\banalyse|\bcentre\b|\bprogramme\b",
    re.IGNORECASE,
)


def walk_numbers(node, out):
    """Collect every numeric value in a parsed JSON tree, plus list lengths, as strings."""
    if isinstance(node, bool):
        return
    if isinstance(node, (int, float)):
        out.add(str(node))
        out.add(f"{node:.3f}")
        if float(node).is_integer():
            out.add(str(int(node)))
    elif isinstance(node, dict):
        for key, value in node.items():
            if key not in SKIP_KEYS:
                walk_numbers(value, out)
    elif isinstance(node, list):
        out.add(str(len(node)))
        for value in node:
            walk_numbers(value, out)


def json_numbers():
    out = set()
    for path in [PROBE_20, RESULTS, *ROUND_FILES]:
        walk_numbers(json.loads(path.read_text()), out)
    return out


def revisions_used():
    """A revision follows every scored round whose rules file is not the final one."""
    count = 0
    for path in ROUND_FILES:
        if json.loads(path.read_text())["rules_file"] != "rules_final.py":
            count += 1
    return count


def table_rows(text):
    rows = [line for line in text.splitlines() if line.startswith("|")]
    return [r for r in rows if not re.fullmatch(r"[|\s:-]+", r)]


def numbers_in(text):
    """Numbers in prose: code spans are removed, and the name 'probe 20' is not a measurement."""
    text = re.sub(r"`[^`]*`", " ", text)
    text = re.sub(r"probe 20", " ", text, flags=re.IGNORECASE)
    return re.findall(r"\d+(?:\.\d+)?", text)


def shows_section(text):
    if SECTION not in text:
        return None
    return text.split(SECTION, 1)[1].strip()


def sentences(paragraph):
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", " ".join(paragraph.split())) if s]


def check_readme(text, allowed, probe20, run, revisions, phrases=()):
    """Return a list of problems; an empty list means the README meets the task 2.4 acceptance."""
    problems = []
    rows = table_rows(text)
    p20 = [r for r in rows if re.search(r"probe 20", r, re.IGNORECASE)]
    mine = [r for r in rows if re.search(r"this run", r, re.IGNORECASE)]
    if len(p20) != 1:
        problems.append(f"table needs exactly one probe 20 row, found {len(p20)}")
    if len(mine) != 1:
        problems.append(f"table needs exactly one 'this run' row, found {len(mine)}")
    for row, label, expected in ((p20, "probe 20", probe20), (mine, "this run", run)):
        if len(row) == 1:
            cells = set(re.findall(r"\d+(?:\.\d+)?", row[0]))
            for name, value in expected.items():
                if str(value) not in cells:
                    problems.append(f"{label} row lacks {name} = {value}")
    for phrase in phrases:
        if phrase not in text:
            problems.append(f"README lacks the exact text '{phrase}'")
    revision_lines = [line for line in text.splitlines() if "revision" in line.lower()]
    if not any(str(revisions) in re.findall(r"\d+", line) for line in revision_lines):
        problems.append(f"README does not state {revisions} revision rounds on a line that names revisions")
    section = shows_section(text)
    if section is None:
        problems.append(f"missing section '{SECTION}'")
    elif len(sentences(section)) != 3:
        problems.append(f"'{SECTION}' needs exactly 3 sentences, found {len(sentences(section))}")
    for token in numbers_in(text):
        if token not in allowed:
            problems.append(f"number {token} is in no results JSON")
    if "—" in text or "–" in text:
        problems.append("dash character found; the plan bans em-dashes in prose")
    match = BRITISH.search(text)
    if match:
        problems.append(f"British spelling found: {match.group(0)}")
    return problems


def expected_numbers():
    p20 = json.loads(PROBE_20.read_text())
    run = json.loads(RESULTS.read_text())
    probe20 = {
        "answered by a rule": p20["test"]["rules_fired"],
        "right among those": p20["test"]["rules_right"],
        "encoder alone right": p20["test"]["encoder_right"],
        "rules then encoder right": p20["test"]["rules_then_encoder_right"],
    }
    this_run = {
        "answered by a rule": run["rules_answered"]["n"],
        "right among those": run["rules_answered"]["right"],
        "encoder alone right": run["encoder_alone"]["right"],
        "rules then encoder right": run["rules_then_encoder"]["right"],
    }
    return probe20, this_run


def expected_phrases():
    """Values that must match one specific field, so a number found elsewhere cannot cover for them."""
    run = json.loads(RESULTS.read_text())
    low, high = run["rules_answered"]["wilson"]
    mc = run["mcnemar"]
    calibration = json.loads((DIR / "round_3.json").read_text())["with_kept"]["calibration"]
    scen = run["scenarios"]
    return [
        f"Wilson {low:.3f} to {high:.3f}",
        f"b {mc['b']}, c {mc['c']}, p {mc['p']}",
        f"{calibration['right']} of {calibration['answered']} right on calibration",
        f"{run['rules_answered']['right']} of {run['rules_answered']['n']} on test",
        f"{scen['wrong_rule_answers']} wrong rule answers come from {scen['distinct_in_wrong_rule_answers']} scenarios",
        f"{scen['discordant_messages']} discordant messages from {scen['distinct_in_discordant']} scenarios",
        f"{scen['in_split']} scenarios",
    ]


def problems_for(text):
    probe20, this_run = expected_numbers()
    return check_readme(text, json_numbers(), probe20, this_run, revisions_used(), expected_phrases())


def test_readme_exists():
    assert README.is_file(), "data/results/22_rules_loop/README.md is missing"


def test_readme_meets_acceptance():
    assert problems_for(README.read_text()) == []


def test_revisions_used_is_two():
    # round_1 and round_2 each led to a revision; round_3 only scores rules_final.py
    assert revisions_used() == 2


def test_probe_20_numbers_come_from_its_file():
    probe20, _ = expected_numbers()
    assert probe20 == {
        "answered by a rule": 24,
        "right among those": 22,
        "encoder alone right": 194,
        "rules then encoder right": 193,
    }


# Mutation tests: the checker must reject a README that breaks the acceptance.
def test_checker_rejects_an_invented_number():
    text = README.read_text().replace("192", "191", 1)
    assert any("191" in p for p in problems_for(text))


def test_checker_rejects_a_missing_probe_20_row():
    lines = [ln for ln in README.read_text().splitlines() if not re.search(r"^\|.*probe 20", ln, re.IGNORECASE)]
    assert any("probe 20 row" in p for p in problems_for("\n".join(lines)))


def test_checker_rejects_a_missing_this_run_row():
    lines = [ln for ln in README.read_text().splitlines() if not re.search(r"^\|.*this run", ln, re.IGNORECASE)]
    assert any("this run" in p for p in problems_for("\n".join(lines)))


def test_checker_rejects_a_wrong_cell_in_a_row():
    text = README.read_text()
    row = next(ln for ln in text.splitlines() if re.search(r"^\|.*this run", ln, re.IGNORECASE))
    assert any("lacks" in p for p in problems_for(text.replace(row, row.replace("95", "96"))))


def test_checker_rejects_a_wilson_bound_that_is_in_another_file():
    # 0.978 may appear elsewhere in the JSON files, but it is not this run's upper bound
    text = README.read_text().replace("0.883 to 0.977", "0.883 to 0.978")
    assert any("Wilson 0.883 to 0.977" in p for p in problems_for(text))


def test_checker_rejects_a_changed_mcnemar_value():
    text = README.read_text().replace("b 1, c 3, p 0.625", "b 1, c 3, p 0.375")
    assert any("b 1, c 3, p 0.625" in p for p in problems_for(text))


def test_checker_rejects_a_fourth_sentence():
    assert any("exactly 3 sentences" in p for p in problems_for(README.read_text().rstrip() + " One more claim here.\n"))


def test_checker_rejects_a_missing_section():
    assert any("missing section" in p for p in problems_for(README.read_text().replace(SECTION, "## Notes")))


def test_checker_rejects_a_dash_and_a_british_spelling():
    assert any("dash" in p for p in problems_for(README.read_text() + "\nThis — is wrong.\n"))
    assert any("British" in p for p in problems_for(README.read_text() + "\nWe normalise it.\n"))


def test_checker_rejects_a_wrong_revision_count():
    text = "\n".join(ln.replace("2", "3") if "revision" in ln.lower() else ln for ln in README.read_text().splitlines())
    assert any("revision" in p for p in problems_for(text))


def test_walk_skips_rule_errors_and_reads_no_label():
    out = set()
    walk_numbers({"rule_errors": [{"id": "x", "n": 987654}], "a": 5}, out)
    assert "987654" not in out and "5" in out


def test_walk_counts_list_lengths_and_rounds_floats():
    out = set()
    walk_numbers({"keep": ["a", "b", "c", "d"], "p": 0.9473684210526315}, out)
    assert "4" in out and "0.947" in out
