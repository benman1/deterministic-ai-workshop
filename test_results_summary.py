"""Tests for data/results/RESULTS_gate_rules_dupes.md (task 4.1 of docs/gate_rules_dedup_plan.md).

The summary holds one table per phase with headline numbers copied from the three results files,
one paragraph per phase on what the result shows and does not show, and the commit hashes. Every
number in it must appear in a results JSON, each table row is pinned to the JSON field it quotes
(read from the file, never hard-coded here), and every commit hash must exist in git.

Probe 20's results.json has a `rule_errors` field that names test message ids with their gold
labels. The number walk skips that key, so no test label is read here.
"""
import copy
import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parent
RES = ROOT / "data" / "results"
SUMMARY = RES / "RESULTS_gate_rules_dupes.md"
GATE = RES / "21_state_gate" / "results.json"
RULES = RES / "22_rules_loop" / "results.json"
DUPES = RES / "23_duplicate_share" / "results.json"
PROBE_20 = RES / "20_rules_before_model" / "results.json"
ROUND_FILES = sorted((RES / "22_rules_loop").glob("round_*.json"))

SKIP_KEYS = {"rule_errors"}
BRITISH = re.compile(
    r"\b(?:generalis|normalis|optimis|recognis|summaris|organis)(?:e|es|ed|ing|ation)\b|"
    r"behaviour|colour|labelled|favour|\banalyse|\bcentre\b|\bprogramme\b",
    re.IGNORECASE,
)
STATE_ORDER = ("unverified", "verified_ineligible", "verified_eligible")
DUPE_ORDER = ("banking77_train", "banking77_test", "meridian_all", "meridian_test")
# The commit of each results file is the last commit that touched it; the code commits are named
# beside it. Order matters for phase 2: protocol, then frozen rules, then the test result.
PHASE_RESULT_FILES = {
    "Phase 1": "data/results/21_state_gate/results.json",
    "Phase 2": "data/results/22_rules_loop/results.json",
    "Phase 3": "data/results/23_duplicate_share/results.json",
}
PROTOCOL_COMMIT = "6123dba"
FROZEN_RULES_COMMIT = "fc8b14a"


def load():
    return {
        "gate": json.loads(GATE.read_text()),
        "rules": json.loads(RULES.read_text()),
        "dupes": json.loads(DUPES.read_text()),
        "p20": json.loads(PROBE_20.read_text()),
        "rounds": [json.loads(p.read_text()) for p in ROUND_FILES],
    }


# ---------------------------------------------------------------- number handling


def walk_numbers(node, out):
    """Collect every numeric value in a parsed JSON tree, plus list lengths, in the ways a table prints them."""
    if isinstance(node, bool):
        return
    if isinstance(node, (int, float)):
        out.add(str(node))
        out.add(f"{node:.3f}")
        out.add(f"{node:.4f}")
        if float(node).is_integer():
            out.add(str(int(node)))
            out.add(f"{int(node):,}".replace(",", ""))
    elif isinstance(node, dict):
        for key, value in node.items():
            if key not in SKIP_KEYS:
                walk_numbers(value, out)
    elif isinstance(node, list):
        out.add(str(len(node)))
        for value in node:
            walk_numbers(value, out)


def revisions_used(rounds):
    """A revision follows every scored round whose rules file is not the final one."""
    return sum(1 for r in rounds if r["rules_file"] != "rules_final.py")


def allowed_numbers(data):
    out = set()
    for key in ("gate", "rules", "dupes", "p20"):
        walk_numbers(data[key], out)
    for r in data["rounds"]:
        walk_numbers(r, out)
    out.add(str(revisions_used(data["rounds"])))
    return out


NUMBER = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?!\w)")


def numbers_in(text):
    """Numbers in prose and tables. Code spans are removed; 'Phase 1' and 'probe 21' are names, not measurements."""
    text = re.sub(r"`[^`]*`", " ", text)
    text = re.sub(r"\b(?:phase|probe)s? \d+", " ", text, flags=re.IGNORECASE)
    return [m.replace(",", "") for m in NUMBER.findall(text)]


def num(x):
    return f"{x:,}"


def d3(x):
    return f"{x:.3f}"


def d4(x):
    return f"{x:.4f}"


# ---------------------------------------------------------------- text structure


def sections(text):
    """Map each '## ' heading to its body. The key '' holds the title and the lines before the first heading."""
    parts = re.split(r"(?m)^## ", text)
    out = {"": parts[0]}
    for part in parts[1:]:
        heading, _, body = part.partition("\n")
        out[heading.strip()] = body
    return out


def phase_body(secs, label):
    for heading, body in secs.items():
        if heading.startswith(label):
            return body
    return None


def table_rows(body):
    """Rows of the first table as lists of cell strings; the header is row 0, the separator is dropped."""
    rows = []
    for line in body.splitlines():
        if line.startswith("|") and not re.fullmatch(r"[|\s:-]+", line):
            rows.append([c.strip() for c in line.strip().strip("|").split("|")])
    return rows


def paragraphs(body):
    blocks = [b.strip() for b in re.split(r"\n\s*\n", body) if b.strip()]
    return [b for b in blocks if not b.startswith("|") and not b.startswith("#")]


def hashes_in(text):
    return re.findall(r"`([0-9a-f]{7})`", text)


# ---------------------------------------------------------------- git


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def in_git():
    return git("rev-parse", "--git-dir").returncode == 0


def is_commit(h):
    return git("cat-file", "-t", h).stdout.strip() == "commit"


def last_commit_of(path):
    return git("log", "-1", "--format=%h", "--", path).stdout.strip()


def is_ancestor(older, newer):
    return git("merge-base", "--is-ancestor", older, newer).returncode == 0


# ---------------------------------------------------------------- what each table must hold


def expected_phase1(data):
    gate = data["gate"]
    n = gate["n_messages"]
    rows = []
    for name in STATE_ORDER:
        s = gate["states"][name]
        rows.append([
            f"{s['state']['days']} day",
            "offered" if s["refund_offered"] else "withheld",
            f"{s['ungated']['executable']} of {n}",
            f"{s['gated']['executable']} of {n}",
        ])
    return rows


def expected_phase2(data):
    r, p20 = data["rules"], data["p20"]["test"]
    wa, sh, enc, ret = r["rules_answered"], r["rules_answered_share"], r["encoder_alone"], r["rules_then_encoder"]
    mc, co = r["mcnemar"], r["cascade_overlap"]

    def wil(block):
        lo, hi = block["wilson"]
        return f"{d3(block['accuracy'])}, Wilson {d3(lo)} to {d3(hi)}"

    cal = data["rounds"][-1]["with_kept"]["calibration"]
    rows = [
        ["Rule groups kept", str(len(r["kept"])), str(len(data["p20"]["keep"]))],
        ["Revision rounds", str(revisions_used(data["rounds"])), "none"],
        ["answered by a rule", f"{sh['right']} of {sh['n']} ({wil(sh)})", f"{p20['rules_fired']} of {p20['n']}"],
        ["Right among", f"{wa['right']} of {wa['n']} ({wil(wa)})", f"{p20['rules_right']} of {p20['rules_fired']}"],
        ["Encoder alone", f"{enc['right']} of {enc['n']} ({wil(enc)})", f"{p20['encoder_right']} of {p20['n']}"],
        ["Rules then encoder", f"{ret['right']} of {ret['n']} ({wil(ret)})", f"{p20['rules_then_encoder_right']} of {p20['n']}"],
        ["McNemar", f"b {mc['b']}, c {mc['c']}, exact p {mc['p']}", "not run"],
        ["no kept rule group fires", f"{r['test_messages_no_kept_group_fires']} of {r['n']}", "not recorded"],
        ["Calibration", f"{cal['right']} of {cal['answered']}", "not recorded"],
    ]
    if co is not None:
        rows.append(["cascade", f"{co['rule_answered_and_escalated']} of {co['rule_answered']} "
                     f"({co['rule_answered_and_escalated_right']} of those {co['rule_answered_and_escalated']} right)",
                     "not recorded"])
    return rows


def expected_phase3(data):
    d = data["dupes"]
    rows = []
    for key in DUPE_ORDER:
        f = d["files"][key]
        lo, hi = f["wilson"]
        rows.append([num(f["n"]), str(f["duplicates"]), d4(f["share"]), f"{d4(lo)} to {d4(hi)}"])
    t = d["banking77_test_in_train"]
    lo, hi = t["wilson"]
    rows.append([num(t["n"]), str(t["in_train"]), d4(t["share"]), f"{d4(lo)} to {d4(hi)}"])
    return rows


def pin_rows(body, expected, name):
    """Each expected row i must match body row i+1 cell by cell (substring), after the header."""
    problems = []
    rows = table_rows(body)
    if not rows:
        return [f"{name}: no table"]
    body_rows = rows[1:]
    if len(body_rows) != len(expected):
        problems.append(f"{name}: table has {len(body_rows)} rows, expected {len(expected)}")
    for i, (row, want) in enumerate(zip(body_rows, expected), start=1):
        # Phase 1 and 3 expectations omit the label cell (the label is prose); phase 2 starts with a label fragment.
        offset = len(row) - len(want)
        if offset < 0:
            problems.append(f"{name} row {i}: has {len(row)} cells, expected at least {len(want)}")
            continue
        for cell, value in zip(row[offset:], want):
            if value not in cell:
                problems.append(f"{name} row {i}: cell '{cell}' lacks '{value}'")
    return problems


def pin_phase2(body, expected):
    problems = []
    rows = table_rows(body)
    if not rows:
        return ["Phase 2: no table"]
    body_rows = rows[1:]
    if len(body_rows) != len(expected):
        problems.append(f"Phase 2: table has {len(body_rows)} rows, expected {len(expected)}")
    for i, (row, want) in enumerate(zip(body_rows, expected), start=1):
        if len(row) != 3:
            problems.append(f"Phase 2 row {i}: needs 3 cells (measure, this run, probe 20), has {len(row)}")
            continue
        label, value, baseline = want
        if label not in row[0]:
            problems.append(f"Phase 2 row {i}: label '{row[0]}' lacks '{label}'")
        if value not in row[1]:
            problems.append(f"Phase 2 row {i}: cell '{row[1]}' lacks '{value}'")
        if baseline not in row[2]:
            problems.append(f"Phase 2 row {i}: probe 20 cell '{row[2]}' lacks '{baseline}'")
    return problems


# ---------------------------------------------------------------- the checker


def check_summary(text, data, check_git=True):
    """Return a list of problems; an empty list means the summary meets the task 4.1 acceptance."""
    problems = []
    secs = sections(text)
    allowed = allowed_numbers(data)

    for token in numbers_in(text):
        if token not in allowed:
            problems.append(f"number {token} is in no results JSON")

    p1, p2, p3 = (phase_body(secs, f"Phase {i}") for i in (1, 2, 3))
    for label, body in (("Phase 1", p1), ("Phase 2", p2), ("Phase 3", p3)):
        if body is None:
            problems.append(f"missing section '{label}'")
            continue
        found = len(paragraphs(body))
        if found != 1:
            problems.append(f"{label} needs exactly one paragraph after its table, found {found}")
    if p1 is not None:
        problems += pin_rows(p1, expected_phase1(data), "Phase 1")
        if "by construction" not in p1:
            problems.append("Phase 1 does not say the result is by construction")
        if data["gate"]["agent"] not in p1:
            problems.append(f"Phase 1 lacks the agent label '{data['gate']['agent']}'")
        if not data["gate"]["by_construction"]:
            problems.append("results.json no longer says by_construction")
    if p2 is not None:
        problems += pin_phase2(p2, expected_phase2(data))
        sc = data["rules"]["scenarios"]
        for phrase in (
            f"{sc['wrong_rule_answers']} wrong rule answers come from {sc['distinct_in_wrong_rule_answers']} scenarios",
            f"{sc['discordant_messages']} discordant messages come from {sc['distinct_in_discordant']} scenarios",
            f"{sc['in_split']} scenarios",
        ):
            if phrase not in p2:
                problems.append(f"Phase 2 lacks the exact text '{phrase}'")
        if data["rules"]["cascade_overlap"] is None:
            # The table row itself must read "not priced" with the reason. A sentence in the paragraph
            # that mentions the words does not count.
            row = next((c for c in table_rows(p2)[1:] if "cascade" in c[0]), None)
            reason = data["rules"].get("cascade_overlap_reason")
            if row is None:
                problems.append("cascade: overlap is null but the table has no cascade row reading 'not priced'")
            else:
                if "not priced" not in row[1]:
                    problems.append("cascade: overlap is null but the row does not say 'not priced'")
                if reason and reason not in row[1]:
                    problems.append("cascade: overlap is null but the row lacks the reason")
    if p3 is not None:
        problems += pin_rows(p3, expected_phase3(data), "Phase 3")
        if "not production logs" not in p3 and "not production traffic" not in p3:
            problems.append("Phase 3 does not say Banking77 is not production traffic")

    d, g, r = data["dupes"], data["gate"], data["rules"]
    headline = [
        f"{g['states']['unverified']['ungated']['executable']} of {g['n_messages']}",
        f"{g['states']['unverified']['gated']['executable']} of {g['n_messages']}",
        f"{r['rules_answered_share']['right']} of {r['n']}",
        f"{r['rules_then_encoder']['right']} of {r['n']}",
        f"{r['encoder_alone']['right']} of {r['n']}",
        str(r["mcnemar"]["p"]),
        f"{d['files']['banking77_train']['duplicates']} of {num(d['files']['banking77_train']['n'])}",
        f"{d['files']['meridian_all']['duplicates']} of {num(d['files']['meridian_all']['n'])}",
    ]
    for h in headline:
        if h not in secs[""]:
            problems.append(f"the opening lacks the headline '{h}'")

    if "—" in text or "–" in text:
        problems.append("dash character found; the plan bans em-dashes in prose")
    match = BRITISH.search(text)
    if match:
        problems.append(f"British spelling found: {match.group(0)}")

    spans = hashes_in(text)
    if len(set(spans)) < 3:
        problems.append(f"needs at least 3 distinct commit hashes, found {len(set(spans))}")
    if check_git:
        for h in sorted(set(spans)):
            if not is_commit(h):
                problems.append(f"commit {h} does not exist")
        for label, path in PHASE_RESULT_FILES.items():
            body = phase_body(secs, "Commits")
            last = last_commit_of(path)
            if body is None or f"`{last}`" not in body:
                problems.append(f"the Commits section lacks `{last}`, the last commit of {path} ({label})")
        if PROTOCOL_COMMIT not in spans or FROZEN_RULES_COMMIT not in spans:
            problems.append("the Commits section lacks the protocol or frozen rules commit")
        elif not is_ancestor(PROTOCOL_COMMIT, FROZEN_RULES_COMMIT) or not is_ancestor(
            FROZEN_RULES_COMMIT, last_commit_of(PHASE_RESULT_FILES["Phase 2"])
        ):
            problems.append("phase 2 commits are out of order: protocol, then frozen rules, then test result")

    for span in re.findall(r"`([^`]+)`", text):
        is_path = re.fullmatch(r"[\w./-]+\.(?:py|json|md|jsonl|ipynb)", span) is not None
        if is_path and ("/" in span or span in ("gate.py", "dupe_share.py")):
            if not (ROOT / span).exists():
                problems.append(f"path `{span}` does not exist")
    return problems


# ---------------------------------------------------------------- tests on the real summary


def real_text():
    return SUMMARY.read_text()


def test_summary_exists():
    assert SUMMARY.exists(), "data/results/RESULTS_gate_rules_dupes.md is missing"


@pytest.mark.skipif(not in_git(), reason="needs a git checkout to check commit hashes")
def test_summary_meets_the_acceptance():
    assert check_summary(real_text(), load()) == []


def test_summary_without_git_checks():
    assert check_summary(real_text(), load(), check_git=False) == []


def test_every_number_comes_from_a_results_json():
    data = load()
    allowed = allowed_numbers(data)
    assert [t for t in numbers_in(real_text()) if t not in allowed] == []


def test_five_numbers_are_found_by_grep_in_the_json_files():
    """The acceptance's spot check: pick five headline numbers and find each in a results JSON file's text."""
    data = load()
    g, r, d = data["gate"], data["rules"], data["dupes"]
    picks = [
        (str(g["states"]["unverified"]["ungated"]["executable"]), GATE),
        (str(r["rules_answered"]["right"]), RULES),
        (str(r["mcnemar"]["p"]), RULES),
        (str(d["files"]["banking77_train"]["duplicates"]), DUPES),
        (str(d["banking77_test_in_train"]["in_train"]), DUPES),
    ]
    text = real_text()
    for value, path in picks:
        assert re.search(rf"(?<![\w.]){re.escape(value)}(?!\w)", text), f"{value} not in the summary"
        assert re.search(rf"(?<![\w.]){re.escape(value)}(?!\w)", path.read_text()), f"{value} not in {path.name}"


def test_each_phase_has_exactly_one_paragraph_and_one_table():
    secs = sections(real_text())
    for i in (1, 2, 3):
        body = phase_body(secs, f"Phase {i}")
        assert body is not None
        assert len(paragraphs(body)) == 1
        assert table_rows(body)


def test_the_cascade_overlap_row_matches_the_json_state():
    data = load()
    body = phase_body(sections(real_text()), "Phase 2")
    if data["rules"]["cascade_overlap"] is None:
        row = next(c for c in table_rows(body)[1:] if "cascade" in c[0])
        assert "not priced" in row[1]
    else:
        assert any("cascade" in row[0] for row in table_rows(body))
        assert data["rules"]["cascade_overlap_reason"] is None


# ---------------------------------------------------------------- the checker catches errors (spot checks)


def mutate(old, new, count=1):
    text = real_text()
    assert old in text, f"test setup: '{old}' not in the summary"
    return text.replace(old, new, count)


def problems_for(text, data=None, check_git=False):
    return check_summary(text, data or load(), check_git=check_git)


def test_a_changed_count_in_a_table_is_rejected():
    data = load()
    right = data["rules"]["rules_answered"]["right"]
    problems = problems_for(mutate(f"{right} of {data['rules']['rules_answered']['n']}", f"{right + 1} of {data['rules']['rules_answered']['n']}"))
    assert any("Phase 2" in p for p in problems)


def test_a_changed_wilson_bound_is_rejected():
    data = load()
    lo = d3(data["rules"]["rules_answered"]["wilson"][0])
    wrong = d3(data["rules"]["rules_answered"]["wilson"][0] - 0.001)
    problems = problems_for(mutate(f"Wilson {lo}", f"Wilson {wrong}"))
    assert any("lacks" in p for p in problems)


def test_an_invented_number_is_rejected():
    problems = problems_for(mutate("0.625", "0.626"))
    assert any("0.626" in p for p in problems)


def test_a_changed_duplicate_share_is_rejected():
    data = load()
    share = d4(data["dupes"]["files"]["banking77_train"]["share"])
    problems = problems_for(mutate(share, "0.0006"))
    assert any("0.0006" in p or "Phase 3" in p for p in problems)


def test_a_missing_table_row_is_rejected():
    lines = real_text().splitlines()
    index = next(i for i, line in enumerate(lines) if line.startswith("| Banking77 train"))
    del lines[index]
    problems = problems_for("\n".join(lines) + "\n")
    assert any("Phase 3" in p and "rows" in p for p in problems)


def test_a_made_up_commit_hash_is_rejected():
    first = hashes_in(real_text())[0]
    problems = problems_for(mutate(f"`{first}`", "`abcdef0`"), check_git=True)
    assert any("abcdef0" in p and "does not exist" in p for p in problems)


def test_a_wrong_results_commit_is_rejected():
    last = last_commit_of(PHASE_RESULT_FILES["Phase 1"])
    other = last_commit_of(PHASE_RESULT_FILES["Phase 3"])
    problems = problems_for(mutate(f"`{last}`", f"`{other}`"), check_git=True)
    assert any(PHASE_RESULT_FILES["Phase 1"] in p for p in problems)


def test_dropping_by_construction_is_rejected():
    text = re.sub(r"by construction", "by design", real_text())
    assert any("by construction" in p for p in problems_for(text))


def test_a_second_paragraph_in_a_phase_is_rejected():
    marker = "\n## Phase 2"
    text = real_text().replace(marker, "\nAn extra paragraph.\n" + marker, 1)
    assert any("Phase 1 needs exactly one paragraph" in p for p in problems_for(text))


def test_a_dash_and_a_british_spelling_are_rejected():
    assert any("dash" in p for p in problems_for(real_text() + "\nA — B\n"))
    assert any("British" in p for p in problems_for(real_text() + "\nWe optimised it.\n"))


def test_a_missing_path_is_rejected():
    assert any("does not exist" in p for p in problems_for(real_text() + "\nSee `data/results/nope/results.json`.\n"))


def test_a_null_cascade_overlap_must_read_not_priced_with_its_reason():
    data = copy.deepcopy(load())
    data["rules"]["cascade_overlap"] = None
    data["rules"]["cascade_overlap_reason"] = "the escalation threshold needs a model load"
    problems = problems_for(real_text(), data)
    assert any("not priced" in p for p in problems)
    text = real_text()
    row = next(line for line in text.splitlines() if line.startswith("|") and "cascade" in line)
    fixed = text.replace(
        row,
        "| Rule-answered messages the cascade would escalate | not priced: the escalation threshold needs a model load | not recorded |",
    )
    assert not any(p.startswith("cascade") for p in problems_for(fixed, data))


def test_a_zero_count_row_keeps_its_lower_bound():
    """Boundary: 0 repeats gives share 0.0000 and a lower bound of 0.0000, and the table says so."""
    data = load()
    f = data["dupes"]["files"]["meridian_all"]
    assert f["duplicates"] == 0 and f["wilson"][0] == 0.0
    assert any(f"{d4(0.0)} to {d4(f['wilson'][1])}" in " ".join(row) for row in table_rows(phase_body(sections(real_text()), "Phase 3")))
