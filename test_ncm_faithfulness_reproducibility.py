"""Tests for the reproducibility record and the claim-evidence map of data/results/RESULTS_ncm_faithfulness.md (task 4.5).

Both sections are written by hand, after the examples section. Nothing computes them, so these tests tie them to
their sources. The reproducibility record must list the items the plan names (the NCM commit, the package versions,
the machine, the wall-clock per stage, the dataset versions, the threshold), and each value that a file in the
repository or in `~/ncm-study` can confirm is confirmed (a check whose source is not on this machine is skipped, not
passed). The claim-evidence map must have a row for every sentence the outline edit of task 4.4 added or changed: the
sentences are found in the outline by the same rule that the map's first words are matched against, so a sentence
added to the outline, or reworded, fails here until the map follows. `repro_problems` and `map_problems` return what is
wrong with a results text; the first tests run them on the committed file, the others on copies with one thing damaged.
"""
import hashlib
import json
import re
import subprocess
from datetime import datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).parent
RESULTS_FILE = ROOT / "data" / "results" / "RESULTS_ncm_faithfulness.md"
DATA = ROOT / "data" / "results" / "26_ncm_faithfulness"
NOTES = ROOT / "docs" / "ncm_faithfulness_notes.md"
STUDY = Path.home() / "ncm-study"
OUTLINE = Path("/Users/ben/Dropbox/projects/deterministic_ai/DETAILED-OUTLINE.md")

REPRO_HEADING = "## Reproducibility record (task 4.5)"
MAP_HEADING = "## Claim-evidence map (task 4.5)"
WHAT_RAN = "### What ran"
WALL = "### Wall-clock per stage"

REQUIRED_ITEMS = ("NCM source", "NCM checkpoint", "XSum test split", "AggreFact-XSum labels", "Scorer", "Threshold",
                  "Qwen3 models", "Statistics", "Software", "Machine", "Scripts")
SOURCES = ("this study", "NCM paper (preprint)", "vendor model card", "NCM release (GitHub, Hugging Face)",
           "author's decision")
# the sentences the outline edit added or changed: E is the edited sentence before the passage, N1 to N7 the passage
# task 4.4 added, K the draft key sentence
SENTENCE_IDS = ("E", "N1", "N2", "N3", "N4", "N5", "N6", "N7", "K")
PASSAGE_START = "We ran the XSum checkpoint"
EDITED_START = "It makes "
LIMITS_START = "Limits:"
KEY_START = '- "Next-concept modeling (arXiv 2610.14162'
MODEL_NAMES = re.compile(r"Qwen3-\d\.\dB")
TAGS = re.compile(r"\[(?:A|V)[^\]]*\]")
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?(?:e-\d+)?")


# ---- reading the results file -------------------------------------------------------------------------------

def section(text, heading):
    lines = text.splitlines()
    starts = [i for i, ln in enumerate(lines) if ln == heading]
    if not starts:
        return ""
    stop = next((i for i in range(starts[0] + 1, len(lines))
                 if lines[i].startswith("## ") or lines[i].startswith("<!--")), len(lines))
    return "\n".join(lines[starts[0]:stop])


def table_after(sec, subheading):
    """The data rows (cells) of the first pipe table after `subheading`; empty when there is none."""
    lines = sec.splitlines()
    start = next((i for i, ln in enumerate(lines) if ln == subheading), None)
    if start is None:
        return []
    rows, started = [], False
    for ln in lines[start + 1:]:
        if ln.startswith("|"):
            started = True
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            if not all(set(c) <= set("-: ") for c in cells):
                rows.append(cells)
        elif started:
            break
    return rows[1:]            # drop the header row


def without_new_sections(text):
    """The results text with the two sections of task 4.5 removed, so a figure cannot support itself."""
    out = text
    for heading in (REPRO_HEADING, MAP_HEADING):
        sec = section(out, heading)
        if sec:
            out = out.replace(sec, "")
    return out


# ---- the reference facts ------------------------------------------------------------------------------------

def sha256_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def last_commit(path, abbrev=10):
    out = subprocess.run(["git", "-C", str(ROOT), "log", "-1", f"--abbrev={abbrev}", "--format=%h", "--", str(path)],
                         capture_output=True, text=True)
    return out.stdout.strip() if out.returncode == 0 else ""


def study_versions():
    """name -> version read from the study venv, or {} when it is not on this machine."""
    python = STUDY / ".venv" / "bin" / "python"
    if not python.exists():
        return {}
    code = ("import sys, json\nfrom importlib.metadata import version\n"
            "names = ['torch', 'transformers', 'numpy', 'huggingface_hub', 'tokenizers', 'rouge_score']\n"
            "print(json.dumps({'python': sys.version.split()[0], **{n: version(n) for n in names}}))")
    out = subprocess.run([str(python), "-I", "-c", code], capture_output=True, text=True)
    return json.loads(out.stdout) if out.returncode == 0 else {}


def machine_facts():
    """(model, physical cores, logical cores, memory bytes) when sysctl answers, else ()."""
    try:
        vals = [subprocess.run(["sysctl", "-n", k], capture_output=True, text=True, check=True).stdout.strip()
                for k in ("hw.model", "hw.physicalcpu", "hw.logicalcpu", "hw.memsize")]
    except (OSError, subprocess.CalledProcessError):
        return ()
    return (vals[0], int(vals[1]), int(vals[2]), int(vals[3]))


def stage_minutes(name):
    """Minutes between the `start` and `end` lines of ~/ncm-study/out/<name>.stage; None when the file is not here."""
    path = STUDY / "out" / f"{name}.stage"
    if not path.exists():
        return None
    stamps = {}
    for ln in path.read_text().splitlines():
        for key in ("start", "end"):
            if ln.startswith(key + " "):
                stamps[key] = datetime.strptime(ln[len(key) + 1:].strip(), "%Y-%m-%d %H:%M:%S")
    return (stamps["end"] - stamps["start"]).total_seconds() / 60 if len(stamps) == 2 else None


def jsonl(name):
    return [json.loads(ln) for ln in (DATA / name).read_text(encoding="utf-8").splitlines() if ln.strip()]


def model_minutes(system, first_documents):
    """Summed model seconds of one system over documents 0 to 19, in minutes, from the committed summary files."""
    if system == "ncm":
        rows = jsonl("ncm_summaries.jsonl")
    else:
        rows = [r for r in jsonl("qwen_summaries.jsonl") if r["system"] == system]
    return sum(r["seconds"] for r in rows if r["index"] < first_documents) / 60


def compute_minutes(name):
    return sum(r["seconds"] for r in jsonl(name)) / 60


def hf_metadata(relative):
    """(revision, sha256) that Hugging Face recorded when the file was downloaded; () when it is not on this machine."""
    path = STUDY / relative
    if not path.exists():
        return ()
    lines = path.read_text().splitlines()
    return (lines[0].strip(), lines[1].strip())


def clone_commit():
    out = subprocess.run(["git", "-C", str(STUDY / "ncm"), "rev-parse", "HEAD"], capture_output=True, text=True)
    return out.stdout.strip() if out.returncode == 0 else ""


def notes_row(notes, label):
    m = re.search(rf"^\| {re.escape(label)} \| (.*) \|$", notes, re.M)
    return m.group(1) if m else ""


def facts():
    validation = json.loads((DATA / "scorer_validation.json").read_text(encoding="utf-8"))
    meta = json.loads((DATA / "scores.meta.json").read_text(encoding="utf-8"))
    notes = NOTES.read_text(encoding="utf-8")
    weights = re.search(r"weights commit ([0-9a-f]{40})", meta["runs"][0]["model"]).group(1)
    return {
        "validation": validation,
        "scorer_weights": weights,
        "aggrefact_sha256": validation["data"]["sha256"],
        "notes": notes,
        "reading_sha256": sha256_of(DATA / "ai_reading_first20.json"),
        "reading_commit": last_commit(DATA / "ai_reading_first20.json"),
        "examples_commit": last_commit(ROOT / "ncm_faithfulness_examples.py"),
        "study_versions": study_versions(),
        "machine": machine_facts(),
        "clone_commit": clone_commit(),
        "checkpoint": hf_metadata("artifacts/.cache/huggingface/download/xsum/generator.pt.metadata"),
        "tokenizer": hf_metadata("artifacts/.cache/huggingface/download/xsum/tokenizer.pt.metadata"),
        "passages": hf_metadata("data/.cache/huggingface/download/xsum/passages.pickle.metadata"),
        "references": hf_metadata("data/.cache/huggingface/download/xsum/reference_summaries.pickle.metadata"),
    }


def cell(rows, label, column=1):
    for r in rows:
        if r and r[0] == label:
            return r[column] if len(r) > column else ""
    return None


# ---- the reproducibility record -----------------------------------------------------------------------------

def repro_problems(text, f):
    """What is wrong with the reproducibility record of a results text; an empty list when it holds."""
    sec = section(text, REPRO_HEADING)
    if not sec:
        return [f"the file has no '{REPRO_HEADING}' section"]
    problems = []
    rows = table_after(sec, WHAT_RAN)
    if not rows:
        return [f"the record has no table under '{WHAT_RAN}'"]
    values = {}
    for item in REQUIRED_ITEMS:
        value = cell(rows, item)
        if value is None:
            problems.append(f"the record has no row for '{item}'")
        elif not value.strip():
            problems.append(f"the row '{item}' has no value")
        values[item] = value or ""

    def need(item, *strings):
        for s in strings:
            if s and s not in values[item]:
                problems.append(f"'{item}' does not hold {s!r}")

    v = f["validation"]
    th, test = v["threshold"], v["test"]
    low, high = test["interval_by_article"]
    need("Threshold", f"{th} for the primary outcome", f"{test['balanced_accuracy']:.4f} at {th}",
         f"{low:.4f} to {high:.4f}", f"{test['balanced_accuracy_at_0.5']:.4f} at 0.5",
         f"{v['val']['balanced_accuracy']:.4f}")
    need("Statistics", str(v["bootstrap"]["seed"]), "2,000")
    need("Scorer", v["model"]["id"], v["model"]["revision"], f["scorer_weights"])
    need("AggreFact-XSum labels", f["aggrefact_sha256"], "777", "558")
    need("Scripts", f["examples_commit"], f["reading_commit"], f["reading_sha256"][:12])
    ncm_commit = re.search(r"commit `([0-9a-f]{40})`", notes_row(f["notes"], "NCM source")).group(1)
    need("NCM source", ncm_commit, f["clone_commit"])
    for name, pin in re.findall(r"`([\w-]+)==([\d.]+)`", notes_row(f["notes"], "Pins that matter")):
        need("Software", f"`{name.replace('-', '_')}` {pin}" if name == "huggingface-hub" else f"`{name}` {pin}")
    need("NCM checkpoint", *f["checkpoint"], *f["tokenizer"])
    need("XSum test split", *f["passages"], *f["references"][1:])
    for n, label in (("0.6B", "Qwen3-0.6B"), ("1.7B", "Qwen3-1.7B")):
        commit = re.search(rf"`Qwen/Qwen3-{n}` weights commit `([0-9a-f]{{40}})`", f["notes"]).group(1)
        need("Qwen3 models", label, commit)
    sv = f["study_versions"]
    if sv:
        need("Software", f"Python {sv['python']}",
             *(f"`{k}` {sv[k]}" for k in ("torch", "transformers", "numpy", "huggingface_hub", "tokenizers", "rouge_score")))
    if f["machine"] and f["machine"][0] == "MacBookPro14,2":
        model, physical, logical, memory = f["machine"]
        need("Machine", model, f"{physical} physical", f"{logical} logical", f"{memory:,} bytes")

    problems += wall_problems(sec)
    return problems


# (stage, documents) -> how the minutes are confirmed: ("stage", file), ("model", system), ("meta", run index),
# ("compute", jsonl name); None when no file holds the figure
WALL_ROWS = {
    ("NCM", "0 to 19"): ("model", "ncm"),
    ("NCM, repeat to check repeatability", "0 to 19"): ("stage", "ncm_repeat_20"),
    ("NCM", "20 to 99"): ("stage", "ncm_20_99"),
    ("Qwen3-0.6B", "0 to 19"): ("model", "qwen3-0.6b"),
    ("Qwen3-0.6B", "20 to 99"): ("stage", "qwen06_20_99"),
    ("Qwen3-1.7B", "0 to 19"): ("model", "qwen3-1.7b"),
    ("Qwen3-1.7B", "20 to 99"): ("stage", "qwen17_20_99"),
    ("Reference (no model call)", "0 to 19"): None,
    ("Reference (no model call)", "20 to 99"): ("stage", "reference_20_99"),
    ("Scoring the summaries", "0 to 19"): ("meta", 0),
    ("Scoring the summaries", "20 to 99"): ("meta", 1),
    ("Scoring the summaries, re-score with the final script", "0 to 2"): ("stage", "score_rerun"),
    ("Scorer validation on AggreFact-XSum, validation rows", "777 rows"): ("compute", "scorer_scores_val.jsonl"),
    ("Scorer validation on AggreFact-XSum, test rows", "558 rows"): ("compute", "scorer_scores_test.jsonl"),
}
ROUNDING = 0.05 + 1e-9        # a minute count is written to one decimal, so it is at most half a unit of that digit off
GENERATION_TOTAL = "Generation, four systems, documents 0 to 99"
GENERATION_ROWS = [k for k in WALL_ROWS if k[0] in ("NCM", "Qwen3-0.6B", "Qwen3-1.7B", "Reference (no model call)")]


def wall_problems(sec):
    rows = table_after(sec, WALL)
    if not rows:
        return [f"the record has no table under '{WALL}'"]
    problems, found = [], {}
    for r in rows:
        if len(r) < 4:
            problems.append(f"a wall-clock row is short: {r}")
            continue
        found[(r[0], r[1])] = r
    for key, how in WALL_ROWS.items():
        if key not in found:
            problems.append(f"the wall-clock table has no row for {key[0]}, {key[1]}")
            continue
        try:
            minutes = float(found[key][2].split()[0])
        except ValueError:
            problems.append(f"{key[0]}, {key[1]}: '{found[key][2]}' does not start with a number of minutes")
            continue
        if how is None:
            continue
        kind, arg = how
        if kind == "stage":
            actual = stage_minutes(arg)
        elif kind == "model":
            actual = model_minutes(arg, 20)
        elif kind == "compute":
            actual = compute_minutes(arg)
        else:
            actual = json.loads((DATA / "scores.meta.json").read_text(encoding="utf-8"))["runs"][arg]["wall_seconds"] / 60
        if actual is not None and abs(round(actual, 2) - minutes) > ROUNDING:
            problems.append(f"{key[0]}, {key[1]}: the table says {minutes} minutes, the record ({arg}) gives {actual:.2f}")
    total = next((r for r in rows if r[0] == GENERATION_TOTAL), None)
    if total is None:
        problems.append(f"the wall-clock table has no '{GENERATION_TOTAL}' row")
    else:
        parts = [float(found[k][2].split()[0]) for k in GENERATION_ROWS if k in found]
        stated = float(total[2].split()[0])
        if abs(round(sum(parts), 2) - stated) > ROUNDING:
            problems.append(f"'{GENERATION_TOTAL}' says {stated} minutes, its rows add up to {sum(parts):.1f}")
    return problems


# ---- the claim-evidence map ---------------------------------------------------------------------------------

def outline_sentences(outline_text):
    """id -> sentence of the outline edit; an id is missing when the outline no longer has its sentence."""
    found = {}
    line = next((ln for ln in outline_text.splitlines() if PASSAGE_START in ln), "")
    if line:
        parts = re.split(r"(?<=[\]\.\)])\s+(?=[A-Z])", line)
        i = next((k for k, p in enumerate(parts) if p.startswith(PASSAGE_START)), None)
        if i is not None:
            if parts[i - 1].startswith(EDITED_START):
                found["E"] = parts[i - 1]
            for k in range(7):
                if i + k < len(parts) and not parts[i + k].startswith(LIMITS_START):
                    found[f"N{k + 1}"] = parts[i + k]
            found["_after"] = parts[i + 7] if i + 7 < len(parts) else ""
    key = next((ln for ln in outline_text.splitlines() if ln.startswith(KEY_START)), "")
    if key:
        found["K"] = key
    return found


def figures(sentence):
    """The numbers of a sentence, without the model names, the bracketed source tags and the arXiv id."""
    s = TAGS.sub(" ", MODEL_NAMES.sub("MODEL", sentence)).replace("2610.14162", "")
    return sorted({n.replace(",", "") for n in NUMBER.findall(s)})


def map_problems(results_text, outline_text):
    """What is wrong with the claim-evidence map compared with the outline; an empty list when it holds."""
    sec = section(results_text, MAP_HEADING)
    if not sec:
        return [f"the file has no '{MAP_HEADING}' section"]
    rows = table_after(sec, "### Rows")
    if not rows:
        return ["the map has no table under '### Rows'"]
    problems = []
    sentences = outline_sentences(outline_text)
    if not sentences.get("_after", "").startswith(LIMITS_START) and "N1" in sentences:
        problems.append(f"the outline passage has more than seven sentences after '{EDITED_START}...': the sentence "
                        f"after the seventh starts '{sentences.get('_after', '')[:40]}', not '{LIMITS_START}'")
    held = set(NUMBER.findall(without_new_sections(results_text)))
    groups = {}
    for r in rows:
        if len(r) != 6:
            problems.append(f"a map row does not have six cells: {r}")
            continue
        groups.setdefault(r[0], []).append(r)
    for sid in SENTENCE_IDS:
        if sid not in sentences:
            problems.append(f"the outline has no sentence {sid}")
            continue
        if sid not in groups:
            problems.append(f"sentence {sid} of the outline edit has no row in the map: {sentences[sid][:60]}...")
            continue
        sentence, group = sentences[sid], groups[sid]
        quote = group[0][1].strip("`").strip()
        if not quote or not sentence.lstrip('- "').startswith(quote):
            problems.append(f"sentence {sid}: the map's opening words {quote!r} are not how the outline sentence begins "
                            f"({sentence.lstrip('- ' + chr(34))[:40]!r})")
        mapped = " ".join(r[3] for r in group)
        for n in figures(sentence):
            if not re.search(rf"(?<![\d.]){re.escape(n)}(?![\d]|\.\d)", mapped.replace(",", "")):
                problems.append(f"sentence {sid}: the figure {n} of the outline is in no 'Number' cell of its rows")
        for r in group:
            if r[5] not in SOURCES:
                problems.append(f"sentence {sid}: the source {r[5]!r} is not one of {', '.join(SOURCES)}")
            for k, name in ((2, "claim"), (3, "number"), (4, "evidence")):
                if not r[k].strip():
                    problems.append(f"sentence {sid}: a row has an empty {name} cell")
            if r[5] == "this study":
                for n in re.findall(r"\d+\.\d+(?:e-\d+)?", r[3]):
                    if n not in held:
                        problems.append(f"sentence {sid}: {n} is in a 'this study' row and nowhere else in the results file")
    for sid in groups:
        if sid not in SENTENCE_IDS:
            problems.append(f"the map has rows for {sid}, which is not a sentence of the outline edit")
    return problems


# ---- the committed file -------------------------------------------------------------------------------------

needs_results = pytest.mark.skipif(not RESULTS_FILE.exists(), reason="the results file has not been written yet")
needs_outline = pytest.mark.skipif(not OUTLINE.exists(), reason="the book outline is not on this machine")


@pytest.fixture(scope="module")
def reference():
    return facts()


@pytest.fixture(scope="module")
def results_text():
    return RESULTS_FILE.read_text(encoding="utf-8")


@needs_results
def test_the_reproducibility_record_holds(results_text, reference):
    assert repro_problems(results_text, reference) == []


@needs_results
@pytest.mark.parametrize("item", REQUIRED_ITEMS)
def test_every_item_the_plan_names_has_a_row_with_a_value(results_text, item):
    rows = table_after(section(results_text, REPRO_HEADING), WHAT_RAN)
    assert (cell(rows, item) or "").strip(), f"no row or no value for {item}"


@needs_results
@needs_outline
def test_the_claim_evidence_map_has_a_row_for_every_sentence_of_the_outline_edit(results_text):
    assert map_problems(results_text, OUTLINE.read_text(encoding="utf-8")) == []


@needs_results
@needs_outline
def test_the_outline_has_all_nine_sentences_the_map_covers():
    sentences = outline_sentences(OUTLINE.read_text(encoding="utf-8"))
    assert [sid for sid in SENTENCE_IDS if sid not in sentences] == []
    assert sentences["E"].startswith("It makes ") and sentences["N7"].startswith("NCM is now a baseline")
    assert "good generation" not in sentences["E"], "the outline sentence still says 'good generation'"


# ---- damaged copies -----------------------------------------------------------------------------------------

def damage(text, heading, old, new):
    """The text with the first `old` inside the section under `heading` replaced by `new`."""
    sec = section(text, heading)
    assert sec.count(old) >= 1, f"{old!r} is not in the section {heading!r}"
    return text.replace(sec, sec.replace(old, new, 1))


@needs_results
@pytest.mark.parametrize("old,new,expected", [
    ("`torch` 2.2.2", "`torch` 2.3.0", "`torch` 2.2.2"),
    ("20261110", "20261111", "20261110"),
    ("| Threshold |", "| Cut-off |", "no row for 'Threshold'"),
    ("| Machine |", "| Computer |", "no row for 'Machine'"),
    ("0.07 for the primary outcome", "0.08 for the primary outcome", "0.07 for the primary outcome"),
    ("0.7043 at 0.07", "0.7430 at 0.07", "0.7043 at 0.07"),
    ("2 physical cores", "8 physical cores", "2 physical"),
    ("c70274273f489abc", "c70274273f489abd", "c70274273f489abc"),
])
def test_one_damaged_value_in_the_record_is_named(results_text, reference, old, new, expected):
    problems = repro_problems(damage(results_text, REPRO_HEADING, old, new), reference)
    assert any(expected in p for p in problems), problems


@needs_results
def test_a_wrong_total_or_a_wrong_stage_time_is_named(results_text, reference):
    sec = section(results_text, REPRO_HEADING)
    rows = table_after(sec, WALL)
    total = next(r for r in rows if r[0] == GENERATION_TOTAL)
    bad_total = damage(results_text, REPRO_HEADING, f"| {total[2]} |", "| 150.0 |")
    assert any("rows add up" in p for p in repro_problems(bad_total, reference))
    one = next(r for r in rows if r[0] == "NCM" and r[1] == "20 to 99")
    bad_row = damage(results_text, REPRO_HEADING, f"| NCM | 20 to 99 | {one[2]} |", "| NCM | 20 to 99 | 30.0 |")
    assert any("NCM, 20 to 99" in p for p in repro_problems(bad_row, reference))


@needs_results
@pytest.mark.parametrize("stated,named", [("35.9", False), ("35.8", True), ("36.0", True), ("35.98", True)])
def test_a_stage_time_is_checked_to_the_rounding_of_one_decimal(results_text, reference, stated, named):
    """The stage file gives 35.92 minutes: 35.9 is its rounding, 35.8 and 36.0 are not, and a second decimal is not allowed."""
    changed = damage(results_text, REPRO_HEADING, "| NCM | 20 to 99 | 35.9 |", f"| NCM | 20 to 99 | {stated} |")
    problems = [p for p in repro_problems(changed, reference) if p.startswith("NCM, 20 to 99")]
    assert bool(problems) is (named and stage_minutes("ncm_20_99") is not None), problems


@needs_results
@pytest.mark.parametrize("key,value,expected", [
    ("clone_commit", "f" * 40, "f" * 40),
    ("study_versions", {"python": "3.11.9", "torch": "9.9.9", "transformers": "4.55.4", "numpy": "1.26.4",
                        "huggingface_hub": "0.36.2", "tokenizers": "0.21.4", "rouge_score": "0.1.2"}, "`torch` 9.9.9"),
    ("machine", ("MacBookPro14,2", 8, 16, 17179869184), "8 physical"),
    ("checkpoint", ("0" * 40, "1" * 64), "0" * 40),
    ("examples_commit", "abcdef0123", "abcdef0123"),
])
def test_a_value_that_disagrees_with_its_source_is_named(results_text, reference, key, value, expected):
    """The record is right today; the same text checked against a different source must fail, whatever the source is."""
    problems = repro_problems(results_text, {**reference, key: value})
    assert any(expected in p for p in problems), problems


@needs_results
@needs_outline
def test_opening_words_that_do_not_start_the_outline_sentence_are_named(results_text):
    sec = section(results_text, MAP_HEADING)
    row = next(ln for ln in sec.splitlines() if ln.startswith("| N3 |"))
    changed = row.replace("A summary was flagged when its lowest sentence score was 0.07 or less",
                          "A summary was flagged when its highest sentence score was 0.07 or less", 1)
    assert changed != row
    problems = map_problems(results_text.replace(row, changed), OUTLINE.read_text(encoding="utf-8"))
    assert any("sentence N3" in p and "opening words" in p for p in problems), problems


def test_a_file_without_the_record_is_one_clear_problem(reference):
    assert repro_problems("# results", reference) == [f"the file has no '{REPRO_HEADING}' section"]
    assert map_problems("# results", "x") == [f"the file has no '{MAP_HEADING}' section"]


@needs_results
@needs_outline
def test_a_deleted_map_row_group_is_named(results_text):
    outline = OUTLINE.read_text(encoding="utf-8")
    sec = section(results_text, MAP_HEADING)
    kept = "\n".join(ln for ln in sec.splitlines() if not ln.startswith("| N5 |"))
    problems = map_problems(results_text.replace(sec, kept), outline)
    assert any("sentence N5" in p and "no row" in p for p in problems), problems


@needs_results
@needs_outline
def test_a_reworded_or_added_outline_sentence_is_named(results_text):
    outline = OUTLINE.read_text(encoding="utf-8")
    sentences = outline_sentences(outline)
    reworded = outline.replace(sentences["N3"], sentences["N3"].replace("76 of 100", "77 of 100"), 1)
    assert any("sentence N3" in p and "77" in p for p in map_problems(results_text, reworded))
    added = outline.replace(sentences["N7"], sentences["N7"] + " A tenth claim has been added here.", 1)
    assert any("more than seven sentences" in p for p in map_problems(results_text, added))
    opening = outline.replace("We ran the XSum checkpoint", "We ran the NCM checkpoint", 1)
    assert any("the outline has no sentence N1" in p for p in map_problems(results_text, opening))


@needs_results
@needs_outline
def test_a_source_outside_the_vocabulary_and_a_map_only_figure_are_named(results_text):
    outline = OUTLINE.read_text(encoding="utf-8")
    sec = section(results_text, MAP_HEADING)
    row = next(ln for ln in sec.splitlines() if ln.startswith("| N4 |"))
    cells = [c.strip() for c in row.strip().strip("|").split("|")]
    odd = row.replace(f"| {cells[5]} |", "| a blog post |")
    assert any("not one of" in p for p in map_problems(results_text.replace(row, odd), outline))
    invented = row.replace(cells[3], cells[3] + " 99.99")
    assert any("99.99" in p for p in map_problems(results_text.replace(row, invented), outline))


def test_the_figures_of_a_sentence_skip_model_names_tags_and_the_arxiv_id():
    s = ("NCM (arXiv 2610.14162) was run on 100 articles with Qwen3-0.6B and Qwen3-1.7B, 1,010 of them [A: our run, 20 "
         "articles], p 2.44e-16.")
    assert figures(s) == ["100", "1010", "2.44e-16"]
