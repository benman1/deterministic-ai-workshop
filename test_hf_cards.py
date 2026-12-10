"""Task 2.5 of docs/hf_release_plan.md: guard tests for the four cards of the Hugging Face release.

The tests read the built files under `.hf-bundle/` (build them first with `release/hf/build_bundle.py build`; when the
folder is absent they build the cards into a temporary folder, so a fresh checkout runs them too). Each rule is a
function that takes the text of one card and returns the problems it finds. A first group runs every rule on the real
cards and expects none. A second group injects one offending line into a copy of a card and expects the rule to name
it. A rule that nothing can trip would pass the first group for the wrong reason, so the second group is the proof.

    (a) the front matter parses with the Hub library, for the model cards and the dataset card
    (b) every figure in a card body appears in a results file (or in the facts read from the data)
    (c) both domains appear in each model card with UTM tags
    (d) no em dash, en dash or double hyphen in prose; none of the style list's words or sentence patterns; no sentence
        that points back at the card
    (e) the dataset card says "synthetic" and that no person checked the labels; each model card has the limits list
    (f) no secret-shaped string in any bundle file
    (g) neither model card claims a result for a dataset other than Meridian
"""
import copy
import json
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pytest

HERE = Path(__file__).parent
HF = HERE / "release" / "hf"
BUNDLE = HERE / ".hf-bundle"
sys.path.insert(0, str(HF))
sys.path.insert(0, str(HERE))

import build_bundle as bb  # noqa: E402

CARDS = {"model-qwen": "model", "model-bge": "model", "dataset": "dataset", "space": "space"}
MODELS = ("model-qwen", "model-bge")

CHELSEA = "https://www.chelseaai.co.uk/en/case-studies/decision-engine"
SOVRANA = "https://www.sovrana.ai/"
UTM_MODEL = "?utm_source=huggingface&utm_medium=model-card&utm_campaign=meridian-router"


# ----------------------------------------------------------------------------------------------------- the cards

@pytest.fixture(scope="module")
def sources():
    return bb.load_sources(HERE)


@pytest.fixture(scope="module")
def cards(tmp_path_factory):
    """target -> text of its README.md, read from `.hf-bundle/` or, when that is absent, from a fresh cards-only build."""
    if all((BUNDLE / t / "README.md").is_file() for t in CARDS):
        return {t: (BUNDLE / t / "README.md").read_text() for t in CARDS}
    out = tmp_path_factory.mktemp("bundle")
    bb.build(HERE, out, list(CARDS), cards_only=list(CARDS), say=lambda s: None)
    return {t: (out / t / "README.md").read_text() for t in CARDS}


def split(card: str) -> tuple[str, str]:
    return bb.split_frontmatter(card)


def prose(card: str) -> str:
    """The body of a card with the parts that are not sentences removed: fenced code, code spans, link targets, image
    markup and the separator row of a table."""
    body = split(card)[1]
    body = re.sub(r"```.*?```", " ", body, flags=re.S)
    body = re.sub(r"`[^`\n]*`", " ", body)
    body = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", body)
    body = re.sub(r"\]\([^)]*\)", "]", body)
    body = re.sub(r"(?m)^\|[\s\-|:]+\|$", " ", body)
    return body


# ----------------------------------------------------------------------------------------------- the rules (a) to (g)

def rule_a_frontmatter(card: str, kind: str, tmp: Path) -> list[str]:
    hub = pytest.importorskip("huggingface_hub")
    path = tmp / "README.md"
    path.write_text(card)
    try:
        loaded = hub.ModelCard.load(path) if kind == "model" else hub.DatasetCard.load(path)
    except Exception as e:  # the Hub library raises several types
        return [f"front matter does not parse: {type(e).__name__}: {str(e)[:120]}"]
    if kind == "model" and not loaded.data.eval_results:
        return ["the model-index holds no result"]
    return []


# numbers that are constants of a method or of the data, not results: 10 bins of the calibration error, the 95% level
CONSTANTS = {"10", "95"}
PROVENANCE = ["17 October 2026", "seed 20261030"]
_TOKEN = re.compile(r"(?<![\w.\-/])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)*%?(?!\w|\.\d)")


def numeric_leaves(node):
    if isinstance(node, bool):
        return
    if isinstance(node, (int, float)):
        yield node
    elif isinstance(node, dict):
        for v in node.values():
            yield from numeric_leaves(v)
    elif isinstance(node, list):
        for v in node:
            yield from numeric_leaves(v)


def string_leaves(node):
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for k, v in node.items():
            yield k
            yield from string_leaves(v)
    elif isinstance(node, list):
        for v in node:
            yield from string_leaves(v)


def printed_forms(v) -> set[str]:
    """Every way a card may print the number `v`: whole, one, two and three decimals, with and without a thousands
    comma, and the same of v times 100 for percentages. Rounding is half up on the printed decimal."""
    d = Decimal(repr(v)) if isinstance(v, float) else Decimal(v)
    forms = set()
    for value in (d, d * 100):
        for q in ("1", "0.1", "0.01", "0.001"):
            r = value.quantize(Decimal(q), rounding=ROUND_HALF_UP)
            forms.add(str(r))
            forms.add(f"{r:,}")
            if r == r.to_integral_value() and q != "1":
                forms.add(str(r.to_integral_value()))
    return forms


@pytest.fixture(scope="module")
def known(sources):
    numbers, blob = set(), []
    for src in sources.values():
        for v in numeric_leaves(src):
            numbers |= printed_forms(v)
        blob.extend(string_leaves(src))
    return numbers, "\n".join(blob)


def rule_b_figures(card: str, known_figures) -> list[str]:
    numbers, blob = known_figures
    text = prose(card)
    for constant in PROVENANCE:
        text = text.replace(constant, " ")
    text = re.sub(r"(?i)copyright \d{4}", " ", text)
    text = re.sub(r"https?://\S+", " ", text)
    problems = []
    for m in _TOKEN.finditer(text):
        token = m.group(0).rstrip("%")
        if token in CONSTANTS or re.fullmatch(r"-?\d", token):
            continue
        if token in numbers or token in blob:
            continue
        problems.append(f"the figure {m.group(0)!r} is in no results file")
    return problems


def rule_c_domains(card: str) -> list[str]:
    problems = []
    for name, url in (("chelseaai.co.uk", CHELSEA), ("sovrana.ai", SOVRANA)):
        links = re.findall(re.escape(url) + r"\?[^\s)]*", card)
        if not any("utm_source=huggingface" in l and "utm_medium=" in l and "utm_campaign=meridian-router" in l for l in links):
            problems.append(f"no link to {name} with the three UTM tags")
    return problems


DASHES = [("em dash", "—"), ("en dash", "–"), ("double hyphen", "--")]
STYLE_WORDS = (
    r"delve[sd]?|delving|underscore[sd]?|underscoring|pivotal|foster(?:s|ed|ing)?|tapestry|dynamic(?:ally)?|navigat(?:e|es|ed|ing|ion)|"
    r"testimonial|game-chang\w+|crucially|revolutionary|robust|powerful|crucial|comprehensive|seamless|cutting-edge|vast|rich|massive|"
    r"immense|extreme|highly|significantly|simply|utili[sz]e[sd]?|leverag\w+|moreover|furthermore|ultimately|importantly|essentially|"
    r"effectively|basically|virtually|arguably|breakthrough|unlock\w*|paradigm|game-changer|seamlessly|meticulous\w*|remarkabl[ey]|"
    r"striking|compelling|invaluable|fundamental(?:ly)?|genuine(?:ly)?|truly|in practice|in reality|real-world"
)
SENTENCE_PATTERNS = [
    ("not X but Y", r"\bnot\b[^.\n|]{0,80}\bbut\b"),
    ("not just or not only", r"\bnot (?:just|only)\b"),
    ("it is not X, it is Y", r"\b(?:it|this|that)(?: is|'s) not\b[^.\n|]{0,60}[,;] (?:it|this|that)(?: is|'s)\b"),
    ("instead of or rather than", r"\b(?:instead of|rather than)\b"),
    ("a non-restrictive which clause", r", which\b"),
    ("an announcement of significance", r"\b(?:it is important to|it is worth noting|the key insight|the point is)\b"),
]
SELF_REFERENCE = r"\b(?:the|this) (?:card|model card|readme)\b"


def rule_d_style(card: str) -> list[str]:
    text = prose(card)
    problems = []
    for label, mark in DASHES:
        if mark in text:
            problems.append(f"{label} in prose")
    for m in re.finditer(r"\b(?:%s)\b" % STYLE_WORDS, text, re.I):
        problems.append(f"the word {m.group(0)!r}")
    for label, pattern in SENTENCE_PATTERNS:
        if re.search(pattern, text, re.I):
            problems.append(f"the pattern '{label}'")
    if re.search(SELF_REFERENCE, text, re.I):
        problems.append("a sentence that points back at the card")
    return problems


LIMITS_MARKERS = {"English only": "the English-only limit", "synthetic": "the synthetic-data limit",
                  "No person has read the test split": "the unread-test-split limit"}


def _section(body: str, heading: str) -> str:
    m = re.search(r"(?ms)^## %s\n(.*?)(?=^## |\Z)" % re.escape(heading), body)
    return m.group(1) if m else ""


def rule_e_limits(card: str, kind: str) -> list[str]:
    body = split(card)[1]
    problems = []
    if kind == "dataset":
        flat = re.sub(r"\s+", " ", body).lower()
        if "synthetic" not in flat:
            problems.append("the dataset card never says 'synthetic'")
        if not re.search(r"(?:labels|label) (?:were|was|have|has)(?: \w+)? not (?:been )?(?:checked|verified)[^.]{0,30}by a person", flat) \
                and "have not been verified by a person" not in flat and "not checked by a person" not in flat:
            problems.append("the dataset card does not say that no person checked the labels")
        return problems
    limits = _section(body, "Limits")
    if not limits:
        return ["no 'Limits' section"]
    bullets = re.findall(r"(?m)^- ", limits)
    if len(bullets) < 6:
        problems.append(f"the limits list has {len(bullets)} items, fewer than 6")
    for marker, label in LIMITS_MARKERS.items():
        if marker not in limits:
            problems.append(f"the limits list lacks {label}")
    return problems


SECRET = re.compile(r"hf_[A-Za-z0-9]{30,}")


def rule_f_secrets(name: str, text: str) -> list[str]:
    return [f"{name}: a secret-shaped string ({m.group(0)[:6]}...)" for m in SECRET.finditer(text)]


OTHER_DATASETS = (r"MASSIVE|MTEB|GLUE|SuperGLUE|SST-?2|MNLI|SNLI|IMDB|AG ?News|Banking77|CLINC\d*|HWU64|Amazon Reviews|"
                  r"Emotion|TREC|20 ?Newsgroups|BEIR|MS ?MARCO")


def rule_g_meridian_only(card: str) -> list[str]:
    front, body = split(card)
    problems = []
    for m in re.finditer(r"(?m)^\s+type: (\S+/\S+)\s*$", front):
        if m.group(1) != "chelseaai/meridian-triage":
            problems.append(f"the model-index names the dataset {m.group(1)}")
    datasets = re.search(r"(?m)^datasets:\n((?:- .*\n)+)", front)
    if datasets and [l[2:].strip() for l in datasets.group(1).splitlines()] != ["chelseaai/meridian-triage"]:
        problems.append("the datasets list is not just chelseaai/meridian-triage")
    for m in re.finditer(r"\b(?:%s)\b" % OTHER_DATASETS, prose(card)):
        problems.append(f"the card mentions the dataset {m.group(0)}")
    return problems


# ------------------------------------------------------------------------------------- the real cards pass each rule

@pytest.mark.parametrize("target", list(CARDS))
def test_a_the_front_matter_parses_with_the_hub_library(cards, target, tmp_path):
    kind = CARDS[target]
    if kind == "space":
        pytest.skip("a Space README is not a model or dataset card")
    assert rule_a_frontmatter(cards[target], kind, tmp_path) == []


@pytest.mark.parametrize("target", list(CARDS))
def test_b_every_figure_in_a_card_body_is_in_a_results_file(cards, known, target):
    assert rule_b_figures(cards[target], known) == []


@pytest.mark.parametrize("target", MODELS)
def test_c_both_domains_appear_with_utm_tags_in_each_model_card(cards, target):
    assert rule_c_domains(cards[target]) == []
    assert UTM_MODEL in cards[target]


@pytest.mark.parametrize("target", list(CARDS))
def test_d_the_prose_has_no_dash_style_word_or_pattern_and_no_self_reference(cards, target):
    assert rule_d_style(cards[target]) == []


@pytest.mark.parametrize("target", list(CARDS))
def test_e_the_dataset_card_and_the_limits_lists_say_what_they_must(cards, target):
    kind = CARDS[target]
    if kind == "space":
        pytest.skip("the org card has no limits list")
    assert rule_e_limits(cards[target], kind) == []


def test_f_no_bundle_file_holds_a_secret_shaped_string(cards, tmp_path):
    folder = BUNDLE if all((BUNDLE / t / "README.md").is_file() for t in CARDS) else None
    if folder is None:
        bb.build(HERE, tmp_path, list(CARDS), cards_only=list(CARDS), say=lambda s: None)
        folder = tmp_path
    scanned = 0
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix in {".md", ".json", ".jsonl", ".txt", ".log"} or path.name in {"NOTICE", "LICENSE"}:
            assert rule_f_secrets(str(path.relative_to(folder)), path.read_text(errors="ignore")) == []
            scanned += 1
    assert scanned >= 12


@pytest.mark.parametrize("target", MODELS)
def test_g_neither_model_card_claims_a_result_for_another_dataset(cards, target):
    assert rule_g_meridian_only(cards[target]) == []


# ------------------------------------------------------------- each rule fails when the offending line is injected

def inject(card: str, line: str, after: str = "## Limits\n") -> str:
    assert after in card
    return card.replace(after, after + "\n" + line + "\n", 1)


@pytest.mark.parametrize("target", MODELS)
@pytest.mark.parametrize("edit,word", [
    (lambda c: c.replace("model:", "model:", 1).replace("type: chelseaai/meridian-triage", "type: mteb/banking77", 1), "banking77"),
])
def test_g_fails_when_the_model_index_names_another_dataset(cards, target, edit, word):
    assert any(word in p for p in rule_g_meridian_only(edit(cards[target])))


@pytest.mark.parametrize("target", MODELS)
def test_a_fails_on_a_front_matter_the_hub_library_cannot_read(cards, target, tmp_path):
    front, body = split(cards[target])
    broken = "---\n" + front.replace("model-index:", "model-index: [", 1) + "---\n" + body
    assert any("does not parse" in p for p in rule_a_frontmatter(broken, "model", tmp_path))
    noresult = "---\nlicense: mit\n---\n" + body
    assert rule_a_frontmatter(noresult, "model", tmp_path) == ["the model-index holds no result"]


def test_a_fails_on_a_dataset_card_with_broken_yaml(cards, tmp_path):
    front, body = split(cards["dataset"])
    broken = "---\n" + front.replace("configs:", "configs: {", 1) + "---\n" + body
    assert any("does not parse" in p for p in rule_a_frontmatter(broken, "dataset", tmp_path))


@pytest.mark.parametrize("target", MODELS)
@pytest.mark.parametrize("line", [
    "The router reaches 99.1% accuracy on the test split.",
    "It answers in 12.7 ms on a laptop.",
    "It was trained on 4321 messages.",
    "The loss is -17.3 points.",
])
def test_b_fails_on_a_figure_that_no_results_file_holds(cards, known, target, line):
    problems = rule_b_figures(inject(cards[target], line), known)
    assert len(problems) == 1 and "in no results file" in problems[0]


@pytest.mark.parametrize("target", MODELS)
def test_b_accepts_a_figure_that_a_results_file_holds_in_any_printed_form(cards, known, target, sources):
    for line in ("The count is 194.", "The accuracy is 97.0% or 0.970.", "The parameters number 852,994,112.", "Python 3.11.9 ran it."):
        assert rule_b_figures(inject(cards[target], line), known) == [], line
    k = sources["bge"]["test"]["k"]
    assert str(k) in cards["model-bge"]


@pytest.mark.parametrize("target", MODELS)
@pytest.mark.parametrize("drop", ["chelseaai", "sovrana", "utm_campaign"])
def test_c_fails_when_a_domain_or_a_utm_tag_is_missing(cards, target, drop):
    card = cards[target]
    if drop == "chelseaai":
        card = card.replace("chelseaai.co.uk", "example.org")
    elif drop == "sovrana":
        card = card.replace("sovrana.ai", "example.org")
    else:
        card = card.replace("utm_campaign=meridian-router", "utm_campaign=other")
    assert rule_c_domains(card) != []


@pytest.mark.parametrize("line,expected", [
    ("The model is fast — very fast.", "em dash"),
    ("It covers 2020–2024.", "en dash"),
    ("It is fast -- and small.", "double hyphen"),
    ("This is a robust router.", "'robust'"),
    ("We leverage a frozen encoder.", "'leverage'"),
    ("It is not a toy, but a tool.", "not X but Y"),
    ("It is not just a head.", "not just or not only"),
    ("This is not a dashboard, it is a safety net.", "it is not X, it is Y"),
    ("We train a head instead of tuning the encoder.", "instead of or rather than"),
    ("The probe, which we built on 13 November, expires.", "non-restrictive which"),
    ("The card says that the head is small.", "points back at the card"),
    ("This card lists the limits.", "points back at the card"),
    ("Dynamic routing picks a path.", "'Dynamic'"),
])
@pytest.mark.parametrize("target", list(CARDS))
def test_d_fails_when_a_style_violation_is_injected(cards, target, line, expected):
    card = cards[target]
    anchor = "## What is here\n" if target == "space" else ("## Limits\n" if "## Limits\n" in card else "## Splits\n")
    problems = rule_d_style(inject(card, line, after=anchor))
    assert any(expected in p for p in problems), (target, line, problems)


def test_d_leaves_code_spans_tables_and_link_targets_alone(cards):
    card = cards["model-bge"]
    safe = ["The call `quantize_dynamic` is named in code.", "| a | b |\n|---|---|\n| 1 | 2 |",
            "See [the page](https://example.org/robust--path)."]
    for line in safe:
        assert rule_d_style(inject(card, line)) == [], line


def test_e_fails_when_the_dataset_card_drops_synthetic_or_the_label_statement(cards):
    card = cards["dataset"]
    assert rule_e_limits(card, "dataset") == []
    no_syn = re.sub(r"(?i)synthetic", "invented", card)
    assert "never says 'synthetic'" in " ".join(rule_e_limits(no_syn, "dataset"))
    no_check = card.replace("not checked by a person", "checked").replace("have not been verified by a person", "are verified") \
                   .replace("were not checked by a person", "were checked").replace("have not been checked by a person", "were checked")
    assert any("no person checked" in p for p in rule_e_limits(no_check, "dataset"))


@pytest.mark.parametrize("target", MODELS)
def test_e_fails_when_a_model_card_drops_the_limits_list_or_one_of_its_facts(cards, target):
    card = cards[target]
    assert any("no 'Limits' section" in p for p in rule_e_limits(card.replace("## Limits", "## Caveats"), "model"))
    for marker in LIMITS_MARKERS:
        assert any(LIMITS_MARKERS[marker] in p for p in rule_e_limits(card.replace(marker, "X"), "model")), marker
    limits = _section(split(card)[1], "Limits")
    short = card.replace(limits, "\n".join(limits.splitlines()[:5]) + "\n\n")
    assert any("fewer than 6" in p for p in rule_e_limits(short, "model"))


def test_f_fails_on_a_secret_shaped_string_and_never_prints_the_whole_of_it():
    token = "hf_" + "A1b2C3d4E5" * 4
    problems = rule_f_secrets("model-bge/README.md", f"Use the token {token} to log in.")
    assert len(problems) == 1 and token not in problems[0] and "model-bge/README.md" in problems[0]
    assert rule_f_secrets("x", "hf_short and hf_ and shelf_life") == []


@pytest.mark.parametrize("target", MODELS)
@pytest.mark.parametrize("line", ["It scores 91.0% on MASSIVE.", "It reaches 80.2 on the MTEB leaderboard.", "Tested on Banking77 as well."])
def test_g_fails_when_the_body_mentions_another_dataset(cards, target, line):
    problems = rule_g_meridian_only(inject(cards[target], line))
    assert problems and "mentions the dataset" in problems[0]


@pytest.mark.parametrize("target", MODELS)
def test_g_fails_when_the_datasets_list_gains_a_second_entry(cards, target):
    card = cards[target].replace("datasets:\n- chelseaai/meridian-triage\n", "datasets:\n- chelseaai/meridian-triage\n- mteb/banking77\n", 1)
    assert any("datasets list" in p for p in rule_g_meridian_only(card))


# ---------------------------------------------------------------------------------------- the files the cards ship with

def test_the_model_cards_link_the_files_that_the_repos_hold(cards):
    for target, names in (("model-qwen", ["results_intervals.png", "results_quantization.png"]), ("model-bge", [])):
        for name in names:
            assert f"]({name})" in cards[target]
    for target in MODELS:
        for name in ("LICENSE", "NOTICE"):
            assert f"`{name}`" in cards[target]


def test_the_two_model_cards_use_the_same_section_names_in_the_same_order(cards):
    wanted = ["Use it", "Results on the Meridian triage data", "Other models on the same test messages", "Limits",
              "How it was trained", "Latency", "Licence", "Made by"]
    for target in MODELS:
        headings = re.findall(r"(?m)^## (.+)$", split(cards[target])[1])
        assert [h for h in headings if h in wanted] == wanted, target


def test_each_model_card_gives_its_own_repository_id_in_the_loading_snippet(cards):
    assert 'from_pretrained("chelseaai/meridian-router-qwen3.5-0.8b")' in cards["model-qwen"]
    assert 'SentenceTransformer("chelseaai/meridian-router-bge-small")' in cards["model-bge"]
