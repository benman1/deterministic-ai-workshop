"""Task 2.3 of docs/hf_release_plan.md: the bundle builder `release/hf/build_bundle.py`.
Fails at import until that script exists.

The builder turns the saved results, the packaged models and the card templates in `release/hf/cards/` into the four
upload folders under `.hf-bundle/`: `model-qwen`, `model-bge`, `dataset` and `space`. Every figure in a card is a
`{{ source/path | format }}` placeholder resolved from a `results.json`, so the groups below test the placeholder
engine, the real templates, the weight check against `package_check.json`, the dataset split, the leak scan, the build
on copies of the real files in a temporary root (cards only and with fake weights), the command line, and the recorded
real run in `release/hf/bundle_build.json`."""
import copy
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).parent
HF = HERE / "release" / "hf"
CARDS = HF / "cards"
SOURCES = HF / "sources"
sys.path.insert(0, str(HF))
sys.path.insert(0, str(HERE))

import build_bundle as bb  # noqa: E402
import verify_sources  # noqa: E402

TARGETS = ("model-qwen", "model-bge", "dataset", "space")
SUMMARY = HF / "bundle_build.json"
QWEN_SUMMARY = HF / "qwen" / "bundle_build.json"
QWEN_LOG = HF / "qwen" / "bundle_build.log"
LOG = HF / "bundle_build.log"

# files the repo needs to hold a root that the builder can run in
ROOT_FILES = [
    "release/hf/bge/results.json",
    "release/hf/bge/package_check.json",
    "release/hf/qwen/results.json",
    "release/hf/qwen/package_check.json",
    "release/hf/qwen/results_intervals.png",
    "release/hf/qwen/results_quantization.png",
    "release/hf/qwen/head_mean_pooled.safetensors",
    "release/hf/qwen/mean_pooled_example.py",
    "release/hf/sources/MANIFEST.md",
    "release/hf/sources/meridian_triage.jsonl",
    "release/hf/sources/qwen3.5-0.8b-base_LICENSE.txt",
    "release/hf/sources/flagembedding_LICENSE.txt",
]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_root(tmp_path: Path) -> Path:
    """A copy of the files the builder reads, in a temporary root, with the real templates."""
    root = tmp_path / "root"
    for rel in ROOT_FILES:
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(HERE / rel, dst)
    shutil.copytree(CARDS, root / "release" / "hf" / "cards")
    return root


def read_json(path: Path):
    return json.loads(path.read_text())


def card_hashes(folder: Path, names) -> dict:
    return {n: sha((folder / n).read_bytes()) for n in names}


# ---------------------------------------------------------------------------------------------- placeholder engine

SRC = {"a": {"x": {"k": 181, "acc": 0.905, "ci": [0.8563, 0.9383], "name": "refund_claim", "ok": True},
             "rows": {"qwen3_0.6b_base": {"k": 188}}, "list": [{"k": 1}, {"k": 2}]}}


def test_render_resolves_paths_and_formats_each_kind_of_value():
    text = "{{ a/x/k }} | {{ a/x/acc | pct }} | {{ a/x/ci | rng }} | {{ a/x/acc | dec3 }} | {{ a/x/name }} | {{a/x/k|int}}"
    assert bb.render(text, SRC) == "181 | 90.5% | 85.6% to 93.8% | 0.905 | refund_claim | 181"


def test_render_follows_keys_that_hold_dots_and_list_positions():
    assert bb.render("{{ a/rows/qwen3_0.6b_base/k }} {{ a/list/1/k }} {{ a/x/ci/0 | pct }}", SRC) == "188 2 85.6%"


@pytest.mark.parametrize("value,pct,dec", [(0.8625, "86.3%", "0.863"), (0.945, "94.5%", "0.945"), (0.86, "86.0%", "0.860"),
                                           (0.9045, "90.5%", "0.905"), (0.0, "0.0%", "0.000"), (1.0, "100.0%", "1.000")])
def test_rounding_goes_half_up_on_the_printed_value_not_on_the_binary_one(value, pct, dec):
    src = {"s": {"v": value}}
    assert bb.render("{{ s/v | pct }}", src) == pct
    assert bb.render("{{ s/v | dec3 }}", src) == dec


@pytest.mark.parametrize("value,dec1,dec2,whole", [(649.1020321846008, "649.1", "649.10", "649"), (0.05, "0.1", "0.05", "0"),
                                                   (2.675, "2.7", "2.68", "3"), (-8.0, "-8.0", "-8.00", "-8"),
                                                   (2275.5, "2275.5", "2275.50", "2,276"), (3723.515625, "3723.5", "3723.52", "3,724"),
                                                   (1, "1.0", "1.00", "1"), (0, "0.0", "0.00", "0"), (1234567.4, "1234567.4", "1234567.40", "1,234,567")])
def test_dec1_dec2_and_whole_round_half_up_on_the_printed_value(value, dec1, dec2, whole):
    """Task 2.4 added these three for the latency, speed and memory figures of the cards."""
    src = {"s": {"v": value}}
    assert bb.render("{{ s/v | dec1 }}", src) == dec1
    assert bb.render("{{ s/v | dec2 }}", src) == dec2
    assert bb.render("{{ s/v | whole }}", src) == whole


@pytest.mark.parametrize("fmt", ["dec1", "dec2", "whole"])
@pytest.mark.parametrize("value", ["text", True, None, [1.0]])
def test_the_new_number_formats_refuse_a_value_that_is_not_a_number_and_name_it(fmt, value):
    with pytest.raises(bb.BundleError) as e:
        bb.render("{{ s/v | %s }}" % fmt, {"s": {"v": value}}, name="card.md")
    assert "card.md" in str(e.value) and fmt in str(e.value) and "s/v" in str(e.value)


def test_text_without_placeholders_is_unchanged_and_single_braces_are_left_alone():
    text = "---\nx: {type: text-classification}\n---\nplain {braces} stay"
    assert bb.render(text, SRC) == text


def test_render_is_deterministic():
    text = "{{ a/x/k }} {{ a/x/ci | rng }}"
    assert bb.render(text, SRC) == bb.render(text, SRC)


@pytest.mark.parametrize("text,words", [
    ("{{ a/x/missing }}", ["a/x/missing"]),
    ("{{ b/x/k }}", ["unknown source", "b"]),
    ("{{ a/list/7/k }}", ["a/list/7/k"]),
    ("{{ a/x/acc }}", ["formatter", "a/x/acc"]),
    ("{{ a/x/ok }}", ["a/x/ok"]),
    ("{{ a/x/ci }}", ["a/x/ci"]),
    ("{{ a/x/k | shout }}", ["shout"]),
    ("{{ a/x/name | pct }}", ["pct", "a/x/name"]),
    ("{{ a/x/acc | int }}", ["int", "a/x/acc"]),
    ("{{ a/x/k | rng }}", ["rng", "a/x/k"]),
    ("{{ a/x/k", ["unclosed"]),
    ("{{ }}", ["empty"]),
])
def test_render_names_the_placeholder_it_cannot_resolve(text, words):
    with pytest.raises(bb.BundleError) as err:
        bb.render(text, SRC, name="card.md")
    for w in words:
        assert w in str(err.value)
    assert "card.md" in str(err.value)


def test_split_frontmatter_returns_the_yaml_and_the_body():
    front, body = bb.split_frontmatter("---\nlicense: mit\n---\n\n# Title\n")
    assert front == "license: mit\n" and body == "\n# Title\n"


@pytest.mark.parametrize("text", ["# no front matter\n", "---\nlicense: mit\n# never closed\n", ""])
def test_split_frontmatter_refuses_a_card_without_a_closed_block(text):
    with pytest.raises(bb.BundleError):
        bb.split_frontmatter(text)


# --------------------------------------------------------------------------------------------- the real templates

@pytest.fixture(scope="module")
def sources():
    return bb.load_sources(HERE)


def template(name: str) -> str:
    return (CARDS / name).read_text()


CARD_TEMPLATES = ["model_qwen.md", "model_bge.md", "dataset.md", "space.md", "NOTICE_qwen.txt", "NOTICE_bge.txt"]


@pytest.mark.parametrize("name", CARD_TEMPLATES)
def test_every_template_exists_and_renders_against_the_real_results(name, sources):
    out = bb.render(template(name), sources, name=name)
    assert "{{" not in out and "}}" not in out and out.endswith("\n")


# Provenance constants of the dataset card. They come from data/README.md, which is copied into sources/ and checked below.
PROVENANCE = {"dataset.md": ["17 October 2026", "seed 20261030"]}


@pytest.mark.parametrize("name", CARD_TEMPLATES)
def test_templates_hold_no_hand_typed_figures(name):
    """A figure is a placeholder. Names such as Qwen3.5-0.8B stay, and so do the 95% level of an interval (a constant
    of the method, not a result), the copyright year that the licence text gives and the two provenance constants of
    the dataset card. Counts, percentages and long numbers do not."""
    text = re.sub(r"\{\{.*?\}\}", "", template(name), flags=re.S)
    for constant in PROVENANCE.get(name, []):
        assert constant in text, constant
        text = text.replace(constant, "")
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"\b95%", "", text)
    text = re.sub(r"(?i)copyright \d{4}", "", text)
    assert not re.search(r"\d\s*%", text), "a typed percentage"
    assert not re.findall(r"(?<![\w.])\d{3,}(?![\w.])", text), "a typed number of three digits or more"


@pytest.mark.parametrize("name,keys", [
    ("model_qwen.md", ["license", "base_model", "datasets", "library_name", "pipeline_tag", "model-index"]),
    ("model_bge.md", ["license", "base_model", "datasets", "library_name", "pipeline_tag", "model-index"]),
    ("dataset.md", ["license", "language", "task_categories", "configs", "tags"]),
    ("space.md", ["title", "sdk", "pinned"]),
])
def test_frontmatter_parses_and_has_the_keys_the_hub_reads(name, keys, sources):
    yaml = pytest.importorskip("yaml")
    front, _ = bb.split_frontmatter(bb.render(template(name), sources, name=name))
    data = yaml.safe_load(front)
    for k in keys:
        assert k in data, k


def test_model_cards_carry_the_licence_of_the_backbone_and_the_dataset_link(sources):
    yaml = pytest.importorskip("yaml")
    for name, lic, base in [("model_qwen.md", "apache-2.0", "Qwen/Qwen3.5-0.8B-Base"),
                            ("model_bge.md", "mit", "BAAI/bge-small-en-v1.5")]:
        data = yaml.safe_load(bb.split_frontmatter(bb.render(template(name), sources, name=name))[0])
        assert data["license"] == lic and data["base_model"] == base
        assert data["datasets"] == ["chelseaai/meridian-triage"] and data["pipeline_tag"] == "text-classification"


def test_dataset_card_declares_three_named_splits_that_the_builder_writes(sources):
    yaml = pytest.importorskip("yaml")
    data = yaml.safe_load(bb.split_frontmatter(bb.render(template("dataset.md"), sources, name="dataset.md"))[0])
    files = data["configs"][0]["data_files"]
    assert [(f["split"], f["path"]) for f in files] == [("train", "train.jsonl"), ("calibration", "calibration.jsonl"),
                                                        ("test", "test.jsonl")]
    assert data["license"] == "cc-by-4.0" and "synthetic" in data["tags"]


def test_the_hub_library_reads_the_model_index_of_both_model_cards(sources):
    hub = pytest.importorskip("huggingface_hub")
    for name, key in [("model_qwen.md", "qwen"), ("model_bge.md", "bge")]:
        card = hub.ModelCard(bb.render(template(name), sources, name=name))
        results = {r.metric_type: r.metric_value for r in card.data.eval_results}
        assert results["accuracy"] == pytest.approx(round(sources[key]["test"]["accuracy"], 3))
        assert results["f1"] == pytest.approx(round(sources[key]["test"]["macro_f1"], 3))
        assert all(r.dataset_type == "chelseaai/meridian-triage" and r.dataset_split == "test" for r in card.data.eval_results)


def test_the_hub_library_reads_the_dataset_card(sources):
    hub = pytest.importorskip("huggingface_hub")
    card = hub.DatasetCard(bb.render(template("dataset.md"), sources, name="dataset.md"))
    assert card.data.license == "cc-by-4.0"


@pytest.mark.parametrize("name,key,marker", [("model_qwen.md", "qwen", "181"), ("model_bge.md", "bge", "194")])
def test_every_figure_of_a_model_card_follows_the_results_file(name, key, marker, sources):
    """Change the stored count and the card changes with it; no figure is typed into the template."""
    base = bb.render(template(name), sources, name=name)
    assert marker in base
    changed = copy.deepcopy(sources)
    changed[key]["test"]["k"] = 777
    changed[key]["test"]["accuracy"] = 0.777
    if key == "qwen":   # the int8 section quotes the float32 count as a second measurement of the same number
        changed[key]["quantization"]["fp32_reference"]["k"] = 777
    out = bb.render(template(name), changed, name=name)
    assert "777" in out and "77.7%" in out
    assert marker not in re.sub(r"[0-9a-f]{40}", "", out)


def test_the_org_card_lists_both_models_and_the_dataset_with_the_counts_of_their_results(sources):
    out = bb.render(template("space.md"), sources, name="space.md")
    for repo in ["chelseaai/meridian-router-qwen3.5-0.8b", "chelseaai/meridian-router-bge-small",
                 "datasets/chelseaai/meridian-triage"]:
        assert f"https://huggingface.co/{repo}" in out
    assert f"{sources['qwen']['test']['k']} of {sources['qwen']['test']['n']}" in out
    assert f"{sources['bge']['test']['k']} of {sources['bge']['test']['n']}" in out
    assert "utm_campaign=org-profile" in out


def test_the_notices_name_the_revision_and_the_changes_that_the_licences_ask_for(sources):
    qwen = bb.render(template("NOTICE_qwen.txt"), sources, name="NOTICE_qwen.txt")
    bge = bb.render(template("NOTICE_bge.txt"), sources, name="NOTICE_bge.txt")
    assert sources["qwen"]["model"]["revision"] in qwen and "Apache License, Version 2.0" in qwen and "Alibaba Cloud" in qwen
    assert "score.weight" in qwen and "config.json" in qwen
    assert sources["bge"]["model"]["revision"] in bge and "MIT License" in bge and "staoxiao" in bge
    assert "3_Dense" in bge


# -------------------------------------------------------------------------------------------- weights, data, leaks

def write_tree(folder: Path, files: dict) -> list:
    out = []
    for rel, data in files.items():
        p = folder / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        out.append({"path": rel, "bytes": len(data), "sha256": sha(data)})
    return out


FILES = {"model.safetensors": b"w" * 50, "config.json": b"{}", "3_Dense/model.safetensors": b"d" * 9}


def test_verify_weights_accepts_exactly_the_listed_files_and_the_builders_own(tmp_path):
    expected = write_tree(tmp_path, FILES)
    bb.verify_weights(tmp_path, expected)
    for name in bb.BUILT_NAMES:
        (tmp_path / name).write_text("x")
    bb.verify_weights(tmp_path, expected)


@pytest.mark.parametrize("mutate,word", [
    (lambda d: (d / "config.json").unlink(), "config.json"),
    (lambda d: (d / "extra.bin").write_bytes(b"1"), "extra.bin"),
    (lambda d: (d / "model.safetensors").write_bytes(b"w" * 51), "model.safetensors"),
    (lambda d: (d / "model.safetensors").write_bytes(b"x" * 50), "model.safetensors"),
    (lambda d: (d / "3_Dense" / "model.safetensors").write_bytes(b"e" * 9), "3_Dense/model.safetensors"),
])
def test_verify_weights_names_the_file_that_differs(tmp_path, mutate, word):
    expected = write_tree(tmp_path, FILES)
    mutate(tmp_path)
    with pytest.raises(bb.BundleError) as err:
        bb.verify_weights(tmp_path, expected)
    assert word in str(err.value)


def test_verify_weights_names_the_missing_folder(tmp_path):
    with pytest.raises(bb.BundleError) as err:
        bb.verify_weights(tmp_path / "nope", [])
    assert "nope" in str(err.value)


def test_split_dataset_writes_each_split_with_the_source_lines_unchanged_and_in_order(tmp_path):
    src = SOURCES / "meridian_triage.jsonl"
    counts = bb.split_dataset(src, tmp_path, sha(src.read_bytes()))
    assert counts == {"train": 800, "calibration": 200, "test": 200}
    lines = src.read_text().splitlines()
    seen = []
    for split, n in counts.items():
        got = (tmp_path / f"{split}.jsonl").read_text().splitlines()
        assert len(got) == n
        assert all(json.loads(l)["split"] == split for l in got)
        assert got == [l for l in lines if json.loads(l)["split"] == split]
        seen += got
    assert sorted(seen) == sorted(lines)


def test_split_dataset_refuses_a_file_whose_hash_is_not_the_expected_one(tmp_path):
    with pytest.raises(bb.BundleError) as err:
        bb.split_dataset(SOURCES / "meridian_triage.jsonl", tmp_path, "0" * 64)
    assert "000000000000" in str(err.value) and not list(tmp_path.iterdir())


@pytest.mark.parametrize("edit,word", [
    (lambda r: r.update(split="dev"), "dev"),
    (lambda r: r.pop("split"), "split"),
])
def test_split_dataset_names_a_row_with_an_unknown_or_missing_split(tmp_path, edit, word):
    rows = [json.loads(l) for l in (SOURCES / "meridian_triage.jsonl").read_text().splitlines()[:3]]
    edit(rows[1])
    src = tmp_path / "in.jsonl"
    src.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    with pytest.raises(bb.BundleError) as err:
        bb.split_dataset(src, tmp_path / "out", sha(src.read_bytes()))
    assert word in str(err.value) and "line 2" in str(err.value)


def _write_rows(tmp_path, rows, raw=None):
    src = tmp_path / "in.jsonl"
    src.write_bytes(raw if raw is not None else ("\n".join(json.dumps(r) for r in rows) + "\n").encode())
    return src


def test_split_dataset_refuses_an_empty_file_and_a_split_with_no_rows(tmp_path):
    rows = [json.loads(l) for l in (SOURCES / "meridian_triage.jsonl").read_text().splitlines()]
    for label, src in [("empty file", _write_rows(tmp_path, [], raw=b"")),
                       ("no test rows", _write_rows(tmp_path, [r for r in rows if r["split"] != "test"]))]:
        with pytest.raises(bb.BundleError) as err:
            bb.split_dataset(src, tmp_path / "out", sha(src.read_bytes()))
        assert "no rows" in str(err.value), label
        assert not (tmp_path / "out").exists(), label


def test_split_dataset_names_a_line_that_is_not_json_or_is_blank(tmp_path):
    good = (SOURCES / "meridian_triage.jsonl").read_bytes().split(b"\n")
    for label, bad in [("blank", b""), ("not json", b"{oops")]:
        src = _write_rows(tmp_path, None, raw=b"\n".join([good[0], bad, good[1]]) + b"\n")
        with pytest.raises(bb.BundleError) as err:
            bb.split_dataset(src, tmp_path / "out", sha(src.read_bytes()))
        assert "line 2" in str(err.value), label


def test_split_dataset_accepts_a_source_without_a_final_newline(tmp_path):
    rows = [json.loads(l) for l in (SOURCES / "meridian_triage.jsonl").read_text().splitlines()]
    keep = [next(r for r in rows if r["split"] == s) for s in ("train", "calibration", "test")]
    src = _write_rows(tmp_path, None, raw="\n".join(json.dumps(r) for r in keep).encode())
    counts = bb.split_dataset(src, tmp_path / "out", sha(src.read_bytes()))
    assert counts == {"train": 1, "calibration": 1, "test": 1}
    assert (tmp_path / "out" / "test.jsonl").read_text() == json.dumps(keep[2]) + "\n"


@pytest.mark.parametrize("text", ["see /Users/ben/data", "at /root/p38-scratch/x", "/home/ben/x",
                                  "token hf_" + "a" * 34, "ghp_" + "B" * 36, "sk-" + "c" * 30, "C:\\Users\\ben\\x"])
def test_find_leaks_flags_local_paths_and_token_shaped_strings(text):
    found = bb.find_leaks("card.md", text)
    assert found and "card.md" in found[0]


def test_find_leaks_never_prints_a_whole_token():
    token = "hf_" + "Z" * 34
    msg = " ".join(bb.find_leaks("card.md", f"x {token} y"))
    assert token not in msg


@pytest.mark.parametrize("text", ["plain text", "https://huggingface.co/chelseaai", "hf_ short", "a path/like/this"])
def test_find_leaks_passes_ordinary_text(text):
    assert bb.find_leaks("card.md", text) == []


# ------------------------------------------------------------------------------------------------------- the build

BUILT = {
    "model-qwen": ["LICENSE", "NOTICE", "README.md", "head_mean_pooled.safetensors", "mean_pooled_example.py", "results.json",
                   "results_intervals.png", "results_quantization.png"],
    "model-bge": ["LICENSE", "NOTICE", "README.md", "results.json"],
    "dataset": ["README.md", "calibration.jsonl", "test.jsonl", "train.jsonl"],
    "space": ["README.md"],
}


def names_in(folder: Path) -> list:
    return sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file())


def test_cards_only_build_writes_the_four_folders_with_the_expected_files(tmp_path):
    root = make_root(tmp_path)
    out = bb.build(root, root / ".hf-bundle", list(TARGETS), cards_only=list(TARGETS), say=lambda s: None)
    for t, names in BUILT.items():
        assert names_in(root / ".hf-bundle" / t) == names
        assert [f["path"] for f in out["targets"][t]["files"]] == names


def test_the_licence_and_results_files_are_copies_of_their_sources(tmp_path):
    root = make_root(tmp_path)
    bb.build(root, root / ".hf-bundle", ["model-qwen", "model-bge"], cards_only=["model-qwen", "model-bge"], say=lambda s: None)
    b = root / ".hf-bundle"
    assert (b / "model-qwen" / "LICENSE").read_bytes() == (SOURCES / "qwen3.5-0.8b-base_LICENSE.txt").read_bytes()
    assert (b / "model-bge" / "LICENSE").read_bytes() == (SOURCES / "flagembedding_LICENSE.txt").read_bytes()
    assert (b / "model-qwen" / "results.json").read_bytes() == (HF / "qwen" / "results.json").read_bytes()
    assert (b / "model-bge" / "results.json").read_bytes() == (HF / "bge" / "results.json").read_bytes()


def test_two_builds_give_identical_card_files_in_two_places(tmp_path):
    root = make_root(tmp_path)
    one, two = tmp_path / "one", tmp_path / "two"
    bb.build(root, one, list(TARGETS), cards_only=list(TARGETS), say=lambda s: None)
    bb.build(root, two, list(TARGETS), cards_only=list(TARGETS), say=lambda s: None)
    for t, names in BUILT.items():
        assert card_hashes(one / t, names) == card_hashes(two / t, names)


def test_twice_deletes_the_built_files_and_builds_again_to_the_same_hashes(tmp_path):
    root = make_root(tmp_path)
    out = bb.build(root, root / ".hf-bundle", list(TARGETS), cards_only=list(TARGETS), twice=True, say=lambda s: None)
    assert out["two_builds"]["identical"] is True
    assert out["two_builds"]["files_compared"] == sum(len(v) for v in BUILT.values())


def test_the_build_does_not_depend_on_the_working_directory_or_the_clock(tmp_path, monkeypatch):
    root = make_root(tmp_path)
    one = tmp_path / "one"
    bb.build(root, one, list(TARGETS), cards_only=list(TARGETS), say=lambda s: None)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    monkeypatch.setenv("TZ", "Pacific/Auckland")
    monkeypatch.setenv("LC_ALL", "C")
    two = tmp_path / "two"
    bb.build(root, two, list(TARGETS), cards_only=list(TARGETS), say=lambda s: None)
    for t, names in BUILT.items():
        assert card_hashes(one / t, names) == card_hashes(two / t, names)
        for n in names:
            if n.endswith((".md", "NOTICE")):
                assert not re.search(r"\d{4}-\d{2}-\d{2}", (two / t / n).read_text()), (t, n)


def test_the_files_listing_of_a_target_matches_the_folder_it_describes(tmp_path):
    root = make_root(tmp_path)
    out = bb.build(root, root / ".hf-bundle", ["space", "dataset"], cards_only=["space", "dataset"], say=lambda s: None)
    for t in ("space", "dataset"):
        listing = read_json(root / ".hf-bundle" / f"{t}.files.json")
        assert listing == out["targets"][t]["files"]
        for f in listing:
            data = (root / ".hf-bundle" / t / f["path"]).read_bytes()
            assert f["bytes"] == len(data) and f["sha256"] == sha(data)


def fake_weights(root: Path, target: str, files: dict) -> Path:
    """Put small files where the packaged model would be and make package_check.json list exactly them."""
    folder = root / ".hf-bundle" / target
    listing = write_tree(folder, files)
    pc_path = root / "release" / "hf" / ("qwen" if target == "model-qwen" else "bge") / "package_check.json"
    pc = read_json(pc_path)
    pc["files"] = listing
    pc_path.write_text(json.dumps(pc))
    return folder


def test_a_full_build_checks_the_weights_against_package_check_and_keeps_them(tmp_path):
    root = make_root(tmp_path)
    folder = fake_weights(root, "model-bge", FILES)
    out = bb.build(root, root / ".hf-bundle", ["model-bge"], say=lambda s: None)
    assert out["targets"]["model-bge"]["weights"] == "verified"
    assert names_in(folder) == sorted(list(FILES) + BUILT["model-bge"])
    assert (folder / "model.safetensors").read_bytes() == FILES["model.safetensors"]


def test_a_full_build_of_model_a_keeps_the_weights_and_accepts_the_two_head_files(tmp_path):
    """docs/hf_meanpool_plan.md task 2.1: the folder of model A holds the packaged files and the builder's eight."""
    root = make_root(tmp_path)
    folder = fake_weights(root, "model-qwen", FILES)
    out = bb.build(root, root / ".hf-bundle", ["model-qwen"], say=lambda s: None)
    assert out["targets"]["model-qwen"]["weights"] == "verified"
    assert names_in(folder) == sorted(list(FILES) + BUILT["model-qwen"])
    listed = [f["path"] for f in read_json(root / ".hf-bundle" / "model-qwen.files.json")]
    assert listed == sorted(list(FILES) + BUILT["model-qwen"])


def test_the_two_head_files_are_copies_of_the_files_in_release_hf_qwen(tmp_path):
    root = make_root(tmp_path)
    out = bb.build(root, root / ".hf-bundle", ["model-qwen"], cards_only=["model-qwen"], say=lambda s: None)
    for name in ("head_mean_pooled.safetensors", "mean_pooled_example.py"):
        assert (root / ".hf-bundle" / "model-qwen" / name).read_bytes() == (HF / "qwen" / name).read_bytes()
        assert name in [f["path"] for f in out["targets"]["model-qwen"]["files"]]
    assert bb.HEAD_FILES["model-qwen"] == ("head_mean_pooled.safetensors", "mean_pooled_example.py")


def test_the_build_refuses_a_head_file_whose_hash_is_not_the_one_in_results_json(tmp_path):
    root = make_root(tmp_path)
    head = root / "release" / "hf" / "qwen" / "head_mean_pooled.safetensors"
    head.write_bytes(head.read_bytes() + b"x")
    with pytest.raises(bb.BundleError) as err:
        bb.build(root, root / ".hf-bundle", ["model-qwen"], cards_only=["model-qwen"], say=lambda s: None)
    assert "head_mean_pooled.safetensors" in str(err.value) and "mean_pooled_head" in str(err.value)
    assert not (root / ".hf-bundle" / "model-qwen").exists()


@pytest.mark.parametrize("name", ["head_mean_pooled.safetensors", "mean_pooled_example.py"])
def test_the_build_names_a_missing_head_file_and_writes_nothing(tmp_path, name):
    root = make_root(tmp_path)
    (root / "release" / "hf" / "qwen" / name).unlink()
    with pytest.raises(bb.BundleError) as err:
        bb.build(root, root / ".hf-bundle", ["model-qwen"], cards_only=["model-qwen"], say=lambda s: None)
    assert name in str(err.value) and "does not exist" in str(err.value)
    assert ("fit_mean_head.py" in str(err.value)) == name.endswith(".safetensors")
    assert not (root / ".hf-bundle" / "model-qwen").exists()


def test_a_local_path_in_the_example_script_stops_the_build(tmp_path):
    root = make_root(tmp_path)
    ex = root / "release" / "hf" / "qwen" / "mean_pooled_example.py"
    ex.write_text(ex.read_text() + "# /Users/ben/model\n")
    with pytest.raises(bb.BundleError) as err:
        bb.build(root, root / ".hf-bundle", ["model-qwen"], cards_only=["model-qwen"], say=lambda s: None)
    assert "/Users/" in str(err.value) and "mean_pooled_example.py" in str(err.value)


def test_a_full_build_stops_on_a_changed_weight_file_and_writes_no_card(tmp_path):
    root = make_root(tmp_path)
    folder = fake_weights(root, "model-bge", FILES)
    (folder / "model.safetensors").write_bytes(b"w" * 49 + b"x")
    with pytest.raises(bb.BundleError) as err:
        bb.build(root, root / ".hf-bundle", ["model-bge"], say=lambda s: None)
    assert "model.safetensors" in str(err.value)
    assert not (folder / "README.md").exists()


@pytest.mark.parametrize("target,command", [("model-qwen", "package_model.py"), ("model-bge", "package_bge.py")])
def test_a_full_build_without_the_packaged_model_names_the_command_that_makes_it(tmp_path, target, command):
    root = make_root(tmp_path)
    with pytest.raises(bb.BundleError) as err:
        bb.build(root, root / ".hf-bundle", [target], say=lambda s: None)
    assert command in str(err.value) and not (root / ".hf-bundle" / target).exists()


def test_a_leak_in_a_template_stops_the_build_before_anything_is_written(tmp_path):
    root = make_root(tmp_path)
    t = root / "release" / "hf" / "cards" / "space.md"
    t.write_text(t.read_text() + "\nSee /Users/ben/secret/path.\n")
    with pytest.raises(bb.BundleError) as err:
        bb.build(root, root / ".hf-bundle", ["space"], cards_only=["space"], say=lambda s: None)
    assert "/Users/" in str(err.value) and "space.md" in str(err.value)
    assert not (root / ".hf-bundle" / "space").exists()


def test_a_placeholder_that_resolves_to_nothing_stops_the_build(tmp_path):
    root = make_root(tmp_path)
    t = root / "release" / "hf" / "cards" / "model_bge.md"
    t.write_text(t.read_text().replace("{{ bge/test/k }}", "{{ bge/test/kk }}", 1))
    with pytest.raises(bb.BundleError) as err:
        bb.build(root, root / ".hf-bundle", ["model-bge"], cards_only=["model-bge"], say=lambda s: None)
    assert "bge/test/kk" in str(err.value)
    assert not (root / ".hf-bundle" / "model-bge").exists()


def test_the_dataset_build_stops_when_the_data_file_has_one_byte_added(tmp_path):
    root = make_root(tmp_path)
    data = root / "release" / "hf" / "sources" / "meridian_triage.jsonl"
    data.write_bytes(data.read_bytes() + b"\n")
    with pytest.raises(bb.BundleError) as err:
        bb.build(root, root / ".hf-bundle", ["dataset"], cards_only=["dataset"], say=lambda s: None)
    assert "42c840012a83" in str(err.value) and not (root / ".hf-bundle" / "dataset").exists()


def test_the_dataset_build_stops_when_results_json_was_written_for_other_data(tmp_path):
    root = make_root(tmp_path)
    p = root / "release" / "hf" / "bge" / "results.json"
    r = read_json(p)
    r["data"]["sha256"] = "1" * 64
    p.write_text(json.dumps(r))
    with pytest.raises(bb.BundleError) as err:
        bb.build(root, root / ".hf-bundle", ["dataset"], cards_only=["dataset"], say=lambda s: None)
    assert "111111111111" in str(err.value)


def test_a_licence_file_that_differs_from_the_manifest_stops_the_build(tmp_path):
    root = make_root(tmp_path)
    lic = root / "release" / "hf" / "sources" / "flagembedding_LICENSE.txt"
    lic.write_text(lic.read_text() + " ")
    with pytest.raises(bb.BundleError) as err:
        bb.build(root, root / ".hf-bundle", ["model-bge"], cards_only=["model-bge"], say=lambda s: None)
    assert "flagembedding_LICENSE.txt" in str(err.value)


def test_a_missing_results_file_is_named_by_path(tmp_path):
    root = make_root(tmp_path)
    (root / "release" / "hf" / "qwen" / "results.json").unlink()
    with pytest.raises(bb.BundleError) as err:
        bb.build(root, root / ".hf-bundle", ["space"], cards_only=["space"], say=lambda s: None)
    assert "qwen/results.json" in str(err.value)


def test_an_unknown_target_is_refused_with_the_valid_names(tmp_path):
    root = make_root(tmp_path)
    with pytest.raises(bb.BundleError) as err:
        bb.build(root, root / ".hf-bundle", ["model-gpt"], say=lambda s: None)
    for t in TARGETS:
        assert t in str(err.value)


def test_a_card_is_written_over_a_stale_one_and_nothing_else_in_the_folder_changes(tmp_path):
    root = make_root(tmp_path)
    folder = fake_weights(root, "model-bge", FILES)
    (folder / "README.md").write_text("stale")
    bb.build(root, root / ".hf-bundle", ["model-bge"], say=lambda s: None)
    assert (folder / "README.md").read_text().startswith("---\n")
    assert (folder / "config.json").read_bytes() == FILES["config.json"]


# ----------------------------------------------------------------------------------------------- command line

def run(argv, capsys):
    code = bb.main(argv)
    out = capsys.readouterr()
    return code, out.out, out.err


def test_main_builds_and_prints_one_flushed_line_per_target(tmp_path, capsys):
    root = make_root(tmp_path)
    code, out, _ = run(["build", "--root", str(root), "--cards-only", "--twice"], capsys)
    assert code == 0
    for t in TARGETS:
        assert re.search(rf"^{t}: ", out, re.M), t
    assert "two builds identical: yes" in out


def test_main_writes_the_summary_file_when_asked(tmp_path, capsys):
    root = make_root(tmp_path)
    summary = tmp_path / "sum.json"
    code, _, _ = run(["build", "--root", str(root), "--cards-only", "--twice", "--summary", str(summary)], capsys)
    data = read_json(summary)
    assert code == 0 and set(data["targets"]) == set(TARGETS)
    assert data["two_builds"]["identical"] is True and "machine" in data and data["task"].startswith("2.3")


def test_main_with_only_builds_just_those_targets(tmp_path, capsys):
    root = make_root(tmp_path)
    code, _, _ = run(["build", "--root", str(root), "--cards-only", "--only", "space"], capsys)
    assert code == 0 and names_in(root / ".hf-bundle") == ["space.files.json", "space/README.md"]


def test_main_returns_1_and_writes_nothing_for_a_missing_results_file(tmp_path, capsys):
    root = make_root(tmp_path)
    (root / "release" / "hf" / "bge" / "results.json").unlink()
    code, out, err = run(["build", "--root", str(root), "--cards-only"], capsys)
    assert code == 1 and "bge/results.json" in (out + err) and not (root / ".hf-bundle").exists()


def test_main_returns_1_and_names_the_valid_targets_for_an_unknown_one(tmp_path, capsys):
    root = make_root(tmp_path)
    code, out, err = run(["build", "--root", str(root), "--only", "model-gpt"], capsys)
    assert code == 1 and all(t in (out + err) for t in TARGETS)


def test_main_returns_1_for_missing_weights_without_cards_only(tmp_path, capsys):
    root = make_root(tmp_path)
    code, out, err = run(["build", "--root", str(root), "--only", "model-bge"], capsys)
    assert code == 1 and "package_bge.py" in (out + err)


# --------------------------------------------------------------------------------------- the recorded real run

def need(path: Path):
    if not path.is_file():
        pytest.fail(f"{path} does not exist: run build_bundle.py as task 2.3 describes")
    return read_json(path)


def test_the_bundle_directory_stays_gitignored():
    assert ".hf-bundle/" in (HERE / ".gitignore").read_text().split()


def test_the_two_licence_files_are_in_the_manifest_and_match_it():
    assert verify_sources.verify(SOURCES / "MANIFEST.md") == []
    rows = {r["file"] for r in verify_sources.parse_manifest((SOURCES / "MANIFEST.md").read_text())}
    assert {"qwen3.5-0.8b-base_LICENSE.txt", "flagembedding_LICENSE.txt"} <= rows


def test_the_real_summary_lists_all_four_targets_and_two_identical_builds():
    s = need(SUMMARY)
    assert s["task"].startswith("2.3 of docs/hf_release_plan.md")
    assert set(s["targets"]) >= {"model-bge", "dataset", "space"}
    assert s["two_builds"]["identical"] is True and s["two_builds"]["files_compared"] > 0
    for t in ("model-bge", "dataset", "space"):
        for f in s["targets"][t]["files"]:
            assert set(f) == {"path", "bytes", "sha256"} and len(f["sha256"]) == 64


def test_the_recorded_bge_weights_are_the_files_that_package_check_lists():
    s = need(SUMMARY)
    listed = {f["path"]: f for f in read_json(HF / "bge" / "package_check.json")["files"]}
    got = {f["path"]: f for f in s["targets"]["model-bge"]["files"]}
    assert s["targets"]["model-bge"]["weights"] == "verified"
    assert set(listed) <= set(got) and set(got) - set(listed) == set(BUILT["model-bge"])
    assert all(got[p] == listed[p] for p in listed)


def test_the_recorded_card_files_are_what_the_current_templates_and_results_render(tmp_path):
    """If a template or a results file changed, run build_bundle.py again and commit bundle_build.json."""
    s = need(SUMMARY)
    out = bb.build(HERE, tmp_path, list(TARGETS), cards_only=list(TARGETS), say=lambda x: None)
    for t in ("model-bge", "dataset", "space"):
        rec = {f["path"]: f["sha256"] for f in s["targets"][t]["files"]}
        now = {f["path"]: f["sha256"] for f in out["targets"][t]["files"]}
        for name in BUILT[t]:
            assert rec[name] == now[name], f"{t}/{name} differs from the recorded build"


def test_the_bundle_on_disk_matches_the_recorded_summary_when_it_is_present():
    s = need(SUMMARY)
    bundle = HERE / ".hf-bundle"
    if not (bundle / "model-bge").is_dir():
        pytest.skip(".hf-bundle is gitignored and absent on this checkout")
    for t in ("model-bge", "dataset", "space"):
        for f in s["targets"][t]["files"]:
            assert sha((bundle / t / f["path"]).read_bytes()) == f["sha256"], f"{t}/{f['path']}"


def test_model_a_was_built_on_hetzner_with_its_weights_checked_and_the_cards_equal_the_ones_built_here(tmp_path):
    q = need(QWEN_SUMMARY)
    assert q["targets"]["model-qwen"]["weights"] == "verified" and q["two_builds"]["identical"] is True
    listed = {f["path"]: f for f in read_json(HF / "qwen" / "package_check.json")["files"]}
    got = {f["path"]: f for f in q["targets"]["model-qwen"]["files"]}
    assert set(got) - set(listed) == set(BUILT["model-qwen"]) and all(got[p] == listed[p] for p in listed)
    here = bb.build(HERE, tmp_path, ["model-qwen"], cards_only=["model-qwen"], say=lambda x: None)
    mine = {f["path"]: f["sha256"] for f in here["targets"]["model-qwen"]["files"]}
    for name in BUILT["model-qwen"]:
        assert got[name]["sha256"] == mine[name], f"model-qwen/{name} differs between Hetzner and this Mac"


def test_the_hetzner_rebuild_lists_the_two_head_files_and_the_weights_of_the_upload(tmp_path):
    """docs/hf_meanpool_plan.md task 2.1: 13 files, the head and its loader included, and the 3.4 GB weights unchanged."""
    q = need(QWEN_SUMMARY)
    got = {f["path"]: f for f in q["targets"]["model-qwen"]["files"]}
    assert len(got) == 13 and q["targets"]["model-qwen"]["weights"] == "verified"
    results = read_json(HF / "qwen" / "results.json")
    head = HF / "qwen" / "head_mean_pooled.safetensors"
    assert got["head_mean_pooled.safetensors"] == {"path": "head_mean_pooled.safetensors", "bytes": head.stat().st_size,
                                                  "sha256": results["mean_pooled_head"]["sha256"]}
    example = (HF / "qwen" / "mean_pooled_example.py").read_bytes()
    assert got["mean_pooled_example.py"]["sha256"] == sha(example) and got["mean_pooled_example.py"]["bytes"] == len(example)
    uploaded = {f["path"]: f for f in read_json(HF / "publish_upload.json")["repos"][0]["files"]}
    assert got["model.safetensors"]["sha256"] == uploaded["model.safetensors"]["sha256"] == \
        "268acbe9d89c90fc7ed9688e857efe9a5e94ae6b564c8c9e94b111125f13cd4f"
    for name in ("chat_template.jinja", "config.json", "tokenizer.json", "tokenizer_config.json", "LICENSE", "NOTICE",
                 "results_intervals.png", "results_quantization.png"):
        assert got[name]["sha256"] == uploaded[name]["sha256"], name
    changed = sorted(n for n in uploaded if got[n]["sha256"] != uploaded[n]["sha256"])
    assert changed == ["README.md", "results.json"]
    assert sorted(set(got) - set(uploaded)) == ["head_mean_pooled.safetensors", "mean_pooled_example.py"]


@pytest.mark.parametrize("log", [LOG, QWEN_LOG])
def test_the_logs_exist_and_hold_one_line_per_target_and_the_identity_verdict(log):
    text = log.read_text() if log.is_file() else pytest.fail(f"{log} missing")
    assert "two builds identical: yes" in text
    assert re.search(r"^(model-bge|model-qwen): ", text, re.M)


# ------------------------------------------------------------------------------------- task 2.4: the card sections

def test_the_provenance_constants_of_the_dataset_card_are_the_ones_in_the_copied_data_readme():
    readme = (SOURCES / "data_README.md").read_text()
    assert "17 October 2026" in readme and "eight claude-haiku subagents" in readme and "(seed 20261030)" in readme
    assert "Eight Claude Haiku subagents" in template("dataset.md")
    assert "data_README.md" in (SOURCES / "MANIFEST.md").read_text()


def test_the_data_facts_equal_what_the_data_readme_states(sources):
    f, readme = sources["facts"], (SOURCES / "data_README.md").read_text()
    assert f["messages"] == 1200 and f["routes"] == 8
    assert f"{f['messages_per_route']['max']} per route" in readme and f["messages_per_route"]["min"] == f["messages_per_route"]["max"]
    assert f"{f['scenarios_per_route']['max']} scenarios per route, {f['variants_per_scenario']['max']} variants per scenario" in readme
    assert f"{f['words']['min']} to {f['words']['max']} words" in readme
    assert "scenarios 26 to 30 are boundary cases" in readme and f["boundary_messages"] == 5 * 5 * 8


def test_data_facts_counts_a_small_table_by_hand():
    rows = [{"label": l, "scenario": s, "variant": v, "boundary": s == "s2", "text": "a b c " * w}
            for l in ("x", "y") for s in ("s1", "s2") for v in (1, 2) for w in (1,)]
    rows[0]["text"] = "one"
    f = bb.data_facts(rows)
    assert f == {"messages": 8, "routes": 2, "messages_per_route": {"min": 4, "max": 4},
                 "scenarios_per_route": {"min": 2, "max": 2}, "variants_per_scenario": {"min": 2, "max": 2},
                 "boundary_messages": 4, "words": {"min": 1, "max": 3}}


def test_data_facts_reports_an_uneven_table_as_a_range_and_refuses_an_empty_one():
    rows = [{"label": "x", "scenario": "s1", "variant": 1, "text": "a"}, {"label": "x", "scenario": "s1", "variant": 2, "text": "a b"},
            {"label": "y", "scenario": "s1", "variant": 1, "text": "a"}]
    f = bb.data_facts(rows)
    assert f["messages_per_route"] == {"min": 1, "max": 2} and f["variants_per_scenario"] == {"min": 1, "max": 2}
    with pytest.raises(ValueError):
        bb.data_facts([])


def test_a_changed_data_file_stops_loading_the_sources_and_names_the_file(tmp_path):
    root = make_root(tmp_path)
    data = root / "release" / "hf" / "sources" / "meridian_triage.jsonl"
    data.write_bytes(data.read_bytes() + b"\n")
    with pytest.raises(bb.BundleError) as e:
        bb.load_sources(root)
    assert "meridian_triage.jsonl" in str(e.value) and "MANIFEST.md" in str(e.value)


# the baseline rows a card reads by position: the test fails if a row moves, so a card never quotes the wrong model
BASELINE_ROWS = {6: "bge_int8_test", 8: "bge_int8_latency", 9: "bge_attack_flip", 10: "bge_64_labels", 11: "modernbert_lr_test",
                 12: "lfm25_enc_lr_test", 18: "qwen3_1.7b_q4_k_m_test", 19: "qwen3_0.6b_f16_test", 22: "kev_0.8b_test",
                 24: "most_common_route_test"}


@pytest.mark.parametrize("key", ["qwen", "bge"])
def test_the_baseline_rows_that_the_cards_read_by_position_are_the_rows_they_name(sources, key):
    for position, row_id in BASELINE_ROWS.items():
        assert sources[key]["baselines"][position]["id"] == row_id, position


def _overlap(a, b):
    return a[0] <= b[1] and b[0] <= a[1]


def test_the_overlap_claims_of_both_cards_hold_for_the_stored_intervals(sources):
    q, b = sources["qwen"], sources["bge"]
    for mine, other in ((b, q), (q, b)):
        me = mine["test"]["cluster_ci"]
        rows = [mine["baselines"][i]["cluster_95"] for i in (11, 12, 22)] + [b["comparison_rows"]["qwen3_embedding_0.6b"]["test"]["cluster_ci"]]
        rows.append(other["test"]["cluster_ci"])
        rows += [q["comparison_rows"][k]["test"]["cluster_ci"] for k in ("qwen3_0.6b_base", "granite_4.0_350m", "smollm2_360m")] if mine is q else []
        assert all(_overlap(me, r) for r in rows), mine["test"]["cluster_ci"]
    for generative in (b["baselines"][18]["wilson_95"], b["baselines"][19]["wilson_95"]):
        assert generative[1] < b["test"]["wilson"][0] and generative[1] < q["test"]["wilson"][0]


def test_the_rank_claims_of_the_qwen_card_hold(sources):
    q, b = sources["qwen"], sources["bge"]
    assert b["test"]["k"] > q["test"]["k"] and q["baselines"][22]["k"] > q["test"]["k"]
    higher = {k for k in ("qwen3_0.6b_base", "granite_4.0_350m", "smollm2_360m") if q["comparison_rows"][k]["test"]["k"] > q["test"]["k"]}
    assert higher == {"qwen3_0.6b_base", "granite_4.0_350m"}
    assert q["prediction"]["held"] is True and q["prediction"]["low"] <= q["test"]["k"] <= q["prediction"]["high"]
    assert all(v["gate"]["publishable"] is False for v in q["quantization"]["variants"].values()) and q["quantization"]["gate"]["publish_variant"] is None


def test_the_figures_that_the_qwen_card_shows_are_listed_in_the_card_and_built_from_the_plot_scripts(tmp_path):
    out = bb.render(template("model_qwen.md"), bb.load_sources(HERE), name="model_qwen.md")
    for name in bb.FIGURES["model-qwen"]:
        assert f"]({name})" in out
        assert (HF / "qwen" / name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert "](results_" not in bb.render(template("model_bge.md"), bb.load_sources(HERE), name="model_bge.md")


def test_the_builder_copies_the_figures_byte_for_byte_and_refuses_a_missing_or_non_png_one(tmp_path):
    root = make_root(tmp_path)
    for name in bb.FIGURES["model-qwen"]:
        shutil.copy(HF / "qwen" / name, root / "release" / "hf" / "qwen" / name)
    out = bb.build(root, root / ".hf-bundle", ["model-qwen"], cards_only=["model-qwen"], say=lambda s: None)
    for name in bb.FIGURES["model-qwen"]:
        assert (root / ".hf-bundle" / "model-qwen" / name).read_bytes() == (HF / "qwen" / name).read_bytes()
        assert name in [f["path"] for f in out["targets"]["model-qwen"]["files"]]
    (root / "release" / "hf" / "qwen" / "results_intervals.png").write_bytes(b"not a picture")
    with pytest.raises(bb.BundleError, match="results_intervals.png is not a PNG"):
        bb.build(root, root / "b2", ["model-qwen"], cards_only=["model-qwen"], say=lambda s: None)
    (root / "release" / "hf" / "qwen" / "results_intervals.png").unlink()
    with pytest.raises(bb.BundleError, match="results_intervals.png does not exist"):
        bb.build(root, root / "b3", ["model-qwen"], cards_only=["model-qwen"], say=lambda s: None)
