"""Build the four Hugging Face upload folders (task 2.3 of docs/hf_release_plan.md).

    python build_bundle.py build [--only TARGET ...] [--cards-only [TARGET ...]] [--twice] [--summary FILE]
                                 [--root DIR] [--bundle DIR]

Targets and what the builder writes into each folder under `.hf-bundle/` (the folder is gitignored):

    model-qwen   README.md  NOTICE  LICENSE  results.json  the two PNG figures of FIGURES  and the two files of
                 HEAD_FILES (the mean-pooled head and its loader, docs/hf_meanpool_plan.md task 2.1), beside the
                 packaged model of task 2.1 (5 files, Hetzner)
    model-bge    README.md  NOTICE  LICENSE  results.json   beside the packaged model of task 2.2 (12 files)
    dataset      README.md  train.jsonl  calibration.jsonl  test.jsonl
    space        README.md                                   the org card, a static Space named `README`

Every card is a template in `release/hf/cards/`. A figure in a template is a placeholder `{{ source/path | format }}`
resolved from one of five sources: `qwen` and `bge` are the two `results.json` files, `qwen_pkg` and `bge_pkg` are the
two `package_check.json` files, and `facts` holds counts read from the data file (see `data_facts`). A path that resolves to nothing, a float with no format and an unknown format stop the
build. No figure is typed into a template.

The two files of HEAD_FILES are copied byte for byte from `release/hf/qwen/`. The build refuses the head file when its
size or SHA-256 differs from the `mean_pooled_head` block of `qwen/results.json`, so the file on the Hub is the one
whose test result the card quotes.

A full build first checks the packaged model in the folder against the file list, sizes and SHA-256 values of its
`package_check.json` and refuses any extra file. `--cards-only` skips that check, so the cards can be built where the
weights are not (model A's weights live on Hetzner; run the full build there). `--twice` builds, deletes the files the
builder wrote, builds again and compares SHA-256 values: the acceptance test of task 2.3.

All texts are rendered and scanned for local paths and token-shaped strings before the first file is written. The
script reads only the standard library, so it runs under any Python 3.9 or later, here and on Hetzner. It writes no
date and no host name into any card, so the same inputs give the same bytes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import verify_sources  # noqa: E402

TASK = "2.3 of docs/hf_release_plan.md"
TARGETS = ("model-qwen", "model-bge", "dataset", "space")
BUILT_NAMES = ("README.md", "LICENSE", "NOTICE", "results.json")
SPLITS = ("train", "calibration", "test")
# figures that a card shows, copied byte for byte from release/hf/qwen/ (made by plot_results.py and plot_quantization.py)
FIGURES = {"model-qwen": ("results_intervals.png", "results_quantization.png")}
# the mean-pooled head of model A and the script that loads it, copied byte for byte from release/hf/qwen/ (made by
# fit_mean_head.py and written by hand; docs/hf_meanpool_plan.md tasks 1.1 and 2.1)
HEAD_FILES = {"model-qwen": ("head_mean_pooled.safetensors", "mean_pooled_example.py")}

QWEN_LICENSE = "qwen3.5-0.8b-base_LICENSE.txt"
BGE_LICENSE = "flagembedding_LICENSE.txt"
DATA_FILE = "meridian_triage.jsonl"

# the packaged-model commands, named in the error when the folder is missing
PACKAGE_COMMAND = {
    "model-qwen": "release/hf/qwen/package_model.py build (on hetzner-server)",
    "model-bge": "release/hf/package_bge.py build --out .hf-bundle/model-bge",
}


class BundleError(Exception):
    """A problem the person running the build can act on. The message names the file or value."""


# ------------------------------------------------------------------------------------------- placeholder engine

_PLACEHOLDER = re.compile(r"\{\{(.*?)\}\}", re.S)
_Q = Decimal("0.1")
_Q3 = Decimal("0.001")
_Q2 = Decimal("0.01")
_Q0 = Decimal("1")


def _number(value, path: str, fmt: str, name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BundleError(f"{name}: format '{fmt}' needs a number but {path} is {type(value).__name__}")
    return Decimal(repr(value)) if isinstance(value, float) else Decimal(value)


def _pct(value, path, fmt, name) -> str:
    return f"{(_number(value, path, fmt, name) * 100).quantize(_Q, rounding=ROUND_HALF_UP)}%"


def _dec3(value, path, fmt, name) -> str:
    return str(_number(value, path, fmt, name).quantize(_Q3, rounding=ROUND_HALF_UP))


def _dec1(value, path, fmt, name) -> str:
    return str(_number(value, path, fmt, name).quantize(_Q, rounding=ROUND_HALF_UP))


def _dec2(value, path, fmt, name) -> str:
    return str(_number(value, path, fmt, name).quantize(_Q2, rounding=ROUND_HALF_UP))


def _whole(value, path, fmt, name) -> str:
    """A float rounded half up to a whole number, with a comma every three digits (2276.27 gives 2,276)."""
    return f"{int(_number(value, path, fmt, name).quantize(_Q0, rounding=ROUND_HALF_UP)):,}"


def _int(value, path, fmt, name) -> str:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BundleError(f"{name}: format 'int' needs an integer but {path} is {value!r}")
    return str(value)


def _rng(value, path, fmt, name) -> str:
    if not isinstance(value, list) or len(value) != 2:
        raise BundleError(f"{name}: format 'rng' needs a list of two numbers but {path} is {value!r}")
    return f"{_pct(value[0], path, fmt, name)} to {_pct(value[1], path, fmt, name)}"


FORMATS = {"int": _int, "pct": _pct, "dec1": _dec1, "dec2": _dec2, "dec3": _dec3, "whole": _whole, "rng": _rng}


def lookup(sources: dict, path: str, name: str = "template"):
    parts = path.split("/")
    if parts[0] not in sources:
        raise BundleError(f"{name}: unknown source '{parts[0]}' in {path} (sources: {', '.join(sorted(sources))})")
    node = sources[parts[0]]
    for i, key in enumerate(parts[1:], 1):
        here = "/".join(parts[:i])
        if isinstance(node, dict):
            if key not in node:
                raise BundleError(f"{name}: {path} does not resolve: {here} has no key '{key}'")
            node = node[key]
        elif isinstance(node, list):
            if not key.isdigit() or int(key) >= len(node):
                raise BundleError(f"{name}: {path} does not resolve: '{key}' is not a position in the list {here}")
            node = node[int(key)]
        else:
            raise BundleError(f"{name}: {path} does not resolve: {here} holds a value, not a container")
    return node


def format_value(value, fmt: str | None, path: str, name: str = "template") -> str:
    if fmt is not None:
        if fmt not in FORMATS:
            raise BundleError(f"{name}: unknown format '{fmt}' in {path} (formats: {', '.join(FORMATS)})")
        return FORMATS[fmt](value, path, fmt, name)
    if isinstance(value, str):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        raise BundleError(f"{name}: {path} is a float and needs a formatter (| pct, | dec1, | dec2, | dec3, | whole or | rng)")
    raise BundleError(f"{name}: {path} is {type(value).__name__} and cannot be printed without a formatter")


def render(text: str, sources: dict, name: str = "template") -> str:
    """Replace every `{{ path | format }}` with the value found in `sources`."""
    if "{{" in _PLACEHOLDER.sub("", text):
        raise BundleError(f"{name}: unclosed '{{{{' placeholder")

    def one(match: re.Match) -> str:
        inner = match.group(1).strip()
        if not inner:
            raise BundleError(f"{name}: empty placeholder '{{{{ }}}}'")
        path, _, fmt = inner.partition("|")
        path, fmt = path.strip(), fmt.strip() or None
        if not path:
            raise BundleError(f"{name}: empty placeholder path in '{{{{{match.group(1)}}}}}'")
        return format_value(lookup(sources, path, name), fmt, path, name)

    return _PLACEHOLDER.sub(one, text)


def split_frontmatter(text: str) -> tuple[str, str]:
    """Return (yaml text, body) of a card that opens with a `---` block."""
    if not text.startswith("---\n"):
        raise BundleError("the card does not open with a '---' front matter block")
    rest = text[4:]
    m = re.search(r"^---[ \t]*$\n?", rest, re.M)
    if not m:
        raise BundleError("the front matter block of the card is never closed with '---'")
    return rest[: m.start()], rest[m.end():]


# ------------------------------------------------------------------------------------------------ safety scans

_LEAKS = [
    ("/Users/ path", re.compile(r"/Users/\w+")),
    ("/home/ path", re.compile(r"/home/\w+")),
    ("/root/ path", re.compile(r"(?<![\w.])/root/")),
    ("Windows user path", re.compile(r"[A-Za-z]:\\Users\\")),
    ("Hugging Face token", re.compile(r"hf_[A-Za-z0-9]{30,}")),
    ("GitHub token", re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}")),
    ("API key", re.compile(r"sk-[A-Za-z0-9_-]{20,}")),
]


def find_leaks(name: str, text: str) -> list[str]:
    """One sentence per local path or token-shaped string; a match is shown by its first eight characters only."""
    found = []
    for n, line in enumerate(text.split("\n"), 1):
        for label, pattern in _LEAKS:
            m = pattern.search(line)
            if m:
                found.append(f"{name}: line {n} holds a {label} ({m.group(0)[:8]}...)")
    return found


# ---------------------------------------------------------------------------------------------------- files

def sha256_of(path: Path) -> str:
    return verify_sources.sha256_of(path)


def _entry(path: str, data: bytes) -> dict:
    return {"path": path, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def verify_weights(folder: Path, expected: list[dict], extra_ok=BUILT_NAMES) -> list[dict]:
    """Compare the folder with the file list of a `package_check.json`; return the inventory of the packaged files."""
    folder = Path(folder)
    if not folder.is_dir():
        raise BundleError(f"{folder} does not exist")
    want = {e["path"]: e for e in expected}
    have = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())
    problems = [f"{p}: listed in package_check.json but missing" for p in sorted(want) if p not in have]
    problems += [f"{p}: in the folder but not in package_check.json" for p in have if p not in want and p not in extra_ok]
    checked = []
    for p in have:
        if p not in want:
            continue
        size = (folder / p).stat().st_size
        if size != want[p]["bytes"]:
            problems.append(f"{p}: size {size} against {want[p]['bytes']} in package_check.json")
            continue
        digest = sha256_of(folder / p)
        if digest != want[p]["sha256"]:
            problems.append(f"{p}: hash {digest[:12]} against {want[p]['sha256'][:12]} in package_check.json")
            continue
        checked.append({"path": p, "bytes": size, "sha256": digest})
    if problems:
        raise BundleError("; ".join(problems))
    return checked


def _split_bytes(source: Path, expected_sha: str) -> tuple[dict, dict]:
    data = Path(source).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected_sha:
        raise BundleError(f"{Path(source).name}: hash {digest[:12]} differs from the expected {expected_sha[:12]}")
    parts = {s: [] for s in SPLITS}
    lines = data.split(b"\n")
    if lines and lines[-1] == b"":
        lines.pop()
    for n, line in enumerate(lines, 1):
        try:
            row = json.loads(line)
        except ValueError:
            raise BundleError(f"{Path(source).name}: line {n} is not valid JSON") from None
        if not isinstance(row, dict) or "split" not in row:
            raise BundleError(f"{Path(source).name}: line {n} has no split field")
        if row["split"] not in parts:
            raise BundleError(f"{Path(source).name}: line {n} has the unknown split '{row['split']}'")
        parts[row["split"]].append(line)
    for s in SPLITS:
        if not parts[s]:
            raise BundleError(f"{Path(source).name}: no rows in the split '{s}'")
    files = {f"{s}.jsonl": b"\n".join(parts[s]) + b"\n" for s in SPLITS}
    return files, {s: len(parts[s]) for s in SPLITS}


def split_dataset(source: Path, out: Path, expected_sha: str) -> dict:
    """Write train.jsonl, calibration.jsonl and test.jsonl into `out` with the source lines unchanged and in order."""
    files, counts = _split_bytes(source, expected_sha)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (out / name).write_bytes(data)
    return counts


# ---------------------------------------------------------------------------------------------------- inputs

def _read_json(path: Path):
    if not Path(path).is_file():
        raise BundleError(f"{path} does not exist")
    return json.loads(Path(path).read_text())


def data_facts(rows: list[dict]) -> dict:
    """Counts a dataset card states, read from the rows themselves: messages, routes, scenarios and variants per route,
    boundary messages and the shortest and longest message in words (split on white space)."""
    per_route: dict[str, set] = {}
    count_by_route: dict[str, int] = {}
    variants: dict[tuple, int] = {}
    words = []
    for r in rows:
        per_route.setdefault(r["label"], set()).add(r["scenario"])
        count_by_route[r["label"]] = count_by_route.get(r["label"], 0) + 1
        variants[(r["label"], r["scenario"])] = variants.get((r["label"], r["scenario"]), 0) + 1
        words.append(len(r["text"].split()))
    scenarios = [len(v) for v in per_route.values()]
    return {
        "messages": len(rows),
        "routes": len(per_route),
        "messages_per_route": {"min": min(count_by_route.values()), "max": max(count_by_route.values())},
        "scenarios_per_route": {"min": min(scenarios), "max": max(scenarios)},
        "variants_per_scenario": {"min": min(variants.values()), "max": max(variants.values())},
        "boundary_messages": sum(1 for r in rows if r.get("boundary")),
        "words": {"min": min(words), "max": max(words)},
    }


def load_sources(root: Path) -> dict:
    """The five sources a card placeholder can name. `facts` is computed from the data file after its size and hash
    are compared with MANIFEST.md, so a changed data file stops every build."""
    hf = Path(root) / "release" / "hf"
    rows = []
    for n, line in enumerate(check_source(root, DATA_FILE).split(b"\n"), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except ValueError:
                raise BundleError(f"{DATA_FILE}: line {n} is not valid JSON") from None
    return {
        "qwen": _read_json(hf / "qwen" / "results.json"),
        "bge": _read_json(hf / "bge" / "results.json"),
        "qwen_pkg": _read_json(hf / "qwen" / "package_check.json"),
        "bge_pkg": _read_json(hf / "bge" / "package_check.json"),
        "facts": data_facts(rows),
    }


def check_source(root: Path, name: str) -> bytes:
    """Read a file of `release/hf/sources/` after comparing its size and hash with MANIFEST.md."""
    folder = Path(root) / "release" / "hf" / "sources"
    manifest = folder / "MANIFEST.md"
    if not manifest.is_file():
        raise BundleError(f"{manifest} does not exist")
    rows = {r["file"]: r for r in verify_sources.parse_manifest(manifest.read_text())}
    if name not in rows:
        raise BundleError(f"{name} is not listed in {manifest.name}")
    path = folder / name
    if not path.is_file():
        raise BundleError(f"{path} does not exist")
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if len(data) != rows[name]["size"] or digest != rows[name]["sha256"]:
        raise BundleError(f"{name}: size {len(data)} against {rows[name]['size']} in MANIFEST.md, "
                          f"hash {digest[:12]} against {rows[name]['sha256'][:12]}")
    return data


def _template(root: Path, name: str) -> str:
    path = Path(root) / "release" / "hf" / "cards" / name
    if not path.is_file():
        raise BundleError(f"{path} does not exist")
    return path.read_text()


# ---------------------------------------------------------------------------------------------------- targets

def _card(root, sources, template_name) -> bytes:
    text = render(_template(root, template_name), sources, name=template_name)
    leaks = find_leaks(template_name, text)
    if leaks:
        raise BundleError("; ".join(leaks))
    return text.encode("utf-8")


def _figure(root: Path, name: str) -> bytes:
    path = Path(root) / "release" / "hf" / "qwen" / name
    if not path.is_file():
        raise BundleError(f"{path} does not exist: run the plot script of task 1.7 or 1.8")
    data = path.read_bytes()
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise BundleError(f"{path} is not a PNG file")
    return data


def _head_file(root: Path, sources: dict, name: str) -> bytes:
    """One file of HEAD_FILES. The head must be the file that `results.json` describes in its `mean_pooled_head` block."""
    path = Path(root) / "release" / "hf" / "qwen" / name
    if not path.is_file():
        how = ("run release/hf/qwen/fit_mean_head.py" if name.endswith(".safetensors")
               else "restore it from git, it is written by hand")
        raise BundleError(f"{path} does not exist: {how} (task 1.1 of docs/hf_meanpool_plan.md)")
    data = path.read_bytes()
    if name.endswith(".safetensors"):
        block = sources["qwen"].get("mean_pooled_head")
        if not isinstance(block, dict) or "sha256" not in block or "bytes" not in block:
            raise BundleError("qwen/results.json has no mean_pooled_head block with a sha256 and a size")
        digest = hashlib.sha256(data).hexdigest()
        if digest != block["sha256"] or len(data) != block["bytes"]:
            raise BundleError(f"{name}: size {len(data)} and hash {digest[:12]} differ from the {block['bytes']} bytes and "
                              f"hash {str(block['sha256'])[:12]} of the mean_pooled_head block in qwen/results.json")
    return data


def prepare(target: str, root: Path, sources: dict) -> dict[str, bytes]:
    """Return the bytes of every file the builder writes into `target`, after every check that needs no weights."""
    if target == "model-qwen":
        files = {"README.md": _card(root, sources, "model_qwen.md"),
                 "NOTICE": _card(root, sources, "NOTICE_qwen.txt"),
                 "LICENSE": check_source(root, QWEN_LICENSE),
                 "results.json": (Path(root) / "release" / "hf" / "qwen" / "results.json").read_bytes()}
        for name in FIGURES["model-qwen"]:
            files[name] = _figure(root, name)
        for name in HEAD_FILES["model-qwen"]:
            files[name] = _head_file(root, sources, name)
        return files
    if target == "model-bge":
        return {"README.md": _card(root, sources, "model_bge.md"),
                "NOTICE": _card(root, sources, "NOTICE_bge.txt"),
                "LICENSE": check_source(root, BGE_LICENSE),
                "results.json": (Path(root) / "release" / "hf" / "bge" / "results.json").read_bytes()}
    if target == "dataset":
        check_source(root, DATA_FILE)
        expected = sources["bge"]["data"]["sha256"]
        source = Path(root) / "release" / "hf" / "sources" / DATA_FILE
        actual = sha256_of(source)
        if actual != expected:
            raise BundleError(f"bge/results.json says the data has hash {expected[:12]}, {DATA_FILE} has {actual[:12]}")
        files, _ = _split_bytes(source, expected)
        files["README.md"] = _card(root, sources, "dataset.md")
        return files
    if target == "space":
        return {"README.md": _card(root, sources, "space.md")}
    raise BundleError(f"unknown target '{target}' (targets: {', '.join(TARGETS)})")


def _scan(target: str, files: dict[str, bytes]) -> None:
    problems = []
    for name, data in files.items():
        if name == "LICENSE" or name in FIGURES.get(target, ()) or name.endswith(".safetensors"):
            continue
        problems += find_leaks(f"{target}/{name}", data.decode("utf-8"))
    if problems:
        raise BundleError("; ".join(problems))


def _expected_files(root: Path, target: str) -> list[dict]:
    key = "qwen" if target == "model-qwen" else "bge"
    return _read_json(Path(root) / "release" / "hf" / key / "package_check.json")["files"]


def _machine() -> str:
    return f"{platform.system()} {platform.release()}, {os.cpu_count()} logical cores, python {platform.python_version()}"


def _write_target(bundle: Path, target: str, files: dict[str, bytes], is_model: bool, weights: list[dict] | None):
    folder = Path(bundle) / target
    if not is_model and folder.is_dir():
        extra = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())
        extra = [p for p in extra if p not in files]
        if extra:
            raise BundleError(f"{folder} holds files the builder does not write: {', '.join(extra)}; remove the folder")
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (folder / name).write_bytes(data)
    built = [_entry(n, d) for n, d in files.items()]
    listing = sorted(built + (weights or []), key=lambda e: e["path"])
    (Path(bundle) / f"{target}.files.json").write_text(json.dumps(listing, indent=2) + "\n")
    return listing


def build(root, bundle, targets, cards_only=None, twice: bool = False, say=print) -> dict:
    """Build `targets` into `bundle`. `cards_only` lists targets whose weights are not checked."""
    root, bundle = Path(root), Path(bundle)
    unknown = [t for t in targets if t not in TARGETS]
    if unknown:
        raise BundleError(f"unknown target {', '.join(unknown)} (targets: {', '.join(TARGETS)})")
    cards_only = set(cards_only or [])
    sources = load_sources(root)

    verified: dict[str, list[dict]] = {}

    def once() -> dict:
        planned = {}
        for t in targets:
            files = prepare(t, root, sources)
            _scan(t, files)
            planned[t] = files
        for t in targets:
            if t.startswith("model-") and t not in cards_only and t not in verified:
                folder = bundle / t
                if not folder.is_dir():
                    raise BundleError(f"{folder} does not exist: build the packaged model first with "
                                      f"{PACKAGE_COMMAND[t]}")
                verified[t] = verify_weights(folder, _expected_files(root, t),
                                             extra_ok=BUILT_NAMES + FIGURES.get(t, ()) + HEAD_FILES.get(t, ()))
        out = {}
        for t in targets:
            is_model = t.startswith("model-")
            listing = _write_target(bundle, t, planned[t], is_model, verified.get(t))
            out[t] = {"weights": "verified" if t in verified else "skipped (cards only)",
                      "built": sorted(planned[t]), "files": listing}
        return out

    result = {"task": TASK, "machine": _machine(), "targets": once()}
    for t in targets:
        n = len(result["targets"][t]["files"])
        say(f"{t}: {n} files, {sum(f['bytes'] for f in result['targets'][t]['files'])} bytes, "
            f"weights {result['targets'][t]['weights']}; wrote {', '.join(result['targets'][t]['built'])}")
    if twice:
        first = {t: {n: _hash_of(bundle / t / n) for n in result["targets"][t]["built"]} for t in targets}
        for t in targets:
            for n in first[t]:
                (bundle / t / n).unlink()
        again = once()
        second = {t: {n: _hash_of(bundle / t / n) for n in again[t]["built"]} for t in targets}
        identical = first == second
        result["two_builds"] = {
            "identical": identical,
            "files_compared": sum(len(v) for v in first.values()),
            "method": "built, deleted the files the builder wrote, built again, compared SHA-256 of each of those files",
        }
        say(f"two builds identical: {'yes' if identical else 'no'} ({result['two_builds']['files_compared']} files compared)")
    return result


def _hash_of(path: Path) -> str:
    return sha256_of(path)


# ------------------------------------------------------------------------------------------------ command line

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="write the upload folders")
    b.add_argument("--root", default=str(HERE.parent.parent), help="repository root (default: this repository)")
    b.add_argument("--bundle", default=None, help="output folder (default: ROOT/.hf-bundle)")
    b.add_argument("--only", nargs="+", default=None, help=f"targets to build (default: all of {', '.join(TARGETS)})")
    b.add_argument("--cards-only", nargs="*", default=None, metavar="TARGET",
                   help="skip the weight check for these targets (all targets when none are named)")
    b.add_argument("--twice", action="store_true", help="build, delete the written files, build again, compare")
    b.add_argument("--summary", default=None, help="write a JSON record of the run to this file")
    a = ap.parse_args(argv)

    root = Path(a.root)
    bundle = Path(a.bundle) if a.bundle else root / ".hf-bundle"
    targets = list(a.only) if a.only else list(TARGETS)
    cards = None if a.cards_only is None else (a.cards_only or list(targets))

    def say(line: str) -> None:
        print(line, flush=True)

    try:
        result = build(root, bundle, targets, cards_only=cards, twice=a.twice, say=say)
    except BundleError as e:
        print(f"build_bundle: {e}", file=sys.stderr, flush=True)
        return 1
    if a.summary:
        import datetime
        record = {"task": result["task"], "date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                  "machine": result["machine"], **{k: v for k, v in result.items() if k not in ("task", "machine")}}
        Path(a.summary).write_text(json.dumps(record, indent=2) + "\n")
    if a.twice and not result["two_builds"]["identical"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
