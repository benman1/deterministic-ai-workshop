"""Check release/hf/sources/MANIFEST.md against the files beside it.

    .venv/bin/python release/hf/verify_sources.py [path/to/MANIFEST.md]

A manifest row is a markdown table row whose first cell is a backticked file name, whose second
cell is the size in bytes and whose third cell is a SHA-256 in backticks. Other rows (headings,
the Hub URL table task 4.1 adds) are ignored. Exit 0 when every listed file exists with the
listed size and hash, nothing else sits in the folder, and the five required sources are listed.
"""
import hashlib
import re
import sys
from pathlib import Path

REQUIRED = {
    "meridian_triage.jsonl",
    "notebook01_results.txt",
    "probe36_README.md",
    "probe36_analysis.out",
    "probe41_results.json",
}

_ROW = re.compile(r"^\|\s*`([^`]+)`\s*\|\s*(\d+)\s*\|\s*`([0-9a-f]{64})`\s*\|")


def parse_manifest(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        m = _ROW.match(line)
        if m:
            rows.append({"file": m.group(1), "size": int(m.group(2)), "sha256": m.group(3)})
    return rows


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(manifest_path: Path) -> list[str]:
    """Return one sentence per problem; an empty list means the manifest and the folder agree."""
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        return [f"{manifest_path}: manifest file does not exist"]
    rows = parse_manifest(manifest_path.read_text())
    if not rows:
        return [f"{manifest_path.name}: no rows found (expected `file` | bytes | `sha256` ...)"]
    folder = manifest_path.parent
    problems = []
    listed = {r["file"] for r in rows}
    for name in sorted(REQUIRED - listed):
        problems.append(f"{name}: required source is not listed in {manifest_path.name}")
    for r in rows:
        path = folder / r["file"]
        if not path.is_file():
            problems.append(f"{r['file']}: listed in the manifest but missing from {folder}")
            continue
        size = path.stat().st_size
        if size != r["size"]:
            problems.append(f"{r['file']}: size {size} differs from manifest {r['size']}")
        digest = sha256_of(path)
        if digest != r["sha256"]:
            problems.append(f"{r['file']}: hash {digest[:12]}... differs from manifest {r['sha256'][:12]}...")
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.name != manifest_path.name and path.name not in listed:
            problems.append(f"{path.name}: present in {folder.name} but not in the manifest")
    return problems


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "sources" / "MANIFEST.md"
    found = verify(target)
    for p in found:
        print("PROBLEM:", p, flush=True)
    if found:
        sys.exit(1)
    print(f"ok: {len(parse_manifest(target.read_text()))} files match {target}", flush=True)
