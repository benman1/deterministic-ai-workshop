#!/usr/bin/env python3
"""Airlock check for one model file before it crosses into the offline zone.

Run on the connected machine:  python airlock_check.py MODEL.gguf --sha256 <publisher hash>
Checks: SHA-256 against the publisher's value, file format (refuse pickle), and the GGUF chat
template (printed in full, scanned for code-like tokens). It reads the file with bounds-checked Python,
never loads it into an inference engine. It does not detect poisoned weights.
Exit code 0: all checks passed. 1: a check failed. 2: usage error.
"""
from __future__ import annotations

import argparse
import hashlib
import struct
import sys
from pathlib import Path

MAX_STR = 1 << 20          # refuse any string over 1 MiB
MAX_KV = 100_000           # refuse a header that claims more key-value pairs
SUSPECT = ["__class__", "__globals__", "__import__", "subprocess", "popen", "eval(", "exec(", "os.system", "import os"]
# GGML tensor types: (elements per block, bytes per block). Types not listed make the trailing-byte check say so.
TYPE_SIZE = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 9: (32, 36),
             10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292),
             24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8), 30: (1, 2)}
MAX_TENSORS = 1_000_000
SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sniff_format(path: Path) -> str:
    with path.open("rb") as f:
        head = f.read(8)
    if head[:4] == b"GGUF":
        return "gguf"
    if head[:2] in (b"PK", b"\x80\x02", b"\x80\x04", b"\x80\x05") or head[:1] == b"\x80":
        return "pickle-or-zip"          # PyTorch .bin and .pt files: refuse
    if len(head) == 8 and struct.unpack("<Q", head)[0] < (100 << 20) and path.suffix == ".safetensors":
        return "safetensors"
    return "unknown"


class _Reader:
    def __init__(self, f, size):
        self.f, self.size = f, size

    def take(self, n):
        if n < 0 or self.f.tell() + n > self.size:
            raise ValueError("header runs past end of file")
        return self.f.read(n)

    def unpack(self, fmt):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self):
        n = self.unpack("<Q")
        if n > MAX_STR:
            raise ValueError(f"string of {n} bytes refused")
        return self.take(n).decode("utf-8", errors="replace")

    def value(self, t, depth=0):
        if t in SCALAR:
            return self.unpack(SCALAR[t])
        if t == 8:
            return self.string()
        if t == 9:
            if depth > 1:
                raise ValueError("nested arrays refused")
            et, n = self.unpack("<I"), self.unpack("<Q")
            if n > 10_000_000:
                raise ValueError("array too long")
            if et in SCALAR:                        # skip scalar arrays without building them
                self.take(n * struct.calcsize(SCALAR[et]))
                return f"<array of {n}>"
            return [self.value(et, depth + 1) for _ in range(min(n, 2_000_000))] and f"<array of {n}>"
        raise ValueError(f"unknown value type {t}")


def gguf_inspect(path: Path) -> dict:
    """Return the chat template and the number of bytes after the last tensor (None if it cannot be computed)."""
    size = path.stat().st_size
    template, alignment = None, 32
    with path.open("rb") as f:
        r = _Reader(f, size)
        if r.take(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        version = r.unpack("<I")
        if version not in (2, 3):
            raise ValueError(f"GGUF version {version} not handled")
        n_tensors = r.unpack("<Q")
        n_kv = r.unpack("<Q")
        if n_kv > MAX_KV:
            raise ValueError(f"{n_kv} key-value pairs refused")
        if n_tensors > MAX_TENSORS:
            raise ValueError(f"{n_tensors} tensors refused")
        for _ in range(n_kv):
            key = r.string()
            val = r.value(r.unpack("<I"))
            if key == "tokenizer.chat_template" and isinstance(val, str):
                template = val
            if key == "general.alignment" and isinstance(val, int) and 0 < val <= 4096:
                alignment = val
        last_end, unknown = 0, False
        for _ in range(n_tensors):
            r.string()
            n_dims = r.unpack("<I")
            if n_dims > 8:
                raise ValueError("tensor with more than 8 dimensions refused")
            dims = [r.unpack("<Q") for _ in range(n_dims)]
            ttype, offset = r.unpack("<I"), r.unpack("<Q")
            if ttype not in TYPE_SIZE:
                unknown = True
                continue
            blck, tsize = TYPE_SIZE[ttype]
            n = 1
            for d in dims:
                n *= d
            last_end = max(last_end, offset + (n // blck) * tsize)
        data_start = -(-f.tell() // alignment) * alignment
    trailing = None if unknown else max(0, size - (data_start + last_end))
    return {"template": template, "trailing": trailing, "alignment": alignment}


def gguf_template(path: Path):
    return gguf_inspect(path)["template"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model", type=Path)
    ap.add_argument("--sha256", help="hash published by the model's source")
    a = ap.parse_args(argv)
    if not a.model.is_file():
        print(f"no such file: {a.model}")
        return 2
    ok = True
    digest = sha256_of(a.model)
    print(f"sha256   {digest}")
    if a.sha256:
        match = digest == a.sha256.lower()
        print(f"hash     {'MATCH' if match else 'MISMATCH'} against the supplied value")
        ok &= match
    else:
        print("hash     no publisher value supplied: record this one in the manifest")
    fmt = sniff_format(a.model)
    print(f"format   {fmt}")
    if fmt == "pickle-or-zip" or fmt == "unknown":
        print("format   REFUSED: only GGUF and safetensors cross the airlock")
        ok = False
    if fmt == "gguf":
        try:
            info = gguf_inspect(a.model)
        except ValueError as e:
            print(f"header   REFUSED: {e}")
            return 1
        tpl = info["template"]
        if info["trailing"] is None:
            print("trailing a tensor type is not in our table: end of data not checked")
        elif info["trailing"] >= info["alignment"]:
            print(f"trailing FLAGGED: {info['trailing']} bytes after the last tensor, where no loader reads")
            ok = False
        else:
            print(f"trailing {info['trailing']} bytes after the last tensor (padding only)")
        if tpl is None:
            print("template none embedded")
        else:
            print(f"template {len(tpl)} characters, read it before first load:\n---\n{tpl}\n---")
            hits = [s for s in SUSPECT if s in tpl]
            print(f"scan     {'FLAGGED: ' + ', '.join(hits) if hits else 'no code-like token from the list'} (a short list, not a proof)")
            ok &= not hits
    print("RESULT   " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
