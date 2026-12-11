"""Records for a local decision system: a manifest, an insert-only decision log with a hash chain, a network guard, replay and an evidence pack.

Standard library only. Used by notebook 30 (30_offline_and_auditable_run.ipynb) and tested by test_audit.py.

What each part covers, and what it does not:
- Manifest: SHA-256 of every file a release rests on, plus the runtime build and the command line. It shows which files ran. It does not prove the files are safe.
- DecisionLog: one row per decision in a SQLite table that refuses UPDATE and DELETE. Each row carries the hash of the row before it, so an edited
  row breaks the chain at that row. An editor with write access can recompute every later hash; keep the last hash somewhere the editor cannot reach
  (verify() takes it as `last_hash`).
- NetworkGuard: makes any connection from THIS Python process to a non-loopback address raise. It says nothing about other processes; use
  server_connections() for the model server.
- replay(): sends a stored prompt to the server again and reports whether the reply is byte-identical.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import shutil
import socket
import sqlite3
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

GENESIS = "0" * 64


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


# ---- manifest -------------------------------------------------------------------------------------------------------------

def build_manifest(files: dict, **facts) -> dict:
    """files maps a role ("model", "server", "head") to a path. facts are copied in as given (runtime build, command line, seed)."""
    entries = {role: {"name": Path(p).name, "bytes": Path(p).stat().st_size, "sha256": sha256_file(p)} for role, p in files.items()}
    m = {"files": entries, "python": sys.version.split()[0], **facts}
    m["manifest_sha256"] = sha256_text(canonical({k: v for k, v in m.items() if k != "manifest_sha256"}))
    return m


# ---- decision log ---------------------------------------------------------------------------------------------------------

FIELDS = ("ts", "subject_ref", "input_sha256", "tier", "model", "route", "confidence", "prompt", "output", "manifest_sha256")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts REAL NOT NULL, subject_ref TEXT NOT NULL, input_sha256 TEXT NOT NULL, tier TEXT NOT NULL, model TEXT NOT NULL,
  route TEXT NOT NULL, confidence REAL, prompt TEXT, output TEXT, manifest_sha256 TEXT NOT NULL,
  prev_hash TEXT NOT NULL, record_hash TEXT NOT NULL);
CREATE TRIGGER IF NOT EXISTS decisions_no_update BEFORE UPDATE ON decisions BEGIN SELECT RAISE(ABORT, 'decision records are insert-only'); END;
CREATE TRIGGER IF NOT EXISTS decisions_no_delete BEFORE DELETE ON decisions BEGIN SELECT RAISE(ABORT, 'decision records are insert-only'); END;
"""


def subject_ref(key: bytes, subject_id: str) -> str:
    """A keyed hash of the person or message id. Without the key the reference cannot be matched back to the id; with it, erasure is possible by
    deleting the key."""
    return hmac.new(key, subject_id.encode("utf-8"), hashlib.sha256).hexdigest()[:32]


def _record_hash(prev_hash: str, row: dict) -> str:
    return sha256_text(prev_hash + canonical({k: row[k] for k in FIELDS}))


class DecisionLog:
    def __init__(self, path):
        self.path = str(path)
        self.db = sqlite3.connect(self.path)
        self.db.executescript(_SCHEMA)
        self.db.commit()

    def last_hash(self) -> str:
        r = self.db.execute("SELECT record_hash FROM decisions ORDER BY id DESC LIMIT 1").fetchone()
        return r[0] if r else GENESIS

    def add(self, *, subject_ref, input_sha256, tier, model, route, confidence, prompt, output, manifest_sha256, ts=None) -> str:
        row = dict(ts=time.time() if ts is None else ts, subject_ref=subject_ref, input_sha256=input_sha256, tier=tier, model=model, route=route,
                   confidence=confidence, prompt=prompt, output=output, manifest_sha256=manifest_sha256)
        prev = self.last_hash()
        h = _record_hash(prev, row)
        self.db.execute(f"INSERT INTO decisions ({','.join(FIELDS)}, prev_hash, record_hash) VALUES ({','.join('?' * (len(FIELDS) + 2))})",
                        [row[k] for k in FIELDS] + [prev, h])
        self.db.commit()
        return h

    def rows(self) -> list[dict]:
        cur = self.db.execute("SELECT id, " + ",".join(FIELDS) + ", prev_hash, record_hash FROM decisions ORDER BY id")
        names = [d[0] for d in cur.description]
        return [dict(zip(names, r)) for r in cur.fetchall()]

    def close(self):
        self.db.close()


def verify(path, last_hash: str | None = None) -> dict:
    """Recompute the chain. Returns {"ok", "n", "first_break"}. first_break is the id of the first row whose stored hash does not match the
    recomputed one (an edit), whose prev_hash does not match the row before (a row removed or reordered), or "after last row" when the final hash differs
    from last_hash (rows cut off the end)."""
    log = DecisionLog(path)
    prev, n = GENESIS, 0
    try:
        for row in log.rows():
            n += 1
            if row["prev_hash"] != prev or _record_hash(prev, row) != row["record_hash"]:
                return {"ok": False, "n": n, "first_break": row["id"]}
            prev = row["record_hash"]
        if last_hash is not None and prev != last_hash:
            return {"ok": False, "n": n, "first_break": "after last row"}
        return {"ok": True, "n": n, "first_break": None}
    finally:
        log.close()


# ---- network guard --------------------------------------------------------------------------------------------------------

def _is_loopback(host) -> bool:
    return isinstance(host, str) and (host in ("localhost", "::1") or host.startswith("127."))


class OutboundBlocked(RuntimeError):
    pass


@contextmanager
def NetworkGuard():
    """While active, a connection from this Python process to any address other than loopback raises OutboundBlocked. Yields the list of blocked
    attempts as (host, port). Name lookups for a non-loopback name are blocked too, because a lookup already sends the name to a resolver."""
    blocked: list[tuple] = []
    real_connect, real_connect_ex, real_getaddrinfo = socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo

    def check(addr):
        host = addr[0] if isinstance(addr, tuple) else addr
        if not _is_loopback(host):
            blocked.append((host, addr[1] if isinstance(addr, tuple) and len(addr) > 1 else None))
            raise OutboundBlocked(f"outbound connection to {host!r} blocked")

    def connect(self, addr):
        if self.family in (socket.AF_INET, socket.AF_INET6): check(addr)
        return real_connect(self, addr)

    def connect_ex(self, addr):
        if self.family in (socket.AF_INET, socket.AF_INET6): check(addr)
        return real_connect_ex(self, addr)

    def getaddrinfo(host, *a, **k):
        if host is not None and not _is_loopback(host):
            blocked.append((host, None)); raise OutboundBlocked(f"name lookup for {host!r} blocked")
        return real_getaddrinfo(host, *a, **k)

    socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo = connect, connect_ex, getaddrinfo
    try:
        yield blocked
    finally:
        socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo = real_connect, real_connect_ex, real_getaddrinfo


def server_connections(pid: int) -> list[str]:
    """Open internet sockets of one process, as lsof lists them, minus listeners and loopback pairs. An empty list means no connection to another
    machine at the moment of the call. A call that opens and closes inside a millisecond is missed; run it repeatedly during a request."""
    out = subprocess.run(["lsof", "-nP", "-a", "-p", str(pid), "-i"], capture_output=True, text=True).stdout.splitlines()[1:]
    keep = []
    for line in out:
        if "(LISTEN)" in line: continue
        if "->" in line:
            peer = line.split("->")[1].split()[0]
            if peer.startswith(("127.", "[::1]")): continue
        keep.append(line.strip())
    return keep


# ---- replay and evidence pack ---------------------------------------------------------------------------------------------

def replay(record: dict, call) -> dict:
    """call(prompt) returns the reply text. Reports whether it equals the stored output byte for byte, and the first differing character if not."""
    again = call(record["prompt"])
    if again == record["output"]:
        return {"id": record["id"], "identical": True}
    stored = record["output"]
    i = next((k for k, (a, b) in enumerate(zip(stored, again)) if a != b), min(len(stored), len(again)))
    return {"id": record["id"], "identical": False, "first_difference_at_char": i, "stored": stored[:80], "again": again[:80]}


def pack(out_dir, files: dict) -> Path:
    """Copy files (name -> source path) into out_dir and write SHA256SUMS beside them."""
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    sums = []
    for name, src in files.items():
        shutil.copyfile(src, out / name)
        sums.append(f"{sha256_file(out / name)}  {name}")
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    return out


def verify_pack(out_dir) -> dict:
    out = Path(out_dir); bad = []
    for line in (out / "SHA256SUMS").read_text().splitlines():
        h, name = line.split("  ", 1)
        if not (out / name).exists() or sha256_file(out / name) != h: bad.append(name)
    return {"ok": not bad, "changed_or_missing": bad}


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "verify" and len(sys.argv) >= 3:
        print(json.dumps(verify(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)))
    elif cmd == "verify-pack" and len(sys.argv) == 3:
        print(json.dumps(verify_pack(sys.argv[2])))
    else:
        print("usage: audit.py verify DB [LAST_HASH] | audit.py verify-pack FOLDER")
