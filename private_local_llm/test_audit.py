"""Tests for audit.py. Run from the repo root: .venv/bin/python -m pytest private_local_llm/test_audit.py"""
import json, socket, sqlite3, threading, sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).parent))
import audit


def make_log(tmp_path, n=5):
    log = audit.DecisionLog(tmp_path / "d.db")
    for i in range(n):
        log.add(subject_ref=f"s{i}", input_sha256=audit.sha256_text(f"m{i}"), tier="encoder", model="bge", route="refund_claim", confidence=0.9,
                prompt=f"p{i}", output=f"o{i}", manifest_sha256="m" * 64, ts=1000.0 + i)
    return log


def test_manifest_hash_changes_with_a_file_byte(tmp_path):
    f = tmp_path / "model.bin"; f.write_bytes(b"abc")
    m1 = audit.build_manifest({"model": f}, seed=1)
    f.write_bytes(b"abd")
    m2 = audit.build_manifest({"model": f}, seed=1)
    assert m1["files"]["model"]["sha256"] != m2["files"]["model"]["sha256"] and m1["manifest_sha256"] != m2["manifest_sha256"]


def test_subject_ref_depends_on_the_key():
    assert audit.subject_ref(b"k1", "u1") != audit.subject_ref(b"k2", "u1")
    assert audit.subject_ref(b"k1", "u1") == audit.subject_ref(b"k1", "u1")


def test_update_and_delete_are_refused(tmp_path):
    log = make_log(tmp_path)
    with pytest.raises(sqlite3.DatabaseError):
        log.db.execute("UPDATE decisions SET route='x' WHERE id=1")
    with pytest.raises(sqlite3.DatabaseError):
        log.db.execute("DELETE FROM decisions WHERE id=1")


def test_clean_chain_verifies(tmp_path):
    log = make_log(tmp_path); last = log.last_hash(); log.close()
    assert audit.verify(tmp_path / "d.db", last) == {"ok": True, "n": 5, "first_break": None}


def _tamper(path, sql):
    db = sqlite3.connect(path); db.executescript("DROP TRIGGER decisions_no_update; DROP TRIGGER decisions_no_delete;"); db.executescript(sql); db.commit(); db.close()


def test_an_edited_row_breaks_the_chain_at_that_row(tmp_path):
    log = make_log(tmp_path); log.close()
    _tamper(tmp_path / "d.db", "UPDATE decisions SET route='baggage_claim' WHERE id=3;")
    assert audit.verify(tmp_path / "d.db") == {"ok": False, "n": 3, "first_break": 3}


def test_a_removed_middle_row_is_found(tmp_path):
    log = make_log(tmp_path); log.close()
    _tamper(tmp_path / "d.db", "DELETE FROM decisions WHERE id=2;")
    r = audit.verify(tmp_path / "d.db")
    assert not r["ok"] and r["first_break"] == 3


def test_rows_cut_off_the_end_are_found_only_with_the_stored_last_hash(tmp_path):
    log = make_log(tmp_path); last = log.last_hash(); log.close()
    _tamper(tmp_path / "d.db", "DELETE FROM decisions WHERE id=5;")
    assert audit.verify(tmp_path / "d.db")["ok"] is True          # the chain alone cannot see it
    assert audit.verify(tmp_path / "d.db", last) == {"ok": False, "n": 4, "first_break": "after last row"}


def test_an_editor_who_recomputes_every_hash_passes_without_the_stored_last_hash(tmp_path):
    log = make_log(tmp_path, 3); last = log.last_hash(); log.close()
    db = sqlite3.connect(tmp_path / "d.db"); db.executescript("DROP TRIGGER decisions_no_update;")
    rows = db.execute("SELECT id, " + ",".join(audit.FIELDS) + " FROM decisions ORDER BY id").fetchall(); prev = audit.GENESIS
    for r in rows:
        row = dict(zip(audit.FIELDS, r[1:])); row["route"] = "payment_dispute"
        h = audit._record_hash(prev, row)
        db.execute("UPDATE decisions SET route=?, prev_hash=?, record_hash=? WHERE id=?", ("payment_dispute", prev, h, r[0])); prev = h
    db.commit(); db.close()
    assert audit.verify(tmp_path / "d.db")["ok"] is True
    assert audit.verify(tmp_path / "d.db", last)["ok"] is False


def test_guard_blocks_an_outbound_connection_and_records_it():
    with audit.NetworkGuard() as blocked:
        with pytest.raises(audit.OutboundBlocked):
            socket.create_connection(("93.184.216.34", 80), timeout=1)
        with pytest.raises(audit.OutboundBlocked):
            socket.getaddrinfo("huggingface.co", 443)
    assert [h for h, _ in blocked] == ["93.184.216.34", "huggingface.co"]


def test_guard_allows_loopback_and_is_removed_afterwards():
    before = (socket.socket.connect, socket.getaddrinfo)
    srv = socket.socket(); srv.bind(("127.0.0.1", 0)); srv.listen(1); port = srv.getsockname()[1]
    t = threading.Thread(target=lambda: srv.accept()); t.start()
    with audit.NetworkGuard() as blocked:
        socket.create_connection(("127.0.0.1", port), timeout=2).close()
    t.join(); srv.close()
    assert blocked == []
    assert (socket.socket.connect, socket.getaddrinfo) == before


def test_replay_reports_identical_and_the_first_difference():
    rec = {"id": 1, "prompt": "p", "output": "refund_claim"}
    assert audit.replay(rec, lambda p: "refund_claim") == {"id": 1, "identical": True}
    r = audit.replay(rec, lambda p: "refund_clxim")
    assert r["identical"] is False and r["first_difference_at_char"] == 9


def test_pack_verifies_and_fails_after_one_byte_is_edited(tmp_path):
    a = tmp_path / "a.txt"; a.write_text("alpha"); b = tmp_path / "b.txt"; b.write_text("beta")
    out = audit.pack(tmp_path / "pack", {"a.txt": a, "b.txt": b})
    assert audit.verify_pack(out) == {"ok": True, "changed_or_missing": []}
    (out / "b.txt").write_text("betA")
    assert audit.verify_pack(out) == {"ok": False, "changed_or_missing": ["b.txt"]}
