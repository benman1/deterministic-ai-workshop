"""Tests for airlock_check.py: build tiny GGUF files by hand and check the verdicts."""
import struct, hashlib, pytest
import airlock_check as ac


def _s(x: str) -> bytes:
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def make_gguf(path, template=None, n_kv_claimed=None):
    kvs = [(_s("general.name") + struct.pack("<I", 8) + _s("tiny"))]
    if template is not None:
        kvs.append(_s("tokenizer.chat_template") + struct.pack("<I", 8) + _s(template))
    n = len(kvs) if n_kv_claimed is None else n_kv_claimed
    path.write_bytes(b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", n) + b"".join(kvs))
    return path


def test_clean_template_passes(tmp_path):
    p = make_gguf(tmp_path / "ok.gguf", "{{ messages[0]['content'] }}")
    assert ac.main([str(p), "--sha256", hashlib.sha256(p.read_bytes()).hexdigest()]) == 0


def test_hash_mismatch_fails(tmp_path):
    p = make_gguf(tmp_path / "ok.gguf", "hello")
    assert ac.main([str(p), "--sha256", "0" * 64]) == 1


def test_code_like_template_is_flagged(tmp_path):
    p = make_gguf(tmp_path / "bad.gguf", "{{ ''.__class__.__mro__[1].__subclasses__() }}")
    assert ac.main([str(p)]) == 1


def test_pickle_is_refused(tmp_path):
    p = tmp_path / "model.bin"
    p.write_bytes(b"\x80\x02cos\nsystem\n")
    assert ac.main([str(p)]) == 1


def test_header_claiming_too_many_pairs_is_refused(tmp_path):
    p = make_gguf(tmp_path / "lie.gguf", "x", n_kv_claimed=10**9)
    assert ac.main([str(p)]) == 1


def test_truncated_header_is_refused(tmp_path):
    p = make_gguf(tmp_path / "t.gguf", None, n_kv_claimed=5)  # claims 5 pairs, holds 1, no template
    assert ac.main([str(p)]) == 1


def make_gguf_with_tensor(path, extra=b""):
    """One F32 tensor of 4 elements (16 bytes), data aligned to 32, then optional appended bytes."""
    kv = _s("general.name") + struct.pack("<I", 8) + _s("tiny")
    ti = _s("w") + struct.pack("<I", 1) + struct.pack("<Q", 4) + struct.pack("<I", 0) + struct.pack("<Q", 0)
    head = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 1) + struct.pack("<Q", 1) + kv + ti
    pad = b"\x00" * (-len(head) % 32)
    path.write_bytes(head + pad + b"\x00" * 16 + extra)
    return path


def test_clean_file_with_tensor_passes(tmp_path):
    assert ac.main([str(make_gguf_with_tensor(tmp_path / "c.gguf"))]) == 0


def test_bytes_after_last_tensor_are_flagged(tmp_path):
    p = make_gguf_with_tensor(tmp_path / "x.gguf", extra=b"MZ" + b"\x90" * 500)
    assert ac.main([str(p)]) == 1


def test_small_padding_after_last_tensor_is_allowed(tmp_path):
    assert ac.main([str(make_gguf_with_tensor(tmp_path / "p.gguf", extra=b"\x00" * 8))]) == 0


def test_plain_jinja_set_is_not_flagged(tmp_path):
    # DeepSeek-R1-Distill's real template uses {% set ns = namespace(...) %}; the old scan flagged it.
    p = make_gguf(tmp_path / "set.gguf", "{% set ns = namespace(is_first=false) %}{{ ns.is_first }}")
    assert ac.main([str(p), "--sha256", hashlib.sha256(p.read_bytes()).hexdigest()]) == 0
