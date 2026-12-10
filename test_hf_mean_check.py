"""Task 1.2 of docs/hf_meanpool_plan.md: the check that runs mean_pooled_example.py on the 200 test messages.

Fails at import until release/hf/qwen/mean_pooled_check.py exists. The check starts the example as a child process
(`python -u mean_pooled_example.py <folder> <message>...`), reads one `route | message` line per message, recomputes
the routes from the head file and qwen_features.npz alone, and writes a record. Here the example is a stub that
looks the message up in the stored features, so the harness runs on this Mac without the Qwen weights; the real
model runs on Hetzner. Groups: (1) the inputs and the recomputation; (2) a run with a stub that agrees; (3) the
failures: a flipped route, missing lines, a crash, a bad head file, a changed file in the folder.
"""
import hashlib
import json
import re
import shutil
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
QWEN = HERE / "release" / "hf" / "qwen"
SOURCES = HERE / "release" / "hf" / "sources"
sys.path.insert(0, str(QWEN))

import mean_pooled_check as mpc  # noqa: E402

HEAD = QWEN / "head_mean_pooled.safetensors"
RESULTS = QWEN / "results.json"
EXAMPLE = QWEN / "mean_pooled_example.py"
ROWS = SOURCES / "meridian_triage.jsonl"
FEATURES = SOURCES / "qwen_features.npz"

STUB = textwrap.dedent('''
    import json, sys, time
    import numpy as np
    from safetensors import safe_open
    mode = {mode!r}
    folder, texts = sys.argv[1], sys.argv[2:]
    rows = [json.loads(l) for l in open({rows!r})]
    with np.load({features!r}) as z:
        index = {{i: k for k, i in enumerate(z["ids"])}}
        mean = z["mean"].astype("float64")
    by_text = {{r["text"]: r["id"] for r in rows}}
    with safe_open(folder + "/head_mean_pooled.safetensors", framework="numpy") as f:
        weight, routes = f.get_tensor("weight"), f.metadata()["routes"].split(",")
    if mode == "crash":
        print("Traceback: the stand-in backbone failed to load", file=sys.stderr)
        sys.exit(3)
    for n, text in enumerate(texts):
        if mode == "short" and n == 2:
            break
        if mode == "slow":
            time.sleep(0.05)
        route = routes[int((mean[index[by_text[text]]] @ weight.T).argmax())]
        if mode == "flip" and n == 3:
            route = routes[(routes.index(route) + 1) % len(routes)]
        print(route, "|", text, flush=True)
''')


def make_stub(tmp_path, mode="good"):
    path = tmp_path / f"stub_{mode}.py"
    path.write_text(STUB.format(mode=mode, rows=str(ROWS), features=str(FEATURES)))
    return path


@pytest.fixture
def folder(tmp_path):
    f = tmp_path / "model-qwen"
    f.mkdir()
    shutil.copy(HEAD, f / HEAD.name)
    return f


def run(tmp_path, folder, mode="good", *extra, capsys=None):
    out = tmp_path / "check.json"
    code = mpc.main(["--folder", str(folder), "--example", str(make_stub(tmp_path, mode)), "--out", str(out), *extra])
    return code, out


def record(out):
    return json.loads(Path(out).read_text())


# ------------------------------------------------------------------------------------------ (1) inputs

def test_test_messages_are_the_stored_200_in_order_without_newlines():
    ids, texts, labels = mpc.load_test_messages(ROWS)
    stored = json.loads(RESULTS.read_text())["mean_pooled_head"]
    assert ids == stored["test_ids"] and len(texts) == len(labels) == 200
    assert all("\n" not in t and t for t in texts)


def test_routes_recomputed_from_the_head_file_and_the_features_alone_equal_the_stored_ones():
    ids, _, labels = mpc.load_test_messages(ROWS)
    stored = json.loads(RESULTS.read_text())["mean_pooled_head"]
    expected = mpc.expected_routes(HEAD, FEATURES, ids)
    assert expected == stored["test_pred"]
    assert sum(e == y for e, y in zip(expected, labels)) == stored["test"]["k"] == 192


def test_expected_routes_refuses_ids_the_feature_file_does_not_hold():
    with pytest.raises(ValueError, match="not-an-id"):
        mpc.expected_routes(HEAD, FEATURES, ["bag-s08-1", "not-an-id"])


def test_parse_line_splits_the_route_from_the_message_at_the_first_separator():
    assert mpc.parse_line("refund_claim | money back | please") == ("refund_claim", "money back | please")
    with pytest.raises(ValueError, match=re.escape("no ' | '")):
        mpc.parse_line("refund_claim")


def test_summarise_counts_right_and_the_two_kinds_of_difference():
    s = mpc.summarise(ids=["a", "b", "c"], got=["x", "y", "z"], expected=["x", "y", "q"], stored=["x", "w", "q"],
                      labels=["x", "y", "z"])
    assert (s["right"], s["differing_from_recomputed"], s["differing_from_stored"]) == (3, 1, 2)
    assert s["differing_ids"] == ["c"]


# ------------------------------------------------------------------------------------------ (2) a good run

def test_a_stub_that_agrees_gives_192_of_200_and_exit_0(tmp_path, folder, capsys):
    code, out = run(tmp_path, folder)
    r = record(out)
    assert code == 0 and r["ok"] and not r["problems"]
    assert (r["right"], r["n"], r["expected_right"]) == (192, 200, 192)
    assert r["differing_from_recomputed"] == 0 and r["differing_from_stored"] == 0
    assert r["head"]["sha256"] == hashlib.sha256(HEAD.read_bytes()).hexdigest()
    assert r["peak_rss_mb"] > 0 and r["seconds_per_message"] >= 0 and r["probe"] is False
    assert len(r["messages"]) == 200 and r["messages"][0]["id"] == "bag-s08-1"


def test_progress_prints_one_flushed_line_per_20_messages_with_the_running_count(tmp_path, folder, capsys):
    run(tmp_path, folder)
    lines = [l for l in capsys.readouterr().out.splitlines() if "/200 messages" in l]
    assert [l.split()[1] for l in lines] == [f"{k}/200" for k in range(20, 201, 20)]
    assert "right so far" in lines[-1] and "192 of 200" in lines[-1]


def test_a_probe_of_5_checks_5_and_does_not_claim_the_acceptance_count(tmp_path, folder):
    code, out = run(tmp_path, folder, "good", "--limit", "5")
    r = record(out)
    assert code == 0 and r["probe"] is True and r["n"] == 5 and len(r["messages"]) == 5
    assert r["differing_from_recomputed"] == 0 and r["expected_right"] is None


def scripted_clock(values):
    """A stand-in for time.perf_counter that returns `values` in order and raises StopIteration when the check asks
    for one more, so a change in the number of clock calls fails loudly."""
    it = iter(values)
    return lambda: next(it)


def test_gaps_are_the_differences_between_the_times_the_lines_were_read_and_a_late_read_moves_time_to_the_next_gap(
        tmp_path, folder, monkeypatch):
    """A gap is the time between two reads, not between two prints. The parent can be descheduled between the print
    and the read, so a read 30 ms late makes its gap 30 ms longer and the next gap 30 ms shorter. A per-gap bound
    such as 0.04 <= gap < 0.5 on a 50 ms stub therefore fails on a busy machine (it failed in the full run of
    wiggum, 10 December 2026, with a mean of 0.058 s). The sum of the gaps is exact."""
    # clock calls in order: t0 of main, t0 of run_example, one per output line (6), the stop check, the end of main
    times = [0.0, 0.0, 1.00, 1.05, 1.13, 1.15, 1.20, 1.25, 1.30, 1.30]
    monkeypatch.setattr(mpc, "_clock", scripted_clock(times))
    code, out = run(tmp_path, folder, "good", "--limit", "6")
    r = record(out)
    gaps = [m["seconds"] for m in r["messages"]]
    assert code == 0
    assert gaps == [None, 0.05, 0.08, 0.02, 0.05, 0.05]
    assert r["seconds_to_first_line"] == 1.0 and r["total_seconds"] == 1.3
    assert r["seconds_per_message"] == 0.05 and r["seconds_per_message_median"] == 0.05
    assert sum(gaps[1:]) == pytest.approx(1.25 - 1.00)
    assert min(gaps[1:]) < 0.04      # the late read gives a gap that the old per-gap bound rejected


def test_the_first_line_and_the_total_are_measured_from_the_real_output_times(tmp_path, folder):
    """The stub sleeps 50 ms before each of 6 lines, one after the other. A read can come late and never early, so
    these are lower bounds that no scheduling delay breaks. There is no upper bound and no per-gap lower bound."""
    code, out = run(tmp_path, folder, "slow", "--limit", "6")
    r = record(out)
    assert code == 0
    assert r["seconds_to_first_line"] >= 0.049 and r["total_seconds"] >= 0.29
    assert r["messages"][0]["seconds"] is None
    gaps = [m["seconds"] for m in r["messages"][1:]]
    assert len(gaps) == 5 and all(g >= 0 for g in gaps) and sum(gaps) <= r["total_seconds"]
    assert r["seconds_per_message"] == pytest.approx(sum(gaps) / 5, abs=1e-3)


def test_the_record_holds_no_path_of_the_machine(tmp_path, folder):
    _, out = run(tmp_path, folder)
    assert str(tmp_path) not in Path(out).read_text()


# ------------------------------------------------------------------------------------------ (3) failures

def test_a_flipped_route_fails_and_names_the_message(tmp_path, folder, capsys):
    code, out = run(tmp_path, folder, "flip")
    r = record(out)
    assert code == 1 and not r["ok"]
    assert r["differing_from_recomputed"] == 1 and r["differing_ids"] == ["bag-s08-4"]
    assert "bag-s08-4" in capsys.readouterr().err


def test_missing_output_lines_fail_with_the_count(tmp_path, folder, capsys):
    code, out = run(tmp_path, folder, "short")
    r = record(out)
    assert code == 1 and not r["ok"] and any("2 of 200" in p for p in r["problems"])


def test_a_crashing_example_fails_and_shows_its_error(tmp_path, folder, capsys):
    code, out = run(tmp_path, folder, "crash")
    r = record(out)
    assert code == 1 and not r["ok"]
    assert any("exit code 3" in p and "failed to load" in p for p in r["problems"])


def test_a_folder_without_the_head_file_is_a_usage_error(tmp_path, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    code, out = run(tmp_path, empty)
    assert code == 2 and not out.exists()
    assert "head_mean_pooled.safetensors" in capsys.readouterr().err


def test_a_head_file_other_than_the_stored_one_is_a_usage_error(tmp_path, folder, capsys):
    data = bytearray((folder / HEAD.name).read_bytes())
    data[-1] ^= 1
    (folder / HEAD.name).write_bytes(bytes(data))
    code, out = run(tmp_path, folder)
    assert code == 2 and "sha256" in capsys.readouterr().err


def test_a_missing_example_is_a_usage_error(tmp_path, folder, capsys):
    code = mpc.main(["--folder", str(folder), "--example", str(tmp_path / "nope.py"), "--out", str(tmp_path / "o.json")])
    assert code == 2 and "nope.py" in capsys.readouterr().err


def test_limit_must_be_a_positive_number_of_at_most_200(tmp_path, folder, capsys):
    for bad in ("0", "-3", "201"):
        assert run(tmp_path, folder, "good", "--limit", bad)[0] == 2


def test_the_file_list_catches_a_changed_file_in_the_folder(tmp_path, folder):
    (folder / "config.json").write_text("{}")
    good = [{"path": "config.json", "bytes": 2, "sha256": hashlib.sha256(b"{}").hexdigest()}]
    listing = tmp_path / "list.json"
    listing.write_text(json.dumps(good))
    assert run(tmp_path, folder, "good", "--list", str(listing))[0] == 0
    (folder / "config.json").write_text("{ }")
    code, out = run(tmp_path, folder, "good", "--list", str(listing))
    assert code == 1 and any("config.json" in p for p in record(out)["problems"])


def test_the_file_list_catches_a_missing_file(tmp_path, folder):
    listing = tmp_path / "list.json"
    listing.write_text(json.dumps([{"path": "model.safetensors", "bytes": 5, "sha256": "0" * 64}]))
    code, out = run(tmp_path, folder, "good", "--list", str(listing))
    assert code == 1 and any("model.safetensors" in p and "missing" in p for p in record(out)["problems"])


# ------------------------------------------------------------------------------------------ (4) the committed records

CHECK = QWEN / "mean_pooled_check.json"
PROBE = QWEN / "mean_pooled_check_probe.json"
FETCH = QWEN / "mean_pooled_check_fetch.json"
DISK = QWEN / "mean_pooled_check_disk.log"
TASK_3_3_FETCH = HERE / "release" / "hf" / "roundtrip_model-qwen_fetch.json"


def _stored():
    return json.loads(RESULTS.read_text())["mean_pooled_head"]


def test_the_committed_check_ran_the_real_model_and_got_192_of_200_with_nothing_differing():
    r = json.loads(CHECK.read_text())
    assert r["ok"] and not r["problems"] and r["probe"] is False and r["offline"] is True
    assert (r["right"], r["n"], r["expected_right"]) == (192, 200, 192)
    assert r["differing_from_recomputed"] == 0 and r["differing_from_stored"] == 0 and r["differing_ids"] == []
    assert "Xeon" in r["machine"] and r["versions"]["transformers"].startswith("5.") and r["versions"]["torch"]


def test_the_committed_check_names_the_stored_head_and_the_example_in_the_repo():
    r = json.loads(CHECK.read_text())
    assert r["head"]["sha256"] == _stored()["sha256"] == hashlib.sha256(HEAD.read_bytes()).hexdigest()
    assert r["head"]["bytes"] == HEAD.stat().st_size
    assert r["example"] == {"file": "mean_pooled_example.py", "sha256": hashlib.sha256(EXAMPLE.read_bytes()).hexdigest()}


def test_the_committed_check_holds_every_message_with_the_stored_route():
    r, stored = json.loads(CHECK.read_text()), _stored()
    assert [m["id"] for m in r["messages"]] == stored["test_ids"]
    assert [m["route"] for m in r["messages"]] == stored["test_pred"] == [m["recomputed"] for m in r["messages"]]
    assert sum(m["right"] for m in r["messages"]) == 192
    assert r["messages"][0]["seconds"] is None and all(m["seconds"] > 0.2 for m in r["messages"][1:])


def test_the_committed_check_records_time_and_memory_and_the_11_files_of_the_hub_copy():
    r = json.loads(CHECK.read_text())
    assert 0.3 < r["seconds_per_message"] < 2 and r["seconds_to_first_line"] > r["seconds_per_message"]
    assert 1000 < r["peak_rss_mb"] < 8000 and r["total_seconds"] > 100
    assert r["files"] == {"listed": 11, "matched": 11, "list": "files.json"}


def test_the_committed_probe_checked_5_messages_and_claims_no_acceptance_count():
    r = json.loads(PROBE.read_text())
    assert r["ok"] and r["probe"] is True and r["n"] == 5 and r["right"] == 5 and r["expected_right"] is None
    assert r["differing_from_recomputed"] == 0 and r["seconds_per_message"] > 0.2


def test_the_hub_copy_that_was_checked_is_the_head_commit_of_the_task_3_3_round_trip_and_still_private():
    r, before = json.loads(FETCH.read_text()), json.loads(TASK_3_3_FETCH.read_text())
    assert r["ok"] and r["private"] is True and r["files_matched"] == r["files_listed"] == 11
    assert r["head"] == before["head"] == "1b154c226234295fd1d31870dab7d8ec15961043"
    assert {f["path"]: f["sha256"] for f in r["files"]} == {f["path"]: f["sha256"] for f in before["files"]}


def test_the_disk_log_shows_hetzner_free_space_unchanged_to_within_a_megabyte():
    free = [int(m) for m in re.findall(r"^/dev/\S+\s+\d+\s+\d+\s+(\d+)\s+\d+%", DISK.read_text(), re.M)]
    assert len(free) == 2 and free[0] > 5_000_000 and abs(free[0] - free[1]) < 1000   # KB: over 5 GB, within 1 MB


def test_no_committed_record_of_the_check_holds_a_path_of_a_machine_or_a_token():
    for p in (CHECK, PROBE, FETCH):
        text = p.read_text()
        assert "/Users/" not in text and "/root/" not in text and "/tmp/" not in text
        assert not re.search(r"hf_[A-Za-z0-9]{20,}", text)   # the shape of a Hub token
