"""Hand-computed checks for cost_sheet.py. Each expected value is worked out in the comment beside it."""
import json
import math
from pathlib import Path

import cost_sheet as cs


def test_hosted_per_million_by_hand():
    # 8,185 in + 425 out per 1,000 decisions = 8.185M in + 0.425M out per million
    # gpt-5-nano: 8.185 * 0.05 + 0.425 * 0.40 = 0.40925 + 0.17 = 0.57925 dollars
    assert math.isclose(cs.hosted_per_million(8185, 425, cs.PRICES["gpt-5-nano"]), 0.57925, rel_tol=1e-9)


def test_local_hours_by_hand():
    # 1e6 * (0.03 + 0.1 * 10) s = 1,030,000 s = 286.11 h
    assert math.isclose(cs.local_hours_per_million(0.03, 0.1, 10.0), 1_030_000 / 3600, rel_tol=1e-9)


def test_dollars_per_hour_by_hand():
    a = {"hardware_usd": 876.0, "years": 1.0, "watts": 100.0, "usd_per_kwh": 0.5, "hours_per_month": 720.0}
    # 876 / 8760 = 0.10 per hour hardware + 0.1 kW * 0.5 = 0.05 power
    assert math.isclose(cs.local_dollars_per_hour(a), 0.15, rel_tol=1e-9)


def test_required_slow_seconds_round_trips():
    enc, esc, hosted = 0.03, 0.085, 0.58
    s = cs.required_slow_seconds(enc, esc, hosted)
    assert math.isclose(cs.local_per_million(enc, esc, s)["usd"], hosted, rel_tol=1e-9)


def test_baseline_row_reads_the_measured_files():
    m = cs.measured()
    base = cs.rows(m)[0]
    assert m["escalation"] == 0.085 and abs(m["slow_s"] - 11.484) < 0.001
    assert not base["break_even_within_capacity"]          # break-even volume is above what one machine can process
    assert base["local_usd"] > base["hosted_usd"]          # on this hardware and slow-tier speed, hosted is cheaper


def test_results_file_matches_code():
    p = Path(cs.HERE / "data/results/27_cost_per_million.json")
    saved = json.loads(p.read_text())
    assert math.isclose(saved["rows"][0]["local_usd"], cs.rows(cs.measured())[0]["local_usd"], rel_tol=1e-9)
