"""Cost per million decisions, local cascade against hosted API, from our measured speeds and rates plus stated assumptions.

The measured speeds and rates come from data/results/05_langgraph_cascade.json (tokens per 1,000 decisions, local slow-tier
latency, escalation count) and 06_quantization_and_release.json (escalation rate of the fp32 build,
encoder latency). Prices are vendor list prices read on 12 November 2026 (see PRICES). The hardware and power
inputs are ASSUMPTIONS, not measurements: change them in ASSUMPTIONS and rerun.

The local slow tier measured here is Qwen3-1.7B in PyTorch fp32 on a shared Intel laptop (load average 36),
not a quantized llama.cpp build. The first row of the result is therefore the cost of what we measured, and
`required_slow_seconds` says how fast a quantized tier would have to be to break even.
Run: python cost_sheet.py   (prints each row, writes data/results/27_cost_per_million.json)
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).parent
M = 1_000_000

# USD per million tokens, vendor pages read 12 Nov 2026 (research/private-llm-use-cases.md in the book directory).
PRICES = {
    "gpt-5-nano": {"in": 0.05, "out": 0.40},
    "claude-haiku-5.5": {"in": 0.10, "out": 0.50},
}
# Assumptions, not measurements.
ASSUMPTIONS = {"hardware_usd": 1000.0, "years": 3.0, "watts": 30.0, "usd_per_kwh": 0.30, "hours_per_month": 720.0}


def hosted_per_million(tokens_in_per_1000: float, tokens_out_per_1000: float, price: dict) -> float:
    """Dollars per million decisions when every one of those tokens is billed."""
    return (tokens_in_per_1000 * 1000 * price["in"] + tokens_out_per_1000 * 1000 * price["out"]) / 1e6


def local_hours_per_million(encoder_s: float, escalation: float, slow_s: float) -> float:
    """Single-stream CPU hours: every message hits the encoder, a share also hits the slow tier."""
    return M * (encoder_s + escalation * slow_s) / 3600.0


def local_dollars_per_hour(a: dict = ASSUMPTIONS) -> float:
    return a["hardware_usd"] / (a["years"] * 8760.0) + a["watts"] / 1000.0 * a["usd_per_kwh"]


def local_per_million(encoder_s: float, escalation: float, slow_s: float, a: dict = ASSUMPTIONS) -> dict:
    h = local_hours_per_million(encoder_s, escalation, slow_s)
    return {"cpu_hours": h, "usd": h * local_dollars_per_hour(a), "capacity_per_month": a["hours_per_month"] / h * M}


def required_slow_seconds(encoder_s: float, escalation: float, hosted_usd: float, a: dict = ASSUMPTIONS) -> float:
    """Slow-tier seconds per escalated message at which local cost equals the hosted cost per million."""
    hours = hosted_usd / local_dollars_per_hour(a)
    return (hours * 3600.0 / M - encoder_s) / escalation


def measured() -> dict:
    r5 = json.loads((HERE / "data/results/05_langgraph_cascade.json").read_text())
    r6 = json.loads((HERE / "data/results/06_quantization_and_release.json").read_text())
    return {
        "tokens_in_per_1000": r5["tokens_in_per_1000"]["cascade"],
        "tokens_out_per_1000": r5["tokens_out_per_1000"]["cascade"],
        "llm_only_in_per_1000": r5["tokens_in_per_1000"]["llm_only"],
        "llm_only_out_per_1000": r5["tokens_out_per_1000"]["llm_only"],
        "escalation": r6["candidates"]["fp32 build"]["escalated"],
        "slow_s": r5["local_slow_tier"]["median_ms"] / 1000.0,
        "encoder_s": r6["latency_fp32"]["median_ms"] / 1000.0 if isinstance(r6["latency_fp32"], dict) and "median_ms" in r6["latency_fp32"] else 0.031,
    }


def rows(m: dict) -> list[dict]:
    nano = PRICES["gpt-5-nano"]
    base_h = hosted_per_million(m["tokens_in_per_1000"], m["tokens_out_per_1000"], nano)
    out = []

    def row(name, esc, slow, hosted):
        loc = local_per_million(m["encoder_s"], esc, slow)
        fixed_month = local_dollars_per_hour() * ASSUMPTIONS["hours_per_month"]
        be = fixed_month / (hosted / M)
        out.append({"case": name, "local_usd": loc["usd"], "local_cpu_hours": loc["cpu_hours"], "hosted_usd": hosted,
                    "capacity_per_month": loc["capacity_per_month"], "break_even_per_month": be,
                    "break_even_within_capacity": be <= loc["capacity_per_month"]})

    row("Baseline: our measured speeds and rates", m["escalation"], m["slow_s"], base_h)
    row("Slow tier twice as fast", m["escalation"], m["slow_s"] / 2, base_h)
    row("Encoder settles 70%, not 91.5%", 0.30, m["slow_s"], hosted_per_million(m["tokens_in_per_1000"] * 0.30 / m["escalation"], m["tokens_out_per_1000"] * 0.30 / m["escalation"], nano))
    row("Hosted price halves", m["escalation"], m["slow_s"], base_h / 2)
    return out


if __name__ == "__main__":
    m = measured()
    res = {"inputs": m, "assumptions": ASSUMPTIONS, "prices": PRICES, "rows": rows(m)}
    nano = hosted_per_million(m["tokens_in_per_1000"], m["tokens_out_per_1000"], PRICES["gpt-5-nano"])
    res["hosted_usd_per_million"] = {k: hosted_per_million(m["tokens_in_per_1000"], m["tokens_out_per_1000"], v) for k, v in PRICES.items()}
    res["hosted_llm_only_usd_per_million"] = {k: hosted_per_million(m["llm_only_in_per_1000"], m["llm_only_out_per_1000"], v) for k, v in PRICES.items()}
    res["required_slow_seconds_vs_nano"] = required_slow_seconds(m["encoder_s"], m["escalation"], nano)
    for r in res["rows"]:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    print("hosted per million", res["hosted_usd_per_million"], "llm-only", res["hosted_llm_only_usd_per_million"])
    print("slow-tier seconds needed to match gpt-5-nano:", round(res["required_slow_seconds_vs_nano"], 3))
    (HERE / "data/results/27_cost_per_million.json").write_text(json.dumps(res, indent=2))
