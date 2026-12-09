"""Figure for the int8 result of model A (task 1.8 of docs/hf_release_plan.md).

    .venv/bin/python release/hf/qwen/plot_quantization.py [--results P] [--out PNG]

Left panel: accuracy on the 200 test messages with 95% cluster intervals, for the float32 head, the float32-trained head
on int8 features and a head refit on int8 features. Right panel: the paired difference from the float32 head in
percentage points with its paired cluster interval, and the two floors of the rule written before the run (-3.0 and
-4.5 points). Every count and interval is read from the `quantization` key of release/hf/qwen/results.json, so the
figure cannot carry a typed number. Run it after score_quantized.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results.json"
OUT = HERE / "results_quantization.png"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


def rows_from_results(results: dict) -> list[dict]:
    """Three rows (float32 head, head unchanged, head refit), each with the accuracy interval and the paired difference."""
    q = results.get("quantization")
    if not q:
        raise ValueError("results.json has no `quantization` key: run score_quantized.py first")
    base = results["test"]
    rows = [{"label": "float32 model, float32 head", "k": base["k"], "n": base["n"], "low": base["cluster_ci"][0],
             "high": base["cluster_ci"][1], "colour": BLUE, "marker": "o", "diff": None}]
    for key, label, colour, marker in (("head_unchanged", "int8 model, head unchanged", ORANGE, "D"),
                                       ("head_refit", "int8 model, head refit", AQUA, "s")):
        v = q["variants"][key]
        d = v["difference_from_fp32"]
        rows.append({"label": label, "k": v["test"]["k"], "n": v["test"]["n"], "low": v["test"]["cluster_ci"][0],
                     "high": v["test"]["cluster_ci"][1], "colour": colour, "marker": marker,
                     "diff": {"points": d["difference_points"], "low": d["cluster_ci_points"][0],
                              "high": d["cluster_ci_points"][1], "passes": v["gate"]["publishable"]}})
    return rows


def verdict_sentence(gate: dict) -> str:
    """One sentence for the footer, from the gate field and nothing typed about the outcome."""
    who = gate["publish_variant"]
    if who is None:
        return "Neither int8 head clears the rule written before the run."
    return f"Under the rule written before the run, the {who.replace('_', ' ')} is the eligible int8 variant."


def draw(rows: list[dict], gate: dict, speed: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "sans-serif", "figure.dpi": 100, "savefig.dpi": 300,
                         "text.color": INK, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK})
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [5, 4]})
    ys = list(range(len(rows) - 1, -1, -1))
    for y, r in zip(ys, rows):
        a.hlines(y, r["low"], r["high"], color=r["colour"], linewidth=2)
        a.plot(r["k"] / r["n"], y, r["marker"], color=r["colour"], markersize=8, markeredgecolor="white", markeredgewidth=1.5)
        a.text(r["high"] + 0.006, y, f"{r['k']}/{r['n']}", va="center", ha="left", fontsize=9, color=INK)
    a.set_yticks(ys)
    a.set_yticklabels([r["label"] for r in rows], fontsize=9)
    a.set_ylim(-0.6, len(rows) - 0.4)
    a.set_xlim(0.70, 1.0)
    a.set_xlabel("accuracy, 95% cluster interval", fontsize=9)
    a.set_title("200 test messages, 40 scenarios", fontsize=10, loc="left", pad=22)

    floors = (gate["rule"]["notebook06_floor_points_inclusive"], gate["rule"]["plan_floor_points_exclusive"])
    for y, r in zip(ys, rows):
        if r["diff"] is None:
            continue
        d = r["diff"]
        b.hlines(y, d["low"], d["high"], color=r["colour"], linewidth=2)
        b.plot(d["points"], y, r["marker"], color=r["colour"], markersize=8, markeredgecolor="white", markeredgewidth=1.5)
        b.text(d["low"] - 0.5, y, f"{d['points']:+.1f}", va="center", ha="right", fontsize=9, color=INK)
    b.axvline(0, color=INK_2, linewidth=0.8)
    for x, text, align in zip(floors, ("notebook 06 floor", "plan floor"), ("left", "right")):
        b.axvline(x, color=INK_2, linewidth=0.8, linestyle=":")
        b.text(x + (0.25 if align == "left" else -0.25), len(rows) - 0.55, f"{x:.1f} {text}", fontsize=7.5, color=INK_2,
               ha=align, va="bottom")
    b.set_yticks([])
    b.set_ylim(-0.6, len(rows) - 0.4)
    b.set_xlim(-19, 3)
    b.set_xticks([-15, -10, -5, 0])
    b.set_xlabel("int8 minus float32, percentage points, paired 95% cluster interval", fontsize=9)
    b.set_title("difference from the float32 head", fontsize=10, loc="left", pad=22)
    for ax in (a, b):
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", labelsize=9)
    fig.suptitle("int8 dynamic quantization of Qwen3.5-0.8B-Base on the Meridian router", x=0.01, ha="left", fontsize=12,
                 fontweight="bold")
    fig.text(0.01, 0.01, f"int8 runs {speed['int8_speed_over_fp32_same_process']:.2f} times faster than float32 in one process "
             f"({speed['int8_features_per_second_same_process']:.2f} against {speed['fp32_features_per_second_same_process']:.2f} "
             f"messages per second, batch of 1, 4 threads). {verdict_sentence(gate)}",
             fontsize=8, color=INK_2, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    try:
        results = json.loads(Path(a.results).read_text())
        rows = rows_from_results(results)
        draw(rows, results["quantization"]["gate"], results["quantization"]["speed"], a.out)
    except (FileNotFoundError, ValueError, KeyError, json.JSONDecodeError) as e:
        print(f"plot_quantization: {e!r}" if isinstance(e, KeyError) else f"plot_quantization: {e}", file=sys.stderr)
        return 1
    print(f"wrote {a.out} ({len(rows)} rows)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
