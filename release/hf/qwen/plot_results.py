"""Figure for the Qwen head result (task 1.7 of docs/hf_release_plan.md): accuracy with 95% cluster intervals.

    .venv/bin/python release/hf/qwen/plot_results.py [--results P] [--bge-results P] [--out PNG]

Left panel: the 200 test messages (40 scenarios). Right panel: grouped 5-fold cross-validation, all 1,200
messages pooled (240 scenarios). Every count and interval is read from release/hf/qwen/results.json and
release/hf/bge/results.json, so the figure cannot carry a typed number. Run it after fit_head.py and
baselines.py. One axis per panel, marks thin, every row labelled with its count (the orange and aqua of the
palette fall under 3:1 contrast on white, so the label carries the identity), marker shape as a second code.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results.json"
BGE_RESULTS = HERE.parent / "bge" / "results.json"
OUT = HERE / "results_intervals.png"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
GROUPS = {  # group -> (colour, marker, legend text)
    "packaged": (BLUE, "o", "this model as packaged (last-token head)"),
    "comparison": (ORANGE, "D", "Qwen3.5-0.8B-Base comparison rows (not packaged)"),
    "other": (AQUA, "s", "other models on the same messages"),
}


def _row(label, group, k, n, interval, note=""):
    return {"label": label, "group": group, "k": k, "n": n, "accuracy": k / n,
            "low": interval[0], "high": interval[1], "note": note}


def rows_for_panels(qwen: dict, bge: dict) -> dict:
    """{'test': [...], 'cv': [...]}, each row sorted by accuracy, high to low. Numbers come from the two files."""
    kev = next(r for r in qwen["baselines"] if r["id"] == "kev_0.8b_test")
    t, comp, cv = qwen["test"], qwen["comparison_rows"], qwen["cv"]["pooled"]
    test = [
        _row("bge-small head", "other", bge["test"]["k"], bge["test"]["n"], bge["test"]["cluster_ci"]),
        _row("Qwen3.5 mean-pooled", "comparison", comp["mean_pooled"]["test"]["k"], 200,
             comp["mean_pooled"]["test"]["cluster_ci"]),
        _row("Kev-0.8B (tuned)", "other", kev["k"], kev["n"], kev["cluster_95"]),
        _row("Qwen3.5 last-token head", "packaged", t["k"], t["n"], t["cluster_ci"]),
        _row("Qwen3.5 last-token, centred + intercept", "comparison", comp["last_centred_intercept"]["test"]["k"], 200,
             comp["last_centred_intercept"]["test"]["cluster_ci"]),
    ]
    cv_rows = [
        _row("bge-small head", "other", bge["cv"]["pooled"]["k"], bge["cv"]["pooled"]["n"], bge["cv"]["pooled"]["cluster_ci"]),
        _row("Qwen3.5 mean-pooled (post hoc)", "comparison", comp["mean_pooled"]["cv"]["pooled"]["k"], 1200,
             comp["mean_pooled"]["cv"]["pooled"]["cluster_ci"]),
        _row("Qwen3.5 last-token, centred + intercept (post hoc)", "comparison",
             comp["last_centred_intercept"]["cv"]["pooled"]["k"], 1200,
             comp["last_centred_intercept"]["cv"]["pooled"]["cluster_ci"]),
        _row("Qwen3.5 last-token head", "packaged", cv["k"], cv["n"], cv["cluster_ci"]),
    ]
    key = lambda r: -r["accuracy"]
    return {"test": sorted(test, key=key), "cv": sorted(cv_rows, key=key)}


def draw(panels: dict, prediction: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.family": "sans-serif", "figure.dpi": 100, "savefig.dpi": 300,
                         "text.color": INK, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True, gridspec_kw={"width_ratios": [5, 4]})
    titles = {"test": "200 test messages, 40 scenarios", "cv": "5-fold cross-validation, 1,200 messages, 240 scenarios"}
    for ax, key in zip(axes, ("test", "cv")):
        rows = panels[key]
        ys = list(range(len(rows) - 1, -1, -1))
        for y, r in zip(ys, rows):
            colour, marker, _ = GROUPS[r["group"]]
            ax.hlines(y, r["low"], r["high"], color=colour, linewidth=2)
            ax.plot(r["accuracy"], y, marker, color=colour, markersize=8, markeredgecolor="white", markeredgewidth=1.5)
            ax.text(r["high"] + 0.004, y, f"{r['k']}/{r['n']}", va="center", ha="left", fontsize=9, color=INK)
        ax.set_yticks(ys)
        ax.set_yticklabels([r["label"] for r in rows], fontsize=9)
        ax.set_ylim(-1.5, len(rows) - 0.4)
        ax.set_xlim(0.82, 1.025)
        ax.set_xticks([0.85, 0.90, 0.95, 1.00])
        ax.tick_params(axis="x", labelsize=9)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("accuracy, 95% cluster interval", fontsize=9)
        ax.set_title(titles[key], fontsize=10, loc="left", color=INK, pad=10)
    lo, hi, pt = (prediction[k] / prediction["n"] for k in ("low", "high", "point"))
    axes[0].axvspan(lo, hi, color="#000000", alpha=0.05, linewidth=0)
    axes[0].text(lo + 0.002, -1.35, f"shaded: range predicted for the last-token head\nbefore the run, {prediction['low']} to {prediction['high']} of 200",
                 fontsize=7.5, color=INK_2, va="bottom")
    handles = [Line2D([0], [0], color=c, marker=m, linewidth=2, markersize=7, label=text)
               for c, m, text in GROUPS.values()]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Meridian routing accuracy of frozen Qwen3.5-0.8B-Base heads and other models", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    fig.text(0.01, 0.065, "Intervals resample whole scenarios. Overlapping intervals do not separate two models. "
             "The cross-validation of the two comparison rows was run after the primary test count was read.",
             fontsize=8, color=INK_2, ha="left")
    fig.tight_layout(rect=(0, 0.1, 1, 0.94))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--bge-results", type=Path, default=BGE_RESULTS)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    try:
        qwen = json.loads(Path(a.results).read_text())
        bge = json.loads(Path(a.bge_results).read_text())
        if "baselines" not in qwen:
            raise ValueError(f"{a.results} has no `baselines`: run release/hf/baselines.py on it first")
        panels = rows_for_panels(qwen, bge)
        draw(panels, qwen["prediction"], a.out)
    except (FileNotFoundError, ValueError, KeyError, json.JSONDecodeError) as e:
        print(f"plot_results: {e!r}" if isinstance(e, KeyError) else f"plot_results: {e}", file=sys.stderr)
        return 1
    print(f"wrote {a.out} ({sum(len(v) for v in panels.values())} rows)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
