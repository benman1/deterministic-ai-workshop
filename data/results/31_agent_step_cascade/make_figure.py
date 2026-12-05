"""Figure for probe 31: task success against large-model calls per 1,000 tasks, main run and fresh test split. Reads analysis.out and confirm/analysis.out."""
import re
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
def read(p):
    rows = []
    for l in open(p):
        m = re.match(r"([1-6]) (.*?)\s{2,}(\d\.\d{3})\s+(\d\.\d{3}) to (\d\.\d{3})\s+(\d+)\s", l)
        if m: rows.append((m.group(1), m.group(2), float(m.group(3)), float(m.group(4)), float(m.group(5)), int(m.group(6))))
    return rows
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
short = {"1": "LLM only", "2": "small only", "3": "cascade: confidence", "4": "cascade: confidence + entailment", "6": "post hoc: arm 4 +\nall reference decisions"}
for ax, (path, title) in zip(axes, (("analysis.out", "Main run (600 test scenarios)"), ("confirm/analysis.out", "Fresh test split (600 new scenarios)"))):
    for k, name, s, lo, hi, c in read(path):
        ax.errorbar(c, s, yerr=[[s - lo], [hi - s]], fmt="o", capsize=3, color="#c0392b" if k == "6" else "#3b6ea5")
        ax.annotate(short[k], (c, s), textcoords="offset points", xytext=((-48, -22) if k == "1" else (6, -12 if k == "4" else 6)), fontsize=7)
    ax.set_title(title, fontsize=10); ax.set_xlabel("large-model calls per 1,000 tasks"); ax.set_xlim(-100, 3300); ax.grid(alpha=.3)
axes[0].set_ylabel("task success (Wilson 95%)")
plt.tight_layout(); plt.savefig("agent_step_cascade.png", dpi=150)
