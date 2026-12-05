"""Figure for probe 30: recall of code-blind consequential errors per trigger (Wilson 95% bars), with each trigger's escalation rate as a marker.
Reads the table in analysis_limit2500.out."""
import re
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
rows = []
for l in open("analysis_limit2500.out"):
    m = re.match(r"(\S.*?)\s{2,}(\d\.\d{3}) \|\s+\d\.\d{3} \(.*?\) \|\s+(\d\.\d{3}) \((-?\d\.\d{3}) to (\d\.\d{3})\)", l.rstrip())
    if m and not l.startswith("  "): rows.append((m.group(1), float(m.group(2)), float(m.group(3)), max(float(m.group(4)), 0), float(m.group(5))))
rows = rows[::-1]
fig, ax = plt.subplots(figsize=(9, 4.2))
for i, (n, rate, rec, lo, hi) in enumerate(rows):
    ax.barh(i, rec, color="#3b6ea5"); ax.hlines(i, lo, hi, color="black", lw=1.5, linestyle="-"); ax.plot(rate, i, marker="D", color="#c0392b", ms=7, ls="none", label="share of all scenarios escalated" if i == 0 else None)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0].replace(" (feed contradiction, amount over 2500)", "\n(feed contradiction, amount over 2,500)") for r in rows], fontsize=8)
ax.set_xlim(0, 1); ax.set_xlabel("share of the 111 code-blind consequential errors escalated (black line: Wilson 95%)", fontsize=9); ax.legend(loc="lower right", fontsize=8)
ax.set_title("A confidence or entailment trigger finds errors that code rules cannot see", fontsize=10)
plt.tight_layout(); plt.savefig("trigger_audit.png", dpi=150); print(len(rows), "rows")
