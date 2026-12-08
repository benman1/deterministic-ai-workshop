import json, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
d = [r for r in json.load(open("shares.json")) if r["series"] == "main" and r["year"] >= 2017]
yrs = [r["year"] for r in d]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for t, c in [("parsing", "#1b6ca8"), ("ner", "#2a9d8f"), ("sentiment", "#e9a23b"), ("mt", "#9b5de5")]:
    ax[0].plot(yrs, [100 * r[t]["share"] for r in d], marker="o", color=c, label=t)
    ax[1].plot(yrs, [r[t]["count"] for r in d], marker="o", color=c, label=t)
ax[0].set_title("Share of main-track papers (%)"); ax[1].set_title("Number of main-track papers")
for a in ax:
    a.axvline(2018.8, color="gray", ls=":", lw=1); a.axvline(2022.9, color="gray", ls="--", lw=1); a.set_xticks(yrs); a.tick_params(axis="x", rotation=45)
ax[0].legend(frameon=False); fig.text(0.5, -0.02, "Dotted: BERT (Oct 2018). Dashed: ChatGPT (30 Nov 2022). ACL, EMNLP, NAACL, EACL main tracks; title or abstract keyword match; 2026 as in the Anthology on 8 Dec 2026.", ha="center", fontsize=8)
fig.tight_layout(); fig.savefig("topic_shares.png", dpi=150, bbox_inches="tight")
