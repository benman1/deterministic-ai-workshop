"""Figure for the claim-splitting run: python make_figure.py -> claim_splitting.png"""
import json, math
import numpy as np
import matplotlib.pyplot as plt

A = {a["id"]: a for a in json.load(open("answers.json"))}
R = {r["id"]: r for r in map(json.loads, open("scores.jsonl"))}
ids = list(R)
M = ["whole", "rule", "llm", "gold"]
LAB = dict(whole="whole answer", rule="sentence split", llm="Qwen3-1.7B list", gold="true claims")
COL = dict(whole="#8a8a8a", rule="#2a7ab0", llm="#c8641e", gold="#3b8f4f")
sc = lambda i, m: min(R[i][m])


def auroc(sub, m):
    b = np.array([sc(i, m) for i in sub if A[i]["kind"] == "bad"]); c = np.array([sc(i, m) for i in sub if A[i]["kind"] == "clean"])
    return float(((b[:, None] < c[None, :]).sum() + 0.5 * (b[:, None] == c[None, :]).sum()) / (len(b) * len(c)))


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return (c - h) / d, (c + h) / d


fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for k, m in enumerate(M):
    ax[0].plot([1, 2, 3, 4], [auroc([i for i in ids if A[i]["round"] == r], m) for r in (1, 2, 3, 4)], marker="o", color=COL[m], label=LAB[m], lw=2 if m != "gold" else 1.2, ls="-" if m != "gold" else "--")
ax[0].set_xticks([1, 2, 3, 4]); ax[0].set_xlabel("round (78 answers; no claim reused inside a round)", fontsize=8); ax[0].set_ylabel("AUROC (flags a bad answer)", fontsize=9)
ax[0].set_title("Splitting matches or beats the whole\nanswer in every round", fontsize=10); ax[0].legend(frameon=False, fontsize=8); ax[0].set_ylim(0.8, 1.0)
bad = [i for i in ids if A[i]["kind"] == "bad"]
for k, m in enumerate(M):
    cs = sorted(sc(i, m) for i in ids if A[i]["kind"] == "clean"); thr = cs[int(0.10 * len(cs))]
    c = sum(sc(i, m) < thr for i in bad); lo, hi = wilson(c, len(bad)); p = c / len(bad)
    ax[1].bar(k, p, color=COL[m]); ax[1].errorbar(k, p, yerr=[[p - lo], [hi - p]], color="black", capsize=3)
    ax[1].text(k, 0.02, f"{c}/{len(bad)}", ha="center", color="white", fontsize=8)
ax[1].set_xticks(range(4)); ax[1].set_xticklabels([LAB[m] for m in M], fontsize=8); ax[1].set_ylim(0, 1); ax[1].set_ylabel("share of bad answers caught")
ax[1].set_title("Bad answers caught at 10% false alarms\n(156 bad answers; Wilson 95% interval)", fontsize=10)
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("claim_splitting.png", dpi=140)
print("saved")
