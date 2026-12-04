"""Append the extended-question section to 15_similarity_vs_relevance.ipynb without re-running the first half.

The new cells read data/results/15_similarity_vs_relevance/scores_extended.jsonl (made by score_extended.py from the questions that build_questions.py
checks) and need nothing from the earlier cells, so a temporary notebook holds only the new cells, is executed, and its cells are appended with outputs.
Run from the repo root with .venv/bin/python build_extended_notebook15.py. Rerunnable: it cuts a previous extension first."""
import copy
from pathlib import Path
import nbformat
from nbclient import NotebookClient

NB = Path("15_similarity_vs_relevance.ipynb")
nb = nbformat.read(NB, as_version=4)
def patch(nb):
    c0 = nb.cells[0]
    if "197 questions" not in c0.source:
        c0.source = c0.source.rstrip() + "\n\n**Update, 4 December 2026.** The last section repeats the ranking and refusal-gate questions on 197 questions. Its gate result differs from this section's: the 26-question margin did not hold up."
    c17 = nb.cells[17]
    if "197 questions" not in c17.source:
        c17.source = c17.source.rstrip() + "\n\nThe next section repeats items 2 and 4 on 115 answerable and 82 unanswerable questions; item 4 stands and is now measured."
cut = next((i for i, c in enumerate(nb.cells) if c.cell_type == "markdown" and c.source.startswith("## More questions")), None)
if cut is not None: nb.cells = nb.cells[:cut]
patch(nb)
MD, CODE = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
new = []

new.append(MD("""## More questions: the same two scores on 197 questions

The first half used 26 questions, so its gate result (a margin of 0.014) could not say how often a threshold fails. This section scores 115 answerable and 82 unanswerable questions with the same pipeline (BM25, bge-small cosine, reciprocal rank fusion, bge-reranker-base on the ten best fused documents) and sets a threshold on one half of the questions before testing it on the other.

**How the questions were made.** One author (an LLM, Claude) read all 31 documents and wrote them in `build_questions.py`, which fails if a check does not hold. Each of the 95 new answerable questions names a phrase that must appear in its gold document; two of them list a second document that also answers it, found when we read the misses. Each unanswerable question names whole words that must appear in no document: 39 *same-topic* questions that ask for a fact the document leaves out (the price of a Vasa Museum ticket, whether the Fjellheisen cable car takes wheelchairs), 20 about places Meridian does not cover (Lisbon, Dubai), and 20 with nothing to do with travel (sourdough, the speed of light). The 20 questions of the first half and its three remaining unanswerable ones join the pool. Ten more questions can only be answered from the agent-only procedures. Within each kind, a fixed seed puts half the questions in a calibration set and half in a test set. The checks guarantee that the phrase or word is present or absent; they do not guarantee that a customer would phrase the question this way, and the questions come from one writer."""))

new.append(CODE("""import json, math
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score
DIR = Path("data/results/15_similarity_vs_relevance")
R = [json.loads(l) for l in open(DIR / "scores_extended.jsonl")]
QX = {q["id"]: q for q in json.load(open("data/rag/meridian/questions_extended.json"))}
for r in R:   # gold labels come from the question file, so a corrected label needs no rescoring
    if r["id"] in QX and "gold_doc_ids" in QX[r["id"]]: r["gold_doc_ids"] = QX[r["id"]]["gold_doc_ids"]
meta = {}
for p in sorted(Path("data/rag/meridian").glob("*/*.md")):
    head = p.read_text().split("---\\n", 2)[1]; m = dict(l.split(": ", 1) for l in head.strip().splitlines() if ": " in l); meta[m["doc_id"]] = m
bad = {d for d, m in meta.items() if m["is_current"] != "true" or m["audience"] != "customer"}
ANS = [r for r in R if r["kind"] in ("eval_answerable", "answerable")]
NEG_KINDS = ["same_topic_unanswerable", "other_place_unanswerable", "generic_unanswerable"]
NEG = [r for r in R if r["kind"] in NEG_KINDS + ["original_unanswerable"]]
AGENT = [r for r in R if r["kind"] == "agent_only"]
wilson = lambda k, n, z=1.96: ((lambda p, d: ((p + z*z/2/n)/d - z*math.sqrt(p*(1-p)/n + z*z/4/n/n)/d, (p + z*z/2/n)/d + z*math.sqrt(p*(1-p)/n + z*z/4/n/n)/d))(k/n, 1 + z*z/n))
print(f"{len(R)} questions scored: {len(ANS)} answerable, {len(NEG)} unanswerable, {len(AGENT)} answerable only from agent-only documents")
for k in NEG_KINDS + ["original_unanswerable"]:
    print(f"   {k:26s} {sum(r['kind'] == k for r in R):3d}   (calibration {sum(r['kind'] == k and r['split'] == 'calibration' for r in R)}, test {sum(r['kind'] == k and r['split'] == 'test' for r in R)})")
print(f"   answerable                  {len(ANS):3d}   (calibration {sum(r['split'] == 'calibration' for r in ANS)}, test {sum(r['split'] == 'test' for r in ANS)})")"""))

new.append(MD("### Which ranker puts a gold document first, on 115 questions"))
new.append(CODE("""ok = {}
print(f"{'ranker':8s}{'top-1 right':>26s}{'superseded or agent-only document first':>42s}{'... anywhere in the top 3':>28s}")
for s in ("bm25", "dense", "fused", "rerank"):
    ok[s] = np.array([r[s][0] in r["gold_doc_ids"] for r in ANS]); k = int(ok[s].sum()); lo, hi = wilson(k, len(ANS))
    b1 = sum(r[s][0] in bad for r in ANS); b3 = sum(bool(set(r[s][:3]) & bad) for r in ANS)
    print(f"{s:8s}{f'{k}/{len(ANS)} = {k/len(ANS):.3f} [{lo:.3f}, {hi:.3f}]':>26s}{b1:>42d}{b3:>28d}")
def mcnemar(a, b):
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum()); return n10, n01, (binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0)
print()
for a, b in (("rerank", "dense"), ("fused", "dense"), ("rerank", "fused")):
    n10, n01, p = mcnemar(ok[a], ok[b]); print(f"{a} against {b}: only {a} right on {n10}, only {b} right on {n01}, exact McNemar p = {p:.3f}")
print("\\nQuestions where the cross-encoder's first document is wrong:")
for r in ANS:
    if not ok["rerank"][ANS.index(r)]: print(f"   {r['question'][:68]:70s} chose {r['rerank'][0]}{'  (SUPERSEDED OR AGENT-ONLY)' if r['rerank'][0] in bad else ''}")"""))

new.append(MD("### Can the best document's score gate \"no answer\"? Separation first"))
new.append(CODE("""def auroc_ci(neg, pos, B=2000, seed=0):
    y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]; a = roc_auc_score(y, np.r_[neg, pos]); rng = np.random.default_rng(seed); bs = []
    for _ in range(B):
        i, j = rng.integers(0, len(neg), len(neg)), rng.integers(0, len(pos), len(pos))
        bs.append(roc_auc_score(np.r_[np.zeros(len(i)), np.ones(len(j))], np.r_[neg[i], pos[j]]))
    return a, float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))
SC = {"cosine similarity": "cos_top", "cross-encoder relevance": "rel_top"}
print(f"{'score':25s}{'unanswerable kind':27s}{'n':>4s}{'median unanswerable':>21s}{'AUROC [95% bootstrap over questions]':>40s}")
for name, key in SC.items():
    pos = np.array([r[key] for r in ANS])
    for label, sel in (("all", NEG), *[(k, [r for r in NEG if r["kind"] == k]) for k in NEG_KINDS]):
        neg = np.array([r[key] for r in sel]); a, lo, hi = auroc_ci(neg, pos)
        print(f"{name:25s}{label:27s}{len(sel):>4d}{np.median(neg):>21.3f}{f'{a:.3f} [{lo:.3f}, {hi:.3f}]':>40s}")
    print(f"{'':25s}{'(answerable median ' + f'{np.median(pos):.3f})':27s}")"""))

new.append(CODE("""import matplotlib.pyplot as plt
rng = np.random.default_rng(1); groups = [("answerable", ANS, "#1f6f4a"), ("same topic,\\nno answer", [r for r in NEG if r["kind"] == "same_topic_unanswerable"], "#b8451f"),
                                          ("other place", [r for r in NEG if r["kind"] == "other_place_unanswerable"], "#c28a00"), ("not travel", [r for r in NEG if r["kind"] == "generic_unanswerable"], "#555")]
fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, (name, key) in zip(axs, SC.items()):
    for x, (g, sel, c) in enumerate(groups):
        v = [r[key] for r in sel]; ax.scatter(x + rng.uniform(-0.18, 0.18, len(v)), v, s=14, color=c, alpha=0.7)
        ax.hlines(np.median(v), x - 0.3, x + 0.3, color="black", lw=1.5)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[0] for g in groups], fontsize=8); ax.set_title(name + " of the best document", fontsize=10); ax.set_ylabel("score")
plt.tight_layout(); plt.savefig(DIR / "gate_scores.png", dpi=130); plt.show()"""))

new.append(CODE("""print("Threshold fixed on the calibration half: the 5th percentile of its answerable scores, so about 95% of answerable questions pass. Applied to the test half.\\n")
for name, key in SC.items():
    cal = np.array([r[key] for r in ANS if r["split"] == "calibration"]); t = float(np.quantile(cal, 0.05))
    te = np.array([r[key] for r in ANS if r["split"] == "test"]); pa = int((te >= t).sum()); lo, hi = wilson(pa, len(te))
    print(f"{name}: threshold {t:.3f}; answerable test questions passing {pa}/{len(te)} = {pa/len(te):.3f} [{lo:.3f}, {hi:.3f}]")
    tk = tn = 0
    for k in NEG_KINDS:
        s = np.array([r[key] for r in NEG if r["kind"] == k and r["split"] == "test"]); fa = int((s >= t).sum()); tk += fa; tn += len(s); lo, hi = wilson(fa, len(s))
        print(f"   unanswerable, {k:26s} wrongly passed {fa:2d}/{len(s):2d} = {fa/len(s):.3f} [{lo:.3f}, {hi:.3f}]")
    lo, hi = wilson(tk, tn); print(f"   unanswerable, all three kinds        wrongly passed {tk:2d}/{tn:2d} = {tk/tn:.3f} [{lo:.3f}, {hi:.3f}]")
    ag = np.array([r[key] for r in AGENT if r["split"] == "test"]); print(f"   agent-only questions (test half) at or above the threshold: {int((ag >= t).sum())}/{len(ag)}")
    cu = max(r[key] for r in NEG if r["split"] == "calibration"); pos = np.array([r[key] for r in ANS if r["split"] == "test"])
    print(f"   a threshold above every calibration unanswerable score ({cu:.3f}) would pass {(pos >= cu).mean():.1%} of the test answerable questions\\n")"""))

new.append(MD("""**What 197 questions say.**

*Ranking.* The cross-encoder put a gold document first on 106 of 115 answerable questions (0.922, Wilson 0.858 to 0.958), similarity on 96 (0.835, 0.756 to 0.892), fusion on 97 and BM25 on 93. The cross-encoder was right alone on 14 questions and similarity alone on 4 (exact McNemar p = 0.031). Three pairs were compared, so a p value of 0.031 does not clear a 0.017 threshold after Bonferroni correction; read it as a likely, not a settled, gain. The first half said 20 questions could not separate the rankers, and 115 can, weakly. Fusion gains nothing over similarity (11 against 10). A superseded or agent-only document came first for 6 questions under similarity and 3 under every other ranker, and sat somewhere in the top three for 40 of 115 questions (35%) under similarity and 28 (24%) under the cross-encoder. The nine cross-encoder misses include three stale answers: the archived 2021 COVID notice, the 2019 baggage fee for "a second checked bag", and the 2023 Schengen page for "how many days can I stay". Four others went to the excursion-supplier list, which names the same attractions as the destination pages.

*Gate.* On 26 questions both scores looked separable (AUROC 1.00 for similarity, 0.99 for the cross-encoder). On 197 they are not: similarity gives AUROC 0.862 (bootstrap 0.810 to 0.911) and the cross-encoder 0.948 (0.914 to 0.975). The split by kind of unanswerable question shows where each fails. Both separate unrelated questions well (similarity 0.959, cross-encoder 0.993). A same-topic question is the hard case: similarity 0.797 (0.716 to 0.870) and the cross-encoder 0.925 (0.877 to 0.963). The cross-encoder gave "When is cherry blossom season in Tokyo?" a score of 0.988 for the Kyoto page, and "Can I upgrade a Basic fare to Flex after booking?" 0.960 for the booking-changes page, because each page is about the neighboring thing.

*A threshold.* We fixed each threshold on the calibration half so that 95% of its answerable questions passed, then applied it to the test half. Both thresholds kept the answerable questions (similarity 55 of 57, cross-encoder 56 of 57). On the unanswerable ones, similarity wrongly passed 20 of 39 (0.513, Wilson 0.362 to 0.661) and the cross-encoder 10 of 39 (0.256, 0.146 to 0.411). For same-topic questions the rates were 14 of 19 and 8 of 19. Raising the threshold above every unanswerable calibration score removes those errors and costs most of the answerable questions: only 22.8% of the test answerable questions pass for similarity, and 68.4% for the cross-encoder. The ten questions that only the agent-only documents answer scored high on both (similarity at or above the threshold for 4 of 5 test questions, cross-encoder for 5 of 5): a score threshold does not keep internal procedures away from a customer, and the metadata filter has to."""))
new.append(MD("""**What to take from the extended run.**

1. Reranking with a cross-encoder earned its cost on 115 answerable questions (106 against 96 first-document hits for similarity, p = 0.031 before correction for three comparisons). It still returned a superseded page for three questions, so the metadata filter stays.
2. A best-document score is a weak refusal gate on its own. At a threshold that kept 95% of answerable questions, the cross-encoder let through about a quarter of the unanswerable ones (10 of 39, interval 0.146 to 0.411) and similarity half (20 of 39). The failures concentrate in same-topic questions, which are the ones a customer actually asks.
3. A gate needs the cases that fail it in its calibration set. The 26-question set had few same-topic misses and gave AUROC 1.00. Build the calibration set from the questions your documents nearly answer, set the threshold on one half and report the false-pass rate on the other.
4. Limits of this evidence: one writer for all questions, 31 short documents, 57 answerable and 39 unanswerable test questions, one pair of models, and a threshold chosen by one rule (95% of answerable questions pass)."""))

setup = [c for c in new]  # all new cells are self-contained
tmp = nbformat.v4.new_notebook(); tmp.cells = [copy.deepcopy(c) for c in new if c.cell_type == "code"]
NotebookClient(tmp, timeout=600, kernel_name="python3", resources={"metadata": {"path": "."}}).execute()
done = iter(tmp.cells)
nb.cells += [next(done) if c.cell_type == "code" else c for c in new]
nbformat.write(nb, NB)
print(f"notebook now has {len(nb.cells)} cells")
