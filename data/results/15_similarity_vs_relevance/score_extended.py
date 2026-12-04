"""Score every question for notebook 15 with the notebook's own pipeline: BM25, bge-small cosine, reciprocal rank fusion, then bge-reranker-base on the ten best fused documents.
Usage (repo root): python -u data/results/15_similarity_vs_relevance/score_extended.py [limit] [threads]
Writes one JSON line per question to data/results/15_similarity_vs_relevance/scores_extended.jsonl (finished ids are skipped on rerun) and prints one line per question."""
import json, math, re, sys, time
from collections import Counter
from pathlib import Path
import numpy as np, torch
from sentence_transformers import SentenceTransformer, CrossEncoder

limit = int(sys.argv[1]) if len(sys.argv) > 1 else 10**9
torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
RAG = Path("data/rag/meridian"); OUT = Path("data/results/15_similarity_vs_relevance/scores_extended.jsonl")

docs = []
for p in sorted(RAG.glob("*/*.md")):
    head, body = p.read_text().split("---\n", 2)[1:]
    meta = dict(l.split(": ", 1) for l in head.strip().splitlines() if ": " in l)
    docs.append({"id": meta["doc_id"], "text": meta["title"] + ". " + " ".join(body.split())})
ids = [d["id"] for d in docs]
tokenize = lambda t: re.findall(r"[a-z0-9]+", t.lower())

class BM25:
    def __init__(self, texts, k1=1.5, b=0.75):
        self.tf = [Counter(tokenize(t)) for t in texts]; self.len = np.array([sum(c.values()) for c in self.tf])
        df = Counter(w for c in self.tf for w in c); n = len(texts)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}
        self.k1, self.b, self.avg = k1, b, self.len.mean()
    def scores(self, q):
        s = np.zeros(len(self.tf))
        for w in tokenize(q):
            if w not in self.idf: continue
            for i, c in enumerate(self.tf):
                if w in c: s[i] += self.idf[w] * c[w] * (self.k1 + 1) / (c[w] + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return s

bm25 = BM25([d["text"] for d in docs])
bi = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu"); ce = CrossEncoder("BAAI/bge-reranker-base", device="cpu")
D = bi.encode([d["text"] for d in docs], normalize_embeddings=True)
PREFIX = "Represent this sentence for searching relevant passages: "
rank = lambda s: [ids[i] for i in np.argsort(-s)]
def rrf(*lists, k=60):
    s = Counter()
    for l in lists:
        for r, d in enumerate(l): s[d] += 1 / (k + r + 1)
    return [d for d, _ in s.most_common()]

def run(q, rerank_k=10):
    qv = bi.encode(PREFIX + q, normalize_embeddings=True); cos = D @ qv
    r_bm, r_de = rank(bm25.scores(q)), rank(cos); fused = rrf(r_bm, r_de); pool = fused[:rerank_k]
    rel = ce.predict([(q, docs[ids.index(d)]["text"]) for d in pool], show_progress_bar=False)
    r_ce = [pool[i] for i in np.argsort(-rel)]
    return {"bm25": r_bm[:5], "dense": r_de[:5], "fused": fused[:5], "rerank": r_ce[:5], "cos_top": float(cos.max()), "rel_top": float(rel.max()),
            "cos_top5": {d: float(cos[ids.index(d)]) for d in r_de[:5]}, "rel_pool": {d: float(r) for d, r in zip(pool, rel)}}

ev = json.load(open(RAG / "eval_set.json"))
items = [dict(id=f"e{i:02d}", question=q["question"], kind="eval_answerable", gold_doc_ids=q["gold_doc_ids"], query_type=q["query_type"], split="calibration" if i % 2 == 0 else "test") for i, q in enumerate(ev)]
UN = ["How do I reset the password on my Meridian account?", "What time does the Oslo office open on Saturdays?", "Who won the football match last night?",
      "What is the weather forecast for Oslo next week?", "Is the northern lights tour in Tromso wheelchair accessible?", "How much does a hotel room in Paris cost tonight?"]
# the notebook's six unanswerable questions: three of them also sit in the extended set, so they are scored once under the extended kinds
items += json.load(open(RAG / "questions_extended.json"))
seen = {x["question"] for x in items}
items += [dict(id=f"u{i}", question=q, kind="original_unanswerable", split="calibration" if i % 2 == 0 else "test") for i, q in enumerate(UN) if q not in seen]
done = {json.loads(l)["id"] for l in open(OUT)} if OUT.exists() else set()
todo = [x for x in items if x["id"] not in done][:limit]
print(f"{len(items)} questions, {len(done)} done, scoring {len(todo)}; threads {torch.get_num_threads()}", flush=True)
t0 = time.time()
with open(OUT, "a") as f:
    for n, x in enumerate(todo, 1):
        t = time.perf_counter(); r = run(x["question"]); r.update(x); r["seconds"] = time.perf_counter() - t
        f.write(json.dumps(r) + "\n"); f.flush()
        print(f"[{n}/{len(todo)}] {x['id']} {x['kind']:26s} cos {r['cos_top']:.3f} rel {r['rel_top']:.3f} dense {r['dense'][0]:26s} rerank {r['rerank'][0]:26s} {r['seconds']:.1f}s", flush=True)
print(f"SCORING DONE in {(time.time() - t0) / 60:.1f} min", flush=True)
