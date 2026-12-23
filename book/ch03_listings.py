# %% Listing 3.1: Loading the Meridian messages
import json
import urllib.request
import numpy as np
from sentence_transformers import SentenceTransformer

BASE = ("https://raw.githubusercontent.com/benman1/"
        "deterministic-ai-workshop/main/data/")
get = lambda name: urllib.request.urlopen(BASE + name)
rows = [json.loads(l) for l in get("meridian_triage.jsonl")]
by = {s: [r for r in rows if r["split"] == s]
      for s in ("train", "calibration", "test")}
labels = sorted({r["label"] for r in rows})
print({s: len(v) for s, v in by.items()}, len(labels), "routes")

# %% Listing 3.2: Embedding every message once
enc = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
emb = lambda t: enc.encode(t, normalize_embeddings=True)
X = {s: emb([r["text"] for r in v]) for s, v in by.items()}
y = {s: np.array([labels.index(r["label"]) for r in v])
     for s, v in by.items()}
print(X["train"].shape, X["test"].shape)

# %% Listing 3.3: Routing with route descriptions and no labels
desc = json.load(get("route_descriptions.json"))
D = emb([desc[label] for label in labels])
pred = (X["test"] @ D.T).argmax(axis=1)
print("description only:", int((pred == y["test"]).sum()), "of 200")

# %% Listing 3.4: Drawing eight labeled examples per route
def draw(k, seed):
    rng = np.random.default_rng(seed)
    picked = []
    for c in range(len(labels)):
        scen = {}
        for i in np.flatnonzero(y["train"] == c):
            scen.setdefault(by["train"][i]["scenario"], []).append(i)
        keys = rng.choice(sorted(scen), k, replace=False)
        picked += [int(rng.choice(scen[s])) for s in keys]
    return np.array(picked)

# %% Listing 3.5: Nearest example, class average and a linear head
from sklearn.linear_model import LogisticRegression

scores = []
for seed in range(5):
    i = draw(8, seed)
    Xa, ya = X["train"][i], y["train"][i]
    near = ya[(X["test"] @ Xa.T).argmax(axis=1)]
    P = np.stack([Xa[ya == c].mean(axis=0) for c in range(8)])
    P /= np.linalg.norm(P, axis=1, keepdims=True)
    avg = (X["test"] @ P.T).argmax(axis=1)
    head = LogisticRegression(C=1, max_iter=1000).fit(Xa, ya)
    preds = (near, avg, head.predict(X["test"]))
    scores.append([(p == y["test"]).mean() for p in preds])
print("nearest, average, head:", np.round(np.mean(scores, 0), 3))

# %% Listing 3.6: Six classifiers on the same frozen embeddings
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC

heads = {"logistic regression": LogisticRegression(max_iter=1000),
         "linear SVM": LinearSVC(),
         "neural net": MLPClassifier((128,), max_iter=500,
                                     random_state=0),
         "class means": NearestCentroid(),
         "boosted trees": HistGradientBoostingClassifier(random_state=0),
         "5 neighbors": KNeighborsClassifier(5)}
ok = {n: h.fit(X["train"], y["train"]).predict(X["test"]) == y["test"]
      for n, h in heads.items()}

# %% Listing 3.7: Intervals and a paired test against logistic regression
from scipy.stats import binomtest, norm

def wilson(k, n, z=norm.ppf(0.975)):
    p, d = k / n, 1 + z**2 / n
    mid = (p + z**2 / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return round(mid - half, 3), round(mid + half, 3)

base = ok["logistic regression"]
for name, o in ok.items():
    b, c = int((base & ~o).sum()), int((~base & o).sum())
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    print(f"{name:20} {o.sum():4} {wilson(o.sum(), 200)} {p:.3f}")

# %% Listing 3.8: Latency and memory at batch size 1
import os
import time
import psutil

head = heads["logistic regression"]
ms = []
for r in by["test"]:
    t0 = time.perf_counter()
    head.predict(emb([r["text"]]))
    ms.append((time.perf_counter() - t0) * 1000)
p50, p95 = np.percentile(ms, [50, 95])
rss = psutil.Process(os.getpid()).memory_info().rss / 2**20
print(f"p50 {p50:.1f} ms, p95 {p95:.1f} ms, memory {rss:.0f} MB")

# %% Listing 3.9: Pricing a million decisions on one CPU machine
price_per_hour = 0.10
hours = 1_000_000 * p50 / 1000 / 3600
print(f"{hours:.1f} machine-hours, USD {hours * price_per_hour:.2f}")

# %% Listing 3.10: Checking that a loaded encoder knows its language
from transformers import pipeline

fill = pipeline("fill-mask", model="answerdotai/ModernBERT-base",
                device=-1)
for guess in fill("The capital of France is [MASK].")[:3]:
    print(guess["token_str"].strip(), round(guess["score"], 3))

# %% Listing 3.11: A load check that fails loudly
def check_encoder(fill, expected="Paris", min_score=0.5):
    top = fill("The capital of France is [MASK].")[0]
    word, score = top["token_str"].strip(), top["score"]
    ok = word == expected and score >= min_score
    assert ok, (word, round(score, 4))
    return round(score, 3)

print("ModernBERT-base passes:", check_encoder(fill))

# %% Listing 3.12: The same check on an encoder with random weights
import torch
from transformers import AutoConfig, AutoModelForMaskedLM

mid = "answerdotai/ModernBERT-base"
torch.manual_seed(0)
broken = AutoModelForMaskedLM.from_config(AutoConfig.from_pretrained(mid))
bad = pipeline("fill-mask", model=broken, tokenizer=fill.tokenizer,
               device=-1)
try:
    check_encoder(bad)
except AssertionError as err:
    print("random weights fail:", err)

# %% Listing 3.13: Checking an int8 copy against the original
import copy

torch.backends.quantized.engine = "qnnpack"
q = copy.deepcopy(enc)
q[0].auto_model = torch.quantization.quantize_dynamic(
    q[0].auto_model, {torch.nn.Linear}, dtype=torch.qint8)
Xq = q.encode([r["text"] for r in by["test"]], normalize_embeddings=True)
cos = (Xq * X["test"]).sum(axis=1)
same = head.predict(Xq) == head.predict(X["test"])
right = (head.predict(Xq) == y["test"]).sum()
print(f"cosine min {cos.min():.3f}, median {np.median(cos):.3f}")
print(f"same route {same.sum()} of 200, int8 correct {right} of 200")
