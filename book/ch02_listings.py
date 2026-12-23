# %% Listing 2.1: Loading Meridian and checking its split invariants
import json
import urllib.request
from collections import Counter, defaultdict

URL = ("https://raw.githubusercontent.com/benman1/"
       "deterministic-ai-workshop/main/data/meridian_triage.jsonl")
rows = [json.loads(l) for l in urllib.request.urlopen(URL)]
splits_of = defaultdict(set)
for r in rows:
    splits_of[(r["label"], r["scenario"])].add(r["split"])
assert len({r["id"] for r in rows}) == len(rows)
assert all(len(s) == 1 for s in splits_of.values())
print(len(rows), "rows;", len(splits_of), "scenarios")
print("scenario id alone:", len({r["scenario"] for r in rows}))
print(dict(Counter(r["split"] for r in rows)))

# %% Listing 2.2: A keyword router on the bottom tier
KEYWORDS = {
    "payment_dispute": ["chargeback", "dispute", "unauthorized"],
    "baggage_claim": ["bag", "luggage", "suitcase"],
    "visa_entry_question": ["visa", "passport", "immigration"],
    "rebooking_request": ["rebook", "change flight", "reschedule"],
    "cancellation_request": ["cancel"],
    "refund_claim": ["refund", "money back", "reimburse"],
    "service_complaint": ["complaint", "rude", "unacceptable"],
}

def route(text):
    low = text.lower()
    hits = (k for k, ws in KEYWORDS.items() if any(w in low for w in ws))
    return next(hits, "out_of_scope")

# %% Listing 2.3: Accuracy, macro-F1 and recall per department
import numpy as np
from sklearn.metrics import f1_score

test = [r for r in rows if r["split"] == "test"]
gold = [r["label"] for r in test]
pred = [route(r["text"]) for r in test]
right = sum(g == p for g, p in zip(gold, pred))
macro = f1_score(gold, pred, average="macro")
print(f"accuracy {right}/{len(gold)}; macro-F1 {macro:.3f}")
for name in sorted(set(gold)):
    tp = sum(g == p == name for g, p in zip(gold, pred))
    print(f"{name:22s} recall {tp}/{gold.count(name)}"
          f"  precision {tp}/{pred.count(name)}")

# %% Listing 2.4: Wald and Wilson intervals for 28 of 30
from scipy.stats import norm

z = norm.ppf(0.975)

def wald(k, n):
    p = k / n
    h = z * np.sqrt(p * (1 - p) / n)
    return p - h, p + h

def wilson(k, n):
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return c - h, c + h

print(np.round(wald(28, 30), 3), np.round(wilson(28, 30), 3))

# %% Listing 2.5: Exact coverage of an interval method
from scipy.stats import beta, binom

def clopper(k, n):
    lo = beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return lo, hi

def coverage(method, n, p):
    ks = np.arange(n + 1)
    spans = [method(k, n) for k in ks]
    hit = np.array([lo <= p <= hi for lo, hi in spans])
    return float(binom.pmf(ks, n, p)[hit].sum())

print(round(coverage(wilson, 30, 0.98), 3))

# %% Listing 2.6: Coverage over a grid of true accuracies
grid = np.round(np.arange(0.50, 0.9801, 0.01), 2)
methods = {"Wilson": wilson, "Wald": wald, "Clopper-Pearson": clopper}
for n in (30, 100, 500):
    for name, method in methods.items():
        cov = [coverage(method, n, p) for p in grid]
        print(n, name, f"{min(cov):.3f} to {max(cov):.3f}")

# %% Listing 2.7: Coverage of the percentile bootstrap, by simulation
rng = np.random.default_rng(7)

def boot_interval(correct, B=2000):
    n = len(correct)
    means = rng.binomial(n, correct.mean(), B) / n
    return np.percentile(means, [2.5, 97.5])

def boot_coverage(n, p, sims=2000):
    hits = 0
    for _ in range(sims):
        lo, hi = boot_interval(rng.random(n) < p)
        hits += lo <= p <= hi
    return hits / sims

for n, p in ((30, 0.98), (30, 0.95), (100, 0.98), (30, 0.90), (30, 0.50)):
    print(n, p, round(boot_coverage(n, p), 3))

# %% Listing 2.8: Items needed for a target interval width
def items_needed(p, half_width):
    return int(np.ceil(z**2 * p * (1 - p) / half_width**2))

for p in (0.90, 0.95, 0.99):
    sizes = [items_needed(p, h) for h in (0.05, 0.03, 0.01)]
    print(p, sizes)

# %% Listing 2.9: Rebuilding the Meridian fast tier
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

train = [r for r in rows if r["split"] == "train"]
labels = sorted({r["label"] for r in rows})
enc = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
embed = lambda part: enc.encode([r["text"] for r in part],
                                normalize_embeddings=True)
y_tr = [labels.index(r["label"]) for r in train]
clf = LogisticRegression(C=1, max_iter=1000).fit(embed(train), y_tr)

# %% Listing 2.10: A cluster bootstrap over scenarios
y_te = np.array([labels.index(r["label"]) for r in test])
ok = clf.predict(embed(test)) == y_te
scen = np.array([r["label"] + r["scenario"] for r in test])
names = np.unique(scen)
groups = [ok[scen == s] for s in names]
rng = np.random.default_rng(3)
accs = []
for _ in range(5000):
    pick = rng.integers(0, len(groups), len(groups))
    accs.append(np.concatenate([groups[i] for i in pick]).mean())
print(len(names), "scenarios;", int(ok.sum()), "of", len(ok), "correct")
print(np.round(np.percentile(accs, [2.5, 97.5]), 3))
print(np.round(wilson(int(ok.sum()), len(ok)), 3))

# %% Listing 2.11: Loading the hosted model's recorded answers
BASE = ("https://raw.githubusercontent.com/benman1/"
        "deterministic-ai-workshop/main/data/llm/")
fetch = lambda name: urllib.request.urlopen(BASE + name)
idmap = json.load(fetch("test_id_map.json"))
said = {idmap[a["id"]]: a["route"]
        for a in map(json.loads, fetch("test_haiku_answers.jsonl"))}
hosted = np.array([labels.index(said[r["id"]]) for r in test])
ok_h = hosted == y_te
print("hosted model correct:", int(ok_h.sum()), "of", len(ok_h))

# %% Listing 2.12: Validating a labeler against the gold labels
from sklearn.metrics import cohen_kappa_score

print("kappa:", round(cohen_kappa_score(y_te, hosted), 3))
for i, name in enumerate(labels):
    tp = int(((hosted == i) & (y_te == i)).sum())
    called, real = int((hosted == i).sum()), int((y_te == i).sum())
    p_lo, p_hi = wilson(tp, called)
    r_lo, r_hi = wilson(tp, real)
    print(f"{name:21s} P {tp}/{called} ({p_lo:.2f}-{p_hi:.2f})"
          f"  R {tp}/{real} ({r_lo:.2f}-{r_hi:.2f})")

# %% Listing 2.13: Recording one result per item
import time

def run(rows_, predict):
    out = []
    for r in rows_:
        t0 = time.perf_counter()
        label = predict(r["text"])
        ms = (time.perf_counter() - t0) * 1000
        out.append({"id": r["id"], "ok": label == r["label"], "ms": ms})
    return out

one = lambda t: labels[int(clf.predict(embed([{"text": t}]))[0])]
base = run(test, one)
print(len(base), "records; correct:", sum(x["ok"] for x in base))

# %% Listing 2.14: Freezing the baseline to a file
import tempfile
from pathlib import Path

path = Path(tempfile.mkdtemp()) / "baseline.jsonl"
path.write_text("\n".join(json.dumps(x) for x in base))
frozen = [json.loads(l) for l in path.read_text().split("\n")]
print(path.name, len(frozen), "records frozen")

# %% Listing 2.15: Diffing a new run against the frozen baseline
def diff(frozen, new):
    old = {x["id"]: x for x in frozen}
    fixed = [x["id"] for x in new if x["ok"] and not old[x["id"]]["ok"]]
    broke = [x["id"] for x in new if not x["ok"] and old[x["id"]]["ok"]]
    return fixed, broke

new = [{"id": r["id"], "ok": bool(h), "ms": 0.0}
       for r, h in zip(test, ok_h)]
fixed, broke = diff(frozen, new)
p95 = np.percentile([x["ms"] for x in frozen], 95)
print("fixed:", len(fixed), "broke:", len(broke))
print("baseline p95 ms:", round(p95))

# %% Listing 2.16: McNemar's test and the paired difference
from scipy.stats import binomtest

b, c = int((ok & ~ok_h).sum()), int((~ok & ok_h).sum())
n = len(ok)
exact = binomtest(b, b + c, 0.5).pvalue
mid = exact - binom.pmf(b, b + c, 0.5)
d = (b - c) / n
se = np.sqrt(b + c - (b - c) ** 2 / n) / n
print("fast right, hosted wrong:", b, "| hosted right, fast wrong:", c)
print("exact p:", round(exact, 3), "| mid-p:", round(mid, 3))
print("difference:", round(d, 3), np.round([d - z * se, d + z * se], 3))

# %% Listing 2.17: Paired items needed to detect a gain
def paired_n(gain, discord, power=0.8):
    zb = norm.ppf(power)
    root = z * np.sqrt(discord) + zb * np.sqrt(discord - gain ** 2)
    return int(np.ceil((root / gain) ** 2))

def paired_power(n, gain, discord):
    shift = gain * np.sqrt(n) - z * np.sqrt(discord)
    return float(norm.cdf(shift / np.sqrt(discord - gain ** 2)))

for gain in (0.01, 0.02, 0.05):
    print(gain, paired_n(gain, 0.08))
print("power, 200 items, gain 0.02:",
      round(paired_power(200, 0.02, 0.08), 3))

# %% Listing 2.18: Two rates, a score interval and Fisher's exact test
from scipy.stats import fisher_exact

def newcombe(k1, n1, k2, n2):
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    d = p1 - p2
    lo = d - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return round(lo, 3), round(hi, 3)

print(newcombe(18, 40, 9, 40))
print(round(fisher_exact([[18, 22], [9, 31]])[1], 3))

# %% Listing 2.19: The exact false-positive rate of the z-test
def z_test_size(n, p):
    x = np.arange(n + 1)
    a, b = np.meshgrid(x, x)
    pool = (a + b) / (2 * n)
    se = np.sqrt(2 * pool * (1 - pool) / n)
    stat = np.abs(a - b) / n / np.where(se == 0, np.inf, se)
    w = np.outer(binom.pmf(x, n, p), binom.pmf(x, n, p))
    return float(w[stat > z].sum())

for n, p in ((20, 0.05), (40, 0.05), (100, 0.05), (40, 0.5)):
    print(n, p, round(z_test_size(n, p), 4))

# %% Listing 2.20: A permutation test on the difference of p95 latency
rng = np.random.default_rng(11)
a = rng.lognormal(3.0, 0.6, 400)
b = rng.lognormal(3.1, 0.6, 400)
p95 = lambda v: np.percentile(v, 95)
obs = p95(b) - p95(a)
pooled = np.concatenate([a, b])
null = []
for _ in range(5000):
    rng.shuffle(pooled)
    null.append(p95(pooled[400:]) - p95(pooled[:400]))
p_val = np.mean(np.abs(null) >= abs(obs))
print(round(obs, 1), "ms observed; p =", round(p_val, 3))

# %% Listing 2.21: Checking an A/A test every day
rng = np.random.default_rng(5)

def aa_test(looks=14, per_day=100, rate=0.10):
    a = rng.random((looks, per_day)) < rate
    b = rng.random((looks, per_day)) < rate
    ca, cb = a.sum(axis=1).cumsum(), b.sum(axis=1).cumsum()
    n = per_day * np.arange(1, looks + 1)
    pool = (ca + cb) / (2 * n)
    se = np.sqrt(2 * pool * (1 - pool) / n)
    return np.abs(ca - cb) / n / np.where(se == 0, np.inf, se) > z

hits = np.array([aa_test() for _ in range(2000)])
print("single look at day 14:", hits[:, -1].mean())
print("any of 14 daily looks:", hits.any(axis=1).mean())

# %% Listing 2.22: Holm and Benjamini-Hochberg on four p-values
def holm(p, alpha=0.05):
    order, m, keep = np.argsort(p), len(p), np.zeros(len(p), bool)
    for rank, i in enumerate(order):
        if p[i] > alpha / (m - rank):
            break
        keep[i] = True
    return keep

def bh(p, alpha=0.05):
    order, m, keep = np.argsort(p), len(p), np.zeros(len(p), bool)
    ok = np.nonzero(np.sort(p) <= alpha * np.arange(1, m + 1) / m)[0]
    keep[order[: ok.max() + 1 if len(ok) else 0]] = True
    return keep

p = np.array([0.008, 0.021, 0.042, 0.19])
print("Holm:", holm(p), "BH:", bh(p))
