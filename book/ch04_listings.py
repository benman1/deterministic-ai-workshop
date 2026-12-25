# %% Listing 4.1: Loading Meridian and its eight routes
import json
import urllib.request

URL = ("https://raw.githubusercontent.com/benman1/"
       "deterministic-ai-workshop/main/data/meridian_triage.jsonl")
rows = [json.loads(l) for l in urllib.request.urlopen(URL)]
split = {s: [r for r in rows if r["split"] == s]
         for s in ("train", "calibration", "test")}
labels = sorted({r["label"] for r in rows})
print({s: len(v) for s, v in split.items()}, len(labels), "routes")

# %% Listing 4.2: A classification head on bge-small
import torch
from transformers import AutoModelForSequenceClassification as Seq
from transformers import AutoTokenizer, logging

logging.set_verbosity_error()
NAME = "BAAI/bge-small-en-v1.5"
REV = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
tok = AutoTokenizer.from_pretrained(NAME, revision=REV)

def new_model(seed, n=len(labels), kind=None):
    torch.manual_seed(seed)
    return Seq.from_pretrained(NAME, revision=REV, num_labels=n,
                               problem_type=kind)

m = new_model(0)
body = sum(p.numel() for p in m.bert.parameters())
head = sum(p.numel() for p in m.classifier.parameters())
print(m.classifier, f"body {body:,}, head {head:,}")

# %% Listing 4.3: Multi-label and scoring heads on the same encoder
batch = tok(["My bag is lost and I want a refund"], return_tensors="pt")
heads = (("single_label_classification", 8, torch.tensor([0])),
         ("multi_label_classification", 8, torch.zeros(1, 8)),
         ("regression", 1, torch.tensor([[0.5]])))
for kind, n, target in heads:
    h = new_model(0, n, kind)
    out = h(**batch, labels=target)
    print(f"{kind:28} logits {tuple(out.logits.shape)}")

# %% Listing 4.4: Batches in a seeded order
def batches(data, seed, size=16):
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(data), generator=g).tolist()
    for i in range(0, len(data), size):
        part = [data[j] for j in order[i:i + size]]
        enc = tok([r["text"] for r in part], padding=True,
                  truncation=True, max_length=128, return_tensors="pt")
        y = torch.tensor([labels.index(r["label"]) for r in part])
        yield enc, y

# %% Listing 4.5: Predicting and scoring a split
from sklearn.metrics import f1_score

@torch.no_grad()
def predict(model, texts, max_length=128):
    model.eval()
    enc = tok(texts, padding=True, truncation=True,
              max_length=max_length, return_tensors="pt")
    return model(**enc).logits.softmax(-1)

def score(model, data):
    p = predict(model, [r["text"] for r in data]).argmax(-1).numpy()
    y = [labels.index(r["label"]) for r in data]
    return (p == y).mean(), f1_score(y, p, average="macro")

# %% Listing 4.6: One training epoch
def epoch(model, opt, sched, loss_fn, data, seed):
    model.train()
    for enc, y in batches(data, seed):
        loss_fn(model(**enc).logits, y).backward()
        opt.step(), sched.step(), opt.zero_grad()

# %% Listing 4.7: Full fine-tuning with warmup, keeping the best epoch
import copy
from transformers import get_linear_schedule_with_warmup as warmup

def train(model, seed, data, lr=1e-4, epochs=8, weight=None):
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    steps = epochs * -(-len(data) // 16)
    sched = warmup(opt, steps // 10, steps)
    loss_fn, hist = torch.nn.CrossEntropyLoss(weight=weight), []
    for ep in range(epochs):
        epoch(model, opt, sched, loss_fn, data, seed * 100 + ep)
        hist.append(round(score(model, split["calibration"])[1], 3))
        if hist[-1] == max(hist):
            state = copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    return model, hist

# %% Listing 4.8: One seed, epoch by epoch
import time

t = time.time()
m0, hist = train(new_model(0), 0, split["train"])
acc, f1 = score(m0, split["test"])
print("calibration macro-F1 by epoch:", hist)
print(f"test accuracy {acc:.3f}, macro-F1 {f1:.3f}, "
      f"{time.time() - t:.0f} s")

# %% Listing 4.9: Restricting a trained model to a candidate set
def choose(model, text, allowed):
    logits = predict(model, [text])[0].log()
    mask = torch.full_like(logits, float("-inf"))
    mask[[labels.index(a) for a in allowed]] = 0
    top = labels[int(logits.argmax())]
    return top, labels[int((logits + mask).argmax())]

allowed = ["cancellation_request", "refund_claim", "out_of_scope"]
text = "My suitcase never arrived in Lisbon and I want my money back"
print(choose(m0, text, allowed))

# %% Listing 4.10: Five seeds: mean, spread and range
import numpy as np

def seed_study(make, lr, data, seeds=5, weight=None):
    accs = []
    for seed in range(seeds):
        m, _ = train(make(seed), seed, data, lr=lr, weight=weight)
        accs.append(score(m, split["test"])[0])
        print(seed, round(accs[-1], 3), flush=True)
    a = np.array(accs)
    print(f"mean {a.mean():.3f}, sd {a.std(ddof=1):.3f}, "
          f"range {a.min():.3f} to {a.max():.3f}")
    return m

full = seed_study(new_model, 1e-4, split["train"])

# %% Listing 4.11: LoRA adapters on the same encoder
from peft import LoraConfig, get_peft_model

def lora_model(seed, r=8):
    cfg = LoraConfig(task_type="SEQ_CLS", r=r, lora_alpha=16,
                     target_modules=["query", "value"])
    return get_peft_model(new_model(seed), cfg)

lora_model(0).print_trainable_parameters()

# %% Listing 4.12: Five seeds with LoRA
lora = seed_study(lora_model, 1e-3, split["train"])

# %% Listing 4.13: Class-balanced weights from the effective number
from collections import Counter

def cb_weights(data, beta=0.99):
    n = Counter(r["label"] for r in data)
    w = torch.tensor([(1 - beta) / (1 - beta ** n[l]) for l in labels])
    return w * len(labels) / w.sum()

skewed = [r for r in split["train"] if r["label"] != "payment_dispute"
          or (r["variant"] == 1 and r["scenario"] <= "s10")]
w, n = cb_weights(skewed), Counter(r["label"] for r in skewed)
print(n["payment_dispute"], "disputes of", len(skewed), "| weights",
      round(w[3].item(), 2), round(w[0].item(), 2))

# %% Listing 4.14: Plain and weighted loss on the skewed set
pd = labels.index("payment_dispute")
disputes = [r["text"] for r in split["test"] if r["label"] == labels[pd]]
for name, w in (("plain", None), ("weighted", cb_weights(skewed))):
    rec = []
    for seed in range(3):
        m, _ = train(new_model(seed), seed, skewed, weight=w)
        hits = (predict(m, disputes).argmax(-1) == pd).sum().item()
        rec.append(hits)
    print(name, "disputes routed right, of 25, by seed:", rec, flush=True)

# %% Listing 4.15: A thread with one message that decides the route
filler = [r["text"] for s in ("calibration", "test") for r in split[s]
          if r["label"] == "out_of_scope"]
oos = labels.index("out_of_scope")

def thread(msg, pos, k=20):
    parts = filler[:k]
    parts.insert(pos, msg)
    return "\n".join(parts)

def chunked(model, text):
    p = predict(model, text.split("\n"))
    p[:, oos] = 0
    top = p.max(0).values
    return int(top.argmax()) if top.max() > 0.5 else oos

# %% Listing 4.16: Truncating against per-message scoring, by position
cases = [r for r in split["test"] if r["label"] != "out_of_scope"][::5]
print(len(tok(thread(cases[0]["text"], 0))["input_ids"]), "tokens")
for pos in (0, 10, 20):
    cut = ok = 0
    for r in cases:
        t, y = thread(r["text"], pos), labels.index(r["label"])
        cut += int(predict(m0, [t], 512).argmax()) == y
        ok += chunked(m0, t) == y
    print(f"position {pos:2}: truncate {cut}/{len(cases)}, "
          f"per message {ok}/{len(cases)}", flush=True)

# %% Listing 4.17: Near-duplicates across a random split
from sentence_transformers import SentenceTransformer

enc = SentenceTransformer(NAME, revision=REV, device="cpu")
E = enc.encode([r["text"] for r in rows], normalize_embeddings=True)
idx = {s: [i for i, r in enumerate(rows) if r["split"] == s]
       for s in ("train", "test")}
rand = np.random.default_rng(0).permutation(len(rows))
rnd = {"train": rand[:800].tolist(), "test": rand[1000:].tolist()}
for name, s in (("scenario split", idx), ("random split", rnd)):
    top = (E[s["test"]] @ E[s["train"]].T).max(1)
    print(f"{name}: {(top > 0.9).mean():.0%} of test messages have "
          f"a training message above 0.9 cosine")

# %% Listing 4.18: Two classifiers scored on both splits
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

y = np.array([labels.index(r["label"]) for r in rows])
for name, s in (("scenario split", idx), ("random split", rnd)):
    for clf in (LogisticRegression(max_iter=1000),
                KNeighborsClassifier(n_neighbors=1)):
        clf.fit(E[s["train"]], y[s["train"]])
        hits = (clf.predict(E[s["test"]]) == y[s["test"]]).sum()
        print(f"{name}, {type(clf).__name__}: {hits} of 200")

# %% Listing 4.19: A pass/fail performance contract
def wilson_low(k, n, z=1.96):
    p = k / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / (1 + z * z / n)

pred = predict(m0, [r["text"] for r in split["test"]]).argmax(-1)
y_t = torch.tensor([labels.index(r["label"]) for r in split["test"]])
checks = {"accuracy": wilson_low(int((pred == y_t).sum()), 200) >= 0.93}
for i, lab in enumerate(labels):
    k = int((pred[y_t == i] == i).sum())
    checks[lab] = wilson_low(k, 25) >= 0.75
print({k: "pass" if v else "FAIL" for k, v in checks.items()})

# %% Listing 4.20: Negative flips against the seed-0 model
def flips(old, new, data=split["test"]):
    texts = [r["text"] for r in data]
    y = torch.tensor([labels.index(r["label"]) for r in data])
    a = predict(old, texts).argmax(-1) == y
    b = predict(new, texts).argmax(-1) == y
    return int((a & ~b).sum()), int((~a & b).sum())

for name, new in (("full fine-tuning, seed 4", full),
                  ("LoRA, seed 4", lora)):
    lost, won = flips(m0, new)
    print(f"seed 0 -> {name}: {lost} newly wrong, {won} newly right")

# %% Listing 4.21: Versioning the model by its training set
import hashlib

triples = sorted((r["id"], r["label"], r["text"]) for r in split["train"])
digest = hashlib.sha256(json.dumps(triples).encode()).hexdigest()
card = {"model": NAME, "revision": REV[:12], "train_sha256": digest[:16],
        "seeds": 5, "contract": "pass" if all(checks.values()) else "fail"}
print(json.dumps(card, indent=1))

# %% Listing 4.22: Time per message on one CPU thread
torch.set_num_threads(1)
ms = []
for r in split["test"]:
    t = time.perf_counter()
    predict(m0, [r["text"]])
    ms.append((time.perf_counter() - t) * 1000)
print(f"median {np.median(ms):.0f} ms, p95 {np.percentile(ms, 95):.0f} ms")
