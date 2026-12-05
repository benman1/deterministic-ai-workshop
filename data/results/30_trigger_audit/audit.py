"""Probe 30, step 1: run the small model (bge-small embeddings plus logistic regression) and the entailment checker on every
calibration and test scenario and write one record per scenario. Resumable. Run: python -u audit.py [limit]"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, "."); from scenarios import outcome
from sklearn.linear_model import LogisticRegression
from transformers import AutoTokenizer, AutoModelForSequenceClassification

LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None
OUT = Path("records.jsonl"); torch.set_num_threads(2)
D = json.load(open("scenarios.json")); E = np.load("embeddings.npz")
y = np.array([r["truth"] == "airline" for r in D["train"]])
clf = LogisticRegression(C=10, max_iter=2000).fit(E["train"], y)
done = {json.loads(l)["id"] for l in OUT.read_text().splitlines()} if OUT.exists() else set()
M = "cross-encoder/nli-deberta-v3-base"
tok = AutoTokenizer.from_pretrained(M); nli = AutoModelForSequenceClassification.from_pretrained(M).eval()
ENT = [i for i, l in nli.config.id2label.items() if l == "entailment"][0]
HYP = {True: "The airline cancelled the flight.", False: "The airline cancelled the flight."}  # one hypothesis for both; the trigger reads whether it disagrees with the model
AMOUNT_LIMIT = 1000  # a refund above this goes to a person whatever the model says
def refund_amount(o, amount): return {"full": amount, "partial": amount // 2, "deny": 0}[o]

t0 = time.time(); n = 0
with OUT.open("a") as f:
    for split in ("cal", "test"):
        rows = [(i, r) for i, r in enumerate(D[split]) if r["id"] not in done]
        if LIMIT: rows = rows[:LIMIT]
        for b in range(0, len(rows), 32):
            chunk = rows[b:b + 32]
            p = clf.predict_proba(E[split][[i for i, _ in chunk]])[:, 1]; pred = p > 0.5
            enc = tok([r["text"] for _, r in chunk], [HYP[bool(q)] for q in pred], padding=True, truncation=True, return_tensors="pt")
            with torch.no_grad(): ent = nli(**enc).logits.softmax(-1)[:, ENT].tolist()
            for (i, r), pa, q, e in zip(chunk, p, pred, ent):
                po = outcome(r["days"], r["flex"], bool(q))
                f.write(json.dumps(dict(id=r["id"], split=split, phrase_id=r["phrase_id"], ambiguous=r["ambiguous"], truth=r["truth"],
                    pred="airline" if q else "customer", p_airline=float(pa), conf=float(max(pa, 1 - pa)), nli_entail=e, feed=r["feed"],
                    days=r["days"], flex=r["flex"], amount=r["amount"], gold_outcome=r["gold_outcome"], pred_outcome=po,
                    pay_pred=refund_amount(po, r["amount"]), pay_gold=refund_amount(r["gold_outcome"], r["amount"]),
                    feed_contradicts=(r["feed"] is not None and r["feed"] != bool(q)), over_limit=refund_amount(po, r["amount"]) > AMOUNT_LIMIT)) + "\n")
            f.flush(); n += len(chunk)
            print(f"{split} {n} done, {time.time() - t0:.0f} s, last conf {max(pa, 1 - pa):.2f} entail {ent[-1]:.2f}", flush=True)
print("AUDIT DONE", flush=True)
