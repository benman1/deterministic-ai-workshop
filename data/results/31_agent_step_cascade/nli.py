"""Probe 31 step 1b: entailment score for the reason decision on calibration and test messages: P(entail) of
"The airline cancelled the flight." given the message, from cross-encoder/nli-deberta-v3-base. Run: python -u nli.py"""
import json, time, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
torch.set_num_threads(2)
M = "cross-encoder/nli-deberta-v3-base"; tok = AutoTokenizer.from_pretrained(M); nli = AutoModelForSequenceClassification.from_pretrained(M).eval()
ENT = [i for i, l in nli.config.id2label.items() if l == "entailment"][0]
D = json.load(open("scenarios.json")); t0 = time.time(); n = 0
with open("nli.jsonl", "w") as f:
    for s in ("cal", "test"):
        rows = D[s]
        for b in range(0, len(rows), 32):
            ch = rows[b:b + 32]
            enc = tok([r["text"] for r in ch], ["The airline cancelled the flight."] * len(ch), padding=True, truncation=True, return_tensors="pt")
            with torch.no_grad(): e = nli(**enc).logits.softmax(-1)[:, ENT].tolist()
            for r, x in zip(ch, e): f.write(json.dumps(dict(id=r["id"], split=s, nli_entail=x)) + "\n")
            n += len(ch); print(f"{s} {n} done {time.time() - t0:.0f} s", flush=True)
print("NLI DONE", flush=True)
