import json, time, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
torch.set_num_threads(2)
M = "cross-encoder/nli-deberta-v3-base"
tok = AutoTokenizer.from_pretrained(M); mod = AutoModelForSequenceClassification.from_pretrained(M).eval()
print(mod.config.id2label)
D = json.load(open("scenarios.json"))["test"][:64]
t = time.time()
with torch.no_grad():
    for b in range(0, 64, 16):
        rows = D[b:b+16]
        enc = tok([r["text"] for r in rows], ["The airline cancelled the flight."] * len(rows), padding=True, truncation=True, return_tensors="pt")
        P = mod(**enc).logits.softmax(-1)
        if b == 0:
            for r, p in zip(rows[:8], P[:8]): print(r["truth"], r["ambiguous"], [round(float(x), 2) for x in p], r["text"][:70])
print("64 pairs in", round(time.time() - t, 1), "s")
