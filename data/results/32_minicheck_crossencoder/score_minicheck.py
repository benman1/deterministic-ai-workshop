"""Probe 32 step 2 (runs on the Hetzner box): MiniCheck-RoBERTa-Large P(supported) of (top passage, answer) for every non-refusal answer.
usage: python -u score_minicheck.py questions.json passages.json answers.jsonl OUT.jsonl"""
import json, sys, time, torch
torch.set_num_threads(3)
from transformers import AutoConfig, AutoTokenizer, AutoModelForSequenceClassification
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
Q = {q["id"]: q for q in json.load(open(sys.argv[1]))}; P = json.load(open(sys.argv[2])); A = [json.loads(l) for l in open(sys.argv[3])]; OUT = sys.argv[4]
M = "lytang/MiniCheck-RoBERTa-Large"; tok = AutoTokenizer.from_pretrained(M)
model = AutoModelForSequenceClassification.from_config(AutoConfig.from_pretrained(M)).eval()
model.load_state_dict(load_file(hf_hub_download(M, "model.safetensors", revision="refs/pr/1")), strict=False)
with open(OUT, "w") as f:
    for a in A:
        if a["refusal"]: f.write(json.dumps(dict(id=a["id"], mc=None, seconds=0)) + "\n"); continue
        t = time.perf_counter()
        with torch.no_grad(): s = float(model(**tok(P[Q[a["id"]]["top"]], a["answer"], return_tensors="pt", truncation=True, max_length=512)).logits.softmax(-1)[0][1])
        f.write(json.dumps(dict(id=a["id"], mc=s, seconds=time.perf_counter() - t)) + "\n"); f.flush(); print(a["id"], f"{s:.3f}", flush=True)
print("MC DONE", flush=True)
