"""Score each answer four ways with one checker (MiniCheck-RoBERTa-Large, MIT licence), streaming one JSON line per answer.
usage: python -u run_claim_split.py answers.json OUT.jsonl [limit] [port]
Needs a llama.cpp server with Qwen3-1.7B (Apache 2.0, Q4_K_M) already running on 127.0.0.1:<port> (default 8099).

Methods (the checker returns P(supported) for a claim against the context; an answer's score is the MINIMUM over its claims):
  whole   the whole answer as one claim, one pass
  rule    split on sentence-ending punctuation (a regex), one pass per sentence
  llm     Qwen3-1.7B lists the claims (temperature 0, thinking off), one pass per listed claim
  gold    the true claims (the oracle: what a perfect splitter would give), one pass per claim
Per answer we also record how many claims each splitter produced and whether the numbers in the answer survived the split."""
import json, re, sys, time, urllib.request
import torch
torch.set_num_threads(4)
from transformers import AutoConfig, AutoTokenizer, AutoModelForSequenceClassification
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

SRC, OUT = sys.argv[1], sys.argv[2]
LIMIT = int(sys.argv[3]) if len(sys.argv) > 3 else None
PORT = int(sys.argv[4]) if len(sys.argv) > 4 else 8099
answers = json.load(open(SRC))[:LIMIT]
done = set()
try:
    done = {json.loads(l)["id"] for l in open(OUT)}
except FileNotFoundError:
    pass

M = "lytang/MiniCheck-RoBERTa-Large"
tok = AutoTokenizer.from_pretrained(M)
model = AutoModelForSequenceClassification.from_config(AutoConfig.from_pretrained(M)).eval()
import os
W = "models/minicheck.safetensors"  # a local copy when the download from the hub is slow
model.load_state_dict(load_file(W if os.path.exists(W) else hf_hub_download(M, "model.safetensors", revision="refs/pr/1")), strict=False)


def support(claim, ctx):
    with torch.no_grad():
        return float(model(**tok(ctx, claim, return_tensors="pt", truncation=True, max_length=512)).logits.softmax(-1)[0][1])


def rule_split(text):
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


PROMPT = ("List every separate factual claim in the answer below, one per line, each as a complete short sentence. "
          "Copy names, numbers and units exactly. Add nothing.\n\nAnswer: {a}")


def llm_split(text):
    body = json.dumps(dict(messages=[dict(role="user", content=PROMPT.format(a=text))], temperature=0, max_tokens=220,
                           chat_template_kwargs=dict(enable_thinking=False))).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", body, {"Content-Type": "application/json"})
    raw = json.load(urllib.request.urlopen(req, timeout=300))["choices"][0]["message"]["content"]
    lines = [re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", l).strip() for l in raw.splitlines()]
    return [l for l in lines if len(l) > 3], raw


def numbers(s):
    return set(re.findall(r"\d[\d,.]*\d|\d", s))


out = open(OUT, "a")
for n, a in enumerate(answers):
    if a["id"] in done:
        continue
    ctx, rec = a["context"], dict(id=a["id"])
    t = time.perf_counter(); rec["whole"] = [support(a["answer"], ctx)]; rec["whole_s"] = time.perf_counter() - t
    t = time.perf_counter(); parts = rule_split(a["answer"]); rec["rule_claims"] = parts; rec["rule"] = [support(p, ctx) for p in parts]; rec["rule_s"] = time.perf_counter() - t
    t = time.perf_counter(); lparts, raw = llm_split(a["answer"]); t_gen = time.perf_counter() - t
    t = time.perf_counter(); rec["llm_claims"] = lparts; rec["llm"] = [support(p, ctx) for p in lparts] or [1.0]; rec["llm_s"] = t_gen + time.perf_counter() - t; rec["llm_gen_s"] = t_gen
    t = time.perf_counter(); rec["gold"] = [support(p, ctx) for p in a["claims"]]; rec["gold_s"] = time.perf_counter() - t
    rec["numbers_kept_llm"] = numbers(a["answer"]) <= numbers(" ".join(lparts))
    out.write(json.dumps(rec) + "\n"); out.flush()
    f = lambda k: min(rec[k])
    print(f"{n + 1}/{len(answers)} {a['id']} {a['kind']:5s} k={a['n_claims']} bad={a['bad_type']} min whole {f('whole'):.2f} rule {f('rule'):.2f} ({len(parts)}) llm {f('llm'):.2f} ({len(lparts)}) gold {f('gold'):.2f} | llm {t_gen:.1f}s", flush=True)
print("DONE", flush=True)
