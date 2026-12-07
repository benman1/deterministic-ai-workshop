"""Probe 32 step 1 (runs on the Hetzner box): Qwen3-1.7B answers each question from its top reranked passage. Needs llama-server on 127.0.0.1:8099.
usage: python -u gen_answers.py questions.json passages.json OUT.jsonl [limit]"""
import json, sys, time, urllib.request
Q = json.load(open(sys.argv[1])); P = json.load(open(sys.argv[2])); OUT = sys.argv[3]; LIMIT = int(sys.argv[4]) if len(sys.argv) > 4 else None
Q = [q for q in Q if q["kind"] != "agent_only"][:LIMIT]
done = set()
try: done = {json.loads(l)["id"] for l in open(OUT)}
except FileNotFoundError: pass
PROMPT = ("Answer the question using only the passage below, in one or two sentences. If the passage does not contain the answer, reply exactly: The documents do not say.\n\n"
          "Passage:\n{p}\n\nQuestion: {q}")
for q in Q:
    if q["id"] in done: continue
    t = time.time()
    body = json.dumps(dict(messages=[dict(role="user", content=PROMPT.format(p=P[q["top"]], q=q["question"]))], temperature=0, max_tokens=160, chat_template_kwargs=dict(enable_thinking=False))).encode()
    req = urllib.request.Request("http://127.0.0.1:8099/v1/chat/completions", body, {"Content-Type": "application/json"})
    a = json.load(urllib.request.urlopen(req, timeout=300))["choices"][0]["message"]["content"].strip()
    rec = dict(id=q["id"], answer=a, seconds=time.time() - t, refusal=a.rstrip(".").lower() == "the documents do not say")
    open(OUT, "a").write(json.dumps(rec) + "\n"); print(q["id"], q["kind"], f"{rec['seconds']:.1f}s", "REFUSAL" if rec["refusal"] else a[:90], flush=True)
