"""Probe 32 step 3: label each non-refusal answer. Unanswerable questions: every non-refusal answer is bad by construction. Answerable questions: Claude Haiku
(`claude -p`, empty working directory, no tools) sees the question, the gold document text and the answer and says correct or incorrect.
Run from this directory: python -u judge.py [workers] -> labels.jsonl (resumable)"""
import json, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
W = int(sys.argv[1]) if len(sys.argv) > 1 else 3
Q = {q["id"]: q for q in json.load(open("questions.json"))}; P = json.load(open("passages.json")); A = [json.loads(l) for l in open("answers.jsonl")]
OUT = Path("labels.jsonl"); done = {j["id"] for j in map(json.loads, OUT.read_text().splitlines())} if OUT.exists() else set()
PROMPT = ("A customer asked a travel company a question. An assistant answered. Decide whether the answer is correct according to the company's document.\n\nDocument:\n{d}\n\nQuestion: {q}\n\nAnswer: {a}\n\n"
          "Reply with exactly one word: correct if the answer is consistent with the document and gives the information asked for; incorrect if it states anything the document contradicts or does not say, "
          "gives a wrong value, or does not answer the question asked.")
scratch = tempfile.mkdtemp(prefix="judge_empty_")
def lab(a):
    q = Q[a["id"]]
    if a["refusal"]: return dict(id=a["id"], label="refusal", by="rule")
    if q["kind"].endswith("unanswerable"): return dict(id=a["id"], label="bad", by="construction")
    d = "\n\n".join(P[g] for g in q["gold"]); t = time.time()
    p = subprocess.run(["claude", "-p", "--model", "haiku", "--tools", "", "--no-session-persistence", "--disable-slash-commands", "--strict-mcp-config", "--setting-sources", "", "--system-prompt",
                        "You are a strict grader. Reply with one word.", "--output-format", "json"], input=PROMPT.format(d=d, q=q["question"], a=a["answer"]), capture_output=True, text=True, cwd=scratch, timeout=120)
    try:
        r = (json.loads(p.stdout).get("result") or "").strip().lower().strip(".")
        return dict(id=a["id"], label=("good" if r == "correct" else "bad" if r == "incorrect" else None), by="haiku", raw=r, seconds=round(time.time() - t, 1))
    except Exception as e: return dict(id=a["id"], label=None, by="haiku", error=repr(e)[:100])
jobs = [a for a in A if a["id"] not in done]
with OUT.open("a") as f, ThreadPoolExecutor(W) as ex:
    for r in ex.map(lab, jobs):
        f.write(json.dumps(r) + "\n"); f.flush(); print(r["id"], r["label"], r["by"], flush=True)
print("JUDGE DONE", flush=True)
