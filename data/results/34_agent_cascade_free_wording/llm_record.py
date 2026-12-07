"""Probe 34 step 4 (copy of probe 31's llm_record.py, same prompts): record the large model's answer to every decision it could be asked on the test split (one call per decision, a closed
label list, temperature left at the service default). The cascade arms and the LLM-only arm replay these answers. Resumable.
Run: python -u llm_record.py [limit] [workers]. The calls go to a hosted model through the Claude Code command line (`claude -p`)
from an empty working directory with no tools, no skills and no project settings; the messages are synthetic."""
import json, subprocess, sys, time, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None; WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 4
OUT = Path("llm_answers.jsonl")
PROMPT = dict(
 reason=("A customer wrote to a travel company asking for a refund. Decide who cancelled the trip. Answer airline if the message says the airline or carrier "
         "cancelled, dropped or stopped operating the flight. Answer customer if the customer is choosing to cancel for their own reasons, including when the "
         "airline only delayed or retimed the flight. Answer not_stated if the message gives no reason. Reply with exactly one of: airline, customer, not_stated.\n\nMessage: {m}"),
 ref=("The customer's message mentions two booking references. Which one does the customer want refunded: the one mentioned first in the text or the one "
      "mentioned second? Reply with exactly one word: first or second.\n\nMessage: {m}"),
 conflict=("Does the customer say that the travel date or departure date on their booking is wrong or does not match their flight? Reply with exactly one word: yes or no.\n\nMessage: {m}"))
LABELS = dict(reason={"airline", "customer", "not_stated"}, ref={"first", "second"}, conflict={"yes", "no"})
SYSTEM = "You are a classifier inside a customer-service system. Reply with the label only, one word, no punctuation."
D = json.load(open("scenarios.json"))["test"]   # probe 34: the free-wording messages
done = {(j["id"], j["decision"]) for j in map(json.loads, OUT.read_text().splitlines())} if OUT.exists() else set()
jobs = [(r["id"], d, r["text"]) for r in D for d in ("ref", "conflict", "reason") if (d != "ref" or r["two"]) and (r["id"], d) not in done]
if LIMIT: jobs = jobs[:LIMIT]
scratch = tempfile.mkdtemp(prefix="llm_empty_")

def ask(job):
    sid, d, text = job; t = time.time()
    p = subprocess.run(["claude", "-p", "--model", "haiku", "--tools", "", "--no-session-persistence", "--disable-slash-commands", "--strict-mcp-config",
                        "--setting-sources", "", "--system-prompt", SYSTEM, "--output-format", "json"], input=PROMPT[d].format(m=text), capture_output=True, text=True, cwd=scratch, timeout=120)
    try:
        j = json.loads(p.stdout); raw = (j.get("result") or "").strip().lower().strip(".")
        return dict(id=sid, decision=d, raw=raw, answer=raw if raw in LABELS[d] else None, cost_usd=j.get("total_cost_usd"), model=list((j.get("modelUsage") or {}).keys()),
                    seconds=round(time.time() - t, 2), input_tokens=(j.get("usage") or {}).get("input_tokens"), output_tokens=(j.get("usage") or {}).get("output_tokens"))
    except Exception as e:
        return dict(id=sid, decision=d, raw=None, answer=None, error=repr(e)[:120], stdout=p.stdout[:150], seconds=round(time.time() - t, 2))

n = 0; bad = 0
with OUT.open("a") as f, ThreadPoolExecutor(WORKERS) as ex:
    for res in ex.map(ask, jobs):
        f.write(json.dumps(res) + "\n"); f.flush(); n += 1; bad += res["answer"] is None
        print(f"{n}/{len(jobs)} {res['id']} {res['decision']} -> {res['raw']} ({res['seconds']} s) unparsed so far {bad}", flush=True)
print("RECORD DONE", flush=True)
