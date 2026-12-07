"""Probe 33 step 1: the second writer (Claude Haiku through `claude -p`, empty working directory, no tools) words each round-1 claim group in three styles.
Run from this directory: python -u write_answers.py [limit] [workers]  ->  written.jsonl (resumable)"""
import json, re, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None; WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 4
A = [a for a in json.load(open("../29_claim_splitting/answers.json")) if a["round"] == 1 and a["kind"] == "clean"]
OUT = Path("written.jsonl")
STYLE = dict(
 paraphrase="Write the answer in your own words, in a natural customer-service voice. Use any order, and you may join claims into longer sentences.",
 pronoun=("Write one sentence per fact. Every sentence after the first must start with a word that refers back (\"It\", \"Its\", \"That\", \"This\", \"Those\", \"These\", \"They\" or \"The latter\") and refer back to something already named using a pronoun or a short reference "
          "such as \"it\", \"that fare\", \"this package\", \"the latter\" or \"those\", instead of repeating the name, so that no later sentence makes sense on its own."),
 implied=("Do not state any claim as a plain standalone sentence. Fold each claim into advice, a consequence or a condition (for example \"you will want to have paid in full "
          "before the date, which is N weeks out\"), while keeping each claim's exact numbers, units and conditions.")
)
PROMPT = ("You write the reply a travel company's support assistant gives a customer. The reply must convey exactly the following facts, no more and no fewer, with every number, unit and condition unchanged.\n\n"
          "Facts:\n{facts}\n\n{style}\n\nNo greeting, no sign-off, no offer of further help and no advice beyond the facts: every sentence must carry one of the facts. Return only JSON with two keys: \"answer\" (the reply, plain text, no markdown) and \"claims\" (a list with one entry per fact, in the same order, "
          "each entry a complete self-contained sentence that names its subject in full, with no pronouns).")
done = {(j["group"], j["style"]) for j in map(json.loads, OUT.read_text().splitlines())} if OUT.exists() else set()
jobs = [(a, s) for a in A for s in STYLE if (a["group"], s) not in done][:LIMIT or None]
scratch = tempfile.mkdtemp(prefix="writer_empty_")
REF = re.compile(r"^(It|Its|That|This|Those|These|They|Their|The latter|The former)\b")
def pronoun_ok(ans, n):
    sents = [x for x in re.split(r"(?<=[.!?])\s+", ans.strip()) if x]
    return len(sents) == n and all(REF.match(x) for x in sents[1:])
nums = lambda s: set(re.findall(r"\d[\d,.]*\d|\d", s))
def one(a, s):
    p = subprocess.run(["claude", "-p", "--model", "haiku", "--tools", "", "--no-session-persistence", "--disable-slash-commands", "--strict-mcp-config", "--setting-sources", "",
                        "--system-prompt", "You are a careful copywriter. Reply with the JSON object only.", "--output-format", "json"],
                       input=PROMPT.format(facts="\n".join(f"{i+1}. {c}" for i, c in enumerate(a["claims"])), style=STYLE[s]), capture_output=True, text=True, cwd=scratch, timeout=180)
    j = json.loads(p.stdout); raw = (j.get("result") or "").strip(); raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.M).strip()
    d = json.loads(raw); return d["answer"].strip(), [c.strip() for c in d["claims"]], j.get("total_cost_usd")
def ask(job):
    a, s = job; t = time.time(); err = None
    for attempt in (1, 2):
        try:
            ans, cl, cost = one(a, s)
            ok = len(cl) == len(a["claims"]) and all(nums(c) <= nums(ans) for c in cl) and all(nums(o) <= nums(c) for o, c in zip(a["claims"], cl))
            if s == "pronoun" and not pronoun_ok(ans, len(a["claims"])): ok = False
            if s == "implied" and re.search(r"thank|please|reply|get in touch|contact us|happy to help", ans, re.I): ok = False
            if ok: return dict(group=a["group"], style=s, answer=ans, claims=cl, ok=True, attempts=attempt, cost_usd=cost, seconds=round(time.time() - t, 1))
            err = "number, claim-count or style check failed"
        except Exception as e: err = repr(e)[:150]
    return dict(group=a["group"], style=s, answer=None, claims=None, ok=False, attempts=2, error=err, seconds=round(time.time() - t, 1))
n = bad = 0
with OUT.open("a") as f, ThreadPoolExecutor(WORKERS) as ex:
    for r in ex.map(lambda j: ask(j), jobs):
        f.write(json.dumps(r) + "\n"); f.flush(); n += 1; bad += not r["ok"]
        print(f"{n}/{len(jobs)} g{r['group']:02d} {r['style']:10s} ok={r['ok']} attempts={r['attempts']} dropped so far {bad} | {(r['answer'] or r.get('error',''))[:110]}", flush=True)
print("WRITE DONE", flush=True)
