"""Record the hosted model's answer for test-sample utterances. Resumable. Run: python -u llm_record.py LANG LIMIT WORKERS
Calls go through the Claude Code command line (claude -p --model haiku) from an empty working directory with no tools, skills or project settings."""
import json, subprocess, sys, time, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
H = Path(__file__).parent
LANG = sys.argv[1]; LIMIT = int(sys.argv[2]); WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 4
D = json.loads((H / "data.json").read_text()); INTENTS = D["intents"]; ALLOWED = set(INTENTS)
OUT = H / "llm_answers.jsonl"
SYSTEM = "You are an intent classifier for a voice assistant. Reply with the intent label only, exactly as written in the list, no punctuation, no explanation."
PROMPT = "Classify the user's request into exactly one of these intents:\n" + ", ".join(INTENTS) + "\n\nRequest: {u}"
done = {(j["lang"], j["id"]) for j in map(json.loads, OUT.read_text().splitlines())} if OUT.exists() else set()
jobs = [(LANG, i, u) for i, u, _ in D[LANG]["test"] if (LANG, i) not in done][:LIMIT]
scratch = tempfile.mkdtemp(prefix="llm_empty_")

def ask(job):
    lang, i, u = job; t = time.time()
    p = subprocess.run(["claude", "-p", "--model", "haiku", "--tools", "", "--no-session-persistence", "--disable-slash-commands",
                        "--strict-mcp-config", "--setting-sources", "", "--system-prompt", SYSTEM, "--output-format", "json"],
                       input=PROMPT.format(u=u), capture_output=True, text=True, cwd=scratch, timeout=180)
    try:
        j = json.loads(p.stdout); raw = (j.get("result") or "").strip().lower().strip(".`\"' ")
        return dict(lang=lang, id=i, raw=raw, answer=raw if raw in ALLOWED else None, cost_usd=j.get("total_cost_usd"),
                    model=list((j.get("modelUsage") or {}).keys()), seconds=round(time.time() - t, 2),
                    input_tokens=(j.get("usage") or {}).get("input_tokens"), output_tokens=(j.get("usage") or {}).get("output_tokens"))
    except Exception as e:
        return dict(lang=lang, id=i, raw=None, answer=None, error=repr(e)[:120], stdout=p.stdout[:150], seconds=round(time.time() - t, 2))

truth = {(LANG, i): y for i, _, y in D[LANG]["test"]}
n = ok = bad = 0; cost = 0.0
with OUT.open("a") as f, ThreadPoolExecutor(WORKERS) as ex:
    for res in ex.map(ask, jobs):
        f.write(json.dumps(res, ensure_ascii=False) + "\n"); f.flush(); n += 1
        ok += res["answer"] == truth[(LANG, res["id"])]; bad += res["answer"] is None; cost += res.get("cost_usd") or 0
        print(f"{LANG} {n}/{len(jobs)} id={res['id']} -> {res['raw']} (true {truth[(LANG, res['id'])]}) {res['seconds']} s | right {ok}/{n} invalid {bad} cost ${cost:.4f}", flush=True)
