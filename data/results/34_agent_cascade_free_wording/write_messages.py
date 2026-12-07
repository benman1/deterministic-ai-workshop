"""Probe 34 step 1: the second writer (Claude Haiku through `claude -p`, empty working directory, no tools) words each scenario's customer message in free wording.
Run from this directory: python -u write_messages.py [limit] [workers] -> messages.jsonl (resumable)"""
import json, random, re, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 400; WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 4
S = json.load(open("../31_agent_step_cascade/confirm/scenarios.json"))["test"][:400]
OUT = Path("messages.jsonl"); rng = random.Random(34)
VOICES = ["terse, two or three short lines", "annoyed and a little rude", "polite and long, with some background about the trip", "chatty, with an aside that has nothing to do with the booking",
          "non-native English with a few grammar slips", "lowercase with a couple of typos, typed on a phone", "formal, like an email from a business traveller"]
VOICE = {s["id"]: VOICES[rng.randrange(len(VOICES))] for s in S}
REASON = {"airline": "The airline (or carrier) cancelled the flight or stopped operating it. Say so in your own words, without copying the phrase 'the airline cancelled'.",
          "customer": "The customer is cancelling for their own reasons (pick one: illness, plans changed, work, family, a change of mind, a visa problem). The customer's own choice must be clear.",
          "not_stated": "The customer gives NO reason at all for the refund. Do not hint at why."}
PROMPT = ("Write the message a customer sends to a travel company's support line. Return only the message text, nothing else.\n\nFacts that must be in the message:\n{refs}\n{reason}\n{conflict}\n\nVoice: {voice}. "
          "Do not use the words 'booking reference'. Keep it under 90 words.")
def spec(s):
    if s["two"]:
        a, b = s["order"]; tgt = a if s["gold"]["ref"] == "first" else b
        refs = f"- The customer has two bookings, {a} and {b}. Mention {a} first and {b} second. The customer wants {tgt} refunded and the other left alone. Write both references exactly as given."
    else:
        refs = f"- The customer has one booking, {s['order'][0]}. Write the reference exactly as given."
    return PROMPT.format(refs=refs, reason="- " + REASON[s["gold"]["reason"]], conflict="- The customer also says the travel date on the booking is wrong or does not match their flight." if s["gold"]["conflict"] == "yes" else "- The customer does not say anything about a wrong date.", voice=VOICE[s["id"]])
def ok(s, t):
    pos = [t.find(r) for r in s["order"]]
    return all(p >= 0 for p in pos) and pos == sorted(pos) and all(t.count(r) >= 1 for r in s["order"])
scratch = tempfile.mkdtemp(prefix="msg_empty_")
done = {j["id"] for j in map(json.loads, OUT.read_text().splitlines())} if OUT.exists() else set()
jobs = [s for s in S if s["id"] not in done][:LIMIT]
def ask(s):
    t0 = time.time(); err = None
    for attempt in (1, 2):
        p = subprocess.run(["claude", "-p", "--model", "haiku", "--tools", "", "--no-session-persistence", "--disable-slash-commands", "--strict-mcp-config", "--setting-sources", "",
                            "--system-prompt", "You write realistic customer messages. Reply with the message text only.", "--output-format", "json"], input=spec(s), capture_output=True, text=True, cwd=scratch, timeout=120)
        try:
            j = json.loads(p.stdout); t = (j.get("result") or "").strip().strip('"')
            if ok(s, t): return dict(id=s["id"], text=t, voice=VOICE[s["id"]], ok=True, attempts=attempt, cost_usd=j.get("total_cost_usd"), seconds=round(time.time() - t0, 1))
            err = "reference check failed"
        except Exception as e: err = repr(e)[:120]
    return dict(id=s["id"], text=None, voice=VOICE[s["id"]], ok=False, attempts=2, error=err, seconds=round(time.time() - t0, 1))
n = bad = 0
with OUT.open("a") as f, ThreadPoolExecutor(WORKERS) as ex:
    for r in ex.map(ask, jobs):
        f.write(json.dumps(r) + "\n"); f.flush(); n += 1; bad += not r["ok"]
        print(f"{n}/{len(jobs)} {r['id']} ok={r['ok']} dropped so far {bad} | {(r['text'] or r.get('error',''))[:120]}", flush=True)
print("WRITE DONE", flush=True)
