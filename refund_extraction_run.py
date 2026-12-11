"""Refund extraction probe, step 2. Two ways to get a refund outcome from 60 messy messages, on one local model (Qwen3-0.6B 8-bit, llama.cpp, schema-constrained):
  A. the model extracts four facts as typed fields, code applies the rules (decide() in refund_extraction_specs.py)
  B. the model gets the five rules and the message and answers full, partial, deny or ask
Needs data/results/44_refund_extraction/{specs,messages}.jsonl. Run: .venv/bin/python refund_extraction_run.py   (prints one line per message, flushed)"""
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path
sys.path.insert(0, ".")
import meridian
from refund_extraction_specs import decide
OUT = Path("data/results/44_refund_extraction")
BIN = Path(os.environ.get("LLAMA_DIR", "local_llm_bin/llama-b12318")); GGUF = Path(os.environ.get("GGUF", "local_llm_bin/Qwen3-0.6B-Q8_0.gguf")); PORT = 18094
specs = [json.loads(l) for l in open(OUT / "specs.jsonl")]
msgs = {json.loads(l)["id"]: json.loads(l)["text"] for l in open(OUT / "messages.jsonl")}
LIMIT = int(os.environ.get("LIMIT", len(specs)))
env = {**os.environ, "LD_LIBRARY_PATH": str(BIN), "DYLD_LIBRARY_PATH": str(BIN)}
srv = subprocess.Popen([str(BIN / "llama-server"), "-m", str(GGUF), "--host", "127.0.0.1", "--port", str(PORT), "--offline", "-np", "1", "--seed", "1", "-t", "4", "-c", "2048", "--jinja"],
                       stdout=open("/dev/null", "w"), stderr=subprocess.STDOUT, env=env)
import atexit; atexit.register(lambda: srv.poll() is None and srv.terminate())
for _ in range(90):
    try: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2); break
    except Exception: time.sleep(1)
else: raise SystemExit("server did not come up")

DATE = {"anyOf": [{"type": "string", "pattern": "^2026-[01][0-9]-[0-3][0-9]$"}, {"type": "null"}]}
SCHEMA = {"type": "object", "properties": {"fare": {"anyOf": [{"type": "string", "enum": ["standard", "flexible"]}, {"type": "null"}]},
          "cancelled_by": {"anyOf": [{"type": "string", "enum": ["customer", "airline"]}, {"type": "null"}]}, "cancel_date": DATE, "departure_date": DATE},
          "required": ["fare", "cancelled_by", "cancel_date", "departure_date"], "additionalProperties": False}
EXTRACT = ("Read the customer's message about a cancelled booking and fill in four facts. Use null for any fact the message does not state. Do not guess.\n"
           "fare: standard or flexible (the ticket type the customer says they have)\ncancelled_by: customer or airline (who cancelled the booking)\n"
           "cancel_date: the date the booking was cancelled, as YYYY-MM-DD\ndeparture_date: the date of the trip, as YYYY-MM-DD\nAll dates are in 2026 unless the message says otherwise.\n\nMessage: {m}\n /no_think")
RULES = open("data/results/26_policy_llm/prompt.txt").read().split("{case}")[0]
DIRECT = RULES + "Message from the customer: {m}\n\nAnswer with one word: full, partial or deny. If the message does not give a fact the rules need, answer ask.\n /no_think"
def call(content, schema=None, enum=None, max_tokens=120):
    body = {"messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": max_tokens, "cache_prompt": False, "seed": 1}
    sch = schema or {"type": "object", "properties": {"outcome": {"type": "string", "enum": enum}}, "required": ["outcome"], "additionalProperties": False}
    body["response_format"] = {"type": "json_schema", "json_schema": {"name": "r", "strict": True, "schema": sch}}
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=300).read())["choices"][0]["message"]["content"]

FIELDS = ("fare", "cancelled_by", "cancel_date", "departure_date")
rows = json.load(open(OUT / "results.json")) if (OUT / "results.json").exists() else []   # resume: ids already scored are kept
done = {r["id"] for r in rows}
for s in [x for x in specs[:LIMIT] if x["id"] not in done]:
    t = time.time(); m = msgs[s["id"]]
    try: ex = json.loads(call(EXTRACT.format(m=m), schema=SCHEMA))
    except Exception as e: ex = {k: None for k in FIELDS}; ex["_error"] = type(e).__name__
    t1 = time.time() - t; t = time.time()
    try: direct = json.loads(call(DIRECT.format(m=m), enum=["full", "partial", "deny", "ask"]))["outcome"]
    except Exception as e: direct = "error"
    t2 = time.time() - t
    fields_ok = {k: ex.get(k) == s["stated"][k] for k in FIELDS}
    try: a = decide({k: ex.get(k) for k in FIELDS}) if "_error" not in ex else "error"
    except ValueError: a = "ask"   # an impossible date (month 13): code rejects it and sends the message to a person
    rows.append(dict(id=s["id"], expected=s["expected"], omit=s["omit"], extracted=ex, fields_ok=fields_ok, outcome_extract=a, outcome_direct=direct, s_extract=round(t1, 2), s_direct=round(t2, 2)))
    if len(rows) % 10 == 0: (OUT / "results.json").write_text(json.dumps(rows, indent=1))
    print(f"{s['id']:3d} expected {s['expected']:7s} | extract+code {a:7s} fields {sum(fields_ok.values())}/4 ({t1:.1f}s) | prompt only {direct:7s} ({t2:.1f}s)", flush=True)
srv.terminate(); srv.wait()
W = meridian.wilson
def line(name, k, n): lo, hi = W(k, n); return f"{name}: {k} of {n} ({k/n:.1%}; Wilson 95% {lo:.3f} to {hi:.3f})"
nm = [r for r in rows if not r["omit"]]; ms = [r for r in rows if r["omit"]]
print(f"{len(rows)} messages: {len(nm)} state all four facts, {len(ms)} leave one out")
print(line("complete: every field right", sum(all(r["fields_ok"].values()) for r in nm), len(nm)))
for f in FIELDS: print(line(f"  {f} right", sum(r["fields_ok"][f] for r in nm), len(nm)))
print(line("complete: refund right, extract then code", sum(r["outcome_extract"] == r["expected"] for r in nm), len(nm)))
print(line("complete: refund right, rules in the prompt", sum(r["outcome_direct"] == r["expected"] for r in nm), len(nm)))
print(line("complete: always 'full' (baseline)", sum(r["expected"] == "full" for r in nm), len(nm)))
print(line("leave one out: model answered null for the missing field", sum(r["extracted"].get(r["omit"]) is None for r in ms), len(ms)))
print(line("leave one out: sent to a person by code", sum(r["outcome_extract"] == "ask" for r in ms), len(ms)))
print(line("leave one out: prompt only answered ask", sum(r["outcome_direct"] == "ask" for r in ms), len(ms)))
print("median seconds per message: extraction", sorted(r["s_extract"] for r in rows)[len(rows) // 2], "| prompt only", sorted(r["s_direct"] for r in rows)[len(rows) // 2])
(OUT / "results.json").write_text(json.dumps(rows, indent=1))
