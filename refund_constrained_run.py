"""Does constrained generation lift accuracy on the one-word refund test (slide: 'Told the five refund rules, both small models answered full')?
Same 150 bookings (ids 0 to 149 of data/results/26_policy_llm/cases.jsonl), same prompt.txt, Qwen3-0.6B 8-bit on llama.cpp. The reply is forced by a grammar to be exactly full, partial or deny.
Run: .venv/bin/python refund_constrained_run.py   (one line per booking, flushed)"""
import json, os, subprocess, sys, time, urllib.request
from collections import Counter
from pathlib import Path
sys.path.insert(0, "."); import meridian
D = Path("data/results/26_policy_llm"); OUT = Path("data/results/44_refund_extraction")
cases = [json.loads(l) for l in open(D / "cases.jsonl")][:int(os.environ.get("LIMIT", 150))]
PROMPT = (D / "prompt.txt").read_text()
BIN = Path(os.environ.get("LLAMA_DIR", "local_llm_bin/llama-b12318")); GGUF = Path(os.environ.get("GGUF", "local_llm_bin/Qwen3-0.6B-Q8_0.gguf")); PORT = 18095
env = {**os.environ, "LD_LIBRARY_PATH": str(BIN), "DYLD_LIBRARY_PATH": str(BIN)}
srv = subprocess.Popen([str(BIN / "llama-server"), "-m", str(GGUF), "--host", "127.0.0.1", "--port", str(PORT), "--offline", "-np", "1", "--seed", "1", "-t", "4", "-c", "1024", "--jinja"],
                       stdout=open("/dev/null", "w"), stderr=subprocess.STDOUT, env=env)
import atexit; atexit.register(lambda: srv.poll() is None and srv.terminate())
for _ in range(90):
    try: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2); break
    except Exception: time.sleep(1)
else: raise SystemExit("server did not come up")
GRAMMAR = 'root ::= "full" | "partial" | "deny"'
def ask(case, constrained):
    body = {"messages": [{"role": "user", "content": PROMPT.replace("{case}", case["case_text"]) + " /no_think"}], "temperature": 0, "max_tokens": 32, "cache_prompt": False, "seed": 1}
    if constrained: body["grammar"] = GRAMMAR
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=300).read())["choices"][0]["message"]["content"].strip().lower()
rows = []
for c in cases:
    t = time.time(); free = ask(c, False); con = ask(c, True)
    first = next((w for w in ("full", "partial", "deny") if free.startswith(w)), None) or next((w for w in free.replace(".", " ").split() if w in ("full", "partial", "deny")), None)
    rows.append(dict(id=c["id"], plain=c["plain"], free=free, free_word=first, constrained=con))
    print(f"{c['id']:3d} plain {c['plain']:7s} | free: {first!s:7s} | grammar: {con:7s} ({time.time()-t:.1f}s)", flush=True)
srv.terminate(); srv.wait()
(OUT / "constrained_results.json").write_text(json.dumps(rows, indent=1))
n = len(rows); W = meridian.wilson
def line(name, k): lo, hi = W(k, n); return f"{name}: {k} of {n} ({k/n:.1%}; Wilson 95% {lo:.3f} to {hi:.3f})"
print(line("free reply, first outcome word", sum(r["free_word"] == r["plain"] for r in rows)))
print(line("grammar-constrained reply", sum(r["constrained"] == r["plain"] for r in rows)))
print(line("always full", sum(r["plain"] == "full" for r in rows)))
hard = [r for r in rows if r["plain"] != "full"]
print(f"the {len(hard)} bookings that need partial or deny: free {sum(r['free_word']==r['plain'] for r in hard)}, grammar {sum(r['constrained']==r['plain'] for r in hard)}")
print("replies the grammar changed:", sum(r["free_word"] != r["constrained"] for r in rows), "| replies with no outcome word in the free run:", sum(r["free_word"] is None for r in rows))
print("grammar replies:", dict(Counter(r["constrained"] for r in rows)))
