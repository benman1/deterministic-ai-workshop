"""Probe: does the probability the model gives to 'null' separate messages with a fact missing from complete ones?
Same prompt and schema as refund_extraction_run.py. For each of the four fields, reads the probability mass on tokens that start 'null'
at the position where the field's value begins (raw softmax, before grammar and sampling). Run: LIMIT=16 python null_confidence_probe.py"""
import json, math, os, subprocess, sys, time, urllib.request
from pathlib import Path
OUT = Path("data/results/44_refund_extraction")
BIN = Path("local_llm_bin/llama-b12318"); GGUF = Path("local_llm_bin/Qwen3-0.6B-Q8_0.gguf"); PORT = 18095
src = open("refund_extraction_run.py").read()
ns = {}
exec(src[src.index("DATE = {"):src.index("RULES = ")], ns)   # SCHEMA and EXTRACT, unchanged
SCHEMA, EXTRACT = ns["SCHEMA"], ns["EXTRACT"]
specs = [json.loads(l) for l in open(OUT / "specs.jsonl")]
msgs = {json.loads(l)["id"]: json.loads(l)["text"] for l in open(OUT / "messages.jsonl")}
LIMIT = int(os.environ.get("LIMIT", 16))
miss = [s for s in specs if s["omit"]][:LIMIT]; comp = [s for s in specs if not s["omit"]][:LIMIT]
env = {**os.environ, "DYLD_LIBRARY_PATH": str(BIN)}
srv = subprocess.Popen([str(BIN / "llama-server"), "-m", str(GGUF), "--host", "127.0.0.1", "--port", str(PORT), "--offline", "-np", "1", "--seed", "1", "-t", "4", "-c", "2048", "--jinja"],
                       stdout=open("/dev/null", "w"), stderr=subprocess.STDOUT, env=env)
import atexit; atexit.register(lambda: srv.poll() is None and srv.terminate())
for _ in range(120):
    try: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2); break
    except Exception: time.sleep(1)
else: raise SystemExit("server did not come up")
FIELDS = ("fare", "cancelled_by", "cancel_date", "departure_date")
def probe(m):
    body = {"messages": [{"role": "user", "content": EXTRACT.format(m=m)}], "temperature": 0, "max_tokens": 120, "cache_prompt": False, "seed": 1,
            "logprobs": True, "top_logprobs": 20,
            "response_format": {"type": "json_schema", "json_schema": {"name": "r", "strict": True, "schema": SCHEMA}}}
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    ch = json.loads(urllib.request.urlopen(r, timeout=300).read())["choices"][0]
    content, toks = ch["message"]["content"], ch["logprobs"]["content"]
    pos, res = 0, {}
    for t in toks:                      # character offset of each token in the reply
        t["_pos"] = pos; pos += len(t["token"])
    for f in FIELDS:
        k = content.find(f'"{f}"')
        if k < 0: continue
        v = content.index(":", k) + 1
        while content[v] == " ": v += 1
        for t in toks:
            if t["_pos"] <= v < t["_pos"] + len(t["token"]):
                res[f] = sum(math.exp(c["logprob"]) for c in t["top_logprobs"] if c["token"].lstrip().startswith("n"))   # mass on 'null'
                break
    return json.loads(content), res
out = []
for kind, group in (("missing", miss), ("complete", comp)):
    for s in group:
        t = time.time(); ex, p = probe(msgs[s["id"]])
        row = dict(id=s["id"], kind=kind, omit=s["omit"], p_null=p, extracted=ex); out.append(row)
        pm = p.get(s["omit"]) if s["omit"] else None
        print(f'{kind:8s} id {s["id"]:3d} omitted {str(s["omit"]):15s} p_null on omitted field {pm if pm is None else round(pm,4)} | all fields {({k: round(v,4) for k,v in p.items()})} ({time.time()-t:.1f}s)', flush=True)
        (OUT / "null_confidence_probe.json").write_text(json.dumps(out, indent=1))
srv.terminate()
