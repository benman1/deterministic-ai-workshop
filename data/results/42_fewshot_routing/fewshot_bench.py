"""FEW-SHOT variant (probe 42). usage: python3 fewshot_bench.py MODEL.gguf threads shots stride. Examples from shots.json, 2 per route, first SHOTS used.
Slow-tier accuracy and latency on the 200 Meridian test messages, one GGUF at a time, schema-constrained output.
usage: python3 accuracy_bench.py MODEL.gguf [threads] [limit]"""
import json, subprocess, time, urllib.request, sys, os, statistics
D = os.path.dirname(os.path.abspath(__file__)); model = sys.argv[1]; thr = sys.argv[2] if len(sys.argv) > 2 else "4"
shots = int(sys.argv[3]); stride = int(sys.argv[4]); limit = 200
PORT = 18092; data = json.load(open(f"{D}/triage_test.json")); routes = data["routes"]; menu = data["menu"]
log = open(f"{D}/server_fs{shots}_{os.path.basename(model)}.log", "w")
srv = subprocess.Popen([f"{D}/llama-b12318/llama-server", "-m", f"{D}/{model}", "--host", "127.0.0.1", "--port", str(PORT), "--offline",
    "-np", "1", "--seed", "1", "-t", thr, "-c", "1024", "--jinja"], stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "LD_LIBRARY_PATH": f"{D}/llama-b12318"})
def post(body):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=300).read())
schema = {"type": "object", "properties": {"route": {"type": "string", "enum": routes}}, "required": ["route"], "additionalProperties": False}
try:
    for i in range(90):
        try: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2); break
        except Exception: time.sleep(2)
    else: print("server did not come up", flush=True); sys.exit(1)
    ok = 0; ms = []; preds = {}; ptok = []; n = 0; nfail = 0
    SH = json.load(open(f"{D}/shots.json")); import random; rr = random.Random(0)
    exs = [(t, c) for c in routes for t in SH[c][:shots]]; rr.shuffle(exs)
    block = "".join(f"Message: {t}\nAnswer: {c}\n\n" for t, c in exs)
    for k, r in enumerate(data["test"][::stride]):
        content = f"Route this customer message from a travel company to exactly one team.\nTeams:\n{menu}\n\n" + (f"Examples:\n{block}" if shots else "") + f"Message: {r['text']}\n\nAnswer with the team name only." + (" /no_think" if "Qwen" in model else "")
        t = time.time()
        resp = post({"messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": 32, "cache_prompt": False, "seed": 1,
                     "response_format": {"type": "json_schema", "json_schema": {"name": "r", "strict": True, "schema": schema}}})
        dt = (time.time() - t) * 1000; ms.append(dt)
        try: pred = json.loads(resp["choices"][0]["message"]["content"])["route"]
        except Exception: pred = "PARSE_FAIL"; nfail += 1
        preds[r["id"]] = pred
        ptok.append(resp["usage"]["prompt_tokens"]); ok += pred == r["label"]; n += 1
        print(f"{k+1:3d} {dt:7.0f} ms  correct so far {ok}/{n}  pred={pred:<20} true={r['label']}", flush=True)
    ms.sort()
    print(json.dumps({"model": model, "threads": thr, "n": n, "correct": ok, "acc": ok / n, "median_ms": statistics.median(ms), "p95_ms": ms[int(0.95 * (n - 1))],
                      "prompt_tokens_median": statistics.median(ptok), "parse_failures": nfail}), flush=True)
    json.dump(preds, open(f"{D}/preds_fs{shots}_{os.path.basename(model)}.json", "w"))
finally:
    srv.terminate(); srv.wait()
