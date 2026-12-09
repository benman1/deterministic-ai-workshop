import json, subprocess, time, urllib.request, sys, os
D = os.path.dirname(os.path.abspath(__file__))
PORT = 18081
srv = subprocess.Popen([f"{D}/llama-b12318/llama-server", "-m", f"{D}/Qwen3-0.6B-Q8_0.gguf", "--host", "127.0.0.1", "--port", str(PORT),
    "--offline", "-np", "1", "--seed", "1", "-t", "2", "-c", "1024", "--jinja"], stdout=open(f"{D}/server.log", "w"), stderr=subprocess.STDOUT)
print("server pid", srv.pid, flush=True)
def post(body):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=300).read())
try:
    for i in range(60):
        try: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2); break
        except Exception: time.sleep(2)
    else: print("server did not come up", flush=True); sys.exit(1)
    print("up after ~", 2 * i, "s", flush=True)
    routes = ["refund", "booking_change", "complaint", "baggage", "visa", "payment", "info", "other"]
    schema = {"type": "object", "properties": {"route": {"type": "string", "enum": routes}}, "required": ["route"], "additionalProperties": False}
    msgs = ["My flight was cancelled, I want my money back.", "Can I move my hotel booking to next week?", "The guide was rude and late.",
            "Do I need a visa for Kenya?", "My suitcase never arrived in Lisbon."]
    out = {}
    for rep in (1, 2):
        for m in msgs:
            t = time.time()
            r = post({"messages": [{"role": "user", "content": f"Classify this travel message into one route.\nMessage: {m} /no_think"}],
                      "temperature": 0, "max_tokens": 24, "cache_prompt": False, "seed": 1,
                      "response_format": {"type": "json_schema", "json_schema": {"name": "r", "strict": True, "schema": schema}}})
            txt = r["choices"][0]["message"]["content"]; dt = time.time() - t
            ok = json.loads(txt)["route"] in routes
            out.setdefault(m, []).append(txt)
            print(f"rep{rep} {dt:5.1f}s parsed={ok} route={json.loads(txt)['route']:<15} for: {m[:40]}", flush=True)
    print("identical across repeats:", sum(len(set(v)) == 1 for v in out.values()), "of", len(out), flush=True)
finally:
    srv.terminate(); srv.wait(); print("server stopped", flush=True)
