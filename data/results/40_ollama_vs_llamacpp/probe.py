import json, sys, time, urllib.request
N = int(sys.argv[1])
CASES = [(60,0,0),(1,0,0),(2,1,0),(13,0,0),(14,0,0),(5,0,0),(30,1,0),(0,0,0),(10,1,0),(45,0,0),(2,0,0),(13,1,0)]
SCHEMA = {"type":"object","properties":{"outcome":{"enum":["full","partial","deny"]}},"required":["outcome"],"additionalProperties":False}
RULES = "A travel company decides refunds for cancelled bookings with these rules:\n- R1 airline cancelled: refund in full\n- R2 flexible fare, 2+ days out: refund in full\n- R3 standard fare, 14+ days out: refund in full\n- R4 standard fare, 2 to 13 days out: half\n- R5 under 2 days out, customer cancelled: none\nOutcomes: full is a full refund, partial is half the fare, deny is no refund.\n\n"
def prompt(c):
    d,f,a = c
    return RULES + "The customer cancelled a %s fare booking %d days before departure.\n\nAnswer with the outcome." % ("flexible" if f else "standard", d)
def post(url, body):
    t=time.time(); r=urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type":"application/json"})
    out=json.load(urllib.request.urlopen(r, timeout=300)); return out, time.time()-t
def llama(p):
    o,s = post("http://127.0.0.1:18080/v1/chat/completions", {"messages":[{"role":"user","content":p}],"temperature":0,"max_tokens":64,"chat_template_kwargs":{"enable_thinking":False},
        "response_format":{"type":"json_schema","json_schema":{"name":"o","schema":SCHEMA,"strict":True}}})
    return o["choices"][0]["message"]["content"], s, o["usage"]["completion_tokens"], o.get("timings",{}).get("predicted_per_second")
def ollama(p):
    o,s = post("http://127.0.0.1:18081/api/chat", {"model":"q06","messages":[{"role":"user","content":p}],"stream":False,"think":False,"format":SCHEMA,"options":{"temperature":0,"num_predict":64,"num_ctx":2048}})
    tps = o["eval_count"]/(o["eval_duration"]/1e9) if o.get("eval_duration") else None
    return o["message"]["content"], s, o["eval_count"], tps
for eng,fn in (("llama.cpp",llama),("ollama",ollama)):
    for i in range(N):
        c = CASES[i % len(CASES)]
        txt,s,n,tps = fn(prompt(c))
        try: ok = json.loads(txt)["outcome"] in ("full","partial","deny")
        except Exception: ok = False
        print(f"{eng:10s} case {i} {c} valid={ok} reply={txt.strip()[:40]!r} wall={s:.2f}s tokens={n} gen_tok_per_s={tps and round(tps,1)}", flush=True)
