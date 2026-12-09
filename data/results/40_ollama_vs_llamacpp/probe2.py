import json, sys, time, urllib.request
N = int(sys.argv[1])
ENUM = {"type":"object","properties":{"outcome":{"enum":["full","partial","deny"]}},"required":["outcome"],"additionalProperties":False}
BIG = {"type":"object","properties":{
  "outcome":{"enum":["full","partial","deny"]},
  "rules_used":{"type":"array","items":{"enum":["R1","R2","R3","R4","R5"]},"minItems":1,"maxItems":3},
  "refund_percent":{"type":"integer","minimum":0,"maximum":100},
  "reason":{"type":"string","maxLength":160},
  "needs_review":{"type":"boolean"}},
  "required":["outcome","rules_used","refund_percent","reason","needs_review"],"additionalProperties":False}
HARD = {"type":"object","properties":{
  "booking_ref":{"type":"string","pattern":"^[A-Z]{2}[0-9]{6}$"},
  "decision":{"anyOf":[{"type":"object","properties":{"outcome":{"enum":["full"]},"amount_gbp":{"type":"number"}},"required":["outcome","amount_gbp"]},{"type":"object","properties":{"outcome":{"enum":["partial","deny"]},"reason":{"type":"string","maxLength":300}},"required":["outcome","reason"]}]},
  "checks":{"type":"array","maxItems":5,"items":{"type":"object","properties":{"rule":{"enum":["R1","R2","R3","R4","R5"]},"applies":{"type":"boolean"},"note":{"type":"string","maxLength":60}},"required":["rule","applies","note"]}}},
  "required":["booking_ref","decision","checks"]}
RULES = "A travel company decides refunds for cancelled bookings with these rules:\n- R1 airline cancelled: refund in full\n- R2 flexible fare, 2+ days out: refund in full\n- R3 standard fare, 14+ days out: refund in full\n- R4 standard fare, 2 to 13 days out: half\n- R5 under 2 days out, customer cancelled: none\n\n"
CASES = [(60,0),(1,0),(2,1),(13,0),(14,0),(5,0)]
def prompt(c, big):
    d,f = c
    q = "The customer cancelled a %s fare booking %d days before departure.\n\n" % ("flexible" if f else "standard", d)
    if big=="hard": return RULES + q + "Reply as JSON with booking_ref (two capital letters and six digits, invent one), decision (an object with outcome, and amount_gbp for full or reason for partial or deny), and checks (one entry per rule with rule, applies and note)."
    if big: return RULES + q + "Reply as JSON with keys outcome (full, partial or deny), rules_used (list of rule ids), refund_percent, reason (one sentence) and needs_review (true or false)."
    return RULES + q + "Reply as JSON with the key outcome (full, partial or deny)."
def post(url, body):
    r=urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type":"application/json"})
    t=time.time(); o=json.load(urllib.request.urlopen(r, timeout=600)); return o, time.time()-t
def llama(port, p, schema):
    b={"messages":[{"role":"user","content":p}],"temperature":0,"max_tokens":300,"chat_template_kwargs":{"enable_thinking":False}}
    if schema: b["response_format"]={"type":"json_schema","json_schema":{"name":"o","schema":schema,"strict":True}}
    o,s=post("http://127.0.0.1:%d/v1/chat/completions"%port,b)
    t=o["timings"]; return o["choices"][0]["message"]["content"], o["usage"]["completion_tokens"], t["predicted_per_second"], s
def ollama(p, schema):
    b={"model":"q06","messages":[{"role":"user","content":p}],"stream":False,"think":False,"options":{"temperature":0,"num_predict":300,"num_ctx":2048}}
    if schema: b["format"]=schema
    o,s=post("http://127.0.0.1:18081/api/chat",b)
    return o["message"]["content"], o["eval_count"], o["eval_count"]/(o["eval_duration"]/1e9), s
ENG={"llama.cpp b12318":lambda p,sc:llama(18080,p,sc),"llama.cpp b13101":lambda p,sc:llama(18082,p,sc),"ollama 0.32.15":ollama}
for sname,schema,big in (("free text",None,True),("enum schema",ENUM,False),("big schema",BIG,True),("hard schema",HARD,"hard")):
    for eng,fn in ENG.items():
        for i in range(N):
            txt,n,tps,s=fn(prompt(CASES[i%len(CASES)],big),schema)
            ok=None
            if schema:
                try: json.loads(txt); ok=True
                except Exception: ok=False
            print(f"{sname:12s} {eng:17s} i={i} tokens={n} gen_tok_per_s={tps:.1f} wall={s:.2f}s valid={ok}",flush=True)
