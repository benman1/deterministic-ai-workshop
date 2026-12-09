import json, sys, time, urllib.request
N=int(sys.argv[1])
G_ENUM = 'root ::= "{" ws "\\"outcome\\"" ws ":" ws ("\\"full\\"" | "\\"partial\\"" | "\\"deny\\"") ws "}"\nws ::= [ \\t\\n]*\n'
G_BIG = r'''root ::= "{" ws "\"outcome\"" ws ":" ws outcome "," ws "\"rules_used\"" ws ":" ws rules "," ws "\"refund_percent\"" ws ":" ws pct "," ws "\"reason\"" ws ":" ws text "," ws "\"needs_review\"" ws ":" ws bool ws "}"
outcome ::= "\"full\"" | "\"partial\"" | "\"deny\""
rule ::= "\"R1\"" | "\"R2\"" | "\"R3\"" | "\"R4\"" | "\"R5\""
rules ::= "[" ws rule (ws "," ws rule){0,2} ws "]"
pct ::= [0-9] | [1-9] [0-9] | "100"
text ::= "\"" [^"\\\n]{0,160} "\""
bool ::= "true" | "false"
ws ::= [ \t\n]*
'''
RULES="A travel company decides refunds for cancelled bookings with these rules:\n- R1 airline cancelled: refund in full\n- R2 flexible fare, 2+ days out: refund in full\n- R3 standard fare, 14+ days out: refund in full\n- R4 standard fare, 2 to 13 days out: half\n- R5 under 2 days out, customer cancelled: none\n\n"
CASES=[(60,0),(1,0),(2,1),(13,0),(14,0),(5,0)]
def prompt(c,big):
    d,f=c; q="The customer cancelled a %s fare booking %d days before departure.\n\n"%("flexible" if f else "standard",d)
    if big: return RULES+q+"Reply as JSON with keys outcome (full, partial or deny), rules_used (list of rule ids), refund_percent, reason (one sentence) and needs_review (true or false)."
    return RULES+q+"Reply as JSON with the key outcome (full, partial or deny)."
def run(port,p,g):
    b={"messages":[{"role":"user","content":p}],"temperature":0,"max_tokens":300,"chat_template_kwargs":{"enable_thinking":False}}
    if g: b["grammar"]=g
    r=urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions"%port,json.dumps(b).encode(),{"Content-Type":"application/json"})
    t=time.time(); o=json.load(urllib.request.urlopen(r,timeout=600)); return o["choices"][0]["message"]["content"],o["usage"]["completion_tokens"],o["timings"]["predicted_per_second"],time.time()-t
for name,g,big in (("free text",None,True),("GBNF enum",G_ENUM,False),("GBNF big",G_BIG,True)):
    for i in range(N):
        txt,n,tps,w=run(18082,prompt(CASES[i%6],big),g)
        ok=None
        if g:
            try: json.loads(txt); ok=True
            except Exception: ok=False
        print(f"{name:10s} i={i} tokens={n} gen_tok_per_s={tps:.1f} wall={w:.2f}s valid_json={ok}",flush=True)
