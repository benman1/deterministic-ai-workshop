set -u
D=/root/kvtest; mkdir -p $D/slots; cd $D
M=Qwen3-0.6B-Q8_0.gguf
[ -f $M ] || curl -sL -m 600 -o $M "https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/$M"
echo "sha256 ok: $([ "$(sha256sum $M | cut -d' ' -f1)" = 9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031 ] && echo yes || echo NO)"
/root/llcpp-bench/llama-b12318/llama-server -m $M --host 127.0.0.1 --port 8099 -c 4096 -np 2 -cram 0 --no-webui --slot-save-path $D/slots > server4.log 2>&1 &
SP=$!
for i in $(seq 1 60); do curl -s -m 2 http://127.0.0.1:8099/health | grep -q ok && break; sleep 1; done
python3 - <<'PY'
import json,urllib.request,time
def post(path,body=None):
    r=urllib.request.Request("http://127.0.0.1:8099"+path,data=json.dumps(body).encode() if body is not None else b"",headers={"Content-Type":"application/json"},method="POST")
    return json.load(urllib.request.urlopen(r,timeout=180))
A="Patient record 4471: "+" ".join(f"note{i} blood pressure stable, follow up in week {i}." for i in range(60))
B="Contract 88-C draft: "+" ".join(f"clause{i} payment is due within {i} days of invoice." for i in range(60))
def q(label,prompt,**kw):
    t=time.time(); r=post("/completion",{"prompt":prompt,"n_predict":1,"temperature":0,"cache_prompt":True,**kw})
    tm=r["timings"]; print(f"{label}: slot={r.get('id_slot')} prompt_n={tm['prompt_n']} cache_n={tm.get('cache_n')} wall={time.time()-t:.1f}s",flush=True)
q("1 user A, prompt A",A)
q("2 user B, prompt B",B)
q("3 user C sends prompt A again",A)
q("4 user D sends prompt B again",B)
q("5 user E sends A with a new last line",A+" Question: what is next?")
for s in (0,1):
    try: print(f"erase slot {s}:",post(f"/slots/{s}?action=erase"),flush=True)
    except Exception as e: print("erase failed",s,repr(e)[:120],flush=True)
q("6 prompt A after erasing both slots",A)
q("7 prompt B after erasing both slots",B)
try:
    s=json.load(urllib.request.urlopen("http://127.0.0.1:8099/slots",timeout=10))
    print("GET /slots keys:",sorted(s[0].keys())[:20],flush=True)
    print("GET /slots shows prompt text:", any("prompt" in x and x["prompt"] for x in s),flush=True)
except Exception as e: print("slots endpoint:",repr(e)[:120],flush=True)
PY
kill $SP; sleep 1; rm -rf $D/slots $D/$M; echo done
