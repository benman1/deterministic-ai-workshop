set -u
D=/root/kvtest; mkdir -p $D/slots; cd $D
M=Qwen3-0.6B-Q8_0.gguf
if [ ! -f $M ]; then curl -sL -m 600 -o $M "https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/$M"; fi
echo "sha256: $(sha256sum $M | cut -d' ' -f1)"
echo "expect: 9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"
/root/llcpp-bench/llama-b12318/llama-server -m $M --host 127.0.0.1 --port 8099 -c 2048 -np 1 --no-webui --slot-save-path /root/kvtest/slots > server.log 2>&1 &
SP=$!
for i in $(seq 1 60); do curl -s -m 2 http://127.0.0.1:8099/health | grep -q ok && break; sleep 1; done
python3 - <<'PY'
import json,urllib.request,time
def post(path,body=None):
    r=urllib.request.Request("http://127.0.0.1:8099"+path,data=json.dumps(body).encode() if body is not None else b"",headers={"Content-Type":"application/json"},method="POST")
    return json.load(urllib.request.urlopen(r,timeout=120))
P="Patient record 4471: "+" ".join(f"note{i} blood pressure stable, follow up in week {i}." for i in range(60))
def q(label,cp=True):
    t=time.time(); r=post("/completion",{"prompt":P,"n_predict":2,"temperature":0,"cache_prompt":cp})
    tm=r["timings"]; print(f"{label}: prompt_n={tm['prompt_n']} cache_n={tm.get('cache_n')} wall={time.time()-t:.2f}s",flush=True)
q("1 first request")
q("2 same prompt again")
try: print("erase:",post("/slots/0?action=erase"),flush=True)
except Exception as e: print("erase failed:",repr(e)[:200],flush=True)
q("3 same prompt after erase")
q("4 warm again")
q("5 same prompt with cache_prompt=false",cp=False)
q("6 next request, cache_prompt=true")
PY
kill $SP; sleep 1; echo done
