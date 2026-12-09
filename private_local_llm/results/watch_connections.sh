#!/bin/bash
cd /root/llcpp-bench
export LD_LIBRARY_PATH=$PWD/llama-b12318
which ss lsof strace tcpdump | tr '\n' ' '; echo
[ -f m06.gguf ] || curl -sL -o m06.gguf https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf
./llama-b12318/llama-server -m m06.gguf --host 127.0.0.1 --port 18091 --offline -np 1 -t 4 -c 512 > netmon_server.log 2>&1 &
sleep 1; PID=$(pgrep -x llama-server | head -1)
for i in $(seq 1 90); do curl -s http://127.0.0.1:18091/health >/dev/null && break; sleep 1; done
echo "== 1. ss: sockets of the server (idle)"; ss -tunap 2>/dev/null | grep "pid=$PID" 
echo "== 2. lsof: internet files of the server"; lsof -nP -i -a -p $PID 2>/dev/null
echo "== 3. strace network calls during one request (5 s window)"
timeout 8 strace -f -e trace=network -p $PID -o strace_net.txt &
SP=$!; sleep 1
curl -s http://127.0.0.1:18091/v1/chat/completions -H "Content-Type: application/json" -d '{"messages":[{"role":"user","content":"Say hi"}],"max_tokens":8}' > /dev/null
wait $SP 2>/dev/null
cut -c1-150 strace_net.txt | awk '{ $1=""; print }' | sort | uniq -c | sort -rn | head -8
echo "== 4. contrast: a process that calls out"
strace -f -e trace=connect -o strace_out.txt python3 -c "import urllib.request; urllib.request.urlopen('https://huggingface.co', timeout=10).read(10)" 2>&1 | tail -1
grep "sin_port=htons(443)" strace_out.txt | cut -c1-150 | head -2
echo "== 5. the same call inside a network namespace with no interface"
unshare -n python3 -c "import urllib.request; urllib.request.urlopen('https://huggingface.co', timeout=5)" 2>&1 | tail -1 | cut -c1-150
kill $PID
