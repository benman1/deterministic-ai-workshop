#!/bin/bash
# Run llama-server inside an empty network namespace (unshare -n): loopback only, no route out.
# Prints: outside reachability, inside reachability, and one completion served inside.
set -u
BIN=/root/llcpp-bench/llama-b12318/llama-server
M=/root/kvtest/Qwen3-0.6B-Q8_0.gguf
[ -f $M ] || curl -sfL -o $M https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf
echo "sha256 $(sha256sum $M | cut -d' ' -f1)"
echo "outside: $(curl -s -m 5 -o /dev/null -w '%{http_code}' https://huggingface.co || true) (HTTP code from huggingface.co)"
unshare -n bash -c '
  ip link set lo up
  echo "inside: interfaces: $(ip -o link | awk -F": " "{print \$2}" | tr "\n" " ")"
  echo "inside: curl huggingface.co exit=$(curl -s -m 5 -o /dev/null https://huggingface.co; echo $?) (6 or 7 = no route or resolve)"
  '"$BIN"' -m '"$M"' --port 8099 -c 512 -np 1 >/root/kvtest/netns_server.log 2>&1 &
  P=$!
  for i in $(seq 1 60); do curl -s -m 2 http://127.0.0.1:8099/health | grep -q ok && break; sleep 1; done
  echo "inside: health after ${i}s"
  curl -s -m 60 http://127.0.0.1:8099/completion -d "{\"prompt\":\"2+2=\",\"n_predict\":8,\"temperature\":0}" | python3 -c "import sys,json; print(\"inside: completion:\", json.load(sys.stdin)[\"content\"])"
  kill $P
'
