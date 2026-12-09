#!/bin/bash
# Round 2: alternate Q4_K_M and ternary Q2_0 twice (A,B,A,B) to separate model effect from server load.
# Same base model (Qwen3.5-2B), llama.cpp b12318, CPU, 4 threads, pp128, tg64, 5 repeats. One file on disk at a time.
set -u
B=/root/llcpp-bench/llama-b12318; D=/root/kvtest/tern; mkdir -p $D
stamp(){ echo "[$(date +%H:%M:%S)] $* | load1: $(cut -d' ' -f1 /proc/loadavg)"; }
Q4=https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf
T2=https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf/resolve/main/Ternary-Bonsai-2-2B-Q2_0.gguf
one(){ # label url round
  f=$D/m.gguf; curl -sfL -o $f "$2" || { echo "DOWNLOAD FAILED $1"; return; }
  stamp "ROUND $3 $1 bench"
  $B/llama-bench -m $f -t 4 -p 128 -n 64 -r 5 2>&1 | grep -E "^\| (qwen|model)" | grep -v "^| model"
  if [ "$3" = "1" ]; then
    stamp "ROUND 1 $1 sanity generation (temp 0, 24 tokens)"
    $B/llama-completion -m $f -t 4 -n 24 --temp 0 -no-cnv -p "Question: What is the capital of France? Answer:" 2>/dev/null | head -5
  fi
  rm -f $f
}
for r in 1 2; do one Q4_K_M "$Q4" $r; one Ternary_Q2_0 "$T2" $r; done
echo ALLDONE2
