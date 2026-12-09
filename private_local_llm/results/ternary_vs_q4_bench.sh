#!/bin/bash
# Same base model (Qwen3.5-2B): ternary Bonsai 2 (Q2_0) against a 4-bit K-quant, llama.cpp b12318, CPU only.
# One file on disk at a time (disk is shared and near full). Prints one line per step.
set -u
B=/root/llcpp-bench/llama-b12318; D=/root/kvtest/tern; mkdir -p $D
stamp(){ echo "[$(date +%H:%M:%S)] $* | load: $(cut -d' ' -f1-3 /proc/loadavg) | free disk: $(df -h / | tail -1 | awk '{print $4}')"; }
run(){ # name url sha
  f=$D/$1; stamp "download $1"
  curl -sfL -o $f "$2" || { echo "DOWNLOAD FAILED $1"; return; }
  stamp "downloaded $(du -m $f | cut -f1) MB"
  [ -n "$3" ] && { h=$(sha256sum $f | cut -d' ' -f1); [ "$h" = "$3" ] && echo "sha256 MATCH $h" || echo "sha256 MISMATCH $h"; }
  stamp "llama-bench $1 (-t 4, pp128, tg32, 3 repeats)"
  $B/llama-bench -m $f -t 4 -p 128 -n 32 -r 3 2>&1 | grep -v -E "^load_backend|ggml_" 
  stamp "sanity generation"
  echo "Q: The capital of France is" > $D/p.txt
  $B/llama-cli -m $f -t 4 -n 12 -no-cnv -p "The capital of France is" --temp 0 2>/dev/null | tail -2
  rm -f $f; stamp "deleted $1"
}
run Ternary-Bonsai-2-2B-Q2_0.gguf https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf/resolve/main/Ternary-Bonsai-2-2B-Q2_0.gguf c2893fa6f951daee8b7263d5f49b455e57989ef56417a22125b03566dc560650
run Qwen3.5-2B-Q4_K_M.gguf https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf ""
echo ALLDONE
