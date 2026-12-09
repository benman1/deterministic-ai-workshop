#!/bin/bash
# Peak resident memory of llama.cpp b12318 loading the Qwen3-0.6B backbone in three stored formats. Weights from a plain
# conversion (output is garbage for TQ types, irrelevant: memory depends on the stored type). Context 512, 16 tokens, 2 threads.
B=/root/llcpp-bench/llama-b12318; D=/root/kvtest/ram; mkdir -p $D; SRC=$D/bf16.gguf
command -v /usr/bin/time >/dev/null || { echo "no /usr/bin/time"; exit 1; }
curl -sfL -o $SRC https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-BF16.gguf || { echo DL FAIL; exit 1; }
meas(){ f=$1; n=$2; /usr/bin/time -v $B/llama-completion -m $f -c 512 -n 16 -t 2 --temp 0 -no-cnv -lm none -p "Hello" > $D/o.txt 2> $D/t.txt; \
 rss=$(grep "Maximum resident" $D/t.txt | awk '{print $NF}'); echo "$n: file $(du -m $f | cut -f1) MB, peak RSS $((rss/1024)) MB (load-mode none, c=512)"; }
meas $SRC BF16
for T in Q8_0 Q4_K_M TQ2_0 TQ1_0; do O=$D/$T.gguf; $B/llama-quantize $SRC $O $T >/dev/null 2>&1; meas $O $T; rm -f $O; done
rm -f $SRC; echo DONE5
