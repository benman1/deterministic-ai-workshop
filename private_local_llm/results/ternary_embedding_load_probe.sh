#!/bin/bash
B=/root/llcpp-bench/llama-b12318; D=/root/kvtest/emb; mkdir -p $D
curl -sfL -o $D/e270.gguf https://huggingface.co/microsoft/bitnet-embedding-270m/resolve/main/bitnet-embeddings-270m-bf16-i2_s.gguf || { echo DL FAILED; exit 1; }
echo "size $(du -m $D/e270.gguf | cut -f1) MB; free $(df -h / | tail -1 | awk '{print $4}')"
$B/llama-completion -m $D/e270.gguf -p "hello" -c 256 -n 1 -t 2 -no-cnv > $D/out.txt 2>&1; echo "exit=$?"
grep -i -E "error|unknown|invalid|failed|unsupported|type|unable" $D/out.txt | head -8 | cut -c1-240
tail -3 $D/out.txt | cut -c1-240
rm -f $D/e270.gguf; echo done
