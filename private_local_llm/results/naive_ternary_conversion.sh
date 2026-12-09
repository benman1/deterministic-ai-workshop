#!/bin/bash
# What happens if an ordinary model (Qwen3-0.6B, trained at 16 bits) is converted to llama.cpp's ternary types after training?
# Same chat prompts as chat_sanity.sh, temperature 0. llama.cpp b12318, CPU. One large file at a time (disk is near full).
B=/root/llcpp-bench/llama-b12318; D=/root/kvtest/tern; mkdir -p $D
SRC=$D/q3-bf16.gguf
curl -sfL -o $SRC https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-BF16.gguf || { echo DOWNLOAD FAILED; exit 1; }
echo "downloaded $(du -m $SRC | cut -f1) MB; free: $(df -h / | tail -1 | awk '{print $4}')"
Qs=("What is the capital of France? Answer in one word." "What is 17 times 3? Answer with the number only." "Classify this message into one label from [refund, baggage, booking_change, other]: 'I need to move my flight to Friday.' Reply with the label only.")
ask(){ f=$1; for q in "${Qs[@]}"; do p="<|im_start|>user
$q<|im_end|>
<|im_start|>assistant
<think>

</think>

"; echo "--- Q: ${q:0:60}"; $B/llama-completion -m $f -t 4 -c 512 -n 40 --temp 0 -no-cnv -p "$p" 2>/dev/null | sed -e 's/^.*<|im_start|>assistant//' | tr '\n' ' ' | cut -c1-300; echo; done; }
echo "=== BF16 reference"; ask $SRC
for T in Q4_K_M TQ2_0 TQ1_0; do O=$D/q3-$T.gguf
  $B/llama-quantize $SRC $O $T 2>&1 | grep -E "model size|quant size|llama_model_quantize_impl: model size" | tail -2
  echo "=== $T ($(du -m $O | cut -f1) MB)"; ask $O; rm -f $O; done
rm -f $SRC; echo ALLDONE4
