#!/bin/bash
# Chat-formatted sanity check, ChatML prompts, temp 0, 60 tokens, same base model: Q4_K_M vs ternary Q2_0.
B=/root/llcpp-bench/llama-b12318; f=/root/kvtest/tern/c.gguf; mkdir -p /root/kvtest/tern
Q4=https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf
T2=https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf/resolve/main/Ternary-Bonsai-2-2B-Q2_0.gguf
Qs=("What is the capital of France? Answer in one word." "What is 17 times 3? Answer with the number only." "Classify this message into one label from [refund, baggage, booking_change, other]: 'I need to move my flight to Friday.' Reply with the label only." "Name two risks of sending patient notes to a hosted AI service. One sentence.")
for pair in "Q4_K_M $Q4" "Ternary_Q2_0 $T2"; do set -- $pair; curl -sfL -o $f "$2" || { echo FAIL $1; continue; }
  echo "=== $1"
  for q in "${Qs[@]}"; do
    p="<|im_start|>user
$q<|im_end|>
<|im_start|>assistant
<think>

</think>

"
    echo "--- Q: $q"; $B/llama-completion -m $f -t 4 -n 60 --temp 0 -no-cnv -p "$p" 2>/dev/null | tail -n +1 | sed -e 's/^.*<|im_start|>assistant//' | tr '\n' ' ' | cut -c1-600; echo
  done; rm -f $f; done
echo ALLDONE3
