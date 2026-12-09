export LD_LIBRARY_PATH=$PWD/llama-b12318
for m in "$@"; do
  echo "=== $m"; ./llama-b12318/llama-bench -m $m -p 128 -n 64 -t 4 -r 3 -o md 2>&1 | grep -E "^\|"
  python3 accuracy_bench.py $m 4 200 2>&1 | grep -E "^ *[0-9]+ +[0-9]+ ms" | awk "NR%20==0"
  python3 - <<P
import json
P
done
echo ALLDONE
