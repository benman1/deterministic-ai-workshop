export LD_LIBRARY_PATH=$PWD/llama-b12318
./llama-b12318/llama-bench -m LFM2.5-1.2B-Instruct-Q4_K_M.gguf -p 128 -n 64 -t 4 -r 3 -o md 2>&1 | grep -E "^\|" > bench_lfm12_q4_again.log
for m in LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf LFM2.5-2.6B-Q4_K_M.gguf; do
  python3 accuracy_bench.py $m 4 200 > acc_$m.log 2>&1
done
echo ALLDONE > fix_done.flag
