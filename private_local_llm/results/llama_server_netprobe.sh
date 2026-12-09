set -u
D=/root/kvtest; mkdir -p $D; cd $D
M=Qwen3-0.6B-Q8_0.gguf
[ -f $M ] || curl -sL -m 600 -o $M "https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/$M"
echo "sha256 ok: $([ "$(sha256sum $M | cut -d' ' -f1)" = 9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031 ] && echo yes || echo NO)"
strace -f -e trace=connect,sendto -o strace.out /root/llcpp-bench/llama-b12318/llama-server -m $M --host 127.0.0.1 --port 8099 -c 1024 -np 1 > server5.log 2>&1 &
SP=$!
for i in $(seq 1 90); do curl -s -m 2 http://127.0.0.1:8099/health | grep -q ok && break; sleep 1; done
curl -s -m 120 http://127.0.0.1:8099/completion -H 'Content-Type: application/json' -d '{"prompt":"Hello","n_predict":4}' > /dev/null
sleep 2
pkill -f "[l]lama-server -m $M" ; sleep 2
echo "connect() calls by address family and target:"
grep -o 'connect([0-9]*, {sa_family=AF_[A-Z0-9]*, [^}]*}' strace.out | sed -E 's/connect\([0-9]+, //' | sed -E 's/sin_port=htons\([0-9]+\)/sin_port=P/' | sort | uniq -c | sort -rn | head -12
echo "non-loopback IP connects:"; grep -E 'sa_family=AF_INET6?' strace.out | grep -v -E '127\.0\.0\.1|::1|0\.0\.0\.0' | wc -l
echo done
