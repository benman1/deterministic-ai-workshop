"""Why was int4 slower than fp32 for DistilBERT on CPU? Hypotheses: (H1) dequantizing int4 to fp32 inside every matrix multiply; (H2) no fast int8 dot product on this CPU.
Tests: (1) per-operator profile of the int4 model, (2) int4 weights with int8 compute (accuracy_level=4) which skips the fp32 dequantize path, (3) batch size 1, 12, 96.
Prints a line per measurement, flushed."""
import os, sys, time, json, statistics, glob
import numpy as np, onnx, onnxruntime as ort
from tokenizers import Tokenizer
D = sys.argv[1]
def log(*a): print(*a, flush=True)
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
fp32 = f"{D}/model.onnx"; i8 = f"{D}/model_int8.onnx"
paths = {"fp32": fp32, "int8 dynamic": i8}
for name, kw in (("int4 fp32-compute", {}), ("int4 int8-compute (accuracy_level=4)", {"accuracy_level": 4})):
    p = f"{D}/model_int4_{'a4' if kw else 'a0'}.onnx"
    try:
        q = MatMulNBitsQuantizer(onnx.load(fp32), bits=4, block_size=32, is_symmetric=True, **kw); q.process(); q.model.save_model_to_file(p, use_external_data_format=False)
        paths[name] = p; log("made", name, f"{os.path.getsize(p)/1e6:.0f} MB")
    except Exception as e: log("FAILED", name, type(e).__name__, str(e)[:200])
tok = Tokenizer.from_file(f"{D}/tokenizer.json"); tok.enable_padding(); tok.enable_truncation(128)
base = ["I loved this film, it was wonderful.", "A dull, lifeless and boring movie.", "The plot was fine but the acting was weak.", "Absolutely fantastic service, will come back.",
        "Terrible. I want a refund.", "It was okay, nothing special.", "What a brilliant and moving story.", "I regret buying a ticket.", "Not bad at all.",
        "The worst thing I have seen this year.", "Surprisingly good for a low budget.", "It dragged on and on."]
def feeds(n):
    enc = tok.encode_batch((base * 8)[:n])
    return {"input_ids": np.array([e.ids for e in enc], dtype=np.int64), "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)}
def session(path, profile=False):
    so = ort.SessionOptions(); so.intra_op_num_threads = 4; so.enable_profiling = profile
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
for n in (1, 12, 96):
    f = feeds(n); ref = None
    for name, p in paths.items():
        s = session(p); names = {i.name for i in s.get_inputs()}; ff = {k: v for k, v in f.items() if k in names}
        out = s.run(None, ff)[0]; ref = out if ref is None else ref
        ts = []
        for _ in range(12):
            t = time.perf_counter(); s.run(None, ff); ts.append(time.perf_counter() - t)
        log(f"batch {n:>2} | {name:<38} | median {statistics.median(ts)*1000:7.1f} ms | {statistics.median(ts)*1000/n:6.2f} ms per sentence | same label as fp32 {int((out.argmax(1)==ref.argmax(1)).sum())}/{n}")
# operator profile at batch 12
for name in ("fp32", "int4 fp32-compute"):
    if name not in paths: continue
    for old in glob.glob("onnxruntime_profile_*.json"): os.remove(old)
    s = session(paths[name], profile=True); ff = {k: v for k, v in feeds(12).items() if k in {i.name for i in s.get_inputs()}}
    for _ in range(10): s.run(None, ff)
    pf = s.end_profiling(); ev = json.load(open(pf)); tot = {}
    for e in ev:
        if e.get("cat") == "Node" and e.get("name", "").endswith("_kernel_time"):
            tot[e["args"]["op_name"]] = tot.get(e["args"]["op_name"], 0) + e["dur"]
    T = sum(tot.values()); log(f"profile {name}: total kernel time {T/10/1000:.1f} ms per run; top ops: " + ", ".join(f"{k} {v/T:.0%}" for k, v in sorted(tot.items(), key=lambda x: -x[1])[:5]))
