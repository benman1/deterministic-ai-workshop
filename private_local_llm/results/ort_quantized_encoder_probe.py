"""Can ONNX Runtime serve a quantized encoder with a classification head on CPU?
Model: optimum/distilbert-base-uncased-finetuned-sst-2-english (Apache-2.0, ONNX, 2-class head).
Variants: fp32, dynamic int8 (weights int8, activations quantized at run time), weight-only int4 (MatMulNBits, block 32).
Prints one line per step, flushed. Compares logits and labels with fp32 on the same 12 sentences."""
import os, sys, time, resource, json, statistics
import numpy as np, onnx, onnxruntime as ort
from tokenizers import Tokenizer
D = sys.argv[1]
def log(*a): print(*a, flush=True)
log("onnxruntime", ort.__version__, "onnx", onnx.__version__)
from onnxruntime.quantization import quantize_dynamic, QuantType
fp32 = f"{D}/model.onnx"; i8 = f"{D}/model_int8.onnx"; i4 = f"{D}/model_int4.onnx"
t0 = time.time(); quantize_dynamic(fp32, i8, weight_type=QuantType.QInt8); log("int8 made in %.1fs" % (time.time()-t0))
try:
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
    t0 = time.time()
    q = MatMulNBitsQuantizer(onnx.load(fp32), bits=4, block_size=32, is_symmetric=True)
    q.process(); q.model.save_model_to_file(i4, use_external_data_format=False)
    log("int4 made in %.1fs" % (time.time()-t0))
except Exception as e:
    log("int4 FAILED:", type(e).__name__, str(e)[:300]); i4 = None
tok = Tokenizer.from_file(f"{D}/tokenizer.json"); tok.enable_padding(); tok.enable_truncation(128)
texts = ["I loved this film, it was wonderful.", "A dull, lifeless and boring movie.", "The plot was fine but the acting was weak.",
         "Absolutely fantastic service, will come back.", "Terrible. I want a refund.", "It was okay, nothing special.",
         "What a brilliant and moving story.", "I regret buying a ticket.", "Not bad at all.", "The worst thing I have seen this year.",
         "Surprisingly good for a low budget.", "It dragged on and on."]
enc = tok.encode_batch(texts)
feeds = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64), "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)}
def run(path, name):
    so = ort.SessionOptions(); so.intra_op_num_threads = 4
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    names = {i.name for i in s.get_inputs()}; f = {k: v for k, v in feeds.items() if k in names}
    out = s.run(None, f)[0]
    ts = []
    for _ in range(15):
        t = time.perf_counter(); s.run(None, f); ts.append(time.perf_counter() - t)
    log(f"{name}: file {os.path.getsize(path)/1e6:.0f} MB | median batch(12) {statistics.median(ts)*1000:.0f} ms | "
        f"peak RSS so far {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.0f} MB | labels {out.argmax(1).tolist()}")
    return out
ref = run(fp32, "fp32")
for name, p in (("int8", i8), ("int4", i4)):
    if p is None: continue
    o = run(p, name)
    log(f"   {name} vs fp32: same label {int((o.argmax(1)==ref.argmax(1)).sum())}/12 | max abs logit diff {np.abs(o-ref).max():.3f}")
