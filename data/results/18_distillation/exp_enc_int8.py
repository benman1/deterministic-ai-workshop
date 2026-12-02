"""Part 2 of notebook 18, serving step: export trained students to ONNX, quantize to int8, and score fp32 against int8 on the test set.
Run from the repo root after exp_enc_full.py: python -u data/results/18_distillation/exp_enc_int8.py [arm ...] [--export-only]

For each arm: ONNX fp32 export, dynamic int8 (weights int8, activations quantized at run time), accuracy with a Wilson interval on the
3,080 test messages, exact McNemar test of fp32 against int8 on the same messages, label agreement, file sizes, and CPU latency
(batch 1, 200 messages) and throughput (batch 32) in ONNX Runtime with 4 threads. Writes enc_int8_<arm>.json."""
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
import distill_encoders as de

args = [a for a in sys.argv[1:] if not a.startswith("--")]
EXPORT_ONLY = "--export-only" in sys.argv
ARMS = args or ["gold", "soft"]
MODELS = Path("models")
D = de.load_data(); K = D["K"]; te_txt, te_y = D["te_text"], D["yte"]


def onnx_logits(sess, tok, texts, bs=64, max_len=48):
    order = np.argsort([len(t) for t in texts]); out = np.zeros((len(texts), K), dtype=np.float32)
    for b in range(0, len(texts), bs):
        ids = order[b:b + bs]
        enc = tok([texts[i] for i in ids], padding=True, truncation=True, max_length=max_len, return_tensors="np")
        out[ids] = sess.run(None, {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)})[0]
    return out


for arm in ARMS:
    if not (MODELS / arm).exists():
        de.say(f"{arm}: no saved model, skipped"); continue
    import torch, onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.set_num_threads(1 if EXPORT_ONLY else 4)
    tok = AutoTokenizer.from_pretrained(MODELS / arm)
    model = AutoModelForSequenceClassification.from_pretrained(MODELS / arm, attn_implementation="eager")
    f32, i8 = MODELS / f"{arm}.onnx", MODELS / f"{arm}_int8.onnx"
    t = time.time(); de.export_onnx(model, tok, str(f32)); de.say(f"{arm}: exported fp32 ONNX in {time.time() - t:.0f} s, {f32.stat().st_size / 1e6:.0f} MB")
    t = time.time(); quantize_dynamic(str(f32), str(i8), weight_type=QuantType.QInt8); de.say(f"{arm}: int8 made in {time.time() - t:.0f} s, {i8.stat().st_size / 1e6:.0f} MB")
    if EXPORT_ONLY:
        so = ort.SessionOptions(); so.intra_op_num_threads = 1
        s = ort.InferenceSession(str(f32), so, providers=["CPUExecutionProvider"]); s8 = ort.InferenceSession(str(i8), so, providers=["CPUExecutionProvider"])
        a, b = onnx_logits(s, tok, te_txt[:64]), onnx_logits(s8, tok, te_txt[:64])
        ref = de.predict_logits(model, tok, te_txt[:64])
        de.say(f"{arm}: export check on 64 messages: max |ONNX fp32 - PyTorch| logit {np.abs(a - ref).max():.4f}; int8 same label as fp32 {(a.argmax(1) == b.argmax(1)).sum()}/64")
        continue
    so = ort.SessionOptions(); so.intra_op_num_threads = 4
    sf = ort.InferenceSession(str(f32), so, providers=["CPUExecutionProvider"]); sq = ort.InferenceSession(str(i8), so, providers=["CPUExecutionProvider"])
    res = dict(arm=arm, fp32_mb=f32.stat().st_size / 1e6, int8_mb=i8.stat().st_size / 1e6)
    Lf, Lq = onnx_logits(sf, tok, te_txt), onnx_logits(sq, tok, te_txt)
    for name, L in (("fp32", Lf), ("int8", Lq)):
        res[name] = de.summarize(de.softmax(L), te_y, K)
        de.say(f"{arm} {name}: accuracy {res[name]['acc']:.3f} (Wilson {res[name]['wilson_lo']:.3f} to {res[name]['wilson_hi']:.3f}), ECE {res[name]['ece']:.3f}")
    okf, okq = Lf.argmax(1) == te_y, Lq.argmax(1) == te_y
    n10, n01, p = de.mcnemar(okf, okq)
    res["mcnemar_fp32_vs_int8"] = dict(only_fp32_right=n10, only_int8_right=n01, p=p)
    res["agreement"] = float((Lf.argmax(1) == Lq.argmax(1)).mean()); res["diff_int8_minus_fp32"] = float(okq.mean() - okf.mean())
    de.say(f"{arm}: int8 minus fp32 {res['diff_int8_minus_fp32']:+.4f}; only fp32 right {n10}, only int8 right {n01}, McNemar p {p:.3f}; same label on {res['agreement']:.1%}")
    one = te_txt[:200]
    for name, s in (("fp32", sf), ("int8", sq)):
        ts = []
        for m in one:
            enc = tok([m], return_tensors="np", truncation=True, max_length=48); f = {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)}
            t = time.perf_counter(); s.run(None, f); ts.append((time.perf_counter() - t) * 1000)
        ts.sort(); res[f"{name}_batch1_ms"] = dict(median=statistics.median(ts), p95=ts[int(0.95 * len(ts))])
        t = time.perf_counter(); onnx_logits(s, tok, te_txt[:640], bs=32); res[f"{name}_batch32_msgs_per_s"] = 640 / (time.perf_counter() - t)
        de.say(f"{arm} {name}: batch 1 median {res[f'{name}_batch1_ms']['median']:.1f} ms (p95 {res[f'{name}_batch1_ms']['p95']:.1f}); batch 32 {res[f'{name}_batch32_msgs_per_s']:.0f} messages per second")
    import os; res["load_avg"] = os.getloadavg()
    de.save_json(de.REC / f"enc_int8_{arm}.json", res)
de.say("INT8 DONE")
