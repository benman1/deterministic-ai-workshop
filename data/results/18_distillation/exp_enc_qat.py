"""Part 2 of notebook 18: does quantization-aware training (QAT) shrink the int8 accuracy loss of the gold-label student?
Run from the repo root after exp_enc_full.py (needs models/gold): python -u data/results/18_distillation/exp_enc_qat.py

Both arms continue training the saved gold student for 3 more epochs on the same 2,000 gold messages (lr 2e-5, head 3e-4):
  ctrl  plain fp32 training (controls for the extra epochs)
  qat   every linear layer's weights (per-output-channel, symmetric int8) and inputs (per-tensor, dynamic, asymmetric uint8) are
        rounded in the forward pass, with a straight-through estimator for the gradient; this mimics ONNX Runtime's dynamic int8.
Each arm is then exported, quantized with ONNX Runtime dynamic int8 (the same path as exp_enc_int8.py) and scored fp32 and int8 on the 3,080 test messages.
Writes enc_qat_<arm>.json."""
import json, math, os, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, ".")
import distill_encoders as de
torch.set_num_threads(4)
D = de.load_data(); K = D["K"]; REC = de.REC
idx = np.array(json.load(open(REC / "sample_idx.json")))
rest = np.setdiff1d(np.arange(len(D["tr_text"])), idx)
val_idx = np.random.default_rng(0).choice(rest, 500, replace=False)
g_txt, gold = [D["tr_text"][i] for i in idx], D["ytr"][idx]
v_txt, v_y = [D["tr_text"][i] for i in val_idx], D["ytr"][val_idx]
te_txt, te_y = D["te_text"], D["yte"]
EPOCHS, LR, HEAD_LR, BS = 3, 2e-5, 3e-4, 32
PROBE = bool(os.environ.get("QAT_PROBE"))  # 3 steps, 200 test messages, nothing written: a check that the script runs
if PROBE: te_txt, te_y = te_txt[:200], te_y[:200]


def ste(x, q): return x + (q - x).detach()

class QLinear(nn.Module):
    def __init__(self, lin):
        super().__init__(); self.weight, self.bias = lin.weight, lin.bias
    def forward(self, x):
        w = self.weight; s = w.abs().amax(1, keepdim=True).clamp_min(1e-8) / 127
        wq = ste(w, torch.round(w / s).clamp(-127, 127) * s)
        lo, hi = x.min().detach(), x.max().detach(); sx = ((hi - lo) / 255).clamp_min(1e-8); z = torch.round(-lo / sx)
        xq = ste(x, (torch.clamp(torch.round(x / sx) + z, 0, 255) - z) * sx)
        return F.linear(xq, wq, self.bias)

def wrap(m):
    for name, c in m.named_children():
        if isinstance(c, nn.Linear): setattr(m, name, QLinear(c))
        else: wrap(c)

def unwrap(m):
    for name, c in m.named_children():
        if isinstance(c, QLinear):
            l = nn.Linear(c.weight.shape[1], c.weight.shape[0]); l.weight, l.bias = c.weight, c.bias; setattr(m, name, l)
        else: unwrap(c)

def onnx_logits(sess, tok, texts, bs=64):
    order = np.argsort([len(t) for t in texts]); out = np.zeros((len(texts), K), dtype=np.float32)
    for b in range(0, len(texts), bs):
        ids = order[b:b + bs]; enc = tok([texts[i] for i in ids], padding=True, truncation=True, max_length=48, return_tensors="np")
        out[ids] = sess.run(None, {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)})[0]
    return out

import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
for arm in ("ctrl", "qat"):
    if not PROBE and (REC / f"enc_qat_{arm}.json").exists(): de.say(f"{arm}: already done"); continue
    torch.manual_seed(0); rng = np.random.default_rng(0)
    tok = AutoTokenizer.from_pretrained("models/gold")
    model = AutoModelForSequenceClassification.from_pretrained("models/gold", attn_implementation="eager")
    if arm == "qat": wrap(model)
    head = [p for n, p in model.named_parameters() if n.startswith("classifier")]; body = [p for n, p in model.named_parameters() if not n.startswith("classifier")]
    opt = torch.optim.AdamW([{"params": body, "lr": LR}, {"params": head, "lr": HEAD_LR}], weight_decay=0.01)
    total = EPOCHS * math.ceil(len(g_txt) / BS); sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    tgt = torch.tensor(gold); t0 = time.time(); step = 0
    for ep in range(EPOCHS):
        model.train(); order = rng.permutation(len(g_txt))
        for b in range(0, len(order), BS):
            ids = order[b:b + BS]; enc = tok([g_txt[i] for i in ids], padding=True, truncation=True, max_length=48, return_tensors="pt")
            loss = F.cross_entropy(model(**enc).logits, tgt[ids]); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad(); step += 1
            if PROBE and step == 3: break
            if step % 10 == 0: de.say(f"[{arm}] step {step}/{total} loss {loss.item():.3f} ({(time.time() - t0) / step:.2f} s/step)")
        de.say(f"[{arm}] epoch {ep + 1}/{EPOCHS} done, {time.time() - t0:.0f} s")
        if PROBE: break
    secs = time.time() - t0
    if arm == "qat":
        Lq_torch = de.predict_logits(model, tok, te_txt)  # int8-simulated forward, PyTorch
        unwrap(model)
    f32, i8 = Path("models") / f"qat_{arm}.onnx", Path("models") / f"qat_{arm}_int8.onnx"
    de.export_onnx(model, tok, str(f32)); quantize_dynamic(str(f32), str(i8), weight_type=QuantType.QInt8)
    so = ort.SessionOptions(); so.intra_op_num_threads = 4
    Lf = onnx_logits(ort.InferenceSession(str(f32), so, providers=["CPUExecutionProvider"]), tok, te_txt)
    Lq = onnx_logits(ort.InferenceSession(str(i8), so, providers=["CPUExecutionProvider"]), tok, te_txt)
    res = dict(arm=arm, train_seconds=secs, fp32=de.summarize(de.softmax(Lf), te_y, K), int8=de.summarize(de.softmax(Lq), te_y, K))
    okf, okq = Lf.argmax(1) == te_y, Lq.argmax(1) == te_y; n10, n01, p = de.mcnemar(okf, okq)
    res.update(mcnemar_fp32_vs_int8=dict(only_fp32_right=n10, only_int8_right=n01, p=p), diff_int8_minus_fp32=float(okq.mean() - okf.mean()), agreement=float((Lf.argmax(1) == Lq.argmax(1)).mean()))
    if arm == "qat": res["torch_simulated_int8_acc"] = float((Lq_torch.argmax(1) == te_y).mean())
    if PROBE: de.say(f"PROBE {arm}: {res}"); continue
    np.save(REC / f"enc_qat_logits_{arm}_fp32.npy", Lf); np.save(REC / f"enc_qat_logits_{arm}_int8.npy", Lq)
    de.save_json(REC / f"enc_qat_{arm}.json", res)
    de.say(f"ARM {arm}: fp32 {res['fp32']['acc']:.3f}, int8 {res['int8']['acc']:.3f} (diff {res['diff_int8_minus_fp32']:+.4f}, McNemar only-fp32 {n10} only-int8 {n01} p {p:.3f}), trained {secs / 60:.1f} min")
de.say("QAT DONE")
