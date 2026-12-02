"""Helpers for part 2 of notebook 18: fine-tuned encoders as students and teachers on Banking77.

The first half of the notebook trains a logistic regression on frozen embeddings. These helpers fine-tune a whole
encoder with a classification head, either on hard labels (cross-entropy) or on a teacher's soft labels
(Hinton-style distillation: KL divergence between temperature-softened distributions), and export a trained
encoder to ONNX for int8 serving on CPU.

Every function prints one line per unit of work, flushed, so a long run can be watched.
"""
from __future__ import annotations

import csv
import json
import math
import resource
import time
from pathlib import Path

import numpy as np

CACHE = Path("data/cache/banking77")
REC = Path("data/results/18_distillation")


def say(*a):
    print(*a, flush=True)


def load_data() -> dict:
    """Banking77 from the cache the notebook already filled, with the notebook's class order."""
    tr = list(csv.DictReader(open(CACHE / "train.csv")))
    te = list(csv.DictReader(open(CACHE / "test.csv")))
    classes = sorted({r["category"] for r in tr})
    cid = {c: i for i, c in enumerate(classes)}
    return dict(
        tr_text=[r["text"] for r in tr], te_text=[r["text"] for r in te],
        ytr=np.array([cid[r["category"]] for r in tr]), yte=np.array([cid[r["category"]] for r in te]),
        classes=classes, cid=cid, K=len(classes),
    )


def wilson(k: int, n: int, z: float = 1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / 2 / n) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return c - h, c + h


def ece(P: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    conf = P.max(1)
    ok = P.argmax(1) == y
    tot = 0.0
    for b in range(bins):
        i = (conf >= b / bins) & ((conf < (b + 1) / bins) | (b == bins - 1))
        if i.any():
            tot += i.sum() * abs(conf[i].mean() - ok[i].mean())
    return float(tot / len(y))


def macro_f1(pred: np.ndarray, y: np.ndarray, K: int) -> float:
    return float(np.mean([2 * ((pred == c) & (y == c)).sum() / max(1, (pred == c).sum() + (y == c).sum()) for c in range(K)]))


def softmax(L: np.ndarray, T: float = 1.0) -> np.ndarray:
    z = L / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def mcnemar(a: np.ndarray, b: np.ndarray):
    """a, b: boolean arrays of per-message correctness. Returns (only a right, only b right, exact two-sided p)."""
    from scipy.stats import binomtest
    n10 = int((a & ~b).sum())
    n01 = int((~a & b).sum())
    return n10, n01, (binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0)


def summarize(P: np.ndarray, y: np.ndarray, K: int) -> dict:
    pred = P.argmax(1)
    ok = pred == y
    lo, hi = wilson(int(ok.sum()), len(y))
    return dict(acc=float(ok.mean()), wilson_lo=lo, wilson_hi=hi, macro_f1=macro_f1(pred, y, K), ece=ece(P, y))


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # Linux: kilobytes


def _batches(order: np.ndarray, bs: int):
    for b in range(0, len(order), bs):
        yield order[b:b + bs]


def train(model_name: str, texts: list, targets: np.ndarray, *, num_labels: int, epochs: int, lr: float,
          batch_size: int = 32, max_len: int = 48, seed: int = 0, soft: bool = False, temperature: float = 1.0, head_lr: float | None = None,
          val_texts: list | None = None, val_y: np.ndarray | None = None, tag: str = "", max_steps: int | None = None):
    """Fine-tune `model_name` with a fresh classification head.

    targets: integer labels (soft=False) or a (n, num_labels) matrix of teacher probabilities at `temperature`
    (soft=True, loss = KL(teacher || student) * temperature^2). Returns (model, tokenizer, info)."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)
    n_params = sum(p.numel() for p in model.parameters())
    head = [p for nme, p in model.named_parameters() if nme.startswith("classifier")]
    body = [p for nme, p in model.named_parameters() if not nme.startswith("classifier")]
    opt = torch.optim.AdamW([{"params": body, "lr": lr}, {"params": head, "lr": head_lr or lr}], weight_decay=0.01)
    n = len(texts)
    steps_per_epoch = math.ceil(n / batch_size)
    total = epochs * steps_per_epoch if max_steps is None else min(max_steps, epochs * steps_per_epoch)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    tgt = torch.tensor(targets, dtype=torch.float32 if soft else torch.long)
    say(f"[{tag}] {model_name}: {n_params / 1e6:.0f}M parameters, {n} examples, {epochs} epochs, {total} steps, lr {lr} (head {head_lr or lr}), "
        f"{'soft labels at T=' + str(temperature) if soft else 'hard labels'}, threads {torch.get_num_threads()}")
    t_start = time.time()
    step = 0
    info = dict(model=model_name, params_m=n_params / 1e6, steps=total, epoch_log=[])
    for ep in range(epochs):
        model.train()
        order = rng.permutation(n)
        t0 = time.time()
        loss_sum = 0.0
        for ids in _batches(order, batch_size):
            if step >= total:
                break
            enc = tok([texts[i] for i in ids], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            logits = model(**enc).logits
            if soft:
                loss = F.kl_div(F.log_softmax(logits / temperature, -1), tgt[ids], reduction="batchmean") * temperature ** 2
            else:
                loss = F.cross_entropy(logits, tgt[ids])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            loss_sum += loss.item() * len(ids)
            step += 1
            if step % 25 == 0:
                say(f"[{tag}]   step {step}/{total} loss {loss.item():.3f} ({(time.time() - t0) / ((step - ep * steps_per_epoch) or 1):.2f} s/step)")
        line = dict(epoch=ep + 1, loss=loss_sum / n, seconds=time.time() - t0)
        if val_texts is not None:
            P = softmax(predict_logits(model, tok, val_texts, max_len=max_len))
            line["val_acc"] = float((P.argmax(1) == val_y).mean())
        info["epoch_log"].append(line)
        say(f"[{tag}] epoch {ep + 1}/{epochs}: loss {line['loss']:.3f}, {line['seconds']:.0f} s" + (f", val acc {line['val_acc']:.3f}" if "val_acc" in line else "") + f", peak RSS {rss_mb():.0f} MB")
    info["train_seconds"] = time.time() - t_start
    info["peak_rss_mb"] = rss_mb()
    return model, tok, info


def predict_logits(model, tok, texts: list, batch_size: int = 128, max_len: int = 48) -> np.ndarray:
    """Logits in the input order. Sorts by length so padding stays small."""
    import torch
    model.eval()
    order = np.argsort([len(t) for t in texts])
    out = np.zeros((len(texts), model.config.num_labels), dtype=np.float32)
    with torch.no_grad():
        for ids in _batches(order, batch_size):
            enc = tok([texts[i] for i in ids], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            out[ids] = model(**enc).logits.numpy()
    return out


def export_onnx(model, tok, path: str, max_len: int = 48) -> None:
    """Export an encoder classifier to ONNX with dynamic batch and length."""
    import torch
    model.eval()
    enc = tok(["I lost my card", "How do I top up my account?"], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    torch.onnx.export(
        model, (enc["input_ids"], enc["attention_mask"]), path,
        input_names=["input_ids", "attention_mask"], output_names=["logits"],
        dynamic_axes={"input_ids": {0: "b", 1: "s"}, "attention_mask": {0: "b", 1: "s"}, "logits": {0: "b"}}, opset_version=17,
    )


def save_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, default=float))
