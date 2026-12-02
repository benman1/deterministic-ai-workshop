"""Part 2 of notebook 18: fine-tuned encoder students, and a fine-tuned larger encoder as teacher with soft labels.
Run from the repo root: python -u data/results/18_distillation/exp_enc_full.py [threads]

Arms (all students are bge-small-en-v1.5, 33M parameters, same hyperparameters, one seed, no per-arm tuning):
  gold        student on the 2,000 gold-labeled messages
  haiku       student on the smaller language model's labels for the same 2,000 messages
  larger_llm  student on the larger language model's labels for the same 2,000 messages
  teacher     bge-base-en-v1.5 (110M) fine-tuned on the same 2,000 gold messages; labels the 7,503-message pool and the test set
  soft        student on the teacher's soft labels (temperature 2) for the pool, no human labels
  hard        student on the teacher's hard labels (argmax) for the pool
Pool = training messages outside the 2,000 and outside a 500-message monitoring slice. Each arm writes enc_<arm>.json and
enc_logits_<arm>.npy (test-set logits); finished arms are skipped on rerun."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, ".")
import distill_encoders as de

torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
REC = de.REC
MODELS = Path("models"); MODELS.mkdir(exist_ok=True)
HP = dict(lr=1e-4, head_lr=3e-3, batch_size=32, max_len=48, seed=0)  # chosen once on the gold arm and the validation slice (exp_enc_probe2)
EPOCHS_2K, EPOCHS_POOL, TEMP = 8, 3, 2.0
STUDENT, TEACHER = "BAAI/bge-small-en-v1.5", "BAAI/bge-base-en-v1.5"

D = de.load_data(); K = D["K"]; cid = D["cid"]
idx = np.array(json.load(open(REC / "sample_idx.json")))
rest = np.setdiff1d(np.arange(len(D["tr_text"])), idx)
val_idx = np.random.default_rng(0).choice(rest, 500, replace=False)
pool_idx = np.setdiff1d(rest, val_idx)
txt = lambda ii: [D["tr_text"][i] for i in ii]
g_txt, gold = txt(idx), D["ytr"][idx]
v_txt, v_y = txt(val_idx), D["ytr"][val_idx]
p_txt, p_y = txt(pool_idx), D["ytr"][pool_idx]
te_txt, te_y = D["te_text"], D["yte"]
de.say(f"gold {len(idx)}, validation {len(val_idx)}, pool {len(pool_idx)}, test {len(te_txt)}, classes {K}")


def llm_labels(fname):
    T = {r["id"]: r["label"] for r in map(json.loads, open(REC / fname))}
    return np.array([cid.get(T[i], -1) for i in range(len(idx))])


def finish(arm, model, tok, info, extra=None):
    t = time.time(); L = de.predict_logits(model, tok, te_txt, max_len=HP["max_len"]); inf_s = time.time() - t
    np.save(REC / f"enc_logits_{arm}.npy", L)
    out = dict(arm=arm, **de.summarize(de.softmax(L), te_y, K), train_seconds=info["train_seconds"], test_inference_seconds=inf_s,
               epoch_log=info["epoch_log"], peak_rss_mb=info["peak_rss_mb"], hp=HP, **(extra or {}))
    de.save_json(REC / f"enc_{arm}.json", out)
    de.say(f"ARM {arm}: test accuracy {out['acc']:.3f} (Wilson {out['wilson_lo']:.3f} to {out['wilson_hi']:.3f}), macro-F1 {out['macro_f1']:.3f}, "
           f"ECE {out['ece']:.3f}, trained in {info['train_seconds'] / 60:.1f} min")
    return L


def hard_arm(arm, texts, y, keep=None, save_model=False):
    if (REC / f"enc_{arm}.json").exists():
        de.say(f"ARM {arm}: already done"); return
    if keep is not None:
        texts = [t for t, k in zip(texts, keep) if k]; y = y[keep]
    model, tok, info = de.train(STUDENT, texts, y, num_labels=K, epochs=EPOCHS_2K if len(texts) < 3000 else EPOCHS_POOL,
                                val_texts=v_txt, val_y=v_y, tag=arm, **HP)
    if save_model:
        model.save_pretrained(MODELS / arm); tok.save_pretrained(MODELS / arm)
    finish(arm, model, tok, info, dict(n_train=len(texts)))


# 1 to 3: hard-label students on the 2,000 messages
hard_arm("gold", g_txt, gold, save_model=True)
for arm, fname in (("haiku", "teacher_labels.jsonl"), ("larger_llm", "teacher_labels_opus.jsonl")):
    y = llm_labels(fname); hard_arm(arm, g_txt, y, keep=y >= 0)

# 4: the larger encoder as teacher
if not (REC / "enc_teacher.json").exists():
    model, tok, info = de.train(TEACHER, g_txt, gold, num_labels=K, epochs=EPOCHS_2K, val_texts=v_txt, val_y=v_y, tag="teacher", **HP)
    t = time.time(); PL = de.predict_logits(model, tok, p_txt, max_len=HP["max_len"]); pool_s = time.time() - t
    np.save(REC / "enc_teacher_pool_logits.npy", PL)
    pool_acc = float((PL.argmax(1) == p_y).mean())
    de.say(f"teacher labeled {len(p_txt)} pool messages in {pool_s:.0f} s ({pool_s / len(p_txt) * 1000:.1f} ms each); accuracy against the hidden gold labels {pool_acc:.3f}")
    finish("teacher", model, tok, info, dict(pool_inference_seconds=pool_s, pool_accuracy=pool_acc, pool_n=len(p_txt)))
    del model
PL = np.load(REC / "enc_teacher_pool_logits.npy")

# 5 and 6: students on the teacher's labels for the pool
if not (REC / "enc_soft.json").exists():
    model, tok, info = de.train(STUDENT, p_txt, de.softmax(PL, TEMP), num_labels=K, epochs=EPOCHS_POOL, soft=True, temperature=TEMP,
                                val_texts=v_txt, val_y=v_y, tag="soft", **HP)
    model.save_pretrained(MODELS / "soft"); tok.save_pretrained(MODELS / "soft")
    finish("soft", model, tok, info, dict(n_train=len(p_txt), temperature=TEMP)); del model
hard_arm("hard", p_txt, PL.argmax(1))
de.say("FULL DONE")
