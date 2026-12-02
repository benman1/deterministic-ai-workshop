"""Probe for part 2 of notebook 18 (run from the repo root: python data/results/18_distillation/exp_enc_probe.py).

Question: how long does fine-tuning take on this CPU for a 33M and a 110M encoder (a 335M encoder was skipped: its 1.3 GB weights do not fit the shared server's free disk), and does a short run
on the 2,000 gold-labeled messages learn at all? Output decides the teacher size and the epoch counts before the
full run. Reads the notebook's cache; writes result_enc_probe.json."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, ".")
import distill_encoders as de

torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
D = de.load_data()
idx = np.array(json.load(open(de.REC / "sample_idx.json")))
rest = np.setdiff1d(np.arange(len(D["tr_text"])), idx)
rng = np.random.default_rng(0)
val_idx = rng.choice(rest, 500, replace=False)  # monitoring slice, outside the 2,000 and outside the pool
texts = [D["tr_text"][i] for i in idx]; y = D["ytr"][idx]
vt = [D["tr_text"][i] for i in val_idx]; vy = D["ytr"][val_idx]
de.say(f"gold sample {len(texts)} messages, validation {len(vt)}, mean message length {np.mean([len(t.split()) for t in texts]):.1f} words")

res = {}
for name in ("BAAI/bge-small-en-v1.5", "BAAI/bge-base-en-v1.5"):  # large (1.3 GB) skipped: shared server disk
    t = time.time()
    model, tok, info = de.train(name, texts, y, num_labels=D["K"], epochs=1, lr=1e-4, val_texts=None, tag="timing", max_steps=4)
    per_step = info["train_seconds"] / 4
    t_inf = time.time(); de.predict_logits(model, tok, vt[:256]); inf = (time.time() - t_inf) / 256
    res[name] = dict(params_m=info["params_m"], seconds_per_step_bs32=per_step, inference_ms_per_message=inf * 1000, peak_rss_mb=info["peak_rss_mb"])
    de.say(f"TIMING {name}: {per_step:.2f} s per training step (batch 32), {inf * 1000:.1f} ms per message inference, peak RSS {info['peak_rss_mb']:.0f} MB; "
           f"estimate for 2,000 examples x 8 epochs = {2000 / 32 * 8 * per_step / 60:.0f} min")
    del model

de.say("LEARNING CHECK: small student, 2,000 gold messages, 3 epochs, lr 1e-4")
model, tok, info = de.train("BAAI/bge-small-en-v1.5", texts, y, num_labels=D["K"], epochs=3, lr=1e-4, val_texts=vt, val_y=vy, tag="small-gold")
res["learning_check"] = info
Path(de.REC / "result_enc_probe.json").write_text(json.dumps(res, indent=1, default=float))
de.say("PROBE DONE")
