"""Second probe: does a higher head learning rate fix the slow learning seen in exp_enc_probe? Gold arm only, validation slice only
(the choice is made here once and then applied to every arm). Run from the repo root: python data/results/18_distillation/exp_enc_probe2.py"""
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, ".")
import distill_encoders as de
torch.set_num_threads(4)
D = de.load_data()
idx = np.array(json.load(open(de.REC / "sample_idx.json")))
rest = np.setdiff1d(np.arange(len(D["tr_text"])), idx); val_idx = np.random.default_rng(0).choice(rest, 500, replace=False)
texts = [D["tr_text"][i] for i in idx]; y = D["ytr"][idx]; vt = [D["tr_text"][i] for i in val_idx]; vy = D["ytr"][val_idx]
out = {}
for head_lr in (1e-3, 3e-3):
    m, tok, info = de.train("BAAI/bge-small-en-v1.5", texts, y, num_labels=D["K"], epochs=3, lr=1e-4, head_lr=head_lr, val_texts=vt, val_y=vy, tag=f"small-gold head_lr={head_lr}")
    out[str(head_lr)] = info; del m
Path(de.REC / "result_enc_probe2.json").write_text(json.dumps(out, indent=1, default=float)); de.say("PROBE2 DONE")
