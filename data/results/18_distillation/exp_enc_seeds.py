"""Part 2 of notebook 18: extra training seeds for the gold, soft and hard students.
Run from the repo root: python -u data/results/18_distillation/exp_enc_seeds.py 1 2
The teacher and its pool labels are fixed (the seed-0 run); only the student's initial head, batch order and dropout change.
Writes enc_<arm>_seed<N>.json and enc_logits_<arm>_seed<N>.npy."""
import json, sys, time
import numpy as np, torch
sys.path.insert(0, ".")
import distill_encoders as de
torch.set_num_threads(4)
REC = de.REC
D = de.load_data(); K = D["K"]
idx = np.array(json.load(open(REC / "sample_idx.json")))
rest = np.setdiff1d(np.arange(len(D["tr_text"])), idx)
val_idx = np.random.default_rng(0).choice(rest, 500, replace=False); pool_idx = np.setdiff1d(rest, val_idx)
txt = lambda ii: [D["tr_text"][i] for i in ii]
g_txt, gold, v_txt, v_y, p_txt = txt(idx), D["ytr"][idx], txt(val_idx), D["ytr"][val_idx], txt(pool_idx)
PL = np.load(REC / "enc_teacher_pool_logits.npy")
HP = dict(lr=1e-4, head_lr=3e-3, batch_size=32, max_len=48)
for seed in map(int, sys.argv[1:]):
    for arm in ("gold", "soft", "hard"):
        name = f"{arm}_seed{seed}"
        if (REC / f"enc_{name}.json").exists():
            de.say(f"{name}: already done"); continue
        if arm == "gold": X, tgt, ep, kw = g_txt, gold, 8, {}
        elif arm == "soft": X, tgt, ep, kw = p_txt, de.softmax(PL, 2.0), 3, dict(soft=True, temperature=2.0)
        else: X, tgt, ep, kw = p_txt, PL.argmax(1), 3, {}
        model, tok, info = de.train("BAAI/bge-small-en-v1.5", X, tgt, num_labels=K, epochs=ep, val_texts=v_txt, val_y=v_y, tag=name, seed=seed, **HP, **kw)
        L = de.predict_logits(model, tok, D["te_text"]); np.save(REC / f"enc_logits_{name}.npy", L)
        out = dict(arm=name, seed=seed, **de.summarize(de.softmax(L), D["yte"], K), train_seconds=info["train_seconds"], epoch_log=info["epoch_log"], hp=HP)
        de.save_json(REC / f"enc_{name}.json", out)
        de.say(f"ARM {name}: test accuracy {out['acc']:.3f} (Wilson {out['wilson_lo']:.3f} to {out['wilson_hi']:.3f}), ECE {out['ece']:.3f}, {info['train_seconds'] / 60:.1f} min")
de.say("SEEDS DONE")
