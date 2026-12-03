"""Append part 2 to 18_distillation_and_self_training.ipynb without re-running part 1.

Part 2's code cells need the first half's setup (cells 2, 4 and 6: data, embeddings, helpers, teacher labels). This script builds a temporary
notebook from those three cells plus the new cells, executes it, and appends only the new cells, with their outputs, to the original notebook.
Part 1's stored outputs are left as they are. Run from the repo root: python build_part2_notebook18.py   (needs the enc_*.json records)"""
import copy
import json
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

NB = Path("18_distillation_and_self_training.ipynb")
nb = nbformat.read(NB, as_version=4)
# drop a previous part 2 (everything from the part-2 heading on) so the script can be rerun
cut = next((i for i, c in enumerate(nb.cells) if c.cell_type == "markdown" and c.source.startswith("## Part 2")), None)
if cut is not None:
    nb.cells = nb.cells[:cut]
setup = [copy.deepcopy(nb.cells[i]) for i in (2, 4, 6)]
for c in setup:
    c.outputs = []

MD = lambda s: nbformat.v4.new_markdown_cell(s)
CODE = lambda s: nbformat.v4.new_code_cell(s)
new = []

new.append(MD("""## Part 2: fine-tuned encoders, a larger encoder as teacher, what each arm costs, and int8 serving

Part 1 trained a logistic regression on frozen embeddings. Four questions remain, and this part answers them on the same Banking77 messages, the same 2,000-message sample and the same recorded teacher labels.

1. Does fine-tuning the whole small encoder (`bge-small-en-v1.5`, 33M parameters, with a 77-way classification head) change what the student inherits from its teacher?
2. Can a larger fine-tuned encoder (`bge-base-en-v1.5`, 110M parameters) trained on the same 2,000 gold messages teach the small one using **soft labels**, meaning its full probability distribution over the 77 intents instead of one label? It labels the 7,503 training messages that the 2,000 do not cover, and the student never sees a human label.
3. What does each route cost in language-model tokens and in CPU time, at the prices stored in `cost_sheet.py`?
4. What does int8 quantization of the trained student cost in accuracy, and what does it buy in file size and latency on CPU?

The training runs take about two hours on four CPU cores, so they are scripts and this part reads their records: `data/results/18_distillation/exp_enc_full.py` (students and teacher), `exp_enc_int8.py` (serving), `distill_encoders.py` (helpers), and the `enc_*.json` and `enc_logits_*.npy` files they write. One seed per arm; every arm uses the same settings (learning rate 1e-4, 3e-3 for the head, batch 32, 8 epochs on 2,000 examples and 3 epochs on the 7,503-message pool), chosen once on a 500-message monitoring slice of the gold arm."""))

new.append(CODE("""import sys; sys.path.insert(0, ".")
import distill_encoders as de
from cost_sheet import PRICES, hosted_per_million, local_dollars_per_hour, M as MILLION

R = lambda name: json.load(open(REC / f"enc_{name}.json"))
LG = lambda name: np.load(REC / f"enc_logits_{name}.npy")
sample_gold = ytr[idx]
T2 = {r["id"]: r["label"] for r in map(json.loads, open(REC / "teacher_labels_opus.jsonl"))}
tl2 = np.array([cid.get(T2[i], -1) for i in range(2000)])

# Part 1 students, refit here on the same 2,000 messages: logistic regression on frozen embeddings
ok = {}; rows = []
def lr_arm(name, y, keep=None):
    X = Etr[idx]
    if keep is not None: X, y = X[keep], y[keep]
    o, acc, f1, e = evaluate(fit(X, y)); ok[name] = o; lo, hi = wilson(int(o.sum()), len(o))
    rows.append((name, "frozen embeddings + logistic regression", acc, lo, hi, f1, e))
lr_arm("gold labels", sample_gold); lr_arm("smaller model's labels", tl, tl >= 0); lr_arm("larger model's labels", tl2, tl2 >= 0)

# Part 2 students: fine-tuned bge-small
names = {"gold": "gold labels", "haiku": "smaller model's labels", "larger_llm": "larger model's labels",
         "soft": "teacher encoder, soft labels, 7,503 pool messages", "hard": "teacher encoder, hard labels, 7,503 pool messages"}
for a, label in names.items():
    r = R(a); ok[label + " (fine-tuned)"] = LG(a).argmax(1) == yte
    rows.append((label, "fine-tuned bge-small + head", r["acc"], r["wilson_lo"], r["wilson_hi"], r["macro_f1"], r["ece"]))
r = R("teacher"); ok["teacher"] = LG("teacher").argmax(1) == yte
rows.append(("the teacher itself, trained on the 2,000 gold messages", "fine-tuned bge-base + head", r["acc"], r["wilson_lo"], r["wilson_hi"], r["macro_f1"], r["ece"]))
rows_all = list(rows)
print(f"{'labels the student trained on':<54}{'student':<42}{'accuracy [Wilson 95%]':<26}{'macro-F1':>9}{'ECE':>7}")
for name, st, acc, lo, hi, f1, e in rows: print(f"{name:<54}{st:<42}{acc:.3f} [{lo:.3f}, {hi:.3f}]   {f1:>8.3f}{e:>7.3f}")"""))

new.append(CODE("""def mc(a, b, la, lb):
    n10, n01, p = de.mcnemar(a, b); print(f"{la} vs {lb}: only first right {n10}, only second right {n01}, exact McNemar p = {p:.3g}")
G, H, S, S0, TE = ok["gold labels (fine-tuned)"], ok["smaller model's labels (fine-tuned)"], ok["teacher encoder, soft labels, 7,503 pool messages (fine-tuned)"], ok["teacher encoder, hard labels, 7,503 pool messages (fine-tuned)"], ok["teacher"]
mc(G, ok["gold labels"], "fine-tuned student on gold labels", "frozen-embedding student on gold labels")
mc(H, ok["smaller model's labels"], "fine-tuned student on smaller model's labels", "frozen-embedding student on the same labels")
mc(S, G, "student on teacher-encoder soft labels", "student on gold labels")
mc(S, H, "student on teacher-encoder soft labels", "student on smaller model's labels")
mc(S, S0, "soft labels", "hard labels from the same teacher")
mc(TE, S, "the teacher encoder", "its student on soft labels")
rt = R("teacher")
print(f"teacher: accuracy on the 7,503 pool messages against their hidden gold labels {rt['pool_accuracy']:.3f}; labeled the pool in {rt['pool_inference_seconds']:.0f} s ({rt['pool_inference_seconds'] / rt['pool_n'] * 1000:.1f} ms per message)")
for a in ("gold", "haiku", "larger_llm", "teacher", "soft", "hard"):
    e = R(a)["epoch_log"]; print(f"{a:<11} {R(a)['train_seconds'] / 60:5.1f} min training, {len(e)} epochs, final monitoring-slice accuracy {e[-1]['val_acc']:.3f}")"""))

new.append(CODE("""from transformers import AutoTokenizer
tk = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")
ntok = lambda s: len(tk(s, add_special_tokens=False)["input_ids"])   # WordPiece tokens: a proxy for a language model's tokens
INSTR, PER_CALL = 150, 400                                           # assumed instruction length; messages per labeling call, as in part 1
names_tok = ntok(", ".join(classes))
rest_ = np.setdiff1d(np.arange(len(tr)), idx); val_ = np.random.default_rng(0).choice(rest_, 500, replace=False); pool_ = np.setdiff1d(rest_, val_)
def labeling_tokens(ids):
    msg = sum(ntok(tr[i]["text"]) for i in ids); calls = math.ceil(len(ids) / PER_CALL)
    return msg + calls * (names_tok + INSTR), len(ids) * (np.mean([ntok(c) for c in classes]) + 2)
usd = lambda tin, tout, p: (tin * p["in"] + tout * p["out"]) / MILLION
cpu_usd_h = local_dollars_per_hour()
print(f"77 intent names = {names_tok} tokens; prompt overhead per call {names_tok + INSTR} tokens; CPU cost assumption ${cpu_usd_h:.3f} per hour (cost_sheet.py: $1,000 machine over 3 years plus 30 W at $0.30/kWh)")
print(f"{'route':<64}{'LLM tokens in/out':>20}{'nano':>9}{'haiku':>9}{'CPU min':>9}{'CPU $':>8}")
def line(route, tin, tout, cpu_s):
    print(f"{route:<64}{f'{tin:,.0f} / {tout:,.0f}':>20}{usd(tin, tout, PRICES['gpt-5-nano']):>9.4f}{usd(tin, tout, PRICES['claude-haiku-5.5']):>9.4f}{cpu_s / 60:>9.1f}{cpu_s / 3600 * cpu_usd_h:>8.4f}")
tin, tout = labeling_tokens(idx)
line("student on a language model's labels for 2,000 messages", tin, tout, R("haiku")["train_seconds"])
tin_p, tout_p = labeling_tokens(pool_)
line("same language-model labeling for the 7,503 pool messages (not run)", tin_p, tout_p, R("hard")["train_seconds"])
enc_cpu = R("teacher")["train_seconds"] + R("teacher")["pool_inference_seconds"] + R("soft")["train_seconds"]
line("encoder teacher: needs 2,000 gold labels (not priced), then CPU only", 0, 0, enc_cpu)
print("The two language models' labels for the 2,000 messages came from sub-agents at no API cost; the dollar columns are arithmetic from list prices (cost_sheet.py, read 12 November 2026) and WordPiece token counts, not an invoice. Human labeling is not priced here.")
# serving a decision: one message per call to a hosted model with the 77 names in every prompt, against the int8 student on CPU
mean_msg = np.mean([ntok(tr[i]["text"]) for i in idx]); mean_lab = np.mean([ntok(c) for c in classes]) + 2
for nm, p in PRICES.items():
    print(f"hosted {nm}, every message sent with the 77 names: ${hosted_per_million(1000 * (names_tok + INSTR + mean_msg), 1000 * mean_lab, p):,.2f} per million decisions")"""))

new.append(CODE("""rows = []
for a in ("gold", "soft"):
    p = REC / f"enc_int8_{a}.json"
    if not p.exists(): continue
    r = json.load(open(p)); d = r["mcnemar_fp32_vs_int8"]
    print(f"student trained on {names[a]}:")
    print(f"  fp32 {r['fp32']['acc']:.3f} [{r['fp32']['wilson_lo']:.3f}, {r['fp32']['wilson_hi']:.3f}] ECE {r['fp32']['ece']:.3f} | int8 {r['int8']['acc']:.3f} [{r['int8']['wilson_lo']:.3f}, {r['int8']['wilson_hi']:.3f}] ECE {r['int8']['ece']:.3f}")
    print(f"  int8 minus fp32 {r['diff_int8_minus_fp32']:+.4f}; only fp32 right {d['only_fp32_right']}, only int8 right {d['only_int8_right']}, McNemar p = {d['p']:.3g}; same label on {r['agreement']:.1%}")
    print(f"  file {r['fp32_mb']:.0f} MB -> {r['int8_mb']:.0f} MB | batch 1 median {r['fp32_batch1_ms']['median']:.1f} -> {r['int8_batch1_ms']['median']:.1f} ms (p95 {r['fp32_batch1_ms']['p95']:.1f} -> {r['int8_batch1_ms']['p95']:.1f}) | batch 32 {r['fp32_batch32_msgs_per_s']:.0f} -> {r['int8_batch32_msgs_per_s']:.0f} messages per second | load average at run {r['load_avg'][0]:.1f}")
    cpu_h = MILLION * (r['int8_batch1_ms']['median'] / 1000) / 3600
    print(f"  CPU cost per million decisions at batch 1 (cost_sheet assumptions): ${cpu_h * cpu_usd_h:,.2f} ({cpu_h:,.1f} CPU hours)")"""))

new.append(MD("""**Goal.** Repeat the three students that decide the main comparison (gold labels, teacher soft labels, teacher hard labels) with two more student seeds. The teacher and its pool labels stay fixed, so this measures how much the student's initialization and batch order matter, not the teacher's. Script: `exp_enc_seeds.py`."""))

new.append(CODE("""print(f"{'student':<8}{'seed 0':>8}{'seed 1':>8}{'seed 2':>8}{'mean':>8}{'ECE mean':>10}")
ok_s = {}
for a in ("gold", "soft", "hard"):
    ns = [a, a + "_seed1", a + "_seed2"]; rs = [R(n) for n in ns]; ok_s[a] = [LG(n).argmax(1) == yte for n in ns]
    print(f"{a:<8}" + "".join(f"{r['acc']:>8.3f}" for r in rs) + f"{np.mean([r['acc'] for r in rs]):>8.3f}{np.mean([r['ece'] for r in rs]):>10.3f}")
for i, sd in enumerate((0, 1, 2)):
    de_ = de.mcnemar(ok_s["soft"][i], ok_s["gold"][i]); print(f"seed {sd}: soft vs gold, only soft right {de_[0]}, only gold right {de_[1]}, exact McNemar p = {de_[2]:.3f}")"""))

new.append(MD("""**Goal.** Test whether quantization-aware training (QAT) shrinks the int8 loss. Both arms continue the gold student for three more epochs on the same 2,000 messages. The control arm trains in plain fp32. The QAT arm rounds each linear layer's weights (per output channel, int8) and inputs (per tensor, dynamic uint8) in the forward pass and passes gradients through the rounding (a straight-through estimator). Both are then exported and quantized with ONNX Runtime's dynamic int8, the same path as before. Script: `exp_enc_qat.py`."""))

new.append(CODE("""for a, label in (("ctrl", "3 more fp32 epochs (control)"), ("qat", "3 more epochs with int8 rounding (QAT)")):
    r = json.load(open(REC / f"enc_qat_{a}.json")); d = r["mcnemar_fp32_vs_int8"]
    print(f"{label}: fp32 {r['fp32']['acc']:.3f} [{r['fp32']['wilson_lo']:.3f}, {r['fp32']['wilson_hi']:.3f}], int8 {r['int8']['acc']:.3f} [{r['int8']['wilson_lo']:.3f}, {r['int8']['wilson_hi']:.3f}], "
          f"int8 minus fp32 {r['diff_int8_minus_fp32']:+.4f}, only fp32 right {d['only_fp32_right']}, only int8 right {d['only_int8_right']}, McNemar p = {d['p']:.3f}, same label {r['agreement']:.1%}")
g = json.load(open(REC / "enc_int8_gold.json"))
print(f"reference, gold student quantized after training, no extra epochs: fp32 {g['fp32']['acc']:.3f}, int8 {g['int8']['acc']:.3f}, diff {g['diff_int8_minus_fp32']:+.4f}, McNemar p = {g['mcnemar_fp32_vs_int8']['p']:.3f}")"""))

new.append(CODE("""import matplotlib.pyplot as plt
order = [(r[0] + " | " + r[1].replace("frozen embeddings + logistic regression", "frozen+LR").replace("fine-tuned ", ""), r[2], r[3], r[4]) for r in rows_all]
fig, ax = plt.subplots(figsize=(10, 4.4))
ys = np.arange(len(order))[::-1]
for y_, (n, a, lo, hi) in zip(ys, order):
    ax.errorbar(a, y_, xerr=[[a - lo], [hi - a]], fmt="o", color="#1f5f99", capsize=3)
ax.set_yticks(ys); ax.set_yticklabels([o[0] for o in order], fontsize=8); ax.set_xlabel("test accuracy, 3,080 messages (Wilson 95% interval)", fontsize=9)
ax.axvline(order[0][1], color="grey", lw=0.6, ls=":"); ax.grid(axis="x", alpha=0.3); plt.tight_layout()
plt.savefig(REC / "part2_accuracy.png", dpi=150); plt.show()"""))

takeaways = Path("part2_takeaways.md")
if takeaways.exists():
    new.append(MD(takeaways.read_text()))

tmp = nbformat.v4.new_notebook(); tmp.metadata = nb.metadata; tmp.cells = setup + new
NotebookClient(tmp, timeout=3600, kernel_name="python3").execute()
done = tmp.cells[len(setup):]
nb.cells = nb.cells + done
nbformat.write(nb, NB)
print("appended", len(done), "cells; notebook now has", len(nb.cells), "cells")
