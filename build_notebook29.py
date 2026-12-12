"""Build and run 29_quantize_and_gate_a_local_llm.ipynb: what quantization does, what it cost on the 200 Meridian messages (recorded runs), a release gate for a quantized build,
and a live test of constrained output against a local llama-server. Run from the repo root: .venv/bin/python build_notebook29.py"""
import nbformat
from nbclient import NotebookClient

MD, CODE = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
nb = nbformat.v4.new_notebook()
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}
C = nb.cells

C.append(MD("""# 29 Quantize a local model and gate the build

A 4-bit file is about 60% of the size of an 8-bit one (a third of the 16-bit file) and answers faster. Whether it routes customer messages as well is a measurement. This notebook shows what quantization does to a set of weights, reads the recorded runs of Qwen3 at 16, 8 and 4 bits on the 200 Meridian test messages (`data/results/28_gguf_levels`, run on a 4-core server with llama.cpp build b12318), applies a release gate to each build, and then tests on this machine whether constraining the output to the route list removes invented routes.

**What these runs are.** One model family, one task, 200 messages that are 40 scenarios of five variants. The five variants of a scenario resemble each other, so the intervals below resample whole scenarios. The recorded runs were made once, with temperature 0 and a fixed seed."""))

C.append(CODE("""import json, math, os, subprocess, sys, time, urllib.request
from pathlib import Path
import numpy as np
import meridian
REC = Path("data/results/28_gguf_levels"); wilson = meridian.wilson"""))

C.append(MD("""## 1. What quantization does to eight weights

Each weight is divided by a scale, rounded to a whole number between -7 and 7 (the 4-bit range used here), and stored. To use it, the stored number is multiplied by the scale again. The scale is the largest absolute weight divided by 7. One scale for all weights lets the biggest weight set the step size for everyone; a scale per block of four lets the small weights in a block with no big weight keep more detail."""))

C.append(CODE("""w = np.array([0.42, -0.07, 0.19, -0.88, 0.03, 0.55, -0.31, 0.12])
def quantize(w, block):
    out = np.empty_like(w); q = np.empty(len(w), int); scales = []
    for i in range(0, len(w), block):
        b = w[i:i+block]; s = np.abs(b).max() / 7; scales.append(s); qi = np.round(b / s).astype(int); q[i:i+block] = qi; out[i:i+block] = qi * s
    return q, out, scales
for name, block in (("one scale for all eight", 8), ("one scale per block of four", 4)):
    q, back, scales = quantize(w, block); err = np.abs(w - back)
    print(f"{name}: scales {[round(s, 3) for s in scales]}; stored {q.tolist()}; mean rounding error {err.mean():.3f}; largest {err.max():.3f}")"""))

C.append(MD("""## 2. What it cost on 200 messages

The task: read one customer message and name the one of eight teams it belongs to, with the answer constrained to the list of teams. The table is read from the recorded run."""))

C.append(CODE("""summ = json.load(open(REC / "summary.json")); print(summ["hardware"], "|", summ["runtime"], "|", summ["task"])
show = [r for r in summ["rows"] if r["model"].startswith("Qwen3") and "official" not in r["model"]]
print(f"{'build':<20}{'file GB':>8}{'reply tok/s':>12}{'median s':>9}{'right of 200':>13}{'95% Wilson':>16}{'parse fails':>12}")
for r in show:
    lo, hi = wilson(r["correct"], r["n"]); print(f"{r['model']:<20}{r['size_gb']:>8.2f}{r['reply_tok_s']:>12.1f}{r['median_s']:>9.1f}{r['correct']:>13d}{lo:>9.3f} to {hi:.3f}{r['parse_fail']:>8d}")"""))

C.append(MD("""Model size separates the rows: Qwen3-0.6B is right on about 40% and Qwen3-1.7B on about 77% at every bit width. The next cells compare the 1.7B builds message by message against its 16-bit file, because the same 200 messages went through each build."""))

C.append(CODE("""test = json.load(open("gguf_levels/triage_test.json"))["test"]; ids = [r["id"] for r in test]; label = {r["id"]: r["label"] for r in test}
clusters = np.array([i.rsplit("-", 1)[0] for i in ids])
def preds(name): return json.load(open(REC / "raw" / f"preds_{name}.json"))
builds = {"16-bit": "Qwen3-1.7B-f16.gguf", "8-bit": "Qwen3-1.7B-own-Q8_0.gguf", "4-bit": "Qwen3-1.7B-own-Q4_K_M.gguf"}
P = {k: preds(v) for k, v in builds.items()}
ok = {k: np.array([P[k][i] == label[i] for i in ids]) for k in P}
same = {k: np.array([P[k][i] == P["16-bit"][i] for i in ids]) for k in P}
rng = np.random.default_rng(20261210); uniq = np.unique(clusters); idx_by = {c: np.where(clusters == c)[0] for c in uniq}
def paired_loss(a, b, n_boot=5000):
    # accuracy of build a minus accuracy of the 16-bit build b, resampling whole scenarios
    d = a.astype(float) - b.astype(float); stats = np.empty(n_boot)
    for t in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True); stats[t] = d[np.concatenate([idx_by[c] for c in pick])].mean()
    return d.mean(), np.percentile(stats, 2.5), np.percentile(stats, 97.5)
for k in ("8-bit", "4-bit"):
    m, lo, hi = paired_loss(ok[k], ok["16-bit"])
    print(f"{k}: accuracy change against 16-bit {m:+.3f} (scenario bootstrap 95%: {lo:+.3f} to {hi:+.3f}); same route as 16-bit on {same[k].sum()} of 200; answers that differ: {(~same[k]).sum()}")"""))

C.append(MD("""## 3. A release gate for a quantized build

The gate is a list of pass or fail checks, with numbers fixed before the build is measured. **These thresholds are examples written for this notebook; replace them with yours.** The model's size budget is 2 GB of file, the accuracy floor is the 16-bit build's own accuracy minus 5 points, and the build must give the same route as the 16-bit build on at least 90% of messages."""))

C.append(CODE("""by_name = {r["model"]: r for r in summ["rows"]}
sizes = {"16-bit": by_name["Qwen3-1.7B F16"], "8-bit": by_name["Qwen3-1.7B Q8_0"], "4-bit": by_name["Qwen3-1.7B Q4_K_M"]}
SIZE_GB, MIN_AGREE, MAX_LOSS_LOWER, MAX_PARSE_FAIL, MAX_MEDIAN_S = 2.0, 0.90, -0.05, 0, 8.0
for k in ("16-bit", "8-bit", "4-bit"):
    r = sizes[k]; m, lo, hi = paired_loss(ok[k], ok["16-bit"]) if k != "16-bit" else (0.0, 0.0, 0.0)
    checks = [("file within 2 GB", r["size_gb"] <= SIZE_GB), ("no reply outside the list", r["parse_fail"] <= MAX_PARSE_FAIL),
              ("loss against 16-bit: lower end of the interval no worse than -0.05", lo >= MAX_LOSS_LOWER),
              ("same route as 16-bit on at least 90% of messages", same[k].mean() >= MIN_AGREE), ("median reply within 8 s", r["median_s"] <= MAX_MEDIAN_S)]
    print(f"{k}: " + ("RELEASE" if all(c for _, c in checks) else "HOLD") + "  " + "; ".join(f"{'pass' if c else 'FAIL'} {n}" for n, c in checks))"""))

C.append(MD("""The 16-bit file is held on size (4.07 GB). The 8-bit file is held on size only (2.17 GB): its loss against 16-bit is 1.5 points (interval -3.5 to +0.5) and 194 of 200 messages get the same route. The 4-bit file fits the size budget and is the fastest, and it is held on two checks: the interval for its loss against 16-bit runs from -10.0 to +6.0 points, and 36 of 200 messages get a different route (82% the same, against the 90% the gate asks). Its count of right answers (152 against 156) looks the same as 16-bit; the answers underneath are not. A pass on this gate would say that on these 200 messages the loss is not shown to be larger than 5 points. It would say nothing about messages unlike these.

## 4. Constrained output, on this machine

llama.cpp turns a JSON schema into a grammar, and the server can then only produce tokens the grammar allows. Below, 40 messages go to a Qwen3-0.6B 8-bit server on this machine twice: once asking for JSON in words only, once with the schema that lists the eight teams. The check counts replies that are valid JSON and name one of the eight teams. The server is the small 0.6B model, so the run is quick; it is a different and smaller model than the 1.7B used for the format test on the slides."""))

C.append(CODE("""BIN = Path(os.environ.get("LLAMA_DIR", "local_llm_bin/llama-b12318")); GGUF = Path(os.environ.get("GGUF", "local_llm_bin/Qwen3-0.6B-Q8_0.gguf")); PORT = 18093
env = {**os.environ, "LD_LIBRARY_PATH": str(BIN), "DYLD_LIBRARY_PATH": str(BIN)}
srv = subprocess.Popen([str(BIN / "llama-server"), "-m", str(GGUF), "--host", "127.0.0.1", "--port", str(PORT), "--offline", "-np", "1", "--seed", "1", "-t", "4", "-c", "1024", "--jinja"],
                       stdout=open("/dev/null", "w"), stderr=subprocess.STDOUT, env=env)
import atexit; atexit.register(lambda: srv.poll() is None and srv.terminate())
for _ in range(90):
    try: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2); break
    except Exception: time.sleep(1)
else: raise SystemExit("server did not come up")
menu = json.load(open("gguf_levels/triage_test.json"))["menu"]; ROUTES = meridian.ROUTES
def ask(text, constrained):
    content = f"Route this customer message from a travel company to exactly one team.\\nTeams:\\n{menu}\\n\\nMessage: {text}\\n\\n" + ("Answer with the team name only." if constrained else 'Reply with JSON like {"route": "<team>"} and nothing else.') + " /no_think"
    body = {"messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": 60, "cache_prompt": False, "seed": 1}
    if constrained: body["response_format"] = {"type": "json_schema", "json_schema": {"name": "r", "strict": True, "schema": {"type": "object", "properties": {"route": {"type": "string", "enum": ROUTES}}, "required": ["route"], "additionalProperties": False}}}
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=300).read())["choices"][0]["message"]["content"]
def valid(reply):
    try: return json.loads(reply)["route"] in ROUTES
    except Exception: return False
sample = test[::5][:40]; res = {False: [], True: []}
for n, r in enumerate(sample):
    for c in (False, True):
        rep = ask(r["text"], c); res[c].append(valid(rep))
    print(f"{n+1:2d} valid without schema: {res[False][-1]!s:<5} with schema: {res[True][-1]}", flush=True)
for c in (False, True):
    k = sum(res[c]); lo, hi = wilson(k, len(sample)); print(f"{'with' if c else 'without'} schema: {k} of {len(sample)} valid replies (Wilson 95%: {lo:.3f} to {hi:.3f})")
srv.terminate(); srv.wait()"""))

C.append(MD("""**Reading the result.** On these 40 messages both versions gave 40 of 40 valid replies, so this run shows no failure to prevent: the prompt alone was enough for this model on this sample (Wilson lower bound 91%). The schema removes the possibility, because the server can only emit the eight names; the prompt alone only makes a failure unlikely. The failure the slides show (a reply that is valid JSON with a route that does not exist) was measured on 200 messages with the 1.7B model and a different prompt. Run the same two prompts on your own model and messages before relying on the prompt alone."""))

client = NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": "."}})
client.execute()
nbformat.write(nb, "29_quantize_and_gate_a_local_llm.ipynb")
print("wrote 29_quantize_and_gate_a_local_llm.ipynb")
