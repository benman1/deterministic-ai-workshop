"""Build and run 30_offline_and_auditable_run.ipynb: the encoder-first cascade with a local llama.cpp server, run with outbound connections blocked, with records.
Parts A, B and C of the workshop's second hands-on block. It starts a real llama-server on 127.0.0.1 (needs local_llm_bin/llama-b12318 and local_llm_bin/Qwen3-0.6B-Q8_0.gguf,
see the README) and writes data/results/43_offline_and_auditable_run/. Run from the repo root: .venv/bin/python build_notebook30.py"""
import nbformat
from nbclient import NotebookClient

MD, CODE = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
nb = nbformat.v4.new_notebook()
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}
C = nb.cells

C.append(MD("""# 30 Run the cascade offline and keep records

A small encoder decides the messages it is sure about. A local language model (Qwen3-0.6B, 8-bit, served by llama.cpp on this machine) reads the rest. In this notebook that cascade runs with every outbound connection from Python blocked, and every decision lands in a record you can check afterwards.

**Part A** builds the cascade and sets the confidence threshold from the calibration messages. **Part B** runs 40 test messages (one per scenario) with the network guard on, watches the server's sockets, writes one record per decision, replays a decision, edits a record to see the chain break, and packs the evidence. **Part C** runs the checks from the production checklist that this machine can run, and a drift alarm on the escalation rate.

**What this proves and what it does not.** The guard stops connections from this Python process. The server is a separate process, so its sockets are listed with `lsof` during requests, and the server starts with `--offline`. A listing taken between requests can miss a connection that opens and closes inside a few milliseconds. Qwen3-0.6B is a small model: it is here to show the records, and its accuracy on the messages it receives is reported but too few messages are escalated to rank it."""))

C.append(CODE("""import json, math, os, platform, shutil, subprocess, sys, time, urllib.request
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, "private_local_llm")
import audit, meridian
OUT = Path("data/results/43_offline_and_auditable_run"); OUT.mkdir(parents=True, exist_ok=True)
BIN = Path(os.environ.get("LLAMA_DIR", "local_llm_bin/llama-b12318")); GGUF = Path(os.environ.get("GGUF", "local_llm_bin/Qwen3-0.6B-Q8_0.gguf"))
PUBLISHED_SHA256 = "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"   # Qwen/Qwen3-0.6B-GGUF, Qwen3-0.6B-Q8_0.gguf, the Hub's own value (read 10 Dec 2026)
PORT = 18092
print("server binary:", BIN / "llama-server", (BIN / "llama-server").exists(), "| model file:", GGUF, GGUF.exists())
print("model hash equals the publisher's:", audit.sha256_file(GGUF) == PUBLISHED_SHA256)"""))

C.append(MD("""## Part A. The cascade

The encoder is `bge-small` with a logistic head fitted on the 800 training messages. Its probabilities come from dividing the logits by a temperature fitted on the calibration messages. **Rule, written before looking at the test messages:** the confidence threshold is the lowest value on a grid (0.50 to 0.99 in steps of 0.01) at which the messages the encoder keeps are right at least 98% of the time on the calibration messages. Messages below the threshold go to the local language model."""))

C.append(CODE("""rows = {s: meridian.load(s) for s in ("train", "calibration", "test")}
E = meridian.cached_embeddings("bge-small")
y = {s: meridian.texts_labels(rows[s])[1] for s in rows}
head = LogisticRegression(C=10.0, max_iter=2000).fit(E["train"], y["train"])
def logits(X): return X @ head.coef_.T + head.intercept_
from scipy.optimize import minimize_scalar
def nll(T):
    z = logits(E["calibration"]) / T; z = z - z.max(1, keepdims=True); lp = z - np.log(np.exp(z).sum(1, keepdims=True))
    return -lp[np.arange(len(y["calibration"])), y["calibration"]].mean()
T = float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)
def probs(X):
    z = logits(X) / T; z = z - z.max(1, keepdims=True); p = np.exp(z); return p / p.sum(1, keepdims=True)
pc = probs(E["calibration"]); conf_c = pc.max(1); ok_c = pc.argmax(1) == y["calibration"]
grid = np.round(np.arange(0.50, 0.995, 0.01), 2)
good = [t for t in grid if ok_c[conf_c >= t].mean() >= 0.98 and (conf_c >= t).sum() > 0]
THR = float(good[0]); kept_c = conf_c >= THR
print(f"temperature {T:.3f}; threshold {THR:.2f}; on the {len(y['calibration'])} calibration messages the encoder keeps {kept_c.sum()} ({kept_c.mean():.1%}), right on {ok_c[kept_c].sum()} of them")
pt = probs(E["test"]); conf_t = pt.max(1); ok_t = pt.argmax(1) == y["test"]; kept_t = conf_t >= THR
lo, hi = meridian.wilson(int(ok_t[kept_t].sum()), int(kept_t.sum()))
print(f"test: kept {kept_t.sum()} of {len(kept_t)} ({kept_t.mean():.1%}); right on {ok_t[kept_t].sum()} of the kept (Wilson 95%: {lo:.3f} to {hi:.3f}); escalated {(~kept_t).sum()}")
np.savez(OUT / "head.npz", coef=head.coef_, intercept=head.intercept_, temperature=T, threshold=THR)"""))

C.append(MD("""**Optional: the published encoder.** Chelsea AI Ventures published the same kind of router on the Hugging Face Hub as `chelseaai/meridian-router-bge-small` (bge-small with a logistic head, returning one logit per route). The cell below downloads it once, scores the 200 test messages and compares it with the head fitted above. It needs a network connection for the download and is skipped when the Hub cannot be reached; nothing later depends on it. Part B runs with the network off and uses the head fitted above."""))

C.append(CODE("""HUB_ID = "chelseaai/meridian-router-bge-small"
try:
    from sentence_transformers import SentenceTransformer
    hub = SentenceTransformer(HUB_ID, device="cpu")
    texts_t = [r["text"] for r in rows["test"]]
    hub_logits = hub.encode(texts_t, batch_size=32)
    hub_pred = hub_logits.argmax(1)
    right = int((hub_pred == y["test"]).sum()); mine = (pt.argmax(1) == y["test"])
    lo, hi = meridian.wilson(right, len(texts_t))
    print(f"{HUB_ID}: {right} of {len(texts_t)} right (Wilson 95%: {lo:.3f} to {hi:.3f}); the head fitted above: {int(mine.sum())} of {len(texts_t)}")
    print("messages where the two disagree:", int((hub_pred != pt.argmax(1)).sum()))
except Exception as e:
    print("skipped: the Hub model could not be loaded (", type(e).__name__, ")")"""))

C.append(MD("""## Part B. Run offline and keep records

The server starts with `--offline` (no model downloads), bound to `127.0.0.1`, one slot, a fixed seed. The manifest below records the hash of the model file, the server binary and the head, the build, the command line and the seed. Every decision then writes one row to an insert-only table; each row carries the hash of the row before it."""))

C.append(CODE("""menu = json.load(open("gguf_levels/triage_test.json"))["menu"]; ROUTES = meridian.ROUTES
env = {**os.environ, "LD_LIBRARY_PATH": str(BIN), "DYLD_LIBRARY_PATH": str(BIN)}
cmd = [str(BIN / "llama-server"), "-m", str(GGUF), "--host", "127.0.0.1", "--port", str(PORT), "--offline", "-np", "1", "--seed", "1", "-t", "4", "-c", "1024", "--jinja"]
srv = subprocess.Popen(cmd, stdout=open(OUT / "server.log", "w"), stderr=subprocess.STDOUT, env=env)
import atexit; atexit.register(lambda: srv.poll() is None and srv.terminate())
def call_server(content):
    schema = {"type": "object", "properties": {"route": {"type": "string", "enum": ROUTES}}, "required": ["route"], "additionalProperties": False}
    body = {"messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": 32, "cache_prompt": False, "seed": 1,
            "response_format": {"type": "json_schema", "json_schema": {"name": "r", "strict": True, "schema": schema}}}
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=300).read())["choices"][0]["message"]["content"]
def slow_prompt(text): return f"Route this customer message from a travel company to exactly one team.\\nTeams:\\n{menu}\\n\\nMessage: {text}\\n\\nAnswer with the team name only. /no_think"
for _ in range(90):
    try: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2); break
    except Exception: time.sleep(1)
else: raise SystemExit("server did not come up")
build = subprocess.run([str(BIN / "llama-server"), "--version"], capture_output=True, text=True, env=env); build = (build.stdout + build.stderr).strip().splitlines()[-1]
manifest = audit.build_manifest({"model": GGUF, "server": BIN / "llama-server", "head": OUT / "head.npz"}, runtime=build, command=" ".join(cmd[1:]), seed=1,
                                platform=platform.platform(), published_model_sha256=PUBLISHED_SHA256)
json.dump(manifest, open(OUT / "manifest.json", "w"), indent=1)
print("server pid", srv.pid, "|", build); print("manifest", manifest["manifest_sha256"][:16], "| model", manifest["files"]["model"]["sha256"][:16], "| server file", manifest["files"]["server"]["sha256"][:16])"""))

C.append(CODE("""KEY = os.urandom(32); (OUT / "subject_key.bin").write_bytes(KEY)   # kept OUTSIDE the evidence pack; deleting it makes the references unlinkable
DB = OUT / "decisions.db"
if DB.exists(): DB.unlink()
log = audit.DecisionLog(DB)
N = 40; IDX = list(range(0, len(rows["test"]), 5))[:N]; test_rows = [rows["test"][j] for j in IDX]; watch = []   # one message per scenario: every fifth test message
assert len(test_rows) == N
def decide(i):
    r = test_rows[i]; p = pt[IDX[i]]; c = float(p.max()); route = ROUTES[int(p.argmax())]
    base = dict(subject_ref=audit.subject_ref(KEY, r["id"]), input_sha256=audit.sha256_text(r["text"]), manifest_sha256=manifest["manifest_sha256"], confidence=c)
    if c >= THR:
        return log.add(tier="encoder", model="bge-small+logistic", route=route, prompt=None, output=route, **base), "encoder", route
    prompt = slow_prompt(r["text"])
    pid = srv.pid
    out = call_server(prompt); watch.append(audit.server_connections(pid))
    return log.add(tier="llm", model=GGUF.name, route=json.loads(out)["route"], prompt=prompt, output=out, **base), "llm", json.loads(out)["route"]
t0 = time.time()
with audit.NetworkGuard() as blocked:
    for i in range(N):
        h, tier, route = decide(i)
        print(f"{i+1:2d} {tier:<7} conf {pt[IDX[i]].max():.2f}  {route:<22} true {test_rows[i]['label']:<22} chain {h[:10]}", flush=True)
right = sum(rr["route"] == t["label"] for rr, t in zip(log.rows(), test_rows)); sub = [(rr, t) for rr, t in zip(log.rows(), test_rows) if rr["tier"] == "llm"]
print(f"cascade right on {right} of {N}; the local model was right on {sum(rr['route'] == t['label'] for rr, t in sub)} of the {len(sub)} it read (too few to rank it)")
print(f"{N} decisions in {time.time()-t0:.1f} s; outbound attempts blocked: {len(blocked)}")
print("server sockets other than loopback, listed after each LLM call:", [w for w in watch if w] or "none")"""))

C.append(MD("""**The planted call.** The network-off test is only worth having if it fails when something does call out. Below, the same guard wraps a call to a public address. The test must report a failure."""))

C.append(CODE("""def network_off_test(fn):
    with audit.NetworkGuard() as blocked:
        try: fn()
        except audit.OutboundBlocked: pass
        except Exception: pass
    return len(blocked) == 0          # True = passed: nothing tried to leave
import socket
clean = network_off_test(lambda: [call_server(slow_prompt(test_rows[0]["text"]))])
planted = network_off_test(lambda: socket.create_connection(("93.184.216.34", 443), timeout=2))
print("cascade call alone passes the test:", clean, "| planted outbound call passes the test:", planted, "(it must be False)")
assert clean is True and planted is False"""))

C.append(CODE("""records = log.rows(); llm_recs = [r for r in records if r["tier"] == "llm"]
print(f"{len(records)} records, {len(llm_recs)} from the local model")
r0 = llm_recs[0]; print({k: (v if k not in ("prompt",) else v[:60] + "...") for k, v in r0.items() if k in ("id", "tier", "model", "route", "confidence", "output", "prompt")})
# replay every local-model decision: same prompt, same seed, temperature 0
replays = [audit.replay(r, lambda p: call_server(p)) for r in llm_recs]
print("replayed", len(replays), "decisions; byte-identical:", sum(x["identical"] for x in replays), "|", [x for x in replays if not x["identical"]] or "no differences")
json.dump(replays, open(OUT / "replay.json", "w"), indent=1)"""))

C.append(CODE("""last = log.last_hash(); (OUT / "last_hash.txt").write_text(last + "\\n"); log.close()
print("clean log:", audit.verify(DB, last))
import sqlite3
def tampered(sql):
    copy = OUT / "tampered.db"; shutil.copyfile(DB, copy)
    db = sqlite3.connect(copy); db.executescript("DROP TRIGGER decisions_no_update; DROP TRIGGER decisions_no_delete;"); db.executescript(sql); db.commit(); db.close()
    return copy
mid = records[len(records) // 2]["id"]
print("one route edited (row %d):" % mid, audit.verify(tampered(f"UPDATE decisions SET route='payment_dispute' WHERE id={mid};"), last))
print("last row deleted, hash not kept:", audit.verify(tampered(f"DELETE FROM decisions WHERE id={records[-1]['id']};")))
print("last row deleted, hash kept   :", audit.verify(tampered(f"DELETE FROM decisions WHERE id={records[-1]['id']};"), last))
(OUT / "tampered.db").unlink()"""))

C.append(CODE("""pack_dir = audit.pack(OUT / "evidence_pack", {"manifest.json": OUT / "manifest.json", "decisions.db": DB, "replay.json": OUT / "replay.json", "last_hash.txt": OUT / "last_hash.txt"})
print("pack:", sorted(p.name for p in pack_dir.iterdir()), "| verify:", audit.verify_pack(pack_dir))
b = (pack_dir / "replay.json").read_bytes(); (pack_dir / "replay.json").write_bytes(b.replace(b"true", b"false", 1) if b"true" in b else b + b" ")
print("after one edited byte:", audit.verify_pack(pack_dir))
audit.pack(OUT / "evidence_pack", {"manifest.json": OUT / "manifest.json", "decisions.db": DB, "replay.json": OUT / "replay.json", "last_hash.txt": OUT / "last_hash.txt"})
print("pack rebuilt:", audit.verify_pack(pack_dir))"""))

C.append(MD("""## Part C. The checklist and a drift alarm

Four rows of the production checklist can run on this machine: the model hash against the manifest, the server bound to localhost, the network-off test with a planted call, and a record for every decision. The canary row runs a fixed set of five messages through the local model and compares the decisions with a stored run. The release gate (seven checks) is notebook 06, and the typed fallbacks are notebook 12."""))

C.append(CODE("""listen = subprocess.run(["lsof", "-nP", "-a", "-p", str(srv.pid), "-iTCP", "-sTCP:LISTEN"], capture_output=True, text=True).stdout.splitlines()[1:]
bound_local = bool(listen) and all("127.0.0.1" in l or "[::1]" in l for l in listen)
canary = [r["text"] for r in rows["calibration"][:5]]
run1 = [call_server(slow_prompt(t)) for t in canary]; run2 = [call_server(slow_prompt(t)) for t in canary]
checks = [
  ("Provenance", "model file hash equals the publisher's and the manifest", audit.sha256_file(GGUF) == PUBLISHED_SHA256 == manifest["files"]["model"]["sha256"]),
  ("Server", "listens on loopback only", bound_local),
  ("Offline", "no outbound connection during the run; the planted call fails the test", len(blocked) == 0 and planted is False and not any(watch)),
  ("Records", "a record for every decision, chain verifies with the stored last hash", len(records) == N and audit.verify(DB, last)["ok"]),
  ("Canary", "5 fixed messages give the same decisions on two runs", run1 == run2)]
for area, what, ok in checks: print(f"{'PASS' if ok else 'FAIL'}  {area:<11} {what}")
assert all(ok for _, _, ok in checks)"""))

C.append(MD("""**Drift alarm on the escalation rate.** The share of messages that go to the local model needs no labels. The baseline is the escalation share on the calibration messages; the alarm threshold is the upper end of its Wilson 95% interval. A window of messages raises the alarm when its escalation share is above that. Two window sizes are set before the run: 40 and 100. The test messages stand in for a quiet stream (windows of 40 drawn at random with replacement). The shifted stream is the same messages with typing noise: in 30% of the words one pair of neighboring letters is swapped, with a fixed seed. Only a known shift can show that the alarm fires, and only the quiet stream can show how often it fires when nothing changed."""))

C.append(CODE("""rng = np.random.default_rng(7)
p0 = (~kept_c).mean(); alarm_at = meridian.wilson(int((~kept_c).sum()), len(kept_c))[1]
print(f"baseline escalation share {p0:.3f} on {len(kept_c)} calibration messages; alarm above {alarm_at:.3f}")
def noisy(text, rng):
    words = text.split()
    for j, w in enumerate(words):
        if len(w) > 3 and rng.random() < 0.30:
            k = int(rng.integers(0, len(w) - 1)); words[j] = w[:k] + w[k + 1] + w[k] + w[k + 2:]
    return " ".join(words)
tok, mod = meridian.load_encoder("bge-small")
noisy_texts = [noisy(r["text"], np.random.default_rng(100 + i)) for i, r in enumerate(rows["test"])]
Xn = meridian.encode("bge-small", noisy_texts, _loaded=(tok, mod)); conf_n = probs(Xn).max(1)
def alarm_rate(conf, windows=2000, size=40):
    idx = rng.integers(0, len(conf), size=(windows, size)); share = (conf[idx] < THR).mean(1); return (share > alarm_at).mean(), share.mean()
for size in (40, 100):
    alarm_at = meridian.wilson(int((~kept_c).sum()), len(kept_c))[1]
    quiet, sq = alarm_rate(conf_t, size=size); shifted, ss = alarm_rate(conf_n, size=size)
    print(f"windows of {size}: quiet stream mean share {sq:.3f}, alarm in {quiet:.1%} of 2000 windows | typing noise mean share {ss:.3f}, alarm in {shifted:.1%} of 2000 windows")
print("accuracy of the encoder's top choice on the noisy test messages:", f"{(probs(Xn).argmax(1) == y['test']).mean():.3f}", "against", f"{ok_t.mean():.3f}", "on the clean ones")"""))

C.append(MD("""**Reading the result.** The quiet stream escalates 12.5% of its messages against 23.0% on the calibration messages, so the alarm level (set from the calibration share) sits above where a quiet stream runs. That is why typing noise, which lifts the share from 12.5% to 23.9%, trips the alarm in only 23% of windows of 40 and 10% of windows of 100, and why false alarms stay near zero. A baseline taken from a quiet stretch of live traffic would put the alarm level nearer 0.125 and catch the shift more often. The calibration messages are the hardest of the three splits here, and with 40 scenarios per split the shares differ by that much. Set the baseline from traffic you have watched."""))

C.append(CODE("""srv.terminate(); srv.wait()
print("server stopped; files in", OUT, ":", sorted(p.name for p in OUT.iterdir()))"""))

import sys
client = NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": "."}})
client.execute()
nbformat.write(nb, "30_offline_and_auditable_run.ipynb")
print("wrote 30_offline_and_auditable_run.ipynb")
