"""Score the frozen rule list on the Meridian test split. Run it once.

Usage, from any directory:
    .venv/bin/python data/results/22_rules_loop/score_test.py

It takes no arguments. protocol.md (step 7) says what it does and why it may run only once:

  - It refuses to start if results.json already exists, if rules_final.py is not committed or has
    any uncommitted change (`git status --porcelain` on that path), or if KEEP in rules_final.py is
    not the `kept` list that round_3.json recorded.
  - It reads the train and test rows and the cached bge-small embeddings. It loads no model: if the
    cache file is missing it stops instead of building it. Only scikit-learn and scipy do the maths.
  - It prints and writes counts only: no message text, no label and no message id.
  - It writes results.json last and refuses to overwrite one.

Metrics (protocol.md): rule-answered count and precision with a Wilson interval, the encoder alone,
rules then encoder, an exact McNemar test between those two, the messages no group fires on, per-route
firings and precision, the overlap with the notebook 05 cascade, and the number of distinct scenarios
behind the wrong rule answers and the discordant messages.
"""
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import scipy
import sklearn
from scipy.special import softmax
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]  # data/results/22_rules_loop -> repo root
sys.path.insert(0, str(ROOT))
import meridian as M  # noqa: E402  (data path, route names, Wilson interval, cached embeddings)

RULES_FILE = HERE / "rules_final.py"
ROUND_3 = HERE / "round_3.json"
RESULTS = HERE / "results.json"
ENCODER_NAME = "bge-small"


class Refusal(Exception):
    """A precondition failed. Nothing was read from the test split and nothing was written."""


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


LOOP = load_module(HERE / "loop.py", "rules_loop_scorer")  # fires, answer, score: the same logic as rounds 1 to 3


# ---------- statistics ----------

def proportion(right, n):
    """right of n with a Wilson 95% interval. No interval (null) when n is 0, never NaN."""
    if n == 0:
        return {"right": right, "n": n, "accuracy": None, "wilson": None}
    return {"right": int(right), "n": int(n), "accuracy": right / n, "wilson": [float(x) for x in M.wilson(right, n)]}


def mcnemar_exact(b, c):
    """Two-sided exact binomial p-value of min(b, c) in b + c at 0.5. It is 1.0 when b + c is 0."""
    if b + c == 0:
        return 1.0
    return float(binomtest(min(b, c), b + c, 0.5).pvalue)


# ---------- the notebook 05 cascade ----------

def load_cascade_config(results_dir):
    """Temperature, conformal threshold and C that notebook 05 used, read from the saved results.

    Returns (config, None), or (None, reason) when they cannot be recovered without loading a model.
    """
    results_dir = Path(results_dir)
    names = ("01_encoders_and_baseline.json", "03_calibration_and_conformal.json", "05_langgraph_cascade.json")
    try:
        r01, r03, r05 = (json.loads((results_dir / n).read_text()) for n in names)
        encoder = r03["encoder"]
        alpha = r03["alpha_chosen"]
        cfg = {"encoder": encoder, "T": float(r03["T"]), "q": float(r03[f"conformal_alpha_{alpha}"]["q"]),
               "alpha": alpha, "C": float(r01[encoder]["C"]), "expected_escalated": int(r05["llm"])}
    except (OSError, KeyError, ValueError, TypeError) as e:
        return None, f"could not read the notebook 05 settings from {', '.join(names)}: {type(e).__name__}: {e}"
    if encoder != ENCODER_NAME:
        return None, f"notebook 05 uses encoder {encoder!r}; only {ENCODER_NAME!r} embeddings are used here"
    return cfg, None


def cascade_escalated(E_train, y_train, E_eval, T, q, C):
    """True where the notebook 05 gate sends a message to the slow tier: the conformal set has 2+ routes.

    Same recipe as the notebook: logistic regression (C, max_iter 3000) on the training embeddings,
    softmax of decision_function / T, set = routes with probability >= 1 - q.
    """
    clf = LogisticRegression(C=C, max_iter=3000).fit(E_train, y_train)
    p = softmax(clf.decision_function(E_eval) / T, axis=1)
    return (p >= 1 - q).sum(axis=1) > 1


# ---------- the metrics ----------

def metrics(train_rows, eval_rows, E_train, E_eval, rules, keep, cascade=None, cascade_reason=None):
    """Every number in results.json, from rows and embeddings already in memory. Counts only."""
    n = len(eval_rows)
    y = [r["label"] for r in eval_rows]
    ytr = [r["label"] for r in train_rows]

    # the encoder: bge-small logistic regression fit on the training split (protocol.md, Encoder)
    if n:
        clf = LogisticRegression(max_iter=2000).fit(E_train, ytr)
        enc = list(clf.predict(E_eval))
    else:
        enc = []
    ans = [LOOP.answer(rules, keep, r["text"]) for r in eval_rows]
    comb = [a if a is not None else e for a, e in zip(ans, enc)]

    enc_ok = np.array([e == t for e, t in zip(enc, y)], dtype=bool)
    comb_ok = np.array([c == t for c, t in zip(comb, y)], dtype=bool)
    answered = np.array([a is not None for a in ans], dtype=bool)
    ans_ok = np.array([a == t for a, t in zip(ans, y)], dtype=bool) & answered
    b = int((comb_ok & ~enc_ok).sum())
    c = int((~comb_ok & enc_ok).sum())

    sc = LOOP.score(rules, eval_rows)
    kept_fired = [[g for g in LOOP.fires(rules, r["text"]) if g in keep] for r in eval_rows]
    per_route = {route: {"kept": route in keep, "firings": v["firings"], "right": v["right"], "precision": v["precision"]}
                 for route, v in sc["per_route"].items()}

    clusters = M.cluster_ids(eval_rows) if n else np.array([])
    wrong = answered & ~ans_ok
    discordant = comb_ok != enc_ok

    overlap, reason = None, cascade_reason
    if cascade is not None and n:
        ytr_ids = [M.ROUTE_ID[v] for v in ytr]
        esc = cascade_escalated(E_train, ytr_ids, E_eval, cascade["T"], cascade["q"], cascade["C"])
        if int(esc.sum()) != cascade["expected_escalated"]:
            reason = (f"the recovered threshold escalates {int(esc.sum())} of {n} test messages, but notebook 05 "
                      f"records {cascade['expected_escalated']}; the overlap is not reported")
        else:
            overlap = {"escalated_total": int(esc.sum()),
                       "rule_answered": int(answered.sum()),
                       "rule_answered_and_escalated": int((answered & esc).sum()),
                       "rule_answered_and_escalated_right": int((ans_ok & esc).sum()),
                       "settings": {k: cascade[k] for k in ("encoder", "T", "q", "alpha", "C")}}
            reason = None
    elif cascade is not None:
        reason = "no test messages"

    return {
        "n": n,
        "rules_answered": proportion(int(ans_ok.sum()), int(answered.sum())),
        "rules_answered_share": proportion(int(answered.sum()), n),
        "encoder_alone": proportion(int(enc_ok.sum()), n),
        "encoder_right_on_rule_answered": int((enc_ok & answered).sum()),
        "rules_then_encoder": proportion(int(comb_ok.sum()), n),
        "mcnemar": {"b": b, "c": c, "p": mcnemar_exact(b, c),
                    "b_meaning": "right with rules then encoder only", "c_meaning": "right with the encoder alone only"},
        "test_messages_no_kept_group_fires": sum(1 for h in kept_fired if not h),
        "test_messages_no_group_fires": sc["no_group_fired"],
        "per_route": per_route,
        "cascade_overlap": overlap,
        "cascade_overlap_reason": reason,
        "scenarios": {
            "in_split": int(len(set(clusters))),
            "wrong_rule_answers": int(wrong.sum()),
            "distinct_in_wrong_rule_answers": int(len(set(clusters[wrong]))) if n else 0,
            "discordant_messages": int(discordant.sum()),
            "distinct_in_discordant": int(len(set(clusters[discordant]))) if n else 0,
        },
    }


# ---------- preconditions ----------

def git(repo_dir, *args):
    try:
        return subprocess.run(["git", "-C", str(repo_dir), *args], capture_output=True, text=True)
    except FileNotFoundError as e:
        raise Refusal("git is not installed, so the rules file cannot be checked for changes") from e


def guard(rules_path, results_path, round3_path, repo_dir):
    """Refuse to run unless this is the first run and rules_final.py is exactly what was committed."""
    rules_path, results_path = Path(rules_path).resolve(), Path(results_path).resolve()
    if results_path.exists():
        raise Refusal(f"{results_path.name} already exists: the test split is scored once and the result is not redone")
    if not rules_path.is_file():
        raise Refusal(f"rules file not found: {rules_path}")
    if git(repo_dir, "ls-files", "--error-unmatch", "--", str(rules_path)).returncode != 0:
        raise Refusal(f"{rules_path.name} is not committed (git does not track it here), so it is not frozen")
    status = git(repo_dir, "status", "--porcelain", "--", str(rules_path))
    if status.returncode != 0:
        raise Refusal(f"git status failed: {status.stderr.strip()}")
    if status.stdout.strip():
        raise Refusal(f"{rules_path.name} has uncommitted changes ({status.stdout.strip()}); commit or revert them. "
                      "The rules may not change before the test run")
    try:
        kept = json.loads(Path(round3_path).read_text())["kept"]
    except (OSError, KeyError, ValueError) as e:
        raise Refusal(f"cannot read the kept list from {round3_path}: {type(e).__name__}: {e}") from e
    module = load_module(rules_path, "rules_final_for_keep")
    keep = getattr(module, "KEEP", None)
    if not isinstance(keep, list) or sorted(keep) != sorted(kept):
        raise Refusal(f"KEEP in {rules_path.name} is {keep!r} but round_3.json kept {kept!r}")
    return keep


def cached_bge_small():
    """The cached bge-small embeddings by split. Refuses instead of loading a model to build them."""
    path = M.CACHE / f"{ENCODER_NAME}.npz"
    if not path.is_file():
        raise Refusal(f"cached embeddings not found: {path}. This script never loads a model; build the cache first")
    return M.cached_embeddings(ENCODER_NAME)


def load_train_and_test(path):
    """Train and test rows from the data file, in file order. Calibration rows are dropped as they are read."""
    path = Path(path)
    if not path.is_file():
        raise Refusal(f"data file not found: {path}")
    out = {"train": [], "test": []}
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r["split"] in out:
                    out[r["split"]].append(r)
    return out["train"], out["test"]


# ---------- the run ----------

def run(rules_path, results_path, round3_path, data_path, repo_dir, load_embeddings, cascade_config, cascade_reason):
    keep = guard(rules_path, results_path, round3_path, repo_dir)
    rules = LOOP.load_rules(rules_path)
    emb = load_embeddings()
    train, test = load_train_and_test(data_path)
    if len(emb["train"]) != len(train) or len(emb["test"]) != len(test):
        raise Refusal(f"the embeddings do not line up with the rows: train {len(emb['train'])} vs {len(train)}, "
                      f"test {len(emb['test'])} vs {len(test)}")
    print(f"rules_final.py is committed and unchanged; KEEP has {len(keep)} groups. "
          f"scoring {len(test)} test messages once", flush=True)
    res = metrics(train, test, emb["train"], emb["test"], rules, keep, cascade=cascade_config, cascade_reason=cascade_reason)
    commit = git(repo_dir, "log", "-1", "--format=%H", "--", str(Path(rules_path).resolve())).stdout.strip()
    res = {
        "rules_file": Path(rules_path).name,
        "rules_file_commit": commit,
        "rules_file_sha256": hashlib.sha256(Path(rules_path).read_bytes()).hexdigest(),
        "kept": keep,
        "splits_read": ["train", "test"],
        "encoder": f"{ENCODER_NAME} cached embeddings, LogisticRegression(max_iter=2000) fit on the training split",
        "software": {"scikit-learn": sklearn.__version__, "scipy": scipy.__version__},
        "answer_rule": "a message is answered by a rule only when exactly one kept group fires; otherwise the encoder answers",
        "limits": ("Wilson intervals and the McNemar p-value treat the 200 messages as independent, but they are variants of "
                   "40 scenarios, so both are too narrow (see scenarios). One author model, one test set."),
        **res,
    }
    try:
        with open(results_path, "x") as f:  # "x": never overwrite, even if a second run started after the guard
            f.write(json.dumps(res, indent=1) + "\n")
    except FileExistsError as e:
        raise Refusal(f"{Path(results_path).name} already exists: the test split is scored once") from e
    return Path(results_path)


def main(argv):
    if argv:
        print("usage: score_test.py   (it takes no arguments: it scores the test split once)", file=sys.stderr)
        return 2
    try:
        cfg, reason = load_cascade_config(ROOT / "data" / "results")
        out = run(RULES_FILE, RESULTS, ROUND_3, M.DATA, ROOT, cached_bge_small, cfg, reason)
    except Refusal as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    r = json.loads(out.read_text())
    print(f"rules answered {r['rules_answered']['right']} right of {r['rules_answered']['n']} | "
          f"encoder alone {r['encoder_alone']['right']} of {r['n']} | "
          f"rules then encoder {r['rules_then_encoder']['right']} of {r['n']} | "
          f"McNemar b={r['mcnemar']['b']} c={r['mcnemar']['c']} p={r['mcnemar']['p']:.4f}", flush=True)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
