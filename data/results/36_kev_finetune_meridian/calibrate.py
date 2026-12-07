"""Post-hoc temperature refit for the fine-tuned Kev-0.8B (probe 36). Fit on the 200 calibration messages, applied to the 200 test messages.
The server already applied the released temperature T0 = 2.35: p0 is proportional to exp(z / T0). A new temperature T gives p proportional to p0 ** (T0 / T).
Run from the repo root: .venv/bin/python data/results/36_kev_finetune_meridian/calibrate.py"""
import json, numpy as np
from pathlib import Path
T0 = 2.35
H = Path("data/results/36_kev_finetune_meridian"); H35 = Path("data/results/35_kev_meridian")
ROUTES = ["baggage_claim","cancellation_request","out_of_scope","payment_dispute","rebooking_request","refund_claim","service_complaint","visa_entry_question"]
def load(p):
    r = [json.loads(l) for l in open(p)]
    P = np.array([[x["probs"][k] for k in ROUTES] for x in r]); y = np.array([ROUTES.index(x["gold"]) for x in r]); return P, y
def rescale(P, T):
    L = (T0 / T) * np.log(np.clip(P, 1e-12, 1)); L -= L.max(1, keepdims=True); E = np.exp(L); return E / E.sum(1, keepdims=True)
def nll(P, y): return float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1)).mean())
def ece(P, y, bins=10):
    c = P.max(1); ok = (P.argmax(1) == y); e = 0.0
    for lo in np.linspace(0, 1, bins + 1)[:-1]:
        m = (c > lo) & (c <= lo + 1 / bins)
        if m.any(): e += m.mean() * abs(ok[m].mean() - c[m].mean())
    return float(e)
def report(name, P, y):
    ok = P.argmax(1) == y; c = P.max(1)
    print(f"  {name:34s} acc {ok.mean():.3f}  NLL {nll(P,y):.3f}  ECE {ece(P,y):.3f}  wrong with top prob >= 0.9: {int(((c>=0.9)&~ok).sum())} of {int((~ok).sum())}; >= 0.7: {int(((c>=0.7)&~ok).sum())}")
Pc, yc = load(H / "calF_cal.jsonl"); Pt, yt = load(H / "armF.jsonl")
grid = np.linspace(0.3, 6, 400); nl = [nll(rescale(Pc, T), yc) for T in grid]; Tb = float(grid[int(np.argmin(nl))])
print(f"released temperature {T0}; best on the 200 calibration messages: {Tb:.2f} (calibration NLL {min(nl):.3f} against {nll(Pc,yc):.3f} at the released value)")
print("calibration split:"); report("fine-tuned, released T", Pc, yc); report(f"fine-tuned, refit T={Tb:.2f}", rescale(Pc, Tb), yc)
print("test split (T fitted on calibration only):"); report("fine-tuned, released T", Pt, yt); report(f"fine-tuned, refit T={Tb:.2f}", rescale(Pt, Tb), yt)
Pa, ya = load(H35 / "armA.jsonl"); print("untuned Kev-0.8B for reference (test, released T):"); report("untuned, released T", Pa, ya)
