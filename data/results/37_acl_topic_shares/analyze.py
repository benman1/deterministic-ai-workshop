"""Probe 37 analysis. Run: python analyze.py   (reads anthology+abstracts.bib.gz in this directory)."""
import gzip, re, json, hashlib, math, sys
from collections import defaultdict, Counter
from pathlib import Path
HERE = Path(__file__).parent
SRC = HERE / "anthology+abstracts.bib.gz"
TOPICS = dict(
    parsing=r"\b(pars(ing|er|ers)|treebanks?|dependency tree|constituency|syntactic tree)",
    ner=r"named[- ]entit(y|ies)|\bNER\b|entity recogni",
    sentiment=r"sentiment|opinion mining",
    mt=r"machine translation|\bNMT\b|\bSMT\b",
    llm=r"large language models?|\bLLMs?\b|ChatGPT|\bGPT-?[34]|instruction[- ]tun|in-context learning|chain[- ]of[- ]thought",
    pretrained=r"\bBERT\b|RoBERTa|pre-?trained language model",
)
RX = {k: re.compile(v, re.I) for k, v in TOPICS.items()}

def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"),) * 2
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)

FIELD = re.compile(r'^    (\w+) = "(.*?)",?\n(?=    \w+ = |\})', re.S | re.M)
def entries(path):
    text = gzip.open(path, "rt", encoding="utf-8").read()
    for chunk in re.split(r"\n(?=@)", text):
        m = re.match(r"@(\w+)\{", chunk)
        if not m or m.group(1) != "inproceedings": continue
        f = {k: v for k, v in FIELD.findall(chunk + "\n}")}
        yield f

def clean(s): return re.sub(r"[{}\\]", "", s or "")
MAIN_NEW = re.compile(r"aclanthology\.org/(\d{4})\.(acl|emnlp|naacl|eacl)-(main|long|short)\.\d+/?$")
FIND_NEW = re.compile(r"aclanthology\.org/(\d{4})\.findings-(acl|emnlp|naacl|eacl)\.\d+/?$")
OLD = re.compile(r"aclanthology\.org/([PNED])(\d\d)-(\d)(\d+)/?$")
def classify(url):
    m = MAIN_NEW.search(url)
    if m: return int(m.group(1)), "main"
    m = FIND_NEW.search(url)
    if m: return int(m.group(1)), "findings"
    m = OLD.search(url)
    if m:
        L, yy, vol = m.group(1), int(m.group(2)), int(m.group(3)); y = 2000 + yy
        if y > 2019: return None
        if L == "D" and vol == 1 and 2016 <= y <= 2019: return y, "main"
        if L == "P" and vol in (1, 2) and 2016 <= y <= 2019: return y, "main"
        if L == "N" and vol in (1, 2) and 2016 <= y <= 2019: return y, "main"
        if L == "E" and vol in (1, 2) and y in (2017,): return y, "main"
    return None

def main():
    raw = defaultdict(lambda: dict(n=0, abs=0, **{t: 0 for t in TOPICS}, **{t + "_title": 0 for t in TOPICS}))
    for f in entries(SRC):
        c = classify(f.get("url", ""))
        if not c: continue
        y, kind = c
        title, ab = clean(f.get("title")), clean(f.get("abstract"))
        for key in [(y, kind)] + ([(y, "main+findings")] if kind in ("main", "findings") and y >= 2020 else []):
            r = raw[key]; r["n"] += 1; r["abs"] += bool(ab)
            for t, rx in RX.items():
                r[t] += bool(ab) and bool(rx.search(title + " " + ab)); r[t + "_title"] += bool(rx.search(title))
    out = []
    print("series year n with_abstract | topic share % (Wilson 95%)")
    for (y, kind) in sorted(raw, key=lambda k: (k[1], k[0])):
        r = raw[(y, kind)]; row = dict(year=y, series=kind, n=r["n"], with_abstract=r["abs"])
        cov = r["abs"] / r["n"] if r["n"] else 0
        parts = []
        for t in TOPICS:
            k = r[t]; n = r["abs"]
            lo, hi = wilson(k, n); row[t] = dict(count=k, share=k / n if n else None, lo=lo, hi=hi, title_only_count=r[t + "_title"], title_only_share=r[t + "_title"] / r["n"] if r["n"] else None)
            parts.append(f"{t} {100*k/n:5.1f} ({100*lo:.1f}-{100*hi:.1f})" if n else f"{t} n/a")
        row["abstract_coverage"] = cov
        flag = "" if cov >= 0.9 else "  [coverage<90%: title-only advised]"
        print(f"{kind:13s} {y} n={r['n']:5d} abs={r['abs']:5d} | " + "; ".join(parts) + flag, flush=True)
        out.append(row)
    (HERE / "shares.json").write_text(json.dumps(out, indent=1))
    h = hashlib.sha256(SRC.read_bytes()).hexdigest(); print("sha256", h, SRC.stat().st_size)

if __name__ == "__main__": main()
