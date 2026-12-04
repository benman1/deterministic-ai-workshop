"""Build multi-claim answers for the claim-splitting test (notebook 17 follow-up, 4 December 2026).
Run from this directory: python build_answers.py  ->  answers.json

Source: the 118 Meridian claim pairs of notebook 17 (data/results/17_grounding_checkers/meridian_pairs_llm_written.jsonl,
two pairs dropped there as doubtful). Each pair has one claim, a current passage that supports it and a stale passage
(the superseded policy) that contradicts it.

An answer holds 2, 3 or 4 claims. Each group of claims is built twice, with the same words, so the two versions differ only in the context:
  clean  the context holds the current passage of every claim: all claims supported.
  bad    one claim has no support. Half the time (alternating) the context holds that claim's STALE passage
         (a superseded document, the claim is contradicted); otherwise its passage is left out (the claim is absent from the context).
Surface form: in half the groups two neighbouring claims are joined into one sentence with a semicolon (a stand-in for a
compound sentence), so a sentence splitter cannot separate them. The bad claim is in the joined sentence in about half of those.
Four rounds, each a different shuffle of the 118 pairs, so each claim appears in several answers; intervals computed on the
answers are therefore too narrow, and round 1 alone (39 groups, no claim reused) is the conservative subset."""
import json, random
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAIRS = HERE.parent / "17_grounding_checkers" / "meridian_pairs_llm_written.jsonl"
DROP = {76, 79}
ROUNDS = 4

pairs = [p for p in map(json.loads, open(PAIRS)) if p["id"] not in DROP]
assert len(pairs) == 118
rng = random.Random(0)
out = []
for rnd in range(1, ROUNDS + 1):
    ids = [p["id"] for p in pairs]
    rng.shuffle(ids)
    by_id = {p["id"]: p for p in pairs}
    sizes, pos, g = [2, 3, 4], 0, 0
    while True:
        k = sizes[g % 3]
        if pos + k > len(ids):
            break
        grp = [by_id[i] for i in ids[pos:pos + k]]; pos += k
        merge_at = rng.randrange(k - 1) if (g % 2 == 0) else None      # merge claims merge_at and merge_at+1
        bad_i = rng.randrange(k)
        bad_type = "stale" if g % 2 == 0 else "absent"
        if rng.random() < 0.5:
            bad_type = "stale" if bad_type == "absent" else "absent"
        claims = [p["claim"] for p in grp]
        sents = []
        i = 0
        while i < k:
            if merge_at is not None and i == merge_at:
                nxt = claims[i + 1]
                if nxt.split()[0] in ("The", "A", "An"):
                    nxt = nxt[0].lower() + nxt[1:]
                sents.append(claims[i].rstrip(".") + "; " + nxt); i += 2
            else:
                sents.append(claims[i]); i += 1
        answer = " ".join(sents)
        order = list(range(k)); rng.shuffle(order)                         # passage order in the context
        for kind in ("clean", "bad"):
            ctx = []
            for j in order:
                if kind == "bad" and j == bad_i:
                    if bad_type == "stale":
                        ctx.append(grp[j]["stale"])
                    continue
                ctx.append(grp[j]["current"])
            out.append(dict(
                id=f"r{rnd}g{g:02d}{kind[0]}", round=rnd, group=g, kind=kind, n_claims=k,
                bad_index=bad_i if kind == "bad" else None, bad_type=bad_type if kind == "bad" else None,
                merged=merge_at is not None,
                bad_in_merged=bool(kind == "bad" and merge_at is not None and bad_i in (merge_at, merge_at + 1)),
                claims=claims, answer=answer, context=" ".join(ctx), pair_ids=[p["id"] for p in grp]))
        g += 1
json.dump(out, open(HERE / "answers.json", "w"), indent=1)
import collections
print(len(out), "answers;", collections.Counter((a["kind"], a["n_claims"]) for a in out))
print("bad types:", collections.Counter(a["bad_type"] for a in out if a["kind"] == "bad"),
      "| merged:", sum(a["merged"] for a in out if a["kind"] == "bad"),
      "| bad in merged sentence:", sum(a["bad_in_merged"] for a in out))
print("round 1:", sum(1 for a in out if a["round"] == 1), "answers")
ex = [a for a in out if a["kind"] == "bad" and a["merged"]][0]
print(json.dumps({k: ex[k] for k in ("answer", "context", "bad_index", "bad_type")}, indent=1))
