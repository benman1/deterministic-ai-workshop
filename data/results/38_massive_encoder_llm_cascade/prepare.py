"""Build data.json: train, dev and the 500-item test sample for five locales, plus the intent list."""
import json, random
from pathlib import Path
H = Path(__file__).parent; LOC = ["en-US", "de-DE", "fr-FR", "es-ES", "it-IT"]
rows = {l: [json.loads(x) for x in (H / "raw/1.1/data" / f"{l}.jsonl").read_text().splitlines()] for l in LOC}
intents = sorted({r["intent"] for r in rows["en-US"]}); assert len(intents) == 60
test_ids = sorted({r["id"] for r in rows["en-US"] if r["partition"] == "test"}, key=int)
sample = sorted(random.Random(0).sample(test_ids, 500), key=int)
out = dict(intents=intents, sample_ids=sample, locales=LOC)
for l in LOC:
    by = {(r["partition"], r["id"]): r for r in rows[l]}
    out[l] = dict(train=[[r["id"], r["utt"], r["intent"]] for r in rows[l] if r["partition"] == "train"],
                  dev=[[r["id"], r["utt"], r["intent"]] for r in rows[l] if r["partition"] == "dev"],
                  test=[[i, by[("test", i)]["utt"], by[("test", i)]["intent"]] for i in sample])
(H / "data.json").write_text(json.dumps(out, ensure_ascii=False))
print("ok", {l: {k: len(v) for k, v in out[l].items()} for l in LOC})
