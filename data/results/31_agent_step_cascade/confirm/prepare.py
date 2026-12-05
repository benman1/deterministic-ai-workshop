"""Fresh test split for the confirmation of arm 6: train and calibration are the seed-31 splits of the main run (same rows), the 600 test scenarios are new (seed 32)."""
import json, random
import flow
rng = random.Random(31)
D = {s: [flow.make(rng, s, i) for i in range(n)] for s, n in dict(train=1500, cal=800).items()}
main = json.load(open("../scenarios.json")); assert [r["text"] for r in D["train"]] == [r["text"] for r in main["train"]] and [r["text"] for r in D["cal"]] == [r["text"] for r in main["cal"]]
rng2 = random.Random(32); D["test"] = [flow.make(rng2, "test", i) for i in range(600)]
overlap = {r["text"] for r in D["test"]} & {r["text"] for r in main["test"]}
json.dump(D, open("scenarios.json", "w")); print("fresh test written; texts shared with the main test split:", len(overlap))
