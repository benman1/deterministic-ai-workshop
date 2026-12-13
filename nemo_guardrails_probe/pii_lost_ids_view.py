import asyncio, re
exec(open("./pii_probe.py").read().split("async def main")[0])
ID = re.compile(r"MER-\d+")
async def go():
    benign = json.load(open("./benign200.json"))
    await mask("warm up Jane Doe")
    n = 0
    for t in benign:
        out = await mask(t)
        ids = ID.findall(t)
        if any(x not in out for x in ids):
            n += 1
            print(n, "| ids in message:", len(ids), flush=True)
            print("  BEFORE:", t[:170], flush=True)
            print("  AFTER: ", out[:170], flush=True)
asyncio.run(go())
