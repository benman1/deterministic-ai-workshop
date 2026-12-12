import asyncio, re
exec(open("./pii_probe.py").read().split("async def main")[0])
ID = re.compile(r"MER-\d+")

async def masked_with_protection(t, token):
    ids = ID.findall(t)
    shield = {}
    for i, x in enumerate(ids):
        key = token.format(i=i)
        shield[key] = x
        t = t.replace(x, key, 1)
    out = await mask(t)
    for key, x in shield.items():
        out = out.replace(key, x)
    return out

async def go():
    benign = json.load(open("./benign200.json"))
    await mask("warm up Jane Doe")
    for name, token in [("plain mask", None), ("ids set aside as BK{i}", "BK{i}"), ("ids set aside as 12345{i}", "12345{i}")]:
        removed = 0
        for text, typ, sec in S:
            out = await (mask(text) if token is None else masked_with_protection(text, token))
            removed += sec not in out
        changed = lost = 0
        for t in benign:
            out = await (mask(t) if token is None else masked_with_protection(t, token))
            if out != t:
                changed += 1
            if any(x not in out for x in ID.findall(t)):
                lost += 1
        print(f"{name}: planted items removed {removed} of 24; benign changed {changed} of 200; lost a booking id {lost} of 200", flush=True)
asyncio.run(go())
