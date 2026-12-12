import asyncio,re
exec(open("./pii_probe.py").read().split("async def main")[0])
async def go():
    ben=json.load(open("./benign200.json"))
    ref=0;other=[];
    for t in ben:
        o=await mask(t)
        if "<PERSON>" in o:
            lost=[x for x in re.findall(r"MER-\d+",t) if x not in o]
            if lost: ref+=1
            else: other.append(t[:70])
    print("PERSON-masked messages that lost a booking id:",ref,"others:",len(other)); print(other[:5])
asyncio.run(go())
