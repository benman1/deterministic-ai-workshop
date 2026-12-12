import asyncio
exec(open("./pii_probe.py").read().split("async def main")[0])
async def go():
    for t in ["NI number AB123456C for the visa letter.","My national insurance number is JG 10 30 13 A.","Passport number 925665416, issued in London.","Take passport no. 533 891 205 please"]:
        print(await mask(t))
asyncio.run(go())
