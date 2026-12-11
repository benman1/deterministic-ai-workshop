import json,math,random
R={r['id']:r for r in map(json.loads,open('data/meridian_triage.jsonl'))}
raw='data/results/28_gguf_levels/raw/preds_%s.gguf.json'
def ok(n):
    p=json.load(open(raw%n)); return {i:p[i]==R[i]['label'] for i in p}
def mcnemar(a,b):
    ids=sorted(set(a)&set(b)); b01=sum(1 for i in ids if a[i] and not b[i]); b10=sum(1 for i in ids if b[i] and not a[i])
    n=b01+b10; k=min(b01,b10)
    p=min(1.0,2*sum(math.comb(n,j) for j in range(k+1))/2**n) if n else 1.0
    return len(ids),b01,b10,p
def cluster_boot(a,b,B=10000,seed=1):
    ids=sorted(set(a)&set(b)); sc={}
    for i in ids: sc.setdefault(i.rsplit('-',1)[0],[]).append(i)
    ks=list(sc); rng=random.Random(seed); ds=[]
    for _ in range(B):
        s=[x for k in (rng.choice(ks) for _ in ks) for x in sc[k]]
        ds.append(sum(a[i] for i in s)/len(s)-sum(b[i] for i in s)/len(s))
    ds.sort(); return ds[int(.025*B)],ds[int(.975*B)],len(ks)
M={'Qwen3-1.7B 16-bit':'Qwen3-1.7B-f16','Qwen3-1.7B 8-bit':'Qwen3-1.7B-own-Q8_0','Qwen3-1.7B 4-bit':'Qwen3-1.7B-own-Q4_K_M','Qwen3-0.6B 4-bit':'Qwen3-0.6B-own-Q4_K_M','LFM2.5-1.2B 4-bit':'LFM2.5-1.2B-Instruct-Q4_K_M','LFM2.5-350M 4-bit':'LFM2.5-350M-Q4_K_M','Qwen3-0.6B 16-bit':'Qwen3-0.6B-f16','Qwen3-0.6B 8-bit':'Qwen3-0.6B-own-Q8_0'}
A={k:ok(v) for k,v in M.items()}
for k,v in A.items(): print(k,sum(v.values()),len(v))
pairs=[('Qwen3-1.7B 8-bit','Qwen3-1.7B 16-bit'),('Qwen3-1.7B 4-bit','Qwen3-1.7B 16-bit'),('Qwen3-0.6B 4-bit','Qwen3-0.6B 16-bit'),
       ('Qwen3-1.7B 4-bit','Qwen3-0.6B 4-bit'),('Qwen3-1.7B 4-bit','LFM2.5-1.2B 4-bit'),('Qwen3-1.7B 4-bit','LFM2.5-350M 4-bit'),('Qwen3-1.7B 16-bit','Qwen3-0.6B 16-bit')]
for x,y in pairs:
    n,b01,b10,p=mcnemar(A[x],A[y]); lo,hi,ns=cluster_boot(A[x],A[y])
    d=(sum(A[x].values())-sum(A[y].values()))/n*100
    print(f"{x} vs {y}: diff {d:+.1f} pts; only-first-right {b01}, only-second-right {b10}; McNemar exact p={p:.3g}; scenario-bootstrap 95% {lo*100:+.1f} to {hi*100:+.1f} ({ns} scenarios)")
