"""Exploratory post-original-panel degree-cap and distribution shift checks."""
import json
import numpy as np
from . import cross_family_probe as p

SEEDS=(9503,9511,9533,9547,9551,9587)

def run():
    original=p.layout
    def hub(rng,world):
        if world=='hub':
            return [(0,int(b),e%4)for e,b in enumerate(rng.choice(np.arange(8,64),size=8,replace=False))]
        return original(rng,world)
    p.layout=hub
    try: rows=[p.run(s,'hub')for s in SEEDS]
    finally: p.layout=original
    out={}
    for s in SEEDS:
        pairs,d=p.data(s,'cross')
        b=p.Bank.fit(d['fit'],'global').calibrate(d['cal'],d['cal_neg'])
        rng=np.random.default_rng(s+100000)
        for noise,missing in ((.1,.5),(.25,.5),(.45,.5),(.06,.75)):
            known=[];neg=[]
            for k in p.LEGAL:
                for j in range(4):
                    x,m=p.window(rng,pairs,k,missing,noise)
                    known.append((str(k),f'known-{s}-{noise}-{missing}-{k}-{j}',x,m))
            for k in p.UNSEEN:
                for j in range(4):
                    x,m=p.window(rng,pairs,k,missing,noise)
                    neg.append(('novel',f'novel-{s}-{noise}-{missing}-{k}-{j}',x,m))
            for j in range(32):
                x,m=p.window(rng,pairs,0,missing,noise,independent=True)
                neg.append(('iid',f'iid-{s}-{noise}-{missing}-{j}',x,m))
            key=f'{noise}/{missing}';a=out.setdefault(key,{'known':{},'neg':{}})
            for k,v in (('known',p.stats(b.evaluate(known))),('neg',p.stats(b.evaluate(neg)))):
                for q,n in v.items():a[k][q]=a[k].get(q,0)+n
    return {'seeds':SEEDS,'hypothesis':'exploratory after original panel','hub':p.aggregate(rows),'stress':out}

if __name__=='__main__':print(json.dumps(run(),indent=2))
