"""Orthogonal 8-axis concurrency stress test, no linguistic semantics claim."""
from collections import Counter
import json
from hashlib import sha256
import numpy as np
from multimodal import AXES,LABELS,Packet,Record,TypingCore,View

TARGETS=tuple(f"{axis}.{values[0]}" for axis,values in AXES)
IDX=[LABELS.index(t) for t in TARGETS]

def run(seed, mode):
    rng=np.random.default_rng(seed)
    perm=rng.permutation(64)
    law=np.zeros((8,64))
    for i in range(8):
        law[i,perm[8*i:8*(i+1)]]=rng.choice((-1,1),8)*1.0
    # All 256 binary patterns occur in each provenance-disjoint partition.
    # No target bits are passed except as noisy synthetic physical observables.
    signs=np.array([[1 if (n>>i)&1 else -1 for i in range(8)] for n in range(256)])
    rows=[];test=[]
    for split in ("fit","select","cal","test"):
        order=rng.permutation(len(signs))
        for j,k in enumerate(order):
            s=signs[k];x=s@law+rng.normal(0,.8,64)
            view=View("sensor",tuple(map(float,x)));g=f"{seed}/{split}/{j}"
            if split=="test":test.append((g,view,s));continue
            y=signs[order[(j+1)%256]] if mode=="shuffle" else s
            rows.append(Record(g,g,0,split,view,tuple((t,int(z)) for t,z in zip(TARGETS,y))))
    model=TypingCore(rows,mode="dense" if mode=="dense" else "adaptive")
    counts=Counter();raw=[]
    for g,v,s in test:
        r=model.predict(Packet("held",g,(v,)))
        cells=[r.cells[k] for k in IDX]
        counts["all_eight_correct"]+=all(c.sign==z for c,z in zip(cells,s))
        for c,z in zip(cells,s):
            counts["correct" if c.sign==z else "wrong" if c.sign else c.status]+=1
        counts["untrained_unknown"]+=sum(c.status=="unknown" for j,c in enumerate(r.cells) if j not in IDX)
        counts["untrained_admitted"]+=sum(bool(c.sign) for j,c in enumerate(r.cells) if j not in IDX)
        raw.append([g,s.tolist(),[c.sign for c in r.cells]])
    return dict(seed=seed,mode=mode,target_labels=TARGETS,scenes=len(test),target_count=len(test)*8,
                untrained_count=len(test)*56,counts=dict(counts),
                widths={k[1]:v.width for k,v in model._channels.items()},
                receipt_digest=sha256(json.dumps(raw,separators=(",",":")).encode()).hexdigest())

if __name__=="__main__":
    print(json.dumps({"scope":"8 independent synthetic latent signs, arbitrary names; not semantic validation",
     "rows":[run(s,m) for s in (8241,8243) for m in ("adaptive","dense","shuffle")]},sort_keys=True,indent=2))
