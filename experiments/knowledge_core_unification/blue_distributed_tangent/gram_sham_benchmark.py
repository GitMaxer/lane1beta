"""Wave15C-style fixed code, actual HKB fields, synthetic frozen cue64.
No actual Flat/native data or physical ticks; prospective sham diagnostic.
"""
import json,sys
from pathlib import Path
import numpy as np
from ..hkb.bound_world import world
from ..hkb.contract import Query
from ..hkb.superposition import address,Memory
from .gram_sham import panel

def code(field):
    a=np.random.default_rng(20261230).choice((-1.,1.),size=(4,64))/8
    out=np.zeros(64)
    for i,lev,p in field.rows:
        z=np.asarray((*p,lev/63.))@a
        signs=np.random.default_rng(20100+i).choice((-1.,1.),size=64)
        out+=signs*np.roll(z,i)
    return out/np.linalg.norm(out)
def main(path):
    out=[]
    for seed in (10341,10343,10357,10369):
        w=world(seed,12);m=Memory.acquire(w.body,("sense",),seed=seed)
        codes=np.array([code(m.recover(address(Query.parse(q)))[1]) for q in w.queries.values()])
        rng=np.random.default_rng(seed+10000);cues=rng.normal(size=(8,64));cues/=np.linalg.norm(cues,axis=1)[:,None]
        for gain in (.35,.75):
            r=panel(cues,codes,seed,gain);out.append(dict(seed=seed,gain=gain,**r))
    Path(path).write_text(json.dumps(out,indent=2)+"\n")
if __name__=="__main__":main(sys.argv[1])
