"""Two unlabeled mode manifolds in one scope/context/mask."""
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.bound_world import FACETS,ROLES,report,read_packet
from ..hkb.contract import decode,encode,LABELS
from .manifold_world import write,draw as baseline

def draw(rng,mode):
    if mode==2:return baseline(rng,False)
    latent=rng.dirichlet(np.ones(3),size=3);levels=rng.integers(64,size=2);state={}
    for j,i in enumerate(FACETS):
        if j<3:p=latent[j]
        elif mode==0:p=.4*np.roll(latent[j%3],j%3)+.6*latent[(j+1)%3]
        else:p=.7*np.roll(latent[(j+2)%3],(j+1)%3)+.3*np.roll(latent[(j+1)%3],2)
        state[i]=(int(levels[(j+mode*(j//3))%2]),tuple(map(float,p)))
    return state

def calibration(seed,*,false=False):
    rng=np.random.default_rng(seed);ids=[f"cal-{i}" for i in range(160)]
    b=KnowledgeBody("union-cal",[x for who in ids for x in (who,who+"-target")],{"sense":ROLES},deep_limit=4096)
    # Randomly interleave modes within FIT and CAL, no exposed mode labels.
    for j,who in enumerate(ids):
        part="fit" if j<112 else "validate"
        mode=int(rng.integers(2)) if not false or part=="fit" else 2
        state=draw(rng,mode)
        for g in (f"{part}-{who}-u",f"{part}-{who}-v"):
            obj=decode(report("obs-"+who,g,who,{i:p for i,(l,p) in state.items()}));obj["right"]=who+"-target"
            obj["partition"]=part;obj["after_levels"]={LABELS[i]:l for i,(l,p) in state.items()}
            b.write(encode(obj))
    return b
def held(seed,n=128,tail=.25):
    rng=np.random.default_rng(seed+30000);ids=[f"held-{i}" for i in range(n)]
    b=KnowledgeBody("union-held",[*ids,"sensor"],{"sense":ROLES},deep_limit=4096)
    states={}
    for j,who in enumerate(ids):
        mode=2 if j<round(n*tail) else int(rng.integers(2))
        states[who]=draw(rng,mode);write(b,who,states[who])
    return b,states,{who:read_packet(who) for who in ids}
