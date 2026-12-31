"""Fresh hidden multi-facet laws with source/identity-disjoint FIT/CAL/HELD.
The learner sees only HKB paired observations, never this generator's maps.
"""
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.bound_world import FACETS,HOME,ROLES,paired,read_packet,record
from ..hkb.contract import LABELS
from .coupled import _PERMS

def law(rng):
    maps={}
    for i in FACETS:
        s,t=map(int,rng.choice(FACETS,2,replace=False))
        p,q=map(int,rng.integers(6,size=2))
        w=float(rng.choice([.25,.35,.45,.55,.65,.75]))
        maps[i]=(s,p,t,q,w)
    return maps

def perm(v,p):
    x=np.empty(3);x[list(_PERMS[p])]=v
    return x

def apply(state,mapping):
    return {i:tuple(w*perm(state[s],p)+(1-w)*perm(state[t],q)) for i,(s,p,t,q,w) in mapping.items()}

def draw(rng,mixed=False):
    if mixed:return {i:tuple(rng.dirichlet(np.ones(3))) for i in FACETS}
    return {i:tuple(np.eye(3)[int(rng.integers(3))]) for i in FACETS}

def calibration(seed,*,fit=64,cal=24):
    rng=np.random.default_rng(seed);maps={op:law(rng) for op in ("a","b")}
    ids=[f"cal-{i}" for i in range(4*(fit+cal))]
    body=KnowledgeBody("coupled-calibration",ids,dict.fromkeys(maps,ROLES),deep_limit=4096)
    data={op:{"fit":[],"validate":[]} for op in maps};k=0
    for op,mapping in maps.items():
        for part,count in (("fit",fit),("validate",cal)):
            for _ in range(count):
                x=draw(rng);y=apply(x,mapping);event=f"cal-event-{k}"
                for side in ("u","v"):
                    body.write(paired(event,f"{part}-{event}-{side}",part,ids[2*k],op,ids[2*k+1],x,y))
                data[op][part].append((x,y));k+=1
    return body,maps,data

def held(seed,n=24):
    rng=np.random.default_rng(seed+30000)
    states={f"held-{i}":draw(rng,True) for i in range(n)}
    body=KnowledgeBody("coupled-held",[*states,"sensor"],{"sense":ROLES},deep_limit=4096)
    for who,state in states.items():record(body,"obs-"+who,who,state)
    return body,states,{who:read_packet(who) for who in states}

def truth(state,maps,path):
    for op in path:state=apply(state,maps[op])
    return state
