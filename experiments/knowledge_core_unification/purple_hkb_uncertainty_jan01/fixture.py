"""Actual HKB journal/Atlas source-disjoint calibration groups and contexts."""
from dataclasses import dataclass
import numpy as np
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.bound_world import paired
from experiments.knowledge_core_unification.hkb.contract import LABELS,decode,encode
from experiments.knowledge_core_unification.hkb.lattice import Field
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.hkb.sealed_read import SealedMemory
from uncertainty import BatchBank

FACETS=(2,8,17,27,35,43,50,62)
ROLES=("agent","patient")
def random_field(rng):
    return Field(tuple((i,int(rng.integers(8,56)),tuple(map(float,rng.dirichlet(np.ones(3)*.65)))) for i in FACETS))
def mix(a,b,alpha=.5):
    return Field(tuple((i,int(round(alpha*l+(1-alpha)*m)),tuple(alpha*np.array(p)+(1-alpha)*np.array(q))) for (i,l,p),(j,m,q) in zip(a.rows,b.rows)))
def noise(a,rng,kind):
    rows=[]
    for j,(i,l,p) in enumerate(a.rows):
        if kind=="missing" and j in (1,3,5):continue
        if kind=="outlier" and j in (0,5):
            p=tuple(map(float,rng.dirichlet(np.ones(3)*.4)));l=int(rng.integers(0,64))
        else:
            strength={"small":.12,"noisy":.35,"missing":.2,"outlier":.08}[kind]
            p=tuple(map(float,(1-strength)*np.array(p)+strength*rng.dirichlet(np.ones(3))))
            l=int(np.clip(l+rng.integers(-max(1,int(strength*20)),max(1,int(strength*20))+1),0,63))
        rows.append((i,l,p))
    return Field(tuple(rows))
def make(seed,split,width,n=12):
    rng=np.random.default_rng(seed)
    tag=f"{split}-{seed}"
    places=(("world-"+tag,"north-"+tag,7),("world-"+tag,"south-"+tag,7))
    ids=[f"{tag}-who-{i}" for i in range(n)]
    reverse=[f"{tag}-reverse-{i}" for i in range(n)]
    extra=[f"{tag}-conflict",f"{tag}-unknown-reverse",f"{tag}-duplicate"]
    body=KnowledgeBody("owner-"+tag,ids+reverse+extra,{"sense":ROLES})
    code={}
    def write(place,left,right,before,after,event,group,revision=0):
        obj=decode(paired(event,group,"fit",left,"sense",right,{i:w for i,l,w in before.rows},{i:w for i,l,w in after.rows},place=place,revision=revision))
        obj["before_levels"]={LABELS[i]:l for i,l,w in before.rows};obj["after_levels"]={LABELS[i]:l for i,l,w in after.rows}
        return body.write(encode(obj),expected_prior=revision-1 if revision else None).receipt
    for pi,place in enumerate(places):
        forward=[random_field(rng) for _ in ids];backward=[random_field(rng) for _ in ids]
        # Similar but not identical source distractor (one weakly perturbed field).
        forward[-1]=noise(forward[-2],rng,"small")
        code[place,"agent"]=forward;code[place,"patient"]=backward
        for i,(l,r) in enumerate(zip(ids,reverse)):
            for g in ("A","B"):write(place,l,r,backward[i],forward[i],f"event-{pi}-{i}",f"{tag}-witness-{g}")
        # Exact duplicate forward source creates genuine geometric ambiguity.
        for g in ("A","B"):write(place,extra[2],reverse[1],Field(()),forward[0],f"dup-{pi}",f"{tag}-witness-{g}")
        # Conflicting current Atlas event: no qualified target field in M.
        conflict=random_field(rng);code[place,"conflict"]=conflict
        write(place,extra[0],reverse[0],Field(()),conflict,f"conflict-{pi}",f"{tag}-witness-A")
        write(place,extra[0],extra[1],Field(()),conflict,f"conflict-{pi}",f"{tag}-witness-B")
    mem=Memory.acquire(body,("sense",),width=width,seed=seed);seal=SealedMemory(mem)
    banks={}
    for place in places:
        for a,b in (ROLES,ROLES[::-1]):
            banks[place,a]=BatchBank(seal,body,place,"sense",a,b)
    # Query source-only data independent of labels at scoring time.
    samples=[]
    for pi,place in enumerate(places):
        for i in (2,3,4,5,6,7,8,9,10,11):
            a=code[place,"agent"][i];key=(*place,"sense","agent",ids[i],"patient")
            for mode in ("small","noisy","outlier","missing"):
                samples.append((place,"agent",mode,noise(a,rng,mode),key))
        # Sample true reverse (avoid 0 and 1 because source duplicate/conflict).
        for i in (3,5,7,9):
            b=code[place,"patient"][i]
            samples.append((place,"patient","reverse_valid",noise(b,rng,"small"),(*place,"sense","patient",reverse[i],"agent")))
        for i in (2,4,6,8):
            samples.append((place,"agent","mixed",mix(code[place,"agent"][i],code[place,"agent"][i+1],float(rng.uniform(.35,.65))),None))
            samples.append((place,"agent","wrong_context",noise(code[places[1-pi],"agent"][i],rng,"small"),None))
            samples.append((place,"agent","wrong_direction",noise(code[place,"patient"][i],rng,"small"),None))
            samples.append((place,"agent","unknown",random_field(rng),None))
        samples.append((place,"agent","duplicate",code[place,"agent"][0],None))
        samples.append((place,"agent","conflict",code[place,"conflict"],None))
    return body,mem,seal,banks,samples,write,places,ids,reverse,code
