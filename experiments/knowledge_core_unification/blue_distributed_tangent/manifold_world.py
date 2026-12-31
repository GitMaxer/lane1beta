"""Controlled multi-facet worlds with and without shared latent structure."""
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.bound_world import FACETS,HOME,ROLES,report,read_packet
from ..hkb.contract import LABELS,decode,encode

def draw(rng,structured=True):
    if not structured:
        return {i:(int(rng.integers(64)),tuple(rng.dirichlet(np.ones(3)))) for i in FACETS}
    latent=rng.dirichlet(np.ones(3),size=3);levels=rng.integers(64,size=2)
    result={}
    for j,i in enumerate(FACETS):
        if j<3:p=latent[j]
        else:
            p=.4*np.roll(latent[j%3],j%3)+.6*latent[(j+1)%3]
        result[i]=(int(levels[j%2]),tuple(map(float,p)))
    return result
def write(body,who,state,rev=0,*,partition="fit",groups=None,place=HOME):
    key="obs-"+who
    groups=groups or (f"{partition}-{who}-u",f"{partition}-{who}-v")
    for g in groups:
        packet=decode(report(key,g,who,{i:p for i,(l,p) in state.items()},rev,place))
        packet["after_levels"]={LABELS[i]:l for i,(l,p) in state.items()}
        packet["partition"]=partition
        body.write(encode(packet),expected_prior=rev-1 if rev else None)
def calibration(seed,mode="structured"):
    rng=np.random.default_rng(seed)
    ids=[f"cal-{i}" for i in range(72)]
    # "sensor" is shared by all entries, so use disjoint endpoint identities
    # to meet the calibration split. Replace right in event records.
    body=KnowledgeBody("manifold-calibration",[x for i in ids for x in (i,i+"-target")],{"sense":ROLES},deep_limit=4096)
    for j,who in enumerate(ids):
        part="fit" if j<48 else "validate"
        structured=mode=="structured" or (mode=="spurious" and part=="fit")
        state=draw(rng,structured)
        for g in (f"{part}-{who}-u",f"{part}-{who}-v"):
            obj=decode(report("obs-"+who,g,who,{i:p for i,(l,p) in state.items()},0))
            obj["right"]=who+"-target";obj["partition"]=part
            obj["after_levels"]={LABELS[i]:l for i,(l,p) in state.items()};body.write(encode(obj))
    return body
def held(seed,n=64,tail=0.):
    rng=np.random.default_rng(seed+10000)
    ids=[f"held-{i}" for i in range(n)]
    states={who:draw(rng,j>=round(n*tail)) for j,who in enumerate(ids)}
    b=KnowledgeBody("manifold-held",[*ids,"sensor"],{"sense":ROLES},deep_limit=4096)
    for who,state in states.items():write(b,who,state)
    return b,states,{who:read_packet(who) for who in ids}
