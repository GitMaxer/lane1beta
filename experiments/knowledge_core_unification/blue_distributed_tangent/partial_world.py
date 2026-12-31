"""Missing typed facets and sparse deviations, no imputation in witness rows."""
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.bound_world import ROLES,report,read_packet
from ..hkb.contract import LABELS,decode,encode
from .manifold_world import draw,write

def state(rng,missing,noise,structured=True):
    s=draw(rng,structured)
    for i in rng.choice(list(s),missing,replace=False):s.pop(i)
    for i in rng.choice(list(s),noise,replace=False):
        l,p=s[i];s[i]=((l+int(rng.integers(1,63)))%64,tuple(.85*np.asarray(p)+.15*rng.dirichlet(np.ones(3))))
    return s
def calibration(seed,*,missing=1,noise=1,structured=True):
    rng=np.random.default_rng(seed);ids=[f"cal-{i}" for i in range(256)]
    b=KnowledgeBody("partial-cal",[x for who in ids for x in (who,who+"-target")],{"sense":ROLES},deep_limit=4096)
    for j,who in enumerate(ids):
        part="fit" if j<192 else "validate";s=state(rng,missing,noise,structured)
        for g in (f"{part}-{who}-u",f"{part}-{who}-v"):
            obj=decode(report("obs-"+who,g,who,{i:p for i,(l,p) in s.items()}));obj["right"]=who+"-target"
            obj["partition"]=part;obj["after_levels"]={LABELS[i]:l for i,(l,p) in s.items()};b.write(encode(obj))
    return b
def held(seed,n=128,missing=1,noise=1):
    rng=np.random.default_rng(seed+30000);ids=[f"held-{i}" for i in range(n)]
    b=KnowledgeBody("partial-held",[*ids,"sensor"],{"sense":ROLES},deep_limit=4096)
    states={}
    for who in ids:
        s=state(rng,missing,noise);states[who]=s;write(b,who,s)
    return b,states,{who:read_packet(who) for who in ids}
