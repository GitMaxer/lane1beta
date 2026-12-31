"""Corroborated noisy calibration; no clean target exposed to learner."""
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.bound_world import ROLES,report
from ..hkb.contract import LABELS,decode,encode
from .manifold_world import draw

def calibration(seed,*,structured=True,noise=1):
    rng=np.random.default_rng(seed);ids=[f"cal-{i}" for i in range(192)]
    b=KnowledgeBody("robust-cal",[x for who in ids for x in (who,who+"-target")],{"sense":ROLES},deep_limit=4096)
    for j,who in enumerate(ids):
        part="fit" if j<128 else "validate";state=draw(rng,structured)
        for i in rng.choice(list(state),noise,replace=False):
            l,p=state[i];p=tuple(.85*np.asarray(p)+.15*rng.dirichlet(np.ones(3)))
            state[i]=((l+int(rng.integers(1,63)))%64,p)
        for g in (f"{part}-{who}-u",f"{part}-{who}-v"):
            obj=decode(report("obs-"+who,g,who,{i:p for i,(l,p) in state.items()}));obj["right"]=who+"-target"
            obj["partition"]=part;obj["after_levels"]={LABELS[i]:l for i,(l,p) in state.items()}
            b.write(encode(obj))
    return b
