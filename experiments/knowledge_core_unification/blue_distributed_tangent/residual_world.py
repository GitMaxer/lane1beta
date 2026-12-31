"""Preserve real sparse deviations, no denoising of witnessed geometry."""
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.bound_world import ROLES,read_packet
from .manifold_world import write,draw

def held(seed,n=128,noise=1):
    rng=np.random.default_rng(seed+30000)
    ids=[f"held-{i}" for i in range(n)];b=KnowledgeBody("residual-held",[*ids,"sensor"],{"sense":ROLES},deep_limit=4096)
    states={}
    for who in ids:
        state=draw(rng,True)
        for i in rng.choice(list(state),noise,replace=False):
            l,p=state[i]
            p=tuple(.85*np.asarray(p)+.15*rng.dirichlet(np.ones(3)))
            state[i]=((l+int(rng.integers(1,63)))%64,p)
        states[who]=state;write(b,who,state)
    return b,states,{who:read_packet(who) for who in ids}
