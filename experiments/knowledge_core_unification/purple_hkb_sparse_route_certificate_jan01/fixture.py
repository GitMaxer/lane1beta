from experiments.knowledge_core_unification.hkb.bound_world import world,record,paired,HOME,draws
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.hkb.lattice import Field
from experiments.knowledge_core_unification.hkb.sealed_read import SealedMemory
from adapter import Route

SOUTH=("lab","south",7)
def fixture(seed,n=24,width=256):
    # Actual source/Atlas HKB fixture and two-direction independent observation.
    w=world(seed,n,reserved=("duplicate",)+tuple(f"rev-held-{i}" for i in range(n)))
    reversed_states=draws(seed+1,n)
    for who,state in w.states.items():
        for group in ("green","yellow"):
            w.body.write(paired("south-"+who,group,"fit",who,"sense","rev-"+who,reversed_states[who],state,place=SOUTH))
    m=Memory.acquire(w.body,("sense",),width=width,seed=seed)
    return w,m,SealedMemory(m)
def route(place,cue,reverse=False):
    return Route(place,"sense","patient" if reverse else "agent","agent" if reverse else "patient",cue)
def cue_for(w,who,place=HOME,reverse=False):
    rr=route(place,Field(()),reverse)
    return factual(w.body,_probe((*place,"sense",rr.from_role,who,rr.to_role))).paired
