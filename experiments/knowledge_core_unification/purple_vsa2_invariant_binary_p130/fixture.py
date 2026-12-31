"""Actual P123 repeated support fixture with new native seeds."""
from ..purple_vsa2_invariant_persistence_p123.native import *
from ..purple_vsa2_invariant_persistence_p123.persist import PersistentBinding
from ..purple_vsa2_witnessed_invariants_p115.bridge import InvariantBinding
from ..purple_vsa2_witnessed_invariants_p115.native import vector,SCOPE,CONTEXT,SENSOR
from ..global_merge.experience_core import ExperienceCore
from ..hkb.body import KnowledgeBody
from ..hkb.relation_example import event
from ..hmce.vsa2_projector.invariant_atlas import InvariantAtlas

def fixture(core,seed,n):
    owner=ExperienceCore(KnowledgeBody("persist-lab",["subject","sensor"],{"sense":("agent","patient")}),"persist-lab",scope=SCOPE)
    binding=InvariantBinding(InvariantAtlas("persist-lab",CONTEXT,SENSOR))
    F=[];C=[];points=[]
    def src(a,b,verb,scope,point_override=None):
        text,v,s,h=capture(core,a,b,verb,SCOPES[scope])
        packet=event("input-"+h,"group-"+h,"subject","sense","sensor",source="raw-"+h,
                     scope=SCOPE,context=CONTEXT,time=0)
        return Experience(packet,SENSOR,vector(v,s) if point_override is None else point_override)
    cells=tuple((verb,scope) for verb in VERBS[:n//3] for scope in SCOPES)
    for verb,scope in cells:
        for i,(a,b) in enumerate(NAMES):
            e=src(a,b,verb,scope);(F if i<2 else C).append(e)
            if i==0:points.append(e.point)
            else:assert points[-1]==e.point
    assert len(set(points))==n
    owner.revise(tuple(e.packet for e in F+C),expected_digest=owner.digest())
    binding=binding.acquire(owner,F,C,(),expected_owner=owner.digest(),expected_atlas=binding.atlas.digest())
    original=PersistentBinding.seal(owner,binding,expected_owner=owner.digest())
    snap=original.snapshot()
    return owner,original,points,F
