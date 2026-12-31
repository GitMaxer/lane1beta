"""Fresh structured calibration independent of held source facts and hidden map."""
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import FACETS,HOME,ROLES,draws,record,apply
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from ..y339.relation import BPLACE,key,perm,drive,centered,code,fit,transform
def world(seed):
    states=draws(seed+20000,20);names=np.random.default_rng(seed+734).permutation(tuple(sorted(states,key=lambda v:int(v.split('-')[-1])))).tolist()
    anchors=names[:4];subjects=names[4:];rng=np.random.default_rng(seed+1997)
    mapping={i:(int(j),tuple(map(int,rng.permutation(3)))) for i,j in zip(FACETS,rng.permutation(FACETS),strict=True)}
    for j,s in enumerate(subjects[:8]):
        states[s]={FACETS[i]:tuple(np.roll((.10,.30,.60),(i+j)%3).tolist()) for i in ((j+k)%8 for k in range(4))}
    body=KnowledgeBody('context_measurement',[*states,'sensor'],{'sense':ROLES});truth={}
    for s in names:
        record(body,'obs-A-'+s,s,states[s],place=HOME);truth[(s,'A')]=states[s]
        if s in subjects:
            v=apply(states[s],mapping);record(body,'obs-B-'+s,s,v,place=BPLACE);truth[(s,'B')]=v
    return body,names,anchors,subjects,mapping,truth
