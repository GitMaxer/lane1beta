"""Noncommuting composed factual transforms and context-only population permutations."""
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import FACETS,HOME,ROLES,draws,record,apply
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from ..y339.relation import code,fit,transform
from ..y327.sparse import selected
CONTEXT={'A':'north','B':'south','C':'east','D':'west','E':'center'}
PLACES={c:(HOME[0],name,HOME[2]) for c,name in CONTEXT.items()}
def key(s,ctx):return (*PLACES[ctx],'sense','agent',s,'patient')
def compose(P,Q):
    # Apply P first, then Q.
    return dict(dest=[Q['dest'][j] for j in P['dest']],triangle=[[Q['triangle'][j][v] for v in p] for j,p in zip(P['dest'],P['triangle'],strict=True)])
def world(seed):
    states=draws(seed+20000,20);names=np.random.default_rng(seed+734).permutation(tuple(sorted(states,key=lambda v:int(v.split('-')[-1])))).tolist();anchors=names[:4];subjects=names[4:]
    rng=np.random.default_rng(seed+1997)
    def map_():return {i:(int(j),tuple(map(int,rng.permutation(3)))) for i,j in zip(FACETS,rng.permutation(FACETS),strict=True)}
    P,Q=map_(),map_()
    for j,s in enumerate(subjects[:8]):
        states[s]={FACETS[i]:tuple(np.roll((.10,.30,.60),(i+j)%3).tolist()) for i in ((j+k)%8 for k in range(4))}
    body=KnowledgeBody('ordered_context_measurement',[*states,'sensor'],{'sense':ROLES});truth={}
    for s in names:
        A=states[s];record(body,'obs-A-'+s,s,A,place=PLACES['A']);truth[s,'A']=A
        if s in subjects:
            B=apply(A,P);C=apply(A,Q);D=apply(B,Q);E=apply(C,P)
            for ctx,v in zip(('B','C','D','E'),(B,C,D,E),strict=True):
                record(body,'obs-'+ctx+'-'+s,s,v,place=PLACES[ctx]);truth[s,ctx]=v
    return body,names,anchors,subjects,(P,Q),truth
def perm(seed,zone,ctx):
    b=np.random.default_rng(seed+8513+zone*193).permutation(128);c=np.random.default_rng(seed+18311+zone*197).permutation(128)
    return {'A':np.arange(128),'B':b,'C':c,'D':c[b],'E':b[c]}[ctx]
def drive(seed,arm,s,ctx,zone):
    if arm=='factor':
        base=np.asarray(selected(('Y350-subject-role-v1',s,'agent','patient'),zone,None));return perm(seed,zone,ctx)[base].tolist()
    return selected(key(s,ctx),zone,None)
def centered(a,seed,arm,ctx,wrong=False):
    a=np.asarray(a,dtype=np.float64)
    if a.shape!=(2,128) or not np.isfinite(a).all():raise ValueError('basal')
    a=a-a.mean(axis=1,keepdims=True)
    if arm=='factor' and ctx!='A':
        inverse={'D':'E','E':'D'}.get(ctx,ctx) if wrong else ctx
        a=np.stack([a[z,perm(seed,z,inverse)] for z in range(2)])
    x=a.reshape(-1);n=float(np.linalg.norm(x));return None if n<=1e-12 else x/n
