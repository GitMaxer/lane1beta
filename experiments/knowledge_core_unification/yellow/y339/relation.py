"""Fixed subject/context role composition and source-disjoint learned facet transport."""
from itertools import permutations
import numpy as np
from scipy.optimize import linear_sum_assignment
from experiments.knowledge_core_unification.hkb.bound_world import FACETS,HOME,ROLES,draws,record,apply
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from ..y327.sparse import selected
BPLACE=('lab','south',7)
PERMS=tuple(permutations(range(3)))
def world(seed):
    states=draws(seed+20000,20);names=np.random.default_rng(seed+734).permutation(tuple(sorted(states,key=lambda v:int(v.split('-')[-1])))).tolist()
    anchors=names[:4];subjects=names[4:];rng=np.random.default_rng(seed+1997)
    mapping={i:(int(j),tuple(map(int,rng.permutation(3)))) for i,j in zip(FACETS,rng.permutation(FACETS),strict=True)}
    body=KnowledgeBody('context_measurement',[*states,'sensor'],{'sense':ROLES});truth={}
    for s in names:
        record(body,'obs-A-'+s,s,states[s],place=HOME);truth[(s,'A')]=states[s]
        if s in subjects:
            v=apply(states[s],mapping);record(body,'obs-B-'+s,s,v,place=BPLACE);truth[(s,'B')]=v
    return body,names,anchors,subjects,mapping,truth
def key(s,ctx):return (*(HOME if ctx=='A' else BPLACE),'sense','agent',s,'patient')
def perm(seed,zone):
    rng=np.random.default_rng(seed+8513+zone*193);return rng.permutation(128)
def drive(seed,arm,s,ctx,zone,salt):
    if arm=='factor':
        base=np.asarray(selected(('Y339-subject-role-v1',s,'agent','patient'),zone,None));return (perm(seed,zone)[base] if ctx=='B' else base).tolist()
    return selected(key(s,ctx),zone,salt if arm=='sham' else None)
def centered(a,seed,arm,ctx,wrong=False):
    a=np.asarray(a,dtype=np.float64)
    if a.shape!=(2,128) or not np.isfinite(a).all():raise ValueError('basal')
    a=a-a.mean(axis=1,keepdims=True)
    if ctx=='B' and arm!='full':
        a=np.stack([a[z,np.roll(perm(seed,z),1) if wrong else perm(seed,z)] for z in range(2)])
    x=a.reshape(-1);n=float(np.linalg.norm(x));return None if n<=1e-12 else x/n
def code(mapping):
    dest=[];triangle=[]
    for i in FACETS:
        j,p=mapping[i];dest.append(FACETS.index(j));triangle.append(list(p))
    return dict(dest=dest,triangle=triangle)
def fit(A,B,tol=1e-10):
    A=np.asarray(A,dtype=float).reshape(-1,8,4);B=np.asarray(B,dtype=float).reshape(-1,8,4)
    if A.shape!=B.shape or not len(A) or not np.isfinite(A).all() or not np.isfinite(B).all():raise ValueError('paired teachers')
    cost=np.zeros((8,8));picks=np.empty((8,8),dtype=int);ties=np.zeros((8,8),dtype=bool)
    for i in range(8):
        for j in range(8):
            errs=[]
            for p in PERMS:
                x=np.empty_like(A[:,i]);x[:,0]=A[:,i,0]
                for k,v in enumerate(p):x[:,1+v]=A[:,i,1+k]
                errs.append(float(np.sum((x-B[:,j])**2)))
            order=np.argsort(errs,kind='stable');picks[i,j]=order[0];cost[i,j]=errs[order[0]];ties[i,j]=errs[order[1]]-errs[order[0]]<=tol
    r,c=linear_sum_assignment(cost);best=float(cost[r,c].sum())
    if np.any(ties[r,c]):return None
    for i,j in zip(r,c):
        alt=cost.copy();alt[i,j]=np.inf;ra,ca=linear_sum_assignment(alt)
        if float(alt[ra,ca].sum())<=best+tol:return None
    return dict(dest=c.tolist(),triangle=[list(PERMS[picks[i,j]]) for i,j in zip(r,c)])
def transform(x,T):
    a=np.asarray(x,dtype=float).reshape(8,4);out=np.empty_like(a)
    for i,(j,p) in enumerate(zip(T['dest'],T['triangle'],strict=True)):
        out[j,0]=a[i,0]
        for k,v in enumerate(p):out[j,1+v]=a[i,1+k]
    return out.reshape(32)
