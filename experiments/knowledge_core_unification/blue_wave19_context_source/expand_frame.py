"""Wave19C4 — exact residual-triggered source frame expansion.

New orthogonal directions are admitted only from individually observed,
independently co-witnessed source tuples in the current canonical owner.
Preserve existing block basis/embedding/mean/radius; consume only spare
64D directions and existing radial energy. Old observed coordinates are
byte-exact. Unsupported residual/radius refuses rather than silently losing
new information. This is detached source-frame adaptation, not native W.
"""
from dataclasses import dataclass
from hashlib import sha256
import json,math
import numpy as np
from ..blue_wave18_ca3_source_gate.gate import require
from ..blue_wave17_hypergraph.hypergraph import observations
from ..blue_wave17_hypergraph.benchmark import FACETS
from .factor_frame import features,NAMES
from . import spherical_frame as old
from .authority import issue,current

@dataclass(frozen=True)
class Growth:
    name:str
    basis:tuple
    embedding:tuple
@dataclass(frozen=True)
class Expanded:
    original:object
    grown:tuple
    independent_witnesses:tuple
    def digest(self):return sha256(json.dumps(dict(original=self.original.digest(),grown=[vars(g)for g in self.grown],witness=self.independent_witnesses),sort_keys=True,separators=(',',':')).encode()).hexdigest()

def residual(b,f):
    B=np.asarray(b.basis);c=f-np.asarray(b.mean);return c-B@(B.T@c)

def acquire(source,sphere,actual_queries,seed):
    """One current canonical HKB owner, not externally supplied residual array."""
    frame=sphere.frame;require(current(sphere,source,frame.source_pin),'current issued source frame generation')
    groups={};roles=source.locations;seen_groups=set();seen_entities=set()
    for c,Q in enumerate(actual_queries):
        samples=observations(source.owner,Q,FACETS,'fit')
        for s in samples:
            require(s.location==roles[c]and s.entity not in seen_entities and not seen_groups.intersection(s.groups),'independent observed source witness')
            seen_entities.add(s.entity);seen_groups.update(s.groups)
            x,y=(s.labels[FACETS.index(a)]for a in source.axes[:2]);v=(x,y,c)
            if v not in frame.fit_visible:groups.setdefault(v,[]).append((s.entity,s.pins))
    witnesses=tuple((v,tuple(g))for v,g in sorted(groups.items())if len(g)>=2)
    require(bool(witnesses),'no independent observed novel source coordinate')
    X=[dict(zip(NAMES,features(source,v),strict=True))for v,_ in witnesses];spec=[]
    for b in frame.blocks:
        R=np.asarray([residual(b,x[b.name])for x in X]);_,s,U=np.linalg.svd(R,full_matrices=False)
        rank=int(np.count_nonzero(s>max(1e-10,s[0]*1e-8)))if len(s)else 0
        if rank:
            D=U[:rank].T;B=np.asarray(b.basis);require(np.max(abs(B.T@D))<1e-8,'residual direction orthogonal to old source basis');spec.append((b.name,D))
    total=sum(D.shape[1]for _,D in spec);E=np.concatenate([np.asarray(b.embedding)for b in frame.blocks]+[np.asarray(sphere.radii).T],axis=1)
    require(E.shape[1]+total<=64,'spare physical rank budget')
    if total:
        A=np.random.default_rng(seed+731).normal(size=(64,total));A-=E@(E.T@A);Q=np.linalg.qr(A)[0];require(np.max(abs(E.T@Q))<1e-10,'old carrier exact preservation')
    growth=[];off=0
    for name,D in spec:
        r=D.shape[1];growth.append(Growth(name,tuple(map(tuple,D)),tuple(map(tuple,Q[:,off:off+r]))));off+=r
    return issue(Expanded(sphere,tuple(growth),witnesses))

def encode(source,expanded,visible):
    sphere=expanded.original;frame=sphere.frame;require(current(expanded,source,frame.source_pin)and current(sphere,source,frame.source_pin),'current issued source generation')
    f=dict(zip(NAMES,features(source,visible),strict=True));r=[residual(b,f[b.name])for b in frame.blocks]
    # Preserve the old spherical encoder bit-for-bit for rows with no observed
    # residual. Numerical round-off is not a new structural direction.
    if all(np.linalg.norm(d)<1e-10 for d in r):
        s,z,parts,conf=old.encode(source,sphere,visible);return s,z,parts,conf
    G={g.name:g for g in expanded.grown};k=len(frame.blocks);out=np.zeros(64);parts={};confidence={}
    for i,b in enumerate(frame.blocks):
        B=np.asarray(b.basis);E=np.asarray(b.embedding);u=np.asarray(sphere.radii[i]);delta=f[b.name]-np.asarray(b.mean)
        y=B.T@delta/sphere.bounds[i];rem=r[i];s2=float(y@y);signal=E@y
        if np.linalg.norm(rem)>=1e-10:
            g=G.get(b.name)
            if g is None:return 'unsupported_residual',None,None,None
            D=np.asarray(g.basis);Q=np.asarray(g.embedding);v=D.T@rem/sphere.bounds[i]
            if np.linalg.norm(rem-D@(D.T@rem))>=1e-9:return 'unsupported_residual',None,None,None
            signal+=Q@v;s2+=float(v@v)
        if s2>1+1e-10:return 'unsupported_radius',None,None,None
        z=(signal+u*math.sqrt(max(0.,1-s2)))/math.sqrt(k);parts[b.name]=z;confidence[b.name]=math.sqrt(s2);out+=z
    require(abs(np.linalg.norm(out)-1)<1e-8,'unit block energy')
    return 'encoded',out,parts,confidence

def audit(seed,source,visible,actual_queries):
    sphere=old.fit(source,visible,seed);expanded=acquire(source,sphere,actual_queries,seed)
    old_exact=0;novel_encoded=0;novel_residual=0;refused=[];max_res=0.;novel_full_error=0.;comparisons=0
    frame=sphere.frame;G={g.name:g for g in expanded.grown}
    for v in visible:
        s,a,_,_=old.encode(source,sphere,v);s2,b,_,_=encode(source,expanded,v);old_exact+=int(s==s2=='encoded'and np.array_equal(a,b))
    for v,_ in expanded.independent_witnesses:
        F=dict(zip(NAMES,features(source,v),strict=True));r=[float(np.linalg.norm(residual(b,F[b.name])))for b in frame.blocks]
        max_res=max(max_res,max(r));novel_residual+=int(max(r)>1e-10)
        status,z,_,_=encode(source,expanded,v)
        if z is None:refused.append((v,status));continue
        novel_encoded+=1
        # Reconstruct full typed features from old and appended subspaces;
        # verify exact feature-space residual, not merely FIT coordinates.
        k=len(frame.blocks)
        for i,b in enumerate(frame.blocks):
            E=np.asarray(b.embedding);B=np.asarray(b.basis)
            C=B@(E.T@z*math.sqrt(k)*sphere.bounds[i])+np.asarray(b.mean)
            if b.name in G:
                g=G[b.name];C+=np.asarray(g.basis)@(np.asarray(g.embedding).T@z*math.sqrt(k)*sphere.bounds[i])
            novel_full_error=max(novel_full_error,float(np.max(abs(C-F[b.name]))));comparisons+=1
    return dict(seed=seed,old_frame=sphere.digest(),expanded=expanded.digest(),old_rank=sum(b.rank for b in frame.blocks)+len(sphere.radii),growth={g.name:len(g.basis[0])for g in expanded.grown},independently_witnessed_novel=len(expanded.independent_witnesses),old_exact=old_exact,old_total=len(visible),novel_with_nonzero_residual=novel_residual,novel_encoded=novel_encoded,novel_refused=refused,max_old_basis_residual=max_res,full_feature_inverse_max=novel_full_error,full_feature_comparisons=comparisons,native_ticks=0)

if __name__=='__main__':
    import argparse
    from pathlib import Path
    from .fixture import design,source_fixture
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
    for seed in (11303,11311):
        r,s,b,p=design(seed);owner,C,H,Q=source_fixture(seed+17000);require(owner.digest()==s.owner.digest(),'exact canonical source snapshot replay')
        v=tuple(tuple(x['visible'])for x in r if x['split']=='train');rows.append(audit(seed,s,v,tuple(c[0]for c in C)));a.out.write_text(json.dumps(rows,indent=2));print(rows[-1],flush=True)
