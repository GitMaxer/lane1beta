"""Wave19C — adaptive rank typed contextual geometry, within a single 64D space.

Identity/marker/context and learned conditional relation occupy independent
orthogonal subspaces; source context effects enter only the conditional
bridge. Rank is derived from source FIT variation, not fixed 8x8 blocks.
No teacher token or target ID is used. Detached semantic invariance and
exact controls are required before actual native use.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import numpy as np
from ..blue_wave18_ca3_source_gate.gate import require
from ..blue_wave17_hypergraph.native_candidate import unit
from .learned_lexicon import LearnedCodes
from .authority import issue,current

# Orthonormal contrast coordinates of the three-value simplex.
SIMPLEX=np.array([[1/np.sqrt(2),1/np.sqrt(6)],[-1/np.sqrt(2),1/np.sqrt(6)],[0.,-2/np.sqrt(6)]])
NAMES=('identity','marker','context','relation','identity_marker','context_relation','source_context_delta')

@dataclass(frozen=True)
class Block:
    name:str
    basis:tuple
    embedding:tuple
    mean:tuple
    scale:float
    @property
    def rank(self):return len(self.basis[0])
@dataclass(frozen=True)
class Frame:
    blocks:tuple
    source_pin:str
    fit_visible:tuple
    def digest(self):return sha256(json.dumps(dict(source_pin=self.source_pin,fit=self.fit_visible,blocks=[vars(b)for b in self.blocks]),sort_keys=True,separators=(',',':')).encode()).hexdigest()

def features(source,visible):
    x,y,c=visible
    require(all(type(i)is int and 0<=i<3 for i in visible),'observed typed categories')
    q,d,k=SIMPLEX[x],SIMPLEX[y],SIMPLEX[c]
    p=np.asarray(source.posterior((x,y,c)),float);avg=np.mean([source.posterior((x,y,j))for j in range(3)],axis=0)
    require(p.shape==avg.shape==(3,) and np.isfinite(p).all() and abs(p.sum()-1)<1e-8,'current source posterior')
    rel=p@SIMPLEX;delta=(p-avg)@SIMPLEX
    return (q,d,k,rel,np.kron(q,d),np.kron(k,rel),delta)

def fit(source,visible,seed):
    require(type(visible)is tuple and len(set(visible))==len(visible) and len(visible)>=12,'independent observed source FIT inventory')
    require(source.model.current(source.owner),'current source owner')
    X=[features(source,v)for v in visible];spec=[];ranks=[]
    for j,n in enumerate(NAMES):
        a=np.asarray([r[j]for r in X],float);mu=a.mean(0);C=a-mu
        _,s,U=np.linalg.svd(C,full_matrices=False)
        rank=int(np.count_nonzero(s>max(1e-10,s[0]*1e-8)))if len(s) else 0
        # Always preserve nonzero observed degrees. No artificial capacity
        # supplied to unobserved modes; zero-variation factor abstains.
        if rank==0:continue
        B=U[:rank].T;scale=float(np.sqrt(np.mean(np.sum((C@B)**2,axis=1))))
        require(scale>1e-10,'observed factor energy')
        spec.append((n,B,mu,scale));ranks.append(rank)
    require(sum(ranks)<=64 and all(n in [v[0]for v in spec]for n in NAMES[:4]),'bounded source rank and core typed factors observed')
    carrier=np.linalg.qr(np.random.default_rng(seed+991).normal(size=(64,sum(ranks))))[0];offset=0;blocks=[]
    for n,B,mu,scale in spec:
        r=B.shape[1];E=carrier[:,offset:offset+r];offset+=r
        # The orientation of each block is learned only within its actual
        # observed source coordinate span; blocks themselves remain orthogonal.
        blocks.append(Block(n,tuple(map(tuple,B)),tuple(map(tuple,E)),tuple(mu.tolist()),scale))
    return issue(Frame(tuple(blocks),source.model.source_pin,visible))
def encode(source,frame,visible,mode='typed'):
    require(current(frame,source,frame.source_pin),'current issued source frame generation')
    require(mode in ('typed','identity_only','marker_only','context_only','relation_only','local_no_bridge','bridge_only'),'typed frame ablation')
    f=dict(zip(NAMES,features(source,visible),strict=True));out=np.zeros(64);parts={}
    for b in frame.blocks:
        x=(f[b.name]-np.array(b.mean))@np.array(b.basis)
        z=np.array(b.embedding)@(x/b.scale)
        parts[b.name]=z
        keep=(mode=='typed' or mode==b.name+'_only' or mode=='local_no_bridge'and b.name in NAMES[:4] or mode=='bridge_only'and b.name in NAMES[4:])
        if keep:out+=z
    if np.linalg.norm(out)<1e-12:return None,parts
    return unit(out),parts

class FactorCodes(LearnedCodes):
    def __init__(self,*args,frame,mode='typed',**kwargs):
        super().__init__(*args,**kwargs);self.frame=frame;self.mode=mode
    def __getitem__(self,p):
        v=self.visible(p);require(v is not None,'source compiler refused')
        (x,y,c),spans=v;used=(x,y,(c+self.rotation)%3)
        z,parts=encode(self.source,self.frame,used,self.mode);require(z is not None,'unobserved typed component')
        self.receipts.append(dict(visible=(x,y,c),used=used,spans=spans,frame=self.frame.digest(),mode=self.mode,part_norms={k:float(np.linalg.norm(v))for k,v in parts.items()}))
        return z,z

def audit(seed,source,fit_visible):
    frame=fit(source,fit_visible,seed);E=np.concatenate([np.asarray(b.embedding)for b in frame.blocks],axis=1);Gram=E.T@E;err=float(np.max(abs(Gram-np.eye(len(Gram)))))
    allv=tuple((x,y,c)for c in range(3)for x in range(3)for y in range(3));rows=[]
    for v in allv:
        z,p=encode(source,frame,v);require(z is not None,'nonzero typed frame')
        rows.append((z,p))
    # Context changes may alter relation, context and conditional bridge, but
    # never identity/marker anchor components in the same canonical frame.
    checks=[]
    for x in range(3):
        for y in range(3):
            base=rows[x*3+y][1]
            for c in (1,2):
                new=rows[c*9+x*3+y][1]
                checks.append(dict(visible=(x,y,c),identity_exact=bool(np.array_equal(base['identity'],new['identity'])),marker_exact=bool(np.array_equal(base['marker'],new['marker'])),
                    context_delta=float(np.linalg.norm(base['context']-new['context'])),relation_delta=float(np.linalg.norm(base['relation']-new['relation']))))
    full=np.stack([z for z,_ in rows]);dense=np.linalg.qr(np.random.default_rng(seed+551).normal(size=(64,64)))[0]@full.T;dense=dense.T
    return dict(seed=seed,frame=frame.digest(),ranks={b.name:b.rank for b in frame.blocks},total_rank=len(Gram),orthogonality_error=err,context_invariance=checks,all_identity_exact=sum(x['identity_exact']for x in checks),all_marker_exact=sum(x['marker_exact']for x in checks),dense_rotation_gram_error=float(np.max(abs(full@full.T-dense@dense.T))),native_ticks=0,source_pin=frame.source_pin)

if __name__=='__main__':
    import argparse
    from pathlib import Path
    from .fixture import design
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
    for seed in (11303,11311):
        r,s,b,p=design(seed);v=tuple(tuple(x['visible'])for x in r if x['split']=='train');rows.append(audit(seed,s,v));a.out.write_text(json.dumps(rows,indent=2));print({k:rows[-1][k]for k in ('seed','ranks','all_identity_exact','all_marker_exact','dense_rotation_gram_error')},flush=True)
