"""R11 source-only temporal bridge with matched represented-operator updates."""
from __future__ import annotations
import hashlib, json, numpy as np
from dataclasses import dataclass
NIN,NOUT,WIDTH,RANK=32,8,10,2
DOSE=.02

def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

def step_scale(make,old,dose=DOSE):
    lo,hi=0.,1.
    for _ in range(40):
        if np.linalg.norm(make(hi)-old)>=dose:break
        hi*=2
    else: raise RuntimeError('unreachable operator dose')
    for _ in range(40):
        m=(lo+hi)/2
        if np.linalg.norm(make(m)-old)<dose:lo=m
        else:hi=m
    return (lo+hi)/2

@dataclass
class Bridge:
    mode:str
    seed:int
    def __post_init__(self):
        rng=np.random.default_rng(self.seed)
        self.support=np.stack([rng.choice(NIN,WIDTH,replace=False) for _ in range(NOUT)])
        self.val=np.zeros((NOUT,WIDTH)); self.left=rng.normal(size=(NOUT,RANK))*.1;self.right=rng.normal(size=(RANK,NIN))*.1
        self.left.fill(0.) # same initial represented zero; right remains random
        self.corr=np.zeros((NOUT,NIN));self.n=0;self.replacements=0;self.total_ops=0
    def matrix(self):
        if self.mode=='dense': return self.left@self.right
        a=np.zeros((NOUT,NIN));np.put_along_axis(a,self.support,self.val,axis=1);return a
    def predict(self,x):
        return self.left@(self.right@x) if self.mode=='dense' else np.sum(self.val*x[self.support],axis=1)
    def update(self,x,y):
        old=self.matrix(); e=y-self.predict(x); outer=np.outer(e,x);self.corr+=outer;self.n+=1;self.total_ops+=NOUT*NIN
        if self.mode=='dense':
            dl=np.outer(e,self.right@x);dr=np.outer(self.left.T@e,x)
            if np.linalg.norm(dl)+np.linalg.norm(dr)<1e-14:raise RuntimeError('zero gradient')
            make=lambda t:(self.left+t*dl)@(self.right+t*dr)
            t=step_scale(make,old);self.left+=t*dl;self.right+=t*dr
        else:
            dv=np.take_along_axis(outer,self.support,axis=1);n=np.linalg.norm(dv)
            if n<1e-14:raise RuntimeError('zero sparse gradient')
            self.val+=DOSE*dv/n
        new=self.matrix();norm=float(np.linalg.norm(new-old));assert abs(norm-DOSE)<2e-9,(self.mode,norm)
        return norm,digest(new),digest(self.support) if self.mode!='dense' else digest(self.right)
    def adapt(self,enabled:bool):
        # Structural replacement is separate, charged operator displacement,
        # no new edge value until the next dose-matched observation update.
        old=self.matrix();changes=[]
        if enabled and self.mode=='adaptive':
            for i in range(NOUT):
                k=int(np.argmin(np.abs(self.val[i])));existing=set(self.support[i]);cand=max((j for j in range(NIN) if j not in existing),key=lambda j:abs(self.corr[i,j]))
                prev=int(self.support[i,k]);v=float(self.val[i,k]);
                if abs(self.corr[i,cand])>abs(self.corr[i,prev])*1.15 and abs(v)<=.025:
                    self.support[i,k]=cand;self.val[i,k]=0.;changes.append((i,prev,int(cand),v))
        self.corr.fill(0.);self.replacements+=len(changes)
        return dict(changes=changes,operator_prune_dose=float(np.linalg.norm(self.matrix()-old)),support_sha=digest(self.support),operator_sha=digest(self.matrix()))
