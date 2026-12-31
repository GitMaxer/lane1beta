"""M300 detached incremental sufficient-statistics inference, research only.
One new independent FIT source contributes rank-one statistics; all original
FIT/CAL receipts must remain current. A repeated actor requires full rebuild
because its weights change. No external weights/observations, no fact API.
Floating-point eigendecomposition differs from SVD; not a bit-exact cache.
"""
from hashlib import sha256
import numpy as np
from ..global_merge.experience_core import ExperienceCore
from ..hkb.body import _receipt
from ..hkb.contract import require,encode,name
from .derived_experience_field import signed,design,WIDTH
from .prepared_experience_chart import frozen

def _gate(core,g):
    require(type(core)is ExperienceCore and type(g)is str and core.digest()==g,'current authority')
    return core.snapshot(),core.views()[1]

def _read(body,r,scope):
    require(type(r)is tuple and len(r)==5 and type(r[1])is int and all(type(r[k])is str for k in (0,2,3,4)),'typed receipt')
    a=body._active.get(r[0]);require(a is not None and _receipt(a[0])==r and body._atlas.current(body._owner,a[0]),'stale witness')
    o=a[1];require((o.scope,o.context,o.predicate)==scope and o.present and o.partition in ('fit','validate'),'wrong witness scope');return o

def _fit(G,H,S,C,T,v,rows):
    ev,V=np.linalg.eigh(S);V=V[:,::-1][:,:min(WIDTH,rows)];B=design(C);options=[]
    for lam in (.1,1.,10.,100.):
        W=np.linalg.solve(G+lam*np.eye(G.shape[0]),H)
        for k in (0,4,8,14,WIDTH):
            k=min(k,V.shape[1]);Z=V[:,:k];u=(W@Z)@Z.T;loss=float(np.average(np.mean((np.clip(C+B@u,-1,1)-T)**2,axis=1),weights=v));options.append((loss,k,lam,u))
    return min(options,key=lambda x:(x[0],x[1],x[2]))

class IncrementalGroupedStatistics:
    def __init__(self,core,receipts,*,expected_generation,scope,context,predicate):
        snapshot,body=_gate(core,expected_generation);self._scope=(scope,context,predicate)
        for n in self._scope:name(n)
        require(type(receipts)is tuple and 6<=len(receipts)<=8192,'bounded explicit receipts');data={'fit':[],'validate':[]};part={};events=set();ids=set()
        for r in sorted(receipts):
            o=_read(body,r,self._scope);require(r[0] not in ids and (o.group,o.event) not in events and part.get(o.group,o.partition)==o.partition,'duplicate or crossed witness');ids.add(r[0]);events.add((o.group,o.event));part[o.group]=o.partition;data[o.partition].append((signed(o.before),signed(o.after),o.group))
        def matrix(rows):
            require(len(rows)>=2,'insufficient records');X,Y,g=zip(*rows);_,ix,n=np.unique(g,return_inverse=True,return_counts=True);return np.stack(X),np.stack(Y),1./n[ix],len(n)
        X,Y,w,nf=matrix(data['fit']);C,T,v,nc=matrix(data['validate']);require(nf>=4 and nc>=2,'insufficient groups');A=design(X);R=Y-X
        self._G=frozen(A.T@(A*w[:,None]));self._H=frozen(A.T@(R*w[:,None]));self._S=frozen(R.T@(R*w[:,None]));self._C=frozen(C);self._T=frozen(T);self._v=frozen(v);self._groups=frozenset(part);self._events=frozenset(events);self._receipts=tuple(sorted(receipts));self.fit_rows=len(X);self.fit_groups=nf;self.cal_groups=nc;self._seal(core,snapshot,expected_generation)
    def _seal(self,core,snapshot,g):
        loss,k,lam,W=_fit(self._G,self._H,self._S,self._C,self._T,self._v,self.fit_rows);require(core.snapshot() is snapshot and core.digest()==g,'publication during derivation');self._core=core;self._snapshot=snapshot;self._generation=g;self._W=frozen(W);self.rank=k;self.ridge=lam;self.cal_loss=loss;self.model_pin=sha256(encode(['incremental-group-balanced-statistics-signed47-v1',self._scope,self._receipts,k,lam])+np.asarray(W,dtype='<f8').tobytes()).hexdigest()
    def add_independent(self,core,receipt,*,expected_generation):
        require(core is self._core and len(self._receipts)<8192,'foreign or bounded candidate');snapshot,body=_gate(core,expected_generation)
        # Every old source proof must still be current; no stale model repair
        # through a new FIT receipt. Source ownership cannot be transferred.
        for r in self._receipts:_read(body,r,self._scope)
        o=_read(body,receipt,self._scope);require(o.partition=='fit' and o.group not in self._groups and (o.group,o.event) not in self._events and all(r[0]!=receipt[0] for r in self._receipts),'new independent FIT group required')
        x,y=signed(o.before),signed(o.after);a=design(x);e=y-x;n=object.__new__(type(self));n.__dict__.update(self.__dict__);n._G=frozen(self._G+np.outer(a,a));n._H=frozen(self._H+np.outer(a,e));n._S=frozen(self._S+np.outer(e,e));n._groups=self._groups|{o.group};n._events=self._events|{(o.group,o.event)};n._receipts=tuple(sorted(self._receipts+(receipt,)));n.fit_groups+=1;n.fit_rows+=1;n._seal(core,snapshot,expected_generation);return n
    def predict(self,core,x,*,expected_generation):
        require(core is self._core and core.snapshot() is self._snapshot and expected_generation==self._generation,'stale or foreign statistics');y=np.clip(np.asarray(x,dtype=np.float64)+design(x)@self._W,-1,1);require(core.snapshot() is self._snapshot,'publication during read');return y
    @property
    def numeric_bytes(self):return sum(x.nbytes for x in (self._G,self._H,self._S,self._C,self._T,self._v,self._W))
