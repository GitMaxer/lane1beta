"""M262: source-current packet geometry with repeated observations per actor.
Multiple physical windows can enrich geometry, but a group never gets more
than one unit of FIT or CAL weight, and cannot cross FIT/CAL partitions.
Existing ExperienceCore is sole authority. This is inferred M, not evidence.
"""
from hashlib import sha256
import numpy as np
from ..global_merge.experience_core import ExperienceCore
from ..hkb.body import _receipt
from ..hkb.contract import encode,require,name
from .derived_experience_field import signed,design,WIDTH
from .prepared_experience_chart import frozen

class GroupedDerivedField:
    def __init__(self,core,receipts,*,expected_generation,scope,context,predicate):
        require(type(core)is ExperienceCore and type(expected_generation)is str and core.digest()==expected_generation,'current authority')
        name(scope);name(context);name(predicate);require(type(receipts)is tuple and 6<=len(receipts)<=8192,'bounded explicit receipts')
        require(all(type(r)is tuple and len(r)==5 and type(r[1])is int and all(type(r[k])is str for k in (0,2,3,4)) for r in receipts),'typed receipt')
        snapshot=core.snapshot();_,body=core.views();rows={'fit':[],'validate':[]};partitions={};seen=set();events=set()
        for r in sorted(receipts):
            active=body._active.get(r[0]);require(active is not None and _receipt(active[0])==r and body._atlas.current(body._owner,active[0]),'stale witness')
            _,o=active;require(r[0] not in seen and (o.group,o.event) not in events,'duplicate observation vote')
            require(o.scope==scope and o.context==context and o.predicate==predicate and o.present and o.partition in rows,'wrong observation scope')
            require(partitions.get(o.group,o.partition)==o.partition,'source group crossed FIT/CAL')
            partitions[o.group]=o.partition;seen.add(r[0]);events.add((o.group,o.event));rows[o.partition].append((signed(o.before),signed(o.after),o.group))
        def matrix(part):
            x,y,g=zip(*rows[part]);x=np.stack(x);y=np.stack(y);_,rev,count=np.unique(g,return_inverse=True,return_counts=True);w=1./count[rev];return x,y,w,len(count)
        require(len(rows['fit'])>=4 and len(rows['validate'])>=2,'insufficient source records')
        X,Y,w,nf=matrix('fit');C,T,v,nc=matrix('validate');require(nf>=4 and nc>=2,'insufficient independent source groups')
        A=design(X);B=design(C);R=Y-X;weighted=R*np.sqrt(w[:,None]);_,_,V=np.linalg.svd(weighted,full_matrices=False);G=A.T@(A*w[:,None]);H=A.T@(R*w[:,None]);options=[]
        for lam in (.1,1.,10.,100.):
            W=np.linalg.solve(G+lam*np.eye(A.shape[1]),H)
            for k in (0,4,8,14,WIDTH):
                k=min(k,len(V));Z=V[:k].T;u=(W@Z)@Z.T;loss=float(np.average(np.mean((np.clip(C+B@u,-1,1)-T)**2,axis=1),weights=v));options.append((loss,k,lam,u))
        loss,k,lam,W=min(options,key=lambda o:(o[0],o[1],o[2]));require(core.snapshot() is snapshot and core.digest()==expected_generation,'publication during derivation')
        self._core=core;self._snapshot=snapshot;self._generation=expected_generation;self._W=frozen(W);self.rank=k;self.ridge=lam;self.cal_loss=loss;self.fit_groups=nf;self.cal_groups=nc;self.fit_rows=len(X);self.cal_rows=len(C)
        self.model_pin=sha256(encode(['group-balanced-signed47-v1',scope,context,predicate,sorted(receipts),k,lam])+np.asarray(W,dtype='<f8').tobytes()).hexdigest()
    def predict(self,core,x,*,expected_generation):
        require(core is self._core and core.snapshot() is self._snapshot and expected_generation==self._generation,'stale or foreign group field')
        A=design(x);y=np.clip(np.asarray(x,dtype=np.float64)+A@self._W,-1,1);require(core.snapshot() is self._snapshot,'publication during read');return y
