"""M286 grouped source-derived nonlinear hypervector temporal geometry.
Fixed bipolar 47->d projection + tanh, physical residual learned from
current HKB packets. Raw/hypervector/hybrid under equal actor weight and
independent CAL. This is a nonlinear random-feature experiment, not a
claim of symbolic binding, factual authority, or native HDC superiority.
"""
from hashlib import sha256
import numpy as np
from .derived_experience_field import signed,design,WIDTH
from .prepared_experience_chart import frozen
from ..global_merge.experience_core import ExperienceCore
from ..hkb.body import _receipt
from ..hkb.contract import encode,require

class HDCGroupedTemporalField:
    def __init__(self,core,receipts,*,expected_generation,scope,context,predicate,seed,kind='raw',width=128):
        require(type(core)is ExperienceCore and core.digest()==expected_generation and type(seed)is int and kind in ('raw','hdc','hybrid') and width in (128,256,512),'bounded source hypervector model')
        require(type(receipts)is tuple and 6<=len(receipts)<=8192 and all(type(r)is tuple and len(r)==5 and type(r[1])is int and all(type(r[k])is str for k in (0,2,3,4)) for r in receipts),'typed source receipts')
        snapshot=core.snapshot();_,body=core.views();rows={'fit':[],'validate':[]};partitions={};seen=set();events=set()
        for r in sorted(receipts):
            a=body._active.get(r[0]);require(a is not None and _receipt(a[0])==r and body._atlas.current(body._owner,a[0]),'stale witness');o=a[1]
            require(r[0] not in seen and (o.group,o.event) not in events and o.scope==scope and o.context==context and o.predicate==predicate and o.present and o.partition in rows,'invalid unique qualified observation')
            require(partitions.get(o.group,o.partition)==o.partition,'source group crossed FIT/CAL');partitions[o.group]=o.partition;seen.add(r[0]);events.add((o.group,o.event));rows[o.partition].append((signed(o.before),signed(o.after),o.group))
        def matrix(part):
            require(len(rows[part])>0,'missing partition');x,y,g=zip(*rows[part]);_,rev,cnt=np.unique(g,return_inverse=True,return_counts=True);return np.stack(x),np.stack(y),1./cnt[rev],len(cnt)
        X,Y,w,nf=matrix('fit');C,T,v,nc=matrix('validate');require(nf>=4 and nc>=2,'independent group support')
        self.kind=kind;self.width=width;self._R=frozen(np.random.default_rng(seed).choice((-1.,1.),size=(WIDTH,width))/np.sqrt(WIDTH))
        A=self.features(X);B=self.features(C);sw=np.sqrt(w);Aw=A*sw[:,None];R=(Y-X)*sw[:,None];opts=[]
        # Equal total group weight. Use smaller primal/dual ridge system.
        for lam in (.03,.1,.3,1.,3.,10.,30.):
            if Aw.shape[1]<=len(Aw):W=np.linalg.solve(Aw.T@Aw+lam*np.eye(Aw.shape[1]),Aw.T@R)
            else:W=Aw.T@np.linalg.solve(Aw@Aw.T+lam*np.eye(len(Aw)),R)
            loss=float(np.average(np.mean((np.clip(C+B@W,-1,1)-T)**2,axis=1),weights=v));opts.append((loss,lam,W))
        loss,lam,W=min(opts,key=lambda x:(x[0],x[1]));require(core.snapshot() is snapshot and core.digest()==expected_generation,'publication during fit')
        self._core=core;self._snapshot=snapshot;self._generation=expected_generation;self._W=frozen(W);self.fit_groups=nf;self.cal_groups=nc;self.fit_rows=len(X);self.cal_rows=len(C);self.cal_loss=loss;self.ridge=lam
        self.model_pin=sha256(encode(['source-hdc-residual-v1',scope,context,predicate,kind,width,seed,lam,sorted(receipts)])+np.asarray(W,dtype='<f8').tobytes()).hexdigest()
    def features(self,x):
        q=np.asarray(x,dtype=np.float64);design(q)
        if self.kind=='raw':z=q
        else:
            h=np.tanh(q@self._R)*np.sqrt(WIDTH/self.width);z=h if self.kind=='hdc' else np.concatenate((q,h),axis=-1)/np.sqrt(2.)
        return np.concatenate((np.ones(z.shape[:-1]+(1,)),z),axis=-1)
    def predict(self,core,x,*,expected_generation):
        require(core is self._core and core.snapshot() is self._snapshot and expected_generation==self._generation,'stale source hypervector model');q=np.asarray(x,dtype=np.float64);p=np.clip(q+self.features(q)@self._W,-1,1);require(core.snapshot() is self._snapshot,'publication during read');return p
