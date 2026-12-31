"""M258: source-only, actor-out local gain for inferred physical M.
The base model and local calibration depend on the exact same current source
receipts. FIT estimates gain from independent leave-one-actor predictions;
CAL chooses only from fixed kNN and global options. No HELD teacher input.
"""
import numpy as np
from .derived_experience_field import DerivedExperienceField,signed,design
from .prepared_experience_chart import frozen
from ..hkb.contract import require

class LocalDerivedRisk:
    def __init__(self,core,receipts,*,expected_generation,scope,context,predicate):
        self.base=DerivedExperienceField(core,receipts,expected_generation=expected_generation,scope=scope,context=context,predicate=predicate)
        snapshot=core.snapshot();_,body=core.views();rows={'fit':[],'validate':[]}
        # Base constructor already validated exactly these typed receipts and
        # disjoint source actors. Snapshot equality below prevents mixing views.
        for r in self.base._receipts:
            o=body._active[r[0]][1];rows[o.partition].append((signed(o.before),signed(o.after)))
        X,Y=(np.stack(v) for v in zip(*rows['fit']));C,T=(np.stack(v) for v in zip(*rows['validate']));A=design(X);R=Y-X;D=[]
        for i in range(len(X)):
            keep=np.arange(len(X))!=i;a=A[keep];r=R[keep];W=np.linalg.solve(a.T@a+self.base.ridge*np.eye(a.shape[1]),a.T@r)
            if self.base.rank<len(r):
                _,_,V=np.linalg.svd(r,full_matrices=False);Z=V[:self.base.rank].T;W=(W@Z)@Z.T
            D.append(np.clip(X[i]+A[i]@W,-1,1)-X[i])
        D=np.stack(D);self._scale=frozen(np.maximum(np.std(X,axis=0),.05));self._X=frozen(X/self._scale);self._h=frozen(np.sum(R*D,axis=1));self._c=frozen(np.sum(D*D,axis=1));self._sh=frozen(np.sum(np.roll(R,1,axis=0)*D,axis=1));self._snapshot=snapshot;self._core=core;self._generation=expected_generation
        require(core.snapshot() is snapshot and core.digest()==expected_generation,'publication during risk derivation')
        P=self.base.predict(core,C,expected_generation=expected_generation);delta=P-C
        def select(h):
            options=[]
            for k in (0,-1,3,5,8,12):
                a=self._gain(C,k,h);p=self.base.predict_calibrated(core,C,expected_generation=expected_generation) if k==-1 else np.clip(C+a[:,None]*delta,-1,1);options.append((float(np.mean((p-T)**2)),k))
            # k=0 full baseline; k=-1 scalar gain from CAL. Prefer simple
            # full baseline on ties; no HELD-based selection.
            return min(options,key=lambda o:(o[0],(0 if o[1]==0 else 1),o[1]))
        self.cal_loss,self.k=select(self._h);self.sham_loss,self.sham_k=select(self._sh)
    def _gain(self,x,k,h):
        if k==0:return np.ones(len(x))
        if k==-1:return np.full(len(x),self.base.calibrated_gain)
        q=x/self._scale;dist=np.sum((q[:,None,:]-self._X[None,:,:])**2,axis=2);idx=np.argsort(dist,axis=1,kind='stable')[:,:k]
        # An actor vote does not become stronger with repeated clips. Equal
        # local source weights; only nearest prior geometry determines k.
        return np.clip(np.sum(h[idx],axis=1)/np.maximum(np.sum(self._c[idx],axis=1),1e-12),0,1)
    def predict(self,core,x,*,expected_generation,sham=False):
        require(core is self._core and core.snapshot() is self._snapshot and expected_generation==self._generation,'stale or foreign risk field')
        x=np.asarray(x,dtype=np.float64);require(x.ndim==2,'batched query only');p=self.base.predict(core,x,expected_generation=expected_generation)
        k=self.sham_k if sham else self.k;alpha=self._gain(x,k,self._sh if sham else self._h);out=self.base.predict_calibrated(core,x,expected_generation=expected_generation) if k==-1 else np.clip(x+alpha[:,None]*(p-x),-1,1);require(core.snapshot() is self._snapshot,'publication during risk prediction');return out,alpha
