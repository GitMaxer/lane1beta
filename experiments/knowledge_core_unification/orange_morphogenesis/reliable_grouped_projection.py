"""M273: source-conditioned reliable subspace for grouped learned M.
CAL packet residual covariance reduction predicts useful directions. Choose
a bounded rank only if CAL projected-M error is within a predeclared loss
budget relative to full. Model, axes, policy bound to exact current owner.
Inferred geometry only; no factual or native admission.
"""
from hashlib import sha256
import numpy as np
from .grouped_derived_field import GroupedDerivedField
from .derived_experience_field import signed,design,WIDTH
from .prepared_experience_chart import frozen
from ..global_merge.experience_core import ExperienceCore
from ..hkb.body import _receipt
from ..hkb.contract import encode,require

class ReliableGroupedProjection:
    def __init__(self,core,model,*,expected_generation,loss_budget=.02,basis_mode="cal"):
        require(type(core)is ExperienceCore and type(model)is GroupedDerivedField and model._core is core and model._snapshot is core.snapshot() and model._generation==expected_generation and core.digest()==expected_generation,'current grouped model required')
        require(type(loss_budget) in (float,int) and not isinstance(loss_budget,bool) and np.isfinite(loss_budget) and 0<=loss_budget<=.1,'bounded explicit loss budget')
        require(basis_mode in ('cal','fit_crossfit'),'explicit basis derivation mode');snapshot=core.snapshot();_,body=core.views();q=[];y=[];groups=[];fq=[];fy=[];fg=[]
        for r in model._receipts:
            a=body._active.get(r[0]);require(a is not None and _receipt(a[0])==r and body._atlas.current(body._owner,a[0]),'stale witness')
            o=a[1];require((o.scope,o.context,o.predicate)==model._scope,'wrong source scope')
            if o.partition=='validate':q.append(signed(o.before));y.append(signed(o.after));groups.append(o.group)
            elif o.partition=='fit':fq.append(signed(o.before));fy.append(signed(o.after));fg.append(o.group)
        q=np.stack(q);y=np.stack(y);_,rev,count=np.unique(groups,return_inverse=True,return_counts=True);require(len(count)>=4,'independent CAL support');w=1./count[rev];w=w/w.sum();p=model.predict(core,q,expected_generation=expected_generation);r=y-q;e=y-p;d=p-q
        # Alternative uses only out-of-actor FIT physical predictions for
        # direction discovery, leaving CAL independent for rank admission.
        rr,ee,ww=r,e,w
        if basis_mode=='fit_crossfit':
            X=np.stack(fq);Y=np.stack(fy);fg=np.asarray(fg);A=design(X);R=Y-X;D=np.zeros_like(R)
            for g in np.unique(fg):
                fit=fg!=g;test=~fit;_,fr,fc=np.unique(fg[fit],return_inverse=True,return_counts=True);basew=1./fc[fr];alpha=model.weight_power
                wt=basew**(1.-alpha);wt*=len(fc)/wt.sum();a=A[fit];z=R[fit];_,_,v=np.linalg.svd(z*np.sqrt(wt[:,None]),full_matrices=False);u=v[:model.rank].T;W=np.linalg.solve(a.T@(a*wt[:,None])+model.ridge*np.eye(a.shape[1]),a.T@(z*wt[:,None]));W=(W@u)@u.T;D[test]=np.clip(X[test]+A[test]@W,-1,1)-X[test]
            _,fr,fc=np.unique(fg,return_inverse=True,return_counts=True);ww=1./fc[fr];ww=ww/ww.sum();rr=R;ee=R-D
        C=rr.T@(rr*ww[:,None])-ee.T@(ee*ww[:,None]);ev,V=np.linalg.eigh((C+C.T)/2);ev=ev[::-1];V=V[:,::-1];_,U=np.linalg.eigh(rr.T@(rr*ww[:,None]));U=U[:,::-1]
        # Deterministic canonical signs; projector itself invariant to sign.
        for M in (V,U):
            for k in range(WIDTH):
                if M[np.argmax(abs(M[:,k])),k]<0:M[:,k]*=-1
        def loss(z):return float(np.average(np.mean((z-y)**2,axis=1),weights=w))
        full=loss(p);ranks=(0,4,8,14,24,32,WIDTH);scores={}
        for k in ranks:
            a=V[:,:k];scores[k]=loss(np.clip(q+(d@a)@a.T,-1,1)) if k<WIDTH else full
        chosen=next(k for k in ranks if scores[k]<=full*(1+loss_budget)+1e-14)
        require(core.snapshot() is snapshot and core.digest()==expected_generation,'publication during projection derivation')
        self._core=core;self._model=model;self._snapshot=snapshot;self._generation=expected_generation;self.rank=chosen;self.cal_scores=scores;self.cal_full=full;self.positive_rank=int((ev>1e-12).sum());self.basis=frozen(V);self.pca=frozen(U);self.loss_budget=float(loss_budget);self.basis_mode=basis_mode
        self.policy_pin=sha256(encode(['source-reliable-grouped-v1' if basis_mode=='cal' else 'source-reliable-grouped-fit-crossfit-v1',model.model_pin,chosen,self.loss_budget])+np.asarray(V,dtype='<f8').tobytes()).hexdigest()
    def predict(self,core,x,*,expected_generation,rank=None):
        require(core is self._core and core.snapshot() is self._snapshot and expected_generation==self._generation,'stale projection lease');q=np.asarray(x,dtype=np.float64);design(q);p=self._model.predict(core,q,expected_generation=expected_generation);k=self.rank if rank is None else rank;require(type(k)is int and 0<=k<=WIDTH,'bounded diagnostic rank');d=p-q;u=self.basis[:,:k];y=p if k==WIDTH else np.clip(q+(d@u)@u.T,-1,1);require(core.snapshot() is self._snapshot,'publication during projection');return y
