"""Past-only class-aware ONSET W credit: remove foreign-common direction
orthogonal to own-class historical read prototype. Protect own direction and
exact norm, leave STOP unchanged. Targets are ordinary teacher credit only,
never used at inference. Matched-angle, same-prototype sham.
"""
import contextlib,json,weakref
from functools import wraps
import numpy as np
import torch
import ziwago.cortex.spiking_language as sl
from ..blue_wave18_ca3_source_gate.gate import require

def unit(v):
    n=float(np.linalg.norm(v));return np.asarray(v,float)/n if n>1e-12 else None

def transform(read,own,foreign,*,fraction=.75,rng=None):
    v=np.asarray(read,float);n=float(np.linalg.norm(v));u=unit(v);a=unit(own);b=unit(foreign)
    if any(x is None for x in (u,a,b)):return v,0.,'no_direction'
    # Foreign component that is not supported by the same-class prototype.
    d=unit(b-a*float(a@b))
    if d is None:return v,0.,'no_foreign_residual'
    influence=float(u@d)
    if influence<=1e-4 or float(u@a)<=0:return v,0.,'no_positive_confound'
    z=unit(u-fraction*influence*d)
    if z is None or float(z@a)+1e-12<float(u@a):return v,0.,'own_class_guard'
    cos=float(np.clip(u@z,-1,1));angle=float(np.arccos(cos))
    if rng is not None and angle>1e-10:
        # Keep exact alignment to both actual current read and same-class
        # prototype. Draw an equal-angle unstructured tangent in complement.
        P=np.stack((u,a),axis=1);Q=np.linalg.svd(P,full_matrices=False)[0][:,:np.linalg.matrix_rank(P,tol=1e-10)]
        target=Q@(Q.T@z);noise=rng.normal(size=len(u));w=unit(noise-Q@(Q.T@noise));remain=max(0.,1-float(target@target))
        if w is None or remain<=1e-12:return z*n,angle,'identity_sham_due_rank'
        z=target+np.sqrt(remain)*w
        require(abs(float(u@z)-cos)<1e-8 and abs(float(a@z)-float(a@target))<1e-8,'matched angle and own prototype')
    return z*n,angle,'discriminative'

@contextlib.contextmanager
def scoped(mode,seed,path,*,fraction=.75):
    require(mode in ('discriminative','angle_sham')and 0<fraction<1,'fixed candidate')
    learn0=sl.SpikingLanguageLoop.learn;update0=sl._update_projector;history=weakref.WeakKeyDictionary();stack=[];rng=np.random.default_rng(seed+875)
    with path.open('w')as stream:
        @wraps(learn0)
        def learn(self,out,target_token,token_ids=None,task_modulation=1.,modulators=None):
            stack.append((self,bool(getattr(out,'language_onset',False)),int(target_token)))
            try:return learn0(self,out,target_token,token_ids,task_modulation,modulators)
            finally:stack.pop()
        @wraps(update0)
        def update(weights,features,error,gain,**kw):
            if not stack:return update0(weights,features,error,gain,**kw)
            self,phase,target=stack[-1]
            if weights is not self.w_projector:return update0(weights,features,error,gain,**kw)
            hist=history.setdefault(self,{});v=features.detach().float().cpu().contiguous().numpy().astype(float);norm=float(np.linalg.norm(v));new=features;angle=0.;status='stop_or_warmup'
            other=[a/n for k,(a,n)in hist.items()if k!=target and n>=3];own=hist.get(target)
            if phase and own is not None and own[1]>=3 and len(other)>=2 and norm>1e-12 and kw.get('optimizer','sgd')=='sgd' and kw.get('weight_decay',0.)==0.:
                x,angle,status=transform(v,own[0]/own[1],np.mean(other,axis=0),fraction=fraction,rng=rng if mode=='angle_sham'else None)
                new=torch.as_tensor(x,dtype=features.dtype,device=features.device);require(abs(float(new.norm())-float(features.norm()))<1e-5,'actual rank-one feature norm match')
            out=update0(weights,new,error,gain,**kw)
            if phase and norm>1e-12:
                a,n=hist.get(target,(np.zeros(len(v)),0));hist[target]=(a+v/norm,n+1)
            stream.write(json.dumps(dict(status=status,phase=phase,teacher=target,angle=angle,class_count=len(other),previous_own=0 if own is None else own[1],stock_norm=float(features.norm()),new_norm=float(new.norm()),expected_stock_rank1=float(features.norm()*error.norm())*float(gain),candidate_raw=float(out[0]),applied=float(out[1])),allow_nan=False,separators=(',',':'))+'\n');stream.flush();return out
        sl.SpikingLanguageLoop.learn=learn;sl._update_projector=update
        try:yield
        finally:sl.SpikingLanguageLoop.learn=learn0;sl._update_projector=update0
