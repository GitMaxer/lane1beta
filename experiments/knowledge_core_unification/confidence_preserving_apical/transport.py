"""Detached source-preserving score-context geometry, no Flat hook.

Stock normalizes any nonflat score context to unit direction and replaces
an existing apical cue. Here normalized entropy *only* budgets a bounded
rotation of the actual source cue. Entropy is not probability of truth or
permission. No target IDs enter the policy. Matched-angle sham/opposite
are explicit controls; no native output/physiology is simulated.
"""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Result:
    vector:np.ndarray
    status:str
    confidence:float
    nominal_angle:float
    actual_angle:float
    @property
    def execution_permitted(self):return False

def confidence(scores):
    a=np.asarray(scores)
    if a.ndim!=1 or a.dtype.kind not in 'iuf' or not np.isfinite(a).all() or len(a)<2 or np.all(a==a[0]):return 0.
    v=a.astype(np.float64);v-=v.max();p=np.exp(v);p/=p.sum();h=-float(np.sum(p[p>0]*np.log(p[p>0])));return float(np.clip(1-h/np.log(len(p)),0.,1.))

def _frozen(x):return np.frombuffer(np.ascontiguousarray(x).tobytes(),dtype=x.dtype).reshape(x.shape)
def _angle(a,b):
    if not(np.linalg.norm(a)>0 and np.linalg.norm(b)>0):return 0.
    return float(np.arctan2(np.linalg.norm(b-(b@a)*a),np.clip(b@a,-1,1)))

def transport(cue,replay,scores,*,mode='source_residual',cap=.35):
    a,b=np.asarray(cue),np.asarray(replay)
    if a.shape!=(64,)or b.shape!=(64,)or a.dtype not in (np.dtype('float32'),np.dtype('float64')) or b.dtype.kind not in 'iuf' or not np.isfinite(a).all()or not np.isfinite(b).all():raise ValueError('exact finite 64D cue and score-context required')
    if mode not in ('source_residual','sham','opposite','amplitude_replacement','stock_replacement')or type(cap)not in (int,float)or not np.isfinite(cap)or not 0<cap<=.35:raise ValueError('bounded isolated comparison')
    c=confidence(scores);x=a.astype(np.float64);z=b.astype(np.float64);n=float(np.linalg.norm(x));m=float(np.linalg.norm(z))
    if c==0 or n==0 or m==0:return Result(_frozen(a),'exact_source_fallback',c,0.,0.)
    u=x/n;v=z/m;dot=float(np.clip(u@v,-1,1));t=v-dot*u;nt=float(np.linalg.norm(t));theta=float(np.arctan2(nt,dot));budget=min(float(cap),c*theta)
    if mode=='stock_replacement':w=n*v;nominal=theta
    elif mode=='amplitude_replacement':w=n*c*v;nominal=theta
    elif nt<=1e-12 or budget<=0:return Result(_frozen(a),'undefined_or_zero_tangent_fallback',c,0.,0.)
    else:
        t=t/nt;nominal=budget
        if mode=='opposite':t=-t
        elif mode=='sham':
            # Fixed deterministic orthogonal tangent, no source label or score
            # target input; choose first valid standard basis in stable order.
            for i in np.argsort(np.abs(u),kind='stable'):
                h=np.eye(64)[i];h=h-(h@u)*u-(h@t)*t;hn=float(np.linalg.norm(h))
                if hn>1e-10:t=h/hn;break
            else:return Result(_frozen(a),'sham_tangent_unavailable',c,0.,0.)
        w=n*(np.cos(budget)*u+np.sin(budget)*t)
    out=w.astype(a.dtype);vout=out.astype(np.float64);actual=_angle(u,vout/np.linalg.norm(vout)) if np.linalg.norm(vout)>0 else 0.
    return Result(_frozen(out),'geometry_candidate_only',c,nominal,actual)
