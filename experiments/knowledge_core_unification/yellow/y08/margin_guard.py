"""Bounded local margin projection, training only; no held examples or decoder fit."""
import math
import torch
from fresh_source_alias_capture import tensor
from projector_guard import sha
MODES=('stock','protect','dose')
FLOOR=.05
CAP=24

def req(v,m):
    if not v:raise RuntimeError(m)

def project(x,A,b):
    """Project onto A @ z >= b (b <= 0, so origin feasible).
    Return bounded FP32, radial fallback if finite iteration not converged.
    """
    req(x.ndim==1 and A.ndim==2 and A.shape[1]==x.numel() and b.shape==(A.shape[0],) and A.shape[0]<=CAP,'bounded constraints')
    req(all(bool(torch.isfinite(v).all())for v in (x,A,b)) and bool((b<=0).all()),'finite feasible origin')
    xx=x.double();A=A.double();b=b.double()
    n=A.norm(dim=1);keep=n>1e-14
    A=A[keep]/n[keep,None];b=b[keep]/n[keep]
    if not len(A) or bool((A@xx>=b).all()):return x,dict(active=0,sweeps=0,fallback=False,ratio=1.)
    z=xx.clone();p=torch.zeros_like(A);sweeps=0;fallback=False
    for i in range(64):
        old=z.clone()
        for j in range(len(A)):
            u=z+p[j];z=u+(b[j]-A[j]@u).clamp_min(0)*A[j];p[j]=u-z
        sweeps=i+1
        if float((z-old).norm())<1e-11 and float((b-A@z).clamp_min(0).max())<1e-10:break
    else:
        fallback=True
    # Prefer feasible bounded result; if finite projection not safe, radial
    # scaling of original native update is always feasible (zero is feasible).
    if fallback or float(z.norm())>float(xx.norm())+1e-9 or float((b-A@z).max())>1e-9:
        dot=A@xx;viol=dot<b
        ratio=min(1.,float((b[viol]/dot[viol]).min())) if bool(viol.any()) else 1.
        z=xx*max(0.,ratio);fallback=True
    if float(z.norm())>float(xx.norm()):z=z*(xx.norm()/z.norm())
    zr=z.to(x)
    req(float(zr.double().norm())<=float(xx.norm())+1e-6 and float((b-A@zr.double()).max())<=2e-6,'represented projection feasibility')
    return zr,dict(active=int((A@xx<b).sum()),sweeps=sweeps,fallback=fallback,ratio=float(zr.double().norm()/xx.norm()))

class Guard:
    def __init__(self,mode,emit):
        req(mode in MODES,'mode')
        self.mode=mode;self.emit=emit;self.scope=None;self.loop=None;self.original=None;self.bank={}
    def attach(self,scope,loop,original):
        req(self.scope is None,'nested')
        self.scope=scope;self.loop=loop;self.original=original
    def detach(self):
        self.scope=self.loop=self.original=None
    def __call__(self,W,x,e,gain,**kw):
        c=self.scope.current if self.scope else None;loop=self.loop
        req(c is not None and self.scope.active and W is loop.w_projector and kw.get('optimizer')=='sgd' and kw.get('weight_decay')==0.,'actual stock SGD only')
        req(math.isfinite(gain) and gain>0 and x.ndim==1 and x.dtype==torch.float32 and bool(torch.isfinite(x).all()) and float(x.norm())>1e-8 and bool(torch.isfinite(e).all()),'actual scored rank-one')
        role=c['role'];target=c['target'];req(role in ('ONSET','STOP') and (role=='STOP')==(target==50256),'native position')
        col=loop.token_to_col[target];eos=loop.token_to_col[50256];req(float(e[col])>0 and int((e>0).sum())==1,'actual CE teacher')
        source=c['lesson_id'].split('-',2)[2];prev=list(self.bank.items())
        z=x;records=[];mathrow=dict(active=0,sweeps=0,fallback=False,ratio=1.)
        if role=='STOP' and prev:
            X=torch.stack([r[0]for k,r in prev]).double();cols=[loop.token_to_col[r[1]]for k,r in prev]
            def margins():return (X*(W[:,cols].double()-W[:,eos:eos+1].double()).T).sum(1)
            before=margins();floor=before.clamp(min=0.,max=FLOOR);eligible=before>0.
            coeff=gain*(e[cols].double()-e[eos].double())
            A=coeff[:,None]*X
            candidate,mathrow=project(x,A[eligible],(floor-before)[eligible])
            if self.mode=='protect':z=candidate
            elif self.mode=='dose':z=x*(float(candidate.double().norm())/float(x.double().norm()))
            predicted=before+A@z.double()
            native=before+A@x.double()
            out=self.original(W,z,e,gain,**kw);after=margins()
            if self.mode=='protect' and bool(eligible.any()):
                req(float((floor[eligible]-after[eligible]).max())<=3e-5,'rounded positive margin floor violated')
            req(float((after-predicted).abs().max())<=3e-5*max(1.,float(after.abs().max())),'rounded credit arithmetic discrepancy')
            records=[dict(source=k,target=r[1],feature_sha=sha(r[0]),eligible=bool(eligible[i]),before=float(before[i]),floor=float(floor[i]),native=float(native[i]),predicted=float(predicted[i]),after=float(after[i]))for i,(k,r)in enumerate(prev)]
        else:
            out=self.original(W,z,e,gain,**kw)
        self.emit(dict(stage='margin_guard',mode=self.mode,role=role,lesson_id=c['lesson_id'],target=target,ticks=list(c['ticks']),teacher_w_before=c['w_before'],feature=tensor(x),projected=tensor(z),native_error_sha=sha(e),gain=float(gain),records=records,math=mathrow,native_update_norm=out[0],native_applied_norm=out[1],execution_permitted=False))
        if role=='ONSET':
            self.bank[source]=(x.detach().clone(),target);req(len(self.bank)<=CAP,'bounded actual prior source bank')
        return out
