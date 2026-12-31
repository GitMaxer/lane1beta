"""Actual source-manifold damped credit preconditioner; train only."""
import math,torch
import credit
from credit import NativeCredit,req
from contrast import PeerBank

def precondition(x,reads,mode,lam=.02,cap=.65):
    req(mode in ("true","sham")and type(lam)is float and lam>0 and type(cap)is float and 0<cap<=.65 and x.ndim==1 and bool(torch.isfinite(x).all())and float(x.norm())>0,"bounded native preconditioner")
    r=dict(n=len(reads),applied=False,angle=0.,rank=0,dominant_energy=None)
    if not reads:return x,r
    n=x.norm();u=x/n;ud=u.double()
    a=torch.stack(reads).double()/math.sqrt(len(reads))
    req(a.shape[1]==len(x)and bool(torch.isfinite(a).all()),"actual train-only unit read basis")
    _,s,V=torch.linalg.svd(a,full_matrices=False)
    coef=s.square()/(s.square()+lam)
    z=ud-V.T@(coef*(V@ud));r.update(rank=int((s>1e-5).sum()),dominant_energy=float(s[0].square()))
    if float(z.norm())<=1e-8:return x,r
    w=(z/z.norm()).to(u);co=float((w@u).clamp(-1,1));t=w-(w@u)*u
    if co>=1.-1e-7 or float(t.norm())<=1e-6:return x,r
    t=t/t.norm();theta=min(cap,math.acos(co))
    sh=None
    for j in torch.argsort(u.abs(),stable=True).tolist():
        a0=torch.zeros_like(u);a0[j]=1
        a0=a0-(a0@u)*u;a0=a0-(a0@t)*t
        if float(a0.norm())>1e-6:
            sh=a0/a0.norm();break
    if sh is None:return x,r
    d=t if mode=="true"else sh
    y=torch.nn.functional.normalize(math.cos(theta)*u+math.sin(theta)*d,dim=0)*n
    req(abs(float(y.norm()-n))<=2e-6*max(1.,float(n))and abs(float((y/y.norm())@u)-math.cos(theta))<2e-6,"equal actual preconditioned norm/angle")
    r.update(applied=True,angle=theta,raw_precondition_angle=math.acos(co),latent_norm=float(z.norm()))
    return y,r

class PreconditionCredit(NativeCredit):
    arm="true"
    def __init__(self,core,writer,query,mode):
        req(mode=="stock","ordinary stock aside from exact preconditioner")
        super().__init__(core,writer,query,mode);self.bank=PeerBank()
    def call(self,W,x,e,gain,**kw):
        c=self.scope.current if self.scope is not None else None
        req(c is not None and W is self.loop.w_projector,"actual bound local native teacher")
        # A is purely current source-observed geometry, not label/target filtered.
        refs=[a.read for a in self.bank.active.values()if self.current(a)]if c["position"]==0 and c["target"]!=50256 else []
        original=credit.direction
        def local_direction(x,anchors,mode):
            y,r=original(x,anchors,mode);req(not anchors and torch.equal(y,x),"unchanged ordinary native reference")
            z,q=precondition(x,refs,self.arm)
            r.update(norm_ratio=float(z.norm()/x.norm()),leverage=float(x@z)/float(x@x),manifold=q)
            return z,r
        credit.direction=local_direction
        try:return super().call(W,x,e,gain,**kw)
        finally:credit.direction=original
class ShamPrecondition(PreconditionCredit):arm="sham"
