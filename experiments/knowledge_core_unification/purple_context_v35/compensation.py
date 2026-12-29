"""Self-leverage restoration vs exact own-state norm dose."""
import math,torch
from credit import req
from precondition import precondition as native_precondition,PreconditionCredit
import precondition as mod
def compensate(x,y,q,mode):
    req(mode in ("true","dose")and x.shape==y.shape,"matched compensated direction")
    if not q["applied"]:return x,dict(q,compensation=1.,actual_update_angle=0.)
    angle=q["angle"];scale=min(1.5,1/math.cos(angle))
    z=y*scale if mode=="true"else x*scale
    req(float(z.norm()/x.norm())<=1.500003 and bool(torch.isfinite(z).all()),"bounded compensation")
    leverage=float(x@z)/float(x@x)
    if mode=="true":req(abs(leverage-1.)<3e-6,"restored actual self-leverage")
    return z,dict(q,compensation=scale,actual_update_angle=angle if mode=="true"else 0.,self_leverage=leverage)
class Compensated(PreconditionCredit):
    policy="true";arm="true"
    def call(self,W,x,e,gain,**kw):
        old=mod.precondition
        def fn(x,reads,mode,lam=.02,cap=.65):
            y,q=old(x,reads,"true",lam,cap)
            return compensate(x,y,q,self.policy)
        mod.precondition=fn
        try:return super().call(W,x,e,gain,**kw)
        finally:mod.precondition=old
class MatchedDose(Compensated):policy="dose"
