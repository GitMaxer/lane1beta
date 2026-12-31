"""Actual source-qualified peer contrast in final native local update only."""
import math,torch
import credit
from credit import NativeCredit,Bank,req

class PeerBank(Bank):
    def propose(self,key,source,target,read,qualified):
        if key[-1]!=0 or target==50256:return "not_onset"
        # Current actual scored source, geometry observation only.
        r=super().propose(key,source,target,read,True)
        return "observed_"+r
    def select(self,target,current):
        # Not a protection bank; never re-use train-read anchors at inference.
        return []
    def peers(self,key,target,current):
        return [v.read for v in self.active.values()
                if v.key[:4]==key[:4] and v.key[4]!=key[4] and v.key[5:]==key[5:]and v.target!=target and current(v)]

def contrast(x,peers,arm,theta=.65):
    req(arm in ("true","sham")and type(theta)is float and 0<theta<=.65 and x.ndim==1 and bool(torch.isfinite(x).all())and float(x.norm())>0,"bounded native contrast")
    norm=x.norm();u=x/norm;report=dict(peer_count=len(peers),applied=False,angle=0.,peer_dot_before=None,peer_dot_after=None)
    if not peers:return x,report
    m=torch.stack(peers).mean(0);req(m.shape==x.shape and bool(torch.isfinite(m).all()),"actual peer geometry")
    if float(m.norm())<=1e-6:return x,report
    m=m/m.norm();t=m-(u@m)*u
    if float(t.norm())<=1e-6:return x,report
    away=-t/t.norm()
    # Deterministic context-independent direction; equal angle/norm and
    # matched real/sham support. No outcome- or target-selected direction.
    z=None
    for j in torch.argsort(u.abs(),stable=True).tolist():
        a=torch.zeros_like(u);a[j]=1
        a=a-(a@u)*u;a=a-(a@away)*away
        if float(a.norm())>1e-6:
            z=a/a.norm();break
    if z is None:return x,report
    direction=away if arm=="true"else z
    y=torch.nn.functional.normalize(math.cos(theta)*u+math.sin(theta)*direction,dim=0)*norm
    req(abs(float(y.norm()-norm))<=2e-6*max(1.,float(norm))and abs(float((y@y).sqrt()-norm))<=2e-6*max(1.,float(norm)) and abs(float((y/y.norm())@u)-math.cos(theta))<2e-6,"equal actual update angle/norm")
    report.update(applied=True,angle=theta,peer_dot_before=float(u@m),peer_dot_after=float((y/y.norm())@m))
    return y,report

class ContrastCredit(NativeCredit):
    arm="true"
    def __init__(self,core,writer,query,mode):
        req(mode=="stock","ordinary stock except exact local contrast")
        super().__init__(core,writer,query,mode);self.bank=PeerBank()
    def call(self,W,x,e,gain,**kw):
        c=self.scope.current if self.scope is not None else None
        req(c is not None and W is self.loop.w_projector,"actual native teacher local contrast")
        event=self.query.event;ss=self.query.source_scope
        req(event is not None and self.writer.current_event is event and ss is not None and len(ss._selected)==1,"actual current source")
        obj,p,_=ss._selected[0]
        req(ss.resolve_selected(self.core,obj)is p and ss.validate_current(self.core,p),"actual selected source proof")
        key=(*p.cue.key,p.context.identity,p.operation,c["position"])
        peers=self.bank.peers(key,c["target"],self.current)if c["position"]==0 and c["target"]!=50256 else []
        original=credit.direction
        def local_direction(x,anchors,mode):
            y,r=original(x,anchors,mode)
            req(not anchors and torch.equal(y,x),"ordinary native W feature")
            z,q=contrast(x,peers,self.arm)
            r.update(norm_ratio=float(z.norm()/x.norm()),leverage=float(x@z)/float(x@x),peer=q)
            return z,r
        credit.direction=local_direction
        try:return super().call(W,x,e,gain,**kw)
        finally:credit.direction=original
class ShamCredit(ContrastCredit):arm="sham"
