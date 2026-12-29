"""Source-qualified rival emphasis only at authorized local teacher error."""
import math,torch
from credit import NativeCredit,req
from contrast import ContrastCredit,PeerBank
def emphasize(e,current,other,beta=.5):
    req(e.ndim==1 and e.dtype==torch.float32 and bool(torch.isfinite(e).all())and type(current)is int and 0<=current<len(e)and int(e.argmax())==current and torch.count_nonzero(e>0).item()==1 and type(beta)is float and 0<beta<=.5,"actual teacher error")
    r=dict(applied=False,norm_ratio=1.,angle=0.,rival_negative_before=None,rival_negative_after=None)
    if other is None:return e,r
    req(type(other)is int and 0<=other<len(e)and other!=current,"current other-context actual teacher class")
    n=e.norm();req(float(n)>0,"nonzero authorized error")
    z=e.clone();step=float(n)*beta/math.sqrt(2.)
    z[current]+=step;z[other]-=step;z=z*(n/z.norm())
    req(torch.count_nonzero(z>0).item()==1 and int(z.argmax())==current and abs(float(z.norm()-n))<=2e-6*max(1.,float(n)),"same norm, same single actual positive teacher")
    cos=float((e/n)@(z/z.norm()));r.update(applied=True,norm_ratio=float(z.norm()/n),angle=math.acos(max(-1.,min(1.,cos))),rival_negative_before=float(e[other]),rival_negative_after=float(z[other]))
    return z,r
class RivalMixin:
    def call(self,W,x,e,gain,**kw):
        c=self.scope.current if self.scope is not None else None
        req(c is not None and W is self.loop.w_projector,"actual bound local teacher")
        ev=self.query.event;ss=self.query.source_scope
        req(ev is not None and self.writer.current_event is ev and ss is not None and len(ss._selected)==1,"actual current source")
        obj,p,_=ss._selected[0]
        req(ss.resolve_selected(self.core,obj)is p and ss.validate_current(self.core,p),"actual selected source proof")
        key=(*p.cue.key,p.context.identity,p.operation,c["position"])
        others={a.target for a in self.bank.active.values()if a.key[:4]==key[:4] and a.key[4]!=key[4] and a.key[5:]==key[5:]and a.target!=c["target"]and self.current(a)}if c["position"]==0 and c["target"]!=50256 else set()
        other=self.loop.token_to_col[next(iter(others))]if len(others)==1 else None
        native=self.original;rec=[]
        def local(W0,y,error,g,**kwargs):
            req(W0 is W and error is e and g==gain,"exact actual authorized native write")
            z,q=emphasize(error,self.loop.token_to_col[c["target"]],other)
            ret=native(W0,y,z,g,**kwargs)
            rec.append(q);return ret
        self.original=local
        try:ret=super().call(W,x,e,gain,**kw)
        finally:self.original=native
        req(len(rec)==1,"one actual rival-under-teacher native write")
        self.records[-1]["rival"]=rec[0]
        return ret
class RivalOnly(RivalMixin,NativeCredit):
    def __init__(self,core,writer,query,mode):
        req(mode=="stock","ordinary stock aside from actual rival error")
        super().__init__(core,writer,query,mode);self.bank=PeerBank()
class RivalContrast(RivalMixin,ContrastCredit):arm="true"
