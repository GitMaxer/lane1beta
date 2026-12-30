"""Actual teacher-only adaptive STOP projector dose, never inference."""
import contextlib,torch
import credit
from credit import NativeCredit,req
EOS=50256
class PrefixMaturation:
    def __init__(self,mode):
        req(mode in ("fixed","adaptive"),"fixed closure candidate")
        self.mode=mode;self.lesson=None;self.content=[]
    def inspect(self,lesson,pos,target,qualified):
        if self.lesson!=lesson:
            self.lesson=lesson;self.content=[]
        if target!=EOS:return 1.,None
        current=pos>0 and [v[0]for v in self.content]==list(range(pos)) and all(qualified(v[1],v[2])for v in self.content)
        return (.25 if self.mode=="fixed"or not current else 1.),bool(current)
    def observed(self,lesson,pos,target,read):
        req(self.lesson==lesson,"bound actual lesson")
        if target!=EOS:
            req(not self.content or self.content[-1][0]<pos,"actual ordered content")
            self.content.append((pos,target,read.detach().clone()))
        else:self.content=[]

class MatureCredit(NativeCredit):
    policy="adaptive"
    def __init__(self,core,writer,query,mode):
        req(mode=="stock","ordinary credit aside from actual closure dose")
        super().__init__(core,writer,query,mode);self.maturation=PrefixMaturation(self.policy)
    def call(self,W,x,e,gain,**kw):
        c=self.scope.current if self.scope is not None else None
        req(c is not None and W is self.loop.w_projector,"actual teacher closure dose")
        def qualified(token,read):
            col=self.loop.token_to_col[token];z=read@W;v=float(z[col]);r=z.clone();r[col]=-torch.inf
            return v>float(r.max())
        factor,complete=self.maturation.inspect(c["lesson_id"],c["position"],c["target"],qualified)
        old=credit.direction
        def dosed(x,anchors,mode):
            y,r=old(x,anchors,mode)
            req(torch.equal(y,x),"original stock feature")
            z=y if factor==1. else y*factor
            r.update(norm_ratio=float(z.norm()/x.norm()),leverage=float(x@z)/float(x@x),stop_dose=factor,prefix_joint_qualified=complete)
            return z,r
        credit.direction=dosed
        try:
            ret=super().call(W,x,e,gain,**kw)
        finally:credit.direction=old
        self.maturation.observed(c["lesson_id"],c["position"],c["target"],x)
        return ret
class FixedCredit(MatureCredit):policy="fixed"
