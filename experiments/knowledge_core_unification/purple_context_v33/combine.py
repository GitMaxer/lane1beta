"""Combine independently measured joint anchor and closure dose policies."""
import credit
from credit import NativeCredit,req
from bundle import EpisodeCredit
from mature import PrefixMaturation
class MaturationMixin:
    def __init__(self,core,writer,query,mode):
        req(mode=="hard","exact bounded protected credit")
        super().__init__(core,writer,query,mode);self.maturation=PrefixMaturation("adaptive")
    def call(self,W,x,e,gain,**kw):
        c=self.scope.current if self.scope is not None else None
        req(c is not None and W is self.loop.w_projector,"actual joint teacher")
        def qualified(token,read):
            i=self.loop.token_to_col[token];z=read@W;v=float(z[i]);r=z.clone();r[i]=-float("inf")
            return v>float(r.max())
        factor,complete=self.maturation.inspect(c["lesson_id"],c["position"],c["target"],qualified)
        old=credit.direction
        def dosed(x,anchors,mode):
            y,r=old(x,anchors,mode);z=y if factor==1. else y*factor
            r.update(norm_ratio=float(z.norm()/x.norm()),leverage=float(x@z)/float(x@x),stop_dose=factor,prefix_joint_qualified=complete)
            return z,r
        credit.direction=dosed
        try:ret=super().call(W,x,e,gain,**kw)
        finally:credit.direction=old
        self.maturation.observed(c["lesson_id"],c["position"],c["target"],x)
        return ret
class JointMature(MaturationMixin,EpisodeCredit):pass
class HardMature(MaturationMixin,NativeCredit):pass
