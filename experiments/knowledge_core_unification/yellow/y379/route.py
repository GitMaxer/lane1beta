"""Conservative source/context family multiplicity guard."""
from ..y373.resolver import places
from ..y378.resolver import Route,SENTINEL
def common_prefix(rows):
    if not rows:return ()
    out=[]
    for a in zip(*rows):
        if len(set(a))!=1:break
        out.append(a[0])
    return tuple(out)
class StrictRoute(Route):
    def route(self,ids):
        t=tuple(ids);v=super().route(t)
        if v is None:return None
        spans=[(s.key,tuple(i for i in s.span if i!=SENTINEL)) for s in self._source._signatures]
        found=[(k,i) for k,span in spans if span for i in places(t,span)]
        if len(found)!=1 or found[0][0][5]!=v[0][5]:return None
        family=common_prefix([s for _,s in spans])
        if family and len(places(t,family))!=1:return None
        context_family=common_prefix([s.span for s in self._contexts])
        if context_family and len(places(t,context_family))!=1:return None
        return v
