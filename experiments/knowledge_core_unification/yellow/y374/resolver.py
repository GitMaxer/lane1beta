"""Factorized observed left/right token boundary route."""
from ..y286.bridge import qualified
from ..y276.bank import canonical
from ..y373.resolver import Resolver as Joint,places,boundary
class Resolver(Joint):
    def route(self,ids,*,exclude=None):
        if not self._memory.current() or not self._memory.content_current() or self._seal!=self._pin():raise ValueError('stale or corrupt source routes')
        t=tuple(ids)
        if not t or any(type(i) is not int or i<0 for i in t):raise ValueError('native token ids')
        occupied=[]
        for s in self._signatures:
            if s.key==exclude:continue
            for i in places(t,s.span):occupied.append((s,i))
        if len(occupied)!=1:return None
        s,i=occupied[0];left,right=boundary(t,i,s.span)
        if left not in {a for a,_ in s.bounds} or right not in {b for _,b in s.bounds}:return None
        p,q=qualified(self._memory,s.key)
        if p!=s.proof or canonical(q)!=canonical(s.pins):return None
        return s.key,p,q
