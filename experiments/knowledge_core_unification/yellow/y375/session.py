"""Experimental literal source-route adapter; public read accepts text only."""
from ..y374.resolver import Resolver
class Routed:
    def __init__(self,session,training):
        self._session=session;self._resolver=Resolver(session._memory,training)
    def read(self,core,text,ticks=4):
        ids=list(map(int,core.encode_text(text)));route=self._resolver.route(ids)
        if route is None:return None
        k,p,ps=route
        r=self._session.present(core,k,text,p,ps,expected_root=self._session.root,acquire=False,ticks=ticks)
        if r['ids']!=ids:raise ValueError('native token sequence changed')
        return r
    def refresh(self,memory):
        base=self._session.refresh(memory);removed=self._resolver.refresh(memory);return dict(base=base,removed=removed)
