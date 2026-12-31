"""Cache-neutral explicit named route; normal native encoding on admitted tick."""
from ..y375.session import Routed
from .tokenizer import encode
class PureRouted(Routed):
    def read(self,core,text,ticks=4):
        ids=list(map(int,encode(text)));route=self._resolver.route(ids)
        if route is None:return None
        k,p,ps=route
        r=self._session.present(core,k,text,p,ps,expected_root=self._session.root,acquire=False,ticks=ticks)
        if r['ids']!=ids:raise ValueError('native token sequence changed')
        return r
