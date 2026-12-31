"""One-sided geometry evidence can also certify exact refusal."""
import numpy as np
from ..purple_vsa2_certified_tri_exit_p231.search import Search as Parent
class Search(Parent):
    def solve_certified(self,q):
        gg=self.D//2;hh=self.D//4;qa=self._query(q);a,geo,b=self.scan(q,0,qa)
        # Both path gates require shared geometry >= .5 gg, independently of rails.
        if geo[1]<.5*gg:return None,'geometry_refusal'
        if a is not None:
            other=geo[2] if geo[0]==a else geo[1];upper=other+int(np.abs(q[-hh:]).sum());current=int(b[:gg]@q[:gg])+int(b[-hh:]@q[-hh:]);width=gg+hh
            if upper<.5*width or upper-current<.15*width:return a,'positive_certificate'
        if geo[1]+int(np.abs(q[-hh:]).sum())<.5*(gg+hh):return a,'exact_score_refusal'
        c,_,_=self.scan(q,1,qa)
        return (None if a is not None and c is not None and a!=c else a if a is not None else c),'fallback'
