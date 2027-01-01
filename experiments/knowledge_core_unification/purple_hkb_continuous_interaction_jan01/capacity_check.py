"""Actual same-source metadata-only eligible-union rank audit."""
import sys,json
from ..purple_hkb_transfer_prior_jan01.fixture import family,build
from ..purple_hkb_transfer_prior_jan01.prior import learn
from ..purple_hkb_mixed_transfer_jan01.library import make
from .fixture import build_typed
from .support_acquire import proposal,eligible_union
def run(rep=297600):
    a,b=rep+1,rep+11;fa,fb=family(a),family(b)
    pa,_,_=learn([build(a,fa,'related','anchor'),build(a+2,fa,'related','validation'),build(a+6,fa,'related','validation')],a)
    pb,_,_=learn([build(b,fb,'related','anchor'),build(b+2,fb,'related','validation'),build(b+6,fb,'related','validation')],b)
    lib=make((pa,pb));x=build_typed(rep+21,fa,fb,'arbitrary_pair',(2,3),'rich')
    q,m=proposal(x.gate.tape,x.guard.tape,lib);assert q is not None
    f,k,v,fit,cal,guard,p=q
    whole=eligible_union(lib,f,k,v,{'fit':fit,'guard':guard},x.eligible_pool)
    return dict(rep=rep,proposal=p,eligible_pool=x.eligible_pool,eligible_union=whole,actual_source_no_acquisition=True,held_outcomes_not_read=True)
if __name__=='__main__':print(json.dumps(run(),allow_nan=False),flush=True)
