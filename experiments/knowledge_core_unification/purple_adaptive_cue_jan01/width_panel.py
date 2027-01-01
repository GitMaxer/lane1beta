"""Independent fixed256/512 and uncertainty-conditioned width layout control."""
import json,sys,resource
from pathlib import Path
from time import perf_counter
from ..purple_compact_sole_jan01.heap_probe import retained
from .benchmark import setup,arm,compare,serialize,metrics
from .world import panel
from .width import WidthPolicy,admit_width
from .metric import decide
P=Path(__file__).parent
WORLDS=((23421,48,'mixed',.4,False),(23423,48,'sparse',.5,True),(23427,48,'dense',.5,True))
def run(seed,n,regime,alias_fraction,shift,policies):
    uncertainty=json.loads((P/'width_uncertainty.json').read_text());low=uncertainty['ordinary']['uncertainty'];high=uncertainty['shifted']['uncertainty']
    flat,f,p,r,a,fc,ft=setup(seed,n,regime,alias_fraction,True);geo,gf,gp,gr,ga,gc,gt=setup(seed,n,regime,alias_fraction,False)
    cap=max(flat.allocation()['combined'],geo.allocation()['combined'])*5//4+8192
    flat.combined_budget=geo.combined_budget=cap
    qs=panel(seed+777,f,p,a,48,shift);exact,t=arm(flat,fc,qs)
    out=dict(flat=dict(read_ms=sum(t),cost=flat.allocation(),heap=retained(flat),build_ms=ft),stock=dict(build_ms=gt))
    latest0=geo.issued
    for label,policy in (('stock',None),('fixed256',WidthPolicy('256')),('fixed512',WidthPolicy('512')),('adaptive_low',WidthPolicy('adaptive',low)),('adaptive_high',WidthPolicy('adaptive',high))):
        # Same owner/ledger, explicit separately verified rebuilt candidate;
        # new cache per arm (no hidden warmed factors from prior width).
        from ..purple_compact_walsh_jan01.walsh import WalshCache
        cache=WalshCache((2<<20)-(384<<10),0,32<<20,backend='numpy')
        prior=geo.issued
        if policy:
            w=admit_width(geo,policy);assert not prior.current()
        else:w={}
        frames,tm=arm(geo,cache,qs);e=compare(exact,frames);rr=serialize(frames,qs)
        assert all(decide(a.rows,m,g['params'])==decide(b.rows,m,g['params'])for a,b in zip(exact,frames,strict=True)for m,g in policies.items())
        out[label]=dict(**out.get(label,{}),width=w,read_ms=sum(tm),cost=geo.allocation(),heap=retained(geo,cache),comparison=e,cache=cache.accounting(),metrics={m:metrics(rr,m,policies[m]['params'])for m in policies})
        print(seed,label,w.get('widths'),round(sum(tm),1),geo.allocation()['combined'],w.get('max_condition'),flush=True)
    return dict(seed=seed,n=n,cap=cap,regime=regime,arms=out,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
    i=int(sys.argv[1]);policy=json.loads((P/'frozen.json').read_text())['policies']['identifiable_risk5'];x=run(*WORLDS[i],policy);(P/('width_'+str(x['seed'])+'.json')).write_text(json.dumps(x,indent=2)+'\n')
