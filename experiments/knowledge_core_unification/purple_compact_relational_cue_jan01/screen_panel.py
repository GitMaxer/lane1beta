"""Independent direct geometric score lower-bound falsification.

Only measures possible exact reranking savings, never silently skips
source verification nor returns a selected candidate from loose bounds.
"""
import json,sys
from pathlib import Path
from time import perf_counter
from .benchmark import setup,HELD,arm
from .world import panel
from .screen import Screen
from .metric import MODES,ranking
from ..hkb.superposition import _probe
from ..hkb.joint import factual

def run(seed,n,regime,shift):
    g,f,p,r,c,build=setup(seed,n,regime,False);s=Screen(g.issued)
    qs=panel(seed+991,f,p,64,shift);out=[];worst=0.
    for i in range(0,len(qs),8):
        batch=qs[i:i+8];a,t=arm(g,c,batch);t0=perf_counter();bounds=s.batch(tuple(q for _,q,_ in batch));ms=(perf_counter()-t0)*1e3
        for exact,b,query in zip(a,bounds,batch,strict=True):
            keys={k for k,_,_ in exact.rows};assert set(b)==keys
            record=dict(kind=query[0],n=len(b),modes={})
            for mode in MODES:
                r=ranking(exact,mode);delta=max((b[k][mode]-score for score,k in r),default=0.);worst=max(worst,delta);assert delta<1e-8
                # Ideal exact best known only for evaluating pruning
                # opportunity. Real staged search needs an exact incumbent;
                # no score or factual admission is emitted here.
                upper=r[0][0]+.01 if r else None
                pruned=sum(b[k][mode]>upper+2e-8 for _,k in r)if r else 0
                pages={g.issued.memory._index[k]for _,k in r};need={g.issued.memory._index[k]for _,k in r if b[k][mode]<=upper+2e-8}if r else set()
                record['modes'][mode]=dict(pruned=pruned,total=len(r),pages=len(pages),remaining_pages=len(need))
            out.append(record)
        out[-1]['batch_bound_ms']=ms;out[-1]['batch_exact_ms']=sum(t)
    return dict(seed=seed,n=n,regime=regime,shift=shift,worst_violation=worst,rows=out,pair_cache=s.pairs.accounting(),exact_cache=c.accounting())
if __name__=='__main__':
    i=int(sys.argv[1]);x=run(*HELD[i]);p=Path(__file__).with_name('screen_'+str(x['seed'])+'.json');p.write_text(json.dumps(x,indent=2)+'\n');print(x['seed'],x['worst_violation'],sum(r.get('batch_bound_ms',0)for r in x['rows']),sum(r.get('batch_exact_ms',0)for r in x['rows']),{m:(sum(r['modes'][m]['pruned']for r in x['rows']),sum(r['modes'][m]['total']for r in x['rows']))for m in MODES},flush=True)
