"""Actual geometric bound pruning vs stronger mask-bound pruning."""
import json,sys,resource
from pathlib import Path
from time import perf_counter
from .benchmark import setup,HELD,arm
from .world import panel
from .metric import choose
from .staged import Staged,MaskAll
from ..purple_compact_walsh_jan01.walsh import WalshCache
from ..purple_compact_sole_jan01.heap_probe import retained
def run(seed,n,regime,shift,policy):
    flat,f,p,r,fc,ft=setup(seed,n,regime,True);geo,gf,gp,gr,gc,gt=setup(seed,n,regime,False)
    cap=max(flat.allocation()['combined'],geo.allocation()['combined'])*5//4+8192
    flat.combined_budget=geo.combined_budget=cap
    qs=panel(seed+1991,f,p,64,shift);m='relative';p=policy[m];mx,mg=p['maximum'],p['margin']
    # All geometry arms reserve 384KiB planner. Bound arm spends additional
    # 256KiB on PairCache, subtracted from Walsh factor budget.
    cache2=WalshCache((1536-128)<<10,0,32<<20,backend='numpy')
    arms={'flat_mask_all':MaskAll(flat.issued,None),'geo_mask_all':MaskAll(geo.issued,gc),'flat_mask':Staged(flat.issued,None),'geo_mask':Staged(geo.issued,gc),'geo_signal':Staged(geo.issued,cache2,True)}
    times={a:[]for a in arms};rows={a:[]for a in arms};full=[]
    for i in range(0,len(qs),8):
        batch=qs[i:i+8];exact,t=arm(flat,None,batch);full.extend(t);expected=[choose(z,m,mx,mg)for z in exact]
        for mode in tuple(arms)if i%16==0 else tuple(reversed(arms)):
            a=arms[mode];t0=perf_counter();out=a.batch(tuple(q for _,q,_ in batch),m,mx,mg);times[mode].append((perf_counter()-t0)*1e3)
            assert [r.candidate for r in out]==expected,(mode,[r.candidate for r in out],expected)
            assert all(not r.execution_permitted and r.source_seal==z.source_seal and r.eligible==len(z.rows)for r,z in zip(out,exact,strict=True))
            rows[mode].extend(dict(eligible=r.eligible,decoded=r.decoded,pages=r.pages,candidate=r.candidate)for r in out)
    return dict(seed=seed,n=n,regime=regime,shift=shift,full_flat_ms=full,ms=times,rows=rows,wire=dict(flat=flat.allocation(),geo=geo.allocation()),cache=dict(geo_mask=gc.accounting(),geo_signal=cache2.accounting(),signal_pair=arms['geo_signal'].screen.pairs.accounting()),heap=dict(flat=retained(flat),geo_mask=retained(geo,gc),geo_signal=retained(geo,cache2,arms['geo_signal'].screen)),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
    i=int(sys.argv[1]);p=Path(__file__).parent;policy=json.loads((p/'frozen.json').read_text())['policy'];x=run(*HELD[i],policy);(p/('staged_'+str(x['seed'])+'.json')).write_text(json.dumps(x,indent=2)+'\n');print(x['seed'],'full',sum(x['full_flat_ms']),{m:(round(sum(x['ms'][m]),2),sum(r['decoded']for r in x['rows'][m]),sum(r['pages']for r in x['rows'][m]))for m in x['ms']},flush=True)
