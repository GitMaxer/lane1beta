"""Large-context repeated vs heterogeneous source query workloads; actual break-even."""
from pathlib import Path
import json,sys,resource
from time import perf_counter
import numpy as np
from .benchmark import Arm,compare
from .query import Request
from .world import operations
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route
MODES=('stock_flat','flat_lattice','geo_lattice','integer_fast')
def run(seed=24271):
    arms={m:Arm(m,seed,96,'correlated',48)for m in MODES};ref=arms['flat_lattice'];cap=max(a.g.allocation()['combined']for a in arms.values())*3//2+8192
    for a in arms.values():a.g.combined_budget=cap
    rng=np.random.default_rng(seed+107);ids=list(ref.f);queries=[];w=ids[2]
    for i in range(24):
        segment='same'if i<8 else'varied'if i<16 else'mixed'
        if segment=='same':ws=[w]*8
        elif segment=='varied':ws=list(rng.choice(ids[:48],8,replace=False))
        else:ws=[w]*4+list(rng.choice(ids,4,replace=False))
        qs=tuple(Request((Route(ref.p[k],'sense','agent','patient',ref.f[k]),),top_k=1 if segment=='same'else 4)for k in ws)
        queries.append((segment,qs))
    rows=[];update=None
    for i,(segment,qs)in enumerate(queries):
        if i==12:
            op=operations(ref.f,ref.p,ref.r)[0][1];update={m:a.update(op)for m,a in arms.items()}
            assert all(a.g.issued.source_seal==ref.g.issued.source_seal and a.body.dumps()==ref.body.dumps()for a in arms.values())
        row={}
        for m in rng.permutation(MODES):
            a=arms[m];h=(('all',a.all),('selective',a.sel))if i%2==0 else(('selective',a.sel),('all',a.all));frames={};rs={}
            for label,adapter in h:
                t=perf_counter();out=adapter.propose_batch(qs);ms=(perf_counter()-t)*1e3
                assert all(x.status not in ('interference','stale_or_pending','budget')for x in out.frames)
                frames[label]=out.frames;rs[label]=out.stats|dict(wall_ms=ms)
            assert frames['all']==frames['selective'];row[m]=rs
        rows.append(dict(segment=segment,arms=row))
    return dict(seed=seed,n=96,cap=cap,initial={m:dict(build_ms=a.build_ms,certificate=a.audit)for m,a in arms.items()},update=update,rows=rows,final={m:a.allocation()for m,a in arms.items()},rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
    x=run();Path(__file__).with_name('stress.json').write_text(json.dumps(x,indent=2)+'\n');print({m:{seg:tuple(round(sum(r['arms'][m][z]['wall_ms']for r in x['rows']if r['segment']==seg),1)for z in ('all','selective'))for seg in ('same','varied','mixed')}for m in MODES},flush=True)
