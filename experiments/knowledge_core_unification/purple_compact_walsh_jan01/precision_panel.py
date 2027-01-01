"""Fresh layout/codec differential: whole decoded fields, not just ranks."""
from pathlib import Path
import json
import numpy as np
from ..hkb.hybrid_erasure_benchmark import make
from ..hkb.hybrid_pages import HybridPage
from ..hkb.compact_hybrid import CompactPage,MODES,NAMES,decode
from ..hkb.superposition import values
from ..purple_hkb_complete_issuance_jan01.complete import _same_field
from .walsh import Layout,PairCache,WalshCache,exact_gram,walsh_decode

def panel(seed,width,load):
    b,slots,truth=make(seed,load);out=[]
    for geo in ('hybrid','bound'):
        raw=CompactPage.capture(b,slots,width,seed,geo,0)
        if raw is None:out.append(dict(geo=geo,raw_refused=True));continue
        layout=Layout.from_page(raw,True);a=HybridPage(slots,bytes(width*8),geo).design(seed)
        if geo=='hybrid':a=a[layout.n:,np.arange(4*layout.n)%4!=3]
        gram=exact_gram(layout,PairCache(0)).astype(float)/layout.rows
        rng=np.random.default_rng(seed+width+load);x=rng.normal(size=layout.q);y=rng.normal(size=layout.rows)
        stats=dict(gram=float(np.max(np.abs(gram-a.T@a))),forward=float(np.max(np.abs(layout.forward(x)-a@x))),adjoint=float(np.max(np.abs(layout.adjoint(y)-a.T@y))))
        assert max(stats.values())<1e-11
        caches={mode:WalshCache(1792<<10,256<<10,32<<20,affine=mode!='full_numpy',backend='scipy'if mode=='affine_scipy'else'numpy')for mode in ('affine_numpy','full_numpy','affine_scipy')}
        rows=[]
        for mode in MODES:
            p=CompactPage.capture(b,slots,width,seed,geo,mode)
            if p is None:rows.append(dict(codec=NAMES[mode],source_admission='refused'));continue
            ref=decode(slots,width,seed,geo,mode,p.payload)
            assert ref is not None
            checks={}
            for name,c in caches.items():
                old=dict(c.stats);outp=walsh_decode(p,c,audit_reference=True);assert outp is not None
                assert all(_same_field(outp[k],truth[k])and _same_field(outp[k],ref[k])for k in ref)
                checks[name]=dict(max_source_error=max(float(np.max(np.abs(values(outp[k])-values(truth[k]))))for k in ref),max_reference_error=max(float(np.max(np.abs(values(outp[k])-values(ref[k]))))for k in ref),delta={k:v-old.get(k,0)for k,v in c.stats.items()})
            tiny=WalshCache(192<<10,64<<10,2<<20,backend='numpy',fallback=False)
            t=walsh_decode(p,tiny)
            if t is not None:assert all(_same_field(t[k],truth[k])and _same_field(t[k],ref[k])for k in ref)
            rows.append(dict(codec=NAMES[mode],source_admission='admitted',checks=checks,strict_2m_work='refused'if t is None else 'recovered'))
        out.append(dict(geo=geo,raw_refused=False,facets=layout.n,errors=stats,rows=rows,cache={k:c.accounting()for k,c in caches.items()}))
    return dict(seed=seed,width=width,load=load,results=out)
if __name__=='__main__':
    out=[];path=Path(__file__).with_name('precision_results.json')
    for seed in (21951,21953,21959):
        for width,loads in ((256,(6,12,15)),(512,(6,12,24,30))):
            for load in loads:
                r=panel(seed,width,load);out.append(r);path.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
                print(seed,width,load,[(g['geo'],g.get('raw_refused'),sum(x['source_admission']=='admitted'for x in g.get('rows',[])))for g in r['results']],flush=True)
