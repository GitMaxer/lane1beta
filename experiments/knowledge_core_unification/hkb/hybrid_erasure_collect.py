"""Validate complete measured erasure panels and collect equal-budget evidence."""
import json
from pathlib import Path
from .hybrid_erasure_benchmark import make
from .hybrid_erasure_codec import PageSeal,STRIPED
from .superposition import Memory
from .hybrid_pages import HybridMemory
D=Path(__file__).parent

if __name__=='__main__':
    pages=json.loads((D/'hybrid_erasure_results.json').read_text());cap=json.loads((D/'hybrid_erasure_capacity_results.json').read_text())
    assert len(pages)==18 and len(cap)==12
    adversarial={'unmarked','mixed-corruption','alternate-codeword'}
    for p in pages:
        assert len(p['codecs'])==7 and len({c['allocation']['total'] for c in p['codecs'].values()})==1
        for codec in p['codecs'].values():
            assert len(codec['rows'])==48
            for row in codec['rows']:
                if row['kind'] in adversarial:assert row['status']!='recovered'
                elif row['status']=='recovered':assert row['admitted_error'] is not None and row['admitted_error']<=1e-8
                else:assert row['admitted_error'] is None
    for p in cap:
        for row in p['rows']:
            if row['kind']=='known-ordinal' and row['count']<=p['parity']:assert row['status']=='recovered' and row['error']<=1e-8
            else:assert row['status']!='recovered'
    overhead=[]
    for width in (256,512):
        b,slots,_=make(20707,12);seal,_=PageSeal.capture(b,slots,width,20707,STRIPED);r=dict(width=width,new=seal.allocation())
        for cls in (Memory,HybridMemory):
            m=cls.acquire(b,('sense',),width=width,seed=20707);a=m.allocation();assert a['pages']==1;r[cls.__name__]=a|dict(total=sum(a[k] for k in ('payload','directory','generation_and_epoch')))
        overhead.append(r)
    merged=dict(pages=pages,ordinal_capacity=cap,seal_overhead_sample=overhead)
    (D/'hybrid_erasure_all_results.json').write_text(json.dumps(merged,indent=2,allow_nan=False)+'\n')
    print('validated matched panels',len(pages),'capacity panels',len(cap),'overhead samples',len(overhead))
