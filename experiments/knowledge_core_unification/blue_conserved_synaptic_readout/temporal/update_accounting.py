"""Recalculate vector-kernel counts, without changing original scores or wall times."""
import json,lzma
from pathlib import Path
from conserved import METHODS,work
for p in Path(__file__).parent.glob('synthetic*.json.xz'):
    with lzma.open(p,'rt') as f:d=json.load(f)
    for w in d['worlds']:
        t=16 if w['probe'] in ('all_moments_null16','mixed_temporal16') else 8
        for r in w['results']:
            if r['method'] in METHODS:r['work']=work(t,2,r['method'])
    d['work_accounting_version']='v2 includes mask products and output scaling; prior baseline retains its historical counting convention'
    with lzma.open(p,'wt') as f:json.dump(d,f,indent=2,allow_nan=False)
