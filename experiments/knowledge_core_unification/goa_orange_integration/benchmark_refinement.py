"""G06 exact staged read certificates; native component pages, not physical.
Uniform activation is a negative control; random energy independent of cue;
`target-high` is explicitly constructed favorable alignment, not learned ZAP.
"""
import json
from statistics import median
from time import perf_counter
import numpy as np
from ..goa_orange_reading.fixtures import make_bank,records
from ..goa_orange_reading.reading import LocalReadingSession
from .refinement import refine


def run():
    rows=[]
    for seed in (6211,7283,8353):
        for zones in (4,8,16):
            b,rng=make_bank(seed=seed,n=512,zones=zones)
            ids=rng.choice(len(b.pages),24,replace=False)
            for regime in ('uniform','random-energy','target-high'):
                for limit in (1,2):
                    for i in ids:
                        p=b.pages[i];c=p.code
                        if regime=='uniform':e=np.ones(zones)
                        elif regime=='random-energy':e=rng.uniform(.25,1,zones)
                        else:e=np.full(zones,.25);e[p.zone]=1.
                        act=b.plan(c,e,[0.]*zones,[.5]*4,zones,adaptive=False)
                        # independent reader sessions include index creation in latency equally
                        start=perf_counter();fs=LocalReadingSession(b);full=fs.read(c,act,limit=limit,threshold=.2);fms=(perf_counter()-start)*1000
                        start=perf_counter();rs=LocalReadingSession(b);part=refine(rs,c,act,limit=limit,threshold=.2,zone_batch=1);rms=(perf_counter()-start)*1000
                        assert part.status=='certified_topk' and records(part.result)==records(full)
                        cap=refine(LocalReadingSession(b),c,act,limit=limit,threshold=.2,max_zones=max(1,zones//2))
                        if cap.status=='certified_topk':assert records(cap.result)==records(full)
                        rows.append(dict(seed=seed,zones=zones,regime=regime,limit=limit,visited=len(part.visited_zones),rounds=part.rounds,full_bytes=full.counts.payload_bytes_read,refined_bytes=part.result.counts.payload_bytes_read,full_metadata=full.counts.metadata_pages,refined_metadata=part.result.counts.metadata_pages,full_ms=fms,refined_ms=rms,cap_certified=cap.status=='certified_topk',full_key_count=len(full.hits)))
    summary={}
    for regime in ('uniform','random-energy','target-high'):
        for lim in (1,2):
            z=[r for r in rows if r['regime']==regime and r['limit']==lim]
            summary[f'{regime}/top{lim}']=dict(queries=len(z),exact=len(z),early=sum(r['visited']<r['zones']for r in z),half_budget_certified=sum(r['cap_certified']for r in z),payload_fraction=median(r['refined_bytes']/max(1,r['full_bytes']) for r in z),metadata_fraction=median(r['refined_metadata']/max(1,r['full_metadata'])for r in z),median_speed=median(r['full_ms']/r['refined_ms']for r in z))
    return dict(caveat='Synthetic component sources, equal geometry, identical threshold and activation with nonadaptive stock ZAP. One separate ephemeral page session per arm. Uncertified half-budget results are not admitted. No native physical or semantic claim, no HKB network I/O.',summary=summary,rows=rows)

if __name__=='__main__':print(json.dumps(run(),indent=2))
