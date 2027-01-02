"""R03 paired reproduction of G06 controls with carried global incumbents.

Same G06 seeds/pages/zone counts/target IDs, threshold, energy regimes and
nonadaptive stock ZAP. All arms include one independent local page session.
"""
from __future__ import annotations
import argparse,gzip,hashlib,json,statistics,time
from pathlib import Path
import numpy as np
from .fixtures import make_bank,records
from .reading import LocalReadingSession
from ziwago.memory.native_knowledge_core import HarmonicCode


def reset_stages(session,c,a,*,limit,threshold,stages):
    r=None;rounds=0
    for z in stages:
        part=session.read(c,a,limit=limit,threshold=threshold,zones=z)
        r=part if r is None else session.merge_zones(r,part);rounds+=1
        if r.certified_global_topk:break
    if r is None:r=session.read(c,a,limit=limit,threshold=threshold,zones=())
    return r,rounds


def run(queries=24,noise=0.):
    rows=[]
    for seed in (6211,7283,8353):
        for zones in (4,8,16):
            b,rng=make_bank(seed=seed,n=512,zones=zones);pages=b.pages;pin=b.fingerprint();ids=rng.choice(len(pages),queries,replace=False)
            for regime in ('uniform','random-energy','target-high'):
                for limit in (1,2):
                    for i in ids:
                        p=pages[int(i)];c=p.code
                        if noise:
                            c=HarmonicCode.from_fields(b.layout,[v+rng.normal(0,noise,size=len(v)) for v in c.fields])
                        if regime=='uniform':e=np.ones(zones)
                        elif regime=='random-energy':e=rng.uniform(.25,1,zones)
                        else:e=np.full(zones,.25);e[p.zone]=1.
                        a=b.plan(c,e,[0.]*zones,[.5]*4,zones,adaptive=False);stages=tuple((z,) for z in a.zones)
                        timing={};r={};rounds={}
                        # Alternate ordering between examples to reduce shared
                        # CPU and cache scheduling bias in relative latency.
                        modes=('full','reset','carry') if int(i)%2 else ('carry','reset','full')
                        for mode in modes:
                            start=time.perf_counter();s=LocalReadingSession(b)
                            if mode=='full':v=s.read(c,a,limit=limit,threshold=.2);rounds[mode]=1
                            elif mode=='reset':v,rounds[mode]=reset_stages(s,c,a,limit=limit,threshold=.2,stages=stages)
                            else:
                                t=s.read_staged(c,a,limit=limit,threshold=.2,stages=stages)
                                v=t.receipt;rounds[mode]=len(t.steps)
                            timing[mode]=(time.perf_counter()-start)*1000;s.qualify_result(v);r[mode]=v
                        assert all(v.certified_global_topk for v in r.values())
                        assert records(r['full'])==records(r['reset'])==records(r['carry'])
                        assert r['reset'].zones_read==r['carry'].zones_read
                        assert r['carry'].counts.payload_bytes_read<=r['reset'].counts.payload_bytes_read
                        assert r['carry'].counts.query_interactions<=r['reset'].counts.query_interactions
                        cap_s=LocalReadingSession(b);cap=cap_s.read_staged(c,a,limit=limit,threshold=.2,stages=stages,max_stages=max(1,zones//2)).receipt
                        if cap.certified_global_topk:assert records(cap)==records(r['full'])
                        else:assert records(cap)==records(cap_s.read(c,a,limit=limit,threshold=.2,zones=cap.zones_read))
                        rows.append(dict(seed=seed,zones=zones,regime=regime,limit=limit,visited=len(r['carry'].zones_read),half_budget_certified=cap.certified_global_topk,
                                         arms={m:dict(ms=timing[m],rounds=rounds[m],payload_bytes=r[m].counts.payload_bytes_read,
                                                      receipt_bytes=r[m].counts.source_fingerprint_bytes,query_interactions=r[m].counts.query_interactions,
                                                      metadata_pages=r[m].counts.metadata_pages,roles_read=r[m].counts.roles_read,
                                                      interactions_read=r[m].counts.interaction_blocks_read,rank_pruned=r[m].counts.rank_pruned,
                                                      page_authority_reads=r[m].counts.page_authority_reads) for m in r}))
            assert b.fingerprint()==pin
    summary={}
    for regime in ('uniform','random-energy','target-high'):
        for k in (1,2):
            x=[r for r in rows if r['regime']==regime and r['limit']==k]
            def ratio(a,b,key):return statistics.median(r['arms'][a][key]/max(1e-12,r['arms'][b][key]) for r in x)
            summary[f'{regime}/top{k}']=dict(queries=len(x),exact=len(x),early=sum(r['visited']<r['zones'] for r in x),half_budget_certified=sum(r['half_budget_certified'] for r in x),
              reset_payload_vs_full=ratio('reset','full','payload_bytes'),carry_payload_vs_full=ratio('carry','full','payload_bytes'),carry_payload_vs_reset=ratio('carry','reset','payload_bytes'),
              carry_query_interactions_vs_reset=ratio('carry','reset','query_interactions'),carry_receipt_bytes_vs_reset=ratio('carry','reset','receipt_bytes'),
              reset_speed_vs_full=ratio('full','reset','ms'),carry_speed_vs_full=ratio('full','carry','ms'),carry_speed_vs_reset=ratio('reset','carry','ms'),
              median_carry_ms=statistics.median(r['arms']['carry']['ms'] for r in x))
    return dict(caveat='Synthetic component sources; same G06 geometry/threshold/nonadaptive activation. Full/independent/carry exact. Session setup included; final qualification one extra page enumeration per arm outside scoring time. No physical HKB or semantic claim.',noise_std=noise,summary=summary,rows=rows)


def main():
    p=argparse.ArgumentParser();p.add_argument('--queries',type=int,default=24);p.add_argument('--noise',type=float,default=0.);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=run(a.queries,a.noise);rows=r.pop('rows');archive=a.output.with_suffix('.rows.json.gz')
    raw=gzip.compress(json.dumps(rows,separators=(',',':'),sort_keys=True).encode(),mtime=0);archive.write_bytes(raw)
    r.update(row_count=len(rows),rows_archive=archive.name,rows_sha256=hashlib.sha256(raw).hexdigest())
    data=json.dumps(r,indent=2,sort_keys=True);a.output.write_text(data+'\n');print(json.dumps(r['summary'],indent=2,sort_keys=True))

if __name__=='__main__':main()
