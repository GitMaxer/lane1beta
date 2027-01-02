"""Reproducible detached synthetic component comparison on native HKB pages.

No Flat observations or language generation are claimed. Both readers use the
same page bank, query geometry, ZAP activation, payloads, ordering and threshold.
"""
from __future__ import annotations
import argparse,json,statistics,sys,time,tracemalloc
from pathlib import Path
import numpy as np
from .reading import LocalPhaseChart,LocalReadingSession
from .fixtures import make_bank,activation,records
from ziwago.memory.native_knowledge_core import HarmonicCode


def stock_hits(bank,c,a,threshold,limit):
    s,_=bank.recall(c,a,threshold=threshold,limit=limit)
    return tuple((h.page.key,h.fields,h.interactions,h.score,h.weight) for h in s)


def simple_hits(res):
    return tuple((h.page.key,h.fields,h.interactions,h.score,h.zap_weight) for h in res.hits)


def panel(seed,width,roles,n,queries):
    b,rng=make_bank(seed,width,n,8,roles);before=b.fingerprint();chart=LocalPhaseChart.gaussian(b.layout,3,seed+876)
    sess=LocalReadingSession(b);cases=[]
    for i in range(queries):
        target=b.pages[int(rng.integers(0,n))]
        # Independent held input perturbation and a known synthetic context
        # transform; FPE is evaluated as an operator, not learned semantics.
        fields=[v+rng.normal(0,.15,size=len(v)) for v in target.code.fields]
        c=HarmonicCode.from_fields(b.layout,fields)
        shift=rng.normal(size=3)*.65
        shifted=chart.orient(c,-shift)
        cases.append(('ordinary',c,activation(b,c),{},target.key,.30))
        cases.append(('phase',shifted,activation(b,shifted),{'chart':chart,'delta':shift},target.key,.30))
    for i in range(queries//2):
        c=HarmonicCode.from_fields(b.layout,[rng.normal(size=d) for d in b.layout.roles])
        cases.append(('unknown',c,activation(b,c),{},None,.52))
    rng.shuffle(cases)
    arms={}
    for name in ('ordinary','phase','unknown'):
        arms[name]={k:dict(times=[],payload=0,interactions=0,roles=0,refined=0,threshold_pruned=0,rank_pruned=0,
                           emits=0,correct=0,source_bytes=0,query_interactions=0) for k in ('dense','progressive','adaptive_order')}
        arms[name]['stock_times']=[];arms[name]['no_orientation_correct']=0;arms[name]['cases']=0;arms[name]['parity']=0
    for index,(kind,c,act,kw,target,threshold) in enumerate(cases):
        row=arms[kind];row['cases']+=1;res={}
        for mode in ('dense','progressive','adaptive_order') if index%2 else ('adaptive_order','progressive','dense'):
            t=time.perf_counter_ns();r=sess.read(c,act,threshold=threshold,limit=2,progressive=mode!='dense',adaptive_order=mode=='adaptive_order',**kw);elapsed=time.perf_counter_ns()-t
            res[mode]=r;m=row[mode];ct=r.counts
            m['times'].append(elapsed/1e6);m['payload']+=ct.payload_bytes_read;m['interactions']+=ct.interaction_blocks_read;m['roles']+=ct.roles_read
            m['refined']+=ct.pages_refined;m['threshold_pruned']+=ct.threshold_pruned;m['rank_pruned']+=ct.rank_pruned
            m['source_bytes']+=ct.source_fingerprint_bytes;m['query_interactions']+=ct.query_interactions
            m['emits']+=bool(r.hits);m['correct']+=(not r.hits if target is None else bool(r.hits and r.hits[0].page.key==target))
        assert records(res['dense'])==records(res['progressive'])==records(res['adaptive_order']);row['parity']+=1
        if not kw:
            t=time.perf_counter_ns();s=stock_hits(b,c,act,threshold,2);row['stock_times'].append((time.perf_counter_ns()-t)/1e6)
            assert s==simple_hits(res['dense'])
        else:
            u=sess.read(c,act,threshold=threshold,limit=2)
            row['no_orientation_correct']+=bool(u.hits and u.hits[0].page.key==target)
    example=cases[0];_,c,act,kw,_,threshold=example
    peaks={}
    for mode in ('dense','progressive','adaptive_order'):
        tracemalloc.start();sess.read(c,act,threshold=threshold,limit=2,progressive=mode!='dense',adaptive_order=mode=='adaptive_order',**kw);_,peaks[mode]=tracemalloc.get_traced_memory();tracemalloc.stop()
    for r in arms.values():
        for mode in ('dense','progressive','adaptive_order'):
            a=r[mode];a['median_ms']=statistics.median(a.pop('times'))
        r['stock_median_ms']=statistics.median(r['stock_times']) if r['stock_times'] else None
        del r['stock_times']
    # Worst-case control: a low threshold and untruncated result force all
    # qualifying records to be scored. No claiming the method is always faster.
    c=cases[0][1];act=activation(b,c)
    p=sess.read(c,act,threshold=-1,limit=None);d=sess.read(c,act,threshold=-1,limit=None,progressive=False)
    assert records(p)==records(d) and p.complete_threshold_set and d.complete_threshold_set
    assert b.fingerprint()==before
    return dict(seed=seed,width=width,roles=roles,pages=n,bank_page_bytes=b.page_bytes,controller_bytes=b.controller_bytes,
                chart_ephemeral_bytes=chart.logical_bytes,persistent_extra_page_bytes=0,session_page_refs=len(sess._pages)+sum(len(x) for x in sess._buckets.values()),
                authority_page_enumerations=1,arms=arms,python_peak_alloc_bytes_example=peaks,
                exhaustive_control=dict(qualifying=len(p.hits),dense_blocks=d.counts.interaction_blocks_read,
                                        progressive_blocks=p.counts.interaction_blocks_read),bank_fingerprint_unchanged=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--pages',type=int,default=512);ap.add_argument('--queries',type=int,default=18);ap.add_argument('--output',type=Path);args=ap.parse_args()
    out=dict(qualification='component-only; synthetic Event receipts do not authenticate physical Flat delivery',
             panels=[panel(s,w,r,args.pages,args.queries) for s,w,r in ((73101,256,(24,24,16)),(73107,512,(16,32,16)),(73109,256,(20,20,24)))])
    data=json.dumps(out,indent=2,sort_keys=True)
    if args.output:args.output.write_text(data+'\n')
    print(data)

if __name__=='__main__':main()
