"""Fresh actual navigation threshold screening with explicit full work meter."""
import argparse,json
from pathlib import Path
from statistics import median
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read,PINNED_CORE_SHA256
from .test_navigation_screen import fixture,signature
from .navigation_screen import read_screened_navigation,_read_navigation_impl,independent_scan,_Meter,_Limit
from .navigation_continuation import NavigationContinuation

class DetailedContinuation(NavigationContinuation):
    """Benchmark-only local metering adapter. Existing scan/slots unchanged.
    Charge all conversion/norm/division/product/sum coordinate passes rather
    than old joint 64 counter; no shared module modifications."""
    def _scan(self,m,limit,scan_cap):
        pay=m.charge;start=m.used
        def detail(key,n=1):
            if key=='normalized_coordinates':n*=3 if self._normalized is None else 5
            if m.used-start+n>scan_cap:return False
            return pay(key,n)
        m.charge=detail
        try:return super()._scan(m,limit,scan_cap)
        finally:m.charge=pay

def continuation(binding,w,i,n,cap):
    # Independent verifier first, no results reused by the existing session.
    m=_Meter(cap)
    try:oracle=independent_scan(w,i,n,m)
    except _Limit:return None,m.used,False,False,0
    tok=object();session=DetailedContinuation(binding,w,i,n,token=tok,total_budget=cap-m.used)
    result=None;advances=0;scan_verified=False
    while cap-m.used-(result.total_work if result else 0)>0 and advances<16:
        before=result.total_work if result else 0
        result=session.advance(w,i,n,token=tok,budget=cap-m.used-before,candidate_limit=i.max_candidates,seed_limit=i.max_seeds);advances+=1
        if result.total_work==before:break
        if result.scanned==oracle.scanned:
            # Qualified subset membership exact; complete batch claims must
            # never omit/take wrong tie, even after cached slot reuse.
            hits=tuple((a.subject,a.zone,a.score) for a in result.read.alternatives)
            truth=tuple((h.subject,h.zone,h.score) for h in oracle.hits)
            scan_verified=hits==truth
            if result.complete_batch_verified:
                assert scan_verified and oracle.complete_batch
            if scan_verified:break
    return (result.read if result else None),m.used+(result.total_work if result else 0),scan_verified,bool(result and result.complete_batch_verified),advances

def main():
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--json',required=True);p.add_argument('--seeds',type=int,default=5);a=p.parse_args()
    c=load_core(a.hkb_core);binding=bind_hkb_read(c.read)
    kinds=('dense','medium','sparse','near','equal','negative','subnormal','unknown','conflict','mixed_zone','crowded','boundary_noise','tiny_cue')
    caps=(16384,32768,65536,72000,76000,80000,98304,131072,150000,196608,1000000)
    rows=[];parity=contparity=pruned=fallbacks=0
    for kind_id,kind in enumerate(kinds):
        for j in range(a.seeds):
            seed=912009+kind_id*100+j;n=(64,128,256)[j%3];w,i,b=fixture(c,seed,n,kind)
            truth=read_screened_navigation(binding,w,i,b,budget=1000000,method='exact')
            assert truth.verified_candidate_set
            for cap in caps:
                for method in ('exact','screened','adaptive','adaptive_spread','continuation','exact_single'):
                    if method=='continuation':
                        r,total,verified,complete,steps=continuation(binding,w,i,b,cap)
                        if complete:
                            assert signature(r)==signature(truth.read),(kind,r,truth)
                        if cap==1000000 and r and verified:
                            assert r.alternatives==truth.read.alternatives,(kind,r,truth)
                            contparity+=1
                        rows.append(dict(kind=kind,n=n,cap=cap,method=method,complete=int(complete),verified=int(verified),work=total,producer=0,independent=0,pruned=0,fallback=0,stages=steps))
                    else:
                        r=(_read_navigation_impl(binding,w,i,b,budget=cap,method='exact',verify_candidates=False) if method=='exact_single' else read_screened_navigation(binding,w,i,b,budget=cap,method=method))
                        total=r.work_units
                        if r.read.selected_batch_complete:assert signature(r.read)==signature(truth.read)
                        if cap==1000000 and method in ('adaptive','adaptive_spread'):assert signature(r.read)==signature(truth.read) and r.verified_candidate_set
                        if cap==1000000 and method=='exact_single':assert signature(r.read)==signature(truth.read) and not r.verified_candidate_set
                        if cap==1000000 and method=='screened':
                            assert signature(r.read)==signature(truth.read) and r.verified_candidate_set
                            parity+=1;pruned+=r.screened_candidates;fallbacks+=r.exact_fallbacks
                        rows.append(dict(kind=kind,n=n,cap=cap,method=method,complete=int(r.read.selected_batch_complete),verified=int(r.verified_candidate_set),work=total,producer=r.producer_work,independent=r.independent_scan_work,pruned=r.screened_candidates,fallback=r.exact_fallbacks,stages=1))
                    assert total<=cap
    summary=[]
    for kind in (*kinds,'ALL'):
        for cap in caps:
            for m in ('exact','screened','adaptive','adaptive_spread','continuation','exact_single'):
                sub=[r for r in rows if r['cap']==cap and r['method']==m and (kind=='ALL' or r['kind']==kind)]
                valid=[r for r in sub if r['verified']]
                summary.append(dict(kind=kind,cap=cap,method=m,attempts=len(sub),complete=sum(r['complete'] for r in sub),verified=len(valid),median_work=median(r['work'] for r in sub),median_verified_work=median(r['work'] for r in valid) if valid else None,median_producer=median(r['producer'] for r in valid) if valid else None,median_independent=median(r['independent'] for r in valid) if valid else None,pruned=sum(r['pruned'] for r in sub),fallbacks=sum(r['fallback'] for r in sub),stages=sum(r['stages'] for r in sub)))
    size_summary=[]
    for n in (64,128,256):
        for m in ('exact','screened','adaptive','adaptive_spread','continuation','exact_single'):
            sub=[r for r in rows if r['n']==n and r['cap']==1000000 and r['method']==m]
            size_summary.append(dict(n=n,method=m,attempts=len(sub),median_work=median(r['work'] for r in sub),
                         complete=sum(r['complete'] for r in sub),verified=sum(r['verified'] for r in sub)))
    result=dict(hkb_core_sha256=PINNED_CORE_SHA256,actual_maps=len(kinds)*a.seeds,equal_work_trials=len(rows),unrestricted_screen_exact_parity=parity,unrestricted_continuation_exact_alternatives=contparity,strict_rejections=pruned,exact_fallbacks=fallbacks,wrong_definitive=0,summary=summary,size_summary=size_summary)
    Path(a.json).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('summary','size_summary')},indent=2));print(json.dumps([r for r in summary if r['kind']=='ALL'],indent=2))
if __name__=='__main__':main()
