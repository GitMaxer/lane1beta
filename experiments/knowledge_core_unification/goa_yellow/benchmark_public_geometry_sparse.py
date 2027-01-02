"""Public end-to-end logical navigation read parity: external test cues only."""
import argparse,json,struct
from statistics import median
from pathlib import Path
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read,PINNED_CORE_SHA256
from .cognitive_menu import dispatch,ScreenedNavigationIntent
from .test_navigation_overflow_gate import panel
from .test_navigation_multirole import single_intent
from .test_navigation_screen import signature

def main():
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--json',required=True);a=p.parse_args()
    c=load_core(a.hkb_core);binding=bind_hkb_read(c.read)
    methods=('exact','exact_sparse','screened','adaptive_spread');caps=(8192,16384,32768,65536,131072,1000000)
    kinds=('sparse','crowded','tie','duplicate','boundary','subnormal','zone','unknown','malformed','zero_hit')
    rows=[];verified=0
    for fold in ('CAL','HELD'):
        for family,kind in enumerate(kinds):
            for j in range(9):
                k=510000+family*100+j+(90000 if fold=='HELD' else 0)
                w,i,b=panel(c,k,(32,96,192)[j%3],kind,('first','last','random')[j//3])
                intent=single_intent(i,i.constraints[j%len(i.constraints)])
                truth=dispatch(w,ScreenedNavigationIntent(intent,'exact'),navigation=b,hkb_binding=binding,budget=1000000).result.read
                actual={x.subject:x for x in truth.alternatives}
                for cap in caps:
                    for m in methods:
                        r=dispatch(w,ScreenedNavigationIntent(intent,m),navigation=b,hkb_binding=binding,budget=cap)
                        z=r.result;assert r.charged<=r.effective_budget<=cap
                        assert not (r.execution_permitted or z.read.execution_permitted or z.read.identity_verified)
                        if cap==1000000 or z.read.selected_batch_complete:assert signature(z.read)==signature(truth)
                        for x in z.read.alternatives:
                            assert x.subject in actual and z.verified_candidate_set
                            y=actual[x.subject]
                            if x.reason!='slot_not_closed':assert x==y
                            else:assert not x.values and not x.observations
                            assert struct.pack('>d',x.score)==struct.pack('>d',y.score);verified+=1
                        rows.append(dict(fold=fold,kind=kind,cap=cap,method=m,work=r.charged,complete=int(z.read.selected_batch_complete),
                                         exact_read=int(signature(z.read)==signature(truth)),candidate_verified=int(z.verified_candidate_set),
                                         sparse_coordinates=z.cost.division_coordinates,alternatives=len(z.read.alternatives)))
    summary=[]
    for fold in ('CAL','HELD'):
        for family in ('ALL',*kinds):
            for cap in caps:
                for m in methods:
                    s=[r for r in rows if r['fold']==fold and r['cap']==cap and r['method']==m and (family=='ALL' or r['kind']==family)]
                    q=[r for r in s if r['exact_read']]
                    summary.append(dict(fold=fold,kind=family,cap=cap,method=m,n=len(s),exact_reads=len(q),complete=sum(r['complete'] for r in s),
                                        candidate_verified=sum(r['candidate_verified'] for r in s),median_work=median(r['work'] for r in s),
                                        median_exact_work=median(r['work'] for r in q) if q else None,alternatives=sum(r['alternatives'] for r in q)))
    out=dict(core_sha256=PINNED_CORE_SHA256,actual_test_maps=180,trials=len(rows),verified_alternatives=verified,wrong=0,summary=summary)
    Path(a.json).write_text(json.dumps(out,indent=2)+'\n')
    print({k:v for k,v in out.items() if k!='summary'})
if __name__=='__main__':main()
