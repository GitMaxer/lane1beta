"""Complete-only gate evaluation: explicit test geometry + original authored typed domains."""
import argparse,json
from pathlib import Path
from statistics import median
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read,PINNED_CORE_SHA256
from .test_navigation_overflow_gate import panel,oracle
from .navigation_overflow_gate import read_complete_gate,_role_partition,_verify_partition
from .navigation_screen import _Meter
from .extraction import SeedHit
from .benchmark_u16_context_transfer import load_reference,collect_reference,build_panels

def run(a):
    c=load_core(a.hkb_core);binding=bind_hkb_read(c.read)
    kinds=('crowded','tie','duplicate','boundary','sparse','subnormal','zone','unknown','malformed','zero_hit')
    methods=('early','early_sparse','late','exact','screened','adaptive_spread');caps=(2048,8192,16384,32768,65536,131072,196608,1000000)
    rows=[];oracle_checks=0
    for fold in ('CAL','HELD'):
        for family,kind in enumerate(kinds):
            for j in range(9):
                k=(0 if fold=='CAL' else 90000)+family*100+j;n=(32,96,192)[j%3];order=('first','last','random')[j//3]
                w,i,b=panel(c,k,n,kind,order);valid,best,ordered=oracle(w,i,b)
                target='qualified_complete' if valid and len(best)<=i.max_seeds else 'overflow' if len(best)>i.max_seeds else 'invalid'
                for cap in caps:
                    for m in methods:
                        r=read_complete_gate(binding,w,i,b,budget=cap,method=m)
                        assert r.work_units<=cap
                        verified=False
                        if r.status=='overflow_witness':
                            subjects={b.candidates[x].subject for x in r.overflow_witness_indices}
                            assert len(subjects)==r.lower_bound==i.max_seeds+1 and subjects<=set(best)
                            assert not(r.hits or r.role_partition) and r.exact_qualified_count is None and r.current_pin_verified
                            verified=True;oracle_checks+=len(subjects)
                        elif r.status=='complete':
                            assert target=='qualified_complete' and r.exact_qualified_count==len(best) and r.current_pin_verified
                            assert tuple(h.subject for h in r.hits)==ordered
                            for h in r.hits:assert (h.score,-h.zone)==best[h.subject]
                            for part in r.role_partition:
                                assert part.applicable==tuple(x for x in ordered if w.entities[x]==w.schema[part.role].domain)
                                assert part.mismatch==tuple(x for x in ordered if w.entities[x]!=w.schema[part.role].domain)
                            verified=True;oracle_checks+=len(ordered)*len(i.request.roles)
                        elif r.status=='incomplete':
                            assert target!='qualified_complete'
                            assert r.lower_bound<=len(best) and r.exact_qualified_count is None and not(r.hits or r.role_partition)
                            verified=True
                        else:assert not(r.hits or r.role_partition)
                        if cap==1000000:assert verified,(kind,m,r)
                        rows.append(dict(fold=fold,kind=kind,n=n,order=order,target=target,cap=cap,method=m,status=r.status,verified=int(verified),work=r.work_units,
                                         examined=r.producer_examined,verifier_examined=r.verifier_examined,lower=r.lower_bound,partition_work=r.cost.interpretation))
    summary=[]
    for fold in ('CAL','HELD'):
        for target in ('ALL','qualified_complete','overflow','invalid'):
            for cap in caps:
                for m in methods:
                    s=[r for r in rows if r['fold']==fold and r['cap']==cap and r['method']==m and (target=='ALL' or r['target']==target)]
                    v=[r for r in s if r['verified']]
                    summary.append(dict(fold=fold,target=target,cap=cap,method=m,attempts=len(s),verified=len(v),complete=sum(r['status']=='complete' for r in s),overflow_witness=sum(r['status']=='overflow_witness' for r in s),
                        median_work=median(r['work'] for r in s) if s else None,median_verified_work=median(r['work'] for r in v) if v else None,
                        producer_examined=sum(r['examined'] for r in v),verifier_examined=sum(r['verifier_examined'] for r in v),partition_work=sum(r['partition_work'] for r in v)))
    # Exact authored U16 context vocabulary only, no owner geometry available.
    core,tests,bench,worlds,pins=load_reference(a.reference,a.pins)
    maps,calls,visible,audit,vocab=collect_reference(core,tests,bench);panels=build_panels(tests,maps,visible,audit,vocab)
    applicable=mismatch=work=checks=0
    for p in panels:
        w,i=p['world'],p['intent'];hits=tuple(SeedHit(x,None,None) for x in i.subjects)
        for spec in i.scopes:
            roles=tuple(c.role for c in spec.constraints);m=_Meter(1000000)
            parts=_role_partition(w,roles,hits,m)
            assert _verify_partition(w,roles,hits,parts,m)
            for part in parts:
                truth=tuple(x for x in i.subjects if w.entities[x]==w.schema[part.role].domain)
                assert part.applicable==truth and part.mismatch==tuple(x for x in i.subjects if x not in truth)
                applicable+=len(part.applicable);mismatch+=len(part.mismatch);checks+=len(i.subjects)
            work+=m.used
    family_summary=[]
    for fold in ('CAL','HELD'):
        for kind in kinds:
            for m in methods:
                s=[r for r in rows if r['fold']==fold and r['cap']==1000000 and r['method']==m and r['kind']==kind]
                family_summary.append(dict(fold=fold,kind=kind,method=m,median_work=median(r['work'] for r in s),partition_work=sum(r['partition_work'] for r in s),
                                           complete=sum(r['status']=='complete' for r in s)))
    out=dict(core_sha256=PINNED_CORE_SHA256,actual_test_maps=180,trials=len(rows),oracle_checks=oracle_checks,wrong=0,
             original_u16=dict(pins=pins,maps=len(maps),panels=len(panels),named_role_pairs=checks,applicable=applicable,mismatch=mismatch,
                               qualification_work=work,actual_owner_64d_batches=0),summary=summary,family_summary=family_summary)
    Path(a.json).write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k!='summary'},indent=2))
    print(json.dumps([r for r in summary if r['fold']=='HELD' and r['cap'] in (16384,32768,1000000)],indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--reference',required=True);p.add_argument('--pins',required=True);p.add_argument('--json',required=True);run(p.parse_args())
