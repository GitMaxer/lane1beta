"""Controlled HKB conditional-source read and held target audit."""
import json
from dataclasses import replace
from time import perf_counter
import numpy as np
from ..hkb.body import KnowledgeBody
from .cross_space import extract
from .test_multichart_acquisition import fixture
from .sequential_chart_hkb import acquire_sequential,serve_sequential_current,_fit_current

def run():
    rows=[]
    for seed in (41,43,47,51,59,61):
        for mode in ('complementary','redundant'):
            b,s,f,c,q,setup,a,z,y=fixture(seed,cal_cluster=3,mode=mode);before=b.dumps()
            for method in ('gain','norm'):
                t=perf_counter();p=acquire_sequential(b,s,f,c,method=method);fit_ms=(perf_counter()-t)*1000
                t=perf_counter();r=serve_sequential_current(b,p.proof,q,max_second_reads=len(q)//2);serve_ms=(perf_counter()-t)*1000;assert r==serve_sequential_current(KnowledgeBody.loads(before),p.proof,q,max_second_reads=len(q)//2)
                # Compare full explicit two-query read with identical support
                # refit and exact independently audited model on both sources.
                specs=tuple(v.spec for v in p.proof.support);t=perf_counter();regions,m,gate,fg,cost=_fit_current(b,specs,f,c,method,.5)
                aa=extract(b,(replace(specs[0],packets=tuple(v.source_a for v in q)),replace(specs[1],packets=tuple(v.source_b for v in q))))
                A=np.asarray([aa.region(specs[0].key).point(v.anchor).coordinate for v in q]);B=np.asarray([aa.region(specs[1].key).point(v.anchor).coordinate for v in q]);single=m.first.predict(A);both=m.both(A,B);elapsed=(perf_counter()-t)*1000
                # Scalar serving and batched control round differently in BLAS;
                # same candidate geometry within measured numerical tolerance.
                pred=np.asarray([v.prediction for v in r.rows if v.prediction]);k=np.asarray([v.second_requested for v in r.rows]);served=np.asarray([bool(v.prediction)for v in r.rows]);expected=single.copy();expected[k]=both[k];delta=float(np.max(abs(pred-expected[served])))if len(pred)else 0.;assert delta<1e-12
                audit=extract(b,(replace(specs[2],packets=s[2].packets[len(f)+len(c):]),));Y=np.asarray([audit.region(specs[2].key).point(v.anchor).coordinate for v in q]);assert before==b.dumps()
                rows.append(dict(seed=seed,mode=mode,method=method,gate_active=gate.active,cal_gain=gate.cal_gain,first_qualified=fg,held_rows=len(q),served=int(served.sum()),second_reads=r.second_calls,hard_cap=len(q)//2,conditional_calls=r.support_calls+r.first_calls+r.second_calls,conditional_bytes=r.receipt_bytes,full_calls=cost['support_calls']+aa.hkb_calls,full_bytes=cost['receipt_bytes']+aa.receipt_bytes,setup_calls=setup.hkb_calls,setup_bytes=setup.receipt_bytes,fit_ms=fit_ms,conditional_ms=serve_ms,full_ms=elapsed,held_conditional_rms=float(np.sqrt(np.mean((pred-Y[served])**2)))if len(pred)else None,held_full_rms=float(np.sqrt(np.mean((both-Y)**2))),held_first_rms=float(np.sqrt(np.mean((single-Y)**2))),max_geometry_delta=delta,cold_exact=True,execution_permitted=False))
    return rows

if __name__=='__main__':print(json.dumps(dict(version='goa.hkb-sequential-chart.v1',rows=run()),sort_keys=True,allow_nan=False))
