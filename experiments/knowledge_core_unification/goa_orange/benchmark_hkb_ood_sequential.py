"""Controlled HKB OOD gate proof, exact current conditional source path."""
import json
from dataclasses import replace
from time import perf_counter
import numpy as np
from ..hkb.body import KnowledgeBody
from .cross_space import extract
from .test_cross_space import witness
from .test_multichart_acquisition import fixture
from .ood_sequential_hkb import acquire_ood,serve_ood_current
from .sequential_chart_hkb import serve_sequential_current
from .ood_sequential import METHODS

def run():
    rows=[]
    for seed in(41,43,47,51):
        b,s,f,c,q,setup,a,z,y=fixture(seed,cal_cluster=3);before=b.dumps()
        for method in ('nearest_gain','mahal_gain','shift_gain','shift_supported'):
            t=perf_counter();p=acquire_ood(b,s,f,c,tuple(i%3 for i in range(len(f))),method=method);fit_ms=(perf_counter()-t)*1000;assert p.proof is not None
            t=perf_counter();v=serve_ood_current(b,p.proof,q,max_second_reads=6);elapsed=(perf_counter()-t)*1000;assert v==serve_ood_current(KnowledgeBody.loads(before),p.proof,q,max_second_reads=6)
            t=perf_counter();base=serve_sequential_current(b,p.proof.base,q,max_second_reads=6);base_ms=(perf_counter()-t)*1000;first=serve_sequential_current(b,p.proof.base,q,max_second_reads=0)
            assert all(x==z for x,z in zip(v.serving.rows,first.rows)if not x.second_requested)
            # Controlled query-local large A variation only; no new target
            # fact implied. Verify outside-support candidate excludes B.
            bb=KnowledgeBody.loads(before);j=len(f)+len(c);x=np.full(a.shape[1],.22)
            for k in (0,1):bb.write(witness('sourceA',f'sourceA:{j}',f'ent{j}',x,f'witness:{j}:{k}',labels=s[0].labels,source=f'sourceA:{j}:{k}',revision=1),expected_prior=0)
            shifted=serve_ood_current(bb,p.proof,q,max_second_reads=6);shiftfirst=serve_sequential_current(bb,p.proof.base,q,max_second_reads=0)
            same_first=all(x==z for x,z in zip(shifted.serving.rows,shiftfirst.rows)if not x.second_requested)
            assert same_first
            if method in ('nearest_gain','mahal_gain','shift_supported'):assert not shifted.serving.rows[0].second_requested
            # Held target audit after all query forecasts.
            audit=extract(b,(replace(s[2],packets=s[2].packets[len(f)+len(c):]),));Y=np.asarray([audit.region(s[2].key).point(v.anchor).coordinate for v in q]);P=np.asarray([r.prediction for r in v.serving.rows]);assert before==b.dumps()
            rows.append(dict(seed=seed,method=method,gate_active=p.proof.gate.active,cal_gain=p.proof.gate.cal_gain,cal_random_gain=p.proof.gate.cal_random_gain,second_reads=v.serving.second_calls,prior_second_reads=base.second_calls,source_calls=v.serving.support_calls+v.serving.first_calls+v.serving.second_calls,prior_calls=base.support_calls+base.first_calls+base.second_calls,receipt_bytes=v.serving.receipt_bytes,prior_bytes=base.receipt_bytes,fit_ms=fit_ms,serve_ms=elapsed,prior_serve_ms=base_ms,held_rows=len(q),held_rms=float(np.sqrt(np.mean((P-Y)**2))),first_exact_rows=sum(not r.second_requested for r in v.serving.rows),shifted_first_refused_second=not shifted.serving.rows[0].second_requested,shifted_first_exact=same_first,cold_exact=True,execution_permitted=False))
    return rows

if __name__=='__main__':print(json.dumps(dict(version='goa.hkb-ood-sequential.v1',rows=run()),sort_keys=True,allow_nan=False))
