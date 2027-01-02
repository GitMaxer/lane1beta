"""Actual HKB/Flat calibrated numerical interval observer, no activation."""
import json
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch
from .test_calibrated_interval_observer import current,fixed,progressive,run
from .test_typed_observer_dispatch import neutral
from .test_contrastive_observer import actual
from .typed_observer_dispatch import commit_typed_observer_request
from ..hkb.body import KnowledgeBody,Frame
from ..goa_orange_integration.current_contrastive_set import project_current_contrastive_set
from ziwago.memory import native_role_resonance as rr,native_knowledge_port as port

def bench():
    rows=[];read=KnowledgeBody.read;fw=Frame.wire;reads=[];frames=[]
    def logged(body,p):
        f=read(body,p);reads.append((p,fw(f)));return f
    def wire(f):
        frames.append(f);return fw(f)
    for seed,mode in ((55041,'rank'),(55043,'gap'),(55047,'normalized_gap')):
        b,args=current(seed=seed,mode=mode);raw=b.dumps();det=project_current_contrastive_set(b,**args,engine='union')
        reqs=(fixed(b,args,source_engine='separate'),fixed(b,args),progressive(b,args))
        with actual(seed+100)as(q,a,h,other,weight_sha):
            before=q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint()
            for cue in (h,other):
                results=[]
                with rr.role_session(q,a.bank,source=cue,mode='observe',record_dendrites=False)as published:
                    for req in reqs:
                        commit=commit_typed_observer_request(req);elapsed=[];record=None;signature=None
                        for _ in range(3):
                            reads.clear();frames.clear()
                            with patch.object(KnowledgeBody,'read',logged),patch.object(Frame,'wire',wire):
                                start=perf_counter();x=run(b,req,a,commit);elapsed.append((perf_counter()-start)*1000)
                            sig=(len(reads),len(frames),sum(len(p)+len(w)for p,w in reads),sha256(b''.join(p+w for p,w in reads)).hexdigest())
                            if record is not None:assert record==x and signature==sig
                            record=x;signature=sig;neutral(x)
                            assert x.external_source_calls==sig[0]==sig[1]and x.external_source_bytes==sig[2]
                            z=x.inspection.ranking;assert set(z.guaranteed_numeric_inclusion)<=set(det.candidates)<=set(z.possible)
                            if z.exact_numeric_set:assert z.possible==det.candidates
                        assert x.native.native_c_fingerprint==cue.fingerprint;results.append(x)
                        rows.append(dict(seed=seed,mode=mode,method=x.inspection.actual_source_engine,cue=cue.fingerprint,wire_bytes=len(req.wire),
                            source_calls=sig[0],frame_serializations=sig[1],source_bytes=sig[2],median_ms=median(elapsed),numeric_possible=len(z.possible),
                            guaranteed_numeric=len(z.guaranteed_numeric_inclusion),exact_numeric_set=z.exact_numeric_set,logical_bits=z.logical_bits,
                            trace_bytes=z.trace_bytes,exact_reference_count=len(det.candidates)))
                    assert results[0].inspection.ranking==results[1].inspection.ranking and results[0].inspection.external_proofs==results[1].inspection.external_proofs
                    assert all(x.native==results[0].native for x in results)and not port._SESSION.get().events and not port._SESSION.get().windows
                assert published==[]
            assert before==(q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint())and not a.bank.pages and raw==b.dumps()
    return dict(panels=rows,repeats=3,zero_native_ticks=True,zero_native_dose=True,factual_match_verified=False,exchangeability_verified=False,
        method_totals={m:{k:sum(r[k]for r in rows if r['method']==m)for k in ('source_calls','frame_serializations','source_bytes','median_ms','logical_bits','trace_bytes')}
            for m in ('separate_union','pooled','pooled_round')})
if __name__=='__main__':
    out=bench();p=Path(__file__).with_name('N55_RESULTS.json');p.write_text(json.dumps(out,sort_keys=True,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items()if k!='panels'},indent=2))
