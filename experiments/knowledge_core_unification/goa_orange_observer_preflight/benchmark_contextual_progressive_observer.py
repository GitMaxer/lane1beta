"""N59 matched current per-plan/one-context/multi-context observer comparison."""
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter,process_time
import json
from pytest import MonkeyPatch
from ..goa_orange_integration.test_multi_calibrated_progressive_context import setup
from ..goa_orange_integration.calibrated_interval_advisory import issue_calibrated_progressive_advisory
from ..goa_orange_integration_review.test_prepared_geometry_batch import instrument
from .test_contrastive_observer import actual
from .test_contextual_progressive_observer import request,run
from . import typed_observer_dispatch as u
from ziwago.memory import native_role_resonance as rr,native_knowledge_port as port

def bench():
    rows=[]
    for split in (False,True):
        body,ctx=setup(split=split);raw=body.dumps()
        separate=[]
        for c in ctx:
            for q in c.requests:
                kw=dict(proof=c.proof,query=q.query,candidates=q.candidates,query_group=q.query_group,budget_bits=q.budget_bits,
                    policy=q.policy,round_width=q.round_width,max_depth=q.max_depth,stop_when_converged=q.stop_when_converged)
                w=issue_calibrated_progressive_advisory(body,**kw).wire
                separate.append(u.CalibratedProgressiveObserverRequest(**kw,wire=w))
        groups=tuple(request(body,(c,),'single')for c in ctx);multi=(request(body,ctx),)
        paths=(('separate_G123',tuple(separate)),('separate_G131',groups),('G132_multi',multi))
        commits=tuple(tuple(u.commit_typed_observer_request(r)for r in req)for _,req in paths)
        with MonkeyPatch.context()as mp:
            reads,frames,fw=instrument(mp)
            with actual(59021+int(split))as(q,a,h,other,weight_sha):
                stock=q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint()
                for source in (h,other):
                    with rr.role_session(q,a.bank,source=source,mode='observe',record_dendrites=False)as published:
                        expected=None;stats={name:[]for name,_ in paths}
                        for repeat in range(3):
                            for j in (tuple(range(3))if repeat%2==0 else tuple(reversed(range(3)))):
                                name,reqs=paths[j];reads.clear();frames.clear();start=perf_counter();cpu=process_time()
                                out=tuple(run(body,r,a,c)for r,c in zip(reqs,commits[j],strict=True))
                                elapsed=(perf_counter()-start)*1000;cpu=(process_time()-cpu)*1000
                                assert all(x.canonical_reissue_matched and x.native.native_c_fingerprint==source.fingerprint and x.physical_ticks_added==0 for x in out)
                                assert all(x.native==out[0].native for x in out)
                                actual_calls=sum(x.external_source_calls for x in out);actual_bytes=sum(x.external_source_bytes for x in out)
                                assert actual_calls==len(reads)==len(frames)and actual_bytes==sum(len(pk)+len(fw(f))for _,pk,f in reads)
                                plans=tuple(x.inspection.ranking for x in out)if j==0 else tuple(p.ranking for x in out for c in x.inspection.contexts for p in c.plans)
                                canon=tuple(asdict(p)for p in plans)
                                if expected is None:expected=canon
                                assert canon==expected and not port._SESSION.get().events and not port._SESSION.get().windows
                                stats[name].append(dict(wall_ms=elapsed,cpu_ms=cpu,calls=actual_calls,bytes=actual_bytes,serializations=len(frames),
                                    wire_bytes=sum(len(r.wire)for r in reqs),raw_reads=sum(f.inspected for _,_,f in reads)))
                        rows.append(dict(split_residual_sources=split,native_c=source.fingerprint,plans=6,methods={k:{f:median(z[f]for z in v)for f in v[0]}for k,v in stats.items()}))
                    assert published==[]
                assert stock==(q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint())and not a.bank.pages and body.dumps()==raw
    return dict(panels=rows,repeats=3,component='readout_neutral_only',physical_ticks_added=0,semantic_claim=False)

if __name__=='__main__':
    data=bench();p=Path(__file__).with_name('N59_RESULTS.json');p.write_text(json.dumps(data,sort_keys=True,indent=2)+'\n');print(p,sha256(p.read_bytes()).hexdigest())
