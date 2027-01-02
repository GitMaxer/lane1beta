"""Reproducible controlled nonzero external/native C confusion cross-product."""
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch
import json
from .test_nonzero_cue_boundary import world,plans_for,request,run,assert_actual_g94_proofs,native_values,cue_hash,neutral
from ...hkb.body import KnowledgeBody,Frame
from ...hkb.contract import decode,encode
from ...goa_orange_observer_preflight.test_contrastive_observer import actual
from ...goa_orange_observer_preflight.typed_observer_dispatch import commit_typed_observer_request
from ziwago.memory import native_role_resonance as rr,native_knowledge_port as port
from ziwago.memory.native_knowledge_core import digest

def run_benchmark():
    rows=[];read=KnowledgeBody.read;fw=Frame.wire;reads=[];frames=[]
    def logged(body,p):
        f=read(body,p);reads.append((body,p,f));return f
    def wire(f):
        frames.append(f);return fw(f)
    for seed in (54041,54043,54047):
        b=world(seed);raw=b.dumps()
        with actual(seed+100)as(q,a,h,other,weight_sha):
            before=q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint()
            vals=(native_values(h),native_values(other));reqs=tuple(request(b,plans_for(b,v))for v in vals)
            commits=tuple(commit_typed_observer_request(r)for r in reqs);assert commits[0]!=commits[1]
            docs=tuple(decode(r.wire,8<<20)for r in reqs)
            gsig=tuple(sha256(encode(tuple((z['shared_score'],z['independent_score'],z['cell_sha'])for z in d['results']))).hexdigest()for d in docs)
            assert gsig[0]==gsig[1]
            for ni,source in enumerate((h,other)):
                with rr.role_session(q,a.bank,source=source,mode='observe',record_dendrites=False)as published:
                    natives=[]
                    for ei,(v,r,c,d)in enumerate(zip(vals,reqs,commits,docs,strict=True)):
                        elapsed=[];out=None
                        for _ in range(3):
                            reads.clear();frames.clear()
                            with patch.object(KnowledgeBody,'read',logged),patch.object(Frame,'wire',wire):
                                start=perf_counter();x=run(b,r,a,c);elapsed.append((perf_counter()-start)*1000)
                            neutral(x);assert_actual_g94_proofs(b,r,x,reads,frames,fw)
                            if out is not None:assert out==x
                            out=x
                        assert x.native.native_c_fingerprint==source.fingerprint and x.inspection.external_declared[0].external_cue64_sha==cue_hash(v)
                        assert (digest(v)==source.fingerprint)==(ni==ei) and cue_hash(v)!=source.fingerprint
                        natives.append(x.native)
                        rows.append(dict(seed=seed,native_context=ni,external_context=ei,raw_float32_equal=(ni==ei),
                            external_cue64_json_sha=cue_hash(v),external_cue64_raw_float32_sha=digest(v),native_c_sha=x.native.native_c_fingerprint,
                            geometry_signature=gsig[ei],advisory_sha=x.advisory_sha,commitment=c.digest,diagnostic=x.diagnostic_binding_sha,
                            query_sha=[z['query']for z in d['declared_queries']],frame_sha=[z['frame']for z in d['source_proofs']],
                            source_calls=x.external_source_calls,source_bytes=x.external_source_bytes,wire_bytes=len(r.wire),median_ms=median(elapsed)))
                    assert natives[0]==natives[1]and not port._SESSION.get().events and not port._SESSION.get().windows
                assert published==[]
            assert before==(q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint())and not a.bank.pages and raw==b.dumps()
    return dict(panels=rows,repeats=3,zero_native_ticks=True,zero_native_dose=True,source_authenticated=False,semantic_match_verified=False,
        total_calls=sum(r['source_calls']for r in rows),total_bytes=sum(r['source_bytes']for r in rows),sum_panel_medians_ms=sum(r['median_ms']for r in rows))

if __name__=='__main__':
    out=run_benchmark();p=Path(__file__).with_name('RESULTS.json');p.write_text(json.dumps(out,sort_keys=True,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items()if k!='panels'},indent=2))
