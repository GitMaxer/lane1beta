"""N61 distinct typed current orientation receiver costs vs separate G131."""
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter,process_time
import json
from pytest import MonkeyPatch
from ..goa_orange_integration_review.test_prepared_geometry_batch import instrument
from .test_contrastive_observer import actual
from .test_contextual_progressive_observer import request,run
from .test_multi_orientation_context_observer import setup,requests
from .test_compact_contextual_progressive_observer import parity
from . import typed_observer_dispatch as u
from ziwago.memory import native_role_resonance as rr,native_knowledge_port as port

def bench():
    rows=[]
    for split in (False,True):
        body,c=setup(split=split,seed=61031+int(split));raw=body.dumps()
        sept=tuple(request(body,(z,),'single')for z in c)
        rf,rc,re=requests(body,c)
        paths=(('independent_G131',sept),('G134_full',(rf,)),('G134_compact_reissue',(rc,)),('G134_compact_expand',(re,)))
        commits=tuple(tuple(u.commit_typed_observer_request(r)for r in seq)for _,seq in paths)
        with MonkeyPatch.context()as mp:
            reads,frames,fw=instrument(mp)
            with actual(61051+int(split))as(q,a,h,other,weight_sha):
                stock=q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint()
                for source in (h,other):
                    with rr.role_session(q,a.bank,source=source,mode='observe',record_dendrites=False)as published:
                        expected=None;stats={name:[]for name,_ in paths}
                        for repeat in range(3):
                            vals={}
                            for j in (tuple(range(4))if repeat%2==0 else tuple(reversed(range(4)))):
                                name,seq=paths[j];reads.clear();frames.clear();start=perf_counter();cpu=process_time()
                                out=tuple(run(body,r,a,k)for r,k in zip(seq,commits[j],strict=True))
                                elapsed=(perf_counter()-start)*1000;cpums=(process_time()-cpu)*1000
                                assert all(x.canonical_reissue_matched and x.native.native_c_fingerprint==source.fingerprint and x.physical_ticks_added==0 for x in out)
                                assert all(x.native==out[0].native for x in out)
                                ca=sum(x.external_source_calls for x in out);cb=sum(x.external_source_bytes for x in out)
                                assert ca==len(reads)==len(frames)and cb==sum(len(pk)+len(fw(f))for _,pk,f in reads)
                                plans=tuple((p.ranking,p.model,p.calibration,p.proofs,p.declarations,p.refs,p.dependencies)for x in out for c0 in x.inspection.contexts for p in c0.plans)
                                if expected is None:expected=plans
                                assert plans==expected
                                vals[name]=out;stats[name].append(dict(wall_ms=elapsed,cpu_ms=cpums,calls=ca,bytes=cb,serializations=len(frames),
                                    wire_bytes=sum(len(r.wire)for r in seq),
                                    paid_shared_table_bytes=sum(getattr(x.inspection,'paid_shared_table_bytes',0)for x in out)))
                            x=vals['G134_full'][0];parity(x,vals['G134_compact_reissue'][0]);parity(x,vals['G134_compact_expand'][0])
                            assert all(v.native==x.native for v in vals['independent_G131'])and not port._SESSION.get().events and not port._SESSION.get().windows
                        rows.append(dict(split_residual_sources=split,native_c=source.fingerprint,models=3,plans=6,methods={k:{f:median(z[f]for z in v)for f in v[0]}for k,v in stats.items()}))
                    assert published==[]
                assert stock==(q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint())and not a.bank.pages and body.dumps()==raw
    return dict(panels=rows,repeats=3,component='readout_neutral_only',physical_ticks_added=0,semantic_claim=False,actual_source_acquisition=True,preissued_wire_and_commitment=True)

if __name__=='__main__':
    data=bench();p=Path(__file__).with_name('N61_RESULTS.json');p.write_text(json.dumps(data,sort_keys=True,indent=2)+'\n');print(p,sha256(p.read_bytes()).hexdigest())
