"""N48 exact G94 and N46 end-to-end warm opt-in, actual current reads."""
from json import dumps
from statistics import median
from time import perf_counter
from unittest.mock import patch
from ..hkb.body import KnowledgeBody,Frame
from ..hkb.contract import decode,encode
from ..goa_orange_observer_preflight.observer import inspect_current_observer
from ..goa_orange_observer_preflight.prepared_observer import inspect_prepared_current_observer
from ..goa_orange_observer_preflight.test_prepared_observer import actual
from ziwago.memory import native_role_resonance as rr,native_knowledge_port as port
from .benchmark_prepared_geometry_batch import fixture
from .geometry_advisory import issue_geometry_advisory,verify_geometry_advisory
from .prepared_geometry_batch import PreparedGeometryBatch
from .prepared_geometry_advisory import issue_prepared_geometry_advisory,verify_prepared_geometry_advisory


def measure(fun):
    stock_read=KnowledgeBody.read;stock_wire=Frame.wire;reads=[];frames=[]
    # Counting Frame.wire WITHOUT calling it again during timing. Read
    # trace only needs actual canonical packet order, not another wire.
    def read(owner,packet,*a,**kw):
        x=stock_read(owner,packet,*a,**kw);reads.append(packet);return x
    def wire(self,*a,**kw):
        out=stock_wire(self,*a,**kw);frames.append(len(out));return out
    with patch.object(KnowledgeBody,'read',read),patch.object(Frame,'wire',wire):
        t=perf_counter();x=fun();ms=(perf_counter()-t)*1000
    return x,ms,(len(reads),len(frames),sum(map(len,reads))+sum(frames),tuple(reads))


def run():
    rows=[]
    for seed in (48021,48023,48027):
        with actual(seed)as(q,a,h,other,weight_sha):
            clock=q.chemistry.tick,q.moe_cortex.global_clock_tick;bank=a.bank.fingerprint();weights=weight_sha(q)
            with rr.role_session(q,a.bank,source=h,mode='observe',record_dendrites=False):
                for d in (8,32,64):
                    for n,planes in ((12,64),(32,256)):
                        b,plans=fixture(seed,d,n,planes);raw=b.dumps();ns=b._owner.namespace;m=PreparedGeometryBatch(b,ns)
                        prime,prime_ms,cprime=measure(lambda:issue_prepared_geometry_advisory(b,namespace=ns,plans=plans,prepared=m))
                        assert prime.reuse.numeric_computations==4 and prime.reuse.cached_plans==4
                        wire=prime.advisory.wire
                        cold=KnowledgeBody.loads(raw);coldmemo=PreparedGeometryBatch(cold,ns)
                        cold_now=issue_prepared_geometry_advisory(cold,namespace=ns,plans=plans,prepared=coldmemo)
                        assert cold_now.advisory==prime.advisory and cold_now.reuse.numeric_hits==0
                        coldmemo.close()
                        verify_fresh_ms=[];verify_hit_ms=[];observe_fresh_ms=[];observe_hit_ms=[]
                        def fresh_verify():return verify_geometry_advisory(b,namespace=ns,plans=plans,wire=wire)
                        def warm_verify():return verify_prepared_geometry_advisory(b,namespace=ns,plans=plans,wire=wire,prepared=m)
                        def fresh_observe():return inspect_current_observer(b,namespace=ns,plans=plans,wire=wire,receiver=a)
                        def warm_observe():return inspect_prepared_current_observer(b,namespace=ns,plans=plans,wire=wire,receiver=a,prepared=m)
                        for j in range(3):
                            if j%2:
                                v,vm,vc=measure(warm_verify);f,fm,fc=measure(fresh_verify)
                                y,ym,yc=measure(warm_observe);x,xm,xc=measure(fresh_observe)
                            else:
                                f,fm,fc=measure(fresh_verify);v,vm,vc=measure(warm_verify)
                                x,xm,xc=measure(fresh_observe);y,ym,yc=measure(warm_observe)
                            assert v.matched and v.advisory==f==prime.advisory and v.reuse.numeric_hits==4
                            assert y.inspection==x and y.reuse.numeric_hits==4 and x.status=='source_only_or_unaddressed_observer'
                            assert x.native.native_c_fingerprint==h.fingerprint and x.native.zap is None and x.native.physical_resonance_tick is None
                            assert not x.execution_permitted and not x.actual_native_admission and x.physical_ticks_added==0
                            assert fc==vc==xc==yc==cprime
                            assert fc[:3]==(prime.reuse.actual_source_calls,prime.reuse.frame_serializations,prime.reuse.actual_source_bytes)
                            verify_fresh_ms.append(fm);verify_hit_ms.append(vm);observe_fresh_ms.append(xm);observe_hit_ms.append(ym)
                        assert b.dumps()==raw and not port._SESSION.get().windows and not port._SESSION.get().events
                        # Same-value current source revision. Old wire refuses
                        # after actual reads; affected plans recompute, other
                        # exact dependencies reuse; no native metadata on stale.
                        obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='e004:0')
                        b.write(encode(dict(obs,revision=1)),expected_prior=0)
                        stale=verify_prepared_geometry_advisory(b,namespace=ns,plans=plans,wire=wire,prepared=m)
                        assert not stale.matched and stale.advisory is None and stale.reuse.numeric_computations==3 and stale.reuse.numeric_hits==1
                        blocked=inspect_prepared_current_observer(b,namespace=ns,plans=plans,wire=wire,receiver=a,prepared=m)
                        assert blocked.inspection.status=='external_advisory_stale_or_altered'and blocked.inspection.native is None
                        fresh=issue_geometry_advisory(b,namespace=ns,plans=plans);new=issue_prepared_geometry_advisory(b,namespace=ns,plans=plans,prepared=m)
                        assert fresh==new.advisory and new.reuse.numeric_hits==4
                        rows.append(dict(seed=seed,facets=d,candidates=n,planes=planes,repeats=3,wire_bytes=len(wire),actual_source_calls=fc[0],frame_serializations=fc[1],actual_source_bytes=fc[2],
                            cache_bytes_proxy=prime.reuse.cached_bytes_proxy,prime_ms=prime_ms,verify_fresh_median_ms=median(verify_fresh_ms),verify_prepared_median_ms=median(verify_hit_ms),
                            observer_fresh_median_ms=median(observe_fresh_ms),observer_prepared_median_ms=median(observe_hit_ms),revision_hits=stale.reuse.numeric_hits,revision_computations=stale.reuse.numeric_computations))
                        m.close()
            assert (q.chemistry.tick,q.moe_cortex.global_clock_tick)==clock and a.bank.fingerprint()==bank and weight_sha(q)==weights and not a.bank.pages
    return dict(rows=rows,exact_wire_verifications=sum(x['repeats']for x in rows),exact_observer_inspections=sum(x['repeats']for x in rows),exact_full_batch_plan_results=sum(x['repeats']*4 for x in rows),exact_observer_advisory_plan_summaries=sum(x['repeats']*4 for x in rows),physical_ticks_added=0,
                caveat='18 authored distinct current HKB worlds, three real fresh Flat owners with caller-supplied source-only C in actual already-open observe scopes, no physical windows/deliveries/learning. Three alternating measured repeats per arm, exact cold and revision outside timing. Actual read and Frame.wire count/bytes instrumented once, same native metadata; cache bytes proxy not RSS. No source or native authority.')


if __name__=='__main__':print(dumps(run(),indent=2))
