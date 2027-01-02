"""N50 exact union vs legacy end-to-end live metadata observation latency."""
from json import dumps
from statistics import median
from time import perf_counter
from unittest.mock import patch
from ..hkb.body import KnowledgeBody,Frame
from ..goa_orange_integration.test_current_contrastive_atlas import fixture
from ..goa_orange_integration.current_contrastive_atlas import fit_current_contrastive
from ..goa_orange_integration import current_contrastive_set as sets
from ..goa_orange_integration.contrastive_geometry_advisory import issue_contrastive_advisory
from .test_contrastive_observer import actual
from .contrastive_observer import inspect_current_contrastive_observer
from .union_contrastive_observer import inspect_union_current_contrastive_observer
from ziwago.memory import native_role_resonance as rr,native_knowledge_port as port


def measure(fun):
    rd=KnowledgeBody.read;fw=Frame.wire;engine=sets.union_rank_current_contrastive;reads=[];frames=[];routes=[]
    def read(owner,packet,*a,**kw):
        x=rd(owner,packet,*a,**kw);reads.append(packet);return x
    def wire(self,*a,**kw):
        out=fw(self,*a,**kw);frames.append(len(out));return out
    def invoked(*a,**kw):
        x=engine(*a,**kw);routes.append(x.engine);return x
    with patch.object(KnowledgeBody,'read',read),patch.object(Frame,'wire',wire),patch.object(sets,'union_rank_current_contrastive',invoked):
        t=perf_counter();x=fun();elapsed=(perf_counter()-t)*1000
    return x,elapsed,(len(reads),len(frames),sum(map(len,reads))+sum(frames),tuple(reads)),tuple(routes)


def run():
    rows=[]
    for seed in (50041,50043,50047):
        with actual(seed)as(q,a,h,other,weight_sha):
            clock=q.chemistry.tick,q.moe_cortex.global_clock_tick;bank=a.bank.fingerprint();weights=weight_sha(q)
            for d,groups in ((2,13),(4,17),(8,20)):
                b,s,F,C,x,y,p=fixture(seed=seed+d,d=d,groups=groups);raw=b.dumps();ns=b._owner.namespace
                model=fit_current_contrastive(b,namespace=ns,specs=s,fit=F,select=C[:12],mode='cross_diagonal',regs=(.01,)).proof
                cal=sets.calibrate_current_contrastive_set(b,orientation=model,residual=C[12:],mode='rank')
                assert cal.proof is not None and sets.calibrate_current_contrastive_set(b,orientation=model,residual=C[12:],mode='rank',engine='union')==cal
                for i,source in enumerate((h,other)):
                    args=dict(proof=cal.proof,query=x[4*i],candidates=y[4*i:4*i+4],query_group=groups-2+i)
                    adv=issue_contrastive_advisory(b,**args);assert issue_contrastive_advisory(b,**args,engine='union')==adv
                    wire=adv.wire;clone=KnowledgeBody.loads(raw)
                    with rr.role_session(q,a.bank,source=source,mode='observe',record_dendrites=False):
                        def legacy(body=b):return inspect_current_contrastive_observer(body,**args,wire=wire,receiver=a)
                        def union(body=b):return inspect_union_current_contrastive_observer(body,**args,wire=wire,receiver=a)
                        cold=union(clone);legacy_ms=[];union_ms=[];counts=[];engines=[]
                        for j in range(3):
                            if j%2:
                                u,um,uc,ue=measure(union);l,lm,lc,le=measure(legacy)
                            else:
                                l,lm,lc,le=measure(legacy);u,um,uc,ue=measure(union)
                            assert u==l==cold and u.native.native_c_fingerprint==source.fingerprint and u.native.zap is None and not u.native.role_records
                            assert not u.execution_permitted and not u.actual_native_admission and u.physical_ticks_added==0
                            assert lc==uc and lc[0]==lc[1]==u.external_source_calls and lc[2]==u.external_source_bytes
                            assert le==() and ue==('union',)
                            legacy_ms.append(lm);union_ms.append(um);counts.append(lc[:3]);engines.extend(ue)
                        assert len(set(counts))==1 and not port._SESSION.get().windows and not port._SESSION.get().events
                    rows.append(dict(owner_seed=seed,facets=d,declared_groups=groups,held_group=args['query_group'],incoming_context=i,repeats=3,wire_bytes=len(wire),
                        status=u.external_status,actual_source_calls=lc[0],frame_serializations=lc[1],actual_source_bytes=lc[2],actual_union_engine_calls=len(engines),
                        legacy_median_ms=median(legacy_ms),union_median_ms=median(union_ms)))
                assert b.dumps()==raw
            assert (q.chemistry.tick,q.moe_cortex.global_clock_tick)==clock and a.bank.fingerprint()==bank and weight_sha(q)==weights and not a.bank.pages
    return dict(rows=rows,exact_complete_observer_results=sum(x['repeats']for x in rows),exact_cold_observer_results=len(rows),actual_physical_ticks=0,
                caveat='9 actual authored HKB worlds, each two held declared independent groups, 18 repeated contexts on three actual fresh small Flat owners with two caller-provided synthetic C codes. Existing stock observe scope only; no physical windows/deliveries/events/training. Timed alternating3 repeats both union vs legacy N49 independently reissue canonical external proof and inspect actual stock metadata. Actual read/Frame.wire/order and union engine path instrumented. No source/identity/native authority, no semantic or real human actor generalization claim.')


if __name__=='__main__':print(dumps(run(),indent=2))
