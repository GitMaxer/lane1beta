"""Actual source reissue and shared stock metadata, explicit typed routes only."""
from dataclasses import replace
from types import SimpleNamespace
import pytest
from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode,decode
from ..goa_orange_integration.prepared_geometry_batch import PreparedGeometryBatch
from ..goa_orange_integration.directed_cell_advisory import issue_directed_cell_advisory
from ..goa_orange_integration.progressive_directed_advisory import issue_progressive_directed_advisory
from ..goa_orange_integration_review.test_prepared_geometry_batch import instrument
from ..goa_orange_native.test_role_bridge import fixture as native_fixture
from .test_observer import external as g94_external,call as g94_call
from .test_contrastive_observer import actual,current as contrastive_current,observe as contrastive_observe
from .test_directed_cell_observer import observe as directed_observe
from .test_progressive_directed_observer import observe as progressive_observe
from .union_contrastive_observer import inspect_union_current_contrastive_observer
from .prepared_observer import inspect_prepared_current_observer
from . import typed_observer_dispatch as u
from ziwago.memory import native_role_resonance as rr,native_knowledge_port as port

def fixtures():
    g=g94_external();body,ns,plans,wire=g;memo=PreparedGeometryBatch(body,ns)
    raw=contrastive_current(seed=53021);b,args,w=raw
    calibrated=contrastive_current(seed=53023,groups=13,calibrated=True);bc,ac,wc=calibrated
    out=[
        (body,u.GeometryObserverRequest(ns,plans,wire),lambda a:g94_call(g,a)),
        (body,u.PreparedGeometryObserverRequest(ns,plans,wire,memo),lambda a:inspect_prepared_current_observer(body,namespace=ns,plans=plans,wire=wire,receiver=a,prepared=memo).inspection),
        (b,u.ContrastiveObserverRequest(**args,wire=w),lambda a:contrastive_observe(raw,a)),
        (bc,u.ContrastiveObserverRequest(**ac,wire=wc),lambda a:contrastive_observe(calibrated,a)),
        (bc,u.UnionContrastiveObserverRequest(**ac,wire=wc),lambda a:inspect_union_current_contrastive_observer(bc,**ac,wire=wc,receiver=a))]
    oriented={k:v for k,v in args.items()if k!='query_group'}
    for eng in ('fast','rational'):
        d=oriented|dict(depths=((8,8),)*4,engine=eng);wd=issue_directed_cell_advisory(b,**d).wire
        out.append((b,u.DirectedCellObserverRequest(**d,wire=wd),lambda a,d=d,wd=wd:directed_observe((b,d,wd),a)))
    for eng in ('round','step'):
        p=oriented|dict(budget_bits=128,engine=eng);wp=issue_progressive_directed_advisory(b,**p).wire
        out.append((b,u.ProgressiveObserverRequest(**p,wire=wp),lambda a,p=p,wp=wp:progressive_observe((b,p,wp),a)))
    return out,memo

def neutral(x):
    assert not x.source_authenticated and not x.source_association_verified and not x.factual_match_verified and not x.old_skill_current_positive
    assert x.native_role_lease is None and not x.actual_native_admission and not x.execution_permitted and x.physical_ticks_added==x.readout_changes==0
    assert any('C1_original_selected' in v for v in x.missing)and any('E1_independently_current_distinct_old_skill' in v for v in x.missing)
    if x.native is not None:assert x.native.physical_clock_incarnation is None and x.native.physical_resonance_tick is None and not x.native.source_association_verified

def inspect(body,r,a,commitment=None):return u.inspect_typed_current_observer(body,request=r,commitment=commitment or u.commit_typed_observer_request(r),receiver=a)

def test_actual_real_fresh_flat_all_routes_exact_stock_current_sources(monkeypatch):
    entries,memo=fixtures();reads,frames,fw=instrument(monkeypatch);raw={id(b):b.dumps()for b,_,_ in entries}
    try:
        with actual(53011)as(q,a,h,other,weight_sha):
            before=q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint()
            for cue in (h,other):
                natives=[]
                with rr.role_session(q,a.bank,source=cue,mode='observe',record_dendrites=False)as published:
                    for b,r,stock in entries:
                        reads.clear();frames.clear();x=inspect(b,r,a);neutral(x)
                        assert x.canonical_reissue_matched and x.status=='source_only_or_unaddressed_observer' and x.native.native_c_fingerprint==cue.fingerprint
                        assert x.external_source_calls==len(reads)==len(frames)and x.external_source_bytes==sum(len(p)+len(fw(f))for _,p,f in reads)
                        order=tuple(p for _,p,_ in reads);reads.clear();frames.clear();z=stock(a)
                        assert x.inspection==z and tuple(p for _,p,_ in reads)==order and x.external_source_calls==len(reads)==len(frames)
                        assert x.advisory_sha==z.advisory_sha and x.request_commitment_sha==u.commit_typed_observer_request(r).digest
                        if type(r)is u.PreparedGeometryObserverRequest:assert x.prepared_reuse is not None and x.prepared_reuse.actual_source_bytes==x.external_source_bytes
                        else:assert x.prepared_reuse is None
                        natives.append(x.native)
                    assert all(v==natives[0]for v in natives)
                    assert not port._SESSION.get().events and not port._SESSION.get().windows
                assert published==[]
            assert before==(q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint())and not a.bank.pages
        assert all(b.dumps()==raw[id(b)]for b,_,_ in entries)
    finally:memo.close()

def test_actual_component_existing_stock_window_roles_zap_and_no_new_plan(monkeypatch):
    entries,memo=fixtures();a,refs=native_fixture();lease=a.view.compose(*refs);torch=pytest.importorskip('torch')
    a.owner.chemistry=SimpleNamespace(tick=40,zone_atp=torch.tensor([.9,.05]),zone_ado=torch.zeros(2),phase='awake',s=SimpleNamespace(ach=.1,ne=.1,da=.1,ht=.1));bank=a.bank.fingerprint()
    def forbidden(*a,**kw):raise AssertionError('dispatcher attempted physical scheduling/learning')
    monkeypatch.setattr(port,'local_afferent',forbidden);monkeypatch.setattr(port.Session,'learn_observed',forbidden)
    try:
        with a.open(lease,mode='observe',budget=2,record_dendrites=False)as published:
            with port.knowledge_window(a.owner,torch.ones((1,64)),0)as w:
                with monkeypatch.context()as mk:
                    mk.setattr(a.bank,'plan',forbidden)
                    z=[inspect(b,r,a)for b,r,_ in entries]
                    for x in z:neutral(x);assert x.status=='native_observe_metadata_only'
                assert all(x.native==z[0].native for x in z)
                assert len(z[0].native.role_records)==3 and z[0].native.zap.deferred_roles==('relation',)and z[0].native.zap.active_zones==(0,)
                assert not w.delivered and not w.frame_rows and not w.local_rows
            assert not port._SESSION.get().events and not port._SESSION.get().windows and published==[]
        assert a.owner.chemistry.tick==40 and a.bank.fingerprint()==bank
    finally:memo.close()

def test_cross_kind_version_and_same_version_policy_mismatch_before_native(monkeypatch):
    entries,memo=fixtures();a,refs=native_fixture();lease=a.view.compose(*refs);reads,frames,fw=instrument(monkeypatch)
    def forbidden(*a,**kw):raise AssertionError('unmatched advisory touched native metadata')
    # Patch actual receiver seam in every child. Version mismatch and same
    # version stale proof must fail prior to any of these calls.
    from . import observer,contrastive_observer,directed_cell_observer,progressive_directed_observer
    for m in (observer,contrastive_observer,directed_cell_observer,progressive_directed_observer):monkeypatch.setattr(m,'_receiver',forbidden)
    try:
        with a.open(lease,mode='observe',record_dendrites=False):
            for b,r,_ in entries:
                kind,engine,version=u._request_kind(r)
                for other,rr,_ in entries:
                    if u._request_kind(rr)[2]==version:continue
                    reads.clear();frames.clear();x=inspect(b,replace(r,wire=rr.wire),a);neutral(x)
                    assert x.status=='typed_advisory_version_refused'and not x.canonical_reissue_matched and x.native is None
                    assert not reads and x.external_source_calls==x.external_source_bytes==0
                reads.clear();x=inspect(b,replace(r,wire=b'{'),a);assert x.status=='typed_advisory_version_refused'and not reads
                # Parsed expected version but forged canonical payload must
                # be compared against fresh independent actual reissue.
                doc=decode(r.wire,8<<20);doc['actual_source_calls']+=1
                reads.clear();frames.clear();x=inspect(b,replace(r,wire=encode(doc)),a);neutral(x)
                assert not x.canonical_reissue_matched and x.native is None and len(reads)==len(frames)==x.external_source_calls
                assert x.external_source_bytes==sum(len(p)+len(fw(f))for _,p,f in reads)
            # Same version and wrong engine/depth/plan candidates, but no
            # unwanted metadata. Reviewed exact legacy/union or prepared
            # equivalent wires are intentionally interoperable.
            b,r,_=entries[5];x=inspect(b,replace(r,engine='rational'),a);assert not x.canonical_reissue_matched and x.native is None
            b,r,_=entries[7];x=inspect(b,replace(r,engine='step'),a);assert not x.canonical_reissue_matched and x.native is None
            b,r,_=entries[0];x=inspect(b,replace(r,plans=tuple(reversed(r.plans))),a);assert not x.canonical_reissue_matched and x.native is None
            b,r,_=entries[2];x=inspect(b,replace(r,candidates=tuple(reversed(r.candidates))),a);assert not x.canonical_reissue_matched and x.native is None
            # Exact same legacy wire can deliberately be shared by reviewed
            # compute-equivalent modes, but not under an old typed commitment.
            b,r,_=entries[0];old=u.commit_typed_observer_request(r);reads.clear()
            switched=replace(r,plans=(replace(r.plans[0],engine='scalar' if r.plans[0].engine=='vectorized' else'vectorized'),*r.plans[1:]))
            x=inspect(b,switched,a,old);assert x.status=='typed_advisory_request_refused'and not reads and x.native is None
            b,r,_=entries[3];old=u.commit_typed_observer_request(r);_,union,_=entries[4];reads.clear()
            x=inspect(b,union,a,old);assert x.status=='typed_advisory_request_refused'and not reads and x.native is None
            b,r,_=entries[0];_,prepared,_=entries[1];old=u.commit_typed_observer_request(r);reads.clear()
            x=inspect(b,prepared,a,old);assert x.status=='typed_advisory_request_refused'and not reads
            # Wrong caller type must not fall through to an inferred wire kind.
            b,r,_=entries[2]
            with pytest.raises(ValueError):inspect(b,SimpleNamespace(**r.__dict__),a)
            class Sub(u.ContrastiveObserverRequest):pass
            with pytest.raises(ValueError):inspect(b,Sub(**r.__dict__),a)
            with pytest.raises(ValueError):inspect(b,u.UnionContrastiveObserverRequest(r.proof,r.query,r.candidates,r.wire,11),a)
            b,r,_=entries[5]
            with pytest.raises(ValueError):inspect(b,replace(r,engine='union'),a)
    finally:memo.close()

def test_actual_current_foreign_owner_cold_revision_and_mutation(monkeypatch):
    entries,memo=fixtures();a,refs=native_fixture();lease=a.view.compose(*refs);foreign_a,_=native_fixture();reads,frames,fw=instrument(monkeypatch)
    try:
        with a.open(lease,mode='observe',record_dendrites=False):
            for idx in (0,2,5,7):
                b,r,_=entries[idx];raw=b.dumps();cold=KnowledgeBody.loads(raw)
                reads.clear();x=inspect(cold,r,a);neutral(x);assert x.canonical_reissue_matched and x.native is not None and all(o is cold for o,_,_ in reads)
                f=KnowledgeBody.loads(encode(dict(decode(raw,16<<20),namespace='foreign-n53')))
                reads.clear();x=inspect(f,r,a);neutral(x);assert not x.canonical_reissue_matched and x.native is None and not reads
                x=inspect(b,r,foreign_a);neutral(x);assert x.canonical_reissue_matched and x.native is None and x.status=='native_receiver_refused'
            # Stale numeric memo cannot provide native metadata for another body.
            b,r,_=entries[1];cold=KnowledgeBody.loads(b.dumps());reads.clear()
            with pytest.raises(ValueError):inspect(cold,r,a)
            assert not reads
            # Same-value current source revision changes actual G111/G115 proof.
            b,r,_=entries[5];raw=b.dumps();obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='y:yheld0:0:0')
            b.write(encode(dict(obs,revision=1)),expected_prior=0)
            for i in (2,5,7):
                body,req,_=entries[i];x=inspect(body,req,a);neutral(x);assert not x.canonical_reissue_matched and x.native is None and x.external_source_calls>0
            # Race after a child completed reissue & metadata: outer guard
            # refuses, cannot serialize stale current source/native join.
            b,r,_=entries[0];obs=next(o for op,o in decode(b.dumps(),16<<20)['actions']if op=='write'and o['source']=='a:0')
            orig=u._finish_current_observer
            def mutated(*args,**kw):
                out=orig(*args,**kw);b.write(encode(dict(obs,revision=1)),expected_prior=0);return out
            monkeypatch.setattr(u,'_finish_current_observer',mutated)
            with pytest.raises(ValueError,match='external source changed during typed observer dispatch'):inspect(b,r,a)
    finally:memo.close()

def test_commitment_shape_and_exact_scalar_engine_distinction_no_source_io(monkeypatch):
    entries,memo=fixtures();reads,frames,fw=instrument(monkeypatch)
    try:
        b,r,_=entries[0];old=u.commit_typed_observer_request(r)
        # Exact-equivalent scalar/vectorized choices in legacy G94 can
        # produce an identical canonical output; explicit route does not
        # pretend that old output had bound the new engine request.
        from ..goa_orange_integration.geometry_advisory import issue_geometry_advisory
        p=r.plans[0];switched=replace(r,plans=(replace(p,engine='scalar' if p.engine=='vectorized' else'vectorized'),*r.plans[1:]))
        w=issue_geometry_advisory(b,namespace=r.namespace,plans=switched.plans).wire
        assert w==r.wire and u.commit_typed_observer_request(switched)!=old
        reads.clear();frames.clear()
        assert u.commit_typed_observer_request(replace(r,max_reads=4000))!=old and not reads
        with pytest.raises(ValueError):u.commit_typed_observer_request(replace(r,plans=(replace(p,precision=(1,)*100_001),*r.plans[1:])))
        b,r,_=entries[5]
        with pytest.raises(ValueError):u.commit_typed_observer_request(replace(r,depths=((1,)*100_000,)*4))
        with pytest.raises(ValueError):u.commit_typed_observer_request(replace(r,exact_anchors=('a',)*100_000))
        assert not reads
    finally:memo.close()
