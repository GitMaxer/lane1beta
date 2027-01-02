"""G134 distinct model contexts: exact shared source, separate computations."""
from dataclasses import replace
from types import SimpleNamespace
import pytest
from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode,decode
from ..goa_orange_integration.test_current_contrastive_atlas import fixture
from ..goa_orange_integration.test_multi_orientation_progressive_context import setup as root_setup
from ..goa_orange_integration.test_multi_calibrated_progressive_context import setup as same_setup
from ..goa_orange_integration.current_contrastive_atlas import fit_current_contrastive
from ..goa_orange_integration.current_contrastive_set import calibrate_current_contrastive_set
from ..goa_orange_integration.batch_current_progressive_set import ProgressiveSetRequest
from ..goa_orange_integration.multi_calibrated_progressive_context import CalibratedProgressiveContext
from ..goa_orange_integration.contextual_progressive_advisory import issue_contextual_progressive_advisory
from ..goa_orange_integration.compact_contextual_progressive_advisory import pack_contextual_progressive_advisory,unpack_contextual_progressive_advisory
from ..goa_orange_integration_review.test_prepared_geometry_batch import instrument
from ..goa_orange_native.test_role_bridge import fixture as native_fixture
from .test_observer import external as g94_external,call as g94_call
from .test_contrastive_observer import actual
from .test_contextual_progressive_observer import request,run
from .test_compact_contextual_progressive_observer import compact_req,parity
from .test_typed_observer_dispatch import neutral
from . import typed_observer_dispatch as u,contextual_progressive_observer as co
from ziwago.memory import native_role_resonance as rr,native_knowledge_port as port

def setup(split=False,seed=61021):
    b,s,F,C,x,y,p=fixture(seed=seed,groups=20)
    plans=(ProgressiveSetRequest(x[0],y[:4],18,64),ProgressiveSetRequest(x[4],y[4:],19,32))
    ctx=[]
    for i,(mode,cal)in enumerate(zip(('raw_diagonal','cross_diagonal','cross_full'),('rank','gap','normalized_gap'))):
        m=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C[:12],mode=mode,regs=(.01,)).proof
        residual=C[12:]if not split else C[12:28]if i==0 else C[28:]
        proof=calibrate_current_contrastive_set(b,orientation=m,residual=residual,mode=cal,risk=(1,3)if split else(1,10),engine='union').proof
        assert proof is not None
        ctx.append(CalibratedProgressiveContext(mode,proof,plans))
    return b,tuple(ctx)

def requests(b,c):
    rf=request(b,c,'multi_orientation');rc=compact_req(b,c,'multi_orientation')
    return rf,rc,replace(rc,verification_mode='expand_compare')

def test_actual_fresh_flat_distinct_models_exact_current_source_and_full_compact(monkeypatch):
    b,c=root_setup();raw=b.dumps();old=g94_external()
    independent=tuple(request(b,(z,),'single')for z in c);rs=requests(b,c)
    doc=decode(rs[0].wire,8<<20)
    assert doc['source_sharing']['models_derived']==doc['source_sharing']['residual_rank_batches']==3
    assert doc['source_sharing']['derived_coefficient_bytes']==256 and doc['source_sharing']['shared_model_calls']==72
    for row,r in zip(doc['contexts'],independent,strict=True):
        base=decode(r.wire,8<<20)['contexts'][0]
        assert [p['receipt']for p in row['plans']]==[p['receipt']for p in base['plans']]
        assert row['standalone_equivalent_source_calls']==decode(r.wire,8<<20)['actual_source_calls']
    assert unpack_contextual_progressive_advisory(rs[1].wire)==rs[0].wire
    reads,frames,fw=instrument(monkeypatch)
    with actual(61011)as(q,a,h,other,weight_sha):
        stock=q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint()
        for source in (h,other):
            with rr.role_session(q,a.bank,source=source,mode='observe',record_dendrites=False)as published:
                n=g94_call(old,a).native
                results=[]
                for r in rs:
                    reads.clear();frames.clear();x=run(b,r,a);neutral(x);results.append(x)
                    assert x.canonical_reissue_matched and x.native==n and x.native.native_c_fingerprint==source.fingerprint
                    assert x.external_source_calls==len(reads)==len(frames)==154 and x.external_source_bytes==sum(len(pk)+len(fw(f))for _,pk,f in reads)
                    assert x.inspection.standalone_equivalent_source_calls==462 and x.inspection.standalone_plan_source_calls==894
                    assert len({z.model_sha for z in x.inspection.contexts})==3 and all(z.residual_ranks_recomputed for z in x.inspection.contexts)
                    assert len({p.model.binding_sha for z in x.inspection.contexts for p in z.plans})==3
                parity(results[0],results[1]);parity(results[0],results[2])
                assert not port._SESSION.get().events and not port._SESSION.get().windows
            assert published==[]
        assert stock==(q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint())and not a.bank.pages and raw==b.dumps()

def test_distinct_local_model_stale_residual_revision_and_current_component_metadata(monkeypatch):
    b,c=setup(split=True);raw=b.dumps();rs=requests(b,c);old=g94_external()
    a,refs=native_fixture();lease=a.view.compose(*refs);torch=pytest.importorskip('torch')
    a.owner.chemistry=SimpleNamespace(tick=40,zone_atp=torch.tensor([.9,.05]),zone_ado=torch.zeros(2),phase='awake',s=SimpleNamespace(ach=.1,ne=.1,da=.1,ht=.1));bank=a.bank.fingerprint()
    reads,frames,fw=instrument(monkeypatch)
    def forbidden(*a,**kw):raise AssertionError('attempted native delivery')
    monkeypatch.setattr(port,'local_afferent',forbidden);monkeypatch.setattr(port.Session,'learn_observed',forbidden)
    with a.open(lease,mode='observe',budget=2,record_dendrites=False)as published:
        with port.knowledge_window(a.owner,torch.ones((1,64)),0)as w:
            x,y,z=(run(b,r,a)for r in rs);parity(x,y);parity(x,z)
            assert y.native==g94_call(old,a).native and len(y.native.role_records)==3 and y.native.zap.deferred_roles==('relation',)
            cold=KnowledgeBody.loads(raw)
            for r,expected in zip(rs,(x,y,z),strict=True):
                reads.clear();assert run(cold,r,a)==expected and all(o is cold for o,_,_ in reads)
            monkeypatch.setattr(co,'_receiver',forbidden)
            wrong=replace(c[0].proof.orientation,selection_mrr=c[0].proof.orientation.selection_mrr+.01)
            bad=(replace(c[0],proof=replace(c[0].proof,orientation=wrong)),*c[1:])
            for r in rs:
                v=run(b,replace(r,contexts=bad),a);assert not v.canonical_reissue_matched and v.native is None
            for r in requests(b,bad):
                v=run(b,r,a);assert v.canonical_reissue_matched and v.native is None
                assert v.inspection.contexts[0].status=='stale_or_unqualified_model' and not v.inspection.contexts[0].residual_ranks_recomputed
                assert all(p.ranking is None and p.model is None and p.calibration is None for p in v.inspection.contexts[0].plans)
                def exact_plans(z):return tuple((p.declarations,p.proofs,p.refs,p.model,p.calibration,p.ranking,p.dependencies)for ctx in z.inspection.contexts[1:]for p in ctx.plans)
                assert exact_plans(v)==exact_plans(x)
            # Revision of one distinct residual source invalidates only its
            # calibration, all other current models/sets remain exact.
            obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='y:a9:0:0')
            b.write(encode(dict(obs,revision=1)),expected_prior=0)
            for r in requests(b,c):
                v=run(b,r,a);assert v.canonical_reissue_matched and v.native is None
                assert v.inspection.contexts[0].status=='stale_or_unqualified_residual' and all(p.ranking is None for p in v.inspection.contexts[0].plans)
                assert tuple(p.ranking for ctx in v.inspection.contexts[1:]for p in ctx.plans)==tuple(p.ranking for ctx in x.inspection.contexts[1:]for p in ctx.plans)
            # A common FIT/SEL source revision invalidates every orientation.
            obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='y:a0:0:0')
            b.write(encode(dict(obs,revision=1)),expected_prior=0)
            for r in requests(b,c):
                v=run(b,r,a);assert v.canonical_reissue_matched and v.native is None
                assert v.external_status=='stale_or_unqualified_model' and v.external_source_calls==72
                assert all(ctx.status=='stale_or_unqualified_model'and all(p.ranking is None for p in ctx.plans)for ctx in v.inspection.contexts)
            assert not w.delivered and not w.frame_rows and not w.local_rows
        assert not port._SESSION.get().events and not port._SESSION.get().windows and published==[]
    assert a.owner.chemistry.tick==40 and a.bank.fingerprint()==bank

def test_same_model_family_control_and_distinct_support_refusals(monkeypatch):
    b,c=same_setup();same=request(b,c,'multi');family=request(b,c,'multi_orientation')
    d,v=decode(same.wire,8<<20),decode(family.wire,8<<20)
    assert d['contexts']==v['contexts']and d['actual_source_calls']==v['actual_source_calls']
    assert v['source_sharing']['models_derived']==v['source_sharing']['residual_rank_batches']==1
    # Same-model multi and family are explicitly separate requests even if
    # all numerical receipts agree; raw commitment retains engine selection.
    a,refs=native_fixture();lease=a.view.compose(*refs);reads,frames,fw=instrument(monkeypatch)
    def forbidden(*a,**kw):raise AssertionError('unmatched advisory touched native metadata')
    monkeypatch.setattr(co,'_receiver',forbidden)
    with a.open(lease,mode='observe',record_dendrites=False):
        reads.clear();x=run(b,family,a,u.commit_typed_observer_request(same));assert x.status=='typed_advisory_request_refused'and not reads
    b,c=root_setup();r=request(b,c,'multi_orientation')
    with a.open(lease,mode='observe',record_dendrites=False):
        # Distinct models are not accepted by old same-orientation engine.
        reads.clear()
        with pytest.raises(ValueError,match='identical current orientation'):request(b,c,'multi')
        assert not reads
        invalid=(*c[:-1],replace(c[-1],proof=replace(c[-1].proof,orientation=replace(c[-1].proof.orientation,fit=c[-1].proof.orientation.fit[:-1]))))
        reads.clear()
        with pytest.raises(ValueError,match='identical typed FIT/SEL'):request(b,invalid,'multi_orientation')
        assert not reads
        with pytest.raises(ValueError,match='identical typed FIT/SEL'):u.commit_typed_observer_request(replace(r,contexts=invalid))
        assert not reads
        foreign=KnowledgeBody.loads(encode(dict(decode(b.dumps(),16<<20),namespace='foreign-n61')))
        for req in requests(b,c):
            reads.clear();x=run(foreign,req,a);assert not x.canonical_reissue_matched and x.native is None and not [z for z in reads if z[0]is foreign]
        for req in (request(b,c,'multi_orientation',max_reads=1),compact_req(b,c,'multi_orientation',max_reads=1)):
            reads.clear();x=run(b,req,a);assert x.canonical_reissue_matched and x.native is None and not reads

def test_independent_family_model_compute_counts_and_residual_identity_tamper(monkeypatch):
    b,c=root_setup();r=request(b,c,'multi_orientation');a,refs=native_fixture();lease=a.view.compose(*refs)
    stock=co.issue_contextual_progressive_advisory
    def forbidden(*a,**kw):raise AssertionError('tamper reached stock receiver')
    monkeypatch.setattr(co,'_receiver',forbidden)
    with a.open(lease,mode='observe',record_dendrites=False):
        for mut in (
            lambda d:d['source_sharing'].__setitem__('models_derived',1),
            lambda d:d['source_sharing'].__setitem__('derived_coefficient_bytes',1),
            lambda d:d['source_sharing'].__setitem__('residual_rank_batches',1),
            lambda d:d['contexts'][1].__setitem__('residual_ranks_recomputed',False),
            lambda d:d['contexts'][1]['plans'][0]['receipt']['model'].__setitem__('binding',d['contexts'][0]['requested_model']),
        ):
            d=decode(r.wire,8<<20);mut(d);bad=encode(d)
            monkeypatch.setattr(co,'issue_contextual_progressive_advisory',lambda *a,**kw:replace(stock(*a,**kw),wire=bad))
            with pytest.raises(ValueError):run(b,replace(r,wire=bad),a)

def test_independent_exact_coefficient_shape_even_all_models_stale():
    b,c=root_setup();r=request(b,c,'multi_orientation');d=decode(r.wire,8<<20)
    # Source arithmetic can be self-consistent yet claim an extra common
    # acquisition. The exact canonical FIT/SEL inventory bound catches it.
    d['source_sharing']['shared_model_calls']+=1;d['actual_source_calls']+=1
    with pytest.raises(ValueError,match='common typed model acquisition'):
        co._validate(b,d,c,'multi_orientation',4096)
    raw=b.dumps();obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='y:a0:0:0')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    d=decode(request(b,c,'multi_orientation').wire,8<<20)
    assert d['status']=='stale_or_unqualified_model' and d['source_sharing']['derived_coefficient_bytes']==256
    assert co._validate(b,d,c,'multi_orientation',4096)[1]is False
    d['source_sharing']['derived_coefficient_bytes']+=8
    with pytest.raises(ValueError,match='independent context model coefficient'):
        co._validate(b,d,c,'multi_orientation',4096)
