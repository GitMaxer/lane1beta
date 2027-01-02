"""Actual G131/G132 current HKB and stock metadata only, zero delivery."""
from dataclasses import replace
from types import SimpleNamespace
import pytest
from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode,decode
from ..goa_orange_integration.test_multi_calibrated_progressive_context import setup
from ..goa_orange_integration.contextual_progressive_advisory import issue_contextual_progressive_advisory
from ..goa_orange_integration.calibrated_interval_advisory import issue_calibrated_progressive_advisory
from ..goa_orange_integration_review.test_prepared_geometry_batch import instrument
from ..goa_orange_native.test_role_bridge import fixture as native_fixture
from .test_observer import external as g94_external,call as g94_call
from .test_contrastive_observer import actual
from .test_typed_observer_dispatch import neutral
from . import typed_observer_dispatch as u,contextual_progressive_observer as co
from ziwago.memory import native_role_resonance as rr,native_knowledge_port as port

def request(b,c,engine='multi',max_reads=4096):
    return u.ContextualProgressiveObserverRequest(c,issue_contextual_progressive_advisory(b,contexts=c,engine=engine,max_reads=max_reads).wire,engine,max_reads)

def run(b,r,a,commit=None):
    return u.inspect_typed_current_observer(b,request=r,commitment=commit or u.commit_typed_observer_request(r),receiver=a)

def test_actual_flat_single_and_multi_independent_child_parity(monkeypatch):
    b,c=setup();raw=b.dumps();old=g94_external()
    reqs=(request(b,c[:1],'single'),request(b,c[:1]),request(b,c))
    baseline=[]
    for ctx in c:
        vals=[]
        for p in ctx.requests:
            w=issue_calibrated_progressive_advisory(b,proof=ctx.proof,query=p.query,candidates=p.candidates,query_group=p.query_group,
                budget_bits=p.budget_bits,policy=p.policy,round_width=p.round_width,max_depth=p.max_depth,stop_when_converged=p.stop_when_converged).wire
            d=decode(w,8<<20)
            d['standalone_equivalent_source_calls']=d.pop('actual_source_calls');d['standalone_equivalent_source_bytes']=d.pop('actual_source_bytes')
            vals.append(d)
        baseline.append(vals)
    for r in reqs:
        d=decode(r.wire,8<<20)
        assert [p['receipt']for ctx in d['contexts']for p in ctx['plans']]==[p for ctx in baseline[:len(r.contexts)]for p in ctx]
    reads,frames,fw=instrument(monkeypatch)
    with actual(59011)as(q,a,h,other,weight_sha):
        stock=q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint()
        for source in (h,other):
            with rr.role_session(q,a.bank,source=source,mode='observe',record_dendrites=False)as published:
                stock_native=g94_call(old,a).native
                for r in reqs:
                    reads.clear();frames.clear();x=run(b,r,a);neutral(x)
                    assert x.canonical_reissue_matched and x.native==stock_native and x.native.native_c_fingerprint==source.fingerprint
                    assert x.external_source_calls==len(reads)==len(frames)==154
                    assert x.external_source_bytes==sum(len(pk)+len(fw(f))for _,pk,f in reads)
                    assert x.inspection.standalone_equivalent_source_calls==(298 if r.engine=='single'else 154*len(r.contexts))
                    for ctx,decl in zip(x.inspection.contexts,r.contexts,strict=True):
                        assert ctx.key==decl.key and ctx.status=='complete'
                        for p,original in zip(ctx.plans,decl.requests,strict=True):
                            assert p.calibration.binding_sha==decl.proof.binding_sha and p.ranking.query_group==original.query_group
                            assert p.standalone_equivalent_source_calls==149 and not p.ranking.factual_match_verified
                    assert not port._SESSION.get().events and not port._SESSION.get().windows
            assert published==[]
        assert stock==(q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint())and not a.bank.pages and raw==b.dumps()

def test_component_metadata_same_value_revision_and_context_partial(monkeypatch):
    b,c=setup(split=True);raw=b.dumps();r=request(b,c);old=g94_external()
    a,refs=native_fixture();lease=a.view.compose(*refs);torch=pytest.importorskip('torch')
    a.owner.chemistry=SimpleNamespace(tick=40,zone_atp=torch.tensor([.9,.05]),zone_ado=torch.zeros(2),phase='awake',s=SimpleNamespace(ach=.1,ne=.1,da=.1,ht=.1));bank=a.bank.fingerprint()
    reads,frames,fw=instrument(monkeypatch)
    def forbidden(*a,**kw):raise AssertionError('attempted native delivery')
    monkeypatch.setattr(port,'local_afferent',forbidden);monkeypatch.setattr(port.Session,'learn_observed',forbidden)
    with a.open(lease,mode='observe',budget=2,record_dendrites=False)as published:
        with port.knowledge_window(a.owner,torch.ones((1,64)),0)as w:
            x=run(b,r,a);neutral(x)
            assert x.native==g94_call(old,a).native and len(x.native.role_records)==3 and x.native.zap.deferred_roles==('relation',)
            assert x.inspection.contexts[0].residual_ranks_recomputed and x.inspection.contexts[1].residual_ranks_recomputed and not x.inspection.contexts[2].residual_ranks_recomputed
            cold=KnowledgeBody.loads(raw);reads.clear();y=run(cold,r,a);assert y==x and all(z is cold for z,_,_ in reads)
            obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='y:a9:0:0')
            b.write(encode(dict(obs,revision=1)),expected_prior=0)
            y=run(b,r,a);assert not y.canonical_reissue_matched and y.native is None
            changed=request(b,c);y=run(b,changed,a);neutral(y)
            assert y.canonical_reissue_matched and y.native is None and y.status=='contextual_scope_not_all_complete'
            assert y.inspection.contexts[0].status=='stale_or_unqualified_residual' and all(p.ranking is None for p in y.inspection.contexts[0].plans)
            assert tuple(p.ranking for ctx in y.inspection.contexts[1:]for p in ctx.plans)==tuple(p.ranking for ctx in x.inspection.contexts[1:]for p in ctx.plans)
            assert not w.delivered and not w.frame_rows and not w.local_rows
        assert not port._SESSION.get().events and not port._SESSION.get().windows and published==[]
    assert a.owner.chemistry.tick==40 and a.bank.fingerprint()==bank

def test_commitment_version_scope_and_cap_refused_before_stock_metadata(monkeypatch):
    b,c=setup();r=request(b,c);a,refs=native_fixture();lease=a.view.compose(*refs);reads,frames,fw=instrument(monkeypatch)
    def forbidden(*a,**kw):raise AssertionError('unmatched/partial advisory touched stock metadata')
    monkeypatch.setattr(co,'_receiver',forbidden)
    with a.open(lease,mode='observe',record_dendrites=False):
        commit=u.commit_typed_observer_request(r)
        for altered in (replace(r,contexts=tuple(reversed(c))),replace(r,contexts=(replace(c[0],key='wrong'),*c[1:])),
            replace(r,contexts=(replace(c[0],requests=tuple(reversed(c[0].requests))),*c[1:]))):
            reads.clear();x=run(b,altered,a,commit);assert x.status=='typed_advisory_request_refused'and not reads and x.native is None
            x=run(b,altered,a);assert not x.canonical_reissue_matched and x.native is None
        reads.clear();x=run(b,replace(r,wire=b'{}'),a);assert x.status=='typed_advisory_version_refused'and not reads
        d=decode(r.wire,8<<20);d['contexts'][0]['plans'][0]['receipt']['projection']['possible']=[]
        x=run(b,replace(r,wire=encode(d)),a);assert not x.canonical_reissue_matched and x.native is None
        foreign=KnowledgeBody.loads(encode(dict(decode(b.dumps(),16<<20),namespace='foreign-n59')))
        reads.clear();x=run(foreign,r,a);assert not x.canonical_reissue_matched and not reads
        for engine,ctx in (('single',c[:1]),('multi',c)):
            low=request(b,ctx,engine,max_reads=1);reads.clear();x=run(b,low,a)
            assert x.canonical_reissue_matched and x.native is None and not reads and x.external_source_calls==0
        # Exact raw request aliases remain different commitments, even if
        # canonical HKB query/evidence and numeric projection are equal.
        q=c[0].requests[0];alias=replace(q.candidates[0],packet=b' '+q.candidates[0].packet+b'\n')
        cq=replace(q,candidates=(alias,*q.candidates[1:]))
        alt=(replace(c[0],requests=(cq,*c[0].requests[1:])),*c[1:])
        reads.clear();x=run(b,replace(r,contexts=alt),a,commit)
        assert not reads and x.status=='typed_advisory_request_refused'
        x=run(b,replace(r,contexts=alt),a);assert not x.canonical_reissue_matched and x.native is None
        new=request(b,alt);d=decode(new.wire,8<<20);v=decode(r.wire,8<<20)
        assert d['contexts'][0]['plans'][0]['receipt']==v['contexts'][0]['plans'][0]['receipt']
        assert d['contexts'][0]['plans'][0]['declared']['raw_packet_shas']!=v['contexts'][0]['plans'][0]['declared']['raw_packet_shas']
        # Invalid last chart scope must fail before any actual source call.
        q=c[-1].requests[-1];bad=replace(q,candidates=(replace(q.candidates[0],packet=q.query.packet),*q.candidates[1:]))
        invalid=(*c[:-1],replace(c[-1],requests=(*c[-1].requests[:-1],bad)))
        reads.clear()
        with pytest.raises(ValueError):request(b,invalid)
        assert not reads
        # Identical fixture relation but physically missing facet is not complete.
        raw=b.dumps()
        for name in ('y:yheld0:0:0','y:yheld0:0:1'):
            obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']==name)
            after=dict(obs['after']);after.pop('hub');b.write(encode(dict(obs,revision=1,after=after)),expected_prior=0)
        changed=request(b,c);x=run(b,changed,a);assert x.canonical_reissue_matched and x.native is None
        assert x.inspection.contexts[0].plans[0].ranking.rows[0].known_facets==(True,False)

def test_independent_dependency_and_counter_tamper(monkeypatch):
    b,c=setup();r=request(b,c);a,refs=native_fixture();lease=a.view.compose(*refs)
    stock=co.issue_contextual_progressive_advisory
    def forbidden(*a,**kw):raise AssertionError('tamper reached stock metadata')
    monkeypatch.setattr(co,'_receiver',forbidden)
    with a.open(lease,mode='observe',record_dendrites=False):
        for mut in (
            lambda d:d['contexts'][0]['plans'][0].__setitem__('residual_and_plan_dependencies',[]),
            lambda d:d.__setitem__('actual_source_calls',99999),
            lambda d:d['contexts'][0]['plans'][0]['receipt']['ranking'].__setitem__('round_wire','ff'),
            lambda d:d['contexts'][0]['plans'][0]['receipt']['calibration'].__setitem__('threshold',999)):
            d=decode(r.wire,8<<20);mut(d);bad=encode(d)
            monkeypatch.setattr(co,'issue_contextual_progressive_advisory',lambda *a,**kw:replace(stock(*a,**kw),wire=bad))
            with pytest.raises(ValueError):run(b,replace(r,wire=bad),a)
