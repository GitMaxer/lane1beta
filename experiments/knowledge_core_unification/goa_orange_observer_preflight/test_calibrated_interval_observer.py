"""Actual source-calibrated interval sets and existing stock receiver metadata."""
from dataclasses import replace
from types import SimpleNamespace
import pytest
from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode,decode
from ..goa_orange_integration.test_current_contrastive_atlas import fixture
from ..goa_orange_integration.current_contrastive_atlas import fit_current_contrastive
from ..goa_orange_integration.current_contrastive_set import calibrate_current_contrastive_set,project_current_contrastive_set
from ..goa_orange_integration.calibrated_interval_advisory import issue_calibrated_interval_advisory,issue_calibrated_progressive_advisory
from ..goa_orange_integration_review.test_prepared_geometry_batch import instrument
from ..goa_orange_native.test_role_bridge import fixture as native_fixture
from .test_observer import external as g94_external,call as g94_call
from .test_contrastive_observer import actual
from .test_typed_observer_dispatch import neutral
from . import typed_observer_dispatch as u,calibrated_interval_observer as co
from ziwago.memory import native_role_resonance as rr,native_knowledge_port as port

def current(seed=55021,groups=20,mode='rank'):
    b,s,F,C,x,y,p=fixture(seed=seed,groups=groups)
    model=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C[:12],mode='cross_diagonal',regs=(.01,)).proof
    proof=calibrate_current_contrastive_set(b,orientation=model,residual=C[12:],mode=mode,engine='union').proof
    return b,dict(proof=proof,query=x[0],candidates=y[:4],query_group=groups-2)

def fixed(b,args,**kw):
    d=args|dict(depths=((3,3),)*4)|kw;w=issue_calibrated_interval_advisory(b,**d).wire
    return u.CalibratedIntervalObserverRequest(**d,wire=w)

def progressive(b,args,**kw):
    d=args|dict(budget_bits=128)|kw;w=issue_calibrated_progressive_advisory(b,**d).wire
    return u.CalibratedProgressiveObserverRequest(**d,wire=w)

def run(b,r,a,commit=None):
    return u.inspect_typed_current_observer(b,request=r,commitment=commit or u.commit_typed_observer_request(r),receiver=a)

def test_actual_flat_all_routes_exact_source_and_numeric_set_bounds(monkeypatch):
    b,args=current();raw=b.dumps();old=g94_external()
    reqs=(fixed(b,args,source_engine='separate'),fixed(b,args),progressive(b,args),
        fixed(b,args,depths=((0,0),)*4,exact_anchors=tuple(z.anchor for z in args['candidates'])))
    exact=project_current_contrastive_set(b,**args,engine='union')
    reads,frames,fw=instrument(monkeypatch)
    with actual(55011)as(q,a,h,other,weight_sha):
        stock=q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint()
        for source in (h,other):
            with rr.role_session(q,a.bank,source=source,mode='observe',record_dendrites=False)as published:
                results=[]
                for r,expected in zip(reqs,(221,149,149,149),strict=True):
                    reads.clear();frames.clear();x=run(b,r,a);neutral(x)
                    assert x.canonical_reissue_matched and x.native.native_c_fingerprint==source.fingerprint and x.status=='source_only_or_unaddressed_observer'
                    assert x.external_source_calls==len(reads)==len(frames)==expected and x.external_source_bytes==sum(len(pk)+len(fw(f))for _,pk,f in reads)
                    assert x.native==g94_call(old,a).native
                    z=x.inspection;cal=z.calibration;rank=z.ranking
                    assert cal.risk==args['proof'].calibration.risk and cal.binding_sha==args['proof'].binding_sha and len(cal.residual_source_refs)==36
                    assert set(rank.guaranteed_numeric_inclusion)<=set(exact.candidates)<=set(rank.possible)
                    if rank.exact_numeric_set:assert rank.possible==exact.candidates
                    assert not rank.factual_match_verified and not rank.exchangeability_verified and not cal.exchangeability_verified
                    results.append(x)
                assert results[0].inspection.ranking==results[1].inspection.ranking and results[0].inspection.external_proofs==results[1].inspection.external_proofs
                assert results[-1].inspection.ranking.exact_numeric_set and results[-1].inspection.ranking.exact_local_scores==4
                assert not port._SESSION.get().events and not port._SESSION.get().windows
            assert published==[]
        assert stock==(q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint())and not a.bank.pages and raw==b.dumps()

def test_acquired_component_c_zap_metadata_and_policy_commitment_refusals(monkeypatch):
    b,args=current(seed=55023,mode='normalized_gap')
    r=fixed(b,args,engine='rational');p=progressive(b,args,policy='fixed_uniform',round_width=3,budget_bits=17,max_depth=2,stop_when_converged=False)
    old=g94_external();a,refs=native_fixture();lease=a.view.compose(*refs);torch=pytest.importorskip('torch')
    a.owner.chemistry=SimpleNamespace(tick=40,zone_atp=torch.tensor([.9,.05]),zone_ado=torch.zeros(2),phase='awake',s=SimpleNamespace(ach=.1,ne=.1,da=.1,ht=.1));bank=a.bank.fingerprint()
    reads,frames,fw=instrument(monkeypatch)
    def forbidden(*a,**kw):raise AssertionError('calibrated interval observer attempted native delivery')
    monkeypatch.setattr(port,'local_afferent',forbidden);monkeypatch.setattr(port.Session,'learn_observed',forbidden)
    with a.open(lease,mode='observe',budget=2,record_dendrites=False):
        with port.knowledge_window(a.owner,torch.ones((1,64)),0)as w:
            with monkeypatch.context()as mk:
                mk.setattr(a.bank,'plan',forbidden)
                x=run(b,r,a);y=run(b,p,a);neutral(x);neutral(y)
                assert x.native==y.native==g94_call(old,a).native
            assert len(x.native.role_records)==3 and x.native.zap.deferred_roles==('relation',)
            assert y.inspection.ranking.logical_bits==16 and y.inspection.ranking.rounds>0
            c=u.commit_typed_observer_request(r);reads.clear()
            wrong=run(b,replace(r,query_group=19),a,c);assert wrong.status=='typed_advisory_request_refused'and not reads
            wrong=run(b,replace(r,query_group=19),a);assert not wrong.canonical_reissue_matched and wrong.native is None
            wrong=run(b,replace(p,round_width=4),a);assert not wrong.canonical_reissue_matched and wrong.native is None
            reads.clear();wrong=run(b,replace(r,wire=p.wire),a);assert wrong.status=='typed_advisory_version_refused'and not reads
            with pytest.raises(ValueError):run(b,replace(r,query_group=8),a)
            assert not w.delivered and not w.frame_rows
        assert not port._SESSION.get().events and not port._SESSION.get().windows
    assert a.owner.chemistry.tick==40 and a.bank.fingerprint()==bank

def test_insufficient_groups_unresolved_actual_relation_precedence_all_routes(monkeypatch):
    b,args=current(seed=55027,groups=13);assert args['proof'].calibration.threshold is None
    a,refs=native_fixture();lease=a.view.compose(*refs);raw=b.dumps()
    with a.open(lease,mode='observe',record_dendrites=False):
        for r in (fixed(b,args,source_engine='separate'),fixed(b,args),progressive(b,args)):
            x=run(b,r,a);neutral(x);z=x.inspection.ranking
            assert x.external_status=='insufficient_groups_full_set'and z.exact_numeric_set and z.possible==z.guaranteed_numeric_inclusion==tuple(q.anchor for q in args['candidates'])
        for source in ('y:yheld0:0:0','y:yheld0:0:1'):
            obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']==source)
            b.write(encode(dict(obs,revision=1,present=False,after={})),expected_prior=0)
        for r in (fixed(b,args,source_engine='separate'),fixed(b,args),progressive(b,args)):
            x=run(b,r,a);neutral(x);z=x.inspection.ranking
            assert x.canonical_reissue_matched and x.status=='calibrated_interval_scope_partial'and x.native is None and x.external_status=='unresolved_candidate_inventory'
            assert z.current_calibrated_projection and z.unresolved_declared_inventory==tuple(q.anchor for q in args['candidates'])
            assert z.possible==tuple(q.anchor for q in args['candidates'])and not z.guaranteed_numeric_inclusion and not z.exact_numeric_set
            assert args['candidates'][0].anchor not in z.numeric_inventory
            if type(r)is u.CalibratedProgressiveObserverRequest:assert z.logical_bits==z.trace_bytes==z.rounds==z.evaluations==0
        # Independently absent all actual relations, no invented numeric set.
        wrong=tuple(replace(q,identity='not-the-current-identity')for q in args['candidates'])
        for r in (fixed(b,args|dict(candidates=wrong)),progressive(b,args|dict(candidates=wrong))):
            z=run(b,r,a).inspection.ranking;assert not z.numeric_inventory and not z.guaranteed_numeric_inclusion and z.possible==tuple(q.anchor for q in wrong)

def test_missing_facet_and_residual_revision_cold_foreign_and_cap(monkeypatch):
    b,args=current(seed=55031,mode='gap');raw=b.dumps();a,refs=native_fixture();lease=a.view.compose(*refs)
    r=fixed(b,args);p=progressive(b,args);reads,frames,fw=instrument(monkeypatch)
    with a.open(lease,mode='observe',record_dendrites=False):
        cold=KnowledgeBody.loads(raw)
        for req in (r,p):
            reads.clear();frames.clear();x=run(cold,req,a);neutral(x);assert x.native is not None and all(o is cold for o,_,_ in reads)
        foreign=KnowledgeBody.loads(encode(dict(decode(raw,16<<20),namespace='foreign-n55')))
        for req in (r,p):
            reads.clear();x=run(foreign,req,a);assert not x.canonical_reissue_matched and x.native is None and not reads
        # Missing facet is not a missing relation. Current numerical interval
        # may bound inclusion, but native metadata conservatively withheld.
        for source in ('y:yheld0:0:0','y:yheld0:0:1'):
            obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']==source)
            after=dict(obs['after']);after.pop('hub');b.write(encode(dict(obs,revision=1,after=after)),expected_prior=0)
        for req in (fixed(b,args),progressive(b,args)):
            x=run(b,req,a);neutral(x);z=x.inspection.ranking
            assert x.canonical_reissue_matched and x.status=='calibrated_interval_scope_partial'and x.native is None
            assert z.rows[0].known_facets==(True,False)and z.rows[0].depths[1]==0 and z.rows[0].lower is not None
        obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='y:a9:0:0')
        b.write(encode(dict(obs,revision=1)),expected_prior=0)
        for req in (r,p):
            x=run(b,req,a);assert not x.canonical_reissue_matched and x.native is None
        for req in (fixed(b,args),progressive(b,args)):
            x=run(b,req,a);assert x.canonical_reissue_matched and x.status=='calibrated_interval_scope_refused'and x.inspection.calibration is None and not x.inspection.external_proofs
        for req in (fixed(b,args,max_reads=1),progressive(b,args,max_reads=1)):
            reads.clear();x=run(b,req,a);assert not reads and x.native is None and x.external_source_calls==0

def test_independent_calibration_projection_source_and_trace_tamper(monkeypatch):
    b,args=current(seed=55037);a,refs=native_fixture();lease=a.view.compose(*refs);r=fixed(b,args);p=progressive(b,args)
    with a.open(lease,mode='observe',record_dendrites=False):
        for req,fn_name in ((r,'issue_calibrated_interval_advisory'),(p,'issue_calibrated_progressive_advisory')):
            stock=getattr(co,fn_name)
            def changed(mut):
                def issue(body,**kw):
                    v=stock(body,**kw);d=decode(v.wire,8<<20);mut(d);return replace(v,wire=encode(d))
                return issue
            mutations=(lambda d:d['calibration'].__setitem__('threshold',999),lambda d:d['calibration']['residual_source_refs'][0].reverse(),
                lambda d:d['calibration']['residual_sources'][0].append('made-up-source'),lambda d:d['projection'].__setitem__('possible',[]),
                lambda d:d['projection'].__setitem__('exact_numeric_set',not d['projection']['exact_numeric_set']),
                lambda d:d['projection'].__setitem__('guaranteed_numeric_inclusion',['not-a-candidate']),lambda d:d['calibration'].__setitem__('risk',[1,3]),
                lambda d:d.__setitem__('query_group',19),lambda d:d['ranking']['rows'][0].__setitem__('cell','00'))
            if req is p:mutations+= (lambda d:d['ranking'].__setitem__('rounds',999),lambda d:d['ranking'].__setitem__('round_wire','ff'))
            for mut in mutations:
                fake=changed(mut);kwargs={k:v for k,v in req.__dict__.items()if k!='wire'};fw=fake(b,**kwargs).wire
                with monkeypatch.context()as mk:
                    mk.setattr(co,fn_name,fake)
                    with pytest.raises(ValueError):run(b,replace(req,wire=fw),a)
        obs=next(o for op,o in decode(b.dumps(),16<<20)['actions']if op=='write'and o['source']=='y:a9:0:0')
        stock=co.issue_calibrated_interval_advisory
        def mutated(body,**kw):
            z=stock(body,**kw);body.write(encode(dict(obs,revision=1)),expected_prior=0);return z
        monkeypatch.setattr(co,'issue_calibrated_interval_advisory',mutated)
        with pytest.raises(ValueError,match='external source changed'):run(b,r,a)

def test_actual_nonzero_held_cue_alias_and_residual_source_overlap(monkeypatch):
    from hashlib import sha256
    import numpy as np
    from ..hkb.contract import Query
    b,s,F,C,x,y,p=fixture(seed=55039,groups=20);rng=np.random.default_rng(55039);a0=rng.normal(size=64);a0/=np.linalg.norm(a0)
    a1=rng.normal(size=64);a1/=np.linalg.norm(a1)
    def change(req,cue):
        doc=decode(req.packet);doc['cue64']=tuple(map(float,cue));return replace(req,packet=Query.parse(encode(doc)).wire())
    qs=tuple(change(x[0],cue)for cue in (a0,a1))
    cs=tuple(tuple(change(v,cue)for v in y[:4])for cue in (a0,a1))
    specs=(replace(s[0],packets=(*s[0].packets,*(v.packet for v in qs))),
           replace(s[1],packets=(*s[1].packets,*(v.packet for row in cs for v in row))))
    m=fit_current_contrastive(b,namespace=b._owner.namespace,specs=specs,fit=F,select=C[:12],mode='cross_diagonal',regs=(.01,)).proof
    cal=calibrate_current_contrastive_set(b,orientation=m,residual=C[12:],mode='rank',engine='union').proof
    args=tuple(dict(proof=cal,query=q,candidates=c,query_group=18)for q,c in zip(qs,cs,strict=True))
    reqs=tuple((fixed(b,v),progressive(b,v))for v in args);a,refs=native_fixture();lease=a.view.compose(*refs)
    reads,frames,fw=instrument(monkeypatch)
    with a.open(lease,mode='observe',record_dendrites=False):
        rows=[]
        for req,cue in zip(reqs,(a0,a1),strict=True):
            zrow=[]
            for r in req:
                reads.clear();frames.clear();o=run(b,r,a);neutral(o);assert o.canonical_reissue_matched and o.native is not None
                assert len(reads)==len(frames)==o.external_source_calls==149
                child=o.inspection;ix=(child.declared_plan_refs.held_query,*child.declared_plan_refs.held_candidates)
                sha=sha256(encode(tuple(map(float,cue)))).hexdigest()
                assert all(child.external_declared[i].query.external_cue64_sha==sha for i in ix);zrow.append(o)
            rows.append(zrow)
        for i in range(2):
            l,r=rows[0][i],rows[1][i];assert l.native==r.native and l.advisory_sha!=r.advisory_sha
            x0,x1=l.inspection.ranking,r.inspection.ranking
            assert x0.binding_sha!=x1.binding_sha and x0.possible==x1.possible and x0.guaranteed_numeric_inclusion==x1.guaranteed_numeric_inclusion
            assert [(r.lower,r.upper,r.depths,r.known_facets)for r in x0.rows]==[(r.lower,r.upper,r.depths,r.known_facets)for r in x1.rows]
            assert not run(b,replace(reqs[1][i],wire=reqs[0][i].wire),a).canonical_reissue_matched
        obs=next(o for op,o in decode(b.dumps(),16<<20)['actions']if op=='write'and o['source']=='y:yheld0:0:0')
        with pytest.raises(ValueError,match='independence group'):b.write(encode(dict(obs,revision=1,group='g9:w0')),expected_prior=0)
        # Actual new independently registered source (not altering old source
        # identity) shares a prior residual witness-group label by construction.
        b.write(encode(dict(obs,source='n55-new-held-shared-group',group='g9:w0',revision=0)))
        # Exact source-group collision, not a caller-declared group number.
        x=run(b,fixed(b,args[0]),a);neutral(x);assert x.native is None and x.external_status=='query_residual_witness_overlap'
        assert x.inspection.calibration is None and not x.inspection.ranking.current_calibrated_projection and not x.inspection.ranking.possible and not x.inspection.ranking.guaranteed_numeric_inclusion
        assert x.inspection.ranking.unresolved_declared_inventory==tuple(v.anchor for v in cs[0])
        z=run(b,progressive(b,args[0]),a);neutral(z);assert z.native is None and z.external_status=='unresolved_candidate_inventory'
        assert z.inspection.ranking.possible==tuple(v.anchor for v in cs[0]) and not z.inspection.ranking.guaranteed_numeric_inclusion
        wrong=args[0]|dict(query=replace(args[0]['query'],identity='not-the-current-query-identity'))
        for req in (fixed(b,wrong),progressive(b,wrong)):
            x=run(b,req,a);neutral(x);assert x.status=='calibrated_interval_scope_refused'and x.native is None
            z=x.inspection.ranking;assert not z.current_calibrated_projection and not z.possible and not z.guaranteed_numeric_inclusion
            assert z.unresolved_declared_inventory==tuple(v.anchor for v in cs[0])
