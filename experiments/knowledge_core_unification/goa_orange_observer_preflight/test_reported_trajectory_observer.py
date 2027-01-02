"""Actual ordered reported metric trajectories, source receipts and stock metadata."""
from dataclasses import replace
from types import SimpleNamespace
from hashlib import sha256
import numpy as np
import pytest
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.contract import Query,encode,decode
from ..goa_orange.test_current_report_relation_atlas import fixture
from ..goa_orange.test_cross_space import packet,witness
from ..goa_orange_integration.reported_trajectory_advisory import issue_reported_trajectory_advisory
from ..goa_orange_integration_review.test_prepared_geometry_batch import instrument
from ..goa_orange_native.test_role_bridge import fixture as native_fixture
from .test_observer import external as g94_external,call as g94_call
from .test_contrastive_observer import actual
from .test_typed_observer_dispatch import neutral
from . import typed_observer_dispatch as u,reported_trajectory_observer as co
from ziwago.memory import native_role_resonance as rr,native_knowledge_port as port
from ziwago.memory.native_knowledge_core import digest

def request(b,r,paths,**kw):
    d=dict(namespace=b._owner.namespace,requests=r,paths=paths)|kw
    out=issue_reported_trajectory_advisory(b,**d)
    return u.ReportedTrajectoryObserverRequest(**d,wire=out.wire)

def run(b,r,a,commit=None):
    return u.inspect_typed_current_observer(b,request=r,commitment=commit or u.commit_typed_observer_request(r),receiver=a)

def test_actual_flat_current_exact_trajectory_two_contexts_and_modes(monkeypatch):
    b,r,v=fixture(seed=56021,contexts=5,groups=8,missing=True);raw=b.dumps();old=g94_external()
    paths=(('ctx0','ctx1','ctx2'),('ctx2','ctx1','ctx0'),('ctx3','ctx1','ctx4','ctx2'))
    reqs=tuple(request(b,r,paths,mode=m)for m in ('integer_cached','integer','direct'))
    docs=tuple(decode(q.wire,8<<20)for q in reqs)
    assert docs[0]['trajectories']==docs[1]['trajectories']==docs[2]['trajectories']
    assert len({q.wire for q in reqs})==3 and len({u.commit_typed_observer_request(q).digest for q in reqs})==3
    assert docs[0]['trajectories'][0]['displacement']==[-x for x in docs[0]['trajectories'][1]['displacement']]
    assert all(not z['independent_exact_equal_to_common']and not z['direct_exact_equal_to_common']and
        all(e['status']=='reported_numeric_candidate_only'for e in z['independent_edges'])for z in docs[0]['trajectories'])
    reads,frames,fw=instrument(monkeypatch)
    with actual(56011)as(q,a,h,other,weight_sha):
        stock=q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint()
        for source in (h,other):
            with rr.role_session(q,a.bank,source=source,mode='observe',record_dendrites=False)as published:
                rows=[]
                for req in reqs:
                    reads.clear();frames.clear();x=run(b,req,a);neutral(x)
                    assert x.canonical_reissue_matched and x.status=='source_only_or_unaddressed_observer'and x.native.native_c_fingerprint==source.fingerprint
                    d=decode(req.wire,8<<20);counts=d['total_counts']
                    assert x.external_source_calls==len(reads)==10==counts['hkb_calls']and x.external_source_bytes==counts['frame_bytes']+counts['raw_source_bytes']
                    # Frame bytes in stock counter include one canonical
                    # packet+Frame per HKB call (serializer can be invoked >1).
                    assert counts['frame_bytes']==sum(len(pk)+len(fw(f))for _,pk,f in reads)
                    assert len(frames)>=len(reads)and all(o is b for o,_,_ in reads)
                    assert d['batch_counts']==d['independent_endpoint_counts'] and d['refused_frame_counts']['hkb_calls']==0
                    assert len(x.inspection.endpoint_reports)==5 and len(x.inspection.trajectories)==3 and x.native==g94_call(old,a).native
                    rows.append(x)
                assert all(x.native==rows[0].native for x in rows)and not port._SESSION.get().events and not port._SESSION.get().windows
            assert published==[]
        assert stock==(q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint())and not a.bank.pages and raw==b.dumps()

def test_actual_component_zero_nonzero_external_cues_same_native_zap_roles(monkeypatch):
    b,r,v=fixture(seed=56023,contexts=3,groups=5);paths=(('ctx0','ctx1','ctx2'),)
    a,refs=native_fixture();lease=a.view.compose(*refs);cue=tuple(map(float,np.concatenate(lease.h.fields)));old=g94_external()
    assert digest(cue)==lease.h.fingerprint
    changed=tuple(replace(x,packet=Query.parse(encode(dict(decode(x.packet),cue64=cue))).wire())for x in r)
    zero=request(b,r,paths);nonzero=request(b,changed,paths)
    d0,d1=decode(zero.wire,8<<20),decode(nonzero.wire,8<<20)
    assert d0['trajectories'][0]['displacement']==d1['trajectories'][0]['displacement'] and d0['trajectories'][0]['same_group_steps']==d1['trajectories'][0]['same_group_steps']
    assert d0['trajectories'][0]['decision_sha']!=d1['trajectories'][0]['decision_sha']
    assert all(x['external_hkb_cue64_sha']==sha256(encode(cue)).hexdigest()and x['external_hkb_cue64_sha']!=lease.h.fingerprint for x in d1['declared_endpoints'])
    assert all(x['receipt']['all_pins']==y['receipt']['all_pins']and x['receipt']['frame_sha']!=y['receipt']['frame_sha']for x,y in zip(d0['endpoints'],d1['endpoints']))
    torch=pytest.importorskip('torch');a.owner.chemistry=SimpleNamespace(tick=40,zone_atp=torch.tensor([.9,.05]),zone_ado=torch.zeros(2),phase='awake',s=SimpleNamespace(ach=.1,ne=.1,da=.1,ht=.1));bank=a.bank.fingerprint()
    def forbidden(*a,**kw):raise AssertionError('trajectory observer attempted native delivery')
    monkeypatch.setattr(port,'local_afferent',forbidden);monkeypatch.setattr(port.Session,'learn_observed',forbidden)
    reads,frames,fw=instrument(monkeypatch)
    with a.open(lease,mode='observe',budget=2,record_dendrites=False):
        with port.knowledge_window(a.owner,torch.ones((1,64)),0)as w:
            with monkeypatch.context()as mk:
                mk.setattr(a.bank,'plan',forbidden)
                x=run(b,zero,a);y=run(b,nonzero,a);neutral(x);neutral(y);assert x.native==y.native==g94_call(old,a).native
            assert len(x.native.role_records)==3 and x.native.zap.deferred_roles==('relation',)and x.native.zap.active_zones==(0,)
            reads.clear();bad=run(b,nonzero,a,u.commit_typed_observer_request(zero));assert bad.status=='typed_advisory_request_refused'and not reads and bad.native is None
            reads.clear();bad=run(b,replace(nonzero,wire=zero.wire),a);assert not bad.canonical_reissue_matched and bad.native is None and len(reads)==6
            assert not w.delivered and not w.frame_rows
        assert not port._SESSION.get().events and not port._SESSION.get().windows
    assert a.owner.chemistry.tick==40 and a.bank.fingerprint()==bank

def test_independent_hops_not_composable_insufficient_and_conflicting_endpoints(monkeypatch):
    b,r,v=fixture(seed=56027,contexts=3,groups=4);paths=(('ctx0','ctx1','ctx2'),)
    for i,g in enumerate((0,1,2)):
        for sid in tuple(b._active):
            if sid.startswith(f'ctx{i}:{g}:'):b.revoke(_receipt(b._active[sid][0]))
    r0=request(b,r,paths);doc=decode(r0.wire,8<<20);z=doc['trajectories'][0]
    assert z['status']=='insufficient_common_actual_groups'and z['common_groups']==['actual-group-3']and not z['displacement']and z['decision_sha']is None
    assert all(e['status']=='reported_numeric_candidate_only'for e in z['independent_edges'])and z['direct_endpoints']['status']=='reported_numeric_candidate_only'
    assert z['naive_step_sum'] and z['independent_exact_sum'] and z['independent_exact_equal_to_common']is None
    a,refs=native_fixture();lease=a.view.compose(*refs);reads,frames,fw=instrument(monkeypatch)
    with a.open(lease,mode='observe',record_dendrites=False):
        x=run(b,r0,a);neutral(x);assert x.status=='trajectory_scope_partial'and x.native is None and x.canonical_reissue_matched
        # Exact conflicting event source; no fabricated group values, but
        # actual refused HKB Frame pins captured by one extra explicit read.
        b.write(witness('ctx0','observer','other',v[0,1],'conflict-new-group',labels=r[0].labels,source='n56-conflict',event=r[0].event))
        req=request(b,r,paths);d=decode(req.wire,8<<20);rows={z['context']:z for z in d['endpoints']}
        assert d['trajectories'][0]['status']=='path_endpoint_refused'and rows['ctx0']['receipt']is None and not rows['ctx0']['values']
        assert rows['ctx0']['refused_frame']['pins'] and d['refused_frame_counts']['hkb_calls']==1
        reads.clear();frames.clear();x=run(b,req,a);neutral(x)
        assert x.status=='trajectory_scope_partial'and x.native is None and x.external_source_calls==len(reads)==7
        assert d['total_counts']['frame_bytes']==sum(len(pk)+len(fw(f))for _,pk,f in reads)
        # Reissued forged refused pins must fail exact canonical Frame proof.
        stock=co.issue_reported_trajectory_advisory
        def fake(body,**kw):
            out=stock(body,**kw);d=decode(out.wire,8<<20)
            z=next(z for z in d['endpoints']if z['refused_frame']is not None)
            z['refused_frame']['pins'].pop();return replace(out,wire=encode(d))
        wrong=fake(b,namespace=req.namespace,requests=req.requests,paths=req.paths,min_groups=req.min_groups,mode=req.mode,max_reads=req.max_reads)
        with monkeypatch.context()as mk:
            mk.setattr(co,'issue_reported_trajectory_advisory',fake)
            with pytest.raises(ValueError,match='refused Frame diagnostic binding mismatch'):run(b,replace(req,wire=wrong.wire),a)
        # Revoke all intermediate event witnesses, preserve unavailable
        # exact receipt (not negative fact).
        for sid in tuple(b._active):
            if sid.startswith('ctx1:'):b.revoke(_receipt(b._active[sid][0]))
        req=request(b,r,paths);d=decode(req.wire,8<<20);rows={z['context']:z for z in d['endpoints']}
        assert rows['ctx1']['status']=='endpoint_unavailable'and not rows['ctx1']['receipt']['all_pins']and not rows['ctx1']['values']

def test_stale_intermediate_equal_value_revision_order_role_time_foreign_and_budget(monkeypatch):
    b,r,v=fixture(seed=56031,contexts=5,groups=5);paths=(('ctx0','ctx1','ctx2'),('ctx2','ctx3','ctx4'));raw=b.dumps()
    req=request(b,r,paths);old=decode(req.wire,8<<20);a,refs=native_fixture();lease=a.view.compose(*refs);reads,frames,fw=instrument(monkeypatch)
    with a.open(lease,mode='observe',record_dendrites=False):
        cold=KnowledgeBody.loads(raw);reads.clear();x=run(cold,req,a);neutral(x);assert x.native is not None and all(o is cold for o,_,_ in reads)
        foreign=KnowledgeBody.loads(encode(dict(decode(raw,16<<20),namespace='foreign-n56')))
        reads.clear();x=run(foreign,req,a);assert not x.canonical_reissue_matched and x.native is None and not reads
        obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='ctx1:2:0')
        b.write(encode(dict(obs,revision=1)),expected_prior=0)
        new=request(b,r,paths);d=decode(new.wire,8<<20)
        assert d['trajectories'][0]['decision_sha']!=old['trajectories'][0]['decision_sha']
        assert d['trajectories'][0]['displacement']==old['trajectories'][0]['displacement'] and d['trajectories'][1]==old['trajectories'][1]
        x=run(b,req,a);assert not x.canonical_reissue_matched and x.native is None
        x=run(b,new,a);assert x.canonical_reissue_matched and x.native is not None
        reads.clear();x=run(b,replace(new,paths=tuple(reversed(paths))),a,u.commit_typed_observer_request(new));assert x.status=='typed_advisory_request_refused'and not reads
        x=run(b,replace(new,paths=tuple(reversed(paths))),a);assert not x.canonical_reissue_matched and x.native is None
        for changes in (dict(requests=(r[0],replace(r[1],packet=packet('ctx1','entity',reverse=True),target_identity='observer'),*r[2:])),
                        dict(requests=(r[0],replace(r[1],packet=packet('ctx1','observer',time=2)),*r[2:])),
                        dict(paths=(('ctx0','ctx1','ctx0'),))):
            reads.clear()
            with pytest.raises(ValueError):run(b,replace(new,**changes),a)
            assert not reads
        cap=request(b,r,paths,max_reads=14);reads.clear();x=run(b,cap,a);assert x.status=='trajectory_scope_refused'and not reads and x.native is None

def test_independent_forged_support_displacement_and_source_mutation(monkeypatch):
    b,r,v=fixture(seed=56037,contexts=3,groups=4);paths=(('ctx0','ctx1','ctx2'),);req=request(b,r,paths);a,refs=native_fixture();lease=a.view.compose(*refs);stock=co.issue_reported_trajectory_advisory
    with a.open(lease,mode='observe',record_dendrites=False):
        def changed(mut):
            def issue(body,**kw):
                z=stock(body,**kw);d=decode(z.wire,8<<20);mut(d);return replace(z,wire=encode(d))
            return issue
        mutations=(lambda d:d['trajectories'][0]['common_groups'].pop(),lambda d:d['trajectories'][0]['displacement'].__setitem__(0,1.),
            lambda d:d['trajectories'][0]['independent_edges'][0]['source_pins'].pop(),lambda d:d['endpoints'][0]['receipt']['groups'][0]['pins'].pop(),
            lambda d:d['endpoints'][0]['values'][0][1].__setitem__(0,1.),lambda d:d['declared_endpoints'][0].__setitem__('external_hkb_cue64_sha','0'*64))
        for mut in mutations:
            fake=changed(mut);kwargs={k:v for k,v in req.__dict__.items()if k!='wire'};fw=fake(b,**kwargs).wire
            with monkeypatch.context()as mk:
                mk.setattr(co,'issue_reported_trajectory_advisory',fake)
                with pytest.raises(ValueError):run(b,replace(req,wire=fw),a)
        obs=next(o for op,o in decode(b.dumps(),16<<20)['actions']if op=='write'and o['source']=='ctx1:2:0')
        def mutate(body,**kw):
            z=stock(body,**kw);body.write(encode(dict(obs,revision=1)),expected_prior=0);return z
        monkeypatch.setattr(co,'issue_reported_trajectory_advisory',mutate)
        with pytest.raises(ValueError,match='external source changed'):run(b,req,a)

def test_unused_context_not_current_and_full_reverse_role_distinct(monkeypatch):
    b,r,v=fixture(seed=56039,contexts=4,groups=4);paths=(('ctx0','ctx1'),)
    # Actual explicit reverse requires prior reported coordinates, not
    # inferred transpose of forward after values. Author fixture before=after.
    events=[o for op,o in decode(b.dumps(),16<<20)['actions']if op=='write']
    for obs in events:b.write(encode(dict(obs,revision=1,before=obs['after'])),expected_prior=0)
    f=request(b,r,paths);fd=decode(f.wire,8<<20)
    reverse=tuple(replace(q,packet=packet(q.context,'entity',reverse=True),target_identity='observer')for q in r)
    rev=request(b,reverse,paths);rd=decode(rev.wire,8<<20)
    assert fd['trajectories'][0]['displacement']==rd['trajectories'][0]['displacement']
    assert fd['trajectories'][0]['decision_sha']!=rd['trajectories'][0]['decision_sha']
    assert len(fd['declared_endpoints'])==4 and len(fd['endpoints'])==2
    assert all(x['receipt']['all_pins']==y['receipt']['all_pins']and x['receipt']['frame_sha']!=y['receipt']['frame_sha']for x,y in zip(fd['endpoints'],rd['endpoints']))
    assert fd['declared_endpoints'][0]['from_role']=='observer'and rd['declared_endpoints'][0]['from_role']=='object'
    assert fd['trajectories'][0]['independent_exact_equal_to_common']and fd['trajectories'][0]['direct_exact_equal_to_common']
    obs=next(o for o in events if o['source']=='ctx3:2:0')
    b.write(encode(dict(obs,revision=2,before=obs['after'])),expected_prior=1)
    assert request(b,r,paths).wire==f.wire and request(b,reverse,paths).wire==rev.wire
    a,refs=native_fixture();lease=a.view.compose(*refs);reads,frames,fw=instrument(monkeypatch)
    with a.open(lease,mode='observe',record_dendrites=False):
        for req in (f,rev):
            reads.clear();x=run(b,req,a);neutral(x);assert x.native is not None and x.external_source_calls==len(reads)==4
            assert {Query.parse(pk).context for _,pk,_ in reads}=={'ctx0','ctx1'}
        # A fresh reverse typed request cannot present old forward wire.
        x=run(b,replace(rev,wire=f.wire),a);assert not x.canonical_reissue_matched and x.native is None
