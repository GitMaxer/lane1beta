"""One actual captured source acquisition, independent metric/receipt audit."""
from dataclasses import replace,FrozenInstanceError
from types import SimpleNamespace
import pytest
import numpy as np
from ..hkb.body import KnowledgeBody,Frame,_receipt
from ..hkb.contract import Query,encode,decode
from ..goa_orange.test_current_report_relation_atlas import fixture
from ..goa_orange.test_cross_space import witness
from ..goa_orange.current_report_relation_atlas import read_report_endpoint,_capture_report_endpoint
from ..goa_orange.current_report_trajectory import current_report_trajectories,_capture_current_report_trajectories
from ..goa_orange_integration.reported_variant_atlas import current_reported_variants,_capture_current_reported_variants
from ..goa_orange_integration.reported_trajectory_advisory import issue_captured_reported_trajectory_advisory,issue_reported_trajectory_advisory,_clean_path
from ..goa_orange_integration_review.test_prepared_geometry_batch import instrument
from ..goa_orange_native.test_role_bridge import fixture as native_fixture
from .test_observer import external as g94_external,call as g94_call
from .test_contrastive_observer import actual
from .test_typed_observer_dispatch import neutral
from .test_reported_trajectory_observer import request as independent_request
from . import typed_observer_dispatch as u,reported_trajectory_observer as co
from ziwago.memory import native_role_resonance as rr,native_knowledge_port as port

def captured_request(b,r,paths,**kw):
    d=dict(namespace=b._owner.namespace,requests=r,paths=paths)|kw
    out=issue_captured_reported_trajectory_advisory(b,**d)
    return u.CapturedTrajectoryObserverRequest(**d,wire=out.wire)

def run(b,r,a,commit=None):
    return u.inspect_typed_current_observer(b,request=r,commitment=commit or u.commit_typed_observer_request(r),receiver=a)

def test_capture_variants_endpoint_and_trajectory_same_exact_default_result_one_frame(monkeypatch):
    b,r,v=fixture(seed=57021,contexts=5,groups=8,missing=True);ns=b._owner.namespace
    p=(('ctx0','ctx1','ctx2'),('ctx2','ctx1','ctx0'),('ctx3','ctx1','ctx4','ctx2'))
    reads,frames,fw=instrument(monkeypatch)
    ref=current_reported_variants(b,namespace=ns,packet=r[0].packet,max_events=2,max_variants=8)
    assert len(reads)==1 and len(frames)==3
    reads.clear();frames.clear();cap=_capture_current_reported_variants(b,namespace=ns,packet=r[0].packet,max_events=2,max_variants=8)
    assert cap.result==ref and len(reads)==len(frames)==1 and cap.frame_wire==fw(reads[0][2])
    with pytest.raises(FrozenInstanceError):cap.frame_wire=b'fake'
    reads.clear();frames.clear();ref=read_report_endpoint(b,ns,r[0],allow_unavailable=True)
    assert len(reads)==1 and len(frames)==3
    reads.clear();frames.clear();cap=_capture_report_endpoint(b,ns,r[0],allow_unavailable=True)
    assert cap.read==ref and len(reads)==len(frames)==1 and cap.frame_wire==fw(reads[0][2])
    for mode in ('integer_cached','integer','direct'):
        reads.clear();frames.clear();stock=current_report_trajectories(b,ns,r,p,mode=mode)
        assert len(reads)==5 and len(frames)==15
        reads.clear();frames.clear();capture=_capture_current_report_trajectories(b,ns,r,p,mode=mode)
        assert len(reads)==len(frames)==5 and tuple(c for c,_ in capture.endpoints)==tuple(x.context for x in r)
        assert tuple(_clean_path(z)for z in stock.results)==tuple(_clean_path(z)for z in capture.batch.results)
        assert stock.hkb_calls==capture.batch.hkb_calls and stock.raw_source_reads==capture.batch.raw_source_reads and stock.raw_source_bytes==capture.batch.raw_source_bytes and stock.frame_bytes==capture.batch.frame_bytes
        assert all(got.frame_wire==fw(f)for (_,got),(_,_,f)in zip(capture.endpoints,reads))
        assert not capture.batch.execution_permitted

def test_actual_flat_single_acquisition_same_endpoint_receipts_and_native_metadata(monkeypatch):
    b,r,v=fixture(seed=57023,contexts=5,groups=8,missing=True);p=(('ctx0','ctx1','ctx2'),('ctx2','ctx3','ctx4'));raw=b.dumps();old=g94_external()
    independent=independent_request(b,r,p);captured=captured_request(b,r,p,max_reads=5);di=decode(independent.wire,8<<20);dc=decode(captured.wire,8<<20)
    assert di['trajectories']==dc['trajectories'] and dc['source_acquisition']=='single_captured_stock_read'and dc['independent_source_reread']is False
    assert all(x=={k:v for k,v in y.items()if k!='captured_frame_wire'}for x,y in zip(di['endpoints'],dc['endpoints']))
    assert dc['batch_counts']==di['batch_counts']==dc['captured_endpoint_counts'] and dc['total_counts']==dc['batch_counts']
    reads,frames,fw=instrument(monkeypatch)
    with actual(57011)as(q,a,h,other,weight_sha):
        stock=q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint()
        for source in (h,other):
            with rr.role_session(q,a.bank,source=source,mode='observe',record_dendrites=False)as published:
                reads.clear();frames.clear();x=run(b,independent,a);neutral(x);assert len(reads)==10 and len(frames)==30
                reads.clear();frames.clear();y=run(b,captured,a);neutral(y);assert len(reads)==len(frames)==5
                assert y.external_source_calls==5 and y.external_source_bytes*2==x.external_source_bytes and y.native==x.native==g94_call(old,a).native
                assert y.inspection.independent_source_reread is False and y.inspection.source_acquisition=='single_captured_stock_read'
                assert y.native.native_c_fingerprint==source.fingerprint and y.inspection.trajectories==x.inspection.trajectories
                reads.clear();z=run(b,replace(captured,wire=independent.wire),a);assert z.status=='typed_advisory_version_refused'and not reads
                reads.clear();z=run(b,captured,a,u.commit_typed_observer_request(independent));assert z.status=='typed_advisory_request_refused'and not reads
                assert not port._SESSION.get().events and not port._SESSION.get().windows
            assert published==[]
        assert stock==(q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint())and not a.bank.pages and raw==b.dumps()

def test_conflict_unavailable_refusal_no_duplicate_actual_frame_or_raw_reads(monkeypatch):
    b,r,v=fixture(seed=57027,contexts=3,groups=4);p=(('ctx0','ctx1','ctx2'),)
    b.write(witness('ctx0','observer','other',v[0,1],'conflict-new-group',labels=r[0].labels,source='n57-conflict',event=r[0].event))
    for sid in tuple(b._active):
        if sid.startswith('ctx1:'):b.revoke(_receipt(b._active[sid][0]))
    ind=independent_request(b,r,p);cap=captured_request(b,r,p,max_reads=3)
    x,y=decode(ind.wire,8<<20),decode(cap.wire,8<<20)
    assert x['trajectories']==y['trajectories'] and y['trajectories'][0]['status']=='path_endpoint_refused'
    a0=x['endpoints'][0]['refused_frame'];b0=y['endpoints'][0]['refused_frame']
    assert a0['frame_wire']==y['endpoints'][0]['captured_frame_wire'] and {k:v for k,v in a0.items()if k!='frame_wire'}==b0
    assert y['endpoints'][0]['receipt']is None and not y['endpoints'][0]['values'] and b0['pins']
    assert x['endpoints'][1]['receipt']==y['endpoints'][1]['receipt'] and y['endpoints'][1]['status']=='endpoint_unavailable'
    assert y['refused_frame_counts']['hkb_calls']==0 and x['refused_frame_counts']['hkb_calls']==1
    assert y['total_counts']==x['batch_counts'] and y['total_counts']['hkb_calls']==3 and x['total_counts']['hkb_calls']==7
    a,refs=native_fixture();lease=a.view.compose(*refs);reads,frames,fw=instrument(monkeypatch)
    with a.open(lease,mode='observe',record_dendrites=False):
        reads.clear();frames.clear();z=run(b,cap,a);neutral(z);assert z.status=='trajectory_scope_partial'and z.native is None and len(reads)==len(frames)==3
        assert z.external_source_bytes==y['total_counts']['frame_bytes']+y['total_counts']['raw_source_bytes']
        lower=captured_request(b,r,p,max_reads=2);reads.clear();w=run(b,lower,a);assert w.status=='trajectory_scope_refused'and not reads

def test_actual_component_stock_c_zap_roles_stale_intermediate_and_cold_clone(monkeypatch):
    b,r,v=fixture(seed=57031,contexts=5,groups=5);p=(('ctx0','ctx1','ctx2'),('ctx2','ctx3','ctx4'))
    req=captured_request(b,r,p);raw=b.dumps();d=decode(req.wire,8<<20)
    a,refs=native_fixture();lease=a.view.compose(*refs);torch=pytest.importorskip('torch');bank=a.bank.fingerprint()
    a.owner.chemistry=SimpleNamespace(tick=40,zone_atp=torch.tensor([.9,.05]),zone_ado=torch.zeros(2),phase='awake',s=SimpleNamespace(ach=.1,ne=.1,da=.1,ht=.1))
    cue=tuple(map(float,np.concatenate(lease.h.fields)));nz=tuple(replace(x,packet=Query.parse(encode(dict(decode(x.packet),cue64=cue))).wire())for x in r)
    other=captured_request(b,nz,p);reads,frames,fw=instrument(monkeypatch)
    def forbidden(*a,**kw):raise AssertionError('captured trajectory tried native delivery')
    monkeypatch.setattr(port,'local_afferent',forbidden);monkeypatch.setattr(port.Session,'learn_observed',forbidden)
    with a.open(lease,mode='observe',budget=2,record_dendrites=False):
        with port.knowledge_window(a.owner,torch.ones((1,64)),0)as w:
            with monkeypatch.context()as mk:
                mk.setattr(a.bank,'plan',forbidden)
                z=run(b,req,a);x=run(b,other,a);i=run(b,independent_request(b,r,p),a);neutral(z);neutral(x);neutral(i)
            assert z.native==x.native==i.native and len(z.native.role_records)==3 and z.native.zap.deferred_roles==('relation',)
            assert z.advisory_sha!=x.advisory_sha and not w.delivered and not w.frame_rows
            cold=KnowledgeBody.loads(raw);reads.clear();assert run(cold,req,a)==z and all(o is cold for o,_,_ in reads)
            obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='ctx1:2:0')
            b.write(encode(dict(obs,revision=1)),expected_prior=0)
            x=run(b,req,a);assert not x.canonical_reissue_matched and x.native is None
            new=captured_request(b,r,p);nd=decode(new.wire,8<<20)
            assert nd['trajectories'][0]['decision_sha']!=d['trajectories'][0]['decision_sha'] and nd['trajectories'][0]['displacement']==d['trajectories'][0]['displacement']
            assert nd['trajectories'][1]==d['trajectories'][1]
            assert run(b,new,a).native==z.native
        assert not port._SESSION.get().events and not port._SESSION.get().windows
    assert a.owner.chemistry.tick==40 and a.bank.fingerprint()==bank

def test_independent_captured_frame_tamper_and_mutation_inside_capture(monkeypatch):
    b,r,v=fixture(seed=57037,contexts=3,groups=4);p=(('ctx0','ctx1','ctx2'),);req=captured_request(b,r,p)
    a,refs=native_fixture();lease=a.view.compose(*refs);stock=co.issue_captured_reported_trajectory_advisory
    with a.open(lease,mode='observe',record_dendrites=False):
        def changed(mut):
            def issue(body,**kw):
                z=stock(body,**kw);d=decode(z.wire,8<<20);mut(d);return replace(z,wire=encode(d))
            return issue
        def framepins(d):
            entry=d['endpoints'][0];f=decode(bytes.fromhex(entry['captured_frame_wire']),1<<20);f['pins'].pop();entry['captured_frame_wire']=encode(f).hex()
        for mut in (framepins,lambda d:d['endpoints'][0].__setitem__('captured_frame_wire','00'),lambda d:d['endpoints'][0]['receipt']['all_pins'].pop(),
            lambda d:d['trajectories'][0]['common_groups'].pop(),lambda d:d.__setitem__('independent_source_reread',True),lambda d:d['captured_endpoint_counts'].__setitem__('hkb_calls',99)):
            fake=changed(mut);kwargs={k:v for k,v in req.__dict__.items()if k!='wire'};fw=fake(b,**kwargs).wire
            with monkeypatch.context()as mk:
                mk.setattr(co,'issue_captured_reported_trajectory_advisory',fake)
                with pytest.raises(ValueError):run(b,replace(req,wire=fw),a)
        obs=next(o for op,o in decode(b.dumps(),16<<20)['actions']if op=='write'and o['source']=='ctx1:2:0')
        actual_wire=Frame.wire;once=[False]
        def mutated(frame):
            z=actual_wire(frame)
            if not once[0]:once[0]=True;b.write(encode(dict(obs,revision=1)),expected_prior=0)
            return z
        monkeypatch.setattr(Frame,'wire',mutated)
        with pytest.raises(ValueError,match='external source changed'):run(b,req,a)

def test_captured_frame_storage_cap_and_foreign_owner_fail_without_partial_receipts(monkeypatch):
    from ..goa_orange import current_report_trajectory as trajectory
    b,r,v=fixture(seed=57039,contexts=3,groups=4);p=(('ctx0','ctx1','ctx2'),)
    req=captured_request(b,r,p);a,refs=native_fixture();lease=a.view.compose(*refs);reads,frames,fw=instrument(monkeypatch)
    with a.open(lease,mode='observe',record_dendrites=False):
        foreign=KnowledgeBody.loads(encode(dict(decode(b.dumps(),16<<20),namespace='foreign-n57')))
        reads.clear();x=run(foreign,req,a);assert not x.canonical_reissue_matched and not reads and x.native is None
        monkeypatch.setattr(trajectory,'_MAX_CAPTURE_FRAME_BYTES',1)
        reads.clear();frames.clear();cap=captured_request(b,r,p);d=decode(cap.wire,8<<20)
        assert d['status']=='captured_frame_storage_budget_refused'and not d['endpoints']and not d['trajectories']
        assert d['total_counts']['hkb_calls']==len(reads)==len(frames)==1 and not any(d['captured_endpoint_counts'].values())
        reads.clear();frames.clear();z=run(b,cap,a);neutral(z);assert z.status=='trajectory_scope_refused'and z.native is None and len(reads)==len(frames)==1
