"""Lossless compact conditional wire, explicit paid inventory/current replay."""
from dataclasses import replace
from types import SimpleNamespace
import pytest
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.contract import encode,decode
from ..goa_orange.test_current_report_relation_atlas import fixture
from ..goa_orange.test_cross_space import witness
from ..goa_orange_integration.reported_trajectory_advisory import issue_captured_reported_trajectory_advisory
from ..goa_orange_integration.compact_captured_trajectory_advisory import (pack_captured_trajectory_transport,
    unpack_captured_trajectory_transport,issue_compact_captured_trajectory_advisory,verify_compact_captured_trajectory_advisory)
from ..goa_orange_integration_review.test_prepared_geometry_batch import instrument
from ..goa_orange_native.test_role_bridge import fixture as native_fixture
from .test_observer import external as g94_external,call as g94_call
from .test_contrastive_observer import actual
from .test_typed_observer_dispatch import neutral
from .test_captured_trajectory_observer import captured_request
from . import typed_observer_dispatch as u,compact_trajectory_observer as co
from ziwago.memory import native_role_resonance as rr,native_knowledge_port as port

def args_for(b,r,paths,**kw):return dict(namespace=b._owner.namespace,requests=r,paths=paths)|kw
def requests(b,r,paths,**kw):
    d=args_for(b,r,paths,**kw)
    z=issue_compact_captured_trajectory_advisory(b,**d);packet=z.transport
    return (u.CompactCapturedTrajectoryObserverRequest(**d,wire=packet.wire,replay_mode='supplied_inventory',shared_inventory=packet.inventory_wire),
        u.CompactCapturedTrajectoryObserverRequest(**d,wire=packet.wire,replay_mode='local_replay')),packet

def run(b,r,a,commit=None):return u.inspect_typed_current_observer(b,request=r,commitment=commit or u.commit_typed_observer_request(r),receiver=a)

def test_exact_lossless_conditional_wire_complete_missing_conflict_and_refusal():
    for seed,missing,conflict in ((58021,False,False),(58023,True,False),(58027,True,True)):
        b,r,v=fixture(seed=seed,contexts=5,groups=8,missing=missing);paths=(('ctx0','ctx1','ctx2'),('ctx2','ctx1','ctx0'),('ctx3','ctx1','ctx4','ctx2'))
        if conflict:
            b.write(witness('ctx0','observer','other',v[0,1],'conflict-group',labels=r[0].labels,source='n58-conflict',event=r[0].event))
            for sid in tuple(b._active):
                if sid.startswith('ctx1:'):b.revoke(_receipt(b._active[sid][0]))
        for mode in ('integer_cached','direct'):
            d=args_for(b,r,paths,mode=mode)
            full=issue_captured_reported_trajectory_advisory(b,**d);c=pack_captured_trajectory_transport(full.wire)
            assert unpack_captured_trajectory_transport(c.wire,c.inventory_wire)==full.wire
            assert len(c.wire)+len(c.inventory_wire)<len(full.wire)
            h=decode(c.wire,8<<20);inv=decode(c.inventory_wire,8<<20);original=decode(full.wire,8<<20)
            assert h['conditional_replay_only']is True and h['standalone_receipt']is False and not c.source_authenticated and not c.execution_permitted
            assert h['payload']['declared_endpoints']==original['declared_endpoints'] and h['payload']['paths']==original['paths']
            assert len(h['pin_table'])>0 and len(inv['frames'])==len(original['endpoints'])==5
            assert all(x['frame_wire']==y['captured_frame_wire']for x,y in zip(inv['frames'],original['endpoints']))
            assert verify_compact_captured_trajectory_advisory(b,wire=c.wire,replay_mode='supplied_inventory',shared_inventory=c.inventory_wire,**d) is not None
            assert verify_compact_captured_trajectory_advisory(b,wire=c.wire,replay_mode='local_replay',**d) is not None
        # Refused no-read batch still exactly reconstructs with empty explicit
        # Frame inventory and no source table, not a standalone current proof.
        full=issue_captured_reported_trajectory_advisory(b,**args_for(b,r,paths,max_reads=1));c=pack_captured_trajectory_transport(full.wire)
        assert not decode(c.inventory_wire,8<<20)['frames']and not decode(c.wire,8<<20)['pin_table']
        assert unpack_captured_trajectory_transport(c.wire,c.inventory_wire)==full.wire

def test_adversarial_pin_reference_frame_order_and_noncanonical_wire():
    b,r,v=fixture(seed=58031,contexts=3,groups=4);p=(('ctx0','ctx1','ctx2'),)
    full=issue_captured_reported_trajectory_advisory(b,**args_for(b,r,p));c=pack_captured_trajectory_transport(full.wire)
    def header_mutation(mut):
        d=decode(c.wire,8<<20);mut(d);return encode(d)
    for mut in (lambda d:d['pin_table'].reverse(),lambda d:d['pin_table'].append(d['pin_table'][0]),
        lambda d:d['payload']['endpoints'][0]['receipt']['all_pins'].__setitem__(0,999999),
        lambda d:d['payload']['endpoints'][0]['receipt']['all_pins'].__setitem__(0,True),
        lambda d:d['payload']['endpoints'][0].__setitem__('captured_frame_ref',1),
        lambda d:d['payload']['declared_endpoints'][0].__setitem__('from_role','object'),
        lambda d:d['payload']['trajectories'][0]['common_source_pins'][0][1].reverse(),
        lambda d:d.__setitem__('full_wire_sha','0'*64),lambda d:d.__setitem__('full_wire_bytes',1),lambda d:d.__setitem__('standalone_receipt',True)):
        with pytest.raises(ValueError):unpack_captured_trajectory_transport(header_mutation(mut),c.inventory_wire)
    with pytest.raises(ValueError):unpack_captured_trajectory_transport(b' '+c.wire,c.inventory_wire)
    with pytest.raises(ValueError):unpack_captured_trajectory_transport(c.wire,b' '+c.inventory_wire)
    inv=decode(c.inventory_wire,8<<20);inv['frames'].reverse()
    with pytest.raises(ValueError):unpack_captured_trajectory_transport(c.wire,encode(inv))
    # A self-consistent counterfeit full payload is transportable, but
    # never current: actual HKB reissue prevents forged factual/stock use.
    fake=decode(full.wire,8<<20);fake['trajectories'][0]['displacement'][0]+=1e-4;fw=encode(fake)
    forged=pack_captured_trajectory_transport(fw)
    assert unpack_captured_trajectory_transport(forged.wire,forged.inventory_wire)==fw
    assert verify_compact_captured_trajectory_advisory(b,wire=forged.wire,replay_mode='local_replay',**args_for(b,r,p))is None

def test_actual_flat_paid_shared_and_local_replay_same_full_metadata_no_source_skip(monkeypatch):
    b,r,v=fixture(seed=58037,contexts=5,groups=8,missing=True);p=(('ctx0','ctx1','ctx2'),('ctx2','ctx1','ctx0'),('ctx3','ctx1','ctx4','ctx2'));raw=b.dumps()
    full=captured_request(b,r,p);reqs,c=requests(b,r,p);old=g94_external();reads,frames,fw=instrument(monkeypatch)
    with actual(58011)as(q,a,h,other,weight_sha):
        stock=q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint()
        for source in (h,other):
            with rr.role_session(q,a.bank,source=source,mode='observe',record_dendrites=False)as published:
                reads.clear();frames.clear();base=run(b,full,a);neutral(base)
                order=tuple(pk for _,pk,_ in reads);assert len(reads)==len(frames)==5
                children=[]
                for req in reqs:
                    reads.clear();frames.clear();z=run(b,req,a);neutral(z)
                    assert z.canonical_reissue_matched and z.inspection.inspection==base.inspection and z.native==base.native==g94_call(old,a).native
                    own=[(o,pk,f)for o,pk,f in reads if o is b]
                    assert tuple(pk for _,pk,_ in own)==order and len(own)==z.external_source_calls==5 and z.external_source_bytes==base.external_source_bytes
                    child=z.inspection;assert child.full_advisory_sha==base.advisory_sha and child.inventory_sha==c.inventory_sha
                    assert child.required_inventory_bytes==len(c.inventory_wire)and child.full_wire_bytes==len(full.wire)
                    assert child.paid_input_bytes==len(c.wire)+(len(c.inventory_wire)if req.replay_mode=='supplied_inventory'else 0)
                    assert child.conditional_replay_only and not child.standalone_receipt and not child.independent_source_reread and child.native.native_c_fingerprint==source.fingerprint
                    children.append(child)
                assert children[0].native==children[1].native
                reads.clear();bad=run(b,reqs[1],a,u.commit_typed_observer_request(reqs[0]));assert bad.status=='typed_advisory_request_refused'and not reads
                reads.clear();bad=run(b,replace(reqs[1],wire=full.wire),a);assert bad.status=='typed_advisory_version_refused'and not reads
                assert not port._SESSION.get().events and not port._SESSION.get().windows
            assert published==[]
        assert stock==(q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint())and not a.bank.pages and raw==b.dumps()

def test_actual_component_existing_c_zap_roles_and_malformed_paid_inventory_zero_reads(monkeypatch):
    b,r,v=fixture(seed=58041,contexts=3,groups=5);p=(('ctx0','ctx1','ctx2'),);full=captured_request(b,r,p);reqs,c=requests(b,r,p)
    a,refs=native_fixture();lease=a.view.compose(*refs);torch=pytest.importorskip('torch');bank=a.bank.fingerprint()
    a.owner.chemistry=SimpleNamespace(tick=40,zone_atp=torch.tensor([.9,.05]),zone_ado=torch.zeros(2),phase='awake',s=SimpleNamespace(ach=.1,ne=.1,da=.1,ht=.1))
    reads,frames,fw=instrument(monkeypatch)
    def forbidden(*a,**kw):raise AssertionError('compact observer attempted native delivery')
    monkeypatch.setattr(port,'local_afferent',forbidden);monkeypatch.setattr(port.Session,'learn_observed',forbidden)
    with a.open(lease,mode='observe',budget=2,record_dendrites=False):
        with port.knowledge_window(a.owner,torch.ones((1,64)),0)as w:
            with monkeypatch.context()as mk:
                mk.setattr(a.bank,'plan',forbidden)
                z=run(b,full,a);xs=[run(b,q,a)for q in reqs]
                assert all(x.native==z.native and x.inspection.inspection==z.inspection for x in xs)
            assert len(z.native.role_records)==3 and z.native.zap.deferred_roles==('relation',)
            reads.clear();bad=run(b,replace(reqs[0],shared_inventory=b'{}'),a)
            assert bad.status=='compact_trajectory_inventory_refused'and not reads and bad.native is None
            reads.clear();bad=run(b,replace(reqs[0],shared_inventory=b'{}'),a,u.commit_typed_observer_request(reqs[0]))
            assert bad.status=='typed_advisory_request_refused'and not reads
            with pytest.raises(ValueError):run(b,replace(reqs[0],replay_mode='local_replay'),a)
            with pytest.raises(ValueError):run(b,replace(reqs[1],replay_mode='supplied_inventory'),a)
            assert not w.delivered and not w.frame_rows
        assert not port._SESSION.get().events and not port._SESSION.get().windows
    assert a.owner.chemistry.tick==40 and a.bank.fingerprint()==bank

def test_current_source_revision_cold_foreign_and_self_consistent_counterfeit(monkeypatch):
    b,r,v=fixture(seed=58043,contexts=5,groups=5);p=(('ctx0','ctx1','ctx2'),('ctx2','ctx3','ctx4'));raw=b.dumps()
    reqs,c=requests(b,r,p);full0=unpack_captured_trajectory_transport(c.wire,c.inventory_wire)
    a,refs=native_fixture();lease=a.view.compose(*refs);reads,frames,fw=instrument(monkeypatch)
    with a.open(lease,mode='observe',record_dendrites=False):
        cold=KnowledgeBody.loads(raw)
        for req in reqs:
            reads.clear();z=run(cold,req,a);neutral(z);assert z.canonical_reissue_matched and z.native is not None and all(o is cold for o,_,_ in reads)
        foreign=KnowledgeBody.loads(encode(dict(decode(raw,16<<20),namespace='foreign-n58')))
        for req in reqs:
            reads.clear();z=run(foreign,req,a);assert not z.canonical_reissue_matched and z.native is None and not reads
        # Same-value revision invalidates old frame/pin identity, despite
        # unchanged numerical trajectory and perfectly decodable old receipt.
        obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='ctx1:2:0')
        b.write(encode(dict(obs,revision=1)),expected_prior=0)
        new,pc=requests(b,r,p)
        assert pc.inventory_wire!=c.inventory_wire and pc.wire!=c.wire
        assert unpack_captured_trajectory_transport(c.wire,c.inventory_wire)==full0
        for req in reqs:
            reads.clear();z=run(b,req,a);assert not z.canonical_reissue_matched and z.native is None and len(reads)==5
        for req in new:assert run(b,req,a).canonical_reissue_matched
        # Self-consistent forged transport can reconstruct counterfeit
        # full Wire, but actual current source reissue rejects it.
        fake=decode(unpack_captured_trajectory_transport(pc.wire,pc.inventory_wire),8<<20)
        fake['trajectories'][0]['independent_exact_equal_to_common']=not fake['trajectories'][0]['independent_exact_equal_to_common']
        forged=pack_captured_trajectory_transport(encode(fake))
        for req in (replace(new[0],wire=forged.wire,shared_inventory=forged.inventory_wire),replace(new[1],wire=forged.wire)):
            reads.clear();z=run(b,req,a);assert not z.canonical_reissue_matched and z.native is None and len(reads)==5
        obs=next(o for op,o in decode(b.dumps(),16<<20)['actions']if op=='write'and o['source']=='ctx0:1:0')
        stock=co.issue_captured_reported_trajectory_advisory
        def mutated(body,**kw):
            z=stock(body,**kw);body.write(encode(dict(obs,revision=1)),expected_prior=0);return z
        monkeypatch.setattr(co,'issue_captured_reported_trajectory_advisory',mutated)
        with pytest.raises(ValueError,match='external source changed'):run(b,new[1],a)

def test_explicit_paid_inventory_reusable_across_path_orders_not_source_authority(monkeypatch):
    b,r,v=fixture(seed=58047,contexts=5,groups=5);p=(('ctx0','ctx1','ctx2'),('ctx2','ctx3','ctx4'))
    a0,c0=requests(b,r,p);a1,c1=requests(b,r,tuple(reversed(p)))
    assert c0.inventory_wire==c1.inventory_wire and c0.inventory_sha==c1.inventory_sha and c0.wire!=c1.wire
    a,refs=native_fixture();lease=a.view.compose(*refs);reads,frames,fw=instrument(monkeypatch)
    with a.open(lease,mode='observe',record_dendrites=False):
        for req in (a0[0],replace(a1[0],shared_inventory=c0.inventory_wire)):
            reads.clear();frames.clear();x=run(b,req,a);neutral(x)
            assert x.canonical_reissue_matched and len(reads)==len(frames)==x.external_source_calls==5
            assert x.inspection.inventory_sha==c0.inventory_sha
        # Same inventory does not make old path commitment or old receipt
        # current for a newly ordered task.
        reads.clear();z=run(b,a1[0],a,u.commit_typed_observer_request(a0[0]));assert z.status=='typed_advisory_request_refused'and not reads
        reads.clear();z=run(b,replace(a1[0],wire=c0.wire),a);assert not z.canonical_reissue_matched and z.native is None and len(reads)==5
