"""Lossless paid shared tables and actual fresh HKB/stock observation seam."""
from dataclasses import replace
from types import SimpleNamespace
import pytest
from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode,decode
from ..goa_orange_integration.test_multi_calibrated_progressive_context import setup
from ..goa_orange_integration.contextual_progressive_advisory import issue_contextual_progressive_advisory
from ..goa_orange_integration.compact_contextual_progressive_advisory import (pack_contextual_progressive_advisory,
    unpack_contextual_progressive_advisory,issue_compact_contextual_progressive_advisory,_pack_issued)
from ..goa_orange_integration_review.test_prepared_geometry_batch import instrument
from ..goa_orange_native.test_role_bridge import fixture as native_fixture
from .test_observer import external as g94_external,call as g94_call
from .test_contrastive_observer import actual
from .test_contextual_progressive_observer import request,run
from .test_typed_observer_dispatch import neutral
from . import typed_observer_dispatch as u,contextual_progressive_observer as co
from ziwago.memory import native_role_resonance as rr,native_knowledge_port as port

def compact_req(body,contexts,engine='multi',max_reads=4096):
    v=issue_compact_contextual_progressive_advisory(body,contexts=contexts,engine=engine,max_reads=max_reads)
    return u.CompactContextualProgressiveObserverRequest(contexts,v.wire,engine,max_reads)

def parity(a,b):
    neutral(a);neutral(b)
    assert a.native==b.native and a.status==b.status and a.external_status==b.external_status
    assert a.external_source_calls==b.external_source_calls and a.external_source_bytes==b.external_source_bytes
    x,y=a.inspection,b.inspection
    assert x.contexts==y.contexts and x.source_sharing==y.source_sharing
    assert x.standalone_equivalent_source_calls==y.standalone_equivalent_source_calls and x.standalone_plan_source_calls==y.standalone_plan_source_calls
    assert x.standalone_equivalent_source_bytes==y.standalone_equivalent_source_bytes and x.standalone_plan_source_bytes==y.standalone_plan_source_bytes
    assert x.advisory_sha!=y.advisory_sha and y.full_wire_sha==x.advisory_sha and y.paid_shared_table_bytes<=y.compact_wire_bytes<y.full_wire_bytes

def test_pure_exact_lossless_paid_tables_both_engines_and_partial_context():
    for split in (False,True):
        b,c=setup(split=split)
        for engine,ctx in (('single',c[:1]),('multi',c),('multi',tuple(reversed(c)))):
            issued=issue_contextual_progressive_advisory(b,contexts=ctx,engine=engine);full=issued.wire
            compact=pack_contextual_progressive_advisory(full);packet=decode(compact.wire,8<<20)
            private,untouched=_pack_issued(issued);assert private==compact and encode(untouched)==full
            assert unpack_contextual_progressive_advisory(compact.wire)==full
            assert pack_contextual_progressive_advisory(unpack_contextual_progressive_advisory(compact.wire))==compact
            assert compact.shared_table_bytes==len(encode(packet['shared'])) and len(compact.wire)<len(full)
            assert packet['full_wire_bytes']==len(full)
            # Every full local source proof order is preserved; only exact
            # canonical values are interned, not pin-free equal coordinates.
            d=decode(full,8<<20);rows=[p['receipt']['source_proofs']for cx in d['contexts']for p in cx['plans']if p['receipt']is not None]
            assert len(packet['shared']['source'])==len({encode(v)for rr0 in rows for v in rr0})
        if split:
            raw=b.dumps();obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='y:a9:0:0')
            b.write(encode(dict(obs,revision=1)),expected_prior=0)
            full=issue_contextual_progressive_advisory(b,contexts=c).wire
            packet=pack_contextual_progressive_advisory(full);assert unpack_contextual_progressive_advisory(packet.wire)==full
            d=decode(full,8<<20);assert d['contexts'][0]['status']=='stale_or_unqualified_residual' and all(p['receipt']is None for p in d['contexts'][0]['plans'])
        for engine,ctx in (('single',c[:1]),('multi',c)):
            full=issue_contextual_progressive_advisory(b,contexts=ctx,engine=engine,max_reads=1).wire
            p=pack_contextual_progressive_advisory(full)
            assert unpack_contextual_progressive_advisory(p.wire)==full and decode(full,8<<20)['actual_source_calls']==0

def test_pure_malformed_indexes_table_order_bytes_and_expansion():
    b,c=setup();full=issue_contextual_progressive_advisory(b,contexts=c).wire
    w=pack_contextual_progressive_advisory(full).wire
    def changed(mut):
        d=decode(w,8<<20);mut(d)
        # Recompute table-byte count so more than the header is tested.
        if 'shared'in d:d['shared_table_bytes']=len(encode(d['shared']))
        return encode(d)
    muts=(
        lambda d:d['batch']['contexts'][0]['plans'][0]['declared']['declared_queries'].__setitem__(0,True),
        lambda d:d['batch']['contexts'][0]['plans'][0]['declared']['declared_queries'].__setitem__(0,999999),
        lambda d:d['batch']['contexts'][0]['plans'][0]['declared']['declared_queries'].__setitem__(0,-1),
        lambda d:d['batch']['contexts'][0]['plans'][0]['declared']['declared_queries'].__setitem__(0,1),
        lambda d:d['shared']['source'].append(d['shared']['source'][0]),
        lambda d:d['shared']['source'].append(dict(d['shared']['source'][0],frame='f'*64)),
        lambda d:d['batch']['contexts'][0]['plans'][0]['receipt'].__setitem__('policy',{}),
        lambda d:d.__setitem__('full_wire_sha','0'*64),
        lambda d:d.__setitem__('full_wire_bytes',100),
        lambda d:d['batch']['contexts'].reverse(),
        lambda d:d['shared']['dependency'].reverse(),
        lambda d:d['batch']['contexts'][0]['plans'][0]['receipt']['ranking'].__setitem__('round_wire','ff'),
        lambda d:d['shared']['declaration'][0].__setitem__('from_role','forged-role'),
    )
    for mut in muts:
        with pytest.raises(ValueError):unpack_contextual_progressive_advisory(changed(mut))
    d=decode(w,8<<20);d['shared_table_bytes']-=1
    with pytest.raises(ValueError):unpack_contextual_progressive_advisory(encode(d))
    for bad in (b' '+w,w+b'\n',b'{}',b'{"version":"x","version":"x"}'):
        with pytest.raises(ValueError):unpack_contextual_progressive_advisory(bad)
    d=decode(full,8<<20);d['contexts'][0]['plans'][0]['receipt']['declared_queries'][0]['from_role']='forged'
    with pytest.raises(ValueError):pack_contextual_progressive_advisory(encode(d))

def test_actual_fresh_flat_and_exact_current_source_metadata(monkeypatch):
    b,c=setup();raw=b.dumps();old=g94_external()
    pairs=[(request(b,ctx,engine),compact_req(b,ctx,engine))for engine,ctx in (('single',c[:1]),('multi',c))]
    reads,frames,fw=instrument(monkeypatch)
    with actual(60011)as(q,a,h,other,weight_sha):
        stock=q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint()
        for source in (h,other):
            with rr.role_session(q,a.bank,source=source,mode='observe',record_dendrites=False)as published:
                n=g94_call(old,a).native
                for rf,rc in pairs:
                    assert unpack_contextual_progressive_advisory(rc.wire)==rf.wire
                    hits=[]
                    for r in (rf,rc,replace(rc,verification_mode='expand_compare')):
                        reads.clear();frames.clear();x=run(b,r,a);hits.append(x)
                        assert x.native==n and x.canonical_reissue_matched and x.native.native_c_fingerprint==source.fingerprint
                        assert x.external_source_calls==len(reads)==len(frames)==154 and x.external_source_bytes==sum(len(pk)+len(fw(f))for _,pk,f in reads)
                    parity(hits[0],hits[1]);parity(hits[0],hits[2])
                    assert hits[1].inspection.contexts==hits[2].inspection.contexts and hits[1].advisory_sha==hits[2].advisory_sha and hits[1].diagnostic_binding_sha!=hits[2].diagnostic_binding_sha
                assert not port._SESSION.get().events and not port._SESSION.get().windows
            assert published==[]
        assert stock==(q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint())and not a.bank.pages and raw==b.dumps()

def test_component_c_zap_no_acquisition_and_stale_or_altered_compact_refusal(monkeypatch):
    b,c=setup(split=True);raw=b.dumps();rf=request(b,c);rc=compact_req(b,c);old=g94_external()
    a,refs=native_fixture();lease=a.view.compose(*refs);torch=pytest.importorskip('torch')
    a.owner.chemistry=SimpleNamespace(tick=40,zone_atp=torch.tensor([.9,.05]),zone_ado=torch.zeros(2),phase='awake',s=SimpleNamespace(ach=.1,ne=.1,da=.1,ht=.1));bank=a.bank.fingerprint()
    reads,frames,fw=instrument(monkeypatch)
    def forbidden(*a,**kw):raise AssertionError('attempted native delivery')
    monkeypatch.setattr(port,'local_afferent',forbidden);monkeypatch.setattr(port.Session,'learn_observed',forbidden)
    with a.open(lease,mode='observe',budget=2,record_dendrites=False)as published:
        with port.knowledge_window(a.owner,torch.ones((1,64)),0)as w:
            x,y=run(b,rf,a),run(b,rc,a);parity(x,y)
            re=replace(rc,verification_mode='expand_compare');parity(x,run(b,re,a))
            reads.clear();z=run(b,re,a,u.commit_typed_observer_request(rc));assert z.status=='typed_advisory_request_refused'and not reads
            d=decode(rc.wire,8<<20);d['batch']['contexts'][0]['plans'][0]['declared']['declared_queries'][0]=99999
            reads.clear();z=run(b,replace(re,wire=encode(d)),a);assert z.status=='compact_contextual_transport_refused'and not reads and z.native is None
            assert y.native==g94_call(old,a).native and len(y.native.role_records)==3 and y.native.zap.deferred_roles==('relation',)
            cold=KnowledgeBody.loads(raw);reads.clear();z=run(cold,rc,a)
            assert z==y and all(o is cold for o,_,_ in reads)
            # Exact old full/contextual commitment cannot select compact.
            reads.clear();z=run(b,rc,a,u.commit_typed_observer_request(rf));assert z.status=='typed_advisory_request_refused'and not reads
            reads.clear();z=run(b,replace(rc,wire=rf.wire),a);assert z.status=='typed_advisory_version_refused'and not reads
            # Self-consistent forged FULL source/role/round trace can compress
            # and reconstruct, but current source reissue cannot match it.
            monkeypatch.setattr(co,'_receiver',forbidden)
            def forged_role_time(d):
                p=d['contexts'][0]['plans'][0]
                for h in (p['declared'],p['receipt']):
                    h['declared_queries'][0]['from_role']='forged-role'
                    h['declared_queries'][0]['time']='forged-time'
            for mut in (
                lambda d:d['contexts'][0]['plans'][0]['receipt']['source_proofs'][0].__setitem__('pins',[]),
                lambda d:d['contexts'][0]['plans'][0]['receipt']['ranking'].__setitem__('round_wire','ff'),
                lambda d:d['contexts'][0]['plans'][0]['receipt']['calibration'].__setitem__('threshold',999),
                lambda d:d['contexts'][0].__setitem__('key','forged-context'),forged_role_time):
                d=decode(rf.wire,8<<20);mut(d);fake=encode(d)
                v=pack_contextual_progressive_advisory(fake);assert unpack_contextual_progressive_advisory(v.wire)==fake
                for receiver_req in (rc,re):
                    z=run(b,replace(receiver_req,wire=v.wire),a);assert not z.canonical_reissue_matched and z.native is None
            foreign=KnowledgeBody.loads(encode(dict(decode(raw,16<<20),namespace='foreign-n60')))
            reads.clear();z=run(foreign,rc,a);assert not reads and not z.canonical_reissue_matched and z.native is None
            obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='y:a9:0:0')
            b.write(encode(dict(obs,revision=1)),expected_prior=0)
            for receiver_req in (rc,re):
                z=run(b,receiver_req,a);assert not z.canonical_reissue_matched and z.native is None
            new=compact_req(b,c);z=run(b,new,a);assert z.canonical_reissue_matched and z.native is None
            assert z.inspection.contexts[0].status=='stale_or_unqualified_residual'
            for engine,ctx in (('single',c[:1]),('multi',c)):
                small=compact_req(b,ctx,engine,max_reads=1);reads.clear();z=run(b,small,a)
                assert z.canonical_reissue_matched and z.native is None and not reads
            assert not w.delivered and not w.frame_rows and not w.local_rows
        assert not port._SESSION.get().events and not port._SESSION.get().windows and published==[]
    assert a.owner.chemistry.tick==40 and a.bank.fingerprint()==bank

def test_live_owner_revision_during_fresh_reissue_refuses_both_modes(monkeypatch):
    a,refs=native_fixture();lease=a.view.compose(*refs)
    def forbidden(*a,**kw):raise AssertionError('mutated source reached stock metadata')
    monkeypatch.setattr(co,'_receiver',forbidden)
    with a.open(lease,mode='observe',record_dendrites=False):
        for mode in ('reissue_compact','expand_compare'):
            b,c=setup();raw=b.dumps();r=replace(compact_req(b,c),verification_mode=mode)
            obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='y:a0:0:0')
            original=KnowledgeBody.read;target=c[-1].requests[-1].candidates[-1].packet
            def mutated(self,packet):
                if self is b and packet==target:self.write(encode(dict(obs,revision=1)),expected_prior=0)
                return original(self,packet)
            with monkeypatch.context()as mp:
                mp.setattr(KnowledgeBody,'read',mutated)
                with pytest.raises(ValueError,match='current source changed during batch'):run(b,r,a)
