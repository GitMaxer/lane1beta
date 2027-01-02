"""N62 structured exact current emission; same source proof and stock metadata."""
from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace
import pytest
from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode,decode
from ..goa_orange_integration.test_multi_calibrated_progressive_context import setup
from ..goa_orange_integration.test_multi_orientation_progressive_context import setup as family_setup
from ..goa_orange_integration.contextual_progressive_advisory import issue_contextual_progressive_advisory
from ..goa_orange_integration.compact_contextual_progressive_advisory import (pack_contextual_progressive_advisory,
    unpack_contextual_progressive_advisory,issue_compact_contextual_progressive_advisory)
from ..goa_orange_integration.structured_contextual_progressive_advisory import (_issue_structured_current,_compact_structured,
    issue_structured_compact_contextual_progressive_advisory,_FullStream)
from ..goa_orange_integration_review.test_prepared_geometry_batch import instrument
from ..goa_orange_native.test_role_bridge import fixture as native_fixture
from .test_observer import external as g94_external,call as g94_call
from .test_contrastive_observer import actual
from .test_contextual_progressive_observer import request,run
from .test_compact_contextual_progressive_observer import compact_req,parity
from .test_typed_observer_dispatch import neutral
from . import typed_observer_dispatch as u,contextual_progressive_observer as co
from ..goa_orange_integration import structured_contextual_progressive_advisory as ss
from ziwago.memory import native_role_resonance as rr,native_knowledge_port as port

def structured_req(body,contexts,engine='multi',max_reads=4096,mode='structured_reissue'):
    v=issue_structured_compact_contextual_progressive_advisory(body,contexts=contexts,engine=engine,max_reads=max_reads)
    return u.CompactContextualProgressiveObserverRequest(contexts,v.wire,engine,max_reads,mode)

def exact(body,contexts,engine,max_reads=4096):
    full=issue_contextual_progressive_advisory(body,contexts=contexts,engine=engine,max_reads=max_reads)
    expected=pack_contextual_progressive_advisory(full.wire)
    current=_issue_structured_current(body,contexts=contexts,engine=engine,max_reads=max_reads,expected_full=full.wire)
    assert current.matched_full and current.full_sha==sha256(full.wire).hexdigest() and current.full_bytes==len(full.wire)
    assert encode(current.doc)==full.wire
    compact=_compact_structured(current,body)
    assert compact==expected and unpack_contextual_progressive_advisory(compact.wire)==full.wire
    assert compact==issue_structured_compact_contextual_progressive_advisory(body,contexts=contexts,engine=engine,max_reads=max_reads)
    return full,compact,current

def test_exact_stream_and_compact_all_engines_alias_order_stale_and_caps():
    for split in (False,True):
        b,c=setup(split=split)
        for engine,ctx in (('single',c[:1]),('multi',c),('multi',tuple(reversed(c)))):
            full,compact,current=exact(b,ctx,engine)
            assert current.declaration_cache_entries>0 and current.proof_cache_entries>0
        # Alias retains actual raw receipt identity despite canonical Query.
        q=c[0].requests[0];alias=replace(q.candidates[0],packet=b' '+q.candidates[0].packet+b'\n')
        cq=replace(q,candidates=(alias,*q.candidates[1:]))
        alt=(replace(c[0],requests=(cq,*c[0].requests[1:])),*c[1:])
        a,_,_=exact(b,alt,'multi')
        baseline=issue_contextual_progressive_advisory(b,contexts=c)
        assert a.wire!=baseline.wire
        da,db=decode(a.wire,8<<20),decode(baseline.wire,8<<20)
        assert da['contexts'][0]['plans'][0]['receipt']==db['contexts'][0]['plans'][0]['receipt']
        if split:
            raw=b.dumps();obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='y:a9:0:0')
            b.write(encode(dict(obs,revision=1)),expected_prior=0)
            full,_,cur=exact(b,c,'multi');assert cur.doc['contexts'][0]['status']=='stale_or_unqualified_residual'
        for engine,ctx in (('single',c[:1]),('multi',c)):
            full,_,current=exact(b,ctx,engine,max_reads=1);assert current.doc['actual_source_calls']==0
    b,c=family_setup();full,_,cur=exact(b,c,'multi_orientation')
    assert cur.doc['source_sharing']['models_derived']==3
    bad=(replace(c[0],proof=replace(c[0].proof,orientation=replace(c[0].proof.orientation,selection_mrr=.123))),*c[1:])
    full,_,cur=exact(b,bad,'multi_orientation')
    assert cur.doc['contexts'][0]['status']=='stale_or_unqualified_model'
    # Equal length but different bytes must not be accepted by stream even
    # if a caller attempts to present only a known digest/length.
    expected=bytearray(full.wire);expected[-2]^=1
    cur=_issue_structured_current(b,contexts=bad,engine='multi_orientation',max_reads=4096,expected_full=bytes(expected))
    assert not cur.matched_full and cur.full_bytes==len(expected)
    # Strict full-byte cap, not merely sum of compact bytes.
    st=_FullStream();st.add(b'x'*(8<<20))
    with pytest.raises(ValueError):st.add(b'!')

def test_actual_fresh_flat_exact_stock_current_sources_and_two_structured_modes(monkeypatch):
    b,c=setup();raw=b.dumps();old=g94_external()
    rf=request(b,c);old_req=compact_req(b,c);sr=structured_req(b,c)
    assert old_req.wire==sr.wire and unpack_contextual_progressive_advisory(sr.wire)==rf.wire
    rs=(rf,old_req,replace(old_req,verification_mode='expand_compare'),sr,replace(sr,verification_mode='structured_expand_compare'))
    reads,frames,fw=instrument(monkeypatch)
    with actual(62011)as(q,a,h,other,weight_sha):
        stock=q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint()
        for source in (h,other):
            with rr.role_session(q,a.bank,source=source,mode='observe',record_dendrites=False)as published:
                n=g94_call(old,a).native;results=[]
                for r in rs:
                    reads.clear();frames.clear();x=run(b,r,a);neutral(x);results.append(x)
                    assert x.canonical_reissue_matched and x.native==n and x.native.native_c_fingerprint==source.fingerprint
                    assert x.external_source_calls==len(reads)==len(frames)==154 and x.external_source_bytes==sum(len(pk)+len(fw(f))for _,pk,f in reads)
                for x in results[1:]:parity(results[0],x)
                assert not port._SESSION.get().events and not port._SESSION.get().windows
            assert published==[]
        assert stock==(q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint())and not a.bank.pages and raw==b.dumps()

def test_structured_family_component_exact_and_current_refusal(monkeypatch):
    b,c=family_setup();raw=b.dumps();rf=request(b,c,'multi_orientation');r=structured_req(b,c,'multi_orientation')
    re=replace(r,verification_mode='structured_expand_compare')
    old=g94_external();a,refs=native_fixture();lease=a.view.compose(*refs);torch=pytest.importorskip('torch')
    a.owner.chemistry=SimpleNamespace(tick=40,zone_atp=torch.tensor([.9,.05]),zone_ado=torch.zeros(2),phase='awake',s=SimpleNamespace(ach=.1,ne=.1,da=.1,ht=.1));bank=a.bank.fingerprint()
    reads,frames,fw=instrument(monkeypatch)
    def forbidden(*a,**kw):raise AssertionError('attempted native delivery')
    monkeypatch.setattr(port,'local_afferent',forbidden);monkeypatch.setattr(port.Session,'learn_observed',forbidden)
    with a.open(lease,mode='observe',budget=2,record_dendrites=False)as published:
        with port.knowledge_window(a.owner,torch.ones((1,64)),0)as w:
            x,y,z=(run(b,q,a)for q in (rf,r,re));parity(x,y);parity(x,z)
            assert y.native==g94_call(old,a).native and len(y.native.role_records)==3 and y.native.zap.deferred_roles==('relation',)
            cold=KnowledgeBody.loads(raw)
            for req,expected in ((r,y),(re,z)):
                reads.clear();assert run(cold,req,a)==expected and all(o is cold for o,_,_ in reads)
            monkeypatch.setattr(co,'_receiver',forbidden)
            reads.clear();v=run(b,re,a,u.commit_typed_observer_request(r));assert v.status=='typed_advisory_request_refused'and not reads
            reads.clear();v=run(b,replace(re,wire=rf.wire),a);assert v.status=='typed_advisory_version_refused'and not reads
            d=decode(r.wire,8<<20);d['batch']['contexts'][0]['plans'][0]['declared']['declared_queries'][0]=99999
            reads.clear();v=run(b,replace(re,wire=encode(d)),a);assert v.status=='compact_contextual_transport_refused'and not reads
            # A self-consistent forged compact packet is still never evidence.
            for mut in (
                lambda d:d['contexts'][0]['plans'][0]['receipt']['source_proofs'][0].__setitem__('pins',[]),
                lambda d:d['contexts'][0]['plans'][0]['receipt']['ranking'].__setitem__('round_wire','ff'),
                lambda d:d['contexts'][0].__setitem__('key','forged')):
                d=decode(rf.wire,8<<20);mut(d);fake=pack_contextual_progressive_advisory(encode(d))
                for req in (r,re):
                    v=run(b,replace(req,wire=fake.wire),a);assert not v.canonical_reissue_matched and v.native is None
            # Explicit source role/time declarations cannot be rewritten.
            d=decode(rf.wire,8<<20);p=d['contexts'][0]['plans'][0]
            for obj in (p['declared'],p['receipt']):
                obj['declared_queries'][0]['from_role']='forged';obj['declared_queries'][0]['time']='forged-time'
            fake=pack_contextual_progressive_advisory(encode(d))
            for req in (r,re):
                v=run(b,replace(req,wire=fake.wire),a);assert not v.canonical_reissue_matched and v.native is None
            foreign=KnowledgeBody.loads(encode(dict(decode(raw,16<<20),namespace='foreign-n62')))
            for req in (r,re):
                reads.clear();v=run(foreign,req,a);assert not reads and not v.canonical_reissue_matched and v.native is None
            obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='y:a0:0:0')
            b.write(encode(dict(obs,revision=1)),expected_prior=0)
            for req in (r,re):
                v=run(b,req,a);assert not v.canonical_reissue_matched and v.native is None
            for mode in ('structured_reissue','structured_expand_compare'):
                current=structured_req(b,c,'multi_orientation',mode=mode);v=run(b,current,a)
                assert v.canonical_reissue_matched and v.native is None and v.external_status=='stale_or_unqualified_model'
                small=structured_req(b,c,'multi_orientation',max_reads=1,mode=mode);reads.clear();v=run(b,small,a)
                assert v.canonical_reissue_matched and v.native is None and not reads
            assert not w.delivered and not w.frame_rows and not w.local_rows
        assert not port._SESSION.get().events and not port._SESSION.get().windows and published==[]
    assert a.owner.chemistry.tick==40 and a.bank.fingerprint()==bank

def test_mutation_after_source_acquisition_during_stream_refuses_before_native(monkeypatch):
    a,refs=native_fixture();lease=a.view.compose(*refs)
    def forbidden(*a,**kw):raise AssertionError('mutated source reached native metadata')
    monkeypatch.setattr(co,'_receiver',forbidden)
    with a.open(lease,mode='observe',record_dendrites=False):
        for mode in ('structured_reissue','structured_expand_compare'):
            b,c=setup();raw=b.dumps();r=structured_req(b,c,mode=mode)
            obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='y:a0:0:0')
            original=ss._contextual_plan;done=[False]
            def changed(*args,**kw):
                plan=original(*args,**kw)
                if not done[0]:done[0]=True;b.write(encode(dict(obs,revision=1)),expected_prior=0)
                return plan
            with monkeypatch.context()as mp:
                mp.setattr(ss,'_contextual_plan',changed)
                with pytest.raises(ValueError,match='source changed'):run(b,r,a)
            assert done[0]
