"""Independent actual G108 union vs legacy N49 observer contracts."""
from dataclasses import replace
from types import SimpleNamespace
import pytest
from ..hkb.body import KnowledgeBody,Frame
from ..hkb.contract import decode,encode
from ..goa_orange_integration.contrastive_geometry_advisory import issue_contrastive_advisory
from ..goa_orange_integration import current_contrastive_set as sets
from ..goa_orange_integration_review.test_prepared_geometry_batch import instrument
from ..goa_orange_native.test_role_bridge import fixture as native_fixture
from . import contrastive_observer as co
from .union_contrastive_observer import inspect_union_current_contrastive_observer
from .test_contrastive_observer import current,actual,neutral,observe
from ziwago.memory import native_role_resonance as rr,native_knowledge_port as port


def union(ext,receiver,**kw):
    body,args,wire=ext
    return inspect_union_current_contrastive_observer(body,**(args|kw),wire=wire,receiver=receiver)


def both(ext,a,reads,frames,fw):
    reads.clear();frames.clear();old=observe(ext,a);order=tuple(q for _,q,_ in reads);sizes=(len(reads),len(frames),sum(len(q)+len(fw(f))for _,q,f in reads))
    # fw() above is original method, not instrumented.
    reads.clear();frames.clear();new=union(ext,a);neutral(new)
    assert new==old and tuple(q for _,q,_ in reads)==order
    assert (len(reads),len(frames),sum(len(q)+len(fw(f))for _,q,f in reads))==sizes
    assert new.external_source_calls==sizes[0] and new.external_source_bytes==sizes[2]
    return new


def test_legacy_and_union_exact_real_flat_repeated_source_contexts(monkeypatch):
    # Actual independent HKB authored groups, two real explicit source-only
    # stock scopes. No external→native learned/physical association.
    ext=current(seed=50021,groups=13,calibrated=True);body,args,wire=ext;raw=body.dumps();reads,frames,fw=instrument(monkeypatch)
    engines=[];stock=sets.union_rank_current_contrastive
    def counted(*a,**kw):
        x=stock(*a,**kw);engines.append(x.engine);return x
    monkeypatch.setattr(sets,'union_rank_current_contrastive',counted)
    with actual(50011)as(q,a,h,other,weight_sha):
        before=q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint()
        for i,source in enumerate((h,other)):
            with rr.role_session(q,a.bank,source=source,mode='observe',record_dendrites=False)as published:
                for _ in range(2):
                    x=both(ext,a,reads,frames,fw)
                    assert x.status=='source_only_or_unaddressed_observer'and x.external_status=='insufficient_groups_full_set'and x.native.native_c_fingerprint==source.fingerprint
                    assert x.calibration.query_group==11 and x.calibration.projection_binding_sha==decode(wire,8<<20)['projection_binding']
                    assert x.external_source_calls==93 and len(x.external_proofs)==93 and x.native.zap is None and not x.native.role_records
                assert published==[] and not port._SESSION.get().windows and not port._SESSION.get().events
            assert published==[] and port._SESSION.get()is None
        assert before==(q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint())and not a.bank.pages and body.dumps()==raw
    assert engines==['union']*4


def test_actual_acquired_component_zero_window_and_zero_tick_window_ZAP_parity(monkeypatch):
    ext=current(seed=50023,groups=20,calibrated=True);body,args,wire=ext;a,refs=native_fixture();lease=a.view.compose(*refs)
    torch=pytest.importorskip('torch');a.owner.chemistry=SimpleNamespace(tick=40,zone_atp=torch.tensor([.9,.05]),zone_ado=torch.zeros(2),phase='awake',s=SimpleNamespace(ach=.1,ne=.1,da=.1,ht=.1));bank=a.bank.fingerprint()
    reads,frames,fw=instrument(monkeypatch)
    def forbid(*a,**kw):raise AssertionError('observer attempted physical delivery/activation/learning')
    monkeypatch.setattr(port,'local_afferent',forbid);monkeypatch.setattr(port.Session,'learn_observed',forbid)
    with a.open(lease,mode='observe',budget=2,record_dendrites=False)as published:
        x=both(ext,a,reads,frames,fw);assert x.external_status=='candidate_set_only'and x.native.zap is None and len(x.native.role_records)==3
        assert x.external_source_calls==149 and x.calibration.query_group==18 and x.calibration.threshold is not None
        assert not port._SESSION.get().windows and not port._SESSION.get().events
        with port.knowledge_window(a.owner,torch.ones((1,64)),0)as w:
            with monkeypatch.context()as mk:
                mk.setattr(a.bank,'plan',forbid);y=both(ext,a,reads,frames,fw)
            assert y.native.zap is not None and y.native.zap.deferred_roles==('relation',)and y.native.zap.active_zones==(0,)
            assert y.native.native_c_fingerprint==lease.h.fingerprint and not w.delivered and not w.frame_rows
        assert published==[] and not port._SESSION.get().windows and not port._SESSION.get().events
    assert a.bank.fingerprint()==bank and a.owner.chemistry.tick==40


def test_raw_remains_legacy_group_stale_malformed_foreign_cold_and_alias(monkeypatch):
    ext=current(seed=50027,groups=13,calibrated=True);b,args,wire=ext;raw=b.dumps();a,refs=native_fixture();lease=a.view.compose(*refs);foreign_native,_=native_fixture()
    raw_ext=current(seed=50029);reads,frames,fw=instrument(monkeypatch)
    with a.open(lease,mode='observe',record_dendrites=False):
        with pytest.raises(ValueError,match='raw rank remains legacy'):union(raw_ext,a)
        assert not reads and not frames
        assert observe(raw_ext,a).external_status=='numeric_ranking_only'
        reads.clear();frames.clear();wrong_group=(b,args|dict(query_group=12),wire)
        x=both(wrong_group,a,reads,frames,fw);assert x.status=='contrastive_advisory_stale_or_altered'and x.native is None and x.external_source_calls==93
        with pytest.raises(ValueError):union(ext,a,query_group=10)
        alias=replace(args['candidates'][0],packet=b' '+args['candidates'][0].packet+b'\n')
        alt=(b,args|dict(candidates=(alias,*args['candidates'][1:])),wire)
        x=both(alt,a,reads,frames,fw);assert x.native is not None and x.external_source_calls==93
        reads.clear();frames.clear()
        with pytest.raises(ValueError):union((b,args,b''),a)
        assert not reads
        forged=bytearray(wire);forged[20]^=1
        x=both((b,args,bytes(forged)),a,reads,frames,fw);assert x.status=='contrastive_advisory_stale_or_altered'and x.native is None
        clone=KnowledgeBody.loads(raw);x=both((clone,args,wire),a,reads,frames,fw);assert x.native is not None and all(o is clone for o,_,_ in reads)
        foreign=KnowledgeBody.loads(encode(dict(decode(raw,16<<20),namespace='foreign-n50')))
        x=both((foreign,args,wire),a,reads,frames,fw);assert x.external_source_calls==0 and not reads and x.native is None
        foreign_wire=issue_contrastive_advisory(foreign,**args).wire
        x=both((foreign,args,foreign_wire),a,reads,frames,fw);assert x.status=='contrastive_scope_refused'and x.external_status=='foreign_namespace'and x.native is None
        x=both(ext,foreign_native,reads,frames,fw);assert x.status=='native_receiver_refused'and x.native is None
        # Same-value residual source revision makes both exact current
        # reissues stale; no native inspection, including exact refusal wire.
        obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='y:a9:0:0')
        b.write(encode(dict(obs,revision=1)),expected_prior=0)
        x=both(ext,a,reads,frames,fw);assert x.status=='contrastive_advisory_stale_or_altered'and x.native is None
        stale=issue_contrastive_advisory(b,**args,engine='union');assert stale.status=='stale_or_unqualified_residual'
        x=both((b,args,stale.wire),a,reads,frames,fw);assert x.status=='contrastive_scope_refused'and x.native is None


def test_current_source_mutation_union_and_legacy_refuse_before_native(monkeypatch):
    ext=current(seed=50031,groups=13,calibrated=True);b,args,wire=ext;raw=b.dumps();a,refs=native_fixture();lease=a.view.compose(*refs)
    frame=Frame.wire
    def forbidden(*a,**kw):raise AssertionError('changed source reached native receiver')
    monkeypatch.setattr(co,'_receiver',forbidden)
    with a.open(lease,mode='observe',record_dendrites=False):
        for fn in (observe,union):
            c=KnowledgeBody.loads(raw);seen=[]
            def changed(self,*a,**kw):
                out=frame(self,*a,**kw)
                if not seen:
                    obs=next(o for op,o in decode(c.dumps(),16<<20)['actions']if op=='write'and o['source']=='y:a0:0:0')
                    c.write(encode(dict(obs,revision=1)),expected_prior=0);seen.append(True)
                return out
            with monkeypatch.context()as mk:
                mk.setattr(Frame,'wire',changed)
                with pytest.raises(ValueError,match='current source changed during batch'):fn((c,args,wire),a)
            assert seen
        # Source changes after canonical exact reissue also refuse before
        # actual incoming native metadata; explicit union request preserved.
        stock=co.issue_contrastive_advisory
        def changed(body,**kw):
            assert kw['engine']=='union';z=stock(body,**kw)
            obs=next(o for op,o in decode(body.dumps(),16<<20)['actions']if op=='write'and o['source']=='y:a0:0:0')
            body.write(encode(dict(obs,revision=1)),expected_prior=0);return z
        with monkeypatch.context()as mk:
            mk.setattr(co,'issue_contrastive_advisory',changed)
            with pytest.raises(ValueError,match='external source changed during contrastive advisory reissue'):union(ext,a)
        assert not port._SESSION.get().events and not port._SESSION.get().windows
