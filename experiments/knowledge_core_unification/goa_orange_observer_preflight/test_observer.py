"""Actual stock ContextVar and live bank component tests; no physical ticks."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import json
import numpy as np
import pytest
from ..hkb.contract import decode,encode
from ..goa_orange_integration_review.test_current_geometry_batch_pool_review import fixture as external_fixture
from ..goa_orange_integration.geometry_advisory import issue_geometry_advisory
from ..goa_orange_native.test_role_bridge import fixture as native_fixture
from .observer import inspect_current_observer
from ziwago.memory import native_knowledge_port as port,native_role_resonance as rr
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode,ROLES,digest
from ziwago.memory.native_knowledge_coordinates import CoordinateView
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort


def external():
    body,s,r,t,u,basis,m,f,rev=external_fixture();ns=body._owner.namespace;plans=(m,f,rev)
    wire=issue_geometry_advisory(body,namespace=ns,plans=plans).wire
    return body,ns,plans,wire


def call(ext,adapter,**kw):
    body,ns,plans,wire=ext
    return inspect_current_observer(body,namespace=ns,plans=plans,wire=wire,receiver=adapter,**kw)


def assert_neutral(out):
    assert not out.source_authenticated and not out.source_association_verified and not out.actual_native_admission
    assert out.native_role_lease is None and not out.execution_permitted and not out.old_skill_current_positive
    assert out.physical_ticks_added==out.readout_changes==0
    assert any('C1_original_selected' in v for v in out.missing)and any('E1_independently_current_distinct_old_skill' in v for v in out.missing)
    if out.native:
        assert out.native.physical_clock_incarnation is None and out.native.physical_resonance_tick is None
        assert not out.native.acquired_role_origin_verified and not out.native.source_association_verified


def test_actual_context_owned_acquired_role_transaction_no_window_and_existing_zero_tick_window(monkeypatch):
    # Acquired role metadata from stock component CAS, synthetic Events.
    # No claim of actual physiological acquisition or learned behavior.
    ext=external();body,ns,plans,wire=ext;raw=body.dumps();a,refs=native_fixture();lease=a.view.compose(*refs)
    before=a.bank.fingerprint();c=lease.h.fingerprint
    missing=call(ext,a);assert missing.status=='no_current_native_receiver' and missing.native is None;assert_neutral(missing)
    d=decode(wire);assert missing.external_source_calls==d['actual_source_calls'] and len(missing.external_proofs)==len(d['source_proofs'])
    assert {q.from_role for q in missing.external_declared}=={'observer','object'}
    torch=pytest.importorskip('torch');a.owner.chemistry=SimpleNamespace(tick=40,zone_atp=torch.tensor([.9,.05]),zone_ado=torch.zeros(2),phase='awake',s=SimpleNamespace(ach=.1,ne=.1,da=.1,ht=.1))
    def prohibited(*a,**kw):raise AssertionError('preflight tried physical execution or learning')
    monkeypatch.setattr(port,'local_afferent',prohibited);monkeypatch.setattr(port.Session,'learn_observed',prohibited)
    with a.open(lease,mode='observe',budget=2,record_dendrites=False)as published:
        s=port._SESSION.get();bound=rr._BIND.get();out=call(ext,a);assert_neutral(out)
        n=out.native;assert out.status=='native_observe_metadata_only' and n.native_c_fingerprint==c
        assert n.native_role_widths==(24,24,16)and n.native_context_epoch==lease.context_epoch and n.native_lease_lineage==lease.lineage
        assert n.zap is None and 'actual_incoming_role_window_ZAP'in out.missing and len(n.role_records)==3
        assert all(q.external_cue64_sha!=c for q in out.external_declared)
        for pin,ref in zip(n.role_records,refs,strict=True):
            assert (pin.role,pin.page_key,pin.page_revision,pin.page_sha,pin.field_sha,pin.page_revision_event_key)==(ref.role,ref.key,ref.revision,ref.page_sha,ref.field_sha,ref.event)
            assert pin.page_event_kind=='stored_revision_label_not_physical_role_origin'
        # Caller opens an actual stock RoleWindow with test input; no physical
        # afferent, finish, event or tick. Observer may read only incoming plan.
        ca3=torch.ones((1,64));with_window=port.knowledge_window(a.owner,ca3,0)
        with with_window as w:
            assert type(w)is rr.RoleWindow
            # No extra ZAP planning from observer; current live Activation only.
            with monkeypatch.context()as mk:
                mk.setattr(a.bank,'plan',prohibited)
                z=call(ext,a)
            assert_neutral(z);assert z.status=='native_observe_metadata_only' and z.native.zap is not None
            zap=z.native.zap
            assert zap.source==w.plan.source==c and zap.active_zones==w.plan.zones==(0,)
            assert zap.energy==w.plan.energy and zap.weights==w.plan.weights and zap.features_sha==digest(w.plan.features)
            assert zap.window_position==0 and zap.window_start_label==40 and zap.ca3_sha==w.ca3
            assert zap.deferred_roles==('relation',) and tuple(v[2]for v in zap.role_order)==('object','context')
            assert not zap.physical_delivery_performed and not w.delivered and not w.frame_rows and not w.local_rows
            assert z.diagnostic_binding_sha!=out.diagnostic_binding_sha
            # Changed incoming metadata is rejected rather than regenerated.
            prior=w.readout;w.readout=[*prior[:-1],dict(prior[-1],geometry='0'*64)]
            refused=call(ext,a);assert refused.status=='native_receiver_refused' and refused.native is None and 'incoming native role plan mismatch'in refused.missing
            w.readout=prior
            oldplan=w.plan;features=np.array(oldplan.features,copy=True);features[:,0]+=1.
            w.plan=replace(oldplan,features=features)
            invalid=call(ext,a);assert invalid.status=="native_receiver_refused" and invalid.native is None
            assert "incoming ZAP feature bytes differ from native C64" in invalid.missing
            w.plan=oldplan
        assert not s.events and not s.windows and published==[] and rr._BIND.get()is bound and a.owner.chemistry.tick==40
    assert published==[] and port._SESSION.get()is None and rr._BIND.get()is None
    assert a.bank.fingerprint()==before and body.dumps()==raw


def test_stale_advisory_and_foreign_live_receiver_no_partial_metadata():
    ext=external();body,ns,plans,wire=ext;a,refs=native_fixture();lease=a.view.compose(*refs);foreign,other=native_fixture()
    assert foreign.bank.fingerprint()==a.bank.fingerprint() and foreign.view.compose(*other).h.fingerprint==lease.h.fingerprint
    with a.open(lease,mode='observe',record_dendrites=False):
        x=call(ext,foreign);assert x.status=='native_receiver_refused' and x.native is None and 'foreign native session owner or bank'in x.missing
        forged=bytearray(wire);forged[20]^=1
        y=call((body,ns,plans,bytes(forged)),a);assert y.status=='external_advisory_stale_or_altered'and y.native is None and y.external_source_calls>0
        obs=next(o for op,o in decode(body.dumps())['actions']if op=='write'and o['source']=='a:0')
        body.write(encode(dict(obs,revision=1)),expected_prior=0)
        old=call(ext,a);assert old.status=='external_advisory_stale_or_altered' and old.native is None and old.external_source_calls>0
        fresh=issue_geometry_advisory(body,namespace=ns,plans=plans).wire
        z=call((body,ns,plans,fresh),a);assert_neutral(z);assert z.native.native_c_fingerprint==lease.h.fingerprint
        assert z.advisory_sha!=y.advisory_sha and z.external_proofs
    # View revision invalidates actual active role binding; do not recompose.
    with pytest.raises(ValueError,match='stale or foreign coordinate lease'):
        with a.open(lease,mode='observe',record_dendrites=False):
            a.view.reset_context();z=call((body,ns,plans,fresh),a)
            assert z.status=='native_receiver_refused'and z.native is None
    assert port._SESSION.get()is None


def test_active_mode_and_source_only_do_not_become_admitted():
    ext=external();a,refs=native_fixture();lease=a.view.compose(*refs)
    with a.open(lease,mode='C',record_dendrites=False):
        z=call(ext,a);assert_neutral(z);assert z.status=='native_mode_refused'and z.native.mode=='C'
    with rr.role_session(a.owner,a.bank,source=lease.h,mode='observe',record_dendrites=False):
        z=call(ext,a);assert_neutral(z);assert z.status=='source_only_or_unaddressed_observer' and not z.native.role_records and z.native.zap is None
        assert z.native.native_c_fingerprint==lease.h.fingerprint and 'actual_acquired_role_lease'in z.missing
    with port.knowledge_session(a.owner,a.bank,lease.h,mode='observe'):
        z=call(ext,a);assert_neutral(z);assert z.status=='source_only_or_unaddressed_observer'
    body,ns,plans,_=ext;wire=issue_geometry_advisory(body,namespace=ns,plans=plans,max_reads=1).wire
    z=call((body,ns,plans,wire),a,max_reads=1);assert z.status=='external_scope_refused' and z.native is None and z.external_source_calls==0


def test_real_fresh_flat_source_only_session_zero_ticks_no_old_skill_admission():
    """Real stock Flat owner; source code is caller fixture, no teaching/ticks."""
    torch=pytest.importorskip('torch')
    from experiments.multidimensional_knowledge.hmt14_predictive_horizon import fixture
    ext=external();rng=np.random.default_rng(46031)
    with TemporaryDirectory()as td:
        root=Path(td);(root/'vocab.json').write_text(json.dumps({chr(97+i):i for i in range(9)}));(root/'merges.txt').write_text('#version: 0.2\n')
        owner=fixture.owner(46031,root)
        try:
            bank=NativeKnowledgeCore(owner.moe_cortex.n_columns);view=CoordinateView(owner,bank);a=NKB2GeometryPort(owner,bank,view)
            h=HarmonicCode.from_fields(bank.layout,[rng.normal(size=n)for n in bank.layout.roles])
            before=(owner.chemistry.tick,owner.moe_cortex.global_clock_tick,fixture.weight_sha(owner),bank.fingerprint())
            with rr.role_session(owner,bank,source=h,mode='observe',record_dendrites=False)as windows:
                z=call(ext,a);assert_neutral(z)
                assert z.status=='source_only_or_unaddressed_observer'and z.native.native_c_fingerprint==h.fingerprint and not z.native.role_records
                assert not port._SESSION.get().events and not port._SESSION.get().windows
            assert windows==[] and not bank.pages
            assert before==(owner.chemistry.tick,owner.moe_cortex.global_clock_tick,fixture.weight_sha(owner),bank.fingerprint())
        finally:owner.close()


def test_external_revision_during_native_metadata_check_fails_closed(monkeypatch):
    from . import observer
    ext=external();body,ns,plans,wire=ext;a,refs=native_fixture();lease=a.view.compose(*refs)
    stock=observer._receiver;seen=[]
    def changed(adapter):
        x=stock(adapter)
        obs=next(o for op,o in decode(body.dumps())['actions']if op=='write'and o['source']=='a:0')
        body.write(encode(dict(obs,revision=1)),expected_prior=0);seen.append(True)
        return x
    monkeypatch.setattr(observer,'_receiver',changed)
    with a.open(lease,mode='observe',record_dendrites=False):
        with pytest.raises(ValueError,match='external source changed during receiver preflight'):call(ext,a)
        assert seen and not port._SESSION.get().events and not port._SESSION.get().windows
