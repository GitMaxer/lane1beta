"""Real fresh Flat and actual stock component ContextVars, zero-tick negatives."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import contextmanager
from types import SimpleNamespace
import random,json
import numpy as np
import pytest
from ..goa_orange_observer_preflight.test_observer import external
from ..goa_orange_native.test_role_bridge import fixture as native_fixture
from ..goa_orange_integration.geometry_advisory import issue_geometry_advisory
from . import state_pins as sp
from .comparability import ObservationComparison
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode
from ziwago.memory.native_knowledge_coordinates import CoordinateView
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort
from ziwago.memory import native_role_resonance as rr,native_knowledge_port as port
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
from ..hkb.contract import decode,encode


@contextmanager
def actual(seed):
    torch=pytest.importorskip('torch')
    from experiments.multidimensional_knowledge.hmt14_predictive_horizon import fixture
    with TemporaryDirectory()as td:
        root=Path(td);(root/'vocab.json').write_text(json.dumps({chr(97+i):i for i in range(9)}));(root/'merges.txt').write_text('#version: 0.2\n')
        owner=fixture.owner(seed,root)
        try:
            bank=NativeKnowledgeCore(owner.moe_cortex.n_columns);view=CoordinateView(owner,bank);a=NKB2GeometryPort(owner,bank,view)
            rng=np.random.default_rng(seed);h=HarmonicCode.from_fields(bank.layout,[rng.normal(size=n)for n in bank.layout.roles]);other=HarmonicCode.from_fields(bank.layout,[rng.normal(size=n)for n in bank.layout.roles])
            yield owner,a,h,other
        finally:owner.close()


def caps(session,ext,**kw):
    b,ns,plans,wire=ext
    return session.capture(namespace=ns,plans=plans,wire=wire,**kw)


def matches(out):
    assert out.status=='native_trial_not_comparable_qualified_evidence_missing'and not out.execution_permitted and not out.actual_native_admission
    assert not out.complete_runtime_equivalence and not out.complete_weight_equivalence and not out.physical_clock_authenticated
    assert not out.old_skill_current_positive and not out.source_association_verified and not out.matched_nonzero_dose and out.physical_ticks_added==0
    return {x.field:x.result for x in out.checks}


def test_actual_fresh_flat_same_runtime_different_incoming_C_separate_ZAP_and_unqualified_clock():
    ext=external();body=ext[0]
    with actual(47011)as (q,a,h,other):
        session=ObservationComparison(body,a);bank=a.bank.fingerprint();clock=(q.chemistry.tick,q.moe_cortex.global_clock_tick)
        # Initialize existing export's local RNG lazily before timing/samples.
        baseline=capture_native_checkpoint(q)
        with rr.role_session(q,a.bank,source=h,mode='observe',record_dendrites=False)as windows:
            x=caps(session,ext,exact_runtime=True);same=caps(session,ext,exact_runtime=True);compact=caps(session,ext)
            assert not port._SESSION.get().events and not port._SESSION.get().windows
        assert windows==[]
        with rr.role_session(q,a.bank,source=other,mode='observe',record_dendrites=False):
            different=caps(session,ext,exact_runtime=True)
        assert x.runtime_export.runtime_sha==same.runtime_export.runtime_sha==different.runtime_export.runtime_sha==baseline.state['runtime_sha256']
        assert x.registered_weights.weight_sha==same.registered_weights.weight_sha==compact.registered_weights.weight_sha==different.registered_weights.weight_sha
        assert x.observer.native.native_c_fingerprint==h.fingerprint and different.observer.native.native_c_fingerprint==other.fingerprint
        m=matches(session.compare(x,same));assert m['canonical_runtime_export']==m['native_C64']==m['registered_weight_values']==m['ZAP_controller_values']==m['stock_session_instance']=='sampled_equal'
        assert m['ZAP_incoming_plan']==m['incoming_CA3']==m['native_role_records']=='unavailable'
        z=matches(session.compare(x,different));assert z['native_C64']==z['stock_session_instance']=='sampled_different'and z['canonical_runtime_export']=='sampled_equal'
        w=matches(session.compare(x,compact));assert w['registered_weight_values']=='sampled_equal'and w['canonical_runtime_export']=='unavailable'
        assert x.chemistry_tick_label==clock[0] and x.cortex_tick_label==clock[1] and x.clock_incarnation is None
        assert q.chemistry.tick==clock[0]and q.moe_cortex.global_clock_tick==clock[1]and a.bank.fingerprint()==bank and not a.bank.pages
        with pytest.raises(ValueError):session.compare(x,replace(same))
        with pytest.raises(ValueError):session.compare(x,x)
        clone_scope=ObservationComparison(body,a)
        with pytest.raises(ValueError):clone_scope.compare(x,same)
        session.close()
        with pytest.raises(ValueError):session.compare(x,same)


def test_actual_negative_omitted_weight_and_rng_vs_registered_exact_and_version_counter():
    # Deliberate negative data perturbations ONLY on disposable fresh fixture,
    # no physical operation or new skill. Restore original bits afterwards.
    torch=pytest.importorskip('torch');ext=external()
    with actual(47013)as(q,a,h,other):
        session=ObservationComparison(ext[0],a);baseline=capture_native_checkpoint(q)
        with rr.role_session(q,a.bank,source=h,mode='observe',record_dendrites=False):
            x=caps(session,ext,exact_runtime=True)
            old_rng=random.getstate();random.random()
            try:y=caps(session,ext,exact_runtime=True)
            finally:random.setstate(old_rng)
            assert matches(session.compare(x,y))['registered_weight_values']=='sampled_equal'
            assert matches(session.compare(x,y))['canonical_runtime_export']=='sampled_different'
            # Actual nonregistered readout weight is outside compact inventory.
            w=q.pc_readout.w_readout;old=w.detach().clone()
            with torch.no_grad():w[0,0]+=1.
            try:z=caps(session,ext,exact_runtime=True)
            finally:
                with torch.no_grad():w.copy_(old)
            m=matches(session.compare(x,z));assert m['registered_weight_values']=='sampled_equal'and m['canonical_runtime_export']=='sampled_different'
            restored=caps(session,ext,exact_runtime=True)
            assert matches(session.compare(x,restored))['canonical_runtime_export']=='sampled_equal'
            # Tensor _version is not source authority: actual .data mutation
            # can bypass it. This negative is explicit test-only, never used
            # to make a source, role or old-skill admission.
            w=q.moe_cortex.columns[0].w_ff.w_slow;old=w.detach().clone();version=w._version
            w.data.reshape(-1)[0]+=1.
            try:
                assert w._version==version
                reg=caps(session,ext,exact_runtime=True)
                assert matches(session.compare(x,reg))['registered_weight_values']=='sampled_different'
            finally:w.data.copy_(old)
        assert capture_native_checkpoint(q)==baseline and q.chemistry.tick==q.moe_cortex.global_clock_tick==0


def test_registered_byte_cap_preflight_and_sample_capacity(monkeypatch):
    ext=external()
    with actual(47017)as(q,a,h,other):
        first=sp.registered_weight_pin(q);assert first.status=='exact_registered_inventory_only' and first.logical_bytes>0 and len(first.slots)==3*a.bank.zones+3
        assert not first.runtime_equivalence and not first.full_weight_equivalence
        def forbid_export(*a,**kw):raise AssertionError('registered subset opened full runtime export')
        with monkeypatch.context()as mk:
            mk.setattr(q,'export_runtime_state',forbid_export)
            assert sp.registered_weight_pin(q)==first
        # Same-value in-place write increments torch version: a concurrent
        # registered scan must refuse even though the final bytes are equal.
        stock=sp.data_sha256;w=q.moe_cortex.columns[0].w_ff.w_slow
        def changed(values):
            result=stock(values)
            import torch
            with torch.no_grad():w.add_(0.)
            return result
        with monkeypatch.context()as mk:
            mk.setattr(sp,'data_sha256',changed)
            assert sp.registered_weight_pin(q).status=='registered_weight_scan_refused:registered weight inventory changed during scan'
        assert sp.registered_weight_pin(q)==first
        def forbid(*a,**kw):raise AssertionError('exhausted registered byte cap scanned data')
        monkeypatch.setattr(sp,'data_sha256',forbid)
        deny=sp.registered_weight_pin(q,max_bytes=first.logical_bytes-1)
        assert deny.status=='registered_weight_byte_budget_refused' and deny.weight_sha is None and deny.logical_bytes==first.logical_bytes
        session=ObservationComparison(ext[0],a,max_samples=2)
        with rr.role_session(q,a.bank,source=h,mode='observe',record_dendrites=False):
            x=caps(session,ext,max_weight_bytes=0);y=caps(session,ext,max_weight_bytes=0)
            assert matches(session.compare(x,y))['registered_weight_values']=='unavailable'
            with pytest.raises(ValueError,match='full sample inventory'):caps(session,ext,max_weight_bytes=0)
        assert a.bank.pages==()


def test_actual_component_incoming_window_available_but_no_owner_state_or_role_origin_proof():
    torch=pytest.importorskip('torch');ext=external();a,refs=native_fixture();lease=a.view.compose(*refs)
    a.owner.chemistry=SimpleNamespace(tick=40,zone_atp=torch.tensor([.9,.05]),zone_ado=torch.zeros(2),phase='awake',s=SimpleNamespace(ach=.1,ne=.1,da=.1,ht=.1))
    # Synthetic component Event records only; actual stock RoleWindow metadata,
    # no genuine physical state export, no stock tick or delivery.
    session=ObservationComparison(ext[0],a)
    with a.open(lease,mode='observe',budget=2,record_dendrites=False):
        with port.knowledge_window(a.owner,torch.ones((1,64)),0):
            x=caps(session,ext,exact_runtime=True);y=caps(session,ext,exact_runtime=True)
    m=matches(session.compare(x,y));assert m['ZAP_incoming_plan']==m['native_role_records']==m['incoming_CA3']==m['incoming_role_order']=='sampled_equal'
    assert m['registered_weight_values']==m['canonical_runtime_export']==m['cortex_tick_label']=='unavailable'
    assert x.chemistry_tick_label==40 and x.clock_incarnation is None and not x.observer.native.acquired_role_origin_verified


def test_actual_advisory_revision_and_source_sample_staleness_no_reanimation():
    ext=external();body,ns,plans,wire=ext;a,refs=native_fixture();lease=a.view.compose(*refs);session=ObservationComparison(body,a)
    with a.open(lease,mode='observe',record_dendrites=False):
        x=caps(session,ext)
    obs=next(o for op,o in decode(body.dumps())['actions']if op=='write'and o['source']=='a:0')
    body.write(encode(dict(obs,revision=1)),expected_prior=0)
    with a.open(lease,mode='observe',record_dendrites=False):
        stale=caps(session,ext);assert stale.observer.status=='external_advisory_stale_or_altered'and stale.observer.native is None
        fresh=issue_geometry_advisory(body,namespace=ns,plans=plans).wire
        y=caps(session,(body,ns,plans,fresh))
    out=session.compare(x,y);m=matches(out)
    assert m['external_advisory']==m['external_actual_source_proofs']=='sampled_different'and m['native_C64']=='sampled_equal'
    assert 'external_owner_journal_moved_since_sample_capture_again'in out.missing and not out.current_cut_requalified
    assert matches(session.compare(stale,y))['external_actual_source_proofs']=='unavailable'


def test_exact_observer_does_not_initialize_stock_local_rng():
    with actual(47019)as(q,a,h,other):
        # Fixture may create local RNG in constructor in a future source;
        # current source lazily initializes it in ordinary runtime export.
        original=getattr(q,'_python_rng',None)
        if isinstance(original,random.Random):pytest.skip('stock fixture already prepared local RNG')
        out=sp.runtime_export_pin(q,requested=True)
        assert out.status=='canonical_runtime_export_requires_preinitialized_local_RNG' and out.runtime_sha is None
        assert getattr(q,'_python_rng',None)is original and q.chemistry.tick==q.moe_cortex.global_clock_tick==0
        capture_native_checkpoint(q) # separate explicit stock preparation, not observer
        assert sp.runtime_export_pin(q,requested=True).runtime_sha is not None
