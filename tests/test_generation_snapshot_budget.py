"""Owner-scoped CPU snapshot budget; real native decode and exact rollback."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
import gc
from unittest.mock import patch

import pytest
import torch

from nightlab_native_fixtures import owner as native_owner
from test_wave28_restore_integrity import _pending
from ziwago.cortex import moe_cortex as mc
from ziwago.cortex.generation_snapshot_budget import (
    GenerationSnapshotBudget, active_generation_budget,
    evaluation_generation_budget, generation_snapshot_scope,
)
from ziwago.cortex.spiking_language import _PREDICTIONS
from ziwago.organism.trainer_handoff import data_sha256


PROMPT = "alpha gives beta query agent"


def _project_result(row):
    # Latency is an execution receipt, not a physical decision. Everything
    # else including full raw native candidate/decision traces is compared.
    return {k:v for k,v in row.items() if k != "latency_ms"}


def _packed_count(state):
    return sum(isinstance(v, mc._PackedSynapse) for v in state['values'])


def test_actual_native_generation_packing_budget_and_full_rollback(monkeypatch):
    # Tiny native fixture is not 16x1024. Lower *only* generation codec cutoff
    # to exercise the exact production entry point; evaluation version guard
    # threshold, actual native clock, Mesh, SLL, RNG and restore are unchanged.
    monkeypatch.setattr(mc, "_GENERATION_PACK_MIN_BYTES", 1)
    c=native_owner(23)
    try:
        anchor=data_sha256(c.export_runtime_state())
        public=data_sha256(c.export_language_dynamic_state(include_synapse_matrices=False))
        rows=[]
        budgets=[None,GenerationSnapshotBudget(0),GenerationSnapshotBudget(1<<28)]
        for b in budgets:
            with c.evaluation_context(generation_snapshot_budget=b,strict_content=True):
                # Public dynamic snapshots keep their exact normal format,
                # even within the budgeted evaluation before native decode.
                snap=c.moe_cortex.export_dynamic_state_dict(False)
                assert _packed_count(snap)==0
                del snap
                result=c.pure_neural_generate_response(PROMPT,max_tokens=2)
                assert result['main_beam_entered'] and result['token_evidence_trace']
                rows.append((data_sha256(_project_result(result)),data_sha256(c.export_runtime_state())))
                if b is not None:
                    assert b.report()['evaluation_active']
            assert data_sha256(c.export_runtime_state())==anchor
            assert data_sha256(c.export_language_dynamic_state(include_synapse_matrices=False))==public
            assert c.spiking_language_loop not in _PREDICTIONS
        assert rows[0]==rows[1]==rows[2]
        empty=budgets[1].report(); large=budgets[2].report()
        assert empty['packed_budget_fallbacks']>0 and empty['unpacked_snapshots']==0
        assert large['unpacked_snapshots']>0 and large['packed_budget_fallbacks']==0
        assert 0<large['peak_reserved_payload_bytes']<=large['max_uncompressed_payload_bytes']
        assert not large['evaluation_active'] and large['live_uncompressed_payload_bytes']==0
        # Permit one (not all) simultaneous snapshot; the remainder follows
        # compressed stock. Account by actual live payload instead of an
        # estimated number of beams or magic peak multiplier.
        limited=GenerationSnapshotBudget(large['peak_reserved_payload_bytes']//2)
        with c.evaluation_context(generation_snapshot_budget=limited):
            r=c.pure_neural_generate_response(PROMPT,max_tokens=2)
        receipt=limited.report()
        assert receipt['unpacked_snapshots']>0 and receipt['packed_budget_fallbacks']>0
        assert receipt['peak_reserved_payload_bytes']<=receipt['max_uncompressed_payload_bytes']
        assert receipt['live_uncompressed_payload_bytes']==0
        assert data_sha256(_project_result(r))==rows[0][0]
        assert data_sha256(c.export_runtime_state())==anchor
    finally:c.close()


def test_exception_and_copied_context_do_not_leak_budget_or_default_packing(monkeypatch):
    monkeypatch.setattr(mc,"_GENERATION_PACK_MIN_BYTES",1)
    c=native_owner(31); b=GenerationSnapshotBudget(1<<28)
    saved_context=[]
    try:
        anchor=data_sha256(c.export_runtime_state())
        original=c._language_token_distribution
        def fail(*args,**kwargs):
            x=original(*args,**kwargs)
            assert active_generation_budget(c.moe_cortex) is b
            assert mc._generation_packing_enabled()
            saved_context.append(copy_context())
            raise RuntimeError("injected actual native distribution fault")
        with c.evaluation_context(generation_snapshot_budget=b):
            inner=data_sha256(c.export_runtime_state())
            with patch.object(c,"_language_token_distribution",side_effect=fail):
                with pytest.raises(RuntimeError,match="injected actual native distribution fault"):
                    c.pure_neural_generate_response(PROMPT,max_tokens=2)
            assert data_sha256(c.export_runtime_state())==inner
            assert len(saved_context)==1
            stale=saved_context[0]
            assert stale.run(active_generation_budget,c.moe_cortex) is None
            assert not stale.run(mc._generation_packing_enabled)
            assert _packed_count(stale.run(c.moe_cortex.export_dynamic_state_dict,False))==0
            # Subsequent generation in same evaluation gets a fresh nonce.
            result=c.pure_neural_generate_response(PROMPT,max_tokens=2)
            assert result['main_beam_entered']
        assert data_sha256(c.export_runtime_state())==anchor
        assert not b.report()['evaluation_active']
        assert stale.run(active_generation_budget,c.moe_cortex) is None
        assert not stale.run(mc._generation_packing_enabled)
        with pytest.raises(RuntimeError,match="previously used"):
            with c.evaluation_context(generation_snapshot_budget=b): pass
    finally:c.close()


def test_owner_thread_nested_and_unsupported_beam_guards_before_imprint(monkeypatch):
    c=native_owner(29); other=native_owner(53);b=GenerationSnapshotBudget(1<<26)
    try:
        with c.evaluation_context(generation_snapshot_budget=b):
            before=data_sha256(c.export_runtime_state())
            with patch.object(c,"_online_dopamine_imprint_from_user",side_effect=AssertionError("imprint reached")):
                for kw in ({"beam_width":2},{"branch_factor":2}):
                    with pytest.raises(ValueError,match="greedy single-path"):
                        c.pure_neural_generate_response(PROMPT,max_tokens=2,**kw)
                copied=copy_context()
                with ThreadPoolExecutor(1) as pool:
                    for launch in (lambda:c.pure_neural_generate_response(PROMPT,max_tokens=1),
                                   lambda:copied.run(c.pure_neural_generate_response,PROMPT,max_tokens=1)):
                        with pytest.raises(RuntimeError,match="another or expired evaluation"):
                            pool.submit(launch).result()
            assert data_sha256(c.export_runtime_state())==before
            with pytest.raises(RuntimeError,match="top-level evaluation"):
                with c.evaluation_context(generation_snapshot_budget=GenerationSnapshotBudget(10)): pass
            with pytest.raises(RuntimeError,match="Nested explicit"):
                with other.evaluation_context(generation_snapshot_budget=GenerationSnapshotBudget(10)): pass
            with c.evaluation_context():
                assert c._evaluation_depth==2
            # Different owner, even while inside the live opt-in scope, runs
            # stock policy and cannot consume the first owner's budget.
            count=b.report()['unpacked_snapshots']
            with other.evaluation_context():
                other.pure_neural_generate_response(PROMPT,max_tokens=1)
            assert b.report()['unpacked_snapshots']==count
            assert data_sha256(c.export_runtime_state())==before
        assert c._evaluation_depth==0
        # No GPU required to exercise the explicit CPU admission guard.
        c.moe_cortex.w_router=torch.empty_like(c.moe_cortex.w_router,device='meta')
        with pytest.raises(ValueError,match="CPU cortical owner"):
            with c.evaluation_context(generation_snapshot_budget=GenerationSnapshotBudget(10)): pass
    finally:c.close();other.close()


def test_pending_credit_remains_consumable_with_budget_argument():
    c=native_owner(19)
    try:
        loop,out=_pending(c);receipt=_PREDICTIONS[loop]
        b=GenerationSnapshotBudget(10)
        before=data_sha256(c.export_runtime_state())
        with pytest.raises(RuntimeError,match="prediction credit"):
            with c.evaluation_context(generation_snapshot_budget=b):pass
        assert _PREDICTIONS[loop] is receipt
        assert data_sha256(c.export_runtime_state())==before
        assert loop.learn(out,1,loop.token_ids)['updated']
    finally:c.close()


class _CodecOwner:
    pass


def test_production_codec_cutoff_storage_lifetime_shared_identity_and_byte_restore():
    # Exact production cutoff (1 MiB per tensor). This isolated codec test
    # does not pretend the synthetic matrix is an actual cortical trajectory.
    owner=_CodecOwner(); moe=_CodecOwner(); owner.moe_cortex=moe
    moe.w_router=torch.zeros(1);moe.columns=[];owner._evaluation_depth=0
    raw=torch.zeros((512,512),dtype=torch.int32)
    raw[0,0]=-2147483648;raw[0,1]=0x7FC01234
    bank=raw.view(torch.float32);moe.u_syn=bank;moe.eligibility=bank
    size=bank.numel()*bank.element_size();budget=GenerationSnapshotBudget(size)
    paths=[('u_syn',),('eligibility',)]
    with evaluation_generation_budget(owner,budget):
        owner._evaluation_depth=1
        with torch.no_grad(), generation_snapshot_scope(owner,1,1):
            snap=mc.export_runtime_paths(moe,paths,pack_synapses=True)
            assert isinstance(snap['values'][0],torch.Tensor)
            assert snap['values'][0] is snap['values'][1]
            assert budget.report()['live_uncompressed_payload_bytes']==size
            # Competing snapshot fits only compressed fallback.
            fallback=mc.export_runtime_paths(moe,paths,pack_synapses=True)
            assert isinstance(fallback['values'][0],mc._PackedSynapse)
            assert fallback['values'][0] is fallback['values'][1]
            view=snap['values'][0].view(-1)
            before=data_sha256(view)
            del snap;gc.collect()
            assert budget.report()['live_uncompressed_payload_bytes']==size
            assert data_sha256(view)==before
            bank.zero_()
            mc.load_runtime_paths(moe,fallback,reuse_current_tensors=True)
            assert moe.u_syn is moe.eligibility
            assert data_sha256(moe.u_syn.view(-1))==before
            del view;gc.collect()
            assert budget.report()['live_uncompressed_payload_bytes']==0
            third=mc.export_runtime_paths(moe,paths,pack_synapses=True)
            assert isinstance(third['values'][0],torch.Tensor)
            bank.zero_();mc.load_runtime_paths(moe,third,reuse_current_tensors=True)
            assert moe.u_syn is moe.eligibility
            assert data_sha256(moe.u_syn.view(-1))==before
            del third;gc.collect()
            # Unsupported alias view geometry stays on the stock path.
            moe.u_syn=bank.t();moe.eligibility=bank.t()
            last=mc.export_runtime_paths(moe,paths,pack_synapses=True)
            assert isinstance(last['values'][0],mc._PackedSynapse)
            assert budget.report()['packed_unsupported_fallbacks']==1
    assert budget.report()['peak_reserved_payload_bytes']==size
    assert budget.report()['live_uncompressed_payload_bytes']==0


@pytest.mark.parametrize('bad',[True,-1,1.5,float('inf'),"100"])
def test_budget_value_admission(bad):
    with pytest.raises(ValueError,match="nonnegative integer"):
        GenerationSnapshotBudget(bad)


@pytest.mark.parametrize('writer',['version','unversioned'])
def test_original_large_tensor_version_and_strict_disk_repair_with_policy(writer):
    from test_nightlab_01_strict_content import _projector
    from ziwago.organism.flat import ExternalEvaluationBackupCache
    c,bank=_projector(); before=data_sha256(c.export_runtime_state())
    b=GenerationSnapshotBudget(1<<24)
    try:
        with ExternalEvaluationBackupCache() as cache:
            with pytest.raises(RuntimeError,match="read-only evaluation mutated aliased large tensor"):
                with c.evaluation_context(external_backup_cache=cache,strict_content=True,
                                          generation_snapshot_budget=b):
                    if writer=='version': bank.add_(.25)
                    else: bank.data.add_(.25)
            assert data_sha256(c.export_runtime_state())==before
            assert c.spiking_language_loop.w_projector is bank
            assert not b.report()['evaluation_active']
    finally:c.close()


def test_partial_snapshot_failure_keeps_retained_traceback_payload_charged(monkeypatch):
    owner=_CodecOwner();moe=_CodecOwner();owner.moe_cortex=moe
    moe.w_router=torch.zeros(1);moe.columns=[];owner._evaluation_depth=0
    moe.u_syn=torch.zeros(512,512);size=moe.u_syn.numel()*moe.u_syn.element_size()
    budget=GenerationSnapshotBudget(size)
    paths=[('u_syn',)]
    with evaluation_generation_budget(owner,budget):
        owner._evaluation_depth=1
        with torch.no_grad(), generation_snapshot_scope(owner,1,1):
            def fail(*args,**kwargs):
                assert isinstance(kwargs['_tensor_memo'][id(moe.u_syn)],torch.Tensor)
                raise RuntimeError('retained export traceback')
            with monkeypatch.context() as m:
                m.setattr(mc,'export_runtime_tree',fail)
                with pytest.raises(RuntimeError,match='retained export traceback') as exc:
                    mc.export_runtime_paths(moe,paths,pack_synapses=True)
            assert budget.report()['live_uncompressed_payload_bytes']==size
            assert budget.report()['unpacked_snapshots']==0
            packed=mc.export_runtime_paths(moe,paths,pack_synapses=True)
            assert isinstance(packed['values'][0],mc._PackedSynapse)
            del exc;gc.collect()
            assert budget.report()['live_uncompressed_payload_bytes']==0
            resumed=mc.export_runtime_paths(moe,paths,pack_synapses=True)
            assert isinstance(resumed['values'][0],torch.Tensor)
            del resumed;gc.collect()
    assert budget.report()['live_uncompressed_payload_bytes']==0


def test_asyncio_inherited_live_context_rejects_foreign_task_before_imprint(monkeypatch):
    monkeypatch.setattr(mc,"_GENERATION_PACK_MIN_BYTES",1)
    c=native_owner(17);budget=GenerationSnapshotBudget(1<<24)
    async def trial():
        with c.evaluation_context(generation_snapshot_budget=budget):
            before=data_sha256(c.export_runtime_state())
            async def child():
                assert active_generation_budget(c.moe_cortex) is None
                assert not mc._generation_packing_enabled()
                with patch.object(c,"_online_dopamine_imprint_from_user",side_effect=AssertionError("imprint reached")):
                    with pytest.raises(RuntimeError,match="another or expired evaluation"):
                        c.pure_neural_generate_response(PROMPT,max_tokens=1)
                    with pytest.raises(RuntimeError,match="another or expired evaluation"):
                        with c.evaluation_context(): pass
            # Test live inherited ContextVars, not only after scope expiry.
            with mc.compact_generation_snapshots(), generation_snapshot_scope(c,1,1):
                assert active_generation_budget(c.moe_cortex) is budget
                assert mc._generation_packing_enabled()
                await asyncio.create_task(child())
                assert active_generation_budget(c.moe_cortex) is budget
                assert mc._generation_packing_enabled()
            assert data_sha256(c.export_runtime_state())==before
            c.pure_neural_generate_response(PROMPT,max_tokens=1)
            assert budget.report()['unpacked_snapshots']>0
    try:asyncio.run(trial())
    finally:c.close()


def test_optional_accounting_failure_falls_back_to_stock_without_state_change(monkeypatch):
    monkeypatch.setattr(mc,"_GENERATION_PACK_MIN_BYTES",1)
    c=native_owner(37);b=GenerationSnapshotBudget(1<<24)
    try:
        anchor=data_sha256(c.export_runtime_state())
        with c.evaluation_context():
            stock=c.pure_neural_generate_response(PROMPT,max_tokens=1)
        with c.evaluation_context(generation_snapshot_budget=b):
            def fail(*args,**kwargs): raise RuntimeError('unavailable storage accounting')
            monkeypatch.setattr(b,'_track',fail)
            actual=c.pure_neural_generate_response(PROMPT,max_tokens=1)
        assert data_sha256(_project_result(actual))==data_sha256(_project_result(stock))
        assert data_sha256(c.export_runtime_state())==anchor
        receipt=b.report()
        assert receipt['packed_unsupported_fallbacks']>0 and receipt['unpacked_snapshots']==0
        assert receipt['live_uncompressed_payload_bytes']==0 and receipt['accounting_valid']
    finally:c.close()


def test_noneligible_container_alias_uses_stock_codec():
    owner=_CodecOwner();moe=_CodecOwner();owner.moe_cortex=moe
    moe.w_router=torch.zeros(1);moe.columns=[];owner._evaluation_depth=0
    moe.u_syn=torch.ones(512,512);moe.other={'view':moe.u_syn[:, :1]}
    budget=GenerationSnapshotBudget(1<<20)
    with evaluation_generation_budget(owner,budget):
        owner._evaluation_depth=1
        with torch.no_grad(), generation_snapshot_scope(owner,1,1):
            s=mc.export_runtime_paths(moe,[('u_syn',),('other',)],pack_synapses=True)
            assert isinstance(s['values'][0],mc._PackedSynapse)
            assert budget.report()['packed_unsupported_fallbacks']==1
            assert budget.report()['live_uncompressed_payload_bytes']==0


def test_foreign_shared_receiver_rejected_in_both_scope_orders():
    first=_CodecOwner();second=_CodecOwner();moe=_CodecOwner()
    first.moe_cortex=second.moe_cortex=moe
    moe.w_router=torch.zeros(1);moe.columns=[]
    first._evaluation_depth=second._evaluation_depth=0
    with evaluation_generation_budget(first,None):
        with pytest.raises(RuntimeError,match='already evaluated cortical receiver'):
            with evaluation_generation_budget(second,GenerationSnapshotBudget(10)): pass
    with evaluation_generation_budget(first,GenerationSnapshotBudget(10)):
        with pytest.raises(RuntimeError,match='shares the cortical receiver'):
            with evaluation_generation_budget(second,None):pass
