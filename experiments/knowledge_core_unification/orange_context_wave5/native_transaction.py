"""One disposable-owner training wave transaction, not a generic loader.

Use actual native teacher and existing source-bound hooks. On failure,
restore entire pre-wave Flat and sidecar, fail-stop if rollback cannot be
certified. Never rewind external source revocation or authority.
"""
from __future__ import annotations
from dataclasses import asdict
from contextlib import nullcontext
from native_flat_scope import NativeScope,InjectedFailure,pin,trace_pin,require
from pilot_scope import capture_bank
from ziwago.organism.trainer_handoff import data_sha256


def source_pin(scope,req):
    return data_sha256(dict(fact_epoch=dict(scope.authority.core.epochs),
                            input_epoch=scope.authority.input_epoch,
                            qualification=asdict(scope.authority.qualify(req))))


def state_receipt(core):
    ro=core.dendritic_plateau_readout
    return dict(owner=pin(core),bank=capture_bank(ro).digest(),trace=trace_pin(ro),
                rows=len(ro.w_ca3_attractors),ticks=core.chemistry.tick)


def execute(scope:NativeScope,req,pair,*,wave_idx=1,policy=None,fault=None):
    """Returns an observation of success/rejection; rejected owner safe only
    if exact rollback confirmed. Source binding is validated before any tick.
    A fault may test native before-trace, after-trace or after-wave boundary.
    """
    if type(scope)is not NativeScope or getattr(scope,"_poisoned",False) or scope._active is not None:
        raise ValueError("unavailable transaction scope")
    if fault not in (None,"before_trace","after_trace","after_wave"):
        raise ValueError("invalid bounded fault")
    qual=scope.authority.qualify(req)
    if qual.status!="observed" or tuple(pair.stimulus_ids)!=scope.authority.native_ids(req):
        return dict(status="refused_before_ticks",reason="source_or_input_ids",source_status=qual.status)
    core=scope.core;before=state_receipt(core);source=source_pin(scope,req);entries=scope.entries
    snapshot=core.export_runtime_state()
    require(data_sha256(snapshot)==before["owner"],"snapshot mismatch")
    panel=None;wave=None
    try:
        # Only enter scoped native hooks after pre-wave snapshot.
        manager=policy()if policy is not None else nullcontext()
        with manager:
            with scope.scope(req,writing=True,inject_failure=fault if fault!="after_wave" else False)as panel:
                wave=core.train_wave_with_neuromodulator_reward([pair],wave_idx=wave_idx,training_modules=["dendritic","spiking"])
        if fault=="after_wave":raise InjectedFailure("after complete native wave")
        require(len(panel.writes)==1 and panel.writes[0]["trace_status"]=="unique","one actual unique trace required")
        p=wave["pair_training_statuses"];require(len(p)==1 and p[0]["episode_trace_status"]=="unique","native pair receipt")
        require(source_pin(scope,req)==source and len(scope.entries)==len(core.dendritic_plateau_readout.w_ca3_attractors),"source/bank changed")
        after=state_receipt(core)
        return dict(status="committed",panel=panel,wave=wave,before=before,after=after,source_before=source,source_after=source)
    except BaseException as e:
        # If telemetry itself fails, restoration still must occur.
        try:
            altered=state_receipt(core)
        except BaseException:
            altered={"unavailable":True}
        try:
            core.load_runtime_state(snapshot,remove_missing_attributes=True,_transactional=False)
            scope.entries=entries
            restored=state_receipt(core)
            require(restored==before and scope.entries==entries,"rollback receipt not exact")
        except BaseException as rollback_error:
            scope._poisoned=True
            raise RuntimeError("whole Flat rollback not qualified; discard disposable owner")from rollback_error
        if not isinstance(e,Exception):raise
        return dict(status="rolled_back",reason=type(e).__name__,detail=str(e),panel=panel,wave=wave,
                    before=before,altered=altered,after=restored,source_before=source,
                    source_after=source_pin(scope,req),exact_owner_rollback=True)
