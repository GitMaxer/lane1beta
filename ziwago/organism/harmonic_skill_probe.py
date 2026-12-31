"""HMT9 on exclusive actual Flat; no production installation or external LM."""
from __future__ import annotations

import numpy as np
from ziwago.core import native_harmonic_skill_binding as s
from ziwago.organism import harmonic_planning_probe as p
from ziwago.organism import harmonic_foresight_probe as fp
from ziwago.organism import harmonic_native_probe as n
from ziwago.organism import harmonic_threshold_probe as nt
from ziwago.organism.trainer_handoff import _runtime_digests


def token_cue(core,token):
    cue,bins=p._source(core,token)
    return s.TokenCue(token,n._numpy(cue),bins)


def capture_boundary(core,receiver,before,pre,previous_frame,previous_token,initial_token,role,modules,
                     *,disposable=False):
    """Observe actual current Mesh after a separately executed source tick."""
    from ziwago.cortex.moe_cortex import ZoneEventFrame
    import torch
    post,anchor=nt._boundary(core,receiver,disposable=disposable)
    p._one_tick(core)
    mesh=core.moe_cortex.synaptic_mesh
    if (not isinstance(previous_frame,ZoneEventFrame) or previous_frame.tick_id!=post.tick
        or mesh.last_tick_id!=post.tick or not isinstance(previous_frame.mesh_activity,torch.Tensor)
        or not torch.equal(previous_frame.mesh_activity,mesh.population_state)):
        raise ValueError("actual current prior Mesh event required")
    row=token_cue(core,previous_token);first=token_cue(core,initial_token)
    boundary=s.Boundary(before,pre,post,n.capture_frame(previous_frame),anchor,row,first,role,modules,
                        tuple(core.spiking_language_loop.token_ids),core.eos_token_id)
    s.boundary_state(receiver,boundary)
    nt._check_anchor(core,receiver,post,anchor)
    return boundary


def _current(core,receiver,bank,boundary,*,disposable):
    ch,anchor=nt._boundary(core,receiver,disposable=disposable)
    s.validate_bank(receiver,bank);p._one_tick(core);s.boundary_state(receiver,boundary)
    mesh=core.moe_cortex.synaptic_mesh
    if (bank.atlas.origin!="native" or boundary.post!=ch or boundary.anchor!=anchor
        or boundary.vocabulary!=tuple(core.spiking_language_loop.token_ids)
        or boundary.eos!=core.eos_token_id
        or not np.array_equal(n._numpy(mesh.population_state).reshape(-1),boundary.frame.activity)
        or mesh.last_tick_id!=ch.tick
        or token_cue(core,boundary.previous.token).identity!=boundary.previous.identity
        or token_cue(core,boundary.initial.token).identity!=boundary.initial.identity):
        raise ValueError("actual native owner, canonical tokens and boundary required")
    nt._check_anchor(core,receiver,ch,anchor)
    return ch,anchor


def collect_atomic(core,receiver,bank,boundary,address,*,disposable=False,max_work_ticks=32):
    """Predeclared physical plane: raw HMT4 sweep, no learning label.

    Missing transport is an explicit negative outcome, not a fabricated
    intervention. Caller labels the physical outcome only after collection.
    """
    ch,anchor=_current(core,receiver,bank,boundary,disposable=disposable)
    state,receipt=s.boundary_state(receiver,boundary)
    actions=s.h.transport_actions(receiver,boundary.before,state,receipt,
                                  max_native_norm=bank.policy.planning.max_native_norm)
    address=tuple(s.a._int(v,"atomic plane address") for v in address)
    if len(address)!=2 or address[0]>=s.h.M or address[1]>=s.h.P:raise ValueError("local plane address")
    q=next((v for v in actions if (v.module,v.plane)==address),None)
    if q is None:
        nt._check_anchor(core,receiver,ch,anchor)
        return "no_observed_atomic_transport",None,None
    ctx=s.x.capture_context(receiver,boundary.before,state,receipt,q,ch,boundary.frame,
                            boundary.initial.cue,anchor_sha=anchor,origin="native")
    cue,_=p._source(core,boundary.initial.token)
    threshold=bank.atlas.threshold_policy
    plan=s.t.plan_amplitudes(receiver,q,ch,cue_norm=nt._cue_norm(core,cue),policy=threshold)
    # A complete ladder must be representable before any physical branch.
    # Do not silently drop small levels or inflate them to obtain a response.
    # Only the exact native precision refusal is converted to a measured
    # negative; other validation/runtime failures still propagate.
    for level in plan.levels:
        try:
            n.realize_inputs(cue,s.t.scaled_action(receiver,q,level),threshold.max_relative_norm)
        except ValueError as exc:
            if str(exc)!="device precision cannot realize the proposed intervention":raise
            nt._check_anchor(core,receiver,ch,anchor)
            return "fp32_atomic_ladder_unrepresentable",ctx,None
    sweep=nt.collect_sweep(core,receiver,q,cue,disposable=True,policy=threshold,
                           max_ticks_per_arm=1,max_work_ticks=max_work_ticks)
    nt._check_anchor(core,receiver,ch,anchor)
    return sweep.status,ctx,sweep


def acquire_native(core,receiver,bank,phase,factor,fit,held,protected,fresh,*,disposable=False):
    """Later native consolidation clock; no weight or checkpoint edits."""
    ch,anchor=nt._boundary(core,receiver,disposable=disposable)
    if bank.atlas.origin!="native":raise ValueError("native acquisition bank required")
    out=s.acquire(receiver,bank,phase,factor,fit,held,protected,fresh,commit_chemistry=ch)
    nt._check_anchor(core,receiver,ch,anchor)
    return out


def collect_sequence(core,receiver,bank,boundary,*,disposable=False):
    """Eight counterfactual branches, all actual SLL/Flat decisions.

    No correct token, teacher stop, desired length, factor identity, pair
    label or future continuation may enter this function. At most two
    impulses; every later input is the preceding native full-vocab winner.
    """
    ch,anchor=_current(core,receiver,bank,boundary,disposable=disposable)
    p._work(core,s.work_budget(bank.policy),bank.policy.max_work_ticks)
    if bank.skills and boundary.vocabulary!=bank.skills[0].vocabulary:raise ValueError("vocabulary changed")
    vocab=boundary.vocabulary;traces=[];rows={boundary.initial.token:boundary.initial}
    for arm in s.ARMS:
        nt._check_anchor(core,receiver,ch,anchor)
        loop=core.spiking_language_loop;life=core._require_life()
        steps=[];row=boundary.initial
        try:
            with core.evaluation_context(strict_content=True):
                for k in range(bank.policy.max_steps):
                    before_sha=_runtime_digests(core)[0]
                    rd=s.choose(receiver,bank,boundary,arm,k,row,steps)
                    if _runtime_digests(core)[0]!=before_sha:raise RuntimeError("skill selection wrote runtime")
                    cue,bins=p._source(core,row.token)
                    if s.TokenCue(row.token,n._numpy(cue),bins).identity!=row.identity:
                        raise RuntimeError("canonical generated token changed")
                    # All native token rows are created from the registered
                    # VSA encoder, never reconstructed from labels or scores.
                    sent=cue if rd.action is None else n.realize_inputs(
                        cue,rd.action,bank.atlas.threshold_policy.max_relative_norm)[2]
                    w,pre=p._decision(core,receiver,loop,life,sent,vocab,ch.tick+k,anchor,False)
                    post=fp._post(core,receiver,w)
                    step=s.capture_step(row,rd,w,pre,post);steps.append(step)
                    if step.winner==boundary.eos:break
                    if k+1<bank.policy.max_steps:
                        nxt=token_cue(core,step.winner)
                        if step.winner in rows and rows[step.winner].identity!=nxt.identity:
                            raise RuntimeError("generated token cue changed across counterfactuals")
                        rows[step.winner]=nxt;row=nxt
        finally:
            nt._check_anchor(core,receiver,ch,anchor)
        traces.append(s.Trace(tuple(steps),"eos" if steps[-1].winner==boundary.eos else "cap"))
    if traces[0].identity!=traces[1].identity:raise RuntimeError("actual free sequence sham diverged")
    return s.Observation("native",bank.identity,boundary.identity,tuple(traces))
