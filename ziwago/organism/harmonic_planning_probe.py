"""Actual HMT-7 fresh-state closed-loop experiments on disposable Flat.

All six arms use real SLL/Cortex/Mesh decisions; no targets, retries or reset
within an arm. The adaptive dose is derived only after reading the actual
post-first physical state in that arm. One tick/window is mandatory.
"""
from __future__ import annotations

import numpy as np
from ziwago.core import adaptive_harmonic_planning as g
from ziwago.organism import harmonic_native_probe as n
from ziwago.organism import harmonic_threshold_probe as nt
from ziwago.organism.trainer_handoff import _runtime_digests


def _source(core,source_token):
    token=g.a._int(source_token,"registered source token")
    if token not in tuple(core.spiking_language_loop.token_ids):
        raise ValueError("source token not registered")
    table=core.vsa_encoder.compile_harmonic_microzones([token])
    cue=core.vsa_encoder.project_token_to_cortex(token).float()
    nt._cue_norm(core,cue)
    if np.linalg.norm(n._numpy(cue))<=g.h.EPS: raise ValueError("zero canonical source cue")
    return cue,table.bins[0]


def _one_tick(core):
    if core._require_life().cfg.ticks_per_token!=1 or core.spiking_language_loop.mode!="normal":
        raise ValueError("HMT7 requires actual normal one-tick decision windows")


def _work(core,decisions,max_work_ticks):
    _one_tick(core)
    cap=g.a._int(max_work_ticks,"maximum physical work",1)
    if decisions>cap: raise ValueError("closed-loop physical work budget exceeded")


def capture_start(core,receiver,atlas,plan,first,before,state,receipt,role,modules,source_token,*,
                  disposable=False,policy=g.Policy(),seed_policy=g.c.CompositionPolicy()):
    chemistry,anchor=nt._boundary(core,receiver,disposable=disposable)
    _one_tick(core)
    cue,bins=_source(core,source_token)
    start=g.Start(plan,first,before,state,receipt,role,modules,source_token,bins,seed_policy)
    g.validate_start(receiver,atlas,start,policy)
    ctx=start.initial;mesh=core.moe_cortex.synaptic_mesh
    if (plan.origin!="native" or ctx.anchor_sha!=anchor or ctx.chemistry!=chemistry
        or plan.vocabulary!=tuple(core.spiking_language_loop.token_ids)
        or not np.array_equal(n._numpy(cue),ctx.cue) or mesh.last_tick_id!=chemistry.tick
        or not np.array_equal(n._numpy(mesh.population_state).reshape(-1),ctx.previous_frame.activity)):
        raise ValueError("seed must be bound to actual canonical input and native boundary")
    nt._check_anchor(core,receiver,chemistry,anchor)
    return start


def _decision(core,receiver,loop,life,sent,vocab,tick,anchor,onset):
    ch=g.a.capture_native_chemistry(core.chemistry,receiver.zones,owner_id=receiver.owner)
    g.t._chemistry(receiver,ch,tick)
    start,_,_=_runtime_digests(core)
    scores,frames=n.physical_decision(core,loop,life,sent,vocab,tick,1,onset)
    end,_,_=_runtime_digests(core)
    return g.h.Arm(start,end,anchor,n._numpy(sent),vocab,scores,frames),ch


def _fresh_physical(core,receiver,atlas,state,pre,first,cue,source_token,bins,role,modules,*,
                    exclude,spent,policy):
    post=g.a.capture_native_chemistry(core.chemistry,receiver.zones,owner_id=receiver.owner)
    sha,_,_=_runtime_digests(core)
    mesh=core.moe_cortex.synaptic_mesh
    frame=first.frames[0]
    if (sha!=first.end_sha or post.tick!=frame.tick or mesh.last_tick_id!=post.tick
        or not np.array_equal(n._numpy(mesh.population_state).reshape(-1),frame.activity)):
        raise RuntimeError("fresh physical state diverged from actual first decision")
    fresh=g.discover(receiver,atlas,state,pre,post,frame,sha,n._numpy(cue),source_token,bins,role,modules,
                     origin="native",exclude=exclude,spent=spent,policy=policy)
    if _runtime_digests(core)[0]!=sha:
        raise RuntimeError("fresh harmonic discovery wrote native runtime")
    return fresh,post


def collect_closed_loop(core,receiver,atlas,graph,start,continuation,*,disposable=False,explore=False,
                        max_work_ticks=18,language_onset=False,exploration_rank=0):
    """18 actual decisions; exploratory or previously certified, never deployed."""
    if type(explore) is not bool or type(language_onset) is not bool:
        raise ValueError("explicit closed-loop mode")
    chemistry,anchor=nt._boundary(core,receiver,disposable=disposable)
    g.validate_graph(receiver,atlas,graph);p=graph.policy
    g.validate_start(receiver,atlas,start,p)
    rank=g.a._int(exploration_rank,"predeclared exploration rank")
    if rank>=p.max_inputs or (not explore and rank!=0): raise ValueError("invalid exploration rank")
    _work(core,18,max_work_ticks)
    cue,bins=_source(core,start.source_token);nt._cue_norm(core,continuation)
    ctx=start.initial;mesh=core.moe_cortex.synaptic_mesh
    if (graph.origin!="native" or ctx.anchor_sha!=anchor or ctx.chemistry!=chemistry or
        tuple(core.spiking_language_loop.token_ids)!=start.plan.vocabulary or
        not np.array_equal(n._numpy(cue),ctx.cue) or not np.array_equal(bins,start.source_bins) or
        not np.array_equal(n._numpy(continuation),start.plan.continuation) or
        mesh.last_tick_id!=chemistry.tick or
        not np.array_equal(n._numpy(mesh.population_state).reshape(-1),ctx.previous_frame.activity)):
        raise ValueError("current physical seed, canonical cue or vocabulary mismatch")
    nt._check_anchor(core,receiver,chemistry,anchor)
    base=cue.detach().clone();last=continuation.detach().clone();threshold=atlas.threshold_policy
    first_input=n.realize_inputs(base,start.first_action,threshold.max_relative_norm)[2]
    # Frozen comparator is preflighted; fresh second is not known yet.
    static_input=n.realize_inputs(base,start.frozen_action,threshold.max_relative_norm)[2]
    norm=float(np.linalg.norm(ctx.cue));first_cost=float(np.linalg.norm(start.first_action.native_delta)/norm)
    vocab=start.plan.vocabulary;tick=chemistry.tick
    loop=core.spiking_language_loop;life=core._require_life();traces=[]
    for j in range(len(g.ARMS)):
        nt._check_anchor(core,receiver,chemistry,anchor)
        applied=j in (2,3,4)
        try:
            with core.evaluation_context(strict_content=True):
                first,ch0=_decision(core,receiver,loop,life,first_input if applied else base,vocab,
                                    tick,anchor,language_onset)
                fresh,post=_fresh_physical(core,receiver,atlas,start.state,ch0,first,base,start.source_token,
                    bins,start.role,start.modules,exclude=(start.first_action.module,start.first_action.plane),
                    spent=first_cost if applied else 0.,policy=p)
                # Same actual fresh boundary in all same-prefix arms. The
                # candidate identity is a deterministic function of it.
                rd=g.select(receiver,atlas,graph,start,fresh,explore=explore,exploration_rank=rank) if j in (4,5) else None
                dose=g.frozen_dose(receiver,atlas,start,post) if j==3 else (
                     rd.candidate.action if rd is not None and rd.candidate is not None else None)
                status=("frozen" if dose is not None else "frozen_closed") if j==3 else (
                    rd.status if rd is not None else "no_second_dose")
                if dose is None: sent=base
                elif j==3: sent=static_input
                else:
                    # Fail closed (no backup candidate or partial evidence)
                    # if a fresh mathematical impulse is unrepresentable.
                    sent=n.realize_inputs(base,dose,threshold.max_relative_norm)[2]
                second,ch1=_decision(core,receiver,loop,life,sent,vocab,tick+1,anchor,False)
                if ch1!=post: raise RuntimeError("post-first chemistry changed before fresh decision")
                third,ch2=_decision(core,receiver,loop,life,last,vocab,tick+2,anchor,False)
        finally:
            nt._check_anchor(core,receiver,chemistry,anchor)
        traces.append(g.Trace((first,second,third),(ch0,ch1,ch2),fresh.identity,
                             None if rd is None else rd.identity,
                             None if dose is None else dose.identity,status))
        loop=core.spiking_language_loop;life=core._require_life()
    return g.Observation("native",start.identity,graph.identity,explore,tuple(traces),rank)


def probe_best_native(core,receiver,atlas,seed_graph,graph,before,state,receipt,previous_frame,role,
                      modules,source_token,continuation,*,disposable=False,explore=False,max_work_ticks=18,exploration_rank=0):
    """Use HMT6's learned starting preference, then HMT7 fresh feedback."""
    from ziwago.organism import harmonic_composition_probe as cp
    chemistry,anchor=nt._boundary(core,receiver,disposable=disposable)
    _one_tick(core);g.validate_graph(receiver,atlas,graph)
    cue,_=_source(core,source_token);nt._check_anchor(core,receiver,chemistry,anchor)
    enum,preds,refusals=cp.discover_native(core,receiver,atlas,before,state,receipt,previous_frame,
                            cue,continuation,graph=seed_graph,disposable=disposable)
    if not preds: return enum,preds,refusals,None,None
    pred=preds[0]
    start=capture_start(core,receiver,atlas,pred.plan,0 if pred.direction=="AB" else 1,
                        before,state,receipt,role,modules,source_token,disposable=disposable,
                        policy=graph.policy,seed_policy=seed_graph.policy)
    return enum,preds,refusals,start,collect_closed_loop(core,receiver,atlas,graph,start,continuation,
                         disposable=disposable,explore=explore,max_work_ticks=max_work_ticks,exploration_rank=exploration_rank)


def qualify_native(core,receiver,atlas,graph,fit,held,protected,fresh,*,disposable=False):
    chemistry,anchor=nt._boundary(core,receiver,disposable=disposable)
    if graph.origin!="native": raise ValueError("actual native graph required")
    result=g.qualify(receiver,atlas,graph,fit,held,protected,fresh,commit_chemistry=chemistry)
    nt._check_anchor(core,receiver,chemistry,anchor)
    return result


def probe_empty_atlas(core,receiver,atlas,state,role,modules,source_token,continuation,*,action=None,
                      disposable=False,policy=g.Policy(),max_work_ticks=3):
    """Raw native no-installation seam: actual first dose then safe abstention.

    This exercises fresh-state feedback on a real owner without fabricating a
    trained native atlas/graph. Controlled initial action, if provided, is
    explicitly not a learned trajectory.
    """
    chemistry,anchor=nt._boundary(core,receiver,disposable=disposable)
    g.x._validate_atlas(receiver,atlas)
    if atlas.origin!="native" or any(atlas.slots): raise ValueError("empty native atlas required")
    _work(core,3,max_work_ticks)
    g.a._same_clock(state,chemistry);cue,bins=_source(core,source_token);nt._cue_norm(core,continuation)
    vocab=tuple(core.spiking_language_loop.token_ids);loop=core.spiking_language_loop;life=core._require_life()
    base=cue.detach().clone();sent=base;spent=0.;exclude=None
    if action is not None:
        g.h.validate_action(receiver,action)
        if action.source_tick!=chemistry.tick: raise ValueError("controlled action on wrong clock")
        spent=float(np.linalg.norm(action.native_delta)/np.linalg.norm(n._numpy(base)))
        if spent>policy.max_total_relative_norm: raise ValueError("controlled dose budget")
        exclude=(action.module,action.plane)
        sent=n.realize_inputs(base,action,atlas.threshold_policy.max_relative_norm)[2]
    nt._check_anchor(core,receiver,chemistry,anchor)
    try:
        with core.evaluation_context(strict_content=True):
            first,ch0=_decision(core,receiver,loop,life,sent,vocab,chemistry.tick,anchor,False)
            fresh,post=_fresh_physical(core,receiver,atlas,state,ch0,first,base,source_token,bins,
                                      role,modules,exclude=exclude,spent=spent,policy=policy)
            if fresh.candidates: raise RuntimeError("empty memory fabricated a candidate")
            second,ch1=_decision(core,receiver,loop,life,base,vocab,chemistry.tick+1,anchor,False)
            if post!=ch1: raise RuntimeError("fresh chemistry changed")
            third,ch2=_decision(core,receiver,loop,life,continuation.detach().clone(),vocab,chemistry.tick+2,anchor,False)
    finally:
        nt._check_anchor(core,receiver,chemistry,anchor)
    return fresh,(first,second,third),(ch0,ch1,ch2)
