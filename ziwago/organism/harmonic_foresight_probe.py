"""Actual native 1/2/4 horizon trials; disposable Flat only.

Full chronological windows, no reset inside a trajectory, no labels in
collection. Every arm is rolled back to the same runtime and RNG anchor.
"""
from __future__ import annotations

import numpy as np
from ziwago.core import multiscale_harmonic_foresight as f
from ziwago.organism import harmonic_planning_probe as p
from ziwago.organism import harmonic_native_probe as n
from ziwago.organism import harmonic_threshold_probe as nt
from ziwago.organism.trainer_handoff import _runtime_digests

g=f.g


def capture_schedule(core,tokens):
    tokens=tuple(tokens)
    inputs=tuple(p._source(core,v)[0] for v in tokens)
    return f.Schedule(tokens,tuple(n._numpy(v) for v in inputs))


def _inputs(core,schedule):
    if not isinstance(schedule,f.Schedule):raise ValueError("explicit continuation schedule required")
    inputs=tuple(p._source(core,v)[0] for v in schedule.tokens)
    if any(not np.array_equal(n._numpy(v),q) for v,q in zip(inputs,schedule.cues)):
        raise ValueError("continuations must match actual canonical registered inputs")
    return inputs


def _post(core,receiver,last):
    ch=g.a.capture_native_chemistry(core.chemistry,receiver.zones,owner_id=receiver.owner)
    mesh=core.moe_cortex.synaptic_mesh
    if (_runtime_digests(core)[0]!=last.end_sha or ch.tick!=last.frames[0].tick
        or mesh.last_tick_id!=ch.tick or
        not np.array_equal(n._numpy(mesh.population_state).reshape(-1),last.frames[0].activity)):
        raise RuntimeError("actual terminal Mesh/chemistry anchor mismatch")
    return ch


def collect_navigation(core,receiver,atlas,graph,start,schedule,*,ranks=(0,1),
                       disposable=False,policy=f.Policy(),language_onset=False):
    """Bounded 36 ticks/rank; all ranks predeclared, never target-ranked here."""
    if type(language_onset) is not bool:raise ValueError("explicit language onset")
    ranks=f.work_plan(policy,ranks)
    chemistry,anchor=nt._boundary(core,receiver,disposable=disposable)
    p._work(core,len(ranks)*f.WORK_PER_RANK,policy.max_work_ticks)
    if graph.policy!=policy.planning:raise ValueError("planning policy mismatch")
    g.validate_graph(receiver,atlas,graph);g.validate_start(receiver,atlas,start,graph.policy)
    f.validate_schedule(start,schedule)
    base,bins=p._source(core,start.source_token);tail=_inputs(core,schedule);ctx=start.initial
    mesh=core.moe_cortex.synaptic_mesh;vocab=tuple(core.spiking_language_loop.token_ids)
    if (graph.origin!="native" or ctx.anchor_sha!=anchor or ctx.chemistry!=chemistry
        or vocab!=start.plan.vocabulary or not np.array_equal(n._numpy(base),ctx.cue)
        or not np.array_equal(bins,start.source_bins) or mesh.last_tick_id!=chemistry.tick
        or not np.array_equal(n._numpy(mesh.population_state).reshape(-1),ctx.previous_frame.activity)):
        raise ValueError("current physical seed, canonical cue or vocabulary mismatch")
    nt._check_anchor(core,receiver,chemistry,anchor)
    threshold=atlas.threshold_policy
    first_input=n.realize_inputs(base,start.first_action,threshold.max_relative_norm)[2]
    static_input=n.realize_inputs(base,start.frozen_action,threshold.max_relative_norm)[2]
    first_cost=float(np.linalg.norm(start.first_action.native_delta)/np.linalg.norm(ctx.cue))
    tick=chemistry.tick;out=[]
    for rank in ranks:
        traces=[];terminal=[]
        for j in range(len(g.ARMS)):
            nt._check_anchor(core,receiver,chemistry,anchor)
            loop=core.spiking_language_loop;life=core._require_life()
            applied=j in (2,3,4)
            try:
                with core.evaluation_context(strict_content=True):
                    first,ch0=p._decision(core,receiver,loop,life,first_input if applied else base,vocab,
                                         tick,anchor,language_onset)
                    fresh,post=p._fresh_physical(core,receiver,atlas,start.state,ch0,first,base,start.source_token,
                       bins,start.role,start.modules,exclude=(start.first_action.module,start.first_action.plane),
                       spent=first_cost if applied else 0.,policy=graph.policy)
                    rd=g.select(receiver,atlas,graph,start,fresh,explore=True,exploration_rank=rank) if j in (4,5) else None
                    dose=g.frozen_dose(receiver,atlas,start,post) if j==3 else (
                        rd.candidate.action if rd is not None and rd.candidate is not None else None)
                    status=("frozen" if dose is not None else "frozen_closed") if j==3 else (
                        rd.status if rd is not None else "no_second_dose")
                    sent=base if dose is None else static_input if j==3 else n.realize_inputs(
                        base,dose,threshold.max_relative_norm)[2]
                    second,ch1=p._decision(core,receiver,loop,life,sent,vocab,tick+1,anchor,False)
                    if ch1!=post:raise RuntimeError("fresh chemistry changed before next decision")
                    windows=[first,second];chem=[ch0,ch1]
                    for k,inp in enumerate(tail,2):
                        w,ch=p._decision(core,receiver,loop,life,inp,vocab,tick+k,anchor,False)
                        windows.append(w);chem.append(ch)
                    endpoint=_post(core,receiver,windows[-1])
            finally:
                nt._check_anchor(core,receiver,chemistry,anchor)
            traces.append(g.Trace(tuple(windows),tuple(chem),fresh.identity,
                     None if rd is None else rd.identity,None if dose is None else dose.identity,status))
            terminal.append(endpoint)
        obs=g.Observation("native",start.identity,graph.identity,True,tuple(traces),rank)
        out.append(f.Observation(schedule.identity,obs,tuple(terminal)))
    # Across ranks, all common physical prefixes (including controls) must
    # reproduce byte-for-byte before any evidence can be returned.
    for i,obs in enumerate(out):
        for other in out[:i]:
            for j in (0,1,2,3):
                if (obs.exploratory.traces[j].identity!=other.exploratory.traces[j].identity
                    or obs.final_chemistry[j]!=other.final_chemistry[j]):
                    raise RuntimeError("cross-rank control divergence")
    return tuple(out)


def probe_empty_atlas(core,receiver,atlas,state,role,modules,source_token,schedule,*,action=None,
                      disposable=False,policy=f.Policy()):
    """Raw native six-tick seam; no learned route is fabricated.

    Baseline and sham, plus optional controlled seed, receive identical
    canonical continuations. Every actual first observation feeds HMT7,
    which must abstain on genuinely empty memory.
    """
    chemistry,anchor=nt._boundary(core,receiver,disposable=disposable)
    g.x._validate_atlas(receiver,atlas)
    if atlas.origin!="native" or any(atlas.slots):raise ValueError("empty native atlas required")
    arms=3 if action is not None else 2
    p._work(core,arms*f.WINDOWS,policy.max_work_ticks)
    g.a._same_clock(state,chemistry)
    base,bins=p._source(core,source_token);tail=_inputs(core,schedule)
    vocab=tuple(core.spiking_language_loop.token_ids);first_input=base;cost=0.;exclude=None
    if action is not None:
        g.h.validate_action(receiver,action)
        if action.source_tick!=chemistry.tick:raise ValueError("controlled action on wrong clock")
        cost=float(np.linalg.norm(action.native_delta)/np.linalg.norm(n._numpy(base)))
        if cost>policy.planning.max_total_relative_norm:raise ValueError("controlled dose budget")
        exclude=(action.module,action.plane)
        first_input=n.realize_inputs(base,action,atlas.threshold_policy.max_relative_norm)[2]
    nt._check_anchor(core,receiver,chemistry,anchor)
    out=[]
    for j in range(arms):
        applied=j==2
        loop=core.spiking_language_loop;life=core._require_life()
        try:
            with core.evaluation_context(strict_content=True):
                first,ch0=p._decision(core,receiver,loop,life,first_input if applied else base,vocab,
                                     chemistry.tick,anchor,False)
                fresh,post=p._fresh_physical(core,receiver,atlas,state,ch0,first,base,source_token,
                    bins,role,modules,exclude=exclude,spent=cost if applied else 0.,policy=policy.planning)
                if fresh.candidates:raise RuntimeError("empty memory fabricated a candidate")
                windows=[first];chem=[ch0]
                for k,inp in enumerate((base,*tail),1):
                    w,ch=p._decision(core,receiver,loop,life,inp,vocab,chemistry.tick+k,anchor,False)
                    if k==1 and ch!=post:raise RuntimeError("fresh chemistry changed")
                    windows.append(w);chem.append(ch)
                endpoint=_post(core,receiver,windows[-1])
        finally:
            nt._check_anchor(core,receiver,chemistry,anchor)
        out.append((fresh,tuple(windows),tuple(chem),endpoint))
    if (out[0][0].identity!=out[1][0].identity or
        tuple(v.identity for v in out[0][1])!=tuple(v.identity for v in out[1][1]) or out[0][2:]!=out[1][2:]):
        raise RuntimeError("native multiscale sham mismatch")
    return tuple(out)


def probe_certified(core,receiver,atlas,graph,book,start,schedule,*,disposable=False):
    """Run a target-free HMT8 proposal in the exact disposable recipient.

    No qualified candidate => no second intervention. All horizons stay
    observed (even if the earliest supported horizon is short). No state
    or learned atlas is installed. This is not free autoregressive text.
    """
    chemistry,anchor=nt._boundary(core,receiver,disposable=disposable)
    f.validate_atlas(receiver,atlas,book);g.validate_graph(receiver,atlas,graph)
    if book.origin!="native" or graph.policy!=book.policy.planning:
        raise ValueError("actual native foresight certificate required")
    g.validate_start(receiver,atlas,start,graph.policy);f.validate_schedule(start,schedule)
    p._work(core,f.WINDOWS,book.policy.max_work_ticks)
    base,bins=p._source(core,start.source_token);tail=_inputs(core,schedule)
    ctx=start.initial;mesh=core.moe_cortex.synaptic_mesh
    vocab=tuple(core.spiking_language_loop.token_ids)
    if (ctx.anchor_sha!=anchor or ctx.chemistry!=chemistry or vocab!=start.plan.vocabulary
        or not np.array_equal(n._numpy(base),ctx.cue) or not np.array_equal(bins,start.source_bins)
        or mesh.last_tick_id!=chemistry.tick
        or not np.array_equal(n._numpy(mesh.population_state).reshape(-1),ctx.previous_frame.activity)):
        raise ValueError("current physical seed, canonical cue or vocabulary mismatch")
    nt._check_anchor(core,receiver,chemistry,anchor)
    threshold=atlas.threshold_policy
    sent=n.realize_inputs(base,start.first_action,threshold.max_relative_norm)[2]
    tick=chemistry.tick;loop=core.spiking_language_loop;life=core._require_life()
    try:
        with core.evaluation_context(strict_content=True):
            first,ch0=p._decision(core,receiver,loop,life,sent,vocab,tick,anchor,False)
            post=_post(core,receiver,first)
            decision=f.choose(receiver,atlas,graph,book,start,schedule,first,post)
            if _runtime_digests(core)[0]!=first.end_sha:
                raise RuntimeError("foresight selection wrote native runtime")
            sent=base if decision.candidate is None else n.realize_inputs(
                base,decision.candidate.action,threshold.max_relative_norm)[2]
            second,ch1=p._decision(core,receiver,loop,life,sent,vocab,tick+1,anchor,False)
            if ch1!=post:raise RuntimeError("post-seed chemistry changed")
            windows=[first,second];chem=[ch0,ch1]
            for k,inp in enumerate(tail,2):
                w,ch=p._decision(core,receiver,loop,life,inp,vocab,tick+k,anchor,False)
                windows.append(w);chem.append(ch)
            endpoint=_post(core,receiver,windows[-1])
    finally:
        nt._check_anchor(core,receiver,chemistry,anchor)
    return decision,tuple(windows),tuple(chem),endpoint


def qualify_native(core,receiver,atlas,graph,book,fit,held,protected,fresh,*,disposable=False):
    chemistry,anchor=nt._boundary(core,receiver,disposable=disposable)
    if book.origin!="native":raise ValueError("actual native foresight atlas required")
    out=f.qualify(receiver,atlas,graph,book,fit,held,protected,fresh,commit_chemistry=chemistry)
    nt._check_anchor(core,receiver,chemistry,anchor)
    return out
