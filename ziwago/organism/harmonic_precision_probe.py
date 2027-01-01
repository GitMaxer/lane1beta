"""Exclusive actual Flat bridge for target-free HMT10 discovery and locked repeats."""
from ziwago.core import precision_harmonic_morphogenesis as d
from ziwago.organism import harmonic_skill_probe as skill
from ziwago.organism import harmonic_threshold_probe as nt
from ziwago.organism import harmonic_native_probe as n
from ziwago.organism import harmonic_planning_probe as p


def _collect(core,receiver,boundary,plane,threshold,policy):
    if plane is None or not plane.levels:return "no_complete_ladder",None,None
    ch,anchor=boundary.post,boundary.anchor
    cue,_=p._source(core,boundary.initial.token)
    # Actual torch remains authority for the whole locked schedule. No fallback
    # to the next plane after a device refusal or a physical result.
    for f in plane.levels:
        try:
            n.realize_inputs(cue,d.t.scaled_action(receiver,plane.action,f),threshold.max_relative_norm)
        except ValueError as exc:
            if str(exc)!="device precision cannot realize the proposed intervention":raise
            nt._check_anchor(core,receiver,ch,anchor)
            return "device_precision_refused",None,None
    state,receipt=d.s.boundary_state(receiver,boundary)
    ctx=d.x.capture_context(receiver,boundary.before,state,receipt,plane.action,ch,boundary.frame,
                            boundary.initial.cue,anchor_sha=anchor,origin="native")
    sweep=nt.collect_sweep(core,receiver,plane.action,cue,disposable=True,policy=threshold,
                 max_ticks_per_arm=1,max_work_ticks=policy.max_probe_ticks)
    nt._check_anchor(core,receiver,ch,anchor)
    d._check_sweep(receiver,boundary,plane,threshold,sweep,"native")
    return "observed",ctx,sweep


def explore(core,receiver,bank,boundary,*,disposable=False,policy=d.Policy()):
    """Return all-plane preflight, actual complete raw sweep or explicit refusal."""
    ch,anchor=skill._current(core,receiver,bank,boundary,disposable=disposable)
    plan=d.propose(receiver,bank,boundary,policy=policy)
    nt._check_anchor(core,receiver,ch,anchor)
    status,ctx,sweep=_collect(core,receiver,boundary,plan.selected,plan.threshold,policy)
    nt._check_anchor(core,receiver,ch,anchor)
    return status,plan,ctx,sweep


def repeat(core,receiver,discovery_bank,boundary,hypothesis,*,disposable=False):
    """Same discovered exact physical address and fixed ladder, no target in rollout."""
    ch,anchor=skill._current(core,receiver,discovery_bank,boundary,disposable=disposable)
    d.validate_hypothesis(receiver,discovery_bank,hypothesis)
    p0=hypothesis.plan
    end=hypothesis.sweep.samples[-1].probe.base.frames[-1].tick
    if (ch.tick<=end or boundary.form==hypothesis.boundary.form or anchor==hypothesis.boundary.anchor
        or boundary.vocabulary!=hypothesis.boundary.vocabulary
        or d.s.g._role_sha(boundary.role)!=d.s.g._role_sha(hypothesis.boundary.role)
        or boundary.modules!=hypothesis.boundary.modules):
        nt._check_anchor(core,receiver,ch,anchor)
        return "discovery_reuse_or_context_change",None,None
    plane=d.locked_plane(receiver,discovery_bank,boundary,p0.selected.address,p0.threshold,policy=p0.policy)
    result=_collect(core,receiver,boundary,plane,p0.threshold,p0.policy)
    nt._check_anchor(core,receiver,ch,anchor)
    return result
