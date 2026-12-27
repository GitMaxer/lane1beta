"""Same-snapshot paired native shared-cue experiment for a caller's receiver.

No corpus/checkpoint loader and no training. The caller must supply a
disposable exact receiver inside evaluation_context. Target is consumed only
by the post-forward scorer. An exact receiver source/checkpoint/capture
attestation remains the caller's separate responsibility.
"""
from __future__ import annotations
from dataclasses import asdict
import torch

from ziwago.organism.trainer_handoff import data_sha256
from .shared_cues import shared_control_grid
from .shared_calibration import ArmOutcome,SharedCase


def projector_binding(loop):
    return data_sha256({'W':loop.w_projector,'ids':list(loop.token_ids),'architecture':loop.architecture_id})


def _outcome(name,ids,logits,eventful,target):
    if not eventful:return ArmOutcome(name,'eventless',None,None)
    if target not in ids or logits.shape!=(len(ids),):return ArmOutcome(name,'candidate_miss',None,None)
    if not bool(torch.isfinite(logits).all()):return ArmOutcome(name,'nonfinite',None,None)
    col=ids.index(target)
    return ArmOutcome(name,'scored',float(-logits.double().log_softmax(0)[col]),
                      int((logits>=logits[col]).sum()))


@torch.no_grad()
def capture_native_shared_case(core,query,prefix,position,target,*,case_id,family_id,split,
                               state_snapshot=None,research_version_route=None):
    if not int(getattr(core,'_evaluation_depth',0)):
        raise ValueError('disposable read-only evaluation context required')
    if (type(position) is not int or position<0 or type(target) is not int or target<0
            or not isinstance(prefix,(list,tuple)) or len(prefix)!=position
            or any(type(t) is not int or t<0 for t in prefix)):
        raise ValueError('invalid explicit post-forward target or observed prefix')
    snap=core.export_runtime_state(reuse_tensors=True) if state_snapshot is None else state_snapshot
    receipt={'snapshot':snap,'query':query,'prefix':list(prefix),'position':position}
    state_sha=data_sha256(receipt)
    loop=core.spiking_language_loop
    binding=projector_binding(loop)
    outcomes=[];detail={};mass=None
    try:
        for name,control in shared_control_grid():
            core.load_runtime_state(snap,remove_missing_attributes=True)
            if not torch.equal(torch.get_rng_state(),snap['rng']['torch']):
                raise RuntimeError('pretarget RNG mismatch')
            loop=core.spiking_language_loop
            if projector_binding(loop)!=binding:raise RuntimeError('projector binding changed')
            # No target argument or output transformation inside the forward.
            ids,logits,out,l5=core._language_token_distribution(query,list(prefix),position,
                use_tdr=True,research_shared_control=control,
                **({'research_version_route':research_version_route} if research_version_route is not None else {}))
            ctx=core._last_mesh_context
            ancestry=ctx['research_source_ancestry']
            branch_mass=ancestry['shared_rank_mass']
            if mass is not None and mass!=branch_mass:
                raise RuntimeError('pre-intervention ancestry changed across arms')
            mass=branch_mass
            # Only here, after native forward, is the target inspected.
            outcome=_outcome(name,list(ids),logits,bool(loop.last_spike_nonzero),target)
            outcomes.append(outcome)
            detail[name]={'outcome':asdict(outcome),'native_eventful':bool(loop.last_spike_nonzero),
                          'spike_count':float(out.spike_count_window.sum()),
                          'native_tick_ids':list(getattr(loop,'last_mesh_vector_tick_ids',())),
                          'feature_sha256':data_sha256(loop.last_features),'l5_sha256':data_sha256(l5),
                          'pre_mesh_sha256':ancestry['effective_pre_mesh_sha256'],
                          'mass':dict(mass),'shared_owner_ids':list(ancestry['shared_owner_ids']),
                          'gain':ctx['research_shared_control']['tdr_gain']}
        if projector_binding(core.spiking_language_loop)!=binding:raise RuntimeError('native projector changed')
        if data_sha256(receipt)!=state_sha:raise RuntimeError('shared pretarget receipt mutated')
        return SharedCase(case_id,family_id,split,state_sha,binding,mass['lower'],tuple(outcomes)),detail
    finally:
        core.load_runtime_state(snap,remove_missing_attributes=True)
