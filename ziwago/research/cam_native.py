"""Exact-anchor native CAM A/B comparison (explicit, disposable, evaluation-only).

Different teacher-forced trajectories share their *initial* anchor, not every
prefix state. Never use these outcomes as same-target-step reliability labels.
Raw free generation is measured separately; no parameters are fitted or written.
"""
from __future__ import annotations

from dataclasses import asdict
import math
import time
from typing import Mapping

from .cam_policy import CAMPolicy, _evaluation_trial


def _limit(value, name, maximum=None):
    if type(value) is not int or value<1 or (maximum is not None and value>maximum):
        raise ValueError(f'Invalid {name}')
    return value


def _case_inventory(core, capture, generation):
    from ziwago.organism.native_replay_capture import NativeReplayCase
    from ziwago.evaluation.native_generation_probe import GenerationCase
    if not capture or not generation or any(type(c) is not NativeReplayCase for c in capture) or any(type(c) is not GenerationCase for c in generation):
        raise ValueError('Require independent native capture and generation case inventories')
    both=capture+generation
    if any(not isinstance(c.case_id,str) or not c.case_id.strip() or not isinstance(c.family_id,str)
           or not c.family_id.strip() or not isinstance(c.prompt,str) or not c.prompt.strip() for c in both):
        raise ValueError('Every case requires stable case and semantic family identity')
    norm=lambda s:' '.join(s.casefold().split())
    if (len({c.case_id for c in both})!=len(both)
            or {c.family_id for c in capture}&{c.family_id for c in generation}
            or {norm(c.prompt) for c in capture}&{norm(c.prompt) for c in generation}):
        raise ValueError('Capture/generation case, family or prompt leakage')
    with core.evaluation_context(strict_content=True):
        train={tuple(core.encode_text(c.prompt)) for c in capture}
        test={tuple(core.encode_text(c.prompt)) for c in generation}
    if not all(train|test) or train&test:
        raise ValueError('Capture/generation native tokenized prompt leakage')


def _capture_metrics(batch, receipt):
    from ziwago.cognition.language.eos_objective import UNKNOWN, CONTINUE, STOP
    rows=[]
    for case in receipt['case_receipts']:
        rows.extend([*case['content'],case['termination']])
    n=len(rows)
    eventful=batch.role.eventful.detach().cpu().tolist()
    classes=batch.eos_class.detach().cpu().tolist()
    if len(eventful)!=n or len(classes)!=n or n!=receipt['positions']:
        raise ValueError('Native capture positions do not align')
    result={'positions':n,'eventful':sum(eventful),'eventless':n-sum(eventful)}
    for name,value in [('continue',CONTINUE),('stop',STOP),('unknown',UNKNOWN)]:
        selected=[i for i in range(n) if classes[i]==value]
        observed=[i for i in selected if eventful[i]]
        scores=[]
        for i in observed:
            x=rows[i].get('target_nll')
            if type(x) not in (int,float) or not math.isfinite(x):
                raise ValueError('Observed position lacks finite native target NLL')
            scores.append(float(x))
        eos_metrics=[rows[i].get('raw_eos',{}) for i in observed]
        eos_margins=[r['eos_margin'] for r in eos_metrics if r.get('available') is True]
        if any(not math.isfinite(v) for v in eos_margins):raise ValueError('Invalid native EOS margin')
        result[name]={'total':len(selected),'eventful':len(observed),'eventless':len(selected)-len(observed),
                      'mean_nll_eventful_only':sum(scores)/len(scores) if scores else None,
                      'mean_raw_eos_margin':sum(eos_margins)/len(eos_margins) if eos_margins else None}
    result['stop_continue_coverage']=bool(result['continue']['eventful'] and result['stop']['eventful'])
    return result


def run_native_cam_comparison(core, capture_cases, generation_cases, *, anchor_path,
                              anchor_receipt, policies: Mapping[str,CAMPolicy],
                              disposable=False, max_positions=256,
                              max_tokens=16, max_physical_ticks=16384,
                              max_seconds=300., learned_calibration=None):
    """Run immutable candidate policies AND unmodified baseline on actual Flat.

    Capture and generation semantic families must be independent; identity,
    exact serialized state/RNG and native clock must match after every arm.
    max_positions is per capture arm; physical ticks and wall time are global,
    cooperative budgets through existing capture and rollout entry points.
    ``disposable`` is deliberate: this cannot admit a live transfer.
    """
    from ziwago.organism.native_replay_capture import capture_native_replay_cases
    from ziwago.evaluation.native_generation_probe import run_native_generation_probe
    from ziwago.organism.trace_anchor import preflight_trace_anchor
    from ziwago.organism.trainer_handoff import data_sha256, runtime_source_sha256
    if disposable is not True:raise ValueError('Require an explicitly disposable exact receiver')
    _limit(max_positions,'max_positions');_limit(max_tokens,'max_tokens',128);_limit(max_physical_ticks,'max_physical_ticks')
    if type(max_seconds) not in (int,float) or not math.isfinite(max_seconds) or max_seconds<=0:raise ValueError('Invalid wall-time budget')
    if (not isinstance(policies,Mapping) or not 0<=len(policies)<=16 or (not policies and learned_calibration is None)
            or any(not isinstance(k,str) or not k.strip() or k in ('baseline','calibrated') or type(v) is not CAMPolicy for k,v in policies.items())):
        raise ValueError('Require named immutable research arms; baseline is automatic')
    arms={'baseline':CAMPolicy(),**dict(policies)}
    if learned_calibration is not None:arms['calibrated']=CAMPolicy()
    capture,generation=tuple(capture_cases),tuple(generation_cases)
    start=time.monotonic(); used=0; report={}
    proof=preflight_trace_anchor(core,anchor_path,anchor_receipt)
    if proof.get('status')!='EXACT_ANCHOR_VERIFIED':raise ValueError('Unverified exact native anchor')
    def baseline_hash():
        versions={}
        snapshot=core.export_runtime_state(reuse_tensors=True,versions=versions)
        digest=data_sha256(snapshot)
        if any(t._version!=v for t,v in versions.values()):
            raise RuntimeError('CAM receiver changed during anchored observation')
        return digest
    pinned=proof['anchor']['runtime_sha256']; tick=proof['anchor']['physical_tick']; source=runtime_source_sha256()
    def assert_anchor():
        if baseline_hash()!=pinned or int(core.chemistry.tick)!=tick or runtime_source_sha256()!=source:
            raise RuntimeError('CAM comparison anchor/source was not restored')
    def remaining():
        t=max_seconds-(time.monotonic()-start);p=max_physical_ticks-used
        if t<=0 or p<=0:raise TimeoutError('CAM comparison budget exhausted; no acceptance')
        return {'max_seconds':t,'max_physical_ticks':p}
    assert_anchor()
    try:
        _case_inventory(core,capture,generation);assert_anchor()
        calibration_binding=None
        if learned_calibration is not None:
            from .cam_calibration import ReliabilityCalibration
            from .cam_stepwise import source_anchor_binding
            calibration_binding=source_anchor_binding(proof['anchor'])
            if type(learned_calibration) is not ReliabilityCalibration or learned_calibration.source_anchor_sha256!=calibration_binding:
                raise ValueError('Learned reliability calibration does not bind this exact receiver/source')
            eval_families={c.family_id for c in capture+generation}
            if eval_families & (set(learned_calibration.train_families)|set(learned_calibration.dev_families)):
                raise ValueError('Calibration training/development family overlaps native independent evaluation')
            if not eval_families <= set(learned_calibration.reserve_families):
                raise ValueError('Independent native families must be predeclared reserve')
        for name,policy in arms.items():
            with _evaluation_trial(core,policy,_calibration_model=learned_calibration if name=='calibrated' else None,
                                   _calibration_anchor=calibration_binding if name=='calibrated' else None) as intervention:
                batch,receipt=capture_native_replay_cases(core,capture,anchor_path=anchor_path,
                    anchor_receipt=anchor_receipt,disposable=True,max_positions=max_positions,**remaining())
                used+=receipt['physical_ticks_including_prefill'];assert_anchor()
                metric=_capture_metrics(batch,receipt)
                free=run_native_generation_probe(core,generation,max_tokens=max_tokens,**remaining())
                used+=free['physical_ticks'];assert_anchor()
                report[name]={'policy':asdict(policy),'interventions':dict(intervention),
                    'capture_metrics':metric,'capture_receipt':receipt,'free_generation':free,
                    'runtime_state_restored':True}
        if used>max_physical_ticks or time.monotonic()-start>max_seconds:raise TimeoutError('CAM comparison exceeded cooperative budget')
    finally:
        assert_anchor()
    base=report['baseline']['free_generation']
    for name,row in report.items():
        free=row['free_generation']
        row['delta_independent_free_completed_correct']=free['completed_correct']-base['completed_correct']
        row['same_initial_anchor_not_same_pretarget_state']=True
    return {'schema':'ziwago.cam_native_comparison.v1','status':'DIAGNOSTIC_NOT_ACCEPTED',
            'anchor_sha256':pinned,'runtime_source_sha256':source,'physical_ticks':used,
            'wall_seconds':time.monotonic()-start,'arms':report,'same_initial_anchor':True,
            'same_target_state_before_scoring':False,'release_permitted':False,
            'assimilation_claimed':False,'retention_verified':False,
            'calibration_status':learned_calibration.status if learned_calibration is not None else None,
            'note':'Positive old-knowledge retention and new learning after release require separate native evidence.'}
