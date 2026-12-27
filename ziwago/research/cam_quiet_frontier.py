"""Exact-anchor quiet recovery and bidirectional fast-state causal frontier."""
from __future__ import annotations

from dataclasses import asdict
import math
import time

from .cam_quiet import QuietPolicy,FAST_FIELDS,capture_fast_state,settle_quiet,swap_observed_fast_state,protected_witness
from .cam_stepwise import _identity
from .cam_eos_opportunities import summarize_eos_opportunities
from ziwago.evaluation.native_generation_probe import _validate_cases,run_native_generation_probe
from ziwago.organism.trace_anchor import preflight_trace_anchor
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256


def _summary(free,settled,baseline=None):
    rows=free['rows'];onsets=sum(r['raw_decisions'][0]['eventful'] for r in rows)
    family={}
    for r in rows:family.setdefault(r['family_id'],[]).append(int(r['raw_decisions'][0]['eventful']))
    result=dict(cases=len(rows),families=len(family),eventful_onsets=onsets,
        family_macro_eventful_onset=sum(sum(v)/len(v) for v in family.values())/len(family),
        completed_correct=free['completed_correct'],learned_eos=free['learned_eos'],content_exact=free['content_exact'],
        free_ticks=free['physical_ticks'],settlement_ticks=settled['physical_ticks'],
        modeled_per_request_ticks=free['physical_ticks']+len(rows)*settled['physical_ticks'],
        eos=summarize_eos_opportunities(rows))
    if baseline is not None:
        left=baseline['rows']
        if [r['case_id'] for r in left]!=[r['case_id'] for r in rows]:raise ValueError('Unpaired quiet comparison')
        result['paired_vs_no_rest']=[dict(case_id=r['case_id'],onset_delta=int(r['raw_decisions'][0]['eventful'])-int(l['raw_decisions'][0]['eventful']),
            completed_correct_delta=int(r['completed_correct'])-int(l['completed_correct'])) for l,r in zip(left,rows,strict=True)]
    return result


def run_quiet_frontier(core,cases,*,anchor_path,anchor_receipt,disposable=False,
                       fixed_ticks=(0,1,2,4,8,16,24),adaptive_cap=8,refractory_target=.10,
                       max_tokens=4,max_physical_ticks=16384,max_seconds=300.,counterfactuals=True):
    """All arms start at an exact private before-image and reference-blind policy.

    No production path is modified. Settlement occurs once per arm then every
    independent case begins at the same resulting anchor; cost is separately
    reconstructed as if settlement were applied for every request. Private
    counterfactual donors cannot be supplied by callers: both are captured on
    this receiver, with the original and real one-tick state pinned.
    """
    caps=tuple(fixed_ticks)
    if (disposable is not True or not caps or len(caps)>8 or any(type(c) is not int or not 0<=c<=32 for c in caps)
            or tuple(sorted(set(caps)))!=caps or caps[0]!=0 or (counterfactuals and 1 not in caps)
            or type(counterfactuals) is not bool or type(max_tokens) is not int or not 1<=max_tokens<=128
            or type(max_physical_ticks) is not int or max_physical_ticks<1
            or type(max_seconds) not in (int,float) or not math.isfinite(max_seconds) or max_seconds<=0):
        raise ValueError('Bounded exact disposable quiet frontier required')
    adaptive=QuietPolicy(adaptive_cap,refractory_target);cases=_validate_cases(cases)
    if len(cases)>64:raise ValueError('Bounded explicit case inventory required')
    proof=preflight_trace_anchor(core,anchor_path,anchor_receipt)
    if proof.get('status')!='EXACT_ANCHOR_VERIFIED':raise ValueError('Unverified private quiet anchor')
    anchor=proof['anchor']; pinned=anchor['runtime_sha256'];source=anchor['runtime_source_sha256'];tick=anchor['physical_tick']
    start=time.monotonic(); used=0;arms={}; donor=None;original=None; donor_receipt=None;inner_pinned=None
    def assert_anchor():
        if _identity(core)!=pinned or int(core.chemistry.tick)!=tick or runtime_source_sha256()!=source:
            raise RuntimeError('Exact original runtime, source or clock not restored')
    def remaining():
        p=max_physical_ticks-used;t=max_seconds-(time.monotonic()-start)
        if p<=0 or t<=0:raise TimeoutError('No partial quiet frontier report')
        return {'max_physical_ticks':p,'max_seconds':t}
    assert_anchor()
    specs=[(f'quiet{n}',QuietPolicy(n),(),False,0) for n in caps]
    specs += [('adaptive',adaptive,(),False,0),('quiet0_dwell1',QuietPolicy(0),(),False,1),('adaptive_dwell1',adaptive,(),False,1)]
    if counterfactuals:
        for fields,tag in [(('refr',),'refr'),(('v_s','v_d','v_a'),'membrane'),(FAST_FIELDS,'both')]:
            specs.append((f'cw0_exchange_{tag}',QuietPolicy(0),fields,False,0))
            specs.append((f'cw1_restore_{tag}',QuietPolicy(1),fields,True,0))
    try:
        with core.evaluation_context(strict_content=True):
            prompts={tuple(core.encode_text(c.prompt)) for c in cases}
            if len(prompts)!=len(cases) or not all(prompts):raise ValueError('Aliased or empty tokenized prompt inventory')
        assert_anchor()
        for name,policy,fields,reverse,dwell in specs:
            budget=remaining()
            if policy.max_ticks>=budget['max_physical_ticks']:raise TimeoutError('No partial quiet frontier report')
            with core.evaluation_context(strict_content=True):
                current=_identity(core)
                if inner_pinned is None:inner_pinned=current
                elif current!=inner_pinned:raise RuntimeError('Evaluation starts from different full runtime bytes')
                if name=='quiet1' and counterfactuals:original=capture_fast_state(core)
                settled=settle_quiet(core,policy);used+=settled['physical_ticks']
                if name=='quiet1' and counterfactuals:
                    donor=capture_fast_state(core);donor_receipt=data_sha256(settled)
                swapped=None
                if fields:
                    if donor is None or original is None:raise RuntimeError('Missing actual same-owner donor')
                    if reverse and data_sha256(settled)!=donor_receipt:
                        raise RuntimeError('Reverse arm did not reproduce exact physical one-tick donor trajectory')
                    swapped=swap_observed_fast_state(core,original if reverse else donor,fields)
                prefree=_identity(core);protected=protected_witness(core)
                free=run_native_generation_probe(core,cases,max_tokens=max_tokens,release_adaptation=True,
                                                  recovery_windows=dwell,detailed_delivery=True,**remaining())
                used+=free['physical_ticks']
                if _identity(core)!=prefree or protected_witness(core)!=protected:raise RuntimeError('Prepared native case anchor not restored')
                arms[name]=dict(settlement=settled,counterfactual=swapped,free=free,prepared_sha256=prefree,
                                 prepared_restored=True,physical_cost=settled['physical_ticks']+free['physical_ticks'])
            assert_anchor()
        if used>max_physical_ticks or time.monotonic()-start>=max_seconds:raise TimeoutError('No partial quiet frontier report')
    finally:assert_anchor()
    baseline=arms['quiet0']['free']
    for arm in arms.values():arm['summary']=_summary(arm['free'],arm['settlement'],baseline)
    return dict(schema='ziwago.cam_quiet_frontier.v1',status='NATIVE_QUIET_DYNAMICS_DIAGNOSTIC_NOT_ACCEPTED',
                anchor_sha256=pinned,source_sha256=source,anchor_restored=True,cases_sha256=data_sha256([asdict(c) for c in cases]),
                same_initial_anchor=True,case_count=len(cases),physical_ticks=used,seconds=time.monotonic()-start,
                arms=arms,donor_sha256=data_sha256(donor) if donor is not None else None,
                original_fast_sha256=data_sha256(original) if original is not None else None,
                physical_donor_receipt_sha256=donor_receipt,nonphysical_counterfactuals=counterfactuals,
                target_blind_settlement=True,release_permitted=False,G3_tested=False,retention_verified=False)
