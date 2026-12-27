"""Exact-anchor onset/dwell factorial on actual Flat, never installs a policy."""
from __future__ import annotations

from dataclasses import asdict
import math
import time

from .cam_stepwise import _identity
from ziwago.evaluation.native_generation_probe import (
    _observe_raw_eos, _validate_cases, run_native_generation_probe,
)
from ziwago.organism.trace_anchor import preflight_trace_anchor
from ziwago.organism.trainer_handoff import data_sha256, runtime_source_sha256


def _mean(values):
    return sum(values)/len(values) if values else None


def _family_macro(rows, fn):
    groups={}
    for r in rows:groups.setdefault(r['family_id'],[]).append(float(fn(r)))
    return _mean([_mean(v) for v in groups.values()])


def _summary(report, baseline):
    rows=report['rows']; base={r['case_id']:r for r in baseline['rows']}
    if set(base)!={r['case_id'] for r in rows}:raise ValueError('Unpaired policy comparison')
    onset=lambda r:r['raw_decisions'][0]['eventful']
    pairs=[dict(case_id=r['case_id'],family_id=r['family_id'],
                onset_rescued=onset(r) and not onset(base[r['case_id']]),
                onset_lost=not onset(r) and onset(base[r['case_id']]),
                physical_tick_delta=r['physical_ticks']-base[r['case_id']]['physical_ticks'],
                completed_correct_delta=int(r['completed_correct'])-int(base[r['case_id']]['completed_correct'])) for r in rows]
    return dict(cases=len(rows),families=len({r['family_id'] for r in rows}),
        eventful_onsets=sum(onset(r) for r in rows),onset_family_macro=_family_macro(rows,onset),
        eventful_decisions=sum(r['decision_count']-r['eventless_decisions'] for r in rows),
        attempted_decisions=sum(r['decision_count'] for r in rows),
        no_event_finishes=sum(r['finish_reason']=='no_mesh_event' for r in rows),
        onset_rescues=sum(p['onset_rescued'] for p in pairs),onset_losses=sum(p['onset_lost'] for p in pairs),
        onset_top1=sum(r['canonical_reference'].get('available') is True and
                       r['canonical_reference']['positions'][0]['rank']==1 for r in rows),
        content_exact=report['content_exact'],learned_eos=report['learned_eos'],completed_correct=report['completed_correct'],
        physical_ticks=report['physical_ticks'],mean_case_physical_ticks=_mean([r['physical_ticks'] for r in rows]),
        extra_ticks=sum(r['recovery']['extra_ticks_used'] for r in rows),
        stage_counts={s:sum(r['raw_decisions'][0]['delivery']['stage']==s for r in rows) for s in
                      ('fresh_delivery','no_cortical_spikes','no_raw_mesh_proposal','recurrent_competition_without_fresh_winner')},
        paired_vs_continuous_no_dwell=pairs)


def run_delivery_frontier(core,cases,*,anchor_path,anchor_receipt,disposable=False,
                          dwell_caps=(0,1,2,4),max_tokens=4,max_physical_ticks=16384,max_seconds=300.):
    """Use same initial state and source for all declared policies and legacy TF.

    This is not a same-pretarget-state intervention after divergent histories.
    No tuning or selection on the evaluation families is performed.
    """
    if disposable is not True:raise ValueError('Require explicitly disposable exact receiver')
    caps=tuple(dwell_caps)
    if (not caps or len(caps)>5 or any(type(c) is not int or not 0<=c<=16 for c in caps)
            or tuple(sorted(set(caps)))!=caps or caps[0]!=0):raise ValueError('Require unique increasing dwell caps including zero')
    if (type(max_tokens) is not int or not 1<=max_tokens<=128 or type(max_physical_ticks) is not int or max_physical_ticks<1
            or type(max_seconds) not in (float,int) or not math.isfinite(max_seconds) or max_seconds<=0):
        raise ValueError('Invalid diagnostic budget')
    if not getattr(core.life.cfg,'language_full_window',False):raise ValueError('Require complete native physical windows')
    cases=_validate_cases(cases)
    proof=preflight_trace_anchor(core,anchor_path,anchor_receipt)
    if proof.get('status')!='EXACT_ANCHOR_VERIFIED':raise ValueError('Unverified exact native anchor')
    anchor=proof['anchor']; pinned=anchor['runtime_sha256']; source=anchor['runtime_source_sha256']
    start=time.monotonic(); used=0; arms={}; legacy=[]
    def assert_anchor():
        if _identity(core)!=pinned or int(core.chemistry.tick)!=anchor['physical_tick'] or runtime_source_sha256()!=source:
            raise RuntimeError('Exact state or runtime source was not restored')
    def remaining():
        p=max_physical_ticks-used;t=max_seconds-(time.monotonic()-start)
        if p<=0 or t<=0:raise TimeoutError('No partial delivery frontier report')
        return {'max_physical_ticks':p,'max_seconds':t}
    assert_anchor()
    try:
        prompts={}
        with core.evaluation_context(strict_content=True):
            for case in cases:
                prompt=tuple(core.encode_text(case.prompt)); ref=tuple(core.encode_text(case.accepted[0]))
                if (not prompt or not ref or len(ref)>=core.dendritic_plateau_readout.max_pos
                        or len(ref)+1>max_tokens or core.eos_token_id in ref
                        or not all(t in core.spiking_language_loop.token_to_col for t in ref)):
                    raise ValueError('Canonical reference must fit declared native position budget and vocabulary')
                if prompt in prompts:raise ValueError('Tokenized prompt aliases in declared case inventory')
                prompts[prompt]=case.case_id
        assert_anchor()
        for case in cases:
            remaining()
            # Native historical teacher protocol intentionally preserves fast ALIF
            # adaptation and can proceed across an eventless position. Nothing in
            # this harness changes that protocol or equates its trajectory to free.
            with core.evaluation_context(strict_content=True):
                with _observe_raw_eos(core,strict=True,detailed=True) as recs:
                    tf=core.teacher_forced_likelihood(case.prompt,case.accepted[0],native_trace_diagnostics=True)
                if tf.get('available') is not True or not recs or recs[0]['position']!=0 or recs[0]['prefix']:
                    raise ValueError('Missing actual teacher-forced onset')
                n=tf['measured_physical_ticks']; before=anchor['physical_tick']
                if type(n) is not int or n<1 or tf['start_physical_tick']!=before or recs[-1]['tick_after']!=before+n:
                    raise ValueError('Teacher-forced clock receipt does not match observed distribution')
                if sum(r['eventful'] for r in recs[:-1])!=tf['scored_token_count'] or not tf['termination']['available']:
                    raise ValueError('Teacher content/EOS event accounting mismatch')
                if len(recs)!=tf['token_count']+1:raise ValueError('Teacher distribution count mismatch')
                onset=recs[0]; first=tf['token_rank_trace'][0]
                legacy.append(dict(case_id=case.case_id,family_id=case.family_id,physical_ticks=n,
                    content_positions=tf['token_count'],content_scored=tf['scored_token_count'],
                    termination_eventful=recs[-1]['eventful'],onset_eventful=onset['eventful'],
                    onset_rank=first['target_rank_in_evaluated_distribution'],onset_nll=first['target_nll'],
                    onset_query_sha256=onset['query_sha256'],onset_logits_sha256=data_sha256(onset['raw_logits']),
                    onset_delivery=onset['delivery'],physical_tick_ids=[r['frame_ticks'] for r in recs]))
                used+=n
            assert_anchor()
        for release in (False,True):
            for cap in caps:
                name=f'{"release" if release else "continuous"}_dwell{cap}'
                report=run_native_generation_probe(core,cases,max_tokens=max_tokens,release_adaptation=release,
                                                    recovery_windows=cap,detailed_delivery=True,**remaining())
                used+=report['physical_ticks'];assert_anchor()
                arms[name]=report
        if used>max_physical_ticks or time.monotonic()-start>=max_seconds:raise TimeoutError('No partial delivery frontier report')
    finally:assert_anchor()
    baseline=arms['continuous_dwell0'];legacy_by={r['case_id']:r for r in legacy}
    for name,r in arms.items():
        r['summary']=_summary(r,baseline)
        r['historical_teacher_onset_comparison']=[dict(case_id=x['case_id'],
             historical_eventful=legacy_by[x['case_id']]['onset_eventful'],free_eventful=x['raw_decisions'][0]['eventful'],
             identical_query_tensor=legacy_by[x['case_id']]['onset_query_sha256']==x['raw_decisions'][0]['query_sha256'],
             identical_raw_logits=legacy_by[x['case_id']]['onset_logits_sha256']==x['raw_decisions'][0]['raw_logits_sha256'],
             same_pre_target_state_claimed=False) for x in r['rows']]
    return {'schema':'ziwago.cam_delivery_frontier.v1','status':'NATIVE_ONSET_DWELL_DIAGNOSTIC_NOT_ACCEPTED',
            'anchor_sha256':pinned,'source_sha256':source,'initial_clock':anchor['physical_tick'],
            'cases_sha256':data_sha256([asdict(c) for c in cases]),'same_initial_anchor':True,
            'anchor_restored':True,'legacy_teacher':legacy,'arms':arms,'dwell_caps':list(caps),
            'physical_ticks':used,'seconds':time.monotonic()-start,'reference_forced_in_free':False,
            'production_default_arm':'release_dwell0','historical_diagnostic_arm':'continuous_dwell0',
            'release_permitted':False,'G3_tested':False,'retention_verified':False}
