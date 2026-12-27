"""Matched-prefix opposite-EOS benchmark, independent native free decisions.

A case pair declares identical answer prefix and opposite legal actions at the
same position. No label reaches the free decoder. Missing forks remain missing.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time

from .cam_stepwise import _identity
from .cam_quiet import QuietPolicy,settle_quiet,protected_witness
from .cam_eos_opportunities import summarize_eos_opportunities
from ziwago.evaluation.native_generation_probe import GenerationCase,run_native_generation_probe,_observe_raw_eos
from ziwago.organism.trace_anchor import preflight_trace_anchor
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256


@dataclass(frozen=True)
class ForkPair:
    pair_id: str
    family_id: str
    stop: GenerationCase
    go: GenerationCase


def admit_forks(core,pairs):
    pairs=tuple(pairs);seen=set();prompts=set();ids=set();out=[]
    if not pairs or len(pairs)>64:raise ValueError('Bounded nonempty fork inventory required')
    for p in pairs:
        if (type(p) is not ForkPair or not isinstance(p.pair_id,str) or not p.pair_id.strip() or p.pair_id in seen
                or not isinstance(p.family_id,str) or not p.family_id.strip() or type(p.stop) is not GenerationCase or type(p.go) is not GenerationCase
                or p.stop.family_id!=p.family_id or p.go.family_id!=p.family_id
                or len(p.stop.accepted)!=1 or len(p.go.accepted)!=1):raise ValueError('Explicit unambiguous opposite-EOS pair required')
        seen.add(p.pair_id)
        short=tuple(core.encode_text(p.stop.accepted[0]));long=tuple(core.encode_text(p.go.accepted[0]))
        q0=tuple(core.encode_text(p.stop.prompt));q1=tuple(core.encode_text(p.go.prompt));vocab=set(core.spiking_language_loop.token_ids)
        if (not short or len(long)<=len(short) or long[:len(short)]!=short or core.eos_token_id in long
                or any(t not in vocab for t in long) or len(long)>=core.dendritic_plateau_readout.max_pos
                or not q0 or len(q0)!=len(q1) or q0==q1 or q0 in prompts or q1 in prompts
                or p.stop.case_id==p.go.case_id or any(x.case_id in ids or not x.case_id.strip() for x in (p.stop,p.go))):
            raise ValueError('Fork must have matched prompt length, distinct tokenized cues and strict shared answer prefix')
        prompts.update((q0,q1));ids.update((p.stop.case_id,p.go.case_id))
        out.append(dict(pair_id=p.pair_id,family_id=p.family_id,stop_case_id=p.stop.case_id,go_case_id=p.go.case_id,
                        prefix=list(short),position=len(short),stop_prompt_ids=list(q0),go_prompt_ids=list(q1),
                        stop_answer_ids=list(short),go_answer_ids=list(long)))
    return out


def _fork_observation(rows,decl,expected):
    same=[r for r in rows if r['position']==decl['position'] and r['prefix']==decl['prefix']]
    if len(same)>1:raise ValueError('Repeated fork position')
    if not same:return dict(reached=False,eventful=False,observed=False,margin=None,selected_eos=None,reason='unreached_or_diverged')
    row=same[0]
    if row['legal_class']!=expected:raise ValueError('Actual fork legal class contradicts declaration')
    observed=row['score_available']
    if observed and (not row['eventful'] or type(row['eos_margin']) not in (int,float) or not math.isfinite(row['eos_margin'])):
        raise ValueError('Invalid native fork margin')
    return dict(reached=True,eventful=row['eventful'],observed=observed,margin=row['eos_margin'] if observed else None,
                selected_eos=row['eos_selected'] if observed else None,reason='scored' if observed else 'eventless_or_unavailable')


def score_fork_pairs(declarations,free_rows):
    by={r['case_id']:r for r in free_rows}
    expected={d[k] for d in declarations for k in ('stop_case_id','go_case_id')}
    if len(by)!=len(free_rows) or set(by)!=expected:raise ValueError('Unpaired or extra free case receipts')
    rows=[]
    for d in declarations:
        stop,go=by[d['stop_case_id']],by[d['go_case_id']]
        if any(not x['eos_opportunities']['available'] or x['eos_opportunities']['teacher_forced'] for x in (stop,go)):
            raise ValueError('Require actual legal free opportunities')
        s=_fork_observation(stop['eos_opportunities']['rows'],d,'stop');g=_fork_observation(go['eos_opportunities']['rows'],d,'continue')
        both=s['observed'] and g['observed'];difference=s['margin']-g['margin'] if both else None
        signs=s['margin']>0 and g['margin']<0 if both else None
        ss=stop['raw_decisions'][0];gg=go['raw_decisions'][0]
        rows.append(dict(**d,stop=s,go=g,onset_query_identical=ss['query_sha256']==gg['query_sha256'],
                         onset_logit_tensor_identical=ss['raw_logits_sha256']==gg['raw_logits_sha256'],both_reached=s['reached'] and g['reached'],both_eventful=both,
                         both_correct=bool(stop['completed_correct'] and go['completed_correct']),
                         both_signs_correct=signs,paired_margin_difference=difference,
                         stop_output=stop['observed_output'],go_output=go['observed_output'],
                         stop_finish=stop['finish_reason'],go_finish=go['finish_reason']))
    return _summarize(rows)


def _summarize(rows):
    n=len(rows);observed=[r for r in rows if r['both_eventful']];families={}
    for r in rows:families.setdefault(r['family_id'],[]).append(r)
    return dict(pair_count=n,family_count=len(families),both_reached=sum(r['both_reached'] for r in rows),
                both_eventful=len(observed),both_correct=sum(r['both_correct'] for r in rows),
                both_opposite_signs=sum(r['both_signs_correct'] is True for r in rows),
                conditional_opposite_sign_fraction=(sum(r['both_signs_correct'] is True for r in observed)/len(observed) if observed else None),
                mean_paired_margin_difference=(sum(r['paired_margin_difference'] for r in observed)/len(observed) if observed else None),
                family_macro_both_correct=sum(sum(r['both_correct'] for r in rs)/len(rs) for rs in families.values())/len(families),
                position_only_both_correct_upper_bound=0,onset_identical_query_pairs=sum(r['onset_query_identical'] for r in rows),onset_identical_logits_pairs=sum(r['onset_logit_tensor_identical'] for r in rows),rows=rows)


def run_fork_benchmark(core,pairs,*,anchor_path,anchor_receipt,disposable=False,max_tokens=5,
                       max_physical_ticks=8192,max_seconds=300.,level='reserve'):
    if (disposable is not True or level not in ('dev','reserve') or type(max_tokens) is not int or not 1<=max_tokens<=128
            or type(max_physical_ticks) is not int or max_physical_ticks<1 or type(max_seconds) not in (int,float) or not math.isfinite(max_seconds) or max_seconds<=0):
        raise ValueError('Exact bounded disposable fork study required')
    pairs=tuple(pairs);proof=preflight_trace_anchor(core,anchor_path,anchor_receipt);a=proof['anchor']
    if proof.get('status')!='EXACT_ANCHOR_VERIFIED':raise ValueError('Unverified fork anchor')
    pinned=a['runtime_sha256'];source=a['runtime_source_sha256'];start=time.monotonic();used=0
    def assert_anchor():
        if _identity(core)!=pinned or int(core.chemistry.tick)!=a['physical_tick'] or runtime_source_sha256()!=source:
            raise RuntimeError('Fork benchmark failed anchor/source restoration')
    def remaining():
        p=max_physical_ticks-used;t=max_seconds-(time.monotonic()-start)
        if p<=0 or t<=0:raise TimeoutError('No partial fork report')
        return {'max_physical_ticks':p,'max_seconds':t}
    assert_anchor()
    try:
        with core.evaluation_context(strict_content=True):
            declarations=admit_forks(core,pairs)
            if any(len(d['go_answer_ids'])+1>max_tokens for d in declarations):raise ValueError('Free budget must allow both full legal answers including EOS')
        assert_anchor()
        with core.evaluation_context(strict_content=True):
            settled=settle_quiet(core,QuietPolicy(8,.10));used+=settled['physical_ticks'];prepared=_identity(core);witness=protected_witness(core)
            cases=[c for p in pairs for c in (p.stop,p.go)]
            free=run_native_generation_probe(core,cases,max_tokens=max_tokens,release_adaptation=True,detailed_delivery=True,**remaining())
            used+=free['physical_ticks']
            if _identity(core)!=prepared:raise RuntimeError('Settled anchor changed after free generation')
            free_pairs=score_fork_pairs(declarations,free['rows']);free['eos_summary']=summarize_eos_opportunities(free['rows'])
            # Teacher forcing remains a separate localization measure. Native
            # teacher protocol does not apply the free new-utterance release.
            historical=[]
            for decl,p in zip(declarations,pairs,strict=True):
                record={'pair_id':decl['pair_id'],'family_id':decl['family_id'],'position':decl['position']}
                for name,case in [('stop',p.stop),('go',p.go)]:
                    remaining()
                    with _observe_raw_eos(core,strict=True,detailed=True) as recs:
                        tf=core.teacher_forced_likelihood(case.prompt,case.accepted[0],native_trace_diagnostics=True)
                    if tf.get('available') is not True:raise ValueError('Unavailable historical teacher trace')
                    n=tf['measured_physical_ticks'];used+=n
                    row=tf['termination'] if name=='stop' else tf['token_rank_trace'][decl['position']]
                    raw=row['raw_eos'];eventful=raw['available'];actual=recs[decl['position']]
                    if actual['position']!=decl['position'] or actual['prefix']!=decl['prefix'] or actual['eventful'] is not eventful:
                        raise ValueError('Historical native fork receipt disagrees with actual scored prefix')
                    record[name]=dict(eventful=eventful,margin=raw['eos_margin'] if eventful else None,physical_ticks=n,
                                      query_sha256=actual['query_sha256'],raw_logits_sha256=data_sha256(actual['raw_logits']),
                                      first_distribution_query_sha256=recs[0]['query_sha256'],delivery_stage=actual['delivery']['stage'])
                    if _identity(core)!=prepared:raise RuntimeError('Teacher localization did not restore exact settled anchor')
                s,g=record['stop'],record['go'];both=s['eventful'] and g['eventful']
                record.update(both_eventful=both,query_identical=s['query_sha256']==g['query_sha256'],raw_logits_identical=s['raw_logits_sha256']==g['raw_logits_sha256'],paired_margin_difference=s['margin']-g['margin'] if both else None,
                              both_signs_correct=s['margin']>0 and g['margin']<0 if both else None)
                historical.append(record)
            if protected_witness(core)!=witness:raise RuntimeError('Protected owner changed during fork diagnostics')
            if used>max_physical_ticks or time.monotonic()-start>=max_seconds:raise TimeoutError('No partial fork report')
        assert_anchor()
    finally:assert_anchor()
    observed=[r for r in historical if r['both_eventful']]
    return dict(status='NATIVE_PAIRED_FORK_DIAGNOSTIC_NOT_ACCEPTED',level=level,anchor_sha256=pinned,source_sha256=source,anchor_restored=True,
                declarations_sha256=data_sha256(declarations),settled=settled,paired_free=free_pairs,free=free,
                historical_teacher=dict(pairs=len(historical),both_eventful=len(observed),both_opposite_signs=sum(r['both_signs_correct'] is True for r in historical),
                    mean_paired_margin_difference=sum(r['paired_margin_difference'] for r in observed)/len(observed) if observed else None,rows=historical,
                    teacher_forced=True,free_readiness_recipe_shared=True,onset_adaptation_policy_matches_free=False),
                physical_ticks=used,seconds=time.monotonic()-start,G3_tested=False,release_permitted=False)
