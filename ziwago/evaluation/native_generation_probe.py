"""Independent native free-generation diagnostic, not an acceptance/release API.

Only exact short-answer cases with explicit complete alternatives are scored.
Open-ended prose, code and instruction-following need separate evaluators.
Never inject reference tokens, roles, EOS masks or repair decoded answers.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from contextlib import contextmanager
from functools import wraps
import math
import time

from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cognition.language.eos_objective import native_eos_row
from ziwago.organism.native_slot_bundle import run_native_ablation


@dataclass(frozen=True)
class GenerationCase:
    case_id: str
    family_id: str
    prompt: str
    accepted: tuple[str, ...]


def _validate_cases(cases):
    cases=tuple(cases)
    if (not cases or any(type(c) is not GenerationCase
        or any(not isinstance(v,str) or not v.strip() for v in (c.case_id,c.family_id,c.prompt))
        or not isinstance(c.accepted,tuple) or not c.accepted
        or any(not isinstance(v,str) or not v.strip() for v in c.accepted) for c in cases)
        or len({c.case_id for c in cases})!=len(cases)):
        raise ValueError('Explicit nonempty short-answer case inventory required')
    return cases


def score_raw_generation(case,result,*,eos_token_id,physical_ticks,max_tokens,expected_vocab_count=None):
    """Check observable raw decisions and score separately from completion."""
    if type(physical_ticks) is not int or physical_ticks<1:
        raise ValueError('Positive physical clock advance required')
    if (result.get('generation_route')!='beam_decoder'
        or result.get('main_beam_entered') is not True
        or result.get('online_dopamine_imprinted_tokens')!=0
        or result.get('anti_repeat_heuristics_enabled') is not False
        or result.get('legacy_ngram_request',{}).get('active') is not False):
        raise ValueError('Unexpected native generation route or learning')
    out=result.get('pure_weight_generated_response')
    surface=result.get('selected_surface_token_ids'); decisions=result.get('selected_decoder_decision_token_ids')
    trace=result.get('token_evidence_trace')
    finish=result.get('generation_finish_reason')
    if (not isinstance(out,str) or not isinstance(surface,list) or not isinstance(decisions,list)
        or any(type(x) is not int for x in surface+decisions)
        or not isinstance(trace,list) or not trace or len(trace)>max_tokens
        or not isinstance(finish,str)
        or len(surface)!=result.get('generated_tokens_count')):
        raise ValueError('Missing raw native generation ledger')
    committed=[];eventless=0;rows=[]
    for row in trace:
        d=row.get('decision',{})
        has_event=row.get('mesh_event_available')
        if type(has_event) is not bool:raise ValueError('Missing mesh evidence')
        eventless+=int(not has_event)
        raw=row.get('raw_eos')
        if not isinstance(raw,dict) or raw.get('available') is not has_event:
            raise ValueError('Missing actual raw EOS evidence')
        if has_event and (row.get('candidate_count')!=row.get('learned_vocabulary_count')
                          or (expected_vocab_count is not None and row.get('candidate_count')!=expected_vocab_count)
                          or raw.get('winner_token_id')!=row.get('argmax_token_id')):
            raise ValueError('Native full-registered-vocabulary ledger mismatch')
        if d.get('committed'):
            token=d.get('selected_token_id')
            if not has_event or type(token) is not int:raise ValueError('Committed decision without physical event')
            if token!=row.get('argmax_token_id'):
                raise ValueError('Single-path raw argmax differs from committed token')
            committed.append(token)
        rows.append({'position':row.get('position'),'eventful':has_event,
                     'argmax':row.get('argmax_token_id'),'selected':d.get('selected_token_id'),
                     'status':d.get('status'),'vocabulary':row.get('candidate_count'),'raw_eos':raw})
    if committed!=decisions or surface!=[t for t in decisions if t!=eos_token_id]:
        raise ValueError('Native surface differs from raw decoder decisions')
    eos=finish=='learned_eos'
    if eos != bool(decisions and decisions[-1]==eos_token_id):
        raise ValueError('EOS completion contradicts raw decision')
    if eos_token_id in decisions[:-1]:
        raise ValueError('Unexpected continuation after EOS')
    correct=bool(out.strip()) and out.strip() in {s.strip() for s in case.accepted}
    bigrams=list(zip(surface,surface[1:]))
    return {'case_id':case.case_id,'family_id':case.family_id,'observed_output':out,
            'surface_ids':surface,'decision_ids':decisions,'finish_reason':finish,
            'eventless_decisions':eventless,'decision_count':len(trace),'physical_ticks':physical_ticks,
            'empty':not bool(out.strip()),'immediate_eos':eos and len(decisions)==1,
            'learned_eos':eos,'content_exact':correct,'completed_correct':correct and eos and not eventless,
            'distinct_2':len(set(bigrams))/len(bigrams) if bigrams else None,
            'raw_decisions':rows}


@contextmanager
def _observe_raw_eos(core):
    """Observe exactly one distribution, then attach scalar evidence to its ledger."""
    name='_language_token_distribution'
    original=getattr(core,name)
    had=name in vars(core);prior=vars(core).get(name)
    @wraps(original)
    def observed(*args,**kwargs):
        tokens,logits,out,l5=original(*args,**kwargs)
        trace=core.last_token_evidence_trace
        if not trace:raise RuntimeError('No native distribution ledger')
        row=trace[-1]
        row['raw_eos']=native_eos_row(tokens,logits,core.eos_token_id,eventful=row['mesh_event_available'])
        return tokens,logits,out,l5
    setattr(core,name,observed)
    try:yield
    finally:
        if had:setattr(core,name,prior)
        else:delattr(core,name)


def run_native_generation_probe(core,cases,*,max_tokens=32,max_physical_ticks=100000,max_seconds=300.):
    """Measure production path with fresh rollback for each case. No targets enter it."""
    cases=_validate_cases(cases)
    if (type(max_tokens) is not int or not 1<=max_tokens<=128
        or type(max_physical_ticks) is not int or max_physical_ticks<1
        or type(max_seconds) not in (int,float) or not math.isfinite(max_seconds) or max_seconds<=0):
        raise ValueError('Invalid native rollout budget')
    start=time.monotonic(); used=0; outputs=[]
    # This harness deliberately restricts to single-segment, unmodified native
    # decoding; prompts triggering legacy automatic episode chaining are
    # excluded before any evaluation, not filtered after observing outputs.
    if any(any(m in c.prompt.lower() for m in ('in detail','elaborate','full paragraph','two sentences')) for c in cases):
        raise ValueError('Multi-segment instruction requires a separate evaluator')
    for case in cases:
        if time.monotonic()-start>=max_seconds:raise TimeoutError('No partial native generation report')
        tick=int(core.chemistry.tick)
        with core.evaluation_context():
            with _observe_raw_eos(core):
                generated=core.pure_neural_generate_response(case.prompt,max_tokens=max_tokens,use_ngrams=False,
                    beam_width=1,branch_factor=1,mesh_recovery_extra_windows=0,release_adaptation=False)
            advanced=int(core.chemistry.tick)-tick
            row=score_raw_generation(case,generated,eos_token_id=core.eos_token_id,
                                     physical_ticks=advanced,max_tokens=max_tokens,expected_vocab_count=len(core.spiking_language_loop.token_ids))
        if int(core.chemistry.tick)!=tick:raise RuntimeError('Native generation clock rollback failed')
        used+=advanced
        if used>max_physical_ticks or time.monotonic()-start>=max_seconds:
            raise TimeoutError('No partial native generation report')
        outputs.append(row)
    n=len(outputs)
    return {'status':'NATIVE_GENERATION_DIAGNOSTIC_NOT_ACCEPTED','case_count':n,
            'cases_sha256':data_sha256([asdict(c) for c in cases]),'rows':outputs,
            'physical_ticks':used,'seconds':time.monotonic()-start,
            **{name:sum(int(r[name]) for r in outputs) for name in ('empty','immediate_eos','learned_eos','content_exact','completed_correct')},
            'native_rollout_policy':'raw_argmax_one_beam_no_recovery_no_release',
            'registered_vocab_count':len(core.spiking_language_loop.token_ids),
            'assimilation_claimed':False,'release_permitted':False}


def run_generation_ablation(core,export,candidate,cases,*,expected_cases_sha256,
                           disposable=False,max_tokens=32,max_seconds=600.,max_physical_ticks=100000):
    """Pin fixed cases and all four arms; exact stage & rollback from native bundle."""
    cases=_validate_cases(cases)
    if data_sha256([asdict(c) for c in cases])!=expected_cases_sha256:
        raise ValueError('Generation case identity changed')
    if (type(max_seconds) not in (int,float) or not math.isfinite(max_seconds) or max_seconds<=0
        or type(max_physical_ticks) is not int or max_physical_ticks<1):raise ValueError('Invalid ablation budget')
    start=time.monotonic(); ticks=0
    def probe(c):
        nonlocal ticks
        r=run_native_generation_probe(c,cases,max_tokens=max_tokens,max_seconds=max_seconds-(time.monotonic()-start),
                                      max_physical_ticks=max_physical_ticks-ticks)
        ticks+=r['physical_ticks']
        return r
    report=run_native_ablation(core,export,candidate,probe,disposable=disposable)
    report.update(cases_sha256=expected_cases_sha256,bundle_sha256=candidate['bundle_sha256'],
                  total_physical_ticks=ticks,total_seconds=time.monotonic()-start,release_permitted=False)
    return report
