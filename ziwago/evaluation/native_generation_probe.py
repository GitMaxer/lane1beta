"""Independent native free-generation diagnostic, not an acceptance/release API.

Only exact short-answer cases with explicit complete alternatives are scored.
Open-ended prose, code and instruction-following need separate evaluators.
Never inject reference tokens, roles, EOS masks or repair decoded answers.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from contextlib import contextmanager, nullcontext
from functools import wraps
import math
import time

import torch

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
    """Legacy unbound result scorer; the native runner binds actual receipts first."""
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
            'raw_decisions':rows,'native_surface_verified':False}


def _native_clock(core):
    tick = core.chemistry.tick
    if type(tick) is not int or tick < 0:
        raise ValueError('Native physical clock must be an exact nonnegative integer')
    return tick


def _same_receipt(a, b):
    # The typed digest distinguishes bool/int, float/int, signed zero, etc.,
    # unlike plain Python ==. No logits or model weights are retained here.
    return data_sha256(a) == data_sha256(b)


@contextmanager
def _observe_raw_eos(core, *, strict=False, detailed=False, frame_hashes=False):
    """Observe actual distributions; strict receipts are outside the live tree.

    The native ledger is still annotated as before. Strict mode independently
    binds its copied rows to the actual arguments, physical frame IDs, native
    mesh event flag, vocabulary order and raw EOS computation.
    """
    if detailed and not strict:raise ValueError('Detailed delivery requires strict observation')
    name='_language_token_distribution'
    original=getattr(core,name)
    had=name in vars(core);prior=vars(core).get(name)
    receipts=[]
    registered = list(core.spiking_language_loop.token_ids) if strict else None
    eos_id = core.eos_token_id if strict else None
    if strict and (len(registered)<2 or any(type(t) is not int for t in registered)
                   or len(set(registered))!=len(registered)
                   or type(eos_id) is not int or eos_id not in registered):
        raise ValueError('Invalid native registered vocabulary')
    vocabulary_sha = data_sha256(registered) if strict else None
    @wraps(original)
    def observed(*args,**kwargs):
        if strict:
            prefix = args[1] if len(args)>1 else kwargs.get('prefix')
            position = args[2] if len(args)>2 else kwargs.get('pos')
            if (not isinstance(prefix,list) or any(type(t) is not int for t in prefix)
                    or type(position) is not int or position<0):
                raise ValueError('Invalid actual native decoder position/prefix')
            prefix = list(prefix)
            before = _native_clock(core)
            if detailed:query_sha=data_sha256(args[0] if args else kwargs['q_vec'])
        tokens,logits,out,l5=original(*args,**kwargs)
        trace=core.last_token_evidence_trace
        if not trace:raise RuntimeError('No native distribution ledger')
        row=trace[-1]
        if strict:
            after = _native_clock(core)
            native_event = core.spiking_language_loop.last_spike_nonzero
            if type(native_event) is not bool:
                raise ValueError('Missing actual native mesh event flag')
            status = 'decoder_event_available' if native_event else 'no_mesh_event'
            # Invalid/nonfinite native scores are failures, not evidence that
            # the organism had no mesh event. A legitimate eventless call
            # still exposes the full registered decoder and finite logits.
            if (row.get('decision_status')!=status
                    or row.get('mesh_event_available') is not native_event
                    or not isinstance(tokens,list) or any(type(t) is not int for t in tokens)
                    or tokens!=registered or list(core.spiking_language_loop.token_ids)!=registered
                    or type(core.eos_token_id) is not int or core.eos_token_id!=eos_id
                    or not isinstance(logits,torch.Tensor) or logits.shape!=(len(registered),)
                    or not logits.is_floating_point()
                    or (not native_event and not bool(torch.isfinite(logits).all()))):
                raise ValueError('Native distribution failure or mesh/vocabulary mismatch')
            frames = getattr(out,'zone_event_frames',None)
            if (not isinstance(frames,(list,tuple)) or not frames or after<=before
                    or len(frames)!=after-before):
                raise ValueError('Missing native physical distribution frames')
            frame_ticks=[getattr(f,'tick_id',None) for f in frames]
            if (any(type(t) is not int for t in frame_ticks)
                    or frame_ticks!=list(range(before+1,after+1))):
                raise ValueError('Noncontiguous native distribution physical clocks')
            raw = native_eos_row(tokens,logits,eos_id,eventful=native_event)
            winner = (raw['winner_token_id'] if native_event
                      else int(tokens[int(logits.argmax())]))
            if (not _same_receipt(row.get('position'),position)
                    or not _same_receipt(row.get('prefix'),prefix)
                    or not _same_receipt(row.get('argmax_token_id'),winner)):
                raise ValueError('Native distribution ledger disagrees with observed call')
            receipt=dict(position=position,prefix=prefix,tick_before=before,tick_after=after,
                         frame_ticks=frame_ticks,eventful=native_event,status=status,
                         vocabulary=len(registered),vocabulary_sha256=vocabulary_sha,
                         argmax=winner,raw_eos=dict(raw))
            if detailed:
                from ziwago.research.cam_delivery import capture_distribution_delivery
                receipt['delivery'] = capture_distribution_delivery(core, frames, out, native_event)
                # Target-blind, detached CPU copy outside the runtime tree.
                receipt['raw_logits'] = logits.detach().cpu().clone()
                receipt['decoder_tokens'] = list(tokens)
                receipt['query_sha256'] = query_sha
                if frame_hashes:receipt['frame_sha256']=[data_sha256([f.spikes_by_zone,f.mesh_winner_zones,f.mesh_final_source,f.mesh_activity]) for f in frames]
            receipts.append(receipt)
            row['raw_eos']=raw
        else:
            row['raw_eos']=native_eos_row(tokens,logits,core.eos_token_id,eventful=row['mesh_event_available'])
        return tokens,logits,out,l5
    setattr(core,name,observed)
    try:yield receipts
    finally:
        if had:setattr(core,name,prior)
        else:delattr(core,name)


def _validate_observed_rollout(core, case, result, receipts, *, start_tick, end_tick,
                               max_tokens, release_adaptation=False, recovery_windows=0, detailed=False, post_token=None):
    """Verify returned trajectory against independently observed raw calls.

    Standalone score_raw_generation remains a legacy unbound report scorer;
    production diagnostic entry points must pass here before awarding credit.
    """
    if not isinstance(result,dict):
        raise ValueError('Missing returned native generation mapping')
    trace=result.get('token_evidence_trace')
    limit=min(max_tokens,core.dendritic_plateau_readout.max_pos)
    if (not isinstance(trace,list) or not receipts or len(trace)!=len(receipts)
            or len(receipts)>limit or result.get('stimulus')!=case.prompt
            or data_sha256(list(core.spiking_language_loop.token_ids))!=receipts[0]['vocabulary_sha256']
            or not _same_receipt(core.eos_token_id,receipts[0]['raw_eos']['eos_token_id'])
            or not _same_receipt(result.get('episode_chain_segments_generated'),1)
            or not _same_receipt(result.get('episode_chain_sentences_generated'),1)
            or result.get('legacy_ngram_request',{}).get('requested') is not False
            or result.get('mesh_recovery',{}).get('enabled') is not bool(recovery_windows)
            or not _same_receipt(result.get('mesh_recovery',{}).get('extra_windows_per_silent_token_cap'),recovery_windows if post_token is None else max(recovery_windows,post_token.post_cap))
            or result.get('cortical_fast_adaptation_release',{}).get('applied') is not release_adaptation):
        raise ValueError('Returned rollout does not match the observed single-path policy')
    if detailed:
        from ziwago.research.cam_delivery import validate_rollout_recovery
        validate_rollout_recovery(result, receipts, recovery_windows, post_token=post_token)
    elif (recovery_windows or result.get('mesh_recovery',{}).get('executed') is not False
          or any(not _same_receipt(result.get('mesh_recovery',{}).get(k),0)
                 for k in ('extra_windows_used','extra_ticks_used'))):
        raise ValueError('Recovery requires detailed physical verification')
    selected=[];surface=[];previous_tick=start_tick;distribution_ticks=0
    terminal=None
    for i,(row,rec) in enumerate(zip(trace,receipts)):
        if not isinstance(row,dict) or terminal is not None:
            raise ValueError('Duplicate or post-terminal native distribution')
        if rec['tick_before']<previous_tick or rec['tick_after']>end_tick:
            raise ValueError('Returned distribution clock lies outside actual rollout')
        previous_tick=rec['tick_after']
        distribution_ticks+=rec['tick_after']-rec['tick_before']
        ledger_frames=row.get('mesh_event_frames')
        if not isinstance(ledger_frames,list) or any(not isinstance(f,dict) for f in ledger_frames):
            raise ValueError('Missing returned physical frame ledger')
        expected={
            'position':i,'prefix':selected,'mesh_event_available':rec['eventful'],
            'decision_status':rec['status'],'candidate_count':rec['vocabulary'],
            'learned_vocabulary_count':rec['vocabulary'],'argmax_token_id':rec['argmax'],
            'raw_eos':rec['raw_eos'],
        }
        if (rec['position']!=i or not _same_receipt(rec['prefix'],selected)
                or not _same_receipt({key:row.get(key) for key in expected},expected)
                or not _same_receipt([f.get('tick_id') for f in ledger_frames],rec['frame_ticks'])):
            raise ValueError('Returned native ledger disagrees with independent observation')
        if rec['eventful']:
            token=rec['argmax']
            new_surface=[] if token==core.eos_token_id else [token]
            expected_decision=dict(status='selected_by_search',selected_token_id=token,
                                   branch_token_ids=selected+[token],surface_token_ids=new_surface,
                                   committed=True)
            selected.append(token);surface.extend(new_surface)
            if token==core.eos_token_id:terminal='learned_eos'
        else:
            expected_decision=dict(status='no_mesh_event',selected_token_id=None,
                                   branch_token_ids=list(selected),surface_token_ids=[],committed=False)
            terminal='no_mesh_event'
        if not _same_receipt(row.get('decision'),expected_decision):
            raise ValueError('Returned selected decision or surface branch disagrees with raw argmax')
    if terminal is None:
        if len(receipts)!=limit:
            raise ValueError('Rollout ended before the actual bounded token budget')
        terminal='token_budget'
    if (not _same_receipt(result.get('selected_decoder_decision_token_ids'),selected)
            or not _same_receipt(result.get('selected_surface_token_ids'),surface)
            or not _same_receipt(result.get('generated_tokens_count'),len(surface))
            or result.get('generation_finish_reason')!=terminal
            or not _same_receipt(result.get('segment_finish_reasons'),[terminal])
            or result.get('stopped_by_learned_eos') is not (terminal=='learned_eos')
            or result.get('eos_selected') is not (terminal=='learned_eos')):
        raise ValueError('Returned surface, decision list or terminal reason disagrees with observation')
    # Production Flat decodes the complete raw-token sequence before stripping,
    # including UTF-8 bytes split across multiple tokens. Never score supplied
    # surface text until this exact native decoding agrees byte for byte.
    decoded=core.decode_tokens(surface).strip()
    if not isinstance(decoded,str) or result.get('pure_weight_generated_response')!=decoded:
        raise ValueError('Returned response text differs from native decoded surface token IDs')
    elapsed=end_tick-start_tick
    if distribution_ticks>elapsed:
        raise ValueError('Distribution physical tick accounting exceeds actual rollout')
    return dict(observed_receipt_sha256=data_sha256(receipts),
                observed_vocab_order_sha256=receipts[0]['vocabulary_sha256'],
                observed_distribution_ticks=distribution_ticks,
                observed_prefill_ticks=receipts[0]['tick_before']-start_tick,
                observed_post_distribution_ticks=end_tick-receipts[-1]['tick_after'],
                observed_between_distribution_ticks=elapsed-distribution_ticks-
                    (receipts[0]['tick_before']-start_tick)-(end_tick-receipts[-1]['tick_after']),
                native_surface_verified=True)

def run_native_generation_probe(core,cases,*,max_tokens=32,max_physical_ticks=100000,max_seconds=300.,
                                release_adaptation=False,recovery_windows=0,detailed_delivery=False,query_preparation_mode='native'):
    """Measure production path with fresh rollback for each case. No targets enter it."""
    cases=_validate_cases(cases)
    if query_preparation_mode not in ('native','consistent','angle_control') or (query_preparation_mode!='native' and not detailed_delivery):
        raise ValueError('Explicit ordered query probe requires detailed native evidence')
    if (type(release_adaptation) is not bool or type(detailed_delivery) is not bool
        or type(recovery_windows) is not int or not 0<=recovery_windows<=16
        or (recovery_windows and not detailed_delivery)):
        raise ValueError('Invalid explicit native policy; recovery requires detailed delivery')
    if detailed_delivery and not getattr(core.life.cfg,'language_full_window',False):
        raise ValueError('Detailed delivery requires full native physical windows')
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
        tick=_native_clock(core)
        if detailed_delivery:
            from ziwago.research.cam_stepwise import _identity
            exact_before=_identity(core)
            from ziwago.research.cam_delivery import observe_fast_release, validate_fast_release
            release_observer=observe_fast_release(core)
        else:
            release_observer=nullcontext([])
        with core.evaluation_context(strict_content=True) if detailed_delivery else core.evaluation_context():
            with release_observer as observed_release, _observe_raw_eos(core,strict=True,detailed=detailed_delivery) as receipts:
                generated=core.pure_neural_generate_response(case.prompt,max_tokens=max_tokens,use_ngrams=False,
                    beam_width=1,branch_factor=1,mesh_recovery_extra_windows=recovery_windows,release_adaptation=release_adaptation,
                    **({'query_preparation_mode':query_preparation_mode} if query_preparation_mode!='native' else {}))
            if query_preparation_mode!='native' and generated.get('query_preparation_mode')!=query_preparation_mode:
                raise ValueError('Returned generation query mode differs from declared ordered probe')
            end_tick=_native_clock(core)
            advanced=end_tick-tick
            verified=_validate_observed_rollout(core,case,generated,receipts,start_tick=tick,
                                               end_tick=end_tick,max_tokens=max_tokens,release_adaptation=release_adaptation,
                                               recovery_windows=recovery_windows,detailed=detailed_delivery)
            row=score_raw_generation(case,generated,eos_token_id=core.eos_token_id,
                                     physical_ticks=advanced,max_tokens=max_tokens,expected_vocab_count=len(core.spiking_language_loop.token_ids))
            row.update(verified)
            if query_preparation_mode!='native':row['query_preparation_mode']=query_preparation_mode
            for record,rec in zip(row['raw_decisions'],receipts):
                record['physical_observation']={key:rec[key] for key in
                    ('tick_before','tick_after','frame_ticks')}
                if detailed_delivery:
                    record['delivery']=rec['delivery']
                    record['query_sha256']=rec['query_sha256']
                    record['raw_logits_sha256']=data_sha256(rec['raw_logits'])
            if detailed_delivery:
                from ziwago.research.cam_delivery import score_reference_on_free_prefix
                validate_fast_release(generated,observed_release,release_adaptation)
                row['canonical_reference']=score_reference_on_free_prefix(core,case.accepted[0],receipts)
                from ziwago.research.cam_eos_opportunities import score_eos_opportunities
                row['eos_opportunities']=score_eos_opportunities(core,case.accepted,receipts,row)
                row['observed_fast_release']=observed_release
                row['adaptation_release']=dict(generated['cortical_fast_adaptation_release'])
                row['recovery']=dict(generated['mesh_recovery'])
        if _native_clock(core)!=tick:raise RuntimeError('Native generation clock rollback failed')
        if detailed_delivery and _identity(core)!=exact_before:raise RuntimeError('Native generation exact runtime rollback failed')
        used+=advanced
        if used>max_physical_ticks or time.monotonic()-start>=max_seconds:
            raise TimeoutError('No partial native generation report')
        outputs.append(row)
    n=len(outputs)
    return {'status':'NATIVE_GENERATION_DIAGNOSTIC_NOT_ACCEPTED','case_count':n,
            'cases_sha256':data_sha256([asdict(c) for c in cases]),'rows':outputs,
            'physical_ticks':used,'seconds':time.monotonic()-start,
            **{name:sum(int(r[name]) for r in outputs) for name in ('empty','immediate_eos','learned_eos','content_exact','completed_correct')},
            'native_rollout_policy':('raw_argmax_one_beam_no_recovery_no_release' if not release_adaptation and not recovery_windows
                                     else 'raw_argmax_one_beam_explicit_onset_and_dwell'),
            **({'explicit_policy':{'release_adaptation':release_adaptation,'recovery_windows':recovery_windows},
                'detailed_delivery':True} if detailed_delivery else {}),
            'observed_rollout_receipts_verified':True,
            **({'query_preparation_mode':query_preparation_mode} if query_preparation_mode!='native' else {}),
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
