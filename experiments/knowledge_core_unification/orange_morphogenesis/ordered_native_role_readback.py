"""M459 actual two-segment readback diagnostic; not one joint free utterance.

A source-authorized ordered clause queue advances only after actual nonempty
native completion. A fixed *global* decision budget includes local EOS.
Neither accepted target nor desired token count enters the physical call.
Compare uninterrupted owner history with deliberately isolated replay.
No output repair, no EOS override and no native runtime modification.
"""
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
from ziwago.evaluation.native_generation_probe import (
    GenerationCase,_observe_raw_eos,_validate_observed_rollout,score_raw_generation,
)

def _one(core,prompt,remaining):
    before=int(core.chemistry.tick)
    case=GenerationCase('role-audit','role-audit',prompt,('not-scored-during-routing',))
    with _observe_raw_eos(core,strict=True,recovery_cap=0) as receipts:
        generated=core.pure_neural_generate_response(prompt,max_tokens=remaining,use_ngrams=False,
              beam_width=1,branch_factor=1,mesh_recovery_extra_windows=0,release_adaptation=False)
    after=int(core.chemistry.tick)
    verify=_validate_observed_rollout(core,case,generated,receipts,start_tick=before,
        end_tick=after,max_tokens=remaining,recovery_cap=0,release_adaptation=False)
    row=score_raw_generation(case,generated,eos_token_id=core.eos_token_id,physical_ticks=after-before,
        max_tokens=remaining,expected_vocab_count=len(core.spiking_language_loop.token_ids))
    row.update(verify)
    # This function never reads expected content. Remove placeholder scorer
    # flags; the caller evaluates independently after the physical observation.
    row.pop('content_exact');row.pop('completed_correct')
    row['start_tick']=before;row['end_tick']=after
    return row

def may_advance(row,remaining):
    return type(remaining)is int and remaining>0 and row['native_surface_verified'] is True and row['learned_eos'] is True and row['empty'] is False and row['eventless_decisions']==0

def readback(core,prompts,*,max_decisions=4,continuous=True):
    prompts=tuple(prompts)
    if len(prompts)!=2 or prompts[0]==prompts[1] or any(type(p)is not str or not p.strip()for p in prompts):raise ValueError('two independent authorized clause prompts required')
    if type(max_decisions)is not int or not 1<=max_decisions<=16 or type(continuous)is not bool:raise ValueError('bounded global decision budget')
    anchor=capture_native_checkpoint(core);remaining=max_decisions;rows=[]
    if continuous:
        # Capture uses the genuine quiescent native handoff API only outside
        # evaluation. Inside the trajectory observe the actual continuous
        # clock and independently verified decision frames.
        with core.evaluation_context():
            for prompt in prompts:
                out=_one(core,prompt,remaining)
                rows.append(out);remaining-=out['decision_count']
                if not may_advance(out,remaining):break
            if len(rows)==2:assert rows[0]['end_tick']==rows[1]['start_tick']
    else:
        for prompt in prompts:
            # Separate native evaluation contexts intentionally restore
            # the frozen owner after each control segment. No nested
            # handoff, no stale production receipt, and no extra tokens.
            with core.evaluation_context():
                out=_one(core,prompt,remaining)
            assert capture_native_checkpoint(core)==anchor
            rows.append(out);remaining-=out['decision_count']
            if not may_advance(out,remaining):break
    assert capture_native_checkpoint(core)==anchor
    return dict(continuous=continuous,rows=rows,decision_budget=max_decisions,used_decisions=max_decisions-remaining,
                physical_ticks=sum(r['physical_ticks']for r in rows),rollback_exact=True,all_parts_completed=len(rows)==2 and all(r['learned_eos'] and not r['empty'] and r['eventless_decisions']==0 for r in rows))
