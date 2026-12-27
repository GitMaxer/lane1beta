"""Alternative-aware raw EOS opportunity ledger, based on free native calls.

Every actually reached prefix is classified using declared reference strings
only *after* rollout. Silence and divergent prefixes are not observed EOS
scores. No reference enters the native decoder or controls stopping.
"""
from __future__ import annotations

import math


def _legality(prefix, alternatives):
    compatible=[a for a in alternatives if len(a)>=len(prefix) and a[:len(prefix)]==prefix]
    stop=any(len(a)==len(prefix) for a in compatible)
    go=any(len(a)>len(prefix) for a in compatible)
    return 'ambiguous' if stop and go else 'stop' if stop else 'continue' if go else 'diverged'


def score_eos_opportunities(core,accepted,receipts,generation_row):
    """Use actual free prefix, not reference-forced or canonical-only prefix."""
    alternatives=tuple(dict.fromkeys(tuple(core.encode_text(x.strip())) for x in accepted))
    eos=core.eos_token_id
    if not alternatives or any(not a or eos in a for a in alternatives):
        return {'available':False,'reason':'invalid reference tokens for legal-prefix EOS classification'}
    rows=[]
    for r in receipts:
        prefix=tuple(r['prefix']);cls=_legality(prefix,alternatives);raw=r['raw_eos']
        observed=bool(r['eventful'] and raw['available'] and cls in ('stop','continue'))
        if observed:
            margin=raw['eos_margin'];winner=raw['winner_token_id']
            if type(margin) not in (int,float) or not math.isfinite(margin) or type(winner) is not int:
                raise ValueError('Malformed actual native EOS evidence')
        else:margin=None;winner=None
        rows.append(dict(position=r['position'],prefix=list(prefix),legal_class=cls,eventful=r['eventful'],
                         score_available=observed,eos_margin=margin,eos_rank=raw['eos_rank'] if observed else None,
                         eos_selected=winner==eos if observed else None))
    surface=tuple(generation_row['surface_ids']); finish=generation_row['finish_reason']
    cls=_legality(surface,alternatives)
    if finish=='learned_eos':
        outcome=('completed_correct' if generation_row['completed_correct'] else
                 'premature_eos' if cls=='continue' or not surface else 'diverged_eos' if cls=='diverged' else 'eos_text_mismatch')
    elif finish=='no_mesh_event':
        outcome=('silent_onset' if not surface else 'correct_content_eventless_stop' if generation_row['content_exact']
                 else 'eventless_after_content')
    elif finish=='token_budget':
        outcome=('correct_content_budget_cutoff' if generation_row['content_exact'] else
                 'incomplete_legal_prefix_budget' if cls=='continue' else 'diverged_budget')
    else:raise ValueError('Unexpected strict native free finish')
    summary={}
    for name in ('stop','continue','ambiguous','diverged'):
        reached=[r for r in rows if r['legal_class']==name]
        observed=[r for r in reached if r['score_available']]
        summary[name]=dict(reached=len(reached),eventful=sum(r['eventful'] for r in reached),scored=len(observed),
                           unscored=len(reached)-len(observed),eos_wins=sum(r['eos_selected'] for r in observed),
                           mean_eos_margin=sum(r['eos_margin'] for r in observed)/len(observed) if observed else None)
    return dict(available=True,accepted_token_ids=[list(a) for a in alternatives],rows=rows,summary=summary,
                unconditional_outcome=outcome,teacher_forced=False)


def summarize_eos_opportunities(rows):
    """Unconditional per-case outcomes and opportunity-weighted conditional margins."""
    reports=[r['eos_opportunities'] for r in rows]
    valid=[r for r in reports if r['available']]
    outcomes={}
    for r in valid:outcomes[r['unconditional_outcome']]=outcomes.get(r['unconditional_outcome'],0)+1
    summary={}
    for name in ('stop','continue','ambiguous','diverged'):
        reached=[row for r in valid for row in r['rows'] if row['legal_class']==name]
        observed=[r for r in reached if r['score_available']]
        summary[name]=dict(reached=len(reached),eventful=sum(r['eventful'] for r in reached),scored=len(observed),
                           unscored=len(reached)-len(observed),eos_wins=sum(r['eos_selected'] for r in observed),
                           mean_eos_margin=sum(r['eos_margin'] for r in observed)/len(observed) if observed else None)
    return dict(case_count=len(reports),valid_cases=len(valid),unavailable_cases=len(reports)-len(valid),
                unconditional_outcomes=outcomes,opportunities=summary)
