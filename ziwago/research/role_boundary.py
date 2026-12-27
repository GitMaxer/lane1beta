"""Research-only role selection by an explicit input boundary scaffold.

The boundary alphabet is supplied, not inferred. No token is globally a
nuisance in the dynamic arm: the same identity can survive outside the
marked span. Unsupported layouts fall back to unmodified native input.
"""
from __future__ import annotations

import torch

from ziwago.organism.trainer_handoff import data_sha256
from .sensory_reliability import _ids,_vectors

MODES=('role_unit','role_marker','role_fixed','role_blacklist')
SCHEMA='ziwago.research.role_boundary.v1'


def _alphabet(marker_pairs):
    marker_pairs=tuple(marker_pairs)
    if not marker_pairs or any(not isinstance(p,tuple) or len(p)!=2 for p in marker_pairs):
        raise ValueError('explicit disjoint boundary token pairs required')
    flat=[t for pair in marker_pairs for t in pair]
    if any(type(t) is not int or t<0 for t in flat) or len(set(flat))!=len(flat):
        raise ValueError('explicit disjoint boundary token pairs required')
    return marker_pairs


def _span(ids,marker_pairs):
    """Exactly one well-formed, non-nested marked span; no guessed boundaries."""
    known={t for p in marker_pairs for t in p}
    hits=[(i,t) for i,t in enumerate(ids) if t in known]
    if len(hits)!=2:return None
    (start,left),(stop,right)=hits
    if (left,right) not in marker_pairs or stop<=start+1 or stop-start+1==len(ids):
        return None
    return start,stop


@torch.no_grad()
def fit_boundary_scaffold(core,prompts,marker_pairs):
    """Calibrate fixed-site and lexical nulls from marked training prompts.

    The dynamic boundary pairs are an explicit external scaffold, including
    any held-out alphabet allowed by the caller. No labels/answers are used.
    """
    alphabet=_alphabet(marker_pairs);prompts=tuple(prompts)
    if len(prompts)<2 or any(not isinstance(p,str) or not p.strip() for p in prompts):
        raise ValueError('explicit training sensory prompts required')
    rows=[];spans=set();nuisance=set();seen=set()
    with core.evaluation_context():
        for p in prompts:
            ids=_ids(core,p)
            if ids in seen:raise ValueError('duplicate boundary training prompt')
            seen.add(ids);span=_span(ids,alphabet)
            if span is None:raise ValueError('unmarked or ambiguous calibration prompt')
            start,stop=span;spans.add((len(ids),start,stop));nuisance.update(ids[start+1:stop]);rows.append(ids)
        if len(spans)!=1:raise ValueError('control calibration requires one fixed frame')
        calibration_ids=tuple(sorted({t for row in rows for t in row}|{t for p in alphabet for t in p}))
        coordinate=data_sha256(_vectors(core,calibration_ids))
    width,start,stop=next(iter(spans))
    profile=dict(schema=SCHEMA,marker_pairs=alphabet,width=width,fixed_span=(start,stop),
                 nuisance_ids=tuple(sorted(nuisance)),calibration_ids=calibration_ids,
                 coordinate_sha256=coordinate,fit_prompt_sha256=data_sha256(tuple(rows)),
                 fit_prompt_count=len(rows))
    return profile,data_sha256(profile)


def validate_boundary(profile,sha):
    if (not isinstance(profile,dict) or set(profile)!={'schema','marker_pairs','width','fixed_span','nuisance_ids',
            'calibration_ids','coordinate_sha256','fit_prompt_sha256','fit_prompt_count'}
            or profile.get('schema')!=SCHEMA or data_sha256(profile)!=sha
            or type(profile['width']) is not int or profile['width']<3
            or type(profile['fit_prompt_count']) is not int or profile['fit_prompt_count']<2):
        raise ValueError('invalid or unpinned boundary scaffold')
    _alphabet(profile['marker_pairs'])
    span=profile['fixed_span']
    if (not isinstance(span,tuple) or len(span)!=2 or any(type(i) is not int for i in span)
            or not 0<=span[0]<span[1]<profile['width'] or span[1]-span[0]<2
            or span[1]-span[0]+1>=profile['width']):raise ValueError('invalid fixed null span')
    for key in ('nuisance_ids','calibration_ids'):
        ids=profile[key]
        if (not isinstance(ids,tuple) or not ids or any(type(i) is not int or i<0 for i in ids)
                or tuple(sorted(set(ids)))!=ids):raise ValueError('invalid scaffold token inventory')
    if not set(profile['nuisance_ids'])<=set(profile['calibration_ids']):
        raise ValueError('unbound nuisance tokens')
    return profile


def boundary_view(core,prompt,mode):
    """Return original IDs, a reversible selected sensory sequence and receipt.

    Unknown/malformed marker spans do not silently erase input. The marker
    arm logs fallback explicitly. Fixed and lexical controls are intentionally
    destructive hypotheses, not candidate language mechanisms.
    """
    if mode not in MODES:raise ValueError('unknown boundary research mode')
    p=validate_boundary(getattr(core,'research_boundary_profile',None),getattr(core,'research_boundary_profile_sha256',None))
    if data_sha256(_vectors(core,p['calibration_ids']))!=p['coordinate_sha256']:
        raise ValueError('boundary sensory coordinate binding changed')
    ids=_ids(core,prompt);indices=list(range(len(ids)));fallback=None
    if mode=='role_marker':
        span=_span(ids,p['marker_pairs'])
        if span is None:fallback='unsupported_or_ambiguous_marker'
        else:indices=[i for i in indices if not span[0]<=i<=span[1]]
    elif mode=='role_fixed':
        if len(ids)!=p['width']:fallback='fixed_frame_length_mismatch'
        else:
            start,stop=p['fixed_span'];indices=[i for i in indices if not start<=i<=stop]
    elif mode=='role_blacklist':
        excluded=set(p['nuisance_ids'])|{t for pair in p['marker_pairs'] for t in pair}
        indices=[i for i in indices if ids[i] not in excluded]
        if not indices:
            fallback='blacklist_removed_all';indices=list(range(len(ids)))
    selected=[ids[i] for i in indices];text=core.decode_tokens(selected).strip()
    try:reversible=tuple(core.encode_text(text))==tuple(selected)
    except (ValueError,TypeError,KeyError):reversible=False
    if not reversible:
        if mode=='role_unit':raise ValueError('unit sensory view is not reversible')
        fallback='nonreversible_selected_view';indices=list(range(len(ids)));selected=list(ids);text=prompt
    return ids,selected,text,dict(mode=mode,profile_sha256=core.research_boundary_profile_sha256,
        kept_positions=indices,suppressed_positions=[i for i in range(len(ids)) if i not in indices],
        fallback_reason=fallback,decoder_logit_path=False)
