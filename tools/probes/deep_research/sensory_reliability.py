"""Opt-in prompt-only fixed-site reliability from paired sensory observations.

No operation/role labels, answer IDs or response vectors enter calibration.
The caller supplies aligned same-intent *input* pairs; this is not a semantic
equivalence detector. Never deploy this fixed-length profile automatically.
"""
from __future__ import annotations

import math
import torch

from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cognition.language.query_preparation import _ordered_bind

MODES=('sensory_unit','sensory_reliability')
SCHEMA='ziwago.research.sensory_reliability.v1'


def _ids(core,prompt):
    ids=tuple(core.encode_text(prompt))
    if not ids or any(type(i) is not int or i<0 for i in ids):
        raise ValueError('invalid sensory token sequence')
    return ids


def _vectors(core,ids):
    vectors=torch.stack([core.get_vec64(i).detach().cpu().double() for i in ids])
    if vectors.shape!=(len(ids),64) or not torch.isfinite(vectors).all() or bool((vectors.norm(dim=1)<=1e-12).any()):
        raise ValueError('invalid sensory vector')
    return torch.nn.functional.normalize(vectors,dim=1)


@torch.no_grad()
def fit_site_reliability(core,prompt_pairs,*,threshold=.5):
    """Fit between-intent / total site variance; hard gate at fixed threshold.

    Population identity T = between(pair centers) + within(pair members).
    A site varying only within equivalent pairs is a nuisance on this panel.
    A site with no observed variance is retained (no evidence to suppress).
    """
    if type(threshold) not in (int,float) or not math.isfinite(threshold) or not 0<threshold<1:
        raise ValueError('invalid reliability threshold')
    pairs=tuple(prompt_pairs)
    if not 2<=len(pairs)<=1024 or any(not isinstance(p,tuple) or len(p)!=2 or
                           any(not isinstance(s,str) or not s.strip() for s in p) for p in pairs):
        raise ValueError('explicit paired sensory prompts required')
    rows=[];receipts=[];seen=set();width=None
    with core.evaluation_context():
        for a,b in pairs:
            ia,ib=_ids(core,a),_ids(core,b)
            if ia==ib or not 1<=len(ia)<=128 or len(ia)!=len(ib) or (width is not None and len(ia)!=width) or {ia,ib}&seen:
                raise ValueError('unaligned, identical or reused input observations')
            width=len(ia);seen.update((ia,ib));receipts.append((ia,ib))
            rows.append(torch.stack([_vectors(core,ia),_vectors(core,ib)]))
        calibration_ids=tuple(sorted({i for row in seen for i in row}))
        coordinate_sha256=data_sha256(_vectors(core,calibration_ids))
    x=torch.stack(rows)
    centers=x.mean(1);mu=centers.mean(0)
    between=(centers-mu).square().sum(-1).mean(0)
    within=(x-centers[:,None]).square().sum(-1).mean((0,1))
    total=between+within
    ratio=torch.where(total>1e-12,between/total.clamp_min(1e-12),torch.ones_like(total))
    mask=ratio>=threshold
    if not bool(mask.any()) or not bool((~mask).any()):
        raise ValueError('no informative site contrast for learned gate')
    profile=dict(schema=SCHEMA,width=width,threshold=float(threshold),pair_count=len(rows),
                 within=within,between=between,ratio=ratio,mask=mask,
                 prompt_pairs_sha256=data_sha256(tuple(receipts)),calibration_ids=calibration_ids,
                 coordinate_sha256=coordinate_sha256)
    return profile,data_sha256(profile)


def validate_profile(profile,expected_sha256):
    if (not isinstance(profile,dict) or set(profile)!={'schema','width','threshold','pair_count','within','between','ratio','mask','prompt_pairs_sha256','calibration_ids','coordinate_sha256'}
            or profile.get('schema')!=SCHEMA or data_sha256(profile)!=expected_sha256
            or type(profile.get('width')) is not int or not 1<=profile['width']<=128 or type(profile.get('pair_count')) is not int
            or not 2<=profile['pair_count']<=1024 or type(profile.get('threshold')) not in (int,float)
            or not math.isfinite(profile['threshold']) or not 0<profile['threshold']<1):
        raise ValueError('invalid or unpinned reliability profile')
    ids=profile['calibration_ids']
    if (not isinstance(ids,tuple) or not ids or any(type(i) is not int or i<0 for i in ids)
            or tuple(sorted(set(ids)))!=ids):raise ValueError('invalid calibration token identities')
    tensors=[profile[k] for k in ('within','between','ratio','mask')]
    if (any(not isinstance(t,torch.Tensor) or t.shape!=(profile['width'],) or t.device.type!='cpu' for t in tensors)
            or any(t.dtype!=torch.float64 or not torch.isfinite(t).all() or bool((t<0).any()) for t in tensors[:3])
            or tensors[3].dtype!=torch.bool or bool((tensors[2]>1).any())):
        raise ValueError('invalid site statistics')
    w,b,r,m=tensors;total=w+b
    expected=torch.where(total>1e-12,b/total.clamp_min(1e-12),torch.ones_like(total))
    if not torch.equal(expected,r) or not torch.equal(m,r>=profile['threshold']) or not bool(m.any()) or not bool((~m).any()):
        raise ValueError('inconsistent calibrated site reliability')
    return profile


def sensory_view(core,prompt,mode):
    """Select the sensory view, preserving original utterance for dialogue."""
    if mode not in MODES:raise ValueError('unknown reliability arm')
    p=validate_profile(getattr(core,'research_sensory_profile',None),getattr(core,'research_sensory_profile_sha256',None))
    if data_sha256(_vectors(core,p['calibration_ids']))!=p['coordinate_sha256']:
        raise ValueError('sensory coordinate binding changed')
    ids=_ids(core,prompt)
    if len(ids)!=p['width']:raise ValueError('unmatched sensory alignment length')
    mask=torch.ones_like(p['mask']) if mode=='sensory_unit' else p['mask']
    chosen=[i for i,keep in zip(ids,mask.tolist()) if keep]
    text=core.decode_tokens(chosen).strip()
    try:
        reversible=tuple(core.encode_text(text))==tuple(chosen)
    except (KeyError,ValueError,TypeError) as err:
        raise ValueError('filtered sensory view is not token-reversible') from err
    if not reversible:raise ValueError('filtered sensory view is not token-reversible')
    return ids,chosen,text,mask.clone()


def ordered_reliability_input(core,ids,mask,native):
    """Zero unreliable evidence, not the positional permutation steps."""
    vectors=_vectors(core,ids)
    if mask.dtype!=torch.bool or mask.shape!=(len(ids),) or not bool(mask.any()):
        raise ValueError('invalid site mask')
    raw=_ordered_bind((vectors*mask[:,None]).numpy(),innovations=True)
    return torch.as_tensor(raw,device=native.device,dtype=native.dtype)
