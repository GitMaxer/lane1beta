"""Conservative conditional span policy learned from input-equivalence judgments.

A boundary is not permission to erase content. The first token inside a
marked span is the mode hypothesis; only explicit same/different-intent
input judgments authorize dropping or preserving/transporting that mode.
No answer token, target vector or response enters policy calibration.
"""
from __future__ import annotations

from collections import defaultdict
import re
import torch

from ziwago.organism.trainer_handoff import data_sha256
from .role_boundary import _span,validate_boundary
from .sensory_reliability import _ids,_vectors

SCHEMA='ziwago.research.scope_policy.v1'


def _parse(ids,alphabet):
    span=_span(ids,alphabet)
    if span is None:return None
    i,j=span;inside=ids[i+1:j]
    # The controlled grammar has one mode token and one payload token.
    # Longer/shorter spans are not attested by these judgments.
    if len(inside)!=2:return None
    return dict(base=ids[:i]+ids[j+1:],inside=inside,span=span,marker=(ids[i],ids[j]),
                suffix=j==len(ids)-1)


@torch.no_grad()
def fit_scope_policy(core,boundary,*,expected_boundary_sha256,judgments,min_drop_support=2):
    """Learn a scoped retain/drop decision from paired input judgments.

    A plain/marked pair with identical outside tokens provides positive
    or negative deletion evidence. A marked/marked equivalent pair with
    identical base and span content, one at the reference suffix, attests
    permissible marker/position transport for protected content.
    Contradictory evidence or lacking transport never authorizes deletion.
    """
    p=validate_boundary(boundary,expected_boundary_sha256);alphabet=p['marker_pairs']
    judgments=tuple(judgments)
    if (type(min_drop_support) is not int or min_drop_support<2 or not min_drop_support<=len(judgments)<=1024
            or any(not isinstance(j,tuple) or len(j)!=3 or type(j[2]) is not bool
                   or any(not isinstance(x,str) or not x.strip() for x in j[:2]) for j in judgments)):
        raise ValueError('explicit bounded input judgments required')
    source=[];seen=set();evidence=defaultdict(lambda:{'positive':set(),'negative':set(),'transport':set()})
    known={t for pair in alphabet for t in pair}
    with core.evaluation_context():
        if data_sha256(_vectors(core,p['calibration_ids']))!=p['coordinate_sha256']:
            raise ValueError('scope boundary coordinate mismatch')
        for left,right,equivalent in judgments:
            a,b=_ids(core,left),_ids(core,right)
            key=tuple(sorted((a,b)))
            if a==b or key in seen:raise ValueError('duplicate or identical scope judgment')
            seen.add(key);source.append((a,b,equivalent))
            ma,mb=_parse(a,alphabet),_parse(b,alphabet)
            if (ma is None)!=(mb is None):
                marked,plain=(ma,b) if ma is not None else (mb,a)
                if set(plain)&known or marked['base']!=plain:
                    raise ValueError('judgment is not a matched plain/marked input')
                mode=marked['inside'][0]
                evidence[mode]['positive' if equivalent else 'negative'].add(plain)
            elif ma is not None and mb is not None and equivalent:
                if ma['base']!=mb['base'] or ma['inside']!=mb['inside'] or ma['suffix']==mb['suffix']:
                    raise ValueError('transport requires equal base/content and one reference suffix')
                ref,other=(ma,mb) if ma['suffix'] else (mb,ma)
                mode=ref['inside'][0]
                evidence[mode]['transport'].add((ref['base'],ref['marker'],other['marker']))
            else:
                raise ValueError('unsupported scope judgment shape')
    entries=[]
    for mode,e in sorted(evidence.items()):
        pos,neg,transport=e['positive'],e['negative'],e['transport']
        refs={item[1] for item in transport}
        if pos and neg:action='conflict'
        elif len(pos)>=min_drop_support and not neg:action='drop'
        elif neg and not pos and len(refs)==1:action='protect_transport'
        elif neg:action='protect_unaligned'
        else:action='unknown'
        ref=next(iter(refs)) if action=='protect_transport' else None
        markers=tuple(sorted({t for item in transport for t in item[1:]})) if ref is not None else ()
        entries.append(dict(mode=mode,positive=len(pos),negative=len(neg),transport=len(transport),
                            action=action,reference_pair=ref,transport_pairs=markers))
    policy=dict(schema=SCHEMA,boundary_sha256=expected_boundary_sha256,judgment_count=len(judgments),
                min_drop_support=min_drop_support,judgments_sha256=data_sha256(tuple(source)),
                entries=tuple(entries),release_permitted=False)
    return policy,data_sha256(policy)


def validate_scope_policy(policy,sha,boundary,boundary_sha):
    validate_boundary(boundary,boundary_sha)
    if (not isinstance(policy,dict) or set(policy)!={'schema','boundary_sha256','judgment_count','min_drop_support',
            'judgments_sha256','entries','release_permitted'} or policy.get('schema')!=SCHEMA
            or data_sha256(policy)!=sha or policy['boundary_sha256']!=boundary_sha
            or policy['release_permitted'] is not False or type(policy['judgment_count']) is not int
            or type(policy['min_drop_support']) is not int
            or not 2<=policy['min_drop_support']<=policy['judgment_count']<=1024
            or not isinstance(policy['judgments_sha256'],str) or not re.fullmatch(r'[0-9a-f]{64}',policy['judgments_sha256'])
            or not isinstance(policy['entries'],tuple) or not policy['entries']):
        raise ValueError('invalid or unpinned scope policy')
    modes=set();alphabet=set(boundary['marker_pairs'])
    for e in policy['entries']:
        if (not isinstance(e,dict) or set(e)!={'mode','positive','negative','transport','action','reference_pair','transport_pairs'}
                or type(e['mode']) is not int or e['mode']<0 or e['mode'] in modes
                or any(type(e[k]) is not int or not 0<=e[k]<=policy['judgment_count'] for k in ('positive','negative','transport'))
                or not isinstance(e['transport_pairs'],tuple) or not set(e['transport_pairs'])<=alphabet):
            raise ValueError('invalid scope evidence entry')
        modes.add(e['mode']);pos,neg=e['positive'],e['negative']
        if e['action']=='drop':
            valid=pos>=policy['min_drop_support'] and not neg and e['reference_pair'] is None and not e['transport_pairs']
        elif e['action']=='protect_transport':
            valid=not pos and neg>0 and e['transport']>0 and e['reference_pair'] in e['transport_pairs'] and e['reference_pair'] in alphabet
        elif e['action']=='conflict':
            valid=pos>0 and neg>0 and e['reference_pair'] is None and not e['transport_pairs']
        elif e['action']=='protect_unaligned':
            valid=not pos and neg>0 and e['reference_pair'] is None and not e['transport_pairs']
        elif e['action']=='unknown':
            valid=pos<policy['min_drop_support'] and not neg and e['reference_pair'] is None and not e['transport_pairs']
        else:valid=False
        if not valid:raise ValueError('scope action contradicts attested evidence')
    return policy


def scope_view(core,prompt):
    """Canonicalize permitted scope, never delete unknown/protected content."""
    boundary=getattr(core,'research_boundary_profile',None);bsha=getattr(core,'research_boundary_profile_sha256',None)
    policy=validate_scope_policy(getattr(core,'research_scope_policy',None),getattr(core,'research_scope_policy_sha256',None),boundary,bsha)
    if data_sha256(_vectors(core,boundary['calibration_ids']))!=boundary['coordinate_sha256']:
        raise ValueError('scope sensory coordinate binding changed')
    ids=_ids(core,prompt);parsed=_parse(ids,boundary['marker_pairs'])
    indices=list(range(len(ids)));selected=list(ids);fallback=None;action='fallback';mode_token=None
    if parsed is None:fallback='unsupported_or_ambiguous_scope'
    else:
        mode_token=parsed['inside'][0];entry=next((e for e in policy['entries'] if e['mode']==mode_token),None)
        i,j=parsed['span']
        if entry is None or entry['action'] in ('unknown','conflict','protect_unaligned'):
            fallback='unsupported_or_conflicting_scope_mode'
        elif entry['action']=='drop':
            indices=[k for k in indices if not i<=k<=j];selected=list(parsed['base']);action='drop_equivalent'
        elif entry['action']=='protect_transport':
            if parsed['marker'] not in entry['transport_pairs']:
                fallback='unattested_protected_marker'
            else:
                # The controlled grammar has global span scope, and positive
                # relocation evidence permits a reference suffix. Preserve
                # payload and mode verbatim, not a computed answer.
                selected=list(parsed['base'])+[entry['reference_pair'][0],*parsed['inside'],entry['reference_pair'][1]]
                action='preserve_canonical'
    text=core.decode_tokens(selected).strip()
    try:reversible=tuple(core.encode_text(text))==tuple(selected)
    except (ValueError,TypeError,KeyError):reversible=False
    if not reversible:
        selected=list(ids);indices=list(range(len(ids)));text=prompt;fallback='nonreversible_scope_view';action='fallback'
    return ids,selected,text,dict(mode='scope_gate',profile_sha256=bsha,policy_sha256=core.research_scope_policy_sha256,
        scope_mode_id=mode_token,scope_action=action,kept_positions=indices,
        suppressed_positions=[i for i in range(len(ids)) if i not in indices],selected_ids=selected,
        fallback_reason=fallback,decoder_logit_path=False)
