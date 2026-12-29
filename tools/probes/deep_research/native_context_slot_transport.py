"""Input-only single-site transport learned from paired variable sensory views.

No entity IDs/fillers or answer mappings retained. Adjacent invariant context
and learned decoded character-category pattern qualify one unambiguous slot.
"""
from __future__ import annotations
from dataclasses import dataclass
import unicodedata
import numpy as np
from ziwago.cognition.language.query_preparation import _unit_np


def signature(text):
    if not isinstance(text,str) or not text:return ()
    out=[]
    for c in text:
        category=unicodedata.category(c)
        if not out or category!=out[-1]:out.append(category)
    return tuple(out)


def variable_site(rows):
    rows=tuple(tuple(r) for r in rows)
    if len(rows)<3 or not rows[0] or len({len(r) for r in rows})!=1:raise ValueError('aligned input-only contrast required')
    changed=[i for i,rs in enumerate(zip(*rows,strict=True)) if len(set(rs))>1]
    if len(changed)!=1 or changed[0]==0 or changed[0]==len(rows[0])-1:raise ValueError('one bounded variable site required')
    j=changed[0];column=tuple(r[j] for r in rows)
    if len(set(column))!=len(column):raise ValueError('distinct training inputs required')
    return j,column,rows[0][:j],rows[0][j+1:]


@dataclass(frozen=True)
class ContextSlotMap:
    reference_slot:int
    patterns:tuple  # ((left anchor IDs), (right boundary IDs))
    signatures:tuple


def fit_context_slot(families,decode,reference_slot):
    if len(families)<2:raise ValueError('multiple independent input forms required')
    forms=[variable_site(rows) for rows in families]
    if forms[0][0]!=reference_slot or any(f[1]!=forms[0][1] for f in forms):raise ValueError('paired input roles do not agree')
    types=tuple(sorted({signature(decode(t)) for t in forms[0][1]}))
    if not types or () in types:raise ValueError('unqualified sensory type')
    clusters={}
    for _,_,left,right in forms:clusters.setdefault(left[-1],[]).append((left,right))
    patterns=[]
    for _,views in sorted(clusters.items()):
        # Shared suffix of up to two stable left tokens; right adjacent marker
        # must have co-occurred in one of these calibration views.
        suffix=[views[0][0][-1]]
        if min(len(l) for l,_ in views)>=2 and len({l[-2] for l,_ in views})==1:suffix.insert(0,views[0][0][-2])
        patterns.append((tuple(suffix),tuple(sorted({r[0] for _,r in views}))))
    return ContextSlotMap(int(reference_slot),tuple(patterns),types)


def locate(ids,model,decode):
    ids=tuple(ids);matches=set();context=set()
    for left,right in model.patterns:
        for i in range(len(left),len(ids)-1):
            if ids[i-len(left):i]==left and ids[i+1] in right:
                context.add(i)
                if signature(decode(ids[i])) in model.signatures:matches.add(i)
    # Ambiguity is based on all matched contexts, not just typed candidates.
    if len(context)>1:return None,'ambiguous',len(context)
    if len(matches)==1:return next(iter(matches)),'unique',1
    return None,('wrong_type' if context else 'missing'),len(context)


def transport_residual(values,phase,model,position,stock,shift):
    rms=phase['rms'].detach().cpu().numpy();active=np.flatnonzero(rms>0)
    if len(active)!=1 or int(active[0])!=model.reference_slot:raise ValueError('single calibrated role required')
    slot=model.reference_slot
    if position is None or position==slot+shift:return stock,False
    if not 0<=position<len(values):raise ValueError('invalid resolved position')
    center=phase['center'].detach().cpu().numpy();r=np.array(stock,copy=True);r[slot]=(_unit_np(values[position])-center[slot])*rms[slot]
    return r,True


def shadow_context_veto(prompt,model,decode,exact_position):
    """Proposed conservative input-only veto; never admit a shadow-only match.

    This is not active in the V672 native intervention. Case/word-normalized
    occurrences of learned left anchors may be ordinary nouns, so a veto can
    reject a valid input. The original exact locator remains authoritative.
    """
    import re
    spans=set()
    for left,_ in model.patterns:
        terms=''.join(decode(t) for t in left).strip().split()
        if not terms:continue
        marker=r'(?<!\w)'+r'\s+'.join(re.escape(t) for t in terms)+r'(?!\w)'
        spans.update((m.start(),m.end()) for m in re.finditer(marker,prompt,flags=re.IGNORECASE))
    return dict(shadow_matches=len(spans),veto=exact_position is not None and len(spans)>1,accepted=exact_position is not None and len(spans)<=1)


def shadow_bpe_context_veto(prompt,model,encode,decode,exact_position):
    """Detached proposed veto on actual lowercased BPE context, not bare words.

    Never rewrites physical prompt or promotes shadow-only matches. The
    shadow can only remove an already unique exact transport when it finds
    multiple qualified contexts. Not part of V673's frozen native protocol.
    """
    ids=encode(prompt.casefold());_,status,count=locate(ids,model,decode)
    veto=exact_position is not None and status=='ambiguous'
    return dict(shadow_status=status,shadow_matches=count,veto=veto,accepted=exact_position is not None and not veto)
