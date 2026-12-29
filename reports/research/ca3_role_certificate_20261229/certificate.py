"""Detached, conservative whole-frame reversible role certificate.
A certificate is only conditional on the correctness of independently
observed paired calibration (not a general proof of semantic equivalence).
"""
from ziwago.cognition.language.role_alignment import (
    fit_span_alignment, validate_span_alignment, align_spans, _segments)

def fit_pair_maps(pairs):
    forward=fit_span_alignment(pairs)
    reverse=fit_span_alignment([(b,a) for a,b in pairs])
    return forward,reverse

def matches(ids,frame,m):
    markers=(set(m["source"])|set(m["destination"]))-{None}
    return _segments(list(ids),m[frame],markers) is not None

def canonical_certificate(ids, maps):
    ids=tuple(ids)
    if not ids or any(type(i) is not int or i<0 for i in ids):
        raise ValueError("invalid input IDs")
    candidates=[]
    for family,(f,r) in enumerate(maps):
        f=validate_span_alignment(f);r=validate_span_alignment(r)
        if f['source']!=r['destination'] or f['destination']!=r['source']:
            raise ValueError("inverse frame mismatch")
        if any(r['slots'][f['slots'][i]]!=i for i in range(len(f['slots']))):
            raise ValueError("noninverse slot assignment")
        if matches(ids,'source',f):
            out=tuple(align_spans(ids,f))
            if out!=ids and matches(out,'destination',f) and tuple(align_spans(out,r))==ids:
                candidates.append((family,out))
        if matches(ids,'destination',f):
            inverse=tuple(align_spans(ids,r))
            if inverse!=ids and matches(inverse,'source',f) and tuple(align_spans(inverse,f))==ids:
                candidates.append((family,ids))
    # Unknown, ambiguous, or partially matched input is never certified.
    return candidates[0] if len(candidates)==1 else None

def admit_retrieved(key,owners,selected):
    """Episodic read certificate only; does not decide what to generate.
    Do not substitute an owner if native cleanup selected a different row.
    """
    if len(set(owners))!=len(owners):
        raise ValueError("ambiguous owner registry")
    key=tuple(key)
    if type(selected) is not int or selected<0 or selected>=len(owners):
        return None
    return selected if owners[selected]==key else None
