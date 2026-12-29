"""Detached source-anchor certificate over actual returned candidates.
No answer lookup, no insertion of a missing candidate, no semantic equivalence.
"""
def admit_returned(returned,matching_anchor_ids,source_ids,observed_owner_ids):
    if len(set(matching_anchor_ids))!=1 or len(matching_anchor_ids)!=1:return None
    candidate=matching_anchor_ids[0]
    if candidate not in returned:return None
    if tuple(observed_owner_ids.get(candidate,()))!=tuple(source_ids):return None
    return candidate
