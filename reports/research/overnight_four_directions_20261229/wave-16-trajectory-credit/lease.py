"""Research request-local native memory evidence lease. No post-mesh decisions."""
from collections import defaultdict
import math
from literal_ledger import snapshot,row_fingerprint
def filter_native_retrieval(native,eid):
    keep=[j for j,v in enumerate(native.get('top_episode_ids',())) if v==eid] if eid is not None else []
    out=dict(native)
    for k in ('top_episode_ids','top_scores','top_shard_hits'):
        v=native.get(k,())
        if len(v)!=len(native.get('top_episode_ids',())):raise ValueError('native receipt shape')
        out[k]=[v[j] for j in keep]
    return out
def licensed_votes(h,lease,query_prefix,votes,status,diagnostics):
    """Filter actual positive native contribution, not synthesize missing recall.
    If no native comparison licenses the exact prefix, return empty. Archive raw
    native result separately; this is explicitly an experimental consumer scope.
    """
    diag=dict(diagnostics);diag['trajectory_lease']=None if lease is None else lease['eid']
    empty=lambda reason:({},reason,dict(diag,recalled_episode_ids=[],recall_scores=[],episode_comparisons=[],vote_owner_episode_ids={},vote_winning_episode_ids={},positive_vote_count=0,trajectory_reason=reason,status=reason))
    if lease is None:return empty('no_trajectory_lease')
    try:resident,version=snapshot(h)
    except (ValueError,TypeError,KeyError,IndexError):return empty('stale_trajectory_lease')
    eid=lease['eid']
    if version!=lease['version'] or eid not in resident:return empty('stale_trajectory_lease')
    i,ep=resident[eid]
    if row_fingerprint(ep)!=lease['fingerprint'] or not h.check_language_owner_addresses([(i,ep,eid)])[i]:return empty('stale_trajectory_owner')
    if any(type(t) is not int or t<0 for t in query_prefix):return empty('invalid_trajectory_prefix')
    targets=ep[5]['target_ids']
    if tuple(targets[:len(query_prefix)])!=tuple(query_prefix) or len(query_prefix)>=len(targets):return empty('unlicensed_trajectory_prefix')
    rows=[r for r in diagnostics.get('episode_comparisons',()) if r.get('dht_episode_id')==eid and r.get('episode_idx')==i and r.get('status')=='positive' and r.get('prefix_match')]
    if len(rows)!=1:return empty('no_positive_trajectory_vote')
    strength=rows[0].get('strength')
    if not isinstance(strength,(float,int)) or not math.isfinite(strength) or strength<=0:return empty('no_positive_trajectory_vote')
    permitted={}
    for offset,token in enumerate(targets[len(query_prefix):len(query_prefix)+16]):
        s=float(strength)*(.85**offset)
        if token not in votes or s>float(votes[token])+1e-8 or eid not in diagnostics.get('vote_owner_episode_ids',{}).get(token,()):return empty('inconsistent_trajectory_vote')
        permitted[token]=max(permitted.get(token,0.),s)
    if not permitted:return empty('no_positive_trajectory_vote')
    recall_ids=diagnostics.get('recalled_episode_ids',[]);scores=diagnostics.get('recall_scores',[])
    if eid not in recall_ids:return empty('no_trajectory_recall')
    score=scores[recall_ids.index(eid)]
    diag.update(recalled_episode_ids=[eid],recall_scores=[score],episode_comparisons=rows,vote_owner_episode_ids={t:[eid] for t in permitted},
                vote_winning_episode_ids={t:[eid] for t in permitted},positive_vote_count=len(permitted),trajectory_reason='licensed_native_prefix',status='licensed_native_prefix')
    return permitted,'licensed_native_prefix',diag
def make_lease(h,eid,version,expected_fingerprint):
    if eid is None:return None
    try:resident,actual=snapshot(h)
    except (ValueError,TypeError,KeyError,IndexError):return None
    if actual!=version or eid not in resident:return None
    i,ep=resident[eid]
    if row_fingerprint(ep)!=expected_fingerprint or not h.check_language_owner_addresses([(i,ep,eid)])[i]:return None
    return dict(eid=eid,version=version,fingerprint=expected_fingerprint)
