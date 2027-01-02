"""Experimental position-specific reference, never a native recall reconstruction."""
import math,torch,hashlib
from literal_ledger import snapshot,row_fingerprint
def centered_cos(a,b):
    if a is None or b is None:return None
    x=torch.as_tensor(a).float().flatten();y=torch.as_tensor(b).float().flatten()
    if x.shape!=y.shape or not torch.isfinite(x).all() or not torch.isfinite(y).all():return None
    x=x-x.mean();y=y-y.mean()
    if float(x.norm())<1e-8 or float(y.norm())<1e-8:return None
    return float(torch.nn.functional.cosine_similarity(x,y,dim=0))
def score_position(h,lease,positions,prefix,query,predicted,raw_diag,allow_lease=False):
    """Use actual native state evidence; final output score path is untouched."""
    def fail(reason,**kw):return {},{},dict(status=reason,experimental=True,**kw)
    if lease is None:return fail('no_position_lease')
    try:resident,version=snapshot(h)
    except (ValueError,TypeError,KeyError,IndexError):return fail('stale_position_namespace')
    eid=lease['eid']
    if version!=lease['version'] or eid not in resident or eid not in positions:return fail('stale_or_missing_position_owner')
    i,ep=resident[eid]
    if row_fingerprint(ep)!=lease['fingerprint'] or not h.check_language_owner_addresses([(i,ep,eid)])[i]:return fail('stale_position_owner')
    targets=ep[5]['target_ids'];rows=positions[eid];pos=len(prefix)
    if any(type(t) is not int or t<0 for t in prefix) or pos>=len(targets) or tuple(targets[:pos])!=tuple(prefix):return fail('unlicensed_position_prefix')
    if len(rows)!=len(targets) or pos>=len(rows) or rows[pos]['prefix']!=list(prefix) or rows[pos]['target']!=targets[pos] or not rows[pos]['certified']:return fail('uncertified_position')
    row=rows[pos];receipt=row.get('receipt',{})
    if receipt.get('target_position')!=pos or receipt.get('target_token_id')!=targets[pos] or receipt.get('prefix_ids')!=list(prefix):
        return fail('invalid_position_receipt')
    if row.get('prediction') is not None:
        stored=torch.as_tensor(row['prediction'],dtype=torch.float32)
        if hashlib.sha256(stored.contiguous().numpy().tobytes()).hexdigest()!=row.get('prediction_sha'):
            return fail('corrupt_position_prediction')
    # Compare both historical native onset and actual same-position prediction.
    native_pattern=ep[5].get('query_ca3_prediction',ep[2])
    onset=centered_cos(predicted,native_pattern);position=centered_cos(predicted,row['prediction'])
    q=query.detach().float().flatten();ref=ep[5]['query'].detach().float().flatten().to(q)
    if q.shape!=ref.shape or not torch.isfinite(q).all() or not torch.isfinite(ref).all():return fail('bad_query')
    query_match=float(torch.nn.functional.cosine_similarity(q,ref,dim=0))
    rid=raw_diag.get('recalled_episode_ids',());rs=raw_diag.get('recall_scores',())
    present=eid in rid and len(rid)==len(rs)
    within=[centered_cos(predicted,r.get('prediction')) for r in rows]
    other={j:centered_cos(predicted,rs[pos].get('prediction')) for j,rs in positions.items() if j!=eid and len(rs)>pos}
    base=dict(eid=eid,pos=pos,native_recall_present=present,onset_cos=onset,position_cos=position,query_match=query_match,
              within_position_cos=within,other_owner_same_position_cos=other,
              within_rank=(1+sum(v is not None and v>position for v in within)) if position is not None else None,
              owner_rank=(1+sum(v is not None and v>position for v in other.values())) if position is not None else None)
    if present:weight=float(rs[rid.index(eid)]);kind='native_recalled_position'
    elif allow_lease:weight=float(lease['score'])*(.85**pos);kind='bounded_prior_source_lease'
    else:return fail('no_native_position_recall',**base)
    if not math.isfinite(weight) or not 0<=weight<=1:return fail('invalid_position_weight',**base)
    if position is None or position<=0 or query_match<=0:return fail('nonpositive_position_similarity',**base)
    strength=weight*max(0.,position)*max(0.,query_match)
    if strength<=0:return fail('zero_position_strength',**base)
    votes={}
    for offset,token in enumerate(targets[pos:pos+16]):votes[token]=max(votes.get(token,0.),strength*(.85**offset))
    # Head uses verified current observed role. Horizon still distinct.
    return votes,{targets[pos]:strength},dict(status='positive_position_reference',experimental=True,kind=kind,weight=weight,strength=strength,**base)

def consumer_diagnostics(raw_diag,meta,votes,head):
    # This is explicitly experimental evidence telemetry; native raw comparisons
    # are archived separately. No counterfeit native DHT hit or native comparison.
    eid=meta.get('eid');positive=bool(votes)
    d=dict(raw_diag,status=meta['status'],trajectory_reference=meta,
           recalled_episode_ids=[eid] if meta.get('native_recall_present') else [],recall_scores=[meta.get('weight',0.)] if meta.get('native_recall_present') else [],
           episode_comparisons=[dict(dht_episode_id=eid,status='experimental_position_positive',strength=meta.get('strength',0.),prefix_match=True)] if positive else [],
           vote_owner_episode_ids={t:[eid] for t in votes},vote_winning_episode_ids={t:[eid] for t in votes},positive_vote_count=len(votes))
    return d
