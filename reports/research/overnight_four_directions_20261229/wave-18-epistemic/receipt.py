"""Request-local source/position/motor epistemic provenance, not a truth classifier.
Uses actual native observer receipts. No answer lookup, no output alteration.
"""
import math
from collections import Counter

def _get(mapping,token,default=None):
    if not isinstance(mapping,dict):return default
    if token in mapping and str(token) in mapping:raise ValueError('duplicate typed token key')
    return mapping.get(token,mapping.get(str(token),default))

def source_status(q,source_counts):
    calls=[x for x in q['calls'] if x['phase']=='source' and x['top_k']==5]
    if len(calls)!=1:return dict(status='no_unique_source_receipt',owner=None,candidate_status=None)
    x=calls[0];reason=x.get('reason');ids=x['chosen']['top_episode_ids'];eid=q.get('lease_owner')
    if reason in ('admitted','unconditional_admitted'):
        if q['arm']=='stock':return dict(status='diagnostic_only_stock',owner=None,candidate_status=reason)
        if q['arm'] in ('position_lease','position_native','lease'):
            if type(eid) is not int or ids!=[eid]:return dict(status='source_receipt_inconsistent',owner=None,candidate_status=reason)
            return dict(status='licensed_source',owner=eid,candidate_status=reason)
        return dict(status='source_candidate_not_leased',owner=None,candidate_status=reason)
    if eid is not None:return dict(status='source_receipt_inconsistent',owner=None,candidate_status=reason)
    status={'ambiguous':'ambiguous_context','missing_or_gap':'discontinuous_history','not_returned':'candidate_unavailable','stale':'stale_owner_namespace','stale_candidate':'stale_candidate','unknown':'known_source_unobserved_context' if source_counts.get(q['source'],0)>0 else 'unobserved_source','unconditional_missing_or_ambiguous':'unconditional_missing_or_ambiguous'}.get(reason,'unresolved_source')
    return dict(status=status,owner=None,candidate_status=reason)

def classify(q,source_counts,eos=50256):
    """Strictly verify observed source and actual selected position-head evidence.
    No training/expected-answer label is an input. An EOS is not clarification.
    """
    src=source_status(q,source_counts);owner=src['owner'];ids=q['decoder'];ep=q['epistemic'];surface=ep.get('selected_surface_token_ids');claimed=ep.get('selected_decoder_decision_token_ids')
    if not isinstance(ids,list) or any(type(t) is not int for t in ids) or claimed!=ids or eos in ids[:-1] or surface!=[t for t in ids if t!=eos]:raise ValueError('incoherent actual motor receipts')
    eos_ok=bool(ids and ids[-1]==eos);finish=ep.get('generation_finish_reason')
    if eos_ok!=(finish=='learned_eos'):raise ValueError('incoherent terminal receipt')
    trace=ep.get('token_evidence_trace')
    if not isinstance(trace,list) or not trace:raise ValueError('missing native committed trace')
    committed=[]
    for row in trace:
        d=row.get('decision',{});event=row.get('mesh_event_available')
        if type(event) is not bool:raise ValueError('missing native physical event')
        if d.get('committed'):
            t=d.get('selected_token_id')
            if not event or type(t) is not int or row.get('argmax_token_id')!=t:raise ValueError('invalid native commitment')
            committed.append(t)
    if committed!=ids:raise ValueError('native committed trace differs from surface')
    positions=[]
    if len(q['distributions'])<len(ids):raise ValueError('missing actual selected decision')
    for i,t in enumerate(ids):
        d=q['distributions'][i];ev=d['evidence']
        if d['prefix']!=ids[:i] or d['pos']!=i or d['decision_argmax']!=t or d['vocab_size']!=50257 or d['after']<=d['before'] or len(ev)!=1:raise ValueError('unverified committed physical decision')
        e=ev[0];s=_get(e['head'],t,0.);ancestry=_get(e['head_ancestry'],t,[]);native=_get(e['raw_votes'],t,0.)
        if not isinstance(s,(int,float)) or not math.isfinite(float(s)) or s<0:raise ValueError('invalid current position strength')
        diag=e.get('diagnostics',{});ref=diag.get('trajectory_reference',{})
        qualified=bool(owner is not None and s>0 and ancestry==[owner] and e['prefix']==ids[:i] and e['status']=='positive_position_reference' and ref.get('eid')==owner and ref.get('pos')==i and ref.get('strength')==s and ref.get('kind') in ('native_recalled_position','bounded_prior_source_lease'))
        if qualified:
            kind='native_recalled_position' if ref['native_recall_present'] else 'experimental_prior_source_position'
            if ref['kind']!=('native_recalled_position' if ref['native_recall_present'] else 'bounded_prior_source_lease'):raise ValueError('incoherent position provenance')
        else:kind='unverified_current_position'
        positions.append(dict(position=i,token=t,before=d['before'],after=d['after'],qualified=qualified,provenance=kind,positive_current_head=float(s),raw_native_horizon_vote=float(native)))
    ncontent=len(surface);supported=sum(p['qualified'] for p in positions);full=bool(eos_ok and ncontent and supported==len(ids) and owner is not None)
    if not ncontent:output='immediate_learned_eos' if eos_ok else 'no_committed_content'
    elif full:output='complete_source_position_supported'
    elif owner is not None:output='source_licensed_but_partial_or_unverified_trajectory'
    else:output='cortical_or_unverified_candidate'
    return dict(source=src,output=output,completion='learned_eos' if eos_ok else str(finish),actual_content_tokens=ncontent,source_position_supported=supported,actual_selected_tokens=len(ids),all_positions_supported=full,positions=positions,clarification_action=bool(ep.get('active_inference_clarification_triggered',False)),grounding_enforced=bool((ep.get('generation_verification') or {}).get('enforced',False)))
