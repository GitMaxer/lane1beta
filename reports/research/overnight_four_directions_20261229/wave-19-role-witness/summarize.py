"""Aggregate actual native receipts, no expected-answer lookup in epistemic classification."""
import argparse,collections,hashlib,json,statistics
from pathlib import Path
from receipt import classify

def count(seq):return dict(collections.Counter(seq))
def stats(qs,source_counts):
    cert=[classify(q,source_counts) for q in qs]
    return dict(n=len(qs),owner_correct=sum(q['expected_owner'] is not None and q['lease_owner']==q['expected_owner'] for q in qs),owner_selected=sum(q['lease_owner'] is not None for q in qs),owner_wrong=sum(q['lease_owner'] is not None and q['expected_owner']!=q['lease_owner'] for q in qs),complete=sum(q['byte_complete'] for q in qs),eos=sum(q['observed_eos'] for q in qs),nonempty=sum(bool(q['epistemic']['selected_surface_token_ids']) for q in qs),source_status=count(z['source']['status'] for z in cert),candidate_reason=count(z['source']['candidate_status'] for z in cert),output_status=count(z['output'] for z in cert),strict_complete=sum(z['all_positions_supported'] for z in cert),strict_correct_complete=sum(z['all_positions_supported'] and q['byte_complete'] for q,z in zip(qs,cert)),position_provenance=count(p['provenance'] for z in cert for p in z['positions']),positive_heads=sum(bool(e['head']) for q in qs for d in q['distributions'] for e in d['evidence']),raw_positive=sum(bool(e['raw_votes']) for q in qs for d in q['distributions'] for e in d['evidence']),physical_ticks=sum(q['ticks'] for q in qs),finish=count(q['epistemic']['generation_finish_reason'] for q in qs),distributions=sum(len(q['distributions']) for q in qs),multi_transmission=sum(len(d['transmissions'])>1 for q in qs for d in q['distributions']))

def get(r):
    sc=collections.Counter(o['source'] for o in r['owners']);qs=r['queries'];groups=collections.defaultdict(list)
    for q in qs:groups[q['i']].append(q)
    info={k:r[k] for k in ('seed','event_mode','training_ticks','physical_ticks','sll','verified_owners','public_calls','teacher_calls')}
    info['new_accepted_owners']=sum(o['accepted'] for o in r['owners']);info['conditional_writer_ticks']=sum(o['after']-o['before'] for o in r['owners']);info['conditional_sll']=sum(o['sll'] for o in r['owners']);info['native_lexical_controls']=sum(o['complete'] for o in r['controls']);info['native_lexical_controls_n']=len(r['controls']);info['projector_unchanged']=r['projector_before']==r['projector_after'];info['source_same_across_arms']=sum(all(a['prep_stats']==g[0]['prep_stats'] and [x['input'] for x in a['events'] if x['phase']=='source']==[x['input'] for x in g[0]['events'] if x['phase']=='source'] for a in g) for g in groups.values());info['groups']=len(groups)
    # Native observer binds full logits to projected features and real presented tensor on every call.
    info['all_vocab_checks']=sum(len(q['distributions']) for q in qs);assert all(d['vocab_size']==50257 and d['input']==d['transmissions'][-1]['post_sha'] and d['presented_match_count']>=1 for q in qs for d in q['distributions'])
    info['modes']={mode:{kind:stats([q for q in qs if q['mode']==mode and q['kind']==kind],sc) for kind in ('known','negative','lexical')} for mode in sorted({q['mode'] for q in qs})}
    detail_keys=('n','owner_correct','owner_selected','complete','nonempty','strict_complete','candidate_reason','positive_heads','finish')
    info['categories']={kind:{mode:{k:v for k,v in stats([q for q in qs if q['mode']==mode and q['context_kind']==kind],sc).items() if k in detail_keys} for mode in sorted({q['mode'] for q in qs if q['context_kind']==kind})} for kind in sorted({q['context_kind'] for q in qs})}
    rows=[q for q in qs if 'reference' in q['mode'] or 'recovery' in q['mode']];ref=[e['diagnostics'].get('trajectory_reference',{}) for q in rows for d in q['distributions'] for e in d['evidence']];rr=[z for z in ref if z.get('frame_reference_used')];info['frame_evidence']=dict(calls=len(ref),positive_reference=sum(z.get('strength',0)>0 for z in rr),explicit_frame_ref_calls=len(rr),native_raw_query_cos_min=min((z['raw_query_match'] for z in rr),default=None),native_raw_query_cos_max=max((z['raw_query_match'] for z in rr),default=None),native_raw_query_cos_median=statistics.median([z['raw_query_match'] for z in rr]) if rr else None,role_ref_unit=sum(abs(z['query_match']-1)<1e-5 for z in rr))
    assert info['projector_unchanged'] and info['conditional_sll']==0
    for mode,s in info['modes'].items():
        if mode.startswith(('frame','witness')):
            assert s['negative']['owner_selected']==s['negative']['positive_heads']==0
            assert s['known']['owner_wrong']==0
    return info

def excerpt(r):
    sc=collections.Counter(x['source'] for x in r['owners']);out=[]
    for q in r['queries']:
        if not (q['i'] in (0,1,2,3,5,6,7) or q['context_kind'] in ('text_witness_conflict','ambiguous_conflict_alias','ambiguous_same_payload_alias','gap')):continue
        if q['mode'] not in ('literal','frame_reference','witness_reference','frame_recovery_0','frame_recovery_4'):continue
        st=classify(q,sc);calls=[x for x in q['calls'] if x['phase']=='source' and x['top_k']==5];c=calls[0] if len(calls)==1 else {}
        ds=[dict(pos=d['pos'],prefix=d['prefix'],before=d['before'],after=d['after'],argmax=d['decision_argmax'],vocab_size=d['vocab_size'],logits_sha=d['full_logit_sha'],input_sha=d['input'],transmission_count=len(d['transmissions']),final_transmission_sha=d['transmissions'][-1]['post_sha'],evidence=[dict(status=e['status'],head=e['head'],raw_vote_count=len(e['raw_votes']),reference={k:v for k,v in e['diagnostics'].get('trajectory_reference',{}).items() if k not in ('within_position_cos','other_owner_same_position_cos')}) for e in d['evidence']]) for d in q['distributions']]
        # Actual byte/role observations and physical interval, no raw complete training arrays.
        hs=[{k:v for k,v in z.items() if k in ('text','ids','tick','start','end','seal','input_sha','source_code')} for z in q['history']]
        out.append(dict(i=q['i'],kind=q['context_kind'],mode=q['mode'],source=q['source'],history=hs,onset=q['onset'],role_reason=q.get('role_reason'),frame=q.get('resolved_frame'),candidate_reason=c.get('reason'),returned_owner=c.get('chosen',{}).get('top_episode_ids'),expected_owner=q['expected_owner'],lease=q['lease_owner'],selected=q['decoder'],byte_complete=q['byte_complete'],finish=q['epistemic']['generation_finish_reason'],cert=st['output'],ticks=q['ticks'],source_frames=[{k:v for k,v in x.items() if k in ('tick','input','ec','dg','ca3','context','mesh','recalled')} for x in q['events'] if x['phase']=='source'],distributions=ds))
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('files',nargs='+',type=Path);p.add_argument('--dir',required=True,type=Path);a=p.parse_args();rows={};e={}
    for f in a.files:
        obj=json.loads(f.read_text());r=obj['result'];assert obj['source']=='4aa429014f4a06ddc96b5140081389e98d477b6b' and obj['runtime_source_sha256']=='87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71'
        rows[f.stem]=get(r);e[f.stem]=excerpt(r)
    totals={k:sum(r[k] for r in rows.values()) for k in ('training_ticks','physical_ticks','sll','verified_owners','public_calls','teacher_calls','new_accepted_owners','conditional_writer_ticks','all_vocab_checks')};(a.dir/'summary.json').write_text(json.dumps(dict(runs=rows,totals=totals),ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
    # Keep one representative native exact-source/alias vs explicit history opposite pairs per run for transparent Git artifacts.
    compact={k:[z for z in v if z['i'] in ((0,3) if k=='history_180_public' else (0,1,5)) and z['mode'] in ('frame_reference','witness_reference','frame_recovery_0','frame_recovery_4')][:3] for k,v in e.items()};(a.dir/'evidence_excerpt.json').write_text(json.dumps(compact,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
    print(totals)
    for f,r in rows.items():
        print(f,'groups',r['groups'],'prep_equal',r['source_same_across_arms'],'physical',r['physical_ticks'],'lexical controls',r['native_lexical_controls'],'frame',r['frame_evidence'])
        for mode,s in r['modes'].items():print(mode,{k:dict(n=v['n'],owner=v['owner_correct'],complete=v['complete'],strict_correct=v['strict_correct_complete'],nonempty=v['nonempty'],heads=v['positive_heads'],finish=v['finish']) for k,v in s.items()})
