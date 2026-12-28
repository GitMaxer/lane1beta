import collections,itertools,json,sys
from pathlib import Path
def summarize(rows,declared):
 count=collections.Counter(); by_case=[]; d=collections.Counter()
 for record in rows:
  x=record['row']; count['free']+=1; count['ticks']+=x['physical_ticks']; count['first_eventful']+=bool(x['full_rank'] and x['full_rank'][0]['eventful'])
  count[x['family']+'_'+x['split']+'_exact']+=x['exact_eos']
  count['learned_EOS']+=x['learned_eos']; count['first_EOS']+=bool(x['decision_ids'] and x['decision_ids'][0]==50256)
  primary=[t for t in x['cleanup'] if t['path']=='primary']; fb=[t for t in x['cleanup'] if t['path']=='fallback']
  count['primary_admitted_cases']+=any(t['actual']['candidates'] and t['actual']['candidates'][0]['score']>=.25 for t in primary)
  count['fallback_cases']+=bool(fb)
  info={'case':record['case'],'target':x['target'],'exact':x['exact_eos'],'first_eventful':bool(x['full_rank'] and x['full_rank'][0]['eventful']),'primary_top_scores':[t['actual']['candidates'][0]['score'] if t['actual']['candidates'] else None for t in primary],'selected':x['prep'][0]['selected_ids'] if x['prep'] else None,'decision_ids':x['decision_ids'],'fallbacks':[]}
  for t in fb:
   d['calls']+=1; omitted=[i for i in t['all_ids'] if i not in t['source_ids']]; d['strict_subset']+=bool(omitted);d['target_piece_in_primary']+=any(any(p.strip().lower()==declared[record['case']]['color'] for p in q['pieces']) for q in primary)
   d['target_piece_in_fallback']+=any(p.strip().lower()==declared[record['case']]['color'] for p in t['pieces'])
   d['native_has_candidate']+=bool(t['actual']['candidates'])
   s=t['detached']; d[s['status']]+=1
   out={'source_ids':t['source_ids'],'omitted':omitted,'native_top':t['actual']['top_id'],'native_candidate_scores':[z['score'] for z in t['actual']['candidates']],'detached_status':s['status']}
   if s['status']=='source_only':
    d['all_id_query_diff']+=s['query']['sha']!=t['query']['sha'];d['all_id_sdr_diff']+=s['sdr']['sha']!=t['sdr']['sha']
    d['all_id_top_diff']+=s['result']['top_id']!=t['actual']['top_id'];d['all_id_has_candidate']+=bool(s['result']['candidates'])
    d['new_candidate_from_none']+=bool(s['result']['candidates']) and not bool(t['actual']['candidates'])
    d['candidate_lost']+=not bool(s['result']['candidates']) and bool(t['actual']['candidates'])
    out.update(all_id_top=s['result']['top_id'],all_id_candidate_scores=[z['score'] for z in s['result']['candidates']],all_id_sdr_diff=s['sdr']['sha']!=t['sdr']['sha'])
   info['fallbacks'].append(out)
  by_case.append(info)
 aliases=collections.Counter();pairs=[]
 for a,b in itertools.combinations(rows,2):
  x,y=a['row'],b['row']
  if not (x['distributions'] and y['distributions'] and x['distributions'][0]['eventful'] and y['distributions'][0]['eventful']):continue
  aliases['jointly_eventful_pairs']+=1
  if all(u[k]==v[k] for u,v in zip(x['distributions'],y['distributions']) for k in ('read','score_sha')) and len(x['distributions'])==len(y['distributions']):
   aliases['complete_read_score_alias']+=1
   aliases['cross_target_alias']+=x['target']!=y['target']
   pairs.append({'a':a['case'],'b':b['case'],'cross_target':x['target']!=y['target'],'physical_exact':x['physical_windows']==y['physical_windows'],'a_fallback':any(t['path']=='fallback' for t in x['cleanup']),'b_fallback':any(t['path']=='fallback' for t in y['cleanup']),'raw_query_same':bool(x['prep'] and y['prep'] and x['prep'][0]['raw']['sha']==y['prep'][0]['raw']['sha']),'first_clause_query_same':bool(x['cleanup'] and y['cleanup'] and x['cleanup'][0]['query']['sha']==y['cleanup'][0]['query']['sha']),'first_clause_sdr_same':bool(x['cleanup'] and y['cleanup'] and x['cleanup'][0]['sdr']['sha']==y['cleanup'][0]['sdr']['sha']),'selected_ids_same':bool(x['prep'] and y['prep'] and x['prep'][0]['selected_ids']==y['prep'][0]['selected_ids']),'chosen_query_same':bool(x['prep'] and y['prep'] and x['prep'][0]['chosen']['sha']==y['prep'][0]['chosen']['sha'])})
 return {'counts':dict(count),'fallback':dict(d),'aliases':dict(aliases),'cases':by_case,'alias_pairs':pairs}
out=[]
for file in sys.argv[1:]:
 rr=[json.loads(line) for line in Path(file).open()]; start=next(x for x in rr if x['stage']=='start');decl={x['key']:x for x in start['cases']}
 summary=next((x for x in rr if x['stage']=='summary'),None)
 result={'seed':start['seed'],'panel':start['panel'],'status':summary['status'] if summary else 'partial','source':start['source_commit'],'training_ticks':sum(x['ticks'] for x in rr if x['stage']=='train'),'training_observed_distribution_calls':sum(len(x['scores']) for x in rr if x['stage']=='train'),'training_native_mesh_winner_tokens':sum(x['receipt']['spiking_mesh_winner_tokens'] for x in rr if x['stage']=='train'),'training_actual_updated_credits':sum(y['updated'] for x in rr if x['stage']=='train' for y in x['credits']),'owner_initial':start['owner'],'owner_final':summary.get('owner') if summary else None,'stages':{}}
 for label in ('initial','after_A360','repeat_after_A360'):
  rows=[r for r in rr if r['stage']=='free' and r['label']==label]; restored=any(r['stage']=='restore' and r['label']==label for r in rr)
  if rows:result['stages'][label]=summarize(rows,decl)|{'exact_restore_completed':restored}
 out.append(result)
print(json.dumps(out,indent=2,allow_nan=False))
