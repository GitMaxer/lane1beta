"""Actual native solution-arm outcome aggregation; no heldout selection."""
import json,itertools,collections,sys
from pathlib import Path
def read(p):return [json.loads(x)for x in Path(p).read_text().splitlines()]
def group(rows):
 counts=collections.Counter(); alias=collections.Counter(); cases=[]
 for row in rows:
  x=row['row']; counts['n']+=1;counts['ticks']+=x['physical_ticks'];counts['available']+=bool(x['full_rank'] and x['full_rank'][0]['eventful'])
  counts[x['family']+'_'+x['split']+'_exact']+=x['exact_eos'];counts['learned_EOS']+=x['learned_eos'];counts['immediate_EOS']+=x['immediate_eos']
  counts['fallback_cases']+=any(t['path']=='fallback' for t in x['cleanup']);counts['ambiguous_cleanup_candidates']+=any(any(len(c['matching_ids'])!=1 for c in t['actual']['candidates'])for t in x['cleanup'])
  cases.append({'case':row['case'],'first_available':bool(x['full_rank'] and x['full_rank'][0]['eventful']),'target':x['target'],'exact':x['exact_eos'],'decision_ids':x['decision_ids'],'first_rank':x['full_rank'][0].get('rank') if x['full_rank'] else None,'first_margin':x['full_rank'][0].get('margin') if x['full_rank'] else None,'chosen':x['prep'][0]['chosen']['sha']if x['prep'] else None,'selected_ids':x['prep'][0]['selected_ids']if x['prep'] else None,'actual_top_candidate_ids':[t['actual']['candidates'][0]['matching_ids'] if t['actual']['candidates'] else [] for t in x['cleanup']]})
 for a,b in itertools.combinations(rows,2):
  x,y=a['row'],b['row']
  if not (x['distributions'] and y['distributions'] and x['distributions'][0]['eventful'] and y['distributions'][0]['eventful']):continue
  alias['joint_eventful']+=1
  same=(len(x['distributions'])==len(y['distributions']) and all(u[k]==v[k]for u,v in zip(x['distributions'],y['distributions'])for k in ('read','score_sha')))
  if same:
   alias['complete_read_score']+=1;alias['cross_target']+=x['target']!=y['target'];alias['all_physical_equal']+=x['physical_windows']==y['physical_windows']
 return {'counts':dict(counts),'aliases':dict(alias),'cases':cases}
def arm_report(native,trace):
 rows=read(native);tr=read(trace);start=next(x for x in rows if x['stage']=='start');su=next((x for x in rows if x['stage']=='summary'),None)
 waves={}
 for t in [x for x in rows if x['stage']=='train']:
  w=t['wave']; tt=[x for x in tr if x['wave']==w];imp=[x for x in tt if x['stage']=='imprint'];reg=[x for x in tt if x['stage']=='trace_register'];ends=[x for x in tt if x['stage']=='train_end'];assert len(ends)==1 and len(imp)==len(reg)
  waves[str(w)]={'family':t['family'],'ticks':t['ticks'],'actual_updated':sum(x['updated']for x in t['credits']),'native_scored':t['receipt']['spiking_mesh_winner_tokens'],'writes':len(imp),'creates':sum(x['created']for x in imp),'ambiguous_register':sum(x['after']=='ambiguous' for x in reg),'new_conflicts':sum(x['before']=='unique' and x['after']=='ambiguous'for x in reg),'duplicate_dense_writes':sum(bool(x['exact_dense_duplicates'])for x in imp),'trace_statuses':ends[0]['trace_statuses'],'bank':ends[0]['bank'],'W_sha':t['after']['W'],'source_keys':ends[0]['source_keys']}
 rr={}
 for label in ('initial','after_A360','after_B120'):
  vals=[x for x in rows if x['stage']=='free' and x['label']==label]
  if vals:rr[label]=group(vals)|{'restore':any(x['stage']=='restore' and x['label']==label and x['exact'] for x in rows)}
 return {'seed':start['seed'],'panel':start['panel'],'arm':tr[0]['arm'] if tr else None,'status':su['status'] if su else 'partial','summary':su,'waves':waves,'groups':rr}
print(json.dumps(arm_report(*sys.argv[1:]),indent=2,allow_nan=False))
