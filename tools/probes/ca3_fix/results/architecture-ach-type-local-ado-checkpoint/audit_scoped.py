"""Count only complete factual per-owner matched scopes, never join across owners."""
import json,gzip,collections,statistics,hashlib
from pathlib import Path
p=Path(__file__).parent;out={}
for seed in (2237,2239):
 tag=f'{seed}-color';n=list(map(json.loads,gzip.open(p/f'{tag}-main.jsonl.gz','rt')))
 assert n[0]['runtime']=='c91c016ec8b575663ba53bac8a9e4cf8255dbcddfa8ef65fb87a01170051691a'
 h=next(z for z in n if z['stage']=='historical_comparison');assert h['exact']==h['n']==32
 gates=[z['exact']for z in n if z['stage']=='train_gate'];assert len(gates)==8 and all(g['credit'] and all(g['after_fields'][k] for k in ('clock','W','bank','ach'))for g in gates)
 base=[z for z in n if z['stage']=='free'];assert len(base)==32 and all(z['label']=='after_training'for z in base)
 assert sum(z['stage']=='state_restore'and z['exact']for z in n)==2
 scopes={(z['ctx'],int(k)):v for z in n if z['stage']=='retry_scope'for k,v in z['groups'].items()}
 expected={(a,b):ids for (a,b),ids in scopes.items()if seed==2239 or a==0};assert len(expected)==(2 if seed==2237 else 3)
 allowed=[];groups=[]
 for (ctx,best),ids in expected.items():
  rr=[]
  for mode in ('local_best','local_opposite','uniform_budget','global25'):
   subset=[z for z in n if z['stage']=='retry'and (z['ctx'],z['best'],z['mode'])==(ctx,best,mode)]
   assert len(subset)==len(ids) and {z['case']for z in subset}==set(ids) and all(z['same_context_cue'] for z in subset)
   intervention=next(z for z in n if z['stage']=='retry_intervention'and(z['ctx'],z['best'],z['mode'])==(ctx,best,mode))
   restore=next(z for z in n if z['stage']=='retry_restore'and(z['ctx'],z['best'],z['mode'])==(ctx,best,mode));assert restore['exact']
   q={'ctx':ctx,'best':best,'mode':mode,'n':len(subset),'available':sum(z['row']['full_rank'][0]['eventful']for z in subset),'exact':sum(z['row']['exact_eos']for z in subset),'dose':intervention['actual_drop']}
   groups.append(q);rr.append(q);allowed+=subset
  d=[z['dose']for z in rr if z['mode']!='global25'];assert max(d)-min(d)<1e-6
 excluded=[z for z in n if z['stage']=='retry'and(z['ctx'],z['best'])not in expected]
 if seed==2239:assert n[-1]['status']=='complete' and not excluded;guard=(p/f'{tag}-terminal-guard.log').read_text();assert 'exit 0'in guard
 else:assert n[-1]['stage']!='summary' and all(z['ctx']==1 for z in excluded);guard=(p/f'{tag}-interrupted-guard.log').read_text();assert 'exit -15'in guard
 tr=[z for z in n if z['stage']=='train'];assert len(tr)==8
 out[tag]={'free':len(base)+len(allowed),'eval_ticks':sum(z['row']['physical_ticks']for z in base+allowed),'train_ticks':sum(z['ticks']for z in tr),'updates':sum(z['updates']for z in tr),'groups':groups,'excluded_partial_high_retry_rows':len(excluded),'guard':guard,'historical':h,'all_first_panel_owner_restores_exact':True,'scope':'complete all four modalities in low context only; original high excluded'if seed==2237 else 'complete terminal acquisition and all groups'}
print(json.dumps(out,indent=2))
