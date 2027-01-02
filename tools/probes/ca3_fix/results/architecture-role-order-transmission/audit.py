"""Actual analog->theta transmission localization. No recomputation of source cue."""
import json,gzip,sys
from pathlib import Path
import numpy as np
from collections import defaultdict
w=Path(sys.argv[1]);h=Path(__file__).parent.parent/'architecture-role-code-counterbalance-independent/results/original-main.jsonl.gz'
r=list(map(json.loads,(w/'original-main.jsonl').open()));hist=list(map(json.loads,gzip.open(h,'rt')))
assert r[-1]['status']=='complete' and 'exit 0' in (w/'original-guard.log').read_text()
assert r[0]==hist[0]
fr={(x['label'],x['case']):x for x in r if x['stage']=='free'};hf={(x['label'],x['case']):x for x in hist if x['stage']=='free'}
assert fr==hf and len(fr)==32
tr=[x for x in r if x['stage']=='train'];ht=[x for x in hist if x['stage']=='train']
assert len(tr)==len(ht)==3 and all(all(a[k]==b[k] for k in ('schedule','ticks','credits','mods','preps','updates')) and all(a[t][k]==b[t][k] for t in ('before','after') for k in ('W','bank','clock')) for a,b in zip(tr,ht))
assert all(r[-1]['owner'][k]==hist[-1]['owner'][k] for k in ('W','bank','clock'))
F={x['case']:x for x in r if x['stage']=='phase_first_read'};H={x['case']:x for x in hist if x['stage']=='phase_first_read'}
assert len(F)==16 and all({k:v for k,v in x.items() if k!='source_transmission'}==H[k] for k,x in F.items())
S={x['case']:x for x in r if x['stage']=='phase_teacher_stop'};HS={x['case']:x for x in hist if x['stage']=='phase_teacher_stop'}
assert S==HS and len(S)==16
cases={v['key']:v for v in r[0]['cases']}
source={};groups=defaultdict(list)
for k,z in F.items():
 groups[cases[k]['pair']].append(k)
 pre=fr['after_training',k]['preps'];assert len(pre)==1
 rec=[x for x in z['source_transmission'] if x['source_ids']==cases[k]['ids'] and x['transmitted']['sha']==pre[0]['raw_sha']]
 assert len(rec)>=1
 # If multiple full-prompt calls exist, require identical vector train and event trace.
 assert all(x['analog']==rec[0]['analog'] and x['actual_encoding']==rec[0]['actual_encoding'] and x['transmitted']==rec[0]['transmitted'] for x in rec)
 source[k]=rec[0]
def sim(a,b):
 x,y=np.array(a),np.array(b);d=np.linalg.norm(x)*np.linalg.norm(y)
 return float(x@y/d) if d>0 else None
rows=[]
for g,ks in groups.items():
 assert len(ks)==2 and len({cases[k]['target'] for k in ks})==2
 a,b=ks;u,v=source[a],source[b];f1,f2=F[a],F[b]
 row={'pair':g,'split':cases[a]['split'],'cases':ks,'ordered_BPE_distinct':u['source_ids']!=v['source_ids'],'same_multiset':sorted(u['source_ids'])==sorted(v['source_ids']),'analog_equal':u['analog']['sha']==v['analog']['sha'],'analog_cos':sim(u['analog']['vector'],v['analog']['vector']),'analog_l2':float(np.linalg.norm(np.array(u['analog']['vector'])-np.array(v['analog']['vector']))),'event_hash_equal':u['actual_encoding']['events_sha']==v['actual_encoding']['events_sha'],'event_counts':[u['actual_encoding']['event_count'],v['actual_encoding']['event_count']],'transmitted_equal':u['transmitted']['sha']==v['transmitted']['sha'],'actual_query_equal':f1['cue']['components']['q_vec']['sha']==f2['cue']['components']['q_vec']['sha'],'actual_mesh_equal':f1['cue']['transmitted']['sha']==f2['cue']['transmitted']['sha'],'actual_decoder_equal':f1['feature_sha']==f2['feature_sha']}
 def moments(ids):
  m={}
  for i,t in enumerate(ids):
   n,s=m.get(t,(0,0));m[t]=(n+1,s+i)
  return m
 row['same_per_token_count_and_position_sum']=moments(u['source_ids'])==moments(v['source_ids'])
 row['clauses']=[]
 # Native calls in chronological code order; keep exact content IDs, even when another caller keyed the same tensor.
 aa=[x for x in f1['source_transmission'] if x['source_ids']!=u['source_ids']]
 bb=[x for x in f2['source_transmission'] if x['source_ids']!=v['source_ids']]
 for j,(x,y) in enumerate(zip(aa,bb)):
  row['clauses'].append({'call':j,'source_ids':[x['source_ids'],y['source_ids']],'same_multiset':sorted(x['source_ids'])==sorted(y['source_ids']),'analog_equal':x['analog']['sha']==y['analog']['sha'],'analog_l2':float(np.linalg.norm(np.array(x['analog']['vector'])-np.array(y['analog']['vector']))),'event_equal':x['actual_encoding']['events_sha']==y['actual_encoding']['events_sha'],'transmitted_equal':x['transmitted']['sha']==y['transmitted']['sha']})
 row['extra_source_call_counts']=[len(aa),len(bb)];rows.append(row)
print(json.dumps({'scope':'exact prior-native raw32, features and STOP16; actual source encoding', 'historical_whole_train_digest_exact':all(a[t]['digest']==b[t]['digest'] for a,b in zip(tr,ht) for t in ('before','after')), 'counts':{k:sum(z[k] for z in rows) for k in ('ordered_BPE_distinct','same_multiset','same_per_token_count_and_position_sum','analog_equal','event_hash_equal','transmitted_equal','actual_query_equal','actual_mesh_equal','actual_decoder_equal')},'rows':rows,'free':len(fr),'eval_ticks':sum(x['row']['physical_ticks'] for x in fr.values())+sum(x['physical_ticks'] for x in S.values()),'train_ticks':sum(x['ticks'] for x in tr),'updates':sum(x['updates'] for x in tr)},indent=2,allow_nan=False))
