"""Independent actual source/row/physical/full-score crossover audit."""
import argparse,base64,gzip,hashlib,json,math
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
def req(v,m):
 if not v:raise RuntimeError(m)
def sha(x):return hashlib.sha256(x).hexdigest()
def unpack(t):
 b=base64.b64decode(t['b64'],validate=True);a=np.frombuffer(b,dtype=np.dtype(t['dtype']))
 req(sha(b)==t['sha256']and a.size==math.prod(t['shape'])and np.all(np.isfinite(a)),"actual tensor receipt integrity");return a
def verify(d):
 if isinstance(d,dict):
  if set(d)=={'shape','dtype','sha256','b64'}:unpack(d)
  else:
   for x in d.values():verify(x)
 elif isinstance(d,list):
  for x in d:verify(x)
def read(p):
 with (gzip.open(p,'rt')if p.suffix=='.gz'else p.open())as f:return list(map(json.loads,f))
p=argparse.ArgumentParser();p.add_argument('raw',type=Path);a=p.parse_args()
r=read(a.raw);req(r[0]['stage']=='start'and r[0]['seed']==2947 and r[0]['source']=='87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71','exact cohort')
if r[-1].get('status')!='MECHANICAL_COMPLETE':
 print(json.dumps({'status':'NOT_QUALIFIED','terminal':r[-1],'stage_counts':Counter(x['stage']for x in r)},indent=2));raise SystemExit(0)
start=r[0];term=r[-1];trained=next(x for x in r if x['stage']=='trained_owner');cases={x['key']:x for x in start['cases']}
writes=[x for x in r if x['stage']=='scoped_ca3_write'];native=[x for x in r if x['stage']=='ca3_write'];traces=[x for x in r if x['stage']=='scoped_native_trace'];train=[x for x in r if x['stage']=='training'];req(len(writes)==len(native)==len(traces)==4 and len(train)==1 and train[0]['physical_ticks']==40 and train[0]['expected_positions']==8,'actual four lessons')
keys={}
for w,n,t in zip(writes,native,traces):
 req(w['row']==n['selected']==t['row']and w['source']==n['key']==t['source']and w['admission']=='APPEND'and t['status']=='unique','actual write/trace lineage')
 req(w['input_stimulus_ids']==n['stimulus_ids'] and w['training_response_content_ids']==n['response_content_ids'],'actual native writer source/teacher join')
 verify(n);keys[w['row']]=tuple(w['key'])
req(len(keys)==len(set(keys.values()))==4 and trained['sidecar']==writes[-1]['side_after'],'actual four source keys')
anchor=next(x for x in r if x['stage']=='initial_anchor');req(anchor['body']['owner']==start['owner']and sha(json.dumps(anchor['body'],sort_keys=True,separators=(',',':'),allow_nan=False).encode())==anchor['sha256'],'exact stock anchor')
panels={};observations={}
for z in r:
 if z['stage']!='panel':continue
 k=(z['tag'],z['mode'],z['key']);req(k not in panels,'duplicate actual panel');panels[k]=z;verify(z['events'])
 raw=z['actual'];ticks=[e for e in z['events']if e['stage']=='physical'];req(len(ticks)==raw['physical_ticks']and len(z['ranks'])==len(z['receipts']),'actual tick and decision inventory')
 req(all(e['tick']==e['before']+1 for e in ticks),'actual single ticks')
 for row,receipt in zip(z['ranks'],z['receipts']):
  b=base64.b64decode(row['score_f32_b64'],validate=True);v=np.frombuffer(b,dtype='<f4')
  req(len(v)==50257 and np.isfinite(v).all()and sha(b)==row['score_f32_sha256'],'actual full score bytes')
  if row['eventful']:
   req(int(v.argmax())==row['winner']==receipt['argmax'],'actual native full winner')
   if row['target']is not None:req(1+int(np.sum(v>v[row['target']]))==row['rank'],'actual native rank')
 expected=cases[z['key']]['response_ids']+[50256]if cases[z['key']]['response']is not None else []
 if expected:req(z['exact']==(raw['decision_ids']==expected and raw['learned_eos']and raw['eventless_decisions']==0 and raw['observed_output'].strip()==cases[z['key']]['response']),'native exact EOS')
 sel=[x for x in z['scoped']if x['stage']=='scoped_selected_row'and x['authority']]
 aps=[x for x in z['scoped']if x['stage']=='scoped_apical'and x['row']is not None]
 clean=[x for x in z['scoped']if x['stage']=='scoped_cleanup'];beg=[x for x in z['scoped']if x['stage']=='scoped_query_begin']
 trans=[x for x in z['scoped']if x['stage']=='context_transport'];dc=[x for x in z['events']if x['stage']=='decoder_component']
 selected=sel[0]['row']if len(sel)==1 else None
 if z['tag']in ('off-reference','off-repeat'):
  req(z['owner_after']==start['owner']and not trans,'pristine')
 else:req(z['owner_after']==trained['owner']and z['sidecar_after']==trained['sidecar'],'same trained owner+rows')
 expected_authority=z['tag']in ('known','known-off-repeat','partner-revoked')
 if expected_authority:
  req(len(sel)==1 and aps and len(beg)==1 and tuple(beg[0]['key'])==keys[selected]and all(x['row']==selected and x['trace_status']=='unique'for x in aps),'unchanged explicit authority/trace')
 else:req(not sel and not aps,'false authority')
 if z['mode']in ('context','sham'):
  req(len(trans)==len(dc)==len(z['ranks']),'one actual context record per native distribution')
  for t,d in zip(trans,dc):
   req(t['actual_transmitted']==d['presented']['sha256'],'actual temporal-transmitted input reaches native presented tensor')
   req(not t['authority_created']and not t['execution_permitted'],'no context authority')
   if t['applied']:req(expected_authority and z['tag']=='known'and t['angle']==.125 and t['selected_row']==selected,'bounded applied actual source')
   else:req(t['native_mesh']==t['transported_mesh']and t['angle']==0,'exact no-op fallback')
 else:req(not trans,'off installs no extra transport')
 if z['tag']in ('unsupported','selected-revoked','partner-revoked'):req(not any(x['applied']for x in trans),'unqualified context')
 first=z['ranks'][0];first_dc=dc[0];prep=next(x for x in z['events']if x['stage']=='selected_query')
 geo=[x['geometry']for x in clean if x['geometry']is not None]
 obs={'row':selected,'apical':len(aps),'eventful':first['eventful'],'winner':first.get('winner'),'exact':z['exact'],'natural_eos':raw['learned_eos'],'ticks':raw['physical_ticks'],'ctx_residual':geo[0]['context_residual']if geo else None,'stable_q':prep['q']['sha256'],'native_mesh':trans[0]['native_mesh']if trans else None,'transported_mesh':trans[0]['transported_mesh']if trans else None,'transmitted':first_dc['presented']['sha256'],'ctx_applied':trans[0]['applied']if trans else False,'ctx_reason':trans[0]['reason']if trans else 'off','feature':first['feature_sha256'],'score':first['score_f32_sha256'],'feature_sequence':[x['feature_sha256']for x in z['ranks']],'first_physical_frames':[e['mesh']['sha256']for e in ticks if e['position']==0], 'prep_frames':[e['mesh']['sha256']for e in ticks if e['prep']]}
 observations[k]=obs
req(Counter(z['tag']for z in panels.values())=={'off-reference':2,'off-repeat':2,'known':36,'unsupported':21,'known-off-repeat':12,'partner-revoked':3,'selected-revoked':9},'complete actual panel inventory')
req(term['owner']==trained['owner']and term['sidecar']==trained['sidecar']and term['W']==trained['W']and term['clock']==40 and not term['release_permitted'],'terminal same owner')
def same(panel0,panel1):
 return all(panel0[x]==panel1[x]for x in ('actual','ranks','receipts','events','owner_after','sidecar_after'))
for key in [k[2]for k in panels if k[:2]==('known','off')]:
 req(same(panels['known','off',key],panels['known-off-repeat','off',key]),'off replay exact after transport')
for k in [x for x in panels if x[0]in ('unsupported','partner-revoked','selected-revoked') and x[1]=='off']:
 for mode in ('context','sham'):req(same(panels[k],panels[k[0],mode,k[2]]),'exact negative/no-context fallback')
known_keys=[k[2]for k in panels if k[:2]==('known','off')]
same_addresses=0;same_prep=0
for key in known_keys:
 values=[observations['known',m,key]for m in ('off','context','sham')]
 req(len({v['row']for v in values})==1 and len({v['stable_q']for v in values})==1,'stable address changed')
 req(all(v['prep_frames']==values[0]['prep_frames']for v in values),'physical prefill changed')
 same_addresses+=1;same_prep+=1
with (gzip.open(a.raw,'rb')if a.raw.suffix=='.gz'else a.raw.open('rb'))as f: raw_digest=sha(f.read())
out={'status':'MECHANICAL_COMPLETE','initial_anchor':anchor['sha256'],'full_raw_sha':raw_digest,'train_ticks':40,'eval_ticks':sum(z['actual']['physical_ticks']for z in panels.values()),'native_free':len(panels),'stable_address_and_prefill_equal':same_addresses,'off_repeat_exact':12,'negative_fallback_exact':2*(7+3+1),'modes':{}}
for m in ('off','context','sham'):
 vals=[observations['known',m,k]for k in known_keys];by=defaultdict(list)
 for v in vals:by[v['row']].append(v)
 req(len(by)==4 and all(len(v)==3 for v in by.values()),'four actual stable context triplets')
 group={}
 for row,vs in by.items():
  group[row]={f:len({v[f]for v in vs})for f in ('ctx_residual','stable_q','native_mesh','transported_mesh','transmitted','feature','score')}
  group[row]['eventful']=sum(v['eventful']for v in vs);group[row]['first_physical_frame_sequences']=len({tuple(v['first_physical_frames'])for v in vs})
 out['modes'][m]={'known_eventful':sum(v['eventful']for v in vals),'known_exact':sum(v['exact'] for v in vals),'learned_eos':sum(v['natural_eos']for v in vals),'applied':sum(v['ctx_applied']for v in vals),'key_triplets':group,'full_distinct_eventful_triplets':sum(v['eventful']==3 and v['feature']==3 and v['score']==3 for v in group.values()),'case_observations':dict(zip(known_keys,vals))}
out['context_specific_gate']=out['modes']['context']['full_distinct_eventful_triplets']==4 and out['modes']['context']['full_distinct_eventful_triplets']>out['modes']['sham']['full_distinct_eventful_triplets']
print(json.dumps(out,indent=2,allow_nan=False))
