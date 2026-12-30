"""Audit genuine within-key location context: actual source, spike scores, EOS."""
import argparse,base64,gzip,hashlib,json,math,statistics
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
def req(v,m):
 if not v:raise RuntimeError(m)
def sha(x):return hashlib.sha256(x).hexdigest()
def verify(x):
 if isinstance(x,dict):
  if set(x)=={'shape','dtype','sha256','b64'}:
   b=base64.b64decode(x['b64'],validate=True);a=np.frombuffer(b,dtype=np.dtype(x['dtype']))
   req(sha(b)==x['sha256'] and a.size==math.prod(x['shape']) and np.isfinite(a).all(),'actual tensor integrity')
  else:
   for v in x.values():verify(v)
 elif isinstance(x,list):
  for v in x:verify(v)
def read(p):
 with (gzip.open(p,'rt')if p.suffix=='.gz'else p.open())as f:return [json.loads(l)for l in f]
def audit(path,mode):
 r=read(path);s=r[0];t=r[-1];req(s['stage']=='start'and s['mode']==mode and s['seed']==3079,'same prospective native cohort')
 cases={c['key']:c for c in s['cases']};locations={c['source_id']:c for c in s['context_declaration']};req(len(cases)==51 and len(locations)==48,'source inventory')
 anchor=next((x for x in r if x['stage']=='initial_anchor'),None)
 if anchor:req(anchor['body']['owner']==s['owner'] and sha(json.dumps(anchor['body'],sort_keys=True,separators=(',',':'),allow_nan=False).encode())==anchor['sha256'],'exact initial anchor')
 with (gzip.open(path,'rb')if path.suffix=='.gz'else path.open('rb'))as f: rawsha=hashlib.file_digest(f,'sha256').hexdigest()
 if t.get('status')!='COMPLETE':return {'status':'NOT_QUALIFIED','terminal':t,'stages':Counter(x['stage']for x in r),'anchor':anchor['sha256']if anchor else None,'raw_sha256':rawsha}
 train=[x for x in r if x['stage']=='training'];writes=[x for x in r if x['stage']=='scoped_ca3_write'];native=[x for x in r if x['stage']=='ca3_write'];traces=[x for x in r if x['stage']=='scoped_native_trace'];credits=[x for x in r if x['stage']=='native_pair_credit'];wr=[x for x in r if x['stage']=='writer']
 req(len(train)==3 and len(writes)==len(native)==len(traces)==len(credits)==96 and len(wr)==192,'complete balanced train schedule')
 req(all(len(x['lessons'])==32 and x['physical_ticks']==320 and x['expected_positions']==64 and len(set(x['lessons']))==32 for x in train),'physical equal wave budget')
 keys={};counts=Counter();tracestatus=Counter();targets=defaultdict(set)
 for w,n,t0,c in zip(writes,native,traces,credits):
  k=w['source'];case=cases[k];want=case['response_ids']+[50256]
  req(case['split']=='train' and w['row']==n['selected']==t0['row'] and k==n['key']==t0['source'] and w['input_stimulus_ids']==n['stimulus_ids'] and w['training_response_content_ids']==n['response_content_ids'] and t0['actual_training_target_ids']==want,'native write+trace source/teacher join')
  req([x['target_token_id']for x in c['actual']]==want and [x['prefix_ids']for x in c['actual']]==[[],want[:1]],'actual native teacher content+correct-prefix EOS')
  req(w['row']not in keys or keys[w['row']]==w['key'],'cross-source row alias')
  keys[w['row']]=w['key'];counts[w['admission']]+=1;tracestatus[t0['status']]+=1;targets[w['row']].add(want[0]);verify(n)
 req(len(keys)==8 and all(len(v)==2 for v in targets.values()),'same role row contains two distinct correct location codes')
 def capture(c):
  l=locations[c['source']];case=cases[c['source']];raw=case['prompt'].encode()
  req(raw[l['start']:l['end']].decode()==l['literal']==c['observed_literal'] and sha(raw)==c['raw_sha256'] and all(i in case['prompt_ids']for i in c['actual_context_ids']) and not c['authority_created']and not c['execution_permitted'],'actual observed location span and receipt')
  req(c['transport_literal']==(l['literal']if mode=='context'else ('north'if l['literal']=='south'else'south')),'fixed matched context exchange')
 wave=0;dosage=defaultdict(Counter)
 for x in r:
  if x['stage']=='wave_begin':wave=x['wave']
  if x['stage']=='event_context_capture':capture(x);dosage[wave]['captures']+=1
  if x['stage']=='context_transport':
   dosage[wave]['total']+=1;dosage[wave]['applied']+=int(x['applied']);req(not x['authority_created']and not x['execution_permitted'],'non-authority training transport')
   if x['applied']:req(x['angle']==.125 and x['selected_row'] is not None,'applied qualified transport')
   else:req(x['angle']==0 and x['native_mesh']==x['transported_mesh'],'no-op transport')
 req((not dosage if mode=='off'else sum(d['total']for d in dosage.values())==192),'training native transport inventory')
 by={};panels={};source_groups=defaultdict(list)
 ac={x['key']:x for x in r if x['stage']=='authority_check'}
 for z in r:
  if z['stage']!='panel':continue
  k=(z['tag'],z['key']);req(k not in panels,'unique panel case');verify(z['events']);raw=z['actual'];ticks=[e for e in z['events']if e['stage']=='physical'];req(len(ticks)==raw['physical_ticks']and len(z['ranks'])==len(z['receipts']),'actual tick and decision inventory')
  for row,receipt in zip(z['ranks'],z['receipts']):
   b=base64.b64decode(row['score_f32_b64'],validate=True);v=np.frombuffer(b,dtype='<f4');req(len(v)==50257 and np.isfinite(v).all() and sha(b)==row['score_f32_sha256'],'actual full score SHA')
   if row['eventful']:
    req(int(v.argmax())==row['winner']==receipt['argmax'],'actual native full winner')
    if row['target']is not None:req(1+int(np.sum(v>v[row['target']]))==row['rank'],'actual native full rank')
  case=cases[z['key']];expected=case['response_ids']+[50256]if case['response']else []
  if expected:req(z['exact']==(raw['decision_ids']==expected and raw['learned_eos'] and raw['eventless_decisions']==0 and raw['observed_output'].strip()==case['response']),'native exact EOS')
  sel=[x for x in z['scoped']if x['stage']=='scoped_selected_row' and x['authority']];aps=[x for x in z['scoped']if x['stage']=='scoped_apical' and x['row']is not None];trans=[x for x in z['scoped']if x['stage']=='context_transport'];dc=[x for x in z['events']if x['stage']=='decoder_component'];captures=[x for x in z['scoped']if x['stage']=='event_context_capture']
  for c in captures:capture(c)
  if z['tag']=='stock-initial':req(z['owner_after']==s['owner'] and not trans,'initial owner parity')
  else:
   req(z['owner_after']==t['final_owner'],'evaluation rollback')
   if z['tag']=='negative':req(not sel and not aps and not any(x['applied']for x in trans),'negative source authority refused')
   if mode!='off':
    req(len(trans)==len(dc)==len(z['ranks']),'context physical distribution count')
    for x,d in zip(trans,dc):
     req(x['actual_transmitted']==d['presented']['sha256'] and not x['authority_created'] and not x['execution_permitted'],'actual context arrives in native physical input')
   else:req(not trans,'disabled transport')
   if z['tag']=='context-revoked':req(not any(x['applied']for x in trans),'revoked event location cannot transport')
  if z['tag']=='post-A':req(ac[z['key']]['selected']==[x['row']for x in sel],'actual selected authority receipt')
  first=z['ranks'][0];panels[k]={'exact':z['exact'],'first_eventful':first['eventful'],'first_correct':bool(expected and first['eventful']and first['winner']==expected[0]),'first_winner':first.get('winner'),'first_rank':first.get('rank'),'first_margin':first.get('margin'),'learned_eos':raw['learned_eos'],'ticks':raw['physical_ticks'],'authority':bool(sel),'unique_trace':bool(aps)and all(x['trace_status']=='unique'for x in aps),'trace_statuses':[x['trace_status']for x in z['scoped']if x['stage']=='scoped_apical'],'row':sel[0]['row']if sel else None,'applied':sum(x['applied']for x in trans),'decisions':raw['decision_ids'],'feature':first['feature_sha256'],'score':first['score_f32_sha256'],'presented':dc[0]['presented']['sha256']}
 req(Counter(k[0]for k in panels)=={'stock-initial':16,'post-A':48,'negative':3,'context-revoked':1},'complete test inventory')
 for split in ('train','heldout'):
  p={k[1]:x for k,x in panels.items()if k[0]=='post-A' and cases[k[1]]['split']==split};groups=defaultdict(list)
  for k,x in p.items():groups[k.replace('-north-','-place-').replace('-south-','-place-')].append(x)
  req(all(len(g)==2 for g in groups.values()),'complete paired same-role opposite locations')
  by[split]={'count':len(p),'exact':sum(x['exact']for x in p.values()),'first_correct':sum(x['first_correct']for x in p.values()),'first_eventful':sum(x['first_eventful']for x in p.values()),'learned_eos':sum(x['learned_eos']for x in p.values()),'authority':sum(x['authority']for x in p.values()),'unique_trace':sum(x['unique_trace']for x in p.values()),'applied':sum(x['applied']for x in p.values()),'joint_location_pairs':sum(all(x['exact']for x in g)for g in groups.values()),'location_pairs':len(groups),'same_first_winner_pairs':sum(g[0]['first_eventful'] and g[1]['first_eventful'] and g[0]['first_winner']==g[1]['first_winner'] for g in groups.values()),'distinct_presented_pairs':sum(len({x['presented']for x in g})==2 for g in groups.values()),'distinct_eventful_feature_pairs':sum(all(x['first_eventful']for x in g)and len({x['feature']for x in g})==2 for g in groups.values()),'same_selected_row_pairs':sum(g[0]['row'] is not None and g[0]['row']==g[1]['row']for g in groups.values()),'newly_exact_eventful_wrong':sum(x['exact'] and panels['stock-initial',k]['first_eventful'] and not panels['stock-initial',k]['exact']for k,x in p.items()if('stock-initial',k)in panels),'cases':p}
 return {'status':t['status'],'anchor':anchor['sha256'],'raw_sha256':rawsha,'terminal':t,'train_ticks':sum(x['physical_ticks']for x in train),'teacher_positions':len(wr),'scored_updates':sum(x['scored']for x in train),'train_applied_by_wave':dosage,'writes':counts,'trace_status':tracestatus,'source_keys':keys,'eval_ticks':sum(x['ticks']for x in panels.values()),'free':len(panels),'results':by,'negative':{k[1]:v for k,v in panels.items()if k[0]in ('negative','context-revoked')}}
def main():
 p=argparse.ArgumentParser();p.add_argument('directory',type=Path);a=p.parse_args();out={}
 for mode in ('off','context','swapped'):
  paths=[a.directory/(mode+'.jsonl.gz'),a.directory/(mode+'.jsonl')];path=next((x for x in paths if x.exists()),None)
  if path is not None:out[mode]=audit(path,mode)
 print(json.dumps({'paired_anchor':len(out)==3 and len({x['anchor']for x in out.values()})==1,'arms':out},indent=2,allow_nan=False))
if __name__=='__main__':main()
