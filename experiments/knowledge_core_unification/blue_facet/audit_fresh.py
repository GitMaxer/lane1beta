"""Audit six Blue03 native A/B arms from actual raw receipts; no new model fitting."""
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
def audit(path,kind,mode):
 r=read(path);s=r[0];t=r[-1];req(s['stage']=='start'and s['mode']==mode and s['seed']==3089 and s['source']=='87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71','exact cohort')
 req(s.get('typed_facet') and s.get('independent') and not s.get('scope_only'),'independent typed facet candidate')
 cases={c['key']:c for c in s['cases']};req(len(cases)==51,'source inventory')
 anchor=next((x for x in r if x['stage']=='initial_anchor'),None)
 if anchor:req(anchor['body']['owner']==s['owner'] and sha(json.dumps(anchor['body'],sort_keys=True,separators=(',',':'),allow_nan=False).encode())==anchor['sha256'],'exact initial anchor')
 complete=t.get('status')=='COMPLETE';a_fail=t.get('status')=='A_NOT_QUALIFIED'
 with (gzip.open(path,'rb')if path.suffix=='.gz'else path.open('rb'))as f: rawsha=hashlib.file_digest(f,'sha256').hexdigest()
 if not complete and not a_fail:return {'status':'NOT_QUALIFIED','terminal':t,'stages':Counter(x['stage']for x in r),'anchor':anchor['sha256']if anchor else None,'raw_sha256':rawsha}
 n=192 if complete else 96;waves=6 if complete else 3
 train=[x for x in r if x['stage']=='training'];writes=[x for x in r if x['stage']=='scoped_ca3_write'];native=[x for x in r if x['stage']=='ca3_write'];traces=[x for x in r if x['stage']=='scoped_native_trace'];credits=[x for x in r if x['stage']=='native_pair_credit'];wr=[x for x in r if x['stage']=='writer']
 req(len(train)==waves and len(writes)==len(native)==len(traces)==len(credits)==n and len(wr)==2*n,'complete balanced train schedule')
 req(all(len(x['lessons'])==32 and x['physical_ticks']==320 and x['expected_positions']==64 and all(n==2 for n in Counter(x['lessons']).values()) and len(set(x['lessons']))==16 for x in train),'physical equal wave budget')
 keys={};counts=defaultdict(Counter);tracestatus=defaultdict(Counter);sources=defaultdict(set)
 for w,nw,t0,c in zip(writes,native,traces,credits):
  k=w['source'];case=cases[k];want=case['response_ids']+[50256];phase='B'if k.startswith('B-')else'A'
  req(case['split']=='train' and w['row']==nw['selected']==t0['row'] and k==nw['key']==t0['source'] and w['input_stimulus_ids']==nw['stimulus_ids'] and w['training_response_content_ids']==nw['response_content_ids'] and t0['actual_training_target_ids']==want,'native write+trace source/teacher join')
  req([x['target_token_id']for x in c['actual']]==want and [x['prefix_ids']for x in c['actual']]==[[],want[:1]],'actual native teacher content+correct-prefix EOS')
  req((phase=='B')==(c['wave']>=4),'phase boundary')
  scope=w['key'][0];req(scope==('note_transfer_v1|badge_color'if kind!='same' and phase=='B'else'note_transfer_v1'),'actual observed scope')
  req(w['row']not in keys or keys[w['row']]==w['key'],'cross-source row alias')
  keys[w['row']]=w['key'];counts[phase][w['admission']]+=1;tracestatus[phase][t0['status']]+=1;sources[phase].add(w['row']);verify(nw)
 req(len(keys)==len({tuple(x)for x in keys.values()}), 'unique typed key per row')
 if complete:req(len(keys)==(8 if kind=='same'else 16),'actual expected typed row inventory')
 else:req(len(keys)==8,'A-only typed rows')
 req(not complete or (len(sources['A']&sources['B'])==(8 if kind=='same'else 0)),'actual row reuse across A/B')
 for c,v0,v1 in zip(credits,wr[::2],wr[1::2]):
  req(c['lesson_id']==v0['lesson_id']==v1['lesson_id'] and [v0['receipt']['position'],v1['receipt']['position']]==[0,1] and [v0['receipt']['target'],v1['receipt']['target']]==[x['target_token_id']for x in c['actual']],'exact writer-to-teacher credit lineage')
 wave=0;dosage=defaultdict(Counter)
 for x in r:
  if x['stage']=='wave_begin':wave=x['wave']
  if x['stage']=='context_transport':
   dosage[wave]['total']+=1;dosage[wave]['applied']+=int(x['applied']);req(not x['authority_created']and not x['execution_permitted'],'non-authority training transport')
   if x['applied']:req(x['angle']==.125 and x['selected_row'] is not None,'applied qualified transport')
   else:req(x['angle']==0 and x['native_mesh']==x['transported_mesh'],'no-op transport')
 req((not dosage if mode=='off'else sum(d['total']for d in dosage.values())==n*2),'training native transport inventory')
 ac={x['key']:x for x in r if x['stage']=='authority_check'};panels={}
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
  sel=[x for x in z['scoped']if x['stage']=='scoped_selected_row' and x['authority']];aps=[x for x in z['scoped']if x['stage']=='scoped_apical' and x['row']is not None];trans=[x for x in z['scoped']if x['stage']=='context_transport'];dc=[x for x in z['events']if x['stage']=='decoder_component']
  if z['tag']=='stock-initial':req(z['owner_after']==s['owner'] and not trans,'initial owner parity')
  else:
   if z['tag'].startswith('final-') or z['tag'] in ('negative','inference-crossover'):req(z['owner_after']==t['final_owner'],'evaluation rollback')
   if z['tag']=='W_A_crossover':req(z['owner_after']==next(x for x in r if x['stage']=='W_crossover')['owner_with_A_W'],'temporary old W owner rollback')
   if z['tag']=='negative':req(not sel and not aps and not any(x['applied']for x in trans),'negative source authority refused')
   if z['mode']!='off':
    req(len(trans)==len(dc)==len(z['ranks']),'context physical distribution count')
    for x,d in zip(trans,dc):
     req(x['actual_transmitted']==d['presented']['sha256'] and not x['authority_created'] and not x['execution_permitted'],'actual context arrives in native physical input')
   else:req(not trans,'disabled transport')
  if z['tag'].startswith('final-'):
   q=ac[z['key']];req(q['selected']==[x['row']for x in sel],'actual selected authority receipt')
   authority=len(sel)==1 and q['eligible']==[sel[0]['row']]
  else:authority=len(sel)==1
  unique=authority and bool(aps) and all(x['row']==sel[0]['row']and x['trace_status']=='unique'for x in aps)
  first=z['ranks'][0];panels[k]={'exact':z['exact'],'first_eventful':first['eventful'],'first_correct':bool(expected and first['eventful']and first['winner']==expected[0]),'first_winner':first.get('winner'),'first_rank':first.get('rank'),'first_margin':first.get('margin'),'learned_eos':raw['learned_eos'],'ticks':raw['physical_ticks'],'authority':authority,'unique_trace':unique,'trace_statuses':[x['trace_status']for x in z['scoped']if x['stage']=='scoped_apical'],'row':sel[0]['row']if sel else None,'transmission_applied':sum(x['applied']for x in trans),'decisions':raw['decision_ids'],'feature':first['feature_sha256'],'score':first['score_f32_sha256'],'presented':dc[0]['presented']['sha256']}
 req(Counter(k[0]for k in panels)==({'stock-initial':16,'post-A':24,'B-before-B':8,'final-A':24,'final-B':24,'negative':3,'inference-crossover':16,'W_A_crossover':16}if complete else{'stock-initial':16,'post-A':24}),'complete test inventory')
 by={}
 for tag in ('post-A','B-before-B','final-A','final-B'):
  if not any(k[0]==tag for k in panels):continue
  by[tag]={}
  for split in ('train','heldout'):
   p={k[1]:x for k,x in panels.items()if k[0]==tag and cases[k[1]]['split']==split}
   if not p:continue
   groups=defaultdict(list)
   for k,x in p.items():groups[k.replace('-giver-','-PAIR-').replace('-receiver-','-PAIR-')].append(x)
   req(all(len(g)==2 for g in groups.values()),'complete paired roles')
   by[tag][split]={'count':len(p),'exact':sum(x['exact']for x in p.values()),'first_correct':sum(x['first_correct']for x in p.values()),'first_eventful':sum(x['first_eventful']for x in p.values()),'learned_eos':sum(x['learned_eos']for x in p.values()),'authority':sum(x['authority']for x in p.values()),'unique_trace':sum(x['unique_trace']for x in p.values()),'applied':sum(x['transmission_applied']for x in p.values()),'joint_role_pairs':sum(all(x['exact']for x in g)for g in groups.values()),'joint_pairs':len(groups),'first_eventful_margin_median':statistics.median(v) if(v:=[x['first_margin']for x in p.values()if x['first_eventful']])else None,'cases':p}
 teacher={};wave_states=[x for x in r if x['stage']=='scoped_wave_summary']
 for w in range(1,waves+1):
  cc=[x['actual']for x in credits if x['wave']==w]
  teacher[w]={'name_eventful':sum(x[0]['mesh_event_available']for x in cc),'STOP_eventful':sum(x[1]['mesh_event_available']for x in cc),'content_eventful_correct_before_update':sum(x[0]['mesh_event_available'] and x[0]['predicted_before_update']==x[0]['target_token_id']for x in cc),'STOP_eventful_correct_before_update':sum(x[1]['mesh_event_available'] and x[1]['predicted_before_update']==50256 for x in cc),'SLL_scored':train[w-1]['scored'],'bank_sha':wave_states[w-1]['bank_digest'],'sidecar_sha':wave_states[w-1]['sidecar_digest'],'W_sha':wr[w*64-1]['receipt']['w_after']}
 comparison={}
 if complete:
  pairs=[(panels['final-A',k],panels['final-B','B-'+k])for k in cases if ('final-A',k)in panels]
  comparison={'paired_cases':len(pairs),'both_exact':sum(a['exact']and b['exact']for a,b in pairs),'same_row':sum(a['row']==b['row']for a,b in pairs),'same_feature':sum(a['feature']==b['feature']for a,b in pairs),'same_full_scores':sum(a['score']==b['score']for a,b in pairs),'same_presented':sum(a['presented']==b['presented']for a,b in pairs),'B_held_eventful_wrong_to_exact':sum(panels['B-before-B',k]['first_eventful'] and not panels['B-before-B',k]['exact'] and panels['final-B',k]['exact']for k in cases if ('B-before-B',k)in panels)}
  cross={}
  for tag in ('inference-crossover','W_A_crossover'):
   cross[tag]={}
   for phase in ('A','B'):
    vv=[(k,v)for (tg,k),v in panels.items()if tg==tag and (k.startswith('B-')==(phase=='B'))]
    pp=[panels['final-'+phase,k]for k,v in vv]
    cross[tag][phase]={'count':len(vv),'exact':sum(v['exact']for k,v in vv),'baseline_exact':sum(v['exact']for v in pp),'first_eventful':sum(v['first_eventful']for k,v in vv),'first_correct':sum(v['first_correct']for k,v in vv),'same_first_feature':sum(v['feature']==b['feature']for (_,v),b in zip(vv,pp)),'same_first_presented':sum(v['presented']==b['presented']for (_,v),b in zip(vv,pp)),'same_score':sum(v['score']==b['score']for (_,v),b in zip(vv,pp)),'cases':dict(vv)}
  comparison['crossovers']=cross

 return {'status':t['status'],'anchor':anchor['sha256'],'raw_sha256':rawsha,'terminal':t,'train_ticks':sum(x['physical_ticks']for x in train),'teacher_positions':len(wr),'scored_updates':sum(x['scored']for x in train),'teacher_by_wave':teacher,'train_applied_by_wave':dosage,'writes':counts,'trace_status':tracestatus,'source_keys':keys,'shared_rows':len(sources['A']&sources['B']),'eval_ticks':sum(x['ticks']for x in panels.values()),'free':len(panels),'results':by,'comparison':comparison,'negative':{k[1]:v for k,v in panels.items()if k[0]=='negative'}}
def main():
 p=argparse.ArgumentParser();p.add_argument('directory',type=Path);a=p.parse_args();out={}
 for kind in ('facet',):
  for mode in ('off','context'):
   paths=[a.directory/(mode+'.jsonl.gz'),a.directory/(mode+'.jsonl')]
   path=next((x for x in paths if x.exists()),None)
   if path is not None:out[kind+'-'+mode]=audit(path,kind,mode)
 print(json.dumps({'paired_anchor':len(out)==2 and len({x['anchor']for x in out.values()})==1,'arms':out},indent=2,allow_nan=False))
if __name__=='__main__':main()
