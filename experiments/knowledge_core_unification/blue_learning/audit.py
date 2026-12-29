"""Audit actual paired acquisition, raw native scores and write/teacher provenance."""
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
 r=read(path);s=r[0];t=r[-1];req(s['stage']=='start'and s['mode']==mode and s['seed']==3013 and s['source']=='87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71','exact cohort')
 cases={c['key']:c for c in s['cases']};anchor=next((x for x in r if x['stage']=='initial_anchor'),None)
 if anchor:req(anchor['body']['owner']==s['owner'] and sha(json.dumps(anchor['body'],sort_keys=True,separators=(',',':'),allow_nan=False).encode())==anchor['sha256'],'exact initial anchor')
 if t.get('status')!='COMPLETE':return {'status':'NOT_QUALIFIED','terminal':t,'stages':Counter(x['stage']for x in r),'anchor':anchor['sha256']if anchor else None}
 train=[x for x in r if x['stage']=='training'];writes=[x for x in r if x['stage']=='scoped_ca3_write'];native=[x for x in r if x['stage']=='ca3_write'];traces=[x for x in r if x['stage']=='scoped_native_trace'];credits=[x for x in r if x['stage']=='native_pair_credit'];wr=[x for x in r if x['stage']=='writer']
 req(len(train)==3 and len(writes)==len(native)==len(traces)==len(credits)==96 and len(wr)==192,'complete balanced train schedule')
 req(all(len(x['lessons'])==32 and x['physical_ticks']==320 and x['expected_positions']==64 and all(n==2 for n in Counter(x['lessons']).values()) and len(set(x['lessons']))==16 for x in train),'physical equal wave budget')
 keys={};counts=Counter();tracestatus=Counter()
 for w,n,t0,c in zip(writes,native,traces,credits):
  k=w['source'];case=cases[k];want=case['response_ids']+[50256]
  req(case['split']=='train' and w['row']==n['selected']==t0['row'] and k==n['key']==t0['source'] and w['input_stimulus_ids']==n['stimulus_ids'] and w['training_response_content_ids']==n['response_content_ids'] and t0['actual_training_target_ids']==want,'native write+trace source/teacher join')
  req([x['target_token_id']for x in c['actual']]==want and [x['prefix_ids']for x in c['actual']]==[[],want[:1]],'actual native teacher name+correct-prefix EOS')
  req(w['row']not in keys or keys[w['row']]==w['key'],'cross-source row alias')
  keys[w['row']]=w['key'];counts[w['admission']]+=1;tracestatus[t0['status']]+=1;verify(n)
 req(len(keys)==len({tuple(x)for x in keys.values()})==8,'one stable row per typed source')
 for c,v0,v1 in zip(credits,wr[::2],wr[1::2]):
  req(c['lesson_id']==v0['lesson_id']==v1['lesson_id'] and [v0['receipt']['position'],v1['receipt']['position']]==[0,1] and [v0['receipt']['target'],v1['receipt']['target']]==[x['target_token_id']for x in c['actual']],'exact writer-to-teacher credit lineage')
 wave=0;dosage=defaultdict(Counter)
 for x in r:
  if x['stage']=='wave_begin':wave=x['wave']
  if x['stage']=='context_transport':
   dosage[wave]['total']+=1;dosage[wave]['applied']+=int(x['applied']);req(not x['authority_created']and not x['execution_permitted'],'non-authority training transport')
   if x['applied']:req(x['angle']==.125 and x['selected_row'] is not None,'applied qualified transport')
   else:req(x['angle']==0 and x['native_mesh']==x['transported_mesh'],'no-op transport')
 req((not dosage if mode=='off'else sum(d['total']for d in dosage.values())==192),'training native transport inventory')
 ac={x['key']:x for x in r if x['stage']=='authority_check'};panels={};source_groups=defaultdict(list)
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
   req(z['owner_after']==t['final_owner'],'evaluation rollback')
   if z['tag']=='negative':req(not sel and not aps and not any(x['applied']for x in trans),'negative source authority refused')
   if mode!='off':
    req(len(trans)==len(dc)==len(z['ranks']),'context physical distribution count')
    for x,d in zip(trans,dc):
     req(x['actual_transmitted']==d['presented']['sha256'] and not x['authority_created'] and not x['execution_permitted'],'actual context arrives in native physical input')
   else:req(not trans,'disabled transport')
  authority=(z['tag']=='post-A' and len(sel)==1 and len(ac[z['key']]['eligible'])==1 and ac[z['key']]['eligible']==[sel[0]['row']] and bool(aps) and all(x['row']==sel[0]['row']and x['trace_status']=='unique'for x in aps))
  first=z['ranks'][0]
  if z['tag']=='post-A':
   b=next(e for e in z['scoped']if e['stage']=='scoped_query_begin');source_groups[tuple(b['key'])].append({'feature':first['feature_sha256'],'score':first['score_f32_sha256'],'transmission':dc[0]['presented']['sha256'],'eventful':first['eventful']})
  panels[k]={'exact':z['exact'],'first_eventful':first['eventful'],'first_correct':bool(expected and first['eventful']and first['winner']==expected[0]),'first_winner':first.get('winner'),'first_rank':first.get('rank'),'first_margin':first.get('margin'),'learned_eos':raw['learned_eos'],'ticks':raw['physical_ticks'],'authority':authority,'transmission_applied':sum(x['applied']for x in trans),'decisions':raw['decision_ids'],'feature':first['feature_sha256'],'score':first['score_f32_sha256']}
 req(Counter(k[0]for k in panels)=={'stock-initial':16,'post-A':24,'negative':3},'complete test inventory')
 by={}
 for split in ('train','heldout'):
  p={k[1]:x for k,x in panels.items()if k[0]=='post-A' and cases[k[1]]['split']==split};groups=defaultdict(list)
  for k,x in p.items():groups[k.replace('-giver-','-PAIR-').replace('-receiver-','-PAIR-')].append(x)
  req(all(len(g)==2 for g in groups.values()),'complete paired roles')
  by[split]={'count':len(p),'exact':sum(x['exact']for x in p.values()),'first_correct':sum(x['first_correct']for x in p.values()),'first_eventful':sum(x['first_eventful']for x in p.values()),'learned_eos':sum(x['learned_eos']for x in p.values()),'authority':sum(x['authority']for x in p.values()),'applied':sum(x['transmission_applied']for x in p.values()),'joint_role_pairs':sum(all(x['exact']for x in g)for g in groups.values()),'joint_pairs':len(groups),'first_eventful_margin_median':statistics.median(v) if (v:=[x['first_margin']for x in p.values()if x['first_eventful']])else None,'initial_eventful_wrong':sum(panels['stock-initial',k]['first_eventful'] and not panels['stock-initial',k]['exact']for k in p if ('stock-initial',k)in panels),'newly_exact_eventful_wrong':sum(x['exact'] and panels['stock-initial',k]['first_eventful'] and not panels['stock-initial',k]['exact']for k,x in p.items()if ('stock-initial',k)in panels),'cases':p}
 with (gzip.open(path,'rb')if path.suffix=='.gz'else path.open('rb'))as f: rawsha=hashlib.file_digest(f,'sha256').hexdigest()
 teacher={}
 wave_states=[x for x in r if x['stage']=='scoped_wave_summary']
 for w in (1,2,3):
  cc=[x['actual']for x in credits if x['wave']==w]
  teacher[w]={'name_eventful':sum(x[0]['mesh_event_available']for x in cc),'STOP_eventful':sum(x[1]['mesh_event_available']for x in cc),'name_eventful_correct_before_update':sum(x[0]['mesh_event_available'] and x[0]['predicted_before_update']==x[0]['target_token_id']for x in cc),'STOP_eventful_correct_before_update':sum(x[1]['mesh_event_available'] and x[1]['predicted_before_update']==50256 for x in cc),'SLL_scored':train[w-1]['scored'],'bank_sha':wave_states[w-1]['bank_digest'],'sidecar_sha':wave_states[w-1]['sidecar_digest'],'W_sha':wr[w*64-1]['receipt']['w_after']}
 req(len(source_groups)==8 and all(len(v)==3 for v in source_groups.values()),'actual stable row triplets')
 groups={str(k):{**{f:len({z[f]for z in v})for f in ('feature','score','transmission')},'eventful':sum(z['eventful']for z in v)}for k,v in source_groups.items()}
 return {'status':'COMPLETE','source_triplets':groups,'distinct_eventful_triplets':sum(v['eventful']==3 and v['feature']==v['score']==v['transmission']==3 for v in groups.values()),'negative':{k[1]:v for k,v in panels.items()if k[0]=='negative'},'teacher_by_wave':teacher,'anchor':anchor['sha256'],'raw_sha256':rawsha,'terminal':t,'train_ticks':sum(x['physical_ticks']for x in train),'teacher_positions':len(wr),'scored_updates':sum(x['scored']for x in train),'train_applied_by_wave':dosage,'writes':counts,'trace_status':tracestatus,'source_keys':keys,'eval_ticks':sum(x['ticks']for x in panels.values()),'free':len(panels),'results':by,'initial':{k[1]:v for k,v in panels.items()if k[0]=='stock-initial'}}
def main():
 p=argparse.ArgumentParser();p.add_argument('directory',type=Path);a=p.parse_args();out={}
 for mode in ('off','context','sham'):
  paths=[a.directory/(mode+'.jsonl.gz'),a.directory/(mode+'.jsonl')];path=next(x for x in paths if x.exists());out[mode]=audit(path,mode)
 paired=all(x['status']=='COMPLETE'for x in out.values())and len({x['anchor']for x in out.values()})==1
 gate=paired and out['context']['results']['heldout']['newly_exact_eventful_wrong']>max(out[m]['results']['heldout']['newly_exact_eventful_wrong']for m in ('off','sham')) and out['context']['results']['heldout']['joint_role_pairs']>max(out[m]['results']['heldout']['joint_role_pairs']for m in ('off','sham'))and all(all(x['results'][sp]['authority']==x['results'][sp]['count']for sp in ('train','heldout'))for x in out.values())
 cold_wave_equal=paired and len({(x['teacher_by_wave'][1]['bank_sha'],x['teacher_by_wave'][1]['sidecar_sha'],x['teacher_by_wave'][1]['W_sha'])for x in out.values()})==1
 print(json.dumps({'paired_anchor':paired,'cold_wave_owner_components_equal':cold_wave_equal,'context_semantic_gate':gate and cold_wave_equal,'modes':out},indent=2,allow_nan=False))
if __name__=='__main__':main()
