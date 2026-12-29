"""Audit canonical alias transfer with raw literal/editor-independent scope."""
import argparse,base64,gzip,hashlib,json,math,statistics
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from alias_ledger import Ground,Ledger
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
 r=read(path);s=r[0];t=r[-1];req(s['stage']=='start'and s['mode']==mode and s['seed']==3013,'exact cohort')
 cases={c['key']:c for c in s['cases']};decl={c['source_id']:c for c in s['source_declaration']};req(len(cases)==52,'source inventory')
 ledger=Ledger([Ground(**g)for g in s['ground_records']]);req(ledger.resolve('Ash')is None and ledger.resolve('Leo')is None,'independent ambiguous and unknown ground refusal')
 anchor=next((x for x in r if x['stage']=='initial_anchor'),None)
 if anchor:req(anchor['body']['owner']==s['owner'] and sha(json.dumps(anchor['body'],sort_keys=True,separators=(',',':'),allow_nan=False).encode())==anchor['sha256'],'exact initial anchor')
 with (gzip.open(path,'rb')if path.suffix=='.gz'else path.open('rb'))as f: rawsha=hashlib.file_digest(f,'sha256').hexdigest()
 if t.get('status')!='COMPLETE':return {'status':'NOT_QUALIFIED','terminal':t,'stages':Counter(x['stage']for x in r),'anchor':anchor['sha256']if anchor else None,'raw_sha256':rawsha}
 train=[x for x in r if x['stage']=='training'];writes=[x for x in r if x['stage']=='scoped_ca3_write'];native=[x for x in r if x['stage']=='ca3_write'];traces=[x for x in r if x['stage']=='scoped_native_trace'];credits=[x for x in r if x['stage']=='native_pair_credit'];wr=[x for x in r if x['stage']=='writer']
 req(len(train)==3 and len(writes)==len(native)==len(traces)==len(credits)==96 and len(wr)==192,'complete balanced train schedule')
 req(all(len(x['lessons'])==32 and x['physical_ticks']==320 and x['expected_positions']==64 and len(set(x['lessons']))==16 for x in train),'physical equal wave budget')
 keys={};counts=Counter();tracestatus=Counter()
 for w,n,t0,c in zip(writes,native,traces,credits):
  k=w['source'];case=cases[k];want=case['response_ids']+[50256]
  req(case['split']=='train' and not k.startswith('alias-') and w['row']==n['selected']==t0['row'] and k==n['key']==t0['source'] and w['input_stimulus_ids']==n['stimulus_ids'] and w['training_response_content_ids']==n['response_content_ids'] and t0['actual_training_target_ids']==want,'native write+trace source/teacher join, no held aliases')
  req([x['target_token_id']for x in c['actual']]==want and [x['prefix_ids']for x in c['actual']]==[[],want[:1]],'actual native teacher content+correct-prefix EOS')
  req(w['row']not in keys or keys[w['row']]==w['key'],'cross-source row alias')
  keys[w['row']]=w['key'];counts[w['admission']]+=1;tracestatus[t0['status']]+=1;verify(n)
 req(len(keys)==8 and all(ledger.resolve(k[-1])is not None for k in keys.values()),'8 role×observed ground rows')
 for c,v0,v1 in zip(credits,wr[::2],wr[1::2]):
  req(c['lesson_id']==v0['lesson_id']==v1['lesson_id'] and [v0['receipt']['position'],v1['receipt']['position']]==[0,1] and [v0['receipt']['target'],v1['receipt']['target']]==[x['target_token_id']for x in c['actual']],'exact writer-to-teacher credit lineage')
 wave=0;dosage=defaultdict(Counter)
 for x in r:
  if x['stage']=='wave_begin':wave=x['wave']
  if x['stage']=='context_transport':
   dosage[wave]['total']+=1;dosage[wave]['applied']+=int(x['applied']);req(not x['authority_created']and not x['execution_permitted'],'non-authority training transport')
 req((not dosage if mode!='canonical_context'else sum(d['total']for d in dosage.values())==192),'training native transport inventory')
 by={};panels={};ac={x['key']:x for x in r if x['stage']=='authority_check'}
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
   if z['tag']in ('negative','selected-revoked'):req(not sel and not aps and not any(x['applied']for x in trans),'negative/revoked source authority refused')
   if mode=='canonical_context':
    req(len(trans)==len(dc)==len(z['ranks']),'context physical distribution count')
    for x,d in zip(trans,dc):
     req(x['actual_transmitted']==d['presented']['sha256'] and not x['authority_created'] and not x['execution_permitted'],'actual context arrives in native physical input')
   else:req(not trans,'disabled transport')
   if z['tag']=='partner-revoked':req(not any(x['applied']for x in trans),'revoked partner cannot transport')
  if z['tag']=='alias':
   a=ac[z['key']];req(a['selected']==[x['row']for x in sel],'actual selected authority receipt')
   rawkey=a['raw_key'];occ=next(x for x in decl[z['key']]['occurrences']if x['role']==case['source_role']);req(rawkey[-1]==occ['literal'] and case['prompt'].encode()[occ['start']:occ['end']].decode()==rawkey[-1],'raw literal never rewritten')
   if sel:
    rowkey=keys[sel[0]['row']];req(rowkey[:3]==rawkey[:3] and (rowkey[-1]==rawkey[-1]if mode=='literal'else ledger.resolve(rowkey[-1])==ledger.resolve(rawkey[-1]) and a['canonical_key'][-1]==ledger.resolve(rawkey[-1])),'actual canonical/raw row lineage')
   if mode!='literal':req(len(sel)==1 and a['eligible']==[sel[0]['row']] and a['apical'] and all(j==sel[0]['row']for j in a['apical']),'canonical exact selected and unique apical')
  first=z['ranks'][0];panels[k]={'exact':z['exact'],'first_eventful':first['eventful'],'first_correct':bool(expected and first['eventful']and first['winner']==expected[0]),'first_winner':first.get('winner'),'first_rank':first.get('rank'),'first_margin':first.get('margin'),'learned_eos':raw['learned_eos'],'ticks':raw['physical_ticks'],'authority':bool(sel),'unique_trace':bool(aps)and all(x['trace_status']=='unique'for x in aps),'row':sel[0]['row']if sel else None,'applied':sum(x['applied']for x in trans),'decisions':raw['decision_ids'],'feature':first['feature_sha256'],'score':first['score_f32_sha256'],'presented':dc[0]['presented']['sha256']}
 req(Counter(k[0]for k in panels)=={'stock-initial':16,'post-A':24,'alias':24,'negative':4,'selected-revoked':1,'partner-revoked':1},'complete test inventory')
 for family in ('selected','partner','both'):
  p={k[1]:x for k,x in panels.items()if k[0]=='alias' and k[1].startswith('alias-'+family+'-')};req(len(p)==8,'complete alias role panel')
  by[family]={'count':len(p),'exact':sum(x['exact']for x in p.values()),'first_correct':sum(x['first_correct']for x in p.values()),'first_eventful':sum(x['first_eventful']for x in p.values()),'learned_eos':sum(x['learned_eos']for x in p.values()),'authority':sum(x['authority']for x in p.values()),'unique_trace':sum(x['unique_trace']for x in p.values()),'applied':sum(x['applied']for x in p.values()),'same_A_feature':sum(x['feature']==panels['post-A',k[len('alias-'+family+'-'):]]['feature']for k,x in p.items()),'newly_exact_eventful_wrong':sum(x['exact'] and panels['stock-initial',k]['first_eventful'] and not panels['stock-initial',k]['exact']for k,x in p.items()if('stock-initial',k)in panels),'cases':p}
 wave_states=[x for x in r if x['stage']=='scoped_wave_summary'];teacher={w:{'bank_sha':wave_states[w-1]['bank_digest'],'sidecar_sha':wave_states[w-1]['sidecar_digest'],'W_sha':wr[w*64-1]['receipt']['w_after'],'scored':train[w-1]['scored']}for w in (1,2,3)}
 return {'status':t['status'],'anchor':anchor['sha256'],'raw_sha256':rawsha,'terminal':t,'train_ticks':sum(x['physical_ticks']for x in train),'teacher_positions':len(wr),'scored_updates':sum(x['scored']for x in train),'train_applied_by_wave':dosage,'writes':counts,'trace_status':tracestatus,'source_keys':keys,'teacher_by_wave':teacher,'eval_ticks':sum(x['ticks']for x in panels.values()),'free':len(panels),'results':by,'negative':{k[1]:v for k,v in panels.items()if k[0]in ('negative','selected-revoked','partner-revoked')}}
def main():
 p=argparse.ArgumentParser();p.add_argument('directory',type=Path);a=p.parse_args();out={}
 for mode in ('literal','canonical','canonical_context'):
  paths=[a.directory/(mode+'.jsonl.gz'),a.directory/(mode+'.jsonl')];path=next((x for x in paths if x.exists()),None)
  if path is not None:out[mode]=audit(path,mode)
 print(json.dumps({'paired_anchor':len(out)==3 and len({x['anchor']for x in out.values()})==1,'arms':out},indent=2,allow_nan=False))
if __name__=='__main__':main()
