"""Audit actual same-B-owner replay, with no claims on incomplete arms."""
import argparse,base64,gzip,hashlib,json,math,statistics
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from audit_fresh import verify,req
def read(p):
 with (gzip.open(p,'rt')if p.suffix=='.gz'else p.open())as f:
  for l in f:
   try:yield json.loads(l)
   except json.JSONDecodeError:break
def one(p):
 raw=list(read(p));s=raw[0];req(s['stage']=='start'and s['seed']==3281,'fixed exposed cohort')
 source={c['key']:c for c in s['cases']}
 anchor=next((x for x in raw if x['stage']=='replay_anchor'),None)
 term=raw[-1]
 native=[x for x in raw if x['stage']=='training' and 'replay_arm' not in x]
 baseline=[x for x in raw if x['stage']=='panel' and 'replay_arm' not in x]
 def audit_panel(zs,owner):
  data=defaultdict(list)
  for z in zs:
   verify(z['events']);want=z['expected'];rr=z['ranks'];first=rr[0];res=z['actual'];req(z['owner_after']==owner,'exact free restore')
   for r0,receipt in zip(rr,z['receipts']):
    b=base64.b64decode(r0['score_f32_b64'],validate=True);v=np.frombuffer(b,dtype='<f4');req(len(v)==50257 and np.isfinite(v).all() and hashlib.sha256(b).hexdigest()==r0['score_f32_sha256'],'actual full score hash')
    if r0['eventful']:req(int(v.argmax())==r0['winner']==receipt['argmax'],'actual native full winner')
   if want:req(z['exact']==(res['decision_ids']==want and res['learned_eos'] and res['eventless_decisions']==0 and res['observed_output'].strip()==source[z['key']]['response']),'native exact+EOS')
   sel=[x for x in z['scoped']if x['stage']=='scoped_selected_row'and x['authority']];aps=[x for x in z['scoped']if x['stage']=='scoped_apical'and x['row']is not None]
   if z['tag']=='negative':req(not sel and not aps,'negative authority')
   cat='first_eventless'if not first['eventful']else 'first_EOS'if first['winner']==50256 and want else 'wrong_first'if want and first['winner']!=want[0]else 'exact'if z['exact']else 'STOP_eventless'if len(rr)>1 and not rr[1]['eventful']else 'STOP_eventful_wrong'
   data[z['tag']].append(dict(key=z['key'],split=z['split'],category=cat,eventful=first['eventful'],exact=z['exact'],ticks=res['physical_ticks']))
  return {tag:{split:dict(n=len(v),exact=sum(x['exact']is True for x in v),eventful=sum(x['eventful']for x in v),categories=Counter(x['category']for x in v),cases=v)for split in sorted(set(x['split']for x in xs))if(v:=[x for x in xs if x['split']==split])}for tag,xs in data.items()}
 result=dict(status=term.get('status','PARTIAL')if term['stage']=='terminal'else'PARTIAL',anchor=anchor,baseline_train_ticks=sum(x['physical_ticks']for x in native),baseline_sll=sum(x['scored']for x in native),baseline_free=len(baseline),baseline_free_ticks=sum(x['actual']['physical_ticks']for x in baseline),baseline_prefix=sum(x['stage']=='teacher_prefix'and 'replay_arm'not in x for x in raw),arms={})
 if anchor:
  req(len(anchor['source'])==32 and all('train-' in k for k in anchor['source']) and anchor['clock']==1920 and anchor['W']=='416e809801c17a7fe13485ab41059d7babfef5f5559b153468a41432c04907df','actual post-B phase-null fit inventory')
  zs=[z for z in baseline if z.get('credit_arm')=='phase_capped' and z['tag'] in ('final-A','final-B','negative')]
  result['baseline_sections']=audit_panel(zs,anchor['owner'])
 for arm in ('replay_none','replay_sham','replay_null'):
  start=next((x for x in raw if x['stage']=='replay_start'and x['arm']==arm),None)
  if start is None:continue
  rows=[x for x in raw if x.get('replay_arm')==arm];rest=next((x for x in raw if x['stage']=='replay_restored'and x['arm']==arm),None);t=next((x for x in rows if x['stage']=='replay_terminal'),None)
  req(anchor and start['owner']==anchor['owner'] and start['clock']==1920,'same acquired B anchor')
  if rest:req(rest['owner']==anchor['owner']and rest['clock']==1920,'same acquired B restore')
  if not t or not rest:
   result['arms'][arm]=dict(status='PARTIAL',stages=Counter(x['stage']for x in rows));continue
  train=[x for x in rows if x['stage']=='training'];live=[x for x in rows if x['stage']=='live_W'];wr=[x for x in rows if x['stage']=='writer']
  req(len(train)==1 and train[0]['physical_ticks']==320 and len(live)==len(wr)==64 and all('train-' in k for k in train[0]['lessons']),'one exact native B replay wave')
  for x,y in zip(live,wr):
   z=y['receipt'];req(x['lesson_id']==z['lesson_id']and x['position']==z['position'] and x['target']==z['target'] and x['scored']==z['scored'] and x['w_before']==z['w_before'] and x['w_after']==z['w_after'] and abs(x['applied_native_norm']-z['w_applied'])<=1e-6,'actual local W lineage')
   if x['scored']:
    req(x['update_read_norm']<=x['read_norm']*(1+1e-6) and x['error_norm']<=x['original_error_norm']*(1+1e-6) and x['old_reference_margin_after']>=-2e-5,'bounded actual error/read/margin')
    if x['role']!='STOP'or arm=='replay_none':req(x['applied_native_norm']==0 and x['w_before']==x['w_after'],'no W write on inactive phase')
    if arm=='replay_null':req(x['protected_component_norm']<1e-5,'static train onset null')
  panels=[x for x in rows if x['stage']=='panel'];req(Counter(z['tag']for z in panels)=={'final-A':24,'final-B':24,'negative':3},'complete free A/B')
  d=audit_panel(panels,t['owner']);q=[x for x in live if x['scored']and x['role']=='STOP']
  result['arms'][arm]=dict(status='COMPLETE',terminal=t,sections=d,train_ticks=train[0]['physical_ticks'],SLL=train[0]['scored'],free=len(panels),free_ticks=sum(z['actual']['physical_ticks']for z in panels),STOP_scored=len(q),actual_W_dose=sum(x['applied_native_norm']for x in live),max_null_component=max((x['protected_component_norm']for x in q),default=0),min_reserve=min(x['old_reference_margin_after']for x in live if x['scored']),projected_score_change_bound=sum(x['projected_score_change_bound']for x in q))
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('path',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();a.out.write_text(json.dumps(one(a.path),indent=2,allow_nan=False))
