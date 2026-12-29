"""Actual completed panel receipts even if the bounded fresh run stops before terminal."""
import argparse,base64,json,hashlib,collections,statistics
from pathlib import Path
import numpy as np
from audit_fresh import verify,req
def main():
 p=argparse.ArgumentParser();p.add_argument('path',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 rows=[];tail=b''
 with a.path.open('rb') as f:
  for line in f:
   try:rows.append(json.loads(line))
   except json.JSONDecodeError:tail=line;break
 s=rows[0];req(s['seed']==3151,'fixed fresh cohort')
 cases={c['key']:c for c in s['cases']};anchor=next(x for x in rows if x['stage']=='same_owner_anchor')
 d={}
 for arm in s['credit_arms']:
  arm_start=next((x for x in rows if x['stage']=='arm_start'and x['arm']==arm),None)
  if arm_start is None:continue
  req(arm_start['owner']==anchor['owner']and arm_start['sidecar']==anchor['sidecar'],'same exact acquired pre-B state')
  q=[x for x in rows if x.get('credit_arm')==arm];pans=[r for r in q if r['stage']=='panel'];by=collections.defaultdict(list);pins=set()
  for z in pans:
   verify(z['events']);want=z['expected'];first=z['ranks'][0];raw=z['actual'];pins.add(z['owner_after'])
   for rr,receipt in zip(z['ranks'],z['receipts']):
    b=base64.b64decode(rr['score_f32_b64'],validate=True);v=np.frombuffer(b,dtype='<f4');req(len(v)==50257 and np.isfinite(v).all()and hashlib.sha256(b).hexdigest()==rr['score_f32_sha256'],'native full score')
    if rr['eventful']:req(int(v.argmax())==rr['winner']==receipt['argmax'],'actual native winner')
   if want:req(z['exact']==(raw['decision_ids']==want and raw['learned_eos']and raw['eventless_decisions']==0 and raw['observed_output'].strip()==cases[z['key']]['response']),'native exact+EOS')
   sel=[x for x in z['scoped']if x['stage']=='scoped_selected_row'and x['authority']]
   if z['tag']=='negative':req(not sel,'negative source authority')
   by[z['tag'],z['split']].append(dict(key=z['key'],exact=z['exact'],eventful=first['eventful'],winner=first['winner']if first['eventful']else None))
  req(len(pins)<=1,'same actual read-only panel owner')
  live=[x for x in q if x['stage']=='live_W'];sc=[x for x in live if x['scored']]
  if arm=='slack_compensated':req(all(r['old_reference_margin_after']>=-2e-5 for r in sc),'actual rounded static floor')
  d[arm]=dict(panel_owner=next(iter(pins),None),panels={tag+'-'+split:dict(n=len(v),exact=sum(x['exact']is True for x in v),eventful=sum(x['eventful']for x in v),cases=v)for(tag,split),v in by.items()},actual_live_positions=len(live),scored=len(sc),applied_norm=sum(r['applied_native_norm']for r in sc),actual_margin_min=min((x.get('old_reference_margin_after',0.)for x in sc),default=None),completed_waves=sum(x['stage']=='training'for x in q),teacher_prefix=sum(x['stage']=='teacher_prefix'for x in q),arm_terminal=next((x for x in q if x['stage']=='arm_terminal'),None),restore=next((x for x in rows if x['stage']=='arm_restored'and x['arm']==arm),None))
 a.out.write_text(json.dumps(dict(seed=s['seed'],same_owner_anchor=anchor,arms=d,terminal=rows[-1]if rows[-1]['stage']=='terminal'else None,partial_tail_bytes=len(tail)),indent=2,allow_nan=False))
 print({k:{'panels':{p:{t:v for t,v in q.items()if t!='cases'}for p,q in x['panels'].items()},'completed_waves':x['completed_waves'],'teacher_prefix':x['teacher_prefix'],'armed_terminal':x['arm_terminal'] is not None}for k,x in d.items()})
if __name__=='__main__':main()
