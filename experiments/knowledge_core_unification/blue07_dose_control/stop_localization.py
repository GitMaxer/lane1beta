"""Actual failed 3281 free STOP and associated training STOP receipt attribution."""
import json,base64,hashlib,collections,statistics,sys
from pathlib import Path
import numpy as np
def req(v,m):
 if not v:raise RuntimeError(m)
def main(p,out):
 arms=collections.defaultdict(dict);train=collections.defaultdict(list);truth={}
 for l in p.open():
  r=json.loads(l)
  if r['stage']=='start':truth={x['key']:x for x in r['cases']}
  if r['stage']=='panel' and r.get('tag')=='final-B':arms[r['credit_arm']][r['key']]=r
  if r['stage']=='live_W' and r['role']=='STOP':
   k=r['lesson_id'].split('-',2)[2]; req(k in truth,'actual teacher source');
   train[(r['credit_arm'],truth[k]['response'])].append(r)
 failure=[]
 for k,r in arms['phase_capped'].items():
  if r['exact']:continue
  rows={}
  for arm,case in arms.items():
   r0=case[k]
   r1=r0['ranks'];last=r1[-1]
   if len(r1)==2 and r1[0]['winner']==r0['expected'][0] and last['eventful']:
    b=base64.b64decode(last['score_f32_b64'],validate=True);v=np.frombuffer(b,dtype='<f4');req(len(v)==50257 and hashlib.sha256(b).hexdigest()==last['score_f32_sha256'],'native full score')
    rows[arm]=dict(eos_minus_content=float(v[50256]-v[r0['expected'][0]]),rank=last['rank'],winner=last['winner'],first_target_EOS_margin=r1[0]['target_eos_margin'])
   else:rows[arm]=dict(qualified_stop=False,first_winner=r1[0]['winner'],first_eventful=r1[0]['eventful'])
  failure.append(dict(key=k,content=truth[k]['response'],matched_free=rows))
 budgets={f'{a}/{c}':dict(positions=len(z),scored=sum(x['scored'] for x in z),applied=sum(x['applied_native_norm']for x in z))for (a,c),z in train.items()}
 out.write_text(json.dumps(dict(failure=failure,train_stop_dose=budgets),indent=2,allow_nan=False))
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
