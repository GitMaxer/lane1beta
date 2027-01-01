"""FIT-only detached feasibility from exact Y539 actual source-owned rows.
No native write, no new physical receipt, no held inspection/selection."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from experiments.knowledge_core_unification.yellow.y466.capture import norm_delta
from experiments.knowledge_core_unification.yellow.y477.local_margin import solve
from ziwago.organism.trainer_handoff import data_sha256

def run(path,out):
 x=json.loads(path.read_bytes());p=torch.load(path.with_suffix('.weights_local.pt'),weights_only=False,map_location='cpu');A,B,D=p['A'],p['B'],p['D'];assert data_sha256(D)==x['base_D_sha'];stock=norm_delta(B,A);used=norm_delta(D,A);cap=stock-used;assert cap>0;target={r['case_id']:r['decision_ids'][0] for r in x['fit'].get('D_joint',x['fit']['D_committed'])['report']['rows'] if r['completed_correct']};assert len(target)==4;ev={}
 def add(scope,ident,rows):
  rr=[r for r in rows if r['id']==ident];tt=target[ident];assert rr and rr[0]['position']==0
  W=A if scope=='historical_A' else D
  for r in rr:
   full=torch.from_numpy(unpack(r['x']).copy())@W;assert data_sha256(full)==r['scores_sha'] and int(full.argmax())==r['winner']
  if not (rr[0]['event'] and rr[0]['native_eventful']):return False
  for r in rr:
   i=r['position'];event=r['event'] and r['native_eventful']
   if i==0:y=tt
   elif i==1 and event and rr[0]['selected']==tt:y=50256
   else:continue
   k=(scope,ident,i,r['x']['sha'],y);ev[k]=dict(scope=scope,id=ident,pos=i,row=r['x'],target=y,selected=r['selected'],score_sha=r['scores_sha'],actual_intended_prefix=(i==1),corrective_eos=(i==1 and r['selected']!=y))
  return True
 ok=True
 for c in x['original_fit']:
  ident=c['case']['id'];ok=add('current_lexical0',ident,c['read']['rows']) and ok
 for s in x['physical_attempts']:
  if 'fit_panel' not in s:ok=False;continue
  q=s['arms'][s['selected']]['typed_receipt'];assert q['status']=='qualified_online_support' and q['source_pin']==s['source_pin']
  for c in s['fit_panel']['rows']:
   ident=c['case']['id'];meas=c['arms']['measured'];assert meas['route']['meta']['receipt_sha']==q['native_sha'];ok=add('current_measured',ident,meas['read']['rows']) and ok
 for c in x['original_fit'][:2]:
  ident=c['case']['id'];ok=add('historical_A',ident,x['A_original_baseline']['rows']) and ok
 d=dict(seed=x['seed'],D_sha=data_sha256(D),stock_cap=stock,base_D_used=used,increment_cap=cap,scope='FIT-only variable preview carrier actual event rows, no held inspected, no native change',first_events_complete=ok,evidence=list(ev.values()))
 if not ok:d['status']='FIT_first_event_refused';out.write_text(json.dumps(d,indent=2));return d
 X=np.stack([unpack(e['row']).reshape(-1) for e in ev.values()]);Y=np.asarray([e['target'] for e in ev.values()],dtype='i8');sol=solve(D.numpy(),X,Y,cap=cap,qualified=True,margin=.02,audit_mode='cached',seed=x['seed']);d['solver']={k:v for k,v in vars(sol).items() if k!='candidate'};d['status']=sol.status
 if sol.status=='fit_only_candidate':
  C=D.clone();C[:,list(sol.columns)]=torch.from_numpy(sol.candidate.copy());n=norm_delta(C,D);total=norm_delta(C,A);m=[]
  for r,y in zip(X,Y,strict=True):
   score=torch.from_numpy(r.copy())@C;own=float(score[y]);score[y]=-torch.inf;m.append(own-float(score.max()))
  assert min(m)>=.02 and n<=cap+1e-8 and total<=stock+1e-8;d.update(actual_increment=n,total_A_norm=total,min_native_FP32_margin=min(m),candidate_sha=data_sha256(C));torch.save(dict(columns=list(sol.columns),candidate_columns=C[:,list(sol.columns)],D_sha=data_sha256(D),candidate_sha=data_sha256(C)),out.with_suffix('.candidate_local.pt'))
 out.write_text(json.dumps(d,indent=2,allow_nan=False));return d
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);d=run(a.archive,a.out);print({k:v for k,v in d.items() if k!='evidence'})
