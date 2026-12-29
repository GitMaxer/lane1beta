"""Audit preserved native facts, full score vectors, and local credit receipts."""
import argparse,base64,gzip,hashlib,json,math,statistics
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from audit_fresh import verify,req
def read(p):
 with (gzip.open(p,'rt')if p.suffix=='.gz'else p.open()) as f:return [json.loads(x)for x in f]
def results(path):
 r=read(path);s=r[0];t=r[-1];req(s['stage']=='start'and s['seed']==3089 and s['mode']=='off','fixed actual cohort')
 req(t['stage']=='terminal','incomplete raw')
 arm=s['credit_arm'];alignment=next(x for x in r if x['stage']=='initial_anchor');a=next((x for x in r if x['stage']=='A_qualified'),None)
 if t['status']!='COMPLETE':return dict(status=t['status'],terminal=t,anchor=alignment['sha256'],A=a)
 q=next(x for x in r if x['stage']=='protection_span');delta=next(x for x in r if x['stage']=='actual_terminal_W_delta')
 req(len(q['source'])==32 and all(k.startswith('train-')for k,p in q['source']) and not q['heldout_fit'],'train-only fit')
 training=[x for x in r if x['stage']=='training'];native=[x for x in r if x['stage']=='native_pair_credit'];wr=[x for x in r if x['stage']=='writer']
 req(len(training)==6 and len(native)==192 and len(wr)==384 and sum(x['physical_ticks']for x in training)==1920,'actual native chronology')
 live=[x for x in r if x['stage']=='live_W'];req(len(live)==192,'exact B writer positions')
 for x,y in zip(live,wr[192:]):
  z=y['receipt'];req(x['lesson_id']==z['lesson_id'] and x['target']==z['target'] and x['position']==z['position'] and x['scored']==z['scored'] and x['w_before']==z['w_before'] and x['w_after']==z['w_after'],'actual W receipt lineage')
  req(abs(x['applied_native_norm']-z['w_applied'])<=1e-6,'actual applied W norm')
  if x['scored']:
   req(x['ratio']<=1.000001 and x['arm']==arm,'non-amplifying native W candidate')
   if arm=='protected':req(x['protected_component_norm']<=1e-5,'protected direction leakage')
   if arm!='stock':req(abs(x['requested_native_norm']-x['protected_requested_norm'])<=2e-5,'actual local norm sham/projection')
   else:req(x['actual_input_sha']==x['candidate_sha'],'stock input identical')
 panels=[x for x in r if x['stage']=='panel'];req(Counter(x['tag']for x in panels)=={'stock-initial':16,'post-A':24,'B-before-B':8,'final-A':24,'final-B':24,'negative':3},'fixed panel inventory')
 data={}
 for x in panels:
  verify(x['events']);want=x['expected'];raw=x['actual'];ticks=[e for e in x['events']if e['stage']=='physical'];req(len(ticks)==raw['physical_ticks'],'native physics')
  for row,receipt in zip(x['ranks'],x['receipts']):
   b=base64.b64decode(row['score_f32_b64'],validate=True);v=np.frombuffer(b,dtype='<f4');req(len(v)==50257 and np.isfinite(v).all() and hashlib.sha256(b).hexdigest()==row['score_f32_sha256'],'native full score')
   if row['eventful']:req(int(v.argmax())==row['winner']==receipt['argmax'],'actual native winner')
  if x['tag'].startswith('final-') or x['tag']=='negative':req(x['owner_after']==t['final_owner'],'same owner restored')
  if want:req(x['exact']==(raw['decision_ids']==want and raw['learned_eos'] and raw['eventless_decisions']==0 and raw['observed_output'].strip()==next(c['response']for c in s['cases']if c['key']==x['key'])),'native exact')
  phase=x['tag'];split=x['split'];first=x['ranks'][0];cat='first_eventless'if not first['eventful']else 'wrong_first'if want and first['winner']!=want[0]else 'exact'if x['exact']else 'STOP_eventless'if len(x['ranks'])>1 and not x['ranks'][1]['eventful']else 'STOP_eventful_wrong'
  sel=[z for z in x['scoped']if z['stage']=='scoped_selected_row'and z['authority']]
  aps=[z for z in x['scoped']if z['stage']=='scoped_apical'and z['row']is not None]
  if phase=='negative':req(not sel and not aps,'negative authority')
  data.setdefault(phase,{}).setdefault(split,[]).append(dict(key=x['key'],exact=x['exact'],category=cat,eventful=first['eventful'],authority=len(sel)==1,trace=len(sel)==1 and bool(aps)and all(z['row']==sel[0]['row']and z['trace_status']=='unique'for z in aps),ticks=raw['physical_ticks']))
 teacher=[x for x in r if x['stage']=='teacher_prefix'];failures=[x for x in r if x['stage']=='teacher_prefix_failure']
 tf={}
 for x in teacher:
  z=x['actual'];req(x['owner_after']==t['final_owner'] and z['token_count']==1 and z['termination']['position']==1,'teacher prefix genuine position')
  q0=z['token_rank_trace'][0];stop=z['termination'];req(q0['candidate_count']==50257 and stop['available'],'teacher actual full score inventory')
  tf.setdefault(x['split'],[]).append(dict(key=x['key'],first_correct=q0['correct_top1'],first_eventful=q0['mesh_event_available'],STOP_eventful=stop['decision_available'],STOP_exact=stop['correct'],category='STOP_eventless'if not stop['decision_available']else'computed_STOP_exact'if stop['correct']else'STOP_eventful_wrong',ticks=z['measured_physical_ticks']))
 summary={phase:{split:dict(n=len(xs),exact=sum(x['exact'] is True for x in xs),first_eventful=sum(x['eventful']for x in xs),authority=sum(x['authority']for x in xs),unique_trace=sum(x['trace']for x in xs),categories=Counter(x['category']for x in xs),ticks=sum(x['ticks']for x in xs),cases=xs)for split,xs in splits.items()}for phase,splits in data.items()}
 budget={}
 for role in ('ONSET','STOP','ALL'):
  l=[x for x in live if role=='ALL'or x['role']==role];sc=[x for x in l if x['scored']]
  budget[role]=dict(positions=len(l),scored=len(sc),applied=sum(x['applied_native_norm']for x in l),requested=sum(x['requested_native_norm']for x in sc),original_potential=sum(x['original_requested_norm']for x in sc),median_ratio=statistics.median(x['ratio']for x in sc)if sc else None)
 return dict(status=t['status'],terminal=t,anchor=alignment['sha256'],A=a,basis=q,delta=delta,budget=budget,panel=summary,teacher_prefix={split:dict(n=len(xs),categories=Counter(x['category']for x in xs),ticks=sum(x['ticks']for x in xs),cases=xs)for split,xs in tf.items()},teacher_failure=failures,train_ticks=sum(x['physical_ticks']for x in training),scored=sum(x['scored']for x in training),free=len(panels),eval_ticks=sum(x['actual']['physical_ticks']for x in panels))
def main():
 p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 d={}
 for arm in ('stock','protected','norm_sham'):
  path=next((p for p in (a.directory/(arm+'.jsonl.gz'),a.directory/(arm+'.jsonl'))if p.exists()))
  d[arm]=results(path)
 good=all(x['status']=='COMPLETE' for x in d.values())
 parity=good and len({(x['anchor'],x['A']['owner'],x['A']['W'],x['basis']['basis_sha'])for x in d.values()})==1
 pre={}
 for arm in d:
  path=next(p for p in (a.directory/(arm+'.jsonl.gz'),a.directory/(arm+'.jsonl'))if p.exists())
  v=[]
  for row in read(path):
   if row['stage']=='wave_begin'and row['wave']==4:break
   v.append(row)
  pre[arm]=v
 differences={}
 for arm in ('protected','norm_sham'):
  left,right=pre['stock'],pre[arm];changes=Counter()
  for x,y in zip(left,right):
   if x['stage']!=y['stage']:changes['stage_mismatch']+=1;continue
   for k in set(x)|set(y):
    if x.get(k)!=y.get(k):changes[x['stage']+'.'+k]+=1
  differences[arm]=dict(stock_rows=len(left),arm_rows=len(right),different_fields=dict(changes),observed_receipt_parity=len(left)==len(right) and set(changes)<={'start.credit_arm','panel.owner_after','A_qualified.owner'})
 a.out.write_text(json.dumps(dict(pre_B_exact_parity=parity,pre_B_comparison=differences,arms=d),indent=2,allow_nan=False))
 # Preserve strict whole-owner gate, even when all other observed receipts match.
 for k,x in d.items():print(k,x['status'],{p:{s:z['exact']for s,z in y.items()}for p,y in x.get('panel',{}).items()if p.startswith('final-')},x.get('budget',{}).get('ALL'),x.get('delta'),{s:z['categories']for s,z in x.get('teacher_prefix',{}).items()},x.get('teacher_failure'))
if __name__=='__main__':main()
