"""Detached, training-only role-contrast geometry from actual native first/STOP reads.
No changes to W, no native output claims or heldout fitting."""
import json,sys
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from statistics import median
w=Path(sys.argv[1]);out={};EPS=1e-8 # explicit numerical abstention, no tuning
for m in ('stock','phase','swapped'):
 r=list(map(json.loads,(w/f'{m}-main.jsonl').open()))
 assert r[-1]['status']=='complete' and 'exit 0' in (w/f'{m}-guard.log').read_text()
 cases={x['key']:x for x in r[0]['cases']}
 F={z['case']:z for z in r if z['stage']=='free' and z['label']=='after_training'}
 S={z['case']:z for z in r if z['stage']=='stop'}
 assert cases.keys()==F.keys()==S.keys()
 code=sorted({z['target'] for z in cases.values()});assert len(code)==2
 groups=defaultdict(list)
 for k,x in cases.items():groups[x['pair']].append(k)
 def unit(v):
  x=np.array(v,dtype=np.float64);n=np.linalg.norm(x)
  return x/n if n>1e-10 else None
 X={};T={};available={}
 for k,z in cases.items():
  f=next(v for v in F[k]['physical'] if v['pos']==0);s=[v for v in S[k]['physical'] if v['pos']==1];assert len(s)==1
  assert s[0]['prefix']==[z['target']]
  if f['eventful']:X[k]=unit(f['feature']['vector'])
  if s[0]['eventful']:T[k]=unit(s[0]['feature']['vector'])
  available[k]=f['eventful']
 y={k:1. if z['target']==code[1] else -1. for k,z in cases.items()}
 held=[k for k,z in cases.items() if z['split']=='heldout']
 tr_all=[k for k,z in cases.items() if z['split']=='train'];tr_joint=[k for k in tr_all if cases[k]['kind']=='joint']
 assert len(held)==12 and len(tr_all)==8 and len(tr_joint)==4
 def qual(k):return next(z for z in F[k]['preps'] if z['kind']=='selection')['qualified']
 rows={}
 for label,train in [('joint_only',tr_joint),('clause_plus_joint',tr_all)]:
  assert all(k in X and X[k] is not None for k in train)
  a=np.stack([X[k] for k in train]);target=np.array([y[k] for k in train]);assert target.sum()==0
  # Fixed hyperparameter chosen before inspecting heldout result; no intercept.
  coef=a.T@np.linalg.solve(a@a.T+.1*np.eye(len(a)),target)
  pred={k:float(X[k]@coef) for k in X if X[k] is not None}
  heldout_scores={k:{'target':int(y[k]),'score':pred.get(k),'correct':k in pred and y[k]*pred[k]>EPS,'abstain':k not in pred or abs(pred[k])<=EPS,'qualified':qual(k)} for k in held}
  p=[]
  for group,ks in groups.items():
   assert len(ks)==2 and len({y[k] for k in ks})==2
   if all(k in held for k in ks):
    lo,hi=sorted(ks,key=lambda k:y[k])
    p.append({'pair':group,'both_qualified':qual(lo) and qual(hi),'both_correct':lo in pred and hi in pred and pred[lo]<-EPS and pred[hi]>EPS,'correct_order':lo in pred and hi in pred and pred[hi]-pred[lo]>EPS,'center':(pred[lo]+pred[hi])/2 if lo in pred and hi in pred else None,'half_contrast':(pred[hi]-pred[lo])/2 if lo in pred and hi in pred else None})
  n=[]
  for k in held:
   if k not in X or X[k] is None:continue
   def near(ys):return max(float(X[k]@X[j]) for j in train if y[j]==ys)
   n.append({'case':k,'same':near(y[k]),'other':near(-y[k]),'first_near':max(float(X[k]@X[j]) for j in train),'teacher_stop_near':max(float(X[k]@T[j]) for j in train if j in T and T[j] is not None)})
  rows[label]={'train_n':len(train),'train_correct':sum(y[k]*pred[k]>EPS for k in train),'train_abstain':sum(abs(pred[k])<=EPS for k in train),'heldout_n':len(held),'heldout_correct':sum(v['correct'] for v in heldout_scores.values()),'heldout_abstain':sum(v['abstain'] for v in heldout_scores.values()),'heldout_pairs':sum(z['both_correct'] for z in p),'heldout_order_correct':sum(z['correct_order'] for z in p),'heldout_qualified_pairs':sum(z['both_qualified'] for z in p),'heldout_qualified_pairs_correct':sum(z['both_qualified'] and z['both_correct'] for z in p),'nearest_same_gt_other':sum(z['same']-z['other']>EPS for z in n),'nearest_stop_gt_first':sum(z['teacher_stop_near']-z['first_near']>EPS for z in n),'coef_norm':float(np.linalg.norm(coef)),'scores':heldout_scores,'pairs':p,'near':n}
 out[m]=rows
print(json.dumps(out,indent=2,allow_nan=False))
