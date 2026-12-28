"""Audit current pinned native matched arms against earlier raw source evidence."""
import json,sys,collections
from pathlib import Path
import numpy as np
def read(p):return [json.loads(x)for x in Path(p).read_text().splitlines()]
def index(rows):return {(x['label'],x['case']):x['row']for x in rows if x['stage']=='free'}
def compare(a,b,labels):
 aa,bb=index(a),index(b);keys=[k for k in bb if k[0]in labels and k in aa];out={'matched':len(keys),'raw_exact':sum(aa[k]==bb[k]for k in keys)}
 for field in ('decision_ids','distributions','physical_windows','full_rank','prep','cleanup'):
  out[field+'_exact']=sum(aa[k][field]==bb[k][field]for k in keys)
 return out
def train_compare(a,b,waves):
 aa={x['wave']:x for x in a if x['stage']=='train'};bb={x['wave']:x for x in b if x['stage']=='train'}
 return {str(i):{'W':aa[i]['after']['W']==bb[i]['after']['W'],'bank':aa[i]['after']['bank']==bb[i]['after']['bank'],'credits':aa[i]['credits']==bb[i]['credits'],'training_receipt':aa[i]['receipt']==bb[i]['receipt'],'physical_ticks':aa[i]['ticks']==bb[i]['ticks']}for i in waves if i in aa and i in bb}
def protected(p):
 rows=read(p);start=next((x for x in rows if x['stage']=='B_start'),None);end=next((x for x in rows if x['stage']=='B_end'),None);updates=[x for x in rows if x['stage']=='B_projector']
 return {'start':start,'end':end,'updates':len(updates),'mean_residual_fraction':float(np.mean([x['residual_norm']/x['original_norm']for x in updates if x['original_norm']])) if updates else None,'updates_applied':sum(x['applied']>0 for x in updates),'applied_norm_sum':sum(x['applied']for x in updates)}
def drift(rows):
 r=index(rows);out=[]
 for k,x in r.items():
  if k[0]!='after_A360' or x['family']!='A':continue
  y=r.get(('after_B120',k[1]))
  if not y:continue
  sim=None
  if x['distributions'][0]['eventful'] and y['distributions'][0]['eventful']:
   a=np.array(x['distributions'][0]['read']['values']);b=np.array(y['distributions'][0]['read']['values']);sim=float(a@b/(np.linalg.norm(a)*np.linalg.norm(b))) if np.linalg.norm(a)*np.linalg.norm(b)>0 else None
  out.append({'case':k[1],'A_exact':x['exact_eos'],'B_retained':y['exact_eos'],'after_B_eventful':y['distributions'][0]['eventful'],'read_cosine':sim,'A_margin':x['full_rank'][0].get('margin'),'B_margin':y['full_rank'][0].get('margin')})
 return out
old,stock,project=map(read,sys.argv[1:4]);ss,ps=sys.argv[4:6]
print(json.dumps({'current_source_vs_historical':compare(old,stock,('initial','after_A360','after_B120')),'current_source_training_vs_historical':train_compare(old,stock,range(1,5)),'matched_preB':compare(stock,project,('initial','after_A360')),'matched_preB_training':train_compare(stock,project,range(1,4)),'stock_projection':protected(ss),'candidate_projection':protected(ps),'stock_actual_A_drift':drift(stock),'candidate_actual_A_drift':drift(project)},indent=2,allow_nan=False))
