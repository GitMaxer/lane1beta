"""Actual native 2x2 B-only projector protection × representation freeze receipt summary."""
import json,sys
from pathlib import Path
import numpy as np
root=Path(sys.argv[1] if len(sys.argv)>1 else '.')
arms=('stock','project','freeze','project_freeze')
def load(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(x)for x in Path(p).read_text().splitlines()]
def index(rs):return {(x['label'],x['case']):x['row']for x in rs if x['stage']=='free'}
ref=rows(root/'seed1877-balanced-stock-native.jsonl');rf=index(ref);rt={x['wave']:x for x in ref if x['stage']=='train'}
result={}
for arm in arms:
 p=root/('seed1877-balanced-'+arm)
 s=load(str(p)+'-summary.json');r=rows(str(p)+'-native.jsonl');f=index(r);t={x['wave']:x for x in r if x['stage']=='train'};aux=rows(str(p)+'-projector.jsonl')
 begin=next(x for x in aux if x['stage']=='B_start');end=next(x for x in aux if x['stage']=='B_end');upd=[x for x in aux if x['stage']=='B_projector']
 pre=[k for k in f if k[0]in ('initial','after_A360')]
 drift=[]
 for k,x in f.items():
  if k[0]!='after_A360' or x['family']!='A':continue
  y=f['after_B120',k[1]];u=np.array(x['distributions'][0]['read']['values']);v=np.array(y['distributions'][0]['read']['values'])
  c=float(u@v/(np.linalg.norm(u)*np.linalg.norm(v))) if x['distributions'][0]['eventful']and y['distributions'][0]['eventful']and np.linalg.norm(u)*np.linalg.norm(v)>0 else None
  drift.append({'case':k[1],'retained':y['exact_eos'],'first_eventful':y['full_rank'][0]['eventful'],'read_cosine':c,'first_margin':y['full_rank'][0].get('margin')})
 b=s['groups']['after_B120']
 result[arm]={'preB_raw_matched':sum(rf.get(k)==f[k]for k in pre),'preB_rows':len(pre),'preB_W_bank_credit_ticks_exact':all(rt[i]['after']['W']==t[i]['after']['W'] and rt[i]['after']['bank']==t[i]['after']['bank'] and rt[i]['credits']==t[i]['credits'] and rt[i]['ticks']==t[i]['ticks']for i in [1,2,3]),'A_retained':s['summary']['A_retained'],'A_train_retained':b['counts'].get('A_train_exact',0),'A_heldout_retained':b['counts'].get('A_heldout_exact',0),'B_exact':s['summary']['B_after_training_exact'],'B_available':b['counts']['available'],'B_immediate_eos':b['counts']['immediate_EOS'],'B_updates':s['waves']['4']['actual_updated'],'A_B_physical_training_ticks':sum(x['ticks']for x in s['waves'].values()),'free_rows':sum(g['counts']['n']for g in s['groups'].values()),'free_ticks':sum(g['counts']['ticks']for g in s['groups'].values()),'restore':all(g['restore']for g in s['groups'].values()),'basis_rank':begin['basis_rank'],'basis_sha':begin['basis_sha'],'score_span_before_sha':begin['projected_scores_sha'],'protected_l2_drift':end['protected_score_l2'],'protected_max_drift':end['protected_score_max_abs'],'applied_W_delta_sum':sum(x['applied']for x in upd),'nonzero_W_updates':sum(x['applied']>0 for x in upd),'mean_B_residual_fraction':float(np.mean([x['residual_norm']/x['original_norm']for x in upd])),'B_representation_exact':end.get('representation_exact'),'B_representation_before':end.get('representation_before'),'B_representation_after':end.get('representation_after'),'B_poles':s['summary']['owner']['poles'],'B_bank_sha':s['summary']['owner']['bank'],'case_drift':drift}
print(json.dumps(result,indent=2,allow_nan=False))
