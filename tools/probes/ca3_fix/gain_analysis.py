"""Actual bounded residual credit and nested B-dose audit."""
import sys,json,collections,statistics
from pathlib import Path
import numpy as np
def rows(p):return [json.loads(l)for l in Path(p).read_text().splitlines()]
def mean(v):return statistics.mean(v)if v else None
def index(rs):return {(x['label'],x['case']):x['row']for x in rs if x['stage']=='free'}
root=Path(sys.argv[1]);previous=rows(sys.argv[2]);pi=index(previous);out={}
for arm in ['control','norm-comp','same-read-comp']:
 stem=root/('seed1877-gain-'+arm);r=rows(str(stem)+'-native.jsonl');c=rows(str(stem)+'-credit.jsonl');p=rows(str(stem)+'-projector.jsonl')
 end=next((x for x in r if x['stage']=='summary'),None)
 ix=index(r);pre=[k for k in ix if k[0]in ('initial','after_A360')]
 prior_b=[k for k in ix if k[0]=='after_B120'];old_tr={x['wave']:x for x in previous if x['stage']=='train'}
 t={x['wave']:x for x in r if x['stage']=='train'}
 tr={str(i):{'W':old_tr[i]['after']['W']==v['after']['W'],'bank':old_tr[i]['after']['bank']==v['after']['bank'],'credits':old_tr[i]['credits']==v['credits'],'physical_ticks':old_tr[i]['ticks']==v['ticks']}for i,v in t.items()if i in old_tr}
 e={}
 for label in ('initial','after_A360','after_B120','after_B240','after_B360'):
  rr=[x['row']for x in r if x['stage']=='free' and x['label']==label]
  if not rr:continue
  rrout={'n':len(rr),'ticks':sum(x['physical_ticks']for x in rr),'available':sum(bool(x['full_rank']and x['full_rank'][0]['eventful'])for x in rr),'restore':any(x['stage']=='restore' and x['label']==label and x['exact'] for x in r),'immediate_EOS':sum(x['immediate_eos']for x in rr),'A_exact':sum(x['exact_eos']for x in rr if x['family']=='A'),'A_heldout_exact':sum(x['exact_eos']for x in rr if x['family']=='A' and x['split']=='heldout'),'B_exact':sum(x['exact_eos']for x in rr if x['family']=='B'),'B_heldout_exact':sum(x['exact_eos']for x in rr if x['family']=='B' and x['split']=='heldout'),'rows':[{'case':x['case_id'],'first_available':bool(x['full_rank']and x['full_rank'][0]['eventful']),'decision_ids':x['decision_ids'],'first_rank':x['full_rank'][0].get('rank') if x['full_rank']else None,'first_margin':x['full_rank'][0].get('margin')if x['full_rank']else None,'exact':x['exact_eos']}for x in rr]}
  e[label]=rrout
 waves={}
 for i,x in t.items():
  rr=[v for v in c if v['wave']==i];up=[v for v in p if v['wave']==i and v['stage']=='B_projector'];ee=next((v for v in p if v['wave']==i and v['stage']=='B_end'),None)
  z={'family':x['family'],'ticks':x['ticks'],'actual_updated':sum(y['updated']for y in x['credits']),'actual_W_nonzero':sum(y['applied']>0 for y in up)if i>=4 else None,'skipped_W_STOP':sum(y['W_skip_redundant_STOP']for y in rr),'projected_score_drift':ee['protected_score_l2'] if ee else None,'representation_exact':ee['representation_exact'] if ee else None}
  for kind in ('content','EOS'):
   g=[y for y in rr if y['kind']==kind];q=[y for y in g if y['prior']is not None];post=[y for y in q if y['detached_post_same_read']is not None]
   z[kind]={'positions':len(g),'eventful_scored':len(q),'native_target_rank1':sum(y['prior']['target_rank']==1 for y in q),'prior_EOS_wins':sum(y['prior']['argmax_id']==50256 for y in q),'native_margin_mean':mean([y['prior']['target_margin']for y in q]),'actual_W_delta_sum':sum(y['actual_W_delta']or 0 for y in g),'content_gain_mean':mean([y['content_gain_factor'] for y in q]),'content_gain_max':max([y['content_gain_factor'] for y in q],default=None),'gain_cap_count':sum(y['content_gain_factor']==4 for y in q),'same_read_post_rank1':sum(y['detached_post_same_read']['target_rank']==1 for y in post),'same_read_margin_delta_mean':mean([y['detached_post_same_read']['target_margin_delta']for y in post])}
  waves[str(i)]=z
 out[arm]={'status':end['status']if end else 'partial','summary':end,'prior_preB_raw_exact':sum(pi.get(k)==ix[k]for k in pre),'prior_preB_n':len(pre),'prior_all_raw_exact':sum(pi.get(k)==v for k,v in ix.items()),'prior_all_raw_n':len(ix),'prior_B120_raw_exact':sum(pi.get(k)==ix[k]for k in prior_b),'prior_B120_n':len(prior_b),'prior_training_comparison':tr,'endpoints':e,'waves':waves}
print(json.dumps(out,indent=2,allow_nan=False))
