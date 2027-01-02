"""Aggregate actual native pre-learn prediction and detached same-read post-write credit."""
import json,sys,collections,statistics,math
from pathlib import Path
def read(p):return [json.loads(x)for x in Path(p).read_text().splitlines()]
def mean(v):return statistics.mean(v)if v else None
def group(rows,old_ids,new_ids):
 actual=[x for x in rows if x['native_eventful'] and x['receipt_bound'] and x['prior'] is not None]
 post=[x for x in actual if x['detached_post_same_read'] is not None]
 cnt=collections.Counter()
 for x in actual:
  p=x['prior'];w=p['argmax_id']
  if w==x['target']:k='target'
  elif w==50256:k='EOS'
  elif w in old_ids:k='old_A_content'
  elif w in new_ids:k='other_B_content'
  else:k='other'
  cnt[k]+=1
 return {'positions':len(rows),'eventful_actual_receipts':len(actual),'eventless':sum(not x['native_eventful']for x in rows),'missing_bound_eventful':sum(x['native_eventful']and not x['receipt_bound']for x in rows),'actual_updated':sum(x['actual_updated']for x in rows),'actual_W_delta_sum':sum(x['actual_W_delta'] or 0 for x in rows),'prior_winner_classes':dict(cnt),'prior_target_rank_mean':mean([x['prior']['target_rank']for x in actual]),'prior_target_margin_mean':mean([x['prior']['target_margin']for x in actual]),'prior_eos_prob_mean':mean([x['prior']['eos_prob']for x in actual]),'prior_actual_native_loss_mean':mean([x['loss']for x in actual if x['loss']is not None]),'prior_signed_eos_CE_mean_recomputed_from_raw_scores_fp64':mean([x['prior']['ce_eos_error']for x in actual]),'same_read_post_n':len(post),'same_read_post_target_rank1':sum(x['detached_post_same_read']['target_rank']==1 for x in post),'same_read_target_margin_delta_mean':mean([x['detached_post_same_read']['target_margin_delta']for x in post]),'same_read_target_logit_delta_mean':mean([x['detached_post_same_read']['target_score_delta']for x in post]),'same_read_eos_logit_delta_mean':mean([x['detached_post_same_read']['eos_score_delta']for x in post]),'native_prior_frozen_read_error_max':max([x['prior'].get('frozen_read_calc_max_abs_error',0)for x in actual],default=None),'per_position':[{'pair_index':x['pair_index'],'position':x['position'],'target':x['target'],'native_eventful':x['native_eventful'],'updated':x['actual_updated'],'prior':x['prior'],'same_read_post':x['detached_post_same_read'],'actual_W_delta':x['actual_W_delta']}for x in rows]}
def index(rs):return {(x['label'],x['case']):x['row']for x in rs if x['stage']=='free'}
root=Path(sys.argv[1]);prev=Path(sys.argv[2]);arms=['stock','project_freeze','sham','sham_freeze']
allout={}
for arm in arms:
 stem=root/('seed1877-credit-'+arm)
 rr=read(str(stem)+'-native.jsonl');cr=read(str(stem)+'-credit.jsonl');pr=read(str(stem)+'-projector.jsonl')
 st=json.loads(Path(str(stem)+'-summary.json').read_text())
 assert st['status']=='complete'
 old_ids={r['target']for r in cr if r['wave']in (1,2,3)and r['kind']=='content'}
 new_ids={r['target']for r in cr if r['wave']==4 and r['kind']=='content'}
 b=[r for r in cr if r['wave']==4];end=next(x for x in pr if x['stage']=='B_end');upd=[x for x in pr if x['stage']=='B_projector']
 out={'B_content':group([r for r in b if r['kind']=='content'],old_ids,new_ids),'B_eos':group([r for r in b if r['kind']=='EOS'],old_ids,new_ids),'A_wave3_content':group([r for r in cr if r['wave']==3 and r['kind']=='content'],old_ids,new_ids),'A_wave3_eos':group([r for r in cr if r['wave']==3 and r['kind']=='EOS'],old_ids,new_ids),'B_protected_score_drift':end['protected_score_l2'],'B_actual_applied_norm_sum':sum(x['applied']for x in upd),'B_upd':len(upd),'B_mean_would_be_residual_fraction':mean([x['residual_norm']/x['original_norm']for x in upd if x['original_norm']]),'B_sham_mean_scale':mean([x['sham_scale']for x in upd if 'sham_scale'in x]),'actual_native_summary':st['summary'],'free_rows':sum(g['counts']['n']for g in st['groups'].values()),'free_ticks':sum(g['counts']['ticks']for g in st['groups'].values()),'restore':all(g['restore']for g in st['groups'].values())}
 oldarm=arm if arm in ('stock','project_freeze') else 'stock' if arm=='sham' else 'freeze'
 old=read(prev/('seed1877-balanced-'+oldarm+'-native.jsonl'));a=index(old);bidx=index(rr)
 subset=[k for k in bidx if k[0]in ('initial','after_A360')]
 out['prior_current_preB_raw_exact']=sum(a.get(k)==bidx[k]for k in subset);out['prior_current_preB_rows']=len(subset)
 if arm in ('stock','project_freeze'):
  out['prior_current_all_raw_exact']=sum(a.get(k)==v for k,v in bidx.items())
  out['prior_current_all_rows']=len(bidx)
  ot={x['wave']:x for x in old if x['stage']=='train'};nt={x['wave']:x for x in rr if x['stage']=='train'}
  out['prior_training_exact']={str(i):{'W':ot[i]['after']['W']==v['after']['W'],'bank':ot[i]['after']['bank']==v['after']['bank'],'credits':ot[i]['credits']==v['credits'],'physical_ticks':ot[i]['ticks']==v['ticks']}for i,v in nt.items()}
 allout[arm]=out
print(json.dumps(allout,indent=2,allow_nan=False))
