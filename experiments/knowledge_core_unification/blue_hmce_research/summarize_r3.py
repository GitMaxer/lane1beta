import argparse,json,hashlib
from pathlib import Path
import numpy as np
import local_history as r3

def sha(x):return hashlib.sha256(x).hexdigest()

def main():
 p=argparse.ArgumentParser();p.add_argument('--r3',type=Path,nargs='+',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[];meta=[]
 for root in a.r3:
  for item in json.loads((root/'index.json').read_text())['worlds']:
   ip=root/item['path'];assert sha(ip.read_bytes())==item['sha'];m=json.load(ip.open());meta.append({k:m[k]for k in ('seed','family','world_wall_s','peak_rss_kib','candidate_sha')})
   for rec in m['results']:
    q=ip.parent/rec['path'];assert sha(q.read_bytes())==rec['sha'];d=json.load(q.open());z={k:d[k]for k in ('seed','family','task','order','dose','updates_per_arm','history','geometry_checks','bridge_parameters')};z['variants']={}
    for arm in r3.ARMS:
     h=d['retention'][arm]['held_combo'];s=d['retention'][arm]['held_seen'];pairs=d['held_strict_pairs']['after_'+d['order'][1]][arm];z['variants'][arm]={**{'held_combo_'+k:v for k,v in h.items()},**{'held_seen_'+k:v for k,v in s.items()},'role_pairs_both':pairs['held_role_pair']['both_correct'],'role_pairs_different_gold':pairs['held_role_pair']['different_gold_pairs'],'role_pairs_different_both':pairs['held_role_pair']['both_correct_different_gold'],'context_pairs_both':pairs['held_context_pair']['both_correct'],'context_pairs_different_gold':pairs['held_context_pair']['different_gold_pairs'],'context_pairs_different_both':pairs['held_context_pair']['both_correct_different_gold']}
    rows.append(z)
 out={}
 for task in r3.TASKS:
  for order in r3.ORDERS:
   g=[x for x in rows if x['task']==task and x['order']==order];metrics=list(g[0]['variants']['role_local']);sums={arm:{k:int(sum(x['variants'][arm][k]for x in g))for k in metrics}for arm in r3.ARMS};diff={}
   for candidate,controls in [('role_local',('stock_physical','adaptive_physical_full','adaptive_typed_full','role_norm_sham','role_angle_sham','role_aligned_permuted','fixed_role_local')),('context_local',('context_angle_sham',))]:
    d={}
    for ctrl in controls:
     dd={}
     for k in metrics:
      x=np.array([v['variants'][candidate][k]-v['variants'][ctrl][k]for v in g]);dd[k]={'sum_difference':int(x.sum()),'mean_difference':float(x.mean()),'greater_worlds':int(np.sum(x>0)),'equal_worlds':int(np.sum(x==0)),'lower_worlds':int(np.sum(x<0)),'paired_deltas':x.tolist()}
     d[ctrl]=dd
    diff[candidate]=d
   out[f'{task}/{order}']={'worlds':len(g),'sums_over_equal_world_panels':sums,'paired_differences':diff}
 result={'scope':'DETACHED synthetic, paired world counts not independent iid individual cases','worlds_meta':meta,'world_rows':rows,'aggregate':out,'overall':{'complete_runs':len(rows),'total_actual_updates':sum(x['updates_per_arm']*len(r3.ARMS)for x in rows),'max_actual_dose_match_error':max(x['dose']['max_actual_match_error']for x in rows),'max_raw_norm_overrun':max(x['dose']['max_actual_over_raw']for x in rows),'max_role_context_sham_angle_error':max(x['geometry_checks']['actual_role_context_sham_max_angle_error']for x in rows),'max_norm_sham_error':max(x['geometry_checks']['actual_norm_sham_max_norm_error']for x in rows),'max_aligned_score_error':max(x['geometry_checks']['aligned_max_train_score_error']for x in rows),'max_aligned_W_conjugacy_error':max(x['geometry_checks']['aligned_max_conjugate_W_error']for x in rows),'aligned_prediction_endpoints_exact':sum(sum(x['geometry_checks']['aligned_exact_predictions_each_endpoint'].values())for x in rows),'aligned_prediction_endpoints_total':sum(len(x['geometry_checks']['aligned_exact_predictions_each_endpoint'])for x in rows),'sum_world_wall_s':sum(x['world_wall_s']for x in meta),'peak_rss_kib':max(x['peak_rss_kib']for x in meta)}}
 a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
