#!/usr/bin/env python3
"""Aggregate R1/R2 world-level comparisons; no pooling as independent samples."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from benchmark import VARIANTS

def sha(x):return hashlib.sha256(x).hexdigest()

def r1(root):
 out=[]
 for rec in json.loads((root/'index.json').read_text())['worlds']:
  p=root/rec['report'];assert sha(p.read_bytes())==rec['report_sha'];r=json.load(p.open());z={'seed':r['seed'],'family':r['family'],'candidate_sha':r['candidate_source_sha'],'source':str(p),'rows':r['dataset']['rows'],'parameters':r['parameter_budget']['actual_bridge_params'],'checks':r['checks'],'time':r['time'],'variants':{}}
  for v,m in r['variants'].items():
   z['variants'][v]={}
   for s,d in m['metrics'].items():
    cl=d['classification'];ig=d['identity_gallery']['splits'];geom=d['geometry'];tr=d['trajectory'];pr=d['properties']['held_combo'];
    z['variants'][v][s]={'held_combo_relation':cl['relation']['splits']['held_combo']['accuracy'],'held_seen_relation':cl['relation']['splits']['held_seen']['accuracy'],'held_combo_balanced_relation':cl['relation']['splits']['held_combo']['macro_recall'],'held_combo_random':cl['random_negative']['splits']['held_combo']['accuracy'],'held_role_pair_both':cl['opposing']['paired']['held_role_pair']['both_correct'],'held_context_pair_both':cl['opposing']['paired']['held_context_pair']['both_correct'],'held_role_pair_collision':geom['held_role_pair']['byte_equal'],'held_context_pair_collision':geom['held_context_pair']['byte_equal'],'held_paraphrase_exact':geom['held_paraphrase_pair']['byte_equal'],'held_path_pair_both':tr['ordered']['held_pairs']['both_correct'],'held_path_static_pair_both':tr['static_path_omitted']['held_pairs']['both_correct'],'held_path_pair_collision':geom['held_trajectory']['byte_equal'],'held_seen_identity_correct':ig['held_seen']['correct'],'held_seen_twin_margin_correct':ig['held_seen']['twins']['target_over_twin'],'held_unknown_accepted':ig['held_unknown']['accepted_unknown'],'A_measure_rmse':pr['A_measured_RMSE'],'B_true_F1':pr['B_true_F1'],'B_unknown_status_recall':pr['B_unknown_state_correct']/pr['B_unknown_bits']}
  out.append(z)
 return out

def r2(root):
 out=[]
 for item in json.loads((root/'index.json').read_text())['worlds']:
  p=root/item['path'];assert sha(p.read_bytes())==item['sha'];r=json.load(p.open());
  for rec in r['results']:
   q=p.parent/rec['path'];assert sha(q.read_bytes())==rec['sha'];d=json.load(q.open());z={k:d[k]for k in ('seed','family','space','task','order','dose','updates_per_arm','bridge_parameters')};z['variants']={}
   for v,s in d['retention'].items():
    held=s['held_combo'];known=s['held_seen'];conf=d['same_identity_context_train_gradient_conflict_at_switch'][v]
    z['variants'][v]={'held_combo_old_prior':held['old_prior_correct'],'held_combo_old_after':held['old_after_correct'],'held_combo_old_retained':held['old_retained_same'],'held_combo_old_lost':held['old_lost'],'held_combo_new_after':held['new_after_correct'],'held_combo_new_gain':held['new_gain'],'held_seen_old_prior':known['old_prior_correct'],'held_seen_old_after':known['old_after_correct'],'held_seen_old_retained':known['old_retained_same'],'held_seen_old_lost':known['old_lost'],'held_seen_new_after':known['new_after_correct'],'held_seen_new_gain':known['new_gain'],'train_gradient_negative':conf['negative_cosine'],'train_gradient_median':conf['median_cosine']}
   out.append(z)
 return out

def aggregate_r1(rows):
 out={}
 for space in ('physical64','typed64'):
  a={};metrics=list(rows[0]['variants']['adaptive'][space]);
  for v in VARIANTS:a[v]={k:float(np.mean([r['variants'][v][space][k]for r in rows]))for k in metrics}
  diff={}
  for ctrl in ('stock','fixed','dense_matched','dense','sham'):
   d={}
   for k in metrics:
    x=np.array([r['variants']['adaptive'][space][k]-r['variants'][ctrl][space][k]for r in rows]);d[k]={'mean_difference':float(x.mean()),'greater_worlds':int(np.sum(x>1e-8)),'equal_worlds':int(np.sum(abs(x)<=1e-8)),'lower_worlds':int(np.sum(x< -1e-8)),'paired_deltas':x.tolist()}
   diff[ctrl]=d
  out[space]={'mean_over_worlds':a,'adaptive_vs':diff}
 return out

def aggregate_r2(rows):
 out={}
 for space in sorted(set(r['space']for r in rows)):
  for task in sorted(set(r['task']for r in rows)):
   for order in ('AB','BA'):
    group=[r for r in rows if r['space']==space and r['task']==task and r['order']==order]
    if not group:continue
    metrics=list(group[0]['variants']['adaptive']);a={v:{k:float(np.mean([r['variants'][v][k]for r in group]))for k in metrics}for v in VARIANTS};diff={}
    for ctrl in ('stock','fixed','dense_matched','dense','sham'):
     d={}
     for k in metrics:
      x=np.array([r['variants']['adaptive'][k]-r['variants'][ctrl][k]for r in group]);d[k]={'mean_difference':float(x.mean()),'greater_worlds':int(np.sum(x>1e-8)),'equal_worlds':int(np.sum(abs(x)<=1e-8)),'lower_worlds':int(np.sum(x< -1e-8)),'paired_deltas':x.tolist()}
     diff[ctrl]=d
    out[f'{space}/{task}/{order}']={'worlds':len(group),'mean_over_worlds':a,'adaptive_vs':diff}
 return out

def main():
 p=argparse.ArgumentParser();p.add_argument('--r1',type=Path,nargs='+',required=True);p.add_argument('--r2',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[r for root in a.r1 for r in r1(root)];result={'scope':'DETACHED synthetic, means over seed/family worlds, not per-case iid','R1_world_rows':rows,'R1':aggregate_r1(rows)}
 if a.r2:
  r=r2(a.r2);result.update(R2_world_rows=r,R2=aggregate_r2(r))
 a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
