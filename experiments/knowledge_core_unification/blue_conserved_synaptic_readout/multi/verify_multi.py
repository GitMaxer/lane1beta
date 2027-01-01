"""Recompute full assigned denominators; separate conditional dose parity
from cross-run parity after physiological divergence."""
from pathlib import Path
from collections import Counter,defaultdict
import json,argparse

def verify(rows):
 m=Counter();panels=defaultdict(Counter);arms=defaultdict(Counter)
 for r in rows:
  m['owners']+=1;m['physical_ticks']+=r['physical_ticks'];m['acquisition_ticks']+=r['train_ticks'];m['pages']+=r['page_count'];spent=r['train_ticks']
  for c in r['cases']:
   m['cases']+=1;m['clock_noop_exact']+=c['exact_noop'];m['prefix_exact']+=c['exact_first_prefix']
   if not c['exact_noop'] or not c['exact_first_prefix']:raise ValueError('prefix/noop')
   for name,a in c['arms'].items():
    z=arms[name];z['assigned']+=1;m['assigned_arms']+=1
    spent+=a['physical_ticks'];m['eval_ticks']+=a['physical_ticks'];m['decoder_windows']+=a['decoder_windows'];m['eventful_windows']+=sum(a['mesh_events'])
    for key,v in a['output_metrics'].items():m[key]+=v
    for w in a['windows']:
     for key in ('direct','fallback','zero_dose','basal_exact','planner_deferred','authorized_undelivered'):m[key]+=w[key]
    for key,v in a['gate'].items():z[key]+=v
    if a['gate']['post']!=a['gate']['mass_exact']:raise ValueError('local conservation')
   for name,v in c['comparisons'].items():
    z=panels[name];z['assigned']+=1
    for key in ('assigned_slots','common_slots','unmatched_slots','raw_exact','cross_mass_exact','same_transfer','equal_positive_transfer','both_mass_exact','basal_changed','apical_changed','drive_changed','margin_changed','supra_count_changed','changed_spikes'):
     z[key]+=v['gate'][key]
    for t in v['gate']['timeline']:
     if t['same_total'] and t['same_transfer'] and t['transfer_a']>0:
      z['strict_cross_arm_positive_slots']+=1;z['strict_changed_spikes']+=t['changed_spikes'];z['strict_comparator_count_changed']+=t['supra_a']!=t['supra_b']
     z['max_cross_total_error']=max(z['max_cross_total_error'],abs(t['raw_mass_a']-t['raw_mass_b']))
     z['max_cross_transfer_error']=max(z['max_cross_transfer_error'],abs(t['transfer_a']-t['transfer_b']))
     z['equal_pair_count_slots']+=t['pairs_a']==t['pairs_b']
     z['equal_positive_pair_count_slots']+=t['pairs_a']==t['pairs_b'] and t['pairs_a']>0
     z['max_pairs_a']=max(z['max_pairs_a'],t['pairs_a']);z['max_pairs_b']=max(z['max_pairs_b'],t['pairs_b'])
    for k in ('changed_mesh_frames','changed_final_source_cells','changed_spike_cells','mesh_l2_sum'):z[k]+=v['mesh'][k]
    d=v['decoder'];z['same_argmax']+=d['same_argmax'];z['score_changed_pairs']+=not d['score_equal'];z['score_max_abs']=max(z['score_max_abs'],d['score_max_abs'])
    q=v['hkb_dose'];z['hkb_assigned_slots']+=q['assigned_slots'];z['hkb_abs_1e6_matched']+=q['absolute_1e6_matched'];z['hkb_max_abs_dose_error']=max(z['hkb_max_abs_dose_error'],q['max_abs_dose_error'])
  if spent!=r['physical_ticks']:raise ValueError('physical ticks')
 return dict(metrics=dict(m),arms={k:dict(v) for k,v in arms.items()},comparisons={k:dict(v) for k,v in panels.items()})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.write_text(json.dumps(verify([json.loads(x.read_text()) for x in a.paths]),indent=2,allow_nan=False))
