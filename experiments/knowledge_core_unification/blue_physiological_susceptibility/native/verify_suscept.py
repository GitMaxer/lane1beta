"""Aggregate-only audit; medians in per-run receipts stay separate (no
median-of-medians). Distinguish exact pre-latch comparator masks from post-
latch and emitted event identity, and conditional from across-arm dose."""
from pathlib import Path
from collections import Counter,defaultdict
import json,argparse

def verify(rows):
 m=Counter();arms=defaultdict(Counter);comparisons=defaultdict(Counter);ranges=[]
 for r in rows:
  m['owners']+=1;m['ticks']+=r['physical_ticks'];m['teaching_ticks']+=r['train_ticks'];m['pages']+=r['page_count'];spent=r['train_ticks']
  for c in r['cases']:
   m['cases']+=1;m['no_op_exact']+=c['exact_noop'];m['prefix_exact']+=c['exact_first_prefix'];assert c['exact_noop'] and c['exact_first_prefix']
   for name,a in c['arms'].items():
    z=arms[name];z['assigned']+=1;spent+=a['physical_ticks'];m['eval_ticks']+=a['physical_ticks'];m['arms']+=1;m['eventful_windows']+=sum(a['mesh_events']);m['decoder_windows']+=a['decoder_windows']
    for key,v in a['output_metrics'].items():m[key]+=v
    for w in a['windows']:
     for key in ('direct','fallback','zero_dose','basal_exact','planner_deferred','authorized_undelivered'):m[key]+=w[key]
    g=a['gate'];assert g['post']==g['mass_exact']
    for k,v in g.items():
     if isinstance(v,(int,float)):z[k]+=v
    for phase in ('pre','post'):
     p=g['phys_'+phase]
     for k,v in p['counts'].items():z[phase+'_'+k]+=v
     if p['raw_g_tree']['n']:
      ranges.append(dict(seed=r['seed'],lease=c['lease'],arm=name,phase=phase,negative_headroom=p['negative_headroom'],positive_headroom=p['positive_headroom'],energy=p['energy'],raw_g_tree=p['raw_g_tree'],basal_vd=p['basal_vd'],absolute_error=p['absolute_error'],per_role=p['per_role']))
   for name,v in c['comparisons'].items():
    z=comparisons[name];z['assigned']+=1
    for key in ('assigned_slots','common_slots','unmatched_slots','raw_exact','cross_mass_exact','same_transfer','equal_positive_transfer','both_mass_exact','basal_changed','apical_changed','drive_changed','margin_changed','supra_count_changed','changed_spikes'):z[key]+=v['gate'][key]
    for t in v['gate']['timeline']:
     p=t['phys'];strict=t['same_total'] and t['same_transfer'] and t['transfer_a']>0
     z['strict_positive_slots']+=strict;z['strict_raw_supra_mask_changed']+=p['raw_supra_mask_changed'] if strict else 0;z['strict_spikes_changed']+=t['changed_spikes'] if strict else 0
     z['max_cross_total_error']=max(z['max_cross_total_error'],abs(t['raw_mass_a']-t['raw_mass_b']));z['max_transfer_error']=max(z['max_transfer_error'],abs(t['transfer_a']-t['transfer_b']))
     for key in ('cells','both_open','raw_supra_mask_changed','refr_mask_changed','down_mask_changed','post_latch_changed'):z[key]+=p[key]
     for key in ('max_abs_threshold_delta','max_abs_margin_delta','energy_max_delta'):z[key]=max(z[key],p[key])
     for label in ('receiver','donor'):
      for key,val in p[label].items():
       if isinstance(val,int):z[label+'_'+key]+=val
      z[label+'_max_abs_margin_delta']=max(z[label+'_max_abs_margin_delta'],p[label]['max_abs_margin_delta'])
      q=p[label]['negative_headroom'];k=label+'_minimum_negative_headroom'
      if q['n']:z[k]=min(z.get(k,float('inf')),q['min'])
      q=p[label]['positive_headroom'];k=label+'_minimum_positive_headroom'
      if q['n']:z[k]=min(z.get(k,float('inf')),q['min'])
    for k in ('changed_mesh_frames','changed_final_source_cells','changed_spike_cells','mesh_l2_sum'):z[k]+=v['mesh'][k]
    d=v['decoder'];z['same_argmax']+=d['same_argmax'];z['score_changed_pairs']+=not d['score_equal'];z['score_max_abs']=max(z['score_max_abs'],d['score_max_abs'])
    hd=v['hkb_dose'];z['hkb_assigned_slots']+=hd['assigned_slots'];z['hkb_abs_1e6_matched']+=hd['absolute_1e6_matched']
  assert spent==r['physical_ticks']
 return dict(metrics=dict(m),arms={k:dict(v) for k,v in arms.items()},comparisons={k:dict(v) for k,v in comparisons.items()},owner_case_ranges=ranges)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.write_text(json.dumps(verify([json.loads(x.read_text()) for x in a.paths]),indent=2,allow_nan=False))
