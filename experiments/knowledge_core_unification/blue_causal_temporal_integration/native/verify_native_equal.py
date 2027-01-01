"""Recompute complete assigned and mechanically matched native summaries.

No raw weights, decoder replay, new physics, or exclusion of failed content.
Seeds are recreated fixture values, not a novel seed cohort.
"""
from pathlib import Path
from collections import Counter,defaultdict
import argparse,json,math

def verify(rows):
    m=Counter();panels=defaultdict(Counter);timeline=[]
    for r in rows:
        m['owners']+=1;m['physical_ticks']+=r['physical_ticks'];m['train_ticks']+=r['train_ticks'];m['pages']+=r['page_count']
        spent=r['train_ticks']
        for c in r['cases']:
            m['assigned_cases']+=1;m['noop_parity']+=c['exact_noop'];m['first_prefix_parity']+=c['exact_first_prefix']
            if not(c['exact_noop'] and c['exact_first_prefix']):raise ValueError('no-op/prefix mismatch')
            for arm,x in c['arms'].items():
                spent+=x['physical_ticks'];m['assigned_arms']+=1;m['eval_ticks']+=x['physical_ticks']
                m['full_vocab_decoder_windows']+=x['decoder_windows'];m['eventful_windows']+=sum(x['mesh_events'])
                for key,val in x['output_metrics'].items():m[key]+=val
                for w in x['windows']:
                    for key in ('direct','fallback','zero_dose','basal_exact','planner_deferred'):
                        m[key]+=w[key]
                    if arm=='stock':m['stock_intentionally_undelivered']+=w['authorized_undelivered']
                    else:m['authorized_undelivered']+=w['authorized_undelivered']
                    m['physical_token_ticks']+=w['ticks']
                if x['decoder_windows']!=len(x['windows']) or x['decoder_windows']!=len(x['score_hashes']):raise ValueError('decoder count')
            for name,q in c['comparisons'].items():
                z=panels[name];z['assigned']+=1
                dose=q['dose'];loc=q['local'];mesh=q['mesh'];decoder=q['decoder']
                if decoder['vocabulary_count']!=50257:raise ValueError('truncated vocab')
                z['assigned_slots']+=dose['assigned_slots'];z['common_dose_slots']+=dose['matched_slot_identity']
                z['per_slot_abs_1e6_matched']+=dose['absolute_1e6_matched'];z['per_slot_rel_5pct_matched']+=dose['relative_5pct_matched']
                z['pair_abs_1e6_matched']+=dose['pair_abs_1e6'];z['pair_rel_5pct_matched']+=dose['pair_rel_5pct']
                z['pair_bitwise_scalar_dose_equal']+=bool(dose['slot_sets_equal'] and dose['max_abs_dose_error']==0.)
                z['max_abs_dose_error']=max(z['max_abs_dose_error'],dose['max_abs_dose_error'])
                z['max_rel_dose_error']=max(z['max_rel_dose_error'],dose['max_rel_dose_error'])
                z['order_changed_pairs']+=dose['order_changed_slots']>0;z['order_changed_slots']+=dose['order_changed_slots']
                z['same_argmax']+=decoder['same_argmax'];z['score_changed_pairs']+=not decoder['score_equal']
                matched=bool(dose['pair_abs_1e6'] and dose['order_changed_slots']>0)
                if matched:
                    z['matched_order_changed_pairs']+=1
                    z['matched_local_slots']+=loc['common_local_slots']
                    z['matched_basal_changed']+=loc['changed_basal'];z['matched_apical_changed']+=loc['changed_apical']
                    z['matched_all_7_branches_changed_pairs']+=all(v>0 for v in loc['branch_act_l2_sum'])
                    z['matched_branch_act_changed_slots']+=loc['changed_branch_act_slots']
                    z['matched_branch_voltage_changed_slots']+=loc['changed_branch_voltage_slots']
                    z['matched_soma_changed_slots']+=loc['changed_soma_slots']
                    z['matched_spike_changed_cells']+=loc['changed_spike_cells']
                    z['matched_mesh_changed_frames']+=mesh['changed_mesh_frames']
                    z['matched_final_tag_changed_cells']+=mesh['changed_final_source_cells']
                    z['matched_mesh_spike_changed_cells']+=mesh['changed_spike_cells']
                    z['matched_score_changed_pairs']+=not decoder['score_equal']
                    z['matched_same_argmax']+=decoder['same_argmax']
                    z['matched_score_l2_sum']+=decoder['score_l2']
                    z['matched_score_max_abs']=max(z['matched_score_max_abs'],decoder['score_max_abs'])
                    z['matched_mesh_l2_sum']=z['matched_mesh_l2_sum']+mesh['mesh_l2_sum']
                    ev=next((v for v in loc.get('timeline',[]) if v['role_a']!=v['role_b'] or v['record_a']!=v['record_b']),None)
                    if ev is not None:timeline.append(dict(seed=r['seed'],lease=c['lease'],comparison=name,first_changed_slot=ev))
        if spent!=r['physical_ticks']:raise ValueError('physical ticks')
    return dict(metrics=dict(m),comparisons={k:dict(v) for k,v in panels.items()},first_changed_slots=timeline)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.write_text(json.dumps(verify([json.loads(x.read_text()) for x in a.paths]),indent=2,allow_nan=False))
