"""Compact aggregate of fixed native audits, no raw source/model bytes."""
import json,sys
from pathlib import Path
from fractions import Fraction as F
SEEDS=(28521,28523,28527)
ARMS=('unperturbed','baseline_remap','frontier_remap','frontier_joint','frontier_joint_sham')

def summary(directory):
    out=dict(owners=[],committed=0,speculative=0,attempted=len(SEEDS),qualified={k:0 for k in ARMS},alternate_admissions=0,actual_frontier_rescues=0,incremental_joint_rescues=0,matched_correct_mass=0,strict_joint_sham=0,correct_pairs=[],selected_causal_zero_to_mesh_branch=0,actual_joint_tonic=0)
    for seed in SEEDS:
        a=json.loads((directory/f'{seed}.audit.json').read_text());assert a['seed']==seed and a['status']=='complete' and a['matched_prefix']
        out['committed']+=a['committed'];out['speculative']+=a['speculative'];arms=a['arms'];u,b,c,j,s=(arms[k] for k in ARMS)
        q=lambda x:x['status']=='qualified_support_assisted'
        for k,v in arms.items():out['qualified'][k]+=q(v)
        alt=c.get('frontier_status')=='alternate_detached_feasible';out['alternate_admissions']+=alt;out['actual_frontier_rescues']+=alt and q(c) and not q(b);out['incremental_joint_rescues']+=q(j) and not q(c)
        matched=bool(a['matched_challenge_root'] and 'spent' in j and 'spent' in s and F(*j['spent'])==F(*s['spent']) and j['ticks']==s['ticks'] and j['tonic_units']==s['tonic_units']);out['strict_joint_sham']+=matched
        both=bool(q(c) and q(j));mass=bool(both and F(*c['spent'])==F(*j['spent']));out['matched_correct_mass']+=mass
        if both:out['correct_pairs'].append(dict(seed=seed,stock_ticks=c['ticks'],joint_ticks=j['ticks'],stock_spec=c['prefix_speculative']+c['continuation']['speculative'],joint_spec=j['prefix_speculative']+j['continuation']['speculative'],same_mass=mass,tonic=j['tonic_units']))
        out['selected_causal_zero_to_mesh_branch']+=j.get('causal',{}).get('selected_zero_spike_to_mesh_and_branch',0);out['actual_joint_tonic']+=j.get('tonic_units',0)
        row=dict(seed=seed,raw_sha=a['raw_sha'],committed=a['committed'],speculative=a['speculative'],global_budget=a['global_budget'],matched_prefix=a['matched_prefix'],matched_challenge_root=a['matched_challenge_root'],strict_matched_sham=matched,actual_frontier_rescue=bool(alt and q(c) and not q(b)),incremental_joint_rescue=bool(q(j) and not q(c)),arms={})
        for k,v in arms.items():
            v={x:y for x,y in v.items() if x not in ('continuation',)};row['arms'][k]=v
        out['owners'].append(row)
    out['physical_computations']=out['committed']+out['speculative'];return out
if __name__=='__main__':print(json.dumps(summary(Path(sys.argv[1])),indent=2))
