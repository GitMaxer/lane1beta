"""Compact aggregate of independent native audit, no source/payload bytes."""
import json,sys
from pathlib import Path
from fractions import Fraction as F
SEEDS=(28511,28513,28517)

def summary(directory):
    out=dict(owners=[],committed=0,speculative=0,attempted=len(SEEDS),baseline_qualified=0,frontier_qualified=0,unperturbed_qualified=0,sham_qualified=0,alternate_admissions=0,actual_rescues=0,strict_matched_shams=0)
    for seed in SEEDS:
        a=json.loads((directory/f'{seed}.audit.json').read_text());assert a['seed']==seed and a['status']=='complete' and a['matched_prefix']
        out['committed']+=a['committed'];out['speculative']+=a['speculative'];arms=a['arms'];u,b,c,s=(arms[k] for k in ('unperturbed','baseline_remap','frontier_remap','frontier_sham'))
        q=lambda x:x['status']=='qualified_support_assisted'
        out['unperturbed_qualified']+=q(u);out['baseline_qualified']+=q(b);out['frontier_qualified']+=q(c);out['sham_qualified']+=q(s)
        alt=c.get('frontier_status')=='alternate_detached_feasible';out['alternate_admissions']+=alt;out['actual_rescues']+=alt and q(c) and not q(b)
        matched=bool(a['matched_challenge_root'] and 'spent' in c and 'spent' in s and F(*c['spent'])==F(*s['spent']) and c['ticks']==s['ticks'])
        out['strict_matched_shams']+=matched
        row=dict(seed=seed,raw_sha=a['raw_sha'],committed=a['committed'],speculative=a['speculative'],global_budget=a['global_budget'],matched_prefix=a['matched_prefix'],matched_challenge_root=a['matched_challenge_root'],strict_matched_sham=matched,actual_rescue=bool(alt and q(c) and not q(b)),arms={})
        for k,v in arms.items():
            v={x:y for x,y in v.items() if x not in ('continuation',)};row['arms'][k]=v
        if alt and c.get('baseline_mass_units') and c.get('frontier_nominal'):
            row['residual_mass_saving_fraction']=float(1-F(*c['frontier_nominal'])*2**22/c['baseline_mass_units'])
        out['owners'].append(row)
    out['physical_computations']=out['committed']+out['speculative'];return out
if __name__=='__main__':print(json.dumps(summary(Path(sys.argv[1])),indent=2))
