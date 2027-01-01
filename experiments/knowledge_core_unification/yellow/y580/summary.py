"""Compact aggregate, no native tensor, raw source output, or model payload."""
import json,sys
from pathlib import Path
SEEDS=(28451,28453,28457)

def summary(directory):
    out=dict(owners=[],committed=0,speculative=0,previous_speculative=0,actual_selected_physical_exact=0,complete_raw_with_owner_scope_exact=0,old_wall=0.,new_wall=0.,old_arms_qualified=0,new_arms_qualified=0,shams_qualified=0)
    for seed in SEEDS:
        d=json.loads((directory/f'{seed}.audit.json').read_text());assert d['seed']==seed and d['status']=='complete'
        out['committed']+=d['committed'];out['speculative']+=d['speculative'];row=dict(seed=seed,audit_raw_sha=d['raw_sha'],committed=d['committed'],speculative=d['speculative'],arms={})
        assert len(d['sources'])==1
        source=d['sources'][0];assert set(source['arms'])=={'joint_stock','joint_adaptive','joint_sham'}
        for k,v in source['arms'].items():
            c=v['comparison'];assert c['old_committed']==c['new_committed']==c['actual_selected_physical_exact']
            for i,j in [('previous_speculative','old_speculative'),('actual_selected_physical_exact','actual_selected_physical_exact'),('complete_raw_with_owner_scope_exact','complete_raw_with_owner_scope_exact'),('old_wall','old_wall'),('new_wall','new_wall')]:out[i]+=c[j]
            qualified=v['field']=='qualified_support_assisted'
            if k=='joint_sham':out['shams_qualified']+=qualified
            else:out['old_arms_qualified']+=qualified;out['new_arms_qualified']+=qualified
            row['arms'][k]=dict(**c,qualified=qualified,max_error=v['max_error'],tonic_units=v['tonic_units'],observed=v['observed'],required=v['required'])
        out['owners'].append(row)
    out['physical_computations']=out['committed']+out['speculative'];return out
if __name__=='__main__':print(json.dumps(summary(Path(sys.argv[1])),indent=2))
