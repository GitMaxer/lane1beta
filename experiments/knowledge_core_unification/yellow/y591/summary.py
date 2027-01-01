import json,sys
from pathlib import Path
SEEDS=(28541,28543,28547)

def summary(directory):
    out=dict(owners=[],committed=0,speculative=0,observation_ticks=0,natural_needed_zone_blocks=0,stop_counts={},max_pool_error=0,minimum_atp=1.,maximum_ado=0.,maximum_final_global_ado=0.)
    for seed in SEEDS:
        d=json.loads((directory/f'{seed}.audit.json').read_text());assert d['seed']==seed and d['status']=='complete'
        out['owners'].append(d);out['committed']+=d['committed'];out['speculative']+=d['speculative'];out['observation_ticks']+=d['observation_ticks'];r=d['observation_stop'];out['stop_counts'][r]=out['stop_counts'].get(r,0)+1;out['natural_needed_zone_blocks']+=r=='natural_needed_zone_block'
        out['max_pool_error']=max(out['max_pool_error'],d['max_pool_error']);out['minimum_atp']=min(out['minimum_atp'],*d['minimum_atp']);out['maximum_ado']=max(out['maximum_ado'],*d['maximum_ado']);out['maximum_final_global_ado']=max(out['maximum_final_global_ado'],d['final_chemistry']['global_ado'])
    return out
if __name__=='__main__':print(json.dumps(summary(Path(sys.argv[1])),indent=2))
