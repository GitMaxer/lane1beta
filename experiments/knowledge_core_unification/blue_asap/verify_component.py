"""Verify recorded matched component budgets, route marginal and prefix parity."""
import argparse,json
from pathlib import Path

def verify(rows):
    summary={};seen=set();total=0
    for row in rows:
        seed=row['seed']; assert seed not in seen;seen.add(seed)
        arms=row['arms'];names=list(arms);a=arms[names[0]]
        for name,x in arms.items():
            h=x['held'];assert x['n']==a['n']==256 and x['simple_n']+x['complex_n']==x['n']
            assert x['simple']+x['complex']==x['correct']<=x['eventful']<=x['n']
            assert (x['fitted_readout_parameters'],x['gate_parameters'])==(a['fitted_readout_parameters'],a['gate_parameters'])
            for k in ('component_clock_steps','component_sample_ticks','neurons','synapse_calls','dendrite_calls','mesh_calls','dense_synapse_macs'):assert h[k]==a['held'][k]
            assert h['component_sample_ticks']==16*256 and h['neurons']==64 and h['dense_synapse_macs']==16*256*128*32
            target=summary.setdefault(name,dict(correct=0,n=0,simple=0,simple_n=0,complex=0,complex_n=0,spikes=0,specialized=0,held_component_sample_ticks=0))
            for k in ('correct','n','simple','simple_n','complex','complex_n','specialized'):target[k]+=x[k]
            target['spikes']+=h['spikes'];target['held_component_sample_ticks']+=h['component_sample_ticks'];total+=h['component_sample_ticks']
        if 'C_adaptive' in arms:
            assert arms['C_adaptive']['specialized']==arms['matched_route_sham']['specialized']
            assert min(x['held']['global_active_columns'] for x in arms.values())>=45
        else:
            assert row['common_unified_prefix'];assert len({arms[k]['held']['prefix_sha'] for k in ('B','UA','adaptive','rule','sham')})==1
            assert arms['adaptive']['specialized']==arms['sham']['specialized']
    return dict(seeds=sorted(seen),held_component_sample_ticks=total,arms=summary)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);a=p.parse_args();print(json.dumps({x.name:verify(json.loads(x.read_text())) for x in a.paths},indent=2))
