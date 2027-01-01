import json
from pathlib import Path

def test_endogenous_observation_negative():
    d=json.loads(Path(__file__).with_name('summary.json').read_text());assert tuple(o['seed'] for o in d['owners'])==(28541,28543,28547)
    assert (d['committed'],d['speculative'],d['observation_ticks'])==(6228,0,6144)
    assert d['natural_needed_zone_blocks']==0 and d['stop_counts']=={'horizon_no_eligible_crossing':3}
    assert d['minimum_atp']>.25 and d['maximum_ado']<.75 and d['max_pool_error']<=4e-15
    for o in d['owners']:
        assert o['observation_ticks']==2048 and not o['arms'] and o['final_chemistry']['phase']=='awake' and sum(o['active_zone_ticks'])==4096
        a=o['awake_observed_envelope'];assert a['retrospective_only'] and all(x>=y-1e-12 for x,y in zip(o['minimum_atp'],a['atp_lower'])) and all(x<=y+1e-12 for x,y in zip(o['maximum_ado'],a['ado_upper']))
