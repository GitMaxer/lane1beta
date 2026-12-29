import torch
from component_probe import run,aggregate

def test_small_native_component_boundary():
    torch.set_num_threads(1);r=run(71,2,(0.,.25));s=aggregate([r])
    assert s['bag']['source_alias']==s['bag']['pre_code_alias']==2
    assert s['ordered']['source_alias']==0
    assert s['bag']['unknown_admitted']==s['ordered']['unknown_admitted']==0
    assert r['global_rng_unchanged'] and r['clock']==0
    assert all(x['owner_unchanged'] for x in r['panels'])
    for x in s.values():assert x['input_energy_max_error']<1e-5 and x['frob_match_max_error']<1e-4
