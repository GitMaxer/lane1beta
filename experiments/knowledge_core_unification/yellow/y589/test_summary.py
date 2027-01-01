import json
from pathlib import Path
from fractions import Fraction as F

def test_native_composition_matrix():
    d=json.loads(Path(__file__).with_name('summary.json').read_text())
    assert tuple(o['seed'] for o in d['owners'])==(28521,28523,28527)
    assert (d['committed'],d['speculative'],d['physical_computations'])==(435,409,844)
    assert d['qualified']==dict(unperturbed=3,baseline_remap=1,frontier_remap=2,frontier_joint=3,frontier_joint_sham=0)
    assert d['actual_frontier_rescues']==d['incremental_joint_rescues']==1
    assert d['strict_joint_sham']==3 and d['matched_correct_mass']==2
    assert d['selected_causal_zero_to_mesh_branch']==2 and d['actual_joint_tonic']==761
    assert sum(o['arms']['frontier_joint']['observed'] for o in d['owners'])==46
    for o in d['owners']:
        a=o['arms']['frontier_joint'];s=o['arms']['frontier_joint_sham'];assert o['matched_prefix'] and o['matched_challenge_root'] and o['strict_matched_sham']
        assert a['old_prefix_exact'] and F(*a['spent'])<=F(*o['global_budget']) and a['observed']==a['required'] and a['error']<=1e-4
        assert F(*a['spent'])==F(*s['spent']) and a['ticks']==s['ticks'] and a['tonic_units']==s['tonic_units'] and s['status']=='refused'
    assert [o['arms']['frontier_joint']['ticks'] for o in d['owners']]==[3,4,2]
