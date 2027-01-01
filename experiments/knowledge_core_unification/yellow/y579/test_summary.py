import json
from pathlib import Path
from fractions import Fraction as F

def test_controlled_remap_cohort():
    d=json.loads(Path(__file__).with_name('summary.json').read_text());a=d['aggregate']
    assert tuple(o['seed'] for o in d['owners'])==(28471,28473,28477)
    assert (d['committed'],d['speculative'])==(558,550)
    assert (a['unperturbed']['qualified'],a['frozen_map']['qualified'],a['remap']['qualified'],a['joint_remap']['qualified'],a['joint_remap_sham']['qualified'])==(3,0,3,3,0)
    assert (a['remap']['committed'],a['joint_remap']['committed'],a['remap']['speculative'],a['joint_remap']['speculative'])==(84,17,137,37)
    assert a['joint_remap']['support']==47 and a['joint_remap']['tonic_units']==1327 and a['joint_remap']['causal_counts']['selected_zero_spike_to_mesh_and_branch']==7
    assert sum(x['selected_exact'] for x in a.values())==378 and sum(x['inverse_checks'] for x in a.values())==206
    for o in d['owners']:
        assert o['prep_weight_equal'] and o['matched_challenge_root'] and o['remap_joint_matched']['same_mass'] and o['joint_sham_matched']['same_mass']
        assert F(*o['arms']['remap']['mass'])==F(*o['arms']['joint_remap']['mass'])
    assert sum(o['joint_sham_matched']['same_window'] for o in d['owners'])==1 and not any(o['joint_sham_matched']['same_tonic'] for o in d['owners'])
