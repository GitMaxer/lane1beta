import json
from fractions import Fraction as F
from pathlib import Path

def test_native_exact_budget_alternate_summary():
    d=json.loads(Path(__file__).with_name('summary.json').read_text())
    assert tuple(o['seed'] for o in d['owners'])==(28511,28513,28517)
    assert (d['committed'],d['speculative'],d['physical_computations'])==(125,92,217)
    assert (d['attempted'],d['unperturbed_qualified'],d['baseline_qualified'],d['frontier_qualified'],d['sham_qualified'])==(3,3,1,3,0)
    assert (d['alternate_admissions'],d['actual_rescues'],d['strict_matched_shams'])==(2,2,2)
    assert sum(o['arms']['frontier_remap']['observed'] for o in d['owners'])==46
    for o in d['owners']:
        c=o['arms']['frontier_remap'];s=o['arms']['frontier_sham'];b=o['arms']['baseline_remap']
        assert o['matched_prefix'] and o['matched_challenge_root'] and c['old_prefix_exact'] and c['observed']==c['required'] and c['error']<=1e-4
        assert F(*c['spent'])<=F(*o['global_budget']);assert s['status']=='refused' and F(*s['spent'])==F(*c['spent'])
        if o['actual_rescue']:
            assert b['status']=='remaining_dose_refusal' and o['strict_matched_sham'] and c['ticks']==s['ticks'] and o['residual_mass_saving_fraction']>0
        else:
            assert c['frontier_status']=='baseline_feasible' and b['status']==c['status'] and b['spent']==c['spent'] and b['error']==c['error'] and b['ticks']==c['ticks']
